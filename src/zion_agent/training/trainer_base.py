"""Behaviour shared by the SFT and GRPO stages: checkpoints, evaluation, gates."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from ..resources import release_memory
from ..rng import capture_rng_state, restore_rng_state
from .checkpointing import CheckpointError, CheckpointStore, verify
from .evaluation import EvalCase, evaluate_suite, regression_gate
from .lora_adapter import adapter_state_dict, load_adapter_state_dict, lora_modules
from .qwen35_collator import SequenceTooLongError

EvalFn = Callable[[Any, list[EvalCase], int | None], dict[str, Any]]


@contextmanager
def generation_mode(model: Any) -> Iterator[None]:
    """Evaluate with dropout and gradient checkpointing off, then restore both."""
    training = model.training
    checkpointing = bool(getattr(model, "is_gradient_checkpointing", False))
    config: Any = getattr(model, "config", None)
    use_cache = getattr(config, "use_cache", None)
    model.eval()
    if checkpointing:
        model.gradient_checkpointing_disable()
    if use_cache is not None:
        config.use_cache = True
    try:
        yield
    finally:
        if use_cache is not None:
            config.use_cache = use_cache
        if checkpointing:
            model.gradient_checkpointing_enable()
        model.train(training)


class StageTrainer:
    """Base of the three stage trainers.

    Subclasses set ``stage``, fill ``loaded``, ``_optimizer`` and ``rng_streams`` in
    ``fit``, and add stage-specific tensors through ``_extra_state``.
    """

    stage = ""

    def __init__(
        self,
        config: Any,
        *,
        eval_cases: list[EvalCase] | None = None,
        baseline_metrics: dict[str, Any] | None = None,
        eval_fn: EvalFn | None = None,
        checkpoints: CheckpointStore | None = None,
    ):
        self.config = config
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints = checkpoints or CheckpointStore(self.output_dir / "checkpoints", {})
        self.eval_cases = list(eval_cases or [])
        self.baseline_metrics = dict(baseline_metrics or {})
        self.eval_fn = eval_fn
        self.loaded: Any = None
        self._optimizer: Any = None
        self._scaler: Any = None
        self.overflows = 0
        self.rng_streams: dict[str, Any] = {}
        self.history: list[dict[str, Any]] = []
        self.global_step = 0
        self.best_metric = -1.0
        self.best_checkpoint = ""
        self.stopped_early = False
        self.stop_reason = ""
        self.failed_evaluations = 0
        self.skipped_updates = 0
        self.applied_updates = 0

    # -- updates ------------------------------------------------------------- #

    def _start_loss_scaling(self) -> None:
        """Scale losses up when the model runs in float16, whose small gradients become zero."""
        import torch

        half = any(p.dtype == torch.float16 for p in self.loaded.model.parameters())
        self._scaler = torch.amp.GradScaler("cuda", init_scale=4096.0, enabled=half)

    def _clip_gradients(self, params: list[Any]) -> float | None:
        """Undo the scaling and clip. None when the gradients cannot be used."""
        import torch

        self._scaler.unscale_(self._optimizer)
        norm = float(torch.nn.utils.clip_grad_norm_(params, float(self.config.grad_clip)))
        if self._scaler.is_enabled() and not math.isfinite(norm):
            # Expected now and then with float16: the scale is halved and training goes on.
            self.overflows += 1
        elif self._usable("gradient", norm):
            return norm
        self._scaler.update()
        return None

    def _apply_gradients(self) -> None:
        """Take the optimizer step after :meth:`_clip_gradients` returned a norm."""
        self._scaler.step(self._optimizer)
        self._scaler.update()
        self.skipped_updates = 0
        self.applied_updates += 1

    def _out_of_memory(self, task: str) -> None:
        """Give back what a step that ran out of GPU memory still holds, and go on without it.

        Call it after the ``except`` block: until then the error itself keeps the tensors alive.
        """
        self._optimizer.zero_grad(set_to_none=True)
        release_memory()
        self.skipped_updates += 1
        self._warn(f"out of GPU memory during {task}, update skipped", self.skipped_updates)

    def _add_replay_gradient(self, collator: Any, sample: dict[str, Any]) -> float:
        """Add the gradient of one Stage-1 sample so learning from rewards does not erase the tool format.

        Replay is a help, not the goal: a sample that cannot be used is left out with a warning.
        """
        import torch

        from .stage_sft import SFTTrainingError, _forward_loss

        device = next(self.loaded.model.parameters()).device
        problem = ""
        try:
            batch = {
                k: (v.to(device) if hasattr(v, "to") else v) for k, v in collator([sample]).items() if k != "_unlocated"
            }
            loss, _, _ = _forward_loss(self.loaded.model, batch)
            if torch.isfinite(loss):
                self._scaler.scale(self.config.replay_weight * loss).backward()
                return float(loss.detach())
            problem = "its loss is not finite"
        except (SequenceTooLongError, SFTTrainingError) as exc:
            problem = str(exc)
        except torch.OutOfMemoryError:
            problem = "out of GPU memory"
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"[{self.stage}] WARNING at step {self.global_step}: replay skipped, {problem}")
        return 0.0

    def _out_of_memory(self, task: str) -> None:
        """Give back what a step that ran out of GPU memory still holds, and go on without it.

        Call it after the ``except`` block: until then the error itself keeps the tensors alive.
        """
        self._optimizer.zero_grad(set_to_none=True)
        release_memory()
        self.skipped_updates += 1
        self._warn(f"out of GPU memory during {task}, update skipped", self.skipped_updates)

    def _add_replay_gradient(self, collator: Any, sample: dict[str, Any]) -> float:
        """Add the gradient of one Stage-1 sample so learning from rewards does not erase the tool format.

        Replay is a help, not the goal: a sample that cannot be used is left out with a warning.
        """
        import torch

        from .stage_sft import SFTTrainingError, _forward_loss

        device = next(self.loaded.model.parameters()).device
        problem = ""
        try:
            batch = {
                k: (v.to(device) if hasattr(v, "to") else v) for k, v in collator([sample]).items() if k != "_unlocated"
            }
            loss, _, _ = _forward_loss(self.loaded.model, batch)
            if torch.isfinite(loss):
                self._scaler.scale(self.config.replay_weight * loss).backward()
                return float(loss.detach())
            problem = "its loss is not finite"
        except (SequenceTooLongError, SFTTrainingError) as exc:
            problem = str(exc)
        except torch.OutOfMemoryError:
            problem = "out of GPU memory"
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"[{self.stage}] WARNING at step {self.global_step}: replay skipped, {problem}")
        return 0.0

    # -- checkpoints -------------------------------------------------------- #

    def _extra_state(self) -> dict[str, Any]:
        """Stage-specific state: data cursor, reference policy."""
        return {}

    def _load_extra_state(self, state: dict[str, Any]) -> None:
        """Inverse of :meth:`_extra_state`."""

    def _save_checkpoint(self, *, complete: bool = False, best: bool = False) -> Path:
        """Save everything needed to continue with the next step as if never interrupted."""
        import torch

        if best:
            self.best_checkpoint = f"{self.stage}/step_{self.global_step:06d}"

        def write(folder: Path) -> None:
            adapter = adapter_state_dict(self.loaded.model)
            if adapter:
                torch.save(adapter, folder / "adapter_state.pt")
            else:
                self.loaded.model.save_pretrained(str(folder / "model"))
            torch.save(self._optimizer.state_dict(), folder / "optimizer.pt")
            torch.save(self._extra_state(), folder / "extra.pt")
            torch.save(capture_rng_state(**self.rng_streams), folder / "rng.pt")
            state = {
                "stage": self.stage,
                "global_step": self.global_step,
                "config": self.config.to_dict(),
                "best_metric": self.best_metric,
                "best_checkpoint": self.best_checkpoint,
                "stop_reason": self.stop_reason,
                "failed_evaluations": self.failed_evaluations,
                "skipped_updates": self.skipped_updates,
                "applied_updates": self.applied_updates,
                "learning_rate": self._optimizer.param_groups[0]["lr"],
                "grad_scaler": self._scaler.state_dict(),
                "history": self.history[-200:],
            }
            (folder / "trainer_state.json").write_text(json.dumps(state, indent=1, default=str), encoding="utf-8")

        return self.checkpoints.save(self.stage, self.global_step, write, complete=complete, best=self.best_checkpoint)

    def _save_on_the_way(self, *, best: bool = False) -> None:
        """Save a checkpoint without ending the run when that fails, for example on a full disk."""
        previous = self.best_checkpoint
        try:
            self._save_checkpoint(best=best)
        except (OSError, RuntimeError) as exc:  # torch.save reports a full disk as RuntimeError
            self.best_checkpoint = previous
            print(f"[{self.stage}] WARNING at step {self.global_step}: checkpoint not saved: {exc}")

    def _load_weights(self, path: Path) -> None:
        import torch

        if (path / "adapter_state.pt").is_file():
            state = torch.load(path / "adapter_state.pt", map_location="cpu", weights_only=True)
            restored = load_adapter_state_dict(self.loaded.model, state)
            if restored != len(lora_modules(self.loaded.model)) or 2 * restored != len(state):
                raise CheckpointError(f"the adapter in {path} does not match the model's adapter layers")

    def _load_checkpoint(self, path: str | Path) -> None:
        """Restore a checkpoint into the already constructed model and optimizer."""
        import torch

        path = Path(path)
        verify(path)
        state = json.loads((path / "trainer_state.json").read_text(encoding="utf-8"))
        if state["stage"] != self.stage:
            raise CheckpointError(f"{path} belongs to stage {state['stage']!r}, not {self.stage!r}")
        self._load_weights(path)
        self._optimizer.load_state_dict(torch.load(path / "optimizer.pt", map_location="cpu", weights_only=True))
        # These two files hold Python tuples and NumPy arrays, which the safe loader rejects.
        # Resume only from a repository you control.
        self._load_extra_state(torch.load(path / "extra.pt", map_location="cpu", weights_only=False))
        self._scaler.load_state_dict(state["grad_scaler"])
        rng = torch.load(path / "rng.pt", map_location="cpu", weights_only=False)
        self.global_step = int(state["global_step"])
        self.best_metric = float(state["best_metric"])
        self.best_checkpoint = str(state["best_checkpoint"])
        self.failed_evaluations = int(state.get("failed_evaluations", 0))
        self.skipped_updates = int(state.get("skipped_updates", 0))
        self.applied_updates = int(state.get("applied_updates", 1))  # older checkpoints did not count
        self.history = list(state["history"])
        restore_rng_state(rng, **self.rng_streams)
        print(f"[{self.stage}] resumed at step {self.global_step} from {path}")

    def _finish(self) -> Path:
        """Write the final checkpoint; after a failed last check, with the best weights."""
        if self.skipped_updates and not self.applied_updates and not self.stopped_early:
            raise RuntimeError(
                f"{self.stage} learned nothing: all {self.skipped_updates} updates were skipped; see the warnings above"
            )
        if (self.stopped_early or self.failed_evaluations) and self.best_checkpoint:
            try:
                self._load_weights(self.checkpoints.load(self.best_checkpoint).path)
                print(f"[{self.stage}] using the best weights, {self.best_checkpoint}")
            except CheckpointError as exc:  # the last weights are better than none
                print(f"[{self.stage}] WARNING: keeping the last weights, the best ones cannot be read: {exc}")
        return self._save_checkpoint(complete=not self.stopped_early)

    def _warn(self, problem: str, bad_checks: int) -> None:
        """Report a problem and stop only when it has lasted ``stop_after_bad_checks`` checks."""
        limit = int(self.config.stop_after_bad_checks)
        print(f"[{self.stage}] WARNING at step {self.global_step} ({bad_checks} in a row): {problem}")
        if limit and bad_checks >= limit:
            self.stopped_early = True
            self.stop_reason = problem
            print(f"[{self.stage}] stopping: the problem lasted {limit} checks in a row")

    def _usable(self, name: str, value: float) -> bool:
        """Whether the update may be applied; a NaN or infinity would ruin the weights."""
        if math.isfinite(value):
            return True
        self.skipped_updates += 1
        self._warn(f"{name} is not finite, update skipped", self.skipped_updates)
        return False

    # -- evaluation --------------------------------------------------------- #

    def _evaluate_text(self, max_cases: int, max_new_tokens: int) -> dict[str, Any]:
        """Score the held-out language and tool-call cases."""
        import torch

        from .evaluation import make_qwen35_generate_fn

        with torch.no_grad():
            if self.eval_fn is not None:
                with generation_mode(self.loaded.model):
                    return self.eval_fn(self.loaded, self.eval_cases, max_cases)
            generate = make_qwen35_generate_fn(self.loaded, max_new_tokens=max_new_tokens, temperature=0.0)
            metrics = evaluate_suite(self.eval_cases, generate, max_cases=max_cases)
        release_memory()  # training needs the most right afterwards
        return metrics

    def _apply_gate(
        self, entry: dict[str, Any], metrics: dict[str, Any], score: float, kl: float | None = None
    ) -> None:
        """Keep the best checkpoint and warn when a check fails; see :meth:`_warn` for stopping."""
        cfg = self.config
        gate: dict[str, Any] = {"ok": True, "regressions": []}
        if cfg.regression_gate and self.baseline_metrics:
            gate = regression_gate(self.baseline_metrics, metrics, thresholds=cfg.regression_thresholds)
        if kl is not None and not kl <= cfg.max_kl_spike:  # also true for NaN
            gate["ok"] = False
            gate.setdefault("regressions", []).append(
                {"metric": "kl", "value": kl, "threshold": cfg.max_kl_spike, "reason": "kl_spike"}
            )
        entry["eval"] = {k: v for k, v in metrics.items() if k not in ("per_case", "simulation")}
        entry["regression_gate"] = gate
        if not gate["ok"]:
            self.failed_evaluations += 1
            details = "; ".join(f"{r['metric']} ({r['reason']})" for r in gate["regressions"])
            self._warn(details, self.failed_evaluations)
            return
        self.failed_evaluations = 0
        if score > self.best_metric:
            self.best_metric = score
            self._save_on_the_way(best=True)
