"""Behaviour shared by the SFT, GRPO and PPO stages: checkpoints, evaluation, gates."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from ..rng import capture_rng_state, restore_rng_state
from .checkpointing import CheckpointError, CheckpointStore, verify
from .evaluation import EvalCase, evaluate_suite, regression_gate
from .lora_adapter import adapter_state_dict, load_adapter_state_dict, lora_modules


class TrainingDivergedError(Exception):
    """The loss or gradient became NaN or infinite; the last checkpoint is still good."""

    code = "training_diverged"

    def __init__(self, stage: str, name: str, step: int):
        super().__init__(
            f"{stage}: the {name} is not finite after step {step}. Lower the learning rate and "
            "resume from the last checkpoint."
        )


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
        self.rng_streams: dict[str, Any] = {}
        self.history: list[dict[str, Any]] = []
        self.global_step = 0
        self.best_metric = -1.0
        self.best_checkpoint = ""
        self.stopped_early = False
        self.stop_reason = ""
        self.failed_evaluations = 0

    # -- checkpoints -------------------------------------------------------- #

    def _extra_state(self) -> dict[str, Any]:
        """Stage-specific state: data cursor, reference policy, action heads."""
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
                "learning_rate": self._optimizer.param_groups[0]["lr"],
                "grad_scaler": None,  # training runs in float32 or bfloat16, which need no loss scaling
                "history": self.history[-200:],
            }
            (folder / "trainer_state.json").write_text(json.dumps(state, indent=1, default=str), encoding="utf-8")

        return self.checkpoints.save(self.stage, self.global_step, write, complete=complete, best=self.best_checkpoint)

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
        rng = torch.load(path / "rng.pt", map_location="cpu", weights_only=False)
        self.global_step = int(state["global_step"])
        self.best_metric = float(state["best_metric"])
        self.best_checkpoint = str(state["best_checkpoint"])
        self.failed_evaluations = int(state.get("failed_evaluations", 0))
        self.history = list(state["history"])
        restore_rng_state(rng, **self.rng_streams)
        print(f"[{self.stage}] resumed at step {self.global_step} from {path}")

    def _finish(self) -> Path:
        """Write the final checkpoint; a gated run first returns to its best weights."""
        if self.failed_evaluations and not self.stopped_early and not self.best_checkpoint:
            # The last evaluation failed and there are no better weights to hand to the next stage.
            self.stopped_early, self.stop_reason = True, "last_evaluation_failed"
        if (self.stopped_early or self.failed_evaluations) and self.best_checkpoint:
            print(f"[{self.stage}] using the best weights, {self.best_checkpoint}")
            self._load_weights(self.checkpoints.load(self.best_checkpoint).path)
        return self._save_checkpoint(complete=not self.stopped_early)

    def _check_finite(self, name: str, value: float) -> None:
        """Fail before the optimizer writes a NaN or infinity into the weights."""
        if not math.isfinite(value):
            raise TrainingDivergedError(self.stage, name, self.global_step)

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
            return evaluate_suite(self.eval_cases, generate, max_cases=max_cases)

    def _apply_gate(
        self, entry: dict[str, Any], metrics: dict[str, Any], score: float, kl: float | None = None
    ) -> None:
        """Keep the best checkpoint and stop the stage when training goes wrong.

        Non-finite values and KL spikes stop at once. Everything else is measured on few cases
        or rollouts, so it must fail ``gate_patience`` evaluations in a row.
        """
        cfg = self.config
        gate: dict[str, Any] = {"ok": True, "regressions": []}
        if cfg.regression_gate and self.baseline_metrics:
            gate = regression_gate(self.baseline_metrics, metrics, thresholds=cfg.regression_thresholds)
        if kl is not None and cfg.stop_on_kl_spike and not kl <= cfg.max_kl_spike:  # also true for NaN
            gate["ok"] = False
            gate.setdefault("regressions", []).append(
                {"metric": "kl", "value": kl, "threshold": cfg.max_kl_spike, "reason": "kl_spike"}
            )
        entry["eval"] = {k: v for k, v in metrics.items() if k not in ("per_case", "simulation")}
        entry["regression_gate"] = gate
        if not gate["ok"]:
            self.failed_evaluations += 1
            failed = gate["regressions"]
            if self.failed_evaluations < cfg.gate_patience and not any(
                r["reason"] in ("non_finite", "kl_spike") for r in failed
            ):
                print(f"[{self.stage}] evaluation failed at step {self.global_step}, continuing: {failed}")
                return
            self.stopped_early = True
            self.stop_reason = ", ".join(str(r["metric"]) for r in failed)
            print(f"[{self.stage}] stopping at step {self.global_step}: {failed}")
            return
        self.failed_evaluations = 0
        if score > self.best_metric:
            self.best_metric = score
            self._save_checkpoint(best=True)
