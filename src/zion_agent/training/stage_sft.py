"""Stage 1 SFT trainer for Qwen3.5 (LoRA/QLoRA/full fine-tuning).

Trains on compact decision-point samples built by
:mod:`zion_agent.training.sft_formatting` with the exact Qwen3.5 loss-masked
collator.  The trainer is dependency-light (torch + transformers only), supports
checkpoint/resume, cosine LR with warmup, gradient clipping, periodic held-out
evaluation and an automatic regression gate that restores the best checkpoint
and stops training when a metric deteriorates.

It never silently substitutes a fake trainer: missing torch/transformers or an
empty trainable sample set raises an explicit error.
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from .evaluation import (
    EvalCase,
    evaluate_suite,
    experiment_fingerprint,
    regression_gate,
    save_metrics,
    training_stability_metrics,
)
from .lora_adapter import adapter_state_dict, load_adapter_state_dict, trainable_parameters
from .qwen35_chat import build_qwen35_loss_mask, render_qwen35_chat
from .qwen35_collator import Qwen35LossMaskedCollator
from .qwen35_model import LoadedQwen35, ModelDependencyError, load_qwen35_model
from .sft_formatting import SFT_SAMPLE_SCHEMA, validate_sft_sample_basic


class SFTTrainingError(Exception):
    """Structured SFT training failure."""

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}


@dataclass
class SFTConfig:
    """Stage 1 hyperparameters (all overrideable from the notebook first cell)."""

    output_dir: str = "outputs/stage1_sft"
    max_steps: int = 100
    per_device_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    warmup_ratio: float = 0.05
    lr_scheduler: str = "cosine"
    max_length: int = 2048
    adapter_mode: str = "lora"  # lora | qlora | full
    adapter_backend: str = "internal"  # internal | peft
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_dropout: float = 0.05
    include_vision: bool = True
    train_linear_attention: bool = True
    quantization: str = "none"
    dtype: str = "auto"
    seed: int = 3407
    save_every: int = 25
    eval_every: int = 25
    log_every: int = 5
    resume_from: str = ""
    keep_best: bool = True
    regression_gate: bool = True
    regression_thresholds: dict[str, float] = field(default_factory=dict)
    max_eval_cases: int = 64
    eval_max_new_tokens: int = 64
    include_images: bool = False
    image_base_dir: str = ""
    gradient_checkpointing: bool = True
    auxiliary_ratio: float = 0.15
    variants_per_task: int = 2
    replay_stage1_weight: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def cosine_lr(step: int, *, total_steps: int, base_lr: float, warmup_steps: int = 0,
              min_ratio: float = 0.05) -> float:
    """Deterministic warmup + cosine decay schedule (step is 1-based)."""
    total = max(1, int(total_steps))
    s = max(1, int(step))
    if warmup_steps > 0 and s <= warmup_steps:
        return float(base_lr) * (s / float(warmup_steps))
    progress = min(1.0, max(0.0, (s - warmup_steps) / float(max(1, total - warmup_steps))))
    factor = min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(base_lr) * factor


def _forward_batch(model: Any, batch: dict[str, Any]) -> Any:
    """Run one model forward with only model-compatible batch tensors."""
    kwargs: dict[str, Any] = {}
    for key, value in batch.items():
        if key.startswith("_"):
            continue
        if key in ("input_ids", "attention_mask", "labels", "pixel_values", "image_grid_thw",
                   "mm_token_type_ids", "token_type_ids", "pixel_attention_mask"):
            kwargs[key] = value
    if "labels" not in kwargs:
        raise SFTTrainingError("missing_labels", "Collator batch has no labels tensor.")
    try:
        return model(**kwargs)
    except TypeError as exc:
        # Some processor versions include optional keys the text-only model rejects.
        for opt in ("mm_token_type_ids", "token_type_ids", "pixel_attention_mask"):
            if opt in kwargs:
                kwargs.pop(opt)
                try:
                    return model(**kwargs)
                except TypeError:
                    continue
        raise SFTTrainingError("forward_failed", f"Model forward rejected batch keys: {exc}") from exc


def _forward_loss(model: Any, batch: dict[str, Any]) -> tuple[Any, Any, Any]:
    """Compute SFT loss projecting lm_head only on trainable target positions.

    Qwen3.5's vocabulary is ~248k tokens, so materialising logits for every
    position and upcasting them to float32 for cross-entropy is both slow and
    memory-heavy (it OOMed an 8 GB GPU at ~1.1k tokens).  ``logits_to_keep``
    accepts a boolean mask and slices hidden states before the LM head; we use
    it to compute the exact masked-target cross entropy with a fraction of the
    logits memory.
    """
    kwargs: dict[str, Any] = {}
    for key, value in batch.items():
        if key.startswith("_"):
            continue
        if key in ("input_ids", "attention_mask", "labels", "pixel_values", "image_grid_thw",
                   "mm_token_type_ids", "token_type_ids", "pixel_attention_mask"):
            kwargs[key] = value
    if "labels" not in kwargs:
        raise SFTTrainingError("missing_labels", "Collator batch has no labels tensor.")
    labels = kwargs.pop("labels")
    if labels is None:
        raise SFTTrainingError("missing_labels", "Collator batch has no labels tensor.")
    try:
        import torch
        import torch.nn.functional as F
    except Exception as exc:  # pragma: no cover
        raise SFTTrainingError("torch_missing", "PyTorch is required for SFT training.") from exc
    valid = labels.ne(-100)
    target_mask = valid.clone()
    if target_mask.shape[1] > 0:
        target_mask[:, 0] = False
    if not bool(target_mask.any()):
        raise SFTTrainingError("no_target_tokens", "Batch contains no trainable target tokens.")
    keep = torch.zeros_like(valid, dtype=torch.bool)
    if keep.shape[1] > 1:
        keep[:, :-1] = target_mask[:, 1:]
    targets = labels[target_mask]
    try:
        out = model(**kwargs, logits_to_keep=keep)
        logits = getattr(out, "logits", None)
        if logits is None or logits.ndim != 2 or logits.shape[0] != targets.shape[0]:
            raise TypeError("logits_to_keep boolean mask not supported by this model forward")
        loss = F.cross_entropy(logits.float(), targets, reduction="mean")
        entropy = None
        try:
            sel = logits[: min(16, logits.shape[0])].float()
            logp = torch.log_softmax(sel, dim=-1)
            entropy = -(logp.exp() * logp).sum(dim=-1).mean().detach()
        except Exception:
            entropy = None
        return loss, entropy, logits
    except (TypeError, ValueError):
        # Fallback for models/wrappers that do not support boolean logits_to_keep.
        kwargs["labels"] = labels
        out = model(**kwargs)
        loss = getattr(out, "loss", None)
        if loss is None:
            raise SFTTrainingError("missing_loss", "Model forward returned no loss.")
        entropy = None
        try:
            logits = out.logits
            probs = torch.softmax(logits[:, :-1, :].float(), dim=-1)
            entropy = -(probs * torch.log(probs.clamp_min(1e-9))).sum(dim=-1).mean().detach()
        except Exception:
            entropy = None
        return loss, entropy, getattr(out, "logits", None)


def _decode_sample_target(tokenizer: Any, sample: dict[str, Any], max_chars: int = 500) -> str:
    msgs = sample.get("messages") or []
    assistant = [m for m in msgs if str(m.get("role")) == "assistant"]
    if not assistant:
        return ""
    text = str(assistant[-1].get("content") or "")
    return text[:max_chars]


def _eval_with_real_model(
    loaded: LoadedQwen35,
    cases: list[EvalCase],
    *,
    max_new_tokens: int = 64,
    max_cases: int | None = None,
) -> dict[str, Any]:
    from .evaluation import make_qwen35_generate_fn

    gen = make_qwen35_generate_fn(loaded, max_new_tokens=max_new_tokens, temperature=0.0)
    return evaluate_suite(cases, gen, max_cases=max_cases)


class SFTTrainer:
    """Manual, resumable Qwen3.5 SFT trainer with exact loss masks."""

    def __init__(self, config: SFTConfig | dict[str, Any], *,
                 model_loader: Callable[..., LoadedQwen35] | None = None,
                 eval_cases: list[EvalCase] | None = None,
                 baseline_metrics: dict[str, Any] | None = None,
                 eval_fn: Callable[[LoadedQwen35, list[EvalCase], int | None], dict[str, Any]] | None = None):
        self.config = config if isinstance(config, SFTConfig) else SFTConfig(**dict(config))
        self.model_loader = model_loader or load_qwen35_model
        self.eval_cases = list(eval_cases or [])
        self.baseline_metrics = dict(baseline_metrics or {})
        self.eval_fn = eval_fn or (lambda loaded, cases, max_cases: _eval_with_real_model(
            loaded, cases, max_new_tokens=self.config.eval_max_new_tokens, max_cases=max_cases))
        self.output_dir = Path(self.config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.history: list[dict[str, Any]] = []
        self.best_metric = -1.0
        self.loaded: LoadedQwen35 | None = None
        self.global_step = 0
        self.stopped_early = False
        self.stop_reason = ""
        self.restored_checkpoint = ""
        self._optimizer: Any = None
        self._resume_checkpoint = ""

    def _save_checkpoint(self, name: str, *, best: bool = False) -> Path:
        ckpt = self.output_dir / "checkpoints" / name
        ckpt.mkdir(parents=True, exist_ok=True)
        state: dict[str, Any] = {
            "global_step": self.global_step,
            "config": self.config.to_dict(),
            "history": self.history[-50:],
            "best_metric": self.best_metric,
        }
        if self.loaded is not None:
            adapter = adapter_state_dict(self.loaded.model)
            if adapter:
                import torch
                torch.save(adapter, ckpt / "adapter_state.pt")
                state["adapter_state"] = "adapter_state.pt"
            else:
                # Full fine-tuning: save all model weights via transformers.
                self.loaded.model.save_pretrained(str(ckpt / "model"))
                state["model_state"] = "model"
            try:
                self.loaded.processor.save_pretrained(str(ckpt / "processor"))
            except Exception:
                try:
                    self.loaded.tokenizer.save_pretrained(str(ckpt / "processor"))
                except Exception:
                    pass
        if self._optimizer is not None:
            import torch
            torch.save(self._optimizer.state_dict(), ckpt / "optimizer.pt")
            state["optimizer_state"] = "optimizer.pt"
        (ckpt / "trainer_state.json").write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")
        if best:
            (self.output_dir / "best_checkpoint.txt").write_text(str(ckpt), encoding="utf-8")
        return ckpt

    def _load_checkpoint(self, path: str | Path) -> None:
        ckpt = Path(path)
        state_path = ckpt / "trainer_state.json"
        if not state_path.is_file():
            raise SFTTrainingError("checkpoint_missing", f"No trainer_state.json in {ckpt}")
        state = json.loads(state_path.read_text(encoding="utf-8"))
        self.global_step = int(state.get("global_step", 0))
        self.best_metric = float(state.get("best_metric", -1.0))
        self.history = list(state.get("history") or [])
        if self.loaded is not None and (ckpt / "adapter_state.pt").is_file():
            import torch
            ad = torch.load(ckpt / "adapter_state.pt", map_location="cpu", weights_only=False)
            n = load_adapter_state_dict(self.loaded.model, ad)
            if n == 0:
                raise SFTTrainingError("adapter_restore_failed", "Checkpoint adapter state matched no modules.")
        if (ckpt / "optimizer.pt").is_file() and self._optimizer is not None:
            import torch
            self._optimizer.load_state_dict(torch.load(ckpt / "optimizer.pt", map_location="cpu",
                                                       weights_only=False))

    def _set_lr(self, step: int, total_steps: int, warmup_steps: int) -> float:
        lr = cosine_lr(step, total_steps=total_steps, base_lr=self.config.learning_rate,
                       warmup_steps=warmup_steps)
        for group in self._optimizer.param_groups:
            group["lr"] = lr
        return lr

    def fit(self, samples: list[dict[str, Any]], *,
            model_id: str = "Qwen/Qwen3.5-0.8B",
            revision: str | None = None,
            local_files_only: bool = False) -> dict[str, Any]:
        """Run SFT on compact samples; returns metrics, checkpoints and history."""
        try:
            import torch
        except Exception as exc:
            raise SFTTrainingError("torch_missing", "PyTorch is required for SFT training.") from exc
        if not samples:
            raise SFTTrainingError("empty_dataset", "No SFT samples supplied.")
        invalid = []
        for i, s in enumerate(samples):
            errs = validate_sft_sample_basic(s)
            if errs:
                invalid.append({"index": i, "sample_id": s.get("sample_id"), "errors": errs})
        if invalid:
            raise SFTTrainingError("invalid_samples", "SFT samples failed structural validation.",
                                   {"count": len(invalid), "first": invalid[:5]})
        torch.manual_seed(int(self.config.seed))
        random.seed(int(self.config.seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(self.config.seed))

        self.loaded = self.model_loader(
            model_id, revision,
            adapter_mode=self.config.adapter_mode,
            quantization=self.config.quantization,
            adapter_backend=self.config.adapter_backend,
            lora_rank=self.config.lora_rank,
            lora_alpha=self.config.lora_alpha,
            lora_dropout=self.config.lora_dropout,
            include_vision=self.config.include_vision,
            train_linear_attention=self.config.train_linear_attention,
            dtype=self.config.dtype,
            local_files_only=bool(local_files_only),
            gradient_checkpointing=bool(self.config.gradient_checkpointing),
            lora_seed=int(self.config.seed),
        )
        model = self.loaded.model
        tokenizer = self.loaded.tokenizer
        processor = self.loaded.processor
        model.train()
        params = trainable_parameters(model)
        if not params:
            raise SFTTrainingError("no_trainable_parameters", "Loaded model has no trainable parameters.")
        self._optimizer = torch.optim.AdamW(
            params, lr=float(self.config.learning_rate),
            weight_decay=float(self.config.weight_decay), betas=(0.9, 0.95),
        )
        self._resume_checkpoint = str(self.config.resume_from or "")
        if self._resume_checkpoint:
            self._load_checkpoint(self._resume_checkpoint)

        collator = Qwen35LossMaskedCollator(
            processor, tokenizer=tokenizer, max_length=int(self.config.max_length),
            include_images=bool(self.config.include_images),
            base_dir=(self.config.image_base_dir or self.output_dir),
        )
        total_steps = int(self.config.max_steps)
        warmup_steps = int(round(total_steps * float(self.config.warmup_ratio)))
        batch_size = max(1, int(self.config.per_device_batch_size))
        accum = max(1, int(self.config.gradient_accumulation_steps))
        device = next(model.parameters()).device
        started = time.time()
        rng = random.Random(int(self.config.seed))
        order = list(range(len(samples)))
        cursor = 0
        micro = 0
        self._optimizer.zero_grad(set_to_none=True)
        losses: list[float] = []
        lrs: list[float] = []
        grad_norms: list[float] = []
        entropy_values: list[float] = []

        while self.global_step < total_steps and not self.stopped_early:
            if cursor >= len(order):
                rng.shuffle(order)
                cursor = 0
            idxs = [order[(cursor + j) % len(order)] for j in range(batch_size)]
            cursor += batch_size
            batch_samples = [samples[i] for i in idxs]
            batch = collator(batch_samples)
            batch = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in batch.items() if k != "_unlocated"}
            loss, ent_tensor, _logits = _forward_loss(model, batch)
            if loss is None or not torch.isfinite(loss):
                raise SFTTrainingError("non_finite_loss", f"Non-finite SFT loss at step {self.global_step}.")
            (loss / accum).backward()
            losses.append(float(loss.detach().cpu().item()))
            micro += 1
            if micro % accum != 0:
                continue
            grad_norm = torch.nn.utils.clip_grad_norm_(params, float(self.config.grad_clip))
            self.global_step += 1
            lr = self._set_lr(self.global_step, total_steps, warmup_steps)
            self._optimizer.step()
            self._optimizer.zero_grad(set_to_none=True)
            lrs.append(lr)
            grad_norms.append(float(grad_norm.detach().cpu().item() if hasattr(grad_norm, "detach") else grad_norm))
            if ent_tensor is not None:
                try:
                    entropy_values.append(float(ent_tensor.cpu().item()))
                except Exception:
                    pass
            entry = {
                "step": self.global_step,
                "loss": round(sum(losses[-accum:]) / max(1, len(losses[-accum:])), 5),
                "lr": lr,
                "grad_norm": grad_norms[-1],
                "unlocated_targets": len(batch.get("_unlocated") or []),
                "elapsed_s": round(time.time() - started, 2),
            }
            self.history.append(entry)
            if self.global_step % max(1, int(self.config.log_every)) == 0:
                print(f"[SFT] step {self.global_step}/{total_steps} loss={entry['loss']} lr={lr:.2e}")
            if self.global_step % max(1, int(self.config.save_every)) == 0:
                self._save_checkpoint(f"step_{self.global_step:06d}")
            if self.eval_cases and self.global_step % max(1, int(self.config.eval_every)) == 0:
                model.eval()
                gc_was = bool(getattr(model, "is_gradient_checkpointing", False))
                if gc_was:
                    try:
                        model.gradient_checkpointing_disable()
                        if hasattr(model, "config"):
                            model.config.use_cache = True
                    except Exception:
                        pass
                try:
                    with torch.no_grad():
                        metrics = self.eval_fn(self.loaded, self.eval_cases, self.config.max_eval_cases)
                finally:
                    if gc_was:
                        try:
                            model.gradient_checkpointing_enable()
                            if hasattr(model, "config"):
                                model.config.use_cache = False
                        except Exception:
                            pass
                model.train()
                metrics["step"] = self.global_step
                metrics["training_stability"] = training_stability_metrics(
                    losses=losses, entropy_values=entropy_values, grad_norms=grad_norms, lr_values=lrs)
                score = float(metrics.get("overall_accuracy", 0.0))
                if score > self.best_metric:
                    self.best_metric = score
                    self._save_checkpoint(f"best_step_{self.global_step:06d}", best=True)
                gate = regression_gate(self.baseline_metrics, metrics,
                                       thresholds=self.config.regression_thresholds) if (
                    self.config.regression_gate and self.baseline_metrics) else {"ok": True, "regressions": []}
                entry["eval"] = {k: v for k, v in metrics.items() if k not in ("per_case", "simulation")}
                entry["regression_gate"] = gate
                if not gate.get("ok"):
                    self.stopped_early = True
                    self.stop_reason = "regression_gate"
                    best_path = self.output_dir / "best_checkpoint.txt"
                    if best_path.is_file():
                        ckpt_path = Path(best_path.read_text(encoding="utf-8").strip())
                        try:
                            self._load_checkpoint(ckpt_path)
                            self.restored_checkpoint = str(ckpt_path)
                        except Exception as exc:
                            self.restored_checkpoint = f"restore_failed:{exc}"
                    print(f"[SFT] regression gate triggered at step {self.global_step}: {gate['regressions']}")

        final_ckpt = self._save_checkpoint(f"step_{self.global_step:06d}")
        if self.global_step >= total_steps:
            self._save_checkpoint("final")
        metrics_out = {
            "schema": "zion_agent.stage1_sft_result.v1",
            "config": self.config.to_dict(),
            "experiment_fingerprint": experiment_fingerprint(self.config.to_dict()),
            "model": self.loaded.summary(),
            "global_step": self.global_step,
            "samples": len(samples),
            "stopped_early": self.stopped_early,
            "stop_reason": self.stop_reason,
            "restored_checkpoint": self.restored_checkpoint,
            "best_metric": self.best_metric,
            "final_checkpoint": str(final_ckpt),
            "stability": training_stability_metrics(
                losses=losses, entropy_values=entropy_values, grad_norms=grad_norms, lr_values=lrs),
            "history": self.history,
            "elapsed_s": round(time.time() - started, 2),
        }
        save_metrics(self.output_dir / "stage1_metrics.json", metrics_out)
        return metrics_out
