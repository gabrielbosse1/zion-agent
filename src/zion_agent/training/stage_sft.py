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

import math
import time
from typing import Any, Callable

from ..rng import derive_seed, python_random, seed_torch
from .checkpointing import CheckpointError
from .evaluation import (
    experiment_fingerprint,
    save_metrics,
    training_stability_metrics,
)
from .lora_adapter import trainable_parameters
from .qwen35_collator import Qwen35LossMaskedCollator
from .qwen35_model import LoadedQwen35, load_qwen35_model
from .settings import SFTConfig
from .sft_formatting import validate_sft_sample_basic
from .trainer_base import StageTrainer


class SFTTrainingError(Exception):
    """Structured SFT training failure."""

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}


def cosine_lr(step: int, *, total_steps: int, base_lr: float, warmup_steps: int = 0, min_ratio: float = 0.05) -> float:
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
        if key in (
            "input_ids",
            "attention_mask",
            "labels",
            "pixel_values",
            "image_grid_thw",
            "mm_token_type_ids",
            "token_type_ids",
            "pixel_attention_mask",
        ):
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
        if key in (
            "input_ids",
            "attention_mask",
            "labels",
            "pixel_values",
            "image_grid_thw",
            "mm_token_type_ids",
            "token_type_ids",
            "pixel_attention_mask",
        ):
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


class SFTTrainer(StageTrainer):
    """Resumable Qwen3.5 SFT trainer with exact loss masks."""

    stage = "sft"

    def __init__(
        self,
        config: SFTConfig | dict[str, Any],
        *,
        model_loader: Callable[..., LoadedQwen35] | None = None,
        **shared: Any,
    ):
        super().__init__(config if isinstance(config, SFTConfig) else SFTConfig(**config), **shared)
        self.model_loader = model_loader or load_qwen35_model
        self._order: list[int] = []
        self._cursor = 0

    def _extra_state(self) -> dict[str, Any]:
        return {"order": self._order, "cursor": self._cursor}

    def _load_extra_state(self, state: dict[str, Any]) -> None:
        if len(state["order"]) != len(self._order):
            raise CheckpointError(
                f"checkpoint was trained on {len(state['order'])} samples, this run has {len(self._order)}"
            )
        self._order, self._cursor = list(state["order"]), int(state["cursor"])

    def _next_indices(self, count: int) -> list[int]:
        """Take the next samples, reshuffling after every full pass over the data."""
        out: list[int] = []
        while len(out) < count:
            if self._cursor >= len(self._order):
                self.rng_streams["order"].shuffle(self._order)
                self._cursor = 0
            out.append(self._order[self._cursor])
            self._cursor += 1
        return out

    def _set_lr(self, step: int, total_steps: int, warmup_steps: int) -> float:
        lr = cosine_lr(step, total_steps=total_steps, base_lr=self.config.learning_rate, warmup_steps=warmup_steps)
        for group in self._optimizer.param_groups:
            group["lr"] = lr
        return lr

    def fit(
        self,
        samples: list[dict[str, Any]],
        *,
        model_id: str = "Qwen/Qwen3.5-0.8B",
        revision: str | None = None,
        local_files_only: bool = False,
    ) -> dict[str, Any]:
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
            raise SFTTrainingError(
                "invalid_samples",
                "SFT samples failed structural validation.",
                {"count": len(invalid), "first": invalid[:5]},
            )
        seed = int(self.config.seed)
        self.rng_streams = {"order": python_random(seed, "sft", "order")}
        self._order = list(range(len(samples)))
        self._cursor = len(samples)  # forces a shuffle before the first batch
        self.loaded = self.model_loader(
            model_id,
            revision,
            adapter_mode=self.config.adapter_mode,
            quantization=self.config.quantization,
            lora_rank=self.config.lora_rank,
            lora_alpha=self.config.lora_alpha,
            lora_dropout=self.config.lora_dropout,
            include_vision=self.config.include_vision,
            train_linear_attention=self.config.train_linear_attention,
            dtype=self.config.dtype,
            local_files_only=bool(local_files_only),
            gradient_checkpointing=bool(self.config.gradient_checkpointing),
            lora_seed=derive_seed(seed, "adapter_init"),
        )
        seed_torch(seed, "sft")
        model = self.loaded.model
        tokenizer = self.loaded.tokenizer
        processor = self.loaded.processor
        model.train()
        params = trainable_parameters(model)
        if not params:
            raise SFTTrainingError("no_trainable_parameters", "Loaded model has no trainable parameters.")
        self._optimizer = torch.optim.AdamW(
            params,
            lr=float(self.config.learning_rate),
            weight_decay=float(self.config.weight_decay),
            betas=(0.9, 0.95),
        )
        if self.config.resume_from:
            self._load_checkpoint(self.config.resume_from)

        collator = Qwen35LossMaskedCollator(
            processor,
            tokenizer=tokenizer,
            max_length=int(self.config.max_length),
            include_images=bool(self.config.include_images),
            base_dir=(self.config.image_base_dir or self.output_dir),
        )
        total_steps = int(self.config.max_steps)
        warmup_steps = int(round(total_steps * float(self.config.warmup_ratio)))
        batch_size = max(1, int(self.config.per_device_batch_size))
        accum = max(1, int(self.config.gradient_accumulation_steps))
        device = next(model.parameters()).device
        started = time.time()
        micro = 0
        self._optimizer.zero_grad(set_to_none=True)
        losses: list[float] = []
        lrs: list[float] = []
        grad_norms: list[float] = []
        entropy_values: list[float] = []

        while self.global_step < total_steps and not self.stopped_early:
            batch_samples = [samples[i] for i in self._next_indices(batch_size)]
            batch = collator(batch_samples)
            batch = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in batch.items() if k != "_unlocated"}
            loss, ent_tensor, _logits = _forward_loss(model, batch)
            usable = self._usable("loss", float(loss.detach()))
            if usable:
                (loss / accum).backward()
                losses.append(float(loss.detach()))
                micro += 1
                if micro % accum != 0:
                    continue
                grad_norm = float(torch.nn.utils.clip_grad_norm_(params, float(self.config.grad_clip)))
                usable = self._usable("gradient", grad_norm)
            else:
                micro = 0  # drop the whole group of accumulated batches
            self.global_step += 1
            lr = self._set_lr(self.global_step, total_steps, warmup_steps)
            if usable:
                self._optimizer.step()
                self.skipped_updates = 0
                grad_norms.append(grad_norm)
            self._optimizer.zero_grad(set_to_none=True)
            lrs.append(lr)
            if usable and ent_tensor is not None:
                try:
                    entropy_values.append(float(ent_tensor.cpu().item()))
                except Exception:
                    pass
            entry = {
                "step": self.global_step,
                "loss": round(sum(losses[-accum:]) / accum, 5) if usable else None,
                "lr": lr,
                "grad_norm": grad_norms[-1] if usable else None,
                "unlocated_targets": len(batch.get("_unlocated") or []),
                "elapsed_s": round(time.time() - started, 2),
            }
            self.history.append(entry)
            if self.global_step % max(1, int(self.config.log_every)) == 0:
                print(f"[SFT] step {self.global_step}/{total_steps} loss={entry['loss']} lr={lr:.2e}")
            if self.eval_cases and self.global_step % max(1, int(self.config.eval_every)) == 0:
                metrics = self._evaluate_text(self.config.max_eval_cases, self.config.eval_max_new_tokens)
                metrics["step"] = self.global_step
                metrics["training_stability"] = training_stability_metrics(
                    losses=losses, entropy_values=entropy_values, grad_norms=grad_norms, lr_values=lrs
                )
                self._apply_gate(entry, metrics, float(metrics.get("overall_accuracy", 0.0)))
            if self.global_step % max(1, int(self.config.save_every)) == 0 and self.global_step < total_steps:
                self._save_checkpoint()

        final_ckpt = self._finish()
        metrics_out = {
            "schema": "zion_agent.stage1_sft_result.v1",
            "config": self.config.to_dict(),
            "experiment_fingerprint": experiment_fingerprint(self.config.to_dict()),
            "model": self.loaded.summary(),
            "global_step": self.global_step,
            "samples": len(samples),
            "stopped_early": self.stopped_early,
            "stop_reason": self.stop_reason,
            "best_checkpoint": self.best_checkpoint,
            "best_metric": self.best_metric,
            "final_checkpoint": str(final_ckpt),
            "stability": training_stability_metrics(
                losses=losses, entropy_values=entropy_values, grad_norms=grad_norms, lr_values=lrs
            ),
            "history": self.history,
            "elapsed_s": round(time.time() - started, 2),
        }
        save_metrics(self.output_dir / "stage1_metrics.json", metrics_out)
        return metrics_out
