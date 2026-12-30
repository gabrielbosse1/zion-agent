"""Stage 1 SFT trainer for Qwen3.5 (LoRA/QLoRA/full fine-tuning).

Trains on production-matched decision-point samples built by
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
from pathlib import Path
from typing import Any, Callable

from ..rng import derive_seed, python_random, seed_torch
from .checkpointing import CheckpointError, verify
from .evaluation import (
    experiment_fingerprint,
    save_metrics,
    training_stability_metrics,
)
from .lora_adapter import trainable_parameters
from .qwen35_collator import Qwen35LossMaskedCollator, SequenceTooLongError
from .qwen35_model import LoadedQwen35, load_qwen35_model
from .settings import SFTConfig
from .sft_formatting import validate_sft_sample_basic
from .trainer_base import StageTrainer, is_oom_error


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


LOSS_CHUNK = 64


def _forward_loss(model: Any, batch: dict[str, Any]) -> tuple[Any, Any, Any]:
    """Exact cross entropy of the target tokens, and a sample of the entropy.

    Qwen3.5's vocabulary has about 248k tokens: the scores of one long trajectory's 2,000 target
    tokens alone take 2 GB, and several times that with gradients. The backbone therefore runs
    once, and the scores are computed for :data:`LOSS_CHUNK` targets at a time and dropped again.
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
    loss_weight = batch.get("loss_weight")
    try:
        import torch
        import torch.nn.functional as F
        from torch.utils.checkpoint import checkpoint
    except Exception as exc:  # pragma: no cover
        raise SFTTrainingError("torch_missing", "PyTorch is required for SFT training.") from exc
    valid = labels.ne(-100)
    target_mask = valid.clone()
    if target_mask.shape[1] > 0:
        target_mask[:, 0] = False
    if not bool(target_mask.any()):
        raise SFTTrainingError("no_target_tokens", "Batch contains no trainable target tokens.")
    keep = torch.zeros_like(valid, dtype=torch.bool)
    keep[:, :-1] = target_mask[:, 1:]
    targets = labels[target_mask]
    weights = loss_weight[target_mask].float() if loss_weight is not None else None
    try:
        backbone = model.model(**kwargs)
    except TypeError as exc:
        for opt in ("mm_token_type_ids", "token_type_ids", "pixel_attention_mask"):
            if opt not in kwargs:
                continue
            kwargs.pop(opt)
            try:
                backbone = model.model(**kwargs)
                break
            except TypeError:
                continue
        else:
            raise SFTTrainingError("forward_failed", f"Model forward rejected batch keys: {exc}") from exc
    hidden = backbone.last_hidden_state[keep]

    def chunk_loss(part: Any, wanted: Any) -> Any:
        return F.cross_entropy(model.lm_head(part).float(), wanted, reduction="none")

    total = hidden.new_zeros((), dtype=torch.float32)
    chunks_w = weights.split(LOSS_CHUNK) if weights is not None else None
    for index, (part, wanted) in enumerate(zip(hidden.split(LOSS_CHUNK), targets.split(LOSS_CHUNK), strict=True)):
        per_token = checkpoint(chunk_loss, part, wanted, use_reentrant=False)
        if chunks_w is not None:
            per_token = per_token * chunks_w[index]
        total = total + per_token.sum()
    denominator = weights.sum() if weights is not None and float(weights.sum()) > 0 else float(len(targets))
    with torch.no_grad():
        logp = torch.log_softmax(model.lm_head(hidden[:16]).float(), dim=-1)
        entropy = -(logp.exp() * logp).sum(dim=-1).mean()
    return total / denominator, entropy, None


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
        self.left_out: dict[str, str] = {}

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
                self.epoch += 1
            out.append(self._order[self._cursor])
            self._cursor += 1
        return out

    def _next_batch(self, samples: list[dict[str, Any]], collator: Any, size: int) -> dict[str, Any]:
        """The next batch to learn from. Samples that are too long or have no target are left out."""
        for _ in range(len(samples)):
            chosen = [samples[i] for i in self._next_indices(size)]
            try:
                batch = collator(chosen)
                if bool(batch["labels"][:, 1:].ne(-100).any()):
                    return batch
                problem = "it has no target tokens"
            except SequenceTooLongError as exc:
                problem = str(exc)
            name = ", ".join(str(s.get("sample_id")) for s in chosen)
            if name not in self.left_out:
                self.left_out[name] = problem
                print(f"[SFT] WARNING: {name} left out: {problem}")
        raise SFTTrainingError("no_usable_samples", "No sample can be trained on.", {"left_out": self.left_out})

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
        existing_adapter_state: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run SFT on production-matched samples; returns metrics, checkpoints and history."""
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
        loader_kwargs: dict[str, Any] = {
            "adapter_mode": self.config.adapter_mode,
            "quantization": self.config.quantization,
            "lora_rank": self.config.lora_rank,
            "lora_alpha": self.config.lora_alpha,
            "lora_dropout": self.config.lora_dropout,
            "include_vision": self.config.include_vision,
            "train_linear_attention": self.config.train_linear_attention,
            "dtype": self.config.dtype,
            "local_files_only": bool(local_files_only),
            "gradient_checkpointing": bool(self.config.gradient_checkpointing),
            "lora_seed": derive_seed(seed, "adapter_init"),
        }
        if existing_adapter_state is not None:
            loader_kwargs["existing_adapter_state"] = existing_adapter_state
        self.loaded = self.model_loader(model_id, revision, **loader_kwargs)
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
        self._start_loss_scaling()
        if self.config.resume_from:
            self._load_checkpoint(self.config.resume_from)
        elif self.config.start_weights:
            verify(Path(self.config.start_weights))
            self._load_weights(Path(self.config.start_weights))
            print(f"[{self.stage}] a new run that starts from the weights in {self.config.start_weights}")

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

        norm: float | None = None
        while self.global_step < total_steps and not self.stopped_early:
            batch = self._next_batch(samples, collator, batch_size)
            if self.global_step == 0 and self.left_out:
                frac = len(self.left_out) / max(1, len(self.left_out) + len(samples))
                if frac > 0.05:
                    print(
                        f"[SFT] WARNING: {len(self.left_out)} of {len(self.left_out) + len(samples)} rows "
                        f"({frac:.1%}) were left out (over budget / unusable); see 'left_out' in stage1_metrics.json."
                    )
            unlocated = len(batch.pop("_unlocated"))
            batch = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in batch.items()}
            ent_tensor, out_of_memory = None, False
            try:
                loss, ent_tensor, _logits = _forward_loss(model, batch)
                value = float(loss.detach())
                usable = self._usable("loss", value)
                if usable:
                    self._scaler.scale(loss / accum).backward()
            except Exception as exc:
                if not is_oom_error(exc):
                    raise
                usable, out_of_memory = False, True
            loss = _logits = None
            if out_of_memory:
                tokens = int(batch["input_ids"].numel())
                batch = {}
                self._out_of_memory(f"a sample of {tokens} tokens")
            if usable:
                losses.append(value)
                micro += 1
                if micro % accum != 0:
                    continue
                norm = self._clip_gradients(params)
                usable = norm is not None
            else:
                micro = 0  # drop the whole group of accumulated batches
            self.global_step += 1
            lr = self._set_lr(self.global_step, total_steps, warmup_steps)
            if usable and norm is not None:
                self._apply_gradients()
                grad_norms.append(norm)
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
                "unlocated_targets": unlocated,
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
                self._save_on_the_way()

        final_ckpt = self._finish()
        metrics_out = {
            "schema": "zion_agent.stage1_sft_result.v1",
            "config": self.config.to_dict(),
            "experiment_fingerprint": experiment_fingerprint(self.config.to_dict()),
            "model": self.loaded.summary(),
            "global_step": self.global_step,
            "samples": len(samples),
            "left_out": self.left_out,
            "left_out_rows": len(self.left_out),
            "left_out_frac": round(len(self.left_out) / max(1, len(self.left_out) + len(samples)), 4),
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
