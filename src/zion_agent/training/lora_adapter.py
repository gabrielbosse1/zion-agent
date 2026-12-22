"""Internal LoRA adapter implementation for Qwen3.5 hybrid/VLM modules.

The pipeline can use this dependency-free implementation (exact target-module
selection from :func:`zion_agent.training.lora.resolve_lora_targets`) so that
Qwen3.5's Gated DeltaNet ``in_proj_*``/``out_proj``, full-attention, MLP and
vision projections are adapted without assuming an external PEFT/Unsloth
version.  Optional PEFT is supported separately by the loader; missing
dependencies fail explicitly rather than silently falling back.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable

from .lora import build_peft_kwargs, resolve_lora_targets


class AdapterError(Exception):
    """Structured adapter error with a machine-readable code."""

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}


def _torch():
    try:
        import torch
        import torch.nn as nn
    except Exception as exc:  # pragma: no cover
        raise AdapterError("torch_missing", "PyTorch is required for LoRA adapters (pip install torch).") from exc
    return torch, nn


class LoRALinear:
    """Factory returning a torch.nn.Module wrapper (imports torch lazily)."""

    def __new__(cls, base_layer: Any, r: int, alpha: float, dropout: float, seed: int = 3407):
        torch, nn = _torch()

        class _LoRALinear(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.base_layer = base_layer
                for p in self.base_layer.parameters():
                    p.requires_grad = False
                self.in_features = int(base_layer.in_features)
                self.out_features = int(base_layer.out_features)
                self.r = int(r)
                self.alpha = float(alpha)
                self.scaling = float(alpha) / float(max(1, int(r)))
                base_device = base_layer.weight.device
                # Keep adapter master weights in float32 on the base layer's device;
                # forward/merge cast the low-rank delta to the activation/weight dtype.
                # This avoids CPU/CUDA mismatch with device_map='auto' and fp16/bf16
                # training instability on T4.
                gen = torch.Generator(device="cpu").manual_seed(int(seed))
                init_a = torch.empty(self.r, self.in_features, dtype=torch.float32)
                bound = 1.0 / math.sqrt(max(1, self.in_features))
                with torch.no_grad():
                    init_a.uniform_(-bound, bound, generator=gen)
                self.lora_A = nn.Parameter(init_a.to(device=base_device))
                self.lora_B = nn.Parameter(torch.zeros(self.out_features, self.r, dtype=torch.float32,
                                                       device=base_device))
                self.lora_dropout = nn.Dropout(float(dropout)) if dropout and float(dropout) > 0 else nn.Identity()
                self.merged = False

            @property
            def weight(self):
                return self.base_layer.weight

            @property
            def bias(self):
                return self.base_layer.bias

            def forward(self, x):
                out = self.base_layer(x)
                if self.merged:
                    return out
                delta = (self.lora_B @ self.lora_A).to(device=out.device, dtype=out.dtype)
                return out + (self.lora_dropout(x).to(device=delta.device, dtype=delta.dtype) @ delta.T) * self.scaling

            def merge(self) -> None:
                if self.merged:
                    return
                with torch.no_grad():
                    w = self.base_layer.weight
                    delta = (self.lora_B @ self.lora_A).to(device=w.device, dtype=w.dtype)
                    w.add_(delta * self.scaling)
                self.merged = True

            def unmerge(self) -> None:
                if not self.merged:
                    return
                with torch.no_grad():
                    w = self.base_layer.weight
                    delta = (self.lora_B @ self.lora_A).to(device=w.device, dtype=w.dtype)
                    w.sub_(delta * self.scaling)
                self.merged = False

        return _LoRALinear()


@dataclass
class LoRAReport:
    rank: int
    alpha: float
    dropout: float
    target_count: int
    adapted_modules: list[str]
    skipped_modules: list[str]
    trainable_parameters: int
    total_parameters: int
    include_vision: bool
    backend: str = "internal"

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank, "alpha": self.alpha, "dropout": self.dropout,
            "target_count": self.target_count, "adapted_modules": list(self.adapted_modules),
            "skipped_modules": list(self.skipped_modules),
            "trainable_parameters": int(self.trainable_parameters),
            "total_parameters": int(self.total_parameters),
            "trainable_fraction": round(self.trainable_parameters / max(1, self.total_parameters), 6),
            "include_vision": bool(self.include_vision), "backend": self.backend,
        }


def _set_submodule(root: Any, dotted: str, new_module: Any) -> None:
    parts = dotted.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_module)


def _get_submodule(root: Any, dotted: str) -> Any:
    cur = root
    for p in dotted.split("."):
        cur = getattr(cur, p)
    return cur


def freeze_all(model: Any) -> None:
    for p in model.parameters():
        p.requires_grad = False


def unfreeze_all(model: Any) -> None:
    for p in model.parameters():
        p.requires_grad = True


def inject_lora(
    model: Any,
    *,
    rank: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.05,
    include_vision: bool = True,
    train_linear_attention: bool = True,
    target_modules: Iterable[str] | None = None,
    seed: int = 3407,
    adapter_name: str = "default",
) -> tuple[Any, LoRAReport]:
    """Freeze base weights and inject LoRA adapters into selected ``nn.Linear`` modules."""
    torch, nn = _torch()
    if hasattr(model, "get_peft_model") or any("lora_A" in n for n, _ in model.named_parameters()):
        raise AdapterError("adapter_already_present", "Model already has LoRA/PEFT adapters injected.")
    module_names = [n for n, _ in model.named_modules()]
    if target_modules is None:
        resolved = resolve_lora_targets(module_names, include_vision=include_vision,
                                        train_linear_attention=train_linear_attention)
        names = list(resolved["target_modules"])
    else:
        names = [str(n) for n in target_modules]
    freeze_all(model)
    adapted: list[str] = []
    skipped: list[str] = []
    for idx, name in enumerate(names):
        try:
            mod = _get_submodule(model, name)
        except Exception:
            skipped.append(name)
            continue
        if not isinstance(mod, nn.Linear):
            # Conv1d and other custom projections are left frozen; reported explicitly.
            skipped.append(name)
            continue
        wrapper = LoRALinear(mod, r=int(rank), alpha=float(alpha), dropout=float(dropout), seed=int(seed) + idx)
        _set_submodule(model, name, wrapper)
        adapted.append(name)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    if trainable <= 0 or not adapted:
        raise AdapterError("empty_lora_targets", "No nn.Linear target modules were adapted.",
                           {"requested": names[:20], "skipped": skipped[:20]})
    report = LoRAReport(
        rank=int(rank), alpha=float(alpha), dropout=float(dropout),
        target_count=len(names), adapted_modules=adapted, skipped_modules=skipped,
        trainable_parameters=int(trainable), total_parameters=int(total),
        include_vision=bool(include_vision),
    )
    return model, report


def lora_modules(model: Any) -> list[tuple[str, Any]]:
    out = []
    for name, mod in model.named_modules():
        if hasattr(mod, "lora_A") and hasattr(mod, "lora_B"):
            out.append((name, mod))
    return out


def adapter_state_dict(model: Any) -> dict[str, Any]:
    """Return only trainable LoRA tensors (detached CPU clones)."""
    out: dict[str, Any] = {}
    for name, mod in lora_modules(model):
        out[f"{name}.lora_A"] = mod.lora_A.detach().cpu().clone()
        out[f"{name}.lora_B"] = mod.lora_B.detach().cpu().clone()
    return out


def load_adapter_state_dict(model: Any, state: dict[str, Any]) -> int:
    loaded = 0
    for name, mod in lora_modules(model):
        ka, kb = f"{name}.lora_A", f"{name}.lora_B"
        if ka in state and kb in state:
            with _torch()[0].no_grad():
                mod.lora_A.copy_(state[ka].to(mod.lora_A.device, dtype=mod.lora_A.dtype))
                mod.lora_B.copy_(state[kb].to(mod.lora_B.device, dtype=mod.lora_B.dtype))
            loaded += 1
    return loaded


def merge_lora(model: Any) -> None:
    for _, mod in lora_modules(model):
        mod.merge()


def unmerge_lora(model: Any) -> None:
    for _, mod in lora_modules(model):
        mod.unmerge()


def trainable_parameters(model: Any) -> list[Any]:
    return [p for p in model.parameters() if p.requires_grad]


def count_trainable(model: Any) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


class ReferenceAdapter:
    """Frozen reference policy for KL control using an adapter state snapshot.

    Stores the reference LoRA tensors and can temporarily swap them into the
    model to compute reference log-probabilities without keeping a second 0.8B
    model copy in GPU memory.  Always restores the live policy state afterwards.
    """

    def __init__(self, model: Any):
        self.model = model
        self.state = adapter_state_dict(model)
        if not self.state:
            raise AdapterError("no_adapter_for_reference",
                               "ReferenceAdapter requires an internal LoRA adapter; "
                               "full fine-tuning needs an explicit reference model copy.")

    def swap_in(self) -> dict[str, Any]:
        live = adapter_state_dict(self.model)
        load_adapter_state_dict(self.model, self.state)
        return live

    def swap_out(self, live: dict[str, Any]) -> None:
        load_adapter_state_dict(self.model, live)

    def update_from_model(self) -> None:
        self.state = adapter_state_dict(self.model)


def adapter_config_from_stage(stage_cfg: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize stage LoRA configuration using ``lora.py``."""
    include_vision = bool(stage_cfg.get("include_vision", True))
    train_linear_attention = bool(stage_cfg.get("train_linear_attention", True))
    return {
        "rank": int(stage_cfg.get("rank", 16)),
        "alpha": float(stage_cfg.get("alpha", 32)),
        "dropout": float(stage_cfg.get("dropout", 0.05)),
        "include_vision": include_vision,
        "train_linear_attention": train_linear_attention,
        "weight_decay": float(stage_cfg.get("weight_decay", 0.01)),
        "learning_rate": float(stage_cfg.get("learning_rate", 2e-4)),
        "grad_clip": float(stage_cfg.get("grad_clip", 1.0)),
    }
