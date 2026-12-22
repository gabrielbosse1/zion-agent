"""LoRA target resolution and T4 rank/alpha selection for VisionPsy2-850M.

Language/thinking/tool-calling adapters target the standard attention/MLP
projections plus Qwen3.5-style linear-attention/SSM projection modules when the
loaded model actually contains them.  Vision adapters target the multimodal
projector/merger and vision attention/MLP projections and can be disabled with
``include_vision=False`` when a GRPO inference backend rejects vision adapters.

T4 starting configuration (16 GB VRAM, QLoRA 4-bit via Unsloth):
    r = 16, lora_alpha = 16 (alpha == r), lora_dropout = 0.0,
    use_gradient_checkpointing = "unsloth".
``r = 32`` is a headroom option for short/vision-light runs; ``T4_SMOKE_CONFIG``
keeps r=16 and overrides steps/sequence/image resolution so OOMs surface early.
"""

from __future__ import annotations

from typing import Any, Iterable

LANGUAGE_TARGET_MODULES = (
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
)

# Qwen3.5 hybrid/linear-attention (gated delta / SSM) projection module leaves.
LINEAR_ATTENTION_TARGET_HINTS = (
    "in_proj_qkv", "in_proj_qkvz", "in_proj_qk", "in_proj_v",
    "in_proj_z", "in_proj_b", "in_proj_a", "in_proj_ba",
    "out_proj", "dt_proj", "conv1d",
)
_LINEAR_ATTN_PATH_HINTS = ("linear_attn", "linear_attention", "gated_delta", "ssm", "mamba", "mixer")

# Vision tower attention/MLP and multimodal projector/merger projections.
VISION_TARGET_HINTS = (
    "q_proj", "k_proj", "v_proj", "o_proj", "qkv", "proj",
    "fc1", "fc2", "gate_proj", "up_proj", "down_proj",
    "linear_1", "linear_2", "multi_modal_projector", "merger.mlp",
)
_VISION_PATH_HINTS = ("visual", "vision", "merger", "multi_modal_projector", "mm_projector")

T4_LORA_CONFIG: dict[str, Any] = {
    "r": 16,
    "lora_alpha": 16,
    "lora_dropout": 0.0,
    "use_gradient_checkpointing": "unsloth",
    "include_vision": True,
    "target_modules": None,  # resolved from the loaded model's named_modules()
    "random_state": 3407,
}

T4_SMOKE_CONFIG: dict[str, Any] = {
    **T4_LORA_CONFIG,
    "max_steps": 2,
    "max_seq_length": 512,
    "vision_max_pixels": 128 * 128,
    "per_device_train_batch_size": 1,
    "gradient_accumulation_steps": 1,
}


def _leaf(name: str) -> str:
    return name.rsplit(".", 1)[-1]


def _is_vision(name: str) -> bool:
    low = name.lower()
    return any(h in low for h in _VISION_PATH_HINTS)


def _is_linear_attention(name: str) -> bool:
    low = name.lower()
    return any(h in low for h in _LINEAR_ATTN_PATH_HINTS)


def resolve_lora_targets(module_names: Iterable[str], *, include_vision: bool = True,
                         train_linear_attention: bool = True) -> dict[str, Any]:
    """Resolve explicit module names to adapt from ``model.named_modules()``.

    Args:
        module_names: Iterable of dotted module names from the loaded model.
        include_vision: Include vision tower/projector/merger projections.
        train_linear_attention: Include Qwen3.5 linear-attention/SSM projections
            when present (only matched under linear-attention/SSM path hints).

    Returns:
        Dict with ``target_modules`` (exact dotted names for PEFT), grouped
        ``language`` / ``linear_attention`` / ``vision`` lists and counts.
        Empty vision list with ``include_vision=True`` means the model exposes
        no matching vision projection modules (reported honestly, not an error).
    """
    names = sorted({str(n) for n in module_names if str(n)})
    language: list[str] = []
    linear_attn: list[str] = []
    vision: list[str] = []
    for name in names:
        leaf = _leaf(name)
        low = name.lower()
        if _is_vision(name):
            if include_vision and (
                leaf in VISION_TARGET_HINTS
                or low.endswith(("merger.mlp.0", "merger.mlp.2", "multi_modal_projector.linear_1",
                                 "multi_modal_projector.linear_2"))
                or (leaf.startswith(("linear_", "fc", "proj", "q_proj", "k_proj", "v_proj", "o_proj"))
                    and leaf not in ("proj_drop",))
            ):
                # Skip obvious non-linear helper modules.
                if leaf in ("layer_norm", "rms_norm", "norm", "dropout", "embeddings", "patch_embed"):
                    continue
                vision.append(name)
            continue
        if leaf in LANGUAGE_TARGET_MODULES:
            language.append(name)
            continue
        if train_linear_attention and _is_linear_attention(name) and leaf in LINEAR_ATTENTION_TARGET_HINTS:
            linear_attn.append(name)
    targets = language + linear_attn + vision
    return {
        "target_modules": targets,
        "language": language,
        "linear_attention": linear_attn,
        "vision": vision,
        "counts": {
            "language": len(language),
            "linear_attention": len(linear_attn),
            "vision": len(vision),
            "total": len(targets),
        },
        "include_vision": bool(include_vision),
        "vision_adapters_enabled": bool(include_vision and vision),
    }


def build_peft_kwargs(module_names: Iterable[str], *, config: dict[str, Any] | None = None,
                      include_vision: bool | None = None,
                      train_linear_attention: bool = True) -> dict[str, Any]:
    """Return PEFT/Unsloth ``get_peft_model`` kwargs using resolved targets.

    Raises:
        ValueError: when no language/tool-calling projection modules resolve
            (refuses to silently train a randomly selected/empty adapter set).
    """
    cfg = dict(T4_LORA_CONFIG)
    if config:
        cfg.update(config)
    vision = bool(cfg.get("include_vision", True)) if include_vision is None else bool(include_vision)
    resolved = resolve_lora_targets(
        module_names, include_vision=vision, train_linear_attention=train_linear_attention)
    if not (resolved["language"] or resolved["linear_attention"]):
        raise ValueError(
            "No language/tool-calling target modules resolved from the loaded model. "
            "Inspect model.named_modules() before training (refusing an empty LoRA target set).")
    kwargs: dict[str, Any] = {
        "r": int(cfg["r"]),
        "lora_alpha": int(cfg["lora_alpha"]),
        "lora_dropout": float(cfg["lora_dropout"]),
        "target_modules": resolved["target_modules"] if resolved["target_modules"] else list(LANGUAGE_TARGET_MODULES),
        "use_gradient_checkpointing": cfg.get("use_gradient_checkpointing", "unsloth"),
        "random_state": int(cfg.get("random_state", 3407)),
        "bias": "none",
        "task_type": "CAUSAL_LM",
    }
    if "max_seq_length" in cfg:
        kwargs["max_seq_length"] = int(cfg["max_seq_length"])
    return {
        "peft_kwargs": kwargs,
        "resolved": resolved,
        "rank": int(cfg["r"]),
        "alpha": int(cfg["lora_alpha"]),
        "dropout": float(cfg["lora_dropout"]),
        "vision_adapters_enabled": resolved["vision_adapters_enabled"],
    }
