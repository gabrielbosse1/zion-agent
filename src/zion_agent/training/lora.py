"""Choose which modules of a Qwen3.5 model receive LoRA adapters.

Language adapters cover attention, MLP and the gated linear-attention projections. Vision
adapters cover the vision tower and the multimodal merger, and can be turned off.
"""

from __future__ import annotations

from typing import Any, Iterable

LANGUAGE_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

# Qwen3.5 hybrid/linear-attention (gated delta / SSM) projection module leaves.
LINEAR_ATTENTION_TARGET_HINTS = (
    "in_proj_qkv",
    "in_proj_qkvz",
    "in_proj_qk",
    "in_proj_v",
    "in_proj_z",
    "in_proj_b",
    "in_proj_a",
    "in_proj_ba",
    "out_proj",
    "dt_proj",
    "conv1d",
)
_LINEAR_ATTN_PATH_HINTS = ("linear_attn", "linear_attention", "gated_delta", "ssm", "mamba", "mixer")

# Vision tower attention/MLP and multimodal projector/merger projections.
VISION_TARGET_HINTS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "qkv",
    "proj",
    "fc1",
    "fc2",
    "gate_proj",
    "up_proj",
    "down_proj",
    "linear_1",
    "linear_2",
    "multi_modal_projector",
    "merger.mlp",
)
_VISION_PATH_HINTS = ("visual", "vision", "merger", "multi_modal_projector", "mm_projector")


def _leaf(name: str) -> str:
    return name.rsplit(".", 1)[-1]


def _is_vision(name: str) -> bool:
    low = name.lower()
    return any(h in low for h in _VISION_PATH_HINTS)


def _is_linear_attention(name: str) -> bool:
    low = name.lower()
    return any(h in low for h in _LINEAR_ATTN_PATH_HINTS)


def resolve_lora_targets(
    module_names: Iterable[str], *, include_vision: bool = True, train_linear_attention: bool = True
) -> dict[str, Any]:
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
                or low.endswith(
                    ("merger.mlp.0", "merger.mlp.2", "multi_modal_projector.linear_1", "multi_modal_projector.linear_2")
                )
                or (
                    leaf.startswith(("linear_", "fc", "proj", "q_proj", "k_proj", "v_proj", "o_proj"))
                    and leaf not in ("proj_drop",)
                )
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
