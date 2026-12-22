"""Loss masks, clean-room dataset schemas, LoRA targets, rewards and MuJoCo GRPO hooks.

This package is intentionally light at import time: torch, transformers, unsloth,
trl and mujoco are imported lazily inside the functions/cells that need them, so
the base harness and unit tests work without heavy AI dependencies.
"""

from .contracts import (
    ALLOWED_THINK_MAX_CHARS,
    LABELS,
    LOSS_MASK_VERSION,
    VALID_LABELS,
    TrainingContractError,
    build_sft_sample,
    compute_message_loss_masks,
    is_guarded_short_think,
    normalize_label,
    tokenize_with_loss_mask,
    validate_sft_row,
)
from .lora import (
    LANGUAGE_TARGET_MODULES,
    LINEAR_ATTENTION_TARGET_HINTS,
    T4_LORA_CONFIG,
    T4_SMOKE_CONFIG,
    VISION_TARGET_HINTS,
    build_peft_kwargs,
    resolve_lora_targets,
)
from .rewards import (
    DEFAULT_REWARD_WEIGHTS,
    compute_grpo_group_advantages,
    compute_grpo_rewards,
)

__all__ = [
    "ALLOWED_THINK_MAX_CHARS",
    "LABELS",
    "LOSS_MASK_VERSION",
    "VALID_LABELS",
    "TrainingContractError",
    "build_sft_sample",
    "compute_message_loss_masks",
    "is_guarded_short_think",
    "normalize_label",
    "tokenize_with_loss_mask",
    "validate_sft_row",
    "LANGUAGE_TARGET_MODULES",
    "LINEAR_ATTENTION_TARGET_HINTS",
    "T4_LORA_CONFIG",
    "T4_SMOKE_CONFIG",
    "VISION_TARGET_HINTS",
    "build_peft_kwargs",
    "resolve_lora_targets",
    "DEFAULT_REWARD_WEIGHTS",
    "compute_grpo_group_advantages",
    "compute_grpo_rewards",
]
