"""Attention for graphics cards on which PyTorch has no version that saves memory.

On AMD cards of the RX 6000 series PyTorch computes the whole table of scores between all tokens at once and
keeps it for the way back. For 8,000 tokens that is several gigabytes. This version computes the same values a
block of rows at a time, and computes each block again on the way back.
"""

from __future__ import annotations

from typing import Any

NAME = "zion_chunked"
SCORES_PER_BLOCK = 2**22  # of one attention head


def attention(
    module: Any,
    query: Any,
    key: Any,
    value: Any,
    attention_mask: Any,
    dropout: float = 0.0,
    scaling: float | None = None,
    is_causal: bool | None = None,
    **options: Any,
) -> tuple[Any, None]:
    """Same arguments and results as ``sdpa_attention_forward`` in ``transformers``, without dropout."""
    import torch
    from torch.utils.checkpoint import checkpoint
    from transformers.integrations.sdpa_attention import repeat_kv, sdpa_attention_forward

    length, columns = query.shape[2], key.shape[2]
    rows = max(64, SCORES_PER_BLOCK // columns)
    if length <= rows or dropout or options.get("position_bias") is not None:
        return sdpa_attention_forward(
            module, query, key, value, attention_mask, dropout, scaling, is_causal=is_causal, **options
        )
    causal = attention_mask is None and (is_causal if is_causal is not None else getattr(module, "is_causal", True))
    groups = getattr(module, "num_key_value_groups", 1)
    key, value = repeat_kv(key, groups), repeat_kv(value, groups)
    scale = query.shape[-1] ** -0.5 if scaling is None else scaling

    def block(q: Any, k: Any, v: Any, mask: Any, first_row: int) -> Any:
        scores = ((q * scale) @ k.transpose(-1, -2)).float()
        hidden = None
        if causal:
            hidden = torch.ones(q.shape[2], k.shape[2], dtype=torch.bool, device=q.device).triu(first_row + 1)
        elif mask is not None:
            hidden = ~mask if mask.dtype == torch.bool else mask < -1e4
        if hidden is not None:
            scores = scores.masked_fill(hidden, torch.finfo(scores.dtype).min)
        weights = scores.softmax(dim=-1)
        if hidden is not None:
            weights = weights.masked_fill(hidden, 0.0)  # a row of padding sees nothing at all
        return weights.to(v.dtype) @ v

    out = []
    for first in range(0, length, rows):
        last = min(first + rows, length)
        seen = last if causal else columns
        mask = None if attention_mask is None else attention_mask.expand(-1, -1, length, -1)[:, :, first:last]
        parts = (query[:, :, first:last], key[:, :, :seen], value[:, :, :seen], mask, first)
        out.append(checkpoint(block, *parts, use_reentrant=False) if torch.is_grad_enabled() else block(*parts))
    return torch.cat(out, dim=2).transpose(1, 2).contiguous(), None


def needed() -> bool:
    """Whether the graphics card is one of those that this was written for."""
    import torch

    if not getattr(torch.version, "hip", None) or not torch.cuda.is_available():
        return False
    return str(getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")).startswith("gfx10")


def install(model: Any) -> None:
    """Let the language part of a Qwen3.5 model, or all of SAM 3.1, use this attention."""
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, sdpa_mask
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    ALL_ATTENTION_FUNCTIONS.register(NAME, attention)
    ALL_MASK_ATTENTION_FUNCTIONS.register(NAME, sdpa_mask)
    if model.config.model_type.startswith("sam3"):
        for part in model.modules():
            if hasattr(part, "config"):
                part.config._attn_implementation = NAME
    else:
        model.config.get_text_config()._attn_implementation = NAME
