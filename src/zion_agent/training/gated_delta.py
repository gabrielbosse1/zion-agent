"""A linear-time gated delta rule for training Qwen3.5 on long sequences.

The version in ``transformers`` writes the result of every chunk into one big tensor and reads its
inputs by index. PyTorch then touches a whole tensor per chunk on the way back, so the time of a
training step grows with the square of the length. This version computes the same values. Only the
recurrent state goes from chunk to chunk; everything else is one matrix product over all chunks.
"""

from __future__ import annotations

from typing import Any

SEGMENT = 1024  # tokens; a multiple of the chunk size


def chunk_gated_delta_rule(
    query: Any,
    key: Any,
    value: Any,
    g: Any,
    beta: Any,
    chunk_size: int = 64,
    initial_state: Any = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    **_: Any,
) -> tuple[Any, Any]:
    """Same arguments and results as ``torch_chunk_gated_delta_rule`` in ``transformers``."""
    import torch
    import torch.nn.functional as F

    dtype, length = query.dtype, value.shape[1]
    repeats = value.shape[2] // key.shape[2]
    if repeats > 1:
        query, key = (x.repeat_interleave(repeats, dim=2) for x in (query, key))
    query, key, value, beta, g = (x.transpose(1, 2).float() for x in (query, key, value, beta, g))
    if use_qk_l2norm_in_kernel:
        query, key = (x * (x.square().sum(-1, keepdim=True) + 1e-6).rsqrt() for x in (query, key))
    query = query * query.shape[-1] ** -0.5

    pad = -length % chunk_size
    query, key, value = (F.pad(x, (0, 0, 0, pad)).unflatten(2, (-1, chunk_size)) for x in (query, key, value))
    beta, g = (F.pad(x, (0, pad)).unflatten(2, (-1, chunk_size)) for x in (beta, g))
    weighted_key, weighted_value = key * beta.unsqueeze(-1), value * beta.unsqueeze(-1)

    # Within a chunk: how much of position j is left at position i, in log space.
    decay = g.cumsum(dim=-1)
    later = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device).triu(1)
    left = (decay.unsqueeze(-1) - decay.unsqueeze(-2)).masked_fill(later, float("-inf")).exp()
    system = (weighted_key @ key.transpose(-1, -2)) * left
    solved = torch.linalg.solve_triangular(
        system,
        torch.cat([weighted_value, weighted_key * decay.exp().unsqueeze(-1)], dim=-1),
        upper=False,
        unitriangular=True,
    )
    new_values, from_state = solved.split([value.shape[-1], key.shape[-1]], dim=-1)

    # From chunk to chunk: state = keep @ state + add.
    carried = (key * (decay[..., -1:] - decay).exp().unsqueeze(-1)).transpose(-1, -2)
    chunk_decay = torch.diag_embed(decay[..., -1:].exp().expand(*decay.shape[:-1], key.shape[-1]))
    keep, add = chunk_decay - carried @ from_state, carried @ new_values
    state = add.new_zeros(*add.shape[:2], *add.shape[3:]) if initial_state is None else initial_state.to(add)
    states = []
    for keep_i, add_i in zip(keep.unbind(2), add.unbind(2), strict=True):
        states.append(state)
        state = keep_i @ state + add_i
    before = torch.stack(states, dim=2) if states else add

    out = (query * decay.exp().unsqueeze(-1)) @ before
    out = out + ((query @ key.transpose(-1, -2)) * left) @ (new_values - from_state @ before)
    out = out.flatten(2, 3)[:, :, :length].transpose(1, 2).contiguous().to(dtype)
    return out, state if output_final_state else None


def in_segments(
    query: Any, key: Any, value: Any, g: Any, beta: Any, initial_state: Any = None, **options: Any
) -> tuple[Any, Any]:
    """The same for a small graphics card: a segment at a time, each computed again on the way back."""
    import torch
    from torch.utils.checkpoint import checkpoint

    length = value.shape[1]
    if not torch.is_grad_enabled() or length <= SEGMENT:
        return chunk_gated_delta_rule(query, key, value, g, beta, initial_state=initial_state, **options)
    wanted, state, out = options.pop("output_final_state", False), initial_state, []

    def segment(q: Any, k: Any, v: Any, g_i: Any, beta_i: Any, state: Any) -> tuple[Any, Any]:
        return chunk_gated_delta_rule(q, k, v, g_i, beta_i, initial_state=state, output_final_state=True, **options)

    for parts in zip(*(x.split(SEGMENT, dim=1) for x in (query, key, value, g, beta)), strict=True):
        part, state = checkpoint(segment, *parts, state, use_reentrant=False)
        out.append(part)
    return torch.cat(out, dim=1), state if wanted else None


def install(small_card: bool = False) -> None:
    """Let Qwen3.5 models use this version where ``transformers`` would use its own."""
    from transformers.models.qwen3_5 import modeling_qwen3_5

    modeling_qwen3_5.torch_chunk_gated_delta_rule = in_segments if small_card else chunk_gated_delta_rule
