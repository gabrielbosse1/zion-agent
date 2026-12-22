"""Lightweight Gymnasium-compatible observation/action spaces (no dependency).

The harness core does not require ``gymnasium``; these spaces implement the
subset RL trainers and tests need: ``shape``, ``dtype``, ``low``/``high``,
``sample(seed=...)``, ``contains(x)`` and ``seed(...)``.  They are accepted by
Gymnasium-based trainers through :func:`zion_agent.rl.env.to_gymnasium` when
``gymnasium`` is installed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


class Space:
    """Base space interface."""

    shape: tuple[int, ...] = ()
    dtype: Any = np.float32

    def sample(self, seed: int | None = None) -> Any:  # pragma: no cover - interface
        raise NotImplementedError

    def contains(self, x: Any) -> bool:  # pragma: no cover - interface
        raise NotImplementedError

    def seed(self, seed: int | None = None) -> None:
        self._rng = np.random.RandomState(seed)

    def _rng_or_default(self) -> np.random.RandomState:
        rng = getattr(self, "_rng", None)
        if rng is None:
            rng = np.random.RandomState(0)
            self._rng = rng
        return rng


class Box(Space):
    """Continuous bounded box space."""

    def __init__(self, low: Any = 0.0, high: Any = 1.0, shape: tuple[int, ...] | None = None,
                 dtype: Any = np.float32):
        self.dtype = dtype
        low_arr = np.asarray(low, dtype=np.float64)
        high_arr = np.asarray(high, dtype=np.float64)
        if shape is None:
            shape = low_arr.shape if low_arr.shape else high_arr.shape
        self.shape = tuple(int(v) for v in shape)
        self.low = np.broadcast_to(low_arr, self.shape).astype(np.float64).copy()
        self.high = np.broadcast_to(high_arr, self.shape).astype(np.float64).copy()
        if np.any(self.low > self.high):
            raise ValueError("Box low must be <= high.")
        self._rng = np.random.RandomState(0)

    def sample(self, seed: int | None = None) -> np.ndarray:
        rng = np.random.RandomState(seed) if seed is not None else self._rng_or_default()
        u = rng.uniform(0.0, 1.0, size=self.shape)
        vals = self.low + u * (self.high - self.low)
        if np.issubdtype(np.dtype(self.dtype), np.integer):
            return vals.astype(self.dtype)
        return vals.astype(self.dtype)

    def contains(self, x: Any) -> bool:
        try:
            arr = np.asarray(x, dtype=float)
        except Exception:
            return False
        if arr.shape != self.shape:
            return False
        return bool(np.all(np.isfinite(arr)) and np.all(arr >= self.low - 1e-6)
                    and np.all(arr <= self.high + 1e-6))

    def __repr__(self) -> str:
        return f"Box(shape={self.shape}, dtype={np.dtype(self.dtype).name}, low={self.low.min():.3g}, high={self.high.max():.3g})"


@dataclass
class DictSpace(Space):
    """Dictionary of named sub-spaces."""

    spaces: dict[str, Space] = field(default_factory=dict)
    shape: tuple[int, ...] = ()
    dtype: Any = object

    def sample(self, seed: int | None = None) -> dict[str, Any]:
        rng = np.random.RandomState(seed) if seed is not None else self._rng_or_default()
        out = {}
        for i, (k, sp) in enumerate(self.spaces.items()):
            out[k] = sp.sample(seed=int(rng.randint(0, 2**31 - 1)))
        return out

    def contains(self, x: Any) -> bool:
        if not isinstance(x, dict):
            return False
        if set(x.keys()) != set(self.spaces.keys()):
            return False
        return all(self.spaces[k].contains(v) for k, v in x.items())

    def seed(self, seed: int | None = None) -> None:
        super().seed(seed)
        rng = self._rng_or_default()
        for sp in self.spaces.values():
            sp.seed(int(rng.randint(0, 2**31 - 1)))

    def __repr__(self) -> str:
        return "Dict(" + ", ".join(f"{k}: {v!r}" for k, v in self.spaces.items()) + ")"


def flatten_box(space: Space) -> Box:
    """Flatten a Dict of Box spaces into a single Box (useful for MLP trainers)."""
    if isinstance(space, Box):
        return space
    if not isinstance(space, DictSpace):
        raise TypeError(f"Cannot flatten space {space!r}")
    lows, highs = [], []
    for k in sorted(space.spaces):
        sp = space.spaces[k]
        if not isinstance(sp, Box):
            raise TypeError(f"Cannot flatten non-Box subspace {k!r}")
        lows.append(sp.low_arr.ravel())
        highs.append(sp.high_arr.ravel())
    low = np.concatenate(lows) if lows else np.zeros(0)
    high = np.concatenate(highs) if highs else np.zeros(0)
    return Box(low=low, high=high, shape=(int(low.size),), dtype=np.float32)
