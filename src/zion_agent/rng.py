"""Isolated, derived random streams.

Every simulation, task and subsystem owns a stream derived from a root seed and a
name path, e.g. ``generator(3407, "rl", "reach", "reset")``. Streams never share
state, so adding a draw to one of them cannot change what another one produces.
The process-global ``random`` / ``numpy.random`` state is never seeded or used by
library code; only :func:`seed_torch` touches a global (PyTorch layers such as
dropout can draw from nothing else).
"""

from __future__ import annotations

import hashlib
import random
from typing import Any

import numpy as np

_MAX_SEED = 2**31 - 1


def derive_seed(root: int, *path: Any) -> int:
    """Return a stable 31-bit seed for ``path`` under ``root`` (SHA-256 based)."""
    if not path:
        raise ValueError("derive_seed needs a stream name; reusing the root seed defeats isolation.")
    text = "\x1f".join([str(int(root)), *(str(p) for p in path)])
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big") % _MAX_SEED


def generator(root: int, *path: Any) -> np.random.Generator:
    """Independent NumPy generator for one named stream."""
    return np.random.default_rng(derive_seed(root, *path))


def random_state(root: int, *path: Any) -> np.random.RandomState:
    """Legacy ``RandomState`` stream, for code that needs its sampling methods."""
    return np.random.RandomState(derive_seed(root, *path))


def python_random(root: int, *path: Any) -> random.Random:
    """Independent ``random.Random`` stream."""
    return random.Random(derive_seed(root, *path))


def seed_torch(root: int, *path: Any, deterministic: bool = True) -> int:
    """Seed PyTorch's global CPU/CUDA generators and request deterministic kernels.

    CUDA kernels without a deterministic implementation only warn, so GPU training is
    reproducible within numerical tolerance rather than bit for bit.
    """
    import torch

    seed = derive_seed(root, *path)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    return seed


def capture_rng_state(**streams: Any) -> dict[str, Any]:
    """Snapshot torch globals plus named ``random.Random`` / NumPy streams."""
    import torch

    state: dict[str, Any] = {"torch": torch.get_rng_state(), "streams": {}}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    for name, stream in streams.items():
        if isinstance(stream, random.Random):
            state["streams"][name] = stream.getstate()
        elif isinstance(stream, np.random.Generator):
            state["streams"][name] = stream.bit_generator.state
        elif isinstance(stream, np.random.RandomState):
            state["streams"][name] = stream.get_state()
        else:
            raise TypeError(f"Unsupported RNG stream {name!r}: {type(stream).__name__}")
    return state


def restore_rng_state(state: dict[str, Any], **streams: Any) -> None:
    """Restore a snapshot made by :func:`capture_rng_state` into the same streams."""
    import torch

    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and state.get("cuda"):
        # A checkpoint may come from a machine with a different GPU count.
        for i, s in enumerate(state["cuda"][: torch.cuda.device_count()]):
            torch.cuda.set_rng_state(s.cpu(), i)
    for name, stream in streams.items():
        saved = state["streams"][name]
        if isinstance(stream, random.Random):
            stream.setstate(saved)
        elif isinstance(stream, np.random.Generator):
            stream.bit_generator.state = saved
        else:
            stream.set_state(saved)
