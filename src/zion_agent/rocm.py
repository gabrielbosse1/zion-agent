"""ROCm configuration helpers for AMD gfx1032 (Radeon RX 6600M) hardware.

The RX 6600M is ``gfx1032`` while ROCm/PyTorch kernels target ``gfx1030``
(10.3.0).  Setting ``HSA_OVERRIDE_GFX_VERSION=10.3.0`` (plus the visibility
variables) before torch/HIP initialises lets the ROCm runtime expose the GPU as
gfx1030.  Without it, HIP kernels fail with ``invalid device function`` and on
some desktop setups the display can crash.  These are defaults only: explicit
environment values always win.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any


def amd_gpu_present() -> bool:
    """Heuristic: Linux amdgpu KFD device or AMD PCI vendor sysfs node exists."""
    if Path("/dev/kfd").exists():
        return True
    try:
        for card in Path("/sys/class/drm").glob("card[0-9]*/device/vendor"):
            if card.read_text(encoding="utf-8", errors="ignore").strip().lower() == "0x1002":
                return True
    except Exception:
        pass
    return False


def configure_rocm_env() -> dict[str, str]:
    """Apply safe ROCm/gfx1032 defaults to ``os.environ`` (returns what is set).

    Idempotent and safe on non-AMD/CUDA machines: only sets defaults when an AMD
    GPU/KFD node is present and the variable is not already defined.
    """
    out: dict[str, str] = {}
    if os.name == "nt" or not amd_gpu_present():
        return out
    defaults = {
        "HSA_OVERRIDE_GFX_VERSION": "10.3.0",
        "HIP_VISIBLE_DEVICES": "0",
        "ROCR_VISIBLE_DEVICES": "0",
        "HSA_ENABLE_SDMA": "0",
        "PYTORCH_ROCM_ARCH": "gfx1030",
        "AMD_SERIALIZE_KERNEL": "1",
    }
    for key, val in defaults.items():
        if not os.environ.get(key):
            os.environ[key] = val
            out[key] = val
    return out


def rocm_runtime_info() -> dict[str, Any]:
    """Small JSON-safe snapshot of the configured ROCm environment."""
    return {
        "amd_gpu_present": amd_gpu_present(),
        "env": {
            k: os.environ.get(k, "")
            for k in (
                "HSA_OVERRIDE_GFX_VERSION",
                "HIP_VISIBLE_DEVICES",
                "ROCR_VISIBLE_DEVICES",
                "HSA_ENABLE_SDMA",
                "PYTORCH_ROCM_ARCH",
                "AMD_SERIALIZE_KERNEL",
            )
        },
    }
