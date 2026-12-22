#!/usr/bin/env bash
# ROCm configuration for the AMD Radeon RX 6600M (Navi 23 / gfx1032).
#
# The RX 6600M is gfx1032; ROCm's user-space/PyTorch kernels target gfx1030
# (10.3.0). HSA_OVERRIDE_GFX_VERSION makes the runtime expose gfx1032 as the
# supported gfx1030 target. Without it, ROCm/HIP aborts or hangs (and on this
# desktop can crash the session). Source this before launching the harness,
# SAM 3.1 or SmolVLA servers; the start/server scripts already source it.
#
# Values are safe to override by exporting them before calling a script.
export HSA_OVERRIDE_GFX_VERSION="${HSA_OVERRIDE_GFX_VERSION:-10.3.0}"
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}"
export ROCR_VISIBLE_DEVICES="${ROCR_VISIBLE_DEVICES:-0}"
export PYTORCH_ROCM_ARCH="${PYTORCH_ROCM_ARCH:-gfx1030}"
# Reduce SDMA instability seen on some Navi 23 boards; keep GPU compute on CUs.
export HSA_ENABLE_SDMA="${HSA_ENABLE_SDMA:-0}"
export AMD_SERIALIZE_KERNEL="${AMD_SERIALIZE_KERNEL:-1}"
export PYTHONPATH="${PYTHONPATH:-}"
# Print only when sourced interactively/debugging.
if [ "${ZION_AGENT_ROCM_VERBOSE:-0}" = "1" ]; then
  echo "[rocm_env] HSA_OVERRIDE_GFX_VERSION=$HSA_OVERRIDE_GFX_VERSION HIP_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES PYTORCH_ROCM_ARCH=$PYTORCH_ROCM_ARCH" >&2
fi
