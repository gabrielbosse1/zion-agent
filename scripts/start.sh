#!/usr/bin/env bash
# Launch the Zion Agent desktop application (Linux / macOS).
# Usage: scripts/start.sh [--config PATH] [--data-dir DIR] [--no-connect] [--log-level INFO]
set -euo pipefail
cd "$(dirname "$0")/.."
# ROCm gfx1032 (RX 6600M) configuration — must be set before any torch/HIP process.
if [ -f scripts/rocm_env.sh ]; then
  # shellcheck disable=SC1091
  source scripts/rocm_env.sh
fi

VENV="${ZION_AGENT_VENV:-.venv}"
PY="$VENV/bin/python"
if [ ! -x "$PY" ]; then
  echo "Zion Agent environment not found at $VENV."
  echo "Run scripts/setup.sh once to create it, then start again."
  exit 1
fi

export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

# Headless fallback: if no graphical session is available, use Qt's offscreen platform so the
# application still starts (useful for remote shells / automated smoke tests).
if [ -z "${DISPLAY:-}" ] && [ -z "${WAYLAND_DISPLAY:-}" ] && [ -z "${QT_QPA_PLATFORM:-}" ]; then
  export QT_QPA_PLATFORM=offscreen
  echo "[start.sh] No display detected: starting with QT_QPA_PLATFORM=offscreen (no visible window)."
fi

# The MuJoCo offscreen renderer uses EGL on Linux by default (no X/GLFW window needed).
# Set MUJOCO_GL=glfw or osmesa before launching to override.
exec "$PY" -m zion_agent "$@"
