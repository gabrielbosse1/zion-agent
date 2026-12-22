#!/usr/bin/env bash
# Start the Zion Agent testing/inspection HTTP API for OpenCode (localhost).
# Usage: scripts/testing_api.sh [--config PATH] [--data-dir DIR] [--port 8770]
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
  echo "Environment $VENV not found. Run scripts/setup.sh first."
  exit 1
fi
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$PY" scripts/testing_api.py "$@"
