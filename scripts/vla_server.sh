#!/usr/bin/env bash
# Start the self-hostable SmolVLA action server with the optional AI environment
# (requires LeRobot: scripts/setup_ai_env.sh --with-lerobot).
# Usage: scripts/vla_server.sh [--checkpoint lerobot/smolvla_base] [--host 127.0.0.1] [--port 8766]
set -euo pipefail
cd "$(dirname "$0")/.."
# ROCm gfx1032 (RX 6600M) configuration — must be set before any torch/HIP process.
if [ -f scripts/rocm_env.sh ]; then
  # shellcheck disable=SC1091
  source scripts/rocm_env.sh
fi
VENV="${ZION_AGENT_AI_VENV:-.venv-ai}"
if [ ! -x "$VENV/bin/python" ]; then
  echo "AI environment $VENV not found. Run scripts/setup_ai_env.sh --with-lerobot first."
  exit 1
fi
exec "$VENV/bin/python" scripts/vla_server.py "$@"
