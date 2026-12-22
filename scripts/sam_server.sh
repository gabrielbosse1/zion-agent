#!/usr/bin/env bash
# Start the self-hostable SAM 3.1 segmentation server with the optional AI environment.
# Usage: scripts/sam_server.sh [--model-dir models/sam3.1-bf16] [--host 127.0.0.1] [--port 8765] [--preload]
set -euo pipefail
cd "$(dirname "$0")/.."
# ROCm gfx1032 (RX 6600M) configuration — must be set before any torch/HIP process.
if [ -f scripts/rocm_env.sh ]; then
  # shellcheck disable=SC1091
  source scripts/rocm_env.sh
fi
VENV="${ZION_AGENT_AI_VENV:-.venv-ai}"
if [ ! -x "$VENV/bin/python" ]; then
  echo "AI environment $VENV not found. Run scripts/setup_ai_env.sh first."
  exit 1
fi
exec "$VENV/bin/python" scripts/sam_server.py "$@"
