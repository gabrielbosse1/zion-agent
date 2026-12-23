#!/usr/bin/env bash
# Serve a LeRobot policy to a Zion Agent on another computer. Options: scripts/vla_server.py --help
set -euo pipefail
cd "$(dirname "$0")/.."
# ROCm gfx1032 (RX 6600M) configuration — must be set before any torch/HIP process.
if [ -f scripts/rocm_env.sh ]; then
  # shellcheck disable=SC1091
  source scripts/rocm_env.sh
fi
for venv in "${ZION_AGENT_AI_VENV:-.venv-lerobot}" .venv-ai; do
  if [ -x "$venv/bin/python" ]; then
    exec "$venv/bin/python" scripts/vla_server.py "$@"
  fi
done
echo "LeRobot is not set up. See docs/lerobot.md."
exit 1
