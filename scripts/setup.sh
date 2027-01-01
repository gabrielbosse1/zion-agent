#!/usr/bin/env bash
# One-time setup of the lightweight base environment (.venv) for Zion Agent.
# Installs core dependencies, the MuJoCo simulation, the ReBot hardware adapter (motorbridge)
# and the test tooling. AI model packages are NOT installed here: see scripts/setup_ai_env.sh.
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON_BIN="${ZION_AGENT_PYTHON:-python3}"
VENV="${ZION_AGENT_VENV:-.venv}"

if command -v uv >/dev/null 2>&1; then
  uv venv "$VENV" --python "$PYTHON_BIN" --seed
else
  "$PYTHON_BIN" -m venv "$VENV"
fi
PIP=("$VENV/bin/python" -m pip)
"${PIP[@]}" install --upgrade pip >/dev/null
"${PIP[@]}" install -e ".[sim]" pytest pytest-qt pytest-timeout
# Dataset freshness gate: pre-push hook that refuses pushes after dataset-affecting
# changes until the dataset is rebuilt and configs/dataset_stamp.json is rewritten.
git config core.hooksPath .githooks 2>/dev/null || echo "[setup] could not set core.hooksPath; run: git config core.hooksPath .githooks"
# Optional / best effort hardware drivers (skip cleanly if no wheel exists for this platform).
"${PIP[@]}" install motorbridge || echo "[setup] motorbridge not installed: physical ReBot adapter will report driver_missing"
"${PIP[@]}" install pyrealsense2 || echo "[setup] pyrealsense2 not installed: RealSense cameras will be unavailable"

echo
echo "Base environment ready in $VENV."
echo "Start the application:   scripts/start.sh"
echo "Run the test suite:      scripts/run_tests.sh"
echo "Optional AI environment: scripts/setup_ai_env.sh  (only needed for local SAM 3.1 / SmolVLA inference)"
