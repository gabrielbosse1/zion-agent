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
  PIP="$VENV/bin/python -m pip"
  "$PIP" install --upgrade pip >/dev/null
  "$PIP" install -e .
  "$PIP" install "mujoco>=3.1" pytest pytest-qt
  # Optional / best effort hardware drivers (skip cleanly if no wheel exists for this platform).
  "$PIP" install motorbridge || echo "[setup] motorbridge not installed: physical ReBot adapter will report driver_missing"
  "$PIP" install pyrealsense2 || echo "[setup] pyrealsense2 not installed: RealSense cameras will be unavailable"
else
  "$PYTHON_BIN" -m venv "$VENV"
  PIP="$VENV/bin/python -m pip"
  "$PIP" install --upgrade pip >/dev/null
  "$PIP" install -e .
  "$PIP" install "mujoco>=3.1" pytest pytest-qt
  "$PIP" install motorbridge || echo "[setup] motorbridge not installed"
  "$PIP" install pyrealsense2 || echo "[setup] pyrealsense2 not installed"
fi

echo
echo "Base environment ready in $VENV."
echo "Start the application:   scripts/start.sh"
echo "Run the test suite:      scripts/run_tests.sh"
echo "Optional AI environment: scripts/setup_ai_env.sh  (only needed for local SAM 3.1 / SmolVLA inference)"
