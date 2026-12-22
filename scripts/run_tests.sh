#!/usr/bin/env bash
# Run the automated test suite with the lightweight base environment.
# UI tests use Qt's offscreen platform so no display is needed.
set -euo pipefail
cd "$(dirname "$0")/.."
VENV="${ZION_AGENT_VENV:-.venv}"
PY="$VENV/bin/python"
if [ ! -x "$PY" ]; then
  echo "Environment $VENV not found. Run scripts/setup.sh first."
  exit 1
fi
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-offscreen}"
# Keep MuJoCo rendering on EGL (headless-safe); the engine sets this by default on Linux.
exec "$PY" -m pytest tests "$@"
