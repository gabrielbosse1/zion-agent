#!/usr/bin/env bash
# Run the resource benchmark with the base environment.
set -euo pipefail
cd "$(dirname "$0")/.."
VENV="${ZION_AGENT_VENV:-.venv}"
exec "$VENV/bin/python" scripts/benchmark.py "$@"
