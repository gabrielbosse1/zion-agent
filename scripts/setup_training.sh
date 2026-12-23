#!/usr/bin/env bash
# Install the training dependencies into the current Python (Colab or a GPU machine).
# Versions come from uv.lock, except PyTorch: the installed CUDA/ROCm build is kept.
set -euo pipefail
cd "$(dirname "$0")/.."

if command -v apt-get >/dev/null && ! ldconfig -p | grep -q libEGL.so.1; then
  if [ "$(id -u)" = 0 ]; then SUDO=; else SUDO=sudo; fi
  $SUDO apt-get update -qq
  $SUDO apt-get install -y -qq --no-install-recommends libegl1 libgl1 libgl1-mesa-dri
fi
python3 -m pip install -q "uv>=0.9"
requirements=$(mktemp)
trap 'rm -f "$requirements"' EXIT
# labmaze is only for dm_control's mazes, which are not used, and has no build for Python 3.13.
# The list is complete, so --no-deps keeps the installer from asking for it again.
python3 -m uv export --locked --extra sim --extra rl --extra ai --no-emit-project --no-hashes -q \
  --no-emit-package torch --no-emit-package torchvision --no-emit-package labmaze >"$requirements"
python3 -c "import torch, torchvision" 2>/dev/null || python3 -m uv pip install -q --python "$(command -v python3)" --system torch torchvision
python3 -m uv pip install -q --python "$(command -v python3)" --system --no-deps -r "$requirements"
python3 -m uv pip install -q --python "$(command -v python3)" --system --no-deps -e .
