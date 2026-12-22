#!/usr/bin/env bash
# Create the OPTIONAL AI environment (.venv-ai) in a separate folder so the base harness stays lightweight.
# Needed only for:
#   * local SAM 3.1 inference / the self-hosted SAM server (scripts/sam_server.py), and
#   * local SmolVLA inference / the SmolVLA action server (scripts/vla_server.py).
#
# Usage: scripts/setup_ai_env.sh [--with-lerobot] [--cpu] [--rocm]
# On an AMD GPU (RX 6600M / gfx1032 here) ROCm torch is installed from the ROCm 6.4 wheel
# index and scripts/rocm_env.sh supplies HSA_OVERRIDE_GFX_VERSION=10.3.0.  Use --cpu to force
# the CPU wheel.  On 8 GB CPU-only machines keep this environment unloaded during normal
# harness use; the harness starts servers as subprocesses on demand and terminates them.
set -euo pipefail
cd "$(dirname "$0")/.."

VENV="${ZION_AGENT_AI_VENV:-.venv-ai}"
PYTHON_BIN="${ZION_AGENT_PYTHON:-python3}"
WITH_LEROBOT=0
TORCH_INDEX="https://download.pytorch.org/whl/cpu"
if [ -e /dev/kfd ] || ls /sys/class/drm/card*/device/vendor 2>/dev/null | xargs -r grep -l 0x1002 >/dev/null 2>&1; then
  TORCH_INDEX="https://download.pytorch.org/whl/rocm6.4"
fi
for arg in "$@"; do
  case "$arg" in
    --with-lerobot) WITH_LEROBOT=1 ;;
    --cpu) TORCH_INDEX="https://download.pytorch.org/whl/cpu" ;;
    --rocm) TORCH_INDEX="https://download.pytorch.org/whl/rocm6.4" ;;
  esac
done

if command -v uv >/dev/null 2>&1; then
  uv venv "$VENV" --python "$PYTHON_BIN"
  PIP="$VENV/bin/python -m pip"
  uv pip install --python "$VENV/bin/python" --index-url "$TORCH_INDEX" torch torchvision
  uv pip install --python "$VENV/bin/python" "transformers>=5.0" safetensors huggingface_hub pillow numpy
else
  "$PYTHON_BIN" -m venv "$VENV"
  PIP="$VENV/bin/python -m pip"
  "$PIP" install --upgrade pip >/dev/null
  "$PIP" install torch torchvision --index-url "$TORCH_INDEX"
  "$PIP" install "transformers>=5.0" safetensors huggingface_hub pillow numpy
fi

if [ "$WITH_LEROBOT" = "1" ]; then
  echo "[setup_ai_env] Installing LeRobot (+ missing runtime deps, keeping the installed torch)..."
  "$VENV/bin/python" -m pip install --no-deps "lerobot==0.7.1"
  "$VENV/bin/python" -m pip install --no-deps \
    einops draccus gymnasium opencv-python-headless num2words accelerate termcolor \
    mergedeep farama-notifications cloudpickle typing-inspect mypy-extensions \
    requests urllib3 certifi charset-normalizer idna
  # LeRobot 0.7.1's optional Praxis policy imports a newer torch._inductor option that
  # does not exist on ROCm torch 2.9.1. SmolVLA is unaffected; make that import optional.
  "$VENV/bin/python" - <<'PY'
from pathlib import Path
p = Path(__import__("sys").prefix) / "lib" / "python3.12" / "site-packages" / "lerobot" / "policies" / "praxis" / "__init__.py"
if p.exists() and "Compatibility for ROCm torch 2.9" not in p.read_text():
    s = p.read_text()
    s = s.replace(
        "from .configuration_praxis import PraxisConfig\nfrom .modeling_praxis import PraxisPolicy\nfrom .processor_praxis import make_praxis_pre_post_processors\n",
        "from .configuration_praxis import PraxisConfig\n# Compatibility for ROCm torch 2.9 (optional unrelated policy)\ntry:\n    from .modeling_praxis import PraxisPolicy\n    from .processor_praxis import make_praxis_pre_post_processors\nexcept Exception:\n    PraxisPolicy = None\n    make_praxis_pre_post_processors = None\n",
    )
    p.write_text(s)
PY
fi

echo
echo "AI environment ready in $VENV (torch index: $TORCH_INDEX)."
echo "Download the SAM 3.1 checkpoint:  $VENV/bin/python scripts/download_models.py --sam"
echo "Download SmolVLA base manually:   $VENV/bin/python -c \"from huggingface_hub import snapshot_download; snapshot_download('lerobot/smolvla_base', local_dir='models/smolvla_base')\""
echo "Start the SAM server:             scripts/sam_server.sh --model-dir models/sam3.1-bf16 --port 8765"
echo "Start the SmolVLA server:         scripts/vla_server.sh --checkpoint models/smolvla_base --port 8766"
echo "For AMD ROCm (RX 6600M/gfx1032) scripts/sam_server.sh / vla_server.sh automatically source scripts/rocm_env.sh."
