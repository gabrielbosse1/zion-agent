#!/usr/bin/env python3
"""Download optional AI model weights into ``models/`` (never done automatically by the harness).

Usage (run with the AI environment interpreter, which has huggingface_hub installed)::

    .venv-ai/bin/python scripts/download_models.py --sam
    .venv-ai/bin/python scripts/download_models.py --smolvla        # optional, large (~1 GB+)

SAM 3.1
-------
The official checkpoint ``facebook/sam3.1`` (``sam3.1_multiplex.pt``, 3.5 GB) is
license-gated on Hugging Face: request access on the model page and authenticate
with ``hf auth login``, then download it directly.  For the transformers
``Sam3Model`` integration used by this harness, ``--sam`` fetches the ungated
BF16 re-quantisation ``unsloth/sam3.1`` (``model.safetensors``, ~1.6 GB, same
SAM License) into ``models/sam3.1-bf16``.

These weights were NOT usable for interactive local CPU inference on the 8 GB /
i5-1235U development target (see docs/models.md); prefer running the SAM server
on a machine with a GPU and pointing the harness at it via the remote backend.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def download_sam(dest: str) -> int:
    try:
        from huggingface_hub import snapshot_download
    except Exception as exc:
        print(f"huggingface_hub is required ({exc}). Run with .venv-ai/bin/python after scripts/setup_ai_env.sh.")
        return 2
    target = ROOT / dest
    print(f"Downloading unsloth/sam3.1 (BF16, SAM License) -> {target} ...")
    snapshot_download(
        "unsloth/sam3.1", local_dir=str(target),
        allow_patterns=["model.safetensors", "config.json", "processor_config.json", "preprocessor_config.json",
                        "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "merges.txt",
                        "vocab.json", "chat_template.jinja", "added_tokens.json"],
    )
    print("Done. Start the server with: .venv-ai/bin/python scripts/sam_server.py --model-dir", dest)
    return 0


def download_smolvla(dest: str) -> int:
    try:
        from huggingface_hub import snapshot_download
    except Exception as exc:
        print(f"huggingface_hub is required ({exc}).")
        return 2
    target = ROOT / dest
    target.mkdir(parents=True, exist_ok=True)
    print("Downloading lerobot/smolvla_base (SmolVLA, ~1 GB) ...")
    snapshot_download("lerobot/smolvla_base", local_dir=str(target))
    print("Done. Point VLA checkpoint/--checkpoint at", target)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sam", action="store_true", help="Download the SAM 3.1 BF16 checkpoint (unsloth/sam3.1)")
    parser.add_argument("--smolvla", action="store_true", help="Download the SmolVLA base checkpoint (lerobot/smolvla_base)")
    parser.add_argument("--sam-dest", default="models/sam3.1-bf16")
    parser.add_argument("--smolvla-dest", default="models/smolvla_base")
    args = parser.parse_args(argv)
    if not args.sam and not args.smolvla:
        parser.print_help()
        return 0
    rc = 0
    if args.sam:
        rc = max(rc, download_sam(args.sam_dest))
    if args.smolvla:
        rc = max(rc, download_smolvla(args.smolvla_dest))
    return rc


if __name__ == "__main__":
    sys.exit(main())
