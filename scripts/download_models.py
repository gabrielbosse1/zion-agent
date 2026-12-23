#!/usr/bin/env python3
"""Download optional model weights into ``models/``. The app itself never downloads anything.

    python scripts/download_models.py --sam       # SAM 3.1, pinned revision, SAM License
    python scripts/download_models.py --smolvla   # SmolVLA, optional

``facebook/sam3.1`` is gated, so ``--sam`` uses the ungated ``unsloth/sam3.1`` copy of the
same weights at the revision pinned in ``zion_agent.perception.sam31``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def download_sam(dest: str) -> int:
    """Fetch the pinned SAM 3.1 revision; does nothing when it is already there."""
    sys.path.insert(0, str(ROOT / "src"))
    from zion_agent.perception.sam31 import ensure_weights

    print("SAM 3.1 is in", ensure_weights(ROOT / dest))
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
    parser.add_argument(
        "--smolvla", action="store_true", help="Download the SmolVLA base checkpoint (lerobot/smolvla_base)"
    )
    parser.add_argument("--sam-dest", default="models/sam3.1")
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
