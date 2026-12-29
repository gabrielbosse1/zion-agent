#!/usr/bin/env python3
"""Train from the command line; the same steps as the notebook.

    python scripts/trajectories.py rebuild --out runtime/dataset
    python scripts/train.py --config configs/training.yaml

Run it again to continue from the newest valid checkpoint.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(ROOT / "configs/training.yaml"))
    parser.add_argument(
        "--stages", nargs="+", choices=("sft", "rtpo", "grpo", "tool_rl", "rl"), help="only these stages"
    )
    args = parser.parse_args()

    from zion_agent.config import load_config
    from zion_agent.perception.sam31 import ensure_weights
    from zion_agent.training.pipeline import export_final, prepare_data, run_pipeline
    from zion_agent.training.reconstruct import SharedSam

    app = load_config(args.config)
    cfg = app.training
    if args.stages:
        cfg.stages = args.stages
    data = prepare_data(cfg, ROOT)
    print(json.dumps(data.counts), flush=True)
    sam = (
        SharedSam(
            ensure_weights(ROOT / "models/sam3.1"),
            dtype=app.perception.local_dtype,
            device=app.perception.local_device,
        )
        if {"grpo", "tool_rl"} & set(cfg.stages)
        else None
    )
    try:
        result = run_pipeline(cfg, data, sam=sam)
        print(json.dumps(result, indent=2, default=str))
        print("Final model:", export_final(cfg, result))
    finally:
        if sam is not None:
            sam.release()
    return 0


if __name__ == "__main__":
    sys.exit(main())
