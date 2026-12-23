#!/usr/bin/env python3
"""Film the RL checkpoints of a training run on the same episodes, one video per task.

python scripts/record_rl_progress.py --config configs/training.yaml --steps 0 16384 81920
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(ROOT / "configs/training.yaml"))
    parser.add_argument("--steps", nargs="+", type=int, required=True, help="checkpoints to compare, oldest first")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--out", default="runtime/rl-progress")
    args = parser.parse_args()

    from zion_agent.config import load_config
    from zion_agent.training.checkpointing import verify
    from zion_agent.training.rl_video import record_progress
    from zion_agent.training.stage_rl import GeneralRLTrainer

    cfg = load_config(args.config).training
    folders = [Path(cfg.output_dir) / "checkpoints" / "rl" / f"step_{step:06d}" for step in args.steps]
    for folder in folders:
        verify(folder)
    source = {"model_id": cfg.model.model_id, "revision": cfg.model.revision}
    for row in record_progress(
        GeneralRLTrainer(cfg.stage("rl")), source, folders, Path(args.out), episodes=args.episodes
    ):
        print(row)
    return 0


if __name__ == "__main__":
    sys.exit(main())
