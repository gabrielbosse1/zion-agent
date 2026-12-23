#!/usr/bin/env python3
"""Run LeRobot's Meta-World benchmark with checkpoints of the RL stage.

    pip install --no-deps lerobot==0.7.1 && pip install draccus
    python scripts/evaluate_lerobot.py --config configs/training.yaml --steps 0 65536

Step 0 is the untrained policy, the score to beat. The policy reads state, not pictures, so the
scores do not compare with those of policies that see (see src/zion_agent/rl/lerobot_metaworld.py).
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
    parser.add_argument("--steps", nargs="+", type=int, required=True, help="checkpoints of the RL stage")
    parser.add_argument("--groups", nargs="+", default=["easy", "medium", "hard", "very_hard"])
    parser.add_argument("--episodes", type=int, default=10, help="per task")
    parser.add_argument("--processes", type=int, default=10, help="tasks played at the same time")
    parser.add_argument("--out", default="runtime/lerobot-metaworld.json")
    args = parser.parse_args()

    import numpy as np

    from zion_agent.config import load_config
    from zion_agent.rl.lerobot_metaworld import FIRST_SEED, PREFIX, benchmark_tasks, build_benchmark_env
    from zion_agent.rl.vector import VectorEnvs
    from zion_agent.training.checkpointing import verify
    from zion_agent.training.stage_rl import GeneralRLTrainer

    cfg = load_config(args.config).training
    trainer = GeneralRLTrainer(cfg.stage("rl"))
    trainer.config.eval_episodes = args.episodes
    practised = {str(e["task"]) for e in trainer.config.train_envs}
    folders = [Path(cfg.output_dir) / "checkpoints" / "rl" / f"step_{step:06d}" for step in args.steps]
    for folder in folders:
        verify(folder)
    trainer.open_policy({"model_id": cfg.model.model_id, "revision": cfg.model.revision}, folders[0])
    tasks = [(group, PREFIX + name) for group in args.groups for name in benchmark_tasks()[group]]
    results: dict[str, list[dict]] = {}
    for step, folder in zip(args.steps, folders, strict=True):
        trainer._load_weights(folder)
        rows = results[str(step)] = []
        for start in range(0, len(tasks), args.processes):
            some = tasks[start : start + args.processes]
            configs = [{"task": task} for _, task in some]
            envs = VectorEnvs(build_benchmark_env, configs, [0] * len(some))
            try:
                scores = trainer.evaluate_policy(
                    envs, configs, [t for _, t in some], seed_of=lambda _, number: FIRST_SEED + number
                )
            finally:
                envs.close()
            for (group, task), score in zip(some, scores["environments"], strict=True):
                rows.append({"group": group, "practised": task in practised, **score})
                print(step, group, task, score["success_rate"], flush=True)

    def mean(rows: list[dict]) -> float | None:
        return round(float(np.mean([r["success_rate"] for r in rows])), 4) if rows else None

    summary = {
        step: {
            "all": mean(rows),
            **{group: mean([r for r in rows if r["group"] == group]) for group in args.groups},
            "practised": mean([r for r in rows if r["practised"]]),
            "never_practised": mean([r for r in rows if not r["practised"]]),
        }
        for step, rows in results.items()
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "tasks": results}, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
