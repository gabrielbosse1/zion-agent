#!/usr/bin/env python3
"""Test the untrained model and training checkpoints on whole tasks in simulation.

    python scripts/evaluate_tasks.py --config configs/training.yaml --models base sft/step_000100 --film

"base" is the model without an adapter. Run it again to continue an interrupted test.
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
    parser.add_argument("--models", nargs="+", required=True, help='"base" or checkpoints such as sft/step_000100')
    parser.add_argument("--tasks", nargs="+", help="default: the tasks of the GRPO stage")
    parser.add_argument("--attempts", type=int, default=2, help="per task")
    parser.add_argument("--film", action="store_true", help="record every attempt")
    parser.add_argument("--out", default="runtime/task-eval")
    args = parser.parse_args()

    import torch

    from zion_agent.config import load_config
    from zion_agent.perception.sam31 import ensure_weights
    from zion_agent.training.checkpointing import verify
    from zion_agent.training.lora_adapter import adapter_state_dict, load_adapter_state_dict
    from zion_agent.training.qwen35_model import load_qwen35_model
    from zion_agent.training.reconstruct import SharedSam
    from zion_agent.training.task_eval import FilmedEnvironment, evaluate_tasks

    cfg = load_config(args.config).training
    config = cfg.stage("grpo")
    folders = {m: Path(cfg.output_dir) / "checkpoints" / m for m in args.models if m != "base"}
    for folder in folders.values():
        verify(folder)
    loaded = load_qwen35_model(
        cfg.model.model_id,
        cfg.model.revision,
        adapter_mode="lora",
        lora_rank=cfg.model.lora_rank,
        lora_alpha=cfg.model.lora_alpha,
        lora_dropout=0.0,
        include_vision=cfg.model.include_vision,
        train_linear_attention=cfg.model.train_linear_attention,
        dtype=cfg.model.dtype,
        gradient_checkpointing=False,
    )
    loaded.model.eval()
    untrained = adapter_state_dict(loaded.model)  # a new adapter changes nothing
    tasks = args.tasks or config.tasks
    sam = SharedSam(ensure_weights(ROOT / "models/sam3.1"))
    out = Path(args.out)
    env = FilmedEnvironment(
        tasks[0],
        robot_model=config.robots[0],
        data_dir=out / "env",
        render_width=config.render_width,
        render_height=config.render_height,
        sam=sam,
    )
    summaries = {}
    try:
        for model in args.models:
            state = untrained
            if model != "base":
                state = torch.load(folders[model] / "adapter_state.pt", map_location="cpu", weights_only=True)
            load_adapter_state_dict(loaded.model, state)
            summaries[model] = evaluate_tasks(
                env, loaded, config, out / model, tasks=tasks, attempts=args.attempts, film=args.film
            )
    finally:
        env.close()
        sam.release()
    (out / "summary.json").write_text(json.dumps(summaries, indent=1), encoding="utf-8")
    print(json.dumps(summaries, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
