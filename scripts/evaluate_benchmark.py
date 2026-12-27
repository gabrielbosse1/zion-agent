#!/usr/bin/env python3
"""Evaluate base Qwen3.5 and any training-stage checkpoint on the held-out benchmark suite.

    python scripts/evaluate_benchmark.py --models base sft/step_000060 rtpo/step_000030 --families drawer_opening drawer_closing
    python scripts/evaluate_benchmark.py --models base --server http://127.0.0.1:8770 --families sorting --attempts 1

Results and per-family metrics are written under --out; nothing is trained.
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
        "--models",
        nargs="+",
        required=True,
        help='"base" or checkpoint refs such as sft/step_000060, rtpo/step_000030, rl/step_000010',
    )
    parser.add_argument("--families", nargs="*", default=[], help="default: all benchmark families")
    parser.add_argument("--attempts", type=int, default=1)
    parser.add_argument("--seeds-per-task", type=int, default=1)
    parser.add_argument("--seed-base", type=int, default=10_000)
    parser.add_argument(
        "--robots", nargs="*", default=["rebot_b601_rs"], help="robot models (default robot configuration)"
    )
    parser.add_argument("--tasks", nargs="*", default=None, help="override tasks within each family")
    parser.add_argument("--max-turns", type=int, default=30)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--max-prompt-tokens", type=int, default=12288)
    parser.add_argument("--server", default="", help="address of scripts/model_server.py")
    parser.add_argument("--out", default="runtime/evaluation/benchmark")
    parser.add_argument("--list", action="store_true", help="list benchmark families and held-out cases, do not run")
    args = parser.parse_args()

    from zion_agent.training.benchmark_suite import (
        BENCHMARK_FAMILIES,
        benchmark_cases,
        compare_models,
        evaluate_benchmark_model,
    )

    cases = benchmark_cases(
        families=args.families or None,
        attempts=args.attempts,
        seeds_per_task=args.seeds_per_task,
        seed_base=args.seed_base,
        robots={f"robot_{i}": robot for i, robot in enumerate(args.robots)},
        tasks=args.tasks,
    )
    if args.list:
        print(json.dumps({"families": list(BENCHMARK_FAMILIES), "cases": [case.to_dict() for case in cases]}, indent=1))
        return 0
    import torch

    from zion_agent.config import load_config
    from zion_agent.perception.sam31 import ensure_weights
    from zion_agent.training.checkpointing import verify_tool_user
    from zion_agent.training.lora_adapter import adapter_state_dict, load_adapter_state_dict
    from zion_agent.training.qwen35_model import load_qwen35_model
    from zion_agent.training.reconstruct import SharedSam
    from zion_agent.training.served import ServedQwen, ServedSam
    from zion_agent.training.settings import GRPOConfig
    from zion_agent.training.task_eval import FilmedEnvironment

    cfg = load_config(args.config).training
    config = cfg.stage("grpo") if "grpo" in cfg.to_dict() else GRPOConfig()
    config.max_turns = args.max_turns
    config.max_new_tokens = args.max_new_tokens
    config.max_prompt_tokens = args.max_prompt_tokens
    folders = {m: Path(cfg.output_dir) / "checkpoints" / m for m in args.models if m != "base"}
    for folder in folders.values():
        verify_tool_user(folder)
    sam: object
    loaded: object = None
    if args.server:
        sam = ServedSam(args.server)
    else:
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
        untrained = adapter_state_dict(loaded.model)
        sam = SharedSam(ensure_weights(ROOT / "models/sam3.1"))
    out = Path(args.out)
    envs: dict[str, object] = {}

    def env_factory(_family: str, robot_model: str):
        if robot_model not in envs:
            envs[robot_model] = FilmedEnvironment(
                "pick_place",
                robot_model=robot_model,
                data_dir=out / f"env_{robot_model}",
                render_width=config.render_width,
                render_height=config.render_height,
                sam=sam,
            )
            envs[robot_model].film = None  # film only when requested by a future flag
        return envs[robot_model]

    summaries = {}
    try:
        for model in args.models:
            if args.server:
                loaded = ServedQwen(args.server, folders.get(model, ""))
            else:
                state = untrained
                if model != "base":
                    state = torch.load(folders[model] / "adapter_state.pt", map_location="cpu", weights_only=True)
                load_adapter_state_dict(loaded.model, state)
            summaries[model] = evaluate_benchmark_model(env_factory, loaded, config, cases, out / model, model=model)
    finally:
        for env in envs.values():
            env.close()
        if callable(getattr(sam, "release", None)):
            sam.release()
    comparison = compare_models(summaries)
    (out / "comparison.json").write_text(
        json.dumps(comparison, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {"summaries": {k: v.get("by_family") for k, v in summaries.items()}, "comparison": comparison},
            indent=1,
            default=str,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
