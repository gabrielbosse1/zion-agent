#!/usr/bin/env python3
"""Organize verified answer sheets and build Stage-2 RTPO preference data.

    python scripts/datasets.py organize --parts runtime/targeted/dataset/parts --out runtime/datasets
    python scripts/datasets.py rtpo --rows runtime/datasets/sft/sft.jsonl --out runtime/datasets/rtpo
    python scripts/datasets.py validate --datasets runtime/datasets
    python scripts/datasets.py summary --datasets runtime/datasets
    python scripts/datasets.py regenerate --configs runtime/datasets/scenario_configs --out runtime/targeted/dataset --server http://127.0.0.1:8770

No training is started here.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def commands() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    organize = sub.add_parser("organize")
    organize.add_argument("--parts", nargs="+", default=["runtime/targeted/dataset/parts"])
    organize.add_argument("--failure-log", nargs="*", default=[])
    organize.add_argument("--out", default="runtime/datasets")
    organize.add_argument("--no-unverified", action="store_true")
    rtpo = sub.add_parser("rtpo")
    rtpo.add_argument("--rows", default="", help="sft.jsonl or a directory with parts")
    rtpo.add_argument("--out", default="runtime/datasets/rtpo")
    rtpo.add_argument("--split-fraction", type=float, default=0.1)
    rtpo.add_argument("--max-pairs-per-row", type=int, default=8)
    validate = sub.add_parser("validate")
    validate.add_argument("--datasets", default="runtime/datasets")
    summary = sub.add_parser("summary")
    summary.add_argument("--datasets", default="runtime/datasets")
    evaluation = sub.add_parser("evaluation")
    evaluation.add_argument("--out", default="runtime/datasets/evaluation")
    evaluation.add_argument("--seeds-per-task", type=int, default=1)
    evaluation.add_argument("--attempts", type=int, default=1)
    regen = sub.add_parser("regenerate")
    regen.add_argument("--configs", default="runtime/datasets/scenario_configs")
    regen.add_argument("--out", default="runtime/targeted/dataset")
    regen.add_argument("--server", default="")
    regen.add_argument("--sam-dir", default="models/sam3.1")
    regen.add_argument("--limit", type=int, default=0)
    return parser


def _organize(args: argparse.Namespace) -> int:
    from zion_agent.training.dataset_org import organize_datasets

    parts = [Path(p) for p in args.parts]
    if len(parts) == 1:
        manifest = organize_datasets(
            parts[0], Path(args.out), failure_logs=args.failure_log, include_unverified=not args.no_unverified
        )
    else:
        # Merge several part folders by pointing the organizer at their common parent is not
        # always safe; copy into a temporary combined view of symlinks instead.
        import tempfile

        with tempfile.TemporaryDirectory(prefix="zion_parts_") as tmp:
            for folder in parts:
                if not folder.is_dir():
                    continue
                for child in sorted(folder.iterdir()):
                    if child.is_dir():
                        link = Path(tmp) / child.name
                        if not link.exists():
                            link.symlink_to(child.resolve(), target_is_directory=True)
            manifest = organize_datasets(
                tmp, Path(args.out), failure_logs=args.failure_log, include_unverified=not args.no_unverified
            )
    print(json.dumps(manifest, indent=1, ensure_ascii=False))
    return 0


def _rtpo(args: argparse.Namespace) -> int:
    from zion_agent.training.rtpo_data import (
        build_preferences,
        build_preferences_from_sft_folder,
        write_preference_dataset,
    )

    rows = args.rows or "runtime/datasets/sft/sft.jsonl"
    if Path(rows).is_dir():
        manifest = build_preferences_from_sft_folder(rows, Path(args.out), split_fraction=args.split_fraction)
    else:
        file = Path(rows)
        if not file.is_file():
            sys.exit(f"Rows file not found: {file}")
        records = build_preferences(
            [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines() if line.strip()],
            split_fraction=args.split_fraction,
            max_pairs_per_row=args.max_pairs_per_row,
        )
        manifest = write_preference_dataset(records, Path(args.out))
    print(json.dumps(manifest, indent=1, ensure_ascii=False))
    return 0


def _validate(args: argparse.Namespace) -> int:
    from zion_agent.training.notebook_validation import validate_organized_dataset

    report = validate_organized_dataset(Path(args.datasets))
    print(json.dumps(report, indent=1, ensure_ascii=False))
    return 0 if report.get("ok") else 1


def _summary(args: argparse.Namespace) -> int:
    file = Path(args.datasets) / "manifest.json"
    if not file.is_file():
        sys.exit(f"No manifest at {file}; run organize first")
    print(file.read_text(encoding="utf-8"))
    return 0


def _evaluation(args: argparse.Namespace) -> int:
    from zion_agent.training.benchmark_suite import BENCHMARK_FAMILIES, benchmark_cases

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cases = benchmark_cases(attempts=args.attempts, seeds_per_task=args.seeds_per_task)
    with (out / "scenarios.jsonl").open("w", encoding="utf-8") as handle:
        for case in cases:
            handle.write(json.dumps(case.to_dict(), sort_keys=True) + "\n")
    manifest = {
        "schema": "zion_agent.evaluation_scenarios.v1",
        "families": list(BENCHMARK_FAMILIES),
        "cases": len(cases),
        "seed_policy": "held-out seeds >= 10000, never used for examples or practice",
        "file": "scenarios.jsonl",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    schema_dir = Path(args.out).parent / "rl"
    schema_dir.mkdir(parents=True, exist_ok=True)
    source = ROOT / "library" / "schemas" / "rl_tool_trajectory.schema.json"
    if source.is_file():
        (schema_dir / "trajectory.schema.json").write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
        (schema_dir / "README.md").write_text(
            "# Future RL trajectories\n\nSchema: `trajectory.schema.json` (`zion_agent.rl_tool_trajectory.v1`).\n"
            "Reward/serialization code: `src/zion_agent/rl/tool_trajectory.py` and `rl/tool_rewards.py`.\n"
            "RL execution is disabled until a future Stage-3 run.\n",
            encoding="utf-8",
        )
    print(json.dumps(manifest, indent=1))
    return 0


def _regenerate(args: argparse.Namespace) -> int:
    """Recreate the verified cases listed in saved scenario configs (resumable, skips existing)."""
    from zion_agent.perception.sam31 import ensure_weights
    from zion_agent.training.reconstruct import SharedSam
    from zion_agent.training.served import ServedSam
    from zion_agent.training.targeted.cases import make_cases
    from zion_agent.training.targeted.layouts import SCENARIOS

    configs = []
    for file in sorted(Path(args.configs).glob("*.json")):
        config = json.loads(file.read_text(encoding="utf-8"))
        scenario = str(config.get("scenario") or "")
        seed = int(config.get("seed") or 0)
        if scenario in SCENARIOS and seed < 10_000:
            configs.append((scenario, seed))
    if args.limit > 0:
        configs = configs[: args.limit]
    if args.server:
        sam = ServedSam(args.server)
    else:
        sam = SharedSam(ensure_weights(Path(args.sam_dir)))
    counts = make_cases(
        configs,
        Path(args.out) / "parts",
        sam=sam,
        log=lambda row: print(json.dumps(row, ensure_ascii=False), flush=True),
    )
    sam.release()
    print(json.dumps(counts))
    return 0 if counts["made"] + counts["there"] else 1


def main() -> int:
    args = commands().parse_args()
    return {
        "organize": _organize,
        "rtpo": _rtpo,
        "validate": _validate,
        "summary": _summary,
        "evaluation": _evaluation,
        "regenerate": _regenerate,
    }[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
