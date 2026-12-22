#!/usr/bin/env python3
"""Record tool-call trajectories, or rebuild observations from the committed ones.

    scripts/trajectories.py list                          # task ids as JSON (used by CI)
    scripts/trajectories.py record --tasks pick_place     # scripted experts; no LLM
    scripts/trajectories.py rebuild --out runtime/dataset # MuJoCo + SAM 3.1 -> samples
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def rebuild_dataset(args: argparse.Namespace) -> int:
    """Replay trajectories with SAM 3.1 and write training samples."""
    from zion_agent.perception.sam31 import ensure_weights
    from zion_agent.training import trajectories as store
    from zion_agent.training.reconstruct import ReconstructionError, SharedSam, merge_parts, rebuild_task

    records = [store.load(t, args.trajectories) for t in args.tasks] if args.tasks else store.load_all(args.trajectories)
    sam = SharedSam(ensure_weights(args.sam_dir))
    parts, failed = Path(args.out) / "parts", 0
    for record in records:
        started = time.time()
        try:
            result = rebuild_task(record, parts, sam=sam)
            print(json.dumps({**result, "seconds": round(time.time() - started)}), flush=True)
        except ReconstructionError as exc:
            failed += 1
            print(f"FAILED {record['task_id']}: {exc}", file=sys.stderr, flush=True)
    sam.release()
    if failed:
        return 1
    if not args.parts_only:
        print(json.dumps(merge_parts(parts, Path(args.out) / "sft", [r["task_id"] for r in records])))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list")
    record = sub.add_parser("record")
    record.add_argument("--tasks", nargs="+", required=True)
    record.add_argument("--out", default=str(ROOT / "trajectories"))
    record.add_argument("--max-attempts", type=int, default=6)
    rebuild = sub.add_parser("rebuild")
    rebuild.add_argument("--tasks", nargs="+", help="default: every committed trajectory")
    rebuild.add_argument("--trajectories", default=str(ROOT / "trajectories"))
    rebuild.add_argument("--out", default=str(ROOT / "runtime" / "dataset"))
    rebuild.add_argument("--sam-dir", default="models/sam3.1")
    rebuild.add_argument("--parts-only", action="store_true", help="do not merge the per-task parts")
    args = parser.parse_args()

    from zion_agent.training.tasks_v2 import TASKS_V2

    if args.command == "list":
        print(json.dumps(sorted(TASKS_V2)))
        return 0
    if args.command == "rebuild":
        return rebuild_dataset(args)
    from zion_agent.training.recording import RecordingError, record_trajectory
    from zion_agent.training.trajectories import save

    failed = 0
    for task_id in args.tasks:
        with tempfile.TemporaryDirectory(prefix="zion_record_") as work:
            try:
                print("wrote", save(record_trajectory(task_id, work, max_attempts=args.max_attempts), args.out))
            except RecordingError as exc:
                failed += 1
                print(f"FAILED {exc}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
