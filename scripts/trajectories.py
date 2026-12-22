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
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list")
    record = sub.add_parser("record")
    record.add_argument("--tasks", nargs="+", required=True)
    record.add_argument("--out", default=str(ROOT / "trajectories"))
    record.add_argument("--max-attempts", type=int, default=6)
    args = parser.parse_args()

    from zion_agent.training.tasks_v2 import TASKS_V2

    if args.command == "list":
        print(json.dumps(sorted(TASKS_V2)))
        return 0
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
