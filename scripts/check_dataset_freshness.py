#!/usr/bin/env python3
"""Refuse stale datasets: fail when dataset-affecting code drifted from the stamp.

Runs in seconds (no MuJoCo, no SAM). Enforced by:
  * the ``basic.yml`` quality job (every PR and push to ``main``),
  * ``dataset-freshness.yml`` on pushes to ``main``,
  * ``.githooks/pre-push`` locally (``git config core.hooksPath .githooks``).

Usage:
    python scripts/check_dataset_freshness.py            # exit 1 when stale
    python scripts/check_dataset_freshness.py --write-stamp   # after a rebuild
    python scripts/check_dataset_freshness.py --json     # machine-readable report
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from zion_agent.training.dataset_stamp import (
    DEFAULT_STAMP_PATH,
    check_stamp,
    rebuild_instructions,
    write_stamp,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stamp", default=str(DEFAULT_STAMP_PATH), help="dataset stamp file")
    parser.add_argument("--write-stamp", action="store_true", help="rewrite the stamp from the current tree")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    args = parser.parse_args(argv)

    if args.write_stamp:
        stamp = write_stamp(args.stamp)
        print(
            f"Wrote {args.stamp} from commit {stamp['built_from_commit']} ({stamp['trajectory_count']} trajectories)."
        )
        print("Commit this stamp together with the rebuilt dataset/trajectory changes.")
        return 0

    report = check_stamp(args.stamp)
    if args.json:
        print(json.dumps(report.to_dict(), indent=1, sort_keys=True))
    if report.fresh:
        if not args.json:
            print(
                f"Dataset stamp is fresh (built from {report.stamp_commit[:12] or 'unknown'}; "
                f"HEAD {report.head_commit[:12] or 'unknown'})."
            )
        return 0
    if report.missing:
        print(f"Dataset stamp is missing: {args.stamp}", file=sys.stderr)
    elif report.malformed:
        print(f"Dataset stamp is malformed: {report.malformed}", file=sys.stderr)
    print(rebuild_instructions(report), file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
