#!/usr/bin/env python3
"""Validate the Colab notebook, datasets, checkpoint transitions and mock RL adapter without training.

    python scripts/validate_training_pipeline.py --datasets runtime/datasets --report runtime/validation/notebook_validation.json

Exit status is non-zero when a required check fails. No model is downloaded, no GPU is used and
no optimizer step is taken.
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
    parser.add_argument("--datasets", default="runtime/datasets")
    parser.add_argument("--report", default="runtime/validation/notebook_validation.json")
    parser.add_argument("--no-data", action="store_true", help="skip dataset checks when no generated data exists yet")
    args = parser.parse_args()
    from zion_agent.training.notebook_validation import validate_notebook_workflow, write_validation_report

    root = Path.cwd()
    datasets = (root / args.datasets) if not Path(args.datasets).is_absolute() else Path(args.datasets)
    report = validate_notebook_workflow(root, datasets_dir=datasets)
    path = write_validation_report(report, root / args.report if not Path(args.report).is_absolute() else args.report)
    summary = {key: value.get("ok") for key, value in report.items() if isinstance(value, dict) and "ok" in value}
    print(json.dumps({"report": str(path), "checks": summary, "data_ok": report.get("data_ok")}, indent=1))
    ok = bool(report.get("ok")) and (bool(report.get("data_ok")) or args.no_data)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
