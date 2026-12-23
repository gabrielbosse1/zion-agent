#!/usr/bin/env python3
"""Run the Zion Agent resource benchmark and write JSON/Markdown reports.

Examples::

    scripts/benchmark.sh                               # quick-free full run, fallback baseline
    .venv/bin/python scripts/benchmark.py --quick
    .venv/bin/python scripts/benchmark.py --sam-provider remote --out docs
    .venv/bin/python scripts/benchmark.py --sam-provider local_transformers   # loads real SAM 3.1 if admitted

The benchmark uses the real MuJoCo simulation and harness in one process and never downloads or loads
SAM 3.1 / SmolVLA weights unless explicitly requested with --sam-provider (and the admission check passes).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from zion_agent.benchmarks.runner import render_markdown, run_benchmarks, write_reports


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Zion Agent resource benchmark")
    parser.add_argument("--quick", action="store_true", help="Fewer iterations (fast smoke run)")
    parser.add_argument(
        "--sam-provider",
        default=None,
        help="Perception provider to benchmark (fallback, remote, local_transformers, local_subprocess)",
    )
    parser.add_argument("--out", default=None, help="Directory for benchmark_results.json/.md")
    parser.add_argument("--keep-temp", action="store_true")
    args = parser.parse_args(argv)
    result = run_benchmarks(
        quick=args.quick, sam_provider=args.sam_provider, out_dir=args.out, keep_temp=args.keep_temp
    )
    print(render_markdown(result))
    if args.out:
        jp, mp = write_reports(result, args.out)
        print(f"Reports written to {jp} and {mp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
