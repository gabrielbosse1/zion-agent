#!/usr/bin/env python3
"""Download selected MuJoCo Menagerie robot directories without cloning the repo.

Examples:
    python scripts/fetch_menagerie_models.py --vendor-selected
    python scripts/fetch_menagerie_models.py --models franka_emika_panda ur5e...
    python scripts/fetch_menagerie_models.py --list-catalog

The fetcher reads the GitHub tree listing and downloads only the requested
robot directory blobs (verified against Git SHA-1).  ``--vendor-selected``
copies the robots covered by the offline test suite into
``src/zion_agent/sim/assets/menagerie``.  Other robots are cached under
``$ZION_AGENT_MENAGERIE_CACHE`` (default ``~/.cache/zion_agent/menagerie``) and
can be used immediately by ``sim://<model_id>/<scene>``.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from zion_agent.sim.menagerie import (
    DEFAULT_REF,
    MENAGERIE_ROBOTS,
    VENDORED_MODELS,
    fetch_menagerie_model,
    list_catalog,
    vendored_root,
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--models", nargs="*", default=None, help="Catalog model ids (or Menagerie directory names) to fetch."
    )
    ap.add_argument(
        "--vendor-selected",
        action="store_true",
        help="Fetch and copy the offline test robot set into the package assets.",
    )
    ap.add_argument("--ref", default=DEFAULT_REF, help="Git ref/SHA (default: pinned ref).")
    ap.add_argument("--list-catalog", action="store_true", help="List supported catalog robots and exit.")
    ap.add_argument("--force", action="store_true", help="Re-copy even if vendored assets already exist.")
    args = ap.parse_args()

    if args.list_catalog:
        for info in list_catalog():
            print(f"{info.model_id:28s} {info.label:34s} {info.estimated_size_mb:6.1f} MB  {','.join(info.tags)}")
        return 0

    models = list(args.models or [])
    if args.vendor_selected:
        for m in VENDORED_MODELS:
            if m not in models:
                models.append(m)
    if not models:
        ap.print_help()
        return 2
    unknown = [m for m in models if m not in MENAGERIE_ROBOTS]
    if unknown:
        print(f"Unknown catalog models: {unknown}", file=sys.stderr)
        return 2

    dest_root = vendored_root()
    for model_id in models:
        info = MENAGERIE_ROBOTS[model_id]
        target = dest_root / info.repo_dir
        if (
            args.vendor_selected
            and target.is_dir()
            and (target / ".zion_agent_menagerie.json").is_file()
            and not args.force
        ):
            print(f"[vendored] {model_id} already present at {target}")
            continue
        print(f"[fetch] {model_id} ({info.repo_dir}) ...", flush=True)
        cached = fetch_menagerie_model(model_id, ref=args.ref)
        print(f"        -> {cached}")
        if args.vendor_selected:
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(cached, target)
            print(f"        vendored to {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
