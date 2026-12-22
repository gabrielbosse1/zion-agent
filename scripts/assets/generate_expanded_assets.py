#!/usr/bin/env python3
"""Generate/merge the procedural primitive object and table assets.

Runs entirely in Python (no Blender, no rendering, no physics stepping).
Writes ``library/objects/<id>/object.xml`` + metadata for every procedural
object spec and ``library/tables/<id>/table.xml`` + metadata for every
procedural work surface, then merges manifest entries.

Run from repo root::

    .venv/bin/python scripts/assets/generate_expanded_assets.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from zion_agent.assetlib import procedural_assets  # noqa: E402


def main() -> int:
    return procedural_assets.main()


if __name__ == "__main__":
    raise SystemExit(main())
