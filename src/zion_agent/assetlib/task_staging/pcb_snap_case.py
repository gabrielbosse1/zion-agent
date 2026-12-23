"""Task-local staging for the ``pcb_snap_case`` scene.

Rotate the bench-resting snap-fit lid so its long axis is presented at the
natural radial approach heading of the single robot arm (~15 deg), matching
the task's documented "lid yaw varied" staging variation.  Only the lid's
bench pose is adjusted; the real asset, base fixture and physics are unchanged.
"""

from __future__ import annotations

from typing import Any


def apply(fixtures: list[dict[str, Any]], objects: list[dict[str, Any]]) -> None:
    """Rotate the lid on the bench to a reachable presentation yaw."""
    for rec in objects:
        if str(rec.get("asset_id") or "") == "pcb_snap_case_lid":
            rec["yaw_local_deg"] = 195.0
