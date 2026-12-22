"""Task-local physical staging for dual_pcb_snap_lid.

The left arm grasps the real PCB at the left of the bench while the right arm
picks the snap-fit lid by clamping its top plate and rim lip from the front
table edge, then carries it to the enclosure base.  The lid is staged near the
front edge so its overhanging rim is physically accessible from the side, and
the base is kept well inside both arms' reachable workspace.
"""

from __future__ import annotations

from typing import Any


def apply(fixtures: list[dict[str, Any]], objects: list[dict[str, Any]]) -> None:
    """Adjust table-local placements without adding any marker/grip geometry."""
    for rec in fixtures:
        if rec.get("asset_id") == "pcb_enclosure_base":
            rec["local_x"] = 0.24
            rec["local_y"] = 0.02
            rec["yaw_local_deg"] = 90.0
            rec["placed"] = True
    for rec in objects:
        if rec.get("asset_id") == "pcb_snap_case_lid":
            rec["local_x"] = 0.40
            rec["local_y"] = -0.405
            rec["yaw_local_deg"] = 180.0
            rec["placed"] = True
