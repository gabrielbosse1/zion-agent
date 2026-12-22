"""Task-local physical staging for the inline ball-valve installation scene.

The mechanical assembly jig is the real target fixture.  Its default placement
in the sampled layout sits outside the single arm's conservative reach envelope
and overlaps the bench front area; move it to the reachable centre of the bench
so the valve can be physically carried and seated on the jig plate.  No visual
markers or extra geometry are introduced.
"""

from __future__ import annotations

from typing import Any


def apply(fixtures: list[dict[str, Any]], objects: list[dict[str, Any]]) -> None:
    """Refine the physical staging of the jig and valve on the bench."""
    for rec in fixtures:
        if rec.get("asset_id") == "mechanical_assembly_jig":
            rec["local_x"] = 0.10
            rec["local_y"] = -0.015
            rec["yaw_local_deg"] = 180.0
    for rec in objects:
        if rec.get("asset_id") == "valve_ball_handle":
            rec["local_x"] = 0.0004
            rec["local_y"] = -0.2250
            rec["yaw_local_deg"] = 270.0
