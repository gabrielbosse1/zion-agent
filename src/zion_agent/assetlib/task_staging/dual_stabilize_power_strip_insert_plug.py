"""Task-local staging for dual_strip_plug.

Stage the flat US plug diagonally (240 deg yaw) at a reachable bench
location beside the right arm so the right gripper can clamp the actual
housing across its width and rotate it into the hollow outlet without
leaving the wrist joint limits.
"""

from __future__ import annotations

from typing import Any


def apply(fixtures: list[dict[str, Any]], objects: list[dict[str, Any]]) -> None:
    for rec in objects:
        if rec.get("asset_id") == "power_plug_us":
            rec["yaw_local_deg"] = 240.0
            rec["local_x"] = 0.2823
            rec["local_y"] = -0.2680
