"""Task-local staging for dual_chassis_nvme (real PCB / NVMe / USB-C cable).

Rotates the real USB-C cable so its long axis is perpendicular to the right
arm's radial approach (plug end toward the robot), letting the parallel jaws
close across the real connector housing width.  No markers or grip aids are
added; only the initial object pose changes.
"""

from __future__ import annotations

from typing import Any


def apply(fixtures: list[dict[str, Any]], objects: list[dict[str, Any]]) -> None:
    for rec in objects:
        if str(rec.get("asset_id") or "") == "usb_cable_usbc":
            rec["local_x"] = 0.24
            rec["local_y"] = -0.255
            rec["yaw_local_deg"] = -90.0
