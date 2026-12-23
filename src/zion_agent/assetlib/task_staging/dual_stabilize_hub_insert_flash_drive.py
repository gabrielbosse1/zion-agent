"""Task-local staging for dual-arm hub hold + USB flash insertion.

Stages the real ``usb_hub_tight_4port`` and ``usb_flash_drive`` so both robot
arms can reach them with clean, collision-free approach directions while the
flash nose stays aligned with the hub port normal:

* hub rotated to local yaw 60 deg (port normal facing -30 deg on table),
* flash placed along that port normal 0.08 m from the port mouth, rotated to
  local yaw -30 deg so its steel USB-A shell points straight back at the port.
"""

from __future__ import annotations

from typing import Any

HUB_LOCAL = (0.0800, -0.2000, 60.0)
FLASH_LOCAL = (0.1375, -0.2893, -30.0)


def apply(fixtures: list[dict[str, Any]], objects: list[dict[str, Any]]) -> None:
    """Mutate placement records for the real hub and flash assets."""
    for rec in objects:
        aid = str(rec.get("asset_id") or "")
        if aid == "usb_hub_tight_4port":
            rec["local_x"], rec["local_y"], rec["yaw_local_deg"] = HUB_LOCAL
        elif aid == "usb_flash_drive":
            rec["local_x"], rec["local_y"], rec["yaw_local_deg"] = FLASH_LOCAL
