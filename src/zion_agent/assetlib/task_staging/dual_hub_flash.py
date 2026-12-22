"""Alias staging module for harness task id ``dual_hub_flash``."""

from __future__ import annotations

from typing import Any

HUB_LOCAL = (0.0800, -0.2000, 60.0)
FLASH_LOCAL = (0.1375, -0.2893, -30.0)


def apply(fixtures: list[dict[str, Any]], objects: list[dict[str, Any]]) -> None:
    for rec in objects:
        aid = str(rec.get("asset_id") or "")
        if aid == "usb_hub_tight_4port":
            rec["local_x"], rec["local_y"], rec["yaw_local_deg"] = HUB_LOCAL
        elif aid == "usb_flash_drive":
            rec["local_x"], rec["local_y"], rec["yaw_local_deg"] = FLASH_LOCAL
