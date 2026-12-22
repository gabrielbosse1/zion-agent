"""Staging override for the dual USB hub/cable task.

Moves the compact USB hub 70 mm to the right along the shared bench (local X)
so both the left-holder clamp and the right-arm real-boot grasp/insertion
trajectory lie comfortably inside each arm's conservative workspace.  No
fixtures, markers, handles or extra geometry are added.
"""

from __future__ import annotations

from typing import Any


def apply(fixtures: list[dict[str, Any]], objects: list[dict[str, Any]]) -> None:
    """Shift the USB hub staging position inside the shared dual-arm reach."""
    for rec in list(fixtures) + list(objects):
        if rec.get("asset_id") == "usb_hub_tight_4port":
            rec["local_x"] = float(rec.get("local_x", 0.0)) + 0.070
            return
