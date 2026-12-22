"""Scene-builder staging hook (source task id) mirroring ``dual_hub_usb``."""

from __future__ import annotations

from typing import Any


def apply(fixtures: list[dict[str, Any]], objects: list[dict[str, Any]]) -> None:
    """Shift the USB hub staging position inside the shared dual-arm reach."""
    for rec in list(fixtures) + list(objects):
        if rec.get("asset_id") == "usb_hub_tight_4port":
            rec["local_x"] = float(rec.get("local_x", 0.0)) + 0.070
            return
