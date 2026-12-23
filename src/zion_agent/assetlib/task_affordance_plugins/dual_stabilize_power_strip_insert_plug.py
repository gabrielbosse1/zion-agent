"""Realistic invisible collider tweak for dual_strip_plug.

The US plug's visual rubber cable tail extends behind the housing and rests
on the bench; without a collider there the plug's centre of mass overhangs the
small body/face contact patch and the plug tips upright.  Adding the matching
cable-tail collider keeps the real plug resting flat on its housing as staged
in the task scene.  No visual/debug geometry is added.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET


def apply(body: ET.Element, prefix: str, asset_id: str) -> None:
    if asset_id != "power_plug_us":
        return
    name = f"{prefix}__plug_cable_col"
    for ch in list(body):
        if ch.tag != "geom":
            continue
        nm = ch.get("name") or ""
        # Remove the asset's opaque visual bounding-box proxy so the real
        # housing/face/prong geometry is observable, and avoid duplicates.
        if nm == name or ("bbox_collider" in nm and ch.get("group") != "3"):
            body.remove(ch)
    body.append(
        ET.Element(
            "geom",
            {
                "name": name,
                "type": "box",
                "size": "0.004 0.0101 0.004",
                "pos": "0 0.0601 0.004",
                "group": "3",
                "contype": "1",
                "conaffinity": "1",
                "mass": "0.006",
                "friction": "0.55 0.01 0.001",
                "solref": "0.004 1",
                "solimp": "0.95 0.99 0.001",
            },
        )
    )
