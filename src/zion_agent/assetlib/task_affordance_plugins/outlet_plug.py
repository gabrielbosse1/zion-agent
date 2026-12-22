"""Physics/visual cleanup for the outlet_plug task's US plug asset.

The procedural US plug shipped an extra full-length ``*_bbox_collider`` visual
box (a black rectangular proxy) on top of the real body, face, prongs and cable
geometry.  That proxy hid the actual housing/prong shape from RGB-D cameras and
placed the body's inertial origin at local y=0, outside the real housing
support polygon, so the plug tipped onto one edge after spawning.

This plugin only removes that occluding proxy visual for ``power_plug_us`` and
moves the inertial origin into the real housing/face/prong mass centre so the
plug rests flat on its real colliders.  It adds no markers or grip aids.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET


def apply(body: ET.Element, prefix: str, asset_id: str) -> None:
    """Adjust the copied ``power_plug_us`` body before scene compilation."""
    if asset_id != "power_plug_us":
        return
    for child in list(body):
        if child.tag != "geom":
            continue
        name = str(child.get("name") or "")
        group = str(child.get("group") or "")
        if "bbox_collider" in name and group != "3":
            body.remove(child)
    for child in body:
        if child.tag == "inertial":
            # Mass-weighted centre of the real body/face/prong colliders
            # (0.035/-0.02825, 0.010/-0.04525, 2*0.002/-0.06025) -> y=-0.0343.
            child.set("pos", "0 -0.0343 0.016")
            break
