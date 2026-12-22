"""Task-local physics collider completion for ``headphone_plug_35mm``.

The visible 3.5 mm TRS plug asset already models a rubber strain-relief boot
(three boot ribs behind the metal barrel collar), but its generated collision
set only contained tip/ring/sleeve/collar and the cable.  This plugin adds
invisible convex cylinder colliders matching the real moulded boot ribs so
the gripper can hold the actual connector strain relief (not an artificial
grip aid) and seat the plug fully without the fingers entering the audio
interface front wall.  No visual/marker geometry is added.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

# Invisible physics colliders matching the visible rubber boot ribs in the
# asset MJCF (same pos/quat/size; half-length extended 1 mm to close the
# sub-millimetre moulded gaps between adjacent ribs).
_BOOT_RIBS = (
    ("boot_rib_a", "0.0034 0.0025", "-0.04085 -0.01015 0.0038"),
    ("boot_rib_b", "0.0030 0.0025", "-0.03705 -0.01015 0.0038"),
    ("boot_rib_c", "0.0027 0.0025", "-0.03305 -0.01015 0.0038"),
)


def apply(body: ET.Element, prefix: str, asset_id: str) -> None:
    """Append realistic boot-rib colliders for the headphone plug body."""
    if asset_id != "headphone_plug_35mm":
        return
    existing = {g.get("name") for g in body.findall("geom")}
    for name, size, pos in _BOOT_RIBS:
        gname = f"{prefix}__col_{name}"
        if gname in existing:
            continue
        ET.SubElement(
            body,
            "geom",
            {
                "name": gname,
                "type": "cylinder",
                "size": size,
                "pos": pos,
                "quat": "0.707107 0 0.707107 0",
                "group": "3",
                "contype": "1",
                "conaffinity": "1",
                "mass": "0.0008",
                "friction": "0.85 0.02 0.002",
                "solref": "0.004 1",
                "solimp": "0.95 0.99 0.001",
            },
        )
