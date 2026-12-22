"""Physical collider completion for the precision screwdriver steel tip.

The original precision screwdriver asset models the blue handle and steel
shaft as collision bodies, while the flat steel tip box is visual-only.  For
the DIN terminal screw task the real tip must contact the real hinged screw
slot, so this plugin adds an invisible physics collider that exactly matches
the existing visual tip geometry (no new visuals, no grip aids, no markers).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET


def apply(body: ET.Element, prefix: str, asset_id: str) -> None:
    """Add the real tip-box collision geom to the precision screwdriver body."""
    if asset_id != "precision_screwdriver":
        return
    name = f"{prefix}__col_precision_screwdriver_tip"
    for child in body:
        if child.tag == "geom" and child.get("name") == name:
            return
    geom = ET.Element(
        "geom",
        {
            "name": name,
            "type": "box",
            "size": "0.005 0.002 0.001",
            "pos": "0.07325 0 0.003",
            "group": "3",
            "contype": "1",
            "conaffinity": "1",
            "mass": "0.0005",
            "friction": "0.9 0.02 0.002",
            "solref": "0.004 1",
            "solimp": "0.95 0.99 0.001",
        },
    )
    body.append(geom)
