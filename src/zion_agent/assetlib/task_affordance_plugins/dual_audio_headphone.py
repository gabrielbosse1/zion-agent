"""Physics-only collider upgrade for the dual_audio_headphone task.

The procedural 3.5 mm headphone plug asset visualises a molded strain-relief
boot (three tapered rubber ribs) between the aluminium barrel collar and the
cable, but the base asset only shipped collision cylinders for the metal tip,
rings, sleeve and collar.  This plugin adds a single invisible collider that
matches the visible boot envelope so the right gripper can genuinely clamp the
real plug boot/collar without passing through the rendered rubber geometry.
No coloured markers, grip beads, handles or other visual aids are added.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET


def apply(body: ET.Element, prefix: str, asset_id: str) -> None:
    if asset_id != "headphone_plug_35mm":
        return
    name = f"{prefix}__grip_boot_col"
    for ch in body:
        if ch.get("name") == name:
            return
    # Visual boot ribs: centered at local x -0.04085, -0.03705, -0.03305 with
    # radii 0.0034, 0.0030, 0.0027 -> envelope centre x=-0.0367, half-length
    # 0.00565, radius 0.0034, axis along local X (quat rotates Z -> X).
    ET.SubElement(
        body,
        "geom",
        {
            "name": name,
            "type": "cylinder",
            "size": "0.0034 0.00565",
            "pos": "-0.0367 -0.01015 0.0038",
            "quat": "0.707107 0 0.707107 0",
            "group": "3",
            "contype": "1",
            "conaffinity": "1",
            "mass": "0.002",
            "friction": "0.6 0.01 0.001",
            "solref": "0.004 1",
            "solimp": "0.95 0.99 0.001",
            "material": "mat_rubber_black",
        },
    )
