"""Physics-only collider upgrade for the Ethernet patch task.

The ``ethernet_cable_1m`` visual asset models each RJ45 connector with a
strain-relief boot behind the housing (three stepped rubber/plastic cylinders
around local x=-0.13..-0.14).  The base asset only emitted colliders for the
cable run and the two connector housings, leaving the visible boot physically
absent.  Add realistic box colliders matching those boot cylinders so the real boot
exists physically without adding any visual geometry.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET


def _col(prefix: str, name: str, size: str, pos: str, mass: float = 0.004) -> ET.Element:
    return ET.Element(
        "geom",
        {
            "type": "box",
            "size": size,
            "pos": pos,
            "name": f"{prefix}__{name}",
            "group": "3",
            "contype": "1",
            "conaffinity": "1",
            "mass": f"{mass:.5g}",
            "rgba": "0 0 0 0",
            "friction": "1.2 0.05 0.01",
            "solref": "0.004 1",
            "solimp": "0.95 0.99 0.001",
        },
    )


def apply(body: ET.Element, prefix: str, asset_id: str) -> None:
    if asset_id != "ethernet_cable_1m":
        return
    existing = {str(ch.get("name") or "") for ch in body if ch.tag == "geom"}
    # Match the visual boot: x in [-0.1423, -0.1278] at connector A and
    # [+0.1278, +0.1423] at connector B, y +-0.005 m, z 0.0051..0.0151 m.
    for tag, x in (("a", -0.135), ("b", 0.135)):
        nm = f"{prefix}__boot_{tag}_col"
        if nm in existing:
            continue
        body.append(_col(prefix, f"boot_{tag}_col", "0.0075 0.0050 0.0050", f"{x:.4f} 0 0.0101"))
