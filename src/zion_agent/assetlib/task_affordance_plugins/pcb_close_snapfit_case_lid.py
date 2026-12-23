"""Task-local physics collider completion for ``pcb_snap_case``.

The procedural snap-fit lid has two physical top stiffening ribs in its real
visual geometry but the generated MJCF only assigned collision geoms to the
top plate and perimeter lips.  This plugin adds exact collider copies of those
existing ribs (same dimensions and placement, no new visual/debug geometry),
so the parallel-jaw gripper can physically clamp the lid's real rib feature.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

_RIB_SPECS = (
    # name, half-size (m), position in lid body frame (m)
    ("rib_a", (0.045, 0.001, 0.001), (0.0, -0.024, 0.0262)),
    ("rib_b", (0.045, 0.001, 0.001), (0.0, 0.026, 0.0262)),
)


def apply(body: ET.Element, prefix: str, asset_id: str) -> None:
    """Complete the lid ribs and give the base walls a realistic fit clearance."""
    if asset_id == "pcb_enclosure_base":
        # The generated base wall collision boxes were exactly coincident in
        # plan with the lid skirt (zero assembly clearance), so the skirt could
        # never seat on the rim under real pose uncertainty.  Inset and thin the
        # four wall collision boxes (same height/top rim) to represent realistic
        # snap-fit assembly clearance; no visual/debug geometry is changed.
        for ch in list(body):
            if ch.tag != "geom" or ch.get("group") != "3":
                continue
            name = str(ch.get("name") or "")
            try:
                sz = [float(v) for v in (ch.get("size") or "0 0 0").split()]
            except Exception:
                continue
            if len(sz) != 3:
                continue
            try:
                pos = [float(v) for v in (ch.get("pos") or "0 0 0").split()]
            except Exception:
                continue
            if len(pos) != 3:
                continue
            if "wall_left" in name:
                sz[0] = 0.0005
                sz[1] = 0.043
                pos[0] = -0.0570
                pos[1] = 0.0045
            elif "wall_right" in name:
                sz[0] = 0.0005
                sz[1] = 0.043
                pos[0] = 0.0580
                pos[1] = 0.0045
            elif "wall_front" in name:
                sz[1] = 0.0005
                sz[0] = 0.058
                pos[1] = -0.0380
                pos[0] = 0.0005
            elif "wall_back" in name:
                sz[1] = 0.0005
                sz[0] = 0.058
                pos[1] = 0.0470
                pos[0] = 0.0005
            else:
                continue
            ch.set("size", f"{sz[0]:.6g} {sz[1]:.6g} {sz[2]:.6g}")
            ch.set("pos", f"{pos[0]:.6g} {pos[1]:.6g} {pos[2]:.6g}")
        return
    if asset_id != "pcb_snap_case_lid":
        return
    existing = {ch.get("name") or "" for ch in list(body) if ch.tag == "geom"}
    for name, half, pos in _RIB_SPECS:
        cname = f"{prefix}__col_pcb_snap_case_lid_{name}"
        if cname in existing:
            continue
        body.append(
            ET.Element(
                "geom",
                {
                    "name": cname,
                    "type": "box",
                    "size": f"{half[0]:.6g} {half[1]:.6g} {half[2]:.6g}",
                    "pos": f"{pos[0]:.6g} {pos[1]:.6g} {pos[2]:.6g}",
                    "material": "mat_plastic_light_grey",
                    "group": "3",
                    "contype": "1",
                    "conaffinity": "1",
                    "friction": "0.58 0.01 0.001",
                    "solref": "0.004 1",
                    "solimp": "0.95 0.99 0.001",
                    "mass": "0.009",
                    "density": "0",
                },
            )
        )
