"""Physics-only collider tolerance tweak for dual_pcb_snap_lid.

The procedural lid/base pair is a thin-walled snap-fit tray.  Keep the real
lid/base wall dimensions and mating cavity while trimming the hidden collider
envelope by ~1.5 mm per side on the narrow axis so the 100 mm parallel-jaw
gripper can physically straddle the real lid rim from above without changing
any visual geometry, mass, friction or snap-fit seating alignment.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET


def apply(body: ET.Element, prefix: str, asset_id: str) -> None:
    """Adjust hidden collider dimensions for assembly/grip clearance."""
    if asset_id == "pcb_snap_case_lid":
        for ch in list(body):
            if ch.tag != "geom" or ch.get("group") != "3":
                continue
            name = ch.get("name") or ""
            try:
                sizes = [float(v) for v in (ch.get("size") or "").split()]
                pos = [float(v) for v in (ch.get("pos") or "0 0 0").split()]
            except Exception:
                continue
            if len(sizes) != 3 or len(pos) != 3:
                continue
            if "lid_top" in name:
                # Narrow-axis outer envelope 98.5 mm (visual 102 mm, 1.75 mm clearance per side).
                sizes[1] = 0.04925
            elif "lid_lip_front" in name or "lid_lip_back" in name:
                sign = -1.0 if pos[1] < 0 else 1.0
                # Inner cavity half-width 49 mm (1 mm assembly clearance per side);
                # outer envelope stays 98.5 mm for the parallel-jaw rim grip.
                sizes[1] = 0.000125
                pos[1] = sign * 0.049125
            elif "lid_lip_left" in name or "lid_lip_right" in name:
                # Thin X wall: ~1.25 mm clearance per side around the base ends.
                sizes[0] = 0.00025
                # Keep side lip length within the trimmed top plate.
                sizes[1] = min(sizes[1], 0.045)
            ch.set("size", " ".join(f"{v:.6g}" for v in sizes))
            ch.set("pos", " ".join(f"{v:.6g}" for v in pos))
    elif asset_id == "pcb_enclosure_base":
        # Keep base collider dimensions unchanged; lid cavity carries the tolerance.
        return
