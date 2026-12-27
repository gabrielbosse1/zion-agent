"""Blender source for a machined two-tier jaw-clearance spacer.

Load in Blender with this directory on the Python path, then call ``build()``.
The asset uses metres, Z up, and a shared origin at the bottom centre.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from common import apply_all_transforms, get_material, make_box

if TYPE_CHECKING:
    from bpy.types import Object


ASSET_ID = "roadmap_clearance_spacer"
DIMENSIONS_M = (0.036, 0.030, 0.014)
EDGE_BREAK_M = 0.0004

# Match the library's box metadata convention: full sizes and centre positions.
COLLIDERS = (
    {"name": "base", "type": "box", "size": (0.036, 0.030, 0.004), "pos": (0.0, 0.0, 0.002), "yaw_deg": 0.0},
    {"name": "pedestal", "type": "box", "size": (0.028, 0.020, 0.010), "pos": (0.0, 0.0, 0.009), "yaw_deg": 0.0},
)


def build() -> list[Object]:
    """Create the two material-bound meshes without resetting or exporting the scene."""
    color = (0.62, 0.65, 0.68)
    material = get_material(f"{ASSET_ID}_satin_aluminum", color, roughness=0.36, metallic=0.85)
    material.diffuse_color = (*color, 1.0)
    parts = []
    for collider in COLLIDERS:
        x, y, height = collider["size"]
        cx, cy, cz = collider["pos"]
        # Bury the pedestal's lower bevel inside the base to avoid a seam.
        # The upper face stays at 14 mm and the overlap is inside the base collider.
        overlap = 0.0005 if collider["name"] == "pedestal" else 0.0
        part = make_box(
            f"{ASSET_ID}_{collider['name']}",
            (x, y, height + overlap),
            (cx, cy, cz - overlap / 2),
            bevel=EDGE_BREAK_M,
            segments=1,
            material=material,
        )
        apply_all_transforms(part)
        parts.append(part)
    return parts
