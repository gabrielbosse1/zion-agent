"""Reusable square placement pad for an existing Blender scene."""

from __future__ import annotations

import sys
from pathlib import Path

import bpy

HERE = str(Path(__file__).resolve().parent)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from common import get_material, rounded_rect_outline

ASSET_ID = "roadmap_placement_pad"
DIMENSIONS_M = (0.095, 0.095, 0.005)
# The central 90 mm square lies entirely on the flat top, including the flush trim.
USABLE_SUPPORT_SIZE_M = (0.090, 0.090)
COLLIDERS = (
    {"name": "pad", "type": "box", "size": DIMENSIONS_M, "pos": (0.0, 0.0, DIMENSIONS_M[2] / 2), "yaw_deg": 0.0},
)

_PALETTES = {
    "blue": (0.025, 0.23, 0.45),
    "red": (0.53, 0.055, 0.045),
    "yellow": (0.68, 0.40, 0.035),
}


def _rubber(name: str, color: tuple[float, float, float], roughness: float) -> bpy.types.Material:
    mat = get_material(name, color, roughness=roughness)
    mat.diffuse_color = (*color, 1.0)
    nodes = mat.node_tree.nodes
    if nodes.get("Pad stipple") is None:
        links = mat.node_tree.links
        coords = nodes.new("ShaderNodeTexCoord")
        grain = nodes.new("ShaderNodeTexNoise")
        grain.name = "Pad stipple"
        grain.inputs["Scale"].default_value = 3600.0
        grain.inputs["Detail"].default_value = 2.0
        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.24
        bump.inputs["Distance"].default_value = 0.00006
        links.new(coords.outputs["Object"], grain.inputs["Vector"])
        links.new(grain.outputs["Fac"], bump.inputs["Height"])
        links.new(bump.outputs["Normal"], nodes["Principled BSDF"].inputs["Normal"])
    return mat


def build(*, colorway: str = "blue") -> list[bpy.types.Object]:
    """Link one pad mesh with its origin at the center of the underside."""
    if colorway not in _PALETTES:
        raise ValueError(f"Unknown pad colorway {colorway!r}; expected one of {', '.join(_PALETTES)}")

    name = f"{ASSET_ID}_{colorway}"
    width, depth, height = DIMENSIONS_M
    # Each ring is (inset per side, height, corner radius). The last two rings
    # are coplanar: the dark trim is molded flush, not a raised lip.
    rings = (
        (0.0005, 0.0, 0.0035),
        (0.0, 0.0005, 0.004),
        (0.0, height - 0.001, 0.004),
        (0.001, height, 0.003),
        (0.004, height, 0.0015),
    )
    vertices = []
    for inset, z, radius in rings:
        outline = rounded_rect_outline(width - 2 * inset, depth - 2 * inset, radius)
        vertices.extend((x, y, z) for x, y in outline)
    n = len(vertices) // len(rings)
    faces = [tuple(reversed(range(n)))]
    for level in range(len(rings) - 1):
        lower, upper = level * n, (level + 1) * n
        for i in range(n):
            j = (i + 1) % n
            faces.append((lower + i, lower + j, upper + j, upper + i))
    faces.append(tuple(range(len(vertices) - n, len(vertices))))

    mesh = bpy.data.meshes.new(f"{name}_mesh")
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    mesh.materials.append(_rubber(f"{ASSET_ID}_graphite_trim", (0.026, 0.031, 0.036), 0.90))
    mesh.materials.append(_rubber(f"{name}_grip", _PALETTES[colorway], 0.82))
    mesh.polygons[-1].material_index = 1

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return [obj]
