"""Compact open-top sorting bin for the Blender asset pipeline.

Add this script's directory to Blender's Python path, then call ``build()``
(or ``build(color="red")``). It creates only the visible mesh in the active
collection. Collision metadata uses full XYZ box sizes, not MJCF half sizes.
All dimensions are in metres, Z up, with the origin at the bottom centre.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from bpy.types import Object

OUTER_SIZE_M = (0.146, 0.116, 0.068)
WALL_THICKNESS_M = 0.004
FLOOR_TOP_M = 0.007
RIM_TOP_M = OUTER_SIZE_M[2]

_LENGTH, _WIDTH, _HEIGHT = OUTER_SIZE_M
_WALL_HEIGHT = _HEIGHT - FLOOR_TOP_M
_WALL_Z = FLOOR_TOP_M + _WALL_HEIGHT / 2
_WALL_X = (_LENGTH - WALL_THICKNESS_M) / 2
_WALL_Y = (_WIDTH - WALL_THICKNESS_M) / 2
_INNER_LENGTH = _LENGTH - 2 * WALL_THICKNESS_M
_INNER_WIDTH = _WIDTH - 2 * WALL_THICKNESS_M
OPENING_SIZE_M = (_INNER_LENGTH, _INNER_WIDTH)

# Match the shared asset metadata convention: full size and local centre position.
# The X walls fit between the Y walls so adjacent boxes only meet at their faces.
COLLIDERS = (
    {"name": "floor", "type": "box", "size": (_LENGTH, _WIDTH, FLOOR_TOP_M), "pos": (0.0, 0.0, FLOOR_TOP_M / 2)},
    {
        "name": "wall_y_neg",
        "type": "box",
        "size": (_LENGTH, WALL_THICKNESS_M, _WALL_HEIGHT),
        "pos": (0.0, -_WALL_Y, _WALL_Z),
    },
    {
        "name": "wall_y_pos",
        "type": "box",
        "size": (_LENGTH, WALL_THICKNESS_M, _WALL_HEIGHT),
        "pos": (0.0, _WALL_Y, _WALL_Z),
    },
    {
        "name": "wall_x_neg",
        "type": "box",
        "size": (WALL_THICKNESS_M, _INNER_WIDTH, _WALL_HEIGHT),
        "pos": (-_WALL_X, 0.0, _WALL_Z),
    },
    {
        "name": "wall_x_pos",
        "type": "box",
        "size": (WALL_THICKNESS_M, _INNER_WIDTH, _WALL_HEIGHT),
        "pos": (_WALL_X, 0.0, _WALL_Z),
    },
)

_PLASTIC_COLORS = {"blue": (0.06, 0.24, 0.68), "red": (0.72, 0.07, 0.07)}


def build(*, color: str = "blue") -> list[Object]:
    """Create one matte molded-plastic shell; do not build collision meshes."""
    from common import apply_all_transforms, boolean_difference, get_material, make_box

    rgb = _PLASTIC_COLORS[color]
    name = f"roadmap_sorting_bin_{color}"
    plastic = get_material(f"{name}_plastic", rgb, roughness=0.56)
    shell = make_box(name, OUTER_SIZE_M, (0.0, 0.0, _HEIGHT / 2), bevel=0.0012, segments=3, material=plastic)

    # Carve after rounding the exterior so no bevel or decoration intrudes into
    # the nominal cavity. The cutter goes through the rim but not the floor.
    cutter_height = _WALL_HEIGHT + WALL_THICKNESS_M
    cutter = make_box(
        f"{name}_cavity",
        (*OPENING_SIZE_M, cutter_height),
        (0.0, 0.0, FLOOR_TOP_M + cutter_height / 2),
        material=plastic,
    )
    shell.select_set(True)
    boolean_difference(shell, cutter)
    apply_all_transforms(shell)
    return [shell]
