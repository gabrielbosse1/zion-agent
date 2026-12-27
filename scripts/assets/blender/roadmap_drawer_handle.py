"""Blender source for the compact vertical drawer pull (metres, Z up).

The origin is at the bottom centre of the footprint: X spans -14 to +14 mm,
Y spans +/-7 mm, and Z spans 0 to 32 mm. The mounting plane is X = +14 mm;
the grasp rail is on the -X side. The opening is nominally 15 mm deep (X)
and 20 mm tall (Z), with rounded inside corners at the rail.

COLLIDERS describes three separate MJCF boxes as (name, centre, half-size)
in this same frame. They approximate the bevels without filling the opening.
Attach them to the moving drawer with the visual mesh; fasteners are cosmetic.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import TYPE_CHECKING

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import boolean_difference, get_material, make_cylinder, make_prism
from mathutils import Matrix

if TYPE_CHECKING:
    from bpy.types import Object

FRONT_X = -0.014
RAIL_BACK_X = -0.001
MOUNT_X = 0.014
HALF_WIDTH = 0.007
HEIGHT = 0.032
FOOT_HEIGHT = 0.006

COLLIDERS = (
    ("rail", ((FRONT_X + RAIL_BACK_X) / 2, 0.0, HEIGHT / 2), ((RAIL_BACK_X - FRONT_X) / 2, HALF_WIDTH, HEIGHT / 2)),
    (
        "lower_foot",
        ((RAIL_BACK_X + MOUNT_X) / 2, 0.0, FOOT_HEIGHT / 2),
        ((MOUNT_X - RAIL_BACK_X) / 2, HALF_WIDTH, FOOT_HEIGHT / 2),
    ),
    (
        "upper_foot",
        ((RAIL_BACK_X + MOUNT_X) / 2, 0.0, HEIGHT - FOOT_HEIGHT / 2),
        ((MOUNT_X - RAIL_BACK_X) / 2, HALF_WIDTH, FOOT_HEIGHT / 2),
    ),
)


def _outline() -> list[tuple[float, float]]:
    """Counterclockwise X/Z side profile with rounded outer and inner corners."""
    corners = (
        (FRONT_X, 0.0, 0.003),
        (MOUNT_X, 0.0, 0.001),
        (MOUNT_X, FOOT_HEIGHT, 0.001),
        (RAIL_BACK_X, FOOT_HEIGHT, 0.002),
        (RAIL_BACK_X, HEIGHT - FOOT_HEIGHT, 0.002),
        (MOUNT_X, HEIGHT - FOOT_HEIGHT, 0.001),
        (MOUNT_X, HEIGHT, 0.001),
        (FRONT_X, HEIGHT, 0.003),
    )
    profile = []
    for i, (x, z, radius) in enumerate(corners):
        px, pz, _ = corners[i - 1]
        nx, nz, _ = corners[(i + 1) % len(corners)]
        before = math.atan2(pz - z, px - x)
        after = math.atan2(nz - z, nx - x)
        ax, az = x + radius * math.cos(before), z + radius * math.sin(before)
        bx, bz = x + radius * math.cos(after), z + radius * math.sin(after)
        for step in range(7):
            t = step / 6
            u = 1 - t
            profile.append((u * u * ax + 2 * u * t * x + t * t * bx, u * u * az + 2 * u * t * z + t * t * bz))
    return profile


def build() -> list[Object]:
    """Add and return the green handle mesh and two recessed set-screw meshes."""
    green_rgb = (0.05, 0.46, 0.14)
    steel_rgb = (0.12, 0.13, 0.14)
    green = get_material("roadmap_drawer_handle_matte_green", green_rgb, roughness=0.62)
    steel = get_material("roadmap_drawer_handle_dark_steel", steel_rgb, roughness=0.42, metallic=0.75)
    green.diffuse_color = (*green_rgb, 1.0)
    steel.diffuse_color = (*steel_rgb, 1.0)
    handle = make_prism(
        "roadmap_drawer_handle",
        _outline(),
        2 * HALF_WIDTH,
        z0=-HALF_WIDTH,
        bevel=0.0006,
        segments=3,
        material=green,
    )
    # The prism helper extrudes in Z. Rotate its mesh so the extrusion spans Y.
    handle.data.transform(Matrix.Rotation(math.pi / 2, 4, "X"))

    parts = [handle]
    # Side-access retainers sit near the mounting plane, clear of the pinch rail.
    rotation = (math.pi / 2, 0.0, 0.0)
    for name, (_, _, z), _ in COLLIDERS[1:]:
        x = MOUNT_X - 0.004
        pocket = make_cylinder(
            f"{name}_screw_pocket", 0.0012, 0.0016, (x, -HALF_WIDTH, z), rotation=rotation, vertices=24
        )
        boolean_difference(handle, pocket)
        screw = make_cylinder(
            f"roadmap_drawer_handle_{name}_set_screw",
            0.001,
            0.0009,
            (x, -HALF_WIDTH + 0.00055, z),
            rotation=rotation,
            vertices=24,
            bevel=0.00008,
            material=steel,
        )
        socket = make_cylinder(
            f"{name}_hex_socket",
            0.00045,
            0.00045,
            (x, -HALF_WIDTH + 0.00018, z),
            rotation=rotation,
            vertices=6,
        )
        parts.append(boolean_difference(screw, socket))
    return parts
