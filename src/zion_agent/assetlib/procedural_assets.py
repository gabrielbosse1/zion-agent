"""Procedural primitive-based object and table asset generator.

The original library assets were authored in Blender with OBJ meshes.  For the
task-library expansion we need *many* recognizable manipulation targets and
fixtures quickly and deterministically on a small computer.  This module builds
MJCF-only assets from analytical primitives (boxes, cylinders, spheres,
capsules) while following the same conventions as the Blender-built assets:

* metres, Z-up, origin at the bottom centre of the footprint (``z = 0`` resting
  plane);
* visual geoms on ``group="1"`` with ``contype=0 conaffinity=0 density=0``;
* collision geoms on ``group="3"`` with estimated friction/contact params;
* an explicit ``<inertial>`` block (mass and diagonal inertia are *estimates*);
* standalone ``object.xml`` / ``table.xml`` plus ``blender_meta.json``,
  ``asset.json`` and manifest entries so the existing scene/catalog/validation
  code consumes them unchanged.

No rendering, physics stepping or Blender execution happens here; output is
plain XML/JSON.

Run: ``.venv/bin/python scripts/assets/generate_expanded_assets.py``
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
LIB = ROOT / "library"
OBJECTS_DIR = LIB / "objects"
TABLES_DIR = LIB / "tables"
MANIFEST_DIR = LIB / "manifests"

GENERATOR_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# Material palette (flat colours; estimates, no textures required)
# ---------------------------------------------------------------------------
PALETTE: dict[str, dict[str, Any]] = {
    "metal_steel": {"rgba": [0.58, 0.60, 0.62, 1], "metallic": 0.85, "roughness": 0.3, "reflectance": 0.25},
    "metal_grey": {"rgba": [0.42, 0.44, 0.46, 1], "metallic": 0.6, "roughness": 0.42, "reflectance": 0.16},
    "metal_dark": {"rgba": [0.10, 0.105, 0.115, 1], "metallic": 0.55, "roughness": 0.45, "reflectance": 0.08},
    "metal_aluminium": {"rgba": [0.74, 0.76, 0.78, 1], "metallic": 0.8, "roughness": 0.28, "reflectance": 0.3},
    "metal_copper": {"rgba": [0.72, 0.42, 0.20, 1], "metallic": 0.8, "roughness": 0.35, "reflectance": 0.2},
    "metal_brass": {"rgba": [0.78, 0.62, 0.24, 1], "metallic": 0.8, "roughness": 0.34, "reflectance": 0.22},
    "plastic_black": {"rgba": [0.03, 0.032, 0.036, 1], "roughness": 0.55},
    "plastic_dark_grey": {"rgba": [0.11, 0.115, 0.125, 1], "roughness": 0.55},
    "plastic_grey": {"rgba": [0.42, 0.44, 0.46, 1], "roughness": 0.55},
    "plastic_light_grey": {"rgba": [0.72, 0.74, 0.75, 1], "roughness": 0.5},
    "plastic_white": {"rgba": [0.88, 0.88, 0.86, 1], "roughness": 0.45},
    "plastic_blue": {"rgba": [0.06, 0.24, 0.68, 1], "roughness": 0.5},
    "plastic_light_blue": {"rgba": [0.25, 0.55, 0.85, 1], "roughness": 0.5},
    "plastic_cyan": {"rgba": [0.1, 0.65, 0.72, 1], "roughness": 0.5},
    "plastic_yellow": {"rgba": [0.90, 0.72, 0.08, 1], "roughness": 0.5},
    "plastic_orange": {"rgba": [0.95, 0.36, 0.05, 1], "roughness": 0.5},
    "plastic_red": {"rgba": [0.72, 0.07, 0.07, 1], "roughness": 0.5},
    "plastic_green": {"rgba": [0.12, 0.55, 0.20, 1], "roughness": 0.5},
    "plastic_purple": {"rgba": [0.43, 0.15, 0.56, 1], "roughness": 0.5},
    "plastic_brown": {"rgba": [0.35, 0.22, 0.12, 1], "roughness": 0.6},
    "rubber_black": {"rgba": [0.02, 0.02, 0.022, 1], "roughness": 0.9},
    "rubber_grey": {"rgba": [0.22, 0.22, 0.23, 1], "roughness": 0.9},
    "rubber_red": {"rgba": [0.56, 0.05, 0.04, 1], "roughness": 0.85},
    "glass_dark": {"rgba": [0.015, 0.02, 0.03, 1], "roughness": 0.12, "reflectance": 0.35},
    "glass_clear": {"rgba": [0.70, 0.82, 0.86, 0.35], "roughness": 0.1, "reflectance": 0.25},
    "emissive_green": {"rgba": [0.10, 0.95, 0.25, 1], "emissive": True},
    "emissive_red": {"rgba": [0.95, 0.10, 0.08, 1], "emissive": True},
    "emissive_blue": {"rgba": [0.12, 0.30, 0.95, 1], "emissive": True},
    "emissive_amber": {"rgba": [0.95, 0.62, 0.08, 1], "emissive": True},
    "circuit_green": {"rgba": [0.04, 0.24, 0.12, 1], "roughness": 0.55},
    "circuit_blue": {"rgba": [0.05, 0.16, 0.32, 1], "roughness": 0.55},
    "porcelain_white": {"rgba": [0.90, 0.90, 0.87, 1], "roughness": 0.25, "reflectance": 0.12},
    "ceramic_light": {"rgba": [0.84, 0.83, 0.78, 1], "roughness": 0.28, "reflectance": 0.1},
    "ceramic_blue": {"rgba": [0.25, 0.42, 0.62, 1], "roughness": 0.28, "reflectance": 0.1},
    "wood_light": {"rgba": [0.72, 0.60, 0.44, 1], "roughness": 0.55},
    "wood_dark": {"rgba": [0.35, 0.22, 0.13, 1], "roughness": 0.55},
    "cardboard": {"rgba": [0.62, 0.46, 0.29, 1], "roughness": 0.85},
    "cardboard_light": {"rgba": [0.78, 0.67, 0.51, 1], "roughness": 0.85},
    "cloth_blue": {"rgba": [0.18, 0.32, 0.55, 1], "roughness": 0.95},
    "cloth_white": {"rgba": [0.88, 0.86, 0.80, 1], "roughness": 0.95},
    "cloth_red": {"rgba": [0.62, 0.12, 0.12, 1], "roughness": 0.95},
    "cloth_green": {"rgba": [0.20, 0.42, 0.24, 1], "roughness": 0.95},
    "cloth_yellow": {"rgba": [0.85, 0.74, 0.22, 1], "roughness": 0.95},
    "foam_grey": {"rgba": [0.35, 0.36, 0.38, 1], "roughness": 0.95},
    "esd_mat_dark": {"rgba": [0.07, 0.12, 0.14, 1], "roughness": 0.75},
    "esd_mat_blue": {"rgba": [0.08, 0.22, 0.42, 1], "roughness": 0.75},
    "hdpe_white": {"rgba": [0.91, 0.91, 0.89, 1], "roughness": 0.55},
    "hdpe_dark": {"rgba": [0.10, 0.10, 0.11, 1], "roughness": 0.6},
    "label_white": {"rgba": [0.93, 0.93, 0.91, 1], "roughness": 0.6},
    "label_yellow": {"rgba": [0.95, 0.85, 0.15, 1], "roughness": 0.6},
    "label_red": {"rgba": [0.85, 0.12, 0.10, 1], "roughness": 0.6},
    "label_blue": {"rgba": [0.12, 0.28, 0.72, 1], "roughness": 0.6},
    "label_green": {"rgba": [0.12, 0.50, 0.22, 1], "roughness": 0.6},
    "label_black": {"rgba": [0.035, 0.036, 0.038, 1], "roughness": 0.58},
    "port_gold": {"rgba": [0.82, 0.65, 0.22, 1], "metallic": 0.8, "roughness": 0.3},
    "port_dark": {"rgba": [0.01, 0.01, 0.012, 1], "roughness": 0.75},
    # Added for charging/audio/NVMe/phone/snap-fit assets (engineering estimates).
    "silicone_grey": {"rgba": [0.36, 0.37, 0.39, 1], "roughness": 0.82},
    "rubber_blue": {"rgba": [0.05, 0.12, 0.28, 1], "roughness": 0.88},
    "metal_anodized": {"rgba": [0.18, 0.20, 0.23, 1], "metallic": 0.82, "roughness": 0.34, "reflectance": 0.18},
    "screen_glass": {"rgba": [0.012, 0.016, 0.022, 1], "metallic": 0.15, "roughness": 0.08, "reflectance": 0.34},
    "pcb_soldermask": {"rgba": [0.03, 0.24, 0.13, 1], "roughness": 0.42},
    "solder_silver": {"rgba": [0.74, 0.76, 0.78, 1], "metallic": 0.9, "roughness": 0.22},
    "ceramic_cap": {"rgba": [0.62, 0.46, 0.26, 1], "roughness": 0.35},
    "hdpe_red": {"rgba": [0.72, 0.12, 0.10, 1], "roughness": 0.55},
    "hdpe_yellow": {"rgba": [0.88, 0.70, 0.10, 1], "roughness": 0.55},
    "hdpe_blue": {"rgba": [0.08, 0.30, 0.68, 1], "roughness": 0.55},
}


# Material -> albedo texture under library/textures/<dir>/albedo.png.
# Kept deliberately small: classic MuJoCo shows 2D textures on UV-mapped
# meshes/boxes; these add surface variation without changing base colours.
MATERIAL_TEXTURES: dict[str, tuple[str, str]] = {
    "circuit_green": ("pcb_green", "1 1"),
    "circuit_blue": ("pcb_blue", "1 1"),
    "pcb_soldermask": ("pcb_green", "1 1"),
    "esd_mat_blue": ("esd_mat_blue", "1 1"),
    "esd_mat_dark": ("esd_mat_dark", "1 1"),
    "label_white": ("plastic_grain", "1 1"),
    "label_black": ("plastic_grain", "1 1"),
    "label_yellow": ("plastic_grain", "1 1"),
    "plastic_white": ("plastic_grain", "1 1"),
    "plastic_light_grey": ("plastic_grain", "1 1"),
    "plastic_grey": ("plastic_grain", "1 1"),
    "plastic_dark_grey": ("plastic_grain", "1 1"),
    "plastic_black": ("plastic_grain", "1 1"),
    "plastic_blue": ("plastic_grain", "1 1"),
    "plastic_red": ("plastic_grain", "1 1"),
    "plastic_yellow": ("plastic_grain", "1 1"),
    "plastic_green": ("plastic_grain", "1 1"),
    "plastic_orange": ("plastic_grain", "1 1"),
    "hdpe_white": ("plastic_grain", "1 1"),
    "hdpe_dark": ("plastic_grain", "1 1"),
    "hdpe_red": ("plastic_grain", "1 1"),
    "hdpe_yellow": ("plastic_grain", "1 1"),
    "hdpe_blue": ("plastic_grain", "1 1"),
    "rubber_black": ("plastic_grain", "2 2"),
    "rubber_grey": ("plastic_grain", "2 2"),
    "porcelain_white": ("plastic_grain", "1 1"),
    "ceramic_light": ("plastic_grain", "1 1"),
    "matte_grey": ("plastic_grain", "1 1"),
    "silicone_grey": ("plastic_grain", "2 2"),
    "metal_steel": ("brushed_metal", "1 1"),
    "metal_aluminium": ("brushed_metal", "1 1"),
    "metal_grey": ("brushed_metal", "1 1"),
    "metal_dark": ("brushed_metal", "1 1"),
    "metal_brass": ("brushed_metal", "1 1"),
    "metal_copper": ("brushed_metal", "1 1"),
    "metal_anodized": ("brushed_metal", "1 1"),
    "wood_light": ("fine_grained_wood", "1 1"),
    "wood_dark": ("plywood", "1 1"),
    "cardboard": ("plastic_grain", "2 2"),
    "cardboard_light": ("plastic_grain", "2 2"),
}


def _mat_xml(asset_el: ET.Element, key: str) -> None:
    name = f"mat_{key}"
    if asset_el.find(f"material[@name='{name}']") is not None:
        return
    spec = PALETTE.get(key, {"rgba": [0.6, 0.6, 0.6, 1], "roughness": 0.5})
    attrs: dict[str, str] = {"name": name}
    tex = MATERIAL_TEXTURES.get(key)
    if tex:
        tdir, repeat = tex
        tname = f"tex_{key}"
        if asset_el.find(f"texture[@name='{tname}']") is None:
            ET.SubElement(
                asset_el,
                "texture",
                {
                    "type": "2d",
                    "name": tname,
                    "file": f"textures/{tdir}/albedo.png",
                },
            )
        attrs.update(
            {
                "texture": tname,
                "texrepeat": repeat,
                "specular": "0.35" if not spec.get("metallic") else "0.6",
                "shininess": "0.28" if not spec.get("metallic") else "0.5",
                "reflectance": str(spec.get("reflectance", 0.05)),
            }
        )
        # Metal/plastic textures are neutral albedo; tint via material rgba.
        if spec.get("metallic"):
            attrs["rgba"] = " ".join(f"{v:g}" for v in spec["rgba"])
        else:
            attrs["rgba"] = " ".join(f"{v:g}" for v in spec["rgba"])
    else:
        attrs["rgba"] = " ".join(f"{v:g}" for v in spec["rgba"])
    if spec.get("reflectance") and "reflectance" not in attrs:
        attrs["reflectance"] = str(spec["reflectance"])
    if spec.get("metallic"):
        attrs["specular"] = "0.6"
        attrs["shininess"] = "0.5"
        attrs["metallic"] = str(spec.get("metallic", 0.75))
    else:
        # PBR scalar estimates (used by Filament; classic rasteriser uses Phong above).
        attrs["metallic"] = "0.0"
    if spec.get("roughness") is not None:
        attrs["roughness"] = str(spec["roughness"])
    if spec.get("emissive"):
        attrs["emission"] = "0.85"
        attrs["specular"] = "0.05"
        attrs["shininess"] = "0.0"
    ET.SubElement(asset_el, "material", attrs)


# ---------------------------------------------------------------------------
# Primitive helpers
# ---------------------------------------------------------------------------
AXIS_QUAT = {
    "z": None,
    "x": "0.707107 0 0.707107 0",
    "y": "0.707107 0.707107 0 0",
}


def box(
    name: str,
    size: tuple[float, float, float],
    pos: tuple[float, float, float],
    mat: str,
    *,
    collision: bool = True,
    yaw_deg: float = 0.0,
) -> dict[str, Any]:
    """Axis-aligned box primitive (size = full extents, pos = centre)."""
    return {
        "type": "box",
        "name": name,
        "size": tuple(size),
        "pos": tuple(pos),
        "mat": mat,
        "collision": collision,
        "yaw_deg": yaw_deg,
    }


def cyl(
    name: str,
    radius: float,
    height: float,
    pos: tuple[float, float, float],
    mat: str,
    *,
    axis: str = "z",
    collision: bool = True,
) -> dict[str, Any]:
    """Cylinder primitive (pos = centre)."""
    return {
        "type": "cylinder",
        "name": name,
        "radius": radius,
        "height": height,
        "pos": tuple(pos),
        "mat": mat,
        "collision": collision,
        "axis": axis,
    }


def sphere(
    name: str, radius: float, pos: tuple[float, float, float], mat: str, *, collision: bool = True
) -> dict[str, Any]:
    """Sphere primitive."""
    return {"type": "sphere", "name": name, "radius": radius, "pos": tuple(pos), "mat": mat, "collision": collision}


def capsule(
    name: str,
    radius: float,
    height: float,
    pos: tuple[float, float, float],
    mat: str,
    *,
    axis: str = "x",
    collision: bool = True,
) -> dict[str, Any]:
    """Capsule primitive (height = cylindrical section length, total = height + 2r)."""
    return {
        "type": "capsule",
        "name": name,
        "radius": radius,
        "height": height,
        "pos": tuple(pos),
        "mat": mat,
        "collision": collision,
        "axis": axis,
    }


def _prim_bbox(p: dict[str, Any]) -> tuple[list[float], list[float]]:
    x, y, z = p["pos"]
    t = p["type"]
    if t == "box":
        hx, hy, hz = p["size"][0] / 2, p["size"][1] / 2, p["size"][2] / 2
        if abs(p.get("yaw_deg", 0.0)) > 1e-9:
            a = math.radians(p["yaw_deg"])
            hx, hy = (abs(hx * math.cos(a)) + abs(hy * math.sin(a)), abs(hx * math.sin(a)) + abs(hy * math.cos(a)))
        return [x - hx, y - hy, z - hz], [x + hx, y + hy, z + hz]
    if t in ("cylinder", "capsule"):
        ax = p.get("axis", "z")
        r = p["radius"]
        half = p["height"] / 2 + (r if t == "capsule" else 0.0)
        if ax == "x":
            return [x - half, y - r, z - r], [x + half, y + r, z + r]
        if ax == "y":
            return [x - r, y - half, z - r], [x + r, y + half, z + r]
        return [x - r, y - r, z - half], [x + r, y + r, z + half]
    if t == "sphere":
        r = p["radius"]
        return [x - r, y - r, z - r], [x + r, y + r, z + r]
    raise ValueError(t)


def _spec(
    aid: str,
    label: str,
    description: str,
    domain: str,
    tags: list[str],
    prims: list[dict[str, Any]],
    *,
    mass_kg: float,
    friction: float = 0.55,
    manipulative: bool = True,
    category: str | None = None,
    material: str | None = None,
    soft: bool = False,
    notes: str | None = None,
) -> dict[str, Any]:
    """Build an asset specification dict from primitives (bottom centre enforced)."""
    bmin = [math.inf] * 3
    bmax = [-math.inf] * 3
    for p in prims:
        lo, hi = _prim_bbox(p)
        for i in range(3):
            bmin[i] = min(bmin[i], lo[i])
            bmax[i] = max(bmax[i], hi[i])
    # Shift all primitives so footprint is bottom-centred (z_min = 0)
    cx = (bmin[0] + bmax[0]) / 2.0
    cy = (bmin[1] + bmax[1]) / 2.0
    zmin = bmin[2]
    shift = (-cx, -cy, -zmin)
    for p in prims:
        p["pos"] = (p["pos"][0] + shift[0], p["pos"][1] + shift[1], p["pos"][2] + shift[2])
    bmin = [bmin[0] + shift[0], bmin[1] + shift[1], bmin[2] + shift[2]]
    bmax = [bmax[0] + shift[0], bmax[1] + shift[1], bmax[2] + shift[2]]
    dims = {"x": round(bmax[0] - bmin[0], 5), "y": round(bmax[1] - bmin[1], 5), "z": round(bmax[2] - bmin[2], 5)}
    # Tabletop assets rest on their bottom; clip below zero after shift
    bmin[2] = 0.0
    first_mat = material or prims[0]["mat"]
    return {
        "id": aid,
        "label": label,
        "description": description,
        "domain": domain,
        "tags": list(dict.fromkeys(tags)),
        "prims": prims,
        "dimensions_m": dims,
        "bbox_min": [round(v, 5) for v in bmin],
        "bbox_max": [round(v, 5) for v in bmax],
        "mass_kg_estimate": float(mass_kg),
        "friction_estimate": float(friction),
        "manipulable": bool(manipulative),
        "category": category,
        "material": first_mat,
        "soft_contact": bool(soft),
        "notes": notes or "Primitive-geometry asset; dimensions, mass, friction and inertia are engineering estimates.",
    }


def _rj45_port_prims(
    prefix: str,
    x: float,
    z: float,
    face_y: float,
    width: float,
    height: float,
    *,
    cavity_depth: float = 0.010,
    led_mats: tuple[str, str] = ("emissive_green", "emissive_amber"),
    labels: bool = False,
) -> list[dict[str, Any]]:
    """Return detailed RJ45 jack geometry for a faceplate at ``face_y``.

    The opening points toward -Y.  Geometry includes a metal shield/bezel
    frame, recessed dark cavity floor and walls, eight gold contact pins,
    retention-latch notch/tab keeper, shield grounding tabs and two status LEDs.
    All parts are visual-only (``collision=False``).
    """
    prims: list[dict[str, Any]] = []
    pt = 0.0014
    # Outside shield bezel on the face plane (opening points -Y)
    for i, (dx, dz, sx, sz) in enumerate(
        (
            (0.0, height / 2 + pt, width + 2 * pt, pt),
            (0.0, -height / 2 - pt, width + 2 * pt, pt),
            (-width / 2 - pt, 0.0, pt, height),
            (width / 2 + pt, 0.0, pt, height),
        )
    ):
        prims.append(
            box(
                f"{prefix}_bezel_{i}",
                (sx, 0.0022, sz),
                (x + dx, face_y - 0.0012, z + dz),
                "metal_steel",
                collision=False,
            )
        )
    # Recessed inner cavity: back wall + four dark inner walls.
    back_y = face_y + cavity_depth
    prims.append(box(f"{prefix}_cavity_back", (width, 0.0012, height), (x, back_y, z), "port_dark", collision=False))
    prims.append(
        box(
            f"{prefix}_cavity_left",
            (pt, cavity_depth, height),
            (x - width / 2 + pt / 2, face_y + cavity_depth / 2, z),
            "plastic_dark_grey",
            collision=False,
        )
    )
    prims.append(
        box(
            f"{prefix}_cavity_right",
            (pt, cavity_depth, height),
            (x + width / 2 - pt / 2, face_y + cavity_depth / 2, z),
            "plastic_dark_grey",
            collision=False,
        )
    )
    prims.append(
        box(
            f"{prefix}_cavity_top",
            (width, cavity_depth, pt),
            (x, face_y + cavity_depth / 2, z + height / 2 - pt / 2),
            "plastic_dark_grey",
            collision=False,
        )
    )
    prims.append(
        box(
            f"{prefix}_cavity_bottom",
            (width, cavity_depth, pt),
            (x, face_y + cavity_depth / 2, z - height / 2 + pt / 2),
            "plastic_dark_grey",
            collision=False,
        )
    )
    # Eight gold contact pins along the back/lower part of the cavity.
    pin_span = width * 0.78
    pin_w = max(0.0007, pin_span / 8.0 * 0.55)
    for pi in range(8):
        px = x - pin_span / 2 + pin_span * (pi + 0.5) / 8.0
        prims.append(
            box(
                f"{prefix}_pin_{pi}",
                (pin_w, 0.0055, 0.0012),
                (px, back_y - 0.0016, z - height * 0.15),
                "port_gold",
                collision=False,
            )
        )
    # Retention-latch slot/keyway above the pins and two shield grounding tabs.
    prims.append(
        box(
            f"{prefix}_latch_slot",
            (width * 0.34, 0.0016, height * 0.18),
            (x, face_y + 0.0022, z + height / 2 - height * 0.18),
            "port_dark",
            collision=False,
        )
    )
    for sgn in (-1, 1):
        prims.append(
            box(
                f"{prefix}_shield_tab_{sgn}",
                (width * 0.16, 0.0018, height * 0.20),
                (x + sgn * width * 0.32, face_y + 0.002, z + height * 0.08),
                "metal_aluminium",
                collision=False,
            )
        )
    # Status LEDs just above the port corners on the faceplate.
    led_size = max(0.0014, min(0.0032, width * 0.22))
    for li, (sgn, mat) in enumerate(((-1, led_mats[0]), (1, led_mats[1]))):
        lx = x + sgn * width * 0.34
        lz = z + height / 2 + 0.0045
        prims.append(
            box(
                f"{prefix}_led_ring_{li}",
                (led_size + 0.0014, 0.0016, led_size + 0.0014),
                (lx, face_y - 0.0012, lz),
                "plastic_dark_grey",
                collision=False,
            )
        )
        prims.append(
            box(f"{prefix}_led_{li}", (led_size, 0.0018, led_size), (lx, face_y - 0.0018, lz), mat, collision=False)
        )
    if labels:
        prims.append(
            box(
                f"{prefix}_port_label",
                (width * 0.8, 0.0012, 0.0030),
                (x, face_y - 0.0011, z - height / 2 - 0.0055),
                "label_white",
                collision=False,
            )
        )
    return prims


def _vent_slots(
    prefix: str,
    x: float,
    y: float,
    z: float,
    count: int,
    slot_w: float,
    slot_h: float,
    spacing: float,
    mat: str = "port_dark",
    axis: str = "x",
) -> list[dict[str, Any]]:
    """Return a row of ventilation slot primitives (visual-only)."""
    out = []
    for i in range(count):
        off = (i - (count - 1) / 2.0) * spacing
        if axis == "x":
            out.append(box(f"{prefix}_{i}", (slot_w, 0.002, slot_h), (x + off, y, z), mat, collision=False))
        else:
            out.append(box(f"{prefix}_{i}", (0.002, slot_w, slot_h), (x, y + off, z), mat, collision=False))
    return out


def _rack_unit(
    aid: str,
    label: str,
    ports: int,
    port_kind: str,
    width: float,
    height: float,
    depth: float,
    body_mat: str,
    domain: str,
    tags: list[str],
    *,
    manipulative: bool = True,
    mass: float = 4.0,
) -> dict[str, Any]:
    """Server / switch / patch-panel face with modeled ports, vents and LEDs.

    The front faceplate is assembled from real strips around each opening so
    the dark connector cavities are genuinely recessed rather than painted on.
    """
    h_body = height - 0.006
    foot_h = 0.006
    face_y = -depth / 2.0 - 0.004
    panel_t = 0.008
    prims: list[dict[str, Any]] = [
        box("chassis", (width, depth, h_body), (0, 0, foot_h + h_body / 2), body_mat),
        box(
            "top_cover", (width * 0.97, depth * 0.96, 0.004), (0, 0, foot_h + h_body + 0.001), body_mat, collision=False
        ),
    ]
    # Rubber feet
    for i, (sx, sy) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1))):
        prims.append(
            cyl(
                f"foot_{i}",
                0.012,
                foot_h,
                (sx * (width / 2 - 0.03), sy * (depth / 2 - 0.03), foot_h / 2),
                "rubber_black",
                collision=False,
            )
        )
    # Port row geometry
    if ports > 0:
        span = width * (0.84 if ports <= 8 else 0.88)
        step = span / ports
        pw = min(0.0145 if port_kind in ("rj45", "sfp", "usb", "console") else 0.016, step * 0.68)
        ph = min(h_body * 0.30, 0.0125) if port_kind == "rj45" else min(h_body * 0.34, 0.015)
        pz = foot_h + h_body * 0.52
        # Faceplate strips around the port openings (top/bottom + gaps).
        left_edge = -width * 0.49
        right_edge = width * 0.49
        top_of_ports = pz + ph / 2 + 0.003
        bot_of_ports = pz - ph / 2 - 0.003
        prims.append(
            box(
                "faceplate_top",
                (width * 0.98, panel_t, h_body * 0.98 - (top_of_ports - foot_h)),
                (0, face_y, (top_of_ports + foot_h + h_body * 0.98) / 2),
                "plastic_dark_grey" if body_mat != "metal_dark" else "metal_dark",
                collision=False,
            )
        )
        prims.append(
            box(
                "faceplate_bottom",
                (width * 0.98, panel_t, bot_of_ports - foot_h),
                (0, face_y, (bot_of_ports + foot_h) / 2),
                "plastic_dark_grey" if body_mat != "metal_dark" else "metal_dark",
                collision=False,
            )
        )
        # vertical bridges between/around port openings
        edges = [-span / 2]
        for i in range(ports):
            c = -span / 2 + step * (i + 0.5)
            edges.extend([c - pw / 2, c + pw / 2])
        edges.append(span / 2)
        # segments outside span to panel edges
        prims.append(
            box(
                "faceplate_left",
                (abs(left_edge - (-span / 2)), panel_t, ph + 0.006),
                ((left_edge - span / 2) / 2, face_y, pz),
                "plastic_dark_grey" if body_mat != "metal_dark" else "metal_dark",
                collision=False,
            )
        )
        prims.append(
            box(
                "faceplate_right",
                (abs(right_edge - span / 2), panel_t, ph + 0.006),
                ((right_edge + span / 2) / 2, face_y, pz),
                "plastic_dark_grey" if body_mat != "metal_dark" else "metal_dark",
                collision=False,
            )
        )
        for gi in range(1, len(edges) - 1, 2):
            a, b = edges[gi], edges[gi + 1]
            if b - a > 1e-4:
                prims.append(
                    box(
                        f"faceplate_bridge_{gi}",
                        (b - a, panel_t, ph + 0.006),
                        ((a + b) / 2, face_y, pz),
                        "plastic_dark_grey" if body_mat != "metal_dark" else "metal_dark",
                        collision=False,
                    )
                )
        # status / link LEDs on faceplate
        n_leds = min(8, max(2, ports // 2))
        for li in range(n_leds):
            lx = -width * 0.32 + (2 * width * 0.32) * li / max(1, n_leds - 1)
            prims.append(
                box(
                    f"status_led_{li}",
                    (0.0032, 0.0018, 0.0022),
                    (lx, face_y - panel_t / 2 - 0.0012, top_of_ports + 0.006),
                    "emissive_green" if li % 3 else "emissive_amber",
                    collision=False,
                )
            )
        # Ports
        for i in range(ports):
            px = -span / 2 + step * (i + 0.5)
            if port_kind in ("rj45", "sfp", "usb", "console"):
                if port_kind == "sfp":
                    # SFP cage: wide metal shell with open bay, latch window, gold edge contacts.
                    cw, ch = pw * 1.1, ph * 1.15
                    fy = face_y - panel_t / 2 - 0.001
                    for bi, (dx, dz, sx, sz) in enumerate(
                        (
                            (0, ch / 2 + 0.0012, cw + 0.0024, 0.0016),
                            (0, -ch / 2 - 0.0012, cw + 0.0024, 0.0016),
                            (-cw / 2 - 0.0012, 0, 0.0016, ch),
                            (cw / 2 + 0.0012, 0, 0.0016, ch),
                        )
                    ):
                        prims.append(
                            box(
                                f"port_{i}_cage_{bi}",
                                (sx, 0.0024, sz),
                                (px + dx, fy - 0.0008, pz + dz),
                                "metal_steel",
                                collision=False,
                            )
                        )
                    prims.append(
                        box(
                            f"port_{i}_bay_back",
                            (cw, 0.0012, ch),
                            (px, face_y + 0.010, pz),
                            "port_dark",
                            collision=False,
                        )
                    )
                    for si, sgn in enumerate((-1, 1)):
                        prims.append(
                            box(
                                f"port_{i}_bay_side_{si}",
                                (0.0012, 0.010, ch),
                                (px + sgn * cw / 2, face_y + 0.005, pz),
                                "metal_dark",
                                collision=False,
                            )
                        )
                    for pi in range(10):
                        prims.append(
                            box(
                                f"port_{i}_edge_pin_{pi}",
                                (0.0008, 0.004, 0.0022),
                                (px - cw * 0.36 + pi * cw * 0.08, face_y + 0.006, pz + ch * 0.32),
                                "port_gold",
                                collision=False,
                            )
                        )
                    prims.append(
                        box(
                            f"port_{i}_latch_window",
                            (cw * 0.36, 0.0014, ch * 0.20),
                            (px, fy - 0.002, pz + ch * 0.28),
                            "port_dark",
                            collision=False,
                        )
                    )
                    prims.append(
                        box(
                            f"port_{i}_led_g",
                            (0.0024, 0.0016, 0.0020),
                            (px + cw * 0.32, fy - 0.001, pz + ch / 2 + 0.0045),
                            "emissive_green",
                            collision=False,
                        )
                    )
                    prims.append(
                        box(
                            f"port_{i}_led_a",
                            (0.0024, 0.0016, 0.0020),
                            (px - cw * 0.32, fy - 0.001, pz + ch / 2 + 0.0045),
                            "emissive_amber",
                            collision=False,
                        )
                    )
                elif port_kind == "usb":
                    fpy = face_y - panel_t / 2 - 0.001
                    prims.append(
                        box(
                            f"port_{i}_shell",
                            (pw * 1.05, 0.004, ph * 0.8),
                            (px, fpy, pz),
                            "metal_steel",
                            collision=False,
                        )
                    )
                    prims.append(
                        box(
                            f"port_{i}_tongue",
                            (pw * 0.78, 0.002, ph * 0.26),
                            (px, fpy - 0.0022, pz + ph * 0.12),
                            "plastic_white",
                            collision=False,
                        )
                    )
                    prims.append(
                        box(
                            f"port_{i}_cavity",
                            (pw * 0.84, 0.0016, ph * 0.50),
                            (px, fpy - 0.0020, pz - ph * 0.08),
                            "port_dark",
                            collision=False,
                        )
                    )
                    prims.append(
                        box(
                            f"port_{i}_led",
                            (0.0024, 0.0016, 0.0018),
                            (px, fpy - 0.002, pz + ph / 2 + 0.004),
                            "emissive_green",
                            collision=False,
                        )
                    )
                else:  # rj45 / console
                    fy = face_y - panel_t / 2 - 0.0005
                    prims.extend(
                        _rj45_port_prims(
                            f"port_{i}", px, pz, fy, pw, ph, cavity_depth=0.010 if port_kind == "rj45" else 0.008
                        )
                    )
            elif port_kind == "iec":
                fy = face_y - panel_t / 2 - 0.001
                prims.append(
                    box(
                        f"inlet_{i}_frame",
                        (pw * 1.12, 0.004, ph * 1.05),
                        (px, fy, pz),
                        "plastic_black",
                        collision=False,
                    )
                )
                prims.append(
                    box(
                        f"inlet_{i}_cavity",
                        (pw * 0.88, 0.002, ph * 0.80),
                        (px, fy - 0.0018, pz),
                        "port_dark",
                        collision=False,
                    )
                )
                # Three IEC pins (two lower, one upper earth) with metal sleeves.
                for pi, (dx, dz) in enumerate(((-pw * 0.25, -ph * 0.16), (pw * 0.25, -ph * 0.16), (0.0, ph * 0.20))):
                    prims.append(
                        box(
                            f"inlet_{i}_pin_{pi}",
                            (pw * 0.12, 0.003, ph * 0.26),
                            (px + dx, fy - 0.0028, pz + dz),
                            "metal_brass",
                            collision=False,
                        )
                    )
                prims.append(
                    box(
                        f"inlet_{i}_led",
                        (0.0026, 0.0016, 0.0020),
                        (px + pw * 0.45, fy - 0.002, pz + ph * 0.55),
                        "emissive_green",
                        collision=False,
                    )
                )
            prims.append(
                box(
                    f"port_label_{i}",
                    (pw * 0.85, 0.0012, 0.0030),
                    (px, face_y - panel_t / 2 - 0.0011, pz - ph / 2 - 0.0055),
                    "label_white",
                    collision=False,
                )
            )
    # Ventilation grilles on both sides near the rear and on top cover
    for sx in (-1, 1):
        prims.extend(
            _vent_slots(
                f"side_vent_{sx}",
                sx * (width / 2 + 0.0006),
                depth * 0.18,
                foot_h + h_body * 0.5,
                7,
                0.0055,
                0.0030,
                0.014,
                axis="y",
            )
        )
    prims.extend(
        _vent_slots("top_vent", width * 0.12, 0.0, foot_h + h_body + 0.0035, 9, 0.0050, 0.0020, 0.017, axis="x")
    )
    # Rack ears with mounting holes/screws
    for sx in (-1, 1):
        ex = sx * (width / 2 + 0.016)
        prims.append(
            box(
                f"ear_{sx}",
                (0.030, 0.010, h_body * 0.96),
                (ex, -depth / 2 + 0.006, foot_h + h_body / 2),
                "metal_dark",
                collision=False,
            )
        )
        for si, dz in enumerate((-h_body * 0.30, h_body * 0.30)):
            prims.append(
                cyl(
                    f"ear_screw_{sx}_{si}",
                    0.0040,
                    0.003,
                    (ex, -depth / 2 - 0.001, foot_h + h_body / 2 + dz),
                    "metal_steel",
                    axis="y",
                    collision=False,
                )
            )
            prims.append(
                cyl(
                    f"ear_hole_{sx}_{si}",
                    0.0017,
                    0.0034,
                    (ex, -depth / 2 - 0.0014, foot_h + h_body / 2 + dz),
                    "port_dark",
                    axis="y",
                    collision=False,
                )
            )
    # Front model/serial label strip and brand badge
    prims.append(
        box(
            "name_plate",
            (width * 0.18, 0.0014, 0.007),
            (width * 0.33, face_y - panel_t / 2 - 0.0012, foot_h + h_body * 0.86),
            "label_white",
            collision=False,
        )
    )
    prims.append(
        box(
            "badge",
            (0.024, 0.0018, 0.010),
            (-width * 0.36, face_y - panel_t / 2 - 0.0014, foot_h + h_body * 0.86),
            "label_blue",
            collision=False,
        )
    )
    return _spec(
        aid,
        label,
        f"Rack-mountable device ({ports} {port_kind} ports) with detailed faceplate, recessed port cavities, contacts, LEDs and ventilation.",
        domain,
        tags + ["rack", port_kind, "electronics", "ports"],
        prims,
        mass_kg=mass,
        friction=0.55,
        manipulative=manipulative,
        category="electronics" if manipulative else "fixture",
        material=body_mat,
        notes="Detailed procedural rack device; port layout is representative, not a specific product.",
    )


def _connector_prims(
    prefix: str, kind: str, x: float, y: float, z: float, direction: int, body_mat: str, accent_mat: str
) -> list[dict[str, Any]]:
    """Detailed connector head at ``x``; ``direction=+1`` points toward +X tip.

    Includes housing, latch/clip, metal shell, contacts/ferrules/window and a
    ribbed strain relief boot.  Main gripping housing is a collision primitive
    so cable connectors remain manipulable; all fine features are visual-only.
    """
    p: list[dict[str, Any]] = []
    d = float(direction)
    # housing centered at the end, tip protrudes in direction d
    p.append(box(f"{prefix}_housing", (0.022, 0.016, 0.013), (x, y, z + 0.0065), body_mat))
    if kind == "rj45":
        tip_x = x + d * 0.014
        p.append(
            box(
                f"{prefix}_plug_body",
                (0.006, 0.0125, 0.010),
                (tip_x, y, z + 0.0068),
                "plastic_light_blue" if body_mat == "plastic_blue" else body_mat,
                collision=False,
            )
        )
        p.append(
            box(
                f"{prefix}_shield_lip",
                (0.002, 0.014, 0.0115),
                (x + d * 0.018, y, z + 0.0068),
                "metal_steel",
                collision=False,
            )
        )
        # eight gold contacts on the tip face / lower edge
        for ci in range(8):
            cy = y - 0.0052 + ci * 0.0104 / 7.0
            p.append(
                box(
                    f"{prefix}_contact_{ci}",
                    (0.004, 0.0010, 0.0009),
                    (x + d * 0.0165, cy, z + 0.0044),
                    "port_gold",
                    collision=False,
                )
            )
            p.append(
                box(
                    f"{prefix}_groove_{ci}",
                    (0.003, 0.0005, 0.0012),
                    (x + d * 0.0175, cy, z + 0.0088),
                    "port_dark",
                    collision=False,
                )
            )
        # latch tab on top (angled toward cable side) + thumb lip
        p.append(
            box(f"{prefix}_latch", (0.018, 0.006, 0.0018), (x - d * 0.004, y, z + 0.0155), body_mat, collision=False)
        )
        p.append(
            box(
                f"{prefix}_latch_hook", (0.004, 0.009, 0.003), (x + d * 0.006, y, z + 0.0165), body_mat, collision=False
            )
        )
        p.append(
            box(
                f"{prefix}_latch_hinge",
                (0.004, 0.007, 0.004),
                (x - d * 0.012, y, z + 0.0135),
                body_mat,
                collision=False,
            )
        )
        # ribbed strain-relief boot on cable side
        for bi in range(3):
            bx = x - d * (0.012 + bi * 0.005)
            p.append(
                cyl(
                    f"{prefix}_boot_{bi}",
                    0.0055 - bi * 0.0007,
                    0.0045,
                    (bx, y, z + 0.0065),
                    "rubber_grey" if bi else accent_mat,
                    axis="x",
                    collision=False,
                )
            )
    elif kind in ("usb", "usb_a", "usb_c", "usb_b"):
        shell_mat = "metal_steel" if kind != "usb_c" else "metal_aluminium"
        tip_x = x + d * 0.014
        p.append(
            box(
                f"{prefix}_shell",
                (0.016, 0.014 if kind != "usb_c" else 0.010, 0.009),
                (tip_x, y, z + 0.0065),
                shell_mat,
                collision=False,
            )
        )
        p.append(
            box(
                f"{prefix}_shell_cavity",
                (0.0015, 0.010, 0.0052),
                (tip_x + d * 0.0085, y, z + 0.0065),
                "port_dark",
                collision=False,
            )
        )
        if kind in ("usb_c", "usb_b"):
            p.append(
                box(
                    f"{prefix}_tongue",
                    (0.010, 0.0068, 0.0022),
                    (tip_x + d * 0.004, y, z + 0.0065),
                    "plastic_white",
                    collision=False,
                )
            )
            for ci in range(4):
                p.append(
                    box(
                        f"{prefix}_contact_{ci}",
                        (0.003, 0.0010, 0.0010),
                        (tip_x + d * 0.004, y - 0.0042 + ci * 0.0028, z + 0.0072),
                        "port_gold",
                        collision=False,
                    )
                )
        else:
            for ci in range(4):
                p.append(
                    box(
                        f"{prefix}_contact_{ci}",
                        (0.004, 0.0012, 0.0010),
                        (tip_x + d * 0.006, y - 0.0045 + ci * 0.0030, z + 0.0048),
                        "port_gold",
                        collision=False,
                    )
                )
        # molded grip and strain relief
        p.append(
            box(
                f"{prefix}_grip_rib", (0.004, 0.017, 0.014), (x - d * 0.005, y, z + 0.0065), accent_mat, collision=False
            )
        )
        for bi in range(2):
            p.append(
                cyl(
                    f"{prefix}_boot_{bi}",
                    0.0045 - bi * 0.0006,
                    0.005,
                    (x - d * (0.014 + bi * 0.005), y, z + 0.0065),
                    "rubber_grey",
                    axis="x",
                    collision=False,
                )
            )
    elif kind in ("lc", "fiber"):
        # duplex LC: two side-by-side rectangular ferrules, latch clips, boots
        p.append(
            box(
                f"{prefix}_lc_body",
                (0.016, 0.020, 0.010),
                (x, y, z + 0.006),
                "plastic_yellow" if body_mat != "plastic_yellow" else "plastic_cyan",
                collision=False,
            )
        )
        for si, dy in enumerate((-0.005, 0.005)):
            p.append(
                box(
                    f"{prefix}_lc_ferrule_{si}",
                    (0.012, 0.0048, 0.0048),
                    (x + d * 0.012, y + dy, z + 0.006),
                    "plastic_white",
                    collision=False,
                )
            )
            p.append(
                cyl(
                    f"{prefix}_lc_core_{si}",
                    0.0012,
                    0.014,
                    (x + d * 0.012, y + dy, z + 0.006),
                    "port_dark",
                    axis="x",
                    collision=False,
                )
            )
            p.append(
                box(
                    f"{prefix}_lc_clip_{si}",
                    (0.010, 0.002, 0.003),
                    (x + d * 0.004, y + dy, z + 0.0128),
                    accent_mat,
                    collision=False,
                )
            )
        p.append(
            box(
                f"{prefix}_lc_latch", (0.012, 0.010, 0.002), (x - d * 0.002, y, z + 0.0135), accent_mat, collision=False
            )
        )
        p.append(
            cyl(f"{prefix}_lc_boot", 0.006, 0.012, (x - d * 0.014, y, z + 0.006), accent_mat, axis="x", collision=False)
        )
    elif kind == "sfp":
        p.append(
            box(
                f"{prefix}_sfp_cage",
                (0.030, 0.014, 0.010),
                (x + d * 0.004, y, z + 0.007),
                "metal_aluminium",
                collision=False,
            )
        )
        p.append(
            box(
                f"{prefix}_sfp_face", (0.004, 0.012, 0.008), (x + d * 0.020, y, z + 0.007), "port_dark", collision=False
            )
        )
        for ci in range(8):
            p.append(
                box(
                    f"{prefix}_sfp_pad_{ci}",
                    (0.004, 0.0012, 0.0025),
                    (x + d * 0.021, y - 0.0042 + ci * 0.0012, z + 0.005),
                    "port_gold",
                    collision=False,
                )
            )
        p.append(
            box(f"{prefix}_sfp_pull", (0.026, 0.004, 0.004), (x - d * 0.006, y, z + 0.014), accent_mat, collision=False)
        )
        p.append(
            box(
                f"{prefix}_sfp_latch", (0.010, 0.010, 0.003), (x - d * 0.018, y, z + 0.006), accent_mat, collision=False
            )
        )
        p.append(
            cyl(
                f"{prefix}_boot", 0.004, 0.012, (x - d * 0.022, y, z + 0.006), "rubber_black", axis="x", collision=False
            )
        )
    elif kind in ("iec", "iec_c13", "iec_c19"):
        p.append(
            box(
                f"{prefix}_iec_face",
                (0.004, 0.016, 0.012),
                (x + d * 0.011, y, z + 0.007),
                "plastic_black",
                collision=False,
            )
        )
        for pi, (dy, dz) in enumerate(((-0.004, -0.002), (0.004, -0.002), (0.0, 0.003))):
            p.append(
                box(
                    f"{prefix}_iec_pin_{pi}",
                    (0.006, 0.0022, 0.0030),
                    (x + d * 0.013, y + dy, z + 0.007 + dz),
                    "metal_steel",
                    collision=False,
                )
            )
        for bi in range(3):
            p.append(
                cyl(
                    f"{prefix}_boot_{bi}",
                    0.0055 - bi * 0.0006,
                    0.005,
                    (x - d * (0.012 + bi * 0.005), y, z + 0.0065),
                    "rubber_black",
                    axis="x",
                    collision=False,
                )
            )
    elif kind in ("us", "eu"):
        # mains plug: molded body, two/three prongs, ribbed grip
        p.append(
            box(f"{prefix}_plug_face", (0.006, 0.026, 0.024), (x + d * 0.006, y, z + 0.012), body_mat, collision=False)
        )
        for pi, dy in enumerate((-0.008, 0.008)):
            p.append(
                box(
                    f"{prefix}_prong_{pi}",
                    (0.016, 0.0035, 0.006),
                    (x + d * 0.019, y + dy, z + 0.012),
                    "metal_brass",
                    collision=False,
                )
            )
        if kind == "eu":
            p.append(
                cyl(
                    f"{prefix}_earth_clip",
                    0.003,
                    0.010,
                    (x + d * 0.012, y, z + 0.020),
                    "metal_steel",
                    axis="x",
                    collision=False,
                )
            )
        for bi in range(3):
            p.append(
                cyl(
                    f"{prefix}_boot_{bi}",
                    0.006 - bi * 0.0006,
                    0.005,
                    (x - d * (0.014 + bi * 0.005), y, z + 0.010),
                    "rubber_black",
                    axis="x",
                    collision=False,
                )
            )
    else:
        p.append(
            box(
                f"{prefix}_generic_tip",
                (0.006, 0.012, 0.010),
                (x + d * 0.014, y, z + 0.006),
                accent_mat,
                collision=False,
            )
        )
        p.append(
            cyl(
                f"{prefix}_boot",
                0.0045,
                0.008,
                (x - d * 0.012, y, z + 0.006),
                "rubber_black",
                axis="x",
                collision=False,
            )
        )
    return p


def _cable(
    aid: str,
    label: str,
    desc: str,
    connectors: tuple[str, str],
    length_m: float,
    mats: tuple[str, str],
    *,
    tags: list[str],
    mass: float = 0.06,
    radius: float = 0.003,
    domain: str = "cables",
    coiled: bool = False,
) -> dict[str, Any]:
    """Cable asset with smooth multi-segment jacket, boots and detailed plugs."""
    prims: list[dict[str, Any]] = []
    h = 2 * radius
    if coiled:
        # flat multi-loop coil: 12 points per loop approximated with short
        # capsules/boxes around elliptical paths, plus two connector tails.
        loops = 3
        for li in range(loops):
            rr_x = 0.052 - li * 0.006
            rr_y = 0.036 - li * 0.004
            z = radius + li * h * 1.05
            pts = [(rr_x * math.cos(a * math.pi / 6.0), rr_y * math.sin(a * math.pi / 6.0), z) for a in range(12)]
            for j in range(12):
                x0, y0, z0 = pts[j]
                x1, y1, z1 = pts[(j + 1) % 12]
                mx, my, mz = (x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2
                yaw = math.degrees(math.atan2(y1 - y0, x1 - x0))
                seg_len = math.hypot(x1 - x0, y1 - y0) + radius * 1.2
                prims.append(
                    box(
                        f"coil_{li}_{j}",
                        (seg_len, radius * 2.0, h),
                        (mx, my, mz),
                        mats[0],
                        collision=(j < 3),
                        yaw_deg=yaw,
                    )
                )
        cx0, cy0, cz0 = 0.052, 0.0, radius
        cx1, cy1, cz1 = -0.052, 0.0, radius
        conn_a = (cx0 + 0.018, cy0, cz0)
        conn_b = (cx1 - 0.018, cy1, cz1)
        dir_a, dir_b = 1, -1
        prims.append(
            capsule("coil_tail_a", radius, 0.018, (cx0 + 0.005, cy0, cz0 + 0.002), mats[0], axis="x", collision=False)
        )
        prims.append(
            capsule("coil_tail_b", radius, 0.018, (cx1 - 0.005, cy1, cz1 + 0.002), mats[0], axis="x", collision=False)
        )
    else:
        # slightly wavy run made of 3 capsule/box segments for a cable-like silhouette
        run_len = max(length_m - 0.055, 0.04)
        n_seg = 3
        seg_len = run_len / n_seg
        for si in range(n_seg):
            sx = -run_len / 2 + seg_len * (si + 0.5)
            bend = 0.004 if si == 1 else -0.002
            prims.append(
                capsule(
                    f"cable_run_{si}",
                    radius,
                    seg_len + radius * 1.5,
                    (sx, bend, radius),
                    mats[0],
                    axis="x",
                    collision=(si == 0),
                )
            )
        # connectors at the two ends
        conn_a = (-length_m / 2 - 0.002, 0.0, radius)
        conn_b = (length_m / 2 + 0.002, 0.0, radius)
        dir_a, dir_b = -1, 1
        prims.append(
            capsule(
                "strain_cable_a", radius, 0.014, (-run_len / 2 - 0.004, 0.0, radius), mats[0], axis="x", collision=False
            )
        )
        prims.append(
            capsule(
                "strain_cable_b", radius, 0.014, (run_len / 2 + 0.004, 0.0, radius), mats[0], axis="x", collision=False
            )
        )
    accent = "plastic_white" if mats[1] == mats[0] else mats[1]
    prims.extend(
        _connector_prims(
            "connector_a",
            connectors[0],
            conn_a[0],
            conn_a[1],
            conn_a[2],
            dir_a,
            mats[1] if mats[1] != mats[0] else mats[0],
            accent,
        )
    )
    prims.extend(
        _connector_prims(
            "connector_b",
            connectors[1],
            conn_b[0],
            conn_b[1],
            conn_b[2],
            dir_b,
            mats[1] if mats[1] != mats[0] else mats[0],
            accent,
        )
    )
    # colour-coded identification band near each end
    for tag_name, bx, d in (("band_a", conn_a[0] - dir_a * 0.022, dir_a), ("band_b", conn_b[0] - dir_b * 0.022, dir_b)):
        prims.append(cyl(tag_name, radius * 1.2, 0.008, (bx, 0, radius), accent, axis="x", collision=False))
    tag_list = list(tags) + ["cable", "flexible", connectors[0], connectors[1]]
    return _spec(
        aid,
        label,
        desc,
        domain,
        tag_list,
        prims,
        mass_kg=mass,
        friction=0.65,
        manipulative=True,
        category="cables",
        soft=False,
        notes="Detailed procedural cable with segmented jacket, strain-relief boots and connector-specific geometry.",
    )


def _enrich_specs(specs: list[dict[str, Any]]) -> None:
    """Append reference-motivated visual detail prims across all asset families.

    All additions are visual-only (``collision=False``) and stay inside each
    asset's existing footprint envelope; collision geometry, mass and inertia
    estimates from ``_spec`` are left untouched.
    """
    by_id = {sp["id"]: sp for sp in specs}

    def add(aid: str, prims: list[dict[str, Any]]) -> None:
        sp = by_id.get(aid)
        if sp is not None:
            sp["prims"].extend(prims)

    # ---------------- Electrical infrastructure ----------------
    add(
        "breaker_panel_8way",
        [
            box("panel_enclosure_back", (0.40, 0.26, 0.006), (0, 0, 0.014), "metal_dark", collision=False),
            box("panel_rail_upper", (0.36, 0.028, 0.010), (0, -0.06, 0.020), "metal_steel", collision=False),
            box("panel_rail_lower", (0.36, 0.028, 0.010), (0, 0.06, 0.020), "metal_steel", collision=False),
            box("bus_bar", (0.34, 0.010, 0.006), (0, 0.0, 0.021), "metal_copper", collision=False),
        ]
        + [
            cyl(f"rail_slot_{i}", 0.0025, 0.002, (-0.15 + i * 0.030, -0.06, 0.026), "port_dark", collision=False)
            for i in range(11)
        ]
        + [
            box(
                f"breaker_slot_mark_{i}",
                (0.026, 0.030, 0.001),
                (-0.14 + i * 0.056, 0.06, 0.027),
                "label_white",
                collision=False,
            )
            for i in range(5)
        ]
        + [
            cyl(f"mount_hole_{i}", 0.004, 0.003, (sx * 0.195, sy * 0.135, 0.018), "port_dark", collision=False)
            for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1)))
        ],
    )

    add(
        "junction_box_open",
        [
            box("rim_front", (0.14, 0.006, 0.008), (0, -0.055, 0.068), "plastic_grey", collision=False),
            box("rim_back", (0.14, 0.006, 0.008), (0, 0.055, 0.068), "plastic_grey", collision=False),
            box("rim_left", (0.006, 0.11, 0.008), (-0.070, 0, 0.068), "plastic_grey", collision=False),
            box("rim_right", (0.006, 0.11, 0.008), (0.070, 0, 0.068), "plastic_grey", collision=False),
            box("terminal_base", (0.094, 0.030, 0.010), (0, 0.022, 0.010), "plastic_black", collision=False),
        ]
        + [
            box(
                f"terminal_slot_{i}",
                (0.007, 0.022, 0.010),
                (-0.036 + i * 0.018, 0.020, 0.020),
                "plastic_green",
                collision=False,
            )
            for i in range(5)
        ]
        + [
            cyl(
                f"terminal_screw_{i}", 0.0032, 0.003, (-0.036 + i * 0.018, 0.020, 0.027), "metal_steel", collision=False
            )
            for i in range(5)
        ]
        + [
            cyl(f"knockout_{i}", 0.013, 0.004, (sx * 0.070, 0, 0.034), "plastic_dark_grey", axis="x", collision=False)
            for i, sx in enumerate((-1, 1))
        ],
    )
    add(
        "terminal_block_12way",
        [
            box("mount_base", (0.126, 0.036, 0.004), (0, 0, 0.002), "plastic_black", collision=False),
        ]
        + [
            box(f"divider_{i}", (0.002, 0.032, 0.026), (-0.055 + i * 0.010, 0, 0.024), "plastic_green", collision=False)
            for i in range(12)
        ]
        + [
            cyl(f"screw_{i}", 0.0032, 0.004, (-0.050 + i * 0.009, 0, 0.030), "metal_steel", collision=False)
            for i in range(12)
        ]
        + [
            box(
                f"wire_entry_{i}",
                (0.006, 0.006, 0.006),
                (-0.052 + i * 0.0094, 0.018, 0.018),
                "port_dark",
                collision=False,
            )
            for i in range(12)
        ],
    )
    add(
        "wire_spool_red",
        [
            box("flange_top", (0.102, 0.102, 0.004), (0, 0, 0.028), "plastic_black", collision=False),
            box("flange_bottom", (0.102, 0.102, 0.004), (0, 0, 0.004), "plastic_black", collision=False),
            cyl("wire_layer_a", 0.048, 0.006, (0, 0, 0.014), "plastic_red", collision=False),
            cyl("wire_layer_b", 0.048, 0.006, (0, 0, 0.022), "plastic_red", collision=False),
            box("wire_tail", (0.030, 0.003, 0.003), (0.045, 0.010, 0.004), "plastic_red", collision=False),
        ],
    )
    add(
        "wire_spool_black",
        [
            box("flange_top", (0.102, 0.102, 0.004), (0, 0, 0.028), "plastic_black", collision=False),
            box("flange_bottom", (0.102, 0.102, 0.004), (0, 0, 0.004), "plastic_black", collision=False),
            cyl("wire_layer_a", 0.048, 0.006, (0, 0, 0.014), "plastic_dark_grey", collision=False),
            cyl("wire_layer_b", 0.048, 0.006, (0, 0, 0.022), "plastic_dark_grey", collision=False),
            box("wire_tail", (0.030, 0.003, 0.003), (0.045, 0.010, 0.004), "plastic_dark_grey", collision=False),
        ],
    )
    add(
        "wire_segment_short",
        [
            box("stripe_a", (0.020, 0.0042, 0.0042), (-0.045, 0, 0.002), "plastic_white", collision=False),
            box("stripe_b", (0.020, 0.0042, 0.0042), (0.045, 0, 0.002), "plastic_white", collision=False),
        ],
    )
    add(
        "multimeter_handheld",
        [
            box("screen_bezel", (0.064, 0.005, 0.042), (0, -0.0185, 0.116), "plastic_dark_grey", collision=False),
            box("screen", (0.054, 0.002, 0.032), (0, -0.0212, 0.116), "glass_dark", collision=False),
            box("grip_pad_l", (0.018, 0.004, 0.100), (-0.042, 0, 0.070), "plastic_dark_grey", collision=False),
            box("grip_pad_r", (0.018, 0.004, 0.100), (0.042, 0, 0.070), "plastic_dark_grey", collision=False),
        ]
        + [
            box(
                f"range_button_{i}",
                (0.014, 0.004, 0.008),
                (-0.025 + i * 0.025, -0.020, 0.062),
                "plastic_blue" if i % 2 else "plastic_grey",
                collision=False,
            )
            for i in range(3)
        ]
        + [
            box(
                f"dial_tick_{i}",
                (0.004, 0.002, 0.008),
                (0.020 * math.cos(i * math.pi / 4), 0.020 * math.sin(i * math.pi / 4), 0.091),
                "label_white",
                collision=False,
            )
            for i in range(8)
        ]
        + [
            cyl(
                f"jack_{i}",
                0.0035,
                0.004,
                (-0.018 + i * 0.036, 0, 0.008),
                "port_dark" if i != 1 else "plastic_red",
                collision=False,
            )
            for i in range(3)
        ]
        + [box("battery_door", (0.040, 0.006, 0.070), (0, 0.019, 0.070), "plastic_yellow", collision=False)],
    )
    add(
        "probe_lead_pair",
        [
            box("probe_a_grip", (0.050, 0.012, 0.012), (-0.010, 0, 0.006), "plastic_red", collision=False),
            box("probe_b_grip", (0.050, 0.012, 0.012), (-0.010, 0.030, 0.006), "plastic_black", collision=False),
            box("probe_a_collar", (0.008, 0.010, 0.010), (0.030, 0, 0.006), "plastic_white", collision=False),
            box("probe_b_collar", (0.008, 0.010, 0.010), (0.030, 0.030, 0.006), "plastic_red", collision=False),
            box("probe_a_needle", (0.018, 0.002, 0.002), (0.050, 0, 0.004), "metal_steel", collision=False),
            box("probe_b_needle", (0.018, 0.002, 0.002), (0.050, 0.030, 0.004), "metal_steel", collision=False),
            capsule("lead_wire_a", 0.0025, 0.060, (-0.040, 0.014, 0.003), "rubber_red", axis="x", collision=False),
            capsule("lead_wire_b", 0.0025, 0.060, (-0.040, 0.044, 0.003), "rubber_black", axis="x", collision=False),
        ],
    )

    # ---------------- Plugs: single bbox collider for stable resting ----------
    for aid in ("power_plug_us", "power_plug_eu", "power_plug_iec_c13", "power_plug_iec_c19"):
        sp = by_id.get(aid)
        if not sp:
            continue
        for pr in sp["prims"]:
            pr["collision"] = False
        dx, dy, dz = sp["dimensions_m"]["x"], sp["dimensions_m"]["y"], sp["dimensions_m"]["z"]
        sp["prims"].append(box(f"{aid}_bbox_collider", (dx, dy, dz), (0, 0, dz / 2), sp["material"], collision=True))

    # ---------------- Computer / network extras ----------------
    for aid in ("ethernet_cable_1m", "ethernet_cable_red_1m", "ethernet_cable_yellow_1m", "ethernet_cable_coiled"):
        sp = by_id.get(aid)
        if sp is None:
            continue
        # colour-coded cable tag and extra jacket ribs near one end
        add(
            aid,
            [
                box("cable_tag", (0.014, 0.010, 0.0012), (0.0, 0.010, 0.009), "label_white", collision=False),
                box(
                    "cable_tag_stripe",
                    (0.010, 0.004, 0.0014),
                    (0.0, 0.010, 0.010),
                    "label_blue"
                    if "red" not in aid and "yellow" not in aid
                    else ("label_red" if "red" in aid else "label_yellow"),
                    collision=False,
                ),
            ],
        )
    add(
        "keystone_patch_module",
        [
            box("jack_cavity", (0.014, 0.004, 0.012), (0, -0.010, 0.016), "port_dark", collision=False),
            box("jack_latch_notch", (0.006, 0.004, 0.004), (0, -0.010, 0.022), "port_dark", collision=False),
        ]
        + [
            box(
                f"jack_pin_{i}",
                (0.0008, 0.004, 0.001),
                (-0.0052 + i * 0.0015, -0.011, 0.0145),
                "port_gold",
                collision=False,
            )
            for i in range(8)
        ]
        + [
            box(
                f"punch_contact_{i}",
                (0.001, 0.005, 0.006),
                (-0.010 + i * 0.0033, 0.006, 0.018),
                "metal_copper",
                collision=False,
            )
            for i in range(8)
        ]
        + [box("clip_latch", (0.014, 0.004, 0.003), (0, 0.008, 0.003), "plastic_blue", collision=False)],
    )
    add(
        "router_4port",
        [
            box("top_panel", (0.19, 0.11, 0.003), (0, 0, 0.0365), "plastic_dark_grey", collision=False),
            box("front_trim", (0.19, 0.006, 0.024), (0, -0.071, 0.018), "plastic_dark_grey", collision=False),
            box("vent_top_a", (0.12, 0.004, 0.001), (0, 0.02, 0.0385), "port_dark", collision=False),
            box("vent_top_b", (0.12, 0.004, 0.001), (0, 0.032, 0.0385), "port_dark", collision=False),
        ]
        + [
            cyl(f"antenna_{i}", 0.004, 0.110, (sx * 0.075, 0.050, 0.085), "plastic_black", collision=False)
            for i, sx in enumerate((-1, 1), start=0)
        ]
        + [
            box(
                f"antenna_base_{i}",
                (0.014, 0.014, 0.014),
                (sx * 0.075, 0.050, 0.045),
                "plastic_dark_grey",
                collision=False,
            )
            for i, sx in enumerate((-1, 1), start=0)
        ]
        + [
            box(
                f"status_led_{i}",
                (0.004, 0.003, 0.003),
                (-0.080 + i * 0.012, -0.075, 0.026),
                "emissive_green" if i % 2 else "emissive_amber",
                collision=False,
            )
            for i in range(6)
        ],
    )
    add(
        "server_rack_cabinet",
        [
            box("top_panel", (0.54, 0.44, 0.012), (0, 0, 0.806), "metal_dark", collision=False),
            box("back_brace_a", (0.50, 0.020, 0.020), (0, -0.20, 0.38), "metal_aluminium", collision=False),
            box("back_brace_b", (0.50, 0.020, 0.020), (0, -0.20, 0.70), "metal_aluminium", collision=False),
            box("front_rail_l", (0.024, 0.020, 0.76), (-0.245, -0.205, 0.41), "metal_aluminium", collision=False),
            box("front_rail_r", (0.024, 0.020, 0.76), (0.245, -0.205, 0.41), "metal_aluminium", collision=False),
        ]
        + [
            box(
                f"rail_hole_{i}_{j}",
                (0.010, 0.004, 0.010),
                (-0.245 + j * 0.49, -0.216, 0.08 + i * 0.055),
                "port_dark",
                collision=False,
            )
            for i in range(12)
            for j in range(2)
        ]
        + [
            box(
                f"shelf_lip_{i}",
                (0.49, 0.018, 0.020),
                (0, -0.19, 0.30 if i == 0 else 0.55),
                "metal_aluminium",
                collision=False,
            )
            for i in range(2)
        ]
        + [
            cyl(f"caster_{i}", 0.032, 0.022, (sx * 0.22, sy * 0.17, 0.032), "rubber_black", axis="x", collision=False)
            for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1)))
        ],
    )
    for aid, w, d in (
        ("server_rack_1u", 0.44, 0.32),
        ("server_rack_2u", 0.44, 0.34),
        ("network_switch_16port", 0.44, 0.20),
        ("network_switch_8port", 0.26, 0.16),
        ("patch_panel_12port", 0.44, 0.10),
        ("patch_panel_24port", 0.44, 0.10),
    ):
        sp = by_id.get(aid)
        if sp:
            # extra chassis seam and rear PSU/vent details
            add(
                aid,
                [
                    box(
                        "chassis_seam_top",
                        (w * 0.95, 0.004, 0.002),
                        (0, 0, sp["dimensions_m"]["z"] + 0.001),
                        "port_dark",
                        collision=False,
                    ),
                    box(
                        "rear_psu_vent",
                        (w * 0.18, 0.004, sp["dimensions_m"]["z"] * 0.28),
                        (w * 0.32, d / 2 + 0.002, sp["dimensions_m"]["z"] * 0.55),
                        "port_dark",
                        collision=False,
                    ),
                    box(
                        "rear_psu_socket",
                        (0.030, 0.005, 0.018),
                        (w * 0.32, d / 2 + 0.004, sp["dimensions_m"]["z"] * 0.55),
                        "plastic_black",
                        collision=False,
                    ),
                ]
                + [
                    cyl(
                        f"rear_fan_ring_{k}",
                        0.030 if w > 0.3 else 0.020,
                        sp["dimensions_m"]["z"] * 0.28,
                        (-w * 0.22, d / 2 + 0.003, sp["dimensions_m"]["z"] * 0.55),
                        "plastic_dark_grey",
                        axis="y",
                        collision=False,
                    )
                    for k in range(1)
                ],
            )
    add(
        "sfp_switch_module",
        [
            box("latch", (0.030, 0.008, 0.004), (0, 0.005, 0.018), "metal_steel", collision=False),
            box("pull_tab", (0.026, 0.004, 0.008), (0, 0.008, 0.022), "plastic_blue", collision=False),
        ],
    )

    # ---------------- Mechanical assembly ----------------
    add(
        "flange_plate",
        [
            box("gasket", (0.094, 0.094, 0.0015), (0, 0, 0.001), "rubber_black", collision=False),
        ]
        + [
            cyl(f"bolt_hole_{i}", 0.0075, 0.013, (sx * 0.036, sy * 0.036, 0.007), "port_dark", collision=False)
            for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1)))
        ]
        + [cyl("bore", 0.012, 0.016, (0, 0, 0.018), "port_dark", collision=False)]
        + [
            cyl(f"bolt_{i}", 0.0045, 0.016, (sx * 0.036, sy * 0.036, 0.010), "metal_dark", collision=False)
            for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1)))
        ],
    )
    add(
        "pipe_segment",
        [
            cyl("bore_a", 0.012, 0.014, (-0.086, 0, 0.016), "port_dark", axis="x", collision=False),
            cyl("bore_b", 0.012, 0.014, (0.086, 0, 0.016), "port_dark", axis="x", collision=False),
            box("weld_seam", (0.006, 0.034, 0.034), (0.030, 0, 0.016), "metal_steel", collision=False),
        ],
    )
    add(
        "pipe_elbow",
        [
            cyl("bore_v", 0.012, 0.010, (0, 0, 0.057), "port_dark", collision=False),
            cyl("bore_h", 0.012, 0.012, (0.057, 0, 0.060), "port_dark", axis="x", collision=False),
            box("elbow_rib", (0.004, 0.036, 0.036), (0, 0, 0.060), "metal_steel", collision=False),
        ],
    )
    add(
        "pipe_tee",
        [
            cyl("bore_x_a", 0.012, 0.008, (-0.067, 0, 0.016), "port_dark", axis="x", collision=False),
            cyl("bore_x_b", 0.012, 0.008, (0.067, 0, 0.016), "port_dark", axis="x", collision=False),
            cyl("bore_z", 0.012, 0.008, (0, 0, 0.068), "port_dark", collision=False),
        ],
    )
    add(
        "pipe_flange_pair",
        [
            cyl("bolt_circle_a", 0.040, 0.0015, (-0.015, 0, 0.040), "metal_dark", axis="x", collision=False),
        ]
        + [
            cyl(f"flange_bolt_{i}", 0.0035, 0.034, (0, dy, 0.040 + dz), "metal_dark", axis="x", collision=False)
            for i, (dy, dz) in enumerate(((-0.028, 0), (0.028, 0), (0, 0.028), (0, -0.028)))
        ],
    )
    add(
        "valve_ball_handle",
        [
            cyl("flange_a", 0.034, 0.010, (-0.030, 0, 0.026), "metal_dark", axis="x", collision=False),
            cyl("flange_b", 0.034, 0.010, (0.030, 0, 0.026), "metal_dark", axis="x", collision=False),
            cyl("bore_a", 0.013, 0.010, (-0.036, 0, 0.026), "port_dark", axis="x", collision=False),
            cyl("bore_b", 0.013, 0.010, (0.036, 0, 0.026), "port_dark", axis="x", collision=False),
            cyl("stem_nut", 0.014, 0.012, (0, 0, 0.045), "metal_brass", collision=False),
            box("handle_grip", (0.026, 0.018, 0.014), (0.078, 0, 0.066), "plastic_yellow", collision=False),
        ],
    )
    add(
        "gear_spur",
        [
            box(
                f"tooth_{i}",
                (0.010, 0.006, 0.014),
                (0.049 * math.cos(i * 2 * math.pi / 12), 0.049 * math.sin(i * 2 * math.pi / 12), 0.007),
                "metal_steel",
                collision=False,
                yaw_deg=i * 30.0,
            )
            for i in range(12)
        ]
        + [
            cyl("hub_ring", 0.022, 0.002, (0, 0, 0.023), "metal_steel", collision=False),
            box("keyway", (0.005, 0.008, 0.014), (0.009, 0, 0.008), "port_dark", collision=False),
        ],
    )
    add(
        "bearing_unit",
        [
            cyl("inner_race", 0.020, 0.019, (0, 0, 0.009), "metal_steel", collision=False),
            cyl("bore", 0.009, 0.020, (0, 0, 0.010), "port_dark", collision=False),
        ]
        + [
            sphere(
                f"ball_{i}",
                0.0048,
                (0.0245 * math.cos(i * 2 * math.pi / 8), 0.0245 * math.sin(i * 2 * math.pi / 8), 0.010),
                "metal_aluminium",
                collision=False,
            )
            for i in range(8)
        ],
    )
    add(
        "shaft_keyed",
        [
            cyl("step_a", 0.016, 0.040, (-0.040, 0, 0.016), "metal_aluminium", axis="x", collision=False),
            cyl("step_b", 0.010, 0.030, (0.070, 0, 0.010), "metal_steel", axis="x", collision=False),
            box("keyway_a", (0.040, 0.006, 0.004), (0.020, 0, 0.026), "port_dark", collision=False),
            cyl("end_center_a", 0.004, 0.004, (-0.081, 0, 0.012), "port_dark", axis="x", collision=False),
            cyl("end_center_b", 0.004, 0.004, (0.081, 0, 0.012), "port_dark", axis="x", collision=False),
        ],
    )
    add(
        "pulley_grooved",
        [
            cyl("flange_top", 0.051, 0.004, (0, 0, 0.022), "metal_aluminium", collision=False),
            cyl("flange_bottom", 0.051, 0.004, (0, 0, 0.002), "metal_aluminium", collision=False),
            cyl("bore", 0.007, 0.030, (0, 0, 0.015), "port_dark", collision=False),
            box("set_screw", (0.008, 0.008, 0.006), (0.016, 0, 0.018), "metal_dark", collision=False),
            cyl("belt_band", 0.036, 0.008, (0, 0, 0.012), "rubber_black", collision=False),
        ],
    )
    add(
        "bracket_l_steel",
        [
            box("hole_a", (0.010, 0.001, 0.010), (0, -0.0045, 0.035), "port_dark", collision=False),
            box("hole_b", (0.010, 0.001, 0.010), (0, -0.0045, 0.052), "port_dark", collision=False),
            box("hole_c", (0.010, 0.001, 0.010), (-0.018, 0.050, 0.0085), "port_dark", collision=False),
            box("hole_d", (0.010, 0.001, 0.010), (0.018, 0.050, 0.0085), "port_dark", collision=False),
            box("weld_bead", (0.060, 0.010, 0.006), (0, 0.002, 0.010), "metal_dark", collision=False),
        ],
    )
    add(
        "mounting_plate_parts",
        [
            cyl("bore_a", 0.011, 0.011, (-0.03, 0, 0.008), "port_dark", collision=False),
            cyl("bore_b", 0.011, 0.011, (0.03, 0, 0.008), "port_dark", collision=False),
        ]
        + [
            box(f"slot_{i}", (0.022, 0.006, 0.011), (sx * 0.048, sy * 0.024, 0.005), "port_dark", collision=False)
            for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1)))
        ],
    )
    add(
        "hinge_butt",
        [
            cyl(
                f"knuckle_seg_{i}",
                0.008,
                0.006,
                (0, 0, 0.008 + i * 0.010),
                "metal_steel" if i % 2 else "metal_brass",
                collision=False,
            )
            for i in range(6)
        ]
        + [
            cyl(f"screw_{i}", 0.0028, 0.004, (sx * 0.024, sy * 0.011, 0.0025), "metal_dark", collision=False)
            for i, (sx, sy) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1)))
        ],
    )
    add(
        "spring_compression",
        [
            cyl(
                f"coil_ring_{i}",
                0.020 - (i % 2) * 0.002,
                0.004,
                (0.018 + i * 0.008, 0, 0.019),
                "metal_steel",
                axis="x",
                collision=False,
            )
            for i in range(7)
        ]
        + [
            cyl("end_flat_a", 0.021, 0.004, (-0.028, 0, 0.019), "metal_dark", axis="x", collision=False),
            cyl("end_flat_b", 0.021, 0.004, (0.028, 0, 0.019), "metal_dark", axis="x", collision=False),
        ],
    )
    add(
        "clamp_c",
        [
            box("frame_web", (0.030, 0.028, 0.030), (0, -0.085, 0.015), "metal_dark", collision=False),
            box("pad_fixed", (0.052, 0.006, 0.026), (0.025, -0.060, 0.015), "rubber_black", collision=False),
            box("pad_moving", (0.052, 0.006, 0.026), (0.025, 0.015, 0.015), "rubber_black", collision=False),
            cyl("screw_head", 0.013, 0.010, (0.025, 0.104, 0.015), "metal_steel", axis="y", collision=False),
            box("slide_bar", (0.012, 0.090, 0.012), (0.025, 0.058, 0.015), "metal_steel", collision=False),
        ],
    )
    add(
        "mechanical_assembly_jig",
        [
            box("plate_groove_a", (0.360, 0.006, 0.002), (0, 0.085, 0.017), "metal_dark", collision=False),
            box("plate_groove_b", (0.360, 0.006, 0.002), (0, -0.085, 0.017), "metal_dark", collision=False),
        ]
        + [
            cyl(f"bolt_hole_{i}", 0.006, 0.003, (sx * 0.175, sy * 0.110, 0.017), "port_dark", collision=False)
            for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1)))
        ]
        + [
            cyl(f"pin_collar_{i}", 0.015, 0.006, (px, py, 0.020), "metal_dark", collision=False)
            for i, (px, py) in enumerate(((-0.12, -0.06), (-0.12, 0.06)))
        ],
    )
    add(
        "vise_bench",
        [
            box("anvil", (0.060, 0.050, 0.020), (-0.090, 0.0, 0.040), "metal_steel", collision=False),
            box("jaw_serration_a", (0.120, 0.004, 0.012), (0, -0.030, 0.088), "metal_steel", collision=False),
            box("jaw_serration_b", (0.120, 0.004, 0.012), (0, 0.000, 0.088), "metal_steel", collision=False),
            cyl("screw_boss", 0.018, 0.030, (0, 0.060, 0.040), "metal_dark", axis="y", collision=False),
            cyl("handle_knob_a", 0.009, 0.012, (-0.060, 0.105, 0.040), "metal_dark", axis="x", collision=False),
            cyl("handle_knob_b", 0.009, 0.012, (0.060, 0.105, 0.040), "metal_dark", axis="x", collision=False),
        ]
        + [
            box(f"mount_slot_{i}", (0.024, 0.008, 0.002), (sx * 0.060, sy * 0.050, 0.026), "port_dark", collision=False)
            for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1)))
        ],
    )
    add(
        "pegboard_tools_panel",
        [
            box("frame_top", (0.57, 0.024, 0.022), (0, 0, 0.455), "wood_dark", collision=False),
            box("frame_bottom", (0.57, 0.024, 0.022), (0, 0, 0.030), "wood_dark", collision=False),
            box("frame_l", (0.022, 0.024, 0.42), (-0.275, 0, 0.242), "wood_dark", collision=False),
            box("frame_r", (0.022, 0.024, 0.42), (0.275, 0, 0.242), "wood_dark", collision=False),
        ]
        + [
            cyl(
                f"peg_hole_{i}_{j}",
                0.0045,
                0.003,
                (-0.22 + i * 0.055, -0.009, 0.090 + j * 0.055),
                "wood_dark",
                axis="y",
                collision=False,
            )
            for i in range(9)
            for j in range(6)
        ],
    )
    # ---------------- Tools ----------------
    for aid, handle_len, handle_r in (
        ("screwdriver_phillips", 0.100, 0.014),
        ("screwdriver_slotted", 0.095, 0.014),
        ("precision_screwdriver", 0.075, 0.008),
    ):
        sp = by_id.get(aid)
        if not sp:
            continue
        mat = sp["material"]
        add(
            aid,
            [
                cyl(
                    "handle_butt",
                    handle_r * 0.95,
                    0.010,
                    (-handle_len / 2 - 0.004, 0, handle_r * 0.86),
                    "rubber_black",
                    axis="x",
                    collision=False,
                ),
                cyl(
                    "handle_swivel",
                    handle_r * 0.55,
                    0.008,
                    (-handle_len / 2 - 0.012, 0, handle_r * 0.86),
                    mat,
                    axis="x",
                    collision=False,
                ),
                cyl(
                    "ferrule",
                    handle_r * 0.55,
                    0.012,
                    (handle_len / 2 + 0.004, 0, handle_r * 0.72),
                    "metal_steel",
                    axis="x",
                    collision=False,
                ),
            ]
            + [
                box(
                    f"handle_flute_{i}",
                    (handle_len * 0.74, 0.003, 0.002),
                    (
                        0,
                        handle_r * 0.95 * math.cos(i * math.pi / 3),
                        handle_r * 0.86 + handle_r * 0.95 * math.sin(i * math.pi / 3),
                    ),
                    "rubber_black" if mat != "plastic_black" else "plastic_grey",
                    collision=False,
                )
                for i in range(6)
            ],
        )
    add(
        "pliers_combination",
        [
            box("jaw_serration_a", (0.046, 0.004, 0.002), (0.070, -0.010, 0.013), "metal_dark", collision=False),
            box("jaw_serration_b", (0.046, 0.004, 0.002), (0.070, 0.010, 0.013), "metal_dark", collision=False),
            cyl("pivot_bolt", 0.007, 0.006, (0.025, 0, 0.017), "metal_steel", collision=False),
            cyl("pivot_slot", 0.004, 0.007, (0.025, 0, 0.018), "port_dark", collision=False),
            box("cutter_edge_a", (0.020, 0.010, 0.002), (0.037, -0.004, 0.0135), "metal_steel", collision=False),
            box("cutter_edge_b", (0.020, 0.010, 0.002), (0.037, 0.004, 0.0135), "metal_steel", collision=False),
        ]
        + [
            box(
                f"grip_ring_{i}",
                (0.004, 0.022, 0.017),
                (-0.075 + i * 0.018, -0.022 - i * 0.003, 0.007),
                "rubber_black",
                collision=False,
            )
            for i in range(4)
        ],
    )
    add(
        "wrench_adjustable",
        [
            box("jaw_scale", (0.070, 0.004, 0.001), (0.085, -0.013, 0.014), "port_dark", collision=False),
            cyl("worm_gear", 0.008, 0.018, (0.080, 0.010, 0.008), "metal_dark", axis="y", collision=False),
            box(
                "handle_grip",
                (0.130, 0.026, 0.014),
                (-0.020, 0, 0.007),
                "rubber_grip" if "rubber_grip" in PALETTE else "rubber_black",
                collision=False,
            ),
            box("handle_hole", (0.010, 0.008, 0.0145), (-0.080, 0, 0.007), "port_dark", collision=False),
            box("jaw_teeth_a", (0.032, 0.004, 0.004), (0.105, 0.038, 0.010), "metal_steel", collision=False),
            box("jaw_teeth_b", (0.032, 0.004, 0.004), (0.105, -0.036, 0.010), "metal_steel", collision=False),
        ],
    )
    add(
        "hammer_claw",
        [
            box("handle_grip", (0.110, 0.030, 0.030), (-0.070, 0, 0.014), "rubber_black", collision=False),
        ]
        + [
            cyl(f"grip_rib_{i}", 0.016, 0.004, (-0.115 + i * 0.028, 0, 0.014), "rubber_grey", axis="x", collision=False)
            for i in range(4)
        ]
        + [
            box("claw_split", (0.050, 0.004, 0.020), (0.172, 0.045, 0.018), "port_dark", collision=False),
            box("head_eye", (0.012, 0.022, 0.022), (0.120, 0.0, 0.018), "port_dark", collision=False),
            cyl("head_pin", 0.006, 0.036, (0.135, 0.0, 0.018), "metal_steel", collision=False),
        ],
    )
    add(
        "tape_measure",
        [
            cyl("blade_spool", 0.018, 0.024, (0, 0, 0.018), "metal_steel", collision=False),
            box("label", (0.036, 0.038, 0.001), (0, 0, 0.0355), "label_yellow", collision=False),
            box("belt_clip", (0.008, 0.022, 0.030), (0.038, 0, 0.018), "metal_steel", collision=False),
            box("lock_button", (0.014, 0.010, 0.006), (-0.006, 0.034, 0.024), "plastic_black", collision=False),
            box("blade_tip", (0.012, 0.004, 0.016), (-0.036, 0, 0.006), "metal_steel", collision=False),
        ],
    )
    add(
        "utility_knife",
        [
            box("blade_edge", (0.044, 0.002, 0.002), (0.080, 0, 0.0055), "metal_steel", collision=False),
            box("blade_holder", (0.020, 0.016, 0.012), (0.050, 0, 0.008), "metal_dark", collision=False),
        ]
        + [
            box(f"grip_rib_{i}", (0.006, 0.027, 0.016), (-0.060 + i * 0.018, 0, 0.007), "rubber_black", collision=False)
            for i in range(6)
        ]
        + [
            box("slider_track", (0.060, 0.006, 0.004), (0.015, 0, 0.015), "port_dark", collision=False),
            box("slider_button", (0.020, 0.014, 0.006), (0.015, 0, 0.019), "rubber_black", collision=False),
        ],
    )
    add(
        "tweezers_precision",
        [
            box("tip_a", (0.020, 0.003, 0.0015), (0.066, -0.002, 0.002), "metal_steel", collision=False),
            box("tip_b", (0.020, 0.003, 0.0015), (0.066, 0.002, 0.002), "metal_steel", collision=False),
            box("grip_a", (0.060, 0.010, 0.0015), (0.000, -0.007, 0.003), "metal_dark", collision=False),
            box("grip_b", (0.060, 0.010, 0.0015), (0.000, 0.007, 0.003), "metal_dark", collision=False),
            box("alignment_pin", (0.004, 0.010, 0.003), (-0.030, 0, 0.003), "metal_steel", collision=False),
        ],
    )
    add(
        "soldering_iron",
        [
            cyl("collar", 0.010, 0.014, (-0.010, 0, 0.012), "metal_steel", axis="x", collision=False),
            cyl("tip_cone", 0.0035, 0.022, (0.116, 0, 0.004), "metal_copper", axis="x", collision=False),
            box("switch_indicator", (0.008, 0.004, 0.004), (-0.080, 0, 0.028), "emissive_red", collision=False),
            box("heat_shield", (0.060, 0.024, 0.020), (0.038, 0, 0.009), "metal_aluminium", collision=False),
        ]
        + [
            cyl(
                f"grip_ring_{i}",
                0.017,
                0.005,
                (-0.035 + i * 0.016, 0, 0.014),
                "rubber_black",
                axis="x",
                collision=False,
            )
            for i in range(4)
        ],
    )
    add(
        "solder_reel",
        [
            cyl("flange_a", 0.036, 0.003, (0, 0, 0.004), "plastic_black", collision=False),
            cyl("flange_b", 0.036, 0.003, (0, 0, 0.016), "plastic_black", collision=False),
            box("wire_tail", (0.040, 0.003, 0.003), (0.038, 0.010, 0.004), "metal_steel", collision=False),
            box("label", (0.030, 0.020, 0.001), (0, 0, 0.0185), "label_yellow", collision=False),
        ],
    )
    add(
        "hex_key_set",
        [
            box("holder_hinge", (0.014, 0.026, 0.008), (-0.040, 0, 0.012), "metal_steel", collision=False),
            box("holder_label", (0.034, 0.020, 0.001), (0, 0, 0.021), "label_white", collision=False),
        ]
        + [
            box(
                f"hex_key_{i}",
                (0.004, 0.004, 0.005),
                (0.050 + i * 0.010, -0.014 + i * 0.007, 0.008),
                "metal_steel",
                collision=False,
            )
            for i in range(3)
        ],
    )
    # ---------------- Household / containers / lab ----------------
    add(
        "bowl_ceramic",
        [
            cyl("foot_ring", 0.055, 0.008, (0, 0, 0.004), "ceramic_light", collision=False),
            cyl("inner_food_surface", 0.064, 0.003, (0, 0, 0.040), "porcelain_white", collision=False),
            cyl("inner_wall", 0.074, 0.012, (0, 0, 0.036), "ceramic_light", collision=False),
            box("rim_accent", (0.018, 0.004, 0.003), (0.088, 0, 0.047), "ceramic_blue", collision=False),
        ],
    )
    add(
        "plate_dinner",
        [
            cyl("well", 0.095, 0.004, (0, 0, 0.007), "porcelain_white", collision=False),
            cyl("base_foot", 0.075, 0.005, (0, 0, 0.0025), "ceramic_light", collision=False),
            cyl("rim_line", 0.122, 0.0012, (0, 0, 0.0125), "ceramic_blue", collision=False),
        ],
    )
    add(
        "soup_spoon",
        [
            cyl("bowl_depression", 0.022, 0.003, (-0.070, 0, 0.0075), "metal_steel", collision=False),
            box("handle_ridge", (0.110, 0.004, 0.002), (0.040, 0, 0.005), "metal_steel", collision=False),
        ],
    )
    add(
        "fork_dinner",
        [
            box(
                f"tine_{i}", (0.032, 0.004, 0.0025), (-0.086, -0.009 + i * 0.006, 0.002), "metal_steel", collision=False
            )
            for i in range(4)
        ]
        + [box("neck", (0.020, 0.016, 0.003), (-0.050, 0, 0.002), "metal_steel", collision=False)],
    )
    add(
        "scoop_plastic",
        [
            box("scoop_bottom_rib_a", (0.070, 0.004, 0.004), (0, -0.012, 0.006), "plastic_white", collision=False),
            box("scoop_bottom_rib_b", (0.070, 0.004, 0.004), (0, 0.012, 0.006), "plastic_white", collision=False),
            box("handle_grip", (0.050, 0.024, 0.016), (0.095, 0, 0.018), "rubber_black", collision=False),
        ],
    )
    add(
        "measuring_cup_pitcher",
        [
            cyl("bottom", 0.048, 0.008, (0, 0, 0.004), "glass_clear", collision=False),
            cyl("spout_lip", 0.012, 0.020, (-0.050, 0, 0.130), "glass_clear", collision=False),
            box("handle_top", (0.030, 0.016, 0.012), (0.058, 0, 0.112), "glass_clear", collision=False),
            box("handle_bottom", (0.030, 0.016, 0.012), (0.058, 0, 0.035), "glass_clear", collision=False),
        ]
        + [
            box(
                f"measure_line_{i}",
                (0.028, 0.002, 0.002),
                (-0.043, 0, 0.045 + i * 0.018),
                "label_white",
                collision=False,
            )
            for i in range(4)
        ],
    )
    add(
        "bottle_water",
        [
            cyl("base", 0.030, 0.012, (0, 0, 0.006), "plastic_light_blue", collision=False),
            cyl("shoulder", 0.026, 0.022, (0, 0, 0.185), "plastic_light_blue", collision=False),
            cyl("cap_ring", 0.023, 0.006, (0, 0, 0.205), "plastic_blue", collision=False),
            box("label", (0.062, 0.004, 0.090), (0, -0.032, 0.095), "label_white", collision=False),
            box("label_stripe", (0.062, 0.0045, 0.022), (0, -0.0325, 0.070), "label_blue", collision=False),
        ]
        + [
            box(
                f"cap_rib_{i}",
                (0.004, 0.006, 0.022),
                (0.022 * math.cos(i * math.pi / 4), 0.022 * math.sin(i * math.pi / 4), 0.226),
                "plastic_blue",
                collision=False,
            )
            for i in range(4)
        ],
    )
    add(
        "jar_glass",
        [
            cyl("bottom", 0.043, 0.008, (0, 0, 0.004), "glass_clear", collision=False),
            cyl("neck", 0.038, 0.012, (0, 0, 0.108), "glass_clear", collision=False),
        ]
        + [
            box(
                f"lid_rib_{i}",
                (0.006, 0.008, 0.016),
                (0.047 * math.cos(i * math.pi / 4), 0.047 * math.sin(i * math.pi / 4), 0.119),
                "metal_brass",
                collision=False,
            )
            for i in range(6)
        ]
        + [box("label", (0.058, 0.004, 0.060), (0, -0.043, 0.062), "label_white", collision=False)],
    )
    add(
        "jar_lid_separate",
        [
            cyl("knurl", 0.044, 0.004, (0, 0, 0.010), "metal_brass", collision=False),
            box("grip_bar", (0.046, 0.008, 0.008), (0, 0, 0.020), "rubber_black", collision=False),
        ],
    )
    add(
        "cereal_box",
        [
            box("top_flap", (0.074, 0.186, 0.003), (0, 0, 0.2815), "cardboard", collision=False),
            box("front_art", (0.069, 0.120, 0.140), (0, -0.002, 0.190), "label_blue", collision=False),
            box("front_art_stripe", (0.069, 0.060, 0.020), (0, -0.002, 0.100), "label_yellow", collision=False),
            box("side_text", (0.004, 0.090, 0.090), (0.038, 0, 0.170), "label_white", collision=False),
            box("barcode", (0.050, 0.004, 0.030), (0, -0.095, 0.045), "label_white", collision=False),
        ]
        + [
            box(
                f"barcode_bar_{i}",
                (0.002, 0.0045, 0.024),
                (-0.020 + i * 0.005, -0.098, 0.045),
                "port_dark",
                collision=False,
            )
            for i in range(9)
        ],
    )
    add(
        "snack_pouch",
        [
            box("top_seal", (0.124, 0.018, 0.006), (0, 0.082, 0.040), "plastic_yellow", collision=False),
            box("bottom_gusset", (0.118, 0.176, 0.006), (0, 0, 0.003), "plastic_yellow", collision=False),
            box("label", (0.080, 0.090, 0.002), (0, -0.002, 0.046), "label_white", collision=False),
            box("label_art", (0.050, 0.040, 0.0022), (0, 0.010, 0.047), "label_red", collision=False),
        ],
    )
    for aid, w, d, h in (("shipping_box_small", 0.18, 0.14, 0.10), ("shipping_box_large", 0.34, 0.26, 0.22)):
        add(
            aid,
            [
                box("top_flaps", (w * 0.49, d * 0.96, 0.004), (-w * 0.24, 0, h + 0.002), "cardboard", collision=False),
                box("top_flaps_b", (w * 0.49, d * 0.96, 0.004), (w * 0.24, 0, h + 0.002), "cardboard", collision=False),
                box(
                    "front_label",
                    (w * 0.34, 0.004, h * 0.28),
                    (0, -d / 2 - 0.002, h * 0.55),
                    "label_white",
                    collision=False,
                ),
                box(
                    "fragile_mark",
                    (w * 0.10, 0.0045, h * 0.10),
                    (w * 0.28, -d / 2 - 0.002, h * 0.72),
                    "label_red",
                    collision=False,
                ),
                box(
                    "corner_tape_a",
                    (w * 0.06, 0.004, h * 0.98),
                    (-w / 2 + 0.03, -d / 2 - 0.001, h / 2),
                    "label_yellow",
                    collision=False,
                ),
            ]
            + [
                box(
                    f"barcode_bar_{i}",
                    (w * 0.015, 0.0045, h * 0.16),
                    (-w * 0.10 + i * w * 0.025, -d / 2 - 0.003, h * 0.42),
                    "port_dark",
                    collision=False,
                )
                for i in range(6)
            ],
        )
    for aid in ("tray_organizer", "storage_bin_small", "storage_bin_red"):
        sp = by_id.get(aid)
        if not sp:
            continue
        add(
            aid,
            [
                box("bottom_rib_a", (0.20, 0.006, 0.004), (0, -0.040, 0.010), sp["material"], collision=False),
                box("bottom_rib_b", (0.20, 0.006, 0.004), (0, 0.040, 0.010), sp["material"], collision=False),
                box(
                    "label_plate",
                    (0.08, 0.003, 0.04),
                    (0, -0.082 if "bin" in aid else -0.100, 0.050),
                    "label_white",
                    collision=False,
                ),
            ]
            + [
                box(f"handhold_{sx}", (0.004, 0.070, 0.020), (sx * 0.110, 0, 0.055), "port_dark", collision=False)
                for sx in (-1, 1)
            ],
        )
    for aid in ("folded_towl_cloth", "cloth_square_unfolded", "cloth_small_yellow", "pillow_mini"):
        sp = by_id.get(aid)
        if not sp:
            continue
        dx, dy, dz = sp["dimensions_m"]["x"], sp["dimensions_m"]["y"], sp["dimensions_m"]["z"]
        add(
            aid,
            [
                box(
                    "fold_line_a",
                    (dx * 0.92, 0.004, max(0.002, dz * 0.25)),
                    (0, -dy * 0.22, dz * 0.90),
                    "cloth_white",
                    collision=False,
                ),
                box(
                    "fold_line_b",
                    (dx * 0.92, 0.004, max(0.002, dz * 0.25)),
                    (0, dy * 0.22, dz * 0.90),
                    "cloth_white",
                    collision=False,
                ),
                box(
                    "hem_edge",
                    (dx * 0.96, 0.006, max(0.002, dz * 0.16)),
                    (0, dy / 2 - 0.004, dz * 0.72),
                    "cloth_white",
                    collision=False,
                ),
            ],
        )
    add(
        "sponge_scrub",
        [
            box("sponge_pore_patch", (0.060, 0.040, 0.001), (0, 0, 0.0265), "plastic_orange", collision=False),
            box("scour_fiber", (0.092, 0.062, 0.0015), (0, 0, 0.031), "plastic_green", collision=False),
        ],
    )
    add(
        "scrub_brush",
        [
            box(
                f"bristle_tuft_{i}",
                (0.014, 0.036, 0.010),
                (-0.032 + i * 0.016, 0, 0.047),
                "plastic_yellow",
                collision=False,
            )
            for i in range(5)
        ]
        + [box("handle_hole", (0.016, 0.010, 0.019), (0.125, 0, 0.026), "port_dark", collision=False)],
    )
    add(
        "snack_bar_wrapped",
        [
            box("wrapper_crimp_a", (0.008, 0.037, 0.020), (-0.062, 0, 0.009), "plastic_orange", collision=False),
            box("wrapper_crimp_b", (0.008, 0.037, 0.020), (0.062, 0, 0.009), "plastic_orange", collision=False),
            box("label_band", (0.070, 0.037, 0.001), (0, 0, 0.0185), "label_red", collision=False),
        ],
    )
    add(
        "cable_tie_pack",
        [
            box("header_card", (0.070, 0.060, 0.001), (0.040, 0, 0.0145), "label_blue", collision=False),
            box("hanging_hole", (0.012, 0.008, 0.0015), (0.040, 0.022, 0.0145), "port_dark", collision=False),
        ]
        + [
            box(
                f"tie_rib_{i}",
                (0.150, 0.004, 0.002),
                (-0.010, -0.026 + i * 0.007, 0.0145),
                "plastic_black",
                collision=False,
            )
            for i in range(7)
        ],
    )
    add(
        "drawer_unit_small",
        [
            box("top_surface", (0.25, 0.21, 0.008), (0, 0, 0.184), "wood_dark", collision=False),
            box("kick_base", (0.23, 0.19, 0.020), (0, 0, 0.010), "wood_dark", collision=False),
        ]
        + [
            box(
                f"drawer_front_trim_{i}",
                (0.21, 0.004, 0.004),
                (0, -0.106, 0.087 + i * 0.085),
                "metal_steel",
                collision=False,
            )
            for i in range(2)
        ]
        + [
            box(
                f"label_holder_{i}",
                (0.040, 0.003, 0.018),
                (0, -0.107, 0.050 + i * 0.085),
                "label_white",
                collision=False,
            )
            for i in range(2)
        ],
    )
    add(
        "cabinet_hinged_door_fixture",
        [
            box("top_overhang", (0.28, 0.22, 0.014), (0, 0, 0.300), "wood_dark", collision=False),
            box("plinth", (0.24, 0.18, 0.030), (0, 0, 0.015), "wood_dark", collision=False),
            box("door_panel_inset", (0.20, 0.004, 0.22), (0, -0.112, 0.150), "wood_light", collision=False),
        ]
        + [
            box(
                f"hinge_{i}", (0.014, 0.014, 0.036), (-0.108, -0.118, 0.060 + i * 0.180), "metal_steel", collision=False
            )
            for i in range(2)
        ]
        + [
            box(f"shelf_front_{i}", (0.21, 0.006, 0.012), (0, 0.090, 0.060 + i * 0.10), "wood_light", collision=False)
            for i in range(2)
        ],
    )
    add(
        "lab_sample_vial",
        [
            box("label_band_front", (0.030, 0.004, 0.024), (0, -0.015, 0.042), "label_white", collision=False),
            box("label_text", (0.018, 0.0045, 0.006), (0, -0.0155, 0.044), "label_blue", collision=False),
            cyl("liquid", 0.013, 0.032, (0, 0, 0.026), "glass_clear", collision=False),
            cyl("cap_ring", 0.019, 0.004, (0, 0, 0.080), "plastic_blue", collision=False),
        ]
        + [
            box(
                f"cap_rib_{i}",
                (0.003, 0.005, 0.016),
                (0.018 * math.cos(i * math.pi / 4), 0.018 * math.sin(i * math.pi / 4), 0.084),
                "plastic_blue",
                collision=False,
            )
            for i in range(4)
        ],
    )
    add(
        "lab_pipette",
        [
            box("finger_hook", (0.020, 0.008, 0.050), (0.016, 0, 0.145), "plastic_light_grey", collision=False),
            box("volume_window", (0.004, 0.012, 0.040), (0, -0.0145, 0.065), "label_white", collision=False),
            cyl("tip_ejector", 0.010, 0.024, (0, 0, 0.024), "plastic_blue", collision=False),
            cyl("tip_cone", 0.0035, 0.036, (0, 0, 0.016), "plastic_white", collision=False),
        ]
        + [
            box(f"plunger_rib_{i}", (0.004, 0.018, 0.004), (0, 0, 0.146 + i * 0.006), "plastic_blue", collision=False)
            for i in range(3)
        ],
    )
    add(
        "lab_rack_tubes",
        [
            box("rack_leg_l", (0.008, 0.050, 0.070), (-0.070, 0, 0.042), "plastic_blue", collision=False),
            box("rack_leg_r", (0.008, 0.050, 0.070), (0.070, 0, 0.042), "plastic_blue", collision=False),
            box("tube_label_a", (0.012, 0.004, 0.010), (-0.048, -0.010, 0.052), "label_white", collision=False),
        ]
        + [
            cyl(
                f"tube_liquid_{i}",
                0.007,
                0.035,
                (-0.048 + i * 0.032, 0, 0.036),
                "plastic_orange" if i % 2 else "plastic_blue",
                collision=False,
            )
            for i in range(4)
        ]
        + [
            cyl(f"tube_rim_{i}", 0.011, 0.004, (-0.048 + i * 0.032, 0, 0.100), "plastic_white", collision=False)
            for i in range(4)
        ],
    )
    add(
        "safety_goggles",
        [
            box("frame_a", (0.154, 0.008, 0.012), (0, 0.030, 0.030), "plastic_black", collision=False),
            box("frame_b", (0.154, 0.008, 0.012), (0, -0.030, 0.030), "plastic_black", collision=False),
            box("nose_bridge", (0.016, 0.050, 0.012), (0.072, 0, 0.030), "plastic_black", collision=False),
            box("lens_highlight", (0.120, 0.004, 0.004), (0, 0.010, 0.034), "glass_clear", collision=False),
            box("strap_buckle", (0.014, 0.024, 0.018), (-0.080, 0, 0.028), "plastic_black", collision=False),
        ],
    )
    add(
        "kitchen_sponge",
        [
            box("scour_layer", (0.088, 0.058, 0.004), (0, 0, 0.028), "plastic_green", collision=False),
            box("sponge_pores", (0.060, 0.040, 0.001), (0, 0, 0.0265), "plastic_orange", collision=False),
        ],
    )
    add(
        "cloth_small_yellow",
        [
            box("fold_crease_a", (0.150, 0.004, 0.0015), (0, -0.025, 0.0085), "label_yellow", collision=False),
            box("fold_crease_b", (0.150, 0.004, 0.0015), (0, 0.025, 0.0085), "label_yellow", collision=False),
        ],
    )
    add(
        "battery_aa",
        [
            cyl(
                "label_band",
                0.0072,
                0.030,
                (0, 0, 0.024),
                "label_black" if "label_black" in PALETTE else "plastic_dark_grey",
                axis="x",
                collision=False,
            ),
            cyl("plus_ring", 0.0073, 0.002, (0.024, 0, 0.014), "label_yellow", axis="x", collision=False),
            cyl("negative_terminal", 0.0045, 0.002, (-0.0255, 0, 0.014), "metal_steel", axis="x", collision=False),
        ],
    )
    add(
        "coin_stack",
        [
            cyl("coin_4", 0.012, 0.002, (0, 0, 0.007), "metal_steel", collision=False),
            cyl("coin_5", 0.012, 0.002, (0, 0, 0.009), "metal_brass", collision=False),
            box("coin_reed", (0.020, 0.004, 0.001), (0, 0, 0.010), "metal_dark", collision=False),
        ],
    )
    add(
        "pencil_wood",
        [
            box("ferrule", (0.010, 0.008, 0.008), (-0.076, 0, 0.0035), "metal_brass", collision=False),
            box("eraser", (0.010, 0.007, 0.007), (-0.086, 0, 0.0035), "plastic_red", collision=False),
            box("graphite", (0.008, 0.003, 0.003), (0.098, 0, 0.0035), "port_dark", collision=False),
            box("paint_stripe", (0.155, 0.0012, 0.0012), (0, 0, 0.0074), "label_yellow", collision=False),
        ],
    )
    add(
        "marker_pen",
        [
            cyl("cap_clip", 0.004, 0.030, (-0.072, 0.009, 0.010), "plastic_blue", axis="x", collision=False),
            box("body_label", (0.060, 0.001, 0.010), (-0.010, 0, 0.0165), "label_white", collision=False),
            cyl("tip_band", 0.009, 0.004, (-0.055, 0, 0.010), "label_white", axis="x", collision=False),
        ],
    )
    add(
        "notebook_small",
        [
            box("label_strip", (0.070, 0.050, 0.001), (0, 0.020, 0.021), "label_white", collision=False),
            box("elastic_band", (0.004, 0.194, 0.004), (0.066, 0, 0.018), "rubber_black", collision=False),
        ]
        + [
            box(
                f"spiral_ring_{i}",
                (0.012, 0.006, 0.006),
                (-0.064 + i * 0.016, -0.095, 0.022),
                "metal_steel",
                collision=False,
            )
            for i in range(9)
        ],
    )
    add(
        "tray_organizer",
        [
            box(
                f"divider_slot_{i}",
                (0.002, 0.18, 0.002),
                (0.060 + i * 0.030, 0, 0.031),
                "esd_mat_dark" if "esd_mat_dark" in PALETTE else "plastic_light_grey",
                collision=False,
            )
            for i in range(2)
        ],
    )
    for aid in ("block_cube_blue", "block_cube_red", "block_cube_green", "block_cube_yellow", "block_cube_white"):
        sp = by_id.get(aid)
        if sp:
            mat = sp["material"]
            add(
                aid,
                [
                    box("top_edge_a", (0.0405, 0.002, 0.002), (0, -0.0195, 0.039), mat, collision=False),
                    box("top_edge_b", (0.0405, 0.002, 0.002), (0, 0.0195, 0.039), mat, collision=False),
                    box("top_edge_c", (0.002, 0.0405, 0.002), (-0.0195, 0, 0.039), mat, collision=False),
                    box("top_edge_d", (0.002, 0.0405, 0.002), (0.0195, 0, 0.039), mat, collision=False),
                ],
            )
    add(
        "kettle_small",
        [
            cyl("base_plate", 0.082, 0.012, (0, 0, 0.006), "plastic_black", collision=False),
            cyl("water_window", 0.010, 0.090, (-0.078, 0, 0.095), "glass_dark", axis="z", collision=False),
            box("spout_lip", (0.026, 0.032, 0.014), (-0.102, 0, 0.168), "metal_steel", collision=False),
            box("lid_knob", (0.024, 0.024, 0.012), (0, 0, 0.204), "plastic_black", collision=False),
            box("handle_grip", (0.020, 0.086, 0.018), (0.108, 0, 0.125), "plastic_black", collision=False),
            box("power_switch", (0.014, 0.020, 0.008), (0.074, 0, 0.020), "plastic_red", collision=False),
        ],
    )


# ---------------------------------------------------------------------------
# Asset catalog
# ---------------------------------------------------------------------------
def build_object_specs() -> dict[str, dict[str, Any]]:
    """Return the full spec dict for every procedural object asset."""
    specs: list[dict[str, Any]] = []

    # ---------------- Networking / server infrastructure ----------------
    specs.append(
        _rack_unit(
            "server_rack_1u",
            "1U rack server (4 RJ45 ports)",
            4,
            "rj45",
            0.44,
            0.044,
            0.32,
            "plastic_dark_grey",
            "networking",
            ["server", "rack", "ports"],
            mass=4.5,
        )
    )
    specs.append(
        _rack_unit(
            "server_rack_2u",
            "2U rack server (8 RJ45 + 2 SFP)",
            8,
            "rj45",
            0.44,
            0.088,
            0.34,
            "plastic_dark_grey",
            "networking",
            ["server", "rack", "ports", "large"],
            mass=7.0,
        )
    )
    specs.append(
        _rack_unit(
            "network_switch_8port",
            "8-port managed network switch",
            8,
            "rj45",
            0.26,
            0.044,
            0.16,
            "plastic_black",
            "networking",
            ["switch", "ports", "small"],
            mass=1.1,
        )
    )
    specs.append(
        _rack_unit(
            "network_switch_16port",
            "16-port network switch",
            16,
            "rj45",
            0.44,
            0.044,
            0.20,
            "plastic_grey",
            "networking",
            ["switch", "ports", "rack"],
            mass=2.2,
        )
    )
    specs.append(
        _rack_unit(
            "patch_panel_12port",
            "12-port patch panel",
            12,
            "rj45",
            0.44,
            0.044,
            0.10,
            "metal_dark",
            "networking",
            ["patch_panel", "ports", "rack"],
            manipulative=False,
            mass=0.9,
        )
    )
    specs.append(
        _rack_unit(
            "patch_panel_24port",
            "24-port patch panel",
            24,
            "rj45",
            0.44,
            0.044,
            0.10,
            "metal_dark",
            "networking",
            ["patch_panel", "ports", "rack"],
            manipulative=False,
            mass=1.1,
        )
    )
    specs.append(
        _rack_unit(
            "router_4port",
            "Router with 4 LAN ports and antennas",
            4,
            "rj45",
            0.22,
            0.035,
            0.14,
            "plastic_black",
            "networking",
            ["router", "ports", "wireless"],
            mass=0.45,
        )
    )
    specs.append(
        _rack_unit(
            "sfp_switch_module",
            "SFP switch module insert",
            1,
            "sfp",
            0.10,
            0.022,
            0.12,
            "metal_aluminium",
            "networking",
            ["sfp", "module", "small"],
            mass=0.06,
        )
    )
    specs.append(
        _rack_unit(
            "keystone_patch_module",
            "Keystone jack module",
            1,
            "rj45",
            0.035,
            0.018,
            0.030,
            "plastic_blue",
            "networking",
            ["keystone", "jack", "small"],
            mass=0.012,
        )
    )
    specs.append(
        _rack_unit(
            "usb_hub_4port",
            "4-port USB hub",
            4,
            "usb",
            0.10,
            0.018,
            0.040,
            "plastic_black",
            "electronics",
            ["usb", "hub", "ports"],
            mass=0.06,
        )
    )

    specs.append(
        _cable(
            "ethernet_cable_1m",
            "Ethernet patch cable 1 m (straight)",
            "RJ45-to-RJ45 patch cable for server/switch connections.",
            ("rj45", "rj45"),
            0.30,
            ("plastic_blue", "plastic_light_blue"),
            tags=["ethernet", "patch", "data"],
            mass=0.05,
        )
    )
    specs.append(
        _cable(
            "ethernet_cable_red_1m",
            "Ethernet patch cable 1 m (red)",
            "Red RJ45-to-RJ45 patch cable (colour-coded connection map).",
            ("rj45", "rj45"),
            0.30,
            ("plastic_red", "plastic_red"),
            tags=["ethernet", "patch", "red"],
            mass=0.05,
        )
    )
    specs.append(
        _cable(
            "ethernet_cable_yellow_1m",
            "Ethernet patch cable 1 m (yellow)",
            "Yellow RJ45-to-RJ45 patch cable (colour-coded connection map).",
            ("rj45", "rj45"),
            0.30,
            ("plastic_yellow", "plastic_yellow"),
            tags=["ethernet", "patch", "yellow"],
            mass=0.05,
        )
    )
    specs.append(
        _cable(
            "ethernet_cable_coiled",
            "Coiled Ethernet patch cable",
            "Coiled blue patch cable stored for cable-management tasks.",
            ("rj45", "rj45"),
            0.14,
            ("plastic_blue", "plastic_blue"),
            tags=["ethernet", "coiled", "cable_management"],
            mass=0.06,
            coiled=True,
        )
    )
    specs.append(
        _cable(
            "fiber_patch_cable_lc",
            "LC fiber patch cable",
            "Thin fiber optic patch cable with duplex LC connectors.",
            ("lc", "lc"),
            0.28,
            ("plastic_yellow", "plastic_cyan"),
            tags=["fiber", "lc", "thin"],
            mass=0.025,
            radius=0.0015,
        )
    )
    specs.append(
        _cable(
            "console_cable_rj45_usb",
            "USB-to-console cable",
            "Console cable with USB-A on one end and RJ45 on the other.",
            ("usb", "rj45"),
            0.28,
            ("plastic_black", "plastic_black"),
            tags=["console", "usb", "rj45"],
            mass=0.045,
        )
    )
    specs.append(
        _cable(
            "dac_cable_sfp",
            "SFP+ DAC cable",
            "Short twinax DAC cable with SFP+ ends.",
            ("sfp", "sfp"),
            0.22,
            ("plastic_black", "metal_aluminium"),
            tags=["sfp", "dac", "data"],
            mass=0.07,
            radius=0.0035,
        )
    )

    specs.append(
        _spec(
            "server_rack_cabinet",
            "Open server rack cabinet",
            "Static 12U open-frame server rack fixture with shelves and cage-nut rails.",
            "networking",
            ["rack", "cabinet", "furniture", "fixture"],
            [
                box("base", (0.56, 0.46, 0.03), (0, 0, 0.015), "metal_dark"),
                box("shelf_1", (0.50, 0.40, 0.012), (0, 0, 0.30), "metal_dark", collision=True),
                box("shelf_2", (0.50, 0.40, 0.012), (0, 0, 0.55), "metal_dark", collision=True),
            ]
            + [
                box(f"post_{i}", (0.03, 0.03, 0.80), (sx * 0.26, sy * 0.20, 0.40 + 0.015), "metal_aluminium")
                for i, (sx, sy) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1)))
            ]
            + [
                box(f"cross_{i}", (0.50, 0.025, 0.025), (0, sy * 0.20, 0.18 + 0.22 * i), "metal_aluminium")
                for i, sy in enumerate((-1, 1))
                for _ in (0,)
            ],
            mass_kg=14.0,
            friction=0.6,
            manipulative=False,
            category="fixture",
            material="metal_dark",
        )
    )

    # ---------------- Electrical equipment & connectors ----------------
    def outlet_strip(
        aid: str, label: str, sockets: int, width: float, body_mat: str, tags: list[str], mass: float
    ) -> dict[str, Any]:
        """Power strip with real recessed socket apertures, switches and cord."""
        body_d, body_h = 0.060, 0.032
        prims: list[dict[str, Any]] = [
            box("body", (width, body_d, body_h), (0, 0, body_h / 2 + 0.004), body_mat),
            box("top_plate", (width * 0.985, body_d * 0.92, 0.004), (0, 0, body_h + 0.006), body_mat, collision=False),
            # beveled lower skirt / base
            box("base_skirt", (width * 1.01, body_d * 1.02, 0.008), (0, 0, 0.004), "rubber_black", collision=False),
        ]
        # rubber feet
        for i, sx in enumerate((-1, 1)):
            prims.append(
                cyl(f"foot_{i}", 0.010, 0.006, (sx * (width / 2 - 0.02), 0, 0.003), "rubber_black", collision=False)
            )
        # power cord + ribbed strain relief at one end
        cord_x = -width / 2 - 0.055
        prims.append(cyl("cord", 0.0038, 0.11, (cord_x, 0, 0.012), "rubber_black", axis="x", collision=False))
        for i in range(4):
            prims.append(
                cyl(
                    f"cord_rib_{i}",
                    0.0065 - i * 0.0007,
                    0.006,
                    (-width / 2 - 0.004 - i * 0.007, 0, 0.016),
                    "rubber_grey" if i % 2 else "rubber_black",
                    axis="x",
                    collision=False,
                )
            )
        prims.append(
            box(
                "cord_gland",
                (0.018, 0.024, 0.022),
                (-width / 2 + 0.002, 0, body_h / 2 + 0.004),
                "rubber_black",
                collision=False,
            )
        )
        # Individual sockets
        span = width * 0.80
        step = span / sockets
        for i in range(sockets):
            px = -span / 2 + step * (i + 0.5)
            plate_w = min(0.050, step * 0.80)
            # slightly raised socket faceplate with rounded-looking layered trim
            prims.append(
                box(
                    f"socket_face_{i}",
                    (plate_w, 0.040, 0.003),
                    (px, 0.004, body_h + 0.008),
                    "porcelain_white",
                    collision=False,
                )
            )
            prims.append(
                box(
                    f"socket_recess_{i}",
                    (plate_w * 0.78, 0.031, 0.002),
                    (px, 0.004, body_h + 0.0095),
                    "plastic_light_grey",
                    collision=False,
                )
            )
            # two receptacle slots + round earth opening, dark cavities
            for si, dx in enumerate((-0.007, 0.007)):
                prims.append(
                    box(
                        f"slot_{i}_{si}",
                        (0.0042, 0.016, 0.0025),
                        (px + dx, 0.004, body_h + 0.0105),
                        "port_dark",
                        collision=False,
                    )
                )
                # brass contact visible inside slot
                prims.append(
                    box(
                        f"slot_contact_{i}_{si}",
                        (0.0012, 0.011, 0.001),
                        (px + dx, 0.004, body_h + 0.0113),
                        "port_gold",
                        collision=False,
                    )
                )
            prims.append(
                cyl(f"earth_hole_{i}", 0.0030, 0.0025, (px, 0.021, body_h + 0.0105), "port_dark", collision=False)
            )
            prims.append(
                box(
                    f"earth_contact_{i}",
                    (0.0018, 0.004, 0.001),
                    (px, 0.022, body_h + 0.0113),
                    "port_gold",
                    collision=False,
                )
            )
            # individual rocker switch with bezel and I/O marks
            prims.append(
                box(
                    f"switch_bezel_{i}",
                    (0.018, 0.010, 0.003),
                    (px, -0.021, body_h + 0.009),
                    "plastic_dark_grey",
                    collision=False,
                )
            )
            prims.append(
                box(
                    f"switch_{i}",
                    (0.013, 0.008, 0.006),
                    (px, -0.021, body_h + 0.012),
                    "plastic_red" if i % 2 == 0 or body_mat == "plastic_white" else "emissive_green",
                    collision=False,
                )
            )
            prims.append(
                box(
                    f"switch_mark_{i}",
                    (0.006, 0.0012, 0.001),
                    (px, -0.034, body_h + 0.009),
                    "label_white",
                    collision=False,
                )
            )
        # Master rocker switch + power LED near one end
        prims.append(
            box(
                "master_switch_bezel",
                (0.022, 0.012, 0.003),
                (width * 0.40, -0.020, body_h + 0.009),
                "plastic_dark_grey",
                collision=False,
            )
        )
        prims.append(
            box(
                "master_switch",
                (0.015, 0.009, 0.007),
                (width * 0.40, -0.020, body_h + 0.013),
                "plastic_red",
                collision=False,
            )
        )
        prims.append(
            box(
                "power_led_ring",
                (0.008, 0.006, 0.002),
                (width * 0.41, 0.022, body_h + 0.009),
                "plastic_dark_grey",
                collision=False,
            )
        )
        prims.append(
            box(
                "power_led",
                (0.004, 0.003, 0.003),
                (width * 0.41, 0.022, body_h + 0.011),
                "emissive_red",
                collision=False,
            )
        )
        # spec label
        prims.append(
            box(
                "spec_label",
                (width * 0.22, 0.010, 0.001),
                (width * 0.06, -0.022, body_h + 0.0085),
                "label_white",
                collision=False,
            )
        )
        return _spec(
            aid,
            label,
            f"{sockets}-outlet power strip with individual switches and recessed socket contacts.",
            "electrical",
            tags + ["power_strip", "outlets", "ac"],
            prims,
            mass_kg=mass,
            friction=0.6,
            category="electrical",
            material=body_mat,
        )

    specs.append(
        outlet_strip(
            "power_strip_4outlet", "4-outlet power strip with switches", 4, 0.26, "plastic_white", ["small"], 0.45
        )
    )
    specs.append(
        outlet_strip("power_strip_6outlet", "6-outlet power strip", 6, 0.34, "plastic_black", ["medium"], 0.65)
    )
    specs.append(
        outlet_strip("pdu_1u_8outlet", "Rack PDU 8-outlet", 8, 0.44, "metal_dark", ["rack", "pdu", "large"], 2.4)
    )
    specs.append(
        outlet_strip(
            "pdu_vertical_6outlet", "Vertical rack PDU 6-outlet", 6, 0.30, "plastic_dark_grey", ["rack", "pdu"], 1.4
        )
    )

    def wall_outlet(aid: str, label: str, gangs: int) -> dict[str, Any]:
        width = 0.078 * gangs + 0.014
        prims: list[dict[str, Any]] = [
            box("plate", (width, 0.012, 0.118), (0, 0, 0.059), "plastic_white"),
            box("plate_bevel", (width * 0.94, 0.007, 0.108), (0, -0.001, 0.059), "plastic_light_grey", collision=False),
        ]
        for i in range(gangs):
            px = (i - (gangs - 1) / 2) * 0.078
            prims.append(
                box(f"face_{i}", (0.060, 0.004, 0.064), (px, -0.008, 0.060), "porcelain_white", collision=False)
            )
            prims.append(
                box(
                    f"face_recess_{i}",
                    (0.052, 0.0025, 0.056),
                    (px, -0.0105, 0.060),
                    "plastic_light_grey",
                    collision=False,
                )
            )
            # duplex receptacles: two slots each plus round ground hole with brass contacts
            for ri, rdx in enumerate((-0.012, 0.012)):
                for si, dx in enumerate((-0.004, 0.004)):
                    prims.append(
                        box(
                            f"slot_{i}_{ri}_{si}",
                            (0.0036, 0.002, 0.016),
                            (px + rdx + dx, -0.0118, 0.066),
                            "port_dark",
                            collision=False,
                        )
                    )
                    prims.append(
                        box(
                            f"slot_contact_{i}_{ri}_{si}",
                            (0.0010, 0.001, 0.011),
                            (px + rdx + dx, -0.0128, 0.066),
                            "port_gold",
                            collision=False,
                        )
                    )
                prims.append(
                    cyl(
                        f"gnd_{i}_{ri}",
                        0.0030,
                        0.002,
                        (px + rdx, -0.012, 0.048),
                        "port_dark",
                        axis="y",
                        collision=False,
                    )
                )
                prims.append(
                    box(
                        f"gnd_contact_{i}_{ri}",
                        (0.0016, 0.001, 0.004),
                        (px + rdx, -0.0127, 0.048),
                        "port_gold",
                        collision=False,
                    )
                )
        # cover screws top/bottom
        for sz in (0.0, 0.100):
            prims.append(
                cyl(
                    f"screw_{sz}",
                    0.0035,
                    0.002,
                    (0, -0.009, sz + 0.010 if sz == 0.0 else 0.110),
                    "metal_steel",
                    axis="y",
                    collision=False,
                )
            )
            prims.append(
                box(
                    f"screw_slot_{sz}",
                    (0.004, 0.0022, 0.0008),
                    (0, -0.0102, sz + 0.010 if sz == 0.0 else 0.110),
                    "port_dark",
                    collision=False,
                )
            )
        return _spec(
            aid,
            label,
            f"Wall outlet plate with {gangs} duplex socket(s), recessed apertures, contacts and screws.",
            "electrical",
            ["outlet", "wall", "ac", "connector"],
            prims,
            mass_kg=0.12,
            category="electrical",
            material="plastic_white",
        )

    specs.append(wall_outlet("wall_outlet_duplex", "Duplex wall outlet plate", 1))
    specs.append(wall_outlet("wall_outlet_quad", "Quad wall outlet plate", 2))

    def plug(aid: str, label: str, kind: str, body_mat: str, prong_mat: str, tags: list[str]) -> dict[str, Any]:
        """Mains/IEC plug with molded body, prongs/socket face and strain relief."""
        prims: list[dict[str, Any]] = [
            box("plug_body", (0.038, 0.030, 0.028), (0, 0, 0.022), body_mat),
            box("plug_grip", (0.032, 0.034, 0.010), (0, 0, 0.022), body_mat, collision=False),
            box("strain_relief", (0.020, 0.018, 0.016), (0, 0.026, 0.020), body_mat, collision=False),
        ]
        if kind == "us":
            prims.append(box("plug_face", (0.036, 0.008, 0.032), (0, -0.017, 0.022), body_mat, collision=False))
            for pi, dx in enumerate((-0.010, 0.010)):
                prims.append(
                    box(f"prong_{pi}", (0.0045, 0.020, 0.0065), (dx, -0.032, 0.024), prong_mat, collision=False)
                )
            prims.append(cyl("earth_pin", 0.0028, 0.018, (0, -0.030, 0.010), prong_mat, axis="y", collision=False))
        elif kind == "eu":
            prims.append(box("plug_face", (0.040, 0.010, 0.036), (0, -0.018, 0.022), body_mat, collision=False))
            prims.append(
                cyl("round_socket", 0.015, 0.006, (0, -0.024, 0.022), "plastic_dark_grey", axis="y", collision=False)
            )
            for pi, dx in enumerate((-0.009, 0.009)):
                prims.append(
                    cyl(f"prong_{pi}", 0.0025, 0.020, (dx, -0.036, 0.022), prong_mat, axis="y", collision=False)
                )
        elif kind == "iec":
            prims.append(box("iec_face", (0.030, 0.010, 0.022), (0, -0.017, 0.020), "plastic_black", collision=False))
            prims.append(box("iec_cavity", (0.024, 0.004, 0.016), (0, -0.023, 0.020), "port_dark", collision=False))
            # IEC C13/C19 female connector has three rectangular pin apertures
            for pi, (dx, dz) in enumerate(((-0.0075, 0.002), (0.0075, 0.002), (0.0, -0.003))):
                prims.append(
                    box(
                        f"iec_slot_{pi}",
                        (0.0035, 0.003, 0.006),
                        (dx, -0.0245, 0.020 + dz),
                        "port_dark",
                        collision=False,
                    )
                )
                prims.append(
                    box(
                        f"iec_contact_{pi}",
                        (0.0012, 0.001, 0.004),
                        (dx, -0.0248, 0.020 + dz),
                        prong_mat,
                        collision=False,
                    )
                )
            prims.append(
                box("iec_retention_clip", (0.026, 0.006, 0.003), (0, -0.012, 0.034), "plastic_black", collision=False)
            )
        # ribbed boot rings on the cable side
        for i in range(3):
            prims.append(
                cyl(
                    f"boot_rib_{i}",
                    0.008 - i * 0.001,
                    0.005,
                    (0, 0.040 + i * 0.005, 0.016),
                    "rubber_black" if i != 1 else "rubber_grey",
                    axis="y",
                    collision=False,
                )
            )
        prims.append(capsule("cable_tail", 0.0035, 0.050, (0, 0.070, 0.010), "rubber_black", axis="y", collision=False))
        prims.append(box("molded_mark", (0.012, 0.004, 0.002), (0, -0.004, 0.037), "label_white", collision=False))
        return _spec(
            aid,
            label,
            f"Power plug ({kind.upper()}) with molded grip, contacts and strain relief.",
            "electrical",
            tags + ["plug", "connector", kind],
            prims,
            mass_kg=0.055,
            category="electrical",
            material=body_mat,
        )

    specs.append(plug("power_plug_us", "US/NEMA power plug", "us", "plastic_black", "metal_brass", ["small"]))
    specs.append(plug("power_plug_eu", "EU Schuko power plug", "eu", "plastic_white", "metal_steel", ["small"]))
    specs.append(
        plug(
            "power_plug_iec_c13", "IEC C13 power connector", "iec", "plastic_black", "metal_brass", ["small", "server"]
        )
    )
    specs.append(
        plug("power_plug_iec_c19", "IEC C19 power connector", "iec", "plastic_blue", "metal_brass", ["medium", "pdu"])
    )

    specs.append(
        _cable(
            "power_cable_iec",
            "IEC power cable",
            "Power cable with IEC connector and wall plug.",
            ("iec", "us"),
            0.32,
            ("rubber_black", "plastic_black"),
            tags=["power", "iec", "ac"],
            mass=0.12,
            radius=0.004,
            domain="electrical",
        )
    )
    specs.append(
        _cable(
            "power_cable_extension",
            "Extension cord",
            "Domestic extension cord with two plug ends.",
            ("us", "us"),
            0.34,
            ("plastic_orange", "plastic_black"),
            tags=["power", "extension", "ac"],
            mass=0.16,
            radius=0.0045,
            domain="electrical",
        )
    )

    def switch_asset(aid: str, label: str, kind: str, size: float) -> dict[str, Any]:
        """Switches/buttons/breakers with realistic housings and terminals."""
        if kind == "toggle":
            prims = [
                box("plate", (size, size * 0.62, 0.008), (0, 0, 0.004), "plastic_white"),
                box(
                    "plate_bevel",
                    (size * 0.88, size * 0.50, 0.003),
                    (0, 0, 0.009),
                    "plastic_light_grey",
                    collision=False,
                ),
                box("base", (size * 0.50, size * 0.34, 0.014), (0, 0, 0.013), "plastic_dark_grey"),
                cyl("bushing", size * 0.07, 0.008, (0, 0, 0.024), "metal_brass", collision=False),
                box("lever", (0.008, 0.008, 0.020), (0, 0, 0.036), "metal_steel", yaw_deg=25),
                box("toggle_tip", (0.010, 0.010, 0.006), (0, 0, 0.047), "plastic_black", collision=False),
            ]
            for sx in (-1, 1):
                prims.append(
                    cyl(
                        f"plate_screw_{sx}",
                        size * 0.045,
                        0.003,
                        (sx * size * 0.38, 0, 0.012),
                        "metal_steel",
                        collision=False,
                    )
                )
                prims.append(
                    cyl(
                        f"terminal_{sx}",
                        size * 0.06,
                        0.012,
                        (sx * size * 0.22, 0, 0.006),
                        "metal_brass",
                        collision=False,
                    )
                )
            tags = ["switch", "toggle", "electrical"]
        elif kind == "rocker":
            prims = [
                box("housing", (size, size * 0.62, 0.016), (0, 0, 0.008), "plastic_black"),
                box("frame", (size * 0.94, size * 0.54, 0.004), (0, 0, 0.017), "plastic_dark_grey", collision=False),
                box("rocker", (size * 0.55, size * 0.40, 0.008), (0, 0, 0.020), "plastic_red", yaw_deg=0),
                box(
                    "rocker_face", (size * 0.48, size * 0.30, 0.002), (0.001, 0, 0.025), "plastic_red", collision=False
                ),
                box(
                    "mark_on",
                    (size * 0.08, size * 0.14, 0.001),
                    (size * 0.18, 0, 0.026),
                    "label_white",
                    collision=False,
                ),
                box(
                    "mark_off",
                    (size * 0.08, size * 0.08, 0.001),
                    (-size * 0.18, 0, 0.019),
                    "label_white",
                    collision=False,
                ),
                box(
                    "led",
                    (size * 0.06, size * 0.05, 0.003),
                    (size * 0.24, size * 0.18, 0.017),
                    "emissive_red",
                    collision=False,
                ),
            ]
            for sx in (-1, 1):
                prims.append(
                    cyl(
                        f"terminal_{sx}",
                        size * 0.07,
                        0.012,
                        (sx * size * 0.25, size * 0.18, 0.006),
                        "metal_brass",
                        collision=False,
                    )
                )
            tags = ["switch", "rocker", "power"]
        elif kind == "push":
            prims = [
                box("housing", (size, size * 0.7, 0.018), (0, 0, 0.009), "plastic_dark_grey"),
                box("bezel", (size * 0.80, size * 0.56, 0.004), (0, 0, 0.019), "plastic_black", collision=False),
                cyl("ring", size * 0.30, 0.004, (0, 0, 0.020), "metal_steel", collision=False),
                cyl("collar", size * 0.24, 0.008, (0, 0, 0.024), "metal_aluminium", collision=False),
                cyl("button", size * 0.20, 0.010, (0, 0, 0.031), "plastic_green"),
                cyl("button_bevel", size * 0.15, 0.002, (0, 0, 0.037), "plastic_green", collision=False),
            ]
            for sx in (-1, 1):
                prims.append(
                    cyl(
                        f"terminal_{sx}",
                        size * 0.05,
                        0.010,
                        (sx * size * 0.25, 0, 0.005),
                        "metal_brass",
                        collision=False,
                    )
                )
                prims.append(
                    cyl(
                        f"screw_{sx}",
                        size * 0.04,
                        0.003,
                        (sx * size * 0.30, size * 0.18, 0.020),
                        "metal_steel",
                        collision=False,
                    )
                )
            tags = ["button", "push", "input"]
        elif kind == "estop":
            prims = [
                box("housing", (size, size * 0.8, 0.026), (0, 0, 0.013), "plastic_yellow"),
                box(
                    "housing_lip",
                    (size * 0.92, size * 0.72, 0.006),
                    (0, 0, 0.028),
                    "plastic_dark_grey",
                    collision=False,
                ),
                cyl("guard_ring", size * 0.34, 0.012, (0, 0, 0.036), "plastic_dark_grey", collision=False),
                cyl("collar", size * 0.14, 0.014, (0, 0, 0.036), "metal_steel", collision=False),
                cyl("mushroom_stem", size * 0.10, 0.018, (0, 0, 0.050), "plastic_red"),
                cyl("mushroom_cap", size * 0.34, 0.020, (0, 0, 0.068), "plastic_red"),
                cyl("mushroom_rim", size * 0.37, 0.006, (0, 0, 0.058), "plastic_red", collision=False),
                box(
                    "label", (size * 0.40, size * 0.12, 0.002), (0, -size * 0.32, 0.029), "label_white", collision=False
                ),
            ]
            for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1))):
                prims.append(
                    cyl(
                        f"mount_screw_{i}",
                        0.0035,
                        0.004,
                        (sx * size * 0.36, sy * size * 0.26, 0.030),
                        "metal_steel",
                        collision=False,
                    )
                )
            tags = ["estop", "button", "safety"]
        else:  # breaker
            h = 0.048
            prims = [
                box("body", (size, size * 0.80, h), (0, 0, h / 2), "plastic_white"),
                box(
                    "front_face",
                    (size * 0.90, size * 0.70, 0.004),
                    (0, -size * 0.05, h + 0.001),
                    "plastic_light_grey",
                    collision=False,
                ),
                box(
                    "toggle_slot",
                    (size * 0.34, size * 0.20, 0.003),
                    (0, -size * 0.05, h + 0.004),
                    "port_dark",
                    collision=False,
                ),
                box(
                    "toggle",
                    (size * 0.26, size * 0.16, 0.018),
                    (0, -size * 0.08, h + 0.014),
                    "plastic_blue",
                    yaw_deg=-8,
                ),
                box(
                    "terminal_top_a",
                    (size * 0.22, 0.006, 0.012),
                    (-size * 0.20, size * 0.36, 0.012),
                    "metal_steel",
                    collision=False,
                ),
                box(
                    "terminal_top_b",
                    (size * 0.22, 0.006, 0.012),
                    (size * 0.20, size * 0.36, 0.012),
                    "metal_steel",
                    collision=False,
                ),
                box(
                    "terminal_bot_a",
                    (size * 0.22, 0.006, 0.012),
                    (-size * 0.20, -size * 0.36, 0.012),
                    "metal_steel",
                    collision=False,
                ),
                box(
                    "terminal_bot_b",
                    (size * 0.22, 0.006, 0.012),
                    (size * 0.20, -size * 0.36, 0.012),
                    "metal_steel",
                    collision=False,
                ),
                box("din_clip", (size * 0.62, 0.010, 0.016), (0, size * 0.38, 0.024), "metal_dark", collision=False),
                box(
                    "label_strip",
                    (size * 0.72, 0.003, 0.007),
                    (0, -size * 0.41, h + 0.006),
                    "label_white",
                    collision=False,
                ),
                box(
                    "rating_mark",
                    (size * 0.28, 0.001, 0.010),
                    (0, -size * 0.405, h / 2 + 0.006),
                    "label_blue",
                    collision=False,
                ),
            ]
            for ti, (sx, sy) in enumerate(((-0.20, 0.36), (0.20, 0.36), (-0.20, -0.36), (0.20, -0.36))):
                prims.append(
                    cyl(
                        f"terminal_screw_{ti}",
                        0.0030,
                        0.003,
                        (sx * size, sy * size, 0.027),
                        "metal_steel",
                        collision=False,
                    )
                )
            tags = ["breaker", "switch", "electrical"]
        return _spec(
            aid,
            label,
            f"Electrical {kind} device ({size * 100:.0f} cm scale) for switching/operating tasks.",
            "electrical",
            tags,
            prims,
            mass_kg=0.05 if kind != "estop" else 0.14,
            category="electrical",
            material="plastic_black",
        )

    specs.append(switch_asset("toggle_switch", "Toggle switch", "toggle", 0.045))
    specs.append(switch_asset("rocker_switch", "Rocker power switch", "rocker", 0.050))
    specs.append(switch_asset("push_button", "Green push button", "push", 0.045))
    specs.append(switch_asset("emergency_stop_button", "Emergency stop button", "estop", 0.080))
    specs.append(switch_asset("circuit_breaker_20a", "20A circuit breaker", "breaker", 0.035))
    specs.append(switch_asset("circuit_breaker_double", "Double-pole circuit breaker", "breaker", 0.050))

    specs.append(
        _spec(
            "breaker_panel_8way",
            "8-way breaker panel fixture",
            "Open electrical distribution panel backboard with DIN-rail positions.",
            "electrical",
            ["panel", "breaker", "fixture", "electrical"],
            [
                box("backboard", (0.42, 0.30, 0.012), (0, 0, 0.006), "metal_dark"),
                box("din_rail_1", (0.36, 0.03, 0.012), (0, -0.06, 0.017), "metal_steel"),
                box("din_rail_2", (0.36, 0.03, 0.012), (0, 0.06, 0.017), "metal_steel"),
                box("label_strip", (0.32, 0.025, 0.002), (0, 0.11, 0.013), "label_white", collision=False),
            ],
            mass_kg=1.2,
            category="fixture",
            material="metal_dark",
            manipulative=False,
        )
    )

    specs.append(
        _spec(
            "junction_box_open",
            "Open junction box",
            "Small open electrical junction box with terminal strip.",
            "electrical",
            ["junction", "box", "container"],
            [
                box("bottom", (0.14, 0.11, 0.008), (0, 0, 0.004), "plastic_grey"),
                box("wall_front", (0.14, 0.006, 0.06), (0, -0.052, 0.038), "plastic_grey"),
                box("wall_back", (0.14, 0.006, 0.06), (0, 0.052, 0.038), "plastic_grey"),
                box("wall_left", (0.006, 0.11, 0.06), (-0.067, 0, 0.038), "plastic_grey"),
                box("wall_right", (0.006, 0.11, 0.06), (0.067, 0, 0.038), "plastic_grey"),
                box("terminal", (0.09, 0.025, 0.020), (0, 0.02, 0.020), "plastic_blue"),
            ],
            mass_kg=0.35,
            category="electrical",
            material="plastic_grey",
        )
    )

    specs.append(
        _spec(
            "terminal_block_12way",
            "12-way terminal block",
            "Screw terminal strip for wiring tasks.",
            "electrical",
            ["terminal", "block", "small", "wiring"],
            [
                box("body", (0.12, 0.032, 0.022), (0, 0, 0.011), "plastic_green"),
                box("rail", (0.105, 0.018, 0.004), (0, 0, 0.024), "metal_steel", collision=False),
            ]
            + [
                box(
                    f"screw_{i}", (0.006, 0.006, 0.004), (-0.048 + i * 0.0087, 0, 0.026), "metal_steel", collision=False
                )
                for i in range(4)
            ],
            mass_kg=0.04,
            category="electrical",
            material="plastic_green",
        )
    )

    specs.append(
        _spec(
            "wire_spool_red",
            "Red hookup wire spool",
            "Spool of red wire for stripping/routing tasks.",
            "electrical",
            ["wire", "spool", "red", "thin"],
            [
                cyl("core", 0.025, 0.030, (0, 0, 0.015), "plastic_black"),
                cyl("wire", 0.045, 0.022, (0, 0, 0.015), "plastic_red"),
            ],
            mass_kg=0.09,
            category="electrical",
            material="plastic_red",
        )
    )
    specs.append(
        _spec(
            "wire_spool_black",
            "Black hookup wire spool",
            "Spool of black wire.",
            "electrical",
            ["wire", "spool", "black", "thin"],
            [
                cyl("core", 0.025, 0.030, (0, 0, 0.015), "plastic_black"),
                cyl("wire", 0.045, 0.022, (0, 0, 0.015), "plastic_dark_grey"),
            ],
            mass_kg=0.09,
            category="electrical",
            material="plastic_black",
        )
    )
    specs.append(
        _spec(
            "wire_segment_short",
            "Short stripped wire segment",
            "Single short insulated wire segment with exposed ends.",
            "electrical",
            ["wire", "thin", "small"],
            [
                capsule("insulation", 0.002, 0.10, (0, 0, 0.002), "plastic_red", axis="x"),
                box("end_a", (0.012, 0.002, 0.002), (-0.062, 0, 0.002), "metal_copper", collision=False),
                box("end_b", (0.012, 0.002, 0.002), (0.062, 0, 0.002), "metal_copper", collision=False),
            ],
            mass_kg=0.005,
            category="electrical",
            material="plastic_red",
        )
    )

    specs.append(
        _spec(
            "multimeter_handheld",
            "Handheld digital multimeter",
            "Multimeter with display and rotary dial for probing/inspection tasks.",
            "electrical",
            ["multimeter", "tool", "test", "electronics"],
            [
                box("body", (0.080, 0.036, 0.150), (0, 0, 0.075), "plastic_yellow"),
                box("screen", (0.055, 0.004, 0.032), (0, -0.018, 0.118), "glass_dark", collision=False),
                cyl("dial", 0.018, 0.010, (0, 0, 0.080), "plastic_black"),
                box("bumper", (0.086, 0.040, 0.018), (0, 0, 0.150), "plastic_black", collision=False),
            ],
            mass_kg=0.28,
            category="tools",
            material="plastic_yellow",
        )
    )
    specs.append(
        _spec(
            "probe_lead_pair",
            "Multimeter probe lead pair",
            "Pair of test probes with flexible leads.",
            "electrical",
            ["probe", "lead", "tool", "thin"],
            [
                cyl("probe_a", 0.006, 0.090, (0, 0, 0.006), "plastic_red", axis="x"),
                cyl("probe_b", 0.006, 0.090, (0, 0.030, 0.006), "plastic_black", axis="x"),
                box("tip_a", (0.035, 0.003, 0.003), (0.062, 0, 0.004), "metal_steel", collision=False),
                box("tip_b", (0.035, 0.003, 0.003), (0.062, 0.030, 0.004), "metal_steel", collision=False),
            ],
            mass_kg=0.045,
            category="tools",
            material="plastic_red",
        )
    )

    # ---------------- Computer hardware ----------------
    # ---- Motherboard with socket, DIMM/PCIe slots, heatsinks and rear I/O
    mb_prims: list[dict[str, Any]] = [
        box("pcb", (0.305, 0.244, 0.006), (0, 0, 0.003), "circuit_green"),
        box("rear_io_shroud", (0.155, 0.040, 0.034), (0.060, 0.112, 0.022), "plastic_dark_grey"),
        box("io_cover_trim", (0.150, 0.004, 0.006), (0.060, 0.090, 0.040), "metal_steel", collision=False),
        # CPU socket frame with retention lever and load plate
        box("socket_base", (0.056, 0.056, 0.008), (-0.058, 0.032, 0.010), "metal_dark"),
        box("socket_frame_top", (0.060, 0.008, 0.012), (-0.058, 0.060, 0.014), "metal_aluminium", collision=False),
        box("socket_frame_bot", (0.060, 0.008, 0.012), (-0.058, 0.004, 0.014), "metal_aluminium", collision=False),
        box("socket_frame_l", (0.008, 0.056, 0.012), (-0.087, 0.032, 0.014), "metal_aluminium", collision=False),
        box("socket_frame_r", (0.008, 0.056, 0.012), (-0.029, 0.032, 0.014), "metal_aluminium", collision=False),
        box("socket_cavity", (0.044, 0.044, 0.004), (-0.058, 0.032, 0.015), "port_dark", collision=False),
        box("socket_lever", (0.006, 0.058, 0.006), (-0.093, 0.030, 0.021), "metal_steel", collision=False),
        box("socket_lever_handle", (0.014, 0.010, 0.006), (-0.093, 0.058, 0.024), "metal_steel", collision=False),
        # Four DDR DIMM slots with alternating latches
    ]
    for i in range(4):
        sy = -0.012 - i * 0.012
        mb_prims.append(
            box(f"dimm_slot_{i}", (0.112, 0.006, 0.010), (0.055, sy, 0.011), "plastic_black", collision=False)
        )
        mb_prims.append(
            box(f"dimm_cavity_{i}", (0.104, 0.0022, 0.004), (0.055, sy, 0.0165), "port_dark", collision=False)
        )
        mb_prims.append(
            box(
                f"dimm_latch_a_{i}",
                (0.006, 0.006, 0.016),
                (-0.008, sy, 0.014),
                "plastic_white" if i % 2 else "plastic_blue",
                collision=False,
            )
        )
        mb_prims.append(
            box(
                f"dimm_latch_b_{i}",
                (0.006, 0.006, 0.016),
                (0.118, sy, 0.014),
                "plastic_white" if i % 2 else "plastic_blue",
                collision=False,
            )
        )
    # PCIe slots (x16 with metal armour + two x1)
    mb_prims.extend(
        [
            box("pcie_x16_slot", (0.092, 0.010, 0.010), (0.050, -0.070, 0.011), "metal_steel", collision=False),
            box("pcie_x16_cavity", (0.086, 0.0035, 0.004), (0.050, -0.070, 0.0168), "port_dark", collision=False),
            box("pcie_x16_latch", (0.010, 0.008, 0.014), (0.100, -0.070, 0.015), "plastic_blue", collision=False),
            box("pcie_x1_a", (0.028, 0.008, 0.009), (-0.008, -0.090, 0.0105), "plastic_black", collision=False),
            box("pcie_x1_a_cav", (0.024, 0.003, 0.003), (-0.008, -0.090, 0.0155), "port_dark", collision=False),
            box("pcie_x1_b", (0.028, 0.008, 0.009), (0.060, -0.094, 0.0105), "plastic_black", collision=False),
            box("pcie_x1_b_cav", (0.024, 0.003, 0.003), (0.060, -0.094, 0.0155), "port_dark", collision=False),
            box("m2_heatsink", (0.070, 0.026, 0.006), (0.070, 0.035, 0.012), "metal_aluminium", collision=False),
            box("chipset_heatsink", (0.046, 0.046, 0.018), (0.095, 0.050, 0.015), "metal_dark"),
            box("chipset_badge", (0.026, 0.026, 0.002), (0.095, 0.050, 0.025), "metal_steel", collision=False),
            box("vrm_heatsink_a", (0.095, 0.026, 0.020), (-0.095, 0.090, 0.016), "metal_dark"),
            box("vrm_heatsink_b", (0.026, 0.060, 0.020), (-0.122, 0.030, 0.016), "metal_dark"),
            box("atx_24pin", (0.010, 0.052, 0.014), (0.145, -0.060, 0.012), "plastic_white", collision=False),
            box("atx_24pin_cav", (0.004, 0.046, 0.009), (0.1505, -0.060, 0.012), "port_dark", collision=False),
            box("sata_ports", (0.030, 0.008, 0.012), (0.132, -0.010, 0.012), "plastic_blue", collision=False),
            box("cmos_battery", (0.020, 0.020, 0.004), (0.080, -0.012, 0.010), "metal_steel", collision=False),
            box("brand_heatsink_strip", (0.060, 0.006, 0.004), (0.095, 0.050, 0.026), "label_white", collision=False),
        ]
    )
    # VRM choke rows / capacitors
    for i in range(6):
        mb_prims.append(
            box(
                f"vrm_choke_{i}",
                (0.010, 0.010, 0.010),
                (-0.118 + i * 0.018, 0.102, 0.012),
                "metal_grey",
                collision=False,
            )
        )
    for i in range(5):
        mb_prims.append(
            cyl(f"cap_{i}", 0.0045, 0.010, (-0.100 + i * 0.020, 0.075, 0.012), "metal_aluminium", collision=False)
        )
    # rear I/O ports (USB stack, ethernet jack, audio, HDMI)
    for i in range(2):
        mb_prims.append(
            box(
                f"io_usb_stack_{i}",
                (0.016, 0.010, 0.018),
                (0.008 + i * 0.030, 0.132, 0.025),
                "metal_steel",
                collision=False,
            )
        )
        mb_prims.append(
            box(
                f"io_usb_cav_{i}",
                (0.012, 0.004, 0.006),
                (0.008 + i * 0.030, 0.138, 0.027),
                "port_dark",
                collision=False,
            )
        )
    mb_prims.append(box("io_hdmi", (0.018, 0.010, 0.010), (-0.018, 0.132, 0.022), "metal_steel", collision=False))
    mb_prims.append(
        box("io_audio_jacks", (0.034, 0.010, 0.014), (0.090, 0.132, 0.022), "plastic_green", collision=False)
    )
    mb_prims.extend(_rj45_port_prims("io_eth", 0.070, 0.026, 0.135, 0.014, 0.012, cavity_depth=0.008, labels=False))
    # mounting holes (screw heads)
    for i, (mx, my) in enumerate(
        ((-0.138, -0.105), (-0.138, 0.105), (0.138, -0.105), (0.138, 0.105), (0.0, 0.105), (0.0, -0.105))
    ):
        mb_prims.append(cyl(f"mount_screw_{i}", 0.0045, 0.004, (mx, my, 0.008), "metal_brass", collision=False))
        mb_prims.append(cyl(f"mount_hole_{i}", 0.0022, 0.005, (mx, my, 0.0085), "port_dark", collision=False))
    specs.append(
        _spec(
            "motherboard_atx",
            "ATX motherboard",
            "Detailed ATX motherboard with CPU socket/frame, four DDR slots with latches, armoured PCIe slot, heatsinks, VRM chokes and rear I/O ports.",
            "computer_hardware",
            ["motherboard", "electronics", "flat", "ports"],
            mb_prims,
            mass_kg=0.72,
            category="computer_hardware",
            material="circuit_green",
        )
    )

    # ---- CPU
    specs.append(
        _spec(
            "cpu_processor",
            "CPU processor",
            "Square CPU package with PCB substrate, chamfered heat spreader, orientation triangle and contact pads.",
            "computer_hardware",
            ["cpu", "small", "electronics", "precision"],
            [
                box("substrate", (0.045, 0.045, 0.003), (0, 0, 0.0015), "circuit_green"),
                box("heatspreader", (0.038, 0.038, 0.004), (0, 0, 0.005), "metal_aluminium"),
                box("heatspreader_top", (0.034, 0.034, 0.001), (0, 0, 0.0075), "metal_steel", collision=False),
                box("ihs_step_l", (0.004, 0.030, 0.002), (-0.016, 0, 0.0075), "metal_dark", collision=False),
                box("ihs_step_r", (0.004, 0.030, 0.002), (0.016, 0, 0.0075), "metal_dark", collision=False),
                box("orientation_tri", (0.004, 0.004, 0.001), (-0.018, -0.018, 0.0038), "port_gold", collision=False),
                box("notch_a", (0.003, 0.002, 0.0032), (-0.010, -0.019, 0.0016), "port_dark", collision=False),
                box("notch_b", (0.003, 0.002, 0.0032), (0.010, -0.019, 0.0016), "port_dark", collision=False),
            ],
            mass_kg=0.045,
            category="computer_hardware",
            material="metal_aluminium",
        )
    )

    # ---- DDR DIMM
    ram_prims = [
        box("pcb", (0.133, 0.031, 0.004), (0, 0, 0.002), "circuit_blue"),
        box("spd_chip", (0.010, 0.008, 0.003), (-0.056, 0.004, 0.0055), "plastic_black", collision=False),
    ]
    for i in range(8):
        ram_prims.append(
            box(
                f"memory_chip_{i}",
                (0.011, 0.018, 0.004),
                (-0.046 + i * 0.0135, 0.002, 0.006),
                "plastic_black",
                collision=False,
            )
        )
        ram_prims.append(
            box(
                f"chip_label_{i}",
                (0.007, 0.010, 0.0008),
                (-0.046 + i * 0.0135, 0.002, 0.0082),
                "label_white",
                collision=False,
            )
        )
    for i in range(20):
        ram_prims.append(
            box(
                f"gold_finger_{i}",
                (0.0045, 0.0012, 0.0032),
                (-0.060 + i * 0.0063, -0.0158, 0.0018),
                "port_gold",
                collision=False,
            )
        )
    ram_prims.extend(
        [
            box("key_notch", (0.004, 0.003, 0.0042), (0.002, -0.0158, 0.002), "port_dark", collision=False),
            box("heatspreader_top", (0.128, 0.028, 0.0015), (0, 0, 0.009), "metal_aluminium", collision=False),
            box("heatspreader_fin_a", (0.126, 0.002, 0.004), (0, 0.010, 0.010), "metal_grey", collision=False),
            box("heatspreader_fin_b", (0.126, 0.002, 0.004), (0, -0.008, 0.010), "metal_grey", collision=False),
        ]
    )
    specs.append(
        _spec(
            "ram_stick_ddr",
            "DDR RAM module",
            "Detailed DDR DIMM with PCB, eight memory chips, gold edge fingers, key notch and heat spreader.",
            "computer_hardware",
            ["ram", "dimm", "thin", "electronics", "precision"],
            ram_prims,
            mass_kg=0.020,
            category="computer_hardware",
            material="circuit_blue",
        )
    )

    # ---- Graphics card
    gpu_prims: list[dict[str, Any]] = [
        box("pcb", (0.270, 0.100, 0.006), (0, 0, 0.018), "circuit_green"),
        box("shroud", (0.250, 0.115, 0.032), (0, 0, 0.038), "plastic_dark_grey"),
        box("shroud_top", (0.244, 0.108, 0.006), (0, 0, 0.057), "metal_dark"),
        box("shroud_accent_a", (0.030, 0.118, 0.030), (-0.120, 0, 0.038), "plastic_grey", collision=False),
        box("shroud_accent_b", (0.030, 0.118, 0.030), (0.120, 0, 0.038), "plastic_grey", collision=False),
        box("logo_strip", (0.070, 0.004, 0.010), (0.0, 0.060, 0.040), "label_white", collision=False),
        box("backplate", (0.260, 0.104, 0.003), (0, 0, 0.010), "metal_dark", collision=False),
        box("bracket", (0.008, 0.120, 0.042), (-0.139, 0, 0.030), "metal_steel"),
        box("bracket_tab", (0.020, 0.016, 0.006), (-0.145, 0.052, 0.050), "metal_steel", collision=False),
        box("pcie_finger", (0.085, 0.004, 0.018), (-0.040, 0.004, 0.009), "port_gold", collision=False),
        box("pcie_notch", (0.004, 0.0042, 0.0182), (-0.022, 0.004, 0.009), "port_dark", collision=False),
    ]
    # Heatsink fin stack visible at the top edge near the PCB
    for i in range(12):
        gpu_prims.append(
            box(
                f"heatsink_fin_{i}",
                (0.003, 0.082, 0.010),
                (-0.105 + i * 0.019, 0, 0.062),
                "metal_aluminium",
                collision=False,
            )
        )
    # Two fans with central hub, ring and blades
    for fi, fx in enumerate((-0.060, 0.060)):
        gpu_prims.append(cyl(f"fan_ring_{fi}", 0.040, 0.006, (fx, 0, 0.061), "metal_dark", collision=False))
        gpu_prims.append(cyl(f"fan_well_{fi}", 0.034, 0.005, (fx, 0, 0.061), "port_dark", collision=False))
        gpu_prims.append(cyl(f"fan_hub_{fi}", 0.011, 0.008, (fx, 0, 0.065), "metal_steel", collision=False))
        for bi in range(9):
            ang = bi * 40.0
            a = math.radians(ang)
            bx = fx + 0.021 * math.cos(a)
            by = 0.021 * math.sin(a)
            gpu_prims.append(
                box(
                    f"fan_{fi}_blade_{bi}",
                    (0.026, 0.007, 0.003),
                    (bx, by, 0.063),
                    "plastic_black",
                    collision=False,
                    yaw_deg=ang + 25,
                )
            )
    # Display outputs on bracket (DP x3 + HDMI)
    for di, dy in enumerate((-0.036, -0.018, 0.0, 0.020)):
        gpu_prims.append(
            box(f"display_port_{di}", (0.006, 0.013, 0.010), (-0.142, dy, 0.030), "metal_steel", collision=False)
        )
        gpu_prims.append(
            box(f"display_port_cav_{di}", (0.003, 0.009, 0.006), (-0.146, dy, 0.030), "port_dark", collision=False)
        )
    # 8-pin PCIe power connector on top edge
    gpu_prims.extend(
        [
            box("power_connector", (0.040, 0.012, 0.012), (0.085, 0.020, 0.066), "plastic_black", collision=False),
            box("power_connector_cav", (0.034, 0.008, 0.008), (0.085, 0.020, 0.074), "port_dark", collision=False),
        ]
    )
    for pi in range(8):
        gpu_prims.append(
            box(
                f"power_pin_{pi}",
                (0.003, 0.004, 0.003),
                (0.070 + pi * 0.0043, 0.020, 0.070),
                "port_gold",
                collision=False,
            )
        )
    specs.append(
        _spec(
            "gpu_card",
            "PCIe graphics card",
            "Detailed dual-slot PCIe graphics card with shroud, backplate, fin stack, twin fans, display outputs and 8-pin power connector.",
            "computer_hardware",
            ["gpu", "pcie", "large", "electronics"],
            gpu_prims,
            mass_kg=0.85,
            category="computer_hardware",
            material="plastic_dark_grey",
        )
    )

    # ---- SSDs / HDD
    specs.append(
        _spec(
            "ssd_2_5",
            "2.5-inch SSD",
            "Compact solid-state drive with aluminium casing, label, screws and SATA connector.",
            "computer_hardware",
            ["ssd", "drive", "storage", "electronics"],
            [
                box("body", (0.070, 0.100, 0.007), (0, 0, 0.0035), "metal_aluminium"),
                box("cover", (0.068, 0.098, 0.0015), (0, 0, 0.0075), "metal_steel", collision=False),
                box("label", (0.054, 0.076, 0.0012), (0, 0.004, 0.0085), "label_blue", collision=False),
                box("label_stripe", (0.050, 0.012, 0.0014), (0, 0.030, 0.0088), "label_white", collision=False),
                box("connector_body", (0.026, 0.008, 0.006), (-0.012, -0.053, 0.004), "plastic_black", collision=False),
                box("connector_tongue", (0.022, 0.006, 0.0025), (-0.012, -0.058, 0.0045), "port_gold", collision=False),
                box("connector_cut", (0.006, 0.005, 0.003), (-0.028, -0.053, 0.0065), "port_dark", collision=False),
            ]
            + [
                cyl(f"case_screw_{i}", 0.003, 0.002, (sx * 0.030, sy * 0.043, 0.0088), "metal_steel", collision=False)
                for i, (sx, sy) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1)))
            ],
            mass_kg=0.055,
            category="computer_hardware",
            material="metal_aluminium",
        )
    )
    specs.append(
        _spec(
            "hdd_3_5",
            "3.5-inch hard drive",
            "Heavy hard disk drive with cast aluminium body, top cover, spindle, label and SATA/power connectors.",
            "computer_hardware",
            ["hdd", "drive", "storage", "heavy"],
            [
                box("body", (0.1016, 0.147, 0.022), (0, 0, 0.011), "metal_aluminium"),
                box("top_cover", (0.098, 0.140, 0.003), (0, 0, 0.0235), "metal_steel", collision=False),
                box("label", (0.080, 0.095, 0.0015), (0, 0.012, 0.0262), "label_white", collision=False),
                box("label_stripe", (0.074, 0.014, 0.0016), (0, 0.048, 0.0266), "label_blue", collision=False),
                cyl("spindle_platter", 0.030, 0.0015, (0, 0.012, 0.0265), "metal_dark", collision=False),
                cyl("spindle_motor", 0.009, 0.0025, (0, 0.012, 0.0275), "metal_steel", collision=False),
                box("sata_connector", (0.014, 0.020, 0.007), (-0.040, -0.078, 0.007), "plastic_black", collision=False),
                box("sata_contacts", (0.010, 0.008, 0.002), (-0.040, -0.087, 0.008), "port_gold", collision=False),
                box(
                    "power_connector", (0.024, 0.020, 0.007), (-0.010, -0.078, 0.007), "plastic_black", collision=False
                ),
                box("power_contacts", (0.018, 0.008, 0.002), (-0.010, -0.087, 0.008), "port_gold", collision=False),
                box("jumper_block", (0.024, 0.008, 0.005), (0.020, -0.078, 0.008), "plastic_black", collision=False),
            ]
            + [
                cyl(f"cover_screw_{i}", 0.0032, 0.002, (sx * 0.035, sy * 0.060, 0.0258), "metal_steel", collision=False)
                for i, (sx, sy) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1)))
            ],
            mass_kg=0.45,
            category="computer_hardware",
            material="metal_aluminium",
        )
    )

    # ---- M.2 SSD
    m2_prims = [
        box("pcb", (0.080, 0.022, 0.003), (0, 0, 0.0015), "circuit_blue"),
        box("controller_chip", (0.012, 0.014, 0.0025), (-0.012, 0, 0.004), "plastic_black", collision=False),
        box("nand_chip_a", (0.018, 0.014, 0.0025), (0.008, 0, 0.004), "plastic_black", collision=False),
        box("nand_chip_b", (0.018, 0.014, 0.0025), (0.030, 0, 0.004), "plastic_black", collision=False),
        box("label", (0.026, 0.012, 0.001), (0.008, 0, 0.006), "label_white", collision=False),
        box("connector", (0.006, 0.018, 0.003), (-0.043, 0, 0.002), "port_gold", collision=False),
        box("connector_key", (0.002, 0.004, 0.0032), (-0.043, 0.003, 0.002), "port_dark", collision=False),
        cyl("mount_hole", 0.0030, 0.0035, (0.038, 0, 0.0018), "port_dark", collision=False),
        cyl("mount_hole_ring", 0.0048, 0.0032, (0.038, 0, 0.0016), "port_gold", collision=False),
    ]
    for pi in range(8):
        m2_prims.append(
            box(
                f"gold_edge_{pi}",
                (0.003, 0.0014, 0.003),
                (-0.040 + pi * 0.0013, -0.010, 0.0015),
                "port_gold",
                collision=False,
            )
        )
    specs.append(
        _spec(
            "m2_ssd_stick",
            "M.2 NVMe SSD",
            "Detailed M.2 SSD with PCB, controller/NAND chips, label, gold edge contacts and mounting notch.",
            "computer_hardware",
            ["ssd", "m2", "thin", "small", "electronics"],
            m2_prims,
            mass_kg=0.008,
            category="computer_hardware",
            material="circuit_blue",
        )
    )

    # ---- PSU
    psu_prims: list[dict[str, Any]] = [
        box("body", (0.150, 0.140, 0.082), (0, 0, 0.045), "metal_dark"),
        box("top_cover", (0.146, 0.136, 0.004), (0, 0, 0.088), "metal_steel", collision=False),
        box("side_label", (0.002, 0.110, 0.055), (0.076, 0.0, 0.045), "label_white", collision=False),
        box("side_label_stripe", (0.0022, 0.095, 0.012), (0.077, 0.0, 0.060), "label_blue", collision=False),
        cyl("fan_ring", 0.062, 0.004, (0, 0, 0.091), "metal_dark", collision=False),
        cyl("fan_well", 0.057, 0.004, (0, 0, 0.091), "port_dark", collision=False),
        cyl("fan_hub", 0.016, 0.010, (0, 0, 0.092), "plastic_black", collision=False),
        box("socket", (0.030, 0.026, 0.006), (0.050, -0.073, 0.050), "plastic_black", collision=False),
        box("socket_cavity", (0.024, 0.020, 0.003), (0.050, -0.077, 0.050), "port_dark", collision=False),
        box("switch", (0.022, 0.016, 0.008), (-0.035, -0.075, 0.050), "plastic_red", collision=False),
        box("switch_bezel", (0.026, 0.020, 0.005), (-0.035, -0.072, 0.050), "plastic_black", collision=False),
        box("modular_panel", (0.055, 0.006, 0.035), (-0.040, -0.073, 0.025), "plastic_black", collision=False),
    ]
    for i in range(8):
        fan_y = -0.036 + i * 0.0103
        psu_prims.append(
            box(
                f"fan_grille_bar_{i}",
                (0.100 - abs(i - 3.5) * 0.010, 0.003, 0.002),
                (0, fan_y, 0.096),
                "metal_steel",
                collision=False,
            )
        )
    for i in range(5):
        psu_prims.append(
            cyl(
                f"fan_blade_{i}",
                0.028,
                0.003,
                (0.032 * math.cos(i * 72 * math.pi / 180), 0.032 * math.sin(i * 72 * math.pi / 180), 0.094),
                "plastic_black",
                collision=False,
            )
        )
    for i in range(4):
        psu_prims.append(
            box(
                f"modular_socket_{i}",
                (0.010, 0.004, 0.012),
                (-0.058 + i * 0.013, -0.078, 0.024),
                "port_dark",
                collision=False,
            )
        )
    for i, (dx, dz) in enumerate(((-0.006, 0.0), (0.006, 0.0), (0.0, 0.004))):
        psu_prims.append(
            box(f"iec_pin_{i}", (0.003, 0.004, 0.004), (0.050 + dx, -0.079, 0.050 + dz), "metal_brass", collision=False)
        )
    # cable bundle exiting modular panel
    psu_prims.append(
        capsule("cable_bundle", 0.008, 0.080, (-0.025, -0.135, 0.018), "rubber_black", axis="y", collision=False)
    )
    psu_prims.append(
        box("cable_bundle_clip", (0.026, 0.012, 0.018), (-0.025, -0.105, 0.018), "plastic_black", collision=False)
    )
    for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1))):
        psu_prims.append(
            cyl(f"foot_{i}", 0.008, 0.004, (sx * 0.060, sy * 0.055, 0.002), "rubber_black", collision=False)
        )
    specs.append(
        _spec(
            "psu_atx",
            "ATX power supply unit",
            "Detailed ATX PSU with honeycomb-style fan grille, fan blades, IEC inlet, rocker switch, modular sockets and cable bundle.",
            "computer_hardware",
            ["psu", "power", "computer", "large"],
            psu_prims,
            mass_kg=1.60,
            category="computer_hardware",
            material="metal_dark",
        )
    )

    # ---- PCIe NIC / generic expansion card
    nic_prims: list[dict[str, Any]] = [
        box("pcb", (0.180, 0.070, 0.004), (0, 0, 0.018), "circuit_green"),
        box("bracket", (0.006, 0.085, 0.040), (-0.093, 0, 0.030), "metal_steel"),
        box("bracket_tab", (0.020, 0.014, 0.005), (-0.100, 0.050, 0.047), "metal_steel", collision=False),
        box("pcie_finger", (0.085, 0.004, 0.018), (-0.040, 0.004, 0.008), "port_gold", collision=False),
        box("pcie_key", (0.004, 0.0042, 0.0182), (-0.020, 0.004, 0.008), "port_dark", collision=False),
        box("heatsink_base", (0.048, 0.048, 0.008), (0.020, 0, 0.025), "metal_aluminium", collision=False),
        box("bracket_screw", (0.004, 0.012, 0.012), (-0.095, 0.060, 0.030), "metal_steel", collision=False),
        box("nic_label", (0.044, 0.024, 0.001), (0.020, 0, 0.030), "label_white", collision=False),
    ]
    for i in range(6):
        nic_prims.append(
            box(
                f"heatsink_fin_{i}",
                (0.004, 0.044, 0.010),
                (0.001 + i * 0.0075, 0, 0.032),
                "metal_aluminium",
                collision=False,
            )
        )
    for pi in range(2):
        py = 0.018 if pi == 0 else -0.018
        # two RJ45 ports mounted through the bracket (opening toward -X)
        nic_prims.extend(
            [
                box(f"port_bezel_{pi}", (0.006, 0.016, 0.014), (-0.096, py, 0.030), "metal_steel", collision=False),
                box(f"port_cavity_{pi}", (0.003, 0.012, 0.010), (-0.100, py, 0.030), "port_dark", collision=False),
            ]
        )
        for ci in range(8):
            nic_prims.append(
                box(
                    f"port_pin_{pi}_{ci}",
                    (0.002, 0.0010, 0.0012),
                    (-0.102, py - 0.0042 + ci * 0.0012, 0.027),
                    "port_gold",
                    collision=False,
                )
            )
        nic_prims.append(
            box(f"port_led_{pi}", (0.003, 0.003, 0.002), (-0.098, py + 0.007, 0.038), "emissive_green", collision=False)
        )
    for i in range(4):
        nic_prims.append(
            cyl(f"cap_{i}", 0.004, 0.007, (0.066 + i * 0.010, 0.020, 0.024), "metal_aluminium", collision=False)
        )
    for i in range(14):
        nic_prims.append(
            box(
                f"gold_finger_{i}",
                (0.004, 0.0012, 0.002),
                (-0.0005 + i * 0.006, -0.0058 if False else 0.001, 0.008),
                "port_gold",
                collision=False,
            )
        )
    specs.append(
        _spec(
            "pcie_nic_card",
            "PCIe network interface card",
            "Single-slot PCIe NIC with bracket, finned heatsink, capacitors and two detailed RJ45 ports.",
            "computer_hardware",
            ["nic", "pcie", "networking", "electronics"],
            nic_prims,
            mass_kg=0.16,
            category="computer_hardware",
            material="circuit_green",
        )
    )

    gen_prims = [
        box("pcb", (0.160, 0.070, 0.004), (0, 0, 0.018), "circuit_green"),
        box("bracket", (0.006, 0.085, 0.040), (-0.083, 0, 0.030), "metal_steel"),
        box("bracket_tab", (0.020, 0.014, 0.005), (-0.090, 0.050, 0.047), "metal_steel", collision=False),
        box("pcie_finger", (0.080, 0.004, 0.018), (-0.035, 0.004, 0.008), "port_gold", collision=False),
        box("pcie_key", (0.004, 0.0042, 0.0182), (-0.016, 0.004, 0.008), "port_dark", collision=False),
        box("heatsink_base", (0.052, 0.052, 0.010), (0.020, 0, 0.026), "metal_aluminium", collision=False),
        box("heatsink_core", (0.040, 0.040, 0.008), (0.020, 0, 0.034), "metal_steel", collision=False),
        box("label", (0.038, 0.020, 0.001), (0.020, 0, 0.039), "label_white", collision=False),
        box("power_connector", (0.012, 0.008, 0.012), (0.064, 0.010, 0.026), "plastic_black", collision=False),
        box("bracket_screw", (0.004, 0.012, 0.012), (-0.086, 0.060, 0.030), "metal_steel", collision=False),
        box("audio_jack", (0.008, 0.010, 0.008), (-0.087, -0.026, 0.022), "plastic_green", collision=False),
    ]
    for i in range(7):
        gen_prims.append(
            box(
                f"heatsink_fin_{i}",
                (0.004, 0.046, 0.010),
                (-0.004 + i * 0.008, 0, 0.038),
                "metal_aluminium",
                collision=False,
            )
        )
    for i in range(12):
        gen_prims.append(
            box(
                f"gold_finger_{i}",
                (0.004, 0.0012, 0.002),
                (0.001 + i * 0.006, 0.002, 0.008),
                "port_gold",
                collision=False,
            )
        )
    for i in range(3):
        gen_prims.append(
            cyl(f"cap_{i}", 0.004, 0.008, (0.054 + i * 0.010, -0.022, 0.025), "metal_aluminium", collision=False)
        )
    specs.append(
        _spec(
            "pcie_card_generic",
            "Generic PCIe expansion card",
            "Expansion card with bracket, finned heatsink, audio/power headers and gold PCIe edge connector.",
            "computer_hardware",
            ["pcie", "card", "electronics"],
            gen_prims,
            mass_kg=0.14,
            category="computer_hardware",
            material="circuit_green",
        )
    )

    # ---- Fasteners with slotted/hex heads and thread rings
    def _screw(
        aid: str,
        label: str,
        desc: str,
        head_r: float,
        head_h: float,
        shaft_r: float,
        shaft_len: float,
        head_type: str,
        mass: float,
        category: str = "computer_hardware",
    ) -> dict[str, Any]:
        z0 = head_h
        prims: list[dict[str, Any]] = [
            cyl("head", head_r, head_h, (0, 0, head_h / 2), "metal_steel"),
            cyl("shaft", shaft_r, shaft_len, (0, 0, z0 + shaft_len / 2), "metal_steel"),
            cyl("tip_chamfer", shaft_r * 0.65, shaft_len * 0.08, (0, 0, z0 + shaft_len), "metal_dark", collision=False),
        ]
        if head_type == "pan":
            prims.append(
                cyl(
                    "head_dome",
                    head_r * 0.90,
                    head_h * 0.35,
                    (0, 0, head_h + head_h * 0.10),
                    "metal_steel",
                    collision=False,
                )
            )
            prims.append(
                box(
                    "driver_slot",
                    (head_r * 1.25, 0.0012, 0.0012),
                    (0, 0, head_h + head_h * 0.30),
                    "port_dark",
                    collision=False,
                )
            )
            prims.append(
                box(
                    "driver_slot_cross",
                    (0.0012, head_r * 1.25, 0.0012),
                    (0, 0, head_h + head_h * 0.30),
                    "port_dark",
                    collision=False,
                )
            )
        elif head_type == "hex":
            for k in range(6):
                ang = math.radians(k * 60)
                prims.append(
                    box(
                        f"hex_flat_{k}",
                        (head_r * 0.92, 0.0015, head_h * 1.01),
                        (head_r * 0.52 * math.cos(ang), head_r * 0.52 * math.sin(ang), head_h / 2),
                        "metal_steel",
                        collision=False,
                        yaw_deg=k * 60,
                    )
                )
            prims.append(
                cyl("hex_socket", head_r * 0.48, 0.0015, (0, 0, head_h + 0.0005), "port_dark", collision=False)
            )
        else:  # cap / slot
            prims.append(
                box(
                    "driver_slot", (head_r * 1.4, 0.0015, 0.0015), (0, 0, head_h + 0.0004), "port_dark", collision=False
                )
            )
        nr = 4
        for i in range(nr):
            tz = z0 + shaft_len * (0.15 + 0.72 * i / max(1, nr - 1))
            prims.append(
                cyl(f"thread_{i}", shaft_r * 1.16, shaft_len * 0.035, (0, 0, tz), "metal_grey", collision=False)
            )
        return _spec(
            aid,
            label,
            desc,
            category,
            ["screw", "fastener", "small", "precision"],
            prims,
            mass_kg=mass,
            category=category,
            material="metal_steel",
        )

    specs.append(
        _screw(
            "m2_standoff_screw",
            "M.2 standoff screw",
            "Tiny M.2 mounting screw with pan head, cross slot and thread rings.",
            0.004,
            0.0025,
            0.0015,
            0.005,
            "pan",
            0.001,
        )
    )
    specs.append(
        _screw(
            "screw_m3",
            "M3 machine screw",
            "M3 pan-head machine screw with cross drive and thread rings.",
            0.0055,
            0.0030,
            0.0025,
            0.012,
            "pan",
            0.004,
        )
    )
    specs.append(
        _screw(
            "screw_m4",
            "M4 machine screw",
            "M4 pan-head screw for case/bracket assembly with cross drive.",
            0.0072,
            0.0035,
            0.0035,
            0.016,
            "pan",
            0.006,
        )
    )
    specs.append(
        _screw(
            "screw_m6_hex",
            "M6 hex bolt",
            "M6 hex-head bolt with hex socket and thread rings.",
            0.0095,
            0.0060,
            0.0050,
            0.022,
            "hex",
            0.012,
            category="mechanical",
        )
    )
    specs.append(
        _spec(
            "standoff_hex",
            "Hex standoff",
            "Motherboard brass hex standoff with threaded stud and hex body detail.",
            "computer_hardware",
            ["standoff", "small", "fastener"],
            [
                cyl("thread_top", 0.0022, 0.006, (0, 0, 0.011), "metal_steel", collision=False),
                cyl("body", 0.006, 0.012, (0, 0, 0.008), "metal_brass"),
                cyl("body_flat", 0.0058, 0.004, (0, 0, 0.008), "metal_brass", collision=False),
                cyl("thread_bottom", 0.0022, 0.004, (0, 0, 0.002), "metal_steel", collision=False),
            ],
            mass_kg=0.004,
            category="computer_hardware",
            material="metal_brass",
        )
    )

    # ---- SATA / power / USB cables with more convincing connectors
    specs.append(
        _spec(
            "sata_cable_data",
            "SATA data cable",
            "Flat red SATA data cable with shielded connector heads, keyed tongues and gold pins.",
            "computer_hardware",
            ["sata", "cable", "connector", "computer"],
            [
                box("run_a", (0.095, 0.010, 0.0025), (-0.085, 0, 0.003), "plastic_red"),
                box("run_b", (0.095, 0.010, 0.0025), (0.010, 0.004, 0.003), "plastic_red", yaw_deg=3),
                box("run_c", (0.095, 0.010, 0.0025), (0.105, 0.008, 0.003), "plastic_red", yaw_deg=3),
                box("conn_a_body", (0.026, 0.016, 0.010), (-0.140, 0, 0.006), "plastic_black"),
                box("conn_a_shield", (0.022, 0.012, 0.008), (-0.140, 0, 0.006), "metal_steel", collision=False),
                box("conn_a_tongue", (0.020, 0.008, 0.003), (-0.155, 0, 0.006), "plastic_black", collision=False),
                box("conn_a_pins", (0.016, 0.007, 0.0015), (-0.156, 0, 0.0085), "port_gold", collision=False),
                box("conn_b_body", (0.026, 0.016, 0.010), (0.140, 0.010, 0.006), "plastic_black"),
                box("conn_b_tongue", (0.020, 0.008, 0.003), (0.155, 0.010, 0.006), "plastic_black", collision=False),
                box("conn_b_pins", (0.016, 0.007, 0.0015), (0.156, 0.010, 0.0085), "port_gold", collision=False),
                box("conn_b_latch", (0.006, 0.010, 0.003), (0.140, 0.010, 0.0125), "metal_steel", collision=False),
            ],
            mass_kg=0.035,
            category="cables",
            material="plastic_red",
        )
    )
    specs.append(
        _spec(
            "sata_power_cable",
            "SATA power cable",
            "SATA power cable with multiple 15-pin connectors, keying ridges and gold contacts.",
            "computer_hardware",
            ["sata", "power", "cable", "connector"],
            [
                box("run_main", (0.200, 0.010, 0.004), (0, 0, 0.004), "rubber_black"),
                box("run_branch", (0.010, 0.060, 0.004), (0.020, 0.060, 0.004), "rubber_black", yaw_deg=0),
                box("run_branch2", (0.080, 0.010, 0.004), (0.060, 0.090, 0.004), "rubber_black"),
                box("conn_a", (0.030, 0.018, 0.010), (-0.122, 0, 0.006), "plastic_black"),
                box("conn_a_slot", (0.022, 0.006, 0.004), (-0.139, 0, 0.006), "port_dark", collision=False),
                box("conn_a_pins", (0.003, 0.014, 0.008), (-0.140, 0, 0.006), "port_gold", collision=False),
                box("conn_b", (0.030, 0.018, 0.010), (0.015, 0.090, 0.006), "plastic_black"),
                box("conn_b_slot", (0.006, 0.014, 0.006), (-0.001, 0.090, 0.006), "port_dark", collision=False),
                box("conn_c", (0.030, 0.018, 0.010), (0.070, 0.090, 0.006), "plastic_black"),
                box("conn_c_slot", (0.006, 0.014, 0.006), (0.054, 0.090, 0.006), "port_dark", collision=False),
                box("conn_c_latch", (0.020, 0.004, 0.003), (0.070, 0.100, 0.010), "plastic_black", collision=False),
            ],
            mass_kg=0.055,
            category="cables",
            material="rubber_black",
        )
    )
    specs.append(
        _spec(
            "pcie_power_cable",
            "PCIe 8-pin power cable",
            "PCIe auxiliary power cable with 8-pin connector housings, gold pins and latch clips.",
            "computer_hardware",
            ["pcie", "power", "cable", "connector"],
            [
                box("run_a", (0.100, 0.010, 0.005), (-0.075, 0, 0.005), "rubber_black"),
                box("run_b", (0.100, 0.010, 0.005), (0.020, 0.002, 0.005), "rubber_black", yaw_deg=2),
                box("conn_a", (0.032, 0.022, 0.012), (-0.130, 0, 0.007), "plastic_black"),
                box("conn_a_cav", (0.006, 0.018, 0.008), (-0.149, 0, 0.007), "port_dark", collision=False),
                box("conn_a_key", (0.006, 0.006, 0.004), (-0.148, 0.006, 0.010), "plastic_black", collision=False),
                box("conn_a_latch", (0.012, 0.004, 0.003), (-0.120, 0, 0.0145), "plastic_black", collision=False),
                box("conn_b", (0.036, 0.024, 0.012), (0.130, 0.004, 0.007), "plastic_black"),
                box("conn_b_cav", (0.006, 0.020, 0.008), (0.151, 0.004, 0.007), "port_dark", collision=False),
                box("conn_b_latch", (0.014, 0.004, 0.003), (0.120, 0.004, 0.0145), "plastic_black", collision=False),
            ]
            + [
                box(
                    f"conn_a_pin_{i}",
                    (0.002, 0.0015, 0.002),
                    (-0.146, -0.0075 + i * 0.0021, 0.007),
                    "port_gold",
                    collision=False,
                )
                for i in range(8)
            ],
            mass_kg=0.065,
            category="cables",
            material="rubber_black",
        )
    )

    specs.append(
        _spec(
            "usb_cable_ab",
            "USB-A to USB-B cable",
            "USB printer/device cable with metal-shell USB-A/B plugs, contact holes and strain relief.",
            "electronics",
            ["usb", "cable", "connector"],
            [
                box("run_a", (0.100, 0.008, 0.004), (-0.090, 0, 0.004), "rubber_black"),
                box("run_b", (0.100, 0.008, 0.004), (0.012, 0.003, 0.004), "rubber_black", yaw_deg=3),
                box("run_c", (0.100, 0.008, 0.004), (0.112, 0.005, 0.004), "rubber_black", yaw_deg=3),
                box("usb_a_shell", (0.026, 0.014, 0.009), (-0.146, 0, 0.006), "metal_steel"),
                box("usb_a_cavity", (0.004, 0.010, 0.005), (-0.160, 0, 0.006), "port_dark", collision=False),
                box("usb_a_insert", (0.012, 0.010, 0.003), (-0.152, 0, 0.006), "plastic_white", collision=False),
                box("usb_b_shell", (0.024, 0.018, 0.012), (0.146, 0.006, 0.007), "metal_steel"),
                box("usb_b_top_bevel_l", (0.006, 0.006, 0.012), (0.136, 0.002, 0.013), "metal_steel", collision=False),
                box("usb_b_top_bevel_r", (0.006, 0.006, 0.012), (0.136, 0.010, 0.013), "metal_steel", collision=False),
                box("usb_b_cavity", (0.004, 0.012, 0.007), (0.161, 0.006, 0.007), "port_dark", collision=False),
                box("usb_a_boot", (0.014, 0.012, 0.012), (-0.132, 0, 0.006), "plastic_black", collision=False),
                box("usb_b_boot", (0.014, 0.014, 0.014), (0.132, 0.006, 0.007), "plastic_black", collision=False),
            ],
            mass_kg=0.045,
            category="cables",
            material="rubber_black",
        )
    )
    specs.append(
        _spec(
            "usb_cable_usbc",
            "USB-C cable",
            "USB-C to USB-A cable with reversible USB-C metal shell, inner tongue and contacts.",
            "electronics",
            ["usb", "usb-c", "cable", "connector"],
            [
                box("run_a", (0.100, 0.008, 0.004), (-0.085, 0, 0.004), "rubber_black"),
                box("run_b", (0.100, 0.008, 0.004), (0.015, 0.002, 0.004), "rubber_black", yaw_deg=2),
                box("usb_c_shell", (0.022, 0.010, 0.008), (-0.135, 0, 0.005), "metal_aluminium"),
                box("usb_c_cavity", (0.003, 0.007, 0.0045), (-0.148, 0, 0.005), "port_dark", collision=False),
                box("usb_c_tongue", (0.010, 0.005, 0.002), (-0.142, 0, 0.005), "plastic_white", collision=False),
                box("usb_c_contacts", (0.008, 0.004, 0.001), (-0.142, 0, 0.0068), "port_gold", collision=False),
                box("usb_c_boot", (0.012, 0.010, 0.010), (-0.122, 0, 0.005), "plastic_black", collision=False),
                box("usb_a_shell", (0.028, 0.016, 0.010), (0.135, 0, 0.006), "metal_steel"),
                box("usb_a_cavity", (0.004, 0.011, 0.005), (0.150, 0, 0.006), "port_dark", collision=False),
                box("usb_a_insert", (0.013, 0.011, 0.003), (0.142, 0, 0.006), "plastic_white", collision=False),
                box("usb_a_boot", (0.014, 0.014, 0.012), (0.120, 0, 0.006), "plastic_black", collision=False),
            ],
            mass_kg=0.035,
            category="cables",
            material="cables_black" if "cables_black" in PALETTE else "rubber_black",
        )
    )

    specs.append(
        _spec(
            "usb_flash_drive",
            "USB flash drive",
            "Small USB-A flash drive with plastic body, lanyard loop, metal USB shell and contact cavities.",
            "electronics",
            ["usb", "storage", "small", "thin"],
            [
                box("body", (0.048, 0.016, 0.010), (0.006, 0, 0.005), "plastic_blue"),
                box("body_accent", (0.020, 0.0165, 0.0105), (0.006, 0, 0.005), "plastic_light_blue", collision=False),
                box("label", (0.022, 0.010, 0.001), (0.008, 0, 0.0105), "label_white", collision=False),
                cyl("lanyard_loop", 0.0045, 0.004, (0.035, 0, 0.005), "plastic_blue", collision=False),
                cyl("lanyard_hole", 0.0025, 0.0045, (0.035, 0, 0.005), "port_dark", collision=False),
                box("usb_shell", (0.018, 0.013, 0.0075), (-0.028, 0, 0.005), "metal_steel"),
                box(
                    "usb_shell_window_l", (0.006, 0.004, 0.005), (-0.028, -0.0052, 0.005), "port_dark", collision=False
                ),
                box("usb_shell_window_r", (0.006, 0.004, 0.005), (-0.028, 0.0052, 0.005), "port_dark", collision=False),
                box("usb_insert", (0.014, 0.010, 0.002), (-0.028, 0, 0.005), "plastic_white", collision=False),
            ],
            mass_kg=0.010,
            category="electronics",
            material="plastic_blue",
        )
    )
    specs.append(
        _spec(
            "sd_card",
            "SD memory card",
            "Small flat SD card with bevel corner, write-protect tab and gold contact pads.",
            "electronics",
            ["sd", "card", "tiny", "flat"],
            [
                box("body", (0.032, 0.024, 0.0025), (0, 0, 0.00125), "plastic_blue"),
                box("label", (0.020, 0.012, 0.0008), (0.003, 0.004, 0.0028), "label_white", collision=False),
                box("bevel_corner", (0.004, 0.004, 0.0025), (-0.014, -0.010, 0.00125), "plastic_blue", collision=False),
                box("write_tab", (0.006, 0.003, 0.001), (0.010, -0.0115, 0.002), "plastic_white", collision=False),
            ]
            + [
                box(
                    f"contact_{i}",
                    (0.0022, 0.010, 0.001),
                    (-0.010 + i * 0.0027, 0, 0.0028),
                    "port_gold",
                    collision=False,
                )
                for i in range(6)
            ],
            mass_kg=0.003,
            category="electronics",
            material="plastic_blue",
        )
    )

    # ---- Open PC case fixture
    case_prims: list[dict[str, Any]] = [
        box("base", (0.44, 0.30, 0.020), (0, 0, 0.010), "metal_grey"),
        box("floor_panel", (0.415, 0.275, 0.010), (0, 0, 0.026), "metal_grey"),
        box("back_panel", (0.012, 0.28, 0.42), (-0.214, 0, 0.23), "metal_grey"),
        box("front_panel", (0.012, 0.28, 0.42), (0.214, -0.015, 0.23), "plastic_dark_grey"),
        box("front_bezel", (0.020, 0.035, 0.42), (0.218, -0.155, 0.23), "plastic_grey"),
        box("top_rail_l", (0.42, 0.022, 0.030), (0, 0.13, 0.435), "metal_aluminium", collision=False),
        box("top_rail_r", (0.42, 0.022, 0.030), (0, -0.13, 0.435), "metal_aluminium", collision=False),
        box("top_panel", (0.42, 0.26, 0.010), (0, 0, 0.452), "metal_grey", collision=False),
        box("board_tray", (0.180, 0.008, 0.300), (-0.155, 0.095, 0.215), "metal_grey"),
        box("motherboard_stand_in", (0.155, 0.004, 0.230), (-0.155, 0.088, 0.220), "circuit_green", collision=False),
        box("cpu_socket_stand_in", (0.045, 0.003, 0.045), (-0.170, 0.084, 0.260), "metal_steel", collision=False),
        box("ram_slots_stand_in", (0.075, 0.003, 0.012), (-0.130, 0.084, 0.235), "plastic_black", collision=False),
        box("gpu_slot_stand_in", (0.080, 0.003, 0.010), (-0.145, 0.084, 0.185), "plastic_black", collision=False),
        box("drive_cage", (0.150, 0.130, 0.100), (-0.060, 0.075, 0.105), "metal_grey"),
        box("drive_cage_front", (0.140, 0.010, 0.090), (-0.060, 0.008, 0.105), "metal_steel", collision=False),
        box("drive_bay_floor", (0.135, 0.100, 0.005), (-0.060, 0.070, 0.055), "metal_grey", collision=False),
        box("psu_shroud", (0.185, 0.230, 0.090), (-0.060, 0.0, 0.075), "metal_grey", collision=False),
        box("psu_shroud_vent", (0.140, 0.080, 0.004), (-0.060, 0.0, 0.121), "plastic_dark_grey", collision=False),
        box("psu_cutout", (0.080, 0.004, 0.055), (-0.105, 0.136, 0.075), "port_dark", collision=False),
        box("front_io_panel", (0.004, 0.150, 0.028), (0.220, -0.045, 0.405), "plastic_dark_grey", collision=False),
        box("power_button", (0.005, 0.018, 0.018), (0.222, -0.100, 0.405), "metal_steel", collision=False),
        box("front_usb_a", (0.004, 0.014, 0.008), (0.222, -0.070, 0.405), "port_dark", collision=False),
        box("front_usb_c", (0.004, 0.010, 0.006), (0.222, -0.045, 0.405), "port_dark", collision=False),
        box("front_audio", (0.004, 0.006, 0.006), (0.222, -0.020, 0.405), "plastic_green", collision=False),
        box("case_badge", (0.002, 0.030, 0.008), (0.225, -0.045, 0.300), "label_white", collision=False),
    ]
    # drive cage bay rails & 2.5" mounts
    for i in range(3):
        bz = 0.070 + i * 0.030
        case_prims.append(
            box(f"drive_rail_{i}", (0.145, 0.012, 0.010), (-0.060, 0.006, bz), "metal_aluminium", collision=False)
        )
        case_prims.append(
            box(f"drive_rail_l_{i}", (0.012, 0.115, 0.010), (-0.130, 0.070, bz), "metal_dark", collision=False)
        )
        case_prims.append(
            box(f"drive_rail_r_{i}", (0.012, 0.115, 0.010), (0.010, 0.070, bz), "metal_dark", collision=False)
        )
    # shroud vent slots and case feet
    for i in range(8):
        case_prims.append(
            box(
                f"shroud_vent_{i}",
                (0.004, 0.060, 0.003),
                (-0.120 + i * 0.017, 0.0, 0.124),
                "port_dark",
                collision=False,
            )
        )
    for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1))):
        case_prims.append(
            cyl(f"case_foot_{i}", 0.020, 0.016, (sx * 0.19, sy * 0.12, 0.008), "rubber_black", collision=False)
        )
    specs.append(
        _spec(
            "computer_case_open",
            "Open PC case fixture",
            "Detailed open mid-tower chassis with painted steel frame, motherboard tray/stand-ins, drive cage bays, PSU shroud vents, front I/O and feet.",
            "computer_hardware",
            ["case", "chassis", "fixture", "computer"],
            case_prims,
            mass_kg=4.5,
            category="fixture",
            material="metal_dark",
            manipulative=False,
        )
    )

    specs.append(
        _spec(
            "electronics_bench_mat",
            "Anti-static bench mat",
            "Static ESD mat with stitched border, grounding stud/snap, parts tray and printed workspace grid.",
            "computer_hardware",
            ["mat", "bench", "fixture", "esd"],
            [
                box("mat", (0.55, 0.38, 0.005), (0, 0, 0.0025), "esd_mat_blue"),
                box("mat_border_a", (0.55, 0.012, 0.0055), (0, -0.184, 0.0025), "esd_mat_dark", collision=False),
                box("mat_border_b", (0.55, 0.012, 0.0055), (0, 0.184, 0.0025), "esd_mat_dark", collision=False),
                box("mat_border_c", (0.012, 0.38, 0.0055), (-0.269, 0, 0.0025), "esd_mat_dark", collision=False),
                box("mat_border_d", (0.012, 0.38, 0.0055), (0.269, 0, 0.0025), "esd_mat_dark", collision=False),
                cyl("ground_stud", 0.010, 0.006, (-0.24, -0.16, 0.008), "metal_steel", collision=False),
                cyl("ground_snap", 0.006, 0.002, (-0.24, -0.16, 0.011), "metal_brass", collision=False),
                box("tray_outline", (0.16, 0.11, 0.002), (0.15, 0.10, 0.006), "esd_mat_dark", collision=False),
                box(
                    "tray_outline_inner", (0.145, 0.095, 0.0022), (0.15, 0.10, 0.0062), "esd_mat_blue", collision=False
                ),
                box("tray_divider", (0.003, 0.090, 0.0025), (0.150, 0.10, 0.0064), "esd_mat_dark", collision=False),
                box("printed_scale", (0.20, 0.003, 0.001), (-0.04, 0.14, 0.0055), "label_white", collision=False),
            ]
            + [
                box(
                    f"scale_tick_{i}",
                    (0.003, 0.008, 0.001),
                    (-0.135 + i * 0.020, 0.14, 0.0056),
                    "label_white",
                    collision=False,
                )
                for i in range(11)
            ],
            mass_kg=1.1,
            category="fixture",
            material="esd_mat_blue",
            manipulative=False,
        )
    )

    # ---------------- Mechanical assembly ----------------
    specs.append(
        _spec(
            "flange_plate",
            "Steel flange plate",
            "Square flange with four bolt holes and central bore.",
            "mechanical",
            ["flange", "plate", "mechanical", "heavy"],
            [
                box("plate", (0.10, 0.10, 0.012), (0, 0, 0.006), "metal_steel"),
                cyl("boss", 0.028, 0.014, (0, 0, 0.018), "metal_aluminium"),
            ],
            mass_kg=0.35,
            category="mechanical",
            material="metal_steel",
        )
    )
    specs.append(
        _spec(
            "pipe_segment",
            "Pipe segment",
            "Short metal pipe segment with flared ends.",
            "mechanical",
            ["pipe", "cylinder", "mechanical"],
            [
                cyl("pipe", 0.016, 0.16, (0, 0, 0.016), "metal_aluminium", axis="x"),
                cyl("flare_a", 0.022, 0.012, (-0.082, 0, 0.016), "metal_steel", axis="x"),
                cyl("flare_b", 0.022, 0.012, (0.082, 0, 0.016), "metal_steel", axis="x"),
            ],
            mass_kg=0.28,
            category="mechanical",
            material="metal_aluminium",
        )
    )
    specs.append(
        _spec(
            "pipe_elbow",
            "90-degree pipe elbow",
            "Pipe elbow fitting for assembly tasks.",
            "mechanical",
            ["pipe", "elbow", "fitting", "mechanical"],
            [
                cyl("vertical", 0.016, 0.06, (0, 0, 0.030), "metal_aluminium"),
                cyl("horizontal", 0.016, 0.06, (0.030, 0, 0.060), "metal_aluminium", axis="x"),
                sphere("corner", 0.020, (0, 0, 0.060), "metal_steel"),
            ],
            mass_kg=0.16,
            category="mechanical",
            material="metal_aluminium",
        )
    )
    specs.append(
        _spec(
            "pipe_tee",
            "Pipe tee fitting",
            "T-shaped pipe fitting.",
            "mechanical",
            ["pipe", "tee", "fitting", "mechanical"],
            [
                cyl("run", 0.016, 0.14, (0, 0, 0.016), "metal_aluminium", axis="x"),
                cyl("branch", 0.016, 0.055, (0, 0, 0.043), "metal_aluminium"),
            ],
            mass_kg=0.18,
            category="mechanical",
            material="metal_aluminium",
        )
    )
    specs.append(
        _spec(
            "pipe_flange_pair",
            "Pipe flange pair",
            "Two mating flanges with gasket.",
            "mechanical",
            ["flange", "pipe", "pair"],
            [
                cyl("flange_a", 0.040, 0.012, (-0.015, 0, 0.040), "metal_steel", axis="x"),
                cyl("flange_b", 0.040, 0.012, (0.015, 0, 0.040), "metal_steel", axis="x"),
                cyl("gasket", 0.034, 0.003, (0, 0, 0.040), "rubber_black", axis="x", collision=False),
                box("foot", (0.08, 0.06, 0.018), (0, 0, 0.009), "metal_dark"),
            ],
            mass_kg=0.42,
            category="mechanical",
            material="metal_steel",
        )
    )
    specs.append(
        _spec(
            "valve_ball_handle",
            "Ball valve with lever handle",
            "Small ball valve with yellow lever handle.",
            "mechanical",
            ["valve", "handle", "mechanical"],
            [
                cyl("body", 0.026, 0.070, (0, 0, 0.026), "metal_brass", axis="x"),
                cyl("stem", 0.008, 0.030, (0, 0, 0.050), "metal_steel"),
                box("handle", (0.090, 0.014, 0.008), (0.035, 0, 0.066), "plastic_yellow"),
            ],
            mass_kg=0.32,
            category="mechanical",
            material="metal_brass",
        )
    )
    specs.append(
        _spec(
            "gear_spur",
            "Spur gear",
            "Steel spur gear with hub for meshing tasks.",
            "mechanical",
            ["gear", "mechanical", "round"],
            [
                cyl("gear", 0.045, 0.014, (0, 0, 0.007), "metal_steel"),
                cyl("hub", 0.018, 0.022, (0, 0, 0.011), "metal_dark"),
                cyl("bore", 0.008, 0.024, (0, 0, 0.012), "port_dark", collision=False),
            ],
            mass_kg=0.18,
            category="mechanical",
            material="metal_steel",
        )
    )
    specs.append(
        _spec(
            "bearing_unit",
            "Bearing unit",
            "Sealed ball bearing with outer race.",
            "mechanical",
            ["bearing", "round", "mechanical"],
            [
                cyl("outer", 0.030, 0.018, (0, 0, 0.009), "metal_steel"),
                cyl("inner", 0.014, 0.020, (0, 0, 0.010), "metal_dark", collision=False),
                cyl("seal", 0.024, 0.004, (0, 0, 0.019), "rubber_black", collision=False),
            ],
            mass_kg=0.09,
            category="mechanical",
            material="metal_steel",
        )
    )
    specs.append(
        _spec(
            "shaft_keyed",
            "Keyed drive shaft",
            "Stepped steel shaft for assembly/insertion.",
            "mechanical",
            ["shaft", "cylinder", "mechanical"],
            [
                cyl("shaft", 0.012, 0.16, (0, 0, 0.012), "metal_steel", axis="x"),
                box("key", (0.030, 0.006, 0.005), (0, 0, 0.027), "metal_dark", collision=False),
                cyl("collar", 0.020, 0.016, (-0.060, 0, 0.020), "metal_aluminium", axis="x"),
            ],
            mass_kg=0.22,
            category="mechanical",
            material="metal_steel",
        )
    )
    specs.append(
        _spec(
            "pulley_grooved",
            "Grooved pulley",
            "Aluminium pulley with belt groove.",
            "mechanical",
            ["pulley", "round", "mechanical"],
            [
                cyl("pulley", 0.045, 0.024, (0, 0, 0.012), "metal_aluminium"),
                cyl("groove", 0.036, 0.008, (0, 0, 0.012), "port_dark", collision=False),
                cyl("hub", 0.016, 0.030, (0, 0, 0.015), "metal_steel"),
            ],
            mass_kg=0.14,
            category="mechanical",
            material="metal_aluminium",
        )
    )
    specs.append(
        _spec(
            "bracket_l_steel",
            "L-shaped steel bracket",
            "Heavy L bracket for assembly tasks.",
            "mechanical",
            ["bracket", "mechanical", "steel"],
            [
                box("upright", (0.060, 0.008, 0.070), (0, 0, 0.035), "metal_steel"),
                box("foot", (0.060, 0.070, 0.008), (0, 0.035, 0.004), "metal_steel"),
                box("gusset", (0.050, 0.030, 0.004), (0, 0.020, 0.018), "metal_dark", collision=False),
            ],
            mass_kg=0.22,
            category="mechanical",
            material="metal_steel",
        )
    )
    specs.append(
        _spec(
            "mounting_plate_parts",
            "Mounting plate with hole pattern",
            "Machined mounting plate with bolt pattern.",
            "mechanical",
            ["plate", "mechanical"],
            [
                box("plate", (0.12, 0.08, 0.010), (0, 0, 0.005), "metal_aluminium"),
                cyl("lip", 0.018, 0.014, (-0.03, 0, 0.012), "metal_steel"),
                cyl("lip2", 0.018, 0.014, (0.03, 0, 0.012), "metal_steel"),
            ],
            mass_kg=0.30,
            category="mechanical",
            material="metal_aluminium",
        )
    )
    specs.append(
        _spec(
            "hinge_butt",
            "Butt hinge",
            "Two-leaf metal butt hinge with knuckle.",
            "mechanical",
            ["hinge", "hardware", "small"],
            [
                box("leaf_a", (0.050, 0.024, 0.004), (-0.028, 0, 0.002), "metal_steel"),
                box("leaf_b", (0.050, 0.024, 0.004), (0.028, 0, 0.002), "metal_steel"),
                cyl("knuckle", 0.007, 0.052, (0, 0, 0.007), "metal_brass", axis="x"),
            ],
            mass_kg=0.06,
            category="mechanical",
            material="metal_steel",
        )
    )
    specs.append(
        _spec(
            "spring_compression",
            "Compression spring",
            "Metal coil spring.",
            "mechanical",
            ["spring", "mechanical", "small"],
            [
                cyl("core", 0.014, 0.060, (0, 0, 0.014), "metal_steel", axis="x"),
                cyl("coil", 0.019, 0.052, (0, 0, 0.019), "metal_aluminium", axis="x", collision=False),
            ],
            mass_kg=0.035,
            category="mechanical",
            material="metal_steel",
        )
    )
    specs.append(
        _spec(
            "clamp_c",
            "C-clamp",
            "Workshop C-clamp.",
            "tools",
            ["clamp", "tool", "workshop"],
            [
                box("spine", (0.030, 0.180, 0.030), (0, 0, 0.015), "metal_dark"),
                box("jaw_fixed", (0.080, 0.030, 0.030), (0.025, -0.075, 0.015), "metal_dark"),
                cyl("screw", 0.008, 0.080, (0.025, 0.060, 0.015), "metal_steel", axis="y"),
                box("jaw_moving", (0.060, 0.018, 0.030), (0.025, 0.025, 0.015), "metal_steel"),
                box("handle", (0.010, 0.010, 0.090), (0.025, 0.104, 0.015), "plastic_red"),
            ],
            mass_kg=0.55,
            category="tools",
            material="metal_dark",
        )
    )
    specs.append(
        _spec(
            "mechanical_assembly_jig",
            "Assembly jig base",
            "Aluminium fixture plate with locating pins for mechanical assembly tasks.",
            "mechanical",
            ["jig", "fixture", "mechanical"],
            [
                box("base", (0.42, 0.28, 0.016), (0, 0, 0.008), "metal_aluminium"),
                cyl("pin_a", 0.010, 0.035, (-0.12, -0.06, 0.025), "metal_steel"),
                cyl("pin_b", 0.010, 0.035, (-0.12, 0.06, 0.025), "metal_steel"),
                box("stop_a", (0.02, 0.24, 0.030), (0.185, 0, 0.025), "metal_dark"),
            ],
            mass_kg=2.2,
            category="fixture",
            material="metal_aluminium",
            manipulative=False,
        )
    )

    # ---------------- Tools / workshop ----------------
    specs.append(
        _spec(
            "screwdriver_phillips",
            "Phillips screwdriver",
            "Screwdriver with yellow/black handle and steel shaft.",
            "tools",
            ["screwdriver", "tool", "thin", "workshop"],
            [
                cyl("handle", 0.014, 0.100, (0, 0, 0.014), "plastic_yellow", axis="x"),
                cyl("shaft", 0.0035, 0.115, (0.105, 0, 0.005), "metal_steel", axis="x"),
                box("tip", (0.018, 0.006, 0.004), (0.166, 0, 0.005), "metal_dark", collision=False),
            ],
            mass_kg=0.105,
            category="tools",
            material="plastic_yellow",
        )
    )
    specs.append(
        _spec(
            "screwdriver_slotted",
            "Slotted flathead screwdriver",
            "Flathead screwdriver with red handle.",
            "tools",
            ["screwdriver", "tool", "thin", "workshop"],
            [
                cyl("handle", 0.014, 0.095, (0, 0, 0.014), "plastic_red", axis="x"),
                cyl("shaft", 0.0035, 0.110, (0.100, 0, 0.005), "metal_steel", axis="x"),
                box("tip", (0.016, 0.010, 0.002), (0.158, 0, 0.005), "metal_dark", collision=False),
            ],
            mass_kg=0.100,
            category="tools",
            material="plastic_red",
        )
    )
    specs.append(
        _spec(
            "precision_screwdriver",
            "Precision electronics screwdriver",
            "Small precision screwdriver for M2/M3 screws.",
            "tools",
            ["screwdriver", "precision", "tool", "small"],
            [
                cyl("handle", 0.008, 0.075, (0, 0, 0.008), "plastic_blue", axis="x"),
                cyl("shaft", 0.002, 0.080, (0.072, 0, 0.003), "metal_steel", axis="x"),
                box("tip", (0.010, 0.004, 0.002), (0.114, 0, 0.003), "metal_dark", collision=False),
            ],
            mass_kg=0.035,
            category="tools",
            material="plastic_blue",
        )
    )
    specs.append(
        _spec(
            "pliers_combination",
            "Combination pliers",
            "Steel combination pliers with insulated handles.",
            "tools",
            ["pliers", "tool", "gripping", "workshop"],
            [
                box("jaw_a", (0.070, 0.016, 0.012), (0.065, -0.010, 0.006), "metal_steel"),
                box("jaw_b", (0.070, 0.016, 0.012), (0.065, 0.010, 0.006), "metal_steel"),
                cyl("pivot", 0.010, 0.016, (0.025, 0, 0.008), "metal_dark"),
                box("handle_a", (0.105, 0.018, 0.014), (-0.040, -0.022, 0.007), "plastic_red", yaw_deg=-8),
                box("handle_b", (0.105, 0.018, 0.014), (-0.040, 0.022, 0.007), "plastic_blue", yaw_deg=8),
            ],
            mass_kg=0.21,
            category="tools",
            material="metal_steel",
        )
    )
    specs.append(
        _spec(
            "wrench_adjustable",
            "Adjustable wrench",
            "Adjustable spanner for nut/bolt tasks.",
            "tools",
            ["wrench", "tool", "workshop"],
            [
                box("handle", (0.180, 0.022, 0.012), (0, 0, 0.006), "metal_steel"),
                box("jaw_fixed", (0.050, 0.046, 0.014), (0.105, 0.016, 0.007), "metal_steel"),
                box("jaw_moving", (0.040, 0.034, 0.014), (0.105, -0.018, 0.007), "metal_dark"),
                cyl("knurl", 0.008, 0.020, (0.080, 0, 0.008), "metal_brass", axis="y"),
            ],
            mass_kg=0.26,
            category="tools",
            material="metal_steel",
        )
    )
    specs.append(
        _spec(
            "hex_key_set",
            "Hex key set",
            "Folding hex/Allen key set.",
            "tools",
            ["hex", "tool", "small", "workshop"],
            [
                box("holder", (0.100, 0.035, 0.020), (0, 0, 0.010), "plastic_black"),
                box("key_a", (0.080, 0.005, 0.005), (0.055, -0.010, 0.005), "metal_steel", collision=False),
                box("key_b", (0.075, 0.005, 0.005), (0.055, 0.000, 0.005), "metal_steel", collision=False),
                box("key_c", (0.070, 0.005, 0.005), (0.055, 0.010, 0.005), "metal_steel", collision=False),
            ],
            mass_kg=0.09,
            category="tools",
            material="plastic_black",
        )
    )
    specs.append(
        _spec(
            "hammer_claw",
            "Claw hammer",
            "Steel claw hammer with wooden handle.",
            "tools",
            ["hammer", "tool", "workshop"],
            [
                cyl("handle", 0.014, 0.260, (0, 0, 0.014), "wood_light", axis="x"),
                box("head", (0.040, 0.110, 0.036), (0.135, 0, 0.026), "metal_dark"),
                box("claw", (0.060, 0.022, 0.018), (0.170, 0.045, 0.018), "metal_dark", collision=False),
                box("face", (0.030, 0.032, 0.032), (0.120, -0.065, 0.026), "metal_steel", collision=False),
            ],
            mass_kg=0.48,
            category="tools",
            material="wood_light",
        )
    )
    specs.append(
        _spec(
            "tape_measure",
            "Tape measure",
            "Retractable tape measure with yellow case.",
            "tools",
            ["tape_measure", "tool", "small"],
            [
                box("case", (0.065, 0.065, 0.035), (0, 0, 0.0175), "plastic_yellow"),
                cyl("reel", 0.028, 0.030, (0, 0, 0.018), "plastic_black", collision=False),
                box("clip", (0.012, 0.020, 0.010), (0.035, 0, 0.008), "metal_steel", collision=False),
            ],
            mass_kg=0.16,
            category="tools",
            material="plastic_yellow",
        )
    )
    specs.append(
        _spec(
            "utility_knife",
            "Utility knife",
            "Retractable box cutter.",
            "tools",
            ["knife", "tool", "thin", "sharp"],
            [
                box("body", (0.150, 0.025, 0.014), (0, 0, 0.007), "plastic_yellow"),
                box("blade", (0.045, 0.014, 0.002), (0.080, 0, 0.004), "metal_steel", collision=False),
                box("slider", (0.020, 0.010, 0.006), (0.015, 0, 0.016), "plastic_black"),
            ],
            mass_kg=0.075,
            category="tools",
            material="plastic_yellow",
        )
    )
    specs.append(
        _spec(
            "tweezers_precision",
            "Precision tweezers",
            "Fine-tip tweezers for small parts.",
            "tools",
            ["tweezers", "tool", "tiny", "precision"],
            [
                box("arm_a", (0.120, 0.008, 0.003), (0, -0.006, 0.002), "metal_steel"),
                box("arm_b", (0.120, 0.008, 0.003), (0, 0.006, 0.002), "metal_steel"),
                box("join", (0.016, 0.020, 0.004), (-0.052, 0, 0.003), "metal_steel"),
            ],
            mass_kg=0.020,
            category="tools",
            material="metal_steel",
        )
    )
    specs.append(
        _spec(
            "soldering_iron",
            "Soldering iron",
            "Soldering iron in stand-ready shape with heat shield.",
            "tools",
            ["soldering", "tool", "electronics", "hot"],
            [
                cyl("handle", 0.014, 0.120, (-0.060, 0, 0.014), "plastic_black", axis="x"),
                cyl("grip", 0.011, 0.040, (0.015, 0, 0.012), "rubber_grey", axis="x"),
                cyl("barrel", 0.006, 0.060, (0.055, 0, 0.006), "metal_steel", axis="x"),
                box("tip", (0.030, 0.004, 0.004), (0.095, 0, 0.004), "metal_copper", collision=False),
            ],
            mass_kg=0.12,
            category="tools",
            material="plastic_black",
        )
    )
    specs.append(
        _spec(
            "solder_reel",
            "Solder reel",
            "Small reel of solder wire.",
            "tools",
            ["solder", "reel", "small", "electronics"],
            [
                cyl("spool", 0.032, 0.018, (0, 0, 0.009), "metal_steel"),
                cyl("wire", 0.026, 0.012, (0, 0, 0.010), "metal_aluminium", collision=False),
                cyl("hole", 0.010, 0.020, (0, 0, 0.010), "port_dark", collision=False),
            ],
            mass_kg=0.08,
            category="tools",
            material="metal_steel",
        )
    )
    specs.append(
        _spec(
            "vise_bench",
            "Bench vise",
            "Small bench vise fixture with jaws.",
            "tools",
            ["vise", "fixture", "tool", "workshop"],
            [
                box("base", (0.16, 0.14, 0.025), (0, 0, 0.0125), "metal_dark"),
                box("jaw_fixed", (0.14, 0.030, 0.070), (0, -0.045, 0.060), "metal_dark"),
                box("jaw_moving", (0.14, 0.028, 0.070), (0, 0.015, 0.060), "metal_steel"),
                cyl("screw", 0.012, 0.100, (0, 0.080, 0.040), "metal_steel", axis="y"),
                cyl("handle_bar", 0.006, 0.130, (0, 0.105, 0.040), "metal_steel", axis="x"),
            ],
            mass_kg=3.0,
            category="fixture",
            material="metal_dark",
            manipulative=False,
        )
    )
    specs.append(
        _spec(
            "pegboard_tools_panel",
            "Pegboard tool panel fixture",
            "Upright pegboard panel on feet for tool organisation scenes.",
            "tools",
            ["pegboard", "fixture", "workshop"],
            [
                box("board", (0.55, 0.018, 0.40), (0, 0, 0.24), "wood_light"),
                box("foot_a", (0.06, 0.18, 0.04), (-0.20, 0.02, 0.02), "wood_dark"),
                box("foot_b", (0.06, 0.18, 0.04), (0.20, 0.02, 0.02), "wood_dark"),
            ],
            mass_kg=2.5,
            category="fixture",
            material="wood_light",
            manipulative=False,
        )
    )

    # ---------------- Household / deformable / containers ----------------
    specs.append(
        _spec(
            "bowl_ceramic",
            "Ceramic bowl",
            "Round ceramic bowl.",
            "household",
            ["bowl", "container", "ceramic", "round"],
            [
                cyl("body", 0.085, 0.045, (0, 0, 0.0225), "ceramic_light"),
                cyl("rim", 0.090, 0.008, (0, 0, 0.048), "ceramic_blue", collision=False),
                cyl("inside", 0.072, 0.004, (0, 0, 0.049), "ceramic_light", collision=False),
            ],
            mass_kg=0.35,
            category="household",
            material="ceramic_light",
        )
    )
    specs.append(
        _spec(
            "plate_dinner",
            "Dinner plate",
            "Flat round dinner plate.",
            "household",
            ["plate", "flat", "ceramic", "round"],
            [
                cyl("plate", 0.130, 0.012, (0, 0, 0.006), "porcelain_white"),
                cyl("rim", 0.135, 0.006, (0, 0, 0.010), "porcelain_white", collision=False),
            ],
            mass_kg=0.32,
            category="household",
            material="porcelain_white",
        )
    )
    specs.append(
        _spec(
            "soup_spoon",
            "Soup spoon",
            "Stainless steel spoon with oval bowl.",
            "household",
            ["spoon", "utensil", "thin", "small"],
            [
                box("handle", (0.130, 0.012, 0.004), (0.035, 0, 0.002), "metal_steel"),
                cyl("bowl", 0.030, 0.008, (-0.070, 0, 0.004), "metal_steel"),
            ],
            mass_kg=0.045,
            category="household",
            material="metal_steel",
        )
    )
    specs.append(
        _spec(
            "fork_dinner",
            "Dinner fork",
            "Stainless steel fork.",
            "household",
            ["fork", "utensil", "thin", "small"],
            [
                box("handle", (0.130, 0.012, 0.004), (0.035, 0, 0.002), "metal_steel"),
                box("head", (0.050, 0.026, 0.004), (-0.055, 0, 0.002), "metal_steel"),
            ],
            mass_kg=0.042,
            category="household",
            material="metal_steel",
        )
    )
    specs.append(
        _spec(
            "scoop_plastic",
            "Plastic scoop",
            "Scoop with open bowl and handle for scooping/pouring tasks.",
            "household",
            ["scoop", "utensil", "container", "handle"],
            [
                box("scoop_base", (0.080, 0.060, 0.008), (0, 0, 0.004), "plastic_white"),
                box("scoop_wall_a", (0.080, 0.006, 0.040), (0, -0.027, 0.020), "plastic_white"),
                box("scoop_wall_b", (0.080, 0.006, 0.040), (0, 0.027, 0.020), "plastic_white"),
                box("scoop_wall_c", (0.006, 0.060, 0.040), (-0.037, 0, 0.020), "plastic_white"),
                box("handle", (0.100, 0.020, 0.012), (0.090, 0, 0.018), "plastic_green"),
            ],
            mass_kg=0.085,
            category="household",
            material="plastic_white",
        )
    )
    specs.append(
        _spec(
            "measuring_cup_pitcher",
            "Measuring cup / pitcher",
            "Pitcher with handle and spout.",
            "household",
            ["pitcher", "cup", "container", "handle", "pour"],
            [
                cyl("body", 0.050, 0.130, (0, 0, 0.065), "glass_clear"),
                cyl("handle", 0.028, 0.014, (0.065, 0, 0.072), "glass_clear", axis="y"),
                box("spout", (0.020, 0.030, 0.018), (-0.050, 0, 0.122), "glass_clear", collision=False),
            ],
            mass_kg=0.24,
            category="household",
            material="glass_clear",
        )
    )
    specs.append(
        _spec(
            "bottle_water",
            "Water bottle",
            "Reusable water bottle with cap.",
            "household",
            ["bottle", "container", "round", "cap"],
            [
                cyl("body", 0.032, 0.180, (0, 0, 0.090), "plastic_light_blue"),
                cyl("neck", 0.018, 0.030, (0, 0, 0.195), "plastic_light_blue"),
                cyl("cap", 0.022, 0.024, (0, 0, 0.222), "plastic_blue"),
            ],
            mass_kg=0.35,
            category="household",
            material="plastic_light_blue",
        )
    )
    specs.append(
        _spec(
            "jar_glass",
            "Glass jar with lid",
            "Wide-mouth glass jar with screw lid.",
            "household",
            ["jar", "container", "lid", "round"],
            [
                cyl("jar", 0.045, 0.110, (0, 0, 0.055), "glass_clear"),
                cyl("lid", 0.048, 0.018, (0, 0, 0.119), "metal_brass"),
            ],
            mass_kg=0.42,
            category="household",
            material="glass_clear",
        )
    )
    specs.append(
        _spec(
            "jar_lid_separate",
            "Loose jar lid",
            "Separate metal jar lid for open/close tasks.",
            "household",
            ["lid", "cap", "small", "round"],
            [
                cyl("lid", 0.048, 0.014, (0, 0, 0.007), "metal_brass"),
                cyl("grip", 0.025, 0.006, (0, 0, 0.017), "rubber_black", collision=False),
            ],
            mass_kg=0.06,
            category="household",
            material="metal_brass",
        )
    )
    specs.append(
        _spec(
            "cereal_box",
            "Cereal box",
            "Tall cardboard cereal box.",
            "household",
            ["box", "package", "tall", "cardboard"],
            [
                box("box", (0.075, 0.190, 0.280), (0, 0, 0.140), "cardboard_light"),
                box("label", (0.078, 0.150, 0.160), (0, 0, 0.160), "label_red", collision=False),
            ],
            mass_kg=0.38,
            category="household",
            material="cardboard_light",
        )
    )
    specs.append(
        _spec(
            "snack_pouch",
            "Snack pouch",
            "Flexible sealed pouch (rigid approximation).",
            "household",
            ["pouch", "package", "flexible", "soft"],
            [
                box("pouch", (0.120, 0.180, 0.045), (0, 0, 0.0225), "plastic_yellow"),
                box("seal", (0.124, 0.020, 0.008), (0, 0.080, 0.042), "plastic_red", collision=False),
            ],
            mass_kg=0.12,
            category="household",
            material="plastic_yellow",
            soft=True,
        )
    )
    specs.append(
        _spec(
            "shipping_box_small",
            "Small cardboard shipping box",
            "Taped cardboard box for unpacking tasks.",
            "household",
            ["box", "package", "cardboard"],
            [
                box("box", (0.18, 0.14, 0.10), (0, 0, 0.05), "cardboard"),
                box("tape", (0.182, 0.030, 0.002), (0, 0, 0.101), "label_yellow", collision=False),
            ],
            mass_kg=0.32,
            category="household",
            material="cardboard",
        )
    )
    specs.append(
        _spec(
            "shipping_box_large",
            "Large cardboard shipping box",
            "Large closed cardboard box.",
            "household",
            ["box", "package", "cardboard", "large"],
            [
                box("box", (0.34, 0.26, 0.22), (0, 0, 0.11), "cardboard"),
                box("tape", (0.342, 0.045, 0.002), (0, 0, 0.221), "label_yellow", collision=False),
            ],
            mass_kg=1.3,
            category="household",
            material="cardboard",
        )
    )
    specs.append(
        _spec(
            "tray_organizer",
            "Open tray organizer",
            "Shallow open tray with dividers for sorting tasks.",
            "household",
            ["tray", "container", "sorting", "fixture"],
            [
                box("base", (0.30, 0.20, 0.008), (0, 0, 0.004), "plastic_white"),
                box("wall_a", (0.30, 0.006, 0.040), (0, -0.097, 0.024), "plastic_white"),
                box("wall_b", (0.30, 0.006, 0.040), (0, 0.097, 0.024), "plastic_white"),
                box("wall_c", (0.006, 0.20, 0.040), (-0.147, 0, 0.024), "plastic_white"),
                box("wall_d", (0.006, 0.20, 0.040), (0.147, 0, 0.024), "plastic_white"),
                box("divider", (0.004, 0.19, 0.030), (0, 0, 0.020), "plastic_light_grey", collision=False),
            ],
            mass_kg=0.25,
            category="household",
            material="plastic_white",
        )
    )
    specs.append(
        _spec(
            "storage_bin_small",
            "Small storage bin",
            "Open storage bin for sorting/organising.",
            "household",
            ["bin", "container", "sorting"],
            [
                box("base", (0.22, 0.16, 0.008), (0, 0, 0.004), "plastic_blue"),
                box("wall_a", (0.22, 0.005, 0.09), (0, -0.078, 0.048), "plastic_blue"),
                box("wall_b", (0.22, 0.005, 0.09), (0, 0.078, 0.048), "plastic_blue"),
                box("wall_c", (0.005, 0.16, 0.09), (-0.108, 0, 0.048), "plastic_blue"),
                box("wall_d", (0.005, 0.16, 0.09), (0.108, 0, 0.048), "plastic_blue"),
            ],
            mass_kg=0.30,
            category="household",
            material="plastic_blue",
        )
    )
    specs.append(
        _spec(
            "storage_bin_red",
            "Red storage bin",
            "Red open storage bin (sorting destination).",
            "household",
            ["bin", "container", "sorting", "red"],
            [
                box("base", (0.22, 0.16, 0.008), (0, 0, 0.004), "plastic_red"),
                box("wall_a", (0.22, 0.005, 0.09), (0, -0.078, 0.048), "plastic_red"),
                box("wall_b", (0.22, 0.005, 0.09), (0, 0.078, 0.048), "plastic_red"),
                box("wall_c", (0.005, 0.16, 0.09), (-0.108, 0, 0.048), "plastic_red"),
                box("wall_d", (0.005, 0.16, 0.09), (0.108, 0, 0.048), "plastic_red"),
            ],
            mass_kg=0.30,
            category="household",
            material="plastic_red",
        )
    )
    specs.append(
        _spec(
            "folded_towl_cloth",
            "Folded cloth towel",
            "Soft folded cloth represented as a compliant thin slab.",
            "deformable",
            ["cloth", "towel", "foldable", "soft", "flat"],
            [
                box("cloth", (0.22, 0.16, 0.014), (0, 0, 0.007), "cloth_blue"),
                box("stripe", (0.222, 0.020, 0.002), (0, 0.05, 0.015), "cloth_white", collision=False),
            ],
            mass_kg=0.18,
            category="deformable",
            material="cloth_blue",
            soft=True,
        )
    )
    specs.append(
        _spec(
            "cloth_square_unfolded",
            "Unfolded cloth square",
            "Thin flexible cloth square (rigid approximation).",
            "deformable",
            ["cloth", "flat", "soft", "foldable"],
            [
                box("cloth", (0.30, 0.30, 0.005), (0, 0, 0.0025), "cloth_green"),
            ],
            mass_kg=0.15,
            category="deformable",
            material="cloth_green",
            soft=True,
        )
    )
    specs.append(
        _spec(
            "cloth_small_yellow",
            "Small yellow cloth",
            "Small square cleaning cloth.",
            "deformable",
            ["cloth", "soft", "flat", "small"],
            [
                box("cloth", (0.16, 0.16, 0.008), (0, 0, 0.004), "cloth_yellow"),
            ],
            mass_kg=0.06,
            category="deformable",
            material="cloth_yellow",
            soft=True,
        )
    )
    specs.append(
        _spec(
            "pillow_mini",
            "Mini cushion",
            "Small soft cushion/pillow.",
            "deformable",
            ["cushion", "soft", "plush"],
            [
                box("body", (0.22, 0.16, 0.055), (0, 0, 0.0275), "cloth_red"),
                box("seam", (0.224, 0.004, 0.010), (0, 0, 0.0275), "cloth_white", collision=False),
            ],
            mass_kg=0.28,
            category="deformable",
            material="cloth_red",
            soft=True,
        )
    )
    specs.append(
        _spec(
            "sponge_scrub",
            "Kitchen sponge",
            "Yellow/green scrub sponge.",
            "household",
            ["sponge", "soft", "small", "cleaning"],
            [
                box("sponge", (0.09, 0.06, 0.026), (0, 0, 0.013), "plastic_yellow"),
                box("scour", (0.092, 0.062, 0.004), (0, 0, 0.028), "plastic_green", collision=False),
            ],
            mass_kg=0.015,
            category="household",
            material="plastic_yellow",
            soft=True,
        )
    )
    specs.append(
        _spec(
            "scrub_brush",
            "Dish scrub brush",
            "Handled scrub brush with bristle block.",
            "household",
            ["brush", "tool", "cleaning", "handle"],
            [
                box("block", (0.080, 0.045, 0.030), (0, 0, 0.015), "wood_light"),
                box("bristles", (0.078, 0.043, 0.014), (0, 0, 0.037), "plastic_yellow", collision=False),
                box("handle", (0.110, 0.028, 0.018), (0.085, 0, 0.026), "wood_dark"),
            ],
            mass_kg=0.11,
            category="household",
            material="wood_light",
        )
    )
    specs.append(
        _spec(
            "snack_bar_wrapped",
            "Wrapped snack bar",
            "Small wrapped bar for packaging/sorting.",
            "household",
            ["package", "small", "flat", "food"],
            [
                box("bar", (0.13, 0.035, 0.018), (0, 0, 0.009), "plastic_orange"),
                box("wrapper_seam", (0.132, 0.004, 0.019), (0, 0.017, 0.009), "label_white", collision=False),
            ],
            mass_kg=0.04,
            category="household",
            material="plastic_orange",
        )
    )
    specs.append(
        _spec(
            "cable_tie_pack",
            "Cable tie pack",
            "Bundle of cable ties for cable-management tasks.",
            "cables",
            ["cable_tie", "thin", "pack", "cable_management"],
            [
                box("bundle", (0.160, 0.060, 0.014), (0, 0, 0.007), "plastic_black"),
                box("label", (0.060, 0.040, 0.002), (0, 0, 0.015), "label_white", collision=False),
            ],
            mass_kg=0.05,
            category="cables",
            material="plastic_black",
        )
    )
    specs.append(
        _spec(
            "drawer_unit_small",
            "Small drawer unit fixture",
            "Two-drawer desktop cabinet with open top tray.",
            "household",
            ["drawer", "cabinet", "fixture", "storage"],
            [
                box("carcass", (0.24, 0.20, 0.18), (0, 0, 0.09), "wood_light"),
                box("drawer_1", (0.22, 0.012, 0.070), (0, -0.104, 0.050), "plastic_white"),
                box("drawer_2", (0.22, 0.012, 0.070), (0, -0.104, 0.135), "plastic_white"),
                box("handle_1", (0.070, 0.018, 0.010), (0, -0.118, 0.050), "metal_steel", collision=False),
                box("handle_2", (0.070, 0.018, 0.010), (0, -0.118, 0.135), "metal_steel", collision=False),
            ],
            mass_kg=1.6,
            category="fixture",
            material="wood_light",
            manipulative=False,
        )
    )
    specs.append(
        _spec(
            "cabinet_hinged_door_fixture",
            "Mini hinged-door cabinet fixture",
            "Small cabinet with hinged door panel and knob.",
            "household",
            ["cabinet", "door", "hinge", "fixture"],
            [
                box("carcass", (0.26, 0.20, 0.30), (0, 0, 0.15), "wood_light"),
                box("door", (0.24, 0.010, 0.27), (0.0, -0.105, 0.15), "wood_dark"),
                cyl("knob", 0.012, 0.018, (0.090, -0.120, 0.150), "metal_brass", axis="y"),
                box("shelf_inside", (0.23, 0.16, 0.008), (0, 0.01, 0.15), "wood_light", collision=False),
            ],
            mass_kg=2.2,
            category="fixture",
            material="wood_light",
            manipulative=False,
        )
    )
    specs.append(
        _spec(
            "narrow_passage_partition",
            "Narrow passage partition fixture",
            "U-shaped partition creating a narrow access opening above the work surface.",
            "household",
            ["obstacle", "partition", "fixture", "narrow"],
            [
                box("base", (0.42, 0.26, 0.010), (0, 0, 0.005), "wood_light"),
                box("wall_left", (0.020, 0.24, 0.16), (-0.16, 0, 0.085), "wood_dark"),
                box("wall_right", (0.020, 0.24, 0.16), (0.02, 0, 0.085), "wood_dark"),
                box("roof", (0.20, 0.24, 0.016), (-0.07, 0, 0.173), "wood_dark"),
            ],
            mass_kg=1.4,
            category="fixture",
            material="wood_light",
            manipulative=False,
        )
    )
    specs.append(
        _spec(
            "cable_channel_fixture",
            "Cable management channel fixture",
            "Open cable raceway with slots and retaining clips.",
            "cables",
            ["cable_management", "channel", "fixture", "routing"],
            [
                box("base", (0.44, 0.10, 0.010), (0, 0, 0.005), "plastic_grey"),
                box("wall_a", (0.44, 0.008, 0.045), (0, -0.046, 0.030), "plastic_grey"),
                box("wall_b", (0.44, 0.008, 0.045), (0, 0.046, 0.030), "plastic_grey"),
            ]
            + [
                box(f"clip_{i}", (0.014, 0.085, 0.050), (-0.15 + i * 0.10, 0, 0.030), "plastic_blue", collision=False)
                for i in range(4)
            ],
            mass_kg=0.45,
            category="fixture",
            material="plastic_grey",
            manipulative=False,
        )
    )
    specs.append(
        _spec(
            "hook_wall",
            "Adhesive wall hook",
            "Small hook for hanging keys/cables.",
            "household",
            ["hook", "small", "hanging"],
            [
                box("plate", (0.040, 0.006, 0.040), (0, 0, 0.020), "plastic_white"),
                box("hook", (0.012, 0.030, 0.012), (0, 0.018, 0.010), "metal_steel"),
                box("lip", (0.012, 0.008, 0.018), (0, 0.030, 0.024), "metal_steel"),
            ],
            mass_kg=0.02,
            category="household",
            material="plastic_white",
        )
    )
    specs.append(
        _spec(
            "key_ring",
            "Key ring with keys",
            "Small key ring with two keys.",
            "household",
            ["key", "small", "thin", "metal"],
            [
                cyl("ring", 0.014, 0.004, (0, 0, 0.002), "metal_steel"),
                box("key_a", (0.045, 0.008, 0.003), (0.032, 0.006, 0.0015), "metal_brass"),
                box("key_b", (0.040, 0.008, 0.003), (0.030, -0.008, 0.0015), "metal_steel"),
            ],
            mass_kg=0.025,
            category="household",
            material="metal_steel",
        )
    )
    specs.append(
        _spec(
            "battery_aa",
            "AA battery",
            "Cylindrical AA battery.",
            "household",
            ["battery", "small", "cylinder"],
            [
                cyl("body", 0.007, 0.050, (0, 0, 0.014), "plastic_black", axis="x"),
                cyl("cap", 0.0035, 0.004, (0.027, 0, 0.007), "metal_steel", axis="x", collision=False),
            ],
            mass_kg=0.024,
            category="household",
            material="plastic_black",
        )
    )
    specs.append(
        _spec(
            "coin_stack",
            "Stack of coins",
            "Small stack of coins for dexterity tasks.",
            "household",
            ["coins", "small", "round", "thin"],
            [
                cyl("coin_1", 0.012, 0.002, (0, 0, 0.001), "metal_brass"),
                cyl("coin_2", 0.012, 0.002, (0, 0, 0.003), "metal_steel"),
                cyl("coin_3", 0.012, 0.002, (0, 0, 0.005), "metal_brass"),
            ],
            mass_kg=0.022,
            category="household",
            material="metal_brass",
        )
    )
    specs.append(
        _spec(
            "pencil_wood",
            "Wooden pencil",
            "Thin wooden pencil.",
            "household",
            ["pencil", "thin", "long", "small"],
            [
                box("body", (0.170, 0.007, 0.007), (0, 0, 0.0035), "wood_light"),
                box("tip", (0.016, 0.005, 0.005), (0.092, 0, 0.0035), "wood_dark", collision=False),
            ],
            mass_kg=0.008,
            category="household",
            material="wood_light",
        )
    )
    specs.append(
        _spec(
            "glass_tumbler",
            "Glass tumbler",
            "Clear drinking glass.",
            "household",
            ["glass", "cup", "container", "round"],
            [
                cyl("body", 0.032, 0.100, (0, 0, 0.050), "glass_clear"),
                cyl("base", 0.034, 0.012, (0, 0, 0.006), "glass_clear"),
            ],
            mass_kg=0.18,
            category="household",
            material="glass_clear",
        )
    )
    specs.append(
        _spec(
            "mug_handle_white",
            "White ceramic mug",
            "White ceramic mug with handle.",
            "household",
            ["mug", "cup", "handle", "ceramic"],
            [
                cyl("body", 0.040, 0.090, (0, 0, 0.045), "porcelain_white"),
                cyl("handle", 0.026, 0.012, (0.053, 0, 0.050), "porcelain_white", axis="y"),
            ],
            mass_kg=0.30,
            category="household",
            material="porcelain_white",
        )
    )
    specs.append(
        _spec(
            "kettle_small",
            "Small electric kettle",
            "Compact kettle with handle and spout.",
            "household",
            ["kettle", "container", "handle", "pour"],
            [
                cyl("body", 0.080, 0.180, (0, 0, 0.090), "metal_steel"),
                cyl("lid", 0.082, 0.018, (0, 0, 0.189), "plastic_black"),
                box("handle", (0.030, 0.100, 0.035), (0.095, 0, 0.120), "plastic_black"),
                box("spout", (0.040, 0.035, 0.030), (-0.090, 0, 0.160), "plastic_black", collision=False),
            ],
            mass_kg=0.85,
            category="household",
            material="metal_steel",
        )
    )

    # ---------------- Sorting / general objects ----------------
    for colour, mat in (
        ("blue", "plastic_blue"),
        ("red", "plastic_red"),
        ("green", "plastic_green"),
        ("yellow", "plastic_yellow"),
        ("white", "plastic_white"),
    ):
        specs.append(
            _spec(
                f"block_cube_{colour}",
                f"{colour.capitalize()} wooden cube",
                f"Painted {colour} cube for sorting/stacking.",
                "general",
                ["cube", "block", "sorting", colour],
                [
                    box("cube", (0.040, 0.040, 0.040), (0, 0, 0.020), mat),
                ],
                mass_kg=0.045,
                category="general",
                material=mat,
            )
        )
        specs.append(
            _spec(
                f"ball_plastic_{colour}",
                f"{colour.capitalize()} plastic ball",
                f"Small {colour} plastic ball.",
                "general",
                ["ball", "sphere", "sorting", colour],
                [
                    sphere("ball", 0.025, (0, 0, 0.025), mat),
                ],
                mass_kg=0.025,
                category="general",
                material=mat,
            )
        )
    specs.append(
        _spec(
            "peg_plastic",
            "Cylindrical peg",
            "Small peg for insertion/stacking tasks.",
            "general",
            ["peg", "cylinder", "small"],
            [
                cyl("peg", 0.012, 0.070, (0, 0, 0.012), "plastic_orange", axis="x"),
            ],
            mass_kg=0.018,
            category="general",
            material="plastic_orange",
        )
    )
    specs.append(
        _spec(
            "cylinder_wood",
            "Wooden cylinder",
            "Wooden dowel cylinder.",
            "general",
            ["cylinder", "wood", "round"],
            [
                cyl("cylinder", 0.022, 0.090, (0, 0, 0.045), "wood_light"),
            ],
            mass_kg=0.060,
            category="general",
            material="wood_light",
        )
    )
    specs.append(
        _spec(
            "marker_pen",
            "Dry-erase marker",
            "Marker pen with cap.",
            "household",
            ["pen", "thin", "small"],
            [
                cyl("body", 0.008, 0.130, (0, 0, 0.008), "plastic_white", axis="x"),
                cyl("cap", 0.010, 0.030, (-0.072, 0, 0.010), "plastic_blue", axis="x"),
            ],
            mass_kg=0.018,
            category="household",
            material="plastic_white",
        )
    )
    specs.append(
        _spec(
            "notebook_small",
            "Small notebook",
            "Thin notebook with spiral binding.",
            "household",
            ["notebook", "thin", "flat", "paper"],
            [
                box("pages", (0.140, 0.190, 0.016), (0, 0, 0.009), "label_white"),
                box("cover", (0.144, 0.194, 0.003), (0, 0, 0.019), "plastic_blue"),
                box("spiral", (0.144, 0.012, 0.006), (0, -0.095, 0.022), "metal_steel", collision=False),
            ],
            mass_kg=0.18,
            category="household",
            material="plastic_blue",
        )
    )
    specs.append(
        _spec(
            "lab_sample_vial",
            "Sample vial",
            "Small screw-cap sample vial for lab tasks.",
            "lab",
            ["vial", "container", "lid", "small", "lab"],
            [
                cyl("vial", 0.016, 0.060, (0, 0, 0.045), "glass_clear"),
                cyl("cap", 0.018, 0.018, (0, 0, 0.084), "plastic_blue"),
                box("label_band", (0.034, 0.034, 0.020), (0, 0, 0.040), "label_white", collision=False),
            ],
            mass_kg=0.035,
            category="lab",
            material="glass_clear",
        )
    )
    specs.append(
        _spec(
            "lab_pipette",
            "Lab pipette",
            "Manual pipette with plunger.",
            "lab",
            ["pipette", "tool", "lab", "thin"],
            [
                cyl("body", 0.014, 0.130, (0, 0, 0.040), "plastic_light_grey"),
                cyl("plunger", 0.008, 0.030, (0, 0, 0.155), "plastic_blue"),
                cyl("tip", 0.006, 0.080, (0, 0, 0.075), "plastic_white", axis="z", collision=False),
            ],
            mass_kg=0.055,
            category="lab",
            material="plastic_light_grey",
        )
    )
    specs.append(
        _spec(
            "lab_rack_tubes",
            "Test tube rack",
            "Rack holding four test tubes.",
            "lab",
            ["rack", "tubes", "lab", "fixture"],
            [
                box("base", (0.150, 0.060, 0.012), (0, 0, 0.006), "plastic_blue"),
                box("top", (0.150, 0.060, 0.008), (0, 0, 0.070), "plastic_blue"),
            ]
            + [cyl(f"tube_{i}", 0.009, 0.100, (-0.048 + i * 0.032, 0, 0.050), "glass_clear") for i in range(4)],
            mass_kg=0.18,
            category="lab",
            material="plastic_blue",
        )
    )
    specs.append(
        _spec(
            "safety_goggles",
            "Safety goggles",
            "Clear safety goggles with strap.",
            "tools",
            ["goggles", "safety", "small", "thin"],
            [
                box("lens", (0.150, 0.055, 0.006), (0, 0, 0.030), "glass_clear"),
                box("strap_a", (0.020, 0.140, 0.012), (-0.070, 0, 0.025), "rubber_black"),
                box("strap_b", (0.020, 0.140, 0.012), (0.070, 0, 0.025), "rubber_black"),
            ],
            mass_kg=0.06,
            category="tools",
            material="glass_clear",
        )
    )
    specs.append(
        _spec(
            "parts_tray_small",
            "Small parts tray",
            "Shallow tray for screws and small parts.",
            "general",
            ["tray", "container", "small", "sorting"],
            [
                box("base", (0.140, 0.100, 0.006), (0, 0, 0.003), "plastic_black"),
                box("wall_a", (0.140, 0.005, 0.030), (0, -0.048, 0.018), "plastic_black"),
                box("wall_b", (0.140, 0.005, 0.030), (0, 0.048, 0.018), "plastic_black"),
                box("wall_c", (0.005, 0.100, 0.030), (-0.068, 0, 0.018), "plastic_black"),
                box("wall_d", (0.005, 0.100, 0.030), (0.068, 0, 0.018), "plastic_black"),
            ],
            mass_kg=0.08,
            category="general",
            material="plastic_black",
        )
    )
    specs.append(
        _spec(
            "conveyor_roller_fixture",
            "Roller conveyor section fixture",
            "Short tabletop roller conveyor section.",
            "industrial",
            ["conveyor", "fixture", "industrial"],
            [
                box("frame", (0.50, 0.26, 0.030), (0, 0, 0.015), "metal_dark"),
                box("side_a", (0.50, 0.014, 0.055), (0, -0.12, 0.045), "metal_aluminium"),
                box("side_b", (0.50, 0.014, 0.055), (0, 0.12, 0.045), "metal_aluminium"),
            ]
            + [
                cyl(f"roller_{i}", 0.020, 0.22, (-0.18 + i * 0.09, 0, 0.058), "metal_steel", axis="y") for i in range(5)
            ],
            mass_kg=3.5,
            category="fixture",
            material="metal_dark",
            manipulative=False,
        )
    )

    _enrich_specs(specs)
    # Extra detailed assets for charging/audio/NVMe/phone/cups/buttons/PCB/snap-fit/DIN tasks.
    try:
        from .procedural_extra import build_extra_specs

        specs.extend(build_extra_specs())
    except Exception:  # pragma: no cover - optional module guard
        raise
    out: dict[str, dict[str, Any]] = {}
    for s in specs:
        if s["id"] in out:
            raise ValueError(f"duplicate procedural asset id {s['id']}")
        out[s["id"]] = s
    return out


# ---------------------------------------------------------------------------
# Table specs (work surfaces)
# ---------------------------------------------------------------------------
def build_table_specs() -> dict[str, dict[str, Any]]:
    """Return lightweight procedural work-surface tables in metres."""

    def table(
        tid: str,
        label: str,
        desc: str,
        length: float,
        width: float,
        height: float,
        top_mat: str,
        leg_mat: str,
        top_t: float = 0.03,
        style: str = "corner_4",
        tags: list[str] | None = None,
        shelf: bool = False,
        backboard: bool = False,
    ) -> dict[str, Any]:
        parts: list[dict[str, Any]] = []
        colliders: list[dict[str, Any]] = []
        # top slab
        parts.append(
            {
                "part": "top",
                "type": "box",
                "size": [length, width, top_t],
                "pos": [0, 0, height - top_t / 2],
                "mat": top_mat,
            }
        )
        colliders.append(
            {"name": "top", "type": "box", "size": [length, width, top_t], "pos": [0, 0, height - top_t / 2]}
        )
        leg_h = height - top_t
        if style == "panel_legs":
            for sx in (-1, 1):
                parts.append(
                    {
                        "part": f"panel_{sx}",
                        "type": "box",
                        "size": [0.03, width * 0.78, leg_h],
                        "pos": [sx * (length / 2 - 0.08), 0, leg_h / 2],
                        "mat": leg_mat,
                    }
                )
                colliders.append(
                    {
                        "name": f"panel_{sx}",
                        "type": "box",
                        "size": [0.03, width * 0.78, leg_h],
                        "pos": [sx * (length / 2 - 0.08), 0, leg_h / 2],
                    }
                )
        else:
            leg = 0.045
            for i, (sx, sy) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1))):
                lx = sx * (length / 2 - 0.07)
                ly = sy * (width / 2 - 0.07)
                parts.append(
                    {
                        "part": f"leg_{i}",
                        "type": "box",
                        "size": [leg, leg, leg_h],
                        "pos": [lx, ly, leg_h / 2],
                        "mat": leg_mat,
                    }
                )
                colliders.append(
                    {"name": f"leg_{i}", "type": "box", "size": [leg, leg, leg_h], "pos": [lx, ly, leg_h / 2]}
                )
            if style == "trestle":
                for sx in (-1, 1):
                    parts.append(
                        {
                            "part": f"trestle_{sx}",
                            "type": "box",
                            "size": [0.05, width * 0.7, 0.05],
                            "pos": [sx * (length / 2 - 0.10), 0, 0.15],
                            "mat": leg_mat,
                        }
                    )
                    colliders.append(
                        {
                            "name": f"trestle_{sx}",
                            "type": "box",
                            "size": [0.05, width * 0.7, 0.05],
                            "pos": [sx * (length / 2 - 0.10), 0, 0.15],
                        }
                    )
        if shelf:
            parts.append(
                {
                    "part": "shelf",
                    "type": "box",
                    "size": [length * 0.85, width * 0.75, 0.02],
                    "pos": [0, 0, 0.20],
                    "mat": top_mat,
                }
            )
            colliders.append(
                {"name": "shelf", "type": "box", "size": [length * 0.85, width * 0.75, 0.02], "pos": [0, 0, 0.20]}
            )
        if backboard:
            bb_mat = "metal_grey" if style in ("corner_4", "trestle") else "wood_light"
            parts.append(
                {
                    "part": "backboard",
                    "type": "box",
                    "size": [length, 0.025, 0.45],
                    "pos": [0, width / 2 - 0.02, height + 0.225],
                    "mat": bb_mat,
                }
            )
            colliders.append(
                {
                    "name": "backboard",
                    "type": "box",
                    "size": [length, 0.025, 0.45],
                    "pos": [0, width / 2 - 0.02, height + 0.225],
                }
            )
            # visual pegboard holes, frame rails and a tool shelf on the backboard
            y_face = width / 2 - 0.02 - 0.0135
            n_holes = max(6, int(length / 0.085))
            for hi in range(n_holes):
                hx = -length / 2 + 0.08 + hi * (length - 0.16) / max(1, n_holes - 1)
                for hz in range(4):
                    parts.append(
                        {
                            "part": f"peg_hole_{hi}_{hz}",
                            "type": "box",
                            "size": [0.008, 0.0015, 0.008],
                            "pos": [hx, y_face, height + 0.082 + hz * 0.075],
                            "mat": "port_dark",
                            "collision": False,
                        }
                    )
            parts.extend(
                [
                    {
                        "part": "bb_frame_top",
                        "type": "box",
                        "size": [length, 0.032, 0.018],
                        "pos": [0, width / 2 - 0.02, height + 0.458],
                        "mat": leg_mat,
                        "collision": False,
                    },
                    {
                        "part": "bb_frame_bottom",
                        "type": "box",
                        "size": [length, 0.032, 0.018],
                        "pos": [0, width / 2 - 0.02, height + 0.008],
                        "mat": leg_mat,
                        "collision": False,
                    },
                    {
                        "part": "bb_tool_shelf",
                        "type": "box",
                        "size": [length * 0.96, 0.10, 0.014],
                        "pos": [0, width / 2 - 0.065, height + 0.152],
                        "mat": leg_mat,
                        "collision": False,
                    },
                ]
            )
        # ---- additional visual-only construction details (no collision changes)
        edge_mat = leg_mat
        band_t = 0.006
        # edge banding strips around the tabletop perimeter
        parts.extend(
            [
                {
                    "part": "edge_front",
                    "type": "box",
                    "size": [length + 0.004, band_t, top_t + 0.002],
                    "pos": [0, -width / 2 + band_t / 2, height - top_t / 2],
                    "mat": edge_mat,
                    "collision": False,
                },
                {
                    "part": "edge_back",
                    "type": "box",
                    "size": [length + 0.004, band_t, top_t + 0.002],
                    "pos": [0, width / 2 - band_t / 2, height - top_t / 2],
                    "mat": edge_mat,
                    "collision": False,
                },
                {
                    "part": "edge_left",
                    "type": "box",
                    "size": [band_t, width + 0.004, top_t + 0.002],
                    "pos": [-length / 2 + band_t / 2, 0, height - top_t / 2],
                    "mat": edge_mat,
                    "collision": False,
                },
                {
                    "part": "edge_right",
                    "type": "box",
                    "size": [band_t, width + 0.004, top_t + 0.002],
                    "pos": [length / 2 - band_t / 2, 0, height - top_t / 2],
                    "mat": edge_mat,
                    "collision": False,
                },
                {
                    "part": "top_edge_trim",
                    "type": "box",
                    "size": [length * 0.94, 0.004, 0.003],
                    "pos": [0, -width / 2 + 0.008, height + 0.001],
                    "mat": edge_mat,
                    "collision": False,
                },
            ]
        )
        if shelf:
            # lip along the front of the lower shelf
            parts.append(
                {
                    "part": "shelf_lip",
                    "type": "box",
                    "size": [length * 0.84, 0.010, 0.025],
                    "pos": [0, -width * 0.37, 0.225],
                    "mat": leg_mat,
                    "collision": False,
                }
            )
        if not backboard:
            # apron rails under the top plus corner gussets
            apron_h = 0.045
            apron_z = height - top_t - apron_h / 2
            parts.extend(
                [
                    {
                        "part": "apron_front",
                        "type": "box",
                        "size": [length * 0.88, 0.018, apron_h],
                        "pos": [0, -width / 2 + 0.060, apron_z],
                        "mat": leg_mat,
                        "collision": False,
                    },
                    {
                        "part": "apron_back",
                        "type": "box",
                        "size": [length * 0.88, 0.018, apron_h],
                        "pos": [0, width / 2 - 0.060, apron_z],
                        "mat": leg_mat,
                        "collision": False,
                    },
                    {
                        "part": "apron_left",
                        "type": "box",
                        "size": [0.018, width * 0.80, apron_h],
                        "pos": [-length / 2 + 0.085, 0, apron_z],
                        "mat": leg_mat,
                        "collision": False,
                    },
                    {
                        "part": "apron_right",
                        "type": "box",
                        "size": [0.018, width * 0.80, apron_h],
                        "pos": [length / 2 - 0.085, 0, apron_z],
                        "mat": leg_mat,
                        "collision": False,
                    },
                ]
            )
        if style == "panel_legs":
            # panel-leg grommets / leveling feet and subtle inset panel line
            for sx in (-1, 1):
                parts.append(
                    {
                        "part": f"panel_inset_{sx}",
                        "type": "box",
                        "size": [0.006, width * 0.60, leg_h * 0.80],
                        "pos": [sx * (length / 2 - 0.08) + sx * 0.018, 0, leg_h / 2],
                        "mat": edge_mat,
                        "collision": False,
                    }
                )
                parts.append(
                    {
                        "part": f"panel_foot_{sx}",
                        "type": "box",
                        "size": [0.05, width * 0.80, 0.012],
                        "pos": [sx * (length / 2 - 0.08), 0, 0.006],
                        "mat": "rubber_black",
                        "collision": False,
                    }
                )
        else:
            # leveling feet and stretcher rails for leg frames
            for sx in (-1, 1):
                for sy in (-1, 1):
                    lx = sx * (length / 2 - 0.07)
                    ly = sy * (width / 2 - 0.07)
                    parts.append(
                        {
                            "part": f"foot_{sx}_{sy}",
                            "type": "box",
                            "size": [leg * 1.35, leg * 1.35, 0.010],
                            "pos": [lx, ly, 0.005],
                            "mat": "rubber_black",
                            "collision": False,
                        }
                    )
                    parts.append(
                        {
                            "part": f"leg_cap_{sx}_{sy}",
                            "type": "box",
                            "size": [leg * 1.12, leg * 1.12, 0.018],
                            "pos": [lx, ly, leg_h - 0.020],
                            "mat": edge_mat,
                            "collision": False,
                        }
                    )
            if style in ("corner_4", "sled"):
                parts.extend(
                    [
                        {
                            "part": "stretcher_side_a",
                            "type": "box",
                            "size": [0.016, width * 0.58, 0.016],
                            "pos": [-length / 2 + 0.07, 0, 0.12],
                            "mat": leg_mat,
                            "collision": False,
                        },
                        {
                            "part": "stretcher_side_b",
                            "type": "box",
                            "size": [0.016, width * 0.58, 0.016],
                            "pos": [length / 2 - 0.07, 0, 0.12],
                            "mat": leg_mat,
                            "collision": False,
                        },
                    ]
                )
        # bbox for parts
        for p in parts:
            sx, sy, sz = p["size"]
            px, py, pz = p["pos"]
            p["bbox_min"] = [round(px - sx / 2, 5), round(py - sy / 2, 5), round(pz - sz / 2, 5)]
            p["bbox_max"] = [round(px + sx / 2, 5), round(py + sy / 2, 5), round(pz + sz / 2, 5)]
        return {
            "id": tid,
            "label": label,
            "description": desc,
            "source": "procedural_primitive",
            "estimated_dimensions": True,
            "shape": "rounded_rect",
            "style": style,
            "length": length,
            "width": width,
            "height": height,
            "top_thickness": top_t,
            "top_material": top_mat,
            "leg_material": leg_mat,
            "shape_kind": "rounded_rect",
            "tags": tags or ["workbench", "procedural"],
            "parts": parts,
            "colliders": colliders,
            "physics": {"friction": [0.8, 0.01, 0.001], "solref": "0.004 1", "solimp": "0.95 0.99 0.001"},
            "dimensions_m": {"length": length, "width": width, "height": height, "top_thickness": top_t},
        }

    specs = [
        table(
            "proc_esd_electronics_bench",
            "ESD electronics workbench",
            "Dark anti-static bench with backboard for electronics/computer hardware tasks.",
            1.60,
            0.80,
            0.75,
            "esd_mat_dark",
            "metal_dark",
            backboard=True,
            tags=["electronics", "esd", "workbench", "backboard"],
        ),
        table(
            "proc_server_build_bench",
            "Server build bench",
            "Long grey steel bench for rack/server assembly.",
            1.80,
            0.85,
            0.78,
            "metal_grey",
            "metal_dark",
            style="trestle",
            tags=["server", "rack", "industrial", "workbench"],
        ),
        table(
            "proc_network_bench",
            "Network lab bench",
            "Blue-top network lab bench with backboard for patch/switch tasks.",
            1.50,
            0.75,
            0.76,
            "esd_mat_blue",
            "metal_dark",
            backboard=True,
            tags=["networking", "lab", "workbench"],
        ),
        table(
            "proc_electrical_bench",
            "Electrical test bench",
            "Light laminate bench with backboard for outlet/breaker/wiring tasks.",
            1.40,
            0.72,
            0.78,
            "plastic_light_grey",
            "metal_dark",
            backboard=True,
            tags=["electrical", "lab", "workbench"],
        ),
        table(
            "proc_workshop_heavy_bench",
            "Heavy workshop bench",
            "Heavy wooden workshop bench with lower shelf.",
            1.80,
            0.80,
            0.85,
            "wood_dark",
            "metal_dark",
            shelf=True,
            tags=["workshop", "heavy", "mechanical"],
        ),
        table(
            "proc_mech_assembly_bench",
            "Mechanical assembly bench",
            "Steel-topped assembly bench with shelf for fixtures/jigs.",
            1.60,
            0.85,
            0.80,
            "metal_aluminium",
            "metal_dark",
            shelf=True,
            tags=["mechanical", "assembly", "workshop"],
        ),
        table(
            "proc_household_dining_table",
            "Household dining table",
            "Warm wooden dining table for household manipulation.",
            1.20,
            0.80,
            0.75,
            "wood_light",
            "wood_dark",
            tags=["household", "dining", "wood"],
        ),
        table(
            "proc_household_kitchen_counter",
            "Compact kitchen counter",
            "White laminate counter with shelf.",
            1.40,
            0.65,
            0.90,
            "plastic_white",
            "plastic_white",
            shelf=True,
            style="panel_legs",
            tags=["household", "kitchen", "counter"],
        ),
        table(
            "proc_packing_table",
            "Packing and sorting table",
            "Large light laminate packing table with shelf.",
            1.50,
            0.90,
            0.76,
            "wood_light",
            "metal_grey",
            shelf=True,
            style="trestle",
            tags=["packing", "sorting", "warehouse"],
        ),
        table(
            "proc_lab_biology_bench",
            "Laboratory bench",
            "White lab bench with black frame.",
            1.50,
            0.75,
            0.90,
            "plastic_white",
            "metal_dark",
            shelf=True,
            tags=["lab", "biology", "bench"],
        ),
        table(
            "proc_cable_routing_bench",
            "Cable routing bench",
            "Grey bench with backboard for cable-management scenes.",
            1.50,
            0.70,
            0.78,
            "plastic_grey",
            "metal_dark",
            backboard=True,
            tags=["cables", "routing", "bench"],
        ),
        table(
            "proc_small_side_desk",
            "Small side desk",
            "Compact desk for narrow-room manipulation.",
            0.90,
            0.55,
            0.74,
            "wood_light",
            "metal_dark",
            tags=["small", "desk", "narrow"],
        ),
    ]
    return {s["id"]: s for s in specs}


# ---------------------------------------------------------------------------
# XML + metadata emission
# ---------------------------------------------------------------------------
def _geom_attrs(p: dict[str, Any], mat_prefix: str = "") -> dict[str, str]:
    t = p["type"]
    attrs: dict[str, str] = {"type": t}
    if t == "box":
        sx, sy, sz = p["size"]
        attrs["size"] = f"{sx / 2:g} {sy / 2:g} {sz / 2:g}"
        if abs(p.get("yaw_deg", 0.0)) > 1e-9:
            a = math.radians(p["yaw_deg"]) / 2
            attrs["quat"] = f"{math.cos(a):.6f} 0 0 {math.sin(a):.6f}"
    elif t in ("cylinder", "capsule"):
        attrs["size"] = f"{p['radius']:g} {p['height'] / 2:g}"
        q = AXIS_QUAT.get(p.get("axis", "z"))
        if q:
            attrs["quat"] = q
    elif t == "sphere":
        attrs["size"] = f"{p['radius']:g}"
    attrs["pos"] = " ".join(f"{v:g}" for v in p["pos"])
    attrs["material"] = f"mat_{p['mat']}"
    return attrs


def build_object_xml(spec: dict[str, Any]) -> str:
    """Build a standalone MJCF object XML from a procedural spec."""
    aid = spec["id"]
    root = ET.Element("mujoco", {"model": f"object_{aid}"})
    ET.SubElement(root, "compiler", {"angle": "radian", "meshdir": "../../", "texturedir": "../../"})
    asset_el = ET.SubElement(root, "asset")
    mats = []
    for p in spec["prims"]:
        if p["mat"] not in mats:
            mats.append(p["mat"])
    for mk in mats:
        _mat_xml(asset_el, mk)
    wb = ET.SubElement(root, "worldbody")
    body = ET.SubElement(wb, "body", {"name": aid, "pos": "0 0 0"})
    box_dims = spec["dimensions_m"]
    mass = spec["mass_kg_estimate"]
    dx, dy, dz = box_dims["x"], box_dims["y"], box_dims["z"]
    ixx = max(mass / 12.0 * (dy * dy + dz * dz), 1e-8)
    iyy = max(mass / 12.0 * (dx * dx + dz * dz), 1e-8)
    izz = max(mass / 12.0 * (dx * dx + dy * dy), 1e-8)
    ET.SubElement(
        body,
        "inertial",
        {
            "pos": f"0 0 {dz / 2:g}",
            "mass": f"{mass:g}",
            "diaginertia": f"{ixx:.8g} {iyy:.8g} {izz:.8g}",
        },
    )
    colliders = [p for p in spec["prims"] if p.get("collision", True)]
    if not colliders:  # ensure at least one collider
        colliders = [spec["prims"][0]]
    ncol = len(colliders)
    col_mass = mass / ncol
    for i, p in enumerate(spec["prims"]):
        attrs = _geom_attrs(p)
        attrs.update(
            {
                "name": f"vis_{aid}_{p['name']}_{i}",
                "group": "1",
                "contype": "0",
                "conaffinity": "0",
                "density": "0",
            }
        )
        ET.SubElement(body, "geom", attrs)
    phys = spec.get("friction_estimate", 0.55)
    soft = bool(spec.get("soft_contact"))
    solref = "0.03 1" if soft else "0.004 1"
    solimp = "0.85 0.97 0.003" if soft else "0.95 0.99 0.001"
    for i, p in enumerate(colliders):
        attrs = _geom_attrs(p)
        attrs.update(
            {
                "name": f"col_{aid}_{i}_{p['name']}",
                "group": "3",
                "contype": "1",
                "conaffinity": "1",
                "friction": f"{phys:g} 0.01 0.001",
                "solref": solref,
                "solimp": solimp,
                "mass": f"{col_mass:g}",
            }
        )
        ET.SubElement(body, "geom", attrs)
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode") + "\n"


def build_table_xml(spec: dict[str, Any]) -> str:
    """Build a standalone MJCF table XML from a procedural table spec."""
    tid = spec["id"]
    root = ET.Element("mujoco", {"model": f"table_{tid}"})
    ET.SubElement(root, "compiler", {"angle": "radian", "meshdir": "../../", "texturedir": "../../"})
    asset_el = ET.SubElement(root, "asset")
    mats = []
    for p in spec["parts"]:
        if p["mat"] not in mats:
            mats.append(p["mat"])
    for mk in mats:
        _mat_xml(asset_el, mk)
    wb = ET.SubElement(root, "worldbody")
    body = ET.SubElement(wb, "body", {"name": tid, "pos": "0 0 0"})
    phys = spec.get("physics", {})
    friction = " ".join(str(v) for v in phys.get("friction", [0.8, 0.01, 0.001]))
    for i, p in enumerate(spec["parts"]):
        sx, sy, sz = p["size"]
        px, py, pz = p["pos"]
        common = {
            "type": "box",
            "size": f"{sx / 2:g} {sy / 2:g} {sz / 2:g}",
            "pos": f"{px:g} {py:g} {pz:g}",
            "material": f"mat_{p['mat']}",
        }
        vis = dict(common, name=f"vis_{tid}_{p['part']}", group="1", contype="0", conaffinity="0", density="0")
        ET.SubElement(body, "geom", vis)
        if p.get("collision", True):
            col = dict(
                common,
                name=f"col_{tid}_{i}_{p['part']}",
                group="3",
                contype="1",
                conaffinity="1",
                friction=friction,
                solref=phys.get("solref", "0.004 1"),
                solimp=phys.get("solimp", "0.95 0.99 0.001"),
            )
            ET.SubElement(body, "geom", col)
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode") + "\n"


def _object_manifest_entry(spec: dict[str, Any], rel_dir: str) -> dict[str, Any]:
    return {
        "id": spec["id"],
        "kind": "object",
        "label": spec["label"],
        "description": spec["description"],
        "source": spec.get("source", "procedural_primitive"),
        "source_url": spec.get("source_url"),
        "author": spec.get("author", "Zion Agent procedural generator"),
        "license": spec.get("license", "CC0-1.0 (project-generated)"),
        "attribution": spec.get("attribution", "Generated in-repo by scripts/assets/generate_expanded_assets.py"),
        "reference_images": [],
        "dimensions_m": spec["dimensions_m"],
        "parts_count": len(spec["prims"]),
        "triangles": 0,
        "collision": {"mode": "compound_primitives", "hull_mesh": None, "hull_triangles": None},
        "colliders_count": sum(1 for p in spec["prims"] if p.get("collision", True)),
        "physical_properties": {
            "status": "estimated",
            "mass_kg_estimate": spec["mass_kg_estimate"],
            "friction_estimate": spec["friction_estimate"],
            "soft_contact": spec["soft_contact"],
            "notes": spec["notes"],
        },
        "category": spec["category"],
        "manipulable": spec["manipulable"],
        "tags": spec["tags"],
        "domain": spec["domain"],
        "material": spec["material"],
        "xml": f"{rel_dir}/object.xml",
        "blend": None,
        "status": "created",
        "validation": {},
    }


def _table_manifest_entry(spec: dict[str, Any], rel_dir: str) -> dict[str, Any]:
    return {
        "id": spec["id"],
        "kind": "table",
        "label": spec["label"],
        "description": spec["description"],
        "source": spec["source"],
        "variation_of": None,
        "reference_images": [],
        "estimated_dimensions": True,
        "dimensions_m": spec["dimensions_m"],
        "shape": spec.get("shape", "rounded_rect"),
        "style": spec["style"],
        "materials": {"top": spec["top_material"], "leg": spec["leg_material"]},
        "parts_count": len(spec["parts"]),
        "triangles": 0,
        "colliders_count": len(spec["colliders"]),
        "tags": spec["tags"],
        "notes": "Procedural primitive-geometry work surface; dimensions are engineering estimates.",
        "xml": f"{rel_dir}/table.xml",
        "blend": None,
        "status": "created",
        "validation": {},
    }


def generate_objects() -> list[dict[str, Any]]:
    """Write all procedural object assets; returns manifest entries."""
    specs = build_object_specs()
    entries = []
    for aid, spec in specs.items():
        d = OBJECTS_DIR / aid
        d.mkdir(parents=True, exist_ok=True)
        xml = build_object_xml(spec)
        (d / "object.xml").write_text(xml, encoding="utf-8")
        meta = {
            "id": aid,
            "kind": "object",
            "label": spec["label"],
            "description": spec["description"],
            "source": "procedural_primitive",
            "reference_images": [],
            "builder": "procedural_assets",
            "dimensions_m": spec["dimensions_m"],
            "bbox_min": spec["bbox_min"],
            "bbox_max": spec["bbox_max"],
            "parts": [
                {
                    "part": p["name"],
                    "material": p["mat"],
                    "bbox_min": list(_prim_bbox(p)[0]),
                    "bbox_max": list(_prim_bbox(p)[1]),
                }
                for p in spec["prims"]
            ],
            "colliders": [
                {"type": p["type"], "size": list(p["size"]) if p["type"] == "box" else None, "pos": list(p["pos"])}
                for p in spec["prims"]
                if p.get("collision", True)
            ],
            "collision": {"mode": "compound_primitives", "hull_mesh": None, "hull_triangles": None},
            "physical_properties": {
                "status": "estimated",
                "mass_kg_estimate": spec["mass_kg_estimate"],
                "friction_estimate": spec["friction_estimate"],
                "soft_contact": spec["soft_contact"],
                "notes": spec["notes"],
            },
            "category": spec["category"],
            "manipulable": spec["manipulable"],
            "material": spec["material"],
            "tags": spec["tags"],
            "domain": spec["domain"],
            "build_time_s": 0.0,
        }
        (d / "blender_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        entry = _object_manifest_entry(spec, f"library/objects/{aid}")
        (d / "asset.json").write_text(json.dumps(entry, indent=2), encoding="utf-8")
        entries.append(entry)
    return entries


def generate_tables() -> list[dict[str, Any]]:
    """Write all procedural table assets; returns manifest entries."""
    specs = build_table_specs()
    entries = []
    for tid, spec in specs.items():
        d = TABLES_DIR / tid
        d.mkdir(parents=True, exist_ok=True)
        xml = build_table_xml(spec)
        (d / "table.xml").write_text(xml, encoding="utf-8")
        meta = {
            "id": tid,
            "kind": "table",
            "label": spec["label"],
            "description": spec["description"],
            "source": spec["source"],
            "dimensions_m": spec["dimensions_m"],
            "parts": spec["parts"],
            "colliders": spec["colliders"],
            "physics": spec["physics"],
            "shape": spec.get("shape", "rounded_rect"),
            "style": spec["style"],
            "top_material": spec["top_material"],
            "leg_material": spec["leg_material"],
        }
        (d / "blender_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        entry = _table_manifest_entry(spec, f"library/tables/{tid}")
        (d / "asset.json").write_text(json.dumps(entry, indent=2), encoding="utf-8")
        entries.append(entry)
    return entries


def merge_manifests() -> dict[str, int]:
    """Merge procedural entries into the existing object/table manifests.

    Existing entries (Blender-built) are preserved verbatim; procedural entries
    are replaced/added by id.
    """
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    for kind, key, fn in (("objects", "objects", generate_objects), ("tables", "tables", generate_tables)):
        path = MANIFEST_DIR / f"{kind}.json"
        data = (
            json.loads(path.read_text())
            if path.exists()
            else {"schema": f"zion_agent.assetlib.{kind}.v1", "count": 0, key: []}
        )
        by_id = {e["id"]: e for e in data.get(key, [])}
        new_entries = fn()
        for e in new_entries:
            existing = by_id.get(e["id"])
            if existing and existing.get("source") != "procedural_primitive":
                raise RuntimeError(f"procedural {kind} id collides with existing asset {e['id']}")
            # preserve validation/status if already validated
            if existing:
                e["status"] = existing.get("status", e["status"])
                e["validation"] = existing.get("validation", e.get("validation", {}))
            by_id[e["id"]] = e
        merged = sorted(by_id.values(), key=lambda x: x["id"])
        data[key] = merged
        data["count"] = len(merged)
        data["schema"] = f"zion_agent.assetlib.{kind}.v1"
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return {
        "objects": json.loads((MANIFEST_DIR / "objects.json").read_text())["count"],
        "tables": json.loads((MANIFEST_DIR / "tables.json").read_text())["count"],
    }


def main() -> int:
    counts = merge_manifests()
    print(f"Procedural assets generated/merged: {counts['objects']} objects, {counts['tables']} tables")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
