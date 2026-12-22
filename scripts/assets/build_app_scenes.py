#!/usr/bin/env python3
"""Build the three harness MuJoCo scenes with rich indoor environments.

Generates ``src/zion_agent/sim/assets/scene_{pick_place,sorting,connector}.xml``
from the shared room-shell/environment generator plus scene-specific lab
furniture and detailed connector/server geometry.  Physics objects, task
object poses/names and robot include/contact excludes are preserved from the
original harness scenes; all added environment geometry is visual-only or
static floor/table/enclosure.

Run from repo root::

    .venv/bin/python scripts/assets/build_app_scenes.py
"""

from __future__ import annotations

import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from zion_agent.assetlib import lighting as L
from zion_agent.assetlib import rooms as R

OUT = ROOT / "src" / "zion_agent" / "sim" / "assets"

ROBOT_INCLUDE = "rebot_rs/mjcf/rs_arm_light.xml"

EXCLUDES = [
    ("world", "link1"),
    ("base_link", "link1"),
    ("link1", "link2"),
    ("link2", "link3"),
    ("link2", "link5"),
    ("link3", "link4"),
    ("link3", "link5"),
    ("link4", "link5"),
    ("link5", "link6"),
    ("gripper_left", "gripper_right"),
]


# ---------------------------------------------------------------------------
# XML helper utilities
# ---------------------------------------------------------------------------


def _qyaw(deg: float) -> str:
    a = math.radians(deg) / 2.0
    return f"{math.cos(a):.6f} 0 0 {math.sin(a):.6f}"


def _qx(deg: float) -> str:
    a = math.radians(deg) / 2.0
    return f"{math.cos(a):.6f} {math.sin(a):.6f} 0 0"


def _qy(deg: float) -> str:
    a = math.radians(deg) / 2.0
    return f"{math.cos(a):.6f} 0 {math.sin(a):.6f} 0"


def _geom(kind: str, name: str, size: str, pos: str, mat: str, *, quat: str | None = None, **extra: str) -> ET.Element:
    attrs = {
        "name": name,
        "type": kind,
        "size": size,
        "pos": pos,
        "material": mat,
        "group": "1",
        "contype": "0",
        "conaffinity": "0",
        "density": "0",
        "castshadow": "false",
    }
    if kind == "cylinder" and quat:
        attrs["quat"] = quat
    elif kind == "box" and quat:
        attrs["quat"] = quat
    attrs.update(extra)
    return ET.Element("geom", attrs)


def _box(
    name: str,
    x: float,
    y: float,
    z: float,
    sx: float,
    sy: float,
    sz: float,
    mat: str,
    *,
    quat: str | None = None,
    **extra: str,
) -> ET.Element:
    a = {
        "name": name,
        "type": "box",
        "size": f"{sx / 2:g} {sy / 2:g} {sz / 2:g}",
        "pos": f"{x:g} {y:g} {z:g}",
        "material": mat,
        "group": "1",
        "contype": "0",
        "conaffinity": "0",
        "density": "0",
        "castshadow": "false",
    }
    if quat:
        a["quat"] = quat
    a.update(extra)
    return ET.Element("geom", a)


def _cyl(
    name: str, x: float, y: float, z: float, radius: float, height: float, mat: str, *, axis: str = "z", **extra: str
) -> ET.Element:
    quat = {"z": None, "x": "0.707107 0 0.707107 0", "y": "0.707107 0.707107 0 0"}[axis]
    a = {
        "name": name,
        "type": "cylinder",
        "size": f"{radius:g} {height / 2:g}",
        "pos": f"{x:g} {y:g} {z:g}",
        "material": mat,
        "group": "1",
        "contype": "0",
        "conaffinity": "0",
        "density": "0",
        "castshadow": "false",
    }
    if quat:
        a["quat"] = quat
    a.update(extra)
    return ET.Element("geom", a)


class Scene:
    def __init__(self, model_name: str, room_params: dict, seed: int):
        self.room_params = room_params
        self.rb = R.build_room_shell(room_params)
        self.root = ET.Element("mujoco", {"model": model_name})
        self.asset_seen: set[tuple[str, str]] = set()
        self.custom_mats: set[str] = set()
        self.asset: ET.Element | None = None
        self.wb: ET.Element | None = None

    def assemble(self) -> ET.Element:
        if self.wb is not None:
            return self.root
        root = self.root
        ET.SubElement(root, "include", {"file": ROBOT_INCLUDE})
        rb = self.rb
        self.room_params["dimensions_m"]["height"]
        ET.SubElement(
            root,
            "compiler",
            {
                "angle": "radian",
                "meshdir": "rebot_rs/meshes",
                "texturedir": "../../../../library",
            },
        )
        ET.SubElement(
            root,
            "option",
            {
                "timestep": "0.001",
                "iterations": "100",
                "solver": "Newton",
                "integrator": "Euler",
            },
        )
        contact = ET.SubElement(root, "contact")
        for b1, b2 in EXCLUDES:
            ET.SubElement(contact, "exclude", {"body1": b1, "body2": b2})
        if rb.statistic:
            ET.SubElement(root, "statistic", rb.statistic)
        root.append(ET.fromstring(L.visual_xml(rb.lighting)))
        asset = ET.SubElement(root, "asset")
        for a in rb.assets:
            key = (a.tag, a.get("name") or a.get("file") or "")
            if key not in self.asset_seen:
                self.asset_seen.add(key)
                asset.append(a)
        wb = ET.SubElement(root, "worldbody")
        for el in rb.world:
            wb.append(el)
        self.asset = asset
        self.wb = wb
        return root

    def add_materials(self, defs: dict[str, dict]) -> None:
        for name, d in defs.items():
            if name in self.custom_mats:
                continue
            self.custom_mats.add(name)
            if d.get("texture"):
                tex = d["texture"]
                tname = f"atex_{name}"
                ET.SubElement(
                    self.asset,
                    "texture",
                    {
                        "type": "2d",
                        "name": tname,
                        "file": tex,
                    },
                )
                ET.SubElement(
                    self.asset,
                    "material",
                    {
                        "name": name,
                        "texture": tname,
                        "texrepeat": d.get("texrepeat", "1 1"),
                        "specular": str(d.get("specular", 0.25)),
                        "shininess": str(d.get("shininess", 0.25)),
                        "reflectance": str(d.get("reflectance", 0.05)),
                    },
                )
            else:
                attrs = {"name": name, "rgba": " ".join(str(v) for v in d["rgba"])}
                for k in ("specular", "shininess", "reflectance", "emission", "metallic", "roughness"):
                    if k in d:
                        attrs[k] = str(d[k])
                ET.SubElement(self.asset, "material", attrs)

    def write(self, path: Path, comment: str) -> None:
        root = self.assemble()
        root.insert(0, ET.Comment(comment))
        ET.indent(root, space="  ")
        path.write_text(ET.tostring(root, encoding="unicode") + "\n", encoding="utf-8")


COMMON_MATS = {
    "app_work_top": {
        "rgba": [0.82, 0.80, 0.75, 1],
        "texture": "textures/white_laminate/albedo.png",
        "texrepeat": "2 2",
        "specular": 0.28,
        "shininess": 0.25,
        "reflectance": 0.06,
    },
    "app_cabinet": {
        "rgba": [0.70, 0.56, 0.38, 1],
        "texture": "textures/fine_grained_wood/albedo.png",
        "texrepeat": "1.5 1.5",
        "specular": 0.22,
        "shininess": 0.22,
        "reflectance": 0.04,
    },
    "app_cabinet_dark": {
        "texture": "textures/plywood/albedo.png",
        "texrepeat": "1.5 1.5",
        "specular": 0.22,
        "shininess": 0.22,
        "reflectance": 0.04,
    },
    "app_metal": {
        "rgba": [0.62, 0.64, 0.66, 1],
        "texture": "textures/brushed_metal/albedo.png",
        "texrepeat": "2 2",
        "specular": 0.55,
        "shininess": 0.45,
        "reflectance": 0.16,
        "metallic": 0.8,
        "roughness": 0.32,
    },
    "app_metal_dark": {
        "rgba": [0.22, 0.23, 0.25, 1],
        "specular": 0.5,
        "shininess": 0.4,
        "reflectance": 0.08,
        "metallic": 0.5,
        "roughness": 0.42,
    },
    "app_black": {
        "rgba": [0.045, 0.047, 0.052, 1],
        "specular": 0.35,
        "shininess": 0.3,
        "metallic": 0.2,
        "roughness": 0.5,
    },
    "app_port_dark": {"rgba": [0.008, 0.008, 0.010, 1], "specular": 0.08, "shininess": 0.1},
    "app_gold": {"rgba": [0.86, 0.68, 0.24, 1], "specular": 0.65, "shininess": 0.5, "metallic": 0.9, "roughness": 0.28},
    "app_led_green": {"rgba": [0.10, 0.95, 0.25, 1], "emission": 0.85},
    "app_led_amber": {"rgba": [0.95, 0.62, 0.08, 1], "emission": 0.85},
    "app_led_red": {"rgba": [0.95, 0.10, 0.08, 1], "emission": 0.85},
    # Ethernet plug: saturated blue housing (distinct from the darker blue cable jacket) so
    # open-vocabulary perception (SAM 3.1 "blue ethernet plug"/"blue cable plug") can
    # separate the connector from the cable loop; black latch/boot + gold contacts.
    "app_plug_shell": {
        "rgba": [0.03, 0.28, 0.96, 1],
        "specular": 0.5,
        "shininess": 0.45,
        "metallic": 0.05,
        "roughness": 0.35,
    },
    "app_plug_blue": {"rgba": [0.05, 0.48, 1.0, 1], "specular": 0.45, "shininess": 0.4, "roughness": 0.32},
    "app_cable": {"rgba": [0.02, 0.16, 0.46, 1], "specular": 0.22, "shininess": 0.2},
    "app_sever_body": {
        "rgba": [0.17, 0.18, 0.20, 1],
        "specular": 0.45,
        "shininess": 0.38,
        "reflectance": 0.08,
        "metallic": 0.45,
        "roughness": 0.45,
    },
    "app_sever_face": {
        "rgba": [0.11, 0.12, 0.14, 1],
        "specular": 0.35,
        "shininess": 0.3,
        "metallic": 0.35,
        "roughness": 0.48,
    },
    "app_label": {"rgba": [0.93, 0.93, 0.91, 1], "specular": 0.2, "shininess": 0.2},
    "app_rubber": {"rgba": [0.025, 0.025, 0.028, 1], "roughness": 0.9},
    "app_esd": {
        "rgba": [1, 1, 1, 1],
        "texture": "textures/esd_mat_blue/albedo.png",
        "texrepeat": "3 3",
        "specular": 0.2,
        "shininess": 0.2,
        "reflectance": 0.04,
    },
    "app_hazard_yellow": {"rgba": [0.90, 0.72, 0.06, 1], "roughness": 0.6},
    "app_hazard_black": {"rgba": [0.04, 0.04, 0.04, 1], "roughness": 0.6},
    "app_bin_blue": {"rgba": [0.10, 0.30, 0.62, 1], "roughness": 0.55},
    "app_bin_red": {"rgba": [0.66, 0.10, 0.10, 1], "roughness": 0.55},
    "app_bin_yellow": {"rgba": [0.88, 0.68, 0.08, 1], "roughness": 0.55},
    "app_bin_green": {"rgba": [0.12, 0.46, 0.20, 1], "roughness": 0.55},
    "app_cardboard": {"rgba": [0.66, 0.50, 0.33, 1], "roughness": 0.85},
    "app_paper": {"rgba": [0.92, 0.92, 0.89, 1], "roughness": 0.7},
    "app_screen": {"rgba": [0.02, 0.03, 0.045, 1], "specular": 0.6, "shininess": 0.5, "reflectance": 0.22},
    "app_steel": {"rgba": [0.58, 0.61, 0.64, 1], "specular": 0.6, "shininess": 0.5, "metallic": 0.8, "roughness": 0.3},
    "app_copper": {
        "rgba": [0.74, 0.44, 0.20, 1],
        "specular": 0.6,
        "shininess": 0.45,
        "metallic": 0.8,
        "roughness": 0.32,
    },
    "app_fiber_yellow": {"rgba": [0.92, 0.78, 0.10, 1], "roughness": 0.5},
    "app_fiber_aqua": {"rgba": [0.12, 0.72, 0.72, 1], "roughness": 0.5},
    "app_cable_grey": {"rgba": [0.26, 0.28, 0.31, 1], "roughness": 0.75},
    "app_red": {"rgba": [0.86, 0.07, 0.05, 1], "specular": 0.35, "shininess": 0.35, "roughness": 0.4},
    "app_blue": {"rgba": [0.03, 0.40, 0.90, 1], "specular": 0.32, "shininess": 0.32, "roughness": 0.4},
    "app_yellow": {"rgba": [0.98, 0.70, 0.04, 1], "specular": 0.30, "shininess": 0.30, "roughness": 0.42},
    "app_zone_red": {"rgba": [0.86, 0.07, 0.05, 0.86], "specular": 0.15, "shininess": 0.2},
    "app_zone_blue": {"rgba": [0.03, 0.40, 0.90, 0.86], "specular": 0.15, "shininess": 0.2},
    "app_zone_yellow": {"rgba": [0.98, 0.70, 0.04, 0.86], "specular": 0.15, "shininess": 0.2},
}


def add_workbench_base(sc: "Scene", table_half_x: float, table_half_y: float, mat_top: str = "app_work_top") -> None:
    """Add visual cabinet/drawers/casters beneath the low task tabletop."""
    # Existing task_table body center is at z=0.085; top slab spans z 0.070..0.100.
    # Add a static visual tool-cart cabinet below world z=0.070 (direct worldbody
    # geoms so no physics/mass is added).
    wb = sc.wb
    cx, cy = 0.38, 0.0
    hx, hy = table_half_x - 0.02, table_half_y - 0.02
    # cabinet carcass and side panels
    wb.append(_box("app_cart_body", cx, cy, 0.043, hx * 2, hy * 2, 0.054, "app_cabinet"))
    wb.append(_box("app_cart_top_band", cx, cy, 0.0725, hx * 2 + 0.01, hy * 2 + 0.01, 0.006, "app_cabinet_dark"))
    wb.append(_box("app_cart_bottom", cx, cy, 0.015, hx * 2, hy * 2, 0.008, "app_cabinet_dark"))
    # drawers on the robot-facing side (world -X)
    x_front = cx - hx - 0.002
    n_drawers = 3
    for i in range(n_drawers):
        dz = 0.024 + (i + 0.5) * 0.016
        wb.append(_box(f"app_cart_drawer_{i}", x_front, cy, dz, 0.006, hy * 2 - 0.05, 0.013, "app_cabinet"))
        wb.append(
            _box(
                f"app_cart_drawer_line_{i}",
                x_front - 0.004,
                cy,
                dz - 0.007,
                0.003,
                hy * 2 - 0.06,
                0.002,
                "app_cabinet_dark",
            )
        )
        wb.append(_box(f"app_cart_handle_{i}", x_front - 0.012, cy, dz + 0.001, 0.008, 0.16, 0.007, "app_metal"))
    # casters
    for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1))):
        wb.append(
            _cyl(
                f"app_cart_caster_{i}",
                cx + sx * (hx - 0.045),
                cy + sy * (hy - 0.06),
                0.012,
                0.024,
                0.012,
                "app_rubber",
                axis="x",
            )
        )
        wb.append(
            _box(
                f"app_cart_caster_mount_{i}",
                cx + sx * (hx - 0.045),
                cy + sy * (hy - 0.06),
                0.023,
                0.030,
                0.036,
                0.010,
                "app_metal_dark",
            )
        )
    # tabletop edge trim & cable grommet
    wb.append(_box("app_cart_top_edge_l", cx - hx, cy, 0.091, 0.008, hy * 2 + 0.004, 0.034, "app_cabinet_dark"))
    wb.append(_box("app_cart_top_edge_r", cx + hx, cy, 0.091, 0.008, hy * 2 + 0.004, 0.034, "app_cabinet_dark"))
    wb.append(_box("app_cart_top_edge_a", cx, cy - hy, 0.091, hx * 2 + 0.004, 0.008, 0.034, "app_cabinet_dark"))
    wb.append(_box("app_cart_top_edge_b", cx, cy + hy, 0.091, hx * 2 + 0.004, 0.008, 0.034, "app_cabinet_dark"))
    wb.append(_cyl("app_cart_grommet", cx + hx - 0.10, cy - hy + 0.08, 0.1008, 0.022, 0.003, "app_black"))
    wb.append(_cyl("app_cart_grommet_inner", cx + hx - 0.10, cy - hy + 0.08, 0.1012, 0.014, 0.003, "app_port_dark"))


def add_robot_area_markings(sc: "Scene") -> None:
    """Hazard boundary tape and robot pedestal plate on the floor."""
    wb = sc.wb
    # robot mount plate under base (visual, sits above floor)
    wb.append(_box("app_robot_mount_plate", 0.0, 0.0, 0.006, 0.40, 0.40, 0.012, "app_metal_dark"))
    for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1))):
        wb.append(_cyl(f"app_robot_mount_bolt_{i}", sx * 0.16, sy * 0.16, 0.015, 0.012, 0.008, "app_metal"))
    # hazard tape border around workspace cell
    x0, x1, y0, y1 = -0.38, 0.82, -0.58, 0.58
    tape_w = 0.045
    for i, x in enumerate((x0 + (x1 - x0) * k / 12 for k in range(12))):
        col = "app_hazard_yellow" if i % 2 == 0 else "app_hazard_black"
        wb.append(_box(f"app_hazard_front_{i}", x + (x1 - x0) / 24, y0, 0.0025, (x1 - x0) / 12, tape_w, 0.004, col))
        wb.append(_box(f"app_hazard_back_{i}", x + (x1 - x0) / 24, y1, 0.0025, (x1 - x0) / 12, tape_w, 0.004, col))
    for i, y in enumerate((y0 + (y1 - y0) * k / 8 for k in range(8))):
        col = "app_hazard_yellow" if i % 2 else "app_hazard_black"
        wb.append(_box(f"app_hazard_left_{i}", x0, y + (y1 - y0) / 16, 0.0025, tape_w, (y1 - y0) / 8, 0.004, col))
        wb.append(_box(f"app_hazard_right_{i}", x1, y + (y1 - y0) / 16, 0.0025, tape_w, (y1 - y0) / 8, 0.004, col))


def add_wall_screen(sc: "Scene", x: float, y: float, z: float, yaw_deg: float = 0.0) -> None:
    """Wall-mounted status/safety display with frame and stand-off."""
    q = _qyaw(yaw_deg)
    wb = sc.wb
    wb.append(_box("app_screen_frame", x, y, z, 0.85, 0.04, 0.50, "app_black", quat=q))
    wb.append(_box("app_screen_glass", x, y - 0.023, z, 0.80, 0.006, 0.45, "app_screen", quat=q))
    wb.append(_box("app_screen_stand_arm", x, y, z - 0.30, 0.06, 0.06, 0.12, "app_metal_dark", quat=q))
    wb.append(_box("app_screen_stand_base", x, y, z - 0.80, 0.22, 0.14, 0.025, "app_metal_dark", quat=q))
    wb.append(_box("app_screen_footer", x, y - 0.02, z - 0.15, 0.72, 0.004, 0.08, "app_metal_dark", quat=q))


def add_storage_shelf(
    sc: "Scene",
    x: float,
    y: float,
    z_base: float,
    yaw_deg: float,
    width: float,
    depth: float,
    height: float,
    items: list[tuple[str, float, float, float, str]],
) -> None:
    """Open steel shelving unit with shelves and supplied item definitions."""
    q = _qyaw(yaw_deg)
    wb = sc.wb
    pref = f"app_shelf_{int(round(abs(x) * 100))}_{int(round(abs(y) * 100))}_{int(round(abs(z_base) * 100))}_{int(round(width * 100))}"
    ca, sa = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))

    def P(lx: float, ly: float, lz: float) -> tuple[float, float, float]:
        return x + lx * ca - ly * sa, y + lx * sa + ly * ca, z_base + lz

    for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1))):
        px, py, pz = P(sx * (width / 2 - 0.02), sy * (depth / 2 - 0.02), height / 2)
        wb.append(_box(f"{pref}_post_{i}", px, py, pz, 0.035, 0.035, height, "app_metal_dark", quat=q))
    n_shelves = max(2, int(height / 0.42))
    for si in range(n_shelves):
        sz = 0.09 + si * (height - 0.14) / max(1, n_shelves - 1)
        px, py, pz = P(0, 0, sz)
        wb.append(_box(f"{pref}_board_{si}", px, py, pz, width, depth, 0.022, "app_metal", quat=q))
        px2, py2, pz2 = P(0, -depth / 2 + 0.012, sz + 0.025)
        wb.append(_box(f"{pref}_lip_{si}", px2, py2, pz2, width, 0.016, 0.038, "app_metal_dark", quat=q))
    for sx in (-1, 1):
        px, py, pz = P(sx * (width / 2 - 0.02), 0, height / 2)
        wb.append(_box(f"{pref}_brace_{sx}", px, py, pz, 0.018, depth, 0.030, "app_metal_dark", quat=q))
    for idx, (mat, lx, ly, lz, kind) in enumerate(items):
        px, py, pz = P(lx, ly, lz)
        if kind == "bin":
            wb.append(_box(f"{pref}_bin_{idx}", px, py, pz + 0.075, 0.22, 0.17, 0.15, mat, quat=q))
            wb.append(_box(f"{pref}_bin_rim_{idx}", px, py, pz + 0.153, 0.225, 0.175, 0.014, "app_metal_dark", quat=q))
            wb.append(_box(f"{pref}_bin_label_{idx}", px, py, pz + 0.085, 0.11, 0.175, 0.045, "app_label", quat=q))
        elif kind == "box":
            wb.append(_box(f"{pref}_box_{idx}", px, py, pz + 0.095, 0.25, 0.19, 0.17, mat, quat=q))
            wb.append(_box(f"{pref}_box_tape_{idx}", px, py, pz + 0.183, 0.24, 0.045, 0.004, "app_label", quat=q))
        elif kind == "binder":
            wb.append(_box(f"{pref}_binder_{idx}", px, py, pz + 0.13, 0.075, 0.22, 0.25, mat, quat=q))
            wb.append(_box(f"{pref}_binder_label_{idx}", px, py, pz + 0.17, 0.077, 0.11, 0.045, "app_label", quat=q))
        elif kind == "printer":
            wb.append(_box(f"{pref}_printer_body_{idx}", px, py, pz + 0.075, 0.34, 0.27, 0.14, mat, quat=q))
            wb.append(
                _box(f"{pref}_printer_top_{idx}", px, py, pz + 0.148, 0.30, 0.23, 0.012, "app_metal_dark", quat=q)
            )
            wb.append(
                _box(f"{pref}_printer_tray_{idx}", px, py - 0.13, pz + 0.060, 0.22, 0.020, 0.025, "app_metal", quat=q)
            )
        elif kind == "tower":
            wb.append(_box(f"{pref}_tower_{idx}", px, py, pz + 0.19, 0.18, 0.36, 0.36, mat, quat=q))
            for k in range(4):
                wb.append(
                    _box(
                        f"{pref}_tower_bay_{idx}_{k}",
                        px,
                        py - 0.183,
                        pz + 0.08 + k * 0.06,
                        0.15,
                        0.005,
                        0.035,
                        "app_metal_dark",
                        quat=q,
                    )
                )
            wb.append(
                _box(
                    f"{pref}_tower_led_{idx}",
                    px + 0.07,
                    py - 0.187,
                    pz + 0.34,
                    0.012,
                    0.004,
                    0.008,
                    "app_led_green",
                    quat=q,
                )
            )


# ---------------------------------------------------------------------------
# Connector scene detailed server + plug
# ---------------------------------------------------------------------------


def add_rj45_on_x_face(
    wb: list[ET.Element], name: str, x_face: float, y: float, z: float, yaw_sign: float = -1.0
) -> None:
    """Detailed RJ45 jack opening on an X-normal face (default faces -X)."""
    # opening width along y, height along z; outward normal -X (yaw_sign=-1)
    w, h = 0.026, 0.017
    d = yaw_sign
    face_x = x_face + d * 0.001
    # metal bezel frame
    for i, (dy, dz, sy, sz) in enumerate(
        (
            (0, h / 2 + 0.0014, w + 0.004, 0.0018),
            (0, -h / 2 - 0.0014, w + 0.004, 0.0018),
            (-w / 2 - 0.0014, 0, 0.0018, h),
            (w / 2 + 0.0014, 0, 0.0018, h),
        )
    ):
        wb.append(_box(f"{name}_bezel_{i}", face_x + d * 0.001, y + dy, z + dz, 0.0025, sy, sz, "app_steel"))
    # cavity recessed along +X from face (inward = -d)
    inward = -d
    back_x = face_x + inward * 0.014
    wb.append(_box(f"{name}_cavity_back", back_x, y, z, 0.0012, w, h, "app_port_dark"))
    for i, (dy, dz, sy, sz) in enumerate(
        ((0, h / 2, w, 0.0014), (0, -h / 2, w, 0.0014), (-w / 2, 0, 0.0014, h), (w / 2, 0, 0.0014, h))
    ):
        wb.append(_box(f"{name}_cavity_wall_{i}", face_x + inward * 0.007, y + dy, z + dz, 0.014, sy, sz, "app_black"))
    # eight gold pins near the cavity floor/lower edge
    pin_span = w * 0.78
    for i in range(8):
        py = y - pin_span / 2 + pin_span * (i + 0.5) / 8.0
        wb.append(
            _box(f"{name}_pin_{i}", face_x + inward * 0.0045, py, z - h * 0.16, 0.008, 0.0011, 0.0016, "app_gold")
        )
    # latch keyway and shield tabs
    wb.append(
        _box(
            f"{name}_latch_notch",
            face_x + inward * 0.0015,
            y,
            z + h * 0.36,
            0.0024,
            w * 0.34,
            h * 0.18,
            "app_port_dark",
        )
    )
    for sgn in (-1, 1):
        wb.append(
            _box(
                f"{name}_shield_tab_{sgn}",
                face_x + inward * 0.0025,
                y + sgn * w * 0.32,
                z + h * 0.10,
                0.0020,
                w * 0.17,
                h * 0.22,
                "app_metal",
            )
        )
    # port number label and LEDs
    wb.append(_box(f"{name}_label", face_x + d * 0.0012, y, z - h / 2 - 0.008, 0.0012, w * 0.65, 0.006, "app_label"))
    for sgn, mat in ((-1, "app_led_green"), (1, "app_led_amber")):
        wb.append(
            _box(
                f"{name}_led_ring_{sgn}",
                face_x + d * 0.0012,
                y + sgn * w * 0.34,
                z + h / 2 + 0.005,
                0.0015,
                0.0050,
                0.0042,
                "app_black",
            )
        )
        wb.append(
            _box(
                f"{name}_led_{sgn}",
                face_x + d * 0.0018,
                y + sgn * w * 0.34,
                z + h / 2 + 0.005,
                0.0016,
                0.0034,
                0.0028,
                mat,
            )
        )


def build_connector_objects(sc: "Scene") -> None:
    """Add detailed server chassis and blue Ethernet plug (physically open RJ45 ports)."""
    wb = sc.wb
    # --- server static body (same pose/location as original scene)
    server = ET.SubElement(wb, "body", {"name": "server", "pos": "0.50 -0.04 0.10"})

    def col_box(
        name: str, cx: float, cy: float, cz: float, hx: float, hy: float, hz: float, mat: str = "app_sever_body"
    ) -> ET.Element:
        """Hidden collision box (half extents) in the server's local frame."""
        return ET.Element(
            "geom",
            {
                "name": name,
                "type": "box",
                "pos": f"{cx:g} {cy:g} {cz:g}",
                "size": f"{hx:g} {hy:g} {hz:g}",
                "material": mat,
                "group": "3",
                "contype": "1",
                "conaffinity": "1",
                "friction": "0.8 0.02 0.002",
                "solref": "0.002 1",
                "solimp": "0.99 0.995 0.0005",
            },
        )

    face_x = 0.001
    port_ys = [-0.13, -0.07, -0.01, 0.05]
    port_z = 0.110
    pw, ph = 0.026, 0.018  # port opening width (Y) x height (Z) in metres
    port_depth_back_x = 0.014  # collision tunnel floor/back plane

    # Physics: compound chassis with a protruding self-centring funnel and a
    # snug RJ45 retention tunnel right at the front face.  The funnel guides a
    # misaligned plug nose in; the 16.8x11.6 mm tunnel around the 16x11 mm nose
    # gives a tight friction/latch-like fit so the inserted plug stays seated.
    tun_pw, tun_ph = 0.0184, 0.0134  # retention tunnel cross-section (Y x Z)
    fun_w0, fun_h0 = 0.044, 0.034  # funnel outer mouth (in front of face)
    fun_w1, fun_h1 = 0.0215, 0.0185  # funnel throat at front face (fits plug body)
    funnel_back_x = -0.005  # funnel mouth converges at front face
    funnel_front_x = -0.017  # outer funnel mouth (12 mm long)
    tunnel_x0 = -0.005  # snug tunnel starts at front face
    tunnel_x1 = port_depth_back_x  # 0.014 (19 mm deep)

    def col_box_rot(
        name: str,
        cx: float,
        cy: float,
        cz: float,
        hx: float,
        hy: float,
        hz: float,
        *,
        quat: str | None = None,
        mat: str = "app_metal",
        friction: str = "0.7 0.02 0.002",
    ) -> ET.Element:
        attrs = {
            "name": name,
            "type": "box",
            "pos": f"{cx:g} {cy:g} {cz:g}",
            "size": f"{hx:g} {hy:g} {hz:g}",
            "material": mat,
            "group": "3",
            "contype": "1",
            "conaffinity": "1",
            "friction": friction,
            "solref": "0.002 1",
            "solimp": "0.99 0.995 0.0005",
        }
        if quat:
            attrs["quat"] = quat
        return ET.Element("geom", attrs)

    # Back chassis behind the port cavities
    server.append(col_box("server_body_col_back", 0.047, 0.0, 0.085, 0.033, 0.160, 0.085))
    # Full front slab with snug tunnels for all ports (x = -0.005 .. 0.014)
    slab_cx = (tunnel_x0 + tunnel_x1) / 2.0
    slab_hx = (tunnel_x1 - tunnel_x0) / 2.0
    row_lo = port_z - tun_ph / 2.0
    row_hi = port_z + tun_ph / 2.0
    server.append(
        col_box("server_body_col_top", slab_cx, 0.0, (row_hi + 0.170) / 2.0, slab_hx, 0.160, (0.170 - row_hi) / 2.0)
    )
    server.append(col_box("server_body_col_bottom", slab_cx, 0.0, row_lo / 2.0, slab_hx, 0.160, row_lo / 2.0))
    edges = [(-0.160, port_ys[0] - tun_pw / 2)]
    for a, b in zip(port_ys[:-1], port_ys[1:]):
        edges.append((a + tun_pw / 2, b - tun_pw / 2))
    edges.append((port_ys[-1] + tun_pw / 2, 0.160))
    for idx, (ya, yb) in enumerate(edges):
        if yb - ya > 1e-5:
            server.append(
                col_box(
                    f"server_body_col_div_{idx}",
                    slab_cx,
                    (ya + yb) / 2.0,
                    port_z,
                    slab_hx,
                    (yb - ya) / 2.0,
                    tun_ph / 2.0,
                )
            )
    # Protruding funnel guide rails (x = funnel_front_x .. funnel_back_x)
    flen = math.hypot(funnel_back_x - funnel_front_x, (fun_h0 - fun_h1) / 2.0)
    fang = math.atan2((fun_h0 - fun_h1) / 2.0, funnel_back_x - funnel_front_x)
    flen_w = math.hypot(funnel_back_x - funnel_front_x, (fun_w0 - fun_w1) / 2.0)
    fang_w = math.atan2((fun_w0 - fun_w1) / 2.0, funnel_back_x - funnel_front_x)
    fmx = (funnel_front_x + funnel_back_x) / 2.0
    for i, py in enumerate(port_ys):
        for sgn, ang, zmid in (
            (1, fang, port_z + (fun_h0 + fun_h1) / 4.0),
            (-1, -fang, port_z - (fun_h0 + fun_h1) / 4.0),
        ):
            q = (math.cos(ang / 2), 0.0, math.sin(ang / 2), 0.0)
            lz = (math.sin(ang), 0.0, math.cos(ang))
            outward = 1.0 if sgn > 0 else -1.0
            cx = fmx + outward * 0.001 * lz[0]
            cz = zmid + outward * 0.001 * lz[2]
            server.append(
                col_box_rot(
                    f"server_port_{i}_funnel_{'t' if sgn > 0 else 'b'}",
                    cx,
                    py,
                    cz,
                    flen / 2.0,
                    fun_w0 / 2.0,
                    0.001,
                    quat=f"{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}",
                )
            )
        for sgn, ang, ymid in ((1, -fang_w, py + (fun_w0 + fun_w1) / 4.0), (-1, fang_w, py - (fun_w0 + fun_w1) / 4.0)):
            q = (math.cos(ang / 2), 0.0, 0.0, math.sin(ang / 2))
            ly = (-math.sin(ang), math.cos(ang), 0.0)
            outward = 1.0 if sgn > 0 else -1.0
            cx = fmx + outward * 0.001 * ly[0]
            cy = ymid + outward * 0.001 * ly[1]
            server.append(
                col_box_rot(
                    f"server_port_{i}_funnel_{'r' if sgn > 0 else 'l'}",
                    cx,
                    cy,
                    port_z,
                    flen_w / 2.0,
                    0.001,
                    fun_h0 / 2.0,
                    quat=f"{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}",
                )
            )

    # Visual detailed chassis shell
    server.append(_box("server_top_panel", 0.040, 0, 0.171, 0.078, 0.316, 0.006, "app_sever_body"))
    server.append(_box("server_bottom_panel", 0.040, 0, 0.003, 0.078, 0.316, 0.006, "app_sever_body"))
    server.append(_box("server_side_panel_l", 0.040, 0.158, 0.087, 0.078, 0.006, 0.168, "app_sever_face"))
    server.append(_box("server_side_panel_r", 0.040, -0.158, 0.087, 0.078, 0.006, 0.168, "app_sever_face"))
    server.append(_box("server_rear_panel", 0.079, 0, 0.087, 0.006, 0.310, 0.160, "app_sever_body"))
    # Front panel strips around the real port openings (faces world -X)
    server.append(
        _box(
            "server_face_top",
            face_x,
            0.0,
            (row_hi + 0.170 + 0.003) / 2.0,
            0.006,
            0.312,
            max(0.002, 0.170 + 0.003 - row_hi),
            "app_sever_face",
        )
    )
    server.append(
        _box(
            "server_face_bottom",
            face_x,
            0.0,
            (row_lo - 0.003) / 2.0,
            0.006,
            0.312,
            max(0.002, row_lo - 0.003),
            "app_sever_face",
        )
    )
    row_specs = [(-0.156, -0.143), (-0.117, -0.083), (-0.057, -0.023), (0.003, 0.037), (0.063, 0.103)]
    for idx, (ya, yb) in enumerate(row_specs):
        server.append(
            _box(f"server_face_bridge_{idx}", face_x, (ya + yb) / 2.0, port_z, 0.006, yb - ya, ph, "app_sever_face")
        )
    server.append(_box("server_face_left_end", face_x, -0.1505, port_z, 0.006, 0.011, 0.062, "app_sever_face"))
    server.append(_box("server_face_right_end", face_x, 0.1315, port_z, 0.006, 0.057, 0.062, "app_sever_face"))
    # Port bezels/cavities/pins + distinctly dark recessed openings
    for i, py in enumerate(port_ys):
        pfx = f"server_port_{i}"
        server.append(
            _box(
                f"{pfx}_bezel_top",
                face_x - 0.0045,
                py,
                port_z + ph / 2 + 0.0018,
                0.003,
                pw + 0.006,
                0.0022,
                "app_steel",
            )
        )
        server.append(
            _box(
                f"{pfx}_bezel_bot",
                face_x - 0.0045,
                py,
                port_z - ph / 2 - 0.0018,
                0.003,
                pw + 0.006,
                0.0022,
                "app_steel",
            )
        )
        server.append(
            _box(
                f"{pfx}_bezel_l", face_x - 0.0045, py - pw / 2 - 0.0018, port_z, 0.003, 0.0022, ph + 0.0022, "app_steel"
            )
        )
        server.append(
            _box(
                f"{pfx}_bezel_r", face_x - 0.0045, py + pw / 2 + 0.0018, port_z, 0.003, 0.0022, ph + 0.0022, "app_steel"
            )
        )
        # Dark cavity (visual recess ~7 mm; hidden collision tunnel continues
        # deeper for physical insertion).  Keeping the visual dark back wall
        # close to the bezel prevents perspective/depth bias in SAM 3.1 centroid
        # estimates (the front-facing camera then localizes the port centre to
        # sub-millimetre accuracy instead of pulling it down toward deeper rays).
        server.append(
            _box(f"{pfx}_cavity_back", face_x + 0.0045, py, port_z, 0.0014, pw - 0.001, ph - 0.001, "app_port_dark")
        )
        for k, (dy, dz, sy, sz) in enumerate(
            ((0, ph / 2, pw, 0.0014), (0, -ph / 2, pw, 0.0014), (-pw / 2, 0, 0.0014, ph), (pw / 2, 0, 0.0014, ph))
        ):
            server.append(_box(f"{pfx}_cav_wall_{k}", face_x + 0.002, py + dy, port_z + dz, 0.004, sy, sz, "app_black"))
        # eight gold contacts along the cavity lower edge
        for k in range(8):
            ppy = py - pw * 0.36 + pw * 0.72 * (k + 0.5) / 8.0
            server.append(
                _box(f"{pfx}_pin_{k}", face_x + 0.0055, ppy, port_z - ph * 0.30, 0.006, 0.0011, 0.0015, "app_gold")
            )
        # latch notch and shield tabs
        server.append(
            _box(
                f"{pfx}_latch_notch",
                face_x + 0.0035,
                py,
                port_z + ph * 0.36,
                0.0020,
                pw * 0.34,
                ph * 0.16,
                "app_port_dark",
            )
        )
        for sgn in (-1, 1):
            server.append(
                _box(
                    f"{pfx}_shield_tab_{sgn}",
                    face_x + 0.0045,
                    py + sgn * pw * 0.31,
                    port_z + ph * 0.08,
                    0.0020,
                    pw * 0.16,
                    ph * 0.20,
                    "app_metal",
                )
            )
        # indicator LEDs above each port
        # Small status LEDs sit at the top corners on steel rings (no dark blob
        # that would bias a segmentation mask's vertical centroid away from the
        # port opening).  Port number labels are omitted/no longer dark blobs.
        server.append(
            _box(
                f"{pfx}_led_ring_g",
                face_x - 0.004,
                py - pw * 0.30,
                port_z + ph / 2 + 0.0045,
                0.002,
                0.0045,
                0.0035,
                "app_steel",
            )
        )
        server.append(
            _box(
                f"{pfx}_led_g",
                face_x - 0.0052,
                py - pw * 0.30,
                port_z + ph / 2 + 0.0045,
                0.0016,
                0.0032,
                0.0024,
                "app_led_green",
            )
        )
        server.append(
            _box(
                f"{pfx}_led_ring_a",
                face_x - 0.004,
                py + pw * 0.30,
                port_z + ph / 2 + 0.0045,
                0.002,
                0.0045,
                0.0035,
                "app_steel",
            )
        )
        server.append(
            _box(
                f"{pfx}_led_a",
                face_x - 0.0052,
                py + pw * 0.30,
                port_z + ph / 2 + 0.0045,
                0.0016,
                0.0032,
                0.0024,
                "app_led_amber",
            )
        )
    # front panel other features
    server.append(_box("server_status_strip", face_x - 0.0035, 0.0, 0.146, 0.002, 0.26, 0.008, "app_black"))
    for i in range(7):
        server.append(
            _box(
                f"server_status_led_{i}",
                face_x - 0.0048,
                -0.11 + i * 0.036,
                0.146,
                0.0016,
                0.006,
                0.004,
                "app_led_green" if i % 3 else "app_led_amber",
            )
        )
    server.append(_cyl("server_power_button", face_x - 0.0045, 0.138, 0.128, 0.010, 0.004, "app_metal_dark", axis="x"))
    server.append(_cyl("server_power_led", face_x - 0.006, 0.125, 0.128, 0.0035, 0.002, "app_led_green", axis="x"))
    server.append(_box("server_badge", face_x - 0.004, 0.138, 0.108, 0.002, 0.020, 0.008, "app_metal_dark"))
    server.append(_box("server_model_text", face_x - 0.004, 0.0, 0.150, 0.002, 0.10, 0.007, "app_metal_dark"))
    # front drive bays below ports
    for i, (dy, w) in enumerate(((-0.105, 0.068), (-0.030, 0.068), (0.045, 0.068))):
        server.append(_box(f"server_drive_bay_{i}", face_x - 0.004, dy, 0.033, 0.006, w, 0.040, "app_metal_dark"))
        server.append(
            _box(f"server_drive_latch_{i}", face_x - 0.008, dy + w * 0.32, 0.033, 0.006, 0.010, 0.032, "app_steel")
        )
        server.append(
            _box(f"server_drive_led_{i}", face_x - 0.008, dy - w * 0.36, 0.040, 0.003, 0.004, 0.003, "app_led_green")
        )
        for k in range(4):
            server.append(
                _box(
                    f"server_drive_vent_{i}_{k}",
                    face_x - 0.0075,
                    dy,
                    0.023 + k * 0.006,
                    0.002,
                    w * 0.72,
                    0.0022,
                    "app_port_dark",
                )
            )
    # top ventilation grille slots and side rails
    for i in range(11):
        server.append(
            _box(f"server_top_vent_{i}", 0.040, -0.115 + i * 0.022, 0.1745, 0.058, 0.009, 0.0018, "app_port_dark")
        )
    for sy in (-1, 1):
        server.append(_box(f"server_rail_{sy}", 0.042, sy * 0.158, 0.155, 0.072, 0.008, 0.014, "app_steel"))
    # rubber feet
    for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1))):
        server.append(_cyl(f"server_foot_{i}", 0.040 + sx * 0.025, sy * 0.13, 0.0, 0.012, 0.006, "app_rubber"))
    # rear fan grille ring
    server.append(_cyl("server_rear_fan_ring", 0.083, 0.03, 0.10, 0.045, 0.004, "app_black", axis="x"))
    server.append(_cyl("server_rear_fan_hub", 0.084, 0.03, 0.10, 0.012, 0.006, "app_metal_dark", axis="x"))

    # --- detailed blue Ethernet plug + cable (same body pose / freejoint)
    # Plug lies on the ESD mat with its RJ45 nose pointing +X toward the server
    # panel (yaw 180 deg).  This keeps a natural parallel-jaw grasp from the robot
    # side (fingers close across the plug width) and lets the 6-DoF arm carry the
    # plug straight into a port without an infeasible wrist reorientation.
    plug = ET.SubElement(
        wb,
        "body",
        {
            "name": "ethernet_plug",
            "pos": "0.30 -0.16 0.112",
            "quat": "0 0 0 1",
        },
    )
    ET.SubElement(plug, "freejoint", {"name": "ethernet_plug_freejoint"})
    # Explicit estimated inertial centred on the connector body.  The cable is
    # modelled as a rigid attachment for collision/visual continuity, but its
    # mass/COM must not act like a long cantilever (a real flexible patch cable
    # rests on the bench instead of hanging as a rigid lever from the plug).
    ET.SubElement(
        plug,
        "inertial",
        {
            "pos": "0.004 0 0",
            "mass": "0.025",
            "diaginertia": "1.5e-6 2.0e-6 2.0e-6",
        },
    )

    def plug_col(name: str, cx: float, cz: float, hx: float, hy: float, hz: float, mass: float) -> ET.Element:
        return ET.Element(
            "geom",
            {
                "name": name,
                "type": "box",
                "pos": f"{cx:g} 0 {cz:g}",
                "size": f"{hx:g} {hy:g} {hz:g}",
                "material": "app_plug_shell",
                "mass": f"{mass:g}",
                "friction": "2.0 0.05 0.01",
                "solref": "0.002 1",
                "solimp": "0.99 0.995 0.0005",
                "group": "3",
                "contype": "1",
                "conaffinity": "1",
            },
        )

    # Split compound collider: body (never enters the jack) + 14 mm nose that fits
    # through the 26x18 mm port opening with clearance, total mass 0.02 kg.
    plug.append(plug_col("plug_body_col", 0.004, 0.0, 0.012, 0.0095, 0.0080, 0.016))
    plug.append(plug_col("plug_tip_col", -0.015, 0.0, 0.007, 0.0080, 0.0055, 0.004))

    # Visual detailed blue connector head: vivid blue shell/nose, black latch and
    # strain-relief boot, gold contacts, steel shield lip.
    plug.append(_box("plug_body_visual_a", 0.004, 0.0, 0.0, 0.024, 0.019, 0.016, "app_plug_shell"))
    plug.append(_box("plug_body_top_stripe", 0.002, 0.0, 0.0082, 0.014, 0.010, 0.0009, "app_plug_blue"))
    plug.append(_box("plug_tip", -0.015, 0.0, 0.0, 0.014, 0.016, 0.011, "app_plug_blue"))
    plug.append(_box("plug_shield_lip", -0.0220, 0.0, 0.0, 0.0012, 0.016, 0.011, "app_steel"))
    for i in range(8):
        py = -0.0060 + i * 0.012 / 7.0
        plug.append(_box(f"plug_contact_{i}", -0.0195, py, 0.0052, 0.0040, 0.0011, 0.0008, "app_gold"))
        plug.append(_box(f"plug_contact_groove_{i}", -0.0175, py, 0.0057, 0.0035, 0.0005, 0.0006, "app_port_dark"))
    plug.append(_box("plug_latch_arm", -0.001, 0.0, 0.0092, 0.020, 0.008, 0.0022, "app_rubber"))
    plug.append(_box("plug_latch_hook", -0.011, 0.0, 0.0090, 0.005, 0.010, 0.0030, "app_rubber"))
    plug.append(_box("plug_latch_hinge", 0.010, 0.0, 0.0075, 0.005, 0.010, 0.004, "app_rubber"))
    plug.append(_box("plug_boot", 0.024, 0.0, 0.0, 0.016, 0.015, 0.013, "app_rubber"))
    for i in range(4):
        plug.append(
            _cyl(f"plug_boot_rib_{i}", 0.026 + i * 0.004, 0, 0.0, 0.0080 - i * 0.0006, 0.0035, "app_rubber", axis="x")
        )
    # Cable collision segments curve away to the right side of the bench (world
    # -Y after the 180 deg plug yaw), leaving the straight robot->plug->port path clear.
    plug.append(
        ET.Element(
            "geom",
            {
                "name": "cable_seg_1",
                "type": "capsule",
                "fromto": "0.036 0 0 0.12 0.11 -0.006",
                "size": "0.0035",
                "material": "app_cable",
                "mass": "0.002",
                "friction": "1.5 0.05 0.01",
            },
        )
    )
    plug.append(
        ET.Element(
            "geom",
            {
                "name": "cable_seg_2",
                "type": "capsule",
                "fromto": "0.12 0.11 -0.006 0.16 0.16 -0.006",
                "size": "0.0035",
                "material": "app_cable",
                "mass": "0.002",
                "friction": "1.5 0.05 0.01",
            },
        )
    )
    for i, (cx, cy) in enumerate(((0.052, 0.022), (0.078, 0.055), (0.104, 0.088), (0.134, 0.134), (0.146, 0.150))):
        plug.append(
            _box(
                f"cable_jacket_band_{i}", cx, cy, -0.006, 0.010, 0.007, 0.007, "app_plug_blue" if i % 2 else "app_cable"
            )
        )


# ---------------------------------------------------------------------------
# Scene builders
# ---------------------------------------------------------------------------


def make_room(
    style: str, seed: int, room_id: str, *, width: float, depth: float, height: float, overrides: dict
) -> dict:
    rp = R.sample_room_params(
        style,
        seed,
        room_id,
        overrides={
            "dimensions_m": {"width": width, "depth": depth, "height": height},
            **overrides,
        },
    )
    # Ensure sampled openings fit inside the requested room dimensions
    for kind in ("door", "window"):
        op = rp.get(kind)
        if not op:
            continue
        wall = op["wall"]
        wl = width if wall in ("front", "back") else depth
        maxoff = max(0.0, wl / 2.0 - float(op["width_m"]) / 2.0 - 0.25)
        op["offset_m"] = round(max(-maxoff, min(maxoff, float(op.get("offset_m", 0.0)))), 3)
    rp["_table_pos"] = (0.38, 0.0, 0.10)
    return rp


def add_camera_overhead(sc: "Scene", fovy: float = 50.0, z: float = 0.82) -> None:
    sc.wb.append(
        ET.Element(
            "camera",
            {
                "name": "overhead_rgb",
                "mode": "fixed",
                "pos": f"0.34 0 {z:g}",
                "xyaxes": "1 0 0 0 1 0",
                "fovy": f"{fovy:g}",
            },
        )
    )


def add_task_table(sc: "Scene", mat: str = "app_work_top") -> None:
    wb = sc.wb
    body = ET.SubElement(wb, "body", {"name": "task_table", "pos": "0.38 0 0.085"})
    body.append(
        ET.Element(
            "geom",
            {
                "name": "task_table_geom",
                "type": "box",
                "size": "0.25 0.45 0.015",
                "material": mat,
                "friction": "1.8 0.02 0.002",
                "solref": "0.003 1",
                "solimp": "0.98 0.995 0.0005",
            },
        )
    )


def _dynamic_box(
    wb: ET.Element, name: str, pos: str, size: str, mat: str, mass: str, half: str = "0.0225 0.0225 0.0225"
) -> ET.Element:
    body = ET.SubElement(wb, "body", {"name": name, "pos": pos})
    ET.SubElement(body, "freejoint", {"name": f"{name}_freejoint"})
    body.append(
        ET.Element(
            "geom",
            {
                "name": f"{name}_geom",
                "type": "box",
                "size": size,
                "material": mat,
                "mass": mass,
                "friction": "3.5 0.08 0.01",
                "solref": "0.002 1",
                "solimp": "0.99 0.995 0.0005",
            },
        )
    )
    return body


def add_pick_place_objects(sc: "Scene") -> None:
    wb = sc.wb
    add_camera_overhead(sc, 50.0, 0.82)
    add_task_table(sc)
    # open-top green bin (static) — exact original geometry/pose
    bin_body = ET.SubElement(wb, "body", {"name": "bin", "pos": "0.47 0.22 0.10"})
    for name, pos, size in (
        ("bin_floor", "0 0 0.005", "0.065 0.085 0.005"),
        ("bin_wall_n", "0 0.085 0.035", "0.065 0.004 0.035"),
        ("bin_wall_s", "0 -0.085 0.035", "0.065 0.004 0.035"),
        ("bin_wall_e", "0.065 0 0.035", "0.004 0.085 0.035"),
        ("bin_wall_w", "-0.065 0 0.035", "0.004 0.085 0.035"),
    ):
        bin_body.append(
            ET.Element(
                "geom",
                {
                    "name": name,
                    "type": "box",
                    "pos": pos,
                    "size": size,
                    "material": "app_bin_green",
                    "friction": "1.5 0.02 0.002" if name == "bin_floor" else "0.8 0.02 0.002",
                },
            )
        )
    _dynamic_box(wb, "red_cube", "0.27 -0.22 0.1225", "0.0225 0.0225 0.0225", "app_red", "0.045")
    _dynamic_box(wb, "blue_block", "0.35 0.00 0.119", "0.026 0.016 0.019", "app_blue", "0.050")
    body = ET.SubElement(wb, "body", {"name": "yellow_cylinder", "pos": "0.30 -0.08 0.126"})
    ET.SubElement(body, "freejoint", {"name": "yellow_cylinder_freejoint"})
    body.append(
        ET.Element(
            "geom",
            {
                "name": "yellow_cylinder_geom",
                "type": "cylinder",
                "size": "0.020 0.026",
                "material": "app_yellow",
                "mass": "0.042",
                "friction": "3.5 0.08 0.01",
                "solref": "0.002 1",
                "solimp": "0.99 0.995 0.0005",
            },
        )
    )


def add_sorting_objects(sc: "Scene") -> None:
    wb = sc.wb
    add_camera_overhead(sc, 58.0, 0.88)
    add_task_table(sc)
    # painted target zones (thin non-colliding boxes on tabletop)
    for zname, mat, cy in (
        ("red", "app_zone_red", -0.160),
        ("blue", "app_zone_blue", 0.000),
        ("yellow", "app_zone_yellow", 0.160),
    ):
        for side, pos, size in (
            ("n", f"0.49 {cy - 0.040} 0.1015", "0.040 0.003 0.001"),
            ("s", f"0.49 {cy + 0.040} 0.1015", "0.040 0.003 0.001"),
            ("e", f"0.530 {cy} 0.1015", "0.003 0.040 0.001"),
            ("w", f"0.450 {cy} 0.1015", "0.003 0.040 0.001"),
        ):
            wb.append(
                ET.Element(
                    "geom",
                    {
                        "name": f"{zname}_zone_{side}",
                        "type": "box",
                        "pos": pos,
                        "size": size,
                        "material": mat,
                        "contype": "0",
                        "conaffinity": "0",
                    },
                )
            )
    _dynamic_box(wb, "red_cube", "0.24 -0.30 0.1225", "0.0225 0.0225 0.0225", "app_red", "0.045")
    _dynamic_box(wb, "blue_block", "0.34 0.06 0.119", "0.026 0.016 0.019", "app_blue", "0.050")
    body = ET.SubElement(wb, "body", {"name": "yellow_cylinder", "pos": "0.33 -0.20 0.126"})
    ET.SubElement(body, "freejoint", {"name": "yellow_cylinder_freejoint"})
    body.append(
        ET.Element(
            "geom",
            {
                "name": "yellow_cylinder_geom",
                "type": "cylinder",
                "size": "0.020 0.026",
                "material": "app_yellow",
                "mass": "0.042",
                "friction": "3.5 0.08 0.01",
                "solref": "0.002 1",
                "solimp": "0.99 0.995 0.0005",
            },
        )
    )


def build_pick_place() -> None:
    room = make_room(
        "lab_room",
        8101,
        "room_pick_place",
        width=5.0,
        depth=4.4,
        height=2.9,
        overrides={
            "wall_material": "wall_offwhite",
            "floor_material": "floor_wood",
            "ceiling_material": "ceiling_white",
            "lighting": "office_daylight",
            "door": {
                "wall": "front",
                "offset_m": -1.45,
                "width_m": 0.92,
                "height_m": 2.06,
                "sill_m": 0.0,
                "material": "door_white",
            },
            "window": {"wall": "back", "offset_m": 0.75, "width_m": 1.55, "height_m": 1.25, "sill_m": 0.88},
            "whiteboard": True,
        },
    )
    sc = Scene("rebot_rs_pick_place_scene", room, 8101)
    sc.assemble()
    sc.add_materials(COMMON_MATS)
    wb = sc.wb
    add_robot_area_markings(sc)
    add_workbench_base(sc, 0.25, 0.45)
    # safety poster / wall screen near the workcell
    add_wall_screen(sc, -2.38, 0.55, 1.50, yaw_deg=90.0)
    # rolling tool cart / parts storage on the side wall
    add_storage_shelf(
        sc,
        1.95,
        1.72,
        0.0,
        180.0,
        1.05,
        0.42,
        1.85,
        [
            ("app_bin_blue", -0.34, 0.0, 0.11, "bin"),
            ("app_bin_yellow", -0.08, 0.0, 0.11, "bin"),
            ("app_bin_red", 0.20, 0.0, 0.11, "bin"),
            ("app_cardboard", 0.34, 0.0, 0.55, "box"),
            ("app_bin_green", -0.20, 0.0, 0.55, "bin"),
            ("app_cardboard", 0.05, 0.0, 0.95, "box"),
            ("app_cardboard", 0.05, 0.0, 1.38, "box"),
        ],
    )
    # workbench / cabinet along left wall with vise-like tool and pegboard boxes
    add_storage_shelf(
        sc,
        -2.15,
        -0.80,
        0.0,
        90.0,
        1.60,
        0.55,
        0.95,
        [
            ("app_bin_red", -0.55, 0.0, 0.11, "bin"),
            ("app_bin_blue", -0.25, 0.0, 0.11, "bin"),
            ("app_cardboard", 0.25, 0.0, 0.11, "box"),
            ("app_bin_yellow", 0.55, 0.0, 0.11, "bin"),
        ],
    )
    # extra marked parts bins on the side wall shelf
    for i, (mat, y) in enumerate((("app_bin_blue", 0.15), ("app_bin_red", -0.18), ("app_bin_yellow", 0.45))):
        wb.append(_box(f"app_wall_bin_{i}", 2.40, y, 1.35, 0.18, 0.25, 0.18, mat))
        wb.append(_box(f"app_wall_bin_label_{i}", 2.30, y, 1.37, 0.006, 0.16, 0.07, "app_label"))
    add_pick_place_objects(sc)
    # floor cable ramp to wall
    wb.append(_box("app_cable_ramp", 1.15, 1.55, 0.012, 1.20, 0.12, 0.024, "app_metal_dark", quat=_qyaw(28)))
    wb.append(_box("app_cable_ramp_stripe", 1.15, 1.55, 0.025, 1.14, 0.03, 0.003, "app_hazard_yellow", quat=_qyaw(28)))
    sc.write(
        OUT / "scene_pick_place.xml",
        " Pick-and-place scene: ReBot Arm B601-RS in a complete robotics lab "
        "with a detailed rolling workbench, storage shelving, service outlets, "
        "ceiling troffers and safety markings. Objects/poses preserved. ",
    )


def build_sorting() -> None:
    room = make_room(
        "lab_room",
        8102,
        "room_sorting",
        width=4.8,
        depth=4.2,
        height=2.85,
        overrides={
            "wall_material": "wall_plaster",
            "floor_material": "floor_tile",
            "ceiling_material": "ceiling_white",
            "lighting": "lab_bright",
            "door": {
                "wall": "left",
                "offset_m": 1.25,
                "width_m": 0.92,
                "height_m": 2.05,
                "sill_m": 0.0,
                "material": "door_white",
            },
            "window": {"wall": "back", "offset_m": -0.60, "width_m": 1.45, "height_m": 1.25, "sill_m": 0.90},
            "whiteboard": True,
        },
    )
    sc = Scene("rebot_rs_sorting_scene", room, 8102)
    sc.assemble()
    sc.add_materials(COMMON_MATS)
    wb = sc.wb
    add_robot_area_markings(sc)
    add_workbench_base(sc, 0.25, 0.45)
    # color-coded sorting station along back wall: bins in four colours + shelf
    add_storage_shelf(
        sc,
        0.55,
        1.68,
        0.0,
        180.0,
        1.65,
        0.48,
        1.90,
        [
            ("app_bin_red", -0.55, 0.0, 0.11, "bin"),
            ("app_bin_blue", -0.18, 0.0, 0.11, "bin"),
            ("app_bin_yellow", 0.19, 0.0, 0.11, "bin"),
            ("app_bin_green", 0.56, 0.0, 0.11, "bin"),
            ("app_cardboard", -0.50, 0.0, 0.56, "box"),
            ("app_bin_blue", -0.12, 0.0, 0.56, "bin"),
            ("app_bin_red", 0.25, 0.0, 0.56, "bin"),
            ("app_cardboard", 0.52, 0.0, 1.00, "box"),
            ("app_bin_yellow", 0.10, 0.0, 1.00, "bin"),
        ],
    )
    # colored bin labels above shelf (visual references for sorting)
    for i, (mat, x) in enumerate(
        (("app_bin_red", -0.20), ("app_bin_blue", 0.10), ("app_bin_yellow", 0.40), ("app_bin_green", 0.70))
    ):
        wb.append(_box(f"app_sort_table_bin_{i}", x, 1.38, 0.075, 0.20, 0.20, 0.15, mat))
        wb.append(_box(f"app_sort_table_bin_rim_{i}", x, 1.38, 0.152, 0.205, 0.205, 0.012, "app_metal_dark"))
        wb.append(_box(f"app_sort_table_bin_label_{i}", x, 1.275, 0.085, 0.11, 0.006, 0.055, "app_label"))
    # side cabinet with printer/PC tower and binders
    add_storage_shelf(
        sc,
        2.20,
        -0.30,
        0.0,
        90.0,
        1.45,
        0.50,
        0.90,
        [
            ("app_metal_dark", -0.42, 0.0, 0.11, "printer"),
            ("app_black", 0.22, 0.0, 0.11, "tower"),
            ("app_bin_blue", 0.55, 0.0, 0.11, "bin"),
        ],
    )
    # barcode scanner / label printer small stand on floor near station
    wb.append(_box("app_floor_scale", -1.10, 1.45, 0.025, 0.36, 0.42, 0.05, "app_metal"))
    wb.append(_box("app_floor_scale_platform", -1.10, 1.45, 0.056, 0.32, 0.38, 0.012, "app_steel"))
    wb.append(_box("app_floor_scale_post", -1.10, 1.64, 0.32, 0.05, 0.05, 0.55, "app_metal_dark"))
    wb.append(_box("app_floor_scale_display", -1.10, 1.64, 0.62, 0.24, 0.06, 0.16, "app_black", quat=_qx(-15)))
    wb.append(_box("app_floor_scale_screen", -1.10, 1.61, 0.62, 0.19, 0.006, 0.11, "app_led_green", quat=_qx(-15)))
    # floor pallet with awaiting parcels near door
    wb.append(_box("app_pallet_base", -1.55, -1.25, 0.045, 0.85, 0.65, 0.09, "app_cabinet"))
    for i in range(4):
        wb.append(_box(f"app_pallet_slat_{i}", -1.55, -1.50 + i * 0.17, 0.092, 0.85, 0.12, 0.018, "app_cardboard"))
    wb.append(_box("app_pallet_box_a", -1.70, -1.32, 0.21, 0.36, 0.32, 0.22, "app_cardboard"))
    wb.append(_box("app_pallet_box_b", -1.32, -1.20, 0.18, 0.30, 0.28, 0.16, "app_cardboard"))
    wb.append(_box("app_pallet_box_tape_a", -1.70, -1.32, 0.322, 0.35, 0.045, 0.003, "app_label"))
    add_sorting_objects(sc)
    sc.write(
        OUT / "scene_sorting.xml",
        " Sorting scene: ReBot Arm B601-RS in a complete brightly lit sorting "
        "lab with colour-coded bin shelving, scale, pallet and service details. "
        "Objects/poses preserved. ",
    )


def build_connector() -> None:
    room = make_room(
        "storage_room",
        8103,
        "room_connector",
        width=5.2,
        depth=4.6,
        height=2.95,
        overrides={
            "wall_material": "wall_grey_plaster",
            "floor_material": "floor_tile",
            "ceiling_material": "ceiling_grey",
            "lighting": "lab_bright",
            "door": {
                "wall": "front",
                "offset_m": -1.65,
                "width_m": 0.92,
                "height_m": 2.06,
                "sill_m": 0.0,
                "material": "door_white",
            },
            "window": {"wall": "back", "offset_m": 0.95, "width_m": 1.35, "height_m": 1.15, "sill_m": 0.95},
            "whiteboard": False,
        },
    )
    # Network/electrical test bench with dark ESD top surface and grey walls
    sc = Scene("rebot_rs_connector_scene", room, 8103)
    sc.assemble()
    sc.add_materials(COMMON_MATS)
    wb = sc.wb
    add_robot_area_markings(sc)
    add_workbench_base(sc, 0.25, 0.45)
    # connector task uses a blue ESD mat top; add visual mat layer on tabletop
    wb.append(_box("app_connector_esd_mat", 0.38, 0.0, 0.1012, 0.475, 0.865, 0.0016, "app_esd"))
    wb.append(_box("app_connector_mat_edge_a", 0.38, -0.4325, 0.1012, 0.475, 0.008, 0.0020, "app_black"))
    wb.append(_box("app_connector_mat_edge_b", 0.38, 0.4325, 0.1012, 0.475, 0.008, 0.0020, "app_black"))
    wb.append(_cyl("app_connector_mat_snap", 0.155, 0.35, 0.1022, 0.009, 0.002, "app_metal"))
    # server rack cabinet along back wall with rack-mounted network gear
    rack_x, rack_y, rack_yaw = 0.35, 1.78, 180.0
    q = _qyaw(rack_yaw)
    wb.append(_box("app_rack_base", rack_x, rack_y, 0.045, 0.64, 0.56, 0.09, "app_metal_dark", quat=q))
    wb.append(_box("app_rack_top", rack_x, rack_y, 2.02, 0.64, 0.56, 0.06, "app_metal_dark", quat=q))
    for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1))):
        wb.append(
            _box(
                f"app_rack_post_{i}",
                rack_x + sx * 0.29,
                rack_y + sy * 0.24,
                1.03,
                0.055,
                0.055,
                1.98,
                "app_metal_dark",
                quat=q,
            )
        )
        wb.append(
            _cyl(
                f"app_rack_caster_{i}",
                rack_x + sx * 0.26,
                rack_y + sy * 0.20,
                0.045,
                0.045,
                0.035,
                "app_rubber",
                axis="x",
            )
        )
    # side panels (partial open frame) and shelves
    for si, z in enumerate((0.24, 0.58, 0.92, 1.26, 1.60, 1.86)):
        wb.append(_box(f"app_rack_shelf_{si}", rack_x, rack_y, z, 0.58, 0.52, 0.024, "app_steel", quat=q))

    # rack devices (from bottom to top): UPS, 2U server, switch 16, patch panel, switch 8, router
    def rack_device(
        name: str, z: float, h: float, w: float, body_mat: str, ports: int = 0, leds: int = 4, vent: bool = True
    ) -> None:
        y_front = rack_y - 0.27
        wb.append(_box(f"app_{name}_body", rack_x, rack_y, z, w, 0.38, h, body_mat, quat=q))
        wb.append(_box(f"app_{name}_face", rack_x, y_front, z, w * 0.98, 0.012, h * 0.92, "app_black", quat=q))
        if ports:
            span = w * 0.78
            step = span / ports
            for i in range(ports):
                px = rack_x - span / 2 + step * (i + 0.5)
                wb.append(
                    _box(
                        f"app_{name}_port_{i}",
                        px,
                        y_front - 0.006,
                        z,
                        0.014 if ports <= 8 else 0.011,
                        0.004,
                        min(0.014, h * 0.42),
                        "app_port_dark",
                        quat=q,
                    )
                )
                wb.append(
                    _box(
                        f"app_{name}_port_rim_{i}",
                        px,
                        y_front - 0.004,
                        z,
                        0.018 if ports <= 8 else 0.0135,
                        0.004,
                        min(0.018, h * 0.50),
                        "app_steel",
                        quat=q,
                    )
                )
                wb.append(
                    _box(
                        f"app_{name}_port_cav_{i}",
                        px,
                        y_front - 0.0075,
                        z,
                        0.010 if ports <= 8 else 0.008,
                        0.003,
                        min(0.010, h * 0.30),
                        "app_port_dark",
                        quat=q,
                    )
                )
                wb.append(
                    _box(
                        f"app_{name}_port_led_{i}",
                        px + step * 0.30,
                        y_front - 0.008,
                        z + h * 0.32,
                        0.003,
                        0.003,
                        0.003,
                        "app_led_green" if i % 3 else "app_led_amber",
                        quat=q,
                    )
                )
        for i in range(leds):
            wb.append(
                _box(
                    f"app_{name}_led_{i}",
                    rack_x + w * 0.36 - i * 0.030,
                    y_front - 0.008,
                    z + h * 0.30,
                    0.008,
                    0.004,
                    0.005,
                    "app_led_green" if i % 2 else "app_led_amber",
                    quat=q,
                )
            )
        if vent:
            for i in range(6):
                wb.append(
                    _box(
                        f"app_{name}_vent_{i}",
                        rack_x + w * 0.15,
                        y_front - 0.007,
                        z - h * 0.30 + i * h * 0.11,
                        w * 0.28,
                        0.003,
                        0.004,
                        "app_port_dark",
                        quat=q,
                    )
                )
        # ears
        for sx in (-1, 1):
            wb.append(
                _box(
                    f"app_{name}_ear_{sx}",
                    rack_x + sx * (w / 2 + 0.012),
                    y_front + 0.004,
                    z,
                    0.024,
                    0.012,
                    h * 0.92,
                    "app_metal_dark",
                    quat=q,
                )
            )

    rack_device("ups", 0.33, 0.14, 0.56, "app_metal_dark", leds=5)
    rack_device("rack_server", 0.50, 0.088, 0.56, "app_metal_dark", ports=4, leds=4)
    rack_device("rack_patch", 0.62, 0.060, 0.56, "app_metal_dark", ports=12, leds=2, vent=False)
    rack_device("rack_switch", 0.72, 0.060, 0.56, "app_metal_dark", ports=16, leds=4, vent=False)
    rack_device("rack_router", 1.00, 0.062, 0.56, "app_metal_dark", ports=4, leds=5)
    rack_device("rack_pdu", 1.30, 0.080, 0.56, "app_metal_dark", ports=8, leds=2)
    # patch cables from patch panel to switch (loops hanging down)
    for i in range(6):
        px = rack_x - 0.20 + i * 0.08
        wb.append(
            _cyl(
                f"app_rack_patch_cable_a_{i}",
                px,
                rack_y - 0.30,
                0.61,
                0.006,
                0.10,
                "app_fiber_yellow" if i % 3 == 0 else ("app_fiber_aqua" if i % 3 == 1 else "app_cable"),
                axis="x",
            )
        )
        wb.append(
            _cyl(
                f"app_rack_patch_cable_b_{i}",
                px,
                rack_y - 0.31,
                0.67,
                0.006,
                0.10,
                "app_cable" if i % 2 else "app_fiber_yellow",
                axis="z",
            )
        )
    # wall-mounted network lab patch panel + cable hoops + labels
    wb.append(_box("app_wall_network_board", -2.42, 0.65, 1.42, 0.035, 1.55, 0.85, "app_cabinet_dark"))
    wb.append(_box("app_wall_network_panel", -2.37, 0.65, 1.62, 0.035, 1.35, 0.16, "app_black"))
    for i in range(12):
        py = 0.05 + i * 0.11
        wb.append(_box(f"app_wall_patch_port_{i}", -2.34, py, 1.62, 0.025, 0.070, 0.085, "app_port_dark"))
        wb.append(_box(f"app_wall_patch_rim_{i}", -2.33, py, 1.62, 0.020, 0.084, 0.100, "app_steel"))
        wb.append(_box(f"app_wall_patch_cav_{i}", -2.31, py, 1.62, 0.018, 0.050, 0.060, "app_port_dark"))
        wb.append(_box(f"app_wall_patch_label_{i}", -2.36, py, 1.52, 0.008, 0.070, 0.032, "app_label"))
    # cable hoops with hanging colored cables
    for i in range(5):
        py = -0.05 + i * 0.20
        wb.append(_cyl(f"app_wall_cable_hoop_{i}", -2.32, py, 1.15, 0.055, 0.025, "app_metal", axis="x"))
        wb.append(
            _cyl(
                f"app_wall_cable_loop_{i}",
                -2.30,
                py,
                1.05,
                0.012,
                0.22,
                "app_fiber_yellow" if i % 2 else "app_cable",
                axis="y",
            )
        )
    # overhead cable tray running along back wall with conduit drops
    wb.append(_box("app_cable_tray", 0.0, 2.08, 2.48, 4.4, 0.20, 0.035, "app_metal"))
    for i in range(5):
        wb.append(_box(f"app_cable_tray_rib_{i}", -1.8 + i * 0.9, 2.08, 2.502, 0.035, 0.22, 0.03, "app_metal_dark"))
    for i, mat in enumerate(("app_cable", "app_fiber_yellow", "app_fiber_aqua", "app_cable_grey")):
        wb.append(_cyl(f"app_tray_cable_{i}", 0.0, 1.98 + i * 0.04, 2.44, 0.016, 4.2, mat, axis="x"))
    # floor cable reels and spare equipment boxes near left wall
    for i, (x, y, mat) in enumerate(
        ((-1.55, 1.45, "app_cable"), (-1.15, 1.62, "app_fiber_yellow"), (-1.75, 1.15, "app_cable_grey"))
    ):
        wb.append(_cyl(f"app_floor_reel_{i}", x, y, 0.13, 0.20, 0.20, mat))
        wb.append(_cyl(f"app_floor_reel_flange_a_{i}", x, y, 0.012, 0.225, 0.024, "app_cabinet_dark"))
        wb.append(_cyl(f"app_floor_reel_flange_b_{i}", x, y, 0.248, 0.225, 0.024, "app_cabinet_dark"))
        wb.append(_cyl(f"app_floor_reel_hub_{i}", x, y, 0.13, 0.05, 0.26, "app_black"))
    wb.append(_box("app_connector_spare_box_a", -1.75, 0.55, 0.16, 0.50, 0.42, 0.32, "app_cardboard"))
    wb.append(_box("app_connector_spare_box_b", -1.72, 0.53, 0.35, 0.38, 0.32, 0.06, "app_cardboard"))
    wb.append(_box("app_connector_spare_box_label", -1.75, 0.338, 0.17, 0.24, 0.006, 0.09, "app_label"))
    for i in range(6):
        wb.append(
            _box(f"app_connector_spare_box_tape_{i}", -1.57 + i * 0.06, 0.55, 0.323, 0.025, 0.43, 0.003, "app_rubber")
        )
    # articulated bench lamp over the server workspace
    wb.append(_cyl("app_lamp_base", 0.30, 0.55, 0.108, 0.075, 0.014, "app_metal_dark"))
    wb.append(_cyl("app_lamp_arm_lower", 0.30, 0.60, 0.185, 0.012, 0.30, "app_metal", axis="z"))
    wb.append(_cyl("app_lamp_arm_upper", 0.18, 0.50, 0.380, 0.012, 0.36, "app_metal", axis="x"))
    wb.append(_cyl("app_lamp_head", 0.02, 0.48, 0.370, 0.075, 0.09, "app_metal_dark", axis="x"))
    wb.append(_cyl("app_lamp_glow", 0.02, 0.48, 0.326, 0.060, 0.006, "app_led_green", axis="x"))
    add_camera_overhead(sc, 50.0, 0.82)
    add_task_table(sc)
    # improve server/plug geometry (replaces custom geometry but preserves body poses)
    build_connector_objects(sc)
    sc.write(
        OUT / "scene_connector.xml",
        " Connector manipulation scene: ReBot Arm B601-RS in a complete network "
        "server lab with a detailed rack cabinet, patch panel and cable tray. "
        "The server front panel has genuinely recessed RJ45 ports with gold "
        "contacts, shield frames, latch notches and LEDs; the plug/cable body "
        "has detailed housing, latch, contacts, boot and jacket bands. ",
    )


def main() -> int:
    build_pick_place()
    build_sorting()
    build_connector()
    print("Built app scenes in", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
