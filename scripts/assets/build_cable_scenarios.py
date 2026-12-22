#!/usr/bin/env python3
"""Build hardened cable / port / unplugging / slip simulation scenes.

Generates deterministic MJCF scenes under ``src/zion_agent/sim/assets/`` and an
evaluation-only manifest ``cable_scenarios.json``:

* ``cable_routing_a`` / ``cable_routing_b`` – multi-port RJ45 patch panel with
  colour-coded port labels and three Ethernet cable plugs (blue/yellow/green)
  on anchored, jointed flexible cable chains spawned in draped, suspended and
  coiled configurations (randomised seeds/poses/rotations).
* ``usb_port_matrix_a`` / ``usb_port_matrix_b`` – tight USB-A / USB-C port row
  with type-specific tunnel geometry and two anchored cable plugs (USB-A and
  USB-C) spawned with slack/drape.
* ``rj45_latch_unplug`` – dual-arm latch scene: an RJ45 plug is seated in a
  port with a hinged spring-loaded latch tab catching on a front lip; pressing
  the latch down clears the catch for straight extraction.
* ``cable_slip_oily`` – low-friction ("oily"/smooth housing) cable plug for
  slip detection + adaptive grip-force stress tests with per-body force limits.

Cables are not rigid attachments: each is a chain of capsule segment bodies
connected by ball joints with stiffness/damping (rest shape = draped/
suspended/coiled path) anchored to a static bench clip, with the plug body at
the flexible end.  Ground truth (target port assignments, spawn metadata) lives
only in the manifest for evaluation/tests, never in model-facing data.

Run from repo root::

    .venv/bin/python scripts/assets/build_cable_scenarios.py
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
ASSETS = ROOT / "src" / "zion_agent" / "sim" / "assets"

# Load sibling scene-builder helpers without making scripts a package.
_spec = importlib.util.spec_from_file_location(
    "_zion_agent_build_app_scenes", ROOT / "scripts" / "assets" / "build_app_scenes.py"
)
B = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(B)  # type: ignore[union-attr]


EXTRA_MATS = {
    **B.COMMON_MATS,
    "app_cable_blue": {"rgba": [0.03, 0.22, 0.72, 1], "specular": 0.25, "shininess": 0.22},
    "app_cable_yellow": {"rgba": [0.95, 0.76, 0.06, 1], "specular": 0.25, "shininess": 0.22},
    "app_cable_green": {"rgba": [0.07, 0.58, 0.24, 1], "specular": 0.25, "shininess": 0.22},
    "app_plug_yellow": {"rgba": [0.98, 0.78, 0.05, 1], "specular": 0.45, "shininess": 0.38, "roughness": 0.35},
    "app_plug_green": {"rgba": [0.05, 0.66, 0.26, 1], "specular": 0.45, "shininess": 0.38, "roughness": 0.35},
    "app_plug_usbc": {"rgba": [0.92, 0.92, 0.90, 1], "specular": 0.35, "shininess": 0.3, "roughness": 0.45},
    "app_ring_blue": {"rgba": [0.05, 0.35, 0.95, 1], "roughness": 0.45},
    "app_ring_yellow": {"rgba": [0.98, 0.80, 0.06, 1], "roughness": 0.45},
    "app_ring_green": {"rgba": [0.08, 0.70, 0.26, 1], "roughness": 0.45},
    "app_ring_white": {"rgba": [0.93, 0.93, 0.90, 1], "roughness": 0.5},
    "app_ring_orange": {"rgba": [0.95, 0.42, 0.04, 1], "roughness": 0.45},
    "app_ring_cyan": {"rgba": [0.06, 0.72, 0.92, 1], "roughness": 0.45},
    "app_ring_purple": {"rgba": [0.62, 0.04, 0.98, 1], "emission": 0.55, "roughness": 0.4},
    "app_tag_blue": {"rgba": [0.04, 0.20, 1.0, 1], "emission": 0.55, "roughness": 0.4},
    "app_tag_yellow": {"rgba": [1.0, 0.82, 0.03, 1], "emission": 0.55, "roughness": 0.4},
    "app_tag_green": {"rgba": [0.03, 0.85, 0.20, 1], "emission": 0.55, "roughness": 0.4},
    "app_tag_white": {"rgba": [0.95, 0.95, 0.95, 1], "emission": 0.35, "roughness": 0.5},
}

COLOR_MAT = {"blue": "app_plug_shell", "yellow": "app_plug_yellow", "green": "app_plug_green"}
CABLE_MAT = {"blue": "app_cable_blue", "yellow": "app_cable_yellow", "green": "app_cable_green"}
RING_MAT = {
    "blue": "app_ring_blue",
    "yellow": "app_ring_yellow",
    "green": "app_ring_green",
    "white": "app_ring_white",
    "orange": "app_ring_orange",
    "cyan": "app_ring_cyan",
}


# --------------------------------------------------------------------------- #
# Quaternion / path helpers
# --------------------------------------------------------------------------- #


def _qmat(q: Any) -> np.ndarray:
    w, x, y, z = [float(v) for v in q]
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _mat_to_quat(m: np.ndarray) -> np.ndarray:
    tr = float(np.trace(m))
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    v = np.array([w, x, y, z], dtype=float)
    return v / (np.linalg.norm(v) or 1.0)


def _q_from_x_to_dir(d: Any) -> np.ndarray:
    d = np.asarray(d, dtype=float)
    d /= np.linalg.norm(d)
    x = np.array([1.0, 0.0, 0.0])
    v = np.cross(x, d)
    c = float(np.dot(x, d))
    if np.linalg.norm(v) < 1e-9:
        return np.array([1.0, 0.0, 0.0, 0.0]) if c > 0 else np.array([0.0, 0.0, 0.0, 1.0])
    q = np.array([math.sqrt((1.0 + c) / 2.0), 0.0, 0.0, 0.0])
    s = math.sqrt(2.0 * (1.0 + c))
    q[1:] = v / s
    return q / np.linalg.norm(q)


def _catmull(points: list[np.ndarray], samples: int = 24) -> list[np.ndarray]:
    pts = [np.asarray(p, dtype=float) for p in points]
    ext = [pts[0] + (pts[0] - pts[1])] + pts + [pts[-1] + (pts[-1] - pts[-2])]
    out: list[np.ndarray] = []
    segs = len(pts) - 1
    for i in range(segs):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        for k in range(samples):
            t = k / float(samples)
            t2, t3 = t * t, t * t * t
            out.append(
                0.5
                * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3)
            )
    out.append(pts[-1])
    return out


def _resample(points: list[np.ndarray], seg_len: float) -> list[np.ndarray]:
    pts = [np.asarray(p, dtype=float) for p in points]
    cum = [0.0]
    for a, b in zip(pts[:-1], pts[1:]):
        cum.append(cum[-1] + float(np.linalg.norm(b - a)))
    total = cum[-1]
    n = max(3, int(round(total / seg_len)))
    out = []
    j = 0
    for i in range(n + 1):
        s = total * i / n
        while j < len(pts) - 2 and cum[j + 1] < s:
            j += 1
        seg = max(1e-9, cum[j + 1] - cum[j])
        t = (s - cum[j]) / seg
        out.append(pts[j] + (pts[j + 1] - pts[j]) * min(1.0, max(0.0, t)))
    return out


def _add_chain_cable(
    wb: ET.Element,
    name: str,
    control_points: list[np.ndarray],
    *,
    seg_len: float = 0.022,
    radius: float = 0.0032,
    mass: float = 0.0018,
    stiffness: float = 0.028,
    damping: float = 0.004,
    cable_mat: str = "app_cable_blue",
    plug: ET.Element | None = None,
    plug_offset: float = 0.024,
    plug_quat_local: str = "0 0 0 1",
    collide: bool = False,
) -> dict[str, Any]:
    """Attach an anchored ball-jointed capsule chain and move ``plug`` to its end."""
    curve = _resample(_catmull(control_points, 20), seg_len)
    dirs = []
    for a, b in zip(curve[:-1], curve[1:]):
        d = b - a
        dirs.append(d / max(1e-9, float(np.linalg.norm(d))))
    nseg = len(dirs)
    # Anchor body at the first curve point.
    anchor = ET.SubElement(wb, "body", {"name": f"{name}_anchor", "pos": " ".join(f"{v:.6f}" for v in curve[0])})
    parent = anchor
    qprev: np.ndarray | None = None
    for k in range(nseg):
        qk = _q_from_x_to_dir(dirs[k])
        if k == 0:
            local_pos = np.zeros(3)
            q_local = qk
        else:
            q_local = _mat_to_quat(_qmat(qprev).T @ _qmat(qk))
            local_pos = np.array([seg_len, 0.0, 0.0])
        body = ET.SubElement(
            parent,
            "body",
            {
                "name": f"{name}_seg{k}",
                "pos": " ".join(f"{v:.6f}" for v in local_pos),
                "quat": " ".join(f"{v:.6f}" for v in q_local),
            },
        )
        body.append(
            ET.Element(
                "joint",
                {
                    "name": f"{name}_j{k}",
                    "type": "ball",
                    "stiffness": f"{stiffness:g}",
                    "damping": f"{damping:g}",
                    "armature": "0.0002",
                },
            )
        )
        body.append(
            ET.Element(
                "geom",
                {
                    "name": f"{name}_cable{k}",
                    "type": "capsule",
                    "fromto": f"0 0 0 {seg_len:g} 0 0",
                    "size": f"{radius:g}",
                    "material": cable_mat,
                    "mass": f"{mass:g}",
                    "friction": "1.4 0.05 0.01",
                    "solref": "0.003 1",
                    "solimp": "0.98 0.995 0.0005",
                    "contype": "1" if collide else "0",
                    "conaffinity": "1" if collide else "0",
                },
            )
        )
        parent = body
        qprev = qk
    if plug is not None:
        # The plug body is the flexible end of the chain (no extra joint): its
        # local +X (boot) points back along the cable, nose (-X) along tangent.
        plug.set("pos", f"{seg_len + plug_offset:g} 0 0")
        plug.set("quat", plug_quat_local)
        parent.append(plug)
    return {
        "segments": nseg,
        "length_m": round(nseg * seg_len, 4),
        "endpoint_m": [round(float(v), 4) for v in curve[-1]],
        "control_points": [[round(float(v), 4) for v in p] for p in control_points],
        "mode": "jointed_ball_chain",
    }


# --------------------------------------------------------------------------- #
# Connector / port geometry
# --------------------------------------------------------------------------- #


def _plug_rj45(
    wb: ET.Element,
    name: str,
    color: str = "blue",
    *,
    friction: str = "2.0 0.05 0.01",
    hinged_latch: bool = False,
    force_limit_n: float = 25.0,
    marked: bool = False,
) -> ET.Element:
    mat = COLOR_MAT.get(color, "app_plug_shell")
    plug = ET.Element("body", {"name": name, "pos": "0 0 0", "quat": "0 0 0 1"})
    ET.SubElement(plug, "inertial", {"pos": "0.004 0 0", "mass": "0.024", "diaginertia": "1.4e-6 1.9e-6 1.9e-6"})

    def col(gname: str, cx: float, cz: float, hx: float, hy: float, hz: float) -> None:
        plug.append(
            ET.Element(
                "geom",
                {
                    "name": gname,
                    "type": "box",
                    "pos": f"{cx:g} 0 {cz:g}",
                    "size": f"{hx:g} {hy:g} {hz:g}",
                    "material": mat,
                    "mass": "0.011",
                    "friction": friction,
                    "solref": "0.002 1",
                    "solimp": "0.99 0.995 0.0005",
                    "group": "3",
                    "contype": "1",
                    "conaffinity": "1",
                    "priority": "1",
                },
            )
        )

    # Compound collider: body + 14 mm nose (matches the connector scene shape).
    col(f"{name}_body_col", 0.004, 0.0, 0.012, 0.0095, 0.0080)
    col(f"{name}_tip_col", -0.015, 0.0, 0.007, 0.0080, 0.0055)
    # Visual housing/nose/contacts.
    plug.append(B._box(f"{name}_body_vis", 0.004, 0, 0, 0.024, 0.019, 0.016, mat))
    plug.append(B._box(f"{name}_tip_vis", -0.015, 0, 0, 0.014, 0.016, 0.011, mat))
    plug.append(
        B._box(
            f"{name}_stripe",
            0.002,
            0,
            0.0082,
            0.014,
            0.010,
            0.0009,
            {"blue": "app_plug_blue", "yellow": "app_ring_white", "green": "app_ring_white"}.get(color, mat),
        )
    )
    for i in range(8):
        py = -0.0060 + i * 0.012 / 7.0
        plug.append(B._box(f"{name}_contact_{i}", -0.0195, py, 0.0052, 0.0040, 0.0011, 0.0008, "app_gold"))
    plug.append(B._box(f"{name}_boot", 0.024, 0, 0, 0.016, 0.015, 0.013, "app_rubber"))
    if hinged_latch:
        # Hinged spring latch: rest (qpos 0) points up/engaged; negative angle
        # depresses the hook below the port catch lip.
        latch = ET.SubElement(
            plug,
            "body",
            {
                "name": f"{name}_latch",
                "pos": "0.010 0 0.0075",
            },
        )
        ET.SubElement(
            latch,
            "joint",
            {
                "name": f"{name}_latch_joint",
                "type": "hinge",
                "axis": "0 1 0",
                "range": "-0.45 0.02",
                "stiffness": "0.10",
                "frictionloss": "0.03",
                "damping": "0.02",
                "armature": "0.0001",
            },
        )
        ET.SubElement(latch, "inertial", {"pos": "-0.012 0 0.0015", "mass": "0.0018", "diaginertia": "2e-8 5e-8 5e-8"})
        latch.append(
            ET.Element(
                "geom",
                {
                    "name": f"{name}_latch_arm",
                    "type": "box",
                    "pos": "-0.011 0 0.0015",
                    "size": "0.011 0.006 0.0012",
                    "material": "app_rubber",
                    "group": "3",
                    "contype": "1",
                    "conaffinity": "1",
                    "mass": "0.001",
                    "friction": "0.9 0.02 0.002",
                },
            )
        )
        latch.append(
            ET.Element(
                "geom",
                {
                    "name": f"{name}_latch_hook",
                    "type": "box",
                    "pos": "-0.019 0 0.0018",
                    "size": "0.0015 0.005 0.0015",
                    "material": "app_rubber",
                    "group": "3",
                    "contype": "1",
                    "conaffinity": "1",
                    "mass": "0.0006",
                    "friction": "0.9 0.02 0.002",
                },
            )
        )
        latch.append(B._box(f"{name}_latch_vis", -0.011, 0, 0.0015, 0.022, 0.012, 0.0024, "app_rubber"))
    else:
        plug.append(B._box(f"{name}_latch_vis", -0.001, 0, 0.0092, 0.020, 0.008, 0.0022, "app_rubber"))
    return plug


def _plug_usb(
    wb: ET.Element,
    name: str,
    kind: str,
    color: str = "blue",
    *,
    friction: str = "1.6 0.04 0.008",
    force_limit_n: float = 18.0,
    marked: bool = False,
) -> ET.Element:
    """USB-A or USB-C cable plug with type-specific nose cross-section."""
    mat = COLOR_MAT.get(color, "app_plug_usbc")
    plug = ET.Element("body", {"name": name, "pos": "0 0 0", "quat": "0 0 0 1"})
    ET.SubElement(plug, "inertial", {"pos": "0.004 0 0", "mass": "0.020", "diaginertia": "1.0e-6 1.4e-6 1.4e-6"})
    if kind == "usb_a":
        nose_hx, nose_hy, nose_hz = 0.0070, 0.0062, 0.0024  # 12.4 x 4.8 mm nose
        body_hy, body_hz = 0.0085, 0.0055
    else:  # usb_c
        nose_hx, nose_hy, nose_hz = 0.0060, 0.0041, 0.0012  # 8.2 x 2.4 mm nose
        body_hy, body_hz = 0.0075, 0.0045
    plug.append(
        ET.Element(
            "geom",
            {
                "name": f"{name}_body_col",
                "type": "box",
                "pos": "0.004 0 0",
                "size": f"0.010 {body_hy:g} {body_hz:g}",
                "material": mat,
                "mass": "0.011",
                "friction": friction,
                "solref": "0.002 1",
                "solimp": "0.99 0.995 0.0005",
                "group": "3",
                "contype": "1",
                "conaffinity": "1",
                "priority": "1",
            },
        )
    )
    plug.append(
        ET.Element(
            "geom",
            {
                "name": f"{name}_tip_col",
                "type": "box",
                "pos": "-0.013 0 0",
                "size": f"{nose_hx:g} {nose_hy:g} {nose_hz:g}",
                "material": mat,
                "mass": "0.004",
                "friction": friction,
                "solref": "0.002 1",
                "solimp": "0.99 0.995 0.0005",
                "group": "3",
                "contype": "1",
                "conaffinity": "1",
                "priority": "1",
            },
        )
    )
    plug.append(B._box(f"{name}_body_vis", 0.004, 0, 0, 0.020, 2 * body_hy, 2 * body_hz, mat))
    plug.append(
        B._box(
            f"{name}_tip_vis",
            -0.013,
            0,
            0,
            2 * nose_hx,
            2 * nose_hy,
            2 * nose_hz,
            "app_steel" if kind == "usb_a" else "app_plug_usbc",
        )
    )
    plug.append(B._box(f"{name}_boot", 0.022, 0, 0, 0.014, 0.013, 0.011, "app_rubber"))
    plug.append(B._box(f"{name}_stripe", 0.004, 0, 2 * body_hz + 0.0004, 0.010, 0.010, 0.0008, mat))
    return plug


def _add_panel(
    wb: ET.Element,
    name: str,
    *,
    origin: tuple[float, float, float] = (0.52, -0.02, 0.10),
    ports: list[dict[str, Any]],
    panel_half_y: float = 0.19,
    panel_half_z: float = 0.085,
    catch_positions: list[dict[str, Any]] | None = None,
    force_limits: dict[str, float] | None = None,
    port_ledges: bool = True,
) -> ET.Element:
    """Static patch panel/server with open tunnels for each port definition."""
    body = ET.SubElement(wb, "body", {"name": name, "pos": " ".join(f"{v:g}" for v in origin)})
    face_x = -0.005
    # Tunnel spans local x = face_x .. back_x.
    back_x = 0.014
    slab_cx = (face_x + back_x) / 2.0
    slab_hx = (back_x - face_x) / 2.0

    def cbox(
        gname: str, cx: float, cy: float, cz: float, hx: float, hy: float, hz: float, friction: str = "0.7 0.02 0.002"
    ) -> None:
        pos = f"{cx:g} {cy:g} {cz:g}"
        size = f"{hx:g} {hy:g} {hz:g}"
        body.append(
            ET.Element(
                "geom",
                {
                    "name": gname,
                    "type": "box",
                    "pos": pos,
                    "size": size,
                    "material": "app_metal",
                    "group": "3",
                    "contype": "1",
                    "conaffinity": "1",
                    "friction": friction,
                    "solref": "0.002 1",
                    "solimp": "0.99 0.995 0.0005",
                },
            )
        )
        # Matching visual shell: the collision geoms live in hidden group 3,
        # so without this the panel/device body is invisible in camera renders.
        body.append(
            ET.Element(
                "geom",
                {
                    "name": f"{gname}_vis",
                    "type": "box",
                    "pos": pos,
                    "size": size,
                    "material": "app_metal",
                    "group": "1",
                    "contype": "0",
                    "conaffinity": "0",
                    "density": "0",
                    "castshadow": "false",
                },
            )
        )

    # Back chassis behind tunnels.
    cbox(f"{name}_back", 0.060, 0.0, 0.070, 0.045, panel_half_y + 0.02, panel_half_z + 0.02)
    # Build solid slab around rectangular tunnels per port (different y/z sizes).
    ports_sorted = sorted(ports, key=lambda p: float(p["y"]))
    pz = float(ports_sorted[0]["z"])
    # Top/bottom slabs relative to highest/lowest tunnel edges (assume aligned row with per-port ph).
    max_ph = max(float(p.get("tunnel_h", 0.0134)) for p in ports_sorted)
    min(float(p.get("tunnel_h", 0.0134)) for p in ports_sorted)
    # Simpler robust construction: full slab minus individual tunnels using
    # horizontal strips at each unique y interval + top/bottom above row.
    # Tunnels all share row centre z; top/bottom slabs use max tunnel height.
    row_lo = pz - max_ph / 2.0
    row_hi = pz + max_ph / 2.0
    cbox(
        f"{name}_slab_top",
        slab_cx,
        0.0,
        (row_hi + (pz + panel_half_z)) / 2.0,
        slab_hx,
        panel_half_y,
        max(1e-4, (pz + panel_half_z - row_hi) / 2.0),
    )
    cbox(
        f"{name}_slab_bottom",
        slab_cx,
        0.0,
        (row_lo + (pz - panel_half_z)) / 2.0,
        slab_hx,
        panel_half_y,
        max(1e-4, (row_lo - (pz - panel_half_z)) / 2.0),
    )
    edges = [(-panel_half_y, float(ports_sorted[0]["y"]) - float(ports_sorted[0].get("tunnel_w", 0.0184)) / 2.0)]
    for a, b in zip(ports_sorted[:-1], ports_sorted[1:]):
        edges.append(
            (
                float(a["y"]) + float(a.get("tunnel_w", 0.0184)) / 2.0,
                float(b["y"]) - float(b.get("tunnel_w", 0.0184)) / 2.0,
            )
        )
    edges.append((float(ports_sorted[-1]["y"]) + float(ports_sorted[-1].get("tunnel_w", 0.0184)) / 2.0, panel_half_y))
    for k, (ya, yb) in enumerate(edges):
        if yb - ya > 1e-5:
            cbox(f"{name}_divider_{k}", slab_cx, (ya + yb) / 2.0, pz, slab_hx, (yb - ya) / 2.0, max_ph / 2.0)
    # Per-port fill strips so each tunnel is exactly enclosed even when
    # tunnel heights differ (e.g. tight USB-A / USB-C row).
    for k, p in enumerate(ports_sorted):
        py = float(p["y"])
        tw = float(p.get("tunnel_w", 0.0184))
        th = float(p.get("tunnel_h", 0.0134))
        if th < max_ph - 1e-6:
            cbox(
                f"{name}_fill_top_{k}",
                slab_cx,
                py,
                (pz + th / 2.0 + pz + max_ph / 2.0) / 2.0,
                slab_hx,
                tw / 2.0,
                max(1e-5, (max_ph - th) / 4.0),
            )
            cbox(
                f"{name}_fill_bot_{k}",
                slab_cx,
                py,
                (pz - th / 2.0 + pz - max_ph / 2.0) / 2.0,
                slab_hx,
                tw / 2.0,
                max(1e-5, (max_ph - th) / 4.0),
            )
        # Recessed dark visual cavity + steel bezel + coloured port ring/label.
        ring_mat = RING_MAT.get(str(p.get("label_color", "white")), "app_ring_white")
        body.append(
            B._box(
                f"{name}_port{k}_cavity_back", face_x + 0.0045, py, pz, 0.0014, tw - 0.001, th - 0.001, "app_port_dark"
            )
        )
        for j, (dy, dz, sy, sz) in enumerate(
            ((0, th / 2, tw, 0.0014), (0, -th / 2, tw, 0.0014), (-tw / 2, 0, 0.0014, th), (tw / 2, 0, 0.0014, th))
        ):
            body.append(
                B._box(
                    f"{name}_port{k}_cav_{j}",
                    face_x + 0.002,
                    py + dy,
                    pz + dz,
                    0.003,
                    max(0.001, sy),
                    max(0.001, sz),
                    "app_black",
                )
            )
        body.append(
            B._box(
                f"{name}_port{k}_ring_top",
                face_x - 0.0045,
                py,
                pz + th / 2 + 0.0022,
                0.0022,
                tw + 0.007,
                0.0018,
                "app_steel",
            )
        )
        body.append(
            B._box(
                f"{name}_port{k}_ring_bot",
                face_x - 0.0045,
                py,
                pz - th / 2 - 0.0022,
                0.0022,
                tw + 0.007,
                0.0018,
                "app_steel",
            )
        )
        body.append(
            B._box(
                f"{name}_port{k}_label", face_x - 0.0040, py, pz - th / 2 - 0.008, 0.0022, tw + 0.004, 0.005, ring_mat
            )
        )
        # Coloured side tabs on both sides of the port for camera colour identification.
        body.append(
            B._box(f"{name}_port{k}_tab_l", face_x - 0.0040, py - tw / 2 - 0.007, pz, 0.0022, 0.004, 0.010, ring_mat)
        )
        body.append(
            B._box(f"{name}_port{k}_tab_r", face_x - 0.0040, py + tw / 2 + 0.007, pz, 0.0022, 0.004, 0.010, ring_mat)
        )
        # Metal contacts at tunnel floor.
        for c in range(4):
            cy = py - tw * 0.32 + tw * 0.64 * (c + 0.5) / 4.0
            body.append(
                B._box(
                    f"{name}_port{k}_contact_{c}", face_x + 0.006, cy, pz - th * 0.28, 0.004, 0.0010, 0.0010, "app_gold"
                )
            )

    # Low support ledge in front of each port so a seated plug body rests at
    # the socket axis after release (blocks nose-up droop without clamping).
    for k, p in enumerate(ports_sorted):
        if not port_ledges:
            break
        py = float(p["y"])
        tw = float(p.get("tunnel_w", 0.0184))
        body_half_z = 0.0055 if str(p.get("kind", "")).startswith("usb") else 0.0080
        ledge_zc = pz - body_half_z - 0.0025
        body.append(
            ET.Element(
                "geom",
                {
                    "name": f"{name}_port{k}_ledge",
                    "type": "box",
                    "pos": f"{face_x - 0.015:g} {py:g} {ledge_zc:g}",
                    "size": f"0.015 {(tw / 2.0) + 0.001:g} 0.0025",
                    "material": "app_metal",
                    "group": "3",
                    "contype": "1",
                    "conaffinity": "1",
                    "friction": "0.9 0.03 0.002",
                    "solref": "0.003 1",
                    "solimp": "0.98 0.995 0.0005",
                },
            )
        )
    # Optional latch catch lips protruding just in front of the port face.
    for i, c in enumerate(catch_positions or []):
        cbox(
            f"{name}_catch_{i}",
            face_x - float(c.get("out_x", 0.008)),
            float(c["y"]),
            float(c["z"]),
            float(c.get("hx", 0.0025)),
            float(c.get("hy", 0.0045)),
            float(c.get("hz", 0.0025)),
        )
    return body


def _add_common_env(sc: "B.Scene", *, seed: int, room_id: str, dual: bool = False) -> None:
    sc.assemble()
    sc.add_materials(EXTRA_MATS)
    B.add_robot_area_markings(sc)
    B.add_workbench_base(sc, 0.25, 0.45)
    sc.wb.append(B._box("app_cable_esd_mat", 0.38, 0.0, 0.1012, 0.475, 0.865, 0.0016, "app_esd"))
    B.add_camera_overhead(sc, 50.0, 0.86)
    B.add_task_table(sc)


def _cable_spawn_path(mode: str, y: float, rng: np.random.Generator) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Return a smooth cable path (anchor -> plug boot) for draped/suspended/coiled.

    Every path ends with tangent +X at the plug boot so the plug lies with its
    nose facing the panel ports and its cable entering from behind.  Paths stay
    in parallel bench lanes with small lateral (Y) excursions; the suspended
    variant loops down from the overhead clip to a cradle shelf at z ~= 0.224.
    """
    jitter_x = float(rng.uniform(-0.006, 0.006))
    jitter_y = float(rng.uniform(-0.006, 0.006))
    if mode == "suspended":
        pts = [
            np.array([0.495, y, 0.405]),
            np.array([0.498, y, 0.385]),
            np.array([0.492, y + jitter_y, 0.350]),
            np.array([0.474, y, 0.305]),
            np.array([0.455, y, 0.265]),
            np.array([0.432, y, 0.238]),
            np.array([0.405, y, 0.228]),
            np.array([0.383, y, 0.224]),
            np.array([0.397, y, 0.224]),
            np.array([0.421, y, 0.224]),
        ]
        meta = {"suspension": "hanging_u_loop", "min_z_m": 0.224, "cradle": True}
    elif mode == "draped":
        pts = [
            np.array([0.495, y, 0.405]),
            np.array([0.495, y, 0.395]),
            np.array([0.496 + 0.5 * jitter_x, y + 0.5 * jitter_y, 0.340]),
            np.array([0.490, y, 0.280]),
            np.array([0.478, y, 0.215]),
            np.array([0.455, y, 0.155]),
            np.array([0.425, y, 0.109]),
            np.array([0.398, y, 0.109]),
            np.array([0.421, y, 0.109]),
        ]
        meta = {"suspension": "draped_over_edge", "min_z_m": 0.109}
    else:  # coiled
        pts = [
            np.array([0.495, y, 0.405]),
            np.array([0.500, y + 0.5 * jitter_y, 0.370]),
            np.array([0.492, y, 0.320]),
            np.array([0.498 + jitter_x, y, 0.260]),
            np.array([0.488, y, 0.200]),
            np.array([0.468, y, 0.150]),
            np.array([0.438, y, 0.114]),
            np.array([0.410, y, 0.109]),
            np.array([0.384, y, 0.109]),
            np.array([0.398, y, 0.110]),
            np.array([0.421, y, 0.110]),
        ]
        meta = {"suspension": "coiled_slack_loop", "min_z_m": 0.109}
    return pts, meta


def _legacy_cable_spawn_path(mode: str, y: float, rng: np.random.Generator) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Original drape/coil path retained for the legacy slip-test cable scene."""
    jitter_x = float(rng.uniform(-0.008, 0.008))
    jitter_y = float(rng.uniform(-0.008, 0.008))
    if mode == "suspended":
        pts = [
            np.array([0.485, y, 0.405]),
            np.array([0.485, y, 0.390]),
            np.array([0.475, y + 0.004, 0.350]),
            np.array([0.460, y + 0.006, 0.300]),
            np.array([0.478, y + 0.002, 0.265]),
            np.array([0.470, y, 0.240]),
            np.array([0.474, y + 0.002, 0.225]),
            np.array([0.472, y + 0.002, 0.225]),
            np.array([0.442, y - 0.004, 0.225]),
        ]
        meta = {"suspension": "hanging_u_loop", "min_z_m": 0.225, "cradle": True}
    elif mode == "draped":
        pts = [
            np.array([0.485, y, 0.405]),
            np.array([0.485, y + jitter_y, 0.380]),
            np.array([0.485, y, 0.280]),
            np.array([0.485, y, 0.150]),
            np.array([0.488, y, 0.108]),
            np.array([0.490, y + 0.002, 0.108]),
            np.array([0.460, y - 0.004, 0.108]),
        ]
        meta = {"suspension": "draped_over_edge", "min_z_m": 0.108}
    else:
        pts = [
            np.array([0.485, y, 0.405]),
            np.array([0.485, y + jitter_y, 0.380]),
            np.array([0.475, y, 0.280]),
            np.array([0.485, y, 0.160]),
            np.array([0.488, y, 0.108]),
            np.array([0.490, y + 0.002, 0.108]),
            np.array([0.460, y - 0.005, 0.108]),
        ]
        meta = {"suspension": "coiled_slack_loop", "min_z_m": 0.108}
    jx = 0.0 if mode == "suspended" else jitter_x
    pts = [np.array([p[0] + (jx if i > 0 else 0.0), p[1], p[2]]) for i, p in enumerate(pts)]
    return pts, meta


def _add_plug_cradle(wb: ET.Element, name: str, y: float) -> None:
    """Static shelf/cantilever supporting a suspended plug at bench height."""
    body = ET.SubElement(wb, "body", {"name": name, "pos": "0 0 0"})
    sy = float(y)
    # Shelf top surface z = 0.215 m supports the plug body (bottom z = 0.217).
    body.append(
        ET.Element(
            "geom",
            {
                "name": f"{name}_shelf",
                "type": "box",
                "pos": f"0.447  {sy:.6f}  0.209",
                "size": "0.012 0.014 0.006",
                "material": "app_metal_dark",
                "group": "3",
                "contype": "1",
                "conaffinity": "1",
                "friction": "0.9 0.03 0.002",
                "solref": "0.003 1",
                "solimp": "0.98 0.995 0.0005",
            },
        )
    )
    body.append(
        ET.Element(
            "geom",
            {
                "name": f"{name}_shelf_vis",
                "type": "box",
                "pos": f"0.447  {sy:.6f}  0.209",
                "size": "0.011 0.013 0.005",
                "material": "app_metal",
                "group": "1",
                "contype": "0",
                "conaffinity": "0",
                "density": "0",
                "castshadow": "false",
            },
        )
    )
    # Visual-only vertical bracket below the shelf; it cannot obstruct fingers.
    body.append(
        ET.Element(
            "geom",
            {
                "name": f"{name}_post_vis",
                "type": "box",
                "pos": f"0.458  {sy:.6f}  0.155",
                "size": "0.004 0.004 0.050",
                "material": "app_metal_dark",
                "group": "1",
                "contype": "0",
                "conaffinity": "0",
                "density": "0",
                "castshadow": "false",
            },
        )
    )


def _build_cable_routing(
    scene_name: str, seed: int, mapping: list[dict[str, Any]], *, port_colors: list[str] | None = None
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    room = B.make_room(
        "storage_room",
        seed,
        f"room_{scene_name}",
        width=4.6,
        depth=4.0,
        height=2.8,
        overrides={"lighting": "lab_bright"},
    )
    sc = B.Scene(f"rebot_rs_{scene_name}", room, seed)
    _add_common_env(sc, seed=seed, room_id=scene_name)
    colors = list(port_colors or ["blue", "yellow", "green", "white"])
    port_specs = [
        {
            "y": -0.135,
            "z": 0.110,
            "tunnel_w": 0.0210,
            "tunnel_h": 0.0150,
            "label_color": colors[0],
            "tip_half_y": 0.0080,
        },
        {
            "y": -0.070,
            "z": 0.110,
            "tunnel_w": 0.0210,
            "tunnel_h": 0.0150,
            "label_color": colors[1],
            "tip_half_y": 0.0080,
        },
        {
            "y": -0.005,
            "z": 0.110,
            "tunnel_w": 0.0210,
            "tunnel_h": 0.0150,
            "label_color": colors[2],
            "tip_half_y": 0.0080,
        },
        {
            "y": 0.060,
            "z": 0.110,
            "tunnel_w": 0.0210,
            "tunnel_h": 0.0150,
            "label_color": colors[3],
            "tip_half_y": 0.0080,
        },
    ]
    _add_panel(sc.wb, "patch_panel", origin=(0.52, -0.03, 0.10), ports=port_specs)
    meta_cables = []
    for i, rec in enumerate(mapping):
        color = rec["cable_color"]
        y = float(rec["spawn_y"] + rng.uniform(-0.01, 0.01))
        mode = rec["spawn_mode"]
        pts, pmeta = _cable_spawn_path(mode, y, rng)
        name = f"ethernet_plug_{color}"
        plug = _plug_rj45(sc.wb, name, color=color, friction="2.0 0.05 0.01", marked=True)
        # Plug body is inserted into the chain by _add_chain_cable.
        if mode == "suspended":
            _add_plug_cradle(sc.wb, f"cradle_{color}", float(y))
        chain = _add_chain_cable(
            sc.wb,
            f"cable_{color}",
            pts,
            cable_mat=CABLE_MAT[color],
            plug=plug,
            mass=0.00002,
            stiffness=(
                float(__import__("os").environ.get("TSTIFF_SUSP", "0.006"))
                if mode == "suspended"
                else float(__import__("os").environ.get("TSTIFF_REST", "0.006"))
            ),
            damping=(
                float(__import__("os").environ.get("TDAMP_SUSP", "0.0002"))
                if mode == "suspended"
                else float(__import__("os").environ.get("TDAMP_REST", "0.0002"))
            ),
            plug_quat_local="0 0 0 1",
        )
        meta_cables.append(
            {
                "plug_body": name,
                "cable_color": color,
                "spawn_mode": mode,
                "spawn_y": round(y, 4),
                "target_port_index": int(rec["target_port_index"]),
                "target_label_color": port_specs[int(rec["target_port_index"])]["label_color"],
                "chain": chain,
                **pmeta,
            }
        )
    # Force limits for all connectors (evaluation safety metadata, not model input).
    limits = {f"force_limit_N__ethernet_plug_{c['cable_color']}": 24.0 for c in meta_cables}
    limits["force_limit_N__patch_panel"] = 80.0
    custom = ET.SubElement(sc.root, "custom")
    for k, v in limits.items():
        ET.SubElement(custom, "numeric", {"name": k, "data": f"{v:g}"})
    sc.write(
        ASSETS / f"scene_{scene_name}.xml",
        f" Hardened multi-port cable routing scene ({scene_name}, seed {seed}): colour-coded RJ45 "
        "patch panel and jointed flexible cable chains spawned in draped/suspended/coiled states.",
    )
    return {
        "scene": scene_name,
        "seed": int(seed),
        "kind": "cable_routing",
        "panel_origin_m": [0.52, -0.03, 0.10],
        "ports": [
            {
                "index": i,
                "y_local": p["y"],
                "z_local": p["z"],
                "label_color": p["label_color"],
                "world_y": round(-0.03 + p["y"], 4),
                "world_z": round(0.10 + p["z"], 4),
                "tunnel_w_m": p["tunnel_w"],
                "tunnel_h_m": p["tunnel_h"],
            }
            for i, p in enumerate(port_specs)
        ],
        "cables": meta_cables,
        "force_limits_n": {k.split("__", 1)[1]: v for k, v in limits.items()},
        "note": "Evaluation-only ground truth; never expose assignments to the model.",
    }


def _build_usb_matrix(scene_name: str, seed: int, mapping: list[dict[str, Any]]) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    room = B.make_room(
        "storage_room",
        seed,
        f"room_{scene_name}",
        width=4.6,
        depth=4.0,
        height=2.8,
        overrides={"lighting": "lab_bright"},
    )
    sc = B.Scene(f"rebot_rs_{scene_name}", room, seed)
    _add_common_env(sc, seed=seed, room_id=scene_name)
    # Tight port row: A, A, C, C (pitch 24 mm, type-specific tunnel sizes).
    port_specs = [
        {"y": -0.090, "z": 0.110, "tunnel_w": 0.0170, "tunnel_h": 0.0100, "kind": "usb_a", "tip_half_y": 0.0062},
        {"y": -0.066, "z": 0.110, "tunnel_w": 0.0170, "tunnel_h": 0.0100, "kind": "usb_a", "tip_half_y": 0.0062},
        {"y": -0.042, "z": 0.110, "tunnel_w": 0.0125, "tunnel_h": 0.0070, "kind": "usb_c", "tip_half_y": 0.0041},
        {"y": -0.018, "z": 0.110, "tunnel_w": 0.0125, "tunnel_h": 0.0070, "kind": "usb_c", "tip_half_y": 0.0041},
    ]
    for p in port_specs:
        p["label_color"] = mapping["port_colors"][port_specs.index(p)] if "port_colors" in mapping else "white"
    # Palette labels aligned with cable stripe colors.
    color_order = mapping.get("port_colors") or ["blue", "yellow", "green", "white"]
    for p, c in zip(port_specs, color_order):
        p["label_color"] = c
    _add_panel(sc.wb, "usb_panel", origin=(0.52, -0.02, 0.10), ports=port_specs, panel_half_y=0.13, panel_half_z=0.06)
    meta_cables = []
    for rec in mapping["cables"]:
        kind = rec["plug_kind"]
        color = rec["cable_color"]
        y = float(rec["spawn_y"] + rng.uniform(-0.01, 0.01))
        mode = rec.get("spawn_mode", "draped")
        pts, pmeta = _cable_spawn_path(mode, y, rng)
        name = f"usb_plug_{kind}_{color}"
        plug = _plug_usb(sc.wb, name, kind, color=color, marked=True)
        if mode == "suspended":
            _add_plug_cradle(sc.wb, f"cradle_{kind}_{color}", float(y))
        chain = _add_chain_cable(
            sc.wb,
            f"cable_{kind}_{color}",
            pts,
            cable_mat=CABLE_MAT[color],
            plug=plug,
            mass=0.00002,
            stiffness=(
                float(__import__("os").environ.get("TSTIFF_SUSP", "0.006"))
                if mode == "suspended"
                else float(__import__("os").environ.get("TSTIFF_REST", "0.006"))
            ),
            damping=(
                float(__import__("os").environ.get("TDAMP_SUSP", "0.0002"))
                if mode == "suspended"
                else float(__import__("os").environ.get("TDAMP_REST", "0.0002"))
            ),
            plug_quat_local="0 0 0 1",
        )
        pidx = int(rec["target_port_index"])
        meta_cables.append(
            {
                "plug_body": name,
                "plug_kind": kind,
                "cable_color": color,
                "spawn_mode": mode,
                "spawn_y": round(y, 4),
                "target_port_index": pidx,
                "target_port_kind": port_specs[pidx]["kind"],
                "target_label_color": port_specs[pidx]["label_color"],
                "chain": chain,
                **pmeta,
            }
        )
    limits = {f"force_limit_N__usb_plug_{c['plug_kind']}_{c['cable_color']}": 16.0 for c in meta_cables}
    limits["force_fragile_N__usb_panel"] = 40.0
    custom = ET.SubElement(sc.root, "custom")
    for k, v in limits.items():
        ET.SubElement(custom, "numeric", {"name": k, "data": f"{v:g}"})
    sc.write(
        ASSETS / f"scene_{scene_name}.xml",
        f" Hardened USB port matrix ({scene_name}, seed {seed}): tight USB-A/USB-C port row with "
        "type-specific tunnels and jointed cable plugs spawned with slack/drape.",
    )
    return {
        "scene": scene_name,
        "seed": int(seed),
        "kind": "usb_port_matrix",
        "panel_origin_m": [0.52, -0.02, 0.10],
        "ports": [
            {
                "index": i,
                "kind": p["kind"],
                "label_color": p["label_color"],
                "world_y": round(-0.02 + p["y"], 4),
                "world_z": round(0.10 + p["z"], 4),
                "tunnel_w_m": p["tunnel_w"],
                "tunnel_h_m": p["tunnel_h"],
            }
            for i, p in enumerate(port_specs)
        ],
        "cables": meta_cables,
        "port_pitch_m": 0.024,
        "force_limits_n": {k.split("__", 1)[1]: v for k, v in limits.items()},
        "note": "Evaluation-only ground truth; never expose assignments to the model.",
    }


def _build_latch_unplug(seed: int) -> dict[str, Any]:
    scene_name = "rj45_latch_unplug"
    room = B.make_room(
        "storage_room",
        seed,
        f"room_{scene_name}",
        width=4.6,
        depth=4.0,
        height=2.8,
        overrides={"lighting": "lab_bright"},
    )
    sc = B.Scene(f"rebot_rs_{scene_name}", room, seed)
    _add_common_env(sc, seed=seed, room_id=scene_name)
    port_y = -0.02
    port_z_local = 0.110
    port_origin = (0.52, 0.0, 0.10)
    port_specs = [{"y": port_y, "z": port_z_local, "tunnel_w": 0.0184, "tunnel_h": 0.0134, "label_color": "blue"}]
    face_x_world = port_origin[0] - 0.005
    plug_z_world = port_origin[2] + port_z_local
    catch_z_world = plug_z_world + 0.0100
    _add_panel(
        sc.wb,
        "latch_server",
        origin=port_origin,
        ports=port_specs,
        panel_half_y=0.12,
        panel_half_z=0.075,
        port_ledges=False,
        catch_positions=[
            {"y": port_y, "z": port_z_local + 0.0110, "hx": 0.0030, "hy": 0.0045, "hz": 0.0045, "out_x": 0.008}
        ],
    )
    # Seated plug pose: nose tip inside tunnel, latch hook just in front of the
    # catch lip. Plug local +X (boot) points toward the robot (-X world).
    plug_x_world = 0.500
    plug_y_world = port_origin[1] + port_y
    name = "rj45_latch_plug"
    plug = _plug_rj45(sc.wb, name, color="blue", hinged_latch=True, force_limit_n=20.0, marked=True)
    # Cable chain from a bench anchor ends exactly at the plug boot so the plug
    # rest pose is the seated port pose (last segment tangent = +X world).
    curve_end_x = plug_x_world - 0.024
    anchor_pts = [
        np.array([0.38, -0.02, 0.40]),
        np.array([0.40, -0.02, 0.33]),
        np.array([0.42, -0.02, 0.26]),
        np.array([0.44, -0.02, 0.215]),
        np.array([0.455, -0.02, plug_z_world]),
        np.array([0.470, -0.02, plug_z_world]),
        np.array([curve_end_x, plug_y_world, plug_z_world]),
    ]
    _add_chain_cable(
        sc.wb,
        "latch_cable",
        anchor_pts,
        cable_mat="app_cable_blue",
        plug=plug,
        plug_offset=0.024,
        collide=False,
        mass=0.00002,
        stiffness=0.006,
        damping=0.0002,
    )
    limits = {
        "force_limit_N__rj45_latch_plug": 22.0,
        "force_fragile_N__rj45_latch_plug": 30.0,
        "force_limit_N__latch_server": 80.0,
    }
    custom = ET.SubElement(sc.root, "custom")
    for k, v in limits.items():
        ET.SubElement(custom, "numeric", {"name": k, "data": f"{v:g}"})
    sc.write(
        ASSETS / f"scene_{scene_name}.xml",
        f" Hardened RJ45 latch unplug scene (seed {seed}): seated plug with hinged spring latch catching "
        "on a port lip; depress latch to clear catch and pull straight out.",
    )
    return {
        "scene": scene_name,
        "seed": int(seed),
        "kind": "rj45_latch_unplug",
        "panel_origin_m": list(port_origin),
        "port": {
            "world_x": face_x_world,
            "world_y": round(port_origin[1] + 0.01, 4),
            "world_z": round(plug_z_world, 4),
            "catch_world_z": round(catch_z_world, 4),
        },
        "plug_body": name,
        "latch_body": f"{name}_latch",
        "latch_joint": f"{name}_latch_joint",
        "inserted_plug_origin_m": [plug_x_world, round(plug_y_world, 4), round(plug_z_world, 4)],
        "unplug_distance_m": 0.020,
        "dual": True,
        "force_limits_n": {k.split("__", 1)[1]: v for k, v in limits.items()},
        "note": "Evaluation-only ground truth; never expose to the model.",
    }


def _build_slip_scene(seed: int) -> dict[str, Any]:
    scene_name = "cable_slip_oily"
    room = B.make_room(
        "storage_room",
        seed,
        f"room_{scene_name}",
        width=4.6,
        depth=4.0,
        height=2.8,
        overrides={"lighting": "lab_bright"},
    )
    sc = B.Scene(f"rebot_rs_{scene_name}", room, seed)
    _add_common_env(sc, seed=seed, room_id=scene_name)
    # A single smooth/oily cable plug on the table (low housing friction) plus
    # a normal-friction reference plug; anchored chain.
    pts, pmeta = _cable_spawn_path("draped", 0.02, np.random.default_rng(seed))
    plug = _plug_rj45(sc.wb, "oily_plug", color="yellow", friction="0.065 0.008 0.002", force_limit_n=14.0)
    # Override collision geom friction for the plug colliders (already passed).
    chain = _add_chain_cable(
        sc.wb,
        "oily_cable",
        pts,
        cable_mat="app_cable_yellow",
        plug=plug,
        mass=0.00002,
        stiffness=0.006,
        damping=0.0002,
        collide=False,
        plug_quat_local="1 0 0 0",
    )
    # Normal reference plug at another y.
    pts2, _ = _cable_spawn_path("coiled", -0.20, np.random.default_rng(seed + 1))
    plug2 = _plug_rj45(sc.wb, "normal_plug", color="green", friction="2.0 0.05 0.01", force_limit_n=22.0)
    chain2 = _add_chain_cable(
        sc.wb,
        "normal_cable",
        pts2,
        cable_mat="app_cable_green",
        plug=plug2,
        mass=0.00002,
        stiffness=0.006,
        damping=0.0002,
        collide=False,
        plug_quat_local="1 0 0 0",
    )
    limits = {
        "force_limit_N__oily_plug": 14.0,
        "force_fragile_N__oily_plug": 18.0,
        "force_limit_N__normal_plug": 22.0,
        "force_fragile_N__normal_plug": 28.0,
    }
    custom = ET.SubElement(sc.root, "custom")
    for k, v in limits.items():
        ET.SubElement(custom, "numeric", {"name": k, "data": f"{v:g}"})
    sc.write(
        ASSETS / f"scene_{scene_name}.xml",
        f" Hardened low-friction slip scene (seed {seed}): oily smooth Ethernet plug with jointed cable "
        "chain and force limits for adaptive grip-force tests.",
    )
    return {
        "scene": scene_name,
        "seed": int(seed),
        "kind": "cable_slip",
        "oily_plug": {
            "plug_body": "oily_plug",
            "friction": 0.065,
            "force_limit_n": 14.0,
            "fragile_force_n": 18.0,
            "chain": chain,
            **pmeta,
        },
        "normal_plug": {
            "plug_body": "normal_plug",
            "friction": 2.0,
            "force_limit_n": 22.0,
            "fragile_force_n": 28.0,
            "chain": chain2,
        },
        "note": "Evaluation-only ground truth; never expose to the model.",
    }


def main() -> int:
    manifest_scenes: dict[str, Any] = {}
    manifest_scenes["cable_routing_a"] = _build_cable_routing(
        "cable_routing_a",
        9101,
        [
            {"cable_color": "blue", "spawn_mode": "draped", "spawn_y": -0.230, "target_port_index": 0},
            {"cable_color": "yellow", "spawn_mode": "suspended", "spawn_y": -0.100, "target_port_index": 1},
            {"cable_color": "green", "spawn_mode": "coiled", "spawn_y": 0.020, "target_port_index": 2},
        ],
    )
    # Variant B permutes the port label order (green, blue, white, yellow);
    # each coloured cable must go into its matching labelled port.
    manifest_scenes["cable_routing_b"] = _build_cable_routing(
        "cable_routing_b",
        9207,
        [
            {"cable_color": "blue", "spawn_mode": "coiled", "spawn_y": -0.085, "target_port_index": 1},
            {"cable_color": "yellow", "spawn_mode": "draped", "spawn_y": 0.065, "target_port_index": 3},
            {"cable_color": "green", "spawn_mode": "suspended", "spawn_y": -0.190, "target_port_index": 0},
        ],
        port_colors=["green", "blue", "white", "yellow"],
    )
    manifest_scenes["usb_port_matrix_a"] = _build_usb_matrix(
        "usb_port_matrix_a",
        9303,
        {
            "port_colors": ["blue", "yellow", "green", "white"],
            "cables": [
                {
                    "plug_kind": "usb_a",
                    "cable_color": "blue",
                    "spawn_mode": "draped",
                    "spawn_y": -0.160,
                    "target_port_index": 0,
                },
                {
                    "plug_kind": "usb_c",
                    "cable_color": "green",
                    "spawn_mode": "suspended",
                    "spawn_y": -0.050,
                    "target_port_index": 2,
                },
            ],
        },
    )
    manifest_scenes["usb_port_matrix_b"] = _build_usb_matrix(
        "usb_port_matrix_b",
        9409,
        {
            "port_colors": ["yellow", "blue", "white", "green"],
            "cables": [
                {
                    "plug_kind": "usb_a",
                    "cable_color": "yellow",
                    "spawn_mode": "coiled",
                    "spawn_y": -0.160,
                    "target_port_index": 0,
                },
                {
                    "plug_kind": "usb_c",
                    "cable_color": "green",
                    "spawn_mode": "draped",
                    "spawn_y": -0.025,
                    "target_port_index": 3,
                },
            ],
        },
    )
    manifest_scenes["rj45_latch_unplug"] = _build_latch_unplug(9501)
    manifest_scenes["cable_slip_oily"] = _build_slip_scene(9603)
    manifest = {
        "schema": "zion_agent.cable_scenarios.v1",
        "evaluation_only": True,
        "note": "Ground-truth manifests for evaluation/tests only; never exposed to the model.",
        "scenes": manifest_scenes,
    }
    out = ASSETS / "cable_scenarios.json"
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {len(manifest_scenes)} cable scenes + {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
