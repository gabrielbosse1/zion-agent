"""Physics-only task affordance upgrades (no visual debug markers/grip aids).

Generated task assets originally used simple collider approximations that
prevented realistic insertion/nesting/articulation (solid socket boxes, fixed
button caps, solid cup walls, oversized plug bounding boxes).  This module
applies deterministic, minimal *physical* collider upgrades when a task scene
is composed.  It deliberately adds no coloured target spheres, grip beads,
handles, markers or other visual debug geometry: policies must observe and
hold the real asset/connector geometry.  Optional per-task collider overrides
live under ``task_affordance_plugins/<task_id>.py`` and must likewise only
adjust realistic physical collision geometry (never add debug visuals).
"""

from __future__ import annotations

import importlib.util
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

CUP_ASSETS = {"stacking_cup_blue", "stacking_cup_red", "stacking_cup_yellow", "stacking_cup_white"}

# Local port/seat geometry metadata for assets (coordinates only; no scene
# geometry is emitted for these).  Kept as reference/measurement metadata for
# policies/verifiers that resolve a port using the observed fixture pose.
TARGET_FRAMES: dict[tuple[str, str], dict[str, Any]] = {
    ("pc_align_cpu_orientation_notch", "motherboard_atx"): {
        "pos": [-0.058, 0.020925, 0.0185],
        "normal": [0, 0, 1],
        "roll": [1, 0, 0],
    },
    ("elec_insert_eu_plug_into_strip", "power_strip_6outlet"): {
        "pos": [-0.01385, 0.006, 0.0445],
        "normal": [0, 0, 1],
        "roll": [1, 0, 0],
    },
    ("usb_plug_cable_into_charger_brick", "usb_charger_brick"): {
        "pos": [0.01, -0.0272, 0.013],
        "normal": [0, -1, 0],
        "roll": [1, 0, 0],
    },
    ("power_insert_us_plug_wall_outlet", "wall_outlet_duplex"): {
        "pos": [-0.012, -0.0093, 0.066],
        "normal": [0, -1, 0],
        "roll": [1, 0, 0],
    },
    ("audio_insert_35mm_headphone_plug", "audio_interface_usb"): {
        "pos": [0.014875, -0.0234, 0.010],
        "normal": [0, -1, 0],
        "roll": [1, 0, 0],
    },
    ("pcb_close_snapfit_case_lid", "pcb_enclosure_base"): {
        "pos": [0.0005, 0.0045, 0.036],
        "normal": [0, 0, 1],
        "roll": [1, 0, 0],
    },
    ("dual_stabilize_hub_insert_usb_cable", "usb_hub_tight_4port"): {
        "pos": [-0.0126, -0.0190, 0.007],
        "normal": [0, -1, 0],
        "roll": [1, 0, 0],
    },
    ("dual_stabilize_hub_insert_flash_drive", "usb_hub_tight_4port"): {
        "pos": [-0.0126, -0.0190, 0.007],
        "normal": [0, -1, 0],
        "roll": [1, 0, 0],
    },
    ("dual_stabilize_power_strip_insert_plug", "power_strip_6outlet"): {
        "pos": [-0.01385, 0.006, 0.0445],
        "normal": [0, 0, 1],
        "roll": [1, 0, 0],
    },
    ("dual_hold_audio_interface_insert_headphone", "audio_interface_usb"): {
        "pos": [0.014875, -0.0234, 0.010],
        "normal": [0, -1, 0],
        "roll": [1, 0, 0],
    },
    ("dual_hold_chassis_insert_nvme", "nvme_usb_enclosure"): {
        "pos": [-0.05625, 0.0, 0.009],
        "normal": [-1, 0, 0],
        "roll": [0, 1, 0],
    },
    ("new_place_demo", "pcb_enclosure_base"): {"pos": [0.0005, 0.0045, 0.036], "normal": [0, 0, 1], "roll": [1, 0, 0]},
    ("dual_hold_pcb_press_snapfit_lid", "pcb_enclosure_base"): {
        "pos": [0.0005, 0.0045, 0.036],
        "normal": [0, 0, 1],
        "roll": [1, 0, 0],
    },
    ("dual_bimanual_handoff_phone_reorient", "electronics_bench_mat"): {
        "pos": [0.11, 0.0, 0.014],
        "normal": [0, 0, 1],
        "roll": [1, 0, 0],
    },
    ("dual_bimanual_handoff_nvme_orientation", "nvme_usb_enclosure"): {
        "pos": [-0.05625, 0.0, 0.009],
        "normal": [-1, 0, 0],
        "roll": [0, 1, 0],
    },
    ("nvme_connect_via_cable_to_hub_awkward_rotation", "nvme_usb_enclosure"): {
        "pos": [-0.05625, 0.0, 0.009],
        "normal": [-1, 0, 0],
        "roll": [0, 1, 0],
    },
    ("hh_003_bottle_pour_into_mug", "ceramic_mug"): {"pos": [0.0, 0.0, 0.10], "normal": [0, 0, 1], "roll": [1, 0, 0]},
    ("din_terminal_tighten_screw_with_precision_driver", "terminal_block_din_4way"): {
        "pos": [-0.0057, -0.00425, 0.0375],
        "normal": [0, 0, 1],
        "roll": [1, 0, 0],
    },
    ("net_insert_ethernet_behind_patch_panel_crowded", "network_switch_8port"): {
        "pos": [0.09555, -0.0840, 0.02576],
        "normal": [0, -1, 0],
        "roll": [1, 0, 0],
    },
}

WORLD_TARGETS: dict[str, dict[str, Any]] = {
    "mech_ball_valve_inline_install": {
        "pos": [0.0040, -0.0549, 0.8010],
        "normal": [0, 0, 1],
        "roll": [0.996, 0.087, 0],
    },
}


def _col(
    prefix: str,
    name: str,
    typ: str,
    size: str,
    pos: str,
    mass: float = 0.01,
    quat: str | None = None,
    friction: str = "0.55 0.01 0.001",
) -> ET.Element:
    attrs = {
        "name": f"{prefix}__{name}",
        "type": typ,
        "size": size,
        "pos": pos,
        "group": "3",
        "contype": "1",
        "conaffinity": "1",
        "mass": f"{mass:.5g}",
        "friction": friction,
        "solref": "0.004 1",
        "solimp": "0.95 0.99 0.001",
    }
    if quat:
        attrs["quat"] = quat
    return ET.Element("geom", attrs)


def _box_el(prefix: str, name: str, center: list[float], half: list[float], mass: float = 0.01) -> ET.Element:
    return _col(
        prefix,
        name,
        "box",
        f"{half[0]:.6g} {half[1]:.6g} {half[2]:.6g}",
        f"{center[0]:.6g} {center[1]:.6g} {center[2]:.6g}",
        mass,
    )


def _hollow_remainder(
    body: ET.Element,
    prefix: str,
    name_prefix: str,
    box_center: list[float],
    box_half: list[float],
    p_hit: list[float],
    normal: list[float],
    window_half: list[float],
    depth: float,
    mass_frac: float = 1.0,
) -> list[str]:
    """Replace an axis-aligned box with the same box minus a port tunnel."""
    ax = max(range(3), key=lambda k: abs(float(normal[k])))
    sgn = 1.0 if float(normal[ax]) >= 0 else -1.0
    lo = [box_center[i] - box_half[i] for i in range(3)]
    hi = [box_center[i] + box_half[i] for i in range(3)]
    others = [i for i in range(3) if i != ax]
    o1, o2 = others
    w1 = [max(lo[o1], float(p_hit[o1]) - window_half[0]), min(hi[o1], float(p_hit[o1]) + window_half[0])]
    w2 = [max(lo[o2], float(p_hit[o2]) - window_half[1]), min(hi[o2], float(p_hit[o2]) + window_half[1])]
    if w1[1] - w1[0] < 1e-4 or w2[1] - w2[0] < 1e-4:
        return []
    front = hi[ax] if sgn > 0 else lo[ax]
    cav_a = sorted([front - sgn * min(depth, hi[ax] - lo[ax]), front])
    pieces: list[tuple[list[float] | None, dict[int, list[float]] | None]] = []
    if sgn > 0:
        if cav_a[0] - lo[ax] > 1e-4:
            pieces.append(([lo[ax], cav_a[0]], None))
    else:
        if hi[ax] - cav_a[1] > 1e-4:
            pieces.append(([cav_a[1], hi[ax]], None))
    a_range = cav_a
    if w1[0] - lo[o1] > 1e-4:
        pieces.append((None, {ax: a_range, o1: [lo[o1], w1[0]], o2: [lo[o2], hi[o2]]}))
    if hi[o1] - w1[1] > 1e-4:
        pieces.append((None, {ax: a_range, o1: [w1[1], hi[o1]], o2: [lo[o2], hi[o2]]}))
    if w2[0] - lo[o2] > 1e-4:
        pieces.append((None, {ax: a_range, o1: w1, o2: [lo[o2], w2[0]]}))
    if hi[o2] - w2[1] > 1e-4:
        pieces.append((None, {ax: a_range, o1: w1, o2: [w2[1], hi[o2]]}))
    out: list[str] = []
    for idx, (a_only, rng) in enumerate(pieces):
        if rng is None:
            rng = {ax: a_only, o1: [lo[o1], hi[o1]], o2: [lo[o2], hi[o2]]}
        center = [0.0, 0.0, 0.0]
        half = [0.0, 0.0, 0.0]
        for k in range(3):
            center[k] = 0.5 * (rng[k][0] + rng[k][1])
            half[k] = 0.5 * (rng[k][1] - rng[k][0])
        if min(half) <= 1e-5:
            continue
        nm = f"{name_prefix}_{idx}"
        body.append(_box_el(prefix, nm, center, half, mass=0.01 * mass_frac))
        out.append(nm)
    return out


SOCKET_SPECS: dict[str, dict[str, Any]] = {
    "usb_charger_brick": {"remove": "housing", "window": (0.0110, 0.0095), "depth": 0.018},
    "audio_interface_usb": {"remove": "housing", "window": (0.0105, 0.0105), "depth": 0.023},
    "usb_hub_tight_4port": {"remove": "body", "window": (0.0080, 0.0068), "depth": 0.022},
    "power_strip_6outlet": {"remove": "body", "window": (0.0300, 0.0280), "depth": 0.032},
    "wall_outlet_duplex": {"remove": "plate", "window": (0.027, 0.020), "depth": 0.022},
    "network_switch_8port": {"remove": "chassis", "window": (0.0110, 0.0100), "depth": 0.024},
    "nvme_usb_enclosure": {"remove": "__ALL_SHELLS__", "window": (0.0125, 0.0085), "depth": 0.024},
}


def _apply_socket_affordance(body: ET.Element, prefix: str, asset_id: str, frame: dict[str, Any] | None) -> None:
    if frame is None or asset_id not in SOCKET_SPECS:
        return
    spec = SOCKET_SPECS[asset_id]
    cols = [ch for ch in list(body) if ch.tag == "geom" and ch.get("group") == "3"]
    boxes: list[tuple[ET.Element, list[float], list[float]]] = []
    for ch in cols:
        try:
            pos = [float(v) for v in (ch.get("pos") or "0 0 0").split()]
            size = [float(v) for v in (ch.get("size") or "0 0 0").split()]
        except Exception:
            continue
        if ch.get("type") == "box":
            boxes.append((ch, pos, size))
    if not boxes:
        return
    if asset_id == "nvme_usb_enclosure":
        xs = [p[0] - h[0] for _, p, h in boxes] + [p[0] + h[0] for _, p, h in boxes]
        ys = [p[1] - h[1] for _, p, h in boxes] + [p[1] + h[1] for _, p, h in boxes]
        zs = [p[2] - h[2] for _, p, h in boxes] + [p[2] + h[2] for _, p, h in boxes]
        for ch, _, _ in boxes:
            body.remove(ch)
        center = [0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys)), 0.5 * (min(zs) + max(zs))]
        half = [0.5 * (max(xs) - min(xs)), 0.5 * (max(ys) - min(ys)), 0.5 * (max(zs) - min(zs))]
    else:
        key = str(spec.get("remove") or "")
        chosen = next((rec for rec in boxes if key in (rec[0].get("name") or "")), None)
        if chosen is None:
            chosen = max(boxes, key=lambda rec: rec[2][0] * rec[2][1] * rec[2][2])
        body.remove(chosen[0])
        center, half = chosen[1], chosen[2]
    _hollow_remainder(
        body,
        prefix,
        f"hollow_{asset_id}",
        center,
        half,
        [float(v) for v in frame["pos"]],
        [float(v) for v in frame["normal"]],
        list(spec["window"]),
        float(spec["depth"]),
    )


def _replace_colliders(body: ET.Element, prefix: str, asset_id: str, frame: dict[str, Any] | None = None) -> None:
    cols = [ch for ch in list(body) if ch.tag == "geom" and ch.get("group") == "3"]
    if frame is not None and asset_id in SOCKET_SPECS:
        _apply_socket_affordance(body, prefix, asset_id, frame)
        return
    if asset_id in CUP_ASSETS:
        for c in cols:
            body.remove(c)
        body.append(_col(prefix, "cup_bottom", "cylinder", "0.026 0.0015", "0 0 0.0015", 0.015))
        for ring, (rad, z) in enumerate(((0.0275, 0.015), (0.0340, 0.045), (0.0415, 0.075))):
            for k in range(10):
                ang = 2 * math.pi * k / 10.0
                x, y = rad * math.cos(ang), rad * math.sin(ang)
                quat = f"{math.cos(ang / 2):.6f} 0 0 {math.sin(ang / 2):.6f}"
                body.append(
                    _col(
                        prefix,
                        f"cup_wall_{ring}_{k}",
                        "box",
                        "0.0004 0.0094 0.016",
                        f"{x:.6g} {y:.6g} {z:.6g}",
                        0.000833,
                        quat=quat,
                        friction="0.55 0.01 0.001",
                    )
                )
        return
    if asset_id == "terminal_block_din_4way":
        for ch in list(body):
            nm = ch.get("name") or ""
            if ch.tag == "geom" and ("screw_1_" in nm or "screw_slot_1_" in nm):
                body.remove(ch)
        screw = ET.SubElement(body, "body", {"name": f"{prefix}_screw", "pos": "-0.0057 -0.00425 0.034"})
        ET.SubElement(
            screw,
            "joint",
            {
                "name": f"{prefix}_screw_joint",
                "type": "hinge",
                "axis": "0 0 1",
                "range": "0 1.75",
                "damping": "0.00008",
                "stiffness": "0.0",
                "frictionloss": "0.00001",
                "armature": "0.00005",
            },
        )
        ET.SubElement(screw, "inertial", {"pos": "0 0 0.002", "mass": "0.002", "diaginertia": "2e-8 2e-8 2e-8"})
        ET.SubElement(
            screw,
            "geom",
            {
                "type": "cylinder",
                "size": "0.0038 0.0015",
                "pos": "0 0 0.0015",
                "material": "mat_metal_steel",
                "group": "1",
                "contype": "0",
                "conaffinity": "0",
                "density": "0",
                "castshadow": "false",
                "name": f"{prefix}__screw_head_vis",
            },
        )
        ET.SubElement(
            screw,
            "geom",
            {
                "type": "box",
                "size": "0.0026 0.0007 0.0007",
                "pos": "0 0 0.0028",
                "material": "mat_port_dark",
                "group": "1",
                "contype": "0",
                "conaffinity": "0",
                "density": "0",
                "castshadow": "false",
                "name": f"{prefix}__screw_slot_vis",
            },
        )
        bar = _col(
            prefix, "screw_slot_col", "box", "0.0026 0.0007 0.0007", "0 0 0.0028", 0.0005, friction="0.9 0.02 0.002"
        )
        screw.append(bar)
        return
    if asset_id == "table_button_box":
        for c in cols:
            body.remove(c)
        body.append(
            _col(
                prefix, "button_base_col", "box", "0.035 0.03 0.015", "0 0.003 0.015", 0.08, friction="0.62 0.01 0.001"
            )
        )
        cap_geoms = [
            ch
            for ch in list(body)
            if ch.tag == "geom"
            and ch.get("group") != "3"
            and (
                "table_button_box_cap_" in (ch.get("name") or "")
                or "table_button_box_cap_top_" in (ch.get("name") or "")
            )
        ]
        for ch in cap_geoms:
            body.remove(ch)
        cap = ET.SubElement(body, "body", {"name": f"{prefix}_button_cap", "pos": "0 0 0"})
        ET.SubElement(
            cap,
            "joint",
            {
                "name": f"{prefix}_button_cap_joint",
                "type": "slide",
                "axis": "0 0 -1",
                "range": "0 0.006",
                "stiffness": "80",
                "damping": "0.35",
                "frictionloss": "0.02",
                "armature": "0.0005",
                "springref": "0",
            },
        )
        for ch in cap_geoms:
            cap.append(ch)
        cap.append(
            _col(
                prefix, "button_cap_col", "cylinder", "0.0145 0.005", "0 0.003 0.056", 0.005, friction="0.62 0.01 0.001"
            )
        )
        return
    if asset_id == "power_plug_us":
        for c in cols:
            body.remove(c)
        for ch in body:
            if ch.tag == "inertial":
                break
        # Faithful colliders matching the actual visual US plug geometry:
        # compact body + face plate and two slim brass prongs (plus earth pin).
        body.append(
            _col(
                prefix,
                "plug_body_col",
                "box",
                "0.019 0.015 0.016",
                "0 -0.02825 0.016",
                0.035,
                friction="0.55 0.01 0.001",
            )
        )
        body.append(
            _col(
                prefix,
                "plug_face_col",
                "box",
                "0.018 0.004 0.016",
                "0 -0.04525 0.016",
                0.010,
                friction="0.55 0.01 0.001",
            )
        )
        body.append(
            _col(
                prefix,
                "prong_0_col",
                "box",
                "0.00225 0.010 0.00325",
                "-0.01 -0.06025 0.018",
                0.002,
                friction="0.55 0.01 0.001",
            )
        )
        body.append(
            _col(
                prefix,
                "prong_1_col",
                "box",
                "0.00225 0.010 0.00325",
                "0.01 -0.06025 0.018",
                0.002,
                friction="0.55 0.01 0.001",
            )
        )
        return
    if asset_id == "power_plug_eu":
        for c in cols:
            body.remove(c)
        body.append(_col(prefix, "plug_body_col", "box", "0.019 0.015 0.015", "0 -0.02625 0.015", 0.050))
        body.append(_col(prefix, "plug_face_col", "box", "0.020 0.005 0.018", "0 -0.04425 0.018", 0.010))
        body.append(_col(prefix, "plug_rear_col", "box", "0.018 0.016 0.015", "0 -0.002 0.016", 0.020))
        body.append(
            _col(
                prefix,
                "prong_0_col",
                "box",
                "0.0025 0.010 0.0025",
                "-0.009 -0.06225 0.018",
                0.003,
                friction="0.6 0.01 0.001",
            )
        )
        body.append(
            _col(
                prefix,
                "prong_1_col",
                "box",
                "0.0025 0.010 0.0025",
                "0.009 -0.06225 0.018",
                0.003,
                friction="0.6 0.01 0.001",
            )
        )
        for ch in body:
            if ch.tag == "inertial":
                ch.set("pos", "0 -0.026 0.012")
        return
    if asset_id == "usb_cable_usbc":
        for c in cols:
            if "usb_c_shell" in (c.get("name") or "") or "usb_a_shell" in (c.get("name") or ""):
                body.remove(c)
        for c in list(body):
            nm = c.get("name") or ""
            if c.tag == "geom" and c.get("group") == "3" and "run_a" in nm:
                c.set("size", "0.0465 0.005 0.007")
                c.set("pos", "-0.0825 0 0.007")
                c.set("friction", "2.0 0.05 0.01")
            if c.tag == "geom" and c.get("group") == "3" and "run_b" in nm:
                c.set("size", "0.05 0.005 0.007")
                c.set("pos", "0.01375 0 0.007")
                c.set("friction", "2.0 0.05 0.01")
        body.append(
            _col(
                prefix,
                "usb_c_shell_col",
                "box",
                "0.011 0.005 0.004",
                "-0.13625 0 0.005",
                0.006,
                friction="2.0 0.05 0.01",
            )
        )
        body.append(
            _col(
                prefix, "usb_a_boot_col", "box", "0.007 0.007 0.006", "0.11875 0 0.006", 0.02, friction="2.0 0.05 0.01"
            )
        )
        return


def _apply_task_collider_plugin(body: ET.Element, prefix: str, asset_id: str, task_id: str) -> None:
    if not task_id:
        return
    path = Path(__file__).with_name("task_affordance_plugins") / f"{task_id}.py"
    if not path.is_file():
        return
    spec = importlib.util.spec_from_file_location(f"_aff_plugin_{task_id}", path)
    if spec is None or spec.loader is None:
        return
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fn = getattr(mod, "apply", None)
    if callable(fn):
        fn(body, prefix, asset_id)


def apply_task_affordances(body: ET.Element, prefix: str, asset_id: str, task_id: str) -> None:
    """Apply physics-only collider upgrades for a copied asset body (no markers)."""
    frame = TARGET_FRAMES.get((task_id, asset_id))
    _replace_colliders(body, prefix, asset_id, frame)
    _apply_task_collider_plugin(body, prefix, asset_id, task_id)


def world_target_geoms(task_id: str, worldbody: ET.Element) -> None:
    """No scene-level visual marker geometry is emitted."""
    return None
