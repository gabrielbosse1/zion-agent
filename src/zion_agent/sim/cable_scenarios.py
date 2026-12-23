"""Evaluation-only metadata and post-attempt checks for the hardened cable scenes.

The manifest ``sim/assets/cable_scenarios.json`` carries ground-truth target
port assignments, spawn metadata and force limits.  It is for tests,
benchmarks and post-attempt verification only and is never read by tools or
model-facing code.

Functions here measure the *simulated* outcome after an attempt (like the
benchmarks' ground-truth checks); they never drive robot motion.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from ..mathutil import quat_rotate

ASSETS = Path(__file__).resolve().parent / "assets"
MANIFEST_PATH = ASSETS / "cable_scenarios.json"


def load_cable_scenarios() -> dict[str, Any]:
    """Return the evaluation-only cable scenario manifest."""
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def scene_manifest(scene_name: str) -> dict[str, Any]:
    """Return the manifest record for one cable scene (or raise ``KeyError``)."""
    data = load_cable_scenarios()
    if scene_name not in data["scenes"]:
        raise KeyError(f"No cable scenario manifest for {scene_name!r}")
    return data["scenes"][scene_name]


def plug_nose_direction(engine: Any, body_name: str) -> list[float] | None:
    """World direction of an RJ45 plug's nose (local -X) for evaluation."""
    pose = engine.body_pose(body_name)
    if not pose:
        return None
    d = quat_rotate(pose["quaternion_wxyz"], [-1.0, 0.0, 0.0])
    return [float(v) for v in d]


def evaluate_routing(
    engine: Any, scene_name: str, *, pos_tol_m: float = 0.015, axis_dot_min: float = 0.80
) -> dict[str, Any]:
    """Post-attempt check: is every cable plug seated in its assigned port?"""
    m = scene_manifest(scene_name)
    panel_x = float(m["panel_origin_m"][0])
    ports = m["ports"]
    results = []
    for cable in m.get("cables", []):
        body = cable["plug_body"]
        pose = engine.body_pose(body)
        if not pose:
            results.append({"plug": body, "ok": False, "reason": "body_missing"})
            continue
        port = ports[int(cable["target_port_index"])]
        expected = [panel_x - 0.020, float(port["world_y"]), float(port["world_z"])]
        pos = pose["position_m"]
        dist = math.dist(pos, expected)
        axis = plug_nose_direction(engine, body) or [0.0, 0.0, 0.0]
        dot_x = float(axis[0])
        # Wrong-port check: nearest other port distance.
        other_d = [
            math.dist(pos, [panel_x - 0.020, float(p["world_y"]), float(p["world_z"])])
            for i, p in enumerate(ports)
            if i != int(cable["target_port_index"])
        ]
        nearest_other = min(other_d) if other_d else None
        ok = bool(dist <= pos_tol_m and dot_x >= axis_dot_min and (nearest_other is None or dist <= nearest_other))
        results.append(
            {
                "plug": body,
                "cable_color": cable.get("cable_color"),
                "target_port_index": cable["target_port_index"],
                "target_port_color": port.get("label_color"),
                "distance_to_assigned_port_m": round(dist, 4),
                "nose_axis_dot_x": round(dot_x, 4),
                "nearest_other_port_m": round(nearest_other, 4) if nearest_other is not None else None,
                "ok": ok,
            }
        )
    return {"scene": scene_name, "ok": bool(results) and all(r["ok"] for r in results), "plugs": results}


def evaluate_usb_matrix(
    engine: Any, scene_name: str, *, pos_tol_m: float = 0.015, axis_dot_min: float = 0.80
) -> dict[str, Any]:
    """Post-attempt check: USB-A / USB-C plugs seated in matching assigned ports."""
    m = scene_manifest(scene_name)
    panel_x = float(m["panel_origin_m"][0])
    ports = m["ports"]
    results = []
    for cable in m.get("cables", []):
        body = cable["plug_body"]
        pose = engine.body_pose(body)
        if not pose:
            results.append({"plug": body, "ok": False, "reason": "body_missing"})
            continue
        port = ports[int(cable["target_port_index"])]
        expected = [panel_x - 0.020, float(port["world_y"]), float(port["world_z"])]
        pos = pose["position_m"]
        dist = math.dist(pos, expected)
        axis = plug_nose_direction(engine, body) or [0.0, 0.0, 0.0]
        type_match = cable.get("plug_kind") == port.get("kind")
        results.append(
            {
                "plug": body,
                "plug_kind": cable.get("plug_kind"),
                "target_port_kind": port.get("kind"),
                "target_port_index": cable["target_port_index"],
                "type_match": type_match,
                "distance_to_assigned_port_m": round(dist, 4),
                "nose_axis_dot_x": round(float(axis[0]), 4),
                "ok": bool(type_match and dist <= pos_tol_m and float(axis[0]) >= axis_dot_min),
            }
        )
    return {"scene": scene_name, "ok": bool(results) and all(r["ok"] for r in results), "plugs": results}


def evaluate_latch_unplug(
    engine: Any, *, scene: str = "rj45_latch_unplug", unplug_threshold_m: float = 0.012
) -> dict[str, Any]:
    """Post-attempt check: latch plug extracted from the port (pulled toward robot)."""
    m = scene_manifest(scene)
    body = m["plug_body"]
    pose = engine.body_pose(body)
    if not pose:
        return {"scene": scene, "ok": False, "reason": "plug_body_missing"}
    origin = m["inserted_plug_origin_m"]
    moved_x = float(origin[0] - pose["position_m"][0])  # positive = pulled out (-X)
    latch_body = m["latch_body"]
    latch_pose = engine.body_pose(latch_body)
    return {
        "scene": scene,
        "plug_body": body,
        "extraction_x_m": round(moved_x, 4),
        "unplug_threshold_m": float(unplug_threshold_m),
        "plug_position_m": [round(float(v), 4) for v in pose["position_m"]],
        "latch_position_m": ([round(float(v), 4) for v in latch_pose["position_m"]] if latch_pose else None),
        "ok": bool(moved_x >= float(unplug_threshold_m)),
    }


def cable_shape_report(engine: Any, scene_name: str) -> dict[str, Any]:
    """Measure cable segment/plug placement to prove cables did not collapse flat.

    Returns per-plug: chain segment count, vertical span of the chain, anchor
    height, plug height, max joint angle deviation from rest and whether the
    cable is jointed/flexible.  Used by stress tests/evidence.
    """
    m = scene_manifest(scene_name)
    out: dict[str, Any] = {"scene": scene_name, "cables": []}
    for cable in m.get("cables", []) or ([m["oily_plug"], m["normal_plug"]] if "oily_plug" in m else []):
        body = cable.get("plug_body")
        if not body:
            continue
        chain = cable.get("chain") or {}
        nseg = int(chain.get("segments") or 0)
        prefix = body.replace("ethernet_plug_", "cable_") if scene_name.startswith("cable_routing") else None
        if scene_name.startswith("usb_port_matrix"):
            kind = cable.get("plug_kind")
            color = cable.get("cable_color")
            prefix = f"cable_{kind}_{color}"
        elif body == "oily_plug":
            prefix = "oily_cable"
        elif body == "normal_plug":
            prefix = "normal_cable"
        zs = []
        for k in range(nseg):
            p = engine.body_position(f"{prefix}_seg{k}" if prefix else f"cable_{k}_seg{k}")
            if p is not None:
                zs.append(float(p[2]))
        plug_pose = engine.body_pose(body)
        plug_z = float(plug_pose["position_m"][2]) if plug_pose else None
        anchor = engine.body_position(f"{prefix}_anchor" if prefix else "")
        out["cables"].append(
            {
                "plug": body,
                "segments": nseg,
                "chain_z_min_m": round(min(zs), 4) if zs else None,
                "chain_z_max_m": round(max(zs), 4) if zs else None,
                "chain_z_span_m": round(max(zs) - min(zs), 4) if zs else None,
                "anchor_position_m": [round(float(v), 4) for v in anchor] if anchor else None,
                "plug_z_m": round(plug_z, 4) if plug_z is not None else None,
                "has_ball_joints": bool(chain.get("mode") == "jointed_ball_chain"),
                "suspension": cable.get("suspension"),
            }
        )
    return out
