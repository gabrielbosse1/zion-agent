#!/usr/bin/env python3
"""Run the hardened cable/port/unplug/slip stress suite and write evidence JSON.

Exercises the real MuJoCo scenes with deterministic probes (evaluation only):

* cable chain geometry after settle: anchors, segment counts, vertical spans,
  draped/coiled/suspended plug heights (proof cables do not collapse like
  rigid bricks), and a flex probe (plug rises while anchor stays fixed).
* randomized variants: spawn modes/positions/port-label permutations differ.
* multi-port Ethernet matching: each coloured cable assigned to matching port;
  distinct assigned ports; geometry fits.
* USB-A/USB-C matrix: tight 24 mm pitch, type-specific tunnel sizes, type and
  label matching; USB-A nose cannot fit a USB-C tunnel.
* RJ45 latch unplug: 8 N pull without depression is caught (<6 mm), with latch
  depressed extracts >12 mm.
* slippery/oily plug: closed-loop adaptive grip (low force slips/drops -> force
  recommendation within per-object limit -> re-grasp at suggestion -> lift holds,
  no damage).

Run::

    MUJOCO_GL=egl .venv/bin/python scripts/cable_stress_suite.py
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import mujoco
import numpy as np

from zion_agent.app import HarnessApp
from zion_agent.config import AppConfig
from zion_agent.mathutil import quat_mul, quat_rotate
from zion_agent.robots.registry import RobotRegistry
from zion_agent.sim.cable_scenarios import (
    cable_shape_report,
    evaluate_latch_unplug,
    load_cable_scenarios,
    scene_manifest,
)
from zion_agent.sim.engine import MuJoCoEngine
from zion_agent.vla.demonstration import ORIENTATION_CANDIDATES


def cable_stress() -> dict[str, Any]:
    manifest = load_cable_scenarios()
    out: dict[str, Any] = {"manifest_schema": manifest["schema"], "scenes": {}}
    # Cable shape/settle/flex reports.
    flex_result = None
    for scene in ("cable_routing_a", "cable_routing_b", "usb_port_matrix_a", "usb_port_matrix_b"):
        cfg = AppConfig()
        system, engine = RobotRegistry.create_system(f"sim://rebot_b601_rs/{scene}", cfg)
        try:
            system.connect_all()
            engine.settle(0.5)
            shape = cable_shape_report(engine, scene)
            out["scenes"][scene] = {
                "shape": shape,
                "finite_state": bool(np.all(np.isfinite(engine.data.qpos))),
                "initial_collision_free": bool(engine.check_collision().get("collision_free")),
            }
            if scene == "cable_routing_a":
                body = shape["cables"][0]["plug"]
                color = scene_manifest(scene)["cables"][0]["cable_color"]
                anchor_name = f"cable_{color}_anchor"
                before = np.asarray(engine.body_pose(body)["position_m"])
                anchor_before = np.asarray(engine.body_position(anchor_name))
                bid = int(mujoco.mj_name2id(engine.model, mujoco.mjtObj.mjOBJ_BODY, body))
                for _ in range(200):
                    engine.data.xfrc_applied[bid][:3] = [0.0, 0.0, 1.5]
                    engine.step(1)
                engine.data.xfrc_applied[:] = 0.0
                after = np.asarray(engine.body_pose(body)["position_m"])
                anchor_after = np.asarray(engine.body_position(anchor_name))
                flex_result = {
                    "scene": scene,
                    "plug": body,
                    "plug_dz_m": round(float(after[2] - before[2]), 4),
                    "anchor_drift_m": round(float(np.linalg.norm(anchor_after - anchor_before)), 8),
                    "anchor_fixed": bool(np.linalg.norm(anchor_after - anchor_before) < 1e-6),
                    "plug_moved": bool(after[2] - before[2] > 0.01),
                }
        finally:
            try:
                system.disconnect_all()
            except Exception:
                pass
            engine.close()
    out["flex_probe"] = flex_result
    # Routing/USB matching checks.
    for scene in ("cable_routing_a", "cable_routing_b"):
        m = scene_manifest(scene)
        assignments = [
            {
                "cable_color": c["cable_color"],
                "spawn_mode": c["spawn_mode"],
                "spawn_y": c["spawn_y"],
                "target_port_index": c["target_port_index"],
                "target_port_color": m["ports"][c["target_port_index"]]["label_color"],
                "color_matches": m["ports"][c["target_port_index"]]["label_color"] == c["cable_color"],
            }
            for c in m["cables"]
        ]
        out["scenes"][scene]["routing"] = {
            "assignments": assignments,
            "all_color_matched": all(a["color_matches"] for a in assignments),
            "distinct_ports": len({a["target_port_index"] for a in assignments}) == len(assignments),
            "variant_permutation": [p["label_color"] for p in m["ports"]],
        }
    usb_geom = {}
    for scene in ("usb_port_matrix_a", "usb_port_matrix_b"):
        m = scene_manifest(scene)
        ports = m["ports"]
        by_kind = {p["kind"]: p for p in ports}
        usb_geom[scene] = {
            "pitch_m": m["port_pitch_m"],
            "port_kinds": [p["kind"] for p in ports],
            "port_colors": [p["label_color"] for p in ports],
            "tunnel_usb_a_m": [by_kind["usb_a"]["tunnel_w_m"], by_kind["usb_a"]["tunnel_h_m"]],
            "tunnel_usb_c_m": [by_kind["usb_c"]["tunnel_w_m"], by_kind["usb_c"]["tunnel_h_m"]],
            "usb_a_into_usb_c_blocked": bool(by_kind["usb_a"]["tunnel_w_m"] > by_kind["usb_c"]["tunnel_w_m"]),
            "assignments": [
                {
                    "plug": c["plug_body"],
                    "plug_kind": c["plug_kind"],
                    "target_port": c["target_port_index"],
                    "port_kind": ports[c["target_port_index"]]["kind"],
                    "port_color": ports[c["target_port_index"]]["label_color"],
                    "kind_matches": c["plug_kind"] == ports[c["target_port_index"]]["kind"],
                    "label_matches": c["cable_color"] == ports[c["target_port_index"]]["label_color"],
                }
                for c in m["cables"]
            ],
        }
        usb_geom[scene]["all_match"] = all(
            a["kind_matches"] and a["label_matches"] for a in usb_geom[scene]["assignments"]
        )
    out["usb_matrix"] = usb_geom
    # Latch unplug mechanics.
    lm = scene_manifest("rj45_latch_unplug")
    mounts = [
        {"name": "left", "pos": [0.22, -0.52, 0.0], "yaw_deg": 90.0},
        {"name": "right", "pos": [0.52, -0.52, 0.0], "yaw_deg": 90.0},
    ]

    def latch_pull(depress: bool, force_n: float = 8.0, steps: int = 250) -> dict[str, Any]:
        e = MuJoCoEngine("rj45_latch_unplug", robots=mounts, width=100, height=80)
        try:
            e.reset()
            e.settle(0.25)
            bid = int(mujoco.mj_name2id(e.model, mujoco.mjtObj.mjOBJ_BODY, lm["plug_body"]))
            j = e.model.joint(lm["latch_joint"])
            q_latch0 = float(e.data.qpos[j.qposadr[0]])
            for _ in range(steps):
                if depress:
                    e.data.qpos[j.qposadr[0]] = -0.40
                    e.data.qvel[j.dofadr[0] : j.dofadr[0] + 3] = 0.0
                e.data.xfrc_applied[bid][:3] = [-abs(force_n), 0.0, 0.0]
                e.step(1)
            e.data.xfrc_applied[:] = 0.0
            ev = evaluate_latch_unplug(e)
            ev["pull_force_n"] = abs(force_n)
            ev["latch_q0_rad"] = round(q_latch0, 4)
            ev["latch_q_end_rad"] = round(float(e.data.qpos[j.qposadr[0]]), 4)
            return ev
        finally:
            e.close()

    engaged = latch_pull(False)
    depressed = latch_pull(True)
    out["latch_unplug"] = {
        "engaged_pull": engaged,
        "depressed_pull": depressed,
        "blocked_without_depression": bool(not engaged["ok"]),
        "extracts_when_depressed": bool(depressed["ok"]),
        "engineered_catch_releases": bool(engaged["ok"] is False and depressed["ok"] is True),
    }
    # Slippery plug adaptive grip closed loop.
    tmp = Path(tempfile.mkdtemp(prefix="cable_slip_"))
    cfg = AppConfig()
    cfg.storage.data_dir = str(tmp)
    cfg.storage.config_file = str(tmp / "config.yaml")
    cfg.perception.provider = "fallback"
    cfg.vla.backend = "none"
    cfg.robot = "sim://rebot_b601_rs/cable_slip_oily"
    cfg.sim.render_width = 160
    cfg.sim.render_height = 120
    app = HarnessApp(cfg)
    app.start()
    try:
        robot, eng = app.robot, app.engine
        m = scene_manifest("cable_slip_oily")
        eng.reset()
        eng.settle(0.1)
        app.call_tool("move_ready", {}, origin="test")
        app.call_tool("set_gripper", {"open_percent": 100}, origin="test")
        pose = eng.body_pose("oily_plug")
        x, y, _ = pose["position_m"]
        xw = quat_rotate(pose["quaternion_wxyz"], [1.0, 0.0, 0.0])
        yaw = math.atan2(float(xw[1]), float(xw[0]))
        qy = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
        quat = [float(v) for v in quat_mul(qy, ORIENTATION_CANDIDATES[0])]

        def approach() -> None:
            app.call_tool(
                "move_to_pose", {"x": x, "y": y, "z": 0.20, "quaternion": quat, "duration_s": 0.25}, origin="test"
            )
            app.call_tool("set_gripper", {"open_percent": 100}, origin="test")
            app.call_tool(
                "move_to_pose", {"x": x, "y": y, "z": 0.110, "quaternion": quat, "duration_s": 0.18}, origin="test"
            )

        approach()
        g1 = app.call_tool(
            "grasp_object",
            {"target_force_n": 1.5, "step_percent": 3, "fine_step_percent": 1, "timeout_s": 6},
            origin="test",
        )
        robot.get_force_telemetry()
        app.call_tool("move_relative", {"dx": 0, "dy": 0, "dz": 0.05, "duration_s": 0.25}, origin="test")
        tel1 = robot.get_force_telemetry()
        z1 = float(eng.body_pose("oily_plug")["position_m"][2])
        a1 = app.call_tool("assess_grip_stability", {"regrasp": True}, origin="test")
        target = float(a1.data["suggested_target_force_n"])
        approach()
        g2 = app.call_tool(
            "grasp_object",
            {"target_force_n": target, "step_percent": 3, "fine_step_percent": 1, "timeout_s": 8},
            origin="test",
        )
        app.call_tool("move_relative", {"dx": 0, "dy": 0, "dz": 0.05, "duration_s": 0.25}, origin="test")
        tel2 = robot.get_force_telemetry()
        a2 = app.call_tool("assess_grip_stability", {}, origin="test")
        z2 = float(eng.body_pose("oily_plug")["position_m"][2])
        out["slip_adaptation"] = {
            "force_limit_n": m["oily_plug"]["force_limit_n"],
            "fragile_force_n": m["oily_plug"]["fragile_force_n"],
            "low_grip_target_n": 1.5,
            "low_grip_actual_force_n": g1.data.get("contact_force_n"),
            "low_grip_lift_plug_z_m": round(z1, 4),
            "slip_detected": bool(tel1.get("slip")),
            "low_grip_assessment": {
                k: a1.data.get(k)
                for k in (
                    "slip_detected",
                    "slip_active",
                    "current_force_n",
                    "safe_max_force_n",
                    "recommended_action",
                    "suggested_target_force_n",
                )
            },
            "adapted_force_target_n": target,
            "adapted_actual_force_n": g2.data.get("contact_force_n"),
            "adapted_lift_plug_z_m": round(z2, 4),
            "lifted": bool(z2 - z1 > 0.02),
            "final_assessment": {k: a2.data.get(k) for k in ("slip_detected", "current_force_n", "recommended_action")},
            "within_force_limit": bool(float(g2.data.get("contact_force_n") or 0.0) < m["oily_plug"]["force_limit_n"]),
            "damage": tel2.get("damage", {}),
            "no_damage": bool(not (tel2.get("damage") or {}).get("damaged")),
        }
    finally:
        app.shutdown()
    checks = [
        out["flex_probe"]["plug_moved"] and out["flex_probe"]["anchor_fixed"],
        all(v["initial_collision_free"] for v in out["scenes"].values()),
        all(
            v["routing"]["all_color_matched"] and v["routing"]["distinct_ports"]
            for k, v in out["scenes"].items()
            if "routing" in v
        ),
        all(v["all_match"] and v["usb_a_into_usb_c_blocked"] for v in usb_geom.values()),
        out["latch_unplug"]["engineered_catch_releases"],
        out["slip_adaptation"]["slip_detected"]
        and out["slip_adaptation"]["lifted"]
        and out["slip_adaptation"]["within_force_limit"]
        and out["slip_adaptation"]["no_damage"],
    ]
    out["ok"] = all(checks)
    out["checks"] = checks
    return out


def main() -> int:
    t0 = time.time()
    result = {
        "schema": "zion_agent.cable_stress_results.v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **cable_stress(),
        "elapsed_s": round(time.time() - t0, 2),
    }
    out = ROOT / "runtime" / "evidence" / "cable_stress_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {"ok": result["ok"], "checks": result["checks"], "elapsed_s": result["elapsed_s"], "out": str(out)},
            indent=2,
        )
    )
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
