#!/usr/bin/env python3
"""Automated reachability, inter-robot collision and force-limit smoke tests.

Two scopes:

1. **Whole expanded task library (static/compile-only)** – consumes
   ``library/manifests/validation_report_tasks.json`` produced by
   ``validate_task_library.py``: every task scene carries analytic reachability
   envelopes, robot base placement checks, inter-robot base/workspace overlap
   checks for dual scenes, and per-body force/torque limit metadata.  Physics
   is NOT stepped for all 1049 variations on the notebook (AGENTS.md §33).
2. **Registered harness simulation suite** – builds every scene in
   :func:`zion_agent.sim.scenes.list_scenes` with its real robot arm(s) in
   MuJoCo (shared engine for dual-arm scenes), verifies state/telemetry,
   checks current collision state, solves IK for a reachable workspace target,
   confirms inter-robot collision detection on dual scenes (negative test), and
   verifies force-limit metadata/overload damage + reset behaviour.

Run::

    MUJOCO_GL=egl .venv/bin/python scripts/assets/validate_simulation_suite.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from zion_agent.config import AppConfig
from zion_agent.robots.registry import RobotRegistry
from zion_agent.sim.scenes import list_scenes

LIB = ROOT / "library"
OUT = ROOT / "docs" / "evidence" / "sim_realism"


def _load(p: Path) -> dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8"))


def validate_library_static() -> dict[str, Any]:
    report = _load(LIB / "manifests" / "validation_report_tasks.json")
    tasks = _load(LIB / "manifests" / "tasks.json")["tasks"]
    scenes = _load(LIB / "manifests" / "task_scenes.json")["scenes"]
    dual_tasks = [t for t in tasks if int(t.get("robot_count", 1) or 1) == 2]
    dual_scenes = [s for s in scenes if s.get("dual_robot")]
    single_scenes = [s for s in scenes if not s.get("dual_robot")]
    problems: list[str] = []
    if not report.get("ok"):
        problems.append("task validation report not ok")
    if not report.get("reachability_checked") or not report.get("force_limits_checked"):
        problems.append("task validation report missing reachability/force checks")
    if len(dual_tasks) < 8 or len(dual_scenes) < 16:
        problems.append("dual-robot task/scene coverage too small")
    bad_reach = [s["scene_id"] for s in scenes if not (s.get("validation", {}).get("reachability") or {}).get("ok")]
    if bad_reach:
        problems.append(f"reachability failed for {len(bad_reach)} scenes")
    bad_force = [s["scene_id"] for s in scenes if not s.get("validation", {}).get("force_limits_checked")]
    if bad_force:
        problems.append(f"force limit metadata missing for {len(bad_force)} scenes")
    no_inter = [s["scene_id"] for s in dual_scenes if not s.get("validation", {}).get("inter_robot_static_checked")]
    if no_inter:
        problems.append(f"dual static inter-robot check missing for {len(no_inter)} scenes")
    # Aggregate workspace overlap / gap stats from saved params.
    overlaps = []
    min_gaps = []
    for s in scenes:
        v = s.get("validation", {}).get("reachability", {})
        ov = v.get("workspace_overlap") or {}
        if ov.get("dual"):
            overlaps.append(float(ov.get("overlap_area_m2", 0.0)))
        g = v.get("min_neighbor_gap_m")
        if g is not None:
            min_gaps.append(float(g))
    return {
        "ok": not problems,
        "problems": problems,
        "tasks_total": len(tasks),
        "tasks_ok": int(report.get("summary", {}).get("tasks_ok", 0)),
        "scenes_total": len(scenes),
        "scenes_ok": int(report.get("summary", {}).get("task_scenes_ok", 0)),
        "single_robot_scenes": len(single_scenes),
        "dual_robot_tasks": len(dual_tasks),
        "dual_robot_scenes": len(dual_scenes),
        "reachability_ok_scenes": len(scenes) - len(bad_reach),
        "force_limit_ok_scenes": len(scenes) - len(bad_force),
        "inter_robot_static_ok_dual_scenes": len(dual_scenes) - len(no_inter),
        "dual_workspace_overlap_area_m2_range": [round(min(overlaps), 5), round(max(overlaps), 5)]
        if overlaps
        else None,
        "min_neighbor_gap_m_range": [round(min(min_gaps), 4), round(max(min_gaps), 4)] if min_gaps else None,
        "physics_stepped": False,
        "reachability_method": "analytic conservative ReBot B601-RS envelope + placement checks",
        "note": (
            "Per AGENTS.md §33 the 1049 task-scene variations are compile/static-validated "
            "on this notebook; full IK/physics sweeps belong to the dedicated PC."
        ),
    }


def _scene_ground_truth(spec: Any) -> dict[str, Any]:
    if not spec.library_scene_id:
        return {}
    p = LIB / "task_scenes" / spec.library_scene_id / "ground_truth.json"
    return _load(p) if p.is_file() else {}


def validate_scene(spec: Any) -> dict[str, Any]:
    t0 = time.time()
    cfg = AppConfig()
    cfg.sim.render_width = 160
    cfg.sim.render_height = 120
    rid = f"sim://rebot_b601_rs/{spec.name}"
    from zion_agent.robots.rebot_b601_config import parity_report

    parity = parity_report()
    result: dict[str, Any] = {
        "scene": spec.name,
        "library_scene_id": spec.library_scene_id or None,
        "expected_dual": bool(spec.dual),
        "robot_model": "rebot_b601_rs",
        "robot_model_files_ok": bool(parity["files"]["ok"]),
        "robot_parity_ok": bool(parity["ok"]),
        "joint_limits_deg": {j: list(v) for j, v in parity["kinematics"]["effective_limits_deg"].items()},
        "lerobot_robot_type": parity["lerobot_robot_type"],
        "checks": {},
        "problems": [],
    }
    if not parity["ok"]:
        result["problems"].append("robot model/LeRobot parity report failed")
    system = engine = None
    try:
        system, engine = RobotRegistry.create_system(rid, cfg)
        expected_arms = ("left", "right") if spec.dual else ("main",)
        if tuple(system.arm_names) != expected_arms:
            result["problems"].append(f"arm_names {system.arm_names} != {expected_arms}")
        result["arm_names"] = list(system.arm_names)
        result["dual"] = bool(system.is_dual)
        system.connect_all()
        # Per-arm state, telemetry and current collision check.
        states = system.get_states()
        for arm_id, robot in system.items():
            st = states.get(arm_id, {})
            if "joint_positions_deg" not in st:
                result["problems"].append(f"state missing for arm {arm_id}")
            tel = robot.get_force_telemetry()
            for key in (
                "force_source",
                "applied_force_n",
                "torque_nm",
                "contact_impulses_ns",
                "overload",
                "slip",
                "damage",
            ):
                if key not in tel:
                    result["problems"].append(f"telemetry missing {key} for {arm_id}")
            coll = robot.check_collision()
            if not coll.get("supported"):
                result["problems"].append(f"collision check unsupported for {arm_id}")
            result["checks"][f"collision_{arm_id}"] = {
                "collision_free": coll.get("collision_free"),
                "collisions": len(coll.get("collisions", [])),
                "self_collisions": len(coll.get("self_collisions", [])),
                "inter_robot_collisions": len(coll.get("inter_robot_collisions", [])),
            }
            if not coll.get("collision_free"):
                result["problems"].append(
                    f"collision at initial pose on {arm_id}: "
                    f"{coll.get('collisions')[:2]} {coll.get('self_collisions')[:2]}"
                )
        # Force limits / overload damage smoke test (deterministic synthetic contact, then reset).
        gt = _scene_ground_truth(spec)
        limits = gt.get("force_limits") or engine.get_info().get("force_limits") or {}
        result["checks"]["force_limits"] = {
            "bodies": len(limits),
            "telemetry_limits_loaded": bool(engine._force_limits),
        }
        if spec.library_scene_id and not limits:
            result["problems"].append("library scene has no force limit metadata")
        if engine._force_monitor is not None:
            probe_body = next(iter(limits.keys()), "scene_object_01")
            lim_val = float((limits.get(probe_body) or {}).get("max_force_n", 20.0))
            engine._force_monitor.evaluate(
                [{"body": probe_body, "force_n": lim_val * 4.0, "torque_nm": lim_val}], dt=0.1
            )
            tel_dmg = engine.get_force_telemetry()
            okay_dmg = bool(tel_dmg.get("damage", {}).get("damaged")) and bool(tel_dmg.get("overload"))
            if not okay_dmg:
                result["problems"].append("force overload did not produce damage telemetry")
            engine.reset()
            tel_clear = engine.get_force_telemetry()
            if tel_clear.get("damage", {}).get("damaged"):
                result["problems"].append("force damage state not cleared by reset")
            result["checks"]["force_overload_damage_reset"] = {
                "triggered": okay_dmg,
                "cleared_on_reset": not tel_clear.get("damage", {}).get("damaged"),
                "probe_body": probe_body,
                "probe_force_n": round(lim_val * 4.0, 2),
            }
        # IK reachability smoke test for a reachable workspace target (position-only IK).
        target = None
        target_source = ""
        if gt.get("objects"):
            o = gt["objects"][0]
            pose = o.get("pose", {})
            z = float(pose.get("z", 0.75)) + float((o.get("dimensions_m") or [0.04, 0.04, 0.04])[2]) * 0.5
            target = [float(pose.get("x", 0.0)), float(pose.get("y", 0.0)), z + 0.06]
            target_source = f"object:{o.get('asset_id')}"
        elif spec.library_scene_id:
            p = LIB / "task_scenes" / spec.library_scene_id / "params.json"
            pr = _load(p) if p.is_file() else {}
            if pr.get("objects"):
                # Use stored world table transform for first object.
                import math

                tx, ty = float(pr["table"]["x"]), float(pr["table"]["y"])
                yaw = math.radians(float(pr["table"]["yaw_deg"]))
                o = pr["objects"][0]
                lx, ly = float(o["local_x"]), float(o["local_y"])
                wx = tx + lx * math.cos(yaw) - ly * math.sin(yaw)
                wy = ty + lx * math.sin(yaw) + ly * math.cos(yaw)
                float(pr["room"].get("dimensions_m", {}).get("height", 2.7))
                # table top height from manifest table metadata
                from zion_agent.assetlib import scenes as S

                _, _, tH = S._table_dims(pr["table"]["asset_id"])
                target = [wx, wy, tH + 0.15]
                target_source = f"object:{o.get('asset_id')}"
        if target is None and not spec.library_scene_id:
            # Legacy scene: target workspace above the table.
            target = [0.32, 0.0, 0.34]
            target_source = "legacy_workspace_point"
        if target is not None:
            arm_id = system.arm_names[0]
            if system.is_dual and len(gt.get("robots", [])) == 2:
                # choose arm assigned to first object if known
                assign = gt["objects"][0].get("arm_id") if gt.get("objects") else None
                if assign in system.arm_names:
                    arm_id = assign
            robot = system.resolve(arm_id)
            ik = robot.solve_ik(target, None, max_iterations=220, position_tolerance_m=0.01)
            ok_ik = bool(getattr(ik, "converged", False) or getattr(ik, "position_error_m", 9.0) <= 0.02)
            result["checks"]["ik_reach"] = {
                "arm": arm_id,
                "target_m": [round(float(v), 4) for v in target],
                "source": target_source,
                "converged": bool(getattr(ik, "converged", False)),
                "position_error_m": round(float(getattr(ik, "position_error_m", -1.0)), 4),
            }
            if not ok_ik:
                result["problems"].append(f"IK unreachable for {target_source} at {target} on {arm_id}")
        # Inter-robot collision on dual scenes: default pose free + deliberate overlap detected.
        if system.is_dual:
            inter = system.check_inter_robot_collision()
            result["checks"]["inter_robot_current"] = {
                "supported": inter.get("supported"),
                "collision_free": inter.get("collision_free"),
                "min_distance_m": inter.get("min_distance_m"),
            }
            if not inter.get("supported") or not inter.get("collision_free"):
                result["problems"].append(f"inter-robot current check failed: {inter}")
            colliding = {
                system.arm_names[0]: {"shoulder_pan": 40.0, "shoulder_lift": 80.0, "elbow_flex": 60.0},
                system.arm_names[1]: {"shoulder_pan": -40.0, "shoulder_lift": 80.0, "elbow_flex": 60.0},
            }
            neg = system.check_inter_robot_collision(colliding)
            detected = bool(
                neg.get("supported") and not neg.get("collision_free") and neg.get("inter_robot_collisions")
            )
            result["checks"]["inter_robot_collision_detector"] = {
                "detected": detected,
                "collisions": len(neg.get("inter_robot_collisions", [])),
                "min_distance_m": neg.get("min_distance_m"),
            }
            if not detected:
                result["problems"].append("inter-robot collision negative test not detected")
    except Exception as exc:  # pragma: no cover
        result["problems"].append(f"{type(exc).__name__}: {exc}")
    finally:
        try:
            if system is not None:
                system.disconnect_all()
        except Exception:
            pass
        try:
            if engine is not None:
                engine.close()
        except Exception:
            pass
    result["ok"] = not result["problems"]
    result["elapsed_s"] = round(time.time() - t0, 2)
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(OUT / "validation_report.json"))
    ap.add_argument("--scene", action="append", default=[])
    args = ap.parse_args()
    t0 = time.time()
    static = validate_library_static()
    specs = list_scenes()
    if args.scene:
        want = set(args.scene)
        specs = [s for s in specs if s.name in want]
    scene_results = []
    for i, spec in enumerate(specs):
        r = validate_scene(spec)
        scene_results.append(r)
        print(
            f"[{i + 1}/{len(specs)}] {spec.name}: {'OK' if r['ok'] else 'FAIL'} "
            f"arms={len(r.get('arm_names', []))} {r['elapsed_s']}s "
            f"{r['problems'][:1] if r['problems'] else ''}",
            flush=True,
        )
    from zion_agent.robots.rebot_b601_config import lerobot_config_dict
    from zion_agent.robots.registry import RobotRegistry

    parity = RobotRegistry.parity_report()
    summary = {
        "static_ok": static["ok"],
        "registered_scenes_total": len(scene_results),
        "registered_scenes_ok": sum(1 for r in scene_results if r["ok"]),
        "dual_registered_scenes": sum(1 for r in scene_results if r.get("dual")),
        "single_registered_scenes": sum(1 for r in scene_results if not r.get("dual")),
        "robot_model": "rebot_b601_rs",
        "robot_parity_ok": bool(parity.get("ok")),
        "elapsed_s": round(time.time() - t0, 2),
    }
    report = {
        "schema": "zion_agent.simulation_suite_validation.v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "ok": bool(static["ok"] and all(r["ok"] for r in scene_results) and parity.get("ok")),
        "robot_model": "rebot_b601_rs",
        "robot_parity": {
            "ok": bool(parity.get("ok")),
            "supported": parity.get("supported", []),
            "removed": parity.get("removed", []),
            "lerobot_config": lerobot_config_dict(),
        },
        "scope": {
            "task_library": "1049 scenes static/reachability/force-metadata/compile validation",
            "registered_scenes": f"{len(scene_results)} harness scenes with MuJoCo engine, IK reach, collision, telemetry smoke",
            "hardware": "dual USB/CAN roster/calibration/safety path verified by pytest (fake MotorBridge controller); not real hardware",
            "limitations": "No live agent training/eval episodes; no AI inference; dual hardware untested on physical arms.",
        },
        "summary": summary,
        "static_task_library": static,
        "registered_scenes": scene_results,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"report -> {out}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
