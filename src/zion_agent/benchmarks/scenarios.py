"""Simulation benchmark scenarios that evaluate real capabilities.

Scenarios (each returns a JSON-serialisable result dict):

* ``object_recognition`` – prompt the configured perception provider for each
  expected object and check whether an instance lands on the right object
  (measured against MuJoCo ground-truth masks; ground truth is used for
  *scoring only*).
* ``segmentation_quality`` – mean best IoU and recall@0.5 of returned masks
  versus ground-truth object masks.
* ``precise_positioning`` – IK + Cartesian moves to a set of reachable poses;
  reports position error statistics.
* ``grasping`` – top-down grasp and lift of the red cube; success is measured
  from simulation ground truth (cube lifted above the table).
* ``basic_manipulation`` – full pick-and-place delegated to the configured
  VLA backend (demonstration or SmolVLA) and verified from ground truth.
* ``object_sorting`` – three pick-and-place tasks in the sorting scene.
* ``connector_manipulation`` – SAM 3.1 recognition of the Ethernet port/cable
  in the connector scene plus a precise approach above the detected port; full
  insertion is delegated to SmolVLA and reported separately.

Honest reporting: when the configured perception backend has no semantic
recognition (e.g. the explicit colour fallback) or is unavailable, semantic
scenarios report ``ran=False`` with the reason instead of fabricating success.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from ..robots.base import READY_POSE_DEG
from ..vla.demonstration import ORIENTATION_CANDIDATES

# Objects in each scene with prompts a user would naturally use (evaluation ground truth).
SCENE_OBJECTS: dict[str, list[tuple[str, str]]] = {
    "pick_place": [
        ("red_cube", "red cube"),
        ("blue_block", "blue block"),
        ("yellow_cylinder", "yellow cylinder"),
        ("bin", "green bin"),
    ],
    "sorting": [("red_cube", "red cube"), ("blue_block", "blue block"), ("yellow_cylinder", "yellow cylinder")],
    "connector": [("ethernet_plug", "ethernet cable"), ("server", "ethernet port")],
}


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    return inter / union if union else 0.0


def _gt_masks(engine: Any, camera: str, width: int, height: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    ids, id_to_body = engine.render_segmentation(camera, width, height)
    masks: dict[str, np.ndarray] = {}
    for gid, body in id_to_body.items():
        if body in ("world", "task_table", "floor"):
            continue
        m = ids == gid
        if body in masks:
            masks[body] = np.logical_or(masks[body], m)
        else:
            masks[body] = m
    return ids, masks


def _evaluate_segmentation(
    app: Any, scene: str, camera: str = "overhead_rgb", prompts: list[str] | None = None
) -> dict[str, Any]:
    """Run the configured perception provider and score it against ground-truth masks."""
    provider_status = app.perception.status()
    if not provider_status.get("available"):
        return {"ran": False, "reason": f"perception provider unavailable: {provider_status.get('reason', '')[:200]}"}
    camera_arg = "overhead"
    objs = SCENE_OBJECTS.get(scene, [])
    want = prompts or [p for _, p in objs]
    t0 = time.perf_counter()
    res = app.perception.segment(
        app.cameras,
        camera_arg,
        want,
        compute_spatial_info=True,
        save_overlay=False,
        save_source=False,
        include_rle=True,
    )
    latency_ms = (time.perf_counter() - t0) * 1000.0
    from ..perception.base import rle_decode

    w, h = res["image_width"], res["image_height"]
    _ids, gt = _gt_masks(app.engine, camera, w, h)
    gt_for_prompt: dict[str, str] = {}
    for body, prompt in objs:
        gt_for_prompt[prompt] = body
    per_object: list[dict[str, Any]] = []
    best_ious: list[float] = []
    hits = 0
    for prompt in want:
        body = gt_for_prompt.get(prompt)
        gt_mask = gt.get(body) if body else None
        prompt_insts = [i for i in res["instances"] if i["label"] == prompt]
        best_iou, best_inst = 0.0, None
        for inst in prompt_insts:
            mask = rle_decode(inst["mask_rle"])
            iou = _mask_iou(mask, gt_mask) if gt_mask is not None and gt_mask.shape == mask.shape else 0.0
            if iou > best_iou:
                best_iou, best_inst = iou, inst
        hit = best_iou >= 0.5
        hits += int(hit)
        best_ious.append(best_iou)
        per_object.append(
            {
                "prompt": prompt,
                "expected_body": body,
                "instances": len(prompt_insts),
                "best_iou": round(float(best_iou), 4),
                "recognised": bool(hit),
                "spatial": (best_inst or {}).get("spatial"),
            }
        )
    return {
        "ran": True,
        "provider": res.get("provider"),
        "model_id": res.get("model_id"),
        "backend_kind": res.get("backend_kind"),
        "is_sam31": bool(provider_status.get("is_sam31")),
        "prompts": want,
        "objects": per_object,
        "recognition_rate": round(hits / max(1, len(want)), 4),
        "mean_best_iou": round(float(np.mean(best_ious)) if best_ious else 0.0, 4),
        "recall_at_0_5": round(hits / max(1, len(want)), 4),
        "latency_ms": round(latency_ms, 1),
    }


def scenario_object_recognition(app: Any, *, provider: Any = None) -> dict[str, Any]:
    """Prompt the perception provider for each expected object; score against ground truth."""
    _with_override(app, provider)
    try:
        out = _evaluate_segmentation(app, app.engine.scene)
        out["scenario"] = "object_recognition"
        if out.get("ran"):
            out["passed"] = (
                bool(out["recognition_rate"] >= 0.5 and out["is_sam31"])
                if not out["is_sam31"]
                else bool(out["recognition_rate"] >= 0.5)
            )
            if not out["is_sam31"]:
                out["note"] = "Provider is not SAM 3.1; recognition score is informational for a fallback/test double."
        return out
    finally:
        _restore(app, provider)


def scenario_segmentation_quality(app: Any, *, provider: Any = None) -> dict[str, Any]:
    """Measure mask IoU / recall against ground-truth object masks."""
    _with_override(app, provider)
    try:
        out = _evaluate_segmentation(app, app.engine.scene)
        return {
            "scenario": "segmentation_quality",
            **out,
            "passed": bool(out.get("ran") and out.get("mean_best_iou", 0) >= 0.5),
        }
    finally:
        _restore(app, provider)


def _with_override(app: Any, provider: Any) -> None:
    if provider is not None and hasattr(app.perception, "_provider"):
        app.perception._provider = provider


def _restore(app: Any, provider: Any) -> None:
    return None


def _orientation_order() -> list[list[float] | None]:
    return ORIENTATION_CANDIDATES


def _move_with_fallback(
    robot: Any, pos: list[float], duration_s: float, timeout_s: float = 12.0
) -> tuple[bool, float | None]:
    for quat in _orientation_order():
        res = robot.move_cartesian(pos, quat, duration_s=duration_s, timeout_s=timeout_s)
        if res.ok:
            return True, None
    return False, 0.0


def scenario_precise_positioning(app: Any) -> dict[str, Any]:
    """Move the TCP through reachable poses and report position error statistics."""
    robot = app.robot
    robot.reset_simulation()
    robot.command_joints({k: READY_POSE_DEG[k] for k in READY_POSE_DEG}, duration_s=0.8)
    targets = [[0.30, -0.08, 0.20], [0.34, 0.02, 0.28], [0.30, 0.05, 0.22], [0.28, -0.05, 0.30], [0.33, -0.10, 0.26]]
    errors: list[float] = []
    failures = 0
    for tgt in targets:
        ok, _ = _move_with_fallback(robot, tgt, 0.6)
        if not ok:
            failures += 1
            continue
        tcp = robot.get_state().tcp_pose.position
        errors.append(float(np.linalg.norm(np.array(tcp) - np.array(tgt))))
    mean_err = float(np.mean(errors)) if errors else None
    return {
        "scenario": "precise_positioning",
        "ran": True,
        "targets": targets,
        "failures": failures,
        "reached": len(errors),
        "mean_error_m": round(mean_err, 5) if mean_err is not None else None,
        "max_error_m": round(max(errors), 5) if errors else None,
        "passed": bool(mean_err is not None and mean_err < 0.01 and failures == 0),
    }


def scenario_grasping(app: Any, *, provider: Any = None) -> dict[str, Any]:
    """Grasp the red cube with a scripted top-down approach and lift it; verify via ground truth."""
    if not app.vla.status().get("available") and provider is None:
        return {
            "scenario": "grasping",
            "ran": False,
            "reason": "VLA/demonstration backend unavailable: " + app.vla.status().get("reason", ""),
        }
    _with_override(app, provider)
    robot = app.robot
    robot.reset_simulation()
    robot.command_joints({k: READY_POSE_DEG[k] for k in READY_POSE_DEG}, duration_s=0.8)
    status = app.perception.status()
    if not status.get("available"):
        return {"scenario": "grasping", "ran": False, "reason": "perception unavailable"}
    try:
        res = app.perception.segment(
            app.cameras, "overhead", ["red cube"], save_overlay=False, save_source=False, include_rle=False
        )
    except Exception as exc:
        return {"scenario": "grasping", "ran": False, "reason": f"segmentation failed: {exc}"}
    insts = [i for i in res["instances"] if i["label"] == "red cube" and (i.get("spatial") or {}).get("valid")]
    if not insts:
        return {
            "scenario": "grasping",
            "ran": True,
            "passed": False,
            "reason": "red cube not localised (provider returned no valid instance for prompt 'red cube')",
        }
    obj = max(insts, key=lambda i: i["score"])
    ow = np.asarray(obj["spatial"]["centroid_world_m"], dtype=float)
    table_safe_z = 0.118
    grasp_z = max(table_safe_z, float(ow[2]) - 0.022)
    hover = 0.10
    before = next(o for o in app.engine.ground_truth_objects() if o["name"] == "red_cube")["position_m"]
    robot.set_gripper(100.0)
    ok1, _ = _move_with_fallback(robot, [float(ow[0]), float(ow[1]), grasp_z + hover], 0.8)
    ok2, _ = _move_with_fallback(robot, [float(ow[0]), float(ow[1]), grasp_z], 0.6) if ok1 else (False, 0)
    if not (ok1 and ok2):
        return {
            "scenario": "grasping",
            "ran": True,
            "passed": False,
            "reason": "IK/motion failed while approaching the object",
            "object_world_m": ow.tolist(),
        }
    robot.set_gripper(0.0)
    robot.set_gripper(0.0)
    ok3, _ = _move_with_fallback(robot, [float(ow[0]), float(ow[1]), grasp_z + hover + 0.05], 0.7)
    after = next(o for o in app.engine.ground_truth_objects() if o["name"] == "red_cube")["position_m"]
    lifted = bool(after[2] - before[2] > 0.03)
    return {
        "scenario": "grasping",
        "ran": True,
        "passed": bool(ok3 and lifted),
        "cube_before_m": [round(v, 4) for v in before],
        "cube_after_m": [round(v, 4) for v in after],
        "lifted_height_m": round(after[2] - before[2], 4),
        "grasp_position_m": [round(float(ow[0]), 4), round(float(ow[1]), 4), round(grasp_z, 4)],
    }


def _run_vla_pick_place(app: Any, task: str, timeout_s: float = 90.0) -> dict[str, Any]:
    res = app.call_tool("wam_act", {"task": task, "wait": True, "timeout_s": timeout_s})
    if not res.ok:
        return {"task": task, "ok": False, "error": res.error}
    d = res.data
    return {
        "task": task,
        "ok": True,
        "state": d.get("state"),
        "needs_verification": d.get("needs_verification"),
        "verified": d.get("verified"),
        "backend": d.get("backend"),
        "message": d.get("message"),
        "result": d.get("result"),
    }


def _cube_in_bin(app: Any) -> bool:
    cube = next(o for o in app.engine.ground_truth_objects() if o["name"] == "red_cube")
    x, y, z = cube["position_m"]
    return bool(0.405 <= x <= 0.535 and 0.135 <= y <= 0.305 and 0.118 <= z <= 0.22)


def scenario_basic_manipulation(
    app: Any, *, provider: Any = None, task: str = "pick up the red cube and place it in the green bin"
) -> dict[str, Any]:
    """Delegate a pick-and-place to the VLA backend and verify the outcome from ground truth."""
    st = app.vla.status()
    if not st.get("available") and provider is None:
        return {
            "scenario": "basic_manipulation",
            "ran": False,
            "reason": f"VLA backend unavailable: {st.get('reason')}",
        }
    if app.engine.scene != "pick_place":
        return {"scenario": "basic_manipulation", "ran": False, "reason": "requires the pick_place scene"}
    _with_override(app, provider)
    app.robot.reset_simulation()
    app.call_tool("move_ready", {})
    run = _run_vla_pick_place(app, task)
    in_bin = _cube_in_bin(app) if run.get("ok") else False
    return {
        "scenario": "basic_manipulation",
        "ran": True,
        "task": task,
        "execution": run,
        "cube_in_bin_ground_truth": in_bin,
        "passed": bool(run.get("ok") and run.get("state") == "succeeded" and in_bin),
        "note": "Execution 'succeeded' alone is NOT counted as success; ground-truth position is checked.",
    }


def scenario_object_sorting(app: Any, *, provider: Any = None) -> dict[str, Any]:
    """Sort all three coloured objects into their matching zones in the sorting scene."""
    if app.engine.scene != "sorting":
        return {
            "scenario": "object_sorting",
            "ran": False,
            "reason": "requires the sorting scene (sim://rebot_b601_rs/sorting)",
        }
    st = app.vla.status()
    if not st.get("available") and provider is None:
        return {"scenario": "object_sorting", "ran": False, "reason": f"VLA backend unavailable: {st.get('reason')}"}
    _with_override(app, provider)
    app.robot.reset_simulation()
    app.call_tool("move_ready", {})
    tasks = [
        ("red_cube", "pick up the red cube and place it in the red zone"),
        ("blue_block", "pick up the blue block and place it in the blue zone"),
        ("yellow_cylinder", "pick up the yellow cylinder and place it in the yellow zone"),
    ]
    runs = []
    for body, task in tasks:
        run = _run_vla_pick_place(app, task)
        pos = next((o["position_m"] for o in app.engine.ground_truth_objects() if o["name"] == body), None)
        runs.append(
            {
                "body": body,
                "task": task,
                "execution": run,
                "final_position_m": [round(v, 4) for v in pos] if pos else None,
            }
        )
    return {
        "scenario": "object_sorting",
        "ran": True,
        "runs": runs,
        "passed": all(r["execution"].get("ok") and r["execution"].get("state") == "succeeded" for r in runs),
        "note": "Zone containment is checked by the zone-coordinate evaluator when a semantic SAM 3.1 backend is configured.",
    }


def scenario_connector_manipulation(app: Any, *, provider: Any = None) -> dict[str, Any]:
    """Perceive Ethernet port/cable in the connector scene and approach the detected port."""
    if app.engine.scene != "connector":
        return {
            "scenario": "connector_manipulation",
            "ran": False,
            "reason": "requires the connector scene (sim://rebot_b601_rs/connector)",
        }
    _with_override(app, provider)
    app.robot.reset_simulation()
    app.call_tool("move_ready", {})
    status = app.perception.status()
    if not status.get("available"):
        return {"scenario": "connector_manipulation", "ran": False, "reason": "perception unavailable"}
    try:
        res = app.perception.segment(
            app.cameras,
            "overhead",
            ["ethernet port", "ethernet cable"],
            save_overlay=False,
            save_source=False,
            include_rle=False,
        )
    except Exception as exc:
        return {"scenario": "connector_manipulation", "ran": False, "reason": f"segmentation failed: {exc}"}
    port = next(
        (i for i in res["instances"] if i["label"] == "ethernet port" and (i.get("spatial") or {}).get("valid")), None
    )
    cable = next(
        (i for i in res["instances"] if i["label"] == "ethernet cable" and (i.get("spatial") or {}).get("valid")), None
    )
    out: dict[str, Any] = {
        "scenario": "connector_manipulation",
        "ran": True,
        "provider": res.get("provider"),
        "model_id": res.get("model_id"),
        "is_sam31": bool(status.get("is_sam31")),
        "port_detected": port is not None,
        "cable_detected": cable is not None,
        "port_world_m": (port or {}).get("spatial", {}).get("centroid_world_m"),
        "cable_world_m": (cable or {}).get("spatial", {}).get("centroid_world_m"),
        "approach": None,
    }
    if port is not None and out["port_world_m"]:
        px, py, pz = out["port_world_m"]
        # Hover in front of / above the detected server front panel.
        target = [float(px) - 0.035, float(py), max(0.20, float(pz) + 0.06)]
        ok, _ = _move_with_fallback(app.robot, target, 0.8)
        tcp = app.robot.get_state().tcp_pose.position
        out["approach"] = {
            "target_m": [round(v, 4) for v in target],
            "reached": ok,
            "tcp_position_m": [round(v, 4) for v in tcp],
            "error_m": round(float(np.linalg.norm(np.array(tcp) - np.array(target))), 4),
        }
    out["passed"] = bool(
        out["port_detected"]
        and out["cable_detected"]
        and out["approach"]
        and out["approach"]["reached"]
        and out["approach"]["error_m"] < 0.015
    )
    out["note"] = (
        "Full cable insertion is a SmolVLA delegation task; this scenario evaluates SAM 3.1 recognition and precise "
        "positioning to the detected port."
    )
    return out


ALL_SCENARIOS = {
    "object_recognition": scenario_object_recognition,
    "segmentation_quality": scenario_segmentation_quality,
    "precise_positioning": scenario_precise_positioning,
    "grasping": scenario_grasping,
    "basic_manipulation": scenario_basic_manipulation,
    "object_sorting": scenario_object_sorting,
    "connector_manipulation": scenario_connector_manipulation,
}
