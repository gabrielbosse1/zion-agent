from __future__ import annotations

import numpy as np


def _comps(mask):
    """Small 8-connected component helper for an RGB-D colour mask."""
    H, W = mask.shape
    seen = np.zeros((H, W), dtype=bool)
    out = []
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if seen[y0, x0]:
            continue
        stack = [(y0, x0)]
        seen[y0, x0] = True
        pts = []
        while stack:
            y, x = stack.pop()
            pts.append((y, x))
            for dy in (-1, 0, 1):
                ny = y + dy
                if ny < 0 or ny >= H:
                    continue
                for dx in (-1, 0, 1):
                    nx = x + dx
                    if nx < 0 or nx >= W or seen[ny, nx] or not mask[ny, nx]:
                        continue
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        out.append(np.asarray(pts, dtype=int))
    return out


def _observe_plug(d):
    """Observe the actual blue RJ45 housing and dark hinged latch arm from RGB-D."""
    from zion_agent.training.dataset_v2 import _depth_point_cloud
    from zion_agent.training.goals_v2 import _color_mask

    obs = d.observe("overhead", depth_grid=(160, 120))
    img = obs.get("image_path")
    dep = obs.get("depth")
    if not img or not dep:
        return None
    P, small, valid = _depth_point_cloud(img, dep)
    plane = float((obs.get("analysis") or {}).get("plane_z_m") or 0.102)
    mask_b = _color_mask(small, "blue") & valid & (P[..., 2] > plane + 0.07) & (P[..., 2] < plane + 0.135)
    cands = []
    for cp in _comps(mask_b):
        pts = P[cp[:, 0], cp[:, 1]]
        if len(pts) < 5:
            continue
        lo = np.percentile(pts, 5, axis=0)
        hi = np.percentile(pts, 95, axis=0)
        ext = hi - lo
        if 0.012 <= ext[0] <= 0.08 and 0.007 <= ext[1] <= 0.05 and ext[2] <= 0.05:
            cands.append((len(cp), cp, pts))
    if not cands:
        return None
    cands.sort(key=lambda t: -t[0])
    _, cp, bpts = cands[0]
    lo = np.percentile(bpts, 5, axis=0)
    hi = np.percentile(bpts, 95, axis=0)
    bx = 0.5 * (float(lo[0]) + float(hi[0]))
    by = 0.5 * (float(lo[1]) + float(hi[1]))
    btop = float(np.percentile(bpts[:, 2], 95))
    # The dark rubber latch arm/tab sits on top of the observed blue housing.
    mask_d = _color_mask(small, "dark") & valid & (P[..., 2] > plane + 0.085) & (P[..., 2] < plane + 0.135)
    mask_d &= (P[..., 0] > lo[0] - 0.012) & (P[..., 0] < hi[0] + 0.008)
    mask_d &= np.abs(P[..., 1] - by) < 0.018
    mask_d &= P[..., 2] > btop - 0.006
    latch_pt = np.asarray([bx + 0.001, by, btop + 0.001], dtype=float)
    latch_cells = 0
    vals = []
    for c in _comps(mask_d):
        vals.append((len(c), P[c[:, 0], c[:, 1]]))
    vals.sort(key=lambda t: -t[0])
    if vals:
        latch_cells, lpts = vals[0]
        llo = np.percentile(lpts, 10, axis=0)
        lhi = np.percentile(lpts, 90, axis=0)
        latch_pt = np.asarray(
            [0.5 * (float(llo[0]) + float(lhi[0])), 0.5 * (float(llo[1]) + float(lhi[1])), float(lhi[2])], dtype=float
        )
    return {
        "obs": obs,
        "plane": plane,
        "blue_lo": [float(v) for v in lo],
        "blue_hi": [float(v) for v in hi],
        "bx": bx,
        "by": by,
        "btop": btop,
        "latch_pt": [float(v) for v in latch_pt],
        "latch_cells": latch_cells,
        "blue_cells": int(len(cp)),
    }


def POLICY(d):
    """Observe the real blue plug + hinged latch, press the actual latch arm
    with the right arm, park it, then grasp the blue housing with the left arm
    and pull the plug straight out along its axis."""
    from zion_agent.training.goals_v2 import TOOL_CONTACT_OFFSET_X_M, _candidate_approach_dir

    info = _observe_plug(d)
    if not info:
        return False, "blue_plug_housing_not_detected"
    latch_pt = np.asarray(info["latch_pt"], dtype=float)
    # --- Right arm: press the observed dark latch arm/tab downward. ---
    press_arm = "right"
    if not d.set_gripper(press_arm, 0.0, duration_s=0.45):
        return False, "latch_press_gripper_close_failed"
    press_ori = {"approach_pitch_deg": 90.0, "approach_yaw_deg": 30.0, "roll_deg": 0.0}
    hover_press = [float(latch_pt[0]), float(latch_pt[1]), float(latch_pt[2] + 0.065)]
    res = d.call(
        "move_to_pose",
        {
            **d.arm_args(press_arm),
            "x": hover_press[0],
            "y": hover_press[1],
            "z": hover_press[2],
            **press_ori,
            "duration_s": 2.0,
            "timeout_s": 22.0,
        },
        text="Move the closed right pusher along a collision-checked path above the actual latch arm.",
    )
    if not d.ok(res):
        return False, "latch_press_hover_unreachable"
    tp = d.call(
        "get_tcp_pose", d.arm_args(press_arm), text="Read the pressing TCP pose before descending onto the latch arm."
    )
    p_cur = np.asarray((tp.get("data") or {}).get("position_m") or hover_press, dtype=float)
    press_z = float(latch_pt[2]) - 0.022
    last_force = 0.0
    for step in range(1, 50):
        tgt_z = float(p_cur[2] - 0.003 * step)
        if tgt_z < press_z:
            break
        r2 = d.call(
            "move_linear",
            {
                **d.arm_args(press_arm),
                "x": float(p_cur[0]),
                "y": float(p_cur[1]),
                "z": tgt_z,
                "keep_orientation": True,
                "duration_s": 0.10,
                "timeout_s": 5.0,
                "max_step_m": 0.003,
            },
            text="Press the actual hinged latch arm straight down in small guarded steps.",
        )
        if not d.ok(r2):
            return False, "latch_press_motion_failed"
        eff = d.call(
            "get_effort",
            d.arm_args(press_arm),
            text="Read contact force telemetry while depressing the actual latch tab.",
        )
        last_force = float((eff.get("data") or {}).get("contact_force_n") or 0.0)
        if last_force >= 5.5:
            break
    if last_force < 2.0:
        return False, f"latch_press_insufficient_force:{last_force:.2f}"
    tp2 = d.call(
        "get_tcp_pose", d.arm_args(press_arm), text="Read the pressing TCP pose before retracting clear of the latch."
    )
    p2 = np.asarray((tp2.get("data") or {}).get("position_m") or p_cur, dtype=float)
    up = [float(p2[0]), float(p2[1]), float(p2[2] + 0.060)]
    rup = d.call(
        "move_linear",
        {
            **d.arm_args(press_arm),
            "x": up[0],
            "y": up[1],
            "z": up[2],
            "keep_orientation": True,
            "duration_s": 0.8,
            "timeout_s": 8.0,
            "max_step_m": 0.006,
        },
        text="Retract the right pusher upward while the spring latch holds its depressed position.",
    )
    if not d.ok(rup):
        return False, "latch_press_retract_failed"
    ready = d.call(
        "move_ready",
        {**d.arm_args(press_arm), "duration_s": 1.5, "timeout_s": 12.0},
        text="Park the right arm clear of the shared workspace.",
    )
    if not d.ok(ready):
        return False, "latch_press_park_failed"

    # --- Left arm: grasp the actual blue plug housing and pull straight out. ---
    pull_arm = "left"
    if not d.set_gripper(pull_arm, 35.0, duration_s=0.4):
        return False, "latch_pull_gripper_preopen_failed"
    bx = float(info["bx"])
    by = float(info["by"])
    btop = float(info["btop"])
    grasp_ori = {"approach_pitch_deg": 120.0, "approach_yaw_deg": 30.0, "roll_deg": 0.0}
    ad = np.asarray(_candidate_approach_dir(grasp_ori), dtype=float)
    # Rear-middle of the observed blue collider housing, mid-height.
    obj_pt = np.array([bx - 0.006, by, btop - 0.007], dtype=float)
    tcp_grasp = obj_pt + TOOL_CONTACT_OFFSET_X_M * 0.9 * ad
    hover_grasp = [float(tcp_grasp[0]), float(tcp_grasp[1]), float(tcp_grasp[2] + 0.065)]
    moved = False
    for ori_try in (
        grasp_ori,
        {"approach_pitch_deg": 135.0, "approach_yaw_deg": 30.0, "roll_deg": 0.0},
        {"approach_pitch_deg": 120.0, "approach_yaw_deg": 15.0, "roll_deg": 0.0},
    ):
        sel = d.call(
            "solve_ik",
            {**d.arm_args(pull_arm), "x": hover_grasp[0], "y": hover_grasp[1], "z": hover_grasp[2], **ori_try},
            text="Check a reachable collision-free staging pose above the blue plug housing.",
        )
        dd = (sel.get("data") or {}) if isinstance(sel, dict) else {}
        if not (d.ok(sel) and dd.get("converged")):
            continue
        grasp_ori = ori_try
        ad = np.asarray(_candidate_approach_dir(grasp_ori), dtype=float)
        tcp_grasp = obj_pt + TOOL_CONTACT_OFFSET_X_M * 0.9 * ad
        hover_grasp = [float(tcp_grasp[0]), float(tcp_grasp[1]), float(tcp_grasp[2] + 0.065)]
        mv = d.call(
            "move_to_pose",
            {
                **d.arm_args(pull_arm),
                "x": hover_grasp[0],
                "y": hover_grasp[1],
                "z": hover_grasp[2],
                **grasp_ori,
                "duration_s": 2.0,
                "timeout_s": 22.0,
            },
            text="Move the left gripper above the observed blue plug housing.",
        )
        if d.ok(mv):
            moved = True
            break
    if not moved:
        return False, "latch_pull_hover_unreachable"
    tp3 = d.call(
        "get_tcp_pose", d.arm_args(pull_arm), text="Read the left TCP pose above the plug housing before descending."
    )
    p_l = np.asarray((tp3.get("data") or {}).get("position_m") or hover_grasp, dtype=float)
    # Descend straight onto the housing centre between the open fingers.
    pl = d.call(
        "move_linear",
        {
            **d.arm_args(pull_arm),
            "x": float(p_l[0]),
            "y": float(p_l[1]),
            "z": float(tcp_grasp[2]),
            "keep_orientation": True,
            "duration_s": 0.8,
            "timeout_s": 10.0,
            "max_step_m": 0.003,
        },
        text="Lower the open left fingers around the actual blue plug housing.",
    )
    if not d.ok(pl):
        return False, "latch_pull_descend_failed"
    gr = d.call(
        "grasp_object",
        {
            **d.arm_args(pull_arm),
            "target_force_n": 5.0,
            "step_percent": 4.0,
            "fine_step_percent": 1.0,
            "expected_width_m": 0.030,
            "timeout_s": 14.0,
        },
        text="Close the left fingers with force feedback across the blue plug housing.",
    )
    if not d.ok(gr) or (gr.get("data") or {}).get("state") != "force_reached":
        return False, "latch_pull_grasp_failed"
    tp4 = d.call(
        "get_tcp_pose", d.arm_args(pull_arm), text="Read the grasping TCP pose before pulling the plug straight out."
    )
    p_hold = np.asarray((tp4.get("data") or {}).get("position_m") or tcp_grasp, dtype=float)
    # Pull straight out along -X (the observed plug axis, away from the port).
    pull_target = [float(p_hold[0] - 0.026), float(p_hold[1]), float(p_hold[2])]
    rpull = d.call(
        "move_linear",
        {
            **d.arm_args(pull_arm),
            "x": pull_target[0],
            "y": pull_target[1],
            "z": pull_target[2],
            "keep_orientation": True,
            "duration_s": 1.3,
            "timeout_s": 14.0,
            "max_step_m": 0.003,
        },
        text="Pull the grasped blue plug straight out of the real server port along -X.",
    )
    if not d.ok(rpull):
        return False, "latch_pull_extract_failed"
    d.set_gripper(pull_arm, 100.0, duration_s=0.5)
    d.call(
        "move_relative",
        {**d.arm_args(pull_arm), "dx": 0.0, "dy": 0.0, "dz": 0.040, "duration_s": 0.5, "timeout_s": 8.0},
        text="Open the gripper and lift clear after extracting the plug.",
    )
    return True, ""


def VERIFIER(app, task, result, init_pose):
    from zion_agent.sim.cable_scenarios import evaluate_latch_unplug

    report = evaluate_latch_unplug(app.engine)
    eng = app.engine
    latch_deg = None
    try:
        import mujoco

        jid = mujoco.mj_name2id(eng.model, mujoco.mjtObj.mjOBJ_JOINT, "rj45_latch_plug_latch_joint")
        if jid >= 0:
            adr = int(eng.model.jnt_qposadr[jid])
            latch_deg = float(np.degrees(eng.data.qpos[adr]))
    except Exception:
        latch_deg = None
    extracted = bool(report.get("ok"))
    depressed = bool(latch_deg is not None and latch_deg <= -3.0)
    ev = {
        k: report.get(k)
        for k in (
            "scene",
            "plug_body",
            "extraction_x_m",
            "unplug_threshold_m",
            "plug_position_m",
            "latch_position_m",
            "ok",
        )
    }
    ev["latch_joint_deg"] = round(latch_deg, 2) if latch_deg is not None else None
    checks = [
        {
            "id": "rj45_plug_extracted_from_real_port_after_latch_depression",
            "passed": bool(extracted and depressed),
            "evidence": ev,
        },
        {
            "id": "actual_hinged_latch_depressed",
            "passed": depressed,
            "evidence": {"latch_joint_deg": ev["latch_joint_deg"], "rest_limit_deg": 1.15, "depressed_limit_deg": -3.0},
        },
        {
            "id": "actual_plug_extracted",
            "passed": extracted,
            "evidence": {
                "extraction_x_m": report.get("extraction_x_m"),
                "unplug_threshold_m": report.get("unplug_threshold_m"),
                "plug_position_m": report.get("plug_position_m"),
            },
        },
    ]
    metrics = {
        "extraction_x_m": report.get("extraction_x_m"),
        "unplug_threshold_m": report.get("unplug_threshold_m"),
        "latch_joint_deg": round(latch_deg, 2) if latch_deg is not None else None,
    }
    return {"ok": bool(extracted and depressed), "checks": checks, "metrics": metrics}
