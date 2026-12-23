"""Task plugin for ``pcb_snap_case`` (observation-driven lid placement).

Policy: observe the real thin snap-fit lid and real enclosure base from RGB-D,
clamp the lid's physical top stiffening ribs from above (tilted parallel-jaw
grasp), lift, rotate/align over the base, lower until the lid skirt seats on
the base rim, release and retract.

Verifier: independent post-attempt check of the actual lid/base body poses and
collider contacts in the simulator (never policy-private goal evidence).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _wrap_line_deg(angle: float) -> float:
    """Represent an undirected line angle in (-90, 90] degrees."""
    a = ((float(angle) + 90.0) % 180.0) - 90.0
    if a <= -90.0 + 1e-9:
        a += 180.0
    return a


def _wrap_deg(angle: float) -> float:
    return ((float(angle) + 180.0) % 360.0) - 180.0


def _depth_world_image(obs: dict[str, Any]) -> np.ndarray:
    """Deproject the full-resolution depth map to a world point image (NaN invalid)."""
    from zion_agent.mathutil import quat_to_mat

    d = obs.get("depth") or {}
    npy = str(d.get("npy_path") or "")
    intr = d.get("intrinsics") or {}
    pose = d.get("camera_pose") or {}
    if not npy or not intr or not pose:
        return np.zeros((0, 0, 3), dtype=float)
    z = np.load(npy).astype(float)
    H, W = z.shape[:2]
    fx = float(intr["fx"])
    fy = float(intr["fy"])
    cx = float(intr["cx"])
    cy = float(intr["cy"])
    iw = float(intr.get("width") or W)
    ih = float(intr.get("height") or H)
    sx = W / iw
    sy = H / ih
    uu, vv = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    zz = np.where(np.isfinite(z) & (z > 0.03) & (z < 3.5), z, np.nan)
    px = (uu - cx * sx) * zz / (fx * sx)
    py = (vv - cy * sy) * zz / (fy * sy)
    p_gl = np.stack([px, -py, -zz], axis=-1)
    R = quat_to_mat(pose.get("quaternion_wxyz") or [1, 0, 0, 0])
    return p_gl @ R.T + np.asarray(pose.get("position_m") or [0, 0, 0], dtype=float)


def _depth_world_points(obs: dict[str, Any]) -> np.ndarray:
    P = _depth_world_image(obs)
    if P.size == 0:
        return np.zeros((0, 3), dtype=float)
    valid = np.isfinite(P).all(axis=-1)
    return P[valid]


def _dark_pixels(obs: dict[str, Any]) -> np.ndarray:
    """Dark RGB pixel mask matching the dark-grey enclosure base (excludes white label)."""
    from PIL import Image

    try:
        rgb = np.asarray(Image.open(obs["image_path"]).convert("RGB"), dtype=float)
        bright = rgb.mean(axis=-1)
        sat = rgb.max(axis=-1) - rgb.min(axis=-1)
        return (bright < 135.0) & (sat < 70.0)
    except Exception:
        return np.zeros((0, 0), dtype=bool)


def _refine_lid(obs: dict[str, Any], coarse: dict[str, Any], plane_z: float) -> dict[str, Any]:
    cx = float((coarse.get("bbox_center_m") or coarse["centroid_world_m"])[0])
    cy = float((coarse.get("bbox_center_m") or coarse["centroid_world_m"])[1])
    yaw = _wrap_line_deg(float(coarse.get("long_axis_yaw_deg") or 0.0))
    top = float(coarse["hi_world_m"][2])
    try:
        pts = _depth_world_points(obs)
        lo = np.asarray(coarse.get("lo_world_m"), dtype=float)
        hi = np.asarray(coarse.get("hi_world_m"), dtype=float)
        m = (
            (pts[:, 0] >= lo[0] - 0.030)
            & (pts[:, 0] <= hi[0] + 0.030)
            & (pts[:, 1] >= lo[1] - 0.030)
            & (pts[:, 1] <= hi[1] + 0.030)
            & (pts[:, 2] >= plane_z + 0.004)
            & (pts[:, 2] <= plane_z + 0.070)
        )
        q = pts[m]
        if len(q) >= 12:
            x0, x1 = np.percentile(q[:, 0], [0.5, 99.5])
            y0, y1 = np.percentile(q[:, 1], [0.5, 99.5])
            cx = float(0.5 * (x0 + x1))
            cy = float(0.5 * (y0 + y1))
            zmax = float(np.percentile(q[:, 2], 99.5))
            top = float(np.median(q[q[:, 2] >= zmax - 0.004][:, 2]))
            xy = q[:, :2] - np.array([cx, cy])
            if len(xy) >= 4:
                ev, evec = np.linalg.eigh(np.cov(xy.T))
                v = evec[:, int(np.argmax(ev))]
                yaw = _wrap_line_deg(math.degrees(math.atan2(float(v[1]), float(v[0]))))
    except Exception:
        pass
    return {"center": [cx, cy], "yaw_line": yaw, "top_z": top}


def _refine_base(obs: dict[str, Any], coarse: dict[str, Any], plane_z: float) -> dict[str, Any]:
    cx = float((coarse.get("bbox_center_m") or coarse["centroid_world_m"])[0])
    cy = float((coarse.get("bbox_center_m") or coarse["centroid_world_m"])[1])
    yaw = _wrap_line_deg(float(coarse.get("long_axis_yaw_deg") or 0.0))
    top = float(coarse["hi_world_m"][2])
    try:
        P = _depth_world_image(obs)
        dmask = _dark_pixels(obs)
        if P.size > 0 and dmask.shape == P.shape[:2]:
            lo = np.asarray(coarse.get("lo_world_m"), dtype=float)
            hi = np.asarray(coarse.get("hi_world_m"), dtype=float)
            m = (
                dmask
                & np.isfinite(P).all(axis=-1)
                & (P[..., 0] >= lo[0] - 0.020)
                & (P[..., 0] <= hi[0] + 0.020)
                & (P[..., 1] >= lo[1] - 0.020)
                & (P[..., 1] <= hi[1] + 0.020)
                & (P[..., 2] >= plane_z + 0.010)
                & (P[..., 2] <= plane_z + 0.070)
            )
            q = P[m]
        else:
            q = np.zeros((0, 3), dtype=float)
        if len(q) >= 12:
            x0, x1 = np.percentile(q[:, 0], [0.5, 99.5])
            y0, y1 = np.percentile(q[:, 1], [0.5, 99.5])
            cx = float(0.5 * (x0 + x1))
            cy = float(0.5 * (y0 + y1))
            zmax = float(np.percentile(q[:, 2], 99.5))
            top = float(np.median(q[q[:, 2] >= zmax - 0.004][:, 2]))
            xy = q[:, :2] - np.array([cx, cy])
            if len(xy) >= 4:
                ev, evec = np.linalg.eigh(np.cov(xy.T))
                v = evec[:, int(np.argmax(ev))]
                yaw = _wrap_line_deg(math.degrees(math.atan2(float(v[1]), float(v[0]))))
    except Exception:
        pass
    return {"center": [cx, cy], "yaw_line": yaw, "top_z": top}


def _find_lid_base(d: Any):
    from zion_agent.training.dataset_v2 import select_target

    lid_sel = {
        "color": "white",
        "color_min": 0.35,
        "min_cells": 10,
        "max_extent": 0.20,
        "min_height": 0.010,
        "rank": "largest",
    }
    base_sel = {
        "color": "dark",
        "color_min": 0.30,
        "min_cells": 25,
        "max_extent": 0.20,
        "min_height": 0.015,
        "max_height": 0.065,
        "rank": "largest",
    }
    for cam in ["cam_overhead", "cam_oblique", "cam_corner_close"]:
        obs = d.observe(cam, depth_grid=(160, 120))
        an = obs.get("analysis") or {}
        if not an.get("ok"):
            continue
        lid_c = select_target(an, lid_sel)
        base_c = select_target(an, base_sel)
        if lid_c is not None and base_c is not None:
            plane = float(an.get("plane_z_m") or 0.0)
            return obs, plane, lid_c, base_c
    return None


def _solve_hover(
    d: Any, xyz: list[float], ori: dict[str, Any], *, pos_tol: float = 0.002, rot_tol: float = 0.02
) -> dict[str, Any] | None:
    args = {
        **d.arm_args(),
        "x": round(float(xyz[0]), 4),
        "y": round(float(xyz[1]), 4),
        "z": round(float(xyz[2]), 4),
        **ori,
        "position_tolerance_m": float(pos_tol),
        "rotation_tolerance_rad": float(rot_tol),
    }
    ik = d.call("solve_ik", args, text="Solve a collision-checked grasp/placement pose from the measured geometry.")
    dd = ik.get("data") or {}
    if not d.ok(ik) or not dd.get("converged"):
        return None
    joints = dd.get("joint_positions_deg")
    if not joints:
        return None
    coll = d.call(
        "check_collision",
        {**d.arm_args(), "joint_positions_deg": joints},
        text="Verify the planned configuration is collision-free before moving.",
    )
    cd = coll.get("data") or {}
    if not (d.ok(coll) and cd.get("supported", True) and cd.get("collision_free", True)):
        return None
    return {"joints": joints, "ik": dd}


def _move_linear_pose(
    d: Any,
    xyz: list[float],
    *,
    ori: dict[str, Any] | None = None,
    quaternion: list[float] | None = None,
    duration_s: float = 1.0,
    max_step_m: float = 0.004,
    pos_tol: float = 0.002,
    rot_tol: float = 0.01,
    timeout_s: float = 15.0,
) -> dict[str, Any]:
    args: dict[str, Any] = {
        **d.arm_args(),
        "x": round(float(xyz[0]), 4),
        "y": round(float(xyz[1]), 4),
        "z": round(float(xyz[2]), 4),
        "duration_s": float(duration_s),
        "timeout_s": float(timeout_s),
        "max_step_m": float(max_step_m),
        "position_tolerance_m": float(pos_tol),
        "rotation_tolerance_rad": float(rot_tol),
    }
    if quaternion is not None:
        args["quaternion"] = [float(v) for v in quaternion]
    elif ori is not None:
        args.update(ori)
    else:
        args["keep_orientation"] = True
    return d.call(
        "move_linear", args, text="Move along a controlled straight line with the held lid while preserving safety."
    )


def _get_tcp(d: Any) -> tuple[list[float], list[float]]:
    res = d.call(
        "get_tcp_pose", dict(d.arm_args()), text="Read the actual TCP pose for closed-loop placement correction."
    )
    td = res.get("data") or {}
    pos = [float(v) for v in (td.get("position_m") or [0.0, 0.0, 0.0])]
    quat = [float(v) for v in (td.get("quaternion_wxyz") or [1.0, 0.0, 0.0, 0.0])]
    return pos, quat


def POLICY(d: Any) -> tuple[bool, str]:
    from zion_agent.mathutil import quat_error_rotvec, quat_mul, quat_normalize, quat_rotate

    found = _find_lid_base(d)
    if found is None:
        return False, "lid_or_base_not_detected"
    obs, plane, lid_c, base_c = found
    lid = _refine_lid(obs, lid_c, plane)
    base = _refine_base(obs, base_c, plane)
    # The coarse depth-grid base component gives a stable footprint centre and
    # long-axis heading; refinement supplies the measured rim-top height.
    base["center"] = [float(v) for v in (base_c.get("bbox_center_m") or base_c["centroid_world_m"])[:2]]
    base["yaw_line"] = _wrap_line_deg(float(base_c.get("long_axis_yaw_deg") or 0.0))

    pitch = 120.0
    yaw_g = _wrap_line_deg(lid["yaw_line"])
    # For the B601-RS parallel jaws at this tilted pose the tapered finger tips
    # extend ~0.68 mm below the TCP; bring them just onto the lid top slab so
    # the jaws overlap the real 1.2 mm top stiffening ribs.
    pad_low_off = 0.00068
    horizontal_off = 0.00150
    contact_top = lid["top_z"] + 0.0002
    tcp_g = [
        lid["center"][0] + horizontal_off * math.cos(math.radians(yaw_g)),
        lid["center"][1] + horizontal_off * math.sin(math.radians(yaw_g)),
        contact_top + pad_low_off,
    ]
    ori_g = {"approach_pitch_deg": float(pitch), "approach_yaw_deg": round(float(yaw_g), 3), "roll_deg": 0.0}
    hover = [tcp_g[0], tcp_g[1], tcp_g[2] + 0.060]
    plan_g = _solve_hover(d, hover, ori_g, pos_tol=0.0015, rot_tol=0.02)
    if plan_g is None:
        return False, "grasp_pose_unreachable"
    if not d.set_gripper(d.arm, 70.0, duration_s=0.4):
        return False, "gripper_preopen_failed"
    mvj = d.call(
        "move_to_joints",
        {**d.arm_args(), "positions": plan_g["joints"], "duration_s": 1.0, "timeout_s": 15.0},
        text="Move to the collision-checked hover configuration above the observed lid ribs.",
    )
    if not d.ok(mvj):
        return False, "grasp_hover_motion_failed"
    mv_d = _move_linear_pose(
        d, tcp_g, ori=ori_g, duration_s=0.8, max_step_m=0.002, pos_tol=0.0008, rot_tol=0.015, timeout_s=12.0
    )
    if not d.ok(mv_d):
        return False, "grasp_descend_failed"
    gr = d.call(
        "grasp_object",
        {
            **d.arm_args(),
            "target_force_n": 12.0,
            "expected_width_m": 0.052,
            "open_first": False,
            "step_percent": 4.0,
            "fine_step_percent": 1.0,
            "timeout_s": 12.0,
        },
        text="Close the parallel jaws firmly on the lid's real stiffening ribs below the force limit.",
    )
    gd = gr.get("data") or {}
    if not d.ok(gr) or gd.get("state") != "force_reached":
        return False, "rib_grasp_failed"
    p_grasp, q_grasp = _get_tcp(d)
    # Rigid relation between the clamped lid and the gripper at grasp time.
    r_lid = [lid["center"][0] - p_grasp[0], lid["center"][1] - p_grasp[1]]
    top_rel = lid["top_z"] - p_grasp[2]
    lift = d.call(
        "move_relative",
        {**d.arm_args(), "dx": 0.0, "dy": 0.0, "dz": 0.050, "duration_s": 0.7, "timeout_s": 12.0},
        text="Lift the grasped lid clear of the base rim height.",
    )
    if not d.ok(lift):
        return False, "lid_lift_failed"

    # Rotate the clamped lid about the vertical axis to the observed base heading.
    delta_deg = _wrap_line_deg(base["yaw_line"] - lid["yaw_line"])
    a = math.radians(delta_deg)
    qz = [math.cos(a / 2.0), 0.0, 0.0, math.sin(a / 2.0)]
    q_place = [float(v) for v in quat_normalize(quat_mul(qz, q_grasp))]
    r_rot = [math.cos(a) * r_lid[0] - math.sin(a) * r_lid[1], math.sin(a) * r_lid[0] + math.cos(a) * r_lid[1]]
    target_xy = [base["center"][0] - r_rot[0], base["center"][1] - r_rot[1]]
    desired_top = float(base["top_z"]) + 0.004
    final_tcp_z = desired_top - top_rel
    hover_z = final_tcp_z + 0.040
    mv_above = _move_linear_pose(
        d,
        [target_xy[0], target_xy[1], hover_z],
        quaternion=q_place,
        duration_s=3.0,
        max_step_m=0.004,
        pos_tol=0.0015,
        rot_tol=0.006,
        timeout_s=22.0,
    )
    if not d.ok(mv_above):
        return False, "lid_transit_failed"

    # Closed-loop TCP feedback correction using the measured actual pose and
    # the calibrated rigid lid-to-gripper relation.
    for _ in range(2):
        p_now, q_now = _get_tcp(d)
        # Actual horizontal yaw of the gripper approach axis.
        ax = quat_rotate(q_now, [1.0, 0.0, 0.0])
        ay = math.degrees(math.atan2(float(ax[1]), float(ax[0])))
        a_now = math.radians(_wrap_deg(ay - yaw_g))
        rr = [
            math.cos(a_now) * r_lid[0] - math.sin(a_now) * r_lid[1],
            math.sin(a_now) * r_lid[0] + math.cos(a_now) * r_lid[1],
        ]
        lid_now_xy = [p_now[0] + rr[0], p_now[1] + rr[1]]
        dx = base["center"][0] - lid_now_xy[0]
        dy = base["center"][1] - lid_now_xy[1]
        err_rot = quat_error_rotvec(q_place, q_now)
        if math.hypot(dx, dy) < 0.0007 and float(np.linalg.norm(err_rot)) < 0.005:
            break
        mv_corr = _move_linear_pose(
            d,
            [p_now[0] + dx, p_now[1] + dy, p_now[2]],
            quaternion=q_place,
            duration_s=1.2,
            max_step_m=0.002,
            pos_tol=0.0008,
            rot_tol=0.005,
            timeout_s=16.0,
        )
        if not d.ok(mv_corr):
            return False, "lid_alignment_correction_failed"

    # Vertical straight-line placement descent, then release and retract.
    p_fin, q_fin = _get_tcp(d)
    mv_down = _move_linear_pose(
        d,
        [p_fin[0], p_fin[1], final_tcp_z],
        quaternion=q_fin,
        duration_s=1.4,
        max_step_m=0.0015,
        pos_tol=0.0008,
        rot_tol=0.005,
        timeout_s=16.0,
    )
    if not d.ok(mv_down) or (mv_down.get("data") or {}).get("reached") is False:
        return False, "lid_place_descent_failed"
    if not d.set_gripper(d.arm, 100.0, duration_s=0.5):
        return False, "lid_release_failed"
    ret = _move_linear_pose(
        d,
        [p_fin[0], p_fin[1], final_tcp_z + 0.050],
        quaternion=q_fin,
        duration_s=0.5,
        max_step_m=0.004,
        pos_tol=0.003,
        rot_tol=0.02,
        timeout_s=10.0,
    )
    if not d.ok(ret):
        return False, "lid_retract_failed"
    return True, ""


def VERIFIER(app: Any, task: dict[str, Any], result: Any, init_pose: dict[str, Any] | None) -> dict[str, Any]:
    """Independent simulator-state check that the real lid is seated on the base."""
    from zion_agent.mathutil import quat_conj, quat_rotate
    from zion_agent.training.dataset_v2 import _force_limit, within_force_limit
    from zion_agent.training.goals_v2 import _body_final_pose, _extract_telemetry_values_generic

    eng = app.engine
    lid_pose = _body_final_pose(eng, "scene_object_02")
    base_pose = _body_final_pose(eng, "fixture_01")
    checks: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {}
    ok = False
    if lid_pose is None or base_pose is None:
        checks.append(
            {
                "id": "lid_seated_on_real_base",
                "passed": False,
                "evidence": {
                    "reason": "lid_or_base_pose_unavailable",
                    "lid": lid_pose is not None,
                    "base": base_pose is not None,
                },
            }
        )
        return {"ok": False, "checks": checks, "metrics": metrics}
    lp = np.asarray(lid_pose["position_m"], dtype=float)
    bp = np.asarray(base_pose["position_m"], dtype=float)
    lq = lid_pose["quaternion_wxyz"]
    bq = base_pose["quaternion_wxyz"]
    rel = quat_rotate(quat_conj(bq), (lp - bp).tolist())
    # Base geometric centre offset in base body frame and seated height:
    # lid body origin should sit over base local (0.0005, 0.0045), z ~ +0.012 m.
    exp_xy = np.array([0.0005, 0.0045])
    lateral = float(np.linalg.norm(rel[:2] - exp_xy))
    seat_err = abs(float(rel[2]) - 0.012)
    lid_x = quat_rotate(lq, [1.0, 0.0, 0.0])
    base_x = quat_rotate(bq, [1.0, 0.0, 0.0])
    lid_y = quat_rotate(lq, [0.0, 1.0, 0.0])
    base_y = quat_rotate(bq, [0.0, 1.0, 0.0])
    lid_up = quat_rotate(lq, [0.0, 0.0, 1.0])
    align_x = abs(float(np.dot(lid_x, base_x)))
    align_y = abs(float(np.dot(lid_y, base_y)))
    upright = float(lid_up[2])
    # Actual collider contacts between lid and base at final state.
    import mujoco

    lid_bid = mujoco.mj_name2id(eng.model, mujoco.mjtObj.mjOBJ_BODY, "scene_object_02")
    base_bid = mujoco.mj_name2id(eng.model, mujoco.mjtObj.mjOBJ_BODY, "fixture_01")
    contact_pairs = 0
    for i in range(int(eng.data.ncon)):
        c = eng.data.contact[i]
        g1 = int(eng.model.geom_bodyid[int(c.geom1)])
        g2 = int(eng.model.geom_bodyid[int(c.geom2)])
        if {g1, g2} == {lid_bid, base_bid}:
            contact_pairs += 1
    moved = 1.0
    if init_pose and init_pose.get("position_m"):
        moved = float(np.linalg.norm((lp - np.asarray(init_pose["position_m"], dtype=float))[:2]))
    tele = _extract_telemetry_values_generic(result)
    fl = _force_limit(app, task)
    force_ok = bool(
        not tele.get("damage")
        and not tele.get("overload")
        and within_force_limit(app, task, tele.get("peak_force_n") or 0.0)
    )
    pos_ok = bool(lateral <= 0.008 and seat_err <= 0.004)
    ori_ok = bool(upright >= 0.995 and align_x >= 0.995 and align_y >= 0.995)
    contact_ok = bool(contact_pairs >= 1)
    ok = bool(pos_ok and ori_ok and contact_ok and moved >= 0.12 and force_ok)
    metrics.update(
        {
            "lid_rel_base_xyz_m": [round(float(v), 4) for v in rel],
            "lateral_error_m": round(lateral, 4),
            "seat_z_error_m": round(seat_err, 4),
            "lid_upright_z": round(upright, 4),
            "lid_base_axis_dot_x": round(align_x, 4),
            "lid_base_axis_dot_y": round(align_y, 4),
            "lid_base_contact_pairs": int(contact_pairs),
            "moved_xy_m": round(moved, 4),
            "peak_force_n": tele.get("peak_force_n"),
            "force_limit_n": fl,
        }
    )
    checks.append(
        {
            "id": "lid_seated_on_real_base",
            "passed": pos_ok,
            "evidence": {
                "rel_base_xyz_m": metrics["lid_rel_base_xyz_m"],
                "lateral_error_m": metrics["lateral_error_m"],
                "seat_z_error_m": metrics["seat_z_error_m"],
            },
        }
    )
    checks.append(
        {
            "id": "lid_orientation_aligned_upright",
            "passed": ori_ok,
            "evidence": {
                "upright_z": metrics["lid_upright_z"],
                "axis_dot_x": metrics["lid_base_axis_dot_x"],
                "axis_dot_y": metrics["lid_base_axis_dot_y"],
            },
        }
    )
    checks.append(
        {"id": "lid_contact_with_real_base", "passed": contact_ok, "evidence": {"contact_pairs": int(contact_pairs)}}
    )
    checks.append(
        {
            "id": "lid_moved_from_initial_bench_pose",
            "passed": bool(moved >= 0.12),
            "evidence": {"moved_xy_m": metrics["moved_xy_m"], "min_moved_xy_m": 0.12},
        }
    )
    checks.append(
        {
            "id": "valid_lid_grasp_and_bounded_force",
            "passed": bool(force_ok),
            "evidence": {
                "peak_force_n": tele.get("peak_force_n"),
                "force_limit_n": fl,
                "damage": tele.get("damage"),
                "overload": tele.get("overload"),
            },
        }
    )
    return {"ok": ok, "checks": checks, "metrics": metrics}
