"""Observation-driven policy and independent verifier for din_terminal_screw.

The task uses the real precision screwdriver (blue cylindrical handle, steel
shaft, flat steel tip) and the real hinged DIN terminal screw.  The policy
observes both objects only through model-facing RGB-D tool results, fits the
real handle cylinder to locate the handle and shaft/tip axis, locates the green
terminal block and its real screw position from the observed block geometry,
grasps the real blue handle, aligns the real steel tip with the real screw slot
and rotates the real hinged screw.  The verifier reads only simulator body,
joint, geom and contact state after the attempt (never policy-private
goal_evidence).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from zion_agent.mathutil import (
    mat_to_quat,
    quat_mul,
    quat_normalize,
    quat_rotate,
    quat_to_mat,
)
from zion_agent.training.dataset_v2 import _depth_point_cloud, analyze_depth_grid
from zion_agent.training.goals_v2 import (
    TOOL_CONTACT_OFFSET_X_M,
    _candidate_quat,
    _color_world_points,
)

# Real precision_screwdriver asset geometry (metres, local driver frame).
_HANDLE_CENTER_X = -0.04075
_HANDLE_RADIUS = 0.008
_TIP_CENTER_X = 0.07325
_TIP_HALF_X = 0.005
_TIP_CENTER_Z = 0.003
_HANDLE_CENTER_Z = 0.008
_DRIVER_TIP_DX = _TIP_CENTER_X - _HANDLE_CENTER_X  # 0.114
_DRIVER_TIP_END_DX = (_TIP_CENTER_X + _TIP_HALF_X) - _HANDLE_CENTER_X  # 0.119
_DRIVER_TIP_DZ = _TIP_CENTER_Z - _HANDLE_CENTER_Z  # -0.005

# Real terminal_block_din_4way asset geometry (metres, local block frame).
_SCREW_LOCAL = np.array([-0.0057, -0.00425], dtype=float)
_GREEN_CENTER_LOCAL_Y = -0.00025
_WIRE_Y_LOCAL = 0.01535
_WIRE_X_LOCALS = (-0.017, -0.0057, 0.0056, 0.0169)
_SCREW_TOP_LOCAL_Z = 0.0375  # hinge pos z=0.034 + slot collider top z=0.0035


# --------------------------------------------------------------------------- #
# Observation helpers (model-facing RGB-D data only)
# --------------------------------------------------------------------------- #


def _observe_camera(d: Any, camera: str) -> dict[str, Any] | None:
    """Capture a high-resolution RGB-D pair from one camera via production tools."""
    res = d.multi(
        [
            (
                "get_depth_map",
                {"camera": camera, "width": 640, "height": 480, "format": "stats", "grid_cols": 160, "grid_rows": 120},
            ),
            ("get_image", {"camera": camera, "width": 640, "height": 480}),
        ],
        text=f"Capture RGB-D from {camera} to observe the real screwdriver and terminal block geometry.",
    )
    if len(res) < 2 or not d.ok(res[0]) or not d.ok(res[1]):
        return None
    depth = res[0].get("data") or {}
    img = res[1].get("data") or {}
    image_path = str(img.get("saved_path") or "")
    if not image_path:
        for ref in img.get("llm_images") or []:
            if isinstance(ref, dict) and ref.get("path"):
                image_path = str(ref["path"])
                break
    if not image_path or not depth:
        return None
    analysis = analyze_depth_grid(image_path, depth)
    plane = analysis.get("plane_z_m")
    if plane is None:
        return None
    return {
        "camera": camera,
        "depth": depth,
        "image": img,
        "image_path": image_path,
        "analysis": analysis,
        "plane_z": float(plane),
    }


def _cluster_points(points: np.ndarray, link: float) -> list[np.ndarray]:
    """Single-linkage spatial clusters for a small colour point cloud."""
    n = len(points)
    if n == 0:
        return []
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if float(np.linalg.norm(points[i] - points[j])) <= link:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return [points[idx] for idx in groups.values()]


def _fit_cylinder(
    points: np.ndarray, radius: float, camera_pos: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit a fixed-radius cylinder axis to observed handle-surface points."""
    centroid = points.mean(axis=0)
    cov = np.cov((points - centroid).T)
    vals, vecs = np.linalg.eigh(cov)
    u = vecs[:, int(np.argmax(vals))]
    u = u / max(float(np.linalg.norm(u)), 1e-9)
    # Canonical sign keeps the Gauss-Newton linearisation well-conditioned.
    if u[int(np.argmax(np.abs(u)))] < 0.0:
        u = -u
    if camera_pos is not None:
        # Visible half-cylinder surfaces are centred ~(pi/4)*R toward camera
        # from the true cylinder axis; use that as the optimizer's start.
        vdir = np.asarray(camera_pos, dtype=float) - centroid
        vdir = vdir / max(float(np.linalg.norm(vdir)), 1e-9)
        vperp = vdir - float(np.dot(vdir, u)) * u
        c = centroid - (math.pi / 4.0) * float(radius) * vperp
    else:
        c = centroid.copy()

    def residual(u_: np.ndarray, c_: np.ndarray) -> np.ndarray:
        d = points - c_
        along = d @ u_
        perp = d - np.outer(along, u_)
        return np.linalg.norm(perp, axis=1) - float(radius)

    r = residual(u, c)
    for _ in range(15):
        mad = float(np.median(np.abs(r))) + 1e-9
        wgt = 1.0 / np.sqrt(1.0 + (r / (3.0 * mad)) ** 2)
        jac = np.zeros((len(points), 6), dtype=float)
        eps = 1e-4
        for k in range(3):
            du = np.zeros(3)
            du[k] = eps
            jac[:, k] = (residual(u + du, c) - r) / eps
        for k in range(3):
            dc = np.zeros(3)
            dc[k] = eps
            jac[:, 3 + k] = (residual(u, c + dc) - r) / eps
        A = jac * wgt[:, None]
        b = -r * wgt
        H = A.T @ A + 1e-9 * np.eye(6)
        g = A.T @ b
        try:
            step = np.linalg.solve(H, g)
        except Exception:
            break
        u = u + step[:3]
        u = u / max(float(np.linalg.norm(u)), 1e-9)
        c = c + step[3:]
        r = residual(u, c)
        if float(np.linalg.norm(step)) < 1e-7:
            break
    return u, c, float(np.sqrt(np.mean(r**2)))


def _observe_driver(obs: dict[str, Any]) -> dict[str, Any] | None:
    """Detect the real precision screwdriver handle and tip axis from RGB-D."""
    plane = obs["plane_z"]
    path = obs["image_path"]
    depth = obs["depth"]
    bp = _color_world_points(path, depth, "blue")
    bp = bp[
        (bp[:, 2] > plane + 0.008)
        & (bp[:, 2] < plane + 0.06)
        & (bp[:, 0] > -0.6)
        & (bp[:, 0] < 0.6)
        & (bp[:, 1] > -0.5)
        & (bp[:, 1] < 0.4)
    ]
    clusters = _cluster_points(bp, 0.018)
    if not clusters:
        return None
    handle = max(clusters, key=len)
    if len(handle) < 24:
        return None
    pose = depth.get("camera_pose") or {}
    cam_pos = np.asarray(pose.get("position_m") or [0.0, 0.0, 2.0], dtype=float)
    u_fit, c_fit, _ = _fit_cylinder(handle, _HANDLE_RADIUS, camera_pos=cam_pos)
    # Project the visible-surface centroid onto the fitted cylinder axis:
    # the fit gives the true axis line, and the along-axis centroid is close
    # to the handle mid-length for a roughly symmetric cylinder.
    centroid = handle.mean(axis=0)
    t = float(np.dot(centroid - c_fit, u_fit))
    handle_center = c_fit + t * u_fit
    vdir = cam_pos - centroid
    vdir = vdir / max(float(np.linalg.norm(vdir)), 1e-9)
    # Determine handle->tip direction from observed non-blue shaft/tip points.
    counts: list[int] = []
    for sign in (1.0, -1.0):
        count = 0
        for color in ("dark", "grey"):
            pts = _color_world_points(path, depth, color)
            pts = pts[
                (pts[:, 2] > plane + 0.0005)
                & (pts[:, 2] < plane + 0.06)
                & (pts[:, 0] > -0.6)
                & (pts[:, 0] < 0.6)
                & (pts[:, 1] > -0.5)
                & (pts[:, 1] < 0.4)
            ]
            if len(pts) == 0:
                continue
            rel = pts - handle_center
            along = rel @ u_fit
            perp = rel - np.outer(along, u_fit)
            dist = np.linalg.norm(perp, axis=1)
            sel = (dist < 0.015) & (along * sign > 0.043) & (along * sign < 0.16)
            count += int(np.sum(sel))
        if count == 0:
            P, _, valid = _depth_point_cloud(path, depth)
            pts = P[valid]
            rel = pts - handle_center
            along = rel @ u_fit
            perp = rel - np.outer(along, u_fit)
            dist = np.linalg.norm(perp, axis=1)
            sel = (
                (dist < 0.016)
                & (pts[:, 2] > plane + 0.0008)
                & (pts[:, 2] < plane + 0.06)
                & (along * sign > 0.043)
                & (along * sign < 0.16)
            )
            count += int(np.sum(sel))
        counts.append(count)
    if counts[0] == counts[1]:
        return None
    sign = 1.0 if counts[0] > counts[1] else -1.0
    axis = sign * u_fit
    # Tool local z axis (upward perpendicular to the resting shaft).
    up = np.array([0.0, 0.0, 1.0])
    z_tool = up - float(np.dot(up, axis)) * axis
    z_tool = z_tool / max(float(np.linalg.norm(z_tool)), 1e-9)
    y_tool = np.cross(z_tool, axis)
    y_tool = y_tool / max(float(np.linalg.norm(y_tool)), 1e-9)
    R_tool = np.column_stack([axis, y_tool, z_tool])
    tip_end = handle_center + axis * _DRIVER_TIP_END_DX + z_tool * _DRIVER_TIP_DZ
    # Score views that look perpendicular to the shaft for best geometry.
    view_cos = abs(float(np.dot(vdir, axis)))
    score = len(handle) * (1.0 - view_cos)
    return {
        "handle_center": handle_center,
        "axis": axis,
        "z_tool": z_tool,
        "R_tool": R_tool,
        "tip_end": tip_end,
        "score": score,
        "camera": obs["camera"],
        "points": len(handle),
    }


def _detect_block_on_obs(obs: dict[str, Any], ref_lx: np.ndarray | None = None) -> dict[str, Any] | None:
    """Detect the real green DIN terminal block in one observation."""
    plane = obs["plane_z"]
    path = obs["image_path"]
    depth = obs["depth"]
    gp = _color_world_points(path, depth, "green")
    gp = gp[
        (gp[:, 2] > plane + 0.002)
        & (gp[:, 2] < plane + 0.075)
        & (gp[:, 0] > -0.9)
        & (gp[:, 0] < 0.7)
        & (gp[:, 1] > -0.45)
        & (gp[:, 1] < 0.55)
    ]
    clusters = _cluster_points(gp, 0.02)
    candidates = []
    for cl in clusters:
        if len(cl) < 20:
            continue
        ex = float(cl[:, 0].max() - cl[:, 0].min())
        ey = float(cl[:, 1].max() - cl[:, 1].min())
        if max(ex, ey) > 0.11 or min(ex, ey) < 0.012:
            continue
        candidates.append(cl)
    if not candidates:
        return None
    block = max(candidates, key=len)
    xy = block[:, :2]
    c2 = xy.mean(axis=0)
    cov = np.cov((xy - c2).T)
    vals, vecs = np.linalg.eigh(cov)
    ax = vecs[:, int(np.argmax(vals))]
    ax = ax / max(float(np.linalg.norm(ax)), 1e-9)
    if ref_lx is not None and float(np.dot(ax, ref_lx[:2])) < 0.0:
        ax = -ax
    lx = np.array([ax[0], ax[1], 0.0], dtype=float)
    ly = np.array([-lx[1], lx[0], 0.0], dtype=float)
    # Oriented bounding-box center of the observed green body.
    along = xy @ lx[:2]
    perp = xy @ ly[:2]
    bc_xy = lx[:2] * 0.5 * (float(along.min()) + float(along.max())) + ly[:2] * 0.5 * (
        float(perp.min()) + float(perp.max())
    )
    # Unpack green visual box center offset (local y = -0.00025).
    origin_xy = bc_xy - ly[:2] * _GREEN_CENTER_LOCAL_Y
    # Feature visibility from this camera relative to the block.
    pose = depth.get("camera_pose") or {}
    cam_pos = np.asarray(pose.get("position_m") or [0.0, 0.0, 2.0], dtype=float)
    cam_rel = cam_pos[:2] - bc_xy
    wire_visible = float(np.dot(cam_rel, ly[:2])) > 0.0
    strip_visible = float(np.dot(cam_rel, -ly[:2])) > 0.0
    scores = {1.0: 0, -1.0: 0}
    for sgn in (1.0, -1.0):
        lxs = sgn * lx
        lys = np.array([-lxs[1], lxs[0], 0.0], dtype=float)
        # Marking strip (white) on local -y side: center local (0,-0.01575).
        if strip_visible:
            wp = _color_world_points(path, depth, "white")
            wp = wp[
                (wp[:, 2] > plane + 0.015)
                & (wp[:, 2] < plane + 0.036)
                & (wp[:, 0] > -0.9)
                & (wp[:, 0] < 0.7)
                & (wp[:, 1] > -0.45)
                & (wp[:, 1] < 0.55)
            ]
            if len(wp):
                rel = wp[:, :2] - (origin_xy + lys[:2] * (-0.01575))
                al = rel @ lxs[:2]
                pe = rel @ lys[:2]
                sel = (np.abs(al) < 0.027) & (np.abs(pe) < 0.008)
                scores[sgn] += int(np.sum(sel)) * 2
        # Wire entry dark slots on local +y side.
        if wire_visible:
            dp = _color_world_points(path, depth, "dark")
            dp = dp[
                (dp[:, 2] > plane + 0.005)
                & (dp[:, 2] < plane + 0.032)
                & (dp[:, 0] > -0.9)
                & (dp[:, 0] < 0.7)
                & (dp[:, 1] > -0.45)
                & (dp[:, 1] < 0.55)
            ]
            if len(dp):
                for lxi in _WIRE_X_LOCALS:
                    wc = origin_xy + lxs[:2] * lxi + lys[:2] * _WIRE_Y_LOCAL
                    rel = dp[:, :2] - wc
                    al = rel @ lxs[:2]
                    pe = rel @ lys[:2]
                    sel = (np.abs(al) < 0.004) & (np.abs(pe) < 0.006)
                    scores[sgn] += int(np.sum(sel))
    sign = 1.0 if scores[1.0] >= scores[-1.0] else -1.0
    lx = sign * lx
    ly = np.array([-lx[1], lx[0], 0.0], dtype=float)
    origin_xy = bc_xy - ly[:2] * _GREEN_CENTER_LOCAL_Y
    return {
        "origin_xy": origin_xy,
        "bc_xy": bc_xy,
        "lx": lx,
        "ly": ly,
        "scores": scores,
        "points": len(block),
        "camera": obs["camera"],
        "plane_z": plane,
    }


def _observe_terminal(observations: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Fuse block detections, using overhead geometry for center/yaw sign voting."""
    by_cam = {o["camera"]: o for o in observations}
    ref = None
    if "cam_overhead" in by_cam:
        ref = _detect_block_on_obs(by_cam["cam_overhead"])
    if ref is None:
        for obs in observations:
            ref = _detect_block_on_obs(obs)
            if ref is not None:
                break
    if ref is None:
        return None
    ref_lx = ref["lx"]
    votes = {1.0: 0, -1.0: 0}
    overhead_scores = ref.get("scores") or {}
    for sgn in (1.0, -1.0):
        votes[sgn] += int(overhead_scores.get(sgn, 0))
    for obs in observations:
        if obs["camera"] == (ref.get("camera") or ""):
            continue
        det = _detect_block_on_obs(obs, ref_lx=ref_lx)
        if det is None:
            continue
        sc = det.get("scores") or {}
        votes[1.0] += int(sc.get(1.0, 0))
        votes[-1.0] += int(sc.get(-1.0, 0))
    sign = 1.0 if votes[1.0] >= votes[-1.0] else -1.0
    lx = sign * ref["lx"]
    ly = np.array([-lx[1], lx[0], 0.0], dtype=float)
    bc_xy = np.asarray(ref["bc_xy"], dtype=float)
    origin_xy = bc_xy - ly[:2] * _GREEN_CENTER_LOCAL_Y
    screw_xy = origin_xy + lx[:2] * _SCREW_LOCAL[0] + ly[:2] * _SCREW_LOCAL[1]
    # Real block rests on the measured bench plane (small scene placement gap).
    base_z = float(ref["plane_z"]) + 0.0008
    screw_top_z = base_z + _SCREW_TOP_LOCAL_Z
    return {
        "origin_xy": origin_xy,
        "screw_xy": screw_xy,
        "lx": lx,
        "ly": ly,
        "screw_top_z": float(screw_top_z),
        "base_z": float(base_z),
        "source_camera": ref.get("camera"),
        "sign_votes": votes,
    }


def _rotation_z(angle_deg: float) -> np.ndarray:
    a = math.radians(float(angle_deg))
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


# --------------------------------------------------------------------------- #
# Policy
# --------------------------------------------------------------------------- #


def POLICY(d: Any) -> tuple[bool, str]:
    """Observe real tool/terminal geometry, grasp the handle, engage and turn the screw."""
    cameras = ["cam_overhead"]
    for c in ("cam_corner_close", "cam_robot_pov", "cam_oblique"):
        if c not in cameras:
            cameras.append(c)
    observations: list[dict[str, Any]] = []
    driver_best: dict[str, Any] | None = None
    for cam in cameras:
        obs = _observe_camera(d, cam)
        if obs is None:
            continue
        observations.append(obs)
        drv = _observe_driver(obs)
        if drv is not None and (driver_best is None or drv["score"] > driver_best["score"]):
            driver_best = drv
        if driver_best is not None and cam == "cam_overhead":
            # Overhead already resolved a valid driver + terminal block view.
            term = _observe_terminal(observations)
            if term is not None:
                break
    if driver_best is None:
        return False, "screwdriver_not_observed"
    terminal = _observe_terminal(observations)
    if terminal is None:
        return False, "terminal_block_not_observed"

    handle = np.asarray(driver_best["handle_center"], dtype=float)
    R_tool_rest = np.asarray(driver_best["R_tool"], dtype=float)
    tool_axis = R_tool_rest[:, 0]
    tip_center_rest = handle + R_tool_rest[:, 0] * _DRIVER_TIP_DX + R_tool_rest[:, 2] * _DRIVER_TIP_DZ
    screw_xy = np.asarray(terminal["screw_xy"], dtype=float)
    screw_top_z = float(terminal["screw_top_z"])
    slot_dir = np.asarray(terminal["lx"], dtype=float)

    shaft_yaw = math.degrees(math.atan2(float(tool_axis[1]), float(tool_axis[0])))

    # Open the gripper before preflighting the open-jaw grasp configuration.
    if not d.set_gripper(d.arm, 100.0, duration_s=0.5):
        return False, "gripper_open_failed"

    offset = float(TOOL_CONTACT_OFFSET_X_M)
    ori_grasp = None
    q_grasp = None
    adir_g = None
    tcp_g = None
    for dpitch in (0.0, -5.0, 5.0, -10.0, 10.0, -15.0, 15.0):
        for gpitch in (130.0, 135.0, 125.0, 140.0, 120.0, 145.0):
            cand = {
                "approach_pitch_deg": float(gpitch),
                "approach_yaw_deg": float(shaft_yaw + dpitch),
                "roll_deg": 180.0,
            }
            q_try = _candidate_quat(cand)
            adir = np.asarray(quat_rotate(q_try, [1.0, 0.0, 0.0]), dtype=float)
            tcp_try = handle + offset * adir
            hover_try = tcp_try + np.array([0.0, 0.0, 0.070])
            ok_pair = True
            for pos_try in (hover_try, tcp_try):
                r_ik = d.call(
                    "solve_ik",
                    {
                        **d.arm_args(),
                        "x": round(float(pos_try[0]), 4),
                        "y": round(float(pos_try[1]), 4),
                        "z": round(float(pos_try[2]), 4),
                        "quaternion": [float(v) for v in q_try],
                    },
                    text="Preflight IK reachability for grasping the real screwdriver handle.",
                )
                ikd = r_ik.get("data") or {}
                if not d.ok(r_ik) or not ikd.get("converged"):
                    ok_pair = False
                    break
                ck = d.call(
                    "check_collision",
                    {
                        **d.arm_args(),
                        "joint_positions_deg": ikd.get("joint_positions_deg"),
                    },
                    text="Check the grasp configuration is collision-free with the real tool and fixture.",
                )
                ckd = ck.get("data") or {}
                if not (d.ok(ck) and ckd.get("supported", True) and ckd.get("collision_free")):
                    ok_pair = False
                    break
            if ok_pair:
                ori_grasp = cand
                q_grasp = q_try
                adir_g = adir
                tcp_g = tcp_try
                break
        if ori_grasp is not None:
            break
    if ori_grasp is None or q_grasp is None or adir_g is None or tcp_g is None:
        return False, "screwdriver_grasp_ik_unreachable"

    quat_to_mat(q_grasp)
    grasp_xyz = [
        round(float(handle[0]), 4),
        round(float(handle[1]), 4),
        round(float(handle[2] + offset * adir_g[2]), 4),
    ]
    ok_g, det_g = d.grasp_at(
        d.arm,
        grasp_xyz,
        [ori_grasp],
        force_n=14.0,
        expected_width_m=0.020,
        hover_dz=0.070,
        lift_dz=0.060,
        compensate_offset=True,
    )
    if not ok_g:
        return False, f"screwdriver_pick_failed:{det_g.get('stage')}"

    # Read the actual held TCP pose and build the rigid TCP <- tool transform.
    tcp_res = d.call(
        "get_tcp_pose", dict(d.arm_args()), text="Read the held TCP pose after lifting the real precision screwdriver."
    )
    td = tcp_res.get("data") or {}
    q_now = [float(v) for v in (td.get("quaternion_wxyz") or q_grasp)]
    R_now = quat_to_mat(q_now)
    R_tool_in_tcp = R_now.T @ R_tool_rest
    local_tip_end = R_now.T @ (tip_center_rest - tcp_g)

    # Target tool orientation: the real shaft axis is held nearly vertical
    # (10 deg tilt keeps the arm wrist within its conservative limits) with a
    # fixed wrist roll that preflights as reachable over the full tightening
    # sweep around the observed screw axis.
    lx2 = np.array([slot_dir[0], slot_dir[1]], dtype=float)
    lx2 = lx2 / max(float(np.linalg.norm(lx2)), 1e-9)
    ly2 = np.array([-lx2[1], lx2[0]], dtype=float)
    tilt_dir = -0.866 * ly2 + 0.5 * lx2
    tilt_dir = tilt_dir / max(float(np.linalg.norm(tilt_dir)), 1e-9)
    tilt_rad = math.radians(10.0)
    x_tool = np.array(
        [math.sin(tilt_rad) * float(tilt_dir[0]), math.sin(tilt_rad) * float(tilt_dir[1]), -math.cos(tilt_rad)]
    )
    x_tool = x_tool / max(float(np.linalg.norm(x_tool)), 1e-9)
    a_ref = np.array([1.0, 0.0, 0.0]) if abs(float(x_tool[0])) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = a_ref - float(np.dot(a_ref, x_tool)) * x_tool
    e1 = e1 / max(float(np.linalg.norm(e1)), 1e-9)
    e2 = np.cross(x_tool, e1)
    beta = math.radians(30.0)
    y_tool = math.cos(beta) * e1 + math.sin(beta) * e2
    z_tool_t = np.cross(x_tool, y_tool)
    z_tool_t = z_tool_t / max(float(np.linalg.norm(z_tool_t)), 1e-9)
    R_tool_b = np.column_stack([x_tool, y_tool, z_tool_t])
    R_tcp_b = R_tool_b @ R_tool_in_tcp.T
    q_b = mat_to_quat(R_tcp_b)

    total_deg = 45.0
    steps = 9
    press_depth = 0.0008
    # Lowest point of the real tip collider box below its centre along world Z
    # for this tool orientation (world-Z rotation preserves axis z components).
    lowest_off = -(
        _TIP_HALF_X * abs(float(R_tool_b[2, 0]))
        + 0.002 * abs(float(R_tool_b[2, 1]))
        + 0.001 * abs(float(R_tool_b[2, 2]))
    )
    tip_engage = np.array([float(screw_xy[0]), float(screw_xy[1]), float(screw_top_z - press_depth - lowest_off)])
    tip_hover = np.array([float(screw_xy[0]), float(screw_xy[1]), float(screw_top_z + 0.035)])
    chosen_q = q_b
    chosen_engage_tcp = tip_engage - R_tcp_b @ local_tip_end
    chosen_hover_tcp = tip_hover - R_tcp_b @ local_tip_end

    # Preflight hover, engagement and the full tightening sweep.
    for pos_try, quat_try, label in (
        (chosen_hover_tcp, chosen_q, "raised driver hover"),
        (chosen_engage_tcp, chosen_q, "initial screw-slot engagement"),
    ):
        res_ik = d.call(
            "solve_ik",
            {
                **d.arm_args(),
                "x": round(float(pos_try[0]), 4),
                "y": round(float(pos_try[1]), 4),
                "z": round(float(pos_try[2]), 4),
                "quaternion": [float(v) for v in quat_try],
            },
            text=f"Preflight IK for the {label} pose.",
        )
        rd = res_ik.get("data") or {}
        if not d.ok(res_ik) or not rd.get("converged"):
            return False, "screwdriver_tighten_ik_unreachable"
        ck = d.call(
            "check_collision",
            {
                **d.arm_args(),
                "joint_positions_deg": rd.get("joint_positions_deg"),
            },
            text="Verify the planned tightening configuration is collision-free.",
        )
        ckd = ck.get("data") or {}
        if not (d.ok(ck) and ckd.get("supported", True) and ckd.get("collision_free")):
            return False, "screwdriver_tighten_collision"
    for k in range(1, steps + 1):
        R_k = _rotation_z(float(k) * total_deg / steps) @ R_tool_b
        R_tcp_k = R_k @ R_tool_in_tcp.T
        q_k = mat_to_quat(R_tcp_k)
        tcp_k = tip_engage - R_tcp_k @ local_tip_end
        res_ik = d.call(
            "solve_ik",
            {
                **d.arm_args(),
                "x": round(float(tcp_k[0]), 4),
                "y": round(float(tcp_k[1]), 4),
                "z": round(float(tcp_k[2]), 4),
                "quaternion": [float(v) for v in q_k],
            },
            text="Preflight the screwdriver tightening sweep IK around the real screw axis.",
        )
        rd = res_ik.get("data") or {}
        if not d.ok(res_ik) or not rd.get("converged"):
            return False, "screwdriver_tighten_ik_unreachable"
        ck = d.call(
            "check_collision",
            {
                **d.arm_args(),
                "joint_positions_deg": rd.get("joint_positions_deg"),
            },
            text="Verify the tightening sweep pose stays collision-free.",
        )
        ckd = ck.get("data") or {}
        if not (d.ok(ck) and ckd.get("supported", True) and ckd.get("collision_free")):
            return False, "screwdriver_tighten_collision"

    # Lift/reorient high above the terminal, then descend along the real shaft.
    ok_hov, _det_hov = d.plan_move(
        d.arm,
        [float(v) for v in chosen_hover_tcp],
        [{"quaternion": [float(v) for v in chosen_q]}],
        duration_s=2.4,
        timeout_s=20.0,
    )
    if not ok_hov:
        return False, "screwdriver_hover_failed"
    engage_mv = d.call(
        "move_linear",
        {
            **d.arm_args(),
            "x": round(float(chosen_engage_tcp[0]), 4),
            "y": round(float(chosen_engage_tcp[1]), 4),
            "z": round(float(chosen_engage_tcp[2]), 4),
            "keep_orientation": True,
            "duration_s": 1.4,
            "timeout_s": 12.0,
            "max_step_m": 0.0025,
            "position_tolerance_m": 0.0008,
            "rotation_tolerance_rad": 0.01,
        },
        text="Lower the held screwdriver precisely along its shaft to seat the real tip on the screw slot.",
    )
    if not d.ok(engage_mv) or ((engage_mv.get("data") or {}).get("reached") is False):
        return False, "screwdriver_engage_motion_failed"

    def _align_tip(target: np.ndarray, *, text: str) -> bool:
        for _ in range(2):
            tr = d.call(
                "get_tcp_pose",
                dict(d.arm_args()),
                text="Read the TCP pose to compare the held tip with the observed screw slot.",
            )
            td2 = tr.get("data") or {}
            p_now = td2.get("position_m")
            q_now = td2.get("quaternion_wxyz")
            if not p_now or not q_now or not d.ok(tr):
                return False
            p_now = np.asarray(p_now, dtype=float)
            R_now = quat_to_mat(q_now)
            tip_now = p_now + R_now @ local_tip_end
            delta = np.asarray(target, dtype=float) - tip_now
            if float(np.linalg.norm(delta)) <= 0.0006:
                return True
            dest = p_now + delta
            mv = d.call(
                "move_linear",
                {
                    **d.arm_args(),
                    "x": round(float(dest[0]), 4),
                    "y": round(float(dest[1]), 4),
                    "z": round(float(dest[2]), 4),
                    "keep_orientation": True,
                    "duration_s": 0.8,
                    "timeout_s": 10.0,
                    "max_step_m": 0.0020,
                    "position_tolerance_m": 0.0008,
                    "rotation_tolerance_rad": 0.01,
                },
                text=text,
            )
            if not d.ok(mv) or ((mv.get("data") or {}).get("reached") is False):
                return False
        return True

    if not _align_tip(tip_engage, text="Fine-align the real steel tip over the real screw slot before turning."):
        return False, "screwdriver_engage_align_failed"

    q_cur = np.asarray(chosen_q, dtype=float)
    for k in range(1, steps + 1):
        half = math.radians(total_deg / steps) / 2.0
        qz = np.array([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=float)
        q_cur = quat_normalize(quat_mul(qz, q_cur))
        R_new = quat_to_mat(q_cur)
        tcp_new = tip_engage - R_new @ local_tip_end
        mv = d.call(
            "move_to_pose",
            {
                **d.arm_args(),
                "x": round(float(tcp_new[0]), 4),
                "y": round(float(tcp_new[1]), 4),
                "z": round(float(tcp_new[2]), 4),
                "quaternion": [float(v) for v in q_cur],
                "duration_s": 0.55,
                "timeout_s": 8.0,
                "position_tolerance_m": 0.0008,
                "rotation_tolerance_rad": 0.01,
            },
            text="Turn the engaged real screwdriver tip around the real screw axis to tighten the hinged terminal screw.",
        )
        if not d.ok(mv) or ((mv.get("data") or {}).get("reached") is False):
            return False, "screwdriver_turn_failed"
    if not _align_tip(
        tip_engage, text="Keep the real steel tip seated in contact with the tightened real terminal screw."
    ):
        return False, "screwdriver_final_contact_failed"
    return True, ""


# --------------------------------------------------------------------------- #
# Verifier (actual simulator body/joint/geom/contact state only)
# --------------------------------------------------------------------------- #


def _contact_pairs(eng: Any, body_a: str, body_b: str) -> list[dict[str, Any]]:
    """Return actual MuJoCo contact pairs between two bodies."""
    import mujoco

    pairs: list[dict[str, Any]] = []
    try:
        with eng.lock:
            bid_a = int(mujoco.mj_name2id(eng.model, mujoco.mjtObj.mjOBJ_BODY, body_a))
            bid_b = int(mujoco.mj_name2id(eng.model, mujoco.mjtObj.mjOBJ_BODY, body_b))
            if bid_a < 0 or bid_b < 0:
                return pairs
            for i in range(int(eng.data.ncon)):
                c = eng.data.contact[i]
                g1, g2 = int(c.geom1), int(c.geom2)
                b1 = int(eng.model.geom_bodyid[g1])
                b2 = int(eng.model.geom_bodyid[g2])
                if {b1, b2} == {bid_a, bid_b}:
                    n1 = mujoco.mj_id2name(eng.model, mujoco.mjtObj.mjOBJ_GEOM, g1) or ""
                    n2 = mujoco.mj_id2name(eng.model, mujoco.mjtObj.mjOBJ_GEOM, g2) or ""
                    pairs.append({"geom1": n1, "geom2": n2, "dist": round(float(c.dist), 5)})
    except Exception:
        return pairs
    return pairs


def VERIFIER(app: Any, task: dict[str, Any], result: Any, init_pose: dict[str, Any] | None) -> dict[str, Any]:
    """Verify real hinged-screw rotation and real driver-tip engagement/contact."""
    import mujoco

    eng = app.engine
    checks: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {}
    screw_angle_deg = None
    screw_range_deg = None
    slot_pos = None
    head_pos = None
    tip_pos = None
    tip_col_pos = None
    axis_down = None
    try:
        with eng.lock:
            mujoco.mj_kinematics(eng.model, eng.data)
            mujoco.mj_comPos(eng.model, eng.data)
            jid = int(mujoco.mj_name2id(eng.model, mujoco.mjtObj.mjOBJ_JOINT, "scene_object_01_screw_joint"))
            if jid >= 0:
                qadr = int(eng.model.jnt_qposadr[jid])
                screw_angle_deg = float(math.degrees(float(eng.data.qpos[qadr])))
                lo, hi = [float(v) for v in eng.model.jnt_range[jid]]
                screw_range_deg = [math.degrees(lo), math.degrees(hi)]
            for gid in range(int(eng.model.ngeom)):
                nm = mujoco.mj_id2name(eng.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
                pos = [float(v) for v in eng.data.geom_xpos[gid]]
                if nm.endswith("__screw_slot_col") or nm.endswith("__screw_slot_vis"):
                    slot_pos = pos
                elif nm.endswith("__screw_head_vis"):
                    head_pos = pos
                if nm.endswith("precision_screwdriver_tip_2"):
                    tip_pos = pos
                if nm.endswith("col_precision_screwdriver_tip"):
                    tip_col_pos = pos
            bid = int(mujoco.mj_name2id(eng.model, mujoco.mjtObj.mjOBJ_BODY, "scene_object_02"))
            if bid >= 0:
                w, x, y, z = [float(v) for v in eng.data.xquat[bid]]
                R = np.array(
                    [
                        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
                    ]
                )
                axis_down = float(-(R @ np.array([1.0, 0.0, 0.0]))[2])
    except Exception as exc:
        checks.append({"id": "sim_state_available", "passed": False, "evidence": {"error": str(exc)}})

    # 1. Real hinged screw joint rotation/tightening.
    tightened = bool(
        screw_angle_deg is not None
        and screw_angle_deg >= 25.0
        and (screw_range_deg is None or screw_angle_deg <= screw_range_deg[1] + 0.05)
    )
    checks.append(
        {
            "id": "terminal_screw_joint_rotated_tightened",
            "passed": tightened,
            "evidence": {
                "screw_joint": "scene_object_01_screw_joint",
                "screw_angle_deg": round(screw_angle_deg, 2) if screw_angle_deg is not None else None,
                "required_min_deg": 25.0,
                "joint_range_deg": [round(v, 2) for v in screw_range_deg] if screw_range_deg else None,
            },
        }
    )

    # 2. Real driver tip geometry engaged with real terminal screw geometry.
    tool_pos = tip_col_pos or tip_pos
    contacts = _contact_pairs(eng, "scene_object_02", "scene_object_01_screw")
    geom_ok = False
    horiz = vert = None
    if tool_pos is not None and (slot_pos is not None or head_pos is not None):
        ref = slot_pos or head_pos
        tool_a = np.asarray(tool_pos, dtype=float)
        ref_a = np.asarray(ref, dtype=float)
        horiz = float(np.linalg.norm((tool_a - ref_a)[:2]))
        vert = float(abs(tool_a[2] - ref_a[2]))
        geom_ok = bool(horiz <= 0.015 and vert <= 0.020 and axis_down is not None and axis_down >= 0.80)
    checks.append(
        {
            "id": "real_screwdriver_tip_engaged_with_real_screw",
            "passed": geom_ok,
            "evidence": {
                "tip_world_m": [round(v, 4) for v in tool_pos] if tool_pos else None,
                "screw_slot_world_m": [round(v, 4) for v in slot_pos] if slot_pos else None,
                "screw_head_world_m": [round(v, 4) for v in head_pos] if head_pos else None,
                "tip_horizontal_error_m": round(horiz, 4) if horiz is not None else None,
                "tip_vertical_offset_m": round(vert, 4) if vert is not None else None,
                "tip_horizontal_tolerance_m": 0.015,
                "tip_vertical_tolerance_m": 0.020,
                "driver_axis_down_dot": round(axis_down, 3) if axis_down is not None else None,
            },
        }
    )
    contact_ok = bool(len(contacts) > 0)
    checks.append(
        {
            "id": "real_driver_tip_contact_with_screw_body",
            "passed": contact_ok,
            "evidence": {
                "contact_count": len(contacts),
                "contacts": contacts[:5],
            },
        }
    )

    ok = bool(tightened and geom_ok and contact_ok)
    metrics.update(
        {
            "screw_angle_deg": round(screw_angle_deg, 2) if screw_angle_deg is not None else None,
            "tip_to_screw_horizontal_m": round(horiz, 4) if horiz is not None else None,
            "tip_to_screw_vertical_m": round(vert, 4) if vert is not None else None,
            "driver_axis_down_dot": round(axis_down, 3) if axis_down is not None else None,
            "driver_screw_contact_count": len(contacts),
        }
    )
    return {"ok": ok, "checks": checks, "metrics": metrics}
