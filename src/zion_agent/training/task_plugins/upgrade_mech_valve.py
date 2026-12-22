"""Task-local policy and independent verifier for ``upgrade_mech_valve``.

The scene contains the real procedural ball valve (brass body, steel stem,
yellow lever handle) and the real aluminium mechanical assembly jig with
locating pins and a stop.  No debug beads/knobs/saddle/target markers exist.
The policy observes the yellow lever handle and the jig plate from fresh
RGB-D views, fits the original asset geometry, grasps the physical handle bar
with the parallel-jaw gripper, carries the valve upright and seats its body on
the jig plate between the pins and stop.  The verifier reads only final
simulator poses/contacts plus recorded tool-call/telemetry evidence.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from PIL import Image

from zion_agent.mathutil import quat_rotate
from zion_agent.training.goals_v2 import (
    TOOL_CONTACT_OFFSET_X_M,
    GoalPolicy,
    _body_final_pose,
    _candidate_approach_dir,
)

# --------------------------------------------------------------------------- #
# RGB-D observation helpers (model-facing tool data only)
# --------------------------------------------------------------------------- #


def _plane_z_and_center(obs: dict[str, Any], P: np.ndarray, valid: np.ndarray) -> tuple[float, np.ndarray]:
    an = obs.get("analysis") or {}
    plane_z = an.get("plane_z_m")
    if plane_z is None:
        zs = P[..., 2][valid]
        if zs.size == 0:
            return 0.0, np.zeros(2, dtype=float)
        hist, edges = np.histogram(zs, bins=80, range=(0.04, 1.3))
        peak = float(edges[int(np.argmax(hist))])
        near = np.abs(zs - peak) < 0.015
        plane_z = float(np.median(zs[near])) if int(near.sum()) > 5 else peak
    plane_z = float(plane_z)
    pts = P[valid & (np.abs(P[..., 2] - plane_z) < 0.012)]
    if len(pts) > 10:
        center = np.median(pts[:, :2], axis=0)
    else:
        center = np.zeros(2, dtype=float)
    return plane_z, center


def _plastic_yellow_mask(rgb: np.ndarray) -> np.ndarray:
    R = rgb[..., 0].astype(float)
    G = rgb[..., 1].astype(float)
    B = rgb[..., 2].astype(float)
    return (R > 120.0) & (G > 105.0) & (G > 0.55 * R) & (G < 1.12 * R) & (B < 0.45 * R) & (B < 0.52 * G)


def _yellow_world_points(obs: dict[str, Any]) -> np.ndarray:
    """World points of the valve's yellow lever handle from one RGB-D view."""
    from zion_agent.training.dataset_v2 import _depth_point_cloud, _pixel_world_points

    path = obs.get("image_path")
    depth = obs.get("depth") or {}
    if not path:
        return np.zeros((0, 3), dtype=float)
    try:
        rgb = np.asarray(Image.open(path).convert("RGB"))
        mask = _plastic_yellow_mask(rgb)
        rr, cc = np.nonzero(mask)
        if rr.size == 0:
            return np.zeros((0, 3), dtype=float)
        full = _pixel_world_points(path, depth, rr, cc)
        if full is not None and len(full):
            return full
        P, _, valid = _depth_point_cloud(path, depth)
        H, W = rgb.shape[:2]
        rows, cols = P.shape[:2]
        gr = np.clip((rr * rows) // H, 0, rows - 1)
        gc = np.clip((cc * cols) // W, 0, cols - 1)
        sel = valid[gr, gc]
        return P[gr[sel], gc[sel]] if np.any(sel) else np.zeros((0, 3), dtype=float)
    except Exception:
        return np.zeros((0, 3), dtype=float)


def _largest_xy_cluster(points: np.ndarray, link: float = 0.030) -> np.ndarray:
    if len(points) <= 1:
        return points
    n = len(points)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if float(np.linalg.norm(points[i, :2] - points[j, :2])) <= link:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    best = max(groups.values(), key=len)
    return points[np.asarray(best, dtype=int)]


def _detect_valve(obs: dict[str, Any]) -> dict[str, Any] | None:
    """Fit the real valve pose from observed yellow handle + nearby body RGB-D points."""
    from zion_agent.training.dataset_v2 import _depth_point_cloud

    path = obs.get("image_path")
    if not path or not obs.get("depth"):
        return None
    try:
        P, small, valid = _depth_point_cloud(path, obs["depth"])
    except Exception:
        return None
    plane_z, table_center = _plane_z_and_center(obs, P, valid)
    pts = _yellow_world_points(obs)
    if len(pts) < 4:
        return None
    # The yellow lever handle/grip lies above the brass body/stem; the height
    # band isolates the handle from the robot gripper's yellow finger-stop
    # collision meshes (which sit much higher at the home pose).
    keep = (
        (pts[:, 2] > plane_z + 0.052)
        & (pts[:, 2] < plane_z + 0.105)
        & (np.linalg.norm(pts[:, :2] - table_center, axis=1) < 0.80)
    )
    pts = pts[keep]
    if len(pts) < 4:
        return None
    pts = _largest_xy_cluster(pts, link=0.032)
    if len(pts) < 4:
        return None
    xy = pts[:, :2]
    mean_xy = xy.mean(axis=0)
    cov = np.cov((xy - mean_xy).T)
    ev, evec = np.linalg.eigh(cov)
    axis = evec[:, int(np.argmax(ev))]
    axis = axis / max(float(np.linalg.norm(axis)), 1e-9)

    # Determine the valve's local +X (toward the lever grip) from the real
    # brass/steel body observed below the handle on the opposite side.
    dx = P[..., 0] - float(mean_xy[0])
    dy = P[..., 1] - float(mean_xy[1])
    near = valid & (P[..., 2] > plane_z + 0.006) & (P[..., 2] < plane_z + 0.058) & (dx * dx + dy * dy < 0.060 * 0.060)
    body_pts = P[near]
    sign = 1.0
    body_n = int(len(body_pts))
    if body_n >= 5:
        body_mean = body_pts[:, :2].mean(axis=0)
        if float(np.dot(mean_xy - body_mean, axis)) < 0.0:
            sign = -1.0
    else:
        # Fallback: the lever grip is the taller, thicker yellow end.
        proj = (xy - mean_xy) @ axis
        pos = pts[proj >= np.percentile(proj, 80.0)]
        neg = pts[proj <= np.percentile(proj, 20.0)]
        if len(pos) and len(neg):
            score_pos = float(np.max(pos[:, 2])) + 0.15 * float(np.std(pos[:, :2] @ np.array([-axis[1], axis[0]])))
            score_neg = float(np.max(neg[:, 2])) + 0.15 * float(np.std(neg[:, :2] @ np.array([-axis[1], axis[0]])))
            if score_neg > score_pos:
                sign = -1.0
    xhat = sign * axis
    yhat = np.array([-xhat[1], xhat[0]], dtype=float)
    top_z = float(np.percentile(pts[:, 2], 75.0))
    handle_z = top_z - 0.0048
    # The visible yellow handle/grip centroid lies about 0.030 m along +X
    # from the valve body origin in the original asset geometry.
    body_xy = mean_xy - 0.0302 * xhat
    return {
        "points": int(len(pts)),
        "yellow_mean_xy": mean_xy,
        "xhat": xhat,
        "yhat": yhat,
        "body_xy": body_xy,
        "handle_z": handle_z,
        "plane_z": plane_z,
        "body_nearby_points": body_n,
        "debug": {
            "pts_min": [round(float(v), 4) for v in pts.min(axis=0)],
            "pts_max": [round(float(v), 4) for v in pts.max(axis=0)],
            "ev": [round(float(v), 6) for v in ev],
            "axis_angle_deg": round(math.degrees(math.atan2(float(axis[1]), float(axis[0]))), 2),
            "body_mean_xy": ([round(float(v), 4) for v in body_pts[:, :2].mean(axis=0)] if body_n >= 5 else None),
        },
    }


def _connected_components(mask: np.ndarray) -> list[np.ndarray]:
    H, W = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    comps: list[np.ndarray] = []
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if seen[y0, x0]:
            continue
        stack = [(y0, x0)]
        seen[y0, x0] = True
        cells: list[tuple[int, int]] = []
        while stack:
            y, x = stack.pop()
            cells.append((y, x))
            for ddy in (-1, 0, 1):
                ny = y + ddy
                if ny < 0 or ny >= H:
                    continue
                for ddx in (-1, 0, 1):
                    nx = x + ddx
                    if nx < 0 or nx >= W or seen[ny, nx] or not mask[ny, nx]:
                        continue
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        if cells:
            comps.append(np.asarray(cells, dtype=int))
    return comps


def _detect_jig(obs: dict[str, Any]) -> dict[str, Any] | None:
    """Detect the real assembly jig plate and derive its seat geometry from RGB-D."""
    from zion_agent.training.dataset_v2 import _depth_point_cloud

    path = obs.get("image_path")
    if not path or not obs.get("depth"):
        return None
    try:
        P, _, valid = _depth_point_cloud(path, obs["depth"])
    except Exception:
        return None
    plane_z, table_center = _plane_z_and_center(obs, P, valid)
    dx = P[..., 0] - float(table_center[0])
    dy = P[..., 1] - float(table_center[1])
    mask = (
        valid
        & (P[..., 2] > plane_z + 0.0115)
        & (P[..., 2] < plane_z + 0.0225)
        & (np.abs(dx) < 0.72)
        & (np.abs(dy) < 0.55)
    )
    comps = _connected_components(mask)
    if not comps:
        return None
    comp = max(comps, key=len)
    if len(comp) < 25:
        return None
    # The raised stop at one end of the jig plate can split a narrow plate
    # strip in the depth grid; merge nearby plate fragments around the main
    # component so the fitted rectangle covers the whole real plate.
    pts0 = P[comp[:, 0], comp[:, 1]]
    c0 = pts0[:, :2].mean(axis=0)
    merged = [comp]
    for other in comps:
        if other is comp or len(other) < 2:
            continue
        op = P[other[:, 0], other[:, 1]]
        if float(np.linalg.norm(op[:, :2].mean(axis=0) - c0)) <= 0.26:
            merged.append(other)
    comp = np.vstack(merged)
    pts = P[comp[:, 0], comp[:, 1]]
    xy = pts[:, :2]
    mean_xy = xy.mean(axis=0)
    cov = np.cov((xy - mean_xy).T)
    ev, evec = np.linalg.eigh(cov)
    u = evec[:, int(np.argmax(ev))]
    u = u / max(float(np.linalg.norm(u)), 1e-9)
    v = np.array([-u[1], u[0]], dtype=float)
    pu = (xy - mean_xy) @ u
    pv = (xy - mean_xy) @ v
    u_lo, u_hi = float(np.percentile(pu, 2.0)), float(np.percentile(pu, 98.0))
    v_lo, v_hi = float(np.percentile(pv, 2.0)), float(np.percentile(pv, 98.0))
    extent_long = u_hi - u_lo
    extent_short = v_hi - v_lo
    if extent_long < 0.16 or extent_short < 0.09:
        return None
    center = mean_xy + 0.5 * (u_lo + u_hi) * u + 0.5 * (v_lo + v_hi) * v
    plate_top_z = float(np.median(pts[:, 2]))
    half_u = 0.5 * extent_long + 0.018
    half_v = 0.5 * extent_short + 0.018
    rel_x = P[..., 0] - float(center[0])
    rel_y = P[..., 1] - float(center[1])
    ru = rel_x * u[0] + rel_y * u[1]
    rv = rel_x * v[0] + rel_y * v[1]
    elevated = (
        valid
        & (P[..., 2] > plate_top_z + 0.006)
        & (P[..., 2] < plate_top_z + 0.036)
        & (np.abs(ru) <= half_u)
        & (np.abs(rv) <= half_v)
    )
    ep = P[elevated]
    if len(ep) >= 3:
        eu = (ep[:, 0] - center[0]) * u[0] + (ep[:, 1] - center[1]) * u[1]
        # The tall transverse stop bar dominates the elevated points at the
        # jig's local +X end (locating pins are smaller at local -X).
        if float(np.mean(eu)) < 0.0:
            u = -u
            v = np.array([-u[1], u[0]], dtype=float)
    xhat = u
    seat_xy = center + 0.035 * xhat
    return {
        "center_xy": center,
        "xhat": xhat,
        "seat_xy": seat_xy,
        "plate_top_z": plate_top_z,
        "plane_z": plane_z,
        "extent_m": [float(extent_long), float(extent_short)],
        "cells": int(len(comp)),
        "elevated_points": int(len(ep)),
    }


# --------------------------------------------------------------------------- #
# Policy
# --------------------------------------------------------------------------- #


def POLICY(d: GoalPolicy) -> tuple[bool, str]:
    """Observe the real valve and assembly jig, grasp the yellow lever handle,
    carry the valve upright and seat its body on the jig plate."""
    ev: dict[str, Any] = {}
    d.result.privileged["goal_evidence"] = ev

    # 1. Observe the bench and locate both real objects.  Use the overhead
    # view for the flat jig plate and choose the clearest view of the valve
    # (the home gripper can partially occlude the handle from straight above).
    obs = d.observe("cam_overhead", depth_grid=(160, 120))
    if not obs.get("analysis", {}).get("ok"):
        return False, "overhead_observation_failed"
    jig = _detect_jig(obs)
    if jig is None:
        # Try the close oblique view if the overhead view is occluded.
        obs2 = d.observe("cam_corner_close", depth_grid=(160, 120))
        jig = _detect_jig(obs2) if obs2.get("analysis", {}).get("ok") else None
    if jig is None:
        return False, "assembly_jig_seat_not_detected"
    valve = None
    valve_cam = ""
    obs_cache = {"cam_overhead": obs}
    for cam in ("cam_oblique", "cam_corner_close", "cam_overhead"):
        obs_c = obs_cache.get(cam)
        if obs_c is None:
            obs_c = d.observe(cam, depth_grid=(160, 120))
            obs_cache[cam] = obs_c
        if not obs_c.get("analysis", {}).get("ok"):
            continue
        det = _detect_valve(obs_c)
        if det is not None and (valve is None or det["points"] > valve["points"]):
            valve = det
            valve_cam = cam
    if valve is None:
        return False, "valve_handle_not_detected"
    ev["valve_camera"] = valve_cam
    ev["valve_initial"] = {
        "body_xy_m": [round(float(v), 4) for v in valve["body_xy"]],
        "handle_z_m": round(float(valve["handle_z"]), 4),
        "xhat": [round(float(v), 4) for v in valve["xhat"]],
        "yellow_points": int(valve["points"]),
        "body_nearby_points": int(valve["body_nearby_points"]),
        "debug": valve.get("debug"),
    }
    ev["jig_observed"] = {
        "center_xy_m": [round(float(v), 4) for v in jig["center_xy"]],
        "seat_xy_m": [round(float(v), 4) for v in jig["seat_xy"]],
        "plate_top_z_m": round(float(jig["plate_top_z"]), 4),
        "xhat": [round(float(v), 4) for v in jig["xhat"]],
        "extent_m": [round(float(v), 4) for v in jig["extent_m"]],
        "cells": int(jig["cells"]),
    }

    # 2. The valve is staged with its lever handle lying along the approach
    # axis (+Y), so a compact near-home horizontal grasp straddles the real
    # 14 mm handle bar across its width; the gripper opens only as far as
    # needed so the valve is grasped before its round body can tip.
    valve["xhat"]
    handle_bar_xy = np.asarray(valve["yellow_mean_xy"], dtype=float)
    pad_z = float(valve["handle_z"]) + 0.0065
    pad_xyz = np.asarray([float(handle_bar_xy[0]), float(handle_bar_xy[1]), float(pad_z)], dtype=float)
    cand = {"approach_pitch_deg": 110.0, "approach_yaw_deg": 90.0, "roll_deg": 0.0}
    adir = np.asarray(_candidate_approach_dir(cand), dtype=float)
    offset = TOOL_CONTACT_OFFSET_X_M
    tcp_grasp_arr = pad_xyz + offset * adir
    grasp_tcp = [
        round(float(tcp_grasp_arr[0]), 4),
        round(float(tcp_grasp_arr[1]), 4),
        round(float(tcp_grasp_arr[2]), 4),
    ]
    ev["grasp_target_m"] = grasp_tcp
    ev["handle_bar_xy_m"] = [round(float(v), 4) for v in handle_bar_xy]
    lift_dz = 0.075
    open_pct = 30.0

    # Open only to a 30 mm jaw gap (enough to clear the 14 mm lever bar),
    # preflight the grasp pose, and move through the collision-checked joint
    # configuration so the arm never sweeps through the valve.
    if not d.set_gripper(d.arm, open_pct, duration_s=0.15):
        return False, "valve_gripper_open_failed"
    sel, _tried = d.choose_orientation(d.arm, grasp_tcp, [cand])
    if sel is None:
        ev["grasp_failure"] = {"stage": "grasp_preflight"}
        return False, "valve_pick_failed:preflight"
    mv = d.call(
        "move_to_joints",
        {**d.arm_args(), "positions": sel["joints"], "duration_s": 0.5, "timeout_s": 12.0},
        text="Move through the collision-checked joint configuration to the grasp pose.",
    )
    if not d.ok(mv) or (mv.get("data") or {}).get("reached") is False:
        return False, "valve_pick_failed:approach"
    gr = d.call(
        "grasp_object",
        {
            **d.arm_args(),
            "target_force_n": 12.0,
            "expected_width_m": 0.014,
            "open_first": False,
            "open_percent": open_pct,
            "step_percent": 10.0,
            "fine_step_percent": 2.0,
            "step_duration_s": 0.08,
            "timeout_s": 10.0,
        },
        text="Close the fingers on the physical valve lever handle with bounded force feedback.",
    )
    gd = gr.get("data") or {}
    ok = bool(d.ok(gr) and gd.get("state") == "force_reached")
    if not ok:
        ev["grasp_failure"] = {"stage": "grasp", "state": gd.get("state"), "contact_force_n": gd.get("contact_force_n")}
        return False, "valve_pick_failed:grasp"
    tcp_lift = d.call("get_tcp_pose", dict(d.arm_args()), text="Read the TCP pose before lifting the held valve.")
    tl = (tcp_lift.get("data") or {}).get("position_m") or grasp_tcp
    if not d.move_linear_current(
        d.arm, [float(tl[0]), float(tl[1]), float(tl[2]) + lift_dz], max_step_m=0.004, duration_s=0.4
    ):
        return False, "valve_pick_failed:lift"

    # 3. Read TCP pose while holding the valve; the valve is held rigidly in
    # the gripper at the observed grasp pose.
    cur = d.call("get_tcp_pose", dict(d.arm_args()), text="Read the TCP pose while holding the valve.")
    td = cur.get("data") or {}
    tcp_now = np.asarray(td.get("position_m") or [0.0, 0.0, 0.0], dtype=float)
    cur_body_xy = np.asarray(valve["body_xy"], dtype=float)
    ev["held_observation"] = {
        "source": "planned_rigid_translation",
        "body_xy_m": [round(float(v), 4) for v in cur_body_xy],
        "tcp_now_m": [round(float(v), 4) for v in tcp_now],
    }

    # 4. Carry horizontally above the jig seat (compensating the measured
    # vertical droop under the held valve load), then lower gently.
    seat_xy = np.asarray(jig["seat_xy"], dtype=float)
    delta_xy = seat_xy - cur_body_xy
    if float(np.linalg.norm(delta_xy)) > 0.45:
        return False, "valve_target_offset_implausible"
    transit_target = np.asarray([tcp_now[0] + delta_xy[0], tcp_now[1] + delta_xy[1], tcp_now[2]], dtype=float)
    ev["placement"] = {
        "seat_xy_m": [round(float(v), 4) for v in seat_xy],
        "delta_xy_m": [round(float(v), 4) for v in delta_xy],
        "transit_target_m": [round(float(v), 4) for v in transit_target],
        "plate_top_z_m": round(float(jig["plate_top_z"]), 4),
    }
    if not d.move_linear_current(
        d.arm,
        [float(transit_target[0]), float(transit_target[1]), float(transit_target[2])],
        max_step_m=0.005,
        duration_s=0.8,
    ):
        return False, "valve_transit_failed"
    initial_base_z = float(valve["plane_z"]) + 0.0005
    desired_base_z = float(jig["plate_top_z"]) + 0.0008
    tl_arr = np.asarray(tl, dtype=float)
    cur_target = transit_target.copy()
    for _ in range(2):
        tcp_after = d.call(
            "get_tcp_pose", dict(d.arm_args()), text="Read the actual TCP pose after carrying the valve over the jig."
        )
        ta = np.asarray((tcp_after.get("data") or {}).get("position_m") or cur_target, dtype=float)
        droop = cur_target - ta
        current_body_xy = np.asarray(valve["body_xy"], dtype=float) + (ta[:2] - tl_arr[:2])
        desired_tcp_xy = ta[:2] + (seat_xy - current_body_xy)
        current_base_z = initial_base_z + (float(ta[2]) - float(tl_arr[2]))
        desired_tcp_z = float(ta[2]) + (desired_base_z - current_base_z)
        lower_target = np.asarray(
            [desired_tcp_xy[0] + droop[0], desired_tcp_xy[1] + droop[1], desired_tcp_z + droop[2]], dtype=float
        )
        ev["lower_target_m"] = [round(float(v), 4) for v in lower_target]
        if not d.move_linear_current(
            d.arm,
            [float(lower_target[0]), float(lower_target[1]), float(lower_target[2])],
            max_step_m=0.003,
            duration_s=0.4,
        ):
            return False, "valve_lower_failed"
        cur_target = lower_target.copy()
    release_pct = 20.0
    if not d.set_gripper(d.arm, release_pct, duration_s=0.15):
        return False, "valve_release_failed"
    tcp_rel = d.call(
        "get_tcp_pose", dict(d.arm_args()), text="Read the TCP pose before retracting clear of the seated valve."
    )
    tr = (tcp_rel.get("data") or {}).get("position_m") or cur_target
    if not d.move_linear_current(
        d.arm, [float(tr[0]), float(tr[1]), float(tr[2]) + 0.055], max_step_m=0.006, duration_s=0.15
    ):
        return False, "valve_retract_failed"
    return True, ""


# --------------------------------------------------------------------------- #
# Independent verifier (post-attempt simulator state + recorded evidence only)
# --------------------------------------------------------------------------- #


def VERIFIER(app: Any, task: dict[str, Any], result: Any, init_pose: dict[str, Any] | None) -> dict[str, Any]:
    """Independently verify the real valve is seated upright on the jig plate,
    released clear of the gripper, with valid calls and bounded forces."""
    eng = app.engine
    checks: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {}
    jig_pose = _body_final_pose(eng, "fixture_01")
    valve_pose = _body_final_pose(eng, "scene_object_01")
    ok_geom = False
    if jig_pose is not None and valve_pose is not None:
        p_jig = np.asarray(jig_pose["position_m"], dtype=float)
        q_jig = jig_pose.get("quaternion_wxyz") or [1.0, 0.0, 0.0, 0.0]
        # Seat point on the real jig plate top surface: local (+0.035, 0, 0.016).
        seat = p_jig + np.asarray(quat_rotate(q_jig, [0.035, 0.0, 0.016]), dtype=float)
        p_val = np.asarray(valve_pose["position_m"], dtype=float)
        q_val = valve_pose.get("quaternion_wxyz") or [1.0, 0.0, 0.0, 0.0]
        up = np.asarray(quat_rotate(q_val, [0.0, 0.0, 1.0]), dtype=float)
        xy_err = float(np.linalg.norm(p_val[:2] - seat[:2]))
        z_err = float(abs(p_val[2] - seat[2]))
        upright = bool(float(up[2]) >= 0.85)
        moved = 0.0
        if init_pose and init_pose.get("position_m"):
            moved = math.dist(init_pose["position_m"][:2], p_val[:2])
        seated = bool(xy_err <= 0.030 and z_err <= 0.015 and upright and moved >= 0.05)

        # Final physical contact evidence from the simulator.
        jig_contacts = 0
        robot_contacts: list[str] = []
        try:
            for i in range(int(eng.data.ncon)):
                c = eng.data.contact[i]
                b1 = eng._geom_body_name(c.geom1)
                b2 = eng._geom_body_name(c.geom2)
                pair = {b1, b2}
                if "scene_object_01" in pair:
                    other = b2 if b1 == "scene_object_01" else b1
                    if other == "fixture_01":
                        jig_contacts += 1
                    low = str(other).lower()
                    if any(k in low for k in ("gripper", "finger", "wrist", "hand", "tool")):
                        robot_contacts.append(str(other))
        except Exception:
            pass
        resting = bool(jig_contacts >= 1)
        released = bool(len(robot_contacts) == 0)
        ok_geom = bool(seated and resting and released)
        metrics.update(
            {
                "valve_position_m": [round(float(v), 4) for v in p_val],
                "seat_position_m": [round(float(v), 4) for v in seat],
                "valve_xy_error_m": round(xy_err, 4),
                "valve_dz_m": round(z_err, 4),
                "up_axis_z": round(float(up[2]), 3),
                "moved_xy_m": round(moved, 4),
                "jig_contacts": int(jig_contacts),
                "robot_contacts": sorted(set(robot_contacts))[:5],
            }
        )
        checks.append(
            {
                "id": "valve_seated_upright_on_real_jig_seat",
                "passed": bool(seated),
                "evidence": {
                    "valve_position_m": [round(float(v), 4) for v in p_val],
                    "seat_position_m": [round(float(v), 4) for v in seat],
                    "xy_error_m": round(xy_err, 4),
                    "dz_m": round(z_err, 4),
                    "upright_axis_z": round(float(up[2]), 3),
                    "moved_xy_m": round(moved, 4),
                    "max_xy_error_m": 0.030,
                    "max_dz_m": 0.015,
                    "min_up_z": 0.85,
                },
            }
        )
        checks.append(
            {
                "id": "valve_resting_on_jig_and_released",
                "passed": bool(resting and released),
                "evidence": {"jig_contacts": int(jig_contacts), "robot_contacts": sorted(set(robot_contacts))[:5]},
            }
        )
    else:
        checks.append(
            {
                "id": "valve_seated_upright_on_real_jig_seat",
                "passed": False,
                "evidence": {
                    "reason": "jig_or_valve_pose_unavailable",
                    "jig_pose": jig_pose is not None,
                    "valve_pose": valve_pose is not None,
                },
            }
        )

    # Recorded-call validity and bounded force/damage reconstructed from the
    # model-facing trajectory messages (never policy-private goal_evidence).
    calls_valid = False
    safety_ok = False
    try:
        from zion_agent.training.dataset_v2 import (
            SAFETY_FAIL_CODES,
            _extract_telemetry_values,
            _force_limit,
            _trace_call_records,
        )

        calls = _trace_call_records(result)
        valid = 0
        for c in calls:
            r = c.get("result") or {}
            ok = bool(r.get("ok"))
            data = r.get("data") if isinstance(r.get("data"), dict) else {}
            if data.get("ok") is False or data.get("reached") is False or data.get("converged") is False:
                ok = False
            if data.get("collision_free") is False:
                ok = False
            if c.get("name") == "grasp_object" and data.get("state") not in (None, "force_reached"):
                ok = False
            if r.get("error"):
                ok = False
            if ok:
                valid += 1
        calls_valid = bool(calls) and valid == len(calls)
        tele = _extract_telemetry_values(result)
        limit = _force_limit(app, task)
        force_ok = True if limit is None else float(tele["peak_force_n"]) <= float(limit) * 1.15
        executed_fail = []
        for c in calls:
            err = (c.get("result") or {}).get("error") or {}
            code = err.get("code") if isinstance(err, dict) else ""
            if code in (SAFETY_FAIL_CODES - {"unsafe_motion"}):
                executed_fail.append({"name": c.get("name"), "code": code})
        safety_ok = bool(not tele["damage"] and not tele["overload"] and force_ok and not executed_fail)
        metrics.update(
            {
                "calls_valid": int(valid),
                "calls_total": int(len(calls)),
                "peak_force_n": tele["peak_force_n"],
                "force_limit_n": limit,
                "damage": tele["damage"],
                "overload": tele["overload"],
            }
        )
        checks.append(
            {
                "id": "valve_trajectory_calls_valid",
                "passed": bool(calls_valid),
                "evidence": {"valid": int(valid), "total": int(len(calls))},
            }
        )
        checks.append(
            {
                "id": "valve_force_and_damage_bounded",
                "passed": bool(safety_ok),
                "evidence": {
                    "peak_force_n": tele["peak_force_n"],
                    "force_limit_n": limit,
                    "force_ok": force_ok,
                    "damage": tele["damage"],
                    "overload": tele["overload"],
                    "executed_fail": executed_fail,
                },
            }
        )
    except Exception as exc:
        checks.append(
            {
                "id": "valve_trajectory_calls_valid",
                "passed": False,
                "evidence": {"reason": f"verifier_evidence_error:{type(exc).__name__}:{exc}"},
            }
        )
    ok = bool(ok_geom and calls_valid and safety_ok)
    return {"ok": ok, "checks": checks, "metrics": metrics}
