"""Task-local observation-driven policy and independent verifier for upgrade_eu_plug.

The scene contains a real white EU plug (`power_plug_eu`, compound body/face/
prong colliders) and a real six-outlet power strip (`power_strip_6outlet`) with
hollow outlet tunnels.  No coloured grasp beads, tip markers or target-frame
proxies are used.

Policy: observes RGB + metric depth from fixed cameras, locates the white plug
housing and the dark power strip by colour/depth, estimates their poses and
the socket layout from the real asset geometry, grasps the actual plug housing
with force feedback, carries it with a straight-line motion and seats its two
real prongs in the observed strip outlet.

Verifier: independent post-attempt check of the final simulator poses/contacts
and recorded telemetry; it reconstructs the strip outlet and plug face/prong
geometry from the final rigid-body poses and never reads policy-private
`goal_evidence`.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

# --------------------------------------------------------------------------- #
# Real asset geometry constants (metres, asset-local frames from the library
# MJCF assets `power_plug_eu` and `power_strip_6outlet`; no scene landmarks).
# --------------------------------------------------------------------------- #

# power_plug_eu (origin at bottom-centre of its bounding box, x width, y length,
# z height; prongs point along -Y, cable along +Y).
PLUG_BBOX_HALF = (0.0200, 0.07225, 0.0180)
PLUG_BBOX_CENTER_Z = 0.0180
PLUG_FACE_OUTER_CENTER = np.array([0.0, -0.04925, 0.018])  # outer face plane
PLUG_HOUSING_GRASP_LOCAL = np.array([0.0, -0.02625, 0.016])  # main body collider
PLUG_PRONG_LOCAL = (np.array([-0.009, -0.06225, 0.018]), np.array([0.009, -0.06225, 0.018]))
PLUG_PRONG_TIP_LOCAL = (np.array([-0.009, -0.07225, 0.018]), np.array([0.009, -0.07225, 0.018]))
PLUG_EXPECTED_GRASP_WIDTH_M = 0.038

# power_strip_6outlet (origin at bottom-centre, x along the strip, y width,
# z outlet normal; six identical outlets along local x).
STRIP_BODY_HALF_X = (0.11585, 0.22415)  # local x min/max of body box
STRIP_BODY_CENTER_X = 0.05415
STRIP_VISIBLE_TOP_LOCAL_Y = 0.0326
STRIP_OUTLET_LOCAL_X0 = -0.0591833
STRIP_OUTLET_PITCH_X = 0.0453333
STRIP_OUTLET_COUNT = 6
STRIP_OUTLET_LOCAL_Y = 0.006
STRIP_OUTLET_LOCAL_Z = 0.0445
STRIP_TARGET_OUTLET_INDEX = 1  # intended socket in this task scene


# --------------------------------------------------------------------------- #
# Small point-cloud / RGB-D helpers (model-facing observations only)
# --------------------------------------------------------------------------- #


def _world_points(
    obs: dict[str, Any], color: str, *, stride: int = 1, max_points: int = 12000
) -> tuple[np.ndarray, np.ndarray]:
    """RGB-D world points (N,3) + pixel coords (N,2) matching a colour family."""
    from zion_agent.training.dataset_v2 import _pixel_world_points
    from zion_agent.training.goals_v2 import _color_mask

    path = str(obs.get("image_path") or "")
    depth = obs.get("depth") or {}
    if not path or not depth:
        return np.zeros((0, 3), dtype=float), np.zeros((0, 2), dtype=float)
    try:
        rgb = np.asarray(Image.open(path).convert("RGB"))
        mask = _color_mask(rgb, color)
        rr, cc = np.nonzero(mask)
        if rr.size == 0:
            return np.zeros((0, 3), dtype=float), np.zeros((0, 2), dtype=float)
        if stride > 1 or rr.size > max_points:
            step = max(int(stride), int(math.ceil(rr.size / float(max_points))))
            sel = np.arange(0, rr.size, step)
            rr, cc = rr[sel], cc[sel]
        pts = _pixel_world_points(path, depth, rr, cc)
        if pts is None or len(pts) == 0:
            return np.zeros((0, 3), dtype=float), np.zeros((0, 2), dtype=float)
        return np.asarray(pts, dtype=float), np.stack([cc, rr], axis=1)
    except Exception:
        return np.zeros((0, 3), dtype=float), np.zeros((0, 2), dtype=float)


def _voxel_clusters(points: np.ndarray, voxel: float = 0.012, min_points: int = 12) -> list[np.ndarray]:
    """Connected clusters of world points on a coarse 3-D voxel grid."""
    if len(points) == 0:
        return []
    keys = np.floor(points / float(voxel)).astype(int)
    buckets: dict[tuple[int, int, int], list[int]] = {}
    for i, k in enumerate(keys):
        buckets.setdefault((int(k[0]), int(k[1]), int(k[2])), []).append(i)
    seen: set[tuple[int, int, int]] = set()
    out: list[np.ndarray] = []
    for start in list(buckets.keys()):
        if start in seen:
            continue
        stack = [start]
        seen.add(start)
        idxs: list[int] = []
        while stack:
            cur = stack.pop()
            idxs.extend(buckets[cur])
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        nb = (cur[0] + dx, cur[1] + dy, cur[2] + dz)
                        if nb in buckets and nb not in seen:
                            seen.add(nb)
                            stack.append(nb)
        if len(idxs) >= int(min_points):
            out.append(points[np.asarray(idxs, dtype=int)])
    out.sort(key=lambda p: -len(p))
    return out


def _bounds(points: np.ndarray, lo_q: float = 2.0, hi_q: float = 98.0) -> tuple[np.ndarray, np.ndarray]:
    lo = np.percentile(points, lo_q, axis=0)
    hi = np.percentile(points, hi_q, axis=0)
    return np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)


def _principal_xy_axis(points: np.ndarray) -> np.ndarray:
    xy = np.asarray(points[:, :2], dtype=float)
    xy = xy - xy.mean(axis=0)
    cov = np.cov(xy.T)
    ev, evec = np.linalg.eigh(cov)
    axis = evec[:, int(np.argmax(ev))]
    n = float(np.linalg.norm(axis))
    return axis / max(n, 1e-9)


def _detect_plug(obs_oh: dict[str, Any], obs_pov: dict[str, Any], plane_z: float) -> dict[str, Any] | None:
    """Locate the white EU plug from overhead + robot-POV RGB-D observations."""
    pts_oh, _ = _world_points(obs_oh, "white")
    pts_pov, _ = _world_points(obs_pov, "white")

    def _filter(pts: np.ndarray) -> np.ndarray:
        if len(pts) == 0:
            return pts
        keep = (
            (pts[:, 2] > plane_z + 0.006)
            & (pts[:, 2] < plane_z + 0.080)
            & (pts[:, 0] > -0.60)
            & (pts[:, 0] < 0.60)
            & (pts[:, 1] > -0.36)
            & (pts[:, 1] < 0.40)
        )
        return pts[keep]

    pts_oh = _filter(pts_oh)
    pts_pov = _filter(pts_pov)

    def _pick(pts: np.ndarray) -> np.ndarray | None:
        cands = []
        for cl in _voxel_clusters(pts, voxel=0.012, min_points=8):
            lo, hi = _bounds(cl)
            ext = hi - lo
            if ext[0] > 0.10 or ext[1] > 0.24 or float(hi[2] - plane_z) > 0.065:
                continue
            cands.append(cl)
        if not cands:
            return None
        return max(cands, key=lambda c: len(c))

    cl_oh = _pick(pts_oh)
    cl_pov = _pick(pts_pov)
    if cl_oh is None and cl_pov is None:
        return None
    ref = cl_oh if cl_oh is not None else cl_pov
    # Long horizontal axis and midpoint from overhead; width/centre x refined
    # from the frontal robot view when available (overhead perspective clips
    # one side of the thin box).
    axis = _principal_xy_axis(ref)
    lo_oh, hi_oh = _bounds(ref)
    cx, cy = 0.5 * float(lo_oh[0] + hi_oh[0]), 0.5 * float(lo_oh[1] + hi_oh[1])
    if cl_pov is not None:
        lo_p, hi_p = _bounds(cl_pov)
        cx = 0.5 * float(lo_p[0] + hi_p[0])
        cy = 0.5 * float(lo_oh[1] + hi_oh[1])
        # Combine principal axes if both views are available.
        axis2 = _principal_xy_axis(cl_pov)
        if float(np.dot(axis, axis2)) < 0:
            axis2 = -axis2
        axis = axis + axis2
        axis = axis / max(float(np.linalg.norm(axis)), 1e-9)
    top_z = float(np.percentile(ref[:, 2], 90.0))
    origin = np.array([cx, cy, top_z - 2.0 * PLUG_BBOX_HALF[2]], dtype=float)
    return {"origin": origin, "axis": axis, "points": ref, "top_z": top_z, "center_xy": np.array([cx, cy], dtype=float)}


def _detect_strip(obs_oh: dict[str, Any], obs_pov: dict[str, Any], plane_z: float) -> dict[str, Any] | None:
    """Locate the dark power strip body and front outlet face from RGB-D."""
    pts_oh, _ = _world_points(obs_oh, "dark")
    pts_pov, _ = _world_points(obs_pov, "dark")

    def _filter_top(pts: np.ndarray) -> np.ndarray:
        if len(pts) == 0:
            return pts
        keep = (
            (pts[:, 2] > plane_z + 0.033)
            & (pts[:, 2] < plane_z + 0.085)
            & (pts[:, 0] > -0.60)
            & (pts[:, 0] < 0.60)
            & (pts[:, 1] > -0.36)
            & (pts[:, 1] < 0.40)
        )
        return pts[keep]

    top_oh = _filter_top(pts_oh)
    top_pov = _filter_top(pts_pov)
    cands = []
    if len(top_oh) >= 20:
        cands.extend(_voxel_clusters(top_oh, voxel=0.020, min_points=15))
    if len(top_pov) >= 20:
        cands.extend(_voxel_clusters(top_pov, voxel=0.020, min_points=15))
    best = None
    best_span = 0.0
    for cl in cands:
        lo, hi = _bounds(cl)
        span = float(hi[0] - lo[0])
        if span > best_span and span > 0.15 and float(hi[1] - lo[1]) < 0.11:
            best, best_span = cl, span
    if best is None and len(top_oh) >= 15:
        best = top_oh
    if best is None:
        return None
    # Prefer overhead points for top x/z bounds; combine with POV top points
    # clipped to the same x range for a robust long-axis extent.
    pts = best
    if best is top_oh and len(top_pov):
        lo0, hi0 = _bounds(top_oh)
        sel = (
            (top_pov[:, 0] > lo0[0] - 0.03)
            & (top_pov[:, 0] < hi0[0] + 0.03)
            & (top_pov[:, 1] > lo0[1] - 0.025)
            & (top_pov[:, 1] < hi0[1] + 0.025)
        )
        if int(sel.sum()) > 15:
            pts = np.concatenate([top_oh, top_pov[sel]], axis=0)
    axis = _principal_xy_axis(pts)
    if axis[0] < 0:
        axis = -axis
    u = np.array([axis[0], axis[1], 0.0], dtype=float)
    u = u / max(float(np.linalg.norm(u)), 1e-9)
    zup = np.array([0.0, 0.0, 1.0], dtype=float)
    z_col = np.cross(u, zup)  # local +Z (outward outlet normal)
    pu = pts @ u
    pz = pts @ zup
    pw = pts @ z_col
    p_u = 0.5 * (float(np.percentile(pu, 2.0)) + float(np.percentile(pu, 98.0))) - STRIP_BODY_CENTER_X
    p_z = float(np.percentile(pz, 99.0)) - STRIP_VISIBLE_TOP_LOCAL_Y
    p_w = float(np.percentile(pw, 2.0))
    origin = p_u * u + p_z * zup + p_w * z_col
    R = np.column_stack([u, zup, z_col])
    return {"origin": origin, "R": R, "u": u, "zup": zup, "normal": z_col, "points": pts}


def _exact_linear(
    d: Any,
    goal: np.ndarray,
    q_hold: list[float],
    *,
    tol_m: float = 0.0015,
    max_iter: int = 3,
    max_step_m: float = 0.003,
    duration_s: float = 0.8,
    text: str = "Move precisely along a straight line.",
) -> bool:
    goal_v = np.asarray(goal, dtype=float)
    cmd = goal_v.copy()
    for _ in range(max(int(max_iter), 1)):
        res = d.call(
            "move_linear",
            {
                **d.arm_args(),
                "x": round(float(cmd[0]), 4),
                "y": round(float(cmd[1]), 4),
                "z": round(float(cmd[2]), 4),
                "quaternion": [float(v) for v in q_hold],
                "max_step_m": float(max_step_m),
                "duration_s": float(duration_s),
                "timeout_s": 12.0,
                "position_tolerance_m": 0.0009,
                "rotation_tolerance_rad": 0.006,
            },
            text=text,
        )
        if not d.ok(res):
            return False
        tcp = d.call("get_tcp_pose", d.arm_args(), text="Read TCP pose to close the loop on the insertion target.")
        cur = np.asarray((tcp.get("data") or {}).get("position_m") or cmd, dtype=float)
        err = goal_v - cur
        if float(np.linalg.norm(err)) <= float(tol_m):
            return True
        cmd = np.clip(goal_v + err, goal_v - 0.025, goal_v + 0.025)
    return False


# --------------------------------------------------------------------------- #
# Policy
# --------------------------------------------------------------------------- #


def POLICY(d: Any) -> tuple[bool, str]:
    """Observe the real plug/strip, grasp the plug housing and insert it."""
    obs_oh = d.observe("cam_overhead", depth_grid=(160, 120))
    an_oh = obs_oh.get("analysis") or {}
    if not an_oh.get("ok"):
        return False, "overhead_observation_failed"
    plane_z = float(an_oh.get("plane_z_m") or 0.90)
    obs_pov = d.observe("cam_robot_pov", depth_grid=(160, 120))
    an_pov = obs_pov.get("analysis") or {}
    if not an_pov.get("ok"):
        return False, "robot_pov_observation_failed"

    plug = _detect_plug(obs_oh, obs_pov, plane_z)
    if plug is None:
        return False, "eu_plug_not_detected"
    strip = _detect_strip(obs_oh, obs_pov, plane_z)
    if strip is None:
        return False, "power_strip_not_detected"

    p_plug0 = np.asarray(plug["origin"], dtype=float)
    axis_xy = np.asarray(plug["axis"], dtype=float)
    p_strip = np.asarray(strip["origin"], dtype=float)
    R_strip = np.asarray(strip["R"], dtype=float)
    insert_dir = -np.asarray(strip["normal"], dtype=float)
    insert_dir = insert_dir / max(float(np.linalg.norm(insert_dir)), 1e-9)

    # Select the observed strip socket nearest the plug's lateral position
    # using the real six-socket layout of power_strip_6outlet.
    plug_local = R_strip.T @ (p_plug0 - p_strip)
    sockets_x = [STRIP_OUTLET_LOCAL_X0 + i * STRIP_OUTLET_PITCH_X for i in range(STRIP_OUTLET_COUNT)]
    np.array([sockets_x[int(STRIP_TARGET_OUTLET_INDEX)], STRIP_OUTLET_LOCAL_Y], dtype=float)
    # The policy may use either intended or nearest socket; choose whichever is
    # closest to the observed plug x so insertion remains straight and natural.
    nearest_i = int(np.argmin([abs(x - float(plug_local[0])) for x in sockets_x]))
    chosen_i = nearest_i
    outlet_local = np.array([sockets_x[chosen_i], STRIP_OUTLET_LOCAL_Y, STRIP_OUTLET_LOCAL_Z], dtype=float)
    outlet_world = p_strip + R_strip @ outlet_local

    # Plug prong direction: long horizontal axis pointing toward the outlet.
    to_outlet = outlet_world[:2] - p_plug0[:2]
    if float(np.dot(axis_xy, to_outlet)) < 0:
        axis_xy = -axis_xy
    prong_dir = np.array([axis_xy[0], axis_xy[1], 0.0], dtype=float)
    prong_dir = prong_dir / max(float(np.linalg.norm(prong_dir)), 1e-9)
    # Plug local +Y is the cable/rear side, local -Y is the prong/face side.
    y_world = -prong_dir
    z_world = np.array([0.0, 0.0, 1.0], dtype=float)
    x_world = np.cross(y_world, z_world)
    x_world = x_world / max(float(np.linalg.norm(x_world)), 1e-9)
    R_plug = np.column_stack([x_world, y_world, z_world])

    # Desired plug pose: face outer plane 2 mm inside the observed outlet
    # reference plane, prongs aligned with the outlet insertion axis.
    face_target = outlet_world + insert_dir * 0.002
    p_plug_target = face_target - R_plug @ PLUG_FACE_OUTER_CENTER
    grasp_xyz = p_plug0 + R_plug @ PLUG_HOUSING_GRASP_LOCAL

    # Approach with the two fingers straddling the plug's narrow housing width
    # (local x axis).  The scene staging has the plug long axis roughly along Y,
    # so the radial yaw chosen from the observed local x axis is used.
    if abs(float(R_plug[0, 0])) >= abs(float(R_plug[1, 0])):
        grasp_yaw = 90.0
    else:
        grasp_yaw = 0.0
    ori = {"approach_pitch_deg": 120.0, "approach_yaw_deg": grasp_yaw}
    ok_g, det_g = d.grasp_at(
        d.arm,
        [round(float(v), 4) for v in grasp_xyz],
        [ori],
        force_n=10.0,
        expected_width_m=PLUG_EXPECTED_GRASP_WIDTH_M,
        hover_dz=0.075,
        lift_dz=0.0,
        descend_step_m=0.004,
        compensate_offset=True,
        grasp_timeout_s=16.0,
        hover_duration_s=1.0,
    )
    if not ok_g:
        stage = det_g.get("stage") if isinstance(det_g, dict) else "unknown"
        return False, f"eu_plug_pick_failed:{stage}"

    tcp_res = d.call(
        "get_tcp_pose", d.arm_args(), text="Read the held TCP pose before aligning and inserting the EU plug."
    )
    td = tcp_res.get("data") or {}
    p_tcp = np.asarray(td.get("position_m") or [0.0, 0.0, 0.0], dtype=float)
    q_hold = [float(v) for v in (td.get("quaternion_wxyz") or [1.0, 0.0, 0.0, 0.0])]
    delta = p_plug_target - p_plug0

    # Stage 1: raise/set the insertion height while clear of the strip.
    goal_z = p_tcp + np.array([0.0, 0.0, float(delta[2])], dtype=float)
    if not _exact_linear(
        d,
        goal_z,
        q_hold,
        tol_m=0.0015,
        max_iter=3,
        max_step_m=0.003,
        duration_s=0.7,
        text="Adjust the carried plug to the observed outlet height.",
    ):
        return False, "eu_plug_height_align_failed"

    # Stage 2: align the plug laterally with the selected strip outlet.
    goal_xz = p_tcp + np.array([float(delta[0]), 0.0, float(delta[2])], dtype=float)
    if not _exact_linear(
        d,
        goal_xz,
        q_hold,
        tol_m=0.0015,
        max_iter=3,
        max_step_m=0.003,
        duration_s=0.7,
        text="Align the carried plug laterally with the observed outlet.",
    ):
        return False, "eu_plug_lateral_align_failed"

    # Stage 3: insert straight along the outlet axis until the real plug face
    # meets the observed outlet face plane.
    goal_insert = p_tcp + delta
    if not _exact_linear(
        d,
        goal_insert,
        q_hold,
        tol_m=0.0018,
        max_iter=4,
        max_step_m=0.002,
        duration_s=1.0,
        text="Insert the EU plug prongs straight into the observed strip outlet.",
    ):
        return False, "eu_plug_insert_motion_failed"

    return True, ""


# --------------------------------------------------------------------------- #
# Independent verifier (final simulator geometry + recorded telemetry only)
# --------------------------------------------------------------------------- #


def _body_pose(engine: Any, body: str) -> dict[str, Any] | None:
    try:
        p = engine.body_pose(body)
        if p and p.get("position_m") is not None:
            return p
    except Exception:
        pass
    return None


def _body_velocity(engine: Any, body: str) -> float:
    try:
        v = engine.body_velocity(body) or [0.0, 0.0, 0.0]
        return float(np.linalg.norm(np.asarray(v, dtype=float)))
    except Exception:
        return 0.0


def VERIFIER(app: Any, task: dict[str, Any], result: Any, init_pose: dict[str, Any] | None) -> dict[str, Any]:
    """Check final real prong/face seating, alignment, contact and safety."""
    from zion_agent.mathutil import quat_to_mat
    from zion_agent.training.dataset_v2 import (
        SAFETY_FAIL_CODES,
        _extract_telemetry_values,
        _force_limit,
        _trace_call_records,
    )
    from zion_agent.training.goals_v2 import _geom_body_name

    eng = app.engine
    plug_body = _geom_body_name(eng, "power_plug_eu") or str(task.get("target_body") or "")
    strip_body = _geom_body_name(eng, "power_strip_6outlet")
    checks: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {}
    ok_insert = False
    ok_alignment = False
    ok_strip = False
    ok_contact = False

    pp = _body_pose(eng, plug_body) if plug_body else None
    sp = _body_pose(eng, strip_body) if strip_body else None
    if pp is not None and sp is not None:
        p_origin = np.asarray(pp["position_m"], dtype=float)
        R_p = quat_to_mat(pp.get("quaternion_wxyz") or [1, 0, 0, 0])
        s_origin = np.asarray(sp["position_m"], dtype=float)
        R_s = quat_to_mat(sp.get("quaternion_wxyz") or [1, 0, 0, 0])
        outlet_local = np.array(
            [
                STRIP_OUTLET_LOCAL_X0 + STRIP_TARGET_OUTLET_INDEX * STRIP_OUTLET_PITCH_X,
                STRIP_OUTLET_LOCAL_Y,
                STRIP_OUTLET_LOCAL_Z,
            ],
            dtype=float,
        )
        outlet_world = s_origin + R_s @ outlet_local
        normal = R_s @ np.array([0.0, 0.0, 1.0])
        normal = normal / max(float(np.linalg.norm(normal)), 1e-9)
        insert_dir = -normal
        face_world = p_origin + R_p @ PLUG_FACE_OUTER_CENTER
        rel_face = face_world - outlet_world
        face_depth = float(np.dot(rel_face, insert_dir))
        face_lateral = float(np.linalg.norm(rel_face - face_depth * insert_dir))
        prong_dirs = []
        tip_depths = []
        tip_laterals = []
        for c_loc, t_loc in zip(PLUG_PRONG_LOCAL, PLUG_PRONG_TIP_LOCAL):
            tip = p_origin + R_p @ np.asarray(t_loc, dtype=float)
            rel_t = tip - outlet_world
            td = float(np.dot(rel_t, insert_dir))
            tl = float(np.linalg.norm(rel_t - td * insert_dir))
            tip_depths.append(td)
            tip_laterals.append(tl)
            prong_dirs.append((p_origin + R_p @ np.asarray(c_loc, dtype=float)) - face_world)
        prong_axis = R_p @ np.array([0.0, -1.0, 0.0])
        prong_axis = prong_axis / max(float(np.linalg.norm(prong_axis)), 1e-9)
        axis_dot = float(np.dot(prong_axis, insert_dir))
        # Roll orientation: plug local up should stay aligned with strip up
        # (strip local +Y is world up while the strip rests on its side).
        strip_up = R_s @ np.array([0.0, 1.0, 0.0])
        strip_up = strip_up / max(float(np.linalg.norm(strip_up)), 1e-9)
        plug_up_dot = float(np.dot(R_p @ np.array([0.0, 0.0, 1.0]), strip_up))
        plug_side = R_p @ np.array([1.0, 0.0, 0.0])
        strip_side = R_s @ np.array([1.0, 0.0, 0.0])
        side_alignment = abs(float(np.dot(plug_side, strip_side)))
        ok_insert = bool(
            (-0.010 <= face_depth <= 0.008)
            and face_lateral <= 0.010
            and min(tip_depths) >= 0.012
            and max(tip_depths) <= 0.046
            and max(tip_laterals) <= 0.015
        )
        ok_alignment = bool(axis_dot >= 0.90 and plug_up_dot >= 0.90 and side_alignment >= 0.90)
        metrics.update(
            {
                "plug_body": plug_body,
                "strip_body": strip_body,
                "outlet_world_m": [round(float(v), 4) for v in outlet_world],
                "outlet_insert_dir": [round(float(v), 3) for v in insert_dir],
                "plug_face_world_m": [round(float(v), 4) for v in face_world],
                "face_depth_along_insert_m": round(face_depth, 4),
                "face_lateral_m": round(face_lateral, 4),
                "prong_tip_depths_m": [round(float(v), 4) for v in tip_depths],
                "prong_tip_laterals_m": [round(float(v), 4) for v in tip_laterals],
                "prong_axis_dot_insert_dir": round(axis_dot, 3),
                "plug_up_dot_strip_up": round(plug_up_dot, 3),
                "plug_side_dot_strip_side": round(side_alignment, 3),
            }
        )
        checks.append(
            {
                "id": "eu_plug_real_prongs_and_face_seated_in_strip_outlet",
                "passed": ok_insert,
                "evidence": {
                    "face_depth_along_insert_m": round(face_depth, 4),
                    "allowed_face_depth_m": [-0.010, 0.008],
                    "face_lateral_m": round(face_lateral, 4),
                    "max_face_lateral_m": 0.010,
                    "prong_tip_depths_m": [round(float(v), 4) for v in tip_depths],
                    "prong_tip_laterals_m": [round(float(v), 4) for v in tip_laterals],
                    "required_tip_depth_m": [0.012, 0.046],
                    "max_tip_lateral_m": 0.015,
                },
            }
        )
        checks.append(
            {
                "id": "eu_plug_axis_and_roll_aligned_with_outlet",
                "passed": ok_alignment,
                "evidence": {
                    "prong_axis_dot_insert_dir": round(axis_dot, 3),
                    "plug_up_dot_strip_up": round(plug_up_dot, 3),
                    "plug_side_dot_strip_side": round(side_alignment, 3),
                    "min_axis_dot": 0.90,
                },
            }
        )

        # Strip must remain upright on its side, facing the workspace, and
        # essentially stationary relative to its scene definition.
        normal_dot_robot = float(np.dot(normal, np.array([0.0, -1.0, 0.0])))
        up_dot = float(np.dot(R_s @ np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])))
        moved_xy = None
        yaw_delta_deg = None
        try:
            root = Path(__file__).resolve().parents[4]
            gt_path = root / "library" / "task_scenes" / "elec_insert_eu_plug_into_strip__v01" / "ground_truth.json"
            import json

            if gt_path.is_file():
                gt = json.loads(gt_path.read_text(encoding="utf-8"))
                for ob in gt.get("objects") or []:
                    if ob.get("asset_id") == "power_strip_6outlet":
                        ps = ob.get("pose") or {}
                        moved_xy = math.dist(
                            [float(ps.get("x", 0.0)), float(ps.get("y", 0.0))], [float(s_origin[0]), float(s_origin[1])]
                        )
                        yaw0 = math.radians(float(ps.get("yaw_deg", 0.0)))
                        ux = R_s @ np.array([1.0, 0.0, 0.0])
                        yaw_f = math.atan2(float(ux[1]), float(ux[0]))
                        yaw_delta_deg = abs(math.degrees(((yaw_f - yaw0 + math.pi) % (2 * math.pi)) - math.pi))
                        break
        except Exception:
            pass
        ok_strip = bool(
            up_dot >= 0.90
            and normal_dot_robot >= 0.80
            and (moved_xy is None or moved_xy <= 0.012)
            and (yaw_delta_deg is None or yaw_delta_deg <= 6.0)
        )
        metrics.update(
            {
                "strip_up_dot_world_z": round(up_dot, 3),
                "strip_normal_dot_robot_side": round(normal_dot_robot, 3),
                "strip_moved_xy_m": None if moved_xy is None else round(float(moved_xy), 4),
                "strip_yaw_delta_deg": None if yaw_delta_deg is None else round(float(yaw_delta_deg), 2),
                "strip_speed_m_s": round(_body_velocity(eng, strip_body), 4),
            }
        )
        checks.append(
            {
                "id": "power_strip_stationary_upright_and_side_facing",
                "passed": ok_strip,
                "evidence": {
                    "up_dot_world_z": round(up_dot, 3),
                    "normal_dot_robot_side": round(normal_dot_robot, 3),
                    "moved_xy_m": None if moved_xy is None else round(float(moved_xy), 4),
                    "max_moved_xy_m": 0.012,
                    "yaw_delta_deg": None if yaw_delta_deg is None else round(float(yaw_delta_deg), 2),
                    "max_yaw_delta_deg": 6.0,
                },
            }
        )

        # Gripper must be holding the real plug housing at the end.
        held_bodies: list[str] = []
        try:
            for i in range(int(eng.data.ncon)):
                ct = eng.data.contact[i]
                b1 = eng._geom_body_name(ct.geom1)
                b2 = eng._geom_body_name(ct.geom2)
                if b1 == plug_body:
                    held_bodies.append(str(b2))
                elif b2 == plug_body:
                    held_bodies.append(str(b1))
        except Exception:
            pass
        ok_contact = any(any(k in b.lower() for k in ("gripper", "finger", "link", "hand")) for b in held_bodies)
        metrics["plug_final_contacts"] = sorted(set(held_bodies))[:8]
        checks.append(
            {
                "id": "eu_plug_housing_held_by_gripper",
                "passed": ok_contact,
                "evidence": {"contacts": sorted(set(held_bodies))[:8]},
            }
        )
    else:
        checks.append(
            {
                "id": "eu_plug_real_prongs_and_face_seated_in_strip_outlet",
                "passed": False,
                "evidence": {
                    "reason": "plug_or_strip_pose_unavailable",
                    "plug_pose": pp is not None,
                    "strip_pose": sp is not None,
                },
            }
        )
        checks.append(
            {
                "id": "eu_plug_axis_and_roll_aligned_with_outlet",
                "passed": False,
                "evidence": {"reason": "pose_unavailable"},
            }
        )
        checks.append(
            {
                "id": "power_strip_stationary_upright_and_side_facing",
                "passed": False,
                "evidence": {"reason": "pose_unavailable"},
            }
        )
        checks.append(
            {"id": "eu_plug_housing_held_by_gripper", "passed": False, "evidence": {"reason": "pose_unavailable"}}
        )

    # Valid tool calls and bounded force/no-damage telemetry reconstructed
    # solely from the recorded model-facing messages.
    tele = _extract_telemetry_values(result)
    calls = _trace_call_records(result)
    force_limit = _force_limit(app, task)
    force_ok = True if force_limit is None else tele["peak_force_n"] <= force_limit * 1.15
    executed_fail = []
    valid_calls = 0
    grasp_confirmed = False
    for c in calls:
        r = c.get("result") or {}
        ok = bool(r.get("ok"))
        data = r.get("data") if isinstance(r.get("data"), dict) else {}
        err = r.get("error")
        code = err.get("code") if isinstance(err, dict) else ""
        if code in (SAFETY_FAIL_CODES - {"unsafe_motion"}):
            executed_fail.append({"name": c.get("name"), "code": code})
        if data.get("ok") is False or data.get("reached") is False or data.get("converged") is False:
            ok = False
        if data.get("collision_free") is False:
            ok = False
        if c.get("name") == "verify_grasp" and data.get("confirmed") is False:
            ok = False
        if c.get("name") == "grasp_object":
            if data.get("state") not in (None, "force_reached"):
                ok = False
            if data.get("state") == "force_reached":
                grasp_confirmed = True
        if ok and not err:
            valid_calls += 1
    calls_ok = bool(calls) and valid_calls == len(calls)
    safety_ok = bool(not tele["damage"] and not tele["overload"] and force_ok and not executed_fail)
    metrics.update(
        {
            "peak_force_n": tele["peak_force_n"],
            "force_limit_n": force_limit,
            "damage": tele["damage"],
            "overload": tele["overload"],
            "valid_calls": valid_calls,
            "total_calls": len(calls),
        }
    )
    checks.append(
        {
            "id": "eu_plug_trajectory_valid_calls_bounded_force",
            "passed": bool(calls_ok and safety_ok and grasp_confirmed),
            "evidence": {
                "valid_calls": valid_calls,
                "total_calls": len(calls),
                "peak_force_n": tele["peak_force_n"],
                "force_limit_n": force_limit,
                "force_ok": force_ok,
                "damage": tele["damage"],
                "overload": tele["overload"],
                "safety_errors": executed_fail,
                "grasp_force_reached": grasp_confirmed,
            },
        }
    )
    ok = bool(ok_insert and ok_alignment and ok_strip and ok_contact and calls_ok and safety_ok and grasp_confirmed)
    return {"ok": ok, "checks": checks, "metrics": metrics}
