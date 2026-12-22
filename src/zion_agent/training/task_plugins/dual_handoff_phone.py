"""Task-local policy/verifier for ``dual_handoff_phone`` using real geometry.

The scene contains a real flat smartphone and a real ESD bench mat.  This
plugin deliberately ignores the removed coloured fiducials / target-frame
marker geoms: the policy measures the phone and mat from model-facing RGB-D
observations and places the phone using the numeric mat-local target pose from
``TARGET_FRAMES`` metadata.  The verifier uses only simulator body/geometry
poses and contacts, the recorded handoff call sequence, telemetry and safety
evidence (never policy-private goal_evidence).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from zion_agent.assetlib.task_affordances import TARGET_FRAMES
from zion_agent.mathutil import approach_quat, mat_to_quat, quat_normalize, quat_rotate, quat_to_mat

# Library task id used by TARGET_FRAMES metadata (the registered harness task id
# is the shorter ``dual_handoff_phone``).
_LIBRARY_TASK_ID = "dual_bimanual_handoff_phone_reorient"
_MAT_ASSET = "electronics_bench_mat"
# Mat collider top local z (from the real electronics_bench_mat asset geometry).
_MAT_TOP_LOCAL_Z = 0.00525

PLUGIN_META = {
    "task_id": "dual_handoff_phone",
    "library_task_id": _LIBRARY_TASK_ID,
    "uses_removed_fiducials": False,
    "target_metadata": "TARGET_FRAMES numeric mat-local pose",
}


# --------------------------------------------------------------------------- #
# Model-facing surface observation helpers (depth grid + RGB only)
# --------------------------------------------------------------------------- #


def _surface_components(obs: dict[str, Any]) -> tuple[list[dict[str, Any]], float] | None:
    """Extract shallow horizontal surface components from a model-facing observation.

    Returns ``(components, plane_z)`` where each component contains its grid
    cell count, world centroid, oriented footprint center/extents, surface
    height above the support plane, principal horizontal axis and mean RGB.
    Returns ``None`` if the observation lacks usable depth/image data.
    """
    an = obs.get("analysis") or {}
    depth = obs.get("depth") or {}
    image_path = str(obs.get("image_path") or "")
    if not an.get("ok") or not depth or not image_path:
        return None
    try:
        from zion_agent.training.dataset_v2 import _connected_components, _depth_point_cloud

        P, small_rgb, valid = _depth_point_cloud(image_path, depth)
    except Exception:
        return None
    plane_z = float(an.get("plane_z_m") or 0.0)
    z = P[..., 2]
    # Only shallow surfaces (mat top, flat phone top) are kept; this excludes
    # raised robot links while preserving the real object/mat surfaces.
    fg = valid & (z > plane_z + 0.003) & (z < plane_z + 0.016)
    comps: list[dict[str, Any]] = []
    for comp in _connected_components(fg):
        cells = int(comp.sum())
        if cells < 8:
            continue
        rr, cc = np.nonzero(comp)
        wp = P[rr, cc]
        if wp.shape[0] < 8:
            continue
        col = small_rgb[rr, cc].mean(axis=0)
        lo = np.percentile(wp, 1.0, axis=0)
        hi = np.percentile(wp, 99.0, axis=0)
        med = np.median(wp, axis=0)
        ext_aa = hi - lo
        xy = wp[:, :2] - np.mean(wp[:, :2], axis=0)
        yaw_axis = np.array([1.0, 0.0])
        if len(xy) >= 4:
            try:
                ev, evec = np.linalg.eigh(np.cov(xy.T))
                v = evec[:, int(np.argmax(ev))]
                n = float(np.linalg.norm(v))
                if n > 1e-9:
                    yaw_axis = v / n
            except Exception:
                pass
        perp = np.array([-yaw_axis[1], yaw_axis[0]])
        pu = wp[:, :2] @ yaw_axis
        pw = wp[:, :2] @ perp
        ulo, uhi = np.percentile(pu, [1.0, 99.0])
        wlo, whi = np.percentile(pw, [1.0, 99.0])
        center_xy = 0.5 * (ulo + uhi) * yaw_axis + 0.5 * (wlo + whi) * perp
        # Fit a small surface normal from the component points.
        normal = np.array([0.0, 0.0, 1.0])
        if len(wp) >= 6:
            try:
                centered = wp - wp.mean(axis=0)
                _, _, vh = np.linalg.svd(centered, full_matrices=False)
                nrm = vh[-1]
                nrm = nrm / max(float(np.linalg.norm(nrm)), 1e-9)
                if nrm[2] < 0:
                    nrm = -nrm
                if nrm[2] > 0.5:
                    normal = nrm
            except Exception:
                pass
        comps.append(
            {
                "cells": cells,
                "centroid_world_m": [float(v) for v in med],
                "bbox_center_m": [float(center_xy[0]), float(center_xy[1]), float(med[2])],
                "lo_world_m": [float(v) for v in lo],
                "hi_world_m": [float(v) for v in hi],
                "extent_m": [float(v) for v in ext_aa],
                "extent_oriented_m": [float(uhi - ulo), float(whi - wlo)],
                "height_above_plane_m": float(hi[2] - plane_z),
                "long_axis_xy": [float(yaw_axis[0]), float(yaw_axis[1])],
                "surface_normal": [float(v) for v in normal],
                "rgb_mean": [float(v) for v in col],
            }
        )
    return comps, plane_z


def _select_phone_component(comps: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Pick the real flat phone: shallow, elongated, compact dark body."""
    cands: list[dict[str, Any]] = []
    for c in comps:
        e = sorted(c["extent_oriented_m"], reverse=True)
        long_e, short_e = float(e[0]), float(e[1])
        rgb = c["rgb_mean"]
        bright = sum(rgb) / 3.0
        if c["cells"] < 20:
            continue
        if not (0.085 <= long_e <= 0.22 and 0.030 <= short_e <= 0.115):
            continue
        if long_e / max(short_e, 1e-4) < 1.30:
            continue
        if not (0.004 <= c["height_above_plane_m"] <= 0.030):
            continue
        if bright > 135.0:
            continue
        score = c["cells"] - 4.0 * abs(long_e - 0.15) / 0.01
        cands.append({**c, "_score": score})
    if not cands:
        return None
    cands.sort(key=lambda c: -c["_score"])
    return cands[0]


def _select_mat_component(comps: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Pick the real ESD bench mat: large shallow blue-dominant rectangle."""
    cands: list[dict[str, Any]] = []
    for c in comps:
        e = sorted(c["extent_oriented_m"], reverse=True)
        long_e, short_e = float(e[0]), float(e[1])
        rgb = c["rgb_mean"]
        if c["cells"] < 250:
            continue
        if not (0.35 <= long_e <= 0.68 and 0.25 <= short_e <= 0.48):
            continue
        if c["height_above_plane_m"] > 0.016:
            continue
        if rgb[2] < rgb[0] + 8.0:
            continue
        score = c["cells"] - 50.0 * abs(long_e - 0.55) - 30.0 * abs(short_e - 0.38)
        cands.append({**c, "_score": score})
    if not cands:
        return None
    cands.sort(key=lambda c: -c["_score"])
    return cands[0]


def _observe_phone(d: Any) -> dict[str, Any] | None:
    """Measure the phone body/edges from fresh model-facing RGB-D views."""
    for cam in ("cam_overhead", "cam_robot_pov_left", "cam_robot_pov_right", "cam_corner_close"):
        try:
            obs = d.observe(cam, depth_grid=(160, 120))
        except Exception:
            continue
        res = _surface_components(obs)
        if res is None:
            continue
        comps, plane = res
        sel = _select_phone_component(comps)
        if sel is None:
            continue
        # Combine the oriented footprint centre with the observed median
        # centroid to reduce edge-clipping bias on the real body outline.
        bc = np.asarray(sel["bbox_center_m"], dtype=float)
        cc = np.asarray(sel["centroid_world_m"], dtype=float)
        center = 0.5 * (bc + cc)
        return {
            "camera": cam,
            "center_xy": [float(center[0]), float(center[1])],
            "top_z": float(sel["hi_world_m"][2]),
            "plane_z": float(plane),
            "height": float(sel["height_above_plane_m"]),
            "long_axis_xy": [float(v) for v in sel["long_axis_xy"]],
            "extent_oriented_m": [float(v) for v in sel["extent_oriented_m"]],
            "rgb_mean": [float(v) for v in sel["rgb_mean"]],
        }
    return None


def _observe_mat_target(d: Any) -> dict[str, Any] | None:
    """Measure the real mat rectangle and resolve the TARGET_FRAMES local pose."""
    for cam in ("cam_overhead", "cam_robot_pov_left", "cam_robot_pov_right"):
        try:
            obs = d.observe(cam, depth_grid=(160, 120))
        except Exception:
            continue
        res = _surface_components(obs)
        if res is None:
            continue
        comps, plane = res
        sel = _select_mat_component(comps)
        if sel is None:
            continue
        frame = TARGET_FRAMES.get((_LIBRARY_TASK_ID, _MAT_ASSET))
        if not frame:
            continue
        local_pos = np.asarray(frame.get("pos") or [0.0, 0.0, 0.0], dtype=float)
        np.asarray(frame.get("normal") or [0.0, 0.0, 1.0], dtype=float)
        local_roll = np.asarray(frame.get("roll") or [1.0, 0.0, 0.0], dtype=float)
        normal = np.asarray(sel["surface_normal"], dtype=float)
        normal = normal / max(float(np.linalg.norm(normal)), 1e-9)
        # Observed mat long axis; choose the sign that points toward the robot
        # mounts so the known mat-local +X offset resolves consistently.
        axis = np.asarray(sel["long_axis_xy"], dtype=float)
        axis = axis / max(float(np.linalg.norm(axis)), 1e-9)
        try:
            lb, _ = d._robot_reference("left")
            rb, _ = d._robot_reference("right")
            base_mid = 0.5 * (np.asarray(lb, dtype=float) + np.asarray(rb, dtype=float))
        except Exception:
            base_mid = np.array([float(sel["bbox_center_m"][0]), float(sel["bbox_center_m"][1]) - 0.30])
        mat_xy = np.asarray(sel["bbox_center_m"][:2], dtype=float)
        if float(np.dot(axis, base_mid[:2] - mat_xy)) < 0.0:
            axis = -axis
        # Build the observed mat frame (x along mat-local +X, z = observed normal).
        zax = normal
        xax = np.array([axis[0], axis[1], 0.0], dtype=float)
        xax = xax - float(np.dot(xax, zax)) * zax
        xax = xax / max(float(np.linalg.norm(xax)), 1e-9)
        yax = np.cross(zax, xax)
        yax = yax / max(float(np.linalg.norm(yax)), 1e-9)
        xax = np.cross(yax, zax)
        R_mat_obs = np.column_stack([xax, yax, zax])
        # TARGET_FRAMES pos is in mat body-local coordinates.  Reconstruct the
        # mat body origin z from the observed mat top surface and real mat
        # collider top local z, keeping x/y at the observed rectangle centre.
        mat_top_z = float(sel["centroid_world_m"][2])
        mat_body_origin = np.array([float(mat_xy[0]), float(mat_xy[1]), mat_top_z - _MAT_TOP_LOCAL_Z], dtype=float)
        origin = mat_body_origin + R_mat_obs @ local_pos
        roll = R_mat_obs @ local_roll
        roll = roll - float(np.dot(roll, zax)) * zax
        roll = roll / max(float(np.linalg.norm(roll)), 1e-9)
        return {
            "camera": cam,
            "mat_center_xy": [float(v) for v in mat_xy],
            "mat_top_z": mat_top_z,
            "origin": [float(v) for v in origin],
            "normal": [float(v) for v in zax],
            "roll": [float(v) for v in roll],
            "mat_center_m": [float(mat_body_origin[0]), float(mat_body_origin[1]), float(mat_body_origin[2])],
            "mat_extent_m": [float(v) for v in sel["extent_oriented_m"]],
        }
    return None


# --------------------------------------------------------------------------- #
# Policy
# --------------------------------------------------------------------------- #


def POLICY(d: Any) -> tuple[bool, str]:
    """Left picks the real phone, hands it to the right arm, which verifies
    the hold after the left release, reorients it screen-up and places it on
    the real mat at the TARGET_FRAMES local target pose."""
    from zion_agent.training.goals_v2 import _prewarm_dual_reference

    _prewarm_dual_reference(d)
    ready_r = d.call(
        "move_ready",
        {"robot": "right", "duration_s": 1.2, "timeout_s": 10.0},
        text="Move the right arm to its ready pose clear of the shared workspace.",
    )
    if not d.ok(ready_r):
        return False, "dual_phone_right_ready_failed"

    phone = _observe_phone(d)
    if phone is None:
        return False, "dual_phone_body_not_detected"
    mat_target = _observe_mat_target(d)
    if mat_target is None:
        return False, "dual_phone_mat_target_not_detected"

    center_xy = np.asarray(phone["center_xy"], dtype=float)
    axis = np.asarray(phone["long_axis_xy"], dtype=float)
    axis = axis / max(float(np.linalg.norm(axis)), 1e-9)
    lb, _ = d._robot_reference("left")
    rb, _ = d._robot_reference("right")
    # Orient the observed phone long axis from the left arm toward the right
    # arm so the left holds its near half and the right clamps the far half.
    if float(np.dot(axis, np.asarray(rb, dtype=float) - np.asarray(lb, dtype=float))) < 0.0:
        axis = -axis
    yaw_deg = math.degrees(math.atan2(float(axis[1]), float(axis[0])))
    plane = float(phone["plane_z"])
    # Phone half-thickness / grasp mid-height measured from the observed top
    # surface relative to the support plane.
    thickness = max(0.006, float(phone["top_z"]) - plane - 0.0010)
    mid_z = plane + 0.5 * thickness

    # Shared handoff point derived from observed arm references.
    base_mid = 0.5 * (np.asarray(lb, dtype=float) + np.asarray(rb, dtype=float))
    handoff_center = np.array([base_mid[0] - 0.030, base_mid[1] + 0.265], dtype=float)
    handoff_bottom_z = plane + 0.100

    yaw_l = yaw_deg
    yaw_r = ((yaw_deg + 180.0 + 180.0) % 360.0) - 180.0
    ori_l = {"approach_pitch_deg": 135.0, "approach_yaw_deg": round(float(yaw_l), 2)}
    ori_r = {"approach_pitch_deg": 135.0, "approach_yaw_deg": round(float(yaw_r), 2)}

    pick_center = center_xy - 0.015 * axis
    tcp_pick = [float(pick_center[0]), float(pick_center[1]), round(float(mid_z), 4)]
    ok_l, det_l = d.grasp_at(
        "left",
        tcp_pick,
        [ori_l],
        force_n=7.0,
        expected_width_m=0.075,
        hover_dz=0.070,
        lift_dz=0.0,
        descend_step_m=0.003,
        compensate_offset=False,
        grasp_timeout_s=14.0,
        hover_duration_s=1.4,
    )
    if not ok_l:
        return False, f"dual_phone_left_pick_failed:{det_l.get('stage')}"

    tcp_handoff_l = [
        float(handoff_center[0] - 0.015 * axis[0]),
        float(handoff_center[1] - 0.015 * axis[1]),
        round(float(handoff_bottom_z + 0.5 * thickness), 4),
    ]
    if not d.move_linear_current("left", tcp_handoff_l, max_step_m=0.004, duration_s=1.8):
        return False, "dual_phone_left_handoff_lift_failed"

    handoff_phone_origin = [float(handoff_center[0]), float(handoff_center[1]), float(handoff_bottom_z)]
    tcp_handoff_r = [
        float(handoff_center[0] + 0.035 * axis[0]),
        float(handoff_center[1] + 0.035 * axis[1]),
        round(float(handoff_bottom_z + 0.5 * thickness - 0.0048), 4),
    ]
    ok_rg, det_rg = d.grasp_at(
        "right",
        tcp_handoff_r,
        [ori_r],
        force_n=7.0,
        expected_width_m=0.075,
        hover_dz=0.060,
        lift_dz=0.0,
        descend_step_m=0.003,
        compensate_offset=False,
        grasp_timeout_s=14.0,
        hover_duration_s=1.4,
    )
    if not ok_rg:
        return False, f"dual_phone_right_handoff_grasp_failed:{det_rg.get('stage')}"

    if not d.set_gripper("left", 100.0, duration_s=0.5):
        return False, "dual_phone_left_release_failed"
    ready_l = d.call(
        "move_ready",
        {"robot": "left", "duration_s": 1.2, "timeout_s": 10.0},
        text="Retreat the left arm clear after the right arm has taken the phone.",
    )
    if not d.ok(ready_l):
        return False, "dual_phone_left_retreat_failed"

    # Read the held right TCP; the grasp is rigid relative to the phone.
    tp_r = d.call("get_tcp_pose", d.arm_args("right"), text="Read the right TCP pose after taking the phone.")
    d_now = tp_r.get("data") or {}
    p_r_now = np.asarray(d_now.get("position_m") or tcp_handoff_r, dtype=float)
    q_r_now = np.asarray(d_now.get("quaternion_wxyz") or approach_quat(135.0, yaw_r), dtype=float)
    R_tcp_r = quat_to_mat(q_r_now)
    R_phone_hand = np.column_stack(
        [
            np.array([axis[0], axis[1], 0.0]),
            np.array([-axis[1], axis[0], 0.0]),
            np.array([0.0, 0.0, 1.0]),
        ]
    )
    R_rel_phone = R_tcp_r.T @ R_phone_hand
    local_origin = R_tcp_r.T @ (np.asarray(handoff_phone_origin, dtype=float) - p_r_now)

    normal = np.asarray(mat_target["normal"], dtype=float)
    normal = normal / max(float(np.linalg.norm(normal)), 1e-9)
    roll = np.asarray(mat_target["roll"], dtype=float)
    roll = roll - float(np.dot(roll, normal)) * normal
    roll = roll / max(float(np.linalg.norm(roll)), 1e-9)
    tgt_x = roll
    tgt_z = normal
    tgt_y = np.cross(tgt_z, tgt_x)
    tgt_y = tgt_y / max(float(np.linalg.norm(tgt_y)), 1e-9)
    tgt_x = np.cross(tgt_y, tgt_z)
    tgt_x = tgt_x / max(float(np.linalg.norm(tgt_x)), 1e-9)
    R_phone_des = np.column_stack([tgt_x, tgt_y, tgt_z])
    R_tcp_des = R_phone_des @ R_rel_phone.T
    q_tcp_des = quat_normalize([float(v) for v in mat_to_quat(R_tcp_des)])

    target_origin = np.asarray(mat_target["origin"], dtype=float)
    mat_top_z = float(mat_target["mat_top_z"])
    # Place the phone bottom a few millimetres above the observed mat top so
    # it settles gently onto the real mat surface without pressing into it.
    phone_target = np.array([float(target_origin[0]), float(target_origin[1]), float(mat_top_z + 0.004)], dtype=float)
    p_tcp_target = phone_target - R_tcp_des @ local_origin
    p_tcp_hover = p_tcp_target + normal * 0.060

    # Lift the handed-off phone slightly and confirm the right grasp holds it.
    lift_z = float(p_r_now[2] + 0.030)
    if not d.move_linear_current(
        "right", [float(p_r_now[0]), float(p_r_now[1]), lift_z], max_step_m=0.004, duration_s=1.0
    ):
        return False, "dual_phone_right_handoff_lift_failed"
    vg = d.call(
        "verify_grasp",
        {**d.arm_args("right"), "camera": "cam_overhead"},
        text="Verify from fresh telemetry that the right gripper now holds the phone.",
    )
    vd = vg.get("data") or {}
    if not (d.ok(vg) and vd.get("confirmed")):
        return False, f"dual_phone_right_handoff_unconfirmed:{vd.get('reason') or vd.get('state')}"

    ok_h, _ = d.plan_move(
        "right",
        [float(v) for v in p_tcp_hover],
        [{"quaternion": [float(v) for v in q_tcp_des]}],
        linear=False,
        duration_s=2.0,
        timeout_s=24.0,
    )
    if not ok_h:
        return False, "dual_phone_place_transit_failed"
    if not d.move_linear_current("right", [float(v) for v in p_tcp_target], max_step_m=0.002, duration_s=1.4):
        return False, "dual_phone_place_descent_failed"
    if not d.set_gripper("right", 100.0, duration_s=0.5):
        return False, "dual_phone_right_release_failed"
    retreat = p_tcp_target + normal * 0.060
    if not d.move_linear_current("right", [float(v) for v in retreat], max_step_m=0.005, duration_s=0.8):
        return False, "dual_phone_right_retreat_failed"

    # Non-privileged diagnostics only; the verifier never reads this.
    d.result.privileged["dual_phone_diagnostics"] = {
        "phone_center_xy_m": [round(float(v), 4) for v in center_xy],
        "phone_axis": [round(float(v), 4) for v in axis],
        "phone_height_m": round(float(phone["height"]), 4),
        "mat_target_origin_m": [round(float(v), 4) for v in target_origin],
        "mat_target_normal": [round(float(v), 3) for v in normal],
        "mat_target_roll": [round(float(v), 3) for v in roll],
        "handoff_center_m": [round(float(v), 4) for v in handoff_center],
        "tcp_target_m": [round(float(v), 4) for v in p_tcp_target],
    }
    return True, ""


# --------------------------------------------------------------------------- #
# Independent verifier
# --------------------------------------------------------------------------- #


def _find_mat_body(eng: Any) -> str:
    """Locate the real mat body by its geometry names (no hard-coded pose)."""
    import mujoco

    try:
        for gid in range(int(eng.model.ngeom)):
            name = mujoco.mj_id2name(eng.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if _MAT_ASSET in name:
                bid = int(eng.model.geom_bodyid[gid])
                return mujoco.mj_id2name(eng.model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
    except Exception:
        pass
    return "fixture_01"


def _body_local_long_axis(eng: Any, body: str) -> np.ndarray | None:
    """Return the body's local long axis from its real collider geometry extents."""
    import mujoco

    try:
        bid = int(mujoco.mj_name2id(eng.model, mujoco.mjtObj.mjOBJ_BODY, body))
        if bid < 0:
            return None
        spans = np.zeros(3, dtype=float)
        for gid in range(int(eng.model.ngeom)):
            if int(eng.model.geom_bodyid[gid]) != bid:
                continue
            gtype = int(eng.model.geom_type[gid])
            size = np.asarray(eng.model.geom_size[gid], dtype=float)
            if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
                spans = np.maximum(spans, 2.0 * size[:3])
            elif gtype in (int(mujoco.mjtGeom.mjGEOM_CYLINDER), int(mujoco.mjtGeom.mjGEOM_CAPSULE)):
                spans = np.maximum(spans, np.array([2.0 * size[0], 2.0 * size[0], 2.0 * size[1]]))
        if float(np.max(spans)) <= 0.0:
            return None
        ax = np.zeros(3, dtype=float)
        ax[int(np.argmax(spans))] = 1.0
        return ax
    except Exception:
        return None


def _mat_frame(eng: Any) -> dict[str, Any] | None:
    """Reconstruct the target frame from the real mat body pose + TARGET_FRAMES."""
    mat_body = _find_mat_body(eng)
    pose = eng.body_pose(mat_body) if mat_body else None
    if not pose:
        return None
    frame = TARGET_FRAMES.get((_LIBRARY_TASK_ID, _MAT_ASSET))
    if not frame:
        return None
    p = np.asarray(pose.get("position_m") or [0.0, 0.0, 0.0], dtype=float)
    q = pose.get("quaternion_wxyz") or [1.0, 0.0, 0.0, 0.0]
    R = quat_to_mat(q)
    local_pos = np.asarray(frame.get("pos") or [0.0, 0.0, 0.0], dtype=float)
    local_n = np.asarray(frame.get("normal") or [0.0, 0.0, 1.0], dtype=float)
    local_roll = np.asarray(frame.get("roll") or [1.0, 0.0, 0.0], dtype=float)
    origin = p + R @ local_pos
    normal = R @ local_n
    normal = normal / max(float(np.linalg.norm(normal)), 1e-9)
    roll = R @ local_roll
    roll = roll - float(np.dot(roll, normal)) * normal
    roll = roll / max(float(np.linalg.norm(roll)), 1e-9)
    return {
        "mat_body": mat_body,
        "mat_pose": pose,
        "origin": origin,
        "normal": normal,
        "roll": roll,
        "R": R,
    }


def _handoff_trace_ok(result: Any) -> tuple[bool, dict[str, Any]]:
    """Independent recorded-call check for the dual-arm handoff sequence."""
    from zion_agent.training.dataset_v2 import _trace_call_records

    calls = _trace_call_records(result)

    def _ok(c: dict[str, Any]) -> bool:
        r = c.get("result") or {}
        if not r.get("ok") or r.get("error"):
            return False
        data = r.get("data") if isinstance(r.get("data"), dict) else {}
        return not (
            data.get("ok") is False
            or data.get("reached") is False
            or data.get("converged") is False
            or data.get("collision_free") is False
        )

    def _arm(c: dict[str, Any]) -> str:
        args = c.get("arguments") or {}
        return str(args.get("robot") or args.get("arm") or "")

    left_grasp = right_grasp = left_release = right_carry = right_release = right_verify = -1
    for i, c in enumerate(calls):
        if not _ok(c):
            continue
        name = str(c.get("name") or "")
        arm = _arm(c)
        args = c.get("arguments") or {}
        data = (c.get("result") or {}).get("data") or {}
        if name == "grasp_object" and data.get("state") == "force_reached":
            if arm == "left" and left_grasp < 0:
                left_grasp = i
            elif arm == "right" and right_grasp < 0:
                right_grasp = i
        if name == "verify_grasp" and arm == "right" and data.get("confirmed") is True:
            if right_grasp >= 0 and right_verify < 0:
                right_verify = i
        if name in ("set_gripper", "open_gripper"):
            pct = float(args.get("open_percent", 100.0 if name == "open_gripper" else 0.0))
            if pct >= 80.0:
                if arm == "left" and left_grasp >= 0 and left_release < 0:
                    left_release = i
                elif arm == "right" and right_grasp >= 0 and right_release < 0:
                    right_release = i
        if (
            name in ("move_linear", "move_to_pose", "move_to_joints", "move_relative", "move_dual_arms")
            and arm == "right"
            and right_grasp >= 0
            and right_release < 0
        ):
            if left_release >= 0 and i > left_release:
                right_carry = i
    seq_ok = bool(
        left_grasp >= 0
        and right_grasp > left_grasp
        and left_release > right_grasp
        and right_carry > left_release
        and right_verify > left_release
        and right_release > max(right_carry, right_verify)
    )
    ev = {
        "left_grasp_index": left_grasp,
        "right_grasp_index": right_grasp,
        "left_release_index": left_release,
        "right_verify_index": right_verify,
        "right_carry_index": right_carry,
        "right_release_index": right_release,
        "total_calls": len(calls),
    }
    return seq_ok, ev


def _phone_contacts(eng: Any, phone_body: str, mat_body: str) -> dict[str, int]:
    """Count real physics contacts of the phone with the mat and table/support."""
    import mujoco

    counts = {"mat": 0, "support": 0, "total": 0}
    try:
        pid = int(mujoco.mj_name2id(eng.model, mujoco.mjtObj.mjOBJ_BODY, phone_body))
        mid = int(mujoco.mj_name2id(eng.model, mujoco.mjtObj.mjOBJ_BODY, mat_body))
        for i in range(int(eng.data.ncon)):
            c = eng.data.contact[i]
            b1 = int(eng.model.geom_bodyid[int(c.geom1)])
            b2 = int(eng.model.geom_bodyid[int(c.geom2)])
            if b1 == pid or b2 == pid:
                other = b2 if b1 == pid else b1
                counts["total"] += 1
                if other == mid:
                    counts["mat"] += 1
                onm = mujoco.mj_id2name(eng.model, mujoco.mjtObj.mjOBJ_BODY, other) or ""
                if "fixture" in onm or "mat" in onm or "table" in onm:
                    counts["support"] += 1
    except Exception:
        pass
    return counts


def VERIFIER(app: Any, task: dict[str, Any], result: Any, init_pose: dict[str, Any] | None) -> dict[str, Any]:
    """Independent verification of the dual-arm phone handoff and placement."""
    import mujoco

    from zion_agent.training.dataset_v2 import (
        SAFETY_FAIL_CODES,
        _extract_telemetry_values,
        _force_limit,
        _trace_call_records,
    )
    from zion_agent.training.goals_v2 import _body_final_pose

    eng = app.engine
    body = str(task.get("target_body") or "scene_object_01")
    checks: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {}

    seq_ok, seq_ev = _handoff_trace_ok(result)
    checks.append({"id": "dual_phone_left_to_right_handoff_sequence", "passed": seq_ok, "evidence": seq_ev})

    # Independent call validity / safety / force-limit check.
    calls = _trace_call_records(result)
    tele = _extract_telemetry_values(result)
    force_limit = _force_limit(app, task)
    force_ok = True if force_limit is None else float(tele["peak_force_n"]) <= float(force_limit) * 1.15
    valid_calls = 0
    executed_fail: list[dict[str, Any]] = []
    for c in calls:
        r = c.get("result") or {}
        data = r.get("data") if isinstance(r.get("data"), dict) else {}
        err = r.get("error") or {}
        code = err.get("code") if isinstance(err, dict) else ""
        if code in (SAFETY_FAIL_CODES - {"unsafe_motion"}):
            executed_fail.append({"name": c.get("name"), "code": code})
        ok = bool(r.get("ok"))
        if data.get("ok") is False or data.get("reached") is False or data.get("converged") is False:
            ok = False
        if data.get("collision_free") is False:
            ok = False
        if c.get("name") == "verify_grasp" and data.get("confirmed") is False:
            ok = False
        if c.get("name") == "grasp_object" and data.get("state") not in (None, "force_reached"):
            ok = False
        if ok and not err:
            valid_calls += 1
    calls_ok = bool(calls) and valid_calls == len(calls)
    safety_ok = bool(not tele["damage"] and not tele["overload"] and force_ok and not executed_fail)
    checks.append(
        {
            "id": "dual_phone_calls_safety_force_valid",
            "passed": bool(calls_ok and safety_ok),
            "evidence": {
                "valid_calls": valid_calls,
                "total_calls": len(calls),
                "peak_force_n": tele["peak_force_n"],
                "force_limit_n": force_limit,
                "damage": tele["damage"],
                "overload": tele["overload"],
                "executed_fail": executed_fail,
            },
        }
    )
    metrics.update({"peak_force_n": tele["peak_force_n"], "force_limit_n": force_limit})

    pose = _body_final_pose(eng, body)
    frame = _mat_frame(eng)
    placed_ok = False
    if pose is not None and frame is not None:
        origin = np.asarray(frame["origin"], dtype=float)
        normal = np.asarray(frame["normal"], dtype=float)
        roll = np.asarray(frame["roll"], dtype=float)
        mat_body = frame["mat_body"]
        pos = np.asarray(pose["position_m"], dtype=float)
        q = pose.get("quaternion_wxyz") or [1, 0, 0, 0]
        up = np.asarray(quat_rotate(q, [0.0, 0.0, 1.0]), dtype=float)
        local_long = _body_local_long_axis(eng, body)
        if local_long is None:
            local_long = np.array([1.0, 0.0, 0.0])
        long_world = np.asarray(quat_rotate(q, [float(v) for v in local_long]), dtype=float)
        long_world = long_world - float(np.dot(long_world, normal)) * normal
        long_n = float(np.linalg.norm(long_world))
        if long_n > 1e-9:
            long_world = long_world / long_n
        up_dot = float(np.dot(up, normal))
        yaw_align = abs(float(np.dot(long_world, roll)))
        xy_err = float(np.linalg.norm(pos[:2] - origin[:2]))
        z_err = abs(float(pos[2] - origin[2]))
        moved = 1.0
        if init_pose:
            moved = float(np.linalg.norm(pos[:2] - np.asarray(init_pose["position_m"][:2], dtype=float)))
        contacts = _phone_contacts(eng, body, mat_body)
        # Real mat support also geometrically: phone xy inside mat collider footprint.
        on_mat_xy = False
        try:
            mid = int(mujoco.mj_name2id(eng.model, mujoco.mjtObj.mjOBJ_BODY, mat_body))
            mat_pos = np.asarray(eng.data.xpos[mid], dtype=float)
            mat_quat = eng.data.xquat[mid]
            R_mat = quat_to_mat([float(v) for v in mat_quat])
            rel = R_mat.T @ (pos - mat_pos)
            half = np.array([0.0, 0.0, 0.0])
            for gid in range(int(eng.model.ngeom)):
                if int(eng.model.geom_bodyid[gid]) != mid:
                    continue
                if int(eng.model.geom_group[gid]) != 3:
                    continue
                if int(eng.model.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_BOX):
                    sz = np.asarray(eng.model.geom_size[gid], dtype=float)
                    gp = np.asarray(eng.model.geom_pos[gid], dtype=float)
                    half = np.maximum(half, np.abs(gp) + sz)
            on_mat_xy = bool(abs(rel[0]) <= half[0] + 0.01 and abs(rel[1]) <= half[1] + 0.01)
        except Exception:
            on_mat_xy = contacts["mat"] >= 1
        placed_ok = bool(
            up_dot >= 0.90
            and yaw_align >= 0.85
            and xy_err <= 0.045
            and z_err <= 0.030
            and contacts["mat"] >= 1
            and contacts["support"] >= 1
            and on_mat_xy
            and moved >= 0.08
        )
        metrics.update(
            {
                "phone_position_m": [round(float(v), 4) for v in pos],
                "target_origin_m": [round(float(v), 4) for v in origin],
                "target_normal": [round(float(v), 3) for v in normal],
                "target_roll": [round(float(v), 3) for v in roll],
                "screen_up_dot_normal": round(up_dot, 3),
                "long_axis_yaw_alignment": round(yaw_align, 3),
                "xy_error_m": round(xy_err, 4),
                "z_error_m": round(z_err, 4),
                "mat_contacts": contacts["mat"],
                "support_contacts": contacts["support"],
                "phone_total_contacts": contacts["total"],
                "on_mat_footprint": on_mat_xy,
                "moved_xy_m": round(moved, 4),
            }
        )
        checks.append(
            {
                "id": "dual_phone_placed_screen_up_at_mat_target",
                "passed": placed_ok,
                "evidence": {
                    "screen_up_dot_normal": round(up_dot, 3),
                    "long_axis_yaw_alignment": round(yaw_align, 3),
                    "xy_error_m": round(xy_err, 4),
                    "z_error_m": round(z_err, 4),
                    "mat_contacts": contacts["mat"],
                    "support_contacts": contacts["support"],
                    "on_mat_footprint": on_mat_xy,
                    "moved_xy_m": round(moved, 4),
                },
            }
        )
    else:
        checks.append(
            {
                "id": "dual_phone_placed_screen_up_at_mat_target",
                "passed": False,
                "evidence": {
                    "reason": "phone_or_mat_pose_unavailable",
                    "phone_pose": pose is not None,
                    "mat_frame": frame is not None,
                },
            }
        )
    return {"ok": bool(seq_ok and calls_ok and safety_ok and placed_ok), "checks": checks, "metrics": metrics}
