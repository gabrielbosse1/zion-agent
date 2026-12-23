"""Task-specific policy and verifier for ``dual_audio_headphone``.

The left arm clamps the real USB audio-interface housing (no added handle) and
the right arm picks the real 3.5 mm headphone plug by its genuine metal
collar/boot, aligns the measured plug tip axis with the real hollow jack and
inserts it.  Both policy observations and geometry come from model-facing
RGB-D / pose / force tool results; the verifier independently inspects the
simulated bodies, real collider geometry and contacts.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from PIL import Image

from zion_agent.mathutil import quat_to_mat
from zion_agent.training.dataset_v2 import (
    _extract_telemetry_values,
    _force_limit,
    _trace_call_records,
    within_force_limit,
)
from zion_agent.training.goals_v2 import GoalPolicy, _body_final_pose

# Real asset-local geometry (metres, asset frame) -- used only after the asset
# pose is measured from RGB-D observations, or by the verifier from simulator
# body poses.  No debug markers are involved.
_IFACE_LOCAL_BOX_CENTER = np.array([-0.001125, 0.001375])
_IFACE_LOCAL_JACK = np.array([0.014875, -0.0234])  # jack mouth/axis point
_IFACE_LOCAL_INSERT_AXIS = np.array([0.0, 1.0])  # into the jack (+Y local)
_IFACE_JACK_Z_LOCAL = 0.010
_IFACE_FACE_LOCAL_Y = -0.021625
_IFACE_BACK_LOCAL_Y = 0.001375
_IFACE_JACK_X_LOCAL = 0.014875
_PLUG_LOCAL_TIP_END_X = -0.06705
_PLUG_LOCAL_TIP_Y = -0.01015
_PLUG_LOCAL_TIP_Z = 0.0035
_PLUG_COLLAR_RADIUS = 0.0038


# --------------------------------------------------------------------------- #
# Model-facing RGB-D observation helpers (no simulator ground truth)
# --------------------------------------------------------------------------- #


def _full_cloud(image_path: str, depth_data: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return full-resolution world point cloud (H,W,3), RGB (H,W,3), valid mask."""
    rgb = np.asarray(Image.open(image_path).convert("RGB"))
    H, W = rgb.shape[:2]
    npy = str(depth_data.get("npy_path") or "")
    z = np.load(npy).astype(float)
    if z.ndim != 2:
        raise ValueError("invalid depth map")
    if z.shape != (H, W):
        z = np.asarray(Image.fromarray(z.astype(np.float32), mode="F").resize((W, H), Image.NEAREST), dtype=float)
    intr = depth_data.get("intrinsics") or {}
    pose = depth_data.get("camera_pose") or {}
    fx = float(intr.get("fx") or 1.0)
    fy = float(intr.get("fy") or 1.0)
    cx = float(intr.get("cx") or W / 2.0)
    cy = float(intr.get("cy") or H / 2.0)
    iw = float(intr.get("width") or W)
    ih = float(intr.get("height") or H)
    sx = W / max(iw, 1e-9)
    sy = H / max(ih, 1e-9)
    uu, vv = np.meshgrid((np.arange(W) + 0.5) / max(sx, 1e-9), (np.arange(H) + 0.5) / max(sy, 1e-9))
    zz = np.where(np.isfinite(z) & (z > 0.03) & (z < 3.5), z, np.nan)
    px = (uu - cx) * zz / max(fx, 1e-9)
    py = (vv - cy) * zz / max(fy, 1e-9)
    p_gl = np.stack([px, -py, -zz], axis=-1)
    R = quat_to_mat(pose.get("quaternion_wxyz") or [1, 0, 0, 0])
    P = p_gl @ R.T + np.asarray(pose.get("position_m") or [0, 0, 0], dtype=float)
    valid = np.isfinite(zz) & np.all(np.isfinite(P), axis=-1)
    return P, rgb, valid


def _observe_cloud(d: GoalPolicy, camera: str) -> dict[str, Any] | None:
    obs = d.observe(camera, depth_grid=(160, 120))
    dd = obs.get("depth") or {}
    img = obs.get("image_path") or ""
    if not img or not dd or not dd.get("npy_path") or not (obs.get("analysis") or {}).get("ok"):
        return None
    try:
        P, rgb, valid = _full_cloud(img, dd)
    except Exception:
        return None
    return {
        "obs": obs,
        "analysis": obs["analysis"],
        "P": P,
        "rgb": rgb,
        "valid": valid,
        "plane": float(obs["analysis"].get("plane_z_m") or 0.0),
    }


def _detect_interface(d: GoalPolicy) -> dict[str, Any] | None:
    """Measure the real audio interface footprint/orientation from RGB-D."""
    for cam in ("cam_robot_pov_left", "cam_overhead", "cam_robot_pov_right"):
        rec = _observe_cloud(d, cam)
        if rec is None:
            continue
        an = rec["analysis"]
        plane = rec["plane"]
        cands = []
        for c in an.get("components") or []:
            h = float(c.get("height_above_plane_m", 0.0))
            ext = float(c.get("max_horizontal_extent_m", 0.0))
            cells = int(c.get("cells", 0))
            if cells >= 25 and 0.012 <= h <= 0.045 and ext <= 0.095:
                cands.append(c)
        if not cands:
            continue
        comp = max(cands, key=lambda c: int(c.get("cells", 0)))
        coarse = np.asarray(comp["centroid_world_m"], dtype=float)
        P, rgb, valid = rec["P"], rec["rgb"], rec["valid"]
        pts = P[valid]
        cols = rgb[valid].astype(float)
        dxy = np.hypot(pts[:, 0] - coarse[0], pts[:, 1] - coarse[1])
        near = (dxy < 0.055) & (pts[:, 2] > plane + 0.003) & (pts[:, 2] < plane + 0.045)
        p = pts[near]
        c = cols[near]
        if len(p) < 20:
            continue
        house = p[p[:, 2] < plane + 0.0205]
        if len(house) < 10:
            house = p
        ang = math.radians(float(comp.get("long_axis_yaw_deg") or 0.0))
        v = np.array([math.cos(ang), math.sin(ang)], dtype=float)
        # The blue status LED sits on the +X/+Y quadrant of the real housing
        # and resolves the long-axis sign ambiguity.
        blue = (c[:, 2] > 90.0) & (c[:, 2] > 1.30 * c[:, 0]) & (c[:, 2] > 1.12 * c[:, 1]) & (p[:, 2] > plane + 0.009)
        led = np.median(p[blue], axis=0) if int(np.count_nonzero(blue)) >= 2 else None
        if led is not None and float(np.dot(v, led[:2] - coarse[:2])) < 0.0:
            v = -v
        top = p[(p[:, 2] > plane + 0.0170) & (p[:, 2] < plane + 0.0208)]
        fit = top if len(top) >= 20 else house
        xy = fit[:, :2]
        cov = np.cov(xy.T)
        ev, evec = np.linalg.eigh(cov)
        v2 = evec[:, int(np.argmax(ev))].astype(float)
        base_h = math.atan2(float(v2[1]), float(v2[0]))
        best_h, best_area = base_h, None
        for deg in np.linspace(-12.0, 12.0, 97):
            hh = base_h + math.radians(float(deg))
            vv = np.array([math.cos(hh), math.sin(hh)])
            ww = np.array([-vv[1], vv[0]])
            uu = xy @ vv
            qq = xy @ ww
            ua, ub = np.percentile(uu, [1.5, 98.5])
            qa, qb = np.percentile(qq, [1.5, 98.5])
            area = (ub - ua) * (qb - qa)
            if best_area is None or area < best_area:
                best_area, best_h = area, hh
        v2 = np.array([math.cos(best_h), math.sin(best_h)], dtype=float)
        if led is not None and float(np.dot(v2, led[:2] - xy.mean(axis=0))) < 0.0:
            v2 = -v2
        elif float(np.dot(v2, v)) < 0.0:
            v2 = -v2
        v = v2 / max(float(np.linalg.norm(v2)), 1e-9)
        w = np.array([-v[1], v[0]], dtype=float)
        u = xy @ v
        q = xy @ w
        u0, u1 = np.percentile(u, [1.5, 98.5])
        q0, q1 = np.percentile(q, [1.5, 98.5])
        center_xy = v * (0.5 * (u0 + u1)) + w * (0.5 * (q0 + q1))
        yaw = math.atan2(float(v[1]), float(v[0]))
        R2 = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]], dtype=float)
        origin_xy = center_xy - R2 @ _IFACE_LOCAL_BOX_CENTER
        jack_xy = origin_xy + R2 @ _IFACE_LOCAL_JACK
        dir_ins = R2 @ _IFACE_LOCAL_INSERT_AXIS
        J = np.array([jack_xy[0], jack_xy[1], plane + _IFACE_JACK_Z_LOCAL], dtype=float)
        res = {
            "camera": cam,
            "plane": plane,
            "origin_xy": origin_xy,
            "center_xy": center_xy,
            "yaw_deg": math.degrees(yaw),
            "R2": R2,
            "jack_m": J,
            "insert_dir": np.array([dir_ins[0], dir_ins[1], 0.0], dtype=float),
            "led_m": None if led is None else [round(float(x), 4) for x in led[:2]],
            "extent_xy": [round(float(u1 - u0), 4), round(float(q1 - q0), 4)],
            "cells": int(comp.get("cells", 0)),
        }
        return res
    return None


def _detect_plug(d: GoalPolicy, insert_dir: np.ndarray) -> dict[str, Any] | None:
    """Measure the real 3.5 mm plug barrel/boot pose and tip from RGB-D."""
    rec = _observe_cloud(d, "cam_robot_pov_right")
    if rec is None:
        return None
    an, plane = rec["analysis"], rec["plane"]
    cands = []
    for c in an.get("components") or []:
        h = float(c.get("height_above_plane_m", 0.0))
        ext = float(c.get("max_horizontal_extent_m", 0.0))
        cells = int(c.get("cells", 0))
        if cells >= 2 and 0.0035 <= h <= 0.013 and ext <= 0.085:
            cands.append(c)
    if not cands:
        return None
    comp = max(cands, key=lambda c: int(c.get("cells", 0)))
    coarse = np.asarray(comp["centroid_world_m"], dtype=float)
    P, _rgb, valid = rec["P"], rec["rgb"], rec["valid"]
    pts = P[valid]
    dxy = np.hypot(pts[:, 0] - coarse[0], pts[:, 1] - coarse[1])
    near = (dxy < 0.060) & (pts[:, 2] > plane + 0.0020) & (pts[:, 2] < plane + 0.014)
    p = pts[near]
    if len(p) < 8:
        return None
    # Top-surface strip of the metal collar/boot determines the horizontal
    # plug axis; resolve its direction toward the interface (+insertion).
    hi = p[(np.hypot(p[:, 0] - coarse[0], p[:, 1] - coarse[1]) < 0.032) & (p[:, 2] > plane + 0.0062)]
    if len(hi) >= 6:
        xy = hi[:, :2]
        xy0 = xy - xy.mean(axis=0)
        ev, evec = np.linalg.eigh(np.cov(xy0.T))
        v = evec[:, int(np.argmax(ev))].astype(float)
    else:
        ang = math.radians(float(comp.get("long_axis_yaw_deg") or 0.0))
        v = np.array([math.cos(ang), math.sin(ang)], dtype=float)
    if float(np.dot(v, insert_dir[:2])) < 0.0:
        v = -v
    v = v / max(float(np.linalg.norm(v)), 1e-9)
    w = np.array([-v[1], v[0]], dtype=float)
    if len(hi) >= 6:
        qv = hi[:, :2] @ w
        q0, q1 = np.percentile(qv, [2.0, 98.0])
        q_center = float(0.5 * (q0 + q1))
        z_top = float(np.percentile(hi[:, 2], 97.0))
    else:
        q_center = float(coarse[:2] @ w)
        z_top = float(np.percentile(p[:, 2], 97.0))
    z_center = z_top - _PLUG_COLLAR_RADIUS
    s_all = p[:, :2] @ v
    s_coarse = float(coarse[:2] @ v)
    # Also restrict tip search to points near the measured axis (the moulded
    # cable is laterally offset from the metal barrel).
    q_all = p[:, :2] @ w
    on_axis = np.abs(q_all - q_center) < 0.012
    tip_pts = p[on_axis]
    if len(tip_pts) >= 3:
        s_tip = float(np.percentile(tip_pts[:, :2] @ v, 99.5))
    else:
        s_tip = float(np.percentile(s_all, 99.5))
    s_grip = s_coarse - 0.0045  # real boot/collar region behind the metal barrel
    grip_xy = v * s_grip + w * q_center
    tip_xy = v * s_tip + w * q_center
    z_tcp = max(plane + 0.0008, z_center - 0.0028)
    grip_point = np.array([grip_xy[0], grip_xy[1], z_tcp], dtype=float)
    tip_obs = np.array([tip_xy[0], tip_xy[1], z_center], dtype=float)
    res = {
        "camera": "cam_robot_pov_right",
        "plane": plane,
        "axis_xy": v,
        "axis_yaw_deg": math.degrees(math.atan2(v[1], v[0])),
        "grip_point": grip_point,
        "tip_obs": tip_obs,
        "z_center": z_center,
        "s_coarse": s_coarse,
        "s_grip": s_grip,
        "s_tip": s_tip,
        "cells": int(comp.get("cells", 0)),
    }
    return res


# --------------------------------------------------------------------------- #
# Policy
# --------------------------------------------------------------------------- #


def POLICY(d: GoalPolicy) -> tuple[bool, str]:
    iface = _detect_interface(d)
    if iface is None:
        return False, "dual_audio_interface_not_detected"
    yaw = float(iface["yaw_deg"])
    R2 = iface["R2"]
    # Left-arm hold: clamp the real housing across its ±X side faces from
    # straight above.  This keeps the left gripper/palm away from the real
    # front-face jack and leaves the right-arm insertion corridor clear.
    left_xy = iface["center_xy"] + R2 @ np.array([0.0, 0.0105])
    left_z = float(iface["plane"]) + 0.0080
    # Straight down is often outside the wrist range, so tilted approaches follow; all of
    # them keep the fingers on the side faces.
    left_candidates = [
        {"approach_pitch_deg": pitch, "approach_yaw_deg": round(yaw + side, 2), "roll_deg": 0.0}
        for pitch in (180.0, 165.0, 150.0, 135.0)
        for side in (90.0, -90.0)
    ]
    ok_l, det_l = d.grasp_at(
        "left",
        [float(left_xy[0]), float(left_xy[1]), left_z],
        left_candidates,
        force_n=4.0,
        expected_width_m=0.058,
        hover_dz=0.012,
        lift_dz=0.0,
        compensate_offset=False,
        grasp_timeout_s=14.0,
        hover_duration_s=1.2,
    )
    if not ok_l:
        return False, f"dual_audio_left_hold_failed:{det_l.get('stage')}"

    # Right-arm pick: clamp the real metal collar/boot from above.
    plug = _detect_plug(d, iface["insert_dir"])
    if plug is None:
        return False, "dual_audio_plug_not_detected"
    right_ori = {"approach_pitch_deg": 140.0, "approach_yaw_deg": 90.0, "roll_deg": 0.0}
    gp = plug["grip_point"]
    ok_r, det_r = d.grasp_at(
        "right",
        [float(gp[0]), float(gp[1]), float(gp[2])],
        [right_ori],
        force_n=2.6,
        expected_width_m=0.0075,
        hover_dz=0.050,
        lift_dz=0.0,
        compensate_offset=False,
        grasp_timeout_s=14.0,
        hover_duration_s=1.2,
    )
    if not ok_r:
        return False, f"dual_audio_right_pick_failed:{det_r.get('stage')}"

    # Compute the rigid translation placing the observed plug tip into the
    # real hollow jack cavity; keep the grasp orientation throughout transit.
    tip_target = iface["jack_m"] + iface["insert_dir"] * 0.0170
    delta = tip_target - plug["tip_obs"]
    tcp_final = gp + delta
    # Lift the held plug, transit high, then descend straight onto the jack.
    lift_z = max(float(tcp_final[2]) + 0.020, float(gp[2]) + 0.020)
    lift_pt = [float(gp[0]), float(gp[1]), lift_z]
    if not d.move_linear_current("right", lift_pt, max_step_m=0.004, duration_s=1.2):
        return False, "dual_audio_right_lift_failed"
    # Route around the left arm/interface corridor with collision-free
    # high-clearance waypoints before descending onto the jack.
    route = [
        [float(tcp_final[0]) + 0.229, float(tcp_final[1]) + 0.049, lift_z],
        [float(tcp_final[0]) + 0.169, float(tcp_final[1]) + 0.009, lift_z],
        [float(tcp_final[0]), float(tcp_final[1]), lift_z],
    ]
    for wp in route:
        if not d.move_linear_current("right", wp, max_step_m=0.005, duration_s=1.0):
            return False, "dual_audio_right_transit_failed"
    _ri = d.call(
        "move_to_pose",
        {
            **d.arm_args("right"),
            "x": float(tcp_final[0]),
            "y": float(tcp_final[1]),
            "z": float(tcp_final[2]),
            "keep_orientation": True,
            "duration_s": 1.4,
            "timeout_s": 12.0,
        },
        text="Insert the aligned plug along the measured jack axis.",
    )
    if not d.ok(_ri):
        return False, "dual_audio_right_insert_failed"
    return True, ""


# --------------------------------------------------------------------------- #
# Independent verifier (simulator state / geometry / contacts only)
# --------------------------------------------------------------------------- #


def _wxyz_to_mat(q: list[float]) -> np.ndarray:
    return quat_to_mat(q)


def _transform_point(pos: list[float], quat: list[float], local: list[float]) -> np.ndarray:
    return np.asarray(pos, dtype=float) + _wxyz_to_mat(quat) @ np.asarray(local, dtype=float)


def VERIFIER(app: Any, task: dict[str, Any], result: Any, init_pose: dict[str, Any] | None) -> dict[str, Any]:
    import mujoco

    eng = app.engine
    checks: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {}
    p_iface = _body_final_pose(eng, "scene_object_01")
    p_plug = _body_final_pose(eng, "scene_object_02")
    seated_ok = False
    if p_iface is not None and p_plug is not None:
        ip = p_iface["position_m"]
        iq = p_iface["quaternion_wxyz"]
        pp = p_plug["position_m"]
        pq = p_plug["quaternion_wxyz"]
        Ri = _wxyz_to_mat(iq)
        Rp = _wxyz_to_mat(pq)
        jack_w = _transform_point(
            ip, iq, [float(_IFACE_LOCAL_JACK[0]), float(_IFACE_LOCAL_JACK[1]), float(_IFACE_JACK_Z_LOCAL)]
        )
        face_y = float(ip[1] + (Ri @ np.array([0.0, _IFACE_FACE_LOCAL_Y, 0.0]))[1])
        back_y = float(ip[1] + (Ri @ np.array([0.0, _IFACE_BACK_LOCAL_Y, 0.0]))[1])
        dir_ins = Ri @ np.array([0.0, 1.0, 0.0])
        dir_ins = dir_ins / max(float(np.linalg.norm(dir_ins)), 1e-9)
        tip_w = _transform_point(
            pp, pq, [float(_PLUG_LOCAL_TIP_END_X), float(_PLUG_LOCAL_TIP_Y), float(_PLUG_LOCAL_TIP_Z)]
        )
        collar_front_w = _transform_point(pp, pq, [-0.05025, _PLUG_LOCAL_TIP_Y, _PLUG_LOCAL_TIP_Z])
        # Transform the real plug points into the interface body frame using
        # the actual simulated pose (inverse rigid transform).
        tip_loc = Ri.T @ (tip_w - np.asarray(ip, dtype=float))
        collar_loc = Ri.T @ (collar_front_w - np.asarray(ip, dtype=float))
        # Real plug tip direction = body local -X.
        tip_axis = Rp @ np.array([-1.0, 0.0, 0.0])
        tip_axis = tip_axis / max(float(np.linalg.norm(tip_axis)), 1e-9)
        axis_dot = float(np.dot(tip_axis, dir_ins))
        # Cavity from the real hollow-interface colliders: x window
        # [0.004375, 0.025375], y [-0.021625, 0.001375], z [0, 0.018].
        lateral_err = math.hypot(float(tip_loc[0]) - _IFACE_JACK_X_LOCAL, float(tip_loc[2]) - _IFACE_JACK_Z_LOCAL)
        depth_in = float(tip_loc[1] - _IFACE_FACE_LOCAL_Y)  # positive inside
        x_ok = abs(float(tip_loc[0]) - _IFACE_JACK_X_LOCAL) <= 0.0075
        z_ok = abs(float(tip_loc[2]) - _IFACE_JACK_Z_LOCAL) <= 0.0075
        y_ok = 0.008 <= depth_in <= 0.024
        axis_ok = axis_dot >= 0.94
        collar_ok = -0.030 <= float(collar_loc[1]) <= -0.014
        seated_ok = bool(x_ok and z_ok and y_ok and axis_ok and collar_ok)
        metrics.update(
            {
                "plug_tip_local_m": [round(float(v), 4) for v in tip_loc],
                "plug_tip_depth_in_jack_m": round(depth_in, 4),
                "plug_tip_lateral_error_m": round(lateral_err, 4),
                "plug_axis_dot_jack_axis": round(axis_dot, 4),
                "plug_collar_front_local_y_m": round(float(collar_loc[1]), 4),
                "jack_m": [round(float(v), 4) for v in jack_w],
                "jack_face_y_m": round(face_y, 4),
                "jack_back_y_m": round(back_y, 4),
            }
        )
        checks.append(
            {
                "id": "dual_audio_plug_seated_in_real_jack",
                "passed": seated_ok,
                "evidence": {
                    "tip_inside_cavity": bool(x_ok and z_ok and y_ok),
                    "depth_in_m": round(depth_in, 4),
                    "lateral_error_m": round(lateral_err, 4),
                    "axis_dot": round(axis_dot, 4),
                    "collar_front_local_y_m": round(float(collar_loc[1]), 4),
                },
            }
        )
    else:
        checks.append(
            {
                "id": "dual_audio_plug_seated_in_real_jack",
                "passed": False,
                "evidence": {"reason": "body_pose_unavailable"},
            }
        )

    # Left hold: real contacts between the left gripper and the interface
    # body colliders, plus bounded holder drift / uprightness.
    contacts = 0
    contact_pairs: list[tuple[str, str]] = []
    try:
        iface_bid = int(mujoco.mj_name2id(eng.model, mujoco.mjtObj.mjOBJ_BODY, "scene_object_01"))
        for i in range(int(eng.data.ncon)):
            ct = eng.data.contact[i]
            b1 = int(eng.model.geom_bodyid[int(ct.geom1)])
            b2 = int(eng.model.geom_bodyid[int(ct.geom2)])
            if iface_bid >= 0 and (b1 == iface_bid or b2 == iface_bid):
                other = b2 if b1 == iface_bid else b1
                nm = mujoco.mj_id2name(eng.model, mujoco.mjtObj.mjOBJ_BODY, other) or ""
                g1 = mujoco.mj_id2name(eng.model, mujoco.mjtObj.mjOBJ_GEOM, int(ct.geom1)) or ""
                g2 = mujoco.mj_id2name(eng.model, mujoco.mjtObj.mjOBJ_GEOM, int(ct.geom2)) or ""
                if "left__gripper" in nm or "left__gripper" in g1 or "left__gripper" in g2:
                    contacts += 1
                    if len(contact_pairs) < 4:
                        contact_pairs.append((nm or g1 or g2, "scene_object_01"))
    except Exception:
        pass
    drift = None
    up_z = None
    if p_iface is not None:
        up = _wxyz_to_mat(p_iface["quaternion_wxyz"]) @ np.array([0.0, 0.0, 1.0])
        up_z = float(up[2])
        if init_pose is not None:
            drift = math.dist(p_iface["position_m"], init_pose["position_m"])
    drift_ok = bool(drift is None or float(drift) <= 0.035)
    upright_ok = bool(up_z is None or up_z >= 0.90)
    hold_ok = bool(contacts >= 1 and drift_ok and upright_ok)
    metrics["left_hold_contact_count"] = contacts
    if drift is not None:
        metrics["interface_drift_m"] = round(float(drift), 4)
    if up_z is not None:
        metrics["interface_up_z"] = round(float(up_z), 3)
    checks.append(
        {
            "id": "dual_audio_left_arm_holds_real_interface",
            "passed": hold_ok,
            "evidence": {
                "left_gripper_interface_contacts": contacts,
                "contact_pairs": contact_pairs,
                "holder_drift_m": None if drift is None else round(float(drift), 4),
                "max_holder_drift_m": 0.035,
                "interface_up_z": None if up_z is None else round(float(up_z), 3),
            },
        }
    )

    # Valid calls / safety / force checks over the executed trajectory.
    calls = _trace_call_records(result)
    tele = _extract_telemetry_values(result)
    valid_calls = 0
    for c in calls:
        r = c.get("result") or {}
        ok = bool(r.get("ok"))
        data = r.get("data") if isinstance(r.get("data"), dict) else {}
        err = r.get("error")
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
    all_calls_valid = bool(calls) and valid_calls == len(calls)
    flim = _force_limit(app, task)
    force_ok = within_force_limit(app, task, tele["peak_force_n"])
    safety_ok = bool(not tele["damage"] and not tele["overload"] and force_ok)
    metrics.update(
        {
            "peak_force_n": tele["peak_force_n"],
            "force_limit_n": flim,
            "valid_calls": valid_calls,
            "total_calls": len(calls),
        }
    )
    checks.append(
        {
            "id": "dual_audio_all_calls_valid",
            "passed": all_calls_valid,
            "evidence": {"valid": valid_calls, "total": len(calls)},
        }
    )
    checks.append(
        {
            "id": "dual_audio_safety_and_force_limits",
            "passed": safety_ok,
            "evidence": {
                "damage": tele["damage"],
                "overload": tele["overload"],
                "force_ok": force_ok,
                "peak_force_n": tele["peak_force_n"],
            },
        }
    )
    ok = bool(seated_ok and hold_ok and all_calls_valid and safety_ok)
    return {"ok": ok, "checks": checks, "metrics": metrics}
