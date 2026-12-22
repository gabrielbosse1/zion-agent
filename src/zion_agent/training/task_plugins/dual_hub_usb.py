"""Real-geometry policy/verifier for ``dual_hub_usb``.

Left arm clamps the actual USB hub housing on the bench; right arm grasps the
actual USB-C cable at its USB-A plug boot, lifts it clear, re-observes the real
metal USB-C shell from overhead RGB-D, aligns it to the real hub port opening
(resolved from the observed hub pose and the asset's numeric port frame), and
inserts it.  No debug markers, grip beads, target spheres or simulator ground
truth are used by the policy.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from PIL import Image

from zion_agent.assetlib.task_affordances import TARGET_FRAMES
from zion_agent.mathutil import quat_rotate, quat_to_mat
from zion_agent.training.dataset_v2 import select_target
from zion_agent.training.goals_v2 import (
    TOOL_CONTACT_OFFSET_X_M,
    GoalPolicy,
    _body_final_pose,
    _candidate_approach_dir,
    _geom_body_name,
    _geom_world_position,
    _move_linear_exact,
)

# Asset-local geometry constants (from the real library asset meshes).
# Hub top plate / label top surface centre and height above the body frame.
_HUB_TOP_CENTER_LOCAL = (0.0017, 0.00125)
_HUB_TOP_Z_LOCAL = 0.0148
# USB-A boot collider on the real cable (local x centre / half extents).
_BOOT_LOCAL_X = 0.11875
_BOOT_HALF_LEN = 0.007
_BOOT_HALF_H = 0.006
# USB-C metal shell on the real cable (local x centre / half length).
_SHELL_LOCAL_X = -0.13625
_SHELL_HALF_LEN = 0.011
_SHELL_CENTER_Z_LOCAL = 0.005
_SHELL_HALF_H = 0.004
# Distance from the hub body frame origin to the numeric port frame.
_PORT_FRAME_KEY = ("dual_stabilize_hub_insert_usb_cable", "usb_hub_tight_4port")


def _full_cloud(obs: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Deproject a saved full-resolution RGB-D observation (model-facing data)."""
    depth = obs.get("depth") or {}
    npy = str(depth.get("npy_path") or "")
    img = str(obs.get("image_path") or "")
    if not npy or not img:
        return None
    try:
        z = np.load(npy).astype(float)
        rgb = np.asarray(Image.open(img).convert("RGB"))
    except Exception:
        return None
    H, W = rgb.shape[:2]
    intr = depth.get("intrinsics") or {}
    pose = depth.get("camera_pose") or {}
    if not intr or not pose:
        return None
    try:
        if z.shape != (H, W):
            z = np.asarray(Image.fromarray(z.astype(np.float32), mode="F").resize((W, H), Image.NEAREST), dtype=float)
    except Exception:
        return None
    fx = float(intr["fx"])
    fy = float(intr["fy"])
    cx = float(intr["cx"])
    cy = float(intr["cy"])
    iw = float(intr.get("width") or W)
    ih = float(intr.get("height") or H)
    sx, sy = W / iw, H / ih
    uu, vv = np.meshgrid((np.arange(W) + 0.5) / sx, (np.arange(H) + 0.5) / sy)
    zz = np.where(np.isfinite(z) & (z > 0.03) & (z < 3.5), z, np.nan)
    p_gl = np.stack([(uu - cx) * zz / fx, -(vv - cy) * zz / fy, -zz], axis=-1)
    R = quat_to_mat(pose.get("quaternion_wxyz") or [1, 0, 0, 0])
    P = p_gl @ R.T + np.asarray(pose.get("position_m") or [0, 0, 0], dtype=float)
    valid = np.isfinite(zz) & np.all(np.isfinite(P), axis=-1)
    return P, rgb, valid


def _observed_components(obs: dict[str, Any]) -> list[dict[str, Any]]:
    an = obs.get("analysis") or {}
    return list(an.get("components") or []) if an.get("ok") else []


def _select_hub_component(obs: dict[str, Any], task: dict[str, Any]) -> dict[str, Any] | None:
    an = obs.get("analysis") or {}
    if not an.get("ok"):
        return None
    sel = select_target(
        an,
        dict(
            task.get("selector")
            or {"color": "grey", "color_min": 0.22, "max_extent": 0.14, "min_cells": 3, "rank": "largest"}
        ),
    )
    if sel is not None:
        return sel
    # Fallback: compact grey-ish raised component with plausible hub footprint.
    best = None
    for c in an.get("components") or []:
        if int(c.get("cells", 0)) < 8:
            continue
        if float(c.get("max_horizontal_extent_m", 0.0)) > 0.14:
            continue
        if float(c.get("height_above_plane_m", 0.0)) > 0.04 or float(c.get("height_above_plane_m", 0.0)) < 0.004:
            continue
        rgb = c.get("rgb_mean") or [0, 0, 0]
        bright = sum(rgb[:3]) / 3.0
        sat = max(rgb[:3]) - min(rgb[:3])
        if bright < 35 or sat > 80:
            continue
        key = (int(c.get("cells", 0)), -(sat + abs(bright - 85.0)))
        if best is None or key > best[0]:
            best = (key, c)
    return best[1] if best is not None else None


def _hub_top_from_obs(obs: dict[str, Any], task: dict[str, Any]) -> dict[str, Any] | None:
    """Extract the observed hub top footprint centre/top height from one view."""
    sel = _select_hub_component(obs, task)
    cloud = _full_cloud(obs)
    if sel is None or cloud is None:
        return None
    an = obs.get("analysis") or {}
    plane = float(an.get("plane_z_m") or 0.0)
    P, _rgb, valid = cloud
    lo = np.asarray(sel.get("lo_world_m") or [0, 0, plane], dtype=float)
    hi = np.asarray(sel.get("hi_world_m") or [0, 0, plane], dtype=float)
    m = (
        valid
        & (P[..., 0] > lo[0] - 0.025)
        & (P[..., 0] < hi[0] + 0.025)
        & (P[..., 1] > lo[1] - 0.025)
        & (P[..., 1] < hi[1] + 0.025)
        & (P[..., 2] > plane + 0.006)
        & (P[..., 2] < plane + 0.032)
    )
    pts = P[m]
    if len(pts) < 15:
        c = sel.get("bbox_center_m") or sel["centroid_world_m"]
        return {
            "center_xy": [float(c[0]), float(c[1])],
            "top_z": float(sel["hi_world_m"][2]),
            "yaw_deg": float(sel.get("long_axis_yaw_deg") or 0.0),
            "cells": int(sel.get("cells", 0)),
        }
    ztop = float(np.percentile(pts[:, 2], 99.5))
    top = pts[pts[:, 2] > ztop - 0.0022]
    if len(top) < 6:
        top = pts
    yaw = math.radians(float(sel.get("long_axis_yaw_deg") or 0.0))
    ux = np.array([math.cos(yaw), math.sin(yaw)])
    uy = np.array([-math.sin(yaw), math.cos(yaw)])
    px = top[:, :2] @ ux
    py = top[:, :2] @ uy
    c_ux = 0.5 * (float(np.percentile(px, 0.5)) + float(np.percentile(px, 99.5)))
    c_uy = 0.5 * (float(np.percentile(py, 0.5)) + float(np.percentile(py, 99.5)))
    center = c_ux * ux + c_uy * uy
    yaw_mod = math.degrees(yaw) % 180.0
    return {
        "center_xy": [float(center[0]), float(center[1])],
        "top_z": ztop,
        "yaw_deg": float(yaw_mod),
        "cells": int(sel.get("cells", 0)),
    }


def _fuse_hub(obs_by_cam: dict[str, dict[str, Any]], task: dict[str, Any]) -> dict[str, Any] | None:
    entries = []
    for cam in ("cam_overhead", "cam_robot_pov_left", "cam_robot_pov_right"):
        obs = obs_by_cam.get(cam)
        if not obs:
            continue
        e = _hub_top_from_obs(obs, task)
        if e is not None:
            entries.append(e)
    if not entries:
        return None
    # Prefer the most supported views (largest component cell count); still
    # fuse centres/top height with medians for robustness to grid bias.
    entries.sort(key=lambda e: -int(e.get("cells", 0)))
    use = entries[:3]
    cx = float(np.median([e["center_xy"][0] for e in use]))
    cy = float(np.median([e["center_xy"][1] for e in use]))
    top = float(np.median([e["top_z"] for e in use]))
    # median of angles modulo 180 (near 0/180 wrap-safe)
    angs = [math.radians(float(e["yaw_deg"])) for e in use]
    sx = float(np.sum([math.cos(2.0 * a) for a in angs]))
    sy = float(np.sum([math.sin(2.0 * a) for a in angs]))
    yaw = 0.5 * math.atan2(sy, sx)
    yaw_deg = math.degrees(yaw) % 180.0
    return {"center_xy": [cx, cy], "top_z": top, "yaw_deg": float(yaw_deg)}


def _cable_a_end(obs_by_cam: dict[str, dict[str, Any]], hub_xy: list[float]) -> dict[str, Any] | None:
    """Locate the real USB-A plug/boot end of the cable from RGB-D components."""
    per_view = []
    for cam in ("cam_overhead", "cam_robot_pov_right", "cam_corner_close"):
        obs = obs_by_cam.get(cam)
        if not obs:
            continue
        cloud = _full_cloud(obs)
        comps = _observed_components(obs)
        if cloud is None or not comps:
            continue
        an = obs.get("analysis") or {}
        plane = float(an.get("plane_z_m") or 0.0)
        cands = []
        for c in comps:
            if int(c.get("cells", 0)) < 2:
                continue
            h = float(c.get("height_above_plane_m", 0.0))
            ext = float(c.get("max_horizontal_extent_m", 0.0))
            if h < 0.003 or h > 0.030 or ext < 0.008 or ext > 0.085:
                continue
            ctr = c.get("centroid_world_m") or c.get("bbox_center_m")
            dist_hub = math.hypot(float(ctr[0]) - hub_xy[0], float(ctr[1]) - hub_xy[1])
            if dist_hub < 0.14:
                continue
            cands.append((dist_hub, c, ctr))
        if not cands:
            continue
        cands.sort(key=lambda t: -t[0])
        dist_hub, c, ctr = cands[0]
        P, _rgb, valid = cloud
        lo = np.asarray(c.get("lo_world_m") or [0, 0, plane], dtype=float)
        hi = np.asarray(c.get("hi_world_m") or [0, 0, plane], dtype=float)
        m = (
            valid
            & (P[..., 0] > lo[0] - 0.022)
            & (P[..., 0] < hi[0] + 0.022)
            & (P[..., 1] > lo[1] - 0.022)
            & (P[..., 1] < hi[1] + 0.022)
            & (P[..., 2] > plane + 0.003)
            & (P[..., 2] < plane + 0.026)
        )
        pts = P[m]
        if len(pts) < 8:
            continue
        yaw = math.radians(float(c.get("long_axis_yaw_deg") or 0.0))
        u = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        # orient u away from the hub (towards the USB-A outer end)
        if float(np.dot(u[:2], np.asarray(ctr[:2]) - np.asarray(hub_xy))) < 0.0:
            u = -u
        v = np.array([-u[1], u[0], 0.0])
        sx = pts[:, :2] @ u[:2]
        ty = pts[:, :2] @ v[:2]
        s_min = float(np.percentile(sx, 0.5))
        s_max = float(np.percentile(sx, 99.5))
        t_mid = 0.5 * (float(np.percentile(ty, 0.5)) + float(np.percentile(ty, 99.5)))
        # Boot physical centre sits one boot half-length inward from the inner
        # edge of the real USB-A plug assembly; z centre from boot top height.
        s_boot = s_min + _BOOT_HALF_LEN
        boot_xy = s_boot * u[:2] + t_mid * v[:2]
        ztop = float(np.percentile(pts[:, 2], 99.0))
        boot_z = ztop - _BOOT_HALF_H
        per_view.append(
            {
                "cam": cam,
                "boot": [float(boot_xy[0]), float(boot_xy[1]), float(boot_z)],
                "axis": [float(u[0]), float(u[1])],
                "a_center": [float(ctr[0]), float(ctr[1])],
                "cells": int(c.get("cells", 0)),
                "span": float(s_max - s_min),
            }
        )
    if not per_view:
        return None
    per_view.sort(key=lambda e: -int(e.get("cells", 0)))
    use = per_view[:3]
    boot = [float(np.median([e["boot"][i] for e in use])) for i in range(3)]
    ax_x = float(np.median([e["axis"][0] for e in use]))
    ax_y = float(np.median([e["axis"][1] for e in use]))
    ax = np.array([ax_x, ax_y, 0.0])
    n = float(np.linalg.norm(ax))
    if n < 1e-6:
        return None
    ax = ax / n
    a_center = [float(np.median([e["a_center"][0] for e in use])), float(np.median([e["a_center"][1] for e in use]))]
    return {"boot": boot, "axis": [float(ax[0]), float(ax[1])], "a_center": a_center, "views": [e["cam"] for e in use]}


def _fuse_hub_pose(hub_obs: dict[str, Any], cable: dict[str, Any]) -> dict[str, Any]:
    """Resolve the hub body-frame pose and port frame from the observations."""
    c_top = np.array(hub_obs["center_xy"], dtype=float)
    top_z = float(hub_obs["top_z"])
    yaw_deg = float(hub_obs["yaw_deg"])
    # Two orientations share the observed long axis; select the one whose
    # outward port normal faces the observed cable (the real port side).
    cable_xy = np.asarray(cable["a_center"], dtype=float)
    best = None
    for cand_yaw in (yaw_deg, (yaw_deg + 180.0) % 360.0):
        a = math.radians(cand_yaw)
        normal = np.array([math.sin(a), -math.cos(a), 0.0])  # R_yaw * (0,-1,0)
        score = float(np.dot(normal[:2], cable_xy - c_top))
        if best is None or score > best[0]:
            best = (score, cand_yaw)
    yaw_rad = math.radians(best[1])
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    top_center_local = np.array([_HUB_TOP_CENTER_LOCAL[0], _HUB_TOP_CENTER_LOCAL[1], 0.0])
    body_xy = c_top - (R @ top_center_local)[:2]
    body_z = top_z - _HUB_TOP_Z_LOCAL
    body_pos = np.array([body_xy[0], body_xy[1], body_z], dtype=float)
    frame = TARGET_FRAMES.get(_PORT_FRAME_KEY)
    if frame is None:
        # Numeric port offsets for the real usb_hub_tight_4port asset.
        frame = {"pos": [-0.0126, -0.0190, 0.007], "normal": [0, -1, 0]}
    port_local = np.asarray(frame["pos"], dtype=float)
    normal_local = np.asarray(frame["normal"], dtype=float)
    port_pos = body_pos + R @ port_local
    normal = R @ normal_local
    normal = normal / max(float(np.linalg.norm(normal)), 1e-9)
    return {
        "body_pos": [float(v) for v in body_pos],
        "yaw_deg": float(best[1] % 360.0),
        "R": R,
        "port_origin": [float(v) for v in port_pos],
        "port_normal": [float(v) for v in normal],
    }


def _measure_held_shell(obs: dict[str, Any], shell_pred: list[float], axis_hint: list[float]) -> dict[str, Any] | None:
    """Measure the real metal USB-C shell centre/axis from a fresh overhead cloud."""
    cloud = _full_cloud(obs)
    if cloud is None:
        return None
    P, _rgb, valid = cloud
    u = np.array([axis_hint[0], axis_hint[1], 0.0], dtype=float)
    n = float(np.linalg.norm(u[:2]))
    if n < 1e-6:
        return None
    u[:2] /= n
    v = np.array([-u[1], u[0], 0.0])
    pred = np.asarray(shell_pred, dtype=float)
    s0 = float(pred[:2] @ u[:2])
    t0 = float(pred[:2] @ v[:2])
    z0 = float(pred[2])
    sx = P[..., :2] @ u[:2]
    ty = P[..., :2] @ v[:2]
    plane = float((obs.get("analysis") or {}).get("plane_z_m") or 0.0)
    zlo = max(z0 - 0.030, plane + 0.018)
    zhi = max(z0 + 0.050, zlo + 0.020)
    m = (
        valid
        & (sx > s0 - 0.055)
        & (sx < s0 + 0.080)
        & (ty > t0 - 0.045)
        & (ty < t0 + 0.045)
        & (P[..., 2] > zlo)
        & (P[..., 2] < zhi)
    )
    pts = P[m]
    if len(pts) < 12:
        return None
    # Refine the horizontal cable axis from the held cable segment in view.
    xy = pts[:, :2] - np.mean(pts[:, :2], axis=0)
    try:
        _ev, evec = np.linalg.eigh(np.cov(xy.T))
        u2 = evec[:, int(np.argmax(_ev))]
    except Exception:
        u2 = u[:2]
    if float(np.dot(u2, u[:2])) < 0.0:
        u2 = -u2
    if float(np.linalg.norm(u2)) < 0.5:
        u2 = u[:2]
    # Keep the axis close to the observed initial cable axis (reject noise fit).
    if float(np.dot(u2, u[:2])) < 0.85:
        u2 = u[:2]
    u2 = u2 / max(float(np.linalg.norm(u2)), 1e-9)
    ucur = np.array([u2[0], u2[1], 0.0])
    vcur = np.array([-u2[1], u2[0], 0.0])
    s_vals = pts[:, :2] @ u2
    t_vals = pts[:, :2] @ vcur[:2]
    s_tip = float(np.percentile(s_vals, 0.5))
    shell_slice = (s_vals >= s_tip) & (s_vals <= s_tip + 2.0 * _SHELL_HALF_LEN)
    if int(np.sum(shell_slice)) < 4:
        return None
    s_center = s_tip + _SHELL_HALF_LEN
    t_center = float(np.median(t_vals[shell_slice]))
    xy_center = s_center * u2 + t_center * vcur[:2]
    z_top = float(np.percentile(pts[shell_slice, 2], 95.0))
    z_center = z_top - _SHELL_HALF_H
    return {
        "shell": [float(xy_center[0]), float(xy_center[1]), float(z_center)],
        "axis": [float(ucur[0]), float(ucur[1])],
        "points": int(len(pts)),
        "tip_s": s_tip,
    }


def _quat_align_axis(q_now: list[float] | np.ndarray, u_cur: list[float], u_des: list[float]) -> np.ndarray:
    """Quaternion rotating the held cable axis onto the insertion axis (yaw only)."""
    from zion_agent.mathutil import quat_mul, quat_normalize

    a = np.asarray([u_cur[0], u_cur[1], 0.0], dtype=float)
    b = np.asarray([u_des[0], u_des[1], 0.0], dtype=float)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return np.asarray(q_now, dtype=float)
    a = a / na
    b = b / nb
    ang = math.atan2(float(a[0] * b[1] - a[1] * b[0]), max(-1.0, min(1.0, float(a[0] * b[0] + a[1] * b[1]))))
    q_rot = np.array([math.cos(ang / 2.0), 0.0, 0.0, math.sin(ang / 2.0)])
    return quat_normalize(quat_mul(q_rot, quat_normalize(q_now)))


def POLICY(d: GoalPolicy) -> tuple[bool, str]:
    """Observe the real hub/cable, clamp hub, pick cable, align and insert."""
    try:
        for arm in ("left", "right"):
            d._robot_reference(arm)
    except Exception:
        pass

    cams = ("cam_overhead", "cam_robot_pov_left", "cam_robot_pov_right", "cam_corner_close")
    obs_by_cam: dict[str, dict[str, Any]] = {}
    for cam in cams:
        obs = d.observe(cam)
        if obs.get("image_path") and obs.get("depth"):
            obs_by_cam[cam] = obs
    if "cam_overhead" not in obs_by_cam:
        return False, "dual_hub_usb_observation_failed"

    hub_obs = _fuse_hub(obs_by_cam, d.task)
    if hub_obs is None:
        return False, "dual_hub_usb_hub_not_detected"
    cable = _cable_a_end(obs_by_cam, hub_obs["center_xy"])
    if cable is None:
        return False, "dual_hub_usb_cable_not_detected"
    hub_pose = _fuse_hub_pose(hub_obs, cable)

    # --- right arm: pick the real cable at the observed USB-A boot ---
    boot = [float(v) for v in cable["boot"]]
    u_ax = cable["axis"]
    # Close the flat gripper faces across the observed cable width (perpendicular
    # to the measured cable axis), snapped to a reachable wrist yaw.
    v_perp = np.array([-u_ax[1], u_ax[0]], dtype=float)
    yaw_grasp = math.degrees(math.atan2(-v_perp[0], v_perp[1]))
    yaw_grasp = round(yaw_grasp / 15.0) * 15.0
    while yaw_grasp > 180.0:
        yaw_grasp -= 360.0
    while yaw_grasp <= -180.0:
        yaw_grasp += 360.0
    ori = {"approach_pitch_deg": 150.0, "approach_yaw_deg": float(yaw_grasp), "roll_deg": 0.0}
    ok_g, det_g = d.grasp_at(
        "right",
        boot,
        [ori],
        force_n=12.0,
        expected_width_m=0.016,
        hover_dz=0.055,
        lift_dz=0.0,
        compensate_offset=True,
        grasp_timeout_s=10.0,
        hover_duration_s=1.0,
    )
    if not ok_g:
        return False, f"dual_hub_usb_cable_pick_failed:{det_g.get('stage') if isinstance(det_g, dict) else 'unknown'}"
    tp0_res = d.call("get_tcp_pose", d.arm_args("right"), text="Read the right TCP after grasping the real cable boot.")
    if not d.ok(tp0_res):
        return False, "dual_hub_usb_tcp_read_failed"
    p_tcp0 = np.asarray((tp0_res.get("data") or {}).get("position_m") or boot, dtype=float)
    q_tcp0 = np.asarray((tp0_res.get("data") or {}).get("quaternion_wxyz") or [1, 0, 0, 0], dtype=float)

    # Lift the held cable clear and retreat right, away from the shared area.
    lift_pt = [float(p_tcp0[0]), float(p_tcp0[1]), float(p_tcp0[2] + 0.055)]
    if not d.move_linear_current("right", lift_pt, max_step_m=0.004, duration_s=1.2):
        return False, "dual_hub_usb_cable_lift_failed"
    retreat = [float(p_tcp0[0] + 0.050), float(p_tcp0[1] + 0.040), float(p_tcp0[2] + 0.030)]
    if not d.move_linear_current("right", retreat, max_step_m=0.004, duration_s=1.4):
        return False, "dual_hub_usb_cable_retreat_failed"
    tp1_res = d.call("get_tcp_pose", d.arm_args("right"), text="Read the right TCP at the safe cable staging pose.")
    if not d.ok(tp1_res):
        return False, "dual_hub_usb_tcp_read_failed"
    p_tcp1 = np.asarray((tp1_res.get("data") or {}).get("position_m") or retreat, dtype=float)
    q_tcp1 = np.asarray((tp1_res.get("data") or {}).get("quaternion_wxyz") or q_tcp0, dtype=float)

    # Fresh overhead observation of the held real cable; measure its metal shell.
    obs_held = d.observe("cam_overhead")
    if not obs_held.get("image_path") or not obs_held.get("depth"):
        return False, "dual_hub_usb_held_observation_failed"
    # Predict shell pose from the measured boot/axis and TCP translation, then
    # refine it directly from the fresh RGB-D cloud.
    np.asarray(boot[:2], dtype=float)
    shell_rel = np.array([-0.255 * u_ax[0], -0.255 * u_ax[1], -0.001])
    shell0 = np.array([boot[0] + shell_rel[0], boot[1] + shell_rel[1], boot[2] + shell_rel[2]])
    shell_pred = shell0 + (p_tcp1 - p_tcp0)
    shell_obs = _measure_held_shell(obs_held, [float(v) for v in shell_pred], u_ax)
    if shell_obs is None:
        return False, "dual_hub_usb_held_shell_not_detected"
    shell_world = np.asarray(shell_obs["shell"], dtype=float)
    u_cur = shell_obs["axis"]
    # Re-read TCP after the observation so TCP and the measured shell share a
    # stationary pose; the arm is not moving during these read-only calls.
    tp2_res = d.call(
        "get_tcp_pose",
        d.arm_args("right"),
        text="Read the stationary right TCP to relate the observed plug shell to the gripper.",
    )
    if not d.ok(tp2_res):
        return False, "dual_hub_usb_tcp_read_failed"
    p_now = np.asarray((tp2_res.get("data") or {}).get("position_m") or p_tcp1, dtype=float)
    q_now = np.asarray((tp2_res.get("data") or {}).get("quaternion_wxyz") or q_tcp1, dtype=float)
    R_now = quat_to_mat(q_now)
    local_feature = R_now.T @ (shell_world - p_now)

    # --- left arm: clamp the actual hub housing on the bench ---
    cx, cy = [float(v) for v in hub_obs["center_xy"]]
    cz = float(hub_obs["top_z"]) + 0.002
    left_ori = {"approach_pitch_deg": 120.0, "approach_yaw_deg": 0.0, "roll_deg": 0.0}
    adir = np.asarray(_candidate_approach_dir(left_ori), dtype=float)
    left_tcp = [
        cx + TOOL_CONTACT_OFFSET_X_M * float(adir[0]),
        cy + TOOL_CONTACT_OFFSET_X_M * float(adir[1]),
        cz + TOOL_CONTACT_OFFSET_X_M * float(adir[2]),
    ]
    ok_h, det_h = d.grasp_at(
        "left",
        left_tcp,
        [left_ori],
        force_n=4.0,
        expected_width_m=0.094,
        hover_dz=0.050,
        lift_dz=0.0,
        compensate_offset=False,
        grasp_timeout_s=12.0,
        hover_duration_s=1.4,
    )
    if not ok_h:
        return False, f"dual_hub_usb_hub_clamp_failed:{det_h.get('stage') if isinstance(det_h, dict) else 'unknown'}"

    # --- right arm: align to the real hub port and insert ---
    port_origin = np.asarray(hub_pose["port_origin"], dtype=float)
    normal = np.asarray(hub_pose["port_normal"], dtype=float)
    normal = normal / max(float(np.linalg.norm(normal)), 1e-9)
    u_cur3 = [float(u_cur[0]), float(u_cur[1]), 0.0]
    u_des = [float(normal[0]), float(normal[1]), 0.0]
    q_place = _quat_align_axis(q_now, u_cur3, u_des)
    insert_depth = 0.005
    target_shell = port_origin - normal * insert_depth

    # Reorient in place only if the measured cable axis is meaningfully off.
    dot_align = max(
        -1.0,
        min(
            1.0,
            float(
                np.dot(
                    np.asarray(u_cur3[:2]) / max(float(np.linalg.norm(u_cur3[:2])), 1e-9),
                    np.asarray(u_des[:2]) / max(float(np.linalg.norm(u_des[:2])), 1e-9),
                )
            ),
        ),
    )
    angle_deg = math.degrees(math.acos(dot_align))
    q_final = q_now
    if angle_deg > 3.0:
        rot = d.call(
            "move_to_pose",
            {
                **d.arm_args("right"),
                "x": round(float(p_now[0]), 4),
                "y": round(float(p_now[1]), 4),
                "z": round(float(p_now[2]), 4),
                "quaternion": [float(v) for v in q_place],
                "duration_s": 1.4,
                "timeout_s": 18.0,
            },
            text="Align the held real cable axis with the observed hub port normal in place.",
        )
        if not d.ok(rot):
            return False, "dual_hub_usb_plug_rotate_failed"
        q_final = q_place
    R_place = quat_to_mat(q_final)
    tcp_target = target_shell - R_place @ local_feature
    hover = tcp_target + normal * 0.030

    transit_z = max(float(hover[2]) + 0.060, 0.830)
    tp3_res = d.call(
        "get_tcp_pose", d.arm_args("right"), text="Read the held cable TCP before the staged approach to the port."
    )
    p_cur = np.asarray((tp3_res.get("data") or {}).get("position_m") or p_now, dtype=float)
    if float(p_cur[2]) > transit_z + 0.001:
        if not d.move_linear_current(
            "right", [float(p_cur[0]), float(p_cur[1]), float(transit_z)], max_step_m=0.004, duration_s=0.8
        ):
            return False, "dual_hub_usb_transit_lower_failed"
    mid_pt = [0.5 * (float(p_cur[0]) + float(hover[0])), float(hover[1]), float(transit_z)]
    if not d.move_linear_current("right", mid_pt, max_step_m=0.004, duration_s=1.4):
        return False, "dual_hub_usb_transit_mid_failed"
    if not d.move_linear_current(
        "right", [float(hover[0]), float(hover[1]), float(transit_z)], max_step_m=0.004, duration_s=1.2
    ):
        return False, "dual_hub_usb_transit_translate_failed"
    ok_hover = _move_linear_exact(
        d,
        "right",
        hover,
        quat=[float(v) for v in q_final],
        tol_m=0.0010,
        max_iter=2,
        max_step_m=0.003,
        duration_s=1.1,
        text="Descend to the observed port entrance while preserving plug alignment.",
    )
    if not ok_hover:
        return False, "dual_hub_usb_hover_descend_failed"
    ok_ins = _move_linear_exact(
        d,
        "right",
        tcp_target,
        quat=[float(v) for v in q_final],
        tol_m=0.0012,
        max_iter=2,
        max_step_m=0.002,
        duration_s=1.0,
        text="Insert the real USB-C plug shell straight into the observed hub port.",
    )
    if not ok_ins:
        return False, "dual_hub_usb_insert_motion_failed"
    return True, ""


def _hub_contacts(engine: Any, hub_body: str) -> tuple[int, list[tuple[str, str]]]:
    import mujoco

    try:
        bid = int(mujoco.mj_name2id(engine.model, mujoco.mjtObj.mjOBJ_BODY, hub_body))
    except Exception:
        bid = -1
    contacts = 0
    pairs: list[tuple[str, str]] = []
    if bid < 0:
        return 0, pairs
    ncon = int(getattr(engine.data, "ncon", 0))
    for i in range(ncon):
        ct = engine.data.contact[i]
        g1, g2 = int(ct.geom1), int(ct.geom2)
        b1 = int(engine.model.geom_bodyid[g1])
        b2 = int(engine.model.geom_bodyid[g2])
        if b1 == bid:
            other_g, other_b = g2, b2
        elif b2 == bid:
            other_g, other_b = g1, b1
        else:
            continue
        gname = mujoco.mj_id2name(engine.model, mujoco.mjtObj.mjOBJ_GEOM, other_g) or ""
        bname = mujoco.mj_id2name(engine.model, mujoco.mjtObj.mjOBJ_BODY, other_b) or ""
        if "left__gripper" in gname or "left__gripper" in bname:
            contacts += 1
            if len(pairs) < 6:
                pairs.append((gname, hub_body))
    return contacts, pairs


def _robot_cross_contacts(engine: Any) -> int:
    import mujoco

    cnt = 0
    for i in range(int(getattr(engine.data, "ncon", 0))):
        ct = engine.data.contact[i]
        g1, g2 = int(ct.geom1), int(ct.geom2)
        b1 = int(engine.model.geom_bodyid[g1])
        b2 = int(engine.model.geom_bodyid[g2])
        n1 = mujoco.mj_id2name(engine.model, mujoco.mjtObj.mjOBJ_BODY, b1) or ""
        n2 = mujoco.mj_id2name(engine.model, mujoco.mjtObj.mjOBJ_BODY, b2) or ""
        p1l = n1.startswith("left__")
        p1r = n1.startswith("right__")
        p2l = n2.startswith("left__")
        p2r = n2.startswith("right__")
        if (p1l and p2r) or (p1r and p2l):
            cnt += 1
    return cnt


def VERIFIER(app: Any, task: dict[str, Any], result: Any, init_pose: dict[str, Any] | None) -> dict[str, Any]:
    """Independent post-attempt verification using real geometry and engine state."""
    eng = app.engine
    hub_body = str(task.get("target_body") or "scene_object_01")
    hub_pose = _body_final_pose(eng, hub_body)
    cable_body = _geom_body_name(eng, "usb_c_shell_col") or "scene_object_02"
    cable_pose = _body_final_pose(eng, cable_body)
    shell = _geom_world_position(eng, "usb_c_shell_col")
    checks: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {}
    ok_insert = False
    if hub_pose and cable_pose and shell is not None:
        frame = TARGET_FRAMES.get(_PORT_FRAME_KEY) or {"pos": [-0.0126, -0.0190, 0.007], "normal": [0, -1, 0]}
        R_hub = quat_to_mat(hub_pose.get("quaternion_wxyz") or [1, 0, 0, 0])
        port_origin = np.asarray(hub_pose["position_m"], dtype=float) + R_hub @ np.asarray(frame["pos"], dtype=float)
        normal = R_hub @ np.asarray(frame["normal"], dtype=float)
        normal = normal / max(float(np.linalg.norm(normal)), 1e-9)
        rel = np.asarray(shell, dtype=float) - port_origin
        depth = float(-np.dot(rel, normal))
        lateral = float(np.linalg.norm(rel + depth * normal))
        nose = np.asarray(quat_rotate(cable_pose.get("quaternion_wxyz") or [1, 0, 0, 0], [-1.0, 0.0, 0.0]), dtype=float)
        axis_dot = float(np.dot(nose, -normal))
        depth_min, depth_max = 0.0010, 0.0140
        max_lateral = 0.0075
        min_axis_dot = 0.85
        seated = bool(depth_min <= depth <= depth_max and lateral <= max_lateral and axis_dot >= min_axis_dot)
        ok_insert = seated
        metrics.update(
            {
                "shell_center_m": [round(float(v), 4) for v in shell],
                "port_origin_m": [round(float(v), 4) for v in port_origin],
                "port_normal": [round(float(v), 3) for v in normal],
                "insertion_depth_m": round(depth, 4),
                "lateral_error_m": round(lateral, 4),
                "plug_axis_dot_insert_dir": round(axis_dot, 3),
            }
        )
        checks.append(
            {
                "id": "real_usb_c_plug_seated_in_real_hub_port",
                "passed": seated,
                "evidence": {
                    "insertion_depth_m": round(depth, 4),
                    "lateral_error_m": round(lateral, 4),
                    "plug_axis_dot_insert_dir": round(axis_dot, 3),
                    "min_depth_m": depth_min,
                    "max_depth_m": depth_max,
                    "max_lateral_m": max_lateral,
                    "min_axis_dot": min_axis_dot,
                },
            }
        )
    else:
        checks.append(
            {
                "id": "real_usb_c_plug_seated_in_real_hub_port",
                "passed": False,
                "evidence": {
                    "reason": "geometry_unavailable",
                    "hub_pose": hub_pose is not None,
                    "cable_pose": cable_pose is not None,
                    "shell": shell is not None,
                },
            }
        )

    contacts, pairs = _hub_contacts(eng, hub_body)
    final_hub = _body_final_pose(eng, hub_body)
    drift = None
    if final_hub and init_pose:
        drift = math.dist(final_hub["position_m"], init_pose["position_m"])
    max_drift = 0.060
    hold_ok = bool(contacts >= 2 and (drift is None or float(drift) <= max_drift))
    metrics.update(
        {
            "left_hold_contact_count": int(contacts),
            "hub_drift_m": None if drift is None else round(float(drift), 4),
        }
    )
    checks.append(
        {
            "id": "left_gripper_clamps_real_hub_housing_without_drift",
            "passed": hold_ok,
            "evidence": {
                "hub_linear_contacts": int(contacts),
                "contact_pairs": pairs,
                "hub_drift_m": None if drift is None else round(float(drift), 4),
                "max_hub_drift_m": max_drift,
            },
        }
    )
    cross = _robot_cross_contacts(eng)
    checks.append(
        {
            "id": "no_inter_robot_contact",
            "passed": bool(cross == 0),
            "evidence": {"left_right_robot_contacts": int(cross)},
        }
    )
    ok = bool(ok_insert and hold_ok and cross == 0)
    return {"ok": ok, "checks": checks, "metrics": metrics}
