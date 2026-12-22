"""Task plugin for dual_strip_plug: hold the real power strip and insert the
real US plug vertically into its hollow outlet tunnel.

Policy reads only model-facing tool results (RGB-D observations, state and
telemetry).  The verifier inspects simulator geometry/contacts after the
attempt and does not trust policy-private goal_evidence.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from PIL import Image

from zion_agent.mathutil import mat_to_quat, quat_normalize, quat_to_mat
from zion_agent.training import dataset_v2 as D
from zion_agent.training import goals_v2 as G

PLUGIN_META = {
    "task_id": "dual_strip_plug",
    "uses_removed_debug_markers": False,
    "description": "Observed-geometry dual-arm strip hold + US plug vertical insertion",
}


def _world_points_for_mask(obs: dict[str, Any], mask: np.ndarray) -> np.ndarray:
    """Deproject pixels matching ``mask`` using the model-facing RGB-D capture."""
    try:
        rgb = np.asarray(Image.open(obs["image_path"]).convert("RGB"))
        if mask.shape != rgb.shape[:2]:
            return np.zeros((0, 3), dtype=float)
        rr, cc = np.nonzero(mask)
        if rr.size == 0:
            return np.zeros((0, 3), dtype=float)
        pts = D._pixel_world_points(obs["image_path"], obs["depth"], rr, cc)
        if pts is None or len(pts) == 0:
            P, small, valid = D._depth_point_cloud(obs["image_path"], obs["depth"])
            rows, cols = P.shape[:2]
            H, W = rgb.shape[:2]
            gr = np.clip((rr * rows) // H, 0, rows - 1)
            gc = np.clip((cc * cols) // W, 0, cols - 1)
            sel = valid[gr, gc]
            if not np.any(sel):
                return np.zeros((0, 3), dtype=float)
            cells = np.unique(np.stack([gr[sel], gc[sel]], axis=1), axis=0)
            pts = P[cells[:, 0], cells[:, 1]]
        return np.asarray(pts, dtype=float)
    except Exception:
        return np.zeros((0, 3), dtype=float)


def _all_world_points(obs: dict[str, Any]) -> np.ndarray:
    """Deproject every valid pixel of the model-facing RGB-D capture."""
    try:
        rgb = np.asarray(Image.open(obs["image_path"]).convert("RGB"))
        H, W = rgb.shape[:2]
        rr, cc = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
        pts = D._pixel_world_points(obs["image_path"], obs["depth"], rr.reshape(-1), cc.reshape(-1))
        if pts is not None and len(pts):
            return np.asarray(pts, dtype=float)
    except Exception:
        pass
    P, _, valid = D._depth_point_cloud(obs["image_path"], obs["depth"])
    return P[valid]


def _cluster_xy(points: np.ndarray, link: float, min_points: int = 1) -> list[np.ndarray]:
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
            if float(np.linalg.norm(points[i, :2] - points[j, :2])) <= link:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return [points[idx] for idx in groups.values() if len(idx) >= int(min_points)]


def _select_strip_comp(an: dict[str, Any]) -> dict[str, Any]:
    comps = list(an.get("components") or [])
    best = None
    for c in comps:
        ext = c.get("extent_m") or [0, 0, 0]
        h = float(c.get("height_above_plane_m") or 0.0)
        horiz = float(c.get("max_horizontal_extent_m") or max(ext[0], ext[1]))
        rgbm = c.get("rgb_mean") or [0, 0, 0]
        if not (max(rgbm) < 185 and (max(rgbm) - min(rgbm)) < 75):
            continue
        if 0.24 <= horiz <= 0.55 and 0.020 <= h <= 0.075:
            if best is None or horiz > float(best.get("max_horizontal_extent_m") or 0):
                best = c
    if best is None:
        raise RuntimeError("strip_component_not_found")
    return best


def _select_plug_comp(an: dict[str, Any]) -> dict[str, Any]:
    comps = list(an.get("components") or [])
    cands = []
    for c in comps:
        ext = c.get("extent_m") or [0, 0, 0]
        h = float(c.get("height_above_plane_m") or 0.0)
        horiz = float(c.get("max_horizontal_extent_m") or max(ext[0], ext[1]))
        rgbm = c.get("rgb_mean") or [0, 0, 0]
        if not (max(rgbm) < 95 and (max(rgbm) - min(rgbm)) < 55):
            continue
        if 0.035 <= horiz <= 0.210 and 0.015 <= h <= 0.085 and 8 <= int(c.get("cells", 0)) <= 600:
            mn = max(min(ext[0], ext[1]), 1e-4)
            if horiz / mn <= 4.8:
                cands.append(c)
    if not cands:
        raise RuntimeError("plug_component_not_found")
    cands.sort(key=lambda c: int(c.get("cells", 0)))
    return cands[0]


def _detect_sockets(
    obs: dict[str, Any], plane: float, strip: dict[str, Any], axis: np.ndarray, center_xy: np.ndarray
) -> list[dict[str, Any]]:
    """Find bright socket-face clusters on the observed strip top."""
    rgb = np.asarray(Image.open(obs["image_path"]).convert("RGB"))
    R = rgb[..., 0].astype(float)
    Gc = rgb[..., 1].astype(float)
    B = rgb[..., 2].astype(float)
    bright = (np.minimum(np.minimum(R, Gc), B) > 120.0) & (
        (np.maximum(np.maximum(R, Gc), B) - np.minimum(np.minimum(R, Gc), B)) < 75.0
    )
    pts_all = _world_points_for_mask(obs, bright)
    lo = np.asarray(strip.get("lo_world_m"), dtype=float)
    hi = np.asarray(strip.get("hi_world_m"), dtype=float)
    if len(pts_all) == 0:
        return []
    cross = np.array([-axis[1], axis[0]], dtype=float)
    cross_off = (pts_all[:, :2] - center_xy) @ cross
    keep = (
        (pts_all[:, 0] >= lo[0] - 0.015)
        & (pts_all[:, 0] <= hi[0] + 0.015)
        & (pts_all[:, 1] >= lo[1] - 0.015)
        & (pts_all[:, 1] <= hi[1] + 0.015)
        & (pts_all[:, 2] >= plane + 0.030)
        & (pts_all[:, 2] <= plane + 0.060)
        & (np.abs(cross_off) <= 0.023)
    )
    pts = pts_all[keep]
    clusters = _cluster_xy(pts, 0.0065, min_points=1)
    out: list[dict[str, Any]] = []
    for cl in clusters:
        if len(cl) < 3:
            continue
        ex = float(cl[:, 0].max() - cl[:, 0].min())
        ey = float(cl[:, 1].max() - cl[:, 1].min())
        if ex < 0.012 or ey < 0.012 or max(ex, ey) > 0.060:
            continue
        out.append(
            {
                "center": [float(np.median(cl[:, 0])), float(np.median(cl[:, 1])), float(np.percentile(cl[:, 2], 75))],
                "points": cl,
                "extent": [ex, ey],
                "n": int(len(cl)),
            }
        )
    return out


def _detect_strip(obs: dict[str, Any], an: dict[str, Any], strip: dict[str, Any]) -> dict[str, Any]:
    plane = float(an.get("plane_z_m") or 0.0)
    # Full strip foreground cloud from depth grid (dark/white geometry).
    P, small, valid = D._depth_point_cloud(obs["image_path"], obs["depth"])
    lo = np.asarray(strip.get("lo_world_m"), dtype=float)
    hi = np.asarray(strip.get("hi_world_m"), dtype=float)
    mask = valid & (P[..., 2] > plane + 0.002) & (P[..., 2] < plane + 0.08)
    mask &= (P[..., 0] >= lo[0] - 0.015) & (P[..., 0] <= hi[0] + 0.015)
    mask &= (P[..., 1] >= lo[1] - 0.015) & (P[..., 1] <= hi[1] + 0.015)
    pts = P[mask]
    if len(pts) < 10:
        raise RuntimeError("strip_cloud_unavailable")
    xy = pts[:, :2]
    cov = np.cov((xy - xy.mean(axis=0)).T)
    ev, evec = np.linalg.eigh(cov)
    axis = np.asarray(evec[:, int(np.argmax(ev))], dtype=float)
    axis = axis / max(float(np.linalg.norm(axis)), 1e-9)
    proj = (pts[:, :2] - xy.mean(axis=0)) @ axis
    s_lo, s_hi = float(np.percentile(proj, 1)), float(np.percentile(proj, 99))
    cross = np.array([-axis[1], axis[0]], dtype=float)
    cproj = (xy - xy.mean(axis=0)) @ cross
    c_mid = 0.5 * (float(np.percentile(cproj, 1)) + float(np.percentile(cproj, 99)))
    center_xy = xy.mean(axis=0) + axis * 0.5 * (s_lo + s_hi) + cross * c_mid
    sockets = _detect_sockets(obs, plane, strip, axis, center_xy)
    if len(sockets) < 3:
        raise RuntimeError(f"sockets_not_detected:{len(sockets)}")
    sockets.sort(key=lambda s: float(np.dot(np.asarray(s["center"][:2]) - center_xy, axis)))
    # Determine which end carries the cord from the dark strip extent vs sockets.
    proj_c = [(float(np.dot(np.asarray(s["center"][:2]) - xy.mean(axis=0), axis)), s) for s in sockets]
    proj_c.sort(key=lambda t: t[0])
    d_min = proj_c[0][0] - s_lo
    d_max = s_hi - proj_c[-1][0]
    cord_at_min = d_min >= d_max
    ordered = [t[1] for t in proj_c]
    target = ordered[1] if cord_at_min else ordered[-2]
    target_xy = np.asarray(target["center"][:2], dtype=float)
    target_top_z = float(target["center"][2])
    # Hold the actual strip body near the cord end, away from the insertion
    # outlet and clear of the right arm's insertion workspace.
    hold = ordered[0]
    hxy = np.asarray(hold["center"][:2], dtype=float)
    away = hxy - target_xy
    an = float(np.linalg.norm(away))
    if an > 1e-5:
        away = away / an
    else:
        away = -axis
    hold_xy = hxy + away * 0.030
    return {
        "axis": axis,
        "center_xy": center_xy,
        "sockets": ordered,
        "target_socket": target,
        "target_xy": target_xy,
        "target_top_z": target_top_z,
        "hold_socket": hold,
        "hold_xy": hold_xy,
        "plane": plane,
    }


def _detect_plug(
    obs: dict[str, Any], an: dict[str, Any], plug: dict[str, Any], avoid_xy: list[tuple[float, float]] | None = None
) -> dict[str, Any]:
    plane = float(an.get("plane_z_m") or 0.0)
    pts_all = _all_world_points(obs)
    cxy = np.asarray(plug.get("centroid_world_m", [0.0, 0.0])[:2], dtype=float)
    mask = (pts_all[:, 2] > plane + 0.002) & (pts_all[:, 2] < plane + 0.065)
    mask &= (np.abs(pts_all[:, 0] - cxy[0]) <= 0.105) & (np.abs(pts_all[:, 1] - cxy[1]) <= 0.060)
    for ax, ay in avoid_xy or []:
        mask &= ((pts_all[:, 0] - ax) ** 2 + (pts_all[:, 1] - ay) ** 2) > 0.120**2
    pts = pts_all[mask]
    if len(pts) < 12:
        raise RuntimeError("plug_cloud_unavailable")
    z_top = float(np.percentile(pts[:, 2], 95))
    mean_xy = pts[:, :2].mean(axis=0)
    cov_all = np.cov((pts[:, :2] - mean_xy).T)
    ev_all, evec_all = np.linalg.eigh(cov_all)
    axis_h = np.asarray(evec_all[:, int(np.argmax(ev_all))], dtype=float)
    axis_h = axis_h / max(float(np.linalg.norm(axis_h)), 1e-9)
    # Vertical extent of the cloud indicates whether the plug stands upright
    # (prongs up) or rests flat on its housing.
    z_span = float(np.percentile(pts[:, 2], 98) - np.percentile(pts[:, 2], 2))
    xy_span = float(np.max(np.percentile(pts[:, :2], 98, axis=0) - np.percentile(pts[:, :2], 2, axis=0)))
    high = pts[pts[:, 2] >= z_top - 0.0045]
    if len(high) < 4:
        high = pts[pts[:, 2] >= z_top - 0.007]
    high_xy = high[:, :2]
    high_xy.mean(axis=0)
    all_lo = np.percentile(pts[:, :2], 2, axis=0)
    all_hi = np.percentile(pts[:, :2], 98, axis=0)
    bbox_c = 0.5 * (all_lo + all_hi)
    high_lo = np.percentile(high_xy, 2, axis=0)
    high_hi = np.percentile(high_xy, 98, axis=0)
    high_c_bbox = 0.5 * (high_lo + high_hi)
    flat = z_span < 0.042 and xy_span > 0.075
    if flat:
        prong_dir_h = axis_h if float(np.dot(high_c_bbox - bbox_c, axis_h)) >= 0.0 else -axis_h
        prong_dir = np.array([prong_dir_h[0], prong_dir_h[1], 0.0], dtype=float)
        prong_dir = prong_dir / max(float(np.linalg.norm(prong_dir)), 1e-9)
        local_y = -prong_dir
        local_z = np.array([0.0, 0.0, 1.0], dtype=float)
        local_x = np.cross(local_y, local_z)
        local_x = local_x / max(float(np.linalg.norm(local_x)), 1e-9)
        local_z = np.cross(local_x, local_y)
        local_z = local_z / max(float(np.linalg.norm(local_z)), 1e-9)
        R_obs = np.column_stack([local_x, local_y, local_z])
        high_s = (high_xy - mean_xy) @ prong_dir[:2]
        s_front = float(np.percentile(high_s, 98))
        s_back = float(np.percentile(high_s, 2))
        s_mid = 0.5 * (s_front + s_back)
        lat = (high_xy - mean_xy) @ local_x[:2]
        lat_mid = 0.5 * (float(np.percentile(lat, 2)) + float(np.percentile(lat, 98)))
        base_xy = mean_xy + local_x[:2] * lat_mid
        body_xy = base_xy + prong_dir[:2] * s_mid
        face_xy = base_xy + prong_dir[:2] * s_front
        z_mid = 0.5 * (plane + z_top)
        body_center = np.array([body_xy[0], body_xy[1], z_mid], dtype=float)
        face_center = np.array([face_xy[0], face_xy[1], z_mid], dtype=float)
        return {
            "R_obs": R_obs,
            "prong_dir": prong_dir,
            "local_x": local_x,
            "body_center": body_center,
            "face_center": face_center,
            "z_top": z_top,
            "plane": plane,
            "standing": False,
        }
    # Standing upright branch (prongs up or down): PCA major axis is vertical.
    z_top_hi = float(np.percentile(pts[:, 2], 98))
    high_s = pts[pts[:, 2] >= z_top_hi - 0.010]
    low_s = pts[pts[:, 2] < z_top_hi - 0.010]
    if len(high_s) < 3 or len(low_s) < 6:
        raise RuntimeError("plug_shape_unclear")
    rel_all = pts - pts.mean(axis=0)
    cov3 = np.cov(rel_all.T)
    ev3, evec3 = np.linalg.eigh(cov3)
    axis_long = np.asarray(evec3[:, int(np.argmax(ev3))], dtype=float)
    axis_long = axis_long / max(float(np.linalg.norm(axis_long)), 1e-9)
    hc = high_s.mean(axis=0) - pts.mean(axis=0)
    lc = low_s.mean(axis=0) - pts.mean(axis=0)
    prong_dir = axis_long if float(np.dot(hc - lc, axis_long)) >= 0.0 else -axis_long
    prong_dir = prong_dir / max(float(np.linalg.norm(prong_dir)), 1e-9)
    up = np.array([0.0, 0.0, 1.0], dtype=float)
    if abs(float(np.dot(prong_dir, up))) >= 0.85:
        prong_dir = up if float(np.dot(prong_dir, up)) >= 0.0 else -up
    local_y = -prong_dir
    local_y = local_y / max(float(np.linalg.norm(local_y)), 1e-9)
    ref = np.array([0.0, 0.0, 1.0]) if abs(float(local_y[2])) < 0.8 else np.array([1.0, 0.0, 0.0])
    u = ref - float(np.dot(ref, local_y)) * local_y
    u = u / max(float(np.linalg.norm(u)), 1e-9)
    v = np.cross(local_y, u)
    v = v / max(float(np.linalg.norm(v)), 1e-9)
    local_x = None
    for _set in (high_s, pts):
        if len(_set) < 4:
            continue
        _rel = _set - _set.mean(axis=0)
        _pu = _rel @ u
        _pv = _rel @ v
        _cov = np.cov(np.stack([_pu, _pv], axis=0))
        _ev, _evec = np.linalg.eigh(_cov)
        if float(_ev[int(np.argmax(_ev))]) < 1e-8:
            continue
        _prim = _evec[:, int(np.argmax(_ev))]
        _lx = _prim[0] * u + _prim[1] * v
        _lx = _lx - float(np.dot(_lx, local_y)) * local_y
        if float(np.linalg.norm(_lx)) > 1e-6:
            local_x = _lx / float(np.linalg.norm(_lx))
            break
    if local_x is None:
        local_x = np.array([0.0, 1.0, 0.0], dtype=float)
    if local_x[1] < 0.0 or (abs(local_x[1]) < 1e-6 and local_x[0] < 0.0):
        local_x = -local_x
    local_z = np.cross(local_x, local_y)
    local_z = local_z / max(float(np.linalg.norm(local_z)), 1e-9)
    R_obs = np.column_stack([local_x, local_y, local_z])
    lx = float(np.percentile(low_s[:, 0], 2))
    hx = float(np.percentile(low_s[:, 0], 98))
    ly = float(np.percentile(low_s[:, 1], 2))
    hy = float(np.percentile(low_s[:, 1], 98))
    housing_xy = np.array([0.5 * (lx + hx), 0.5 * (ly + hy)], dtype=float)
    face_front_z = float(np.percentile(low_s[:, 2], 98))
    face_center = np.array([housing_xy[0], housing_xy[1], face_front_z], dtype=float)
    body_center = np.array([housing_xy[0], housing_xy[1], plane + 0.022], dtype=float)
    return {
        "R_obs": R_obs,
        "prong_dir": prong_dir,
        "local_x": local_x,
        "body_center": body_center,
        "face_center": face_center,
        "z_top": z_top_hi,
        "plane": plane,
        "standing": True,
    }


def POLICY(d: Any) -> tuple[bool, str]:
    G._prewarm_dual_reference(d)
    # Lift the right arm straight up first (clear of the low plug on the
    # bench), then move it to a high side staging pose that clears the camera
    # sight lines to the plug.
    rb, _ = d._robot_reference("right")
    if not d.move_relative("right", dz=0.16, duration_s=0.9, timeout_s=10.0):
        return False, "dual_strip_right_lift_failed"
    stage = [round(float(rb[0] + 0.20), 4), round(float(rb[1] + 0.14), 4), 1.18]
    ready = d.call(
        "move_to_pose",
        {"robot": "right", "x": stage[0], "y": stage[1], "z": stage[2], "duration_s": 1.4, "timeout_s": 14.0},
        text="Move the right arm to a high side staging pose clear of the plug observation.",
    )
    if not d.ok(ready):
        return False, "dual_strip_right_ready_failed"
    obs = d.observe("cam_overhead")
    an = obs.get("analysis") or {}
    if not an.get("ok"):
        return False, "overhead_observation_failed"
    try:
        strip_comp = _select_strip_comp(an)
        plug_comp = _select_plug_comp(an)
        strip = _detect_strip(obs, an, strip_comp)
        lb, _ = d._robot_reference("left")
        plug = _detect_plug(obs, an, plug_comp, avoid_xy=[(float(rb[0]), float(rb[1])), (float(lb[0]), float(lb[1]))])
    except Exception as exc:
        return False, f"observation_geometry_failed:{exc}"

    # Left arm: clamp the actual power strip body across its width at an observed
    # socket location away from the insertion outlet.
    plane = float(strip["plane"])
    hold_xy = np.asarray(strip["hold_xy"], dtype=float)
    hold_z = plane + 0.022
    hold_contact = [float(hold_xy[0]), float(hold_xy[1]), float(hold_z)]
    ori_l_cands = [
        {"approach_pitch_deg": 100.0, "approach_yaw_deg": 90.0},
        {"approach_pitch_deg": 110.0, "approach_yaw_deg": 90.0},
        {"approach_pitch_deg": 120.0, "approach_yaw_deg": 90.0},
    ]
    ok_l, det_l = d.grasp_at(
        "left",
        hold_contact,
        ori_l_cands,
        force_n=8.0,
        expected_width_m=0.060,
        hover_dz=0.060,
        lift_dz=0.0,
        compensate_offset=True,
        descend_step_m=0.003,
        grasp_timeout_s=14.0,
        hover_duration_s=1.4,
    )
    if not ok_l:
        return False, f"dual_strip_left_hold_failed:{det_l.get('stage')}"

    # Right arm: grasp the actual US plug housing across its width with the
    # gripper rolled so the final insertion orientation stays inside the
    # wrist joint limits.
    pc = np.asarray(plug["body_center"], dtype=float)
    p_contact = np.array([pc[0], pc[1], pc[2] + 0.006], dtype=float)
    R_obs = np.asarray(plug["R_obs"], dtype=float)
    _a_r = math.radians(-150.0)
    _Xl = np.array([0.0, math.sin(_a_r), math.cos(_a_r)], dtype=float)
    _Yl = np.array([-1.0, 0.0, 0.0], dtype=float)
    _Zl = np.cross(_Xl, _Yl)
    _Zl = _Zl / max(float(np.linalg.norm(_Zl)), 1e-9)
    R_local_g = np.column_stack([_Xl, _Yl, _Zl])
    R_tcp_g_nom = R_obs @ R_local_g
    q_tcp_g_nom = [float(v) for v in quat_normalize([float(v) for v in mat_to_quat(R_tcp_g_nom)])]
    ori_r_cands = [{"quaternion": q_tcp_g_nom}]
    ad_g = np.asarray(R_tcp_g_nom[:, 0], dtype=float)
    tcp_grasp = p_contact + G.TOOL_CONTACT_OFFSET_X_M * ad_g
    ok_r, det_r = d.grasp_at(
        "right",
        [float(v) for v in tcp_grasp],
        ori_r_cands,
        force_n=7.0,
        expected_width_m=0.038,
        hover_dz=0.015,
        lift_dz=0.0,
        compensate_offset=False,
        descend_step_m=0.003,
        grasp_timeout_s=14.0,
        hover_duration_s=1.4,
    )
    if not ok_r:
        return False, f"dual_strip_plug_pick_failed:{det_r.get('stage')}"
    tp = d.call(
        "get_tcp_pose", d.arm_args("right"), text="Read the right TCP pose after grasping the real plug housing."
    )
    td = tp.get("data") or {}
    p_tcp = np.asarray(td.get("position_m") or p_contact, dtype=float)
    q_tcp = np.asarray(td.get("quaternion_wxyz") or G._candidate_quat(ori_r_cands[0]), dtype=float)
    R_tcp = quat_to_mat(q_tcp)
    R_obs = np.asarray(plug["R_obs"], dtype=float)
    R_rel = R_tcp.T @ R_obs
    local_face = R_tcp.T @ (np.asarray(plug["face_center"], dtype=float) - p_tcp)

    # Desired plug frame: prongs straight down (local -Y -> world -Z), blade
    # separation axis (local X) aligned with the observed strip long axis.
    strip_axis = np.asarray(strip["axis"], dtype=float)
    strip_axis = strip_axis / max(float(np.linalg.norm(strip_axis)), 1e-9)
    X_des = np.array([strip_axis[0], strip_axis[1], 0.0], dtype=float)
    X_des = X_des / max(float(np.linalg.norm(X_des)), 1e-9)
    Y_des = np.array([0.0, 0.0, 1.0], dtype=float)
    Z_des = np.cross(X_des, Y_des)
    Z_des = Z_des / max(float(np.linalg.norm(Z_des)), 1e-9)
    R_des = np.column_stack([X_des, Y_des, Z_des])
    R_tcp_des = R_des @ R_rel.T
    q_tcp_des = quat_normalize([float(v) for v in mat_to_quat(R_tcp_des)])

    target_xy = np.asarray(strip["target_xy"], dtype=float)
    socket_top_z = float(strip["target_top_z"])
    face_target = np.array([target_xy[0], target_xy[1], socket_top_z + 0.002], dtype=float)
    p_tcp_des = face_target - R_tcp_des @ local_face
    p_hover = p_tcp_des + np.array([0.0, 0.0, 0.065])

    # Lift the held plug slightly clear of the bench, then reorient/transit to
    # the observed outlet with a collision-checked joint move.
    lift_z = float(p_tcp[2] + 0.010)
    if not d.move_linear_current("right", [float(p_tcp[0]), float(p_tcp[1]), lift_z], max_step_m=0.004, duration_s=1.0):
        return False, "dual_strip_plug_lift_failed"
    ok_plan, _det_plan = d.plan_move(
        "right",
        [float(v) for v in p_hover],
        [{"quaternion": [float(v) for v in q_tcp_des]}],
        linear=False,
        duration_s=1.8,
        timeout_s=24.0,
    )
    if not ok_plan:
        return False, "dual_strip_plug_transit_failed"
    ins_res = d.call(
        "move_linear",
        {
            **d.arm_args("right"),
            "x": float(p_tcp_des[0]),
            "y": float(p_tcp_des[1]),
            "z": float(p_tcp_des[2]),
            "keep_orientation": True,
            "duration_s": 1.5,
            "timeout_s": 12.0,
            "max_step_m": 0.002,
        },
        text="Insert the aligned plug vertically into the observed outlet.",
    )
    if not d.ok(ins_res):
        return False, "dual_strip_plug_insert_failed"
    d.result.privileged["goal_evidence"] = {
        "target_outlet_xy_m": [round(float(v), 4) for v in target_xy],
        "target_socket_top_z_m": round(float(socket_top_z), 4),
        "hold_xy_m": [round(float(v), 4) for v in hold_xy],
        "face_target_m": [round(float(v), 4) for v in face_target],
        "p_tcp_des_m": [round(float(v), 4) for v in p_tcp_des],
    }
    return True, ""


# --------------------------------------------------------------------------- #
# Independent verifier (engine geometry/contacts only after attempt)
# --------------------------------------------------------------------------- #


def _local_geom_info(eng: Any, body: str) -> list[dict[str, Any]]:
    import mujoco

    bid = int(mujoco.mj_name2id(eng.model, mujoco.mjtObj.mjOBJ_BODY, body))
    out: list[dict[str, Any]] = []
    if bid < 0:
        return out
    for gid in range(eng.model.ngeom):
        if int(eng.model.geom_bodyid[gid]) != bid:
            continue
        name = mujoco.mj_id2name(eng.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        out.append(
            {
                "gid": gid,
                "name": name,
                "local_pos": [float(v) for v in eng.model.geom_pos[gid]],
                "local_size": [float(v) for v in eng.model.geom_size[gid]],
                "group": int(eng.model.geom_group[gid]),
                "type": int(eng.model.geom_type[gid]),
            }
        )
    return out


def _point_inside_any_box(local_pt: np.ndarray, boxes: list[dict[str, Any]], pad: float = 0.0) -> bool:
    for g in boxes:
        if g["type"] != 6:  # mjGEOM_BOX
            continue
        p = np.asarray(g["local_pos"], dtype=float)
        s = np.asarray(g["local_size"], dtype=float) + float(pad)
        if np.all(np.abs(local_pt - p) <= s):
            return True
    return False


def VERIFIER(app: Any, task: dict[str, Any], result: Any, init_pose: dict[str, Any] | None) -> dict[str, Any]:
    import mujoco

    from zion_agent.mathutil import quat_to_mat

    eng = app.engine
    checks: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {}

    strip_body = "scene_object_01"
    plug_body = "scene_object_02"
    strip_pose = G._body_final_pose(eng, strip_body)
    plug_pose = G._body_final_pose(eng, plug_body)

    # --- left arm holds the actual strip body -----------------------------
    hold_ok, hold_ev = G._verify_dual_left_hold(app, strip_body, init_pose, max_holder_drift_m=0.055)
    checks.append({"id": "dual_strip_left_arm_holds_actual_strip_body", "passed": bool(hold_ok), "evidence": hold_ev})
    metrics["left_hold_contact_count"] = hold_ev.get("left_gripper_holder_contacts")
    metrics["left_hold_drift_m"] = hold_ev.get("holder_drift_m")

    # --- identify the real hollow outlet from strip geometry --------------
    outlet_ok = False
    outlet_ev: dict[str, Any] = {"reason": "unavailable"}
    if strip_pose is not None and plug_pose is not None:
        Rs = quat_to_mat(strip_pose.get("quaternion_wxyz") or [1, 0, 0, 0])
        ps = np.asarray(strip_pose["position_m"], dtype=float)
        Rp = quat_to_mat(plug_pose.get("quaternion_wxyz") or [1, 0, 0, 0])
        pp = np.asarray(plug_pose["position_m"], dtype=float)
        sgeoms = _local_geom_info(eng, strip_body)
        pgeoms = _local_geom_info(eng, plug_body)
        # Socket indices present in the actual asset geometry.
        sockets: dict[int, dict[str, np.ndarray]] = {}
        for g in sgeoms:
            nm = g["name"]
            for i in range(8):
                if f"slot_{i}_0" in nm or f"slot_{i}_1" in nm or f"socket_face_{i}" in nm:
                    sockets.setdefault(i, {})
                    if f"slot_{i}_0" in nm:
                        sockets[i]["slot0"] = np.asarray(g["local_pos"], dtype=float)
                        sockets[i]["slot0_size"] = np.asarray(g["local_size"], dtype=float)
                    elif f"slot_{i}_1" in nm:
                        sockets[i]["slot1"] = np.asarray(g["local_pos"], dtype=float)
                    elif f"socket_face_{i}" in nm:
                        sockets[i]["face"] = np.asarray(g["local_pos"], dtype=float)
                        sockets[i]["face_size"] = np.asarray(g["local_size"], dtype=float)
        collider_boxes = [g for g in sgeoms if g["group"] == 3]
        hollow = None
        for i, sd in sockets.items():
            if "slot0" not in sd or "slot1" not in sd:
                continue
            cx = 0.5 * (sd["slot0"][0] + sd["slot1"][0])
            cy = float(sd["slot0"][1])
            # Test a point inside the body shell volume under the socket face.
            probe = np.array([cx, cy, 0.022], dtype=float)
            if not _point_inside_any_box(probe, collider_boxes):
                z_surface = 0.0415
                if "face" in sd and "face_size" in sd:
                    z_surface = float(sd["face"][2] + sd["face_size"][2])
                hollow = {
                    "index": i,
                    "local_center": np.array([cx, cy, z_surface], dtype=float),
                    "local_slot_axis": np.array(
                        [sd["slot1"][0] - sd["slot0"][0], sd["slot1"][1] - sd["slot0"][1], 0.0], dtype=float
                    ),
                }
                break
        if hollow is not None:
            lc = hollow["local_center"]
            outlet_w = ps + Rs @ lc
            slot_axis_w = Rs @ hollow["local_slot_axis"]
            slot_axis_w = slot_axis_w / max(float(np.linalg.norm(slot_axis_w)), 1e-9)
            # Plug face front center and prong geometry from actual colliders.
            face_local_center = None
            prong_centers = []
            for g in pgeoms:
                if g["group"] != 3:
                    continue
                nm = g["name"]
                if "plug_face_col" in nm:
                    face_local_center = np.asarray(g["local_pos"], dtype=float)
                elif "prong_0_col" in nm or "prong_1_col" in nm:
                    prong_centers.append(np.asarray(g["local_pos"], dtype=float))
            if face_local_center is not None and len(prong_centers) >= 2:
                # face front plane is the -local-Y side of the face collider.
                face_front_local = face_local_center + np.array([0.0, -0.004, 0.0])
                face_w = pp + Rp @ face_front_local
                prong_mid_local = np.mean(np.asarray(prong_centers, dtype=float), axis=0)
                prong_mid_w = pp + Rp @ prong_mid_local
                prong_tip_local = prong_mid_local + np.array([0.0, -0.010, 0.0])
                prong_tip_w = pp + Rp @ prong_tip_local
                prong_axis_w = Rp @ np.array([0.0, -1.0, 0.0], dtype=float)
                prong_axis_w = prong_axis_w / max(float(np.linalg.norm(prong_axis_w)), 1e-9)
                plug_up_w = Rp @ np.array([0.0, 1.0, 0.0], dtype=float)
                blade_axis_w = Rp @ np.array([1.0, 0.0, 0.0], dtype=float)
                normal_w = Rs @ np.array([0.0, 0.0, 1.0], dtype=float)
                normal_w = normal_w / max(float(np.linalg.norm(normal_w)), 1e-9)
                rel = face_w - outlet_w
                along = float(np.dot(rel, normal_w))
                lateral = float(np.linalg.norm(rel - along * normal_w))
                prong_rel = prong_mid_w - outlet_w
                prong_along = float(np.dot(prong_rel, normal_w))
                prong_lateral = float(np.linalg.norm(prong_rel - prong_along * normal_w))
                tip_rel = prong_tip_w - outlet_w
                tip_along = float(np.dot(tip_rel, normal_w))
                upright_dot = float(np.dot(prong_axis_w, -normal_w))
                up_dot = float(np.dot(plug_up_w, normal_w))
                blade_align = abs(float(np.dot(blade_axis_w, slot_axis_w)))
                # Face should sit at/just above the socket top; prongs descend
                # into the hollow outlet cavity.
                depth_ok = bool(-0.010 <= along <= 0.020)
                lateral_ok = bool(lateral <= 0.012 and prong_lateral <= 0.014)
                upright_ok = bool(upright_dot >= 0.82 and up_dot >= 0.82)
                axis_ok = bool(blade_align >= 0.70)
                tip_ok = bool(-0.032 <= tip_along <= -0.006)
                outlet_ok = bool(depth_ok and lateral_ok and upright_ok and axis_ok and tip_ok)
                metrics.update(
                    {
                        "hollow_outlet_index": int(hollow["index"]),
                        "outlet_origin_m": [round(float(v), 4) for v in outlet_w],
                        "plug_face_m": [round(float(v), 4) for v in face_w],
                        "plug_prong_tip_m": [round(float(v), 4) for v in prong_tip_w],
                        "face_along_normal_m": round(along, 4),
                        "face_lateral_m": round(lateral, 4),
                        "prong_mid_lateral_m": round(prong_lateral, 4),
                        "prong_tip_along_normal_m": round(tip_along, 4),
                        "prong_axis_dot_down": round(upright_dot, 3),
                        "plug_up_dot_up": round(up_dot, 3),
                        "blade_axis_dot_slot_axis": round(blade_align, 3),
                    }
                )
                outlet_ev = {
                    "depth_ok": depth_ok,
                    "lateral_ok": lateral_ok,
                    "upright_ok": upright_ok,
                    "axis_ok": axis_ok,
                    "tip_ok": tip_ok,
                    "hollow_outlet_index": int(hollow["index"]),
                }
            else:
                outlet_ev = {"reason": "plug_collider_geometry_unavailable"}
        else:
            outlet_ev = {"reason": "hollow_outlet_not_found"}
    else:
        outlet_ev = {"reason": "body_pose_unavailable"}
    checks.append(
        {
            "id": "dual_strip_us_plug_seated_vertically_in_hollow_outlet",
            "passed": bool(outlet_ok),
            "evidence": outlet_ev,
        }
    )

    # --- right gripper actually handles the real plug ---------------------
    right_contact = 0
    try:
        pbid = int(mujoco.mj_name2id(eng.model, mujoco.mjtObj.mjOBJ_BODY, plug_body))
        for ci in range(int(eng.data.ncon)):
            ct = eng.data.contact[ci]
            g1, g2 = int(ct.geom1), int(ct.geom2)
            b1 = int(eng.model.geom_bodyid[g1])
            b2 = int(eng.model.geom_bodyid[g2])
            if pbid not in (b1, b2):
                continue
            og = g2 if b1 == pbid else g1
            nm = mujoco.mj_id2name(eng.model, mujoco.mjtObj.mjOBJ_GEOM, og) or ""
            if "right__gripper" in nm:
                right_contact += 1
    except Exception:
        right_contact = 0
    handle_ok = bool(right_contact >= 1)
    checks.append(
        {
            "id": "dual_strip_right_gripper_holds_actual_plug",
            "passed": handle_ok,
            "evidence": {"right_gripper_plug_contacts": right_contact},
        }
    )
    metrics["right_gripper_plug_contact_count"] = right_contact

    ok = bool(hold_ok and outlet_ok and handle_ok)
    return {"ok": ok, "checks": checks, "metrics": metrics}
