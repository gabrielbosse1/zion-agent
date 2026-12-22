"""Task-specific fix for ``usb_port_matrix_a``.

The scene contains real coloured USB-A (blue) and USB-C (green) cable plugs and
real coloured port labels/tabs in front of a four-port USB matrix panel.  All
old debug grasp beads/marker stems/colour tags are gone.  This module observes
the actual plug housings and the real port labels through model-facing RGB-D
tool results only, physically grasps each plug housing, and seats it in the
matching real port.  The verifier is an independent post-attempt geometry
check using the shared evaluation helper (never policy-private evidence).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from PIL import Image

_UP = np.array([0.0, 0.0, 1.0])
_GRASP_LOCAL_X = 0.008        # actual housing, slightly toward the boot side
_GRASP_Z_OFFSET = 0.010       # gripper plates are tall; keeps palm clear of bench
_GRASP_PITCH_DEG = 120.0
_GRASP_FORCE_N = 10.0
_HALF_HEIGHT = {"usb_a": 0.0055, "usb_c": 0.0045}
_BODY_WIDTH = {"usb_a": 0.017, "usb_c": 0.015}
_BODY_CENTER_LOCAL = np.array([0.004, 0.0, 0.0])
_COLOR_KIND = {"blue": "usb_a", "green": "usb_c", "yellow": "usb_a"}



# --------------------------------------------------------------------------- #
# RGB-D observation helpers (model-facing data only)
# --------------------------------------------------------------------------- #

def _full_cloud(obs: dict[str, Any]) -> tuple[np.ndarray, np.ndarray | None]:
    """Return full-resolution (H,W,3) world points and RGB for one observation.

    Invalid depth pixels are left as NaN so the array always matches the RGB
    image grid.  Uses the raw depth map saved with the model-facing tool result
    (or the compact metric grid as a fallback).
    """
    img = str(obs.get("image_path") or "")
    depth = obs.get("depth") or {}
    if not img:
        return np.zeros((0, 0, 3)), None
    try:
        rgb = np.asarray(Image.open(img).convert("RGB")).astype(float)
    except Exception:
        return np.zeros((0, 0, 3)), None
    H, W = rgb.shape[:2]
    try:
        from zion_agent.mathutil import quat_to_mat
        npy = depth.get("npy_path")
        z = None
        if npy:
            from pathlib import Path
            if Path(str(npy)).is_file():
                z = np.load(str(npy)).astype(float)
                if z.ndim != 2 or z.shape != (H, W):
                    zi = Image.fromarray(z.astype(np.float32), mode="F").resize((W, H), Image.NEAREST)
                    z = np.asarray(zi, dtype=float)
        if z is None:
            from zion_agent.training.dataset_v2 import _depth_point_cloud
            Pg, _, valid = _depth_point_cloud(img, depth)
            rows, cols = Pg.shape[:2]
            rr = np.clip((np.arange(H) * rows) // H, 0, rows - 1)
            cc = np.clip((np.arange(W) * cols) // W, 0, cols - 1)
            P = Pg[rr[:, None], cc[None, :]]
            P = np.where(valid[rr[:, None], cc[None, :]][..., None], P, np.nan)
            return P, rgb
        intr = depth.get("intrinsics") or {}
        pose = depth.get("camera_pose") or {}
        fx = float(intr.get("fx") or 1.0)
        fy = float(intr.get("fy") or 1.0)
        cx = float(intr.get("cx") or W / 2.0)
        cy = float(intr.get("cy") or H / 2.0)
        iw = float(intr.get("width") or W)
        ih = float(intr.get("height") or H)
        sx, sy = W / iw, H / ih
        rr, cc = np.mgrid[0:H, 0:W]
        u = (cc.astype(float) + 0.5) / max(sx, 1e-9)
        v = (rr.astype(float) + 0.5) / max(sy, 1e-9)
        zz = z.astype(float)
        px = (u - cx) * zz / max(fx, 1e-9)
        py = (v - cy) * zz / max(fy, 1e-9)
        p_gl = np.stack([px, -py, -zz], axis=-1)
        R = quat_to_mat(pose.get("quaternion_wxyz") or [1, 0, 0, 0])
        P = p_gl @ R.T + np.asarray(pose.get("position_m") or [0, 0, 0], dtype=float)
        valid = np.isfinite(zz) & (zz > 0.03) & (zz < 3.5) & np.all(np.isfinite(P), axis=-1)
        P = np.where(valid[..., None], P, np.nan)
        return P, rgb
    except Exception:
        return np.zeros((0, 0, 3)), rgb

def _points_from_mask(P: np.ndarray, rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if P.size == 0:
        return np.zeros((0, 3))
    pts = P[mask]
    pts = pts[np.isfinite(pts).all(axis=1)]
    return pts


def _ransac_plane(pts: np.ndarray, *, thresh: float = 0.0012,
                  iters: int = 320) -> tuple[int, np.ndarray, np.ndarray] | None:
    """Fit a mostly-upward plane to observed body-top points (deterministic)."""
    n = len(pts)
    if n < 3:
        return None
    rng = np.random.RandomState(0)
    best: tuple[int, np.ndarray, np.ndarray] | None = None
    for _ in range(int(iters)):
        idx = rng.choice(n, 3, replace=False)
        p0, p1, p2 = pts[idx]
        nrm = np.cross(p1 - p0, p2 - p0)
        ln = float(np.linalg.norm(nrm))
        if ln < 1e-10:
            continue
        nrm = nrm / ln
        if nrm[2] < 0:
            nrm = -nrm
        if nrm[2] < 0.70:
            continue
        d = np.abs((pts - p0) @ nrm)
        inl = d < thresh
        cnt = int(inl.sum())
        if best is None or cnt > best[0]:
            q = pts[inl]
            if len(q) < 3:
                continue
            c = q.mean(axis=0)
            try:
                _, _, vt = np.linalg.svd(q - c)
            except Exception:
                continue
            nr = vt[2]
            if nr[2] < 0:
                nr = -nr
            best = (cnt, nr / max(float(np.linalg.norm(nr)), 1e-9), c)
    return best


def _minrect_axis(xy: np.ndarray) -> tuple[np.ndarray, float, float] | None:
    """Minimum-area XY rectangle axis and spans for a point set."""
    if len(xy) < 6:
        return None
    best: tuple[float, float, float, float] | None = None
    for deg in np.arange(0.0, 180.0, 0.5):
        a = math.radians(float(deg))
        c, s = math.cos(a), math.sin(a)
        u = xy[:, 0] * c + xy[:, 1] * s
        v = -xy[:, 0] * s + xy[:, 1] * c
        su = float(u.max() - u.min())
        sv = float(v.max() - v.min())
        area = su * sv
        if best is None or area < best[0]:
            best = (area, float(deg), su, sv)
    if best is None:
        return None
    _, deg, su, sv = best
    if su >= sv:
        axis = np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg)), 0.0])
    else:
        axis = np.array([-math.sin(math.radians(deg)), math.cos(math.radians(deg)), 0.0])
    return axis, su, sv


def _strict_body_mask(rgb: np.ndarray, color: str) -> np.ndarray:
    R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    if color == "blue":
        return (B > 210) & (R < 85) & (G > 75) & (G < 210)
    if color == "green":
        return (G > 90) & (G > 1.4 * R) & (G > 1.2 * B)
    if color == "yellow":
        return (R > 150) & (G > 110) & (B < 0.5 * np.minimum(R, G))
    return np.zeros(R.shape, dtype=bool)


def _broad_body_mask(rgb: np.ndarray, color: str) -> np.ndarray:
    R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    if color == "blue":
        return (B > 150) & (B > 1.35 * R) & (B > 1.15 * G) & (R < 90)
    if color == "green":
        return (G > 70) & (G > 1.35 * R) & (G > 1.15 * B)
    if color == "yellow":
        return (R > 120) & (G > 90) & (B < 0.55 * np.minimum(R, G))
    return np.zeros(R.shape, dtype=bool)


def _densest_cluster(pts: np.ndarray, radius: float = 0.018) -> np.ndarray:
    if len(pts) == 0:
        return pts
    best: tuple[int, np.ndarray] | None = None
    step = max(1, len(pts) // 60)
    for p in pts[::step]:
        d = np.linalg.norm(pts[:, :2] - p[:2], axis=1)
        sel = pts[d < radius]
        if best is None or len(sel) > best[0]:
            best = (len(sel), sel)
    return best[1] if best is not None else pts


def _detect_plug_in_overhead(obs: dict[str, Any], color: str) -> dict[str, Any] | None:
    """Measure an actual coloured USB plug body pose from overhead RGB-D."""
    P, rgb = _full_cloud(obs)
    if P.size == 0 or rgb is None:
        return None
    kind = _COLOR_KIND.get(color)
    if kind is None:
        return None
    strict = _points_from_mask(P, rgb, _strict_body_mask(rgb, color))
    if len(strict) < 6:
        return None
    # Workspace, near the bench/cradle rather than the high cable anchor.
    keep = ((strict[:, 0] > 0.36) & (strict[:, 0] < 0.505) &
            (strict[:, 1] > -0.35) & (strict[:, 1] < 0.35) &
            (strict[:, 2] > 0.103) & (strict[:, 2] < 0.28))
    strict = strict[keep]
    if len(strict) < 6:
        return None

    if color == "green":
        # Select the low, body-sized horizontal z slice (cable is thin/rising).
        best = None
        zmin, zmax = float(strict[:, 2].min()), float(strict[:, 2].max())
        for z0 in np.arange(zmin, max(zmin + 0.004, zmax - 0.002), 0.002):
            q = strict[(strict[:, 2] >= z0) & (strict[:, 2] < z0 + 0.004)]
            if len(q) < 6:
                continue
            xs = float(q[:, 0].max() - q[:, 0].min())
            ys = float(q[:, 1].max() - q[:, 1].min())
            if 0.010 <= xs <= 0.038 and ys >= 0.009:
                score = len(q) * min(xs, ys)
                if best is None or score > best[0]:
                    best = (score, q)
        if best is None:
            return None
        core_pts = _densest_cluster(best[1], 0.015)
        if len(core_pts) < 6:
            core_pts = best[1]
    else:
        core_pts = _densest_cluster(strict, 0.018)
    core_med = np.median(core_pts, axis=0)
    # Solid body-top points near the core, fit the top plane (comes out exact
    # even for the 10 deg hanging tilt of the suspended USB-C plug).
    body_strict = strict[(np.linalg.norm(strict[:, :2] - core_med[:2], axis=1) < 0.022) &
                         (np.abs(strict[:, 2] - core_med[2]) < 0.010)]
    rp = _ransac_plane(body_strict)
    if rp is None:
        return None
    _, normal, plane_c = rp

    broad = _points_from_mask(P, rgb, _broad_body_mask(rgb, color))
    if len(broad) < 6:
        return None
    bkeep = ((broad[:, 0] > 0.36) & (broad[:, 0] < 0.505) &
             (broad[:, 1] > -0.35) & (broad[:, 1] < 0.35) &
             (broad[:, 2] > 0.100) & (broad[:, 2] < 0.28) &
             (np.linalg.norm(broad[:, :2] - core_med[:2], axis=1) < 0.023))
    broad = broad[bkeep]
    if len(broad) < 6:
        return None
    dplane = np.abs((broad - plane_c) @ normal)
    top = broad[dplane < 0.0022]
    if len(top) < 6:
        top = broad[dplane < 0.0032]
    if len(top) < 5:
        return None
    lo = top.min(axis=0)
    hi = top.max(axis=0)
    cx = 0.5 * float(lo[0] + hi[0])
    cy = 0.5 * float(lo[1] + hi[1])
    if abs(float(normal[2])) < 0.3:
        return None
    top_z = float(plane_c[2] - (normal[0] * (cx - plane_c[0]) +
                                normal[1] * (cy - plane_c[1])) / normal[2])
    top_center = np.array([cx, cy, top_z])
    half_h = _HALF_HEIGHT.get(kind, 0.005)
    body_center = top_center - normal * half_h

    # Long axis from the plug+boot+tip silhouette in the overhead depth cloud.
    fg_keep = ((np.linalg.norm(P[..., :2] - np.array([cx, cy]), axis=-1) < 0.026) &
               (P[..., 2] > top_z - 0.008) & (P[..., 2] < top_z + 0.016) &
               np.isfinite(P[..., 2]))
    fg = P[fg_keep]
    if len(fg) < 10:
        return None
    mr = _minrect_axis(fg[:, :2])
    if mr is None:
        return None
    axis, span_u, span_v = mr
    long_span, short_span = max(span_u, span_v), min(span_u, span_v)
    if not (0.025 <= long_span <= 0.075 and 0.008 <= short_span <= 0.032):
        return None
    axis = axis - float(np.dot(axis, normal)) * normal
    if float(np.linalg.norm(axis)) < 1e-6:
        return None
    axis = axis / float(np.linalg.norm(axis))

    # Which end is the nose/tip?  The real steel/white tip is bright low-sat
    # pixels; the boot end is black rubber.
    rgb_ok = np.isfinite(P[..., 0]) & np.isfinite(P[..., 2])
    scores: list[float] = []
    for sgn in (1.0, -1.0):
        nd = sgn * axis
        tip_pred = body_center + nd * 0.017
        sel = (rgb_ok &
               (np.linalg.norm(P[..., :2] - tip_pred[:2], axis=-1) < 0.008) &
               (np.abs(P[..., 2] - tip_pred[2]) < 0.014))
        cols = rgb[sel]
        if len(cols) == 0:
            scores.append(-1.0)
            continue
        bright = cols.mean(axis=-1)
        sat = cols.max(axis=-1) - cols.min(axis=-1)
        white = (bright > 150.0) & (sat < 70.0)
        dark = bright < 75.0
        scores.append(float(np.mean(white) - np.mean(dark)))
    if scores[0] == scores[1]:
        return None
    nose_dir = axis if scores[0] > scores[1] else -axis
    # local +X points toward the boot/back (opposite the nose direction).
    lx = -nose_dir
    lx = lx - float(np.dot(lx, normal)) * normal
    lx = lx / max(float(np.linalg.norm(lx)), 1e-9)
    lz = normal / max(float(np.linalg.norm(normal)), 1e-9)
    ly = np.cross(lz, lx)
    ly = ly / max(float(np.linalg.norm(ly)), 1e-9)
    lx = np.cross(ly, lz)
    lx = lx / max(float(np.linalg.norm(lx)), 1e-9)
    R = np.column_stack([lx, ly, lz])
    body_center = top_center - lz * half_h
    origin = body_center - R @ _BODY_CENTER_LOCAL
    return {
        "color": color, "kind": kind, "R": R, "origin": origin,
        "body_center": body_center, "top_center": top_center,
        "normal": lz, "scores": [round(v, 3) for v in scores],
        "spans": [round(span_u, 4), round(span_v, 4)],
        "top_points": int(len(top)), "strict_points": int(len(body_strict)),
    }


def _panel_points(obs: dict[str, Any] | None, color: str) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    if not obs:
        return None
    P, rgb = _full_cloud(obs)
    if P.size == 0 or rgb is None:
        return None
    R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    if color == "blue":
        mask = (B > 140) & (B > 1.8 * R) & (B > 1.25 * G) & (R < 80)
    elif color == "green":
        mask = (G > 100) & (G > 1.4 * R) & (G > 1.25 * B)
    elif color == "yellow":
        mask = (R > 130) & (G > 105) & (B < 0.45 * np.minimum(R, G))
    elif color == "white":
        bright = (R + G + B) / 3.0
        sat = np.maximum(np.maximum(R, G), B) - np.minimum(np.minimum(R, G), B)
        mask = (bright > 150) & (sat < 35)
    else:
        return None
    pts = _points_from_mask(P, rgb, mask)
    if len(pts) == 0:
        return None
    # Real front-face labels/tabs sit on the panel slab around this workspace;
    # exclude the held plug (further back toward the robot).
    keep = ((pts[:, 0] > 0.495) & (pts[:, 0] < 0.513) &
            (pts[:, 1] > -0.22) & (pts[:, 1] < 0.08) &
            (pts[:, 2] > 0.185) & (pts[:, 2] < 0.230))
    pts = pts[keep]
    if len(pts) < 3:
        return None
    # Keep the largest y-group (one real label+tabs cluster).
    med_y = float(np.median(pts[:, 1]))
    pts = pts[np.abs(pts[:, 1] - med_y) < 0.022]
    return pts, P, rgb


def _detect_port(obs: dict[str, Any], color: str) -> dict[str, Any] | None:
    res = _panel_points(obs, color)
    if res is None:
        return None
    pts, P_full, rgb = res
    if len(pts) < 3:
        return None
    # The flat label patch sits below the tunnel; its midpoint is centred on
    # the real port.  Tabs above/at port centre give the port height.
    low = pts[pts[:, 2] < 0.204]
    high = pts[pts[:, 2] >= 0.204]
    port_y: float | None = None
    if len(low) >= 3:
        ylo, yhi = float(low[:, 1].min()), float(low[:, 1].max())
        port_y = 0.5 * (ylo + yhi)
        z_label = float(np.median(low[:, 2]))
    else:
        ylo = float(pts[:, 1].min())
        yhi = float(pts[:, 1].max())
        port_y = 0.5 * (ylo + yhi)
        z_label = float(np.median(pts[:, 2])) - 0.0125
    # The two real coloured port tabs sit symmetrically at the tunnel height;
    # their outer extremes are unbiased even if the plug/cable partially hides
    # the centre label patch.
    if len(high) >= 4:
        hspan = float(high[:, 1].max() - high[:, 1].min())
        if 0.016 <= hspan <= 0.042:
            port_y = 0.5 * (float(high[:, 1].min()) + float(high[:, 1].max()))
    if port_y is None:
        port_y = 0.5 * (float(pts[:, 1].min()) + float(pts[:, 1].max()))
    if len(high) >= 2:
        port_z = 0.5 * (float(high[:, 2].min()) + float(high[:, 2].max()))
    else:
        port_z = z_label + 0.0125
    x_face = float(np.median(pts[:, 0]))
    # Panel outer face is ~0.0105 m behind the raised label/tab front plane;
    # the seated plug body frame sits 15 mm outside the panel face.
    target_x = x_face - 0.0105
    # Outward panel normal from the observed vertical label plane.
    cam_pos = ((obs.get("depth") or {}).get("camera_pose") or {}).get("position_m")
    n_out = np.array([-1.0, 0.0, 0.0])
    if cam_pos is not None and float(cam_pos[0]) > x_face:
        n_out = np.array([1.0, 0.0, 0.0])
    return {
        "color": color, "normal": n_out,
        "origin": np.array([target_x, port_y, port_z]),
        "label_points": int(len(pts)), "high_points": int(len(high)),
        "x_face": x_face,
    }


def _panel_normal_from_obs(obs: dict[str, Any]) -> np.ndarray:
    pts_all = []
    for color in ("blue", "yellow", "green"):
        res = _panel_points(obs, color)
        if res is not None:
            pts_all.append(res[0])
    if pts_all:
        pts = np.concatenate(pts_all, axis=0)
        if len(pts) >= 5:
            c = pts.mean(axis=0)
            try:
                _, _, vt = np.linalg.svd(pts - c)
                n = vt[2]
                n = n / max(float(np.linalg.norm(n)), 1e-9)
                if abs(float(n[0])) > 0.7:
                    if n[0] > 0:
                        n = -n
                    return np.array([n[0], 0.0, 0.0]) / max(abs(float(n[0])), 1e-9)
            except Exception:
                pass
    return np.array([-1.0, 0.0, 0.0])


# --------------------------------------------------------------------------- #
# Policy
# --------------------------------------------------------------------------- #

def _desired_plug_R(port_normal: np.ndarray) -> np.ndarray:
    x_des = np.asarray(port_normal, dtype=float)
    x_des = x_des / max(float(np.linalg.norm(x_des)), 1e-9)
    up = _UP - float(np.dot(_UP, x_des)) * x_des
    if float(np.linalg.norm(up)) < 0.2:
        up = np.array([0.0, 1.0, 0.0])
    up = up / max(float(np.linalg.norm(up)), 1e-9)
    z_des = up
    y_des = np.cross(z_des, x_des)
    y_des = y_des / max(float(np.linalg.norm(y_des)), 1e-9)
    x_des = np.cross(y_des, z_des)
    x_des = x_des / max(float(np.linalg.norm(x_des)), 1e-9)
    return np.column_stack([x_des, y_des, z_des])


def _grasp_and_insert(d: Any, color: str, plug: dict[str, Any],
                      panel_normal: np.ndarray, port: dict[str, Any] | None,
                      arm: str = "main") -> tuple[bool, str, dict[str, Any]]:
    from zion_agent.training.goals_v2 import TOOL_CONTACT_OFFSET_X_M, _candidate_quat, _move_linear_exact
    from zion_agent.mathutil import mat_to_quat, quat_to_mat

    kind = plug["kind"]
    R_plug = np.asarray(plug["R"], dtype=float)
    origin = np.asarray(plug["origin"], dtype=float)
    R_des = _desired_plug_R(panel_normal)
    R_final = quat_to_mat(_candidate_quat({
        "approach_pitch_deg": _GRASP_PITCH_DEG,
        "approach_yaw_deg": 0.0,
    }))
    D_world = R_des @ R_plug.T
    R_grasp = D_world.T @ R_final
    grasp_pt = (np.asarray(plug["body_center"], dtype=float)
                + R_plug @ np.array([_GRASP_LOCAL_X - 0.004, 0.0, _GRASP_Z_OFFSET]))
    approach_g = R_grasp[:, 0]
    tcp_grasp = grasp_pt + TOOL_CONTACT_OFFSET_X_M * approach_g
    ok_g, det_g = d.grasp_at(
        arm, [float(v) for v in tcp_grasp],
        [{"quaternion": [float(v) for v in mat_to_quat(R_grasp)]}],
        force_n=_GRASP_FORCE_N, expected_width_m=_BODY_WIDTH.get(kind, 0.016),
        hover_dz=0.10, lift_dz=0.0, compensate_offset=False,
        grasp_timeout_s=14.0, hover_duration_s=1.6)
    if not ok_g:
        return False, f"usb_pick_failed:{color}:{det_g.get('stage')}", {}

    # Measured TCP at grasp (closing does not move TCP).
    tp = d.call("get_tcp_pose", d.arm_args(arm),
                text="Read the measured grasp TCP pose before lifting the housing.")
    td = tp.get("data") or {}
    p_g = np.asarray(td.get("position_m") or tcp_grasp, dtype=float)
    q_g = np.asarray(td.get("quaternion_wxyz") or mat_to_quat(R_grasp), dtype=float)
    R_tcp_g = quat_to_mat(q_g)
    # Rigid held transform from the observed actual plug pose.
    v_local = R_tcp_g.T @ (origin - p_g)
    R_rel = R_tcp_g.T @ R_plug

    lift_clear = p_g + np.array([0.0, 0.0, 0.022])
    if not d.move_linear_current(arm, [float(v) for v in lift_clear],
                                 max_step_m=0.004, duration_s=0.7):
        return False, f"usb_lift_failed:{color}", {}

    if port is None:
        # Fallback: re-observe the panel with the plug lifted clear.
        port_obs = d.observe("wrist", depth_grid=(160, 120))
        port = _detect_port(port_obs, color)
    if port is None:
        return False, f"usb_port_not_detected:{color}", {}

    n_out = np.asarray(port["normal"], dtype=float)
    n_out = n_out / max(float(np.linalg.norm(n_out)), 1e-9)
    R_des_port = _desired_plug_R(n_out)
    R_tcp_des = R_des_port @ R_rel.T
    q_des = mat_to_quat(R_tcp_des)
    origin_des = np.asarray(port["origin"], dtype=float)
    p_tcp_des = origin_des - R_tcp_des @ v_local

    # Move up, then transit over the panel to a collision-checked staging pose.
    tp_now = d.call("get_tcp_pose", d.arm_args(arm),
                    text="Read the current TCP pose before aligning the held plug with its port.")
    tnd = tp_now.get("data") or {}
    p_now = np.asarray(tnd.get("position_m") or lift_clear, dtype=float)
    hover = p_tcp_des + n_out * 0.020
    safe_z = float(max(p_tcp_des[2] + 0.032, hover[2] + 0.005))
    if float(p_now[2]) < safe_z - 0.008:
        if not d.move_linear_current(arm, [float(p_now[0]), float(p_now[1]), safe_z],
                                     max_step_m=0.005, duration_s=0.8):
            return False, f"usb_raise_failed:{color}", {}
    high = [float(hover[0]), float(hover[1]), safe_z]
    ok_plan, _ = d.plan_move(
        arm, high, [{"quaternion": [float(v) for v in q_des]}],
        linear=False, duration_s=1.8, timeout_s=22.0)
    if not ok_plan:
        return False, f"usb_transit_unreachable:{color}", {}
    if not _move_linear_exact(d, arm, hover, [float(v) for v in q_des],
                              tol_m=0.0014, max_iter=4, max_step_m=0.003,
                              duration_s=0.7,
                              text="Align the held plug on the observed port axis."):
        return False, f"usb_hover_failed:{color}", {}
    if not _move_linear_exact(d, arm, p_tcp_des, [float(v) for v in q_des],
                              tol_m=0.0022, max_iter=2, max_step_m=0.0012,
                              duration_s=0.9,
                              text="Insert the actual plug housing into the matching real USB port."):
        return False, f"usb_insert_failed:{color}", {}
    if not d.set_gripper(arm, 100.0, duration_s=0.55):
        return False, f"usb_release_failed:{color}", {}
    # Lift the open gripper vertically off the seated plug first; backing out
    # at port height would sweep the wrist past the low cable cradle.
    clear_up = np.array([p_tcp_des[0], p_tcp_des[1], p_tcp_des[2] + 0.060])
    if not d.move_linear_current(arm, [float(v) for v in clear_up],
                                 max_step_m=0.004, duration_s=0.6):
        return False, f"usb_clear_failed:{color}", {}
    retract = clear_up + n_out * 0.045
    if not d.move_linear_current(arm, [float(v) for v in retract],
                                 max_step_m=0.004, duration_s=0.6):
        return False, f"usb_retract_failed:{color}", {}
    d.call("move_ready", d.arm_args(arm),
           text="Return the arm clear of the panel before routing the next cable.")
    info = {
        "color": color, "kind": kind,
        "observed_plug_origin_m": [round(float(v), 4) for v in origin],
        "observed_plug_R_xyz": [[round(float(v), 4) for v in R_plug[:, i]] for i in range(3)],
        "observed_port": {
            "origin_m": [round(float(v), 4) for v in origin_des],
            "normal": [round(float(v), 3) for v in n_out],
            "label_points": int(port.get("label_points", 0)),
            "high_points": int(port.get("high_points", 0)),
        },
        "final_tcp_des_m": [round(float(v), 4) for v in p_tcp_des],
    }
    return True, "", info


def POLICY(d: Any) -> tuple[bool, str]:
    """Route every actual coloured USB plug into its matching real panel port."""
    # Initial workspace observation and actual plug detection from RGB-D.
    obs0 = d.observe("overhead", depth_grid=(160, 120))
    plugs: dict[str, dict[str, Any]] = {}
    for color in ("blue", "green", "yellow"):
        p = _detect_plug_in_overhead(obs0, color)
        if p is not None:
            plugs[color] = p
    if not plugs:
        return False, "no_coloured_usb_plug_detected"
    order = [c for c in ("green", "blue", "yellow") if c in plugs]

    # Observe the real panel labels/tabs/port geometry once while both plugs
    # are still in place (a held plug/cable can occlude a port in the wrist
    # camera later; the panel itself is fixed).
    wobs = d.observe("wrist", depth_grid=(160, 120))
    panel_normal = _panel_normal_from_obs(wobs)
    ports: dict[str, dict[str, Any] | None] = {
        color: _detect_port(wobs, color) for color in order
    }

    routed: list[dict[str, Any]] = []
    for color in order:
        # Fresh overhead observation before each actual grasp.
        obs = d.observe("overhead", depth_grid=(160, 120))
        plug = _detect_plug_in_overhead(obs, color)
        if plug is None:
            d.result.privileged["goal_evidence"] = {
                "initial_plugs": sorted(plugs.keys()),
                "routed": routed,
                "obs_path": obs.get("image_path"),
            }
            return False, f"usb_plug_not_detected:{color}"
        ok, reason, info = _grasp_and_insert(d, color, plug, panel_normal, ports.get(color), arm=d.arm)
        if not ok:
            return False, reason
        routed.append(info)
    if not routed:
        return False, "no_usb_plugs_routed"
    d.result.privileged["goal_evidence"] = {
        "routed_plugs": routed,
        "observed_plug_colors": sorted(plugs.keys()),
    }
    return True, ""


# --------------------------------------------------------------------------- #
# Independent post-attempt verifier (actual final simulator geometry only)
# --------------------------------------------------------------------------- #

def VERIFIER(app: Any, task: dict[str, Any], result: Any,
             init_pose: dict[str, Any] | None) -> dict[str, Any]:
    """Check all actual USB plug bodies are seated/typed/aligned in real ports."""
    from zion_agent.sim.cable_scenarios import evaluate_usb_matrix
    scene = str(task.get("task_id") or "usb_port_matrix_a")
    report = evaluate_usb_matrix(app.engine, scene)
    ok = bool(report.get("ok"))
    plugs = report.get("plugs") or []
    checks = [{
        "id": "all_usb_plugs_seated_in_matching_observed_ports",
        "passed": ok,
        "evidence": {"scene": scene, "plugs": plugs},
    }]
    metrics = {
        "routed_plugs": len(plugs),
        "all_plugs_ok": ok,
        "all_plugs_type_matched": bool(plugs) and all(bool(p.get("type_match")) for p in plugs),
    }
    return {"ok": ok, "checks": checks, "metrics": metrics}
