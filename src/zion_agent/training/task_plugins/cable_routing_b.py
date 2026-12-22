"""Task plugin for ``cable_routing_b`` (clean scene, marker-free).

The policy observes the real coloured Ethernet plugs on the overhead RGB-D
view and the real coloured port labels / dark hollow port cavities on the
initial wrist RGB-D view.  It grasps each actual plug housing (never a debug
marker or bead), carries it to the matching observed port and inserts it.
The verifier is independent and evaluates the final simulator geometry.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from PIL import Image

from zion_agent.mathutil import approach_quat, mat_to_quat, quat_to_mat
from zion_agent.training.goals_v2 import TOOL_CONTACT_OFFSET_X_M


# --------------------------------------------------------------------------- #
# RGB-D helpers (model-facing observations only)
# --------------------------------------------------------------------------- #

def _world_cloud(obs: dict[str, Any]) -> tuple[np.ndarray, np.ndarray] | None:
    """Return (RGB uint8 HxWx3, world XYZ HxWx3) for one observation."""
    image_path = obs.get("image_path")
    depth_data = obs.get("depth") or {}
    if not image_path or not depth_data:
        return None
    try:
        rgb = np.asarray(Image.open(image_path).convert("RGB"))
    except Exception:
        return None
    H, W = rgb.shape[:2]
    intr = depth_data.get("intrinsics") or {}
    pose = depth_data.get("camera_pose") or {}
    if not intr or not pose:
        return None
    z = None
    npy = depth_data.get("npy_path")
    if npy:
        try:
            arr = np.load(str(npy)).astype(float)
            if arr.ndim == 2 and arr.size:
                if arr.shape != (H, W):
                    z = np.asarray(
                        Image.fromarray(arr.astype(np.float32), mode="F").resize((W, H), Image.NEAREST),
                        dtype=float,
                    )
                else:
                    z = arr
        except Exception:
            z = None
    if z is None:
        grid = depth_data.get("depth_grid") or {}
        rows, cols = int(grid.get("rows") or 0), int(grid.get("cols") or 0)
        vals = grid.get("values") or []
        if rows <= 0 or cols <= 0 or len(vals) != rows:
            return None
        g = np.full((rows, cols), np.nan, dtype=float)
        for r, row in enumerate(vals):
            for c, v in enumerate(row):
                if v is not None:
                    try:
                        g[r, c] = float(v)
                    except Exception:
                        pass
        z = np.asarray(
            Image.fromarray(g.astype(np.float32), mode="F").resize((W, H), Image.NEAREST),
            dtype=float,
        )
    fx, fy = float(intr.get("fx") or 0.0), float(intr.get("fy") or 0.0)
    cx, cy = float(intr.get("cx") or W / 2.0), float(intr.get("cy") or H / 2.0)
    iw, ih = float(intr.get("width") or W), float(intr.get("height") or H)
    if fx <= 0 or fy <= 0:
        return None
    sx, sy = W / iw, H / ih
    uu, vv = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    px = (uu / sx - cx) * z / fx
    py = (vv / sy - cy) * z / fy
    p_gl = np.stack([px, -py, -z], axis=-1)
    R = quat_to_mat(pose.get("quaternion_wxyz") or [1.0, 0.0, 0.0, 0.0])
    P = p_gl @ R.T + np.asarray(pose.get("position_m") or [0.0, 0.0, 0.0], dtype=float)
    valid = np.isfinite(z) & (z > 0.03) & (z < 3.5) & np.all(np.isfinite(P), axis=-1)
    P = np.where(valid[..., None], P, np.nan)
    return rgb, P


def _color_mask(rgb: np.ndarray, color: str) -> np.ndarray:
    R = rgb[..., 0].astype(float)
    G = rgb[..., 1].astype(float)
    B = rgb[..., 2].astype(float)
    if color == "blue":
        return (B > 110) & (B > 1.60 * R) & (B > 1.25 * G)
    if color == "yellow":
        return (R > 115) & (G > 90) & (B < 0.62 * np.minimum(R, G))
    if color == "green":
        return (G > 66) & (G > 1.40 * R) & (G > 1.35 * B)
    if color == "white":
        bright = (R + G + B) / 3.0
        sat = np.maximum(np.maximum(R, G), B) - np.minimum(np.minimum(R, G), B)
        return (bright > 165) & (sat < 45)
    return np.zeros(R.shape, dtype=bool)


def _cluster_y_groups(points: np.ndarray, gap_m: float = 0.020) -> list[np.ndarray]:
    if len(points) == 0:
        return []
    order = np.argsort(points[:, 1])
    p = points[order]
    splits = np.where(np.diff(p[:, 1]) > gap_m)[0]
    return np.split(p, splits + 1)


# --------------------------------------------------------------------------- #
# Port observation (wrist view: real dark cavities + real colour labels)
# --------------------------------------------------------------------------- #

def _observe_ports(d: Any) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    obs = d.observe("wrist", depth_grid=(160, 120))
    cloud = _world_cloud(obs)
    if cloud is None:
        return {}, obs
    rgb, P = cloud
    R = rgb[..., 0].astype(float)
    G = rgb[..., 1].astype(float)
    B = rgb[..., 2].astype(float)
    bright = (R + G + B) / 3.0
    sat = np.maximum(np.maximum(R, G), B) - np.minimum(np.minimum(R, G), B)
    finite = np.all(np.isfinite(P), axis=-1)
    X = P[..., 0]; Y = P[..., 1]; Z = P[..., 2]
    panel_reg = (finite & (X > 0.490) & (X < 0.535) & (Y > -0.30) & (Y < 0.16)
                 & (Z > 0.165) & (Z < 0.250))
    # Dark hollow port cavities.
    dark = panel_reg & (bright < 50.0) & (sat < 60.0)
    dark_pts = P[dark]
    ports: dict[str, dict[str, Any]] = {}
    cavities: list[dict[str, Any]] = []
    if len(dark_pts) >= 20:
        for grp in _cluster_y_groups(dark_pts, gap_m=0.020):
            if len(grp) < 20:
                continue
            ylo, yhi = np.percentile(grp[:, 1], [1, 99])
            zlo, zhi = np.percentile(grp[:, 2], [1, 99])
            wy = float(yhi - ylo)
            hz = float(zhi - zlo)
            if not (0.012 <= wy <= 0.034 and 0.006 <= hz <= 0.022):
                continue
            xface = float(np.percentile(grp[:, 0], 2))
            cavities.append({
                "origin": [xface - 0.014, float(0.5 * (ylo + yhi)), float(0.5 * (zlo + zhi))],
                "normal": [-1.0, 0.0, 0.0],
                "cavity_y": float(0.5 * (ylo + yhi)),
                "cavity_points": int(len(grp)),
                "x_face_m": xface,
            })
    # Real coloured port labels/tabs -> colour -> observed y.
    label_y: dict[str, float] = {}
    label_info: dict[str, Any] = {}
    for color in ("blue", "yellow", "green", "white"):
        mask = _color_mask(rgb, color) & panel_reg & (Z < 0.225) & (X < 0.520)
        pts = P[mask]
        if len(pts) < 6:
            continue
        groups = _cluster_y_groups(pts, gap_m=0.012)
        # Prefer the group with the most points (main label plate; tabs are smaller).
        best = max(groups, key=lambda g: len(g))
        if len(best) < 6:
            continue
        ylo, yhi = np.percentile(best[:, 1], [2, 98])
        label_y[color] = float(0.5 * (ylo + yhi))
        label_info[color] = {"points": int(len(best)), "y_m": label_y[color]}
    for cav in cavities:
        best_col = None
        best_dist = 1e9
        for color, ly in label_y.items():
            dist = abs(ly - cav["cavity_y"])
            if dist < best_dist:
                best_dist = dist
                best_col = color
        if best_col is not None and best_dist <= 0.020 and best_col not in ports:
            ports[best_col] = {**cav, "label_color": best_col, "label_y_m": label_y[best_col]}
    return ports, {"obs": obs, "cavities": cavities, "labels": label_info}


# --------------------------------------------------------------------------- #
# Plug observation (overhead RGB-D: real coloured plug housing, no markers)
# --------------------------------------------------------------------------- #

def _detect_plug_color(rgb: np.ndarray, P: np.ndarray, plane_z: float,
                       color: str) -> dict[str, Any] | None:
    finite = np.all(np.isfinite(P), axis=-1)
    X = P[..., 0]; Y = P[..., 1]; Z = P[..., 2]
    roi = (finite & (X > 0.35) & (X < 0.60) & (np.abs(Y) < 0.35)
           & (Z > plane_z + 0.003) & (Z < plane_z + 0.23))
    mask = roi & _color_mask(rgb, color)
    ys, xs = np.nonzero(mask)
    if len(ys) < 8:
        return None
    pts = P[ys, xs]
    # Cap the neighbour-count work deterministically for large masks.
    if len(pts) > 2500:
        idx = np.linspace(0, len(pts) - 1, 2500).astype(int)
        pts = pts[idx]
    # Find the densest coloured cluster (plug housing) rather than a thin cable run.
    best_cnt = -1
    seed = pts[0]
    for i in range(0, len(pts), 400):
        chunk = pts[i:i + 400]
        d = np.linalg.norm(chunk[:, None, :] - pts[None, :, :], axis=2)
        cnt = (d < 0.022).sum(axis=1)
        j = int(np.argmax(cnt))
        if int(cnt[j]) > best_cnt:
            best_cnt = int(cnt[j])
            seed = pts[i + j]
    core = pts[(np.linalg.norm(pts - seed, axis=1) < 0.022)
               & (np.abs(pts[:, 2] - seed[2]) < 0.015)]
    if len(core) < 4:
        return None
    cen = core.mean(axis=0)
    near = pts[(np.linalg.norm(pts[:, :2] - cen[:2], axis=1) < 0.032)
               & (np.abs(pts[:, 2] - cen[2]) < 0.022)]
    if len(near) < 6:
        near = core
    xy = near[:, :2] - near[:, :2].mean(axis=0)
    ev, evec = np.linalg.eigh(np.cov(xy.T))
    ax = np.asarray(evec[:, int(np.argmax(ev))], dtype=float)
    n_ax = float(np.linalg.norm(ax))
    if n_ax < 1e-6:
        return None
    ax = ax / n_ax
    perp = np.array([-ax[1], ax[0]], dtype=float)
    # Determine the boot side (+X of the plug) from the dark rubber boot band
    # that sits at the +X end of the coloured housing.  Uses the real RGB-D cloud.
    rel_xy = P[..., :2] - cen[:2]
    du = rel_xy @ ax
    dv = rel_xy @ perp
    box = (finite & (np.abs(du) < 0.036) & (np.abs(dv) < 0.011)
           & (np.abs(Z - cen[2]) < 0.018) & (X > 0.35) & (X < 0.60)
           & (np.abs(Y) < 0.35))
    bright = rgb.astype(float).mean(axis=2)
    us = du[box]; bs = bright[box]
    if len(bs) < 6:
        return None
    dp = float((bs[us > 0.015] < 65.0).mean()) if np.any(us > 0.015) else -1.0
    dm = float((bs[us < -0.015] < 65.0).mean()) if np.any(us < -0.015) else -1.0
    if dm > dp:
        ax = -ax
        perp = np.array([-ax[1], ax[0]], dtype=float)
    yaw = math.degrees(math.atan2(float(ax[1]), float(ax[0])))
    # Refine the plug body centre from the full top-view housing footprint
    # (coloured body + tip + latch + dark boot) in the oriented local box.
    u2 = (P[..., :2] - cen[:2]) @ ax
    v2 = (P[..., :2] - cen[:2]) @ perp
    top = (finite & (np.abs(u2) < 0.038) & (np.abs(v2) < 0.014)
           & (Z > cen[2] - 0.006) & (Z < cen[2] + 0.006)
           & (X > 0.35) & (X < 0.60) & (np.abs(Y) < 0.35))
    tp = P[top]
    if len(tp) < 8:
        return None
    cxy = tp[:, :2].mean(axis=0)
    z_top = float(np.median(tp[:, 2]))
    body_center = np.array([cxy[0], cxy[1], z_top - 0.006], dtype=float)
    z_axis = np.array([0.0, 0.0, 1.0], dtype=float)
    x_axis = np.array([ax[0], ax[1], 0.0], dtype=float)
    x_axis = x_axis / max(float(np.linalg.norm(x_axis)), 1e-9)
    y_axis = np.cross(z_axis, x_axis)
    y_axis = y_axis / max(float(np.linalg.norm(y_axis)), 1e-9)
    R_plug = np.column_stack([x_axis, y_axis, z_axis])
    origin = body_center - R_plug @ np.array([0.004, 0.0, 0.0])
    return {
        "color": color,
        "R": R_plug,
        "yaw_deg": yaw,
        "body_center": body_center,
        "origin": origin,
        "plane_z": plane_z,
        "footprint_points": int(len(tp)),
        "density_count": int(best_cnt),
    }


def _observe_plugs(d: Any) -> tuple[dict[str, dict[str, Any]], float]:
    obs = d.observe("overhead", depth_grid=(160, 120))
    cloud = _world_cloud(obs)
    if cloud is None:
        return {}, 0.102
    analysis = obs.get("analysis") or {}
    plane_z = float(analysis.get("plane_z_m") or 0.102)
    rgb, P = cloud
    plugs: dict[str, dict[str, Any]] = {}
    for color in ("blue", "yellow", "green"):
        info = _detect_plug_color(rgb, P, plane_z, color)
        if info is not None:
            plugs[color] = info
    return plugs, plane_z


# --------------------------------------------------------------------------- #
# Grasp / route one plug
# --------------------------------------------------------------------------- #


def _move_linear_closed_loop(d: Any, arm: str, xyz: Any, quat: Any, *,
                             tol_m: float, max_iter: int, max_step_m: float,
                             duration_s: float, text: str) -> bool:
    """Closed-loop linear move with bounded overdrive for the compliant cable load."""
    goal = np.asarray(xyz, dtype=float)
    cmd = goal.copy()
    for it in range(max(int(max_iter), 1)):
        args: dict[str, Any] = {
            **d.arm_args(arm),
            "x": round(float(cmd[0]), 4),
            "y": round(float(cmd[1]), 4),
            "z": round(float(cmd[2]), 4),
            "duration_s": float(duration_s), "timeout_s": 12.0,
            "max_step_m": float(max_step_m),
            "position_tolerance_m": 0.0008, "rotation_tolerance_rad": 0.006,
        }
        if quat is not None:
            args["quaternion"] = [float(v) for v in quat]
        else:
            args["keep_orientation"] = True
        res = d.call("move_linear", args, text=text)
        cur_res = d.call("get_tcp_pose", d.arm_args(arm),
                         text="Measure the actual TCP position for closed-loop placement.")
        cur = np.asarray((cur_res.get("data") or {}).get("position_m") or cmd, dtype=float)
        err = goal - cur
        if not res.get("ok") or (res.get("data") or {}).get("converged") is False:
            return False
        if float(np.linalg.norm(err)) <= float(tol_m):
            return True
        cmd = goal + 1.0 * err
        cmd = np.clip(cmd, goal - 0.035, goal + 0.035)
    return False


def _route_plug(d: Any, plug: dict[str, Any], port: dict[str, Any]) -> tuple[bool, str]:
    arm = d.arm
    color = str(plug["color"])
    R_plug = np.asarray(plug["R"], dtype=float)
    body_c = np.asarray(plug["body_center"], dtype=float)
    plane_z = float(plug["plane_z"])
    # Approach along the plug's long axis with the wrist on the robot side.
    xh = R_plug[:2, 0].copy()
    if xh[0] < 0.0:
        xh = -xh
    yaw = math.degrees(math.atan2(float(xh[1]), float(xh[0])))
    pitch = 120.0
    cand = {"approach_pitch_deg": pitch, "approach_yaw_deg": yaw, "roll_deg": 0.0}
    R_tcp_g = quat_to_mat(approach_quat(pitch, yaw, 0.0))
    approach_g = R_tcp_g[:, 0]
    grasp_pad = body_c + R_plug @ np.array([0.016, 0.0, 0.006])
    tcp_grasp = grasp_pad + TOOL_CONTACT_OFFSET_X_M * approach_g
    ok_g, det = d.grasp_at(
        arm, [float(v) for v in tcp_grasp], [cand],
        force_n=11.0, expected_width_m=0.016,
        hover_dz=0.115, lift_dz=0.0, compensate_offset=False,
        grasp_timeout_s=20.0, hover_duration_s=2.2,
    )
    if not ok_g:
        return False, f"route_pick_failed:{color}:{det.get('stage')}"
    # Measure actual post-grasp TCP pose.
    tcp_res = d.call("get_tcp_pose", d.arm_args(arm),
                     text="Read the TCP pose after grasping the observed plug housing.")
    td = tcp_res.get("data") or {}
    p_now = np.asarray(td.get("position_m") or tcp_grasp, dtype=float)
    q_now = np.asarray(td.get("quaternion_wxyz") or mat_to_quat(R_tcp_g), dtype=float)
    R_tcp_now = quat_to_mat(q_now)
    # Lift clear of the table / cables while keeping the grip.
    p_lift = p_now + np.array([0.0, 0.0, 0.022])
    if not d.move_linear_current(arm, [float(v) for v in p_lift],
                                 max_step_m=0.004, duration_s=0.6):
        return False, f"route_clear_lift_failed:{color}"
    # Rigid TCP->plug relation from the observed pre-grasp plug pose and measured TCP pose.
    v_local = R_tcp_now.T @ (body_c - p_now)
    R_rel = R_tcp_now.T @ R_plug
    # Desired final plug orientation: local -X (nose) -> +X world into the panel,
    # local +X (boot) -> -X world, latch/top (+Z) up.
    x_des = np.array([-1.0, 0.0, 0.0])
    z_des = np.array([0.0, 0.0, 1.0])
    y_des = np.cross(z_des, x_des)
    R_des = np.column_stack([x_des, y_des, z_des])
    port_origin = np.asarray(port["origin"], dtype=float) + np.array([0.0, 0.005, 0.002])
    n_t = np.asarray(port.get("normal") or [-1.0, 0.0, 0.0], dtype=float)
    n_t = n_t / max(float(np.linalg.norm(n_t)), 1e-9)
    p_body_local = np.array([0.004, 0.0, 0.0])
    body_des = port_origin + R_des @ p_body_local
    R_tcp_des = R_des @ R_rel.T
    q_des = mat_to_quat(R_tcp_des)
    p_tcp_des = body_des - R_tcp_des @ v_local
    hover = p_tcp_des + n_t * 0.020
    hover[2] += 0.004
    safe_z = float(max(p_tcp_des[2] + 0.032, hover[2] + 0.005))
    # Lift vertically to the clear travel height before horizontal transit.
    if float(p_lift[2]) < safe_z - 0.006:
        if not d.move_linear_current(arm, [float(p_lift[0]), float(p_lift[1]), safe_z],
                                     max_step_m=0.004, duration_s=0.8):
            return False, f"route_lift_failed:{color}"
    tcp_high = d.call("get_tcp_pose", d.arm_args(arm), text="Read the raised TCP pose before moving to the port.")
    tdp = tcp_high.get("data") or {}
    p_hi = np.asarray(tdp.get("position_m") or [p_lift[0], p_lift[1], safe_z], dtype=float)
    high = [float(hover[0]), float(hover[1]), float(max(safe_z, p_hi[2]))]
    ok_h, _ = d.plan_move(arm, high, [{"quaternion": [float(v) for v in q_des]}],
                          linear=False, duration_s=1.8, timeout_s=22.0)
    if not ok_h:
        return False, f"route_transit_unreachable:{color}"
    if not _move_linear_closed_loop(d, arm, hover, [float(v) for v in q_des],
                                    tol_m=0.0040, max_iter=2, max_step_m=0.003,
                                    duration_s=0.7,
                                    text="Descend to the observed port entrance with closed-loop alignment."):
        return False, f"route_hover_failed:{color}"
    if not _move_linear_closed_loop(d, arm, p_tcp_des, [float(v) for v in q_des],
                                    tol_m=0.0090, max_iter=2, max_step_m=0.0015,
                                    duration_s=0.9,
                                    text="Insert the plug into the matching observed port."):
        return False, f"route_insert_failed:{color}"
    if not d.set_gripper(arm, 100.0, duration_s=0.55):
        return False, f"route_release_failed:{color}"
    rel_res = d.call("get_tcp_pose", d.arm_args(arm),
                     text="Read the actual TCP pose before retracting clear of the port.")
    rd = rel_res.get("data") or {}
    p_rel = np.asarray(rd.get("position_m") or p_tcp_des, dtype=float)
    # Retract vertically first so the open fingers lift clear of the port ledge / cradle.
    if not d.move_linear_current(arm, [float(p_rel[0]), float(p_rel[1]), float(p_rel[2] + 0.070)],
                                 max_step_m=0.004, duration_s=0.6):
        return False, f"route_retract_failed:{color}"
    retract = p_rel + n_t * 0.045
    if not d.move_linear_current(arm, [float(retract[0]), float(retract[1]),
                                       float(p_rel[2] + 0.070)],
                                 max_step_m=0.004, duration_s=0.6):
        return False, f"route_clear_failed:{color}"
    d.call("move_ready", d.arm_args(arm), text="Return the arm clear of the panel before the next cable.")
    return True, ""


# --------------------------------------------------------------------------- #
# Entry points
# --------------------------------------------------------------------------- #

def POLICY(d: Any) -> tuple[bool, str]:
    ports, port_meta = _observe_ports(d)
    if len(ports) < 3:
        return False, "observed_fewer_than_three_labelled_ports"
    routed: list[dict[str, Any]] = []
    processed: set[str] = set()
    for _ in range(3):
        plugs, _plane = _observe_plugs(d)
        pending = {c: p for c, p in plugs.items() if c not in processed and c in ports}
        if not pending:
            break
        # Deterministic order: prefer the plug whose matching port is closest in y
        # (least lateral cable travel), tie-break by colour name.
        color = min(pending, key=lambda c: (abs(float(ports[c]["origin"][1]) - float(pending[c]["body_center"][1])), c))
        plug = pending[color]
        port = ports[color]
        ok, reason = _route_plug(d, plug, port)
        if not ok:
            return False, reason
        processed.add(color)
        routed.append({
            "color": color,
            "port_label_color": port["label_color"],
            "observed_port_origin_m": [round(float(v), 4) for v in port["origin"]],
            "observed_plug_body_center_m": [round(float(v), 4) for v in plug["body_center"]],
        })
    if len(routed) < 3:
        return False, "not_all_cables_routed"
    d.result.privileged["goal_evidence"] = {
        "routed_plugs": routed,
        "observed_port_labels": sorted(ports.keys()),
    }
    return True, ""


def VERIFIER(app: Any, task: dict[str, Any], result: Any,
             init_pose: dict[str, Any] | None) -> dict[str, Any]:
    from zion_agent.sim.cable_scenarios import evaluate_routing
    scene = str(task.get("task_id") or "cable_routing_b")
    report = evaluate_routing(app.engine, scene)
    plugs = report.get("plugs") or []
    all_ok = bool(report.get("ok")) and len(plugs) == 3
    color_match = bool(plugs) and all(
        str(p.get("cable_color")) == str(p.get("target_port_color")) for p in plugs
    )
    seats_ok = bool(all_ok and color_match)
    checks = [
        {
            "id": "all_plugs_seated_in_matching_colour_ports",
            "passed": seats_ok,
            "evidence": {
                "scene": scene,
                "all_ok": all_ok,
                "colour_match": color_match,
                "plugs": plugs,
            },
        }
    ]
    dists = [float(p.get("distance_to_assigned_port_m")) for p in plugs
             if p.get("distance_to_assigned_port_m") is not None]
    dots = [float(p.get("nose_axis_dot_x")) for p in plugs
            if p.get("nose_axis_dot_x") is not None]
    metrics = {
        "routed_plugs": len(plugs),
        "all_plugs_ok": bool(all_ok),
        "max_distance_to_assigned_port_m": round(max(dists), 4) if dists else None,
        "min_nose_axis_dot_x": round(min(dots), 4) if dots else None,
    }
    return {"ok": seats_ok, "checks": checks, "metrics": metrics}
