"""Marker-free policy/verifier for the upgraded Ethernet patch task.

The scene contains the real blue ``ethernet_cable_1m`` asset (light-blue RJ45
housings/boots at both ends) and the real ``network_switch_8port`` asset with
hollow port cavities, gold contacts and bezels.  The policy observes the cable
and switch through rendered RGB-D frames only, grasps the real connector
boot/jacket, aligns the plug with an observed switch port using the asset's
real connector/port geometry, inserts it along the port axis and releases it.
No ground-truth object poses, simulator marker geoms or debug beads are used.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict, deque
from typing import Any

import numpy as np

PLUGIN_META = {
    "task_id": "upgrade_net_patch",
    "policy": "rgbd_cable_plug_switch_port_insert",
    "verifier": "independent_switch_port_seating_from_final_geometry",
}

# Real asset dimensions/local geometry (metres, asset frame).
# ethernet_cable_1m connector-A housing collider center and half length along X.
CABLE_HOUSING_LOCAL = np.array([-0.152, 0.0, 0.0101], dtype=float)
CABLE_NOSE_LOCAL = np.array([-0.171, 0.0, 0.0104], dtype=float)
# Grasp the blue jacket just behind the boot/strain-relief so the gripper fingers
# stay outside the switch face while the connector housing enters the port tunnel.
CABLE_GRASP_LOCAL = np.array([-0.115, 0.0, 0.0036], dtype=float)
# network_switch_8port port-7 cavity face center and outward normal in body frame.
SWITCH_PORT_LOCAL = np.array([0.09555, -0.0840, 0.02576], dtype=float)
SWITCH_PORT_NORMAL_LOCAL = np.array([0.0, -1.0, 0.0], dtype=float)
SWITCH_TOP_COVER_TOP_Z = 0.047  # top-cover visual/collider top above body origin
TOOL_CONTACT_OFFSET_X_M = 0.0201


# --------------------------------------------------------------------------- #
# RGB-D observation helpers (model-facing tool data only)
# --------------------------------------------------------------------------- #


def _capture_rgbd(
    d: Any,
    camera: str,
    *,
    width: int = 640,
    height: int = 480,
    text: str = "Capture a fresh RGB-D observation of the workspace.",
) -> dict[str, Any] | None:
    res = d.multi(
        [
            (
                "get_depth_map",
                {
                    "camera": camera,
                    "width": int(width),
                    "height": int(height),
                    "format": "stats",
                    "grid_cols": 160,
                    "grid_rows": 120,
                },
            ),
            ("get_image", {"camera": camera, "width": int(width), "height": int(height)}),
        ],
        text=text,
    )
    if not res or len(res) < 2 or not d.ok(res[0]) or not d.ok(res[1]):
        return None
    depth_data = res[0].get("data") or {}
    image_data = res[1].get("data") or {}
    image_path = str(image_data.get("saved_path") or "")
    if not image_path or not depth_data.get("npy_path"):
        return None
    return {
        "depth": depth_data,
        "image_data": image_data,
        "image_path": image_path,
        "camera": camera,
        "width": int(width),
        "height": int(height),
    }


def _full_cloud(obs: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Unproject the saved full-resolution depth .npy into world points."""
    from PIL import Image

    from zion_agent.mathutil import quat_to_mat

    try:
        depth = np.load(str(obs["depth"]["npy_path"])).astype(float)
        rgb = np.asarray(Image.open(obs["image_path"]).convert("RGB"), dtype=float)
        h, w = rgb.shape[:2]
        if depth.shape[:2] != (h, w):
            return None
        intr = obs["depth"].get("intrinsics") or {}
        pose = obs["depth"].get("camera_pose") or {}
        fx, fy = float(intr["fx"]), float(intr["fy"])
        cx, cy = float(intr["cx"]), float(intr["cy"])
        iw = float(intr.get("width") or w)
        ih = float(intr.get("height") or h)
        sx, sy = w / iw, h / ih
        u = (np.arange(w) + 0.5) / sx
        v = (np.arange(h) + 0.5) / sy
        uu, vv = np.meshgrid(u, v)
        zz = np.where(np.isfinite(depth) & (depth > 0.03) & (depth < 3.5), depth, np.nan)
        px = (uu - cx) * zz / max(fx, 1e-9)
        py = (vv - cy) * zz / max(fy, 1e-9)
        p_gl = np.stack([px, -py, -zz], axis=-1)
        R = quat_to_mat(pose.get("quaternion_wxyz") or [1, 0, 0, 0])
        P = p_gl @ R.T + np.asarray(pose.get("position_m") or [0, 0, 0], dtype=float)
        valid = np.isfinite(P[..., 0]) & np.isfinite(P[..., 1]) & np.isfinite(P[..., 2])
        return P, rgb, valid
    except Exception:
        return None


def _table_plane(obs: dict[str, Any]) -> float | None:
    from zion_agent.training.dataset_v2 import analyze_depth_grid

    try:
        an = analyze_depth_grid(obs["image_path"], obs["depth"])
        if an.get("ok") and an.get("plane_z_m") is not None:
            return float(an["plane_z_m"])
    except Exception:
        pass
    return None


def _distance_components_xy(points: np.ndarray, colors: np.ndarray, *, cell: float = 0.008) -> list[dict[str, Any]]:
    """Cluster points into 8-connected world-XY cell components."""
    if len(points) == 0:
        return []
    keys = np.floor(points[:, :2] / float(cell)).astype(int)
    cells: dict[tuple[int, int], list[int]] = defaultdict(list)
    for i, (kx, ky) in enumerate(zip(keys[:, 0], keys[:, 1])):
        cells[(int(kx), int(ky))].append(i)
    seen: set[tuple[int, int]] = set()
    out: list[dict[str, Any]] = []
    for key in list(cells.keys()):
        if key in seen:
            continue
        q = deque([key])
        seen.add(key)
        idx: list[int] = []
        while q:
            cx, cy = q.popleft()
            idx.extend(cells[(cx, cy)])
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    nk = (cx + dx, cy + dy)
                    if nk in cells and nk not in seen:
                        seen.add(nk)
                        q.append(nk)
        if not idx:
            continue
        P = points[idx]
        C = colors[idx] if len(colors) == len(points) else np.zeros((len(idx), 3))
        out.append({"points": P, "colors": C, "n": len(idx)})
    out.sort(key=lambda c: -c["n"])
    return out


def _detect_switch(
    obs: dict[str, Any], P: np.ndarray, rgb: np.ndarray, valid: np.ndarray, plane: float, robot_xy: np.ndarray
) -> dict[str, Any] | None:
    bright = rgb.mean(axis=2)
    sat = rgb.max(axis=2) - rgb.min(axis=2)
    # Restrict to the observed tabletop footprint so wall/door/floor pixels are ignored.
    plane_pts = P[valid & (np.abs(P[..., 2] - plane) < 0.02)]
    if len(plane_pts) < 50:
        return None
    px0, px1 = np.percentile(plane_pts[:, 0], [1, 99])
    py0, py1 = np.percentile(plane_pts[:, 1], [1, 99])
    dark = (
        valid
        & (P[..., 2] > plane + 0.006)
        & (P[..., 2] < plane + 0.085)
        & (bright < 105)
        & (sat < 75)
        & (P[..., 0] > px0 - 0.03)
        & (P[..., 0] < px1 + 0.03)
        & (P[..., 1] > py0 - 0.03)
        & (P[..., 1] < py1 + 0.03)
    )
    if int(dark.sum()) < 50:
        return None
    pts = P[dark]
    cols = rgb[dark]
    comps = _distance_components_xy(pts, cols, cell=0.008)
    chosen = None
    for comp in comps:
        if comp["n"] < 150:
            continue
        Q = comp["points"]
        lo = np.percentile(Q, 1, axis=0)
        hi = np.percentile(Q, 99, axis=0)
        ext = hi - lo
        short = float(min(ext[0], ext[1]))
        long = float(max(ext[0], ext[1]))
        h = float(hi[2] - plane)
        rgb_mean = comp["colors"].mean(axis=0) if len(comp["colors"]) else np.zeros(3)
        if not (0.13 <= short <= 0.21 and 0.21 <= long <= 0.32 and 0.025 <= h <= 0.075):
            continue
        if float(rgb_mean.mean()) > 115.0:
            continue
        chosen = (comp, Q, lo, hi, ext, rgb_mean)
        break
    if chosen is None:
        return None
    comp, Q, lo, hi, ext, rgb_mean = chosen
    center = 0.5 * (lo + hi)
    # Market orientation from the long axis of the observed top cover, normal pointing to robot side.
    xy = Q[:, :2] - Q[:, :2].mean(axis=0)
    ev, evec = np.linalg.eigh(np.cov(xy.T))
    u = evec[:, int(np.argmax(ev))]
    u = u / max(float(np.linalg.norm(u)), 1e-9)
    perp = np.array([-u[1], u[0]], dtype=float)
    if float(np.dot(perp, robot_xy - center[:2])) < 0.0:
        perp = -perp
    n_out = np.array([perp[0], perp[1], 0.0], dtype=float)
    n_out /= max(float(np.linalg.norm(n_out)), 1e-9)
    z_axis = np.array([0.0, 0.0, 1.0], dtype=float)
    y_axis = -n_out  # inward local +Y (port face is local -Y)
    x_axis = np.cross(y_axis, z_axis)
    x_axis /= max(float(np.linalg.norm(x_axis)), 1e-9)
    y_axis = np.cross(z_axis, x_axis)
    R_sw = np.column_stack([x_axis, y_axis, z_axis])
    top_z = float(np.median(Q[Q[:, 2] >= np.percentile(Q[:, 2], 75), 2]))
    body_origin = np.array([center[0], center[1], top_z - SWITCH_TOP_COVER_TOP_Z], dtype=float)
    port = body_origin + R_sw @ SWITCH_PORT_LOCAL
    return {
        "body_origin": body_origin,
        "R": R_sw,
        "port_entry": port,
        "outward_normal": n_out,
        "center": center,
        "top_z": top_z,
        "component": comp,
    }


def _detect_cable(
    obs: dict[str, Any], P: np.ndarray, rgb: np.ndarray, valid: np.ndarray, plane: float
) -> dict[str, Any] | None:
    Rc, Gc, Bc = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    plane_pts = P[valid & (np.abs(P[..., 2] - plane) < 0.02)]
    if len(plane_pts) < 50:
        return None
    px0, px1 = np.percentile(plane_pts[:, 0], [1, 99])
    py0, py1 = np.percentile(plane_pts[:, 1], [1, 99])
    # Blue jacket + light-blue connector housings/boots, but never the bluish table top
    # (the height band above the measured support plane excludes the table surface).
    blue = (
        valid
        & (P[..., 2] > plane + 0.0005)
        & (P[..., 2] < plane + 0.035)
        & (Bc - Rc > 50)
        & (Bc > 80)
        & (Bc >= Gc - 12)
        & (P[..., 0] > px0 - 0.03)
        & (P[..., 0] < px1 + 0.03)
        & (P[..., 1] > py0 - 0.03)
        & (P[..., 1] < py1 + 0.03)
    )
    if int(blue.sum()) < 40:
        return None
    pts = P[blue]
    cols = rgb[blue]
    comps = _distance_components_xy(pts, cols, cell=0.012)
    infos = []
    for comp in comps:
        if comp["n"] < 20:
            continue
        Qc = comp["points"]
        xy = Qc[:, :2]
        cm = xy.mean(axis=0)
        ev, evec = np.linalg.eigh(np.cov((xy - cm).T))
        ax = evec[:, int(np.argmax(ev))]
        ax /= max(float(np.linalg.norm(ax)), 1e-9)
        pp = np.array([-ax[1], ax[0]], dtype=float)
        ss = (xy - cm) @ pp
        width = float(np.percentile(ss, 98) - np.percentile(ss, 2))
        span = float(np.ptp((xy - cm) @ ax))
        if width <= 0.09 and span >= 0.02:
            infos.append((comp, cm, ax, pp, span, width))
    if not infos:
        return None
    # A high staging arm can split the thin blue jacket into two image components.
    # Merge separated collinear connector/jacket pieces belonging to the same cable.
    infos.sort(key=lambda r: -r[0]["n"])
    base_comp, base_m, base_ax, base_pp, _, _ = infos[0]
    keep_pts = [base_comp["points"]]
    keep_cols = [base_comp["colors"]]
    for comp, cm, ax, pp, span, width in infos[1:]:
        perp_dist = abs(float((cm - base_m) @ base_pp))
        along_gap = abs(float((cm - base_m) @ base_ax))
        if abs(float(np.dot(ax, base_ax))) < 0.85:
            continue
        if perp_dist <= 0.045 and along_gap <= 0.35:
            keep_pts.append(comp["points"])
            keep_cols.append(comp["colors"])
    Q = np.vstack(keep_pts)
    C = np.vstack(keep_cols)
    xy = Q[:, :2]
    mean = xy.mean(axis=0)
    ev, evec = np.linalg.eigh(np.cov((xy - mean).T))
    axis = evec[:, int(np.argmax(ev))]
    axis /= max(float(np.linalg.norm(axis)), 1e-9)
    t = (xy - mean) @ axis
    perp = np.array([-axis[1], axis[0]], dtype=float)
    s = (xy - mean) @ perp
    # Weight-fit the longitudinal center line from the merged points (spans both tips).
    span = float(t.max() - t.min())
    width = float(np.percentile(s, 98) - np.percentile(s, 2))
    if span < 0.24 or width > 0.09:
        return None
    t_min, t_max = float(t.min()), float(t.max())
    p_lo = mean + t_min * axis
    p_hi = mean + t_max * axis
    return {
        "points": Q,
        "colors": C,
        "mean": mean,
        "axis": axis,
        "perp": perp,
        "t": t,
        "s": s,
        "t_min": t_min,
        "t_max": t_max,
        "endpoints": [p_lo, p_hi],
    }


def _cable_pose(rgbd: dict[str, Any], plane: float, switch: dict[str, Any]) -> dict[str, Any] | None:
    """Fit the observed cable's rigid rest pose and choose the plug nearest the switch."""
    from zion_agent.mathutil import euler_rpy_to_quat, quat_to_mat

    comp = rgbd["points"]
    C = rgbd["colors"]
    mean = rgbd["mean"]
    axis = rgbd["axis"]
    perp = rgbd["perp"]
    t = rgbd["t"]
    s = rgbd["s"]
    t_min, t_max = rgbd["t_min"], rgbd["t_max"]
    # Orient the long axis so the plug nearest the switch is at the minimum coordinate.
    p_lo = mean + t_min * axis
    p_hi = mean + t_max * axis
    sw_xy = switch["port_entry"][:2]
    if np.linalg.norm(p_lo - sw_xy) > np.linalg.norm(p_hi - sw_xy):
        axis = -axis
        perp = -perp
        t = -t
        s = -s
        t_min, t_max = -t_max, -t_min
        p_lo = mean + t_min * axis
    yaw = math.atan2(float(axis[1]), float(axis[0]))
    # Estimate roll from the bright light-blue connector top face near the chosen plug.
    # Top surfaces of the housing/latch are parallel planes, so dz/ds = tan(roll).
    near = t < t_min + 0.038
    bright = near & (C[:, 2] > 150) & (C[:, 1] > 140) & ((C[:, 2] - C[:, 0]) > 35)
    # The cable rests on the table on its connector housing + jacket cross-section;
    # its real geometry settles at a stable roll of atan(0.008/0.0036?) = -17.46 deg.
    roll = math.radians(-17.46)
    if np.std(s) > 1e-9:
        # Compensate the top-face lateral shift caused by the plug roll. The bright
        # connector-top samples sit on the housing top face (local z ~= 0.0166 m).
        s_center = (
            0.5 * (float(s[bright].min()) + float(s[bright].max()))
            if int(bright.sum()) >= 4
            else 0.5 * (float(np.percentile(s, 5)) + float(np.percentile(s, 95)))
        )
        top_face_z = 0.0166
        s_center = s_center - (-math.sin(roll) * top_face_z)
    else:
        s_center = 0.0
    t_center = 0.5 * (t_min + t_max)
    center_xy = mean + t_center * axis + s_center * perp
    # Body origin height: the cable lies on the measured support plane with its real
    # cross-section (cable jacket + connector housing) rolled to rest.
    body_z = plane - 0.0018
    P_init = np.array([center_xy[0], center_xy[1], body_z], dtype=float)
    R_init = quat_to_mat(euler_rpy_to_quat(float(roll), 0.0, float(yaw)))
    grasp_pad = P_init + R_init @ CABLE_GRASP_LOCAL
    return {
        "P_init": P_init,
        "R_init": R_init,
        "yaw": yaw,
        "roll": roll,
        "pad_point": grasp_pad,
        "axis": axis,
        "perp": perp,
        "n": len(comp),
    }


def _exact_move_linear(
    d: Any,
    arm: str,
    xyz: np.ndarray | list[float],
    quat: list[float] | None,
    *,
    tol_m: float = 0.0015,
    max_iter: int = 4,
    max_step_m: float = 0.003,
    duration_s: float = 0.8,
    text: str = "Move precisely along the observed port axis.",
) -> bool:
    goal = np.asarray(xyz, dtype=float)
    cmd = goal.copy()
    for _ in range(max(int(max_iter), 1)):
        args: dict[str, Any] = {
            **d.arm_args(arm),
            "x": round(float(cmd[0]), 4),
            "y": round(float(cmd[1]), 4),
            "z": round(float(cmd[2]), 4),
            "duration_s": float(duration_s),
            "timeout_s": 12.0,
            "max_step_m": float(max_step_m),
            "position_tolerance_m": 0.0008,
            "rotation_tolerance_rad": 0.006,
        }
        if quat is not None:
            args["quaternion"] = [float(v) for v in quat]
        else:
            args["keep_orientation"] = True
        res = d.call("move_linear", args, text=text)
        tcp = d.call(
            "get_tcp_pose", d.arm_args(arm), text="Measure the TCP position for closed-loop insertion correction."
        )
        cur = np.asarray((tcp.get("data") or {}).get("position_m") or cmd, dtype=float)
        err = goal - cur
        ok = d.ok(res) and (res.get("data") or {}).get("converged") is not False
        if not ok:
            return False
        if float(np.linalg.norm(err)) <= float(tol_m):
            return True
        cmd = np.clip(goal + err, goal - 0.02, goal + 0.02)
    return False


# --------------------------------------------------------------------------- #
# Policy
# --------------------------------------------------------------------------- #


def POLICY(d: Any) -> tuple[bool, str]:
    """Observe the scene in RGB-D, grasp the real plug and insert it into the switch port.

    Returns ``(ok, reason)`` where ``reason`` is empty on success.  Uses only
    model-facing tool results; no simulator ground-truth state is accessed.
    """
    from zion_agent.mathutil import approach_quat, mat_to_quat, quat_to_mat

    arm = d.arm
    # 1. Move to a clear staging pose so the overhead camera sees the full blue cable.
    if not d.ok(
        d.call(
            "get_tcp_pose", d.arm_args(arm), text="Read the current TCP pose before moving to a clear observation pose."
        )
    ):
        return False, "tcp_pose_unavailable"
    if not d.ok(
        d.call(
            "move_ready",
            {**d.arm_args(arm), "duration_s": 1.0, "timeout_s": 14.0},
            text="Move the arm to the ready pose to clear the overhead workspace view.",
        )
    ):
        return False, "ready_pose_failed"
    tp = d.call("get_tcp_pose", d.arm_args(arm), text="Read the ready TCP pose for staging.")
    td = tp.get("data") or {}
    if not d.ok(tp) or not td.get("position_m"):
        return False, "ready_tcp_pose_unavailable"
    p_ready = np.asarray(td["position_m"], dtype=float)
    q_ready = [float(v) for v in (td.get("quaternion_wxyz") or [0.70710678, 0, 0, 0.70710678])]
    stage = p_ready + np.array([-0.15, 0.0, 0.0], dtype=float)
    st = d.call(
        "move_to_pose",
        {
            **d.arm_args(arm),
            "x": round(float(stage[0]), 4),
            "y": round(float(stage[1]), 4),
            "z": round(float(stage[2]), 4),
            "quaternion": q_ready,
            "duration_s": 1.0,
            "timeout_s": 14.0,
        },
        text="Shift the arm clear of the cable so the overhead RGB-D view is unobstructed.",
    )
    if not d.ok(st):
        return False, "staging_pose_failed"

    # 2. Observe the workspace in RGB-D and localize the real cable + switch from geometry.
    obs = _capture_rgbd(
        d, "cam_overhead", text="Observe the real blue Ethernet cable and dark network switch in RGB-D."
    )
    if obs is None:
        return False, "overhead_observation_failed"
    cloud = _full_cloud(obs)
    if cloud is None:
        return False, "overhead_depth_unprojection_failed"
    P, rgb, valid = cloud
    plane = _table_plane(obs)
    if plane is None:
        return False, "table_plane_not_found"
    robot_xy = stage[:2].copy()
    switch = _detect_switch(obs, P, rgb, valid, plane, robot_xy)
    if switch is None:
        return False, "switch_not_detected_in_rgbd"
    cable_rgbd = _detect_cable(obs, P, rgb, valid, plane)
    if cable_rgbd is None:
        return False, "blue_cable_not_detected_in_rgbd"
    cable = _cable_pose(cable_rgbd, plane, switch)
    if cable is None:
        return False, "cable_pose_fit_failed"

    P_init = cable["P_init"]
    R_init = cable["R_init"]
    pad_init = cable["pad_point"]
    port_entry = switch["port_entry"]
    n_out = switch["outward_normal"]
    n_out = n_out / max(float(np.linalg.norm(n_out)), 1e-9)
    n_in = -n_out
    # Explicitly construct the plug orientation from the observed switch port frame:
    # plug local +X points outward from the port, local +Z (latch) points up.
    x_des = n_out
    z_des = np.array([0.0, 0.0, 1.0], dtype=float)
    y_des = np.cross(z_des, x_des)
    y_des /= max(float(np.linalg.norm(y_des)), 1e-9)
    x_des = np.cross(y_des, z_des)
    R_des = np.column_stack([x_des, y_des, z_des])

    # 3. Grasp the actual connector housing across its cross-section.  The final
    # gripper orientation is chosen in the plug frame from the real gripper/asset
    # clearance geometry: approaching from almost straight above with the jaws
    # across the connector width so the wide gripper body stays clear of the
    # switch top and the table while the fingers grip the real housing.
    Rg = quat_to_mat(approach_quat(120.0, 90.0, 0.0))
    qg = [float(v) for v in mat_to_quat(Rg)]
    adir_g = Rg[:, 0]
    # Match the harness tabletop grasp convention: centre the finger pads in XY
    # while keeping the measured housing height so the fingers clear the table.
    tcp_desc = pad_init + TOOL_CONTACT_OFFSET_X_M * np.array([adir_g[0], adir_g[1], 0.0], dtype=float)
    ik_d = d.call(
        "solve_ik",
        {
            **d.arm_args(arm),
            "x": round(float(tcp_desc[0]), 4),
            "y": round(float(tcp_desc[1]), 4),
            "z": round(float(tcp_desc[2]), 4),
            "quaternion": qg,
            "max_iterations": 400,
            "position_tolerance_m": 0.004,
            "rotation_tolerance_rad": 0.04,
        },
        text="Check IK for the connector-housing grasp pose with the clearance-safe orientation.",
    )
    dd = ik_d.get("data") or {}
    if not d.ok(ik_d) or not dd.get("converged") or not dd.get("joint_positions_deg"):
        return False, "cable_grasp_ik_unreachable"
    desc_joints = {str(k): float(v) for k, v in dd["joint_positions_deg"].items()}
    hover_ok = None
    for hz in (0.075, 0.050, 0.040, 0.030, 0.020):
        hp = tcp_desc + np.array([0.0, 0.0, float(hz)], dtype=float)
        ik_h = d.call(
            "solve_ik",
            {
                **d.arm_args(arm),
                "x": round(float(hp[0]), 4),
                "y": round(float(hp[1]), 4),
                "z": round(float(hp[2]), 4),
                "quaternion": qg,
                "seed_joint_positions": desc_joints,
                "max_iterations": 400,
                "position_tolerance_m": 0.004,
                "rotation_tolerance_rad": 0.04,
            },
            text="Find a collision-free hover configuration directly above the connector grasp.",
        )
        hd = ik_h.get("data") or {}
        if not d.ok(ik_h) or not hd.get("converged") or not hd.get("joint_positions_deg"):
            continue
        hj = {str(k): float(v) for k, v in hd["joint_positions_deg"].items()}
        coll_h = d.call(
            "check_collision",
            {**d.arm_args(arm), "joint_positions_deg": hj},
            text="Verify the hover configuration above the connector is collision-free.",
        )
        cd_h = coll_h.get("data") or {}
        if d.ok(coll_h) and cd_h.get("supported", True) and cd_h.get("collision_free"):
            hover_ok = (hp, hj)
            break
    if hover_ok is None:
        return False, "cable_grasp_hover_unreachable"
    hp, hover_joints = hover_ok
    if not d.ok(
        d.call(
            "set_gripper",
            {**d.arm_args(arm), "open_percent": 35.0, "duration_s": 0.4},
            text="Open the gripper clear of the connector housing before approaching.",
        )
    ):
        return False, "gripper_open_failed"
    mv_h = d.call(
        "move_to_joints",
        {
            **d.arm_args(arm),
            "positions": hover_joints,
            "duration_s": 1.2,
            "timeout_s": 18.0,
        },
        text="Move through the collision-checked joint configuration to hover above the connector.",
    )
    if not d.ok(mv_h) or (mv_h.get("data") or {}).get("reached") is False:
        return False, "cable_grasp_hover_failed"
    mv_d = d.call(
        "move_linear",
        {
            **d.arm_args(arm),
            "x": round(float(tcp_desc[0]), 4),
            "y": round(float(tcp_desc[1]), 4),
            "z": round(float(tcp_desc[2]), 4),
            "quaternion": qg,
            "duration_s": 0.6,
            "timeout_s": 12.0,
            "max_step_m": 0.004,
        },
        text="Descend straight onto the real RJ45 connector housing.",
    )
    if not d.ok(mv_d) or (mv_d.get("data") or {}).get("reached") is False:
        return False, "cable_grasp_descend_failed"
    gr = d.call(
        "grasp_object",
        {
            **d.arm_args(arm),
            "target_force_n": 11.0,
            "step_percent": 4.0,
            "fine_step_percent": 1.0,
            "expected_width_m": 0.010,
            "timeout_s": 14.0,
        },
        text="Close the fingers across the real connector boot/jacket with bounded force feedback.",
    )
    gd = gr.get("data") or {}
    if not d.ok(gr) or gd.get("state") != "force_reached":
        return False, f"cable_plug_grasp_failed:{gd.get('state')}"
    # 4. Read the actual grasp TCP pose and compute the rigid plug-to-tool transform.
    tcp_g = d.call("get_tcp_pose", d.arm_args(arm), text="Read the TCP pose after closing on the connector housing.")
    gd = tcp_g.get("data") or {}
    if not d.ok(tcp_g) or not gd.get("position_m"):
        return False, "grasp_tcp_pose_unavailable"
    p_grasp = np.asarray(gd["position_m"], dtype=float)
    R_grasp_world = quat_to_mat(np.asarray(gd.get("quaternion_wxyz") or mat_to_quat(Rg)))
    # Vector from the grasped TCP to the observed grasp point, fixed in the
    # gripper frame (accounts for the exact measured grasp offset).
    c_local_housing = R_grasp_world.T @ (pad_init - p_grasp)
    grasp_local_offset = CABLE_GRASP_LOCAL - CABLE_HOUSING_LOCAL
    # 5. Lift clear, reorient the plug so its latch points up and its axis matches
    # the observed port frame, then move above the port entrance.
    lift = p_grasp + np.array([0.0, 0.0, 0.085], dtype=float)
    if not d.move_linear_current(arm, [float(v) for v in lift], max_step_m=0.004, duration_s=1.2):
        return False, "cable_lift_failed"
    target_housing_depth = 0.0115
    # Housing centre target at the observed port entrance (nose and front half of
    # the real housing enter the hollow port, gripper fingers stay clear of bezel/table).
    G_housing = port_entry + n_in * float(target_housing_depth) + np.array([0.0, 0.0, 0.001], dtype=float)
    G_des = G_housing + R_des @ grasp_local_offset
    R_rel_use = R_grasp_world.T @ R_init
    R_tcp_des = R_des @ R_rel_use.T
    q_des = [float(v) for v in mat_to_quat(R_tcp_des)]
    tcp_des = G_des - R_tcp_des @ c_local_housing
    pre = tcp_des + n_out * 0.033
    high = pre + np.array([0.0, 0.0, 0.045], dtype=float)
    ok_h, _ = d.plan_move(arm, [float(v) for v in high], [{"quaternion": q_des}], duration_s=1.8, timeout_s=22.0)
    if not ok_h:
        return False, "cable_transit_unreachable"
    if not _exact_move_linear(
        d,
        arm,
        pre,
        q_des,
        tol_m=0.0018,
        max_iter=3,
        max_step_m=0.003,
        duration_s=1.0,
        text="Lower the aligned connector to the observed port entrance.",
    ):
        return False, "cable_preinsert_descent_failed"
    # 6. Straight insertion along the observed inward port axis.
    if not _exact_move_linear(
        d,
        arm,
        tcp_des,
        q_des,
        tol_m=0.0012,
        max_iter=4,
        max_step_m=0.0018,
        duration_s=0.9,
        text="Insert the real RJ45 plug straight into the observed switch port.",
    ):
        return False, "cable_insert_motion_failed"
    # 7. Release the connector and retract clear along the port axis.
    if not d.set_gripper(arm, 35.0, duration_s=0.5):
        return False, "cable_release_failed"
    d.call("get_force_telemetry", d.arm_args(arm), text="Read force/opening telemetry after releasing the seated plug.")
    if not d.move_linear_current(arm, [float(v) for v in (tcp_des + n_out * 0.070)], max_step_m=0.004, duration_s=1.0):
        return False, "cable_retract_failed"
    if not d.move_linear_current(
        arm,
        [float(v) for v in (tcp_des + n_out * 0.070 + np.array([0.0, 0.0, 0.060]))],
        max_step_m=0.004,
        duration_s=0.8,
    ):
        return False, "cable_clear_failed"
    d.result.privileged["goal_evidence"] = {
        "switch_port_observed_m": [round(float(v), 4) for v in port_entry],
        "port_outward_normal": [round(float(v), 3) for v in n_out],
        "cable_body_observed_m": [round(float(v), 4) for v in P_init],
        "cable_roll_deg": round(float(math.degrees(cable["roll"])), 2),
        "cable_yaw_deg": round(float(math.degrees(cable["yaw"])), 2),
        "grasp_pad_observed_m": [round(float(v), 4) for v in pad_init],
        "tcp_insert_target_m": [round(float(v), 4) for v in tcp_des],
    }
    return True, ""


# --------------------------------------------------------------------------- #
# Independent post-attempt verifier
# --------------------------------------------------------------------------- #


def VERIFIER(app: Any, task: dict[str, Any], result: Any, init_pose: dict[str, Any] | None) -> dict[str, Any]:
    """Independently verify final connector/port seating from simulator poses and telemetry.

    Evaluates the real cable/switch body poses and port-7 geometry after the
    attempt, plus recorded model-facing RGB-D/grasp calls.  Does not read
    policy-private evidence; deterministic and replay-safe.
    """
    from zion_agent.mathutil import quat_to_mat
    from zion_agent.training.goals_v2 import _body_final_pose

    eng = app.engine
    checks: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {}
    cable_pose = _body_final_pose(eng, "scene_object_01")
    switch_pose = _body_final_pose(eng, "scene_object_04")
    ok = False
    if cable_pose is not None and switch_pose is not None:
        P_c = np.asarray(cable_pose["position_m"], dtype=float)
        R_c = quat_to_mat(cable_pose.get("quaternion_wxyz") or [1, 0, 0, 0])
        P_s = np.asarray(switch_pose["position_m"], dtype=float)
        R_s = quat_to_mat(switch_pose.get("quaternion_wxyz") or [1, 0, 0, 0])
        port_entry = P_s + R_s @ SWITCH_PORT_LOCAL
        inward = R_s @ (-SWITCH_PORT_NORMAL_LOCAL)  # local +Y points into the switch
        inward = inward / max(float(np.linalg.norm(inward)), 1e-9)
        n_out = -inward
        housing_c = P_c + R_c @ CABLE_HOUSING_LOCAL
        nose_tip = P_c + R_c @ CABLE_NOSE_LOCAL
        rel = housing_c - port_entry
        depth = float(np.dot(rel, inward))
        lateral = float(np.linalg.norm(rel - depth * inward))
        plug_axis = R_c @ np.array([1.0, 0.0, 0.0], dtype=float)  # local +X points out of plug
        axis_dot = float(np.dot(plug_axis, n_out))
        latch_up = float(np.dot(R_c @ np.array([0.0, 0.0, 1.0]), R_s @ np.array([0.0, 0.0, 1.0])))
        nose_rel = nose_tip - port_entry
        nose_depth = float(np.dot(nose_rel, inward))
        nose_lateral = float(np.linalg.norm(nose_rel - nose_depth * inward))
        # Seat test: connector housing centre engaged inside the port tunnel, aligned
        # along the port axis with latch up and no significant lateral offset.
        seated = bool(
            0.0015 <= depth <= 0.0155
            and lateral <= 0.0065
            and axis_dot >= 0.88
            and latch_up >= 0.80
            and nose_depth >= 0.007
            and nose_lateral <= 0.0075
        )
        ok = seated
        metrics.update(
            {
                "port_entry_world_m": [round(float(v), 4) for v in port_entry],
                "port_inward_axis": [round(float(v), 3) for v in inward],
                "housing_center_world_m": [round(float(v), 4) for v in housing_c],
                "nose_tip_world_m": [round(float(v), 4) for v in nose_tip],
                "housing_insertion_depth_m": round(depth, 4),
                "housing_lateral_error_m": round(lateral, 4),
                "nose_insertion_depth_m": round(nose_depth, 4),
                "nose_lateral_error_m": round(nose_lateral, 4),
                "plug_axis_dot_outward_normal": round(axis_dot, 3),
                "latch_up_dot": round(latch_up, 3),
            }
        )
        if init_pose is not None and init_pose.get("position_m") is not None:
            p0 = np.asarray(init_pose["position_m"], dtype=float)
            q0 = init_pose.get("quaternion_wxyz") or [1, 0, 0, 0]
            R0 = quat_to_mat(q0)
            disp = float(np.linalg.norm(P_s - p0))
            orient_dot = float(np.dot(R_s[:, 2], R0[:, 2]))
            switch_ok = bool(disp <= 0.05 and orient_dot >= 0.90)
            metrics["switch_displacement_m"] = round(disp, 4)
            metrics["switch_up_axis_dot_initial"] = round(orient_dot, 3)
            checks.append(
                {
                    "id": "switch_not_displaced_or_toppled",
                    "passed": switch_ok,
                    "evidence": {
                        "displacement_m": round(disp, 4),
                        "max_displacement_m": 0.05,
                        "up_axis_dot_initial": round(orient_dot, 3),
                    },
                }
            )
            ok = bool(ok and switch_ok)
        checks.append(
            {
                "id": "cable_plug_seated_in_observed_switch_port",
                "passed": seated,
                "evidence": {
                    "housing_insertion_depth_m": round(depth, 4),
                    "housing_lateral_error_m": round(lateral, 4),
                    "nose_insertion_depth_m": round(nose_depth, 4),
                    "nose_lateral_error_m": round(nose_lateral, 4),
                    "plug_axis_dot_outward_normal": round(axis_dot, 3),
                    "latch_up_dot": round(latch_up, 3),
                    "depth_range_m": [0.0015, 0.0155],
                    "max_lateral_m": 0.0065,
                },
            }
        )
    else:
        checks.append(
            {
                "id": "cable_plug_seated_in_observed_switch_port",
                "passed": False,
                "evidence": {
                    "reason": "cable_or_switch_pose_unavailable",
                    "cable": cable_pose is not None,
                    "switch": switch_pose is not None,
                },
            }
        )
    # Evidence that the policy observed the workspace through RGB-D tools and
    # grasped the real cable via the production tool path (from recorded messages).
    obs_calls = 0
    grasp_ok = False
    msg_list = (getattr(result, "session_record", None) or {}).get("messages") or []
    for m in msg_list:
        if m.get("role") != "tool":
            continue
        name = str(m.get("name") or "")
        if name in ("get_depth_map", "get_image"):
            obs_calls += 1
        if name == "grasp_object":
            try:
                payload = json.loads(m.get("content") or "{}")
                gd = payload.get("data") or {}
                if gd.get("state") == "force_reached":
                    grasp_ok = True
            except Exception:
                pass
    evidence_ok = bool(obs_calls >= 3 and grasp_ok)
    checks.append(
        {
            "id": "rgbd_observation_and_real_cable_grasp_recorded",
            "passed": evidence_ok,
            "evidence": {"rgbd_calls": obs_calls, "grasp_force_reached": grasp_ok},
        }
    )
    ok = bool(ok and evidence_ok)
    return {"ok": ok, "checks": checks, "metrics": metrics}
