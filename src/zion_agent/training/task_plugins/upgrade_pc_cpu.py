"""Observation-driven policy and independent verifier for ``upgrade_pc_cpu``.

The policy works only with model-facing RGB-D tool results:

1. It observes the motherboard's green PCB and raised rear-I/O/VRM structures
   from an overhead RGB-D frame to estimate the board's planar pose.  The CPU
   socket center and seat height are then composed from the observed board pose
   with the real ``motherboard_atx`` local geometry (socket offset
   ``(-0.058, 0.020925)`` and socket-base top at local ``z = 0.014`` m).
2. It locates the loose silver CPU module on the table, moves the gripper above
   it, and uses a close wrist RGB-D view to refine the CPU center and to read
   the gold pin-1 orientation triangle on the actual ``cpu_processor`` asset.
3. It grasps the real CPU with bounded force, rotates the held module at a
   clear staging area outside the anti-static mat, sets it down, re-observes
   it, re-grasps it, and carries it to the observed socket with the pin-1
   triangle aligned to the motherboard frame.

The verifier is independent and post-attempt: it reads final simulator body
poses, real asset local socket geometry, recorded tool calls and telemetry,
never the policy's private goal evidence.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from zion_agent.mathutil import quat_to_mat

# Real asset local geometry (library/objects/motherboard_atx/object.xml and
# library/objects/cpu_processor/object.xml).
BOARD_SOCKET_LOCAL_XY = (-0.058, 0.020925)
BOARD_SOCKET_SEAT_LOCAL_Z = 0.014
BOARD_PCB_CENTER_LOCAL_Y = -0.011075
CPU_TRIANGLE_LOCAL_XY = (-0.018, -0.018)
CPU_WIDTH_M = 0.045

# Point in the free right-front table area, clear of the anti-static mat and
# within the arm's tested reach for both yaw 0 and yaw 90 orientations.
STAGING_XY = (0.49, -0.20)

OBS_W, OBS_H = 640, 480
PITCH_DEG = 120.0
GRASP_FORCE_N = 4.5


# --------------------------------------------------------------------------- #
# Model-facing RGB-D geometry helpers (tool results only)
# --------------------------------------------------------------------------- #


def _wrap_deg(angle: float) -> float:
    return ((float(angle) + 180.0) % 360.0) - 180.0


def _angle_diff(a: float, b: float) -> float:
    return abs(_wrap_deg(float(a) - float(b)))


def _snap90(angle: float) -> float:
    return (round(float(angle) / 90.0) * 90.0) % 360.0


def _capture_cloud(d: Any, camera: str) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Capture fresh RGB + raw depth via tools and build a world point cloud."""
    out = d.multi(
        [
            ("get_depth_map", {"camera": camera, "width": OBS_W, "height": OBS_H, "format": "stats"}),
            ("get_image", {"camera": camera, "width": OBS_W, "height": OBS_H}),
        ],
        text="Capture a fresh high-resolution RGB-D view of the workspace.",
    )
    if not out or len(out) < 2 or not d.ok(out[0]) or not d.ok(out[1]):
        return None
    depth_data = out[0].get("data") or {}
    img_data = out[1].get("data") or {}
    img_path = str(img_data.get("source_image_path") or img_data.get("saved_path") or "")
    if not img_path:
        for ref in img_data.get("llm_images") or []:
            if isinstance(ref, dict) and ref.get("path"):
                img_path = str(ref["path"])
                break
    npy_path = str(depth_data.get("npy_path") or "")
    if not img_path or not npy_path or not Path(npy_path).is_file():
        return None
    try:
        rgb = np.asarray(Image.open(img_path).convert("RGB"), dtype=float)
        z = np.load(npy_path).astype(float)
    except Exception:
        return None
    H, W = rgb.shape[:2]
    if z.shape != (H, W):
        try:
            z = np.asarray(Image.fromarray(z.astype(np.float32), mode="F").resize((W, H), Image.NEAREST), dtype=float)
        except Exception:
            return None
    intr = depth_data.get("intrinsics") or {}
    pose = depth_data.get("camera_pose") or {}
    try:
        fx, fy = float(intr["fx"]), float(intr["fy"])
        cx, cy = float(intr["cx"]), float(intr["cy"])
        pos = np.asarray(pose.get("position_m"), dtype=float).reshape(3)
        quat = pose.get("quaternion_wxyz") or [1.0, 0.0, 0.0, 0.0]
    except Exception:
        return None
    if fx <= 0 or fy <= 0:
        return None
    iw = float(intr.get("width") or W)
    ih = float(intr.get("height") or H)
    sx, sy = W / max(iw, 1.0), H / max(ih, 1.0)
    uu, vv = np.meshgrid((np.arange(W) + 0.5) / sx, (np.arange(H) + 0.5) / sy)
    px = (uu - cx) * z / fx
    py = (vv - cy) * z / fy
    p_gl = np.stack([px, -py, -z], axis=-1)
    R = quat_to_mat(quat)
    P = p_gl @ R.T + pos
    valid = np.isfinite(z) & (z > 0.03) & (z < 3.5) & np.all(np.isfinite(P), axis=-1)
    return rgb, P, valid


def _estimate_plane_z(P: np.ndarray, valid: np.ndarray) -> float | None:
    zs = P[valid][:, 2]
    zs = zs[(zs > 0.3) & (zs < 1.3)]
    if zs.size < 100:
        return None
    hist, edges = np.histogram(zs, bins=200, range=(0.3, 1.3))
    peak = 0.5 * (float(edges[int(np.argmax(hist))]) + float(edges[int(np.argmax(hist)) + 1]))
    near = zs[np.abs(zs - peak) < 0.02]
    if near.size > 10:
        return float(np.median(near))
    return float(peak)


def _clusters_xy(xy: np.ndarray, cell: float) -> list[np.ndarray]:
    """Connected components of XY points on a square grid of size ``cell``."""
    if len(xy) == 0:
        return []
    keys = np.floor(xy / float(cell)).astype(np.int64)
    uniq, inverse = np.unique(keys, axis=0, return_inverse=True)
    n = len(uniq)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    key_to_idx = {(int(k[0]), int(k[1])): i for i, k in enumerate(uniq)}
    for i, k in enumerate(uniq):
        x, y = int(k[0]), int(k[1])
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                j = key_to_idx.get((x + dx, y + dy))
                if j is not None:
                    union(i, j)
    groups: dict[int, list[int]] = {}
    for point_i, comp_i in enumerate(inverse):
        groups.setdefault(find(int(comp_i)), []).append(point_i)
    return [np.asarray(idx, dtype=int) for idx in groups.values()]


def _img_masks(rgb: np.ndarray) -> tuple[np.ndarray, ...]:
    R = rgb[..., 0]
    G = rgb[..., 1]
    B = rgb[..., 2]
    bright = (R + G + B) / 3.0
    sat = np.maximum(np.maximum(R, G), B) - np.minimum(np.minimum(R, G), B)
    silver = (bright > 75.0) & (bright < 235.0) & (sat < 72.0) & (R > 45.0)
    green = (G > R * 1.10) & (G > B * 0.95) & (G > 18.0)
    return R, G, B, bright, sat, silver, green


def _detect_board(rgb: np.ndarray, P: np.ndarray, valid: np.ndarray, plane: float) -> dict[str, Any] | None:
    """Estimate the motherboard planar pose from its real green PCB + fixtures."""
    R, G, B, bright, sat, silver, green = _img_masks(rgb)
    # Green mask on the flat PCB top plane only (exclude raised green parts
    # and the loose CPU substrate, which otherwise bias the rectangle pose).
    mask = (
        valid
        & green
        & (P[..., 2] > plane + 0.0045)
        & (P[..., 2] < plane + 0.0095)
        & (P[..., 0] > -0.75)
        & (P[..., 0] < 0.75)
        & (P[..., 1] > -0.45)
        & (P[..., 1] < 0.45)
    )
    pts = P[mask]
    if len(pts) < 100:
        return None
    groups = _clusters_xy(pts[:, :2], 0.012)
    if not groups:
        return None
    best = max(groups, key=lambda idx: len(idx))
    pts = pts[best]
    if len(pts) < 50:
        return None
    xy = pts[:, :2]
    c0 = xy.mean(axis=0)
    cov = np.cov((xy - c0).T)
    _, evec = np.linalg.eigh(cov)
    u0 = evec[:, 1]  # long-axis eigenvector
    ang0 = math.degrees(math.atan2(float(u0[1]), float(u0[0])))
    # Refine the rectangle angle by minimising its full bounding-box area.
    best_fit: tuple[float, float, np.ndarray, np.ndarray, float, float] | None = None
    for deg in np.arange(ang0 - 5.0, ang0 + 5.01, 0.1):
        a = math.radians(float(deg))
        u = np.array([math.cos(a), math.sin(a)])
        v = np.array([-math.sin(a), math.cos(a)])
        pu = (xy - c0) @ u
        pv = (xy - c0) @ v
        du = float(pu.max() - pu.min())
        dv = float(pv.max() - pv.min())
        area = du * dv
        if best_fit is None or area < best_fit[0]:
            best_fit = (area, float(deg), u, v, du, dv)
    assert best_fit is not None
    _, _deg, u_long, v_short, du, dv = best_fit
    if du < dv:
        u_long, v_short = v_short, -u_long
        du, dv = dv, du
    pu_all = (xy - c0) @ u_long
    pv_all = (xy - c0) @ v_short
    cb = (
        c0
        + 0.5 * (float(pu_all.min()) + float(pu_all.max())) * u_long
        + 0.5 * (float(pv_all.min()) + float(pv_all.max())) * v_short
    )
    # Resolve the +local-Y sign using the raised rear-I/O shroud / VRM heatsinks.
    rel = P[valid][:, :2] - cb
    ru = rel @ u_long
    rv = rel @ v_short
    zs = P[valid][:, 2]
    high = (np.abs(ru) < 0.18) & (np.abs(rv) < 0.14) & (zs > plane + 0.022) & (zs < plane + 0.070)
    if int(np.sum(high)) >= 10:
        high_off = np.mean(rel[high], axis=0)
    else:
        high_off = np.zeros(2)
    if float(high_off @ v_short) < 0.0:
        v_short = -v_short
    u_local = np.array([v_short[1], -v_short[0]])
    yaw_deg = math.degrees(math.atan2(float(u_local[1]), float(u_local[0]))) % 360.0
    origin_xy = cb - BOARD_PCB_CENTER_LOCAL_Y * v_short
    socket_xy = origin_xy + BOARD_SOCKET_LOCAL_XY[0] * u_local + BOARD_SOCKET_LOCAL_XY[1] * v_short
    return {
        "origin_xy": origin_xy,
        "pcb_center_xy": cb,
        "u": u_local,
        "v": v_short,
        "yaw_deg": float(yaw_deg),
        "socket_xy": socket_xy,
        "seat_z": float(plane + BOARD_SOCKET_SEAT_LOCAL_Z),
        "plane_z": float(plane),
    }


def _inside_board(center_xy: np.ndarray, board: dict[str, Any] | None) -> bool:
    if not board:
        return False
    rel = np.asarray(center_xy, dtype=float) - np.asarray(board["pcb_center_xy"], dtype=float)
    lx = float(rel @ board["u"])
    ly = float(rel @ board["v"])
    return abs(lx) <= 0.165 and abs(ly + BOARD_PCB_CENTER_LOCAL_Y) <= 0.135


def _detect_cpu_xy(
    rgb: np.ndarray,
    P: np.ndarray,
    valid: np.ndarray,
    plane: float,
    *,
    expected_xy: tuple[float, float] | None = None,
    radius: float | None = None,
    board: dict[str, Any] | None = None,
    wrist: bool = False,
) -> dict[str, Any] | None:
    """Detect the real CPU module's footprint center from RGB-D points."""
    R, G, B, bright, sat, silver, green = _img_masks(rgb)
    mask = valid & silver & (P[..., 2] > plane + 0.0030) & (P[..., 2] < plane + 0.0140)
    if expected_xy is not None and radius is not None:
        mask &= ((P[..., 0] - expected_xy[0]) ** 2 + (P[..., 1] - expected_xy[1]) ** 2) < radius * radius
    pts = P[mask]
    if len(pts) < 8:
        return None
    groups = _clusters_xy(pts[:, :2], 0.004 if wrist else 0.005)
    cands: list[dict[str, Any]] = []
    p_lo, p_hi = (0.5, 99.5) if wrist else (1.0, 99.0)
    for idx in groups:
        comp = pts[idx]
        if len(comp) < (8 if wrist else 14):
            continue
        xs, ys = comp[:, 0], comp[:, 1]
        x0, x1 = [float(np.percentile(xs, q)) for q in (p_lo, p_hi)]
        y0, y1 = [float(np.percentile(ys, q)) for q in (p_lo, p_hi)]
        w, h = x1 - x0, y1 - y0
        if w < 0.018 or h < 0.018 or w > 0.075 or h > 0.075:
            continue
        aspect = max(w, h, 1e-4) / max(min(w, h), 1e-4)
        if aspect > 1.85:
            continue
        center = np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1)], dtype=float)
        if expected_xy is not None:
            dist = float(np.linalg.norm(center - np.asarray(expected_xy, dtype=float)))
            if radius is not None and dist > radius:
                continue
        else:
            dist = 0.0
        if not wrist and expected_xy is None and _inside_board(center, board):
            continue
        cands.append({"center": center, "n": len(comp), "dist": dist, "top_z": float(np.percentile(comp[:, 2], 95))})
    if not cands:
        return None
    if expected_xy is not None:
        cands.sort(key=lambda c: (c["dist"], -c["n"]))
    else:
        cands.sort(key=lambda c: -c["n"])
    best = cands[0]
    center = np.asarray(best["center"], dtype=float)
    extents = [0.0, 0.0]
    # Refine center with the combined green substrate + silver heat-spreader
    # footprint around the detected component.
    refine = (
        valid
        & (silver | green)
        & (P[..., 2] > plane + 0.0020)
        & (P[..., 2] < plane + 0.0120)
        & (((P[..., 0] - center[0]) ** 2 + (P[..., 1] - center[1]) ** 2) < 0.045**2)
    )
    rp = P[refine]
    if len(rp) >= 20:
        x0, x1 = [float(np.percentile(rp[:, 0], q)) for q in (0.5, 99.5)]
        y0, y1 = [float(np.percentile(rp[:, 1], q)) for q in (0.5, 99.5)]
        w, h = x1 - x0, y1 - y0
        if 0.028 <= w <= 0.060 and 0.028 <= h <= 0.060:
            center = np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1)], dtype=float)
            extents = [w, h]
        else:
            extents = [0.045, 0.045]
    else:
        extents = [0.045, 0.045]
    return {
        "center_xy": [float(center[0]), float(center[1])],
        "top_z": best["top_z"],
        "extents": extents,
        "points": best["n"],
    }


def _detect_cpu_yaw(
    rgb: np.ndarray, P: np.ndarray, valid: np.ndarray, plane: float, center_xy: list[float]
) -> tuple[float | None, int]:
    """Estimate CPU yaw from the real gold pin-1 marker triangle."""
    R, G, B, bright, sat, silver, green = _img_masks(rgb)
    cx, cy = float(center_xy[0]), float(center_xy[1])
    r2 = (P[..., 0] - cx) ** 2 + (P[..., 1] - cy) ** 2
    roi = valid & (r2 < 0.038**2) & (P[..., 2] > plane + 0.0015) & (P[..., 2] < plane + 0.012)
    gold = roi & (R > 110.0) & (G > 95.0) & (B < 0.88 * G) & (B < G - 18.0) & (R > 0.58 * G)
    pts = P[gold]
    if len(pts) < 2:
        gold = roi & (R > 90.0) & (G > 80.0) & (B < 0.95 * G) & (B < G - 8.0)
        pts = P[gold]
    if len(pts) < 2:
        return None, len(pts)
    gxy = np.median(pts[:, :2], axis=0)
    vec = gxy - np.array([cx, cy], dtype=float)
    dist = float(np.linalg.norm(vec))
    if dist < 0.012 or dist > 0.034:
        return None, len(pts)
    angle_world = math.degrees(math.atan2(float(vec[1]), float(vec[0])))
    local_angle = math.degrees(math.atan2(CPU_TRIANGLE_LOCAL_XY[1], CPU_TRIANGLE_LOCAL_XY[0]))
    return (angle_world - local_angle) % 360.0, len(pts)


# --------------------------------------------------------------------------- #
# Motion helpers
# --------------------------------------------------------------------------- #


def _ok_res(d: Any, res: dict[str, Any], *, need_reached: bool = False) -> bool:
    if not d.ok(res):
        return False
    data = res.get("data") if isinstance(res.get("data"), dict) else {}
    if need_reached and data.get("reached") is False:
        return False
    return True


def _move_linear(
    d: Any,
    xyz: list[float],
    *,
    keep_orientation: bool = True,
    max_step_m: float = 0.004,
    duration_s: float = 1.5,
    timeout_s: float = 18.0,
    pitch: float | None = None,
    yaw: float | None = None,
) -> bool:
    args: dict[str, Any] = {
        **d.arm_args(),
        "x": round(float(xyz[0]), 4),
        "y": round(float(xyz[1]), 4),
        "z": round(float(xyz[2]), 4),
        "max_step_m": float(max_step_m),
        "duration_s": float(duration_s),
        "timeout_s": float(timeout_s),
    }
    if pitch is not None and yaw is not None:
        args["approach_pitch_deg"] = float(pitch)
        args["approach_yaw_deg"] = float(yaw)
    else:
        args["keep_orientation"] = bool(keep_orientation)
    res = d.call("move_linear", args, text="Move the TCP along a controlled straight line to the observed waypoint.")
    return _ok_res(d, res, need_reached=True)


def _rotate_z(d: Any, angle_deg: float) -> bool:
    a = _wrap_deg(angle_deg)
    if abs(a) < 0.5:
        return True
    res = d.call(
        "rotate_tcp",
        {**d.arm_args(), "angle_deg": round(a, 3), "axis": "world_z", "duration_s": 2.5, "timeout_s": 22.0},
        text="Rotate the held CPU about the vertical axis at a safe transit height.",
    )
    return _ok_res(d, res, need_reached=True)


def _release(d: Any) -> bool:
    res = d.call(
        "set_gripper",
        {**d.arm_args(), "open_percent": 55.0, "duration_s": 0.6},
        text="Open the gripper just enough to release the CPU onto the observed support.",
    )
    return _ok_res(d, res)


def _get_tcp(d: Any) -> list[float] | None:
    res = d.call("get_tcp_pose", dict(d.arm_args()), text="Read the TCP pose to track the rigid CPU grasp offset.")
    if not d.ok(res):
        return None
    pos = (res.get("data") or {}).get("position_m")
    if not isinstance(pos, list) or len(pos) != 3:
        return None
    return [float(v) for v in pos]


def _choose_rotation_plan(delta_total: float, g1: float) -> dict[str, float] | None:
    """Choose reachable first-stage and second-stage TCP yaw rotations."""
    target = _snap90(delta_total)
    best: tuple[int, dict[str, float]] | None = None
    for r1 in (90.0, 0.0):
        for g2 in (90.0, 0.0):
            for p2 in (90.0, 180.0):
                # Regrasp yaw 0 cannot be carried directly to socket yaw 90;
                # only the tested socket yaw 180 joint-space branch is valid.
                if g2 == 0.0 and p2 != 180.0:
                    continue
                total = _wrap_deg((r1 - g1) + (p2 - g2)) % 360.0
                if _angle_diff(total, target) > 0.5:
                    continue
                cost = int(abs(_wrap_deg(r1 - g1)) > 0.5) + int(abs(_wrap_deg(p2 - g2)) > 0.5)
                if best is None or cost < best[0]:
                    best = (
                        cost,
                        {
                            "r1": r1,
                            "g2": g2,
                            "p2": p2,
                            "first_rot": _wrap_deg(r1 - g1),
                            "second_rot": _wrap_deg(p2 - g2),
                        },
                    )
    return None if best is None else best[1]


# --------------------------------------------------------------------------- #
# Goal policy
# --------------------------------------------------------------------------- #


def POLICY(d: Any) -> tuple[bool, str]:
    """Observe the real CPU/motherboard, orient the CPU and seat it in the socket."""
    # ---- 1. Overhead observation: motherboard pose + loose CPU center --------
    obs = _capture_cloud(d, "cam_overhead")
    if obs is None:
        return False, "overhead_observation_failed"
    rgb, P, valid = obs
    plane = _estimate_plane_z(P, valid)
    if plane is None:
        plane = float(d.analysis.get("plane_z_m") or 0.0)
    if plane <= 0.0:
        return False, "support_plane_not_observed"
    board = _detect_board(rgb, P, valid, plane)
    if board is None:
        return False, "motherboard_socket_not_observed"
    cpu0 = _detect_cpu_xy(rgb, P, valid, plane, board=board)
    if cpu0 is None:
        return False, "cpu_component_not_observed"
    cx, cy = [float(v) for v in cpu0["center_xy"]]

    # ---- 2. Move above the observed CPU and refine from a close wrist view ---
    hover_z = float(plane + 0.072)
    zsafe = float(plane + 0.073)
    g1 = 90.0
    ik = d.call(
        "solve_ik",
        {
            **d.arm_args(),
            "x": round(cx, 4),
            "y": round(cy, 4),
            "z": round(hover_z, 4),
            "approach_pitch_deg": PITCH_DEG,
            "approach_yaw_deg": g1,
        },
        text="Check IK reachability for a safe observation hover above the observed CPU.",
    )
    ikd = ik.get("data") or {}
    if not (d.ok(ik) and ikd.get("converged")):
        return False, "cpu_hover_ik_unreachable"
    joints = ikd.get("joint_positions_deg")
    coll = d.call(
        "check_collision",
        {**d.arm_args(), "joint_positions_deg": joints},
        text="Verify the CPU observation hover configuration is collision-free.",
    )
    cd = coll.get("data") or {}
    if not (d.ok(coll) and cd.get("supported", True) and cd.get("collision_free")):
        return False, "cpu_hover_collision"
    if not _ok_res(
        d,
        d.call(
            "set_gripper",
            {**d.arm_args(), "open_percent": 100.0, "duration_s": 0.5},
            text="Open the gripper clear of the CPU before approaching.",
        ),
    ):
        return False, "gripper_open_failed"
    mv = d.call(
        "move_to_joints",
        {**d.arm_args(), "positions": joints, "duration_s": 1.0, "timeout_s": 16.0},
        text="Move to the collision-checked observation hover above the CPU.",
    )
    if not _ok_res(d, mv, need_reached=True):
        return False, "cpu_hover_motion_failed"

    wobs = _capture_cloud(d, "wrist_rgb")
    if wobs is None:
        return False, "wrist_observation_failed"
    wrgb, wP, wvalid = wobs
    wcpu = _detect_cpu_xy(wrgb, wP, wvalid, plane, expected_xy=(cx, cy), radius=0.075, board=None, wrist=True)
    if wcpu is None:
        return False, "cpu_not_seen_in_wrist_view"
    cx, cy = [float(v) for v in wcpu["center_xy"]]
    cpu_yaw, gold_n = _detect_cpu_yaw(wrgb, wP, wvalid, plane, [cx, cy])
    if cpu_yaw is None:
        return False, "cpu_pin1_marker_not_observed"
    board_yaw = float(board["yaw_deg"])
    delta_total = _wrap_deg(_snap90(board_yaw) - _snap90(cpu_yaw))
    rot_plan = _choose_rotation_plan(delta_total, g1)
    if rot_plan is None:
        return False, "cpu_orientation_plan_unavailable"

    # ---- 3. Grasp the CPU (direct TCP at CPU center; force-bounded) ----------
    if not _move_linear(d, [cx, cy, plane + 0.0025], keep_orientation=True, max_step_m=0.003, duration_s=1.0):
        return False, "cpu_descend_failed"
    gr = d.call(
        "grasp_object",
        {
            **d.arm_args(),
            "target_force_n": GRASP_FORCE_N,
            "expected_width_m": CPU_WIDTH_M,
            "open_first": False,
            "step_percent": 4.0,
            "fine_step_percent": 1.0,
            "timeout_s": 12.0,
        },
        text="Close the gripper on the real CPU with bounded force feedback.",
    )
    gd = gr.get("data") or {}
    if not (_ok_res(d, gr) and gd.get("state") == "force_reached"):
        return False, "cpu_grasp_failed"
    tcp_grasp = _get_tcp(d)
    if tcp_grasp is None:
        return False, "tcp_pose_unavailable"
    if not _move_linear(
        d, [tcp_grasp[0], tcp_grasp[1], zsafe], keep_orientation=True, max_step_m=0.004, duration_s=1.2
    ):
        return False, "cpu_lift_failed"

    # ---- 4. First placement at clear staging while rotating CPU to r1 yaw ----
    if not _move_linear(
        d,
        [STAGING_XY[0], STAGING_XY[1], zsafe],
        keep_orientation=True,
        max_step_m=0.004,
        duration_s=2.5,
        timeout_s=22.0,
    ):
        return False, "cpu_transit_to_staging_failed"
    if not _rotate_z(d, float(rot_plan["first_rot"])):
        return False, "cpu_first_rotation_failed"
    if not _move_linear(
        d, [STAGING_XY[0], STAGING_XY[1], plane + 0.0025], keep_orientation=True, max_step_m=0.002, duration_s=1.2
    ):
        return False, "cpu_staging_lower_failed"
    if not _release(d):
        return False, "cpu_staging_release_failed"
    if not _move_linear(
        d, [STAGING_XY[0], STAGING_XY[1], plane + 0.075], keep_orientation=True, max_step_m=0.005, duration_s=1.0
    ):
        return False, "cpu_staging_retract_failed"
    home = d.call(
        "move_home",
        {"duration_s": 1.8, "timeout_s": 22.0},
        text="Retract the arm to a clear observation pose before re-observing the staged CPU.",
    )
    if not _ok_res(d, home, need_reached=True):
        return False, "observation_retract_failed"

    # ---- 5. Fresh overhead re-observation of staged CPU + board --------------
    obs2 = _capture_cloud(d, "cam_overhead")
    if obs2 is None:
        return False, "overhead_reobservation_failed"
    rgb2, P2, valid2 = obs2
    plane2 = _estimate_plane_z(P2, valid2) or float(plane)
    board2 = _detect_board(rgb2, P2, valid2, plane2) or board
    staged = _detect_cpu_xy(
        rgb2, P2, valid2, plane2, expected_xy=(STAGING_XY[0], STAGING_XY[1]), radius=0.075, board=board2, wrist=False
    )
    if staged is None:
        return False, "staged_cpu_not_observed"
    cx2, cy2 = [float(v) for v in staged["center_xy"]]

    # ---- 6. Re-grasp with the planned staging yaw g2 -------------------------
    g2 = float(rot_plan["g2"])
    ik2 = d.call(
        "solve_ik",
        {
            **d.arm_args(),
            "x": round(cx2, 4),
            "y": round(cy2, 4),
            "z": round(hover_z, 4),
            "approach_pitch_deg": PITCH_DEG,
            "approach_yaw_deg": g2,
        },
        text="Check IK reachability for a collision-free re-grasp hover above the staged CPU.",
    )
    ikd2 = ik2.get("data") or {}
    if not (d.ok(ik2) and ikd2.get("converged")):
        return False, "staged_cpu_hover_ik_unreachable"
    joints2 = ikd2.get("joint_positions_deg")
    coll2 = d.call(
        "check_collision",
        {**d.arm_args(), "joint_positions_deg": joints2},
        text="Verify the staged-CPU hover configuration is collision-free.",
    )
    cd2 = coll2.get("data") or {}
    if not (d.ok(coll2) and cd2.get("supported", True) and cd2.get("collision_free")):
        return False, "staged_cpu_hover_collision"
    if not _ok_res(
        d,
        d.call(
            "set_gripper",
            {**d.arm_args(), "open_percent": 62.0, "duration_s": 0.5},
            text="Open the gripper just enough to clear the staged CPU on descent.",
        ),
    ):
        return False, "staged_gripper_open_failed"
    mv2 = d.call(
        "move_to_joints",
        {**d.arm_args(), "positions": joints2, "duration_s": 1.0, "timeout_s": 16.0},
        text="Move to the collision-checked re-grasp hover above the staged CPU.",
    )
    if not _ok_res(d, mv2, need_reached=True):
        return False, "staged_cpu_hover_motion_failed"
    wobs2 = _capture_cloud(d, "wrist_rgb")
    if wobs2 is not None:
        wrgb2, wP2, wvalid2 = wobs2
        wcpu2 = _detect_cpu_xy(
            wrgb2, wP2, wvalid2, plane2, expected_xy=(cx2, cy2), radius=0.075, board=None, wrist=True
        )
        if wcpu2 is not None:
            cx2, cy2 = [float(v) for v in wcpu2["center_xy"]]
    if not _move_linear(d, [cx2, cy2, plane2 + 0.0025], keep_orientation=True, max_step_m=0.003, duration_s=1.0):
        return False, "staged_cpu_descend_failed"
    tcp_grasp2 = None
    # Capture TCP just before closing to build the rigid TCP->CPU-body offset.
    # (The command targeted [cx2, cy2, plane2 + 0.0025] on the observed CPU.)
    res_tcp = d.call(
        "get_tcp_pose", dict(d.arm_args()), text="Read the pre-grasp TCP pose to track the staged CPU offset."
    )
    if d.ok(res_tcp):
        pos = (res_tcp.get("data") or {}).get("position_m")
        if isinstance(pos, list) and len(pos) == 3:
            tcp_grasp2 = [float(v) for v in pos]
    if tcp_grasp2 is None:
        tcp_grasp2 = [cx2, cy2, plane2 + 0.0025]
    gr2 = d.call(
        "grasp_object",
        {
            **d.arm_args(),
            "target_force_n": GRASP_FORCE_N,
            "expected_width_m": CPU_WIDTH_M,
            "open_first": False,
            "step_percent": 2.0,
            "fine_step_percent": 1.0,
            "timeout_s": 12.0,
        },
        text="Re-grasp the staged real CPU with bounded force feedback.",
    )
    gd2 = gr2.get("data") or {}
    if not (_ok_res(d, gr2) and gd2.get("state") == "force_reached"):
        return False, "staged_cpu_grasp_failed"
    tcp_lift2 = _get_tcp(d)
    if tcp_lift2 is None:
        return False, "tcp_pose_unavailable"
    if not _move_linear(
        d, [tcp_lift2[0], tcp_lift2[1], zsafe], keep_orientation=True, max_step_m=0.004, duration_s=1.2
    ):
        return False, "staged_cpu_lift_failed"

    # Rigid TCP -> CPU-body-origin offset (CPU body origin rests on the table).
    vec = np.array([tcp_grasp2[0] - cx2, tcp_grasp2[1] - cy2, tcp_grasp2[2] - plane2], dtype=float)
    socket_xy = board2["socket_xy"]
    seat_z = float(board2["seat_z"])
    p2 = float(rot_plan["p2"])
    second_rot = float(rot_plan["second_rot"])

    def _rot_vec2(v: np.ndarray, deg: float) -> np.ndarray:
        a = math.radians(float(deg))
        ca, sa = math.cos(a), math.sin(a)
        return np.array([ca * v[0] - sa * v[1], sa * v[0] + ca * v[1], v[2]], dtype=float)

    if abs(g2 - p2) <= 0.5:
        vec_final = vec
        if not _move_linear(
            d,
            [float(socket_xy[0] + vec[0]), float(socket_xy[1] + vec[1]), zsafe],
            keep_orientation=True,
            max_step_m=0.004,
            duration_s=2.5,
            timeout_s=22.0,
        ):
            return False, "cpu_transit_to_socket_failed"
    elif abs(g2 - 90.0) <= 0.5 and abs(p2 - 180.0) <= 0.5:
        # Carry at the socket's reachable yaw 90, then turn 90 deg above socket.
        if not _move_linear(
            d,
            [float(socket_xy[0] + vec[0]), float(socket_xy[1] + vec[1]), zsafe],
            keep_orientation=True,
            max_step_m=0.004,
            duration_s=2.5,
            timeout_s=22.0,
        ):
            return False, "cpu_transit_to_socket_failed"
        if not _rotate_z(d, second_rot):
            return False, "cpu_socket_rotation_failed"
        vec_final = _rot_vec2(vec, second_rot)
    elif abs(g2) <= 0.5 and abs(p2 - 180.0) <= 0.5:
        # Joint-space transfer to the tested socket pose at yaw 180.
        vec_final = _rot_vec2(vec, 180.0)
        target_high = [float(socket_xy[0] + vec_final[0]), float(socket_xy[1] + vec_final[1]), float(zsafe)]
        ik3 = d.call(
            "solve_ik",
            {
                **d.arm_args(),
                "x": round(target_high[0], 4),
                "y": round(target_high[1], 4),
                "z": round(target_high[2], 4),
                "approach_pitch_deg": PITCH_DEG,
                "approach_yaw_deg": p2,
            },
            text="Check IK reachability for the socket-oriented transport pose.",
        )
        ikd3 = ik3.get("data") or {}
        if not (d.ok(ik3) and ikd3.get("converged")):
            return False, "socket_transport_ik_unreachable"
        j3 = ikd3.get("joint_positions_deg")
        coll3 = d.call(
            "check_collision",
            {**d.arm_args(), "joint_positions_deg": j3},
            text="Verify the socket transport configuration is collision-free.",
        )
        cd3 = coll3.get("data") or {}
        if not (d.ok(coll3) and cd3.get("supported", True) and cd3.get("collision_free")):
            return False, "socket_transport_collision"
        mv3 = d.call(
            "move_to_pose",
            {
                **d.arm_args(),
                "x": round(target_high[0], 4),
                "y": round(target_high[1], 4),
                "z": round(target_high[2], 4),
                "approach_pitch_deg": PITCH_DEG,
                "approach_yaw_deg": p2,
                "duration_s": 2.0,
                "timeout_s": 22.0,
            },
            text="Transfer the held CPU to the collision-checked socket-side transport pose.",
        )
        if not _ok_res(d, mv3, need_reached=True):
            return False, "socket_transport_motion_failed"
    else:
        return False, "unsupported_socket_rotation_plan"

    final_tcp_xy = [float(socket_xy[0] + vec_final[0]), float(socket_xy[1] + vec_final[1])]
    final_tcp_z = float(seat_z + vec_final[2])
    if not _move_linear(
        d, [final_tcp_xy[0], final_tcp_xy[1], final_tcp_z], keep_orientation=True, max_step_m=0.002, duration_s=1.5
    ):
        return False, "cpu_socket_lower_failed"
    if not _release(d):
        return False, "cpu_socket_release_failed"
    if not _move_linear(
        d,
        [final_tcp_xy[0], final_tcp_xy[1], final_tcp_z + 0.075],
        keep_orientation=True,
        max_step_m=0.005,
        duration_s=1.0,
    ):
        return False, "cpu_socket_retract_failed"

    d.result.privileged["goal_evidence"] = {
        "observed_board_yaw_deg": round(board_yaw, 2),
        "observed_cpu_yaw_deg": round(cpu_yaw, 2),
        "observed_gold_marker_pixels": int(gold_n),
        "estimated_socket_xy_m": [round(float(v), 4) for v in socket_xy],
        "estimated_seat_z_m": round(seat_z, 4),
        "rotation_plan": {k: round(float(v), 2) for k, v in rot_plan.items()},
        "staging_xy_m": [float(STAGING_XY[0]), float(STAGING_XY[1])],
    }
    return True, ""


# --------------------------------------------------------------------------- #
# Independent post-attempt verifier
# --------------------------------------------------------------------------- #


def VERIFIER(app: Any, task: dict[str, Any], result: Any, init_pose: dict[str, Any] | None) -> dict[str, Any]:
    """Check final CPU pose/orientation in the real motherboard socket + validity."""
    import math as _math

    from zion_agent.training.dataset_v2 import (
        SAFETY_FAIL_CODES,
        _extract_telemetry_values,
        _force_limit,
        _trace_call_records,
    )

    eng = app.engine
    checks: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {}

    try:
        cpu_pose = eng.body_pose("scene_object_01")
        board_pose = eng.body_pose("scene_object_02")
    except Exception:
        cpu_pose = None
        board_pose = None
    if not cpu_pose or not board_pose:
        checks.append(
            {
                "id": "cpu_and_motherboard_pose_available",
                "passed": False,
                "evidence": {"cpu": bool(cpu_pose), "board": bool(board_pose)},
            }
        )
        return {"ok": False, "checks": checks, "metrics": metrics}

    pos_c = np.asarray(cpu_pose["position_m"], dtype=float)
    q_c = cpu_pose.get("quaternion_wxyz") or [1.0, 0.0, 0.0, 0.0]
    R_c = quat_to_mat(q_c)
    pos_b = np.asarray(board_pose["position_m"], dtype=float)
    q_b = board_pose.get("quaternion_wxyz") or [1.0, 0.0, 0.0, 0.0]
    R_b = quat_to_mat(q_b)

    socket_local = np.array(
        [BOARD_SOCKET_LOCAL_XY[0], BOARD_SOCKET_LOCAL_XY[1], BOARD_SOCKET_SEAT_LOCAL_Z], dtype=float
    )
    socket_world = pos_b + R_b @ socket_local
    # CPU body origin is at the underside center of the CPU; express it in the
    # motherboard's local frame relative to the real socket seat point.
    local_cpu = R_b.T @ (pos_c - pos_b)
    local_err = local_cpu - socket_local
    xy_err = float(_math.hypot(local_err[0], local_err[1]))
    z_err = float(abs(local_err[2]))
    up_c = R_c @ np.array([0.0, 0.0, 1.0])
    up_z = float(up_c[2])
    cpu_x = R_c @ np.array([1.0, 0.0, 0.0])
    board_x = R_b @ np.array([1.0, 0.0, 0.0])
    cxy = cpu_x[:2]
    bxy = board_x[:2]
    nc = float(np.linalg.norm(cxy))
    nb = float(np.linalg.norm(bxy))
    if nc > 1e-6 and nb > 1e-6:
        cxy = cxy / nc
        bxy = bxy / nb
        yaw_err = abs(
            _math.degrees(
                _math.atan2(float(cxy[0] * bxy[1] - cxy[1] * bxy[0]), float(cxy[0] * bxy[0] + cxy[1] * bxy[1]))
            )
        )
    else:
        yaw_err = 180.0
    moved = 0.0
    if init_pose and init_pose.get("position_m") is not None:
        p0 = np.asarray(init_pose["position_m"], dtype=float)
        moved = float(_math.hypot(pos_c[0] - p0[0], pos_c[1] - p0[1]))

    XY_TOL_M = 0.012
    Z_TOL_M = 0.004
    YAW_TOL_DEG = 12.0
    MIN_UP_Z = 0.90
    MIN_MOVED_M = 0.08
    xy_ok = xy_err <= XY_TOL_M
    z_ok = z_err <= Z_TOL_M
    up_ok = up_z >= MIN_UP_Z
    yaw_ok = yaw_err <= YAW_TOL_DEG
    moved_ok = moved >= MIN_MOVED_M
    checks.append(
        {
            "id": "cpu_centered_in_socket",
            "passed": bool(xy_ok),
            "evidence": {
                "xy_error_m": round(xy_err, 5),
                "tolerance_m": XY_TOL_M,
                "cpu_local_m": [round(float(v), 5) for v in local_cpu],
                "socket_local_m": [round(float(v), 5) for v in socket_local],
            },
        }
    )
    checks.append(
        {
            "id": "cpu_seated_at_socket_height",
            "passed": bool(z_ok),
            "evidence": {
                "z_error_m": round(z_err, 5),
                "tolerance_m": Z_TOL_M,
                "seat_z_world_m": round(float(socket_world[2]), 5),
                "cpu_z_world_m": round(float(pos_c[2]), 5),
            },
        }
    )
    checks.append(
        {
            "id": "cpu_upright_flat",
            "passed": bool(up_ok),
            "evidence": {"up_axis_z": round(up_z, 4), "minimum": MIN_UP_Z},
        }
    )
    checks.append(
        {
            "id": "cpu_pin1_orientation_matches_board",
            "passed": bool(yaw_ok),
            "evidence": {"yaw_error_deg": round(yaw_err, 3), "tolerance_deg": YAW_TOL_DEG},
        }
    )
    checks.append(
        {
            "id": "cpu_moved_from_initial_pose",
            "passed": bool(moved_ok),
            "evidence": {"moved_xy_m": round(moved, 4), "minimum_m": MIN_MOVED_M},
        }
    )

    # Recorded-call validity, grasp evidence and released state.
    calls = _trace_call_records(result)
    invalid: list[dict[str, Any]] = []
    safety_failures: list[dict[str, Any]] = []
    grasp_success = 0
    release_seen = False
    for c in calls:
        name = str(c.get("name") or "")
        args = c.get("arguments") or {}
        r = c.get("result") or {}
        data = r.get("data") if isinstance(r.get("data"), dict) else {}
        err = r.get("error") or {}
        code = err.get("code") if isinstance(err, dict) else str(err or "")
        ok = bool(r.get("ok")) and not err
        if data.get("ok") is False or data.get("reached") is False or data.get("converged") is False:
            ok = False
        if data.get("collision_free") is False:
            ok = False
        if name == "grasp_object" and data.get("state") not in (None, "force_reached"):
            ok = False
        if not ok:
            invalid.append({"name": name, "code": code or "invalid_result"})
        if code and code in (SAFETY_FAIL_CODES - {"unsafe_motion"}):
            safety_failures.append({"name": name, "code": code})
        if name == "grasp_object" and data.get("state") == "force_reached":
            grasp_success += 1
        if name == "set_gripper":
            try:
                if float(args.get("open_percent", 0.0)) >= 50.0:
                    release_seen = True
            except Exception:
                pass
    calls_ok = bool(calls) and not invalid
    grasp_ok = grasp_success >= 1 and release_seen
    checks.append(
        {
            "id": "valid_tool_calls_and_release",
            "passed": bool(calls_ok and grasp_ok),
            "evidence": {
                "total_calls": len(calls),
                "invalid_calls": invalid[:8],
                "successful_grasp_calls": grasp_success,
                "release_call_seen": release_seen,
            },
        }
    )

    tele = _extract_telemetry_values(result)
    limit = _force_limit(app, task)
    limit_eff = float(limit) * 1.15 if limit is not None else 25.0 * 1.15
    force_ok = bool(
        not tele.get("damage") and not tele.get("overload") and float(tele.get("peak_force_n") or 0.0) <= limit_eff
    )
    safety_ok = bool(force_ok and not safety_failures)
    checks.append(
        {
            "id": "safety_and_force_limits",
            "passed": bool(safety_ok),
            "evidence": {
                "peak_force_n": round(float(tele.get("peak_force_n") or 0.0), 4),
                "force_limit_n": limit,
                "force_limit_with_margin_n": round(limit_eff, 3),
                "damage": bool(tele.get("damage")),
                "overload": bool(tele.get("overload")),
                "executed_safety_failures": safety_failures[:8],
            },
        }
    )

    metrics.update(
        {
            "cpu_final_m": [round(float(v), 5) for v in pos_c],
            "socket_world_m": [round(float(v), 5) for v in socket_world],
            "xy_error_m": round(xy_err, 5),
            "z_error_m": round(z_err, 5),
            "yaw_error_deg": round(yaw_err, 3),
            "up_axis_z": round(up_z, 4),
            "moved_xy_m": round(moved, 4),
            "peak_force_n": round(float(tele.get("peak_force_n") or 0.0), 4),
            "force_limit_n": limit,
            "valid_calls": len(calls) - len(invalid),
            "total_calls": len(calls),
        }
    )
    ok = all(bool(c.get("passed")) for c in checks)
    return {"ok": ok, "checks": checks, "metrics": metrics}
