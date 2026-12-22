"""Dual-arm hub stabilization + USB flash-drive insertion using real asset geometry.

Policy reads only model-facing RGB-D observations and tool results (no simulator
ground truth).  Verifier uses the simulator/evaluation state only after the
attempt and never trusts policy-private evidence.

Geometry references are the real library asset dimensions (no markers/debug
grips): ``usb_hub_tight_4port`` port frame / hollow housing and
``usb_flash_drive`` blue body + steel USB-A shell.
"""

from __future__ import annotations

import math
import os
import sys
from typing import Any

import numpy as np
from PIL import Image

from zion_agent.mathutil import approach_direction, quat_to_mat
from zion_agent.training.dataset_v2 import analyze_depth_grid

# --- real library asset geometry (metres, asset-local frames) -------------- #
# usb_hub_tight_4port: visible top/body box centre is local (0.0017, 0.00125);
# the selected hollow port aperture is centred at local x=-0.0126 with the
# front face at local y=-0.01675 and centre height z=0.007.
HUB_VIS_CENTER_XY = (0.0017, 0.00125)
HUB_PORT_LOCAL = (-0.0126, -0.01675, 0.007)
HUB_PORT_NORMAL_LOCAL = (0.0, -1.0, 0.0)
# usb_flash_drive: body bottom at local z=+0.00025, blue body centre local x
# +0.00475; steel USB-A shell spans local x [-0.03825, -0.02025], centre
# (-0.02925, 0, 0.00525); shell nose axis is local -X.
FLASH_SHELL_CENTER_LOCAL = (-0.02925, 0.0, 0.00525)
FLASH_SHELL_TIP_LOCAL = (-0.03825, 0.0, 0.00525)
FLASH_NOSE_LOCAL = (-1.0, 0.0, 0.0)
FLASH_BOTTOM_LOCAL_Z = 0.00025

DEBUG = bool(os.environ.get("DEBUG_DUAL_HUB_FLASH"))


def _dbg(*args: Any) -> None:
    if DEBUG:
        print("DHFDBG", *args, file=sys.stderr)


# --------------------------------------------------------------------------- #
# Policy observation helpers (model-facing RGB-D only)
# --------------------------------------------------------------------------- #


def _observe_full(d: Any, camera: str = "cam_overhead") -> dict[str, Any] | None:
    """Capture full-resolution RGB-D via production tools and deproject."""
    calls = d.multi(
        [
            (
                "get_depth_map",
                {"camera": camera, "width": 640, "height": 480, "format": "stats", "grid_cols": 160, "grid_rows": 120},
            ),
            ("get_image", {"camera": camera, "width": 640, "height": 480}),
        ],
        text="Observe the shared workspace from above with metric depth and RGB.",
    )
    if len(calls) < 2 or not d.ok(calls[0]) or not d.ok(calls[1]):
        return None
    depth = calls[0].get("data") or {}
    img = calls[1].get("data") or {}
    image_path = str(img.get("saved_path") or "")
    if not image_path:
        for ref in img.get("llm_images") or []:
            if isinstance(ref, dict) and ref.get("path"):
                image_path = str(ref["path"])
                break
    if not image_path or not depth.get("npy_path"):
        return None
    analysis = analyze_depth_grid(image_path, depth)
    if not analysis.get("ok"):
        return None
    plane = float(analysis.get("plane_z_m") or 0.0)
    try:
        rgb = np.asarray(Image.open(image_path).convert("RGB"))
        z = np.load(str(depth["npy_path"])).astype(float)
    except Exception:
        return None
    H, W = rgb.shape[:2]
    if z.ndim != 2:
        return None
    if z.shape != (H, W):
        try:
            z = np.asarray(Image.fromarray(z.astype(np.float32), mode="F").resize((W, H), Image.NEAREST), dtype=float)
        except Exception:
            return None
    intr = depth.get("intrinsics") or {}
    pose = depth.get("camera_pose") or {}
    if not intr or not pose:
        return None
    fx, fy = float(intr["fx"]), float(intr["fy"])
    cx, cy = float(intr["cx"]), float(intr["cy"])
    iw = float(intr.get("width") or W)
    ih = float(intr.get("height") or H)
    sx, sy = W / iw, H / ih
    us = (np.arange(W, dtype=float) + 0.5) / max(sx, 1e-9)
    vs = (np.arange(H, dtype=float) + 0.5) / max(sy, 1e-9)
    uu, vv = np.meshgrid(us, vs)
    px = (uu - cx) * z / max(fx, 1e-9)
    py = (vv - cy) * z / max(fy, 1e-9)
    p_gl = np.stack([px, -py, -z], axis=-1)
    R = quat_to_mat(np.asarray(pose.get("quaternion_wxyz") or [1, 0, 0, 0], dtype=float))
    P = p_gl @ R.T + np.asarray(pose.get("position_m") or [0, 0, 0], dtype=float)
    valid = np.isfinite(z) & (z > 0.03) & (z < 3.5) & np.all(np.isfinite(P), axis=-1)
    return {"rgb": rgb, "P": P, "valid": valid, "plane_z": plane, "analysis": analysis}


def _foreground_components(obs: dict[str, Any]) -> list[dict[str, Any]]:
    """Connected components of tabletop foreground (RGB-D point cloud)."""
    P = obs["P"]
    valid = obs["valid"]
    plane = float(obs["plane_z"])
    fg = valid & (P[..., 2] > plane + 0.003) & (P[..., 2] < plane + 0.070)
    # Confine to the reachable tabletop region to reject distant room surfaces.
    pz = P[valid & (np.abs(P[..., 2] - plane) < 0.020)]
    if len(pz) > 50:
        tx, ty = float(np.median(pz[:, 0])), float(np.median(pz[:, 1]))
        fg &= (np.abs(P[..., 0] - tx) < 0.85) & (np.abs(P[..., 1] - ty) < 0.85)
    H, W = fg.shape
    visited = np.zeros_like(fg, dtype=bool)
    comps: list[np.ndarray] = []
    cols: list[tuple[int, int]] = []
    ys_all, xs_all = np.nonzero(fg)
    rgb = obs["rgb"]
    for y0, x0 in zip(ys_all.tolist(), xs_all.tolist()):
        if visited[y0, x0]:
            continue
        stack = [(y0, x0)]
        visited[y0, x0] = True
        pts: list[tuple[int, int]] = []
        while stack:
            y, x = stack.pop()
            pts.append((y, x))
            for dy in (-1, 0, 1):
                ny = y + dy
                if ny < 0 or ny >= H:
                    continue
                for dx in (-1, 0, 1):
                    nx = x + dx
                    if nx < 0 or nx >= W or visited[ny, nx] or not fg[ny, nx]:
                        continue
                    visited[ny, nx] = True
                    stack.append((ny, nx))
        if len(pts) >= 12:
            comps.append(np.asarray(pts, dtype=int))
    out: list[dict[str, Any]] = []
    for pts in comps:
        rr, cc = pts[:, 0], pts[:, 1]
        wp = P[rr, cc]
        col = rgb[rr, cc].astype(float)
        xy = wp[:, :2]
        cxy = np.mean(xy, axis=0)
        if len(wp) >= 8:
            cov = np.cov((xy - cxy).T)
            vals, vecs = np.linalg.eigh(cov)
            ax1 = vecs[:, int(np.argmax(vals))]
            n = float(np.linalg.norm(ax1)) or 1.0
            ax1 = ax1 / n
        else:
            ax1 = np.array([1.0, 0.0])
        ax2 = np.array([-ax1[1], ax1[0]])
        p1 = xy @ ax1
        p2 = xy @ ax2
        lo1, hi1 = np.percentile(p1, 2), np.percentile(p1, 98)
        lo2, hi2 = np.percentile(p2, 2), np.percentile(p2, 98)
        c1, c2 = 0.5 * (lo1 + hi1), 0.5 * (lo2 + hi2)
        center = c1 * ax1 + c2 * ax2
        z_hi = float(np.percentile(wp[:, 2], 99.5))
        mean_rgb = np.mean(col, axis=0)
        out.append(
            {
                "pixels": int(len(pts)),
                "center_xy": center,
                "axis_long": ax1,
                "axis_short": ax2,
                "length": float(hi1 - lo1),
                "width": float(hi2 - lo2),
                "top_z": z_hi,
                "height": float(z_hi - plane),
                "mean_rgb": mean_rgb,
                "blue_score": float(mean_rgb[2] - 0.5 * (mean_rgb[0] + mean_rgb[1])),
                "points": wp,
                "pixel_pts": pts,
                "rgb": col,
                "xy_min": [float(wp[:, 0].min()), float(wp[:, 1].min())],
                "xy_max": [float(wp[:, 0].max()), float(wp[:, 1].max())],
                "pix_min": [int(pts[:, 1].min()), int(pts[:, 0].min())],
                "pix_max": [int(pts[:, 1].max()), int(pts[:, 0].max())],
            }
        )
        cols.append((rr, cc))
    return out


def _pick_components(comps: list[dict[str, Any]], kind: str) -> dict[str, Any] | None:
    cands: list[dict[str, Any]] = []
    for c in comps:
        lo, hi = min(c["length"], c["width"]), max(c["length"], c["width"])
        if hi > 0.135 or lo < 0.008 or hi < 0.018:
            continue
        if c["height"] < 0.004 or c["height"] > 0.040:
            continue
        if kind == "flash":
            if c["blue_score"] > 35.0 and 0.045 <= hi <= 0.100 and lo <= 0.040:
                cands.append(c)
        else:
            if c["blue_score"] < 35.0 and 0.060 <= hi <= 0.130 and 0.020 <= lo <= 0.060:
                cands.append(c)
    if not cands:
        return None
    if kind == "flash":
        return max(cands, key=lambda c: c["blue_score"])
    return max(cands, key=lambda c: c["length"] * c["width"])


def _horizontal_unit(v: np.ndarray, default: tuple[float, float] = (1.0, 0.0)) -> tuple[float, float]:
    n = float(np.linalg.norm(v[:2]))
    if n < 1e-6:
        return default
    return (float(v[0] / n), float(v[1] / n))


# --------------------------------------------------------------------------- #
# Policy
# --------------------------------------------------------------------------- #


def _grasp_tcp(
    d: Any,
    arm: str,
    tcp_target: np.ndarray,
    ori: dict[str, Any],
    *,
    force_n: float,
    expected_width_m: float,
    hover_dz: float = 0.075,
    lift_dz: float = 0.06,
    descend_step_m: float = 0.003,
    grasp_timeout_s: float = 12.0,
) -> tuple[bool, dict[str, Any]]:
    """Open, move to an exact TCP hover, descend linearly, close with force, lift."""
    hover = [float(tcp_target[0]), float(tcp_target[1]), float(tcp_target[2]) + float(hover_dz)]
    sel, tried = d.choose_orientation(arm, hover, [ori])
    if sel is None:
        return False, {"stage": "hover", "tried": tried}
    if not d.set_gripper(arm, 100.0):
        return False, {"stage": "open"}
    mv = d.move_pose(arm, hover, sel["candidate"], hover_joints=sel.get("joints"), duration_s=1.2, timeout_s=18.0)
    if not d.ok(mv):
        return False, {"stage": "hover_motion", "detail": mv}
    cand = sel.get("candidate") or ori
    ok_d, mv_d = d._move_linear_candidates(
        arm, [float(v) for v in tcp_target], cand, max_step_m=float(descend_step_m), duration_s=0.6
    )
    if not ok_d:
        return False, {"stage": "descend", "detail": mv_d}
    gr = d.call(
        "grasp_object",
        {
            **d.arm_args(arm),
            "target_force_n": float(force_n),
            "step_percent": 4.0,
            "fine_step_percent": 1.0,
            "expected_width_m": float(expected_width_m),
            "timeout_s": float(grasp_timeout_s),
        },
        text="Close the fingers on the real asset geometry with bounded force feedback.",
    )
    gd = gr.get("data") or {}
    if not d.ok(gr) or gd.get("state") != "force_reached":
        return False, {"stage": "grasp", "detail": gr}
    if float(lift_dz) > 0:
        lr = d.call(
            "move_relative",
            {
                **d.arm_args(arm),
                "dx": 0.0,
                "dy": 0.0,
                "dz": float(lift_dz),
                "duration_s": 0.6,
                "timeout_s": 10.0,
            },
            text="Lift slowly while preserving the commanded grip preload.",
        )
        if not d.ok(lr):
            return False, {"stage": "lift", "detail": lr}
    return True, {"grasp": gr}


def _linear(d: Any, arm: str, xyz: np.ndarray, *, max_step_m: float, duration_s: float) -> dict[str, Any]:
    res = d.call(
        "move_linear",
        {
            **d.arm_args(arm),
            "x": round(float(xyz[0]), 4),
            "y": round(float(xyz[1]), 4),
            "z": round(float(xyz[2]), 4),
            "keep_orientation": True,
            "duration_s": float(duration_s),
            "timeout_s": 14.0,
            "max_step_m": float(max_step_m),
        },
        text="Translate the held object along the planned collision-checked straight path.",
    )
    if not d.ok(res) and DEBUG:
        _dbg("linear failed", xyz.round(4), res.get("error"))
    return res


def POLICY(d: Any) -> tuple[bool, str]:
    """Hold the real USB hub with the left arm and insert the real flash drive."""
    ready = d.call(
        "move_ready",
        {"robot": "right", "duration_s": 1.2, "timeout_s": 12.0},
        text="Move the right arm to its ready pose so the flash drive is unobstructed for observation.",
    )
    if not d.ok(ready):
        return False, "dual_hub_flash_right_ready_failed"
    obs_h = _observe_full(d, "cam_overhead")
    if obs_h is None:
        return False, "dual_hub_flash_hub_observation_failed"
    plane = float(obs_h["plane_z"])
    comps_h = _foreground_components(obs_h)
    hub = _pick_components(comps_h, "hub")
    obs_f = _observe_full(d, "cam_oblique")
    if obs_f is None:
        return False, "dual_hub_flash_flash_observation_failed"
    comps_f = _foreground_components(obs_f)
    flash = _pick_components(comps_f, "flash")
    if hub is None or flash is None:
        _dbg(
            "hub comps",
            [
                (
                    round(c["length"], 4),
                    round(c["width"], 4),
                    round(c["height"], 4),
                    round(c["blue_score"], 1),
                    [round(float(v), 4) for v in c["center_xy"]],
                )
                for c in comps_h
            ],
        )
        _dbg(
            "flash comps",
            [
                (
                    round(c["length"], 4),
                    round(c["width"], 4),
                    round(c["height"], 4),
                    round(c["blue_score"], 1),
                    [round(float(v), 4) for v in c["center_xy"]],
                )
                for c in comps_f
            ],
        )
        return False, "dual_hub_flash_objects_not_detected"

    hub_xy = np.asarray(hub["center_xy"], dtype=float)
    flash_rough = np.asarray(flash["center_xy"], dtype=float)
    hub_axis = np.asarray(hub["axis_long"], dtype=float)
    # Port outward normal is the component of (hub -> flash) perpendicular to
    # the hub's long axis, oriented toward the flash drive.
    dxy = flash_rough - hub_xy
    Lx = np.array([hub_axis[0], hub_axis[1]], dtype=float)
    Lx = Lx / max(float(np.linalg.norm(Lx)), 1e-9)
    v_perp = dxy - float(np.dot(dxy, Lx)) * Lx
    n_out = _horizontal_unit(v_perp)
    n_out_v = np.array([n_out[0], n_out[1], 0.0], dtype=float)
    # local +X axis of the hub / flash (long axis), right-handed with local +Y=-n_out
    lx_v = np.array([-n_out[1], n_out[0], 0.0], dtype=float)
    # Refine the flash origin from the visible steel shell tip (asset-local
    # nose x=-0.03825) and lateral midpoint of the real body silhouette.
    fpts = np.asarray(flash["points"], dtype=float)
    proj_n = fpts[:, :2] @ n_out_v[:2]
    proj_l = fpts[:, :2] @ lx_v[:2]
    lo_n = float(np.percentile(proj_n, 2))
    lo_l, hi_l = np.percentile(proj_l, 2), np.percentile(proj_l, 99)
    origin_along = lo_n + float(-FLASH_SHELL_TIP_LOCAL[0])  # 0.03825 from tip to origin
    lat_mid = 0.5 * (float(lo_l) + float(hi_l))
    flash_xy = origin_along * n_out_v[:2] + lat_mid * lx_v[:2]

    hub_top = float(hub["top_z"])
    hub_len = float(max(hub["length"], hub["width"]))
    _dbg(
        "observed hub",
        hub_xy.round(4),
        "flash origin",
        flash_xy.round(4),
        "n_out",
        n_out,
        "hub_len",
        round(hub_len, 4),
        "hub_top",
        round(hub_top, 4),
    )
    # ---- left arm: clamp the actual hub housing at its ends -----------------
    yaw_left = math.degrees(math.atan2(n_out[1], n_out[0]))
    ori_left = {"approach_pitch_deg": 125.0, "approach_yaw_deg": round(yaw_left, 3), "roll_deg": 0.0}
    adir_left = approach_direction(125.0, yaw_left)
    pad_left = np.array([hub_xy[0], hub_xy[1], hub_top + 0.0015], dtype=float)
    tcp_left = pad_left + 0.0201 * adir_left
    ok_l, det_l = d.grasp_at(
        "left",
        [float(v) for v in tcp_left],
        [ori_left],
        force_n=5.0,
        expected_width_m=float(min(0.099, max(0.088, hub_len))),
        hover_dz=0.060,
        lift_dz=0.0,
        descend_step_m=0.003,
        compensate_offset=False,
        grasp_timeout_s=12.0,
        hover_duration_s=1.2,
    )
    if not ok_l:
        return False, f"dual_hub_flash_left_hold_failed:{det_l.get('stage') if isinstance(det_l, dict) else det_l}"
    _dbg("left hold", hub_xy.round(4), round(hub_top, 4), round(hub_len, 4), round(yaw_left, 1))

    # ---- right arm: grasp the real flash-drive blue body ---------------------
    # Pick orientation is +60 deg from the port normal (reachable throughout
    # pick -> pre-insert -> seat for the right arm) while the jaws clamp the
    # actual blue body symmetrically across its diagonal; the steel shell
    # remains exposed on the -n_out side and the gripper stays clear of the hub.
    base_yaw = math.degrees(math.atan2(n_out[1], n_out[0]))
    yaw_right = base_yaw + 180.0
    if yaw_right > 180.0:
        yaw_right -= 360.0
    pitch_right = 120.0
    ori_right = {"approach_pitch_deg": pitch_right, "approach_yaw_deg": round(yaw_right, 3), "roll_deg": 0.0}
    adir_r = approach_direction(pitch_right, yaw_right)
    jaw_axis = np.array([-math.sin(math.radians(yaw_right)), math.cos(math.radians(yaw_right))], dtype=float)
    pad_z = plane + 0.0125
    # Clamp the centre of the actual blue plastic body (asset-local x=+0.00475).
    body_center_xy = flash_xy + 0.00475 * n_out_v[:2]
    pad_right = np.array([body_center_xy[0], body_center_xy[1], pad_z], dtype=float)
    expected_width = 2.0 * (
        0.024 * abs(float(np.dot(jaw_axis, n_out_v[:2]))) + 0.008 * abs(float(np.dot(jaw_axis, lx_v[:2])))
    )
    tcp_pick_plan = pad_right + 0.0201 * adir_r
    ok_r, det_r = _grasp_tcp(
        d,
        "right",
        tcp_pick_plan,
        ori_right,
        force_n=4.5,
        expected_width_m=float(max(0.010, expected_width)),
        hover_dz=0.075,
        lift_dz=0.070,
        descend_step_m=0.003,
        grasp_timeout_s=12.0,
    )
    if not ok_r:
        return False, f"dual_hub_flash_right_pick_failed:{det_r.get('stage') if isinstance(det_r, dict) else det_r}"
    tp = d.call(
        "get_tcp_pose", d.arm_args("right"), text="Read the held flash-drive TCP pose after the verified pick and lift."
    )
    if not d.ok(tp):
        return False, "dual_hub_flash_tcp_read_failed"
    p_now = np.asarray((tp.get("data") or {}).get("position_m") or [0.0, 0.0, 0.0], dtype=float)

    # Rigid offset from the held flash-drive origin to the TCP at grasp.
    O_obs = np.array([flash_xy[0], flash_xy[1], plane - FLASH_BOTTOM_LOCAL_Z], dtype=float)
    delta_T = tcp_pick_plan - O_obs
    # Estimate the object origin now held by the actual TCP pose.
    O_now = p_now - delta_T

    # ---- insertion geometry from real asset port + shell dimensions ----------
    # hub observed top/body centre is asset origin + HUB_VIS_CENTER_XY.
    hub_origin_xy = hub_xy - HUB_VIS_CENTER_XY[0] * lx_v[:2] - HUB_VIS_CENTER_XY[1] * (-n_out_v[:2])
    port_local = np.array(HUB_PORT_LOCAL, dtype=float)
    P_m = np.array([hub_origin_xy[0], hub_origin_xy[1], plane + port_local[2]], dtype=float)
    P_m[:2] += port_local[0] * lx_v[:2] + (-port_local[1]) * n_out_v[:2]  # local +Y = -n_out
    tip_offset = float(-FLASH_SHELL_TIP_LOCAL[0])  # 0.03825 m from origin to tip
    shell_z_offset = float(FLASH_SHELL_CENTER_LOCAL[2])
    insert_depth = 0.0115
    O_des = np.array(
        [
            P_m[0] + (tip_offset - insert_depth) * n_out_v[0],
            P_m[1] + (tip_offset - insert_depth) * n_out_v[1],
            P_m[2] - shell_z_offset,
        ],
        dtype=float,
    )
    standoff = 0.032
    O_pre = np.array(
        [
            P_m[0] + (tip_offset + standoff) * n_out_v[0],
            P_m[1] + (tip_offset + standoff) * n_out_v[1],
            O_des[2],
        ],
        dtype=float,
    )
    tcp_ins = O_des + delta_T
    tcp_pre = O_pre + delta_T
    high_z = max(float(p_now[2]) + 0.020, float(tcp_ins[2]) + 0.070)
    _dbg(
        "targets",
        "flash",
        flash_xy.round(4),
        "n_out",
        n_out,
        "pm",
        P_m.round(4),
        "odes",
        O_des.round(4),
        "tcp_ins",
        tcp_ins.round(4),
        "p_now",
        p_now.round(4),
        "O_now",
        O_now.round(4),
    )

    # Transit high and clear of the held hub, then align outside the port.
    if not d.ok(
        _linear(d, "right", np.array([tcp_pre[0], tcp_pre[1], high_z], dtype=float), max_step_m=0.004, duration_s=1.4)
    ):
        return False, "dual_hub_flash_right_transit_failed"
    ok_pre, mv_pre = d.plan_move(
        "right", [float(tcp_pre[0]), float(tcp_pre[1]), float(tcp_pre[2])], [ori_right], duration_s=1.2, timeout_s=14.0
    )
    if not ok_pre:
        _dbg("pre plan failed", mv_pre.get("error"))
        return False, "dual_hub_flash_right_pre_descend_failed"
    if not d.ok(
        _linear(
            d, "right", np.array([tcp_ins[0], tcp_ins[1], tcp_ins[2]], dtype=float), max_step_m=0.0015, duration_s=1.8
        )
    ):
        return False, "dual_hub_flash_right_insert_failed"
    # Keep the grasp closed and hold the seated pose for the post-action checks.
    return True, ""


# --------------------------------------------------------------------------- #
# Independent verifier (simulator/evaluation state only; no policy evidence)
# --------------------------------------------------------------------------- #


def _asset_body(eng: Any, asset_token: str) -> tuple[int, str] | tuple[None, None]:
    import mujoco

    for gid in range(int(eng.model.ngeom)):
        nm = mujoco.mj_id2name(eng.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if asset_token in nm:
            bid = int(eng.model.geom_bodyid[gid])
            bname = mujoco.mj_id2name(eng.model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
            return bid, bname
    return None, None


def _names(eng: Any, gid: int) -> tuple[str, str]:
    import mujoco

    gname = mujoco.mj_id2name(eng.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
    bid = int(eng.model.geom_bodyid[gid])
    bname = mujoco.mj_id2name(eng.model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
    return gname, bname


def _is_gripper(body_name: str, geom_name: str, arm: str) -> bool:
    s = f"{body_name} {geom_name}".lower()
    if "gripper" not in s:
        return False
    prefix = f"{str(arm).lower()}__"
    return str(body_name or "").lower().startswith(prefix) or str(geom_name or "").lower().startswith(prefix)


def _quat_angle_deg(q1: Any, q2: Any) -> float:
    a = np.asarray(q1, dtype=float)
    b = np.asarray(q2, dtype=float)
    na = float(np.linalg.norm(a)) or 1.0
    nb = float(np.linalg.norm(b)) or 1.0
    d = abs(float(np.dot(a / na, b / nb)))
    return math.degrees(2.0 * math.acos(max(-1.0, min(1.0, d))))


def VERIFIER(app: Any, task: dict[str, Any], result: Any, init_pose: dict[str, Any] | None) -> dict[str, Any]:
    """Verify real left hub contacts/drift and right flash USB-shell insertion."""
    eng = app.engine
    checks: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {}
    hub_bid, hub_name = _asset_body(eng, "usb_hub_tight_4port")
    flash_bid, flash_name = _asset_body(eng, "usb_flash_drive")
    ok_hold = False
    ok_insert = False
    ok_right_grip = False

    # ---- contact evidence ---------------------------------------------------- #
    left_contacts: list[dict[str, Any]] = []
    right_body_contacts: list[dict[str, Any]] = []
    right_gripper_geoms: set[str] = set()
    flash_hub_contacts = 0
    if hub_bid is not None and flash_bid is not None:
        for i in range(int(eng.data.ncon)):
            ct = eng.data.contact[i]
            g1, g2 = int(ct.geom1), int(ct.geom2)
            b1 = int(eng.model.geom_bodyid[g1])
            b2 = int(eng.model.geom_bodyid[g2])
            n1, nm1 = _names(eng, g1)
            n2, nm2 = _names(eng, g2)
            # left gripper vs hub body
            if b1 == hub_bid and b2 != hub_bid:
                if _is_gripper(nm2, n2, "left"):
                    left_contacts.append(
                        {"geom": n2, "body": nm2, "hub_geom": n1, "penetration_m": round(float(ct.dist), 5)}
                    )
            elif b2 == hub_bid and b1 != hub_bid:
                if _is_gripper(nm1, n1, "left"):
                    left_contacts.append(
                        {"geom": n1, "body": nm1, "hub_geom": n2, "penetration_m": round(float(ct.dist), 5)}
                    )
            # right gripper vs flash body (blue body collider specifically)
            if b1 == flash_bid and b2 != flash_bid:
                if _is_gripper(nm2, n2, "right"):
                    right_gripper_geoms.add(n2)
                    right_body_contacts.append(
                        {"geom": n2, "body": nm2, "flash_geom": n1, "penetration_m": round(float(ct.dist), 5)}
                    )
            elif b2 == flash_bid and b1 != flash_bid:
                if _is_gripper(nm1, n1, "right"):
                    right_gripper_geoms.add(n1)
                    right_body_contacts.append(
                        {"geom": n1, "body": nm1, "flash_geom": n2, "penetration_m": round(float(ct.dist), 5)}
                    )
            # flash vs hub contacts (shell entering the port)
            if (b1 == hub_bid and b2 == flash_bid) or (b1 == flash_bid and b2 == hub_bid):
                flash_hub_contacts += 1

    # ---- left hold: contacts + drift on the real hub ------------------------- #
    pose_h = eng.body_pose(hub_name) if hub_name else None
    if pose_h and init_pose and init_pose.get("position_m") is not None:
        drift = math.dist(pose_h["position_m"], init_pose["position_m"])
        rot_drift = _quat_angle_deg(
            pose_h.get("quaternion_wxyz") or [1, 0, 0, 0], init_pose.get("quaternion_wxyz") or [1, 0, 0, 0]
        )
        max_drift = 0.050
        max_rot = 25.0
        contacts_ok = len(left_contacts) >= 2
        drift_ok = bool(drift <= max_drift and rot_drift <= max_rot)
        ok_hold = bool(contacts_ok and drift_ok)
        metrics.update(
            {
                "left_hold_contact_count": len(left_contacts),
                "left_hold_geoms": sorted({c["geom"] for c in left_contacts})[:8],
                "hub_drift_m": round(float(drift), 4),
                "hub_rotation_drift_deg": round(float(rot_drift), 2),
            }
        )
        checks.append(
            {
                "id": "dual_hub_flash_left_arm_holds_real_hub",
                "passed": ok_hold,
                "evidence": {
                    "contacts": len(left_contacts),
                    "contact_pairs": left_contacts[:4],
                    "hub_drift_m": round(float(drift), 4),
                    "max_drift_m": max_drift,
                    "hub_rotation_drift_deg": round(float(rot_drift), 2),
                    "max_rotation_drift_deg": max_rot,
                },
            }
        )
    else:
        checks.append(
            {
                "id": "dual_hub_flash_left_arm_holds_real_hub",
                "passed": False,
                "evidence": {"reason": "hub_pose_unavailable"},
            }
        )

    # ---- right gripper still holds the actual flash body --------------------- #
    body_contact_geoms = [c for c in right_body_contacts if "body" in (c.get("flash_geom") or "").lower()]
    ok_right_grip = bool(len(body_contact_geoms) >= 2 and len(right_gripper_geoms) >= 1)
    metrics.update(
        {
            "right_flash_body_contacts": len(body_contact_geoms),
            "right_flash_contact_geoms": sorted(right_gripper_geoms)[:8],
            "right_flash_total_contacts": len(right_body_contacts),
        }
    )
    checks.append(
        {
            "id": "dual_hub_flash_right_holds_real_flash_body",
            "passed": ok_right_grip,
            "evidence": {
                "body_contacts": len(body_contact_geoms),
                "total_contacts": len(right_body_contacts),
                "pairs": right_body_contacts[:4],
            },
        }
    )

    # ---- insertion geometry from real hub port + real flash shell ------------ #
    pose_f = eng.body_pose(flash_name) if flash_name else None
    if pose_h and pose_f:
        R_h = quat_to_mat(np.asarray(pose_h.get("quaternion_wxyz") or [1, 0, 0, 0], dtype=float))
        R_f = quat_to_mat(np.asarray(pose_f.get("quaternion_wxyz") or [1, 0, 0, 0], dtype=float))
        p_h = np.asarray(pose_h["position_m"], dtype=float)
        p_f = np.asarray(pose_f["position_m"], dtype=float)
        mouth = p_h + R_h @ np.asarray(HUB_PORT_LOCAL, dtype=float)
        normal_out = R_h @ np.asarray(HUB_PORT_NORMAL_LOCAL, dtype=float)
        normal_out = normal_out / max(float(np.linalg.norm(normal_out)), 1e-9)
        shell_c = p_f + R_f @ np.asarray(FLASH_SHELL_CENTER_LOCAL, dtype=float)
        shell_t = p_f + R_f @ np.asarray(FLASH_SHELL_TIP_LOCAL, dtype=float)
        nose = R_f @ np.asarray(FLASH_NOSE_LOCAL, dtype=float)
        nose = nose / max(float(np.linalg.norm(nose)), 1e-9)
        in_dir = -normal_out
        tip_rel = shell_t - mouth
        center_rel = shell_c - mouth
        tip_depth = float(-np.dot(tip_rel, normal_out))
        center_depth = float(-np.dot(center_rel, normal_out))
        lateral_tip_vec = tip_rel - float(np.dot(tip_rel, normal_out)) * normal_out
        lateral_center_vec = center_rel - float(np.dot(center_rel, normal_out)) * normal_out
        lateral_tip = float(np.linalg.norm(lateral_tip_vec))
        lateral_center = float(np.linalg.norm(lateral_center_vec))
        axis_dot = float(np.dot(nose, in_dir))
        depth_min, depth_max = 0.003, 0.020
        max_lateral = 0.009
        min_axis_dot = 0.85
        ok_insert = bool(
            depth_min <= tip_depth <= depth_max and lateral_tip <= max_lateral and axis_dot >= min_axis_dot
        )
        metrics.update(
            {
                "port_mouth_m": [round(float(v), 4) for v in mouth],
                "port_normal_out": [round(float(v), 4) for v in normal_out],
                "shell_center_m": [round(float(v), 4) for v in shell_c],
                "shell_tip_m": [round(float(v), 4) for v in shell_t],
                "insertion_tip_depth_m": round(tip_depth, 4),
                "insertion_center_depth_m": round(center_depth, 4),
                "lateral_error_m": round(lateral_tip, 4),
                "lateral_center_error_m": round(lateral_center, 4),
                "shell_axis_dot_insert_dir": round(axis_dot, 3),
                "flash_hub_contact_count": flash_hub_contacts,
            }
        )
        checks.append(
            {
                "id": "dual_hub_flash_shell_seated_in_real_port",
                "passed": ok_insert,
                "evidence": {
                    "insertion_tip_depth_m": round(tip_depth, 4),
                    "insertion_center_depth_m": round(center_depth, 4),
                    "depth_range_m": [depth_min, depth_max],
                    "lateral_error_m": round(lateral_tip, 4),
                    "max_lateral_m": max_lateral,
                    "shell_axis_dot_insert_dir": round(axis_dot, 3),
                    "min_axis_dot": min_axis_dot,
                    "flash_hub_contacts": flash_hub_contacts,
                },
            }
        )
    else:
        checks.append(
            {
                "id": "dual_hub_flash_shell_seated_in_real_port",
                "passed": False,
                "evidence": {"reason": "hub_or_flash_pose_unavailable"},
            }
        )

    ok = bool(ok_hold and ok_insert and ok_right_grip)
    return {"ok": ok, "checks": checks, "metrics": metrics}
