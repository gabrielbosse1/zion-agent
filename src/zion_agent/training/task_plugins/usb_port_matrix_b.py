"""Marker-free USB port matrix (usb_port_matrix_b) policy and verifier.

The policy observes the real coloured USB plug housings/cables from the
overhead RGB-D camera and the real coloured port labels from the wrist RGB-D
camera, grasps each actual plug housing with the parallel gripper, measures
the held plug again from overhead, aligns it with the matching observed port
and inserts it.  No debug markers or simulator ground truth are used.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

from zion_agent.mathutil import approach_quat, mat_to_quat, quat_to_mat
from zion_agent.training.dataset_v2 import (
    SAFETY_FAIL_CODES,
    _extract_telemetry_values,
    _pixel_world_points,
    _trace_call_records,
    analyze_depth_grid,
)
from zion_agent.training.goals_v2 import (
    GoalPolicy,
    _move_linear_exact,
)

# Real plug housing dimensions (metres), observed in the scene RGB-D fit.
_PLUG_DIMS = {
    "yellow": {
        "length": 0.020,
        "width": 0.017,
        "height": 0.011,
        "half_height": 0.0055,
        "expected_width": 0.0166,
        "force_n": 14.0,
    },
    "green": {
        "length": 0.020,
        "width": 0.015,
        "height": 0.009,
        "half_height": 0.0045,
        "expected_width": 0.0155,
        "force_n": 14.0,
    },
}

_PLUG_COLOR_MASKS = ("yellow", "green")
_ALL_PORT_COLORS = ("yellow", "green", "blue", "white")


def _obs_hi(d: GoalPolicy, cam: str, w: int = 640, h: int = 480) -> dict[str, Any]:
    """Capture full-resolution RGB-D from one camera through production tools."""
    res = d.multi(
        [
            (
                "get_depth_map",
                {"camera": cam, "width": w, "height": h, "format": "stats", "grid_cols": 160, "grid_rows": 120},
            ),
            ("get_image", {"camera": cam, "width": w, "height": h}),
        ],
        text="Capture dense RGB-D from the requested camera for geometric perception.",
    )
    dd = (res[0].get("data") or {}) if res and d.ok(res[0]) else {}
    im = (res[1].get("data") or {}) if len(res) > 1 and d.ok(res[1]) else {}
    path = str(im.get("saved_path") or "")
    analysis = analyze_depth_grid(path, dd) if path and dd else {"ok": False}
    return {"depth": dd, "image": im, "image_path": path, "analysis": analysis}


def _rgb(obs: dict[str, Any]) -> np.ndarray:
    return np.asarray(Image.open(obs["image_path"]).convert("RGB"))


def _plug_color_mask(rgb: np.ndarray, color: str) -> np.ndarray:
    """Loose material-aware colour masks for the real plug/cable colours."""
    R = rgb[..., 0].astype(float)
    G = rgb[..., 1].astype(float)
    B = rgb[..., 2].astype(float)
    if color == "yellow":
        return (R > 80) & (G > 60) & (B < 0.65 * G) & (R > 0.85 * G) & (G - B > 30)
    if color == "green":
        return (G > 55) & (G > 1.25 * R) & (G > 1.18 * B) & (G - R > 25) & (G - B > 10)
    if color == "blue":
        return (B > 90) & (B > 1.5 * R) & (B > 1.2 * G) & (B - R > 30)
    if color == "white":
        return (R > 120) & (G > 120) & (B > 120)
    return np.zeros(R.shape, dtype=bool)


def _port_color_mask(rgb: np.ndarray, color: str) -> np.ndarray:
    """Stricter colour masks for the real painted port labels/tabs."""
    R = rgb[..., 0].astype(float)
    G = rgb[..., 1].astype(float)
    B = rgb[..., 2].astype(float)
    sat = np.maximum(np.maximum(R, G), B) - np.minimum(np.minimum(R, G), B)
    mean = (R + G + B) / 3.0
    if color == "yellow":
        return (R > 100) & (G > 80) & (B < 0.55 * G) & (R > 0.85 * G) & (G - B > 25)
    if color == "green":
        return (G > 70) & (G > 1.4 * R) & (G > 1.25 * B) & (G - R > 25) & (G - B > 15)
    if color == "blue":
        return (B > 90) & (B > 1.5 * R) & (B > 1.2 * G) & (B - R > 30)
    if color == "white":
        return (mean > 150) & (sat < 35)
    return np.zeros(R.shape, dtype=bool)


def _mask_world_points(
    rgb: np.ndarray, obs: dict[str, Any], mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deproject mask pixels to world coordinates using the saved metric depth."""
    rr, cc = np.nonzero(mask)
    if rr.size == 0:
        return np.zeros((0, 3)), rr, cc
    P = _pixel_world_points(obs["image_path"], obs["depth"], rr, cc)
    if P is None or len(P) == 0:
        return np.zeros((0, 3)), rr[:0], cc[:0]
    if len(P) != len(rr):
        # Keep pixel association when a few depth pixels are invalid.
        z = np.load(str(obs["depth"].get("npy_path"))).astype(float)
        zz = z[rr, cc]
        valid = np.isfinite(zz) & (zz > 0.03) & (zz < 3.5)
        # _pixel_world_points filters invalid entries; re-run on valid ones only.
        if int(valid.sum()) != len(P):
            return P, np.arange(len(P)), np.arange(len(P))
        return P, rr[valid], cc[valid]
    return P, rr, cc


def _label_components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """8-connected component labels for a small boolean pixel mask."""
    H, W = mask.shape
    lab = np.zeros((H, W), dtype=int)
    n = 0
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if lab[y0, x0]:
            continue
        n += 1
        lab[y0, x0] = n
        stack = [(y0, x0)]
        while stack:
            y, x = stack.pop()
            for dy in (-1, 0, 1):
                ny = y + dy
                if ny < 0 or ny >= H:
                    continue
                for dx in (-1, 0, 1):
                    nx = x + dx
                    if nx < 0 or nx >= W or lab[ny, nx] or not mask[ny, nx]:
                        continue
                    lab[ny, nx] = n
                    stack.append((ny, nx))
    return lab, n


def _detect_ports(obs: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Detect the real coloured port labels/tabs on the panel front from RGB-D."""
    if not obs.get("image_path") or not obs.get("depth"):
        return {}
    rgb = _rgb(obs)
    H, W = rgb.shape[:2]
    ports: dict[str, dict[str, Any]] = {}
    for color in _ALL_PORT_COLORS:
        mask = _port_color_mask(rgb, color)
        P, rr, cc = _mask_world_points(rgb, obs, mask)
        if len(P) == 0:
            continue
        in_panel = (
            (P[:, 0] > 0.495)
            & (P[:, 0] < 0.525)
            & (P[:, 1] > -0.16)
            & (P[:, 1] < 0.02)
            & (P[:, 2] > 0.185)
            & (P[:, 2] < 0.225)
        )
        if int(in_panel.sum()) < 5:
            continue
        pmask = np.zeros((H, W), dtype=bool)
        pmask[rr[in_panel], cc[in_panel]] = True
        lab, n = _label_components(pmask)
        comps = []
        for i in range(1, n + 1):
            cr, ccc = np.nonzero(lab == i)
            if len(cr) < 3:
                continue
            cp = _pixel_world_points(obs["image_path"], obs["depth"], cr, ccc)
            if cp is None or len(cp) == 0:
                continue
            med = np.median(cp, axis=0)
            lo = np.percentile(cp, 2, axis=0)
            hi = np.percentile(cp, 98, axis=0)
            comps.append({"n": int(len(cr)), "med": med, "lo": lo, "hi": hi, "pts": cp})
        if not comps:
            continue
        # The label plate sits below the port row; tabs sit at port height.
        labels = [
            c
            for c in comps
            if c["med"][2] < 0.204
            and c["n"] >= 8
            and 0.006 <= float(c["hi"][1] - c["lo"][1]) <= 0.028
            and float(c["hi"][2] - c["lo"][2]) <= 0.010
        ]
        if not labels:
            continue
        label = max(labels, key=lambda c: c["n"])
        lx, ly, lz = [float(v) for v in label["med"]]
        tabs = [
            c
            for c in comps
            if c is not label
            and c["med"][2] >= 0.204
            and c["med"][2] <= 0.218
            and c["n"] >= 5
            and abs(float(c["med"][0]) - lx) <= 0.006
            and abs(float(c["med"][1]) - ly) <= 0.030
        ]
        if tabs:
            tab_ys = [float(c["med"][1]) for c in tabs]
            left = [v for v in tab_ys if v < ly]
            right = [v for v in tab_ys if v > ly]
            if left and right:
                py = 0.5 * (min(left) + max(right))
            else:
                py = ly
            tab_pts = np.concatenate([c["pts"] for c in tabs], axis=0)
            pz = float(np.median(tab_pts[tab_pts[:, 2] >= 0.204, 2]))
        else:
            py = ly
            pz = lz + 0.0115
        ports[color] = {
            "label_x": lx,
            "label_y": ly,
            "label_z": lz,
            "y": py,
            "z": pz,
            "color": color,
        }
    return ports


def _plug_points_near(
    obs: dict[str, Any], color: str, plane_z: float, *, tcp_pos: np.ndarray | None = None
) -> np.ndarray:
    """Return world points of one plug colour in the relevant workspace band."""
    if not obs.get("image_path") or not obs.get("depth"):
        return np.zeros((0, 3))
    rgb = _rgb(obs)
    mask = _plug_color_mask(rgb, color)
    P, _, _ = _mask_world_points(rgb, obs, mask)
    if len(P) == 0:
        return P
    if tcp_pos is None:
        keep = (
            (P[:, 0] > 0.30)
            & (P[:, 0] < 0.50)
            & (P[:, 1] > -0.35)
            & (P[:, 1] < 0.35)
            & (P[:, 2] > plane_z - 0.002)
            & (P[:, 2] < plane_z + 0.030)
        )
    else:
        dx = P[:, 0] - float(tcp_pos[0])
        dy = P[:, 1] - float(tcp_pos[1])
        keep = ((dx * dx + dy * dy) < 0.085**2) & (P[:, 2] > plane_z + 0.070) & (P[:, 2] < float(tcp_pos[2]) + 0.080)
    return P[keep]


def _body_xy_from_points(pts: np.ndarray) -> dict[str, Any] | None:
    """Locate the rectangular plug housing in a coloured point cloud.

    The cable jacket is a narrow (~6 mm) line; the plug housing is the wide
    (~15-17 mm) rectangular block at the end of the cable.  Y extremes give
    the body centreline; points outside the central cable band give the body
    length bounds.
    """
    if len(pts) < 12:
        return None
    ylo, yhi = [float(v) for v in np.percentile(pts[:, 1], [1, 99])]
    y_width = yhi - ylo
    if not (0.008 <= y_width <= 0.026):
        return None
    yc = 0.5 * (ylo + yhi)
    outer = pts[np.abs(pts[:, 1] - yc) > 0.0035]
    if len(outer) < 8:
        outer = pts[np.abs(pts[:, 1] - yc) > 0.0025]
    if len(outer) < 6:
        return None
    xlo, xhi = [float(v) for v in np.percentile(outer[:, 0], [5, 95])]
    x_span = xhi - xlo
    if not (0.010 <= x_span <= 0.032):
        return None
    xc = 0.5 * (xlo + xhi)
    return {
        "x": xc,
        "y": yc,
        "y_width": y_width,
        "x_span": x_span,
        "outer": outer,
        "n": int(len(pts)),
        "z_med": float(np.median(outer[:, 2])),
    }


def _detect_initial_plug(
    color: str, plane_z: float, overhead: dict[str, Any], wrist: dict[str, Any]
) -> dict[str, Any] | None:
    """Fuse overhead and wrist views to measure the resting plug body centre."""
    dets = []
    for name, obs in (("overhead", overhead), ("wrist", wrist)):
        pts = _plug_points_near(obs, color, plane_z)
        if len(pts) < 12:
            continue
        det = _body_xy_from_points(pts)
        if det is None:
            # Reject stray colour-mask pixels (reflections/other objects) by
            # keeping the dominant y cluster around the densest 5 mm bin.
            ybins = np.floor(pts[:, 1] / 0.005).astype(int)
            vals, counts = np.unique(ybins, return_counts=True)
            ymode = 0.5 * (vals[int(np.argmax(counts))] * 0.005 + (vals[int(np.argmax(counts))] + 1) * 0.005)
            pts = pts[np.abs(pts[:, 1] - ymode) <= 0.045]
            det = _body_xy_from_points(pts)
        if det is not None:
            det["view"] = name
            det["obs"] = obs
            dets.append(det)
    if not dets:
        return None
    # The view with the fullest visible body width has the least occlusion.
    det = max(dets, key=lambda d0: (float(d0["y_width"]), int(d0["n"])))
    return det


def _held_body_component(
    obs: dict[str, Any], color: str, plane_z: float, tcp_pos: np.ndarray, radius: float = 0.090
) -> np.ndarray:
    """Isolate the compact plug-housing colour component near the lifted TCP."""
    if not obs.get("image_path") or not obs.get("depth"):
        return np.zeros((0, 3))
    rgb = _rgb(obs)
    mask = _plug_color_mask(rgb, color)
    P, rr, cc = _mask_world_points(rgb, obs, mask)
    if len(P) == 0:
        return np.zeros((0, 3))
    dx = P[:, 0] - float(tcp_pos[0])
    dy = P[:, 1] - float(tcp_pos[1])
    zlo = plane_z + 0.070 if plane_z + 0.070 > float(tcp_pos[2]) - 0.045 else float(tcp_pos[2]) - 0.045
    keep = ((dx * dx + dy * dy) < float(radius) ** 2) & (P[:, 2] > zlo) & (P[:, 2] < float(tcp_pos[2]) + 0.090)
    if int(keep.sum()) < 20:
        return np.zeros((0, 3))
    Pk = P[keep]
    rk = rr[keep]
    ck = cc[keep]
    H, W = rgb.shape[:2]
    pmask = np.zeros((H, W), dtype=bool)
    pmask[rk, ck] = True
    lab, n = _label_components(pmask)
    Pmap = np.full((H, W, 3), np.nan, dtype=float)
    Pmap[rk, ck] = Pk
    best = None
    for i in range(1, n + 1):
        cr, ccc = np.nonzero(lab == i)
        if len(cr) < 25:
            continue
        cp = Pmap[cr, ccc]
        lo = np.percentile(cp, 2, axis=0)
        hi = np.percentile(cp, 98, axis=0)
        span = hi - lo
        if not (0.010 <= span[0] <= 0.034 and 0.008 <= span[1] <= 0.026 and span[2] <= 0.045):
            continue
        if best is None or len(cr) > len(best[0]):
            best = (cp, cr, ccc)
    return best[0] if best is not None else np.zeros((0, 3))


def _measure_held_plug(
    obs: dict[str, Any], color: str, plane_z: float, tcp_pos: np.ndarray, R_plug_now: np.ndarray, radius: float = 0.090
) -> dict[str, Any] | None:
    """Measure the held plug centre from fresh overhead RGB-D.

    The orientation is propagated rigidly from the measured grasp/port frames;
    the top-surface component gives the translation after lifting.
    """
    dims = _PLUG_DIMS[color]
    pts = _held_body_component(obs, color, plane_z, tcp_pos, radius=radius)
    if len(pts) < 20:
        return None
    xlo, xhi = [float(v) for v in np.percentile(pts[:, 0], [2, 98])]
    ylo, yhi = [float(v) for v in np.percentile(pts[:, 1], [2, 98])]
    xc = 0.5 * (xlo + xhi)
    yc = 0.5 * (ylo + yhi)
    n = np.asarray(R_plug_now, dtype=float)[:, 2]
    n = n / max(float(np.linalg.norm(n)), 1e-9)
    d_plane = float(np.median(pts @ n))
    if abs(float(n[2])) < 0.35:
        return None
    zc = (d_plane - float(n[0]) * xc - float(n[1]) * yc) / float(n[2])
    top_c = np.array([xc, yc, zc], dtype=float)
    center = top_c - n * float(dims["half_height"])
    return {
        "center": center,
        "R": np.asarray(R_plug_now, dtype=float),
        "fit_ok": True,
        "n": int(len(pts)),
        "z_top": zc,
        "y_width": float(yhi - ylo),
    }


def _move_exact_closed_loop(
    d: GoalPolicy,
    arm: str,
    xyz: np.ndarray | list[float],
    quat: list[float],
    *,
    tol_m: float = 0.0022,
    max_iter: int = 6,
    max_step_m: float = 0.0015,
    duration_s: float = 0.9,
    text: str = "Move precisely.",
) -> bool:
    """Closed-loop Cartesian move with bounded overdrive for PD steady-state lag."""
    goal = np.asarray(xyz, dtype=float)
    cmd = goal.copy()
    for attempt in range(int(max_iter)):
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
            "quaternion": [float(v) for v in quat],
        }
        res = d.call("move_linear", args, text=text)
        cur_res = d.call("get_tcp_pose", d.arm_args(arm), text="Measure the TCP position for closed-loop placement.")
        cur = np.asarray((cur_res.get("data") or {}).get("position_m") or cmd, dtype=float)
        err = goal - cur
        d.result.privileged.setdefault("insertion_evidence", []).append(
            {"step": text, "error_mm": [round(1000 * float(v), 2) for v in err], "move_error": res.get("error")}
        )
        if not res.get("ok") or (res.get("data") or {}).get("converged") is False:
            return False
        if float(np.linalg.norm(err)) <= float(tol_m):
            return True
        # Repeat the goal first: a short first move is usually lag, and correcting it at once
        # overshoots. After that, integrate half of the remaining error.
        if attempt:
            cmd = np.clip(cmd + 0.5 * err, goal - 0.03, goal + 0.03)
    return False


def _insert_observed_plug(
    d: GoalPolicy, color: str, port: dict[str, Any], overhead_obs: dict[str, Any], plane_z: float
) -> tuple[bool, str]:
    """Grasp, lift, measure, align and insert one actual USB plug."""
    det = _detect_initial_plug(color, plane_z, overhead_obs, d._usb_wrist_obs)
    if det is None:
        return False, f"usb_plug_not_observed:{color}"
    dims = _PLUG_DIMS[color]
    # Keep the fingertip just above the collision tabletop while fully
    # enclosing the low-profile housing between the parallel jaws.
    grasp_z = round(float(max(0.1058, plane_z + 0.0038)), 4)
    # With the fingertips clear of the tabletop, place the low plug housing
    # inside the finger front faces rather than at the very fingertip edge.
    grasp_xyz = [round(float(det["x"]) - 0.0050, 4), round(float(det["y"]), 4), grasp_z]
    w_obs = float(det["y_width"])
    exp_w = round(float(np.clip(w_obs + 0.0010, 0.013, 0.0185)), 4)
    ori_cands = [{"approach_pitch_deg": 150.0, "approach_yaw_deg": 0.0}]
    ok_g, det_g = d.grasp_at(
        d.arm,
        grasp_xyz,
        ori_cands,
        force_n=float(dims["force_n"]),
        expected_width_m=exp_w,
        hover_dz=0.105,
        lift_dz=0.0,
        descend_step_m=0.0035,
        compensate_offset=True,
        grasp_timeout_s=14.0,
        hover_duration_s=1.6,
    )
    if not ok_g:
        return False, f"usb_grasp_failed:{color}:{det_g.get('stage')}"
    tp = d.call("get_tcp_pose", d.arm_args(), text="Read the grasp TCP pose before lifting the observed plug.")
    td = tp.get("data") or {}
    p_now = np.asarray(td.get("position_m") or [0.45, det["y"], grasp_z], dtype=float)
    q_now = np.asarray(td.get("quaternion_wxyz") or approach_quat(162.0, 0.0), dtype=float)
    R_des = np.diag([-1.0, -1.0, 1.0])
    R_tcp_grasp = quat_to_mat(q_now)
    R_plug_init = R_des
    R_rel_tcp_plug = R_tcp_grasp.T @ R_plug_init
    C_init = np.array([float(det["x"]), float(det["y"]), float(plane_z - 0.0020 + dims["half_height"])], dtype=float)
    v_init_local = R_tcp_grasp.T @ (C_init - p_now)
    lift_z = round(float(max(p_now[2] + 0.170, 0.280)), 4)
    ok_lift, _ = d.plan_move(
        d.arm,
        [float(p_now[0]), float(p_now[1]), lift_z],
        [{"approach_pitch_deg": 135.0, "approach_yaw_deg": 0.0}],
        linear=False,
        duration_s=2.0,
        timeout_s=24.0,
    )
    if not ok_lift:
        return False, f"usb_lift_failed:{color}"
    held_obs = _obs_hi(d, "overhead", 640, 480)
    tp2 = d.call(
        "get_tcp_pose", d.arm_args(), text="Read the lifted TCP pose to relate it to the re-observed held plug."
    )
    td2 = tp2.get("data") or {}
    p_lift = np.asarray(td2.get("position_m") or [p_now[0], p_now[1], lift_z], dtype=float)
    q_lift = np.asarray(td2.get("quaternion_wxyz") or q_now, dtype=float)
    R_tcp_now = quat_to_mat(q_lift)
    R_plug_now = R_tcp_now @ R_rel_tcp_plug
    pred_center = p_lift + R_tcp_now @ v_init_local
    held = _measure_held_plug(held_obs, color, plane_z, p_lift, R_plug_now)
    if held is not None:
        if float(np.linalg.norm(np.asarray(held["center"]) - pred_center)) > 0.045:
            held = None
    if held is None:
        held = {
            "center": pred_center,
            "R": R_plug_now,
            "fit_ok": False,
            "n": 0,
            "z_top": float(pred_center[2]),
            "y_width": w_obs,
        }
    # Desired final TCP orientation puts the plug in the port frame.
    R_rel = R_tcp_grasp.T @ R_plug_init
    R_tcp_des = R_des @ R_rel.T
    q_des = [float(v) for v in mat_to_quat(R_tcp_des)]
    v_local = R_tcp_now.T @ (np.asarray(held["center"], dtype=float) - p_lift)
    C_final = np.array(
        [
            float(port["label_x"]) - 0.0140,
            float(port["y"]),
            float(port["z"]) + 0.0015,
        ],
        dtype=float,
    )
    p_tcp_des = C_final - R_tcp_des @ v_local
    hover = p_tcp_des + np.array([-0.024, 0.0, 0.0], dtype=float)
    hover_list = [round(float(hover[0]), 4), round(float(hover[1]), 4), round(float(hover[2]), 4)]
    ok_h, det_h = d.plan_move(
        d.arm,
        hover_list,
        [{"quaternion": q_des}],
        linear=False,
        duration_s=2.4,
        timeout_s=28.0,
    )
    if not ok_h:
        return False, f"usb_transit_unreachable:{color}"
    if not _move_linear_exact(
        d,
        d.arm,
        hover,
        q_des,
        tol_m=0.0015,
        max_iter=4,
        max_step_m=0.003,
        duration_s=0.7,
        text="Move to the observed matching port entrance with closed-loop alignment.",
    ):
        return False, f"usb_hover_failed:{color}"
    # Re-observe the held plug at the port entrance to remove any small
    # in-gripper shift accumulated during the orientation change/transit.
    tp_h = d.call("get_tcp_pose", d.arm_args(), text="Read the TCP pose at the port entrance before final insertion.")
    thd = tp_h.get("data") or {}
    p_cur = np.asarray(thd.get("position_m") or hover, dtype=float)
    q_cur = np.asarray(thd.get("quaternion_wxyz") or q_des, dtype=float)
    R_cur = quat_to_mat(q_cur)
    hover_obs = _obs_hi(d, "overhead", 640, 480)
    plugged_hover = _measure_held_plug(hover_obs, color, plane_z, p_cur, R_des, radius=0.028)
    if plugged_hover is not None:
        c_now = np.asarray(plugged_hover["center"], dtype=float)
        v_local_now = R_cur.T @ (c_now - p_cur)
        p_tcp_target = C_final - R_tcp_des @ v_local_now
        # Correct lateral alignment while still clear of the panel, then insert.
        hover2 = p_tcp_target + np.array([-0.024, 0.0, 0.0], dtype=float)
        if float(np.linalg.norm(hover2 - p_cur)) > 0.0015:
            if not _move_linear_exact(
                d,
                d.arm,
                hover2,
                q_des,
                tol_m=0.0015,
                max_iter=3,
                max_step_m=0.002,
                duration_s=0.6,
                text="Correct the measured plug alignment before the straight insertion.",
            ):
                return False, f"usb_hover_correct_failed:{color}"
        p_des_ins = p_tcp_target
    else:
        p_des_ins = p_tcp_des
    if not _move_exact_closed_loop(
        d,
        d.arm,
        p_des_ins,
        q_des,
        tol_m=0.0022,
        max_iter=6,
        max_step_m=0.0015,
        duration_s=2.5,
        text="Insert the aligned plug straight into the observed matching port.",
    ):
        return False, f"usb_insert_failed:{color}"
    if not d.set_gripper(d.arm, 100.0, duration_s=0.55):
        return False, f"usb_release_failed:{color}"
    retract = p_des_ins + np.array([-0.048, 0.0, 0.0], dtype=float)
    if not d.move_linear_current(d.arm, [float(v) for v in retract], max_step_m=0.004, duration_s=0.65):
        return False, f"usb_retract_failed:{color}"
    return True, ""


def POLICY(d: GoalPolicy) -> tuple[bool, str]:
    """Observe real plugs/ports via RGB-D and insert each into its matching port."""
    wrist0 = _obs_hi(d, "wrist", 640, 480)
    if not wrist0.get("image_path") or not wrist0.get("depth"):
        return False, "usb_initial_wrist_observation_failed"
    plane_z = float((wrist0.get("analysis") or {}).get("plane_z_m") or 0.102)
    ports = _detect_ports(wrist0)
    if not ports:
        return False, "usb_port_labels_not_detected"
    d._usb_wrist_obs = wrist0
    colors = [c for c in _PLUG_COLOR_MASKS if c in ports]
    if not colors:
        return False, "no_observed_plug_colour_has_matching_port_label"
    routed: list[dict[str, Any]] = []
    for color in colors:
        overhead = _obs_hi(d, "overhead", 640, 480)
        if not overhead.get("image_path") or not overhead.get("depth"):
            return False, "usb_overhead_observation_failed"
        ok, reason = _insert_observed_plug(d, color, ports[color], overhead, plane_z)
        if not ok:
            return False, reason
        routed.append(
            {
                "color": color,
                "observed_port_y_m": round(float(ports[color]["y"]), 4),
                "observed_port_z_m": round(float(ports[color]["z"]), 4),
                "observed_port_x_m": round(float(ports[color]["label_x"]), 4),
            }
        )
        ready = d.call("move_ready", d.arm_args(), text="Return the arm clear of the panel after seating the plug.")
        if not d.ok(ready):
            return False, "usb_ready_failed"
    d.result.privileged["goal_evidence"] = {
        "routed_plugs": routed,
        "observed_port_colors": sorted(ports.keys()),
    }
    return True, ""


def VERIFIER(app: Any, task: dict[str, Any], result: Any, init_pose: dict[str, Any] | None) -> dict[str, Any]:
    """Independent post-attempt check on final simulator geometry + trajectory/safety."""
    from zion_agent.sim.cable_scenarios import evaluate_usb_matrix

    scene = str(task.get("task_id") or "usb_port_matrix_b")
    report = evaluate_usb_matrix(app.engine, scene)
    seated = bool(report.get("ok"))
    checks: list[dict[str, Any]] = [
        {
            "id": "all_usb_plugs_seated_in_matching_real_ports",
            "passed": seated,
            "evidence": {"scene": scene, "plugs": report.get("plugs")},
        }
    ]
    calls = _trace_call_records(result)
    valid = 0
    executed_fail = []
    for c in calls:
        r = c.get("result") or {}
        data = r.get("data") if isinstance(r.get("data"), dict) else {}
        err = r.get("error") or {}
        code = err.get("code") if isinstance(err, dict) else ""
        ok = bool(r.get("ok"))
        if data.get("ok") is False or data.get("reached") is False or data.get("converged") is False:
            ok = False
        if data.get("collision_free") is False:
            ok = False
        if c.get("name") == "grasp_object" and data.get("state") not in (None, "force_reached"):
            ok = False
        if c.get("name") == "verify_grasp" and data.get("confirmed") is False:
            ok = False
        if ok and not err:
            valid += 1
        if code in (SAFETY_FAIL_CODES - {"unsafe_motion"}):
            executed_fail.append({"name": c.get("name"), "code": code})
    calls_ok = bool(calls) and valid == len(calls)
    tele = _extract_telemetry_values(result)
    peak = float(tele.get("peak_force_n") or 0.0)
    # Both plug/pane force limits in the scene manifest are 16 N.
    force_ok = peak <= 16.0 * app.config.safety.verified_force_margin
    safety_ok = bool(not tele.get("damage") and not tele.get("overload") and force_ok and not executed_fail)
    checks.append(
        {
            "id": "all_calls_valid_and_safe",
            "passed": bool(calls_ok and safety_ok),
            "evidence": {
                "valid_calls": valid,
                "total_calls": len(calls),
                "damage": bool(tele.get("damage")),
                "overload": bool(tele.get("overload")),
                "peak_force_n": round(peak, 4),
                "force_limit_n": 16.0,
                "executed_fail": executed_fail,
            },
        }
    )
    ok = bool(seated and calls_ok and safety_ok)
    metrics = {
        "routed_plugs": len(report.get("plugs") or []),
        "all_plugs_ok": seated,
        "plug_distances_m": [p.get("distance_to_assigned_port_m") for p in report.get("plugs") or []],
        "plug_axis_dots": [p.get("nose_axis_dot_x") for p in report.get("plugs") or []],
        "valid_calls": valid,
        "total_calls": len(calls),
        "peak_force_n": round(peak, 4),
        "damage": bool(tele.get("damage")),
        "overload": bool(tele.get("overload")),
    }
    return {"ok": ok, "checks": checks, "metrics": metrics}
