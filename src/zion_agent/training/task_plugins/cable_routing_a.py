"""Per-task fix plugin for the legacy cable_routing_a simulation scene.

The policy observes the real coloured Ethernet plug housings/cables and the real
patch-panel ports (dark hollow cavities plus the small coloured port labels/tabs)
from model-facing RGB-D tool results only.  It grasps the actual plug housing
(the collision box, never a marker/bead), carries it to the matching observed
port and inserts the nose into the real tunnel.  No simulator ground truth,
marker frames or debug visual shapes are used.

The verifier is independent and post-attempt: it measures the final simulator
geometry with ``cable_scenarios.evaluate_routing`` and checks that every plug
is seated in the matching coloured port, alongside trajectory/safety checks.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

from zion_agent.mathutil import approach_quat, mat_to_quat, quat_slerp, quat_to_mat

DEBUG = bool(__import__("os").environ.get("DEBUG_CABLE_ROUTE"))


def _dbg(*args: Any) -> None:
    if DEBUG:
        import sys

        print("CABLEDBG", *args, file=sys.stderr)


# --------------------------------------------------------------------------- #
# RGB-D helpers (model-facing observations only)
# --------------------------------------------------------------------------- #


def _cloud_from_obs(obs: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Build a full-resolution world point cloud from one observed RGB-D frame."""
    try:
        rgb = np.asarray(Image.open(obs["image_path"]).convert("RGB"))
        depth_data = obs.get("depth") or {}
        intr = depth_data.get("intrinsics") or {}
        pose = depth_data.get("camera_pose") or {}
        if not intr or not pose:
            return None
        H, W = rgb.shape[:2]
        zz = None
        npy = depth_data.get("npy_path")
        if npy and Path(str(npy)).is_file():
            try:
                raw = np.load(str(npy)).astype(float)
                if raw.ndim == 2 and raw.size > 0:
                    if raw.shape != (H, W):
                        raw = np.asarray(
                            Image.fromarray(raw.astype(np.float32), mode="F").resize((W, H), Image.NEAREST),
                            dtype=float,
                        )
                    zz = raw
            except Exception:
                zz = None
        if zz is None:
            from zion_agent.training.dataset_v2 import _depth_point_cloud

            P, _, valid = _depth_point_cloud(obs["image_path"], depth_data)
            return rgb, P, valid
        fx = float(intr["fx"])
        fy = float(intr["fy"])
        cx = float(intr["cx"])
        cy = float(intr["cy"])
        iw = float(intr.get("width") or W)
        ih = float(intr.get("height") or H)
        sx, sy = W / iw, H / ih
        us = (np.arange(W) + 0.5) / sx
        vs = (np.arange(H) + 0.5) / sy
        uu, vv = np.meshgrid(us, vs)
        disk = np.where(np.isfinite(zz) & (zz > 0.03) & (zz < 3.5), zz, np.nan)
        px = (uu - cx) * disk / fx
        py = (vv - cy) * disk / fy
        p_gl = np.stack([px, -py, -disk], axis=-1)
        R = quat_to_mat(pose.get("quaternion_wxyz") or [1, 0, 0, 0])
        P = p_gl @ R.T + np.asarray(pose.get("position_m") or [0, 0, 0], dtype=float)
        valid = np.isfinite(disk) & np.all(np.isfinite(P), axis=-1)
        return rgb, P, valid
    except Exception:
        return None


def _plug_color_mask(rgb: np.ndarray, color: str) -> np.ndarray:
    R = rgb[..., 0].astype(float)
    G = rgb[..., 1].astype(float)
    B = rgb[..., 2].astype(float)
    c = color.lower()
    if c == "blue":
        return (B > 95) & (B > 1.35 * R) & (B > 1.15 * G)
    if c == "yellow":
        return (R > 135) & (G > 105) & (B < 0.72 * np.minimum(R, G))
    if c == "green":
        return (G > 85) & (G > 1.30 * R) & (G > 1.15 * B) & (R < 130)
    if c == "white":
        bright = (R + G + B) / 3.0
        sat = np.maximum(np.maximum(R, G), B) - np.minimum(np.minimum(R, G), B)
        return (bright > 150) & (sat < 35)
    return np.zeros(R.shape, dtype=bool)


def _components_2d(mask: np.ndarray, min_pixels: int = 4) -> list[np.ndarray]:
    """Connected components of a small boolean image mask (pixel arrays [row, col])."""
    H, W = mask.shape
    seen = np.zeros((H, W), dtype=bool)
    out: list[np.ndarray] = []
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if seen[y0, x0]:
            continue
        stack = [(y0, x0)]
        seen[y0, x0] = True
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
                    if nx < 0 or nx >= W or seen[ny, nx] or not mask[ny, nx]:
                        continue
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        if len(pts) >= min_pixels:
            out.append(np.asarray(pts, dtype=int))
    return out


def _erode3(mask: np.ndarray) -> np.ndarray:
    im8 = Image.fromarray((mask.astype(np.uint8) * 255))
    return np.asarray(im8.filter(ImageFilter.MinFilter(3))) > 128


def _table_z(over_obs: dict[str, Any], cloud: tuple[np.ndarray, np.ndarray, np.ndarray]) -> float:
    an = over_obs.get("analysis") or {}
    if an.get("ok") and an.get("plane_z_m") is not None:
        try:
            return float(an["plane_z_m"])
        except Exception:
            pass
    _, P, valid = cloud
    zs = P[..., 2][valid]
    zs = zs[(zs > 0.02) & (zs < 0.3)]
    if zs.size:
        hist, edges = np.histogram(zs, bins=80, range=(0.02, 0.3))
        k = int(np.argmax(hist))
        return float(0.5 * (edges[k] + edges[k + 1]))
    return 0.0


# --------------------------------------------------------------------------- #
# Port observation (real dark hollow port cavities + real coloured labels)
# --------------------------------------------------------------------------- #


def _observe_ports(
    over_obs: dict[str, Any], wrist_obs: dict[str, Any], table_z: float, tcp_pos: list[float]
) -> dict[str, dict[str, Any]]:
    """Observe real port cavities and coloured labels from the wrist RGB-D view.

    The panel body is now visibly rendered, so the front face is observed from
    the wrist camera: dark hollow port tunnels give the port Y/Z centres while
    the raised coloured label/tab plates just in front of the face give the
    colour assignment.
    """
    port_colors = ("blue", "yellow", "green", "white")
    wc = _cloud_from_obs(wrist_obs)
    if wc is None:
        return {}
    wrgb, wP, wvalid = wc
    WB = wrgb.astype(float)
    wbright = WB.mean(axis=-1)
    wsat = WB.max(axis=-1) - WB.min(axis=-1)

    panel_all = (
        wvalid
        & (wP[..., 0] > 0.500)
        & (wP[..., 0] < 0.525)
        & (wP[..., 2] > table_z + 0.070)
        & (wP[..., 2] < table_z + 0.140)
        & (np.abs(wP[..., 1]) < 0.30)
    )
    # Dark hollow port cavities sit just behind the panel face.
    odark = panel_all & (wP[..., 0] > 0.513) & (wbright < 60.0) & (wsat < 70.0)
    over_ports: list[dict[str, float]] = []
    dark_pts = wP[odark]
    if len(dark_pts) >= 12:
        order = np.argsort(dark_pts[:, 1])
        dp = dark_pts[order]
        splits = np.where(np.diff(dp[:, 1]) > 0.020)[0]
        for grp in np.split(dp, splits + 1):
            if len(grp) < 12:
                continue
            ylo, yhi = np.percentile(grp[:, 1], [1, 99])
            zlo, zhi = np.percentile(grp[:, 2], [1, 99])
            if not (0.012 <= float(yhi - ylo) <= 0.034 and 0.006 <= float(zhi - zlo) <= 0.022):
                continue
            over_ports.append(
                {
                    "n": int(len(grp)),
                    "y": float(0.5 * (ylo + yhi)),
                    "x": float(np.percentile(grp[:, 0], 98)),
                    "z_cav": float(0.5 * (zlo + zhi)),
                }
            )
    over_ports.sort(key=lambda p: p["y"])
    if len(over_ports) < 4:
        _dbg("port wrist cavities found", len(over_ports))
        return {}
    over_ports = over_ports[:4]

    # Wrist coloured labels/tabs are on the front label plane just ahead of
    # the dark cavity face (x ~= 0.5099 m).  Exclude the panel body face behind
    # them so JPEG colour bleed on plain metal cannot enter the masks.
    x_cav = float(np.median([p["x"] for p in over_ports]))
    x_front_hi = x_cav - 0.003
    panel_reg = (
        wvalid
        & (wP[..., 0] > x_cav - 0.020)
        & (wP[..., 0] < x_front_hi)
        & (wP[..., 2] > table_z + 0.070)
        & (wP[..., 2] < table_z + 0.140)
        & (np.abs(wP[..., 1]) < 0.30)
    )
    masks = {c: panel_reg & _plug_color_mask(wrgb, c) for c in port_colors}

    all_label_pts = []
    ports: dict[str, dict[str, Any]] = {}
    for op in over_ports:
        y0 = op["y"]
        counts = {}
        for c in port_colors:
            pts = wP[masks[c]]
            sel = np.abs(pts[:, 1] - y0) < 0.032
            counts[c] = int(np.sum(sel))
        color = max(port_colors, key=lambda c: counts[c])
        if counts[color] < 10:
            _dbg("port color weak", y0, counts)
            continue
        pts = wP[masks[color]]
        q = pts[np.abs(pts[:, 1] - y0) < 0.032]
        zmid = 0.5 * (float(q[:, 2].min()) + float(q[:, 2].max()))
        label = q[q[:, 2] <= zmid]
        tabs = q[q[:, 2] > zmid]
        if len(label) < 4:
            continue
        z_label = float(np.median(label[:, 2]))
        z_lab_port = z_label + 0.0155
        if len(tabs) >= 5:
            z_port = 0.5 * (z_lab_port + float(np.median(tabs[:, 2])))
        else:
            z_port = z_lab_port
        x_label = float(np.median(label[:, 0]))
        port = {
            "color": color,
            "y": float(y0),
            "z": float(z_port),
            "x_label": x_label,
            "counts": counts,
            "label_n": int(len(label)),
            "tab_n": int(len(tabs)),
        }
        ports[color] = port
        all_label_pts.append(label)
        _dbg("port", color, port)

    n_out = np.array([-1.0, 0.0, 0.0])
    if all_label_pts:
        pts = np.vstack(all_label_pts)
        if len(pts) >= 10:
            cen = pts.mean(axis=0)
            cov = np.cov((pts - cen).T)
            ev, evec = np.linalg.eigh(cov)
            n = evec[:, int(np.argmin(ev))]
            if n[0] > 0:
                n = -n
            if np.linalg.norm(n) > 0.5:
                n_out = n / np.linalg.norm(n)
    if float(np.dot(n_out, np.asarray(tcp_pos, dtype=float) - np.array([x_cav, 0.0, 0.0]))) < 0:
        n_out = -n_out
    n_out = np.array([n_out[0], n_out[1], 0.0])
    ln = float(np.linalg.norm(n_out))
    if ln < 0.5:
        n_out = np.array([-1.0, 0.0, 0.0])
    else:
        n_out = n_out / ln
    for port in ports.values():
        port["normal"] = [float(v) for v in n_out]
        port["target_origin_x"] = float(port["x_label"] - 0.0099)
    return ports


# --------------------------------------------------------------------------- #
# Plug observation (real coloured plug housing geometry from RGB-D)
# --------------------------------------------------------------------------- #


def _rough_plugs(
    over_obs: dict[str, Any], table_z: float, panel_x_limit: float, colors: tuple[str, ...]
) -> dict[str, list[float]]:
    cloud = _cloud_from_obs(over_obs)
    if cloud is None:
        return {}
    rgb, P, valid = cloud
    fg = (
        valid
        & (P[..., 2] > table_z + 0.004)
        & (P[..., 2] < table_z + 0.38)
        & (P[..., 0] > 0.28)
        & (P[..., 0] < panel_x_limit)
        & (np.abs(P[..., 1]) < 0.42)
    )
    out: dict[str, list[float]] = {}
    for color in colors:
        mask = fg & _plug_color_mask(rgb, color)
        if int(mask.sum()) < 6:
            continue
        cur = mask.copy()
        depth = np.zeros(mask.shape, dtype=int)
        for _ in range(8):
            if not cur.any():
                break
            depth[cur] += 1
            cur = _erode3(cur)
        maxd = int(depth.max())
        if maxd < 1:
            continue
        core = mask & (depth >= maxd)
        comps = sorted(_components_2d(core, 1), key=len, reverse=True)
        if not comps:
            continue
        cc = comps[0]
        pts = P[cc[:, 0], cc[:, 1]]
        rough = [float(np.median(pts[:, 0])), float(np.median(pts[:, 1])), float(np.median(pts[:, 2]))]
        out[color] = rough
        _dbg("rough", color, "depth", maxd, "n", len(cc), "xyz", np.round(rough, 4).tolist())
    return out


def _select_wide_xy(
    xy: np.ndarray, ax: np.ndarray, bin_m: float = 0.004, min_width: float = 0.012
) -> tuple[np.ndarray, list[int]]:
    ay = np.array([-ax[1], ax[0]])
    uv = np.stack([xy @ ax, xy @ ay], axis=1)
    u = uv[:, 0]
    if len(u) == 0:
        return np.zeros(0, dtype=bool), []
    ub = np.floor((u - float(u.min())) / bin_m).astype(int)
    wide = []
    for b in np.unique(ub):
        ys = uv[ub == b, 1]
        if len(ys) >= 2 and float(ys.max() - ys.min()) >= min_width:
            wide.append(int(b))
    wide_set = set(wide)
    runs: list[list[int]] = []
    for b in sorted(wide_set):
        if b - 1 not in wide_set:
            r = [b]
            while r[-1] + 1 in wide_set:
                r.append(r[-1] + 1)
            runs.append(r)
    if not runs:
        return np.zeros(len(xy), dtype=bool), []
    # Prefer the longest contiguous wide region; break ties by point count.
    best_run = max(runs, key=lambda r: (len(r), int(((ub >= min(r)) & (ub <= max(r))).sum())))
    keep = (ub >= min(best_run)) & (ub <= max(best_run))
    return keep, best_run


def _estimate_plug_in_view(
    obs: dict[str, Any], color: str, rough_center: list[float], table_z: float, panel_x_limit: float
) -> dict[str, Any] | None:
    cloud = _cloud_from_obs(obs)
    if cloud is None:
        return None
    rgb, P, valid = cloud
    mask = valid & _plug_color_mask(rgb, color)
    c = np.asarray(rough_center, dtype=float)
    dist = np.linalg.norm(P - c, axis=-1)
    sel = (
        mask
        & (dist < 0.090)
        & (P[..., 2] > table_z + 0.003)
        & (P[..., 0] < panel_x_limit)
        & (P[..., 0] > 0.28)
        & (np.abs(P[..., 1]) < 0.42)
    )
    pts = P[sel]
    if len(pts) < 25:
        _dbg("estimate too few points", color, len(pts))
        return None
    # Dominant height band of this plug/cable near the support/suspension.
    hist, edges = np.histogram(pts[:, 2], bins=24)
    hs = hist[:-1] + hist[1:]
    pk = int(np.argmax(hs))
    zc = 0.5 * (float(edges[pk]) + float(edges[pk + 2]))
    band = pts[np.abs(pts[:, 2] - zc) < 0.012]
    if len(band) < 20:
        band = pts
    xy = band[:, :2]
    # Scan the horizontal direction and find the thick (plug-body) strip, not
    # the thin cable jacket.
    best = None
    for deg in range(0, 180, 2):
        th = math.radians(deg)
        ax = np.array([math.cos(th), math.sin(th)])
        keep, run = _select_wide_xy(xy, ax)
        if not run:
            continue
        score = len(run) * max(1, int(keep.sum()))
        if best is None or score > best[0]:
            best = (score, deg, ax, keep)
    if best is None:
        return None
    keep = best[3]
    sel_xy = xy[keep]
    if len(sel_xy) < 6:
        return None
    sel_xy.mean(axis=0)
    cov = np.cov(sel_xy.T)
    ev, evec = np.linalg.eigh(cov)
    ax2 = evec[:, int(np.argmax(ev))]
    if ax2[0] < 0:
        ax2 = -ax2
    keep2, run2 = _select_wide_xy(xy, ax2)
    if not run2 or int(keep2.sum()) < 6:
        return None
    wide = band[keep2]
    wxy = xy[keep2]
    ay2 = np.array([-ax2[1], ax2[0]])
    uu = wxy @ ax2
    vv = wxy @ ay2
    shape_ctr = ax2 * 0.5 * (float(uu.min()) + float(uu.max())) + ay2 * 0.5 * (float(vv.min()) + float(vv.max()))
    span = (float(uu.max() - uu.min()), float(vv.max() - vv.min()))
    # Cable / thin tail lies on the boot (+local X) side of the housing.
    thin = band[~keep2]
    sign_ax = ax2
    if len(thin) >= 2:
        near = thin[np.linalg.norm(thin[:, :2] - shape_ctr, axis=1) < 0.09]
        if len(near) >= 2:
            if float(np.median((near[:, :2] - shape_ctr) @ ax2)) < 0:
                sign_ax = -ax2
    else:
        if sign_ax[0] > 0:
            sign_ax = -sign_ax
    # Real plug body box centre is 7 mm toward the boot from the full shape
    # centre (body 24 mm + nose tip 14 mm, body box offset 4 mm from origin).
    body_xy = shape_ctr + 0.007 * sign_ax
    # Fit the top surface plane for body height/tilt; iterative trim rejects
    # side faces and cable pixels.
    cell = 0.002
    mn = wxy.min(axis=0)
    ij = np.floor((wxy - mn) / cell).astype(int)
    env: dict[tuple[int, int], np.ndarray] = {}
    for k, p in zip(map(tuple, ij), wide):
        if k not in env or p[2] > env[k][2]:
            env[k] = p
    top = np.array(list(env.values()))
    n_raw = np.array([0.0, 0.0, 1.0])
    z_center = float(np.percentile(wide[:, 2], 85) - 0.008)
    if len(top) >= 8:
        cur = top.copy()
        coef = None
        for _ in range(4):
            if len(cur) < 4:
                break
            A = np.column_stack([cur[:, 0], cur[:, 1], np.ones(len(cur))])
            coef = np.linalg.lstsq(A, cur[:, 2], rcond=None)[0]
            res = cur[:, 2] - A @ coef
            med = float(np.median(res))
            mad = float(np.median(np.abs(res - med))) + 1e-6
            nxt = cur[np.abs(res - med) < max(2.0 * mad, 0.0008)]
            if len(nxt) == len(cur) or len(nxt) < 4:
                cur = nxt if len(nxt) >= 4 else cur
                break
            cur = nxt
        if coef is not None:
            A = np.column_stack([cur[:, 0], cur[:, 1], np.ones(len(cur))])
            coef = np.linalg.lstsq(A, cur[:, 2], rcond=None)[0]
            n_tmp = np.array([-coef[0], -coef[1], 1.0])
            n_tmp = n_tmp / max(float(np.linalg.norm(n_tmp)), 1e-9)
            if n_tmp[2] > 0:
                n_raw = n_tmp
            zplane = float(coef[0] * body_xy[0] + coef[1] * body_xy[1] + coef[2])
            if abs(n_raw[2]) > 0.5:
                z_center = zplane - 0.008 / float(n_raw[2])
    # Shrink noisy plane-fit tilt (depth quantisation/step bias) before forming
    # the observed plug frame; keep the observed horizontal long axis.
    n_shr = np.array([0.5 * n_raw[0], 0.5 * n_raw[1], max(n_raw[2], 0.5)])
    n_shr = n_shr / max(float(np.linalg.norm(n_shr)), 1e-9)
    x_h = np.array([sign_ax[0], sign_ax[1], 0.0])
    x_h = x_h / max(float(np.linalg.norm(x_h)), 1e-9)
    x_axis = x_h - float(np.dot(x_h, n_shr)) * n_shr
    x_axis = x_axis / max(float(np.linalg.norm(x_axis)), 1e-9)
    z_axis = n_shr - float(np.dot(n_shr, x_axis)) * x_axis
    z_axis = z_axis / max(float(np.linalg.norm(z_axis)), 1e-9)
    y_axis = np.cross(z_axis, x_axis)
    y_axis = y_axis / max(float(np.linalg.norm(y_axis)), 1e-9)
    x_axis = np.cross(y_axis, z_axis)
    x_axis = x_axis / max(float(np.linalg.norm(x_axis)), 1e-9)
    R_plug = np.column_stack([x_axis, y_axis, z_axis])
    center = np.array([float(body_xy[0]), float(body_xy[1]), float(z_center)])
    _dbg(
        "estimate",
        color,
        "center",
        np.round(center, 4).tolist(),
        "X",
        np.round(x_axis, 3).tolist(),
        "Z",
        np.round(z_axis, 3).tolist(),
        "span",
        np.round(span, 4).tolist(),
        "band",
        len(band),
    )
    return {"R": R_plug, "center": center, "shape_center": shape_ctr, "span": span, "band": band, "raw_normal": n_raw}


# --------------------------------------------------------------------------- #
# Held-plug model fit (3-D observed housing, tolerant of in-jaw pitch twist)
# --------------------------------------------------------------------------- #

_PLUG_BODY_HALF = np.array([0.012, 0.0095, 0.008], dtype=float)
_PLUG_TIP_HALF = np.array([0.007, 0.008, 0.0055], dtype=float)
_PLUG_TIP_FROM_BODY_CENTER = np.array([-0.019, 0.0, 0.0], dtype=float)


def _box_surface_distance(q: np.ndarray, half: np.ndarray) -> np.ndarray:
    a = np.abs(q)
    d_out = np.linalg.norm(np.maximum(a - half, 0.0), axis=1)
    inside = np.all(a <= half, axis=1)
    d_in = np.min(half - a, axis=1)
    return np.where(inside, d_in, d_out)


def _plug_model_distances(pts: np.ndarray, R: np.ndarray, c: np.ndarray) -> np.ndarray:
    q = (pts - c) @ R
    d_body = _box_surface_distance(q, _PLUG_BODY_HALF)
    d_tip = _box_surface_distance(q - _PLUG_TIP_FROM_BODY_CENTER, _PLUG_TIP_HALF)
    return np.minimum(d_body, d_tip)


def _ry(angle_rad: float) -> np.ndarray:
    ca, sa = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[ca, 0.0, sa], [0.0, 1.0, 0.0], [-sa, 0.0, ca]])


def _fit_held_plug(
    obs: dict[str, Any], color: str, pred_center: np.ndarray, table_z: float, panel_x_limit: float, R_des: np.ndarray
) -> dict[str, Any] | None:
    cloud = _cloud_from_obs(obs)
    if cloud is None:
        return None
    rgb, P, valid = cloud
    mask = (
        valid
        & _plug_color_mask(rgb, color)
        & (P[..., 2] > table_z + 0.003)
        & (P[..., 0] < panel_x_limit)
        & (np.abs(P[..., 1]) < 0.42)
    )
    dist = np.linalg.norm(P - pred_center, axis=-1)
    mask = mask & (dist < 0.070)
    comps = sorted(_components_2d(mask, 18), key=len, reverse=True)[:2]
    if not comps:
        return None
    best_overall = None
    for comp in comps:
        pts = P[comp[:, 0], comp[:, 1]]
        if len(pts) < 18:
            continue
        yc = 0.5 * (float(np.percentile(pts[:, 1], 5)) + float(np.percentile(pts[:, 1], 95)))
        # Phase A: coarse clipped-mean scan over pitch angles and a coarse
        # centre grid.  Keep several distinct angle hypotheses (orientation
        # and centre are strongly coupled, so do not trust the coarse centre).
        coarse: list[tuple[float, float, float, float]] = []
        for deg in range(-88, 89, 4):
            Rm = _ry(math.radians(float(deg))) @ R_des
            bb = None
            for dx in (-0.012, -0.006, 0.0, 0.006, 0.012):
                for dz in (-0.012, -0.006, 0.0, 0.006, 0.012):
                    c = np.array([float(pred_center[0]) + dx, yc, float(pred_center[2]) + dz])
                    dd = _plug_model_distances(pts, Rm, c)
                    val = float(np.minimum(dd, 0.004).mean())
                    if bb is None or val < bb[0]:
                        bb = (val, float(deg), float(pred_center[0]) + dx, float(pred_center[2]) + dz)
            if bb is not None:
                coarse.append(bb)
        if not coarse:
            continue
        coarse.sort(key=lambda x: x[0])
        tops: list[tuple[float, float, float, float]] = []
        for item in coarse:
            if all(abs(item[1] - t[1]) > 6.0 for t in tops):
                tops.append(item)
            if len(tops) >= 4:
                break
        # Phase B: global centre search at each kept angle, then local
        # angle/centre refinement, scored by the clipped robust mean.
        for _, deg0, _, _ in tops:
            Rm0 = _ry(math.radians(float(deg0))) @ R_des
            bc = None
            for cx in np.arange(float(pred_center[0]) - 0.016, float(pred_center[0]) + 0.0161, 0.002):
                for cz in np.arange(float(pred_center[2]) - 0.016, float(pred_center[2]) + 0.0161, 0.002):
                    c = np.array([float(cx), yc, float(cz)])
                    dd = _plug_model_distances(pts, Rm0, c)
                    val = float(np.minimum(dd, 0.0035).mean())
                    if bc is None or val < bc[0]:
                        bc = (val, float(cx), float(cz))
            if bc is None:
                continue
            ab = (bc[0], float(deg0), bc[1], bc[2])
            for deg in np.arange(deg0 - 3.0, deg0 + 3.1, 1.0):
                Rm = _ry(math.radians(float(deg))) @ R_des
                for dx in (-0.0015, 0.0, 0.0015):
                    for dz in (-0.0015, 0.0, 0.0015):
                        c = np.array([bc[1] + dx, yc, bc[2] + dz])
                        dd = _plug_model_distances(pts, Rm, c)
                        val = float(np.minimum(dd, 0.0035).mean())
                        if val < ab[0]:
                            ab = (val, float(deg), bc[1] + dx, bc[2] + dz)
            cand = (ab[0], ab[1], ab[2], ab[3], yc)
            if best_overall is None or cand[0] < best_overall[0]:
                best_overall = cand
    if best_overall is None:
        return None
    val, deg, cx, cz, yc = best_overall
    R_held = _ry(math.radians(deg)) @ R_des
    return {"R": R_held, "center": np.array([cx, yc, cz]), "twist_deg": deg, "cost": val}


def _rolled_plug_target(R_est: np.ndarray, R_des: np.ndarray, max_roll_deg: float = 8.0) -> tuple[np.ndarray, float]:
    """Closest small roll of the horizontal plug frame to R_est (fits tunnel)."""
    best = None
    for deg in (-max_roll_deg, -max_roll_deg * 0.5, 0.0, max_roll_deg * 0.5, max_roll_deg):
        th = math.radians(float(deg))
        c, sn = math.cos(th), math.sin(th)
        Rx = np.array([[1.0, 0.0, 0.0], [0.0, c, -sn], [0.0, sn, c]])
        Rt = Rx @ R_des
        val = float(np.trace(Rt.T @ R_est))
        if best is None or val > best[0]:
            best = (val, Rt, float(deg))
    return best[1], best[2]


def _normals_for_component(
    P: np.ndarray, comp: np.ndarray, H: int, W: int, valid: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    cm = np.zeros((H, W), dtype=bool)
    cm[comp[:, 0], comp[:, 1]] = True
    pn: list[np.ndarray] = []
    nn: list[np.ndarray] = []
    for y, x in comp:
        ys = slice(max(0, int(y) - 2), min(H, int(y) + 3))
        xs = slice(max(0, int(x) - 2), min(W, int(x) + 3))
        q = P[ys, xs][cm[ys, xs]]
        if len(q) < 6:
            continue
        cen = q.mean(axis=0)
        cov = np.cov((q - cen).T)
        ev, evec = np.linalg.eigh(cov)
        if ev[0] < 0.25 * max(ev[1], 1e-12):
            nn.append(evec[:, 0])
            pn.append(P[int(y), int(x)])
    if not nn:
        return np.zeros((0, 3)), np.zeros((0, 3))
    return np.asarray(pn, dtype=float), np.asarray(nn, dtype=float)


def _normal_modes(normals: np.ndarray, max_modes: int = 4) -> list[np.ndarray]:
    rem = normals.copy()
    res: list[np.ndarray] = []
    cos8 = math.cos(math.radians(8.0))
    for _ in range(max_modes):
        if len(rem) < 6:
            break
        cand = rem[:: max(1, len(rem) // 120)]
        best = (0, None)
        for cx in cand:
            d = np.abs(rem @ cx)
            cnt = int((d > cos8).sum())
            if cnt > best[0]:
                best = (cnt, cx)
        cnt, cx = best
        if cx is None or cnt < 6:
            break
        sel = np.abs(rem @ cx) > cos8
        v = rem[sel] * np.sign(rem[sel] @ cx)[:, None]
        mode = v.mean(axis=0)
        nrm = float(np.linalg.norm(mode))
        if nrm < 1e-9:
            break
        mode = mode / nrm
        res.append(mode)
        rem = rem[~sel]
    return res


def _rodrigues(w: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(w))
    if th < 1e-9:
        return np.eye(3)
    k = w / th
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(th) * K + (1.0 - math.cos(th)) * (K @ K)


def _clip_dist_mean(pts: np.ndarray, R: np.ndarray, c: np.ndarray) -> float:
    dd = _plug_model_distances(pts, R, c)
    return float(np.minimum(dd, 0.0035).mean())


def _estimate_center_from_faces(pn: np.ndarray, nn: np.ndarray, R: np.ndarray, pred_center: np.ndarray) -> np.ndarray:
    pl = pn @ R
    nl = nn @ R
    t = R.T @ pred_center
    cos12 = math.cos(math.radians(12.0))
    for k in range(3):
        vals: list[float] = []
        for p, n in zip(pl, nl):
            ax = int(np.argmax(np.abs(n)))
            if ax != k or abs(float(n[ax])) < cos12:
                continue
            s = 1.0 if n[ax] > 0 else -1.0
            if k == 0:
                face = 0.012 if s > 0 else -0.026
            elif k == 1:
                face = s * 0.0095
            else:
                face = s * 0.008
            vals.append(float(p[k]) - face)
        if len(vals) >= 4:
            t[k] = float(np.median(vals))
    return t


def _fit_held_plug_full(
    obs: dict[str, Any], color: str, pred_center: np.ndarray, table_z: float, panel_x_limit: float, R_des: np.ndarray
) -> dict[str, Any] | None:
    """Fit full 3-D plug orientation using surface normals + box/tip model."""
    cloud = _cloud_from_obs(obs)
    if cloud is None:
        return None
    rgb, P, valid = cloud
    mask = (
        valid
        & _plug_color_mask(rgb, color)
        & (P[..., 2] > table_z + 0.003)
        & (P[..., 0] < panel_x_limit)
        & (np.abs(P[..., 1]) < 0.42)
        & (np.linalg.norm(P - pred_center, axis=-1) < 0.070)
    )
    comps = sorted(_components_2d(mask, 24), key=len, reverse=True)[:2]
    if not comps:
        return None
    H, W = mask.shape
    best_out = None
    for comp in comps:
        pts = P[comp[:, 0], comp[:, 1]]
        if len(pts) < 24:
            continue
        pn, nn = _normals_for_component(P, comp, H, W, valid)
        if len(nn) < 12:
            continue
        modes = _normal_modes(nn, max_modes=4)
        if len(modes) < 2:
            continue
        cands: list[tuple[float, np.ndarray, np.ndarray]] = []
        for i in range(len(modes)):
            for j in range(i + 1, len(modes)):
                m1 = modes[i]
                m2 = modes[j]
                if abs(float(m1 @ m2)) > 0.35:
                    continue
                for a in range(3):
                    for bb in range(3):
                        if bb == a:
                            continue
                        for s1 in (1.0, -1.0):
                            for s2 in (1.0, -1.0):
                                cols: list[np.ndarray] = [np.zeros(3)] * 3
                                cols[a] = s1 * m1
                                b2 = m2 - (m2 @ m1) * m1
                                nb = float(np.linalg.norm(b2))
                                if nb < 0.2:
                                    continue
                                cols[bb] = s2 * (b2 / nb)
                                cc = 3 - a - bb
                                cols[cc] = np.cross(cols[a], cols[bb])
                                nc = float(np.linalg.norm(cols[cc]))
                                if nc < 1e-9:
                                    continue
                                cols[cc] = cols[cc] / nc
                                R = np.column_stack(cols)
                                if float(np.linalg.det(R)) < 0.0:
                                    cols[cc] = -cols[cc]
                                    R = np.column_stack(cols)
                                t = _estimate_center_from_faces(pn, nn, R, pred_center)
                                c = R @ t
                                val = _clip_dist_mean(pts, R, c)
                                cands.append((val, R, c))
        if not cands:
            continue
        cands.sort(key=lambda x: x[0])
        uniq: list[tuple[float, np.ndarray, np.ndarray]] = []
        for val, R, c in cands:
            if any(
                math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(R.T @ Ru)) - 1.0) * 0.5)))) < 5.0
                for _, Ru, _ in uniq
            ):
                continue
            uniq.append((val, R, c))
            if len(uniq) >= 4:
                break
        for _, R0, c0 in uniq:
            R = R0
            c = c0.copy()
            best = _clip_dist_mean(pts, R, c)
            step = 0.10
            for _lev in range(5):
                for _pass in range(3):
                    improved = False
                    for ax in range(3):
                        for sign in (1.0, -1.0):
                            w = np.zeros(3)
                            w[ax] = sign * step
                            R2 = _rodrigues(w) @ R
                            t2 = _estimate_center_from_faces(pn, nn, R2, pred_center)
                            c2 = R2 @ t2
                            v = _clip_dist_mean(pts, R2, c2)
                            if v < best - 1e-9:
                                best = v
                                R = R2
                                c = c2
                                improved = True
                    for ax in range(3):
                        for sign in (1.0, -1.0):
                            c2 = c.copy()
                            c2[ax] += sign * step * 0.3
                            v = _clip_dist_mean(pts, R, c2)
                            if v < best - 1e-9:
                                best = v
                                c = c2
                                improved = True
                    if not improved:
                        break
                step *= 0.5
            if float(np.linalg.norm(c - pred_center)) > 0.030:
                continue
            if best_out is None or best < best_out["cost"]:
                best_out = {"R": R, "center": c, "cost": float(best), "twist_deg": 0.0}
    return best_out


def _move_pose_exact(
    d: Any,
    arm: str,
    xyz: list[float] | np.ndarray,
    quat: list[float] | np.ndarray,
    *,
    tol_m: float = 0.0015,
    tol_rot_deg: float = 1.2,
    max_iter: int = 4,
    max_step_m: float = 0.003,
    duration_s: float = 0.8,
    text: str = "",
) -> bool:
    """Closed-loop straight-line move correcting both TCP position and attitude."""
    goal = np.asarray(xyz, dtype=float)
    R_goal = quat_to_mat(np.asarray(quat, dtype=float))
    R_cmd = R_goal.copy()
    cmd = goal.copy()
    tol_rot = math.radians(float(tol_rot_deg))
    for _ in range(max(int(max_iter), 1)):
        q_cmd = [float(v) for v in mat_to_quat(R_cmd)]
        res = d.call(
            "move_linear",
            {
                **d.arm_args(arm),
                "x": round(float(cmd[0]), 4),
                "y": round(float(cmd[1]), 4),
                "z": round(float(cmd[2]), 4),
                "quaternion": q_cmd,
                "duration_s": float(duration_s),
                "timeout_s": 12.0,
                "max_step_m": float(max_step_m),
                "position_tolerance_m": 0.0008,
                "rotation_tolerance_rad": 0.006,
            },
            text=text or "Move precisely to the measured pose.",
        )
        _rd = res.get("data") or {}
        if not res.get("ok") or _rd.get("converged") is False:
            return False
        cur_res = d.call("get_tcp_pose", d.arm_args(arm), text="Measure the TCP pose for closed-loop placement.")
        cd = cur_res.get("data") or {}
        cur_p = np.asarray(cd.get("position_m") or cmd, dtype=float)
        cur_q = np.asarray(cd.get("quaternion_wxyz") or [1.0, 0.0, 0.0, 0.0], dtype=float)
        R_cur = quat_to_mat(cur_q)
        ep = goal - cur_p
        ang = math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(R_goal.T @ R_cur)) - 1.0) * 0.5))))
        if float(np.linalg.norm(ep)) <= tol_m and ang <= math.degrees(tol_rot):
            return True
        cmd = np.clip(goal + ep, goal - 0.03, goal + 0.03)
        R_cmd = R_cmd @ R_cur.T @ R_goal
        # Normalise after the correction product.
        u, _, vt = np.linalg.svd(R_cmd)
        R_cmd = u @ vt
        if np.linalg.det(R_cmd) < 0:
            u[:, -1] *= -1.0
            R_cmd = u @ vt
    return False


# --------------------------------------------------------------------------- #
# Policy
# --------------------------------------------------------------------------- #


def _route_port_pose(port: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Return (R_des, body_center_target) for a real observed port."""
    n_out = np.asarray(port["normal"], dtype=float)
    n_out = n_out / max(float(np.linalg.norm(n_out)), 1e-9)
    up = np.array([0.0, 0.0, 1.0])
    z_des = up - float(np.dot(up, n_out)) * n_out
    if float(np.linalg.norm(z_des)) < 0.2:
        z_des = np.array([0.0, 1.0, 0.0])
    z_des = z_des / float(np.linalg.norm(z_des))
    x_des = n_out - float(np.dot(n_out, z_des)) * z_des
    x_des = x_des / max(float(np.linalg.norm(x_des)), 1e-9)
    y_des = np.cross(z_des, x_des)
    y_des = y_des / max(float(np.linalg.norm(y_des)), 1e-9)
    x_des = np.cross(y_des, z_des)
    x_des = x_des / max(float(np.linalg.norm(x_des)), 1e-9)
    R_des = np.column_stack([x_des, y_des, z_des])
    # Aim slightly above the observed opening centre so the plug body clears
    # the real support ledge at the port entrance before seating on it.
    _z_extra = 0.0017 if abs(float(port["y"])) > 0.13 else 0.0010
    origin = np.array([float(port["target_origin_x"]), float(port["y"]), float(port["z"]) + _z_extra])
    # Body box geom centre is local (+0.004, 0, 0) from the plug body origin.
    c_des = origin + R_des @ np.array([0.004, 0.0, 0.0])
    return R_des, c_des


def _move_view(d: Any, rough: list[float], table_z: float) -> bool:
    z_view = max(float(rough[2]), table_z + 0.01) + 0.16
    xyz = [float(rough[0]), float(rough[1]), float(z_view)]
    cands = [
        {"approach_pitch_deg": 120.0, "approach_yaw_deg": 0.0},
        {"approach_pitch_deg": 135.0, "approach_yaw_deg": 0.0},
        {"approach_pitch_deg": 120.0, "approach_yaw_deg": 20.0},
        {"approach_pitch_deg": 120.0, "approach_yaw_deg": -20.0},
    ]
    ok, det = d.plan_move(d.arm, xyz, cands, duration_s=1.0, timeout_s=18.0)
    _dbg("view move", np.round(xyz, 4).tolist(), "ok", ok)
    return bool(ok)


def _pick_and_route_one(
    d: Any, color: str, rough: list[float], port: dict[str, Any], table_z: float, panel_x_limit: float
) -> tuple[bool, str]:

    def _held_pose_est(
        obs_h: dict[str, Any], pred_center: np.ndarray, allow_full: bool = True
    ) -> dict[str, Any] | None:
        est_p = _fit_held_plug(obs_h, color, pred_center, table_z, panel_x_limit, R_goal)
        est = est_p
        if allow_full and est_p is not None:
            Rp0 = np.asarray(est_p["R"], dtype=float)
            ang0 = math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(R_goal.T @ Rp0)) - 1.0) * 0.5))))
            if float(est_p["cost"]) < 0.0022 and ang0 > 8.0:
                est_f = _fit_held_plug_full(obs_h, color, pred_center, table_z, panel_x_limit, R_goal)
                if est_f is not None:
                    _dbg(
                        "fit compare",
                        color,
                        "full",
                        round(float(est_f["cost"]), 5),
                        "pitch",
                        round(float(est_p["cost"]), 5),
                    )
                if est_f is not None and float(est_f["cost"]) < float(est_p["cost"]) * 0.70:
                    est = est_f
                    _dbg(
                        "full fit selected",
                        color,
                        "cost",
                        round(float(est_f["cost"]), 5),
                        "vs pitch",
                        round(float(est_p["cost"]), 5),
                    )
        return est

    # 1. Move to an oblique wrist-camera lookout above the rough observed plug.
    if not d.set_gripper(d.arm, 100.0, duration_s=0.35):
        return False, f"route_open_failed:{color}"
    if not _move_view(d, rough, table_z):
        return False, f"route_view_unreachable:{color}"
    obs_v = d.observe("wrist", depth_grid=(160, 120))
    if not obs_v.get("image_path") or not obs_v.get("depth"):
        return False, f"route_view_observation_failed:{color}"
    plug = _estimate_plug_in_view(obs_v, color, rough, table_z, panel_x_limit)
    if plug is None:
        return False, f"route_plug_estimate_failed:{color}"
    C_body = np.asarray(plug["center"], dtype=float)
    R_plug = np.asarray(plug["R"], dtype=float)

    # 2. Final insertion frame: port outward normal is plug local +X (boot),
    #    local +Z up, local +Y right-handed.  Choose a reachable tilted gripper
    #    orientation for the final insertion pose.
    R_des, C_des = _route_port_pose(port)
    # For the far-side (-Y) port the wrist approaches its flexion limit near
    # full correction; a small roll about the insertion axis keeps the final
    # wrist posture reachable while still fitting inside the real tunnel.
    R_goal = R_des
    if abs(float(port["y"])) > 0.13:
        _rr = math.radians(-8.0)
        _c, _s = math.cos(_rr), math.sin(_rr)
        Rx_roll = np.array([[1.0, 0.0, 0.0], [0.0, _c, -_s], [0.0, _s, _c]])
        R_goal = Rx_roll @ R_des
    D_world = R_des @ R_plug.T
    R_final = quat_to_mat(np.asarray(approach_quat(135.0, 0.0, 0.0), dtype=float))
    R_grasp = D_world.T @ R_final
    q_grasp = [float(v) for v in mat_to_quat(R_grasp)]

    # 3. Grasp the actual plug housing mid-box (TC with slight support clearance).
    grasp_xyz = [float(C_body[0]), float(C_body[1]), float(C_body[2] + 0.0030)]
    ok_g, det_g = d.grasp_at(
        d.arm,
        grasp_xyz,
        [{"quaternion": q_grasp}],
        force_n=14.0,
        expected_width_m=0.021,
        hover_dz=0.075,
        lift_dz=0.0,
        compensate_offset=False,
        grasp_timeout_s=12.0,
        hover_duration_s=1.2,
    )
    if not ok_g:
        return False, f"route_pick_failed:{color}:{det_g.get('stage')}"

    # 4. Measure actual grasp TCP pose and the rigid plug-in-TCP offset.
    tcp_g = d.call("get_tcp_pose", d.arm_args(), text="Read the actual TCP pose after closing on the plug housing.")
    td = tcp_g.get("data") or {}
    p_grasp = np.asarray(td.get("position_m") or grasp_xyz, dtype=float)
    q_grasp_act = np.asarray(td.get("quaternion_wxyz") or q_grasp, dtype=float)
    R_tcp_g = quat_to_mat(q_grasp_act)
    v_local = R_tcp_g.T @ (C_body - p_grasp)
    R_rel = R_tcp_g.T @ R_plug
    R_tcp_des = R_des @ R_rel.T
    q_des = [float(v) for v in mat_to_quat(R_tcp_des)]
    p_tcp_des = C_des - R_tcp_des @ v_local
    _dbg(
        "hold",
        color,
        "C_body",
        np.round(C_body, 4).tolist(),
        "p_grasp",
        np.round(p_grasp, 4).tolist(),
        "v_local",
        np.round(v_local, 4).tolist(),
        "C_des",
        np.round(C_des, 4).tolist(),
        "p_tcp_des",
        np.round(p_tcp_des, 4).tolist(),
        "R_grav",
        np.round(R_tcp_g[:, 2], 3).tolist(),
    )
    # 5. Lift clear of table/cradle before transiting.  A pure vertical lift
    #    keeps a table plug well clear so the following joint transit cannot
    #    scrape the table and shift the housing inside the parallel jaws.
    lift_clear = p_grasp + np.array([0.0, 0.0, 0.018])
    if not d.move_linear_current(d.arm, [float(v) for v in lift_clear], max_step_m=0.004, duration_s=0.7):
        return False, f"route_clear_lift_failed:{color}"
    # 6. Carry to the observed matching port; hover in front, then insert.
    n_out = np.asarray(port["normal"], dtype=float)
    n_out = n_out / max(float(np.linalg.norm(n_out)), 1e-9)
    hover = p_tcp_des + n_out * 0.025
    # Always gain height while still away from the panel, then translate
    # horizontally above the real port ledge/front slab.  A single diagonal
    # line from a table-level lift point can clip the ledge and rotate the
    # plug inside the jaws.
    high_z = float(max(p_tcp_des[2] + 0.015, hover[2] + 0.008, table_z + 0.060))
    z_safe = float(max(high_z, p_tcp_des[2] + 0.030, hover[2] + 0.020, table_z + 0.130))
    if not d.move_linear_current(
        d.arm, [float(p_grasp[0]), float(p_grasp[1]), z_safe], max_step_m=0.004, duration_s=0.9
    ):
        return False, f"route_transit_failed:{color}"
    mv_hi = d.call(
        "move_linear",
        {
            **d.arm_args(d.arm),
            "x": float(hover[0]),
            "y": float(hover[1]),
            "z": z_safe,
            "quaternion": [float(v) for v in q_des],
            "duration_s": 1.4,
            "timeout_s": 12.0,
            "max_step_m": 0.004,
            "position_tolerance_m": 0.0008,
            "rotation_tolerance_rad": 0.006,
        },
        text="Carry the held plug above the panel ledge to the clearance point in front of the matching port.",
    )
    if not d.ok(mv_hi):
        return False, f"route_transit_failed:{color}"
    high = [float(hover[0]), float(hover[1]), z_safe]
    high_z = z_safe
    # Re-observe the held plug at the transit pose.  The compliant cable chain
    # can pitch the housing about the jaw-closing axis during a carry; fit the
    # observed RGB-D housing points to the real box/tip geometry and iteratively
    # refresh the TCP->plug offset/orientation until the nose is level.
    for _it in range(1):
        est_h = None
        try:
            tcp_h = d.call(
                "get_tcp_pose", d.arm_args(), text="Read the transit TCP pose before re-observing the held plug."
            )
            th_data = tcp_h.get("data") or {}
            p_hold = np.asarray(th_data.get("position_m") or high, dtype=float)
            q_hold = np.asarray(th_data.get("quaternion_wxyz") or q_des, dtype=float)
            R_hold = quat_to_mat(q_hold)
            pred_center = p_hold + R_hold @ v_local
            obs_h = d.observe("wrist", depth_grid=(160, 120))
            if obs_h.get("image_path") and obs_h.get("depth"):
                est_h = _held_pose_est(obs_h, pred_center, allow_full=(_it == 0))
        except Exception as exc:
            _dbg("held reobs failed", color, exc)
        if est_h is None:
            break
        R_est = np.asarray(est_h["R"], dtype=float)
        cosang = (float(np.trace(R_goal.T @ R_est)) - 1.0) * 0.5
        ang_deg = math.degrees(math.acos(max(-1.0, min(1.0, cosang))))
        _dbg(
            "held fit",
            color,
            "it",
            _it,
            "angle",
            round(ang_deg, 1),
            "twist",
            round(float(est_h["twist_deg"]), 1),
            "center",
            np.round(est_h["center"], 4).tolist(),
            "pred",
            np.round(pred_center, 4).tolist(),
            "cost",
            round(float(est_h["cost"]), 5),
        )
        if not (ang_deg > 4.0 and float(est_h["cost"]) < 0.0020):
            break
        v_local = R_hold.T @ (np.asarray(est_h["center"], dtype=float) - p_hold)
        # Full correction on the first pass; half-gain on later passes keeps
        # the corrected wrist comfortably inside its flexion limit.
        gain = 1.0
        R_corr = R_goal @ R_est.T
        q_corr = mat_to_quat(R_corr)
        q_part = quat_slerp([1.0, 0.0, 0.0, 0.0], [float(v) for v in q_corr], gain)
        R_tcp_des = quat_to_mat([float(v) for v in q_part]) @ R_hold
        q_des = [float(v) for v in mat_to_quat(R_tcp_des)]
        p_tcp_des = C_des - R_tcp_des @ v_local
        hover = p_tcp_des + n_out * 0.025
        _dbg(
            "corrected held",
            color,
            "it",
            _it,
            "v_local",
            np.round(v_local, 4).tolist(),
            "p_tcp_des",
            np.round(p_tcp_des, 4).tolist(),
            "q_des",
            np.round(q_des, 3).tolist(),
        )
        if _it >= 2:
            break
        high_new = [float(hover[0]), float(hover[1]), float(max(high_z, p_tcp_des[2] + 0.015))]
        if not _move_pose_exact(
            d,
            d.arm,
            high_new,
            q_des,
            tol_m=0.0020,
            tol_rot_deg=1.2,
            max_iter=3,
            max_step_m=0.003,
            duration_s=1.2,
            text="Re-align the held plug at the transit clearance point.",
        ):
            break
    if not _move_pose_exact(
        d,
        d.arm,
        hover,
        q_des,
        tol_m=0.0030,
        tol_rot_deg=1.2,
        max_iter=4,
        max_step_m=0.003,
        duration_s=0.8,
        text="Approach the observed port entrance with closed-loop alignment.",
    ):
        return False, f"route_hover_failed:{color}"
    # Final fine alignment at the port hover: the descent itself can twist the
    # held housing slightly in the compliant jaws, so re-check it once more
    # immediately before inserting.
    for _hv in range(2):
        est_v = None
        try:
            tcp_v = d.call("get_tcp_pose", d.arm_args(), text="Read the hover TCP pose before a final alignment check.")
            tv = tcp_v.get("data") or {}
            p_v = np.asarray(tv.get("position_m") or hover, dtype=float)
            q_v = np.asarray(tv.get("quaternion_wxyz") or q_des, dtype=float)
            R_v = quat_to_mat(q_v)
            pred_v = p_v + R_v @ v_local
            obs_v = d.observe("wrist", depth_grid=(160, 120))
            if obs_v.get("image_path") and obs_v.get("depth"):
                est_v = _held_pose_est(obs_v, pred_v, allow_full=True)
        except Exception as exc:
            _dbg("hover reobs failed", color, exc)
        if est_v is None:
            break
        R_ev = np.asarray(est_v["R"], dtype=float)
        ang_v = math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(R_goal.T @ R_ev)) - 1.0) * 0.5))))
        _dbg(
            "hover fit",
            color,
            "hv",
            _hv,
            "angle",
            round(ang_v, 1),
            "cost",
            round(float(est_v["cost"]), 5),
            "center",
            np.round(est_v["center"], 4).tolist(),
            "pred",
            np.round(pred_v, 4).tolist(),
        )
        if not (ang_v > 2.5 and float(est_v["cost"]) < 0.0020):
            break
        v_local = R_v.T @ (np.asarray(est_v["center"], dtype=float) - p_v)
        R_corr_v = R_goal @ R_ev.T
        q_cv = mat_to_quat(R_corr_v)
        gain_v = 1.0
        q_pv = quat_slerp([1.0, 0.0, 0.0, 0.0], [float(x) for x in q_cv], gain_v)
        R_tcp_des = quat_to_mat([float(x) for x in q_pv]) @ R_v
        q_des = [float(x) for x in mat_to_quat(R_tcp_des)]
        p_tcp_des = C_des - R_tcp_des @ v_local
        hover_new = p_tcp_des + n_out * 0.025
        _dbg(
            "hover corrected",
            color,
            "v_local",
            np.round(v_local, 4).tolist(),
            "p_tcp_des",
            np.round(p_tcp_des, 4).tolist(),
            "hover_new",
            np.round(hover_new, 4).tolist(),
            "q_des",
            np.round(q_des, 3).tolist(),
        )
        if not _move_pose_exact(
            d,
            d.arm,
            hover_new,
            q_des,
            tol_m=0.0020,
            tol_rot_deg=1.0,
            max_iter=3,
            max_step_m=0.0025,
            duration_s=0.8,
            text="Fine-align the held plug at the port hover.",
        ):
            break
        hover = hover_new
    if not _move_pose_exact(
        d,
        d.arm,
        p_tcp_des,
        q_des,
        tol_m=0.0022,
        tol_rot_deg=1.0,
        max_iter=4,
        max_step_m=0.0015,
        duration_s=0.9,
        text="Insert the actual plug nose straight into the matching hollow port.",
    ):
        return False, f"route_insert_failed:{color}"
    # Open the jaws just past the plug width (35 mm clear gap) to release the
    # seated housing; a full-range single opening can load the wrist posture.
    rel = d.call(
        "set_gripper",
        {**d.arm_args(d.arm), "open_percent": 35.0, "duration_s": 0.7},
        text="Open the fingers just enough to release the seated plug from the port.",
    )
    if not d.ok(rel):
        return False, f"route_release_failed:{color}"
    retract = p_tcp_des + n_out * 0.045
    if not d.move_linear_current(
        d.arm, [float(retract[0]), float(retract[1]), float(retract[2])], max_step_m=0.004, duration_s=0.6
    ):
        return False, f"route_retract_failed:{color}"
    if not d.move_linear_current(
        d.arm, [float(retract[0]), float(retract[1]), float(retract[2] + 0.070)], max_step_m=0.004, duration_s=0.6
    ):
        return False, f"route_clear_failed:{color}"
    try:
        d.call("move_ready", d.arm_args(), text="Return the arm clear of the panel before the next cable.")
    except Exception:
        pass
    return True, ""


def POLICY(d: Any) -> tuple[bool, str]:
    """Observe the real plugs/ports, grasp each housing and seat it in its port."""
    over0 = d.observe("overhead", depth_grid=(160, 120))
    if not over0.get("image_path") or not over0.get("depth"):
        return False, "routing_overhead_observation_failed"
    oc = _cloud_from_obs(over0)
    if oc is None:
        return False, "routing_overhead_cloud_failed"
    table_z = _table_z(over0, oc)
    wrist0 = d.observe("wrist", depth_grid=(160, 120))
    if not wrist0.get("image_path") or not wrist0.get("depth"):
        return False, "routing_wrist_observation_failed"
    tcp = d.call(
        "get_tcp_pose", d.arm_args(), text="Read the TCP pose to orient the observed panel normal toward the robot."
    )
    tcp_pos = (tcp.get("data") or {}).get("position_m") or [0.30, 0.0, 0.22]

    ports = _observe_ports(over0, wrist0, table_z, [float(v) for v in tcp_pos])
    if not ports:
        return False, "no_coloured_port_labels_or_ports_observed"
    have_colors = [c for c in ("blue", "yellow", "green") if c in ports]
    if not have_colors:
        return False, "observed_ports_missing_cable_colours"
    label_xs = [float(p["x_label"]) for p in ports.values()]
    label_x = float(np.median(label_xs))
    panel_x_limit = label_x - 0.015

    routed: list[dict[str, Any]] = []
    processed: set[str] = set()
    for _ in range(3):
        # Fresh overhead observation to locate the remaining real coloured plugs.
        over = d.observe("overhead", depth_grid=(160, 120))
        if not over.get("image_path") or not over.get("depth"):
            return False, "routing_overhead_reobserve_failed"
        rought = _rough_plugs(over, table_z, panel_x_limit, tuple(c for c in have_colors if c not in processed))
        pending = [c for c in have_colors if c not in processed and c in rought and c in ports]
        if not pending:
            break
        # Route elevated/suspended plugs first: later arm sweeps near the panel
        # can disturb a hanging plug much more than a flat plug resting on the
        # table, so handle the highest observed plug first.
        # Route an elevated/suspended plug first; then handle low table
        # plugs from the right (-Y) side toward the left so the arm does
        # not have to sweep across already-routed ports/cables.
        pending.sort(key=lambda c: (0 if float(rought[c][2]) - table_z > 0.05 else 1, float(rought[c][1])))
        color = pending[0]
        ok, reason = _pick_and_route_one(d, color, rought[color], ports[color], table_z, panel_x_limit)
        if not ok:
            return False, reason
        processed.add(color)
        routed.append(
            {
                "color": color,
                "port_observed_yz_m": [round(float(ports[color]["y"]), 4), round(float(ports[color]["z"]), 4)],
                "plug_observed_rough_xyz_m": [round(float(v), 4) for v in rought[color]],
            }
        )
    if len(processed) < 3:
        return False, f"not_all_cables_routed:{sorted(processed)}"
    d.result.privileged["goal_evidence"] = {
        "routed_plugs_observed_by_policy": routed,
        "observed_port_colours": sorted(ports.keys()),
    }
    return True, ""


# --------------------------------------------------------------------------- #
# Independent post-attempt verifier
# --------------------------------------------------------------------------- #


def VERIFIER(app: Any, task: dict[str, Any], result: Any, init_pose: dict[str, Any] | None) -> dict[str, Any]:
    """Independent final-geometry verification on the real simulator state."""
    from zion_agent.sim.cable_scenarios import evaluate_routing
    from zion_agent.training.dataset_v2 import _extract_telemetry_values, _trace_call_records

    scene = str(task.get("task_id") or "cable_routing_a")
    report = evaluate_routing(app.engine, scene)
    plugs = report.get("plugs") or []
    color_match = bool(plugs) and all(str(p.get("cable_color")) == str(p.get("target_port_color")) for p in plugs)
    all_ok = bool(report.get("ok"))
    seated_ok = bool(all_ok and color_match and len(plugs) == 3)

    calls = _trace_call_records(result)
    invalid = []
    for c in calls:
        r = c.get("result") or {}
        ok = bool(r.get("ok"))
        data = r.get("data") if isinstance(r.get("data"), dict) else {}
        if data.get("ok") is False or data.get("reached") is False or data.get("converged") is False:
            ok = False
        if data.get("collision_free") is False:
            ok = False
        if c.get("name") == "grasp_object" and data.get("state") not in (None, "force_reached"):
            ok = False
        if (not ok) or r.get("error"):
            invalid.append({"name": c.get("name"), "error": r.get("error")})
    tele = _extract_telemetry_values(result)
    safety_ok = bool(not tele.get("damage") and not tele.get("overload")) and bool(
        tele.get("peak_force_n") is None or float(tele["peak_force_n"]) <= 24.0 * 1.10
    )
    calls_ok = bool(calls) and not invalid and safety_ok

    dists = [
        p.get("distance_to_assigned_port_m")
        for p in plugs
        if isinstance(p.get("distance_to_assigned_port_m"), (int, float))
    ]
    dots = [p.get("nose_axis_dot_x") for p in plugs if isinstance(p.get("nose_axis_dot_x"), (int, float))]
    metrics = {
        "routed_plugs": len(plugs),
        "all_plugs_ok": all_ok,
        "color_match": color_match,
        "max_distance_to_assigned_port_m": round(max(dists), 4) if dists else None,
        "min_nose_axis_dot_x": round(min(dots), 4) if dots else None,
        "peak_force_n": tele.get("peak_force_n"),
        "invalid_call_count": len(invalid),
    }
    checks = [
        {
            "id": "all_plugs_seated_in_matching_ports",
            "passed": seated_ok,
            "evidence": {"scene": scene, "plugs": plugs, "color_match": color_match},
        },
        {
            "id": "valid_calls_and_safety",
            "passed": calls_ok,
            "evidence": {
                "invalid_calls": invalid,
                "call_count": len(calls),
                "damage": tele.get("damage"),
                "overload": tele.get("overload"),
                "peak_force_n": tele.get("peak_force_n"),
            },
        },
    ]
    return {"ok": bool(seated_ok and calls_ok), "checks": checks, "metrics": metrics}
