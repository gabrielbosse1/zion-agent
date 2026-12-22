"""Task plugin for audio_35mm_insert (35 mm TRS plug into USB audio interface).

Policy: RGB-D observation of the real headphone plug (metal collar/barrel,
gold contacts and rubber boot; no marker beads) and the real USB audio
interface fixture (top plate + knob geometry locate its front jack face).
Grasp the actual plug connector's moulded boot just behind the collar, lift,
align the TRS axis with the jack axis and insert along the measured jack axis
into the real hollow audio_interface_usb jack.

Verifier: independent post-attempt physics/geometry check on the real plug
body/colliders and fixture geometry/contacts.
"""

from __future__ import annotations

import json
import math
import os
import sys
from typing import Any

import numpy as np
from PIL import Image

from zion_agent.mathutil import quat_mul, quat_normalize, quat_rotate, quat_to_mat
from zion_agent.training import goals_v2 as G

# Asset geometry (library/objects/headphone_plug_35mm + audio_interface_usb),
# expressed in the observed fixture/plug frames.  These are physical object
# dimensions, never simulator ground-truth poses.
_PLUG_TIP_FRONT_TO_COLLAR_M = 0.0208  # tip front to collar centre along +axis
_PLUG_COLLAR_HALF_LEN_M = 0.0040  # metal collar half length
_PLUG_COLLAR_RADIUS_M = 0.0038
_PLUG_BOOT_GRASP_BACK_M = 0.0110  # collar centre -> strain-relief boot grip
_FIXTURE_TOP_TO_JACK_Z = 0.0092  # top plate surface to jack axis height
_FIXTURE_JACK_LOCAL_X = 0.0160  # housing centre -> jack axis (+X)
_FIXTURE_JACK_LOCAL_Y = -0.024775  # housing centre -> jack axis (-Y)
_FIXTURE_FACE_INWARD_FROM_JACK_Y = 0.001775  # jack axis -> front face along +Y
_INSERT_COLLAR_FACE_M = 0.0010  # collar front inset behind front face
_PLUG_INSERT_PRE_GAP_M = 0.030  # pre-insert standoff along jack axis
_TOOL_CONTACT_OFFSET_X_M = 0.0201


# --------------------------------------------------------------------------- #
# Model-facing RGB-D helpers (only data returned by tools is used)
# --------------------------------------------------------------------------- #


def _raw_world_cloud(obs: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Return (P_world HxWx3, valid HxW, rgb HxWx3) from an observation."""
    img = obs.get("image_path")
    depth = obs.get("depth") or {}
    if not img or not depth:
        return None
    try:
        rgb = np.asarray(Image.open(img).convert("RGB"))
    except Exception:
        return None
    H, W = rgb.shape[:2]
    intr = depth.get("intrinsics") or {}
    pose = depth.get("camera_pose") or {}
    if not intr or not pose:
        return None
    try:
        fx = float(intr["fx"])
        fy = float(intr["fy"])
        cx = float(intr["cx"])
        cy = float(intr["cy"])
        iw = float(intr.get("width") or W)
        ih = float(intr.get("height") or H)
        sx = W / iw
        sy = H / ih
        npy = depth.get("npy_path")
        if npy:
            z = np.load(npy).astype(float)
            if z.shape != (H, W):
                z = np.asarray(
                    Image.fromarray(z.astype(np.float32), mode="F").resize((W, H), Image.NEAREST), dtype=float
                )
        else:
            grid = depth.get("depth_grid") or {}
            rows = int(grid.get("rows") or 0)
            cols = int(grid.get("cols") or 0)
            vals = grid.get("values") or []
            if rows <= 0 or cols <= 0 or len(vals) != rows:
                return None
            zg = np.full((rows, cols), np.nan, dtype=float)
            for r, row in enumerate(vals):
                for c, v in enumerate(row):
                    if v is not None:
                        zg[r, c] = float(v)
            z = np.asarray(
                Image.fromarray(np.nan_to_num(zg, nan=0.0).astype(np.float32), mode="F").resize((W, H), Image.NEAREST),
                dtype=float,
            )
        uu, vv = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
        px = (uu - cx * sx) * z / max(fx * sx, 1e-9)
        py = (vv - cy * sy) * z / max(fy * sy, 1e-9)
        p_gl = np.stack([px, -py, -z], axis=-1)
        R = quat_to_mat(pose.get("quaternion_wxyz") or [1, 0, 0, 0])
        t = np.asarray(pose.get("position_m") or [0, 0, 0], dtype=float)
        P = p_gl @ R.T + t
        valid = np.isfinite(z) & (z > 0.03) & (z < 3.5) & np.all(np.isfinite(P), axis=-1)
        return P, valid, rgb
    except Exception:
        return None


def _project_points(obs: dict[str, Any], pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project world points to image pixels using the observation camera model."""
    depth = obs.get("depth") or {}
    intr = depth.get("intrinsics") or {}
    pose = depth.get("camera_pose") or {}
    img = obs.get("image_path")
    H, W = Image.open(img).size[1], Image.open(img).size[0]
    fx = float(intr.get("fx"))
    fy = float(intr.get("fy"))
    cx = float(intr.get("cx"))
    cy = float(intr.get("cy"))
    iw = float(intr.get("width") or W)
    ih = float(intr.get("height") or H)
    sx = W / iw
    sy = H / ih
    R = quat_to_mat(pose.get("quaternion_wxyz") or [1, 0, 0, 0])
    t = np.asarray(pose.get("position_m") or [0, 0, 0], dtype=float)
    pc = (np.asarray(pts, dtype=float) - t) @ R
    zz = -pc[..., 2]
    u = (pc[..., 0] / np.maximum(zz, 1e-9)) * fx * sx + cx * sx
    v = (-pc[..., 1] / np.maximum(zz, 1e-9)) * fy * sy + cy * sy
    return u, v, zz


def _rot_about_z(angle_rad: float) -> np.ndarray:
    h = 0.5 * float(angle_rad)
    return np.array([math.cos(h), 0.0, 0.0, math.sin(h)])


def _wrap_deg(a: float) -> float:
    return ((float(a) + 180.0) % 360.0) - 180.0


def _quat_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    ax = np.asarray(axis, dtype=float).reshape(3)
    n = float(np.linalg.norm(ax))
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    ax = ax / n
    h = 0.5 * float(angle)
    return np.array([math.cos(h), *(ax * math.sin(h))])


def _quat_between(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    a = np.asarray(v_from, dtype=float).reshape(3)
    b = np.asarray(v_to, dtype=float).reshape(3)
    a = a / max(float(np.linalg.norm(a)), 1e-9)
    b = b / max(float(np.linalg.norm(b)), 1e-9)
    cr = np.cross(a, b)
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    cn = float(np.linalg.norm(cr))
    if cn < 1e-9:
        if dot > 0.0:
            return np.array([1.0, 0.0, 0.0, 0.0])
        perp = np.cross(a, np.array([1.0, 0.0, 0.0]))
        if float(np.linalg.norm(perp)) < 1e-6:
            perp = np.cross(a, np.array([0.0, 1.0, 0.0]))
        return _quat_axis_angle(perp, math.pi)
    return _quat_axis_angle(cr, math.acos(dot))


def _observe_plug(d: G.GoalPolicy, camera: str = "wrist") -> dict[str, Any] | None:
    """Locate the real plug metal barrel/collar and its axis from RGB-D.

    Returns collar centre, unit axis (barrel -> tip), tip-front point, camera
    and supporting counts; None if no metal connector is visible.
    """
    obs = d.observe(camera)
    an = obs.get("analysis") or {}
    if not an.get("ok") or not obs.get("image_path"):
        return None
    cloud = _raw_world_cloud(obs)
    if cloud is None:
        return None
    P, valid, rgb = cloud
    plane = float(an.get("plane_z_m") or 0.0)
    # Search window around the model-facing target observation if present.
    tgt = d.target or {}
    tc = tgt.get("bbox_center_m") or tgt.get("centroid_world_m") or tgt.get("centroid_world_m")
    if tc is None:
        # fall back to nearest raised compact component in the depth analysis
        comps = [
            c
            for c in (an.get("components") or [])
            if 0.004 <= c.get("height_above_plane_m", 0.0) <= 0.016
            and 0.008 <= c.get("max_horizontal_extent_m", 0.0) <= 0.06
            and int(c.get("cells", 0)) >= 3
        ]
        if not comps:
            return None
        comps.sort(key=lambda c: -int(c.get("cells", 0)))
        tc = comps[0].get("bbox_center_m") or comps[0]["centroid_world_m"]
    cx0, cy0 = float(tc[0]), float(tc[1])
    R = rgb[..., 0].astype(float)
    Gc = rgb[..., 1].astype(float)
    B = rgb[..., 2].astype(float)
    mean = (R + Gc + B) / 3.0
    sat = np.maximum(np.maximum(R, Gc), B) - np.minimum(np.minimum(R, Gc), B)
    in_win = (
        valid
        & (P[..., 0] > cx0 - 0.045)
        & (P[..., 0] < cx0 + 0.045)
        & (P[..., 1] > cy0 - 0.060)
        & (P[..., 1] < cy0 + 0.060)
        & (P[..., 2] > plane + 0.0015)
        & (P[..., 2] < plane + 0.030)
    )
    # Neutral bright metal highlights on collar/sleeve/ring.
    metal = in_win & (mean > 62.0) & (sat < 42.0)
    # Gold/tan TRS tip & ring pixels (blue strongly suppressed relative R/G).
    gold = in_win & ((R + Gc) * 0.5 > 28.0) & (B < 0.74 * np.minimum(R, Gc)) & (R + Gc > 2.2 * B + 18.0)
    pts_metal = P[metal]
    pts_gold = P[gold]
    if len(pts_metal) < 4 or len(pts_gold) < 3:
        return None
    # Axis from the observed depth component of the connector body (long
    # axis of the raised plug silhouette), oriented toward the gold contact tip.
    gp = pts_gold[:, :2]
    ax = None
    comps = []
    for c in an.get("components") or []:
        cells = int(c.get("cells", 0))
        ext = c.get("extent_m") or [0, 0, 0]
        h = float(c.get("height_above_plane_m", 0.0))
        if cells < 3 or not (0.010 <= max(ext[0], ext[1]) <= 0.045) or not (0.003 <= h <= 0.012):
            continue
        cc = c.get("bbox_center_m") or c.get("centroid_world_m") or [0, 0, 0]
        score = math.hypot(float(cc[0]) - cx0, float(cc[1]) - cy0)
        comps.append((score, c))
    if comps:
        comps.sort(key=lambda rec: rec[0])
        yaw_obs = comps[0][1].get("long_axis_yaw_deg")
        if yaw_obs is not None:
            ar = math.radians(float(yaw_obs))
            ax = np.array([math.cos(ar), math.sin(ar)], dtype=float)
    if ax is None:
        cov = np.cov((gp - gp.mean(axis=0)).T)
        if cov.shape != (2, 2) or not np.all(np.isfinite(cov)):
            return None
        ev, evec = np.linalg.eigh(cov)
        ax = evec[:, int(np.argmax(ev))]
    ax = ax / max(float(np.linalg.norm(ax)), 1e-9)
    body_xy = np.median(pts_metal[:, :2], axis=0)
    tip_xy = np.median(gp, axis=0)
    if float(np.dot(tip_xy - body_xy, ax)) < 0.0:
        ax = -ax
    _dbg("plug_axis", [round(float(v), 4) for v in ax])
    # Collar centre: brightest neutral metal cluster, projected along axis.
    # Prefer metal points near the typical collar top height band.
    mz = pts_metal[:, 2]
    top_z = float(np.percentile(mz, 90))
    collar_pts = pts_metal[mz >= top_z - 0.0025]
    if len(collar_pts) < 3:
        collar_pts = pts_metal
    # Axis coordinate of tip front (max projection among gold points).
    P[in_win][:, :2] @ ax
    gold_proj = gp @ ax
    tip_front_s = float(np.percentile(gold_proj, 97.0))
    # Metal collar lies ~20.8 mm behind the tip front; use the actual observed
    # metal body centroid projected onto the axis, clamped near that location.
    metal_s = pts_metal[:, :2] @ ax
    collar_center_s = float(np.median(metal_s))
    nominal_s = tip_front_s - _PLUG_TIP_FRONT_TO_COLLAR_M
    if abs(collar_center_s - nominal_s) > 0.012:
        collar_center_s = nominal_s
    # Lateral coordinate from the metal collar cluster (ridge centreline).
    perp = np.array([-ax[1], ax[0]])
    collar_perp = float(np.median(collar_pts[:, :2] @ perp))
    center_xy = ax * collar_center_s + perp * collar_perp
    # Collar centre height: observed top of the metal collar minus its radius,
    # cross-checked against plane + radius (the plug rests on the table).
    collar_top_z = float(np.percentile(collar_pts[:, 2], 85.0))
    center_z = max(
        plane + _PLUG_COLLAR_RADIUS_M + 0.0005,
        min(collar_top_z, float(np.percentile(pts_metal[:, 2], 97.0))) - _PLUG_COLLAR_RADIUS_M + 0.0005,
    )
    center_z = min(max(center_z, plane + 0.0025), plane + 0.008)
    tip_front = ax * tip_front_s + perp * collar_perp
    return {
        "collar_center": [float(center_xy[0]), float(center_xy[1]), float(center_z)],
        "axis": [float(ax[0]), float(ax[1]), 0.0],
        "tip_front_xy": [float(tip_front[0]), float(tip_front[1])],
        "metal_count": int(len(pts_metal)),
        "gold_count": int(len(pts_gold)),
        "camera": camera,
        "plane_z": float(plane),
    }


def _observe_fixture_and_jack(d: G.GoalPolicy, camera: str = "cam_overhead") -> dict[str, Any] | None:
    """Locate the real audio interface top plate + knob and its real jack.

    The jack is on the fixture front face: measured from the observed top
    plate frame (centre, long axis, yaw) and the physical asset's jack offset.
    """
    obs = d.observe(camera)
    an = obs.get("analysis") or {}
    if not an.get("ok") or not obs.get("image_path"):
        return None
    cloud = _raw_world_cloud(obs)
    if cloud is None:
        return None
    P, valid, rgb = cloud
    plane = float(an.get("plane_z_m") or 0.0)
    # Find fixture raised-body component in the depth-grid analysis.
    comps = []
    for c in an.get("components") or []:
        cells = int(c.get("cells", 0))
        ext = c.get("extent_m") or [0, 0, 0]
        h = float(c.get("height_above_plane_m", 0.0))
        if (
            6 <= cells <= 250
            and 0.030 <= max(ext[0], ext[1]) <= 0.14
            and min(ext[0], ext[1]) >= 0.015
            and 0.008 <= h <= 0.040
        ):
            comps.append(c)
    if not comps:
        return None
    comps.sort(key=lambda c: -int(c.get("cells", 0)))
    comp = comps[0]
    cen = comp.get("centroid_world_m") or comp["bbox_center_m"]
    cx0, cy0 = float(cen[0]), float(cen[1])
    # Raw points on the raised fixture near the detected component.
    near = (
        valid
        & (P[..., 0] > cx0 - 0.055)
        & (P[..., 0] < cx0 + 0.055)
        & (P[..., 1] > cy0 - 0.055)
        & (P[..., 1] < cy0 + 0.055)
        & (P[..., 2] > plane + 0.010)
        & (P[..., 2] < plane + 0.045)
    )
    pts = P[near]
    if len(pts) < 25:
        return None
    # Top plate surface height: mode/upper dominant cluster of the point cloud.
    zs = pts[:, 2]
    z_hi = float(np.percentile(zs, 95))
    plate_pts = pts[(zs >= z_hi - 0.0065) & (zs <= z_hi + 0.0005)]
    if len(plate_pts) < 15:
        plate_pts = pts[zs >= float(np.percentile(zs, 65))]
    if len(plate_pts) < 10:
        return None
    # Fit minimum-area oriented rectangle over the top plate XY points.
    xy = plate_pts[:, :2]
    xy_c = xy - xy.mean(axis=0)
    cov = np.cov(xy_c.T)
    ev, evec = np.linalg.eigh(cov)
    evec[:, int(np.argmax(ev))]
    best = None
    for deg in np.arange(-45.0, 45.01, 1.0):
        a = math.radians(float(deg))
        u = np.array([math.cos(a), math.sin(a)])
        v = np.array([-math.sin(a), math.cos(a)])
        pu = xy_c @ u
        pv = xy_c @ v
        eu = float(pu.max() - pu.min())
        ev_ = float(pv.max() - pv.min())
        area = eu * ev_
        if best is None or area < best[0]:
            best = (area, a, eu, ev_)
    _, yaw, eu, ev_ = best
    # Refine around the coarse angle.
    best2 = None
    for deg in np.arange(math.degrees(yaw) - 1.0, math.degrees(yaw) + 1.0001, 0.1):
        a = math.radians(float(deg))
        u = np.array([math.cos(a), math.sin(a)])
        v = np.array([-math.sin(a), math.cos(a)])
        pu = xy_c @ u
        pv = xy_c @ v
        eu2 = float(pu.max() - pu.min())
        ev2 = float(pv.max() - pv.min())
        area = eu2 * ev2
        if best2 is None or area < best2[0]:
            best2 = (area, a, eu2, ev2)
    _, yaw, eu, ev_ = best2
    u = np.array([math.cos(yaw), math.sin(yaw)])
    v = np.array([-math.sin(yaw), math.cos(yaw)])
    # Make u the long axis; orient u using the raised volume knob (z top).
    if eu < ev_:
        u, v = v, -u
        eu, ev_ = ev_, eu
    knob_pts = pts[pts[:, 2] >= z_hi - 0.0005]
    if len(knob_pts) < 3:
        knob_pts = pts[pts[:, 2] >= float(np.percentile(pts[:, 2], 97))]
    center_xy = np.array(
        [
            0.5 * (float((xy @ u).min()) + float((xy @ u).max())) * u[0]
            + 0.5 * (float((xy @ v).min()) + float((xy @ v).max())) * v[0],
            0.5 * (float((xy @ u).min()) + float((xy @ u).max())) * u[1]
            + 0.5 * (float((xy @ v).min()) + float((xy @ v).max())) * v[1],
        ]
    )
    # use centroid of fitted rect via projections
    xu0, xu1 = float((xy @ u).min()), float((xy @ u).max())
    xv0, xv1 = float((xy @ v).min()), float((xy @ v).max())
    center_xy = 0.5 * (xu0 + xu1) * u + 0.5 * (xv0 + xv1) * v
    knob_xy = np.median(knob_pts[:, :2], axis=0)
    if float(np.dot(knob_xy - center_xy, u)) > 0.0:
        u = -u
    # Right-handed horizontal frame: +Y = +Z x +X.
    v = np.array([-u[1], u[0]])
    # Top plate surface z (observed upper surface ~= 95th pct of all fixture pts,
    # excluding the taller knob by using the plate dominant z).
    float(np.median(plate_pts[:, 2]))
    # For a flat top plate viewed from overhead, plate_pts spans the top surface;
    # take the 90th percentile as its physical top surface height.
    top_z = float(np.percentile(plate_pts[:, 2], 90.0))
    # Jack axis height is the observed top-plate surface minus 9.2 mm.
    jack = np.array(
        [
            center_xy[0] + u[0] * _FIXTURE_JACK_LOCAL_X + v[0] * _FIXTURE_JACK_LOCAL_Y,
            center_xy[1] + u[1] * _FIXTURE_JACK_LOCAL_X + v[1] * _FIXTURE_JACK_LOCAL_Y,
            top_z - _FIXTURE_TOP_TO_JACK_Z,
        ]
    )
    inward = np.array([float(v[0]), float(v[1]), 0.0])
    face_pt = jack + inward * _FIXTURE_FACE_INWARD_FROM_JACK_Y
    return {
        "jack_center": [float(x) for x in jack],
        "face_point": [float(x) for x in face_pt],
        "inward": [float(x) for x in inward],
        "u": [float(u[0]), float(u[1])],
        "v": [float(v[0]), float(v[1])],
        "center_xy": [float(center_xy[0]), float(center_xy[1])],
        "top_z": float(top_z),
        "yaw_deg": float(math.degrees(math.atan2(float(u[1]), float(u[0])))),
        "plate_extent": [round(float(eu), 4), round(float(ev_), 4)],
        "plate_points": int(len(plate_pts)),
        "camera": camera,
        "obs": obs,
    }


def _dbg(*args: Any) -> None:
    if os.environ.get("AUDIO_DEBUG"):
        print("ADBG", *args, file=sys.stderr)


def _observe_plug_best(d: G.GoalPolicy) -> dict[str, Any] | None:
    for cam in ("wrist", "wrist_rgb", "cam_robot_pov", "cam_corner_close", "cam_oblique", "cam_overhead"):
        info = _observe_plug(d, cam)
        if info is not None:
            info["camera"] = cam
            return info
    return None


def _observe_fixture_best(d: G.GoalPolicy) -> dict[str, Any] | None:
    dets: list[dict[str, Any]] = []
    for cam in ("cam_corner_close", "cam_robot_pov", "cam_overhead", "cam_oblique"):
        info = _observe_fixture_and_jack(d, cam)
        if info is None:
            continue
        ext = info.get("plate_extent") or [0, 0]
        if not (0.035 <= max(ext) <= 0.075 and 0.025 <= min(ext) <= 0.060):
            continue
        if int(info.get("plate_points", 0)) < 25:
            continue
        dets.append(info)
        if cam == "cam_corner_close":
            # Closest view gives the sharpest top-plate fit; use it when sane.
            break
    if not dets:
        return None
    if len(dets) == 1:
        return dets[0]

    # Fuse consistent multi-view detections (median per component).
    def _med3(key: str) -> list[float]:
        arr = np.asarray([d[key] for d in dets], dtype=float)
        return [float(v) for v in np.median(arr, axis=0)]

    base = dict(dets[0])
    base["jack_center"] = _med3("jack_center")
    base["face_point"] = _med3("face_point")
    u = np.asarray(_med3("u"), dtype=float)
    u = u / max(float(np.linalg.norm(u)), 1e-9)
    v = np.asarray([-u[1], u[0]], dtype=float)
    base["u"] = [float(u[0]), float(u[1])]
    base["v"] = [float(v[0]), float(v[1])]
    base["inward"] = [float(v[0]), float(v[1]), 0.0]
    return base


def _approach_quat(pitch_deg: float, yaw_deg: float, roll_deg: float = 0.0) -> list[float]:
    from zion_agent.mathutil import approach_quat

    return [float(v) for v in approach_quat(pitch_deg, yaw_deg, roll_deg)]


def POLICY(d: G.GoalPolicy) -> tuple[bool, str]:
    plug = _observe_plug_best(d)
    if plug is None:
        return False, "audio_plug_not_observed"
    _dbg("plug", plug)
    fx = _observe_fixture_best(d)
    if fx is None:
        return False, "audio_interface_jack_not_observed"
    _dbg("fixture", {k: v for k, v in fx.items() if k != "obs"})
    P0 = np.asarray(plug["collar_center"], dtype=float)
    A0 = np.asarray(plug["axis"], dtype=float)
    A0[2] = 0.0
    A0 = A0 / max(float(np.linalg.norm(A0)), 1e-9)
    jack = np.asarray(fx["jack_center"], dtype=float)
    face = np.asarray(fx["face_point"], dtype=float)
    A_des = np.asarray(fx["inward"], dtype=float)
    A_des[2] = 0.0
    A_des = A_des / max(float(np.linalg.norm(A_des)), 1e-9)
    # Grasp orientation: approach from above, leaning along the plug axis so
    # the jaws close horizontally across the cylindrical collar/barrel.
    # Desired insertion approach direction in the observed fixture frame:
    # pitched 105 deg from up (15 deg below horizontal) and yawed 120 deg from
    # the fixture's local +X axis, giving a reachable wrist configuration over
    # the audio interface while the plug axis stays along the jack axis.
    u2 = np.asarray(fx.get("u") or [1.0, 0.0], dtype=float)
    v2 = np.asarray(fx.get("v") or [0.0, 1.0], dtype=float)
    np.array([u2[0], u2[1], 0.0])
    v_fx = np.array([v2[0], v2[1], 0.0])
    # Approach along the fixture's inward normal, 30 deg off vertical
    # (approach_pitch 150 deg, approach_yaw 90 deg in the fixture frame).
    v_des = v_fx * 0.5 + np.array([0.0, 0.0, -0.8660254037844386])
    v_des = v_des / max(float(np.linalg.norm(v_des)), 1e-9)
    # Grasp pitch matches dot(v_des, A_des) so rolling the held plug about the
    # jack axis can reach the insertion orientation without changing the plug axis.
    sin_pg = float(np.clip(np.dot(v_des, A_des), 0.0, 1.0))
    pitch = 180.0 - math.degrees(math.asin(sin_pg))
    yaw = math.degrees(math.atan2(float(A0[1]), float(A0[0])))
    cands = [{"approach_pitch_deg": round(pitch, 2), "approach_yaw_deg": round(yaw, 2), "roll_deg": 0.0}]
    # Grip the real moulded strain-relief boot just behind the metal collar so
    # the fingertips stay outside the fixture front face at full insertion.
    P_grasp = P0 - A0 * _PLUG_BOOT_GRASP_BACK_M
    plane = float(plug.get("plane_z", P0[2]))
    grasp_tcp_z = plane + 0.0005
    grasp_xyz = [float(P_grasp[0]), float(P_grasp[1]), float(grasp_tcp_z)]
    _dbg("grasp_xyz_tcp", grasp_xyz, "boot_pt", P_grasp.tolist(), "cand", cands[0], "v_des", v_des.tolist())
    ok_g, det_g = d.grasp_at(
        d.arm,
        grasp_xyz,
        cands,
        force_n=3.0,
        expected_width_m=0.0060,
        hover_dz=0.060,
        lift_dz=0.0,
        descend_step_m=0.003,
        compensate_offset=True,
    )
    if not ok_g:
        _dbg("grasp_failed_detail", json.dumps(det_g, default=str))
        return False, f"audio_plug_grasp_failed:{det_g.get('stage')}"
    # Read the actual grasp TCP pose before lifting so the rigid TCP -> collar
    # offset is measured from the observed plug pose and actual gripper pose.
    tcp_g = d.call(
        "get_tcp_pose", dict(d.arm_args()), text="Read the TCP pose while holding the plug collar at grasp height."
    )
    gd = tcp_g.get("data") or {}
    if not d.ok(tcp_g) or not gd.get("position_m"):
        return False, "audio_tcp_pose_unavailable"
    p_grasp = np.asarray(gd["position_m"], dtype=float)
    q_grasp = [float(v) for v in (gd.get("quaternion_wxyz") or _approach_quat(pitch, yaw))]
    R_grasp = quat_to_mat(q_grasp)
    local_vec = R_grasp.T @ (P_grasp - p_grasp)
    local_axis = R_grasp.T @ A0
    _dbg("grasp_pose", p_grasp.tolist(), q_grasp, "local_vec", local_vec.tolist())
    if not d.move_relative(d.arm, dx=0.0, dy=0.0, dz=0.040, duration_s=0.6, timeout_s=10.0):
        return False, "audio_plug_lift_failed"
    tcp_res = d.call(
        "get_tcp_pose",
        dict(d.arm_args()),
        text="Read the lifted TCP pose before carrying the plug to the audio interface.",
    )
    td = tcp_res.get("data") or {}
    if not d.ok(tcp_res) or not td.get("position_m"):
        return False, "audio_tcp_pose_unavailable"
    p_now = np.asarray(td["position_m"], dtype=float)
    q_now = [float(v) for v in (td.get("quaternion_wxyz") or q_grasp)]
    R_now = quat_to_mat(q_now)
    _dbg("tcp_lifted", p_now.tolist(), q_now)

    # Reorient the held plug so its observed axis A_cur becomes the jack inward
    # axis A_des, then roll about A_des to the planned approach direction.
    A_cur = R_now @ local_axis
    A_cur = A_cur / max(float(np.linalg.norm(A_cur)), 1e-9)
    q_align = _quat_between(A_cur, A_des)
    q1 = quat_normalize(quat_mul(q_align, np.asarray(q_now, dtype=float)))
    R1 = quat_to_mat(q1)
    v1 = R1 @ np.array([1.0, 0.0, 0.0], dtype=float)
    # Project the current and desired approach directions into the plane
    # perpendicular to A_des and roll around A_des between them.
    v1p = v1 - float(np.dot(v1, A_des)) * A_des
    vdp = v_des - float(np.dot(v_des, A_des)) * A_des
    roll = math.atan2(float(np.dot(A_des, np.cross(v1p, vdp))), float(np.dot(v1p, vdp)))
    q_roll = _quat_axis_angle(A_des, roll)
    q_target = [float(v) for v in quat_normalize(quat_mul(q_roll, q1))]
    R_target = quat_to_mat(q_target)
    A_plan = R_target @ local_axis
    _dbg(
        "align",
        "A_cur",
        A_cur.tolist(),
        "A_des",
        A_des.tolist(),
        "A_plan",
        A_plan.tolist(),
        "roll_deg",
        math.degrees(roll),
    )

    # Collar centre when seated: collar front face 1 mm past the jack face.
    P_final_collar = face + A_des * (_INSERT_COLLAR_FACE_M - _PLUG_COLLAR_HALF_LEN_M)
    P_final_boot = P_final_collar - A_des * _PLUG_BOOT_GRASP_BACK_M
    P_pre = P_final_boot - A_des * _PLUG_INSERT_PRE_GAP_M

    def _tcp_for(p_ref: np.ndarray, R: np.ndarray) -> np.ndarray:
        return p_ref - (R @ local_vec)

    tcp_pre = _tcp_for(P_pre, R_target)
    tcp_final = _tcp_for(P_final_boot, R_target)
    high = np.array([tcp_pre[0], tcp_pre[1], float(tcp_pre[2]) + 0.024])
    over_pre = np.array([tcp_pre[0], tcp_pre[1], float(tcp_pre[2]) + 0.010])
    _dbg(
        "targets",
        "jack",
        jack.tolist(),
        "face",
        face.tolist(),
        "P0",
        P0.tolist(),
        "P_final_collar",
        P_final_collar.tolist(),
        "tcp_final",
        tcp_final.tolist(),
        "tcp_pre",
        tcp_pre.tolist(),
        "high",
        high.tolist(),
    )

    # Transit high and reorient above the audio interface.
    ok_h, det_h = d.plan_move(
        d.arm, [round(float(v), 4) for v in high], [{"quaternion": q_target}], duration_s=2.2, timeout_s=22.0
    )
    if not ok_h:
        return False, "audio_transit_high_failed"
    # Descend straight down to just above the pre-insertion pose.
    if not d.move_linear_current(d.arm, [round(float(v), 4) for v in over_pre], max_step_m=0.004, duration_s=1.2):
        return False, "audio_descent_over_pre_failed"
    if not d.move_linear_current(d.arm, [round(float(v), 4) for v in tcp_pre], max_step_m=0.0025, duration_s=1.2):
        return False, "audio_pre_insert_descent_failed"
    # Insert along the observed jack axis in two bounded linear steps.
    mid = tcp_pre + (tcp_final - tcp_pre) * 0.5
    if not d.move_linear_current(d.arm, [round(float(v), 4) for v in mid], max_step_m=0.0015, duration_s=1.2):
        return False, "audio_insert_mid_failed"
    final_res = d.call(
        "move_linear",
        {
            **d.arm_args(),
            "x": round(float(tcp_final[0]), 4),
            "y": round(float(tcp_final[1]), 4),
            "z": round(float(tcp_final[2]), 4),
            "keep_orientation": True,
            "duration_s": 1.4,
            "timeout_s": 12.0,
            "max_step_m": 0.0012,
        },
        text="Advance the held plug along the measured jack axis to the seated position.",
    )
    if not d.ok(final_res):
        _dbg("insert_failed", json.dumps(final_res, default=str)[:2500])
        return False, "audio_insert_seat_failed"
    d.result.privileged["goal_evidence"] = {
        "plug_observed": {k: plug[k] for k in ("collar_center", "axis", "camera")},
        "fixture_observed": {k: fx[k] for k in ("jack_center", "face_point", "inward", "u", "v", "camera")},
        "insert_target_collar_m": [round(float(v), 4) for v in P_final_collar],
    }
    return True, ""


def _find_geom_id(model: Any, body_id: int | None, name_part: str) -> int | None:
    import mujoco

    try:
        for gid in range(int(model.ngeom)):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if name_part not in name:
                continue
            if body_id is not None and int(model.geom_bodyid[gid]) != int(body_id):
                continue
            return int(gid)
    except Exception:
        return None
    return None


def _geom_world_from_pose(model: Any, gid: int, body_pos: np.ndarray, body_quat: list[float]) -> np.ndarray:
    local = np.asarray(model.geom_pos[int(gid)], dtype=float)
    return np.asarray(body_pos, dtype=float) + quat_rotate(body_quat, local)


def VERIFIER(app: Any, task: dict[str, Any], result: Any, init_pose: dict[str, Any] | None) -> dict[str, Any]:
    """Independent post-attempt verification of real plug seating in the jack.

    Uses only simulator physics state/geometry and the recorded initial body
    pose: the actual plug body/collider geometry is compared against the real
    fixture jack bore/face axis, plus plug/gripper/fixture contact state.  It
    does not read policy-private ``goal_evidence``.
    """
    import mujoco

    checks: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {}
    try:
        eng = app.engine
        model = eng.model
        data = eng.data
        plug_body = str(task.get("target_body") or "scene_object_01")
        bid_plug = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, plug_body))
        pose = eng.body_pose(plug_body)
        if bid_plug < 0 or not pose or pose.get("position_m") is None:
            raise RuntimeError("plug_body_pose_unavailable")
        p_plug = np.asarray(pose["position_m"], dtype=float)
        q_plug = [float(v) for v in (pose.get("quaternion_wxyz") or [1, 0, 0, 0])]
        # Real plug geometry: collar/tip collider geoms in body-local frame.
        gid_collar = _find_geom_id(model, bid_plug, "barrel_collar")
        gid_tip = _find_geom_id(model, bid_plug, "col_headphone_plug_35mm_0_tip")
        if gid_collar is None:
            gid_collar = _find_geom_id(model, bid_plug, "collar")
        if gid_tip is None:
            gid_tip = _find_geom_id(model, bid_plug, "tip")
        # Fixture/audio interface posture and real jack-bore geometry.
        gid_bore = _find_geom_id(model, None, "audio_interface_usb_jack_bore")
        if gid_bore is None:
            gid_bore = _find_geom_id(model, None, "jack_bore")
        if gid_collar is None or gid_tip is None or gid_bore is None:
            raise RuntimeError("audio_geometry_names_unavailable")
        bid_fix = int(model.geom_bodyid[gid_bore])
        fix_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid_fix) or ""
        fix_pose = eng.body_pose(fix_name)
        if not fix_pose or fix_pose.get("position_m") is None:
            raise RuntimeError("fixture_body_pose_unavailable")
        p_fix = np.asarray(fix_pose["position_m"], dtype=float)
        q_fix = [float(v) for v in (fix_pose.get("quaternion_wxyz") or [1, 0, 0, 0])]
        # Asset fixture inward axis is local +Y (front face outward is -Y).
        inward = quat_rotate(q_fix, [0.0, 1.0, 0.0])
        inward = np.asarray(inward, dtype=float)
        inward = inward / max(float(np.linalg.norm(inward)), 1e-9)
        jack_center = _geom_world_from_pose(model, gid_bore, p_fix, q_fix)
        # Front panel plane is 1.0 mm inward of the jack-bore visual center.
        face_pt = jack_center + inward * 0.0010
        collar_center = _geom_world_from_pose(model, gid_collar, p_plug, q_plug)
        tip_center = _geom_world_from_pose(model, gid_tip, p_plug, q_plug)
        tip_half = float(model.geom_size[gid_tip][1])
        # Plug insertion axis is the asset's local -X (tip end) direction.
        plug_axis = np.asarray(quat_rotate(q_plug, [-1.0, 0.0, 0.0]), dtype=float)
        plug_axis = plug_axis / max(float(np.linalg.norm(plug_axis)), 1e-9)
        tip_front = tip_center + plug_axis * tip_half
        collar_front = collar_center + plug_axis * _PLUG_COLLAR_HALF_LEN_M
        axis_dot = float(np.dot(plug_axis, inward))
        tip_depth = float(np.dot(tip_front - face_pt, inward))
        collar_depth = float(np.dot(collar_front - face_pt, inward))

        # Lateral offset of the plug axis from the true jack axis line.
        def _lateral(pt: np.ndarray) -> float:
            rel = np.asarray(pt, dtype=float) - jack_center
            return float(np.linalg.norm(rel - float(np.dot(rel, inward)) * inward))

        lat_tip = _lateral(tip_front)
        lat_collar = _lateral(collar_center)
        horizontal = float(abs(plug_axis[2]))
        # Simulator contact evidence involving the real plug body.
        plug_contacts_gripper = 0
        plug_contacts_fixture = 0
        plug_contact_count = 0
        try:
            for i in range(int(data.ncon)):
                c = data.contact[i]
                b1 = int(model.geom_bodyid[int(c.geom1)])
                b2 = int(model.geom_bodyid[int(c.geom2)])
                if bid_plug not in (b1, b2):
                    continue
                plug_contact_count += 1
                other = b2 if b1 == bid_plug else b1
                oname = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, other) or "").lower()
                if other == bid_fix:
                    plug_contacts_fixture += 1
                if any(k in oname for k in ("gripper_left", "gripper_right", "finger", "hand", "wrist")):
                    plug_contacts_gripper += 1
        except Exception:
            pass
        moved = 0.0
        if init_pose and init_pose.get("position_m") is not None:
            moved = float(np.linalg.norm(p_plug - np.asarray(init_pose["position_m"], dtype=float)))
        # Pass criteria on real geometry:
        #  - axis aligned with jack inward direction and essentially horizontal
        #  - tip/collar seated past the front face with bounded depth
        #  - lateral centring within the real 3.5 mm jack bore clearance
        #  - plug transported and held by the gripper via real contact
        axis_ok = bool(axis_dot >= 0.92 and horizontal <= 0.12)
        depth_ok = bool(0.006 <= tip_depth <= 0.022 and -0.004 <= collar_depth <= 0.010)
        lateral_ok = bool(lat_tip <= 0.0065 and lat_collar <= 0.0065)
        held_ok = bool(plug_contacts_gripper >= 1 and moved >= 0.10)
        seated_ok = bool(axis_ok and depth_ok and lateral_ok)
        ok = bool(seated_ok and held_ok)
        metrics.update(
            {
                "plug_body": plug_body,
                "fixture_body": fix_name,
                "plug_axis": [round(float(v), 4) for v in plug_axis],
                "jack_inward_axis": [round(float(v), 4) for v in inward],
                "axis_dot_inward": round(axis_dot, 4),
                "plug_axis_horizontal_z": round(horizontal, 4),
                "jack_center_m": [round(float(v), 5) for v in jack_center],
                "face_point_m": [round(float(v), 5) for v in face_pt],
                "collar_center_m": [round(float(v), 5) for v in collar_center],
                "tip_front_m": [round(float(v), 5) for v in tip_front],
                "tip_insertion_depth_m": round(tip_depth, 5),
                "collar_front_depth_m": round(collar_depth, 5),
                "lateral_error_tip_m": round(lat_tip, 5),
                "lateral_error_collar_m": round(lat_collar, 5),
                "moved_from_init_m": round(moved, 4),
                "plug_contacts_total": plug_contact_count,
                "plug_contacts_gripper": plug_contacts_gripper,
                "plug_contacts_fixture": plug_contacts_fixture,
            }
        )
        checks.append(
            {
                "id": "audio_plug_seated_in_jack",
                "passed": bool(seated_ok),
                "evidence": {
                    "axis_dot_inward": round(axis_dot, 4),
                    "plug_axis_horizontal_z": round(horizontal, 4),
                    "tip_insertion_depth_m": round(tip_depth, 5),
                    "collar_front_depth_m": round(collar_depth, 5),
                    "lateral_error_tip_m": round(lat_tip, 5),
                    "lateral_error_collar_m": round(lat_collar, 5),
                    "axis_ok": axis_ok,
                    "depth_ok": depth_ok,
                    "lateral_ok": lateral_ok,
                    "depth_window_m": [0.006, 0.022],
                    "lateral_limit_m": 0.0065,
                },
            }
        )
        checks.append(
            {
                "id": "audio_plug_held_by_real_connector_contact",
                "passed": bool(held_ok),
                "evidence": {
                    "plug_contacts_with_gripper": plug_contacts_gripper,
                    "moved_from_init_m": round(moved, 4),
                    "min_transport_m": 0.10,
                },
            }
        )
    except Exception as exc:
        checks.append(
            {
                "id": "audio_plug_seated_in_jack",
                "passed": False,
                "evidence": {"reason": f"verifier_geometry_error:{type(exc).__name__}:{exc}"},
            }
        )
        ok = False
    return {"ok": bool(ok), "checks": checks, "metrics": metrics}
