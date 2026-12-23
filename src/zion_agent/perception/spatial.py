"""Spatial reasoning: combine segmentation masks with metric depth and camera geometry.

Given a segmentation mask (RLE), a depth map in metres, pinhole intrinsics and
(optionally) the camera's pose in the world/robot-base frame, this module
computes, for every instance:

* ``median_depth_m`` / ``mean_depth_m`` / ``valid_fraction`` over masked pixels,
* ``centroid_camera_m`` – 3-D centroid in the camera optical frame
  (X right, Y down, Z forward),
* ``centroid_world_m`` – 3-D centroid in the world/robot-base frame when the
  camera pose is known (simulation fixed/wrist cameras, or calibrated real
  camera extrinsics),
* ``bbox_3d_min_m`` / ``bbox_3d_max_m`` and ``extent_m`` (2nd–98th percentile
  per axis, robust to flying pixels),
* ``grasp_point_px`` – pixel of the valid masked point with depth closest to
  the median (a stable point to aim at).

All mask pixels are sampled with a bounded stride so memory stays O(samples)
even for full-resolution masks.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .base import SegmentationInstance, rle_decode

_MAX_SAMPLES = 4000
NO_DEPTH_IN_MASK = "no_valid_depth_in_mask"
NO_DEPTH_IN_WINDOW = "no_valid_depth_in_window"
LOWEST_GRASP_Z_M = 0.106  # just above the default lowest gripper height
LOW_GRASP_M = 0.02  # above the surface, for an object whose height is not known


def compute_spatial(
    instances: list[SegmentationInstance],
    depth: np.ndarray,
    intrinsics: dict[str, float],
    camera_pose: dict[str, Any] | None = None,
    *,
    min_depth_m: float = 0.03,
    max_depth_m: float = 10.0,
    lowest_grasp_z_m: float = LOWEST_GRASP_Z_M,
) -> list[SegmentationInstance]:
    """Attach ``.spatial`` dictionaries to ``instances`` in place and return them.

    Args:
        instances: Instances whose ``mask_rle`` is in the RGB image frame.
        depth: ``(Hd, Wd)`` metric depth in metres (may differ in resolution
            from the RGB image; masks are subsampled at depth resolution).
        intrinsics: ``{width, height, fx, fy, cx, cy}`` of the RGB image.
        camera_pose: Optional ``{position_m, quaternion_wxyz, frame_convention}``
            with camera-to-world transform in the OpenGL convention (X right,
            Y up, Z backward).  When ``None`` only camera-frame outputs exist.
        min_depth_m / max_depth_m: Valid depth range.
    """
    if depth is None or intrinsics is None:
        return instances
    d = np.asarray(depth, dtype=np.float32)
    if d.ndim != 2:
        return instances
    hd, wd = d.shape
    iw = float(intrinsics.get("width") or wd)
    ih = float(intrinsics.get("height") or hd)
    sx = wd / iw
    sy = hd / ih
    fx = float(intrinsics["fx"]) * sx
    fy = float(intrinsics["fy"]) * sy
    cx = float(intrinsics["cx"]) * sx
    cy = float(intrinsics["cy"]) * sy
    if fx <= 0 or fy <= 0:
        return instances
    has_pose = bool(camera_pose and camera_pose.get("position_m") is not None and camera_pose.get("quaternion_wxyz"))
    if has_pose:
        cam_pos = np.asarray(camera_pose["position_m"], dtype=float).reshape(3)
        cam_quat = list(camera_pose["quaternion_wxyz"])
        convention = camera_pose.get("frame_convention", "opengl_camera_to_world")
    else:
        cam_pos = np.zeros(3)
        cam_quat = [1.0, 0.0, 0.0, 0.0]
        convention = ""
    for inst in instances:
        try:
            mask = rle_decode(inst.mask_rle)
        except Exception:
            inst.spatial = {"valid": False, "reason": "invalid_mask"}
            continue
        mh, mw = mask.shape
        if (mh, mw) != (hd, wd):
            ys_idx = np.minimum((np.arange(hd) * (mh / hd)).astype(int), mh - 1)
            xs_idx = np.minimum((np.arange(wd) * (mw / wd)).astype(int), mw - 1)
            mask_d = mask[np.ix_(ys_idx, xs_idx)]
        else:
            mask_d = mask
        valid = mask_d & np.isfinite(d) & (d >= min_depth_m) & (d <= max_depth_m)
        n_valid = int(valid.sum())
        n_mask = int(mask_d.sum())
        if n_valid == 0:
            inst.spatial = {"valid": False, "reason": NO_DEPTH_IN_MASK, "mask_pixels_at_depth_res": n_mask}
            continue
        ys, xs = np.nonzero(valid)
        if len(ys) > _MAX_SAMPLES:
            stride = int(np.ceil(len(ys) / _MAX_SAMPLES))
            ys = ys[::stride]
            xs = xs[::stride]
        z = d[ys, xs].astype(np.float64)
        px = (xs.astype(np.float64) - cx) * z / fx
        py = (ys.astype(np.float64) - cy) * z / fy
        p_cam = np.stack([px, py, z], axis=1)  # optical frame: X right, Y down, Z forward
        centroid_cam = np.median(p_cam, axis=0)
        spatial: dict[str, Any] = {
            "valid": True,
            "depth_resolution": [int(wd), int(hd)],
            "valid_fraction": round(float(n_valid) / float(max(1, n_mask)), 4),
            "median_depth_m": round(float(np.median(z)), 4),
            "mean_depth_m": round(float(np.mean(z)), 4),
            "centroid_camera_m": [round(float(v), 4) for v in centroid_cam],
        }
        # Grasp point: the valid masked pixel closest to the mask's 2-D centroid.
        # For hollow/thin shapes (cable loops) the geometric centroid lies off
        # the object; selecting the nearest masked pixel keeps the grasp point
        # on the visible surface while staying central (not an arbitrary edge).
        med = float(np.median(z))
        cx_m = float(np.mean(xs))
        cy_m = float(np.mean(ys))
        dist2 = (xs.astype(np.float64) - cx_m) ** 2 + (ys.astype(np.float64) - cy_m) ** 2
        depth_pen = ((z - med) / max(1e-6, float(np.std(z)) + 0.002)) ** 2
        k = int(np.argmin(dist2 + 1.0 * depth_pen))
        spatial["grasp_point_px"] = [round(float(xs[k] / sx), 2), round(float(ys[k] / sy), 2)]
        spatial["grasp_point_camera_m"] = [round(float(v), 4) for v in p_cam[k]]
        if has_pose:
            # Convert optical-frame points (X right, Y down, Z forward) to the
            # OpenGL camera frame (X right, Y up, Z backward), then to world.
            p_gl = np.stack([px, -py, -z], axis=1)
            R = np.asarray(_quat_to_mat(cam_quat), dtype=float)
            p_world = cam_pos + p_gl @ R.T
            centroid_w = np.median(p_world, axis=0)
            grasp_world = p_world[k]
            lo = np.percentile(p_world, 2, axis=0)
            hi = np.percentile(p_world, 98, axis=0)
            spatial.update(
                {
                    "camera_pose_convention": convention,
                    "centroid_world_m": [round(float(v), 4) for v in centroid_w],
                    "grasp_point_world_m": [round(float(v), 4) for v in grasp_world],
                    "bbox_3d_min_m": [round(float(v), 4) for v in lo],
                    "bbox_3d_max_m": [round(float(v), 4) for v in hi],
                    "extent_m": [round(float(v), 4) for v in (hi - lo)],
                }
            )
            # Uncertainty: robust spread of the visible points and of the centroid estimate.
            std = np.std(p_world, axis=0)
            n_pts = max(1, len(p_world))
            spatial.update(
                {
                    "depth_std_m": round(float(np.std(z)), 4),
                    "position_std_m": [round(float(v), 4) for v in std],
                    "centroid_std_m": [round(float(v / math.sqrt(n_pts)), 4) for v in std],
                    "sample_count": int(n_pts),
                }
            )
            # Local surface orientation from PCA of the visible surface points.
            if len(p_world) >= 10:
                try:
                    centered = p_world - np.mean(p_world, axis=0)
                    cov = np.cov(centered.T)
                    vals, vecs = np.linalg.eigh(cov)
                    normal = vecs[:, int(np.argmin(vals))]
                    nrm = float(np.linalg.norm(normal)) or 1.0
                    normal = normal / nrm
                    # Orient the normal toward the camera (visible side of the surface).
                    toward_cam = cam_pos - centroid_w
                    if float(np.dot(normal, toward_cam)) < 0:
                        normal = -normal
                    tilt = math.degrees(math.acos(max(-1.0, min(1.0, abs(float(normal[2]))))))
                    lam_min = max(float(vals[0]), 0.0)
                    lam_mid = max(float(vals[1]), 1e-12)
                    spatial.update(
                        {
                            "surface_normal_world": [round(float(v), 4) for v in normal],
                            "surface_tilt_deg": round(float(tilt), 2),
                            "surface_planarity": round(float(math.sqrt(lam_min / lam_mid)), 4),
                        }
                    )
                except Exception:  # pragma: no cover - degenerate point sets
                    pass
            spatial.update(flat_shape(p_world[:, :2]))
        inst.spatial = spatial
        inst.pose = build_pose_and_grasp(spatial, lowest_grasp_z_m)
    return instances


def flat_shape(xy: np.ndarray) -> dict[str, Any]:
    """Direction, width and length of points seen from above, or nothing for too few points."""
    if len(xy) < 5:
        return {}
    try:
        vals, vecs = np.linalg.eigh(np.cov((xy - np.mean(xy, axis=0)).T))
    except np.linalg.LinAlgError:  # pragma: no cover - degenerate point sets
        return {}
    major = vecs[:, int(np.argmax(vals))]
    if major[0] < 0 or (abs(major[0]) < 1e-9 and major[1] < 0):
        major = -major
    minor = np.array([-major[1], major[0]])
    length, width = (float(np.percentile(xy @ axis, 98) - np.percentile(xy @ axis, 2)) for axis in (major, minor))
    return {
        "principal_axis_world_xy": [round(float(major[0]), 4), round(float(major[1]), 4)],
        "yaw_deg": round(math.degrees(math.atan2(float(major[1]), float(major[0]))), 2),
        "footprint_m": [round(width, 4), round(length, 4)],
    }


def build_pose_and_grasp(
    spatial: dict[str, Any] | None, lowest_grasp_z_m: float = LOWEST_GRASP_Z_M
) -> dict[str, Any] | None:
    """Turn spatial info into a compact pose estimate and a grasp suggestion.

    The suggestion is what the reasoning agent uses to *predict* before grasping:
    ``expected_width_m`` (predicted jaw gap at first contact, from the visible footprint),
    a world grasp point slightly below the visible top surface, and an ordered list of
    candidate approach orientations (pitch from up / yaw, see ``mathutil.approach_quat``).
    ``pitch=135`` (45° below horizontal, leaning toward +X) is the recommended first try;
    ``pitch=180`` (straight down) is listed last because the ±90° wrist limit makes it
    infeasible in most of the workspace.
    """
    if not spatial or not spatial.get("valid") or "centroid_world_m" not in spatial:
        return None
    cw = spatial["centroid_world_m"]
    gp = spatial.get("grasp_point_world_m") or cw
    ext = spatial.get("extent_m") or [0.0, 0.0, 0.0]
    fp = spatial.get("footprint_m") or [ext[0], ext[1]]
    widths = [v for v in (float(fp[0]), float(fp[1]), float(ext[0]), float(ext[1])) if v > 0.002]
    expected_width = round(min(widths), 4) if widths else None
    top_z = float(spatial.get("bbox_3d_max_m", [0, 0, cw[2]])[2])
    # Aim the TCP at the visible object's mid-height using the on-mask central
    # point (not the mask centroid, which can lie inside a hollow cable loop).
    # Keep the TCP at/above the table safety margin, but do not force tall clearance
    # above low-profile connectors (which made fingers close in air above them).
    zmin = float(spatial.get("bbox_3d_min_m", [0, 0, top_z])[2])
    zmid = 0.5 * (zmin + top_z)
    # Also stay a little below the visible top when zmid is unavailable/noisy.
    grasp_z = min(max(zmid, top_z - 0.022), top_z - 0.002)
    if spatial.get("height_known") is False:
        # Everything that stands on the surface can be held low. Higher, the fingers may close above it.
        grasp_z = min(zmid, zmin + LOW_GRASP_M)
    grasp_z = max(lowest_grasp_z_m, grasp_z)
    grasp_point = [round(float(gp[0]), 4), round(float(gp[1]), 4), round(grasp_z, 4)]
    candidates = [
        {
            "approach_pitch_deg": 135.0,
            "approach_yaw_deg": 0.0,
            "label": "tilted: 45 deg below horizontal, leaning toward +X (robot side)",
            "note": "recommended first try; wrist stays inside its limits",
        },
        {
            "approach_pitch_deg": 150.0,
            "approach_yaw_deg": 0.0,
            "label": "steeper: 30 deg below horizontal",
            "note": "use if 135 is blocked or the object is close to the robot",
        },
        {
            "approach_pitch_deg": 120.0,
            "approach_yaw_deg": 0.0,
            "label": "shallower: 60 deg below horizontal",
            "note": "use for tall objects or obstacles beside the object",
        },
        {
            "approach_pitch_deg": 90.0,
            "approach_yaw_deg": 0.0,
            "label": "horizontal from the robot side",
            "note": "side grasp; TCP height must be at the object's mid-height",
        },
        {
            "approach_pitch_deg": 180.0,
            "approach_yaw_deg": 0.0,
            "label": "vertical top-down",
            "note": "often infeasible (wrist_flex limit +/-90 deg) and may collide with the table; try only after solve_ik confirms",
        },
    ]
    suggestion = {
        "expected_width_m": expected_width,
        "expected_open_percent": round(_percent_for_gap(expected_width), 1) if expected_width else None,
        "grasp_point_world_m": grasp_point,
        "grasp_point_source": "on-mask pixel nearest the mask centroid (depth-weighted; not hollow-mask centroid)",
        "approach_pitch_deg": candidates[0]["approach_pitch_deg"],
        "approach_yaw_deg": candidates[0]["approach_yaw_deg"],
        "candidate_orientations": candidates,
        "steps": [
            "solve_ik(grasp_point_world_m, approach_pitch_deg, approach_yaw_deg) to check reachability (optional preview)",
            "move_to_pose([x, y, grasp_z + 0.10], same orientation), then move_linear down to grasp_point_world_m",
            "grasp_object(expected_width_m=expected_width_m, target_force_n=...) closes using force feedback",
            "verify_grasp(object_prompt=...) lifts slightly and looks before confirming",
        ],
        "note": (
            "expected_width_m is the smaller horizontal footprint of the visible surface (top face); "
            "compare it with grasp_object's measured final_width_m / opening at contact."
        ),
    }
    if spatial.get("estimated"):
        _describe_estimate(suggestion, spatial)
    return {
        "estimate_type": "2.5D (top-surface centroid, footprint, yaw); not a full 6-DoF mesh pose",
        "top_z_m": round(top_z, 4),
        "extent_m": [round(float(v), 4) for v in ext],
        "footprint_m": [round(float(v), 4) for v in fp],
        "yaw_deg": spatial.get("yaw_deg"),
        "principal_axis_world_xy": spatial.get("principal_axis_world_xy"),
        "centroid_world_m": cw,
        "grasp_point_world_m": [round(float(gp[0]), 4), round(float(gp[1]), 4), round(float(gp[2]), 4)],
        "grasp_suggestion": suggestion,
    }


def _describe_estimate(suggestion: dict[str, Any], spatial: dict[str, Any]) -> None:
    """Replace the texts that assume a measured distance."""
    known = spatial.get("height_known")
    suggestion["position_error_m"] = spatial["position_error_m"]
    suggestion["width_error_m"] = spatial["width_error_m"]
    suggestion["grasp_point_source"] = "middle of the outline, seen without depth"
    suggestion["steps"] = [
        "open the gripper wider than expected_width_m + 2 * the sideways position_error_m",
        "move_to_pose above the grasp point with the same orientation, "
        + ("0.10 m higher" if known else "0.15 m higher because the height of the object is not known"),
        "take a new image and check that the gripper is above the object; correct sideways with move_relative",
        "go down with servo_contact_move, or with move_linear in steps of 0.02 m when there is no force feedback, "
        "and stop at contact or at the height of grasp_point_world_m",
        "grasp_object; without force feedback pass expected_width_m - width_error_m",
        "verify_grasp, with a camera that looks from the side when there is one",
    ]
    suggestion["note"] = "An estimate without depth. " + (
        "Two cameras measured the position and the height."
        if known
        else "The height is not known, so the grasp is low, near the surface. A second_camera measures it."
    )


def _percent_for_gap(gap_m: float) -> float:
    """Opening percentage for a clear jaw gap (mirrors robots.base.gripper_percent_for_gap_m)."""
    return min(100.0, max(0.0, float(gap_m) / 0.100 * 100.0))


def _quat_to_mat(q: list[float]) -> list[list[float]]:
    """Rotation matrix from quaternion (kept local so mathutil stays optional)."""
    from ..mathutil import quat_to_mat

    return quat_to_mat(q).tolist()


def probe_pixel_geometry(
    depth: np.ndarray,
    intrinsics: dict[str, float],
    camera_pose: dict[str, Any] | None,
    u: float,
    v: float,
    *,
    radius_px: int = 4,
    min_depth_m: float = 0.03,
    max_depth_m: float = 10.0,
) -> dict[str, Any]:
    """Deproject a pixel neighbourhood and fit a local surface patch.

    Args:
        depth: Metric depth map ``(H, W)`` in metres (camera optical axis Z).
        intrinsics: Pinhole intrinsics of the depth image ``{fx, fy, cx, cy, width, height}``.
        camera_pose: Optional OpenGL camera-to-world pose (``position_m``,
            ``quaternion_wxyz``) as returned by ``get_camera_intrinsics``.
        u, v: Pixel coordinates in the depth image.
        radius_px: Half-size of the sampled square window around ``(u, v)``.

    Returns:
        Dictionary with ``valid``, ``pixel_world_m`` (or camera-frame point when
        no pose is known), ``surface_normal_world``, ``surface_tilt_deg``,
        ``planarity``, ``local_extent_m``, ``depth_std_m``, ``samples``,
        ``centroid_world_m`` and ``reason`` when invalid.
    """
    d = np.asarray(depth, dtype=np.float32)
    if d.ndim != 2 or intrinsics is None:
        return {"valid": False, "reason": "no_depth"}
    h, w = d.shape
    fx = float(intrinsics.get("fx") or 0.0)
    fy = float(intrinsics.get("fy") or 0.0)
    cx = float(intrinsics.get("cx") or 0.0)
    cy = float(intrinsics.get("cy") or 0.0)
    if fx <= 0 or fy <= 0:
        return {"valid": False, "reason": "invalid_intrinsics"}
    if not (0 <= u < w and 0 <= v < h):
        return {"valid": False, "reason": "pixel_out_of_bounds", "width": int(w), "height": int(h)}
    r = max(0, int(radius_px))
    u0, u1 = max(0, int(round(u)) - r), min(w, int(round(u)) + r + 1)
    v0, v1 = max(0, int(round(v)) - r), min(h, int(round(v)) + r + 1)
    ys, xs = np.mgrid[v0:v1, u0:u1]
    z = d[v0:v1, u0:u1]
    ok = np.isfinite(z) & (z >= min_depth_m) & (z <= max_depth_m)
    if int(ok.sum()) == 0:
        return {"valid": False, "reason": NO_DEPTH_IN_WINDOW}
    xs = xs[ok].astype(np.float64)
    ys = ys[ok].astype(np.float64)
    zz = z[ok].astype(np.float64)
    px = (xs - cx) * zz / fx
    py = (ys - cy) * zz / fy
    p_opt = np.stack([px, py, zz], axis=1)
    has_pose = bool(camera_pose and camera_pose.get("position_m") is not None and camera_pose.get("quaternion_wxyz"))
    if has_pose:
        p_gl = np.stack([px, -py, -zz], axis=1)
        rot = np.asarray(_quat_to_mat(list(camera_pose["quaternion_wxyz"])), dtype=float)
        pos = np.asarray(camera_pose["position_m"], dtype=float).reshape(3)
        pts = pos + p_gl @ rot.T
    else:
        pts = p_opt
    # Point at the requested pixel itself (nearest valid sample in the window).
    k_center = int(np.argmin((xs - u) ** 2 + (ys - v) ** 2))
    out: dict[str, Any] = {
        "valid": True,
        "pixel": [round(float(u), 2), round(float(v), 2)],
        "samples": int(len(pts)),
        "has_camera_pose": has_pose,
        "depth_m": round(float(zz[k_center]), 4),
        "depth_std_m": round(float(np.std(zz)), 4),
        "point_m": [round(float(v), 4) for v in pts[k_center]],
    }
    if has_pose:
        out["pixel_world_m"] = out["point_m"]
        out["centroid_world_m"] = [round(float(v), 4) for v in np.median(pts, axis=0)]
    else:
        out["pixel_camera_m"] = out["point_m"]
        out["centroid_camera_m"] = [round(float(v), 4) for v in np.median(p_opt, axis=0)]
    if len(pts) >= 6:
        try:
            center = np.mean(pts, axis=0)
            centered = pts - center
            cov = np.cov(centered.T)
            vals, vecs = np.linalg.eigh(cov)
            normal = vecs[:, int(np.argmin(vals))]
            normal = normal / (float(np.linalg.norm(normal)) or 1.0)
            if has_pose:
                toward_cam = np.asarray(camera_pose["position_m"], dtype=float) - center
            else:
                toward_cam = -center  # camera at origin looking +Z
            if float(np.dot(normal, toward_cam)) < 0:
                normal = -normal
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, abs(float(normal[2])))))) if has_pose else None
            proj = centered @ vecs[:, 1]
            lo_ext = np.percentile(proj, 5)
            hi_ext = np.percentile(proj, 95)
            out.update(
                {
                    "surface_normal_world" if has_pose else "surface_normal_camera": [
                        round(float(v), 4) for v in normal
                    ],
                    "surface_planarity": round(
                        float(math.sqrt(max(float(vals[0]), 0.0) / max(float(vals[1]), 1e-12))), 4
                    ),
                    "local_extent_m": round(float(hi_ext - lo_ext), 4),
                }
            )
            if tilt is not None:
                out["surface_tilt_deg"] = round(float(tilt), 2)
        except Exception:  # pragma: no cover
            pass
    return out


def world_to_camera_pixel(
    point_world: list[float] | np.ndarray,
    intrinsics: dict[str, float],
    camera_pose: dict[str, Any],
) -> dict[str, Any]:
    """Project a world point into pixel coordinates using camera extrinsics.

    Inverse of the deprojection used in :func:`compute_spatial`.

    Returns:
        ``{"u", "v", "depth_m", "visible"}``.
    """
    p = np.asarray(point_world, dtype=float).reshape(3)
    pos = np.asarray(camera_pose["position_m"], dtype=float).reshape(3)
    rot = np.asarray(_quat_to_mat(list(camera_pose["quaternion_wxyz"])), dtype=float)
    pc = rot.T @ (p - pos)  # OpenGL camera frame
    depth = -float(pc[2])
    if depth <= 1e-9:
        return {"visible": False, "u": None, "v": None, "depth_m": depth}
    u = float(intrinsics["cx"]) + float(intrinsics["fx"]) * float(pc[0]) / depth
    v = float(intrinsics["cy"]) - float(intrinsics["fy"]) * float(pc[1]) / depth
    w = float(intrinsics.get("width", 0))
    h = float(intrinsics.get("height", 0))
    visible = 0 <= u < w and 0 <= v < h
    return {"visible": bool(visible), "u": u, "v": v, "depth_m": depth}


def point_camera_to_world(point_camera_xyz: list[float], camera_pose: dict[str, Any]) -> list[float]:
    """Transform an optical-frame point (X right, Y down, Z forward) to world coordinates."""
    x, y, z = [float(v) for v in point_camera_xyz]
    rot = np.asarray(_quat_to_mat(list(camera_pose["quaternion_wxyz"])), dtype=float)
    pos = np.asarray(camera_pose["position_m"], dtype=float).reshape(3)
    world = pos + rot @ np.array([x, -y, -z])
    return [float(v) for v in world]
