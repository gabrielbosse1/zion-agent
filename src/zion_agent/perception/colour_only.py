"""Positions from colour pictures of a camera without depth.

A pixel gives a direction, not a distance. Two things can supply the distance: the object stands on a
surface of known height, or a second camera sees it too. Both give estimates, so every result says how
it was made (``method``) and how far off it can be (``position_error_m``).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..cameras.placement import pixel_rays
from .base import SegmentationInstance, rle_decode
from .spatial import build_pose_and_grasp, flat_shape, world_to_camera_pixel

EDGE_PX = 1.5  # how far the outline of an object is usually off
MIN_ANGLE_DEG = 10.0  # two views from nearly the same side do not measure distance
MIN_DOWNWARD = 0.05
MAX_HEIGHT_ERROR_M = 0.02


def _rounded(values: Any) -> list[float]:
    return [round(float(v), 4) for v in values]


def _spatial(
    points: np.ndarray, centre: np.ndarray, surface_z: float, height: float, error: list[float], width_error: float
) -> dict[str, Any]:
    low, high = np.percentile(points, 2, axis=0), np.percentile(points, 98, axis=0)
    low[2], high[2] = surface_z, surface_z + height
    return {
        "valid": True,
        "estimated": True,
        "centroid_world_m": _rounded(centre),
        "grasp_point_world_m": _rounded(centre),
        "position_error_m": _rounded(error),
        "width_error_m": round(float(width_error), 4),
        "bbox_3d_min_m": _rounded(low),
        "bbox_3d_max_m": _rounded(high),
        "extent_m": _rounded(high - low),
        "surface_z_m": round(float(surface_z), 4),
        **flat_shape(points[:, :2]),
    }


def _at_height(origin: np.ndarray, rays: np.ndarray, z: float) -> np.ndarray:
    return origin + rays * ((z - origin[2]) / rays[:, 2])[:, None]


def estimate_on_surface(
    instances: list[SegmentationInstance], view: dict[str, Any], surface_z: float, lowest_grasp_z: float
) -> None:
    """Estimate each object as standing on a level surface at ``surface_z``.

    One picture does not show the height of an object. It is assumed to be as tall as it is wide, and the
    stated error covers objects from flat to twice that height.

    Args:
        instances: Objects with masks. ``spatial`` and ``pose`` are filled in.
        view: ``intrinsics``, ``camera_pose`` and ``error_m`` of the camera.
        lowest_grasp_z: The suggested grasp is never below this.
    """
    lens = view["intrinsics"]
    for inst in instances:
        mask = rle_decode(inst.mask_rle)
        ys, xs = np.nonzero(mask)
        step = max(1, len(ys) // 4000)
        pixels = (np.stack([xs, ys], axis=1)[::step] + 0.5) * (
            lens["width"] / mask.shape[1],
            lens["height"] / mask.shape[0],
        )
        if not len(pixels):
            inst.spatial = {"valid": False, "reason": "empty_mask"}
            continue
        origin, rays = pixel_rays(pixels, lens, view["camera_pose"])
        if origin[2] <= surface_z or (rays[:, 2] > -MIN_DOWNWARD).any():
            inst.spatial = {"valid": False, "reason": "not_on_the_surface"}
            continue

        height = flat_shape(_at_height(origin, rays, surface_z)[:, :2]).get("footprint_m", [0.0])[0]
        height = min(height, (origin[2] - surface_z) / 2)
        points = _at_height(origin, rays, surface_z + height / 2)
        centre = np.median(points, axis=0)
        away = centre - origin
        lean = math.hypot(away[0], away[1]) / -away[2]
        pixel = EDGE_PX * float(np.linalg.norm(away)) / lens["fx"]
        sideways = math.hypot(lean * height, view["error_m"]) + pixel
        inst.spatial = _spatial(
            points,
            centre,
            surface_z,
            height,
            [sideways, sideways, math.hypot(height, view["error_m"])],
            height * height / (origin[2] - surface_z) + lean * height + 2 * pixel,
        ) | {"method": "one_view_on_surface", "height_known": False}
        inst.pose = build_pose_and_grasp(inst.spatial, lowest_grasp_z)


def pixel_on_surface(view: dict[str, Any], u: float, v: float, surface_z: float) -> dict[str, Any]:
    """Where the ray of one pixel meets a level surface. ``valid`` is false when it does not."""
    origin, rays = pixel_rays(np.array([[u, v]]), view["intrinsics"], view["camera_pose"])
    ray = rays[0]
    if origin[2] <= surface_z or ray[2] > -MIN_DOWNWARD:
        return {"valid": False, "reason": "pixel_does_not_look_at_the_surface"}
    distance = (surface_z - origin[2]) / ray[2]
    error = (view["error_m"] + EDGE_PX * distance / view["intrinsics"]["fx"]) / -ray[2]
    return {
        "valid": True,
        "estimated": True,
        "method": "one_view_on_surface",
        "pixel_world_m": _rounded(origin + ray * distance),
        "position_error_m": _rounded([error, error, 0.0]),
        "surface_z_m": round(float(surface_z), 4),
    }


def _meet(a: dict[str, Any], b: dict[str, Any], view_a: dict[str, Any], view_b: dict[str, Any]) -> Any:
    """Where the rays to the middle of two outlines pass closest: (point, gap, angle, direction halfway)."""
    (oa, ra), (ob, rb) = (
        pixel_rays(np.array([i["centroid_px"]]) + 0.5, v["intrinsics"], v["camera_pose"])
        for i, v in ((a, view_a), (b, view_b))
    )
    da, db = ra[0], rb[0]
    angle = math.acos(min(1.0, abs(float(da @ db))))
    if angle < math.radians(MIN_ANGLE_DEG):
        return None
    ta, tb = np.linalg.lstsq(np.stack([da, -db], axis=1), ob - oa, rcond=None)[0]
    if ta <= 0 or tb <= 0:
        return None
    pa, pb = oa + ta * da, ob + tb * db
    return (pa + pb) / 2, float(np.linalg.norm(pa - pb)), angle, (da + db) / np.linalg.norm(da + db)


def combine_views(
    first: list[dict[str, Any]],
    second: list[dict[str, Any]],
    view_a: dict[str, Any],
    view_b: dict[str, Any],
    surface_z: float,
    lowest_grasp_z: float,
) -> int:
    """Measure objects of the first view that the second one also shows.

    Instances are dicts as ``localize_object`` returns them, and those in ``first`` are updated in place.
    An object that could be several in the other view keeps its estimate from one view.

    Returns:
        How many objects were measured.
    """
    allowed = 0.02 + view_a["error_m"] + view_b["error_m"]
    pairs: list[tuple[int, int, Any]] = []
    for i, a in enumerate(first):
        for j, b in enumerate(second):
            met = _meet(a, b, view_a, view_b) if a["label"] == b["label"] else None
            if met and met[1] <= allowed and met[0][2] > surface_z - allowed:
                pairs.append((i, j, met))
    count = 0
    for i, j, (centre, gap, angle, along) in pairs:
        if sum(p[0] == i for p in pairs) > 1 or sum(p[1] == j for p in pairs) > 1:
            continue
        inst, old = first[i], first[i].get("spatial") or {}
        if not old.get("valid"):
            continue
        origin = np.asarray(view_a["camera_pose"]["position_m"], float)
        before = np.asarray(old["centroid_world_m"], float)
        scale = float(np.linalg.norm(centre - origin) / np.linalg.norm(before - origin))
        height = max(0.004, 2 * (float(centre[2]) - surface_z))
        width = old["footprint_m"][0] * scale
        pixel = EDGE_PX * float(np.linalg.norm(centre - origin)) / view_a["intrinsics"]["fx"]
        # The middle of an outline is not exactly the middle of the object. Away from the cameras, that
        # counts more the closer together the two directions are.
        error = math.hypot(gap / 2, view_a["error_m"], view_b["error_m"], 0.15 * width) + pixel
        errors = error * (1 + np.abs(along) * max(0.0, 1 / math.tan(angle / 2) - 1))
        # Something that stood on the surface would have to be more than twice as tall as it is wide.
        raised = float(centre[2]) - surface_z - errors[2] > width
        if errors[2] > MAX_HEIGHT_ERROR_M and not raised:
            continue  # a wrong height is worse than none: the fingers would close above the object
        half = np.asarray(old["extent_m"], float) * scale / 2
        half[2] = height / 2
        middle = np.array([centre[0], centre[1], surface_z + height / 2])
        spatial = {
            **old,
            "method": "two_views",
            "height_known": True,
            "centroid_world_m": _rounded(centre),
            "grasp_point_world_m": _rounded(centre),
            "position_error_m": _rounded(errors),
            "width_error_m": round(2 * pixel + error * width / float(np.linalg.norm(centre - origin)), 4),
            "bbox_3d_min_m": _rounded(middle - half),
            "bbox_3d_max_m": _rounded(middle + half),
            "extent_m": _rounded(2 * half),
            "footprint_m": _rounded(np.asarray(old["footprint_m"]) * scale),
        }
        inst["spatial"] = spatial
        inst["pose"] = build_pose_and_grasp(spatial, lowest_grasp_z)
        inst["grasp_suggestion"] = inst["pose"]["grasp_suggestion"]
        count += 1
    return count


def distance_from_ray(view: dict[str, Any], pixel: list[float], point: list[float]) -> float:
    """How far a pixel's ray passes from a point, in metres."""
    origin, rays = pixel_rays(np.array([pixel]), view["intrinsics"], view["camera_pose"])
    return float(np.linalg.norm(np.cross(np.asarray(point, float) - origin, rays[0])))


def moved_with_gripper(
    before_px: list[float],
    after_px: list[float],
    view_before: dict[str, Any],
    view_after: dict[str, Any],
    tcp_before: list[float],
    tcp_after: list[float],
) -> dict[str, Any]:
    """Judge from two pictures whether an object followed the gripper.

    The object is taken to be at the gripper. Its place in the second picture is worked out twice, for an
    object that followed and for one that stayed, and compared with where it is.

    Returns:
        ``followed``: a share, 1 for an object that followed and 0 for one that stayed, or None when the
        picture would look nearly the same either way. ``seen_px``: how far apart the two places are.
    """
    origin, rays = pixel_rays(np.array([before_px]), view_before["intrinsics"], view_before["camera_pose"])
    start, end = np.asarray(tcp_before, float), np.asarray(tcp_after, float)
    place = origin + rays[0] * float((start - origin) @ rays[0])
    seen_at = [
        world_to_camera_pixel(p, view_after["intrinsics"], view_after["camera_pose"])
        for p in (place, place + end - start)
    ]
    if not all(s["visible"] for s in seen_at):
        return {"followed": None, "seen_px": None}
    stayed, followed = (np.array([s["u"], s["v"]]) for s in seen_at)
    way = followed - stayed
    seen = float(np.linalg.norm(way))
    if seen < 4 * EDGE_PX:
        return {"followed": None, "seen_px": round(seen, 1)}
    offset = np.asarray(after_px, float) - stayed
    share = float(offset @ way) / seen**2
    beside = float(np.linalg.norm(offset - share * way))
    return {"followed": round(share, 2), "seen_px": round(seen, 1), "beside_px": round(beside, 1)}
