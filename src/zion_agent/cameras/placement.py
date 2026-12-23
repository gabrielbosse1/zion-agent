"""Work out where a camera is from points the robot touched.

An ordinary camera reports neither its lens nor its position, so a pixel means nothing in metres. The
person moves the gripper to several places and marks the fingertips in the picture each time. The robot
knows where its fingertips are, and these pairs determine focal length, position and direction.

For a camera mounted on the arm it is the other way round: the fingertips touch one mark on the table, then
the arm looks at that mark from several places. Seen from the hand, the mark moves, and the camera does not.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..mathutil import mat_to_quat, quat_angle_between, quat_to_mat
from .base import CameraError

MIN_POINTS = 6
MIN_HEIGHT_SPREAD_M = 0.04  # points in one plane fit many combinations of distance and focal length
MAX_HAND_SHIFT_M = 0.002
MAX_HAND_TURN_RAD = 0.01
MAX_ERROR_M = 0.05  # worse than this, a mark is wrong or the camera moved


def _solve(world: np.ndarray, pixels: np.ndarray, focal: float, centre: tuple[float, float]) -> tuple[Any, Any, float]:
    """Best rotation and translation for one focal length, and the remaining error in pixels (RMS)."""
    import cv2

    k = np.array([[focal, 0, centre[0]], [0, focal, centre[1]], [0, 0, 1]], float)
    ok, rvec, tvec = cv2.solvePnP(world, pixels, k, None, flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        return None, None, float("inf")
    rvec, tvec = cv2.solvePnPRefineLM(world, pixels, k, None, rvec, tvec)
    seen = cv2.projectPoints(world, rvec, tvec, k, None)[0].reshape(-1, 2)
    rotation = cv2.Rodrigues(rvec)[0]
    if ((world @ rotation.T + tvec.T)[:, 2] <= 0).any():
        return None, None, float("inf")
    return rotation, tvec.reshape(3), float(np.sqrt(np.mean(np.sum((seen - pixels) ** 2, axis=1))))


def _fit(world: np.ndarray, pixels: np.ndarray, width: int, height: int, focal: float | None) -> dict[str, Any]:
    centre = (width / 2, height / 2)
    if focal is None:
        low, high = 0.4 * width, 4.0 * width
        for _ in range(4):  # a finer search around the best value each time
            tries = np.geomspace(low, high, 25)
            errors = [_solve(world, pixels, f, centre)[2] for f in tries]
            best = int(np.argmin(errors))
            low, high = tries[max(0, best - 1)], tries[min(len(tries) - 1, best + 1)]
        focal = float(tries[best])
    rotation, shift, error = _solve(world, pixels, focal, centre)
    if rotation is None:
        raise CameraError("placement_failed", "No camera position fits these points. Check the marks.")
    return {
        "intrinsics": {"width": width, "height": height, "fx": focal, "fy": focal, "cx": centre[0], "cy": centre[1]},
        "camera_pose": {
            "position_m": [float(v) for v in -rotation.T @ shift],
            "quaternion_wxyz": [float(v) for v in mat_to_quat(rotation.T @ np.diag([1.0, -1.0, -1.0]))],
            "frame_convention": "opengl_camera_to_world",
        },
        "error_px": error,
    }


def place_camera(
    points: list[dict[str, Any]],
    width: int,
    height: int,
    intrinsics: dict[str, float] | None = None,
    *,
    on_arm: bool = False,
) -> dict[str, Any]:
    """Find the lens and position of a camera that does not move, or that moves with the hand.

    Args:
        points: ``{"pixel": [u, v], "position_m": [x, y, z]}`` in the robot base frame, or in the frame of the
            hand (:func:`from_hand`) for a camera on the arm. The camera position is in that frame too.
        width / height: Size of the picture in which the pixels were marked.
        intrinsics: The lens, when the camera reports it. Otherwise its focal length is found too.
        on_arm: The camera is mounted on the arm.

    Returns:
        ``intrinsics``, ``camera_pose``, ``error_px`` and ``error_m``: how far each point is missed when
        the position is worked out from the other points only.

    Raises:
        CameraError: ``placement_failed`` with what to change.
    """
    if len(points) < MIN_POINTS:
        raise CameraError("placement_failed", f"Mark at least {MIN_POINTS} points. There are {len(points)}.")
    world = np.array([p["position_m"] for p in points], float).reshape(-1, 3)
    pixels = np.array([p["pixel"] for p in points], float).reshape(-1, 2)
    if not on_arm and np.ptp(world[:, 2]) < MIN_HEIGHT_SPREAD_M:
        raise CameraError("placement_failed", "The points are all at one height. Mark some about 10 cm higher.")
    spread = np.linalg.svd(world - world.mean(axis=0), compute_uv=False) / np.sqrt(len(world))
    if spread[2] < 0.01:
        change = (
            "Look at the mark from more heights, sides and angles."
            if on_arm
            else "The points lie in one plane or line. Spread them over the table."
        )
        raise CameraError("placement_failed", change)
    focal = None
    if intrinsics:
        focal = float(intrinsics["fx"]) * width / float(intrinsics.get("width") or width)
    result = _fit(world, pixels, width, height, focal)
    missed = []
    for i in range(len(points)):
        others = np.arange(len(points)) != i
        fit = _fit(world[others], pixels[others], width, height, focal)
        origin, rays = pixel_rays(pixels[i : i + 1], fit["intrinsics"], fit["camera_pose"])
        missed.append(np.linalg.norm(np.cross(world[i] - origin, rays[0])))
    result["error_m"] = float(np.sqrt(np.mean(np.square(missed))))
    if result["error_m"] > MAX_ERROR_M:
        worst = int(np.argmax(missed)) + 1
        raise CameraError(
            "placement_failed",
            f"The points do not agree: they miss by {result['error_m'] * 100:.0f} cm. Point {worst} fits worst. "
            "Remove it or mark more points.",
        )
    return {**result, "mount": "arm"} if on_arm else result


def from_hand(position_m: Any, hand: dict[str, Any]) -> list[float]:
    """A point of the robot base frame as the hand sees it. ``hand``: ``position_m`` and ``quaternion_wxyz``."""
    offset = np.asarray(position_m, float) - np.asarray(hand["position_m"], float)
    return [float(v) for v in quat_to_mat(hand["quaternion_wxyz"]).T @ offset]


def pose_on_hand(camera_pose: dict[str, Any], hand: dict[str, Any]) -> dict[str, Any]:
    """Where a camera on the arm is now, in the robot base frame."""
    turn = quat_to_mat(hand["quaternion_wxyz"])
    position = turn @ np.asarray(camera_pose["position_m"], float) + np.asarray(hand["position_m"], float)
    return {
        **camera_pose,
        "position_m": [float(v) for v in position],
        "quaternion_wxyz": [float(v) for v in mat_to_quat(turn @ quat_to_mat(camera_pose["quaternion_wxyz"]))],
    }


def hand_moved(before: dict[str, Any], after: dict[str, Any]) -> bool:
    """Whether the hand moved while a picture was taken, so that nobody knows where the picture is from."""
    shift = np.linalg.norm(np.subtract(before["position_m"], after["position_m"]))
    turn = quat_angle_between(before["quaternion_wxyz"], after["quaternion_wxyz"])
    return bool(shift > MAX_HAND_SHIFT_M or turn > MAX_HAND_TURN_RAD)


def pixel_rays(
    pixels: np.ndarray, intrinsics: dict[str, float], camera_pose: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    """Camera position and the unit direction in which each pixel looks, in the robot base frame."""
    uv = np.asarray(pixels, float).reshape(-1, 2)
    x = (uv[:, 0] - float(intrinsics["cx"])) / float(intrinsics["fx"])
    y = (uv[:, 1] - float(intrinsics["cy"])) / float(intrinsics["fy"])
    rays = np.stack([x, -y, -np.ones_like(x)], axis=1) @ quat_to_mat(camera_pose["quaternion_wxyz"]).T
    return np.asarray(camera_pose["position_m"], float), rays / np.linalg.norm(rays, axis=1, keepdims=True)


def fit_to_size(placement: dict[str, Any], width: int, height: int) -> dict[str, float] | None:
    """The lens for another picture size, or None when the picture was cut or turned since."""
    old = placement["intrinsics"]
    sx, sy = width / old["width"], height / old["height"]
    if abs(sx / sy - 1) > 0.02:
        return None
    return {
        "width": width,
        "height": height,
        "fx": old["fx"] * sx,
        "fy": old["fy"] * sy,
        "cx": old["cx"] * sx,
        "cy": old["cy"] * sy,
    }
