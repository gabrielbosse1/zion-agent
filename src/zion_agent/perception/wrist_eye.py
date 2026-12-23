"""Find an object with a camera that moves with the hand, without being told how that camera is mounted.

The hand looks at the object from a few places. The robot knows how it moved in between, so the pictures
show how the camera sits on the hand, its focal length and where the object is, all at once. How the camera
is mounted stays the same, so later one look is enough, and every look makes it more exact.

A camera with depth adds a distance to each look. The object is then found sooner, and its height too.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

PIXEL_ERROR = 0.006  # how far off the middle of an outline may be, as a share of the picture width
FINGER_ERROR = 0.06  # the fingers show only roughly where the grip point is
DEPTH_ERROR_M = 0.012  # mostly the unknown thickness of the object
FOCAL = (0.85, 0.35)  # of the picture width: a usual lens, and how much lenses differ (logarithm)
MOUNT_M = ((0.0, 0.0, 0.13), (0.08, 0.08, 0.07))  # grip point seen from a usual wrist camera, and its spread
MAX_ROUNDS = 40


@dataclass(frozen=True)
class Look:
    """One picture of the object: where the hand was, and where the object is in the picture."""

    position: np.ndarray
    rotation: np.ndarray  # hand to robot base
    pixel: np.ndarray
    cut_off: bool = False  # the object reaches the edge of the picture, so its middle is only roughly known
    distance_m: float | None = None  # to its middle, along the viewing direction, from a depth camera


def _turn(vector: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(vector))
    if angle < 1e-9:
        return np.eye(3)
    x, y, z = vector / angle
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


class WristEye:
    """How a camera is mounted on the hand.

    ``seen from the camera = mount @ (seen from the hand) + grip``, where ``grip`` is the grip point. Camera
    axes are right, down and forward.
    """

    def __init__(
        self,
        size: tuple[int, int],
        forward: Any,
        fingers_px: Any = None,
        intrinsics: dict[str, float] | None = None,
    ):
        """
        Args:
            size: Width and height of the picture.
            forward: Direction in which the gripper points, in the frame of the hand.
            fingers_px: Where the camera sees the fingers, if it does.
            intrinsics: The lens, when the camera reports it.
        """
        self.width, self.height = size
        self.fingers_px = None if fingers_px is None else np.asarray(fingers_px, float)
        self.forward = np.asarray(forward, float) / np.linalg.norm(forward)
        self.centre = np.array([self.width / 2, self.height / 2])
        focal, spread = FOCAL[0] * self.width, FOCAL[1]
        if intrinsics:
            self.centre = np.array([intrinsics["cx"], intrinsics["cy"]], float)
            focal, spread = float(intrinsics["fx"]), 0.01
        self.focal, self.grip, self.mount = focal, np.array(MOUNT_M[0]), np.eye(3)
        # What is known before a look, as (value, spread) of log focal length, turn of the mount and grip point.
        self._prior = (
            np.array([np.log(focal), 0, 0, 0, *MOUNT_M[0]]),
            np.diag([1 / spread, 0.5, 0.5, 0.5, *(1 / s for s in MOUNT_M[1])]),
        )
        self.learned = False

    # -- geometry ------------------------------------------------------------ #

    def _seen(self, values: np.ndarray, mount: np.ndarray, places: np.ndarray) -> np.ndarray:
        """Pixels and distance of places given in the frame of the hand."""
        at = places @ (_turn(values[1:4]) @ mount).T + values[4:7]
        far = np.maximum(at[:, 2], 0.01)
        return np.column_stack([self.centre + np.exp(values[0]) * at[:, :2] / far[:, None], at[:, 2]])

    def rays(self, pixels: Any, position: np.ndarray, rotation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Where the camera is and in which directions it sees the pixels, in the robot base frame."""
        uv = np.asarray(pixels, float).reshape(-1, 2)
        rays = np.column_stack([(uv - self.centre) / self.focal, np.ones(len(uv))])
        return position - rotation @ (self.mount.T @ self.grip), rays @ self.mount @ rotation.T

    def on_level(self, pixels: Any, position: np.ndarray, rotation: np.ndarray, z: float) -> np.ndarray:
        """Where the pixels meet the level surface at height ``z`` (x, y in metres)."""
        origin, rays = self.rays(pixels, position, rotation)
        down = np.where(np.abs(rays[:, 2]) < 1e-3, -1e-3, rays[:, 2])
        return origin[:2] + rays[:, :2] * ((z - origin[2]) / down)[:, None]

    def pixel(self, place: Any, position: np.ndarray, rotation: np.ndarray) -> np.ndarray:
        """Where a place in the robot base frame is in the picture."""
        values = np.array([np.log(self.focal), 0, 0, 0, *self.grip])
        return self._seen(values, self.mount, (np.asarray(place, float) - position)[None] @ rotation)[0, :2]

    # -- learning ------------------------------------------------------------ #

    def find(self, looks: list[Look], height_m: float, height_error_m: float = 0.012) -> tuple[np.ndarray, float]:
        """Where the object is (metres, robot base frame), and how far beside it that may be.

        Args:
            looks: Pictures of the object, which has not moved since the first of them.
            height_m: Height of the middle of the object over the robot base, as far as known.
            height_error_m: How far off that height may be.
        """
        place = np.array([p.position for p in looks]).mean(axis=0)
        starts = [self.mount]
        if not self.learned:
            across = np.cross(self.forward, [0.0, 0.0, 1.0] if abs(self.forward[2]) < 0.9 else [1.0, 0.0, 0.0])
            across /= np.linalg.norm(across)
            facing = np.stack([across, np.cross(self.forward, across), self.forward])
            starts = [_turn(np.array([0, 0, a])) @ facing for a in np.arange(8) * np.pi / 4]
        best = min((self._fit(looks, mount, place, (height_m, height_error_m)) for mount in starts), key=lambda r: r[0])
        cost, values, mount, needed = best
        spread = np.linalg.inv(needed)
        # Looks that do not fit together are worth less than they claim.
        doubt = np.sqrt(max(1.0, cost / max(1, 2 * len(looks) - 2)))
        self.focal, self.grip = float(np.exp(values[0])), values[4:7].copy()
        self.mount = _turn(values[1:4]) @ mount
        self._found = values.copy(), spread[:7, :7]
        return values[7:10].copy(), float(doubt * np.sqrt(np.linalg.eigvalsh(spread[7:9, 7:9])[-1]))

    def keep(self) -> None:
        """Start from what was found the next time, and allow for a small mistake in it."""
        values, spread = self._found
        values = np.array([values[0], 0, 0, 0, *values[4:7]])
        small = np.diag(np.square([0.01, 0.005, 0.005, 0.005, 0.001, 0.001, 0.002]))
        self._prior = values, np.linalg.cholesky(np.linalg.inv(spread + small)).T
        self.learned = True

    def _misses(
        self, values: np.ndarray, mount: np.ndarray, looks: list[Look], height: tuple[float, float]
    ) -> np.ndarray:
        seen = self._seen(values, mount, np.array([(values[7:10] - p.position) @ p.rotation for p in looks]))
        errors = PIXEL_ERROR * self.width * np.array([5.0 if p.cut_off else 1.0 for p in looks])
        off: list[np.ndarray] = [(seen[:, :2] - [p.pixel for p in looks]).ravel() / np.repeat(errors, 2)]
        far = [(s[2] - p.distance_m) / DEPTH_ERROR_M for s, p in zip(seen, looks, strict=True) if p.distance_m]
        off.append(np.array(far, float))
        if self.fingers_px is not None:
            grip = self._seen(values, mount, np.zeros((1, 3)))[0, :2]
            off.append((grip - self.fingers_px) / (FINGER_ERROR * self.width))
        misses = np.concatenate(off)
        # One wrong outline must not spoil the rest.
        misses = np.sign(misses) * np.where(
            np.abs(misses) < 3, np.abs(misses), np.sqrt(np.maximum(6 * np.abs(misses) - 9, 0))
        )
        value, sharp = self._prior
        return np.concatenate([misses, sharp @ (values[:7] - value), [(values[9] - height[0]) / height[1]]])

    def _fit(self, looks: list[Look], mount: np.ndarray, place: np.ndarray, height: tuple[float, float]) -> Any:
        values = np.concatenate([self._prior[0], [place[0], place[1], height[0]]])
        misses = self._misses(values, mount, looks, height)
        damping, steps = 1e-2, np.array([1e-5] * 10)
        for _ in range(MAX_ROUNDS):
            slope = np.stack(
                [
                    (self._misses(values + s * np.eye(10)[i], mount, looks, height) - misses) / s
                    for i, s in enumerate(steps)
                ],
                axis=1,
            )
            needed, pull = slope.T @ slope, slope.T @ misses
            move = np.linalg.solve(needed + damping * np.diag(np.diag(needed) + 1e-9), -pull)
            tried = self._misses(values + move, mount, looks, height)
            if tried @ tried < misses @ misses:
                small = misses @ misses - tried @ tried < 1e-6
                values, misses, damping = values + move, tried, max(1e-7, damping / 5)
                if small:
                    break
            else:
                damping *= 8
                if damping > 1e6:
                    break
        return float(misses @ misses), values, mount, needed + 1e-9 * np.eye(10)
