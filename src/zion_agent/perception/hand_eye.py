"""Steer the hand by what a colour camera sees, without depth and without knowing where the camera is.

Moving the fingers a little changes the picture only where the fingers are, so two pictures show where the
hand is. A few short moves then show how the picture changes when the hand moves by a centimetre. This
relation is all that is needed to bring the hand to an object in the picture, and every later move
corrects it.
"""

from __future__ import annotations

from typing import Any

import numpy as np

MIN_CHANGE = 30  # of 255; less is noise
MIN_AREA_PX = 12
MIN_LESSON_M = 0.03


def changed_by_fingers(before: np.ndarray, after: np.ndarray) -> np.ndarray | None:
    """The pixels that changed between two pictures taken with the fingers at two openings, or None.

    Fingers change the picture more than their shadow, so the weaker half of the change is left out.
    """
    import cv2

    a, b = (cv2.GaussianBlur(p, (3, 3), 0) for p in (before, after))
    change = cv2.absdiff(a, b).max(axis=2)
    peak = float(np.percentile(change, 99.9))
    if peak < MIN_CHANGE:
        return None
    count, labels, stats, _ = cv2.connectedComponentsWithStats((change > peak / 2).astype(np.uint8), connectivity=8)
    if count < 2:
        return None
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = [i + 1 for i, area in enumerate(areas) if area >= max(MIN_AREA_PX, 0.15 * areas.max())]
    if not keep:
        return None
    ys, xs = np.nonzero(np.isin(labels, keep))
    return np.stack([xs, ys], axis=1).astype(float)


def edges_kept(before: np.ndarray, after: np.ndarray) -> float:
    """Share of the edges in one picture that are in the same place in another. 0.5 when there are hardly any."""
    import cv2

    a, b = (
        cv2.GaussianBlur(cv2.cvtColor(p, cv2.COLOR_RGB2GRAY), (5, 5), 0).astype(np.float32) for p in (before, after)
    )
    strength = np.hypot(cv2.Sobel(a, cv2.CV_32F, 1, 0), cv2.Sobel(a, cv2.CV_32F, 0, 1))
    edges = strength > 2 * MIN_CHANGE
    if edges.mean() < 0.002:
        return 0.5
    return float((np.abs(a - b)[edges] < np.maximum(8.0, strength[edges] / 12)).mean())


def moves_with_the_hand(kept: float, fingers_still: bool | None) -> bool:
    """Whether a camera sits on the hand, from the edges kept in its picture after a short move of the hand.

    A camera that stands still sees most edges in the same place again; the arm hides a few. A camera on
    the hand sees them elsewhere. ``fingers_still`` decides when the edges do not.
    """
    if 0.4 < kept < 0.6 and fingers_still is not None:
        return fingers_still
    return kept < 0.5


def stays_in_picture(mask: np.ndarray, rgb: np.ndarray, other: np.ndarray) -> bool:
    """Whether something looks the same all along its outline in a picture taken from another place."""
    import cv2

    inside = mask.astype(np.uint8)
    rim = (inside > 0) & (cv2.erode(inside, np.ones((9, 9), np.uint8)) == 0)
    if not rim.any():
        return False
    changed = np.abs(np.asarray(rgb)[rim].astype(int) - np.asarray(other)[rim].astype(int)).max(axis=1)
    return bool((changed > 2 * MIN_CHANGE).mean() < 0.15)


class HandEye:
    """How the picture of the hand moves with the hand: ``pixel change = jacobian @ metres``."""

    def __init__(self, positions_m: Any, pixels: Any):
        """Fit the relation to where the hand was and where it was seen, at least four times."""
        moves = np.asarray(positions_m, float) - np.mean(positions_m, axis=0)
        seen = np.asarray(pixels, float) - np.mean(pixels, axis=0)
        self.jacobian = np.linalg.lstsq(moves, seen, rcond=None)[0].T
        self._check()

    def _check(self) -> None:
        sizes = np.linalg.svd(self.jacobian[:, :2], compute_uv=False)
        if sizes[1] < 50 or sizes[0] > 5 * sizes[1]:  # a pixel is more than 2 cm, or one direction hardly shows
            raise ValueError("The hand hardly moves in this picture.")

    def learn(self, moved_m: Any, moved_px: Any) -> None:
        """Correct the relation so that it explains the last move, and change it no more than needed."""
        step = np.asarray(moved_m, float)
        length = float(step @ step)
        if length < MIN_LESSON_M**2:
            return  # mostly measuring error
        self.jacobian = self.jacobian + np.outer(np.asarray(moved_px, float) - self.jacobian @ step, step) / length

    def pixels(self, move_m: Any) -> np.ndarray:
        """How far something moves in the picture when it moves by ``move_m`` with the hand."""
        return self.jacobian @ np.asarray(move_m, float)

    def level_move(self, pixels: Any) -> np.ndarray:
        """The level move (x, y in metres) that shifts the picture of the hand by ``pixels``."""
        return np.linalg.solve(self.jacobian[:, :2], np.asarray(pixels, float))


def jaw_middle(points_px: np.ndarray, forward_px: np.ndarray, across_px: np.ndarray) -> np.ndarray:
    """The place between the fingertips, from the pixels of both fingers.

    Args:
        forward_px / across_px: Directions in the picture in which the gripper points and in which it closes.
    """
    axes = np.stack([v / np.linalg.norm(v) for v in (forward_px, across_px)])
    along = points_px @ np.linalg.inv(axes)
    tip = np.percentile(along[:, 0], 97)
    low, high = np.percentile(along[:, 1], [2, 98])
    return np.array([tip, (low + high) / 2]) @ axes


def narrow_side(mask: np.ndarray, hand_eye: HandEye) -> tuple[float, float, float]:
    """Width (m), length (m) and direction of the width (degrees, robot base frame) of an outline."""
    ys, xs = np.nonzero(mask)
    return narrow_side_of(
        np.linalg.solve(hand_eye.jacobian[:, :2], np.stack([xs - xs.mean(), ys - ys.mean()]).astype(float)).T
    )


def narrow_side_of(places_m: np.ndarray) -> tuple[float, float, float]:
    """The same for places on a level surface (x, y in metres)."""
    import cv2

    (_, (a, b), angle) = cv2.minAreaRect(((places_m - places_m.mean(axis=0)) * 1000).astype(np.float32))
    if a > b:
        a, b, angle = b, a, angle + 90.0
    return a / 1000, b / 1000, (angle + 90.0) % 180.0 - 90.0
