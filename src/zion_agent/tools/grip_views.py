"""What each kind of camera contributes to ``grip_by_sight``.

``FixedView``: a camera that stands still. It sees the hand and the object, and steers one to the other.
``PlacedView``: the same with depth and a known place, so it measures where the object is.
``WristView``: a camera that moves with the hand and sees the object only.

All answer the same questions, so the grip works with any of them, and with several at once.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import numpy as np

from ..cameras.base import CameraFrame
from ..cameras.placement import pixel_rays
from ..perception.hand_eye import HandEye, jaw_middle, narrow_side, narrow_side_of
from ..perception.wrist_eye import Look, WristEye
from .base import ToolError

if TYPE_CHECKING:
    from .visual_grasp import Grip

GRIP_M = 0.014  # height of the fingertips above the table
CLEAR_M = 0.09  # an object nearer than this to the hand or the forearm may be hidden by it
MIDDLE_M = 0.02  # height of the middle of a usual object above what it stands on
# A fixed camera is learned above the table, where a centimetre looks larger, so widths come out too small.
WIDTH_SEEN = 0.8
TOP_M = 0.012  # what is this close below the highest point counts as the top of the object
PROBE_M = 0.05
TURN_DEG = 30.0
SURE_M = 0.006  # a wrist camera that is this sure leads the last centimetres
JUMP = 0.12  # of the picture width: an object that is this far from where it must be is another one
EDGE = 0.3  # of the picture size: how far from its middle an object is well in sight
MIN_DEPTH_SHARE = 0.3
INSIDE_M = 0.018  # from the surface that a depth camera sees to the middle of a usual object
SAME_HEIGHT_M = 0.015

Shape = tuple[float, float, float]  # width (m), length (m), direction of the width (degrees)


class View(Protocol):
    """One camera during one attempt to grip."""

    camera: str
    kind: str

    def spot(self) -> np.ndarray:
        """Where the object is (x, y in metres, robot base frame), roughly."""

    def shape(self) -> Shape:
        """Size and direction of the object seen from above."""

    def beside(self) -> np.ndarray:
        """Look again. Returns the level move that brings the hand onto the object."""

    def followed(self, start: np.ndarray, now: np.ndarray) -> float | None:
        """1 when the object moved like the hand, 0 when it stayed, None when the picture does not show it."""

    def place_px(self) -> tuple[np.ndarray, float]:
        """Where the object is between the fingers in the picture, and the size of the part to look at."""


def beside_arm(spot: np.ndarray, hand: np.ndarray) -> float:
    """How far a place is from the arm, seen from above. Both are measured from the foot of the arm."""
    share = float(np.clip(spot @ hand / max(1e-6, hand @ hand), 0.0, 1.0))
    return float(np.linalg.norm(spot - share * hand))


def _middle(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    return np.array([xs.mean(), ys.mean()])


def _share(moved: np.ndarray, way: np.ndarray) -> float | None:
    """How much of ``way`` something moved, or None when it went somewhere else."""
    share = float(moved @ way) / float(way @ way)
    return share if np.linalg.norm(moved - share * way) < 0.5 * np.linalg.norm(way) else None


def _best(shares: list[float | None]) -> float | None:
    return min((s for s in shares if s is not None), key=lambda s: min(abs(s), abs(s - 1)), default=None)


def _depth_at(frame: CameraFrame, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Pixels of an outline and how far away they are, or None when the camera did not measure enough of them."""
    if frame.depth is None or frame.rgb is None:
        return None
    import cv2

    depth = np.asarray(frame.depth, np.float32)
    if depth.shape != mask.shape:
        depth = cv2.resize(depth, mask.shape[::-1], interpolation=cv2.INTER_NEAREST)
    ys, xs = np.nonzero(mask)
    far = depth[ys, xs]
    good = np.isfinite(far) & (far > 0.03) & (far < 5.0)
    if good.sum() < max(20, MIN_DEPTH_SHARE * len(far)):
        return None
    return np.stack([xs[good], ys[good]], axis=1).astype(float), far[good].astype(float)


def _around(mask: np.ndarray) -> np.ndarray:
    """The pixels a little outside an outline, where the object stands."""
    import cv2

    size = max(5, round(np.sqrt(mask.sum()) / 4)) | 1
    solid = mask.astype(np.uint8)
    near = cv2.dilate(solid, np.ones((size, size), np.uint8))
    return (cv2.dilate(near, np.ones((size, size), np.uint8)) > 0) & (near == 0)


class _SeesTheHand:
    """What cameras that stand still have in common: the arm may be in the way."""

    kind = "fixed"

    def __init__(self, grip: Grip, camera: str):
        self.grip, self.camera = grip, camera
        self.mask = np.zeros((1, 1), bool)
        self.target = np.zeros(2)

    def spot(self) -> np.ndarray:
        raise NotImplementedError

    def look(self) -> None:
        """Find the object, seen past the arm."""
        for last in (False, True):
            frame = self.grip.frame(self.camera, depth=True)
            try:
                self.mask = self.grip.find(self.camera, frame.rgb)
            except ToolError:
                if last:
                    raise
                self.grip.step_aside(None)
                continue
            self.target = _middle(self.mask)
            self.measure(frame)
            if last:
                return
            here, spot = self.grip.tcp()[:2], self.spot()
            if beside_arm(spot - self.grip.base, here - self.grip.base) > CLEAR_M or not self.grip.step_aside(spot):
                return

    def measure(self, frame: CameraFrame) -> None:
        """Use the depth of the picture, for cameras that have it."""

    def jaws(self, forward_px: np.ndarray, across_px: np.ndarray) -> np.ndarray:
        """Pixel between the fingertips."""
        points = self.grip.wiggle([self.camera])[self.camera]
        if points is None:
            raise ToolError(
                "hand_not_seen", f"The camera '{self.grip.label(self.camera)}' does not see the fingers move."
            )
        return jaw_middle(points, forward_px, across_px)


class FixedView(_SeesTheHand):
    """A camera that stands still, steered by the picture alone."""

    def __init__(self, grip: Grip, camera: str, eye: HandEye):
        super().__init__(grip, camera)
        self.eye = eye
        self._last: tuple[np.ndarray, np.ndarray, tuple[float, float]] | None = None

    def hand(self) -> np.ndarray:
        forward, across = self.grip.directions()
        return self.jaws(self.eye.pixels(forward), self.eye.pixels(across))

    def _away(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        here, seen = self.grip.tcp(), self.hand()
        down = np.array([0.0, 0.0, self.grip.table_z + GRIP_M - here[2]])
        return here, seen, self.eye.level_move(self.target - seen - self.eye.pixels(down))

    def spot(self) -> np.ndarray:
        here, _, move = self._away()
        return here[:2] + move

    def shape(self) -> Shape:
        width, length, direction = narrow_side(self.mask, self.eye)
        return width / WIDTH_SEEN, length / WIDTH_SEEN, direction

    def beside(self) -> np.ndarray:
        here, seen = self.grip.tcp(), self.hand()
        turned = (self.grip.yaw, self.grip.pitch)
        if self._last is not None and self._last[2] == turned:
            self.eye.learn(here - self._last[0], seen - self._last[1])
        self._last = here, seen, turned
        down = np.array([0.0, 0.0, self.grip.table_z + GRIP_M - here[2]])
        return self.eye.level_move(self.target - seen - self.eye.pixels(down))

    def followed(self, start: np.ndarray, now: np.ndarray) -> float | None:
        way = self.eye.pixels(now - start)
        found = self.grip.outlines(self.camera, self.grip.frame(self.camera).rgb)
        return _best([_share(np.subtract(i.centroid_px, self.target), way) for i in found])

    def place_px(self) -> tuple[np.ndarray, float]:
        return self.target, 2.2 * float(np.linalg.norm(self.eye.pixels((0.0, self.grip.gap_m, 0.0))))


class PlacedView(_SeesTheHand):
    """A camera that stands still, measures depth and has a known place."""

    def __init__(self, grip: Grip, camera: str, frame: CameraFrame):
        super().__init__(grip, camera)
        self.lens, self.pose = dict(frame.intrinsics or {}), dict(frame.camera_pose or {})
        self.points = np.zeros((0, 3))
        self.off = np.zeros(2)  # how far beside its real place the camera sees the hand

    def _places(self, pixels: np.ndarray, far: np.ndarray) -> np.ndarray:
        origin, rays = pixel_rays(pixels, self.lens, self.pose)
        ahead = pixel_rays(np.array([[self.lens["cx"], self.lens["cy"]]]), self.lens, self.pose)[1][0]
        return origin + rays * (far / (rays @ ahead))[:, None]

    def _pixel(self, place: np.ndarray) -> np.ndarray:
        from ..perception.spatial import world_to_camera_pixel

        seen = world_to_camera_pixel(place, self.lens, self.pose)
        return np.array([seen["u"], seen["v"]], float)

    def measure(self, frame: CameraFrame) -> None:
        seen = _depth_at(frame, self.mask)
        if seen is None:
            raise ToolError("no_depth", f"The camera '{self.grip.label(self.camera)}' measured no depth on the object.")
        places = self._places(*seen)
        top = np.percentile(places[:, 2], 95)
        self.points = places[places[:, 2] > top - TOP_M]
        around = _depth_at(frame, _around(self.mask))
        foot = None if around is None else self._places(*around)[:, 2]
        self.grip.measured_height(float(top), None if foot is None else float(np.median(foot)), self.camera)

    def _box(self) -> tuple[np.ndarray, Shape]:
        import cv2

        (middle, _, _) = cv2.minAreaRect((self.points[:, :2] * 1000).astype(np.float32))
        return np.array(middle) / 1000, narrow_side_of(self.points[:, :2])

    def spot(self) -> np.ndarray:
        return self._box()[0] - self.off

    def shape(self) -> Shape:
        return self._box()[1]

    def beside(self) -> np.ndarray:
        here = self.grip.tcp()
        forward, across = self.grip.directions()
        at = self._pixel(here)
        try:
            seen = self.jaws(self._pixel(here + 0.02 * forward) - at, self._pixel(here + 0.02 * across) - at)
        except ToolError:
            pass  # The place of the camera is known, so the hand need not be seen.
        else:
            origin, rays = pixel_rays(seen, self.lens, self.pose)
            off = (origin + rays[0] * ((here[2] - origin[2]) / rays[0][2]) - here)[:2]
            if np.linalg.norm(off) < 0.03:  # more than that is a wrong outline of the fingers
                self.off = off
        return self.spot() - here[:2]

    def followed(self, start: np.ndarray, now: np.ndarray) -> float | None:
        frame = self.grip.frame(self.camera, depth=True)
        before, shares = np.array([*self._box()[0], np.median(self.points[:, 2])]), []
        for mask in self.grip.masks(self.camera, frame.rgb):
            seen = _depth_at(frame, mask)
            if seen is not None:
                places = self._places(*seen)
                shares.append(_share(np.median(places, axis=0) - before, now - start))
        return _best(shares)

    def place_px(self) -> tuple[np.ndarray, float]:
        here, (_, across) = self.grip.tcp(), self.grip.directions()
        at = self._pixel(here)
        return at, 2.2 * float(np.linalg.norm(self._pixel(here + self.grip.gap_m * across) - at))


class WristView:
    """A camera that moves with the hand."""

    kind = "wrist"

    def __init__(self, grip: Grip, camera: str, eye: WristEye | None, fingers_px: np.ndarray | None = None):
        self.grip, self.camera, self.fingers_px = grip, camera, fingers_px
        self.eye = eye
        self.looks: list[Look] = []
        self.place = np.zeros(3)
        self.error_m = float("inf")
        self.sizes: list[tuple[float, float]] = []  # heights of the top and the foot of the object, one per look
        self.mask = np.zeros((1, 1), bool)

    # -- looking ------------------------------------------------------------- #

    def look(self) -> None:
        """Add a picture of the object from where the hand is now."""
        position, rotation = self.grip.pose()
        frame = self.grip.frame(self.camera, depth=True)
        assert frame.rgb is not None
        if self.eye is None:
            size = (frame.rgb.shape[1], frame.rgb.shape[0])
            self.eye = WristEye(size, (1.0, 0.0, 0.0), self.fingers_px, frame.intrinsics)
        expected = None
        if self.error_m < 0.05:
            expected = self.eye.pixel(self.place, position, rotation)
        elif not self.looks:
            expected = self.eye.pixel(position, position, rotation) if self.eye.learned else self.fingers_px
        mask = self.grip.find(self.camera, frame.rgb, expected if self.looks or self.grip.near_hand else None)
        pixel = _middle(mask)
        if self.error_m < 0.02 and np.linalg.norm(pixel - expected) > JUMP * self.eye.width:
            raise ToolError("object_not_seen", f"The camera '{self.grip.label(self.camera)}' lost sight of the object.")
        depth = _depth_at(frame, mask)
        self.mask = mask
        far = None if depth is None else float(np.median(depth[1])) + INSIDE_M
        cut_off = bool(mask[[0, -1]].any() or mask[:, [0, -1]].any())
        self.looks.append(Look(position, rotation, pixel, cut_off, far))
        if not (self.eye.learned or len(self.looks) > 2):
            return
        self._find()
        if depth is None or self.error_m > 2 * SURE_M:
            return
        around = _depth_at(frame, _around(mask))
        top = float(np.percentile(self._heights(depth, position, rotation), 95))
        foot = None if around is None else float(np.median(self._heights(around, position, rotation)))
        if self.sizes and abs(self.sizes[-1][0] - top) < SAME_HEIGHT_M:  # two looks agree
            self.grip.measured_height(top, foot, self.camera)
        self.sizes.append((top, top - 2 * MIDDLE_M if foot is None else min(foot, top)))
        self._find()

    def _find(self) -> None:
        assert self.eye is not None
        middle, error = self.grip.table_z + MIDDLE_M, 0.012
        if self.sizes:
            middle, error = float(np.mean(np.median(self.sizes, axis=0))), 0.008
        elif any(p.distance_m is not None for p in self.looks):
            error = 0.05
        self.place, self.error_m = self.eye.find(self.looks, middle, error)

    def _heights(self, seen: tuple[np.ndarray, np.ndarray], position: np.ndarray, rotation: np.ndarray) -> np.ndarray:
        """Height over the robot base of what the pixels show, from their distance."""
        assert self.eye is not None
        origin, rays = self.eye.rays(seen[0], position, rotation)
        ahead = self.eye.rays([self.eye.centre], position, rotation)[1][0]
        return origin[2] + rays[:, 2] * seen[1] / (rays @ ahead)

    def _centre(self) -> None:
        """Bring an object at the edge of the picture to its middle, so that the next moves do not lose it."""
        assert self.eye is not None
        size = np.array([self.eye.width, self.eye.height])
        if (np.abs(self.looks[-1].pixel - size / 2) < EDGE * size).all():
            return
        start = self.looks[-1].position
        for axis in range(2):
            for side in (1, -1):
                place = start.copy()
                place[axis] += side * PROBE_M / 2
                if self._try(place):
                    break
            else:
                return
        moves = np.array([p.position - start for p in self.looks[-2:]])[:, :2]
        seen = np.array([p.pixel - self.looks[-3].pixel for p in self.looks[-2:]])
        change = np.linalg.solve(moves, seen).T  # pixels per metre
        if abs(np.linalg.det(change)) < 1e4:
            return
        move = np.linalg.solve(change, size / 2 - self.looks[-3].pixel)
        move *= min(1.0, 0.15 / float(np.linalg.norm(move)))
        for share in (1.0, 0.6, 0.3):
            if self._try(start + (share * move[0], share * move[1], 0.0)):
                return

    def _try(self, place: np.ndarray) -> bool:
        """Look from another place. False when the hand cannot go there or does not see the object from there."""
        if not self.grip.went(place):
            return False
        try:
            self.look()
        except ToolError as exc:
            if exc.code != "object_not_seen":
                raise
            return False
        return True

    def learn(self) -> None:
        """Look from a few places around, turned a little, until the place of the object is sure enough."""
        if not self.looks:
            self.look()
        self._centre()
        start, _ = self.grip.pose()
        height, facing = start[2], self.grip.yaw
        for x, y, z, turn in (
            (PROBE_M, 0, 0, 0),
            (0, PROBE_M, 0, TURN_DEG),
            (0, 0, PROBE_M, -TURN_DEG),
            (-PROBE_M / 2, -PROBE_M / 2, 0, -TURN_DEG),
            (PROBE_M / 2, -PROBE_M / 2, 0, TURN_DEG),
        ):
            if len(self.looks) > 3 and self.error_m < SURE_M:
                break
            around = np.array([start[0], start[1]])
            if len(self.looks) > 2:  # go where the object seems to be, not too far at once
                step = self.place[:2] - around
                around = around + step * min(1.0, 0.1 / max(1e-6, np.linalg.norm(step)))
            for side in (1, -1):
                self.grip.yaw = facing + side * turn
                if self._try(np.array([around[0] + side * x, around[1] + side * y, height + z])):
                    break
        self.grip.yaw = self.grip.facing
        if self.error_m > 3 * SURE_M:
            raise ToolError(
                "not_lined_up",
                f"The pictures of the camera '{self.grip.label(self.camera)}' did not show where the object is.",
            )

    # -- answers ------------------------------------------------------------- #

    def spot(self) -> np.ndarray:
        return self.place[:2]

    def shape(self) -> Shape:
        assert self.eye is not None
        import cv2

        last = self.looks[-1]
        edge = np.concatenate(
            cv2.findContours(self.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
        ).reshape(-1, 2)
        return narrow_side_of(self.eye.on_level(edge, last.position, last.rotation, float(self.place[2])))

    def beside(self) -> np.ndarray:
        self.look()
        return self.place[:2] - self.grip.tcp()[:2]

    def followed(self, start: np.ndarray, now: np.ndarray) -> float | None:
        assert self.eye is not None
        position, rotation = self.grip.pose()
        stayed = self.eye.pixel(self.place, position, rotation)
        way = self.eye.pixel(self.place + (now - start), position, rotation) - stayed
        if np.linalg.norm(way) < 0.05 * self.eye.width:
            return None
        found = self.grip.outlines(self.camera, self.grip.frame(self.camera).rgb)
        return _best([_share(np.subtract(i.centroid_px, stayed), way) for i in found])

    def place_px(self) -> tuple[np.ndarray, float]:
        assert self.eye is not None
        position, rotation = self.grip.pose()
        _, across = self.grip.directions()
        at = self.eye.pixel(position, position, rotation)
        return at, 2.2 * float(
            np.linalg.norm(self.eye.pixel(position + self.grip.gap_m * across, position, rotation) - at)
        )
