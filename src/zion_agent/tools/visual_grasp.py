"""``grip_by_sight``: pick up an object with whatever cameras there are.

SAM 3.1 outlines the object, and the pictures steer the hand above it. Cameras may stand still, sit on the
wrist or both, and need neither depth nor a known place; with depth the tool measures more and guesses less
(``tools/grip_views.py``). The gripper closes in one motion that the motor stops, while SAM 3.1 and the
vision model watch (``perception/grip_watch.py``, ``robots/closing.py``). Then the hand lifts, moves
sideways and looks whether the object came along.
"""

from __future__ import annotations

import weakref
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..cameras.base import CameraError, CameraFrame
from ..cameras.manager import CameraManager
from ..mathutil import quat_to_mat
from ..perception.base import PerceptionError, SegmentationInstance, rle_decode
from ..perception.grip_watch import GripWatch, VisionModel, close_up
from ..perception.hand_eye import (
    HandEye,
    changed_by_fingers,
    edges_kept,
    jaw_middle,
    moves_with_the_hand,
    stays_in_picture,
)
from ..perception.overlay import render_overlay
from ..perception.wrist_eye import WristEye
from ..robots.base import RobotError, RobotInterface
from ..robots.closing import FIRMNESS, close_until_held
from .base import Tool, ToolContext, ToolError, prop, tool_schema
from .grip_views import CLEAR_M, GRIP_M, PROBE_M, SURE_M, FixedView, PlacedView, View, WristView, beside_arm

HOVER_M = 0.16  # above the table while the hand learns and lines up
NEAR_M = 0.075  # the last look before going down
CLOSE_ENOUGH_M = 0.004
MAX_CORRECTIONS = 5
MAX_STEP_M = 0.12
LOOK_OPENINGS = (100.0, 70.0)
SIDEWAYS_M = 0.05
ROOM_M = 0.012  # free space the open fingers need around the object
LONG = 1.25  # longer than wide by this much: turn the hand to the narrow side
PITCHES = (135.0, 150.0, 120.0)
SAME_PLACE = 0.015  # of the picture width: fingers that stay this still in the picture move with the camera
DISAGREE_M = 0.045
FLAT_M = 0.006  # height of the fingertips when they closed on nothing higher up
BELOW_TOP_M = 0.03  # how far the fingers reach down beside an object whose height is measured
HIGHER_M = 0.012  # less than this is measuring error
DOUBTED = 0.12  # least score with which words can point at the object
SAME_THING = 0.6  # share of two outlines that overlaps when they show the same thing
ROOM_SEEN = 0.05  # of the picture width: an object nearer to the edge is easily lost in the next move
CANNOT_GO = ("ik_unreachable", "unsafe_motion")
LOST = ("object_not_seen", "hand_not_seen", "not_lined_up", "camera_unavailable", "no_depth")


@dataclass
class _Known:
    """What was learned about a camera, for as long as the program runs."""

    kind: str
    eye: HandEye | WristEye | None = None
    fingers_px: np.ndarray | None = None
    pictures: tuple[tuple[np.ndarray, np.ndarray], ...] = ()  # of a camera on the hand: where the hand was, picture


_known: weakref.WeakKeyDictionary[Any, dict[str, _Known]] = weakref.WeakKeyDictionary()


def forget_cameras(cameras: CameraManager) -> None:
    """Drop what was learned about the cameras. Call this after one was moved, turned or replaced."""
    _known.pop(cameras, None)


class Grip:
    """One call of the tool."""

    def __init__(self, ctx: ToolContext, prompt: str, camera: str, table_z: float, table_given: bool = False):
        self.ctx, self.prompt, self.table_z, self.table_given = ctx, prompt, table_z, table_given
        self.table_first_z = table_z
        self.robot = ctx.require_robot()
        if not self.robot.get_capabilities().gripper_joint:
            raise ToolError("unsupported", f"The robot '{self.robot.robot_id}' has no gripper.")
        self.cameras, self.perception = ctx.require_cameras(), ctx.require_perception()
        self.names = self._usable() if camera == "auto" else [self.cameras.resolve(camera)]
        self.model = VisionModel(getattr(ctx.services, "llm", None))
        self.base, self.facing = self._stands()
        self.pitch, self.yaw = PITCHES[0], self.facing
        self.known = _known.setdefault(self.cameras, {})
        self.opening = LOOK_OPENINGS[0]
        self.gap_m = self.robot.gripper_gap_m(100.0)
        self.views: list[View] = []
        self.colour: np.ndarray | None = None  # of the object, when it was last seen for certain
        self.near_hand = False  # another camera brought the hand to the object
        self.notes: list[str] = []

    def _usable(self) -> list[str]:
        mine = [
            c["camera_id"]
            for c in self.cameras.list_cameras()
            if c.get("enabled", True)
            and c.get("connected", True)
            and str(c.get("robot_id") or "") in ("", self.robot.robot_id)
        ]
        if not mine:
            raise ToolError("camera_unavailable", "No camera is connected to this robot.")
        return mine

    def label(self, camera: str) -> str:
        """The name by which people and models know a camera."""
        meta = self.cameras.get_meta(camera)
        return str(meta.get("alias") or meta.get("display_name") or meta.get("name") or camera)

    def note(self, text: str) -> None:
        if text not in self.notes:
            self.notes.append(text)

    def forget(self) -> None:
        """Learn the cameras that led to a miss anew. Someone may have moved them."""
        for view in self.views:
            self.known.pop(view.camera, None)

    # -- robot --------------------------------------------------------------- #

    def call(self, tool: str, **arguments: Any) -> dict[str, Any]:
        if self.robot.stop_requested:
            raise ToolError("stopped", "The grip was stopped.")
        result = self.ctx.services.registry.execute(tool, arguments, self.ctx, record=False)
        error = result.error or (result.data or {}).get("error")
        if result.ok and (result.data or {}).get("ok", True) and not error:
            return result.data
        error = error or {"code": "motion_failed", "message": (result.data or {}).get("message", "")}
        raise ToolError(error["code"], f"{tool}: {error['message']}", error.get("details"))

    def _stands(self) -> tuple[np.ndarray, float]:
        """Where the first joint of the arm turns, seen from above, and which way the arm faces with all joints at zero."""
        joints = self.robot.get_capabilities().arm_joint_names
        try:
            poses = [
                self.robot.forward_kinematics({**dict.fromkeys(joints, 0.0), joints[0]: angle}) for angle in (0.0, 40.0)
            ]
            (a, turn_a), (b, turn_b) = (
                (np.array(p["position_m"][:2], float), quat_to_mat(p["quaternion_wxyz"])) for p in poses
            )
        except (RobotError, LookupError, TypeError):
            return np.zeros(2), 0.0
        turn = (turn_b @ turn_a.T)[:2, :2]
        if abs(np.linalg.det(np.eye(2) - turn)) < 0.1:  # the first joint does not turn about the vertical
            return np.zeros(2), 0.0
        base = np.linalg.solve(np.eye(2) - turn, b - turn @ a)
        if np.linalg.norm(a - base) < 0.05:
            return base, 0.0
        return base, float(np.degrees(np.arctan2(*(a - base)[::-1])))

    def ahead(self, far: float, turn_deg: float = 0.0) -> np.ndarray:
        """The place ``far`` from the foot of the arm, turned to the left of where it faces."""
        way = np.radians(self.facing + turn_deg)
        return self.base + far * np.array([np.cos(way), np.sin(way)])

    def tcp(self) -> np.ndarray:
        return np.array(self.call("get_tcp_pose")["position_m"], float)

    def go(self, position: Any, straight: bool = True) -> np.ndarray:
        x, y, z = (float(v) for v in position)
        self.call(
            "move_linear" if straight else "move_to_pose",
            x=x,
            y=y,
            z=z,
            approach_pitch_deg=self.pitch,
            approach_yaw_deg=self.yaw,
        )
        return self.tcp()

    def reachable(self, position: Any) -> bool:
        x, y, z = (float(v) for v in position)
        found = self.ctx.services.registry.execute(
            "solve_ik",
            {"x": x, "y": y, "z": z, "approach_pitch_deg": self.pitch, "approach_yaw_deg": self.yaw},
            self.ctx,
            record=False,
        )
        return bool(found.ok and found.data.get("converged") and found.data.get("collision_free") is not False)

    def pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Place and orientation (hand to robot base) of the grip point."""
        pose = self.call("get_tcp_pose")
        return np.array(pose["position_m"], float), quat_to_mat(pose["quaternion_wxyz"])

    def directions(self) -> tuple[np.ndarray, np.ndarray]:
        """Where the gripper points, and the direction in which it closes."""
        _, rotation = self.pose()
        return rotation[:, 0], rotation[:, 1]

    def open(self) -> None:
        self.opening = LOOK_OPENINGS[0]
        self.call("set_gripper", open_percent=self.opening)

    def went(self, position: Any) -> bool:
        """Go there if the hand can. False when it cannot, and then it has not moved."""
        if not self.reachable(position):
            return False
        try:
            self.go(position, straight=False)
        except ToolError as exc:
            if exc.code not in CANNOT_GO:
                raise
            return False
        return True

    # -- eyes ---------------------------------------------------------------- #

    def frame(self, camera: str, depth: bool = False) -> CameraFrame:
        """A picture, with depth when it is wanted and the camera gives it."""
        try:
            frame = self.cameras.capture(camera, rgb=True, depth=depth, emit_event=False)
        except CameraError as exc:
            if depth:
                self.note(
                    f"The camera '{self.label(camera)}' gave no depth ({exc.message}). The grip went on without it."
                )
                return self.frame(camera)
            raise ToolError("camera_unavailable", exc.message) from exc
        if frame.rgb is None:
            raise ToolError("camera_unavailable", f"The camera '{self.label(camera)}' gave no colour picture.")
        return frame

    def outlines(self, camera: str, rgb: Any) -> list[SegmentationInstance]:
        """What SAM 3.1 takes for the object in a picture of this camera, taken where the hand is now.

        SAM goes by the shape in the picture, so a cylinder seen from above is hardly a "yellow cylinder" to it. It
        is sure of a "yellow object", but also of other things. Where it doubts the words, such a thing counts only
        when the words point at it a little too, or when it has the colour of the object seen before.
        """
        rgb = np.asarray(rgb)
        found = self.perception.segment_rgb(rgb, self.prompt, box_threshold=DOUBTED).instances
        found = self._not_the_hand(camera, rgb, found)
        sure = [i for i in found if i.score >= self.perception.cfg.box_threshold]
        words = self.prompt.split()
        if sure:
            self.colour = _colour(rgb, max(sure, key=lambda i: i.score))
        if sure or len(words) < 2 or not (found or self.colour is not None):
            return sure
        general = " ".join([*words[:-1], "object"])
        things = self._not_the_hand(camera, rgb, self.perception.segment_rgb(rgb, general).instances)
        for one in sorted(found, key=lambda i: -i.score):
            if any(_same_place(one, thing) for thing in things):
                self.colour = _colour(rgb, one)
                things = [one]
                break
        else:
            things = [t for t in things if self.colour is not None and _same_colour(_colour(rgb, t), self.colour)]
        if things:
            self.note(f"SAM was not sure about '{self.prompt}', so it was also asked for '{general}'.")
        return things

    def _not_the_hand(
        self, camera: str, rgb: np.ndarray, found: list[SegmentationInstance]
    ) -> list[SegmentationInstance]:
        """Leave out parts of the robot: they stay where they are in a picture that moves with the hand."""
        known = self.known.get(camera)
        if not found or known is None or not known.pictures:
            return found
        here = self.tcp()
        other = max(known.pictures, key=lambda p: float(np.linalg.norm(p[0] - here)))[1]
        return [i for i in found if not stays_in_picture(rle_decode(i.mask_rle), rgb, other)]

    def masks(self, camera: str, rgb: Any) -> list[np.ndarray]:
        return [rle_decode(i.mask_rle) for i in self.outlines(camera, rgb)]

    def find(self, camera: str, rgb: Any, near_px: Any = None) -> np.ndarray:
        """Outline of the object to grip. ``near_px`` is where it must be, when that is known."""
        found = self.outlines(camera, rgb)
        if not found:
            raise ToolError("object_not_seen", f"SAM does not see '{self.prompt}'. Use other words or another camera.")
        if near_px is not None:
            return rle_decode(min(found, key=lambda i: np.linalg.norm(np.subtract(i.centroid_px, near_px))).mask_rle)
        best = max(found, key=lambda i: i.score)
        if len(found) > 1:
            numbers = {str(i.id): i for i in found}
            picked = self.model.pick("which", self.prompt, render_overlay(rgb, found), tuple(numbers))
            best = numbers.get(picked or "", best)
            by = "the vision model chose one" if picked else "the one with the best score was taken"
            self.note(f"{len(found)} objects match '{self.prompt}'; {by}. Use more exact words if it is wrong.")
        return rle_decode(best.mask_rle)

    def wiggle(self, cameras: list[str]) -> dict[str, np.ndarray | None]:
        """Pixels of the fingers in each camera, found by moving them."""
        before = {c: np.array(self.frame(c).rgb) for c in cameras}
        self.opening = LOOK_OPENINGS[1] if self.opening == LOOK_OPENINGS[0] else LOOK_OPENINGS[0]
        self.call("set_gripper", open_percent=self.opening)
        return {c: changed_by_fingers(rgb, np.array(self.frame(c).rgb)) for c, rgb in before.items()}

    def measured_height(self, top_z: float, foot_z: float | None, camera: str) -> None:
        """Grip higher when depth shows that the object is tall or stands on something."""
        level = max(top_z - BELOW_TOP_M - GRIP_M, -1.0 if foot_z is None else foot_z)
        if self.table_given or not self.table_z + HIGHER_M < level < self.table_z + 0.3:
            return
        self.note(
            f"'{self.label(camera)}' measured {(top_z - self.table_z) * 100:.0f} cm from the table to the top of the object."
        )
        self.table_z = level

    # -- getting to know the cameras ------------------------------------------ #

    def meet(self) -> None:
        """Find out which cameras stand still and which move with the hand, by moving the hand."""
        new = [c for c in self.names if c not in self.known]
        if not new:
            return
        start = self.tcp()
        frames, fingers = {c: self.frame(c) for c in new}, self.wiggle(new)
        there = self.go(start + (*self.ahead(PROBE_M) - self.base, 0), straight=False)
        after, moved = {c: self.frame(c) for c in new}, self.wiggle(new)
        kept = {c: edges_kept(np.array(frames[c].rgb), np.array(after[c].rgb)) for c in new}
        doubted = [c for c in new if 0.35 < kept[c] < 0.65 and not after[c].camera_pose]
        if doubted:  # long lines, such as the grain of wood, look the same after a move along them
            self.go(start + (*self.ahead(PROBE_M, 90.0) - self.base, 0), straight=False)
            for c in doubted:
                kept[c] = min(kept[c], edges_kept(np.array(frames[c].rgb), np.array(self.frame(c).rgb)))
        for c in new:
            before, now, a, b = frames[c], after[c], fingers[c], moved[c]
            still = None
            if a is not None and b is not None:
                still = bool(np.linalg.norm(a.mean(axis=0) - b.mean(axis=0)) < SAME_PLACE * before.width)
            if now.camera_pose and before.camera_pose:
                shift = np.subtract(now.camera_pose["position_m"], before.camera_pose["position_m"])
                rides = bool(np.linalg.norm(shift) > PROBE_M / 2)
            else:
                rides = moves_with_the_hand(kept[c], still)
            # What moves in the picture of a camera on the hand is not the fingers but their shadow.
            seen = a if rides and still else None
            tip = None if seen is None else _tip(seen, (float(before.width), float(before.height)))
            pictures = ((start, np.array(before.rgb)), (there, np.array(now.rgb))) if rides else ()
            self.known[c] = _Known("wrist" if rides else "fixed", fingers_px=tip, pictures=pictures)
        self.go(start, straight=False)

    def fixed_views(self) -> Iterator[FixedView | PlacedView]:
        """The cameras that stand still, those that measure depth first. The rest learns only when it is needed."""
        plain = []
        for c in [c for c in self.names if c in self.known and self.known[c].kind == "fixed"]:
            frame = self.frame(c, depth=True)
            if frame.depth is not None and frame.camera_pose and frame.intrinsics:
                yield PlacedView(self, c, frame)
            plain.append(c)
        new = [c for c in plain if self.known[c].eye is None]
        if new:
            self._learn_fixed(new)
        eyes = [(c, self.known[c].eye) for c in plain if c in self.known]
        views = [FixedView(self, c, eye) for c, eye in eyes if isinstance(eye, HandEye)]
        views.sort(key=lambda v: -float(np.linalg.svd(v.eye.jacobian[:, :2])[1][1]))  # what shows both directions best
        yield from views

    def _learn_fixed(self, cameras: list[str]) -> None:
        """Learn from three short moves how the hand moves in these pictures."""
        start = self.tcp()
        positions, seen = [start], [self.wiggle(cameras)]
        forward, left = self.ahead(PROBE_M) - self.base, self.ahead(PROBE_M, 90.0) - self.base
        for step in ((*forward, 0), (*left, 0), (0, 0, PROBE_M)):
            positions.append(self.go(start + step, straight=False))
            seen.append(self.wiggle(cameras))
        self.go(start, straight=False)
        for c in cameras:
            points = [s[c] for s in seen]
            try:
                if any(p is None for p in points):
                    raise ValueError("The fingers were not seen each time.")
                self.known[c].eye = HandEye(positions, [p.mean(axis=0) for p in points if p is not None])
            except ValueError as exc:
                self.known.pop(c)
                self.note(f"The camera '{self.label(c)}' could not be used: {exc}")

    def locate(self) -> None:
        """Find the object with every camera that can, and put the camera to steer by first."""
        self.views, self.near_hand, self.table_z = [], False, self.table_first_z
        self.rise()
        self.meet()
        lost: ToolError | None = None
        doubted: View | None = None
        for view in self.fixed_views():
            try:
                view.look()
                if self._in_reach(view.spot()):
                    self.views = [view]
                    break
                doubted = doubted or view  # a slanting view can be far off, so another one is asked first
            except ToolError as exc:
                if exc.code not in LOST:
                    raise
                lost = self._without(view.camera, exc)
        if not self.views and doubted is not None:
            self.views = [doubted]
        for camera in [c for c in self.names if c in self.known and self.known[c].kind == "wrist"]:
            known = self.known[camera]
            wrist = WristView(self, camera, known.eye if isinstance(known.eye, WristEye) else None, known.fingers_px)
            try:
                if self.views:
                    for _ in range(2):  # from nearer, a fixed camera tells the place more exactly
                        self.near_hand = self.went((*self.views[0].spot(), self.table_z + HOVER_M))
                else:
                    self.search(camera)
                if wrist.eye is not None and wrist.eye.learned:
                    wrist.look()
                else:
                    wrist.learn()
            except ToolError as exc:
                if exc.code not in LOST:
                    raise
                lost = self._without(camera, exc)
                self.yaw = self.facing
                continue
            if self.views and not self._agree(self.views[0], wrist):
                self.note(
                    f"'{self.label(camera)}' and '{self.label(self.views[0].camera)}' disagree about where the object is. The second led."
                )
                continue
            self.views.insert(0 if wrist.error_m < SURE_M else len(self.views), wrist)
            break
        if not self.views:
            raise lost or ToolError(
                "hand_not_seen",
                "No camera could be used. Point one at the table in front of the robot.",
            )

    def _in_reach(self, spot: np.ndarray) -> bool:
        """Whether the hand can get above a place in any way."""
        found = False
        for turn in (0.0, -45.0, 45.0):
            for self.pitch in PITCHES:
                self.yaw = self.facing + turn
                found = found or self.reachable((*spot, self.table_z + HOVER_M))
        self.yaw, self.pitch = self.facing, PITCHES[0]
        return found

    def _agree(self, fixed: View, wrist: WristView) -> bool:
        """Whether both cameras mean the same object, judged from above it, where a fixed camera is most exact."""
        self.went((*wrist.spot(), self.table_z + HOVER_M))
        try:
            return bool(np.linalg.norm(fixed.spot() - wrist.spot()) < DISAGREE_M)
        except ToolError as exc:
            if exc.code not in LOST:
                raise
            return True  # the fixed camera does not see the hand here, so nothing speaks against the wrist camera

    def _without(self, camera: str, exc: ToolError) -> ToolError:
        if len(self.names) > 1:
            self.note(f"The camera '{self.label(camera)}' was left out: {exc.message}")
        return exc

    def search(self, camera: str) -> None:
        """Move the hand until the camera on it sees the object, away from the edge of the picture if possible."""
        here = self.tcp()
        around = _half_turn(float(np.degrees(np.arctan2(*(here[:2] - self.base)[::-1]))) - self.facing)
        seen = self._room(camera)
        best = None if seen is None else (seen, here, self.yaw, self.pitch)
        rings = ((0.24, 0.28, 135.0), (0.20, 0.22, 120.0), (0.24, 0.34, 150.0))
        left = [(ring, turn) for ring in range(3) for turn in (0.0, -25.0, 25.0, -50.0, 50.0)]
        more = 3  # looks for a better picture, once the object was seen
        while left and more and (best is None or best[0] < ROOM_SEEN):
            ring, turn = left.pop(min(range(len(left)), key=lambda i: (left[i][0], abs(left[i][1] - around))))
            height, radius, self.pitch = rings[ring]
            self.yaw = self.facing + turn
            place = np.array([*self.ahead(radius, turn), self.table_z + height])
            if not self.went(place):
                continue
            more -= best is not None
            seen = self._room(camera)
            if seen is not None and (best is None or seen > best[0]):
                best, around = (seen, place, self.yaw, self.pitch), turn
        if best is None:
            self.pitch = PITCHES[0]
            self.yaw = self.facing
            raise ToolError(
                "object_not_seen", f"The camera on the wrist did not see '{self.prompt}' from any place it looked from."
            )
        _, place, self.yaw, self.pitch = best
        if np.linalg.norm(self.tcp() - place) > 0.01:
            self.go(place, straight=False)

    def _room(self, camera: str) -> float | None:
        """Share of the picture between the object and the nearest edge, or None when it is not seen."""
        found = self.outlines(camera, self.frame(camera).rgb)
        if not found:
            return None
        ys, xs = np.nonzero(rle_decode(max(found, key=lambda i: i.score).mask_rle))
        height, width = found[0].mask_rle["size"]
        return float(min(xs.min(), width - 1 - xs.max(), ys.min(), height - 1 - ys.max())) / width

    # -- steps --------------------------------------------------------------- #

    def step_aside(self, spot: np.ndarray | None) -> bool:
        """Swing the arm to the side, away from ``spot``. False when it cannot."""
        here = self.tcp()
        places = []
        for degrees in (-45.0, 45.0, -70.0, 70.0):
            c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
            x, y = here[:2] - self.base
            places.append(self.base + (c * x - s * y, s * x + c * y))
        if spot is not None:
            places.sort(key=lambda p: -min(beside_arm(spot - self.base, p - self.base), 2 * CLEAR_M))
        for place in places:
            if self.went((*place, here[2])):
                return True
        return False

    def rise(self) -> np.ndarray:
        """Bring the hand to the height for looking, above where it is or straight ahead of the arm."""
        self.open()
        here = self.tcp()
        height = self.table_z + HOVER_M
        places = [(here[0], here[1], height)]
        places += [(*self.ahead(far), height) for far in (0.30, 0.40, 0.22)]
        for place in places:
            if self.went(place):
                return self.tcp()
        raise ToolError(
            "ik_unreachable",
            "The hand cannot get above the table from here. Move it above the object with move_to_pose first.",
        )

    def line_up(self, height: float) -> float:
        """Move level until the hand would come down on the object. Returns the error left, in metres."""
        while True:
            view = self.views[0]
            try:
                return self._line_up(view, height)
            except ToolError as exc:
                if exc.code not in LOST:
                    raise
                if exc.code == "not_lined_up":
                    self.known.pop(view.camera, None)
                self._without(view.camera, exc)
                self.views.pop(0)
                if not self.views:
                    raise

    def _line_up(self, view: View, height: float) -> float:
        errors: list[float] = []
        while True:
            move = view.beside()
            errors.append(float(np.linalg.norm(move)))
            if errors[-1] <= CLOSE_ENOUGH_M or len(errors) > MAX_CORRECTIONS:
                break
            if len(errors) > 2 and errors[-1] > errors[-3]:
                break
            move = move * min(1.0, MAX_STEP_M / errors[-1])
            here = self.tcp()
            self.go((here[0] + move[0], here[1] + move[1], height), straight=height <= self.table_z + NEAR_M)
        if errors[-1] > 3 * CLOSE_ENOUGH_M:
            raise ToolError(
                "not_lined_up",
                f"The hand stayed about {errors[-1] * 100:.0f} cm beside the object in the picture. Was the camera "
                "moved, or is the hand hidden? Try again: the hand learns the camera anew.",
            )
        return errors[-1]

    def ways_to_grip(self) -> list[tuple[float, float]]:
        """Directions (yaw, pitch) from which the hand reaches the object, the best first."""
        view = self.views[0]
        width, length, direction = view.shape()
        room = self.gap_m - ROOM_M
        for other in self.views[1:]:
            if width > room:  # a picture from the side makes flat things look wider
                width, length, direction = min((width, length, direction), other.shape())
        if width > room:
            raise ToolError(
                "too_wide",
                f"'{self.prompt}' is about {width * 100:.0f} cm wide. The open gripper takes at most "
                f"{room * 100:.0f} cm.",
            )
        side = direction - 90.0  # the fingers close 90 degrees to the left of where the hand points
        # All as turns from where the arm faces, within a quarter turn: the fingers can swap sides.
        yaws = [(side - self.facing + 90.0) % 180.0 - 90.0]
        if length <= room:
            yaws.append(yaws[0] - 90.0 if yaws[0] > 0 else yaws[0] + 90.0)
            if length <= LONG * width:
                yaws.sort(key=abs)
            yaws.append(0.0)  # across the corners of a turned box it slips, so only when nothing else is in reach
        there = view.spot()
        ways = []
        for yaw in (self.facing + turn for turn in yaws):
            for pitch in PITCHES:
                self.yaw, self.pitch = yaw, pitch
                if all(self.reachable((*there, self.table_z + h)) for h in (HOVER_M, GRIP_M)):
                    ways.append((yaw, pitch))
        self.yaw, self.pitch = self.facing, PITCHES[0]
        if not ways:
            raise ToolError("ik_unreachable", f"The gripper cannot reach down to '{self.prompt}' where it is.")
        return ways

    def approach(self) -> float:
        """Turn, line up and go down around the object. Returns how far beside it the hand was at the last look."""
        self.go((*self.views[0].spot(), self.table_z + HOVER_M), straight=False)
        self.line_up(self.table_z + HOVER_M)
        for last in (False, True):
            here = self.tcp()
            self.open()
            self.go((here[0], here[1], self.table_z + (GRIP_M if last else NEAR_M)))
            if not last:
                beside = self.line_up(self.table_z + NEAR_M)
        for view in self.views:
            if isinstance(view, WristView) and view.eye is not None and view.error_m < SURE_M:
                view.eye.keep()
                self.known[view.camera].eye = view.eye
        return beside

    def lower(self) -> bool:
        """Open again and come down once more, now to the table. False when the hand cannot."""
        x, y, _ = self.tcp()
        self.open()
        if not self.reachable((x, y, self.table_z + FLAT_M)):
            return False
        for height in (NEAR_M, FLAT_M):  # from above, because very short moves end early
            self.go((x, y, self.table_z + height))
        return True

    def close(self, firmness: str) -> dict[str, Any]:
        view = self.views[0]
        middle, size = view.place_px()

        def outline(rgb: np.ndarray) -> np.ndarray | None:
            found = self.outlines(view.camera, rgb)
            near = min(found, key=lambda i: np.linalg.norm(np.subtract(i.centroid_px, middle)), default=None)
            return None if near is None else rle_decode(near.mask_rle)

        def picture() -> np.ndarray:
            return np.array(self.frame(view.camera).rgb)

        with GripWatch(self.model, self.prompt, picture, outline, middle, size) as watch:
            closed = close_until_held(self.robot, FIRMNESS[firmness], watch.verdict)
        return {**closed, "vision_model": watch.summary()}

    def came_along(self, lift_m: float) -> dict[str, Any]:
        """Lift, move sideways and look with every camera whether the object moved like the hand."""
        start = self.tcp()
        forward, left = (self.ahead(SIDEWAYS_M, turn) - self.base for turn in (0.0, 90.0))
        side = -left if (start[:2] - self.base) @ left > 0 else left  # towards the middle, where there is room
        now = self.go(start + (0, 0, lift_m))
        for move in (side, -side, forward, -forward):
            try:
                now = self.go(now + (*move, 0))
                break
            except ToolError as exc:
                if exc.code not in CANNOT_GO:
                    raise
        shares, said = [], None
        for view in self.views:
            try:
                share = view.followed(start, now)
            except ToolError as exc:
                self._without(view.camera, exc)
                continue
            if share is not None:
                shares.append(share)
        if len({s > 0.5 for s in shares}) > 1:
            self.note("The cameras disagree about whether the object came along.")
            shares = []
        if self.model.available:
            view = self.views[0]
            middle, size = view.place_px()
            if isinstance(view, FixedView):
                middle = middle + view.eye.pixels(now - start)
            part = close_up(np.array(self.frame(view.camera).rgb), middle, size)
            said = self.model.pick("held", self.prompt, part, ("YES", "NO"))
        return {
            "sam_followed": round(float(np.mean(shares)), 2) if shares else None,
            "vision_model_says_held": None if said is None else said == "YES",
        }


def _colour(rgb: np.ndarray, thing: SegmentationInstance) -> np.ndarray:
    return np.median(rgb[rle_decode(thing.mask_rle).astype(bool)], axis=0).astype(float) + 1.0


def _same_colour(one: np.ndarray, other: np.ndarray) -> bool:
    """Whether two colours are the same in light and in shadow."""
    light, dark = max(one.sum(), other.sum()), min(one.sum(), other.sum())
    return bool(np.linalg.norm(one / one.sum() - other / other.sum()) < 0.2 and light < 2.5 * dark)


def _same_place(one: SegmentationInstance, other: SegmentationInstance) -> bool:
    a, b = rle_decode(one.mask_rle).astype(bool), rle_decode(other.mask_rle).astype(bool)
    return bool(np.sum(a & b) > SAME_THING * np.sum(a | b))


def _half_turn(degrees: float) -> float:
    return (degrees + 180.0) % 360.0 - 180.0


def _tip(points: np.ndarray, size: tuple[float, float]) -> np.ndarray:
    """Roughly where fingers end that reach into the picture from its edge."""
    middle = points.mean(axis=0)
    inwards = np.array(size) / 2 - middle
    if np.linalg.norm(inwards) < 0.05 * size[0]:
        return middle
    return jaw_middle(points, inwards, np.array([-inwards[1], inwards[0]]))


def _judge(closed: dict[str, Any], look: dict[str, Any], opening: float | None) -> bool | None:
    """Held, not held, or None when nothing shows it. What SAM measured counts more than an opinion."""
    if opening is not None and opening <= 1.5:
        return False
    if look["sam_followed"] is not None:
        return bool(look["sam_followed"] > 0.5)
    return look["vision_model_says_held"]


def _grip_by_sight(
    ctx: ToolContext,
    object_prompt: str,
    camera: str = "auto",
    firmness: str = "normal",
    lift_m: float = 0.06,
    attempts: int = 2,
    surface_z_m: float | None = None,
) -> dict[str, Any]:
    robot = ctx.require_robot()
    if not robot.get_capabilities().supports_ik:
        raise ToolError(
            "unsupported",
            f"{robot.name} cannot turn its hand, so grip_by_sight cannot work with it. Find the object with "
            "localize_object, open the gripper, go above it with move_to_pose, go down with move_linear and close with "
            "grasp_object.",
        )
    config = ctx.services.config
    table = float(config.perception.table_height_m if surface_z_m is None else surface_z_m)
    try:
        grip = Grip(ctx, object_prompt, camera, table, table_given=surface_z_m is not None)
        tried = []
        for number in range(1, attempts + 1):
            try:
                outcome = _attempt(grip, firmness, lift_m)
            except ToolError as exc:
                if exc.code != "not_lined_up" or number == attempts:
                    raise
                tried.append("not_lined_up")
                continue
            tried.append(outcome["state"])
            if outcome["held"] is not False or number == attempts:
                break
            grip.forget()
            grip.open()
    except RobotError as exc:
        raise ToolError(exc.code, exc.message, exc.details) from exc
    except (CameraError, PerceptionError) as exc:
        raise ToolError(exc.code, exc.message) from exc
    held = outcome["held"]
    message = {
        True: f"'{object_prompt}' is held: it moved with the hand.",
        False: f"'{object_prompt}' is not held after {len(tried)} attempts. Look at the picture before trying again.",
        None: f"The gripper closed on something, but the picture does not show whether '{object_prompt}' is held. "
        "Look from another camera.",
    }[held]
    used = [{"camera": grip.label(v.camera), "mount": v.kind, "depth": _depth_used(v)} for v in grip.views]
    result = {
        "ok": held is not False,
        **outcome,
        "cameras": used,
        "attempts": tried,
        "notes": grip.notes,
        "message": message,
    }
    ctx.emit("robot.grasp", {"robot_id": grip.robot.robot_id, **result}, source="control")
    return result


def _depth_used(view: View) -> bool:
    return isinstance(view, PlacedView) or (
        isinstance(view, WristView) and any(p.distance_m is not None for p in view.looks)
    )


def _width(robot: RobotInterface, opening: float | None) -> float | None:
    """How wide the held object is, when the gripper knows its own opening in metres."""
    if opening is None:
        return None
    try:
        return round(robot.gripper_gap_m(opening), 3)
    except RobotError:
        return None


def _attempt(grip: Grip, firmness: str, lift_m: float) -> dict[str, Any]:
    grip.pitch, grip.yaw = PITCHES[0], grip.facing
    grip.locate()
    ways = grip.ways_to_grip()
    for grip.yaw, grip.pitch in ways:
        try:
            beside = grip.approach()
            break
        except ToolError as exc:
            if exc.code not in CANNOT_GO or (grip.yaw, grip.pitch) == ways[-1]:
                raise
            grip.pitch, grip.yaw = PITCHES[0], grip.facing
            grip.rise()
    closed = grip.close(firmness)
    if closed["state"] == "empty" and grip.lower():  # the fingers may have closed above something flat
        closed = grip.close(firmness)
    outcome = {
        **closed,
        "width_m": None,
        "lined_up_within_m": round(beside, 3),
        "sam_followed": None,
        "vision_model_says_held": None,
        "held": False,
    }
    if closed["state"] == "held":
        look = grip.came_along(lift_m)
        state = grip.robot.get_state()
        measured = grip.robot.get_capabilities().gripper_joint not in state.extra.get("unmeasured_joints", ())
        opening = float(state.gripper_open_percent) if measured else None
        # Not the opening at the first touch: when the hand is a little to one side, one finger touches early.
        outcome.update(look, held=_judge(closed, look, opening), width_m=_width(grip.robot, opening))
    return outcome


def visual_grasp_tools() -> list[Tool]:
    """Build the tool that grips by sight."""
    return [
        Tool(
            name="grip_by_sight",
            category="control",
            destructive=True,
            description=(
                "Pick up an object in one call with the cameras there are: fixed, on the wrist or both. Needs no "
                "depth and no camera position, and uses depth when a camera has it. SAM finds object_prompt, the "
                "pictures steer the open gripper above it, and the gripper closes in one motion that stops by itself "
                "when the fingers hold something. Then it lifts and looks whether the object came along: 'held' is "
                "true, false, or null when no picture shows it. A fixed camera must see the fingers."
            ),
            input_schema=tool_schema(
                {
                    "object_prompt": prop("string", "What to pick up, e.g. 'red cube'.", minLength=1, maxLength=200),
                    "camera": prop("string", "One camera to use. auto uses all that help.", default="auto"),
                    "firmness": prop(
                        "string",
                        "How hard to hold: soft for things that bend or break, firm for heavy or smooth things.",
                        enum=list(FIRMNESS),
                        default="normal",
                    ),
                    "lift_m": prop("number", "How far to lift, in metres.", minimum=0.03, maximum=0.15, default=0.06),
                    "attempts": prop("integer", "How often to try.", minimum=1, maximum=4, default=2),
                    "surface_z_m": prop(
                        "number",
                        "Height of what the object stands on, over the robot base. Default is the table.",
                        minimum=-1.0,
                        maximum=2.0,
                    ),
                },
                required=["object_prompt"],
            ),
            handler=_grip_by_sight,
            side_effects="Moves the arm and the gripper, and lifts the object.",
            returns="held, state (held/empty/missed), stopped_by (motor/picture/end), grip_force_n, width_m, "
            "sam_followed (1 = moved with the hand, 0 = stayed), vision_model_says_held, vision_model, "
            "cameras, attempts, message",
            timeout_s=180.0,
        )
    ]
