"""``grip_by_sight``: pick up an object with one colour camera, without depth or a known camera place.

SAM 3.1 outlines the object. The pictures steer the hand above it (``perception/hand_eye.py``). The gripper
closes in one motion that the motor stops, while SAM 3.1 and the vision model watch
(``perception/grip_watch.py``, ``robots/closing.py``). Then the hand lifts, moves sideways and looks whether
the object came along.
"""

from __future__ import annotations

import weakref
from typing import Any

import numpy as np

from ..cameras.base import CameraError
from ..perception.base import PerceptionError, SegmentationInstance, rle_decode
from ..perception.grip_watch import GripWatch, VisionModel, close_up
from ..perception.hand_eye import HandEye, changed_by_fingers, jaw_middle, narrow_side
from ..perception.overlay import render_overlay
from ..robots.base import RobotError
from ..robots.closing import FIRMNESS, close_until_held
from .base import Tool, ToolContext, ToolError, prop, tool_schema

HOVER_M = 0.16  # above the table while the hand learns and lines up
NEAR_M = 0.075  # the last look before going down
GRIP_M = 0.014  # height of the fingertips above the table
PROBE_M = 0.05
CLOSE_ENOUGH_M = 0.004
MAX_CORRECTIONS = 5
MAX_STEP_M = 0.12
LOOK_OPENINGS = (100.0, 70.0)
SIDEWAYS_M = 0.05
ROOM_M = 0.012  # free space the open fingers need around the object
# The picture is learned above the table, where a centimetre looks larger, so widths come out too small.
WIDTH_SEEN = 0.8
LONG = 1.25  # longer than wide by this much: turn the hand to the narrow side
CLEAR_M = 0.09  # an object nearer than this to the hand or the forearm may be hidden by it
PITCHES = (135.0, 150.0, 120.0)

_known: weakref.WeakKeyDictionary[Any, dict[str, HandEye]] = weakref.WeakKeyDictionary()


class _Grip:
    """One call of the tool."""

    def __init__(self, ctx: ToolContext, prompt: str, camera: str, table_z: float):
        self.ctx, self.prompt, self.table_z = ctx, prompt, table_z
        self.robot = ctx.require_robot()
        self.cameras, self.perception = ctx.require_cameras(), ctx.require_perception()
        self.camera = self.cameras.resolve(camera)
        self.model = VisionModel(getattr(ctx.services, "llm", None))
        self.pitch, self.yaw = PITCHES[0], 0.0
        self.eye: HandEye | None = _known.setdefault(self.cameras, {}).get(self.camera)
        self.opening = LOOK_OPENINGS[0]
        self.notes: list[str] = []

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

    def open(self) -> None:
        self.opening = LOOK_OPENINGS[0]
        self.call("set_gripper", open_percent=self.opening)

    # -- eyes ---------------------------------------------------------------- #

    def picture(self) -> np.ndarray:
        frame = self.cameras.capture(self.camera, rgb=True, depth=False, emit_event=False)
        try:
            if frame.rgb is None:
                raise ToolError("camera_unavailable", "The camera gave no colour picture.")
            return np.array(frame.rgb)
        finally:
            frame.release()

    def outlines(self, rgb: np.ndarray) -> list[SegmentationInstance]:
        return self.perception.segment_rgb(rgb, self.prompt).instances

    def find(self) -> np.ndarray:
        """Outline of the object to grip."""
        rgb = self.picture()
        found = self.outlines(rgb)
        if not found:
            raise ToolError("object_not_seen", f"SAM does not see '{self.prompt}'. Use other words or another camera.")
        best = max(found, key=lambda i: i.score)
        if len(found) > 1:
            numbers = {str(i.id): i for i in found}
            picked = self.model.pick("which", self.prompt, render_overlay(rgb, found), tuple(numbers))
            best = numbers.get(picked or "", best)
            by = "the vision model chose one" if picked else "the one with the best score was taken"
            self.notes.append(f"{len(found)} objects match '{self.prompt}'; {by}. Use more exact words if it is wrong.")
        return rle_decode(best.mask_rle)

    def fingers(self) -> np.ndarray:
        """Pixels of the fingers, found by moving them."""
        before = self.picture()
        self.opening = LOOK_OPENINGS[1] if self.opening == LOOK_OPENINGS[0] else LOOK_OPENINGS[0]
        self.call("set_gripper", open_percent=self.opening)
        points = changed_by_fingers(before, self.picture())
        if points is None:
            raise ToolError(
                "hand_not_seen",
                "The camera does not see the fingers move. Move the gripper to the middle of the picture, or use "
                "another camera.",
            )
        return points

    def hand(self) -> np.ndarray:
        """Pixel between the fingertips."""
        assert self.eye is not None
        yaw, pitch = np.radians([self.yaw, self.pitch])
        forward = (np.sin(pitch) * np.cos(yaw), np.sin(pitch) * np.sin(yaw), np.cos(pitch))
        across = (-np.sin(yaw), np.cos(yaw), 0.0)
        return jaw_middle(self.fingers(), self.eye.pixels(forward), self.eye.pixels(across))

    def learn(self) -> None:
        """Learn from three short moves how the hand moves in the picture."""
        start = self.tcp()
        positions, seen = [start], [self.fingers().mean(axis=0)]
        for step in ((PROBE_M, 0, 0), (0, PROBE_M, 0), (0, 0, PROBE_M)):
            positions.append(self.go(start + step))
            seen.append(self.fingers().mean(axis=0))
        self.go(start)
        try:
            self.eye = HandEye(positions, seen)
        except ValueError as exc:
            raise ToolError("hand_not_seen", f"{exc} Use a camera that sees the hand from above or the side.") from exc
        _known[self.cameras][self.camera] = self.eye

    # -- steps --------------------------------------------------------------- #

    def look(self) -> tuple[np.ndarray, np.ndarray]:
        """Outline of the object and its middle, seen past the arm."""
        assert self.eye is not None
        for last in (False, True):
            try:
                mask = self.find()
            except ToolError:
                if last:
                    raise
                self.step_aside(None)
                continue
            ys, xs = np.nonzero(mask)
            target = np.array([xs.mean(), ys.mean()])
            if last:
                break
            here = self.tcp()
            spot = here[:2] + self.eye.level_move(target - self.hand() - self.eye.pixels((0, 0, -HOVER_M)))
            if _beside_arm(spot, here[:2]) > CLEAR_M or not self.step_aside(spot):
                break
        return mask, target

    def step_aside(self, spot: np.ndarray | None) -> bool:
        """Swing the arm to the side, away from ``spot``. False when it cannot."""
        here = self.tcp()
        places = []
        for degrees in (-45.0, 45.0, -70.0, 70.0):
            c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
            places.append(np.array([c * here[0] - s * here[1], s * here[0] + c * here[1]]))
        if spot is not None:
            places.sort(key=lambda p: -min(_beside_arm(spot, p), 2 * CLEAR_M))
        for place in places:
            if self.reachable((*place, here[2])):
                self.go((*place, here[2]), straight=False)
                return True
        return False

    def rise(self) -> np.ndarray:
        """Bring the hand to the height for looking, above where it is or above the middle of the workspace."""
        self.open()
        here = self.tcp()
        height = self.table_z + HOVER_M
        places = [(here[0], here[1], height)]
        reach = self.robot.get_capabilities().workspace or {}
        if all(isinstance(reach.get(k), (list, tuple)) for k in ("x", "y")):
            places.append((float(np.mean(reach["x"])), float(np.mean(reach["y"])), height))
        places.append((0.30, 0.0, height))
        for place in places:
            if self.reachable(place):
                return self.go(place, straight=False)
        raise ToolError("ik_unreachable", "The hand cannot get above the table here. Move it there first.")

    def line_up(self, target_px: np.ndarray, height: float) -> float:
        """Move level until the hand would come down on ``target_px``. Returns the error left, in metres."""
        assert self.eye is not None
        before: tuple[np.ndarray, np.ndarray] | None = None
        errors: list[float] = []
        for _ in range(MAX_CORRECTIONS + 1):
            here, seen = self.tcp(), self.hand()
            if before is not None:
                self.eye.learn(here - before[0], seen - before[1])
            down = np.array([0.0, 0.0, self.table_z + GRIP_M - here[2]])
            move = self.eye.level_move(target_px - seen - self.eye.pixels(down))
            errors.append(float(np.linalg.norm(move)))
            if errors[-1] <= CLOSE_ENOUGH_M or len(errors) > MAX_CORRECTIONS:
                break
            if len(errors) > 2 and errors[-1] > errors[-3]:
                break
            move *= min(1.0, MAX_STEP_M / errors[-1])
            before = here, seen
            self.go((here[0] + move[0], here[1] + move[1], height), straight=height <= self.table_z + NEAR_M)
        if errors[-1] > 3 * CLOSE_ENOUGH_M:
            _known[self.cameras].pop(self.camera, None)
            self.eye = None
            raise ToolError(
                "not_lined_up",
                f"The hand stayed about {errors[-1] * 100:.0f} cm beside the object in the picture. Was the camera "
                "moved, or is the hand hidden? Try again: the hand learns the camera anew.",
            )
        return errors[-1]

    def ways_to_grip(self, mask: np.ndarray, target_px: np.ndarray) -> list[tuple[float, float]]:
        """Directions (yaw, pitch) from which the hand reaches the object, the best first."""
        assert self.eye is not None
        width, length, direction = narrow_side(mask, self.eye)
        room = self.robot.gripper_gap_m(100.0) - ROOM_M
        if width > WIDTH_SEEN * room:
            raise ToolError(
                "too_wide",
                f"'{self.prompt}' is about {width / WIDTH_SEEN * 100:.0f} cm wide. The open gripper takes at most "
                f"{room * 100:.0f} cm.",
            )
        side = direction - 90.0  # the fingers close 90 degrees to the left of where the hand points
        yaws = [side + 180.0 if side < -90.0 else side]
        if length <= WIDTH_SEEN * room:
            yaws += [yaws[0] - 90.0 if yaws[0] > 0 else yaws[0] + 90.0, 0.0]
            if length <= LONG * width:
                yaws.sort(key=abs)
        here = self.tcp()
        down = self.eye.pixels((0.0, 0.0, self.table_z + GRIP_M - here[2]))
        there = here[:2] + self.eye.level_move(target_px - self.hand() - down)
        ways = []
        for yaw in yaws:
            for pitch in PITCHES:
                self.yaw, self.pitch = yaw, pitch
                if all(self.reachable((*there, self.table_z + h)) for h in (HOVER_M, GRIP_M)):
                    ways.append((yaw, pitch))
        self.yaw, self.pitch = 0.0, PITCHES[0]
        if not ways:
            raise ToolError("ik_unreachable", f"The gripper cannot reach down to '{self.prompt}' where it is.")
        return ways

    def approach(self, target_px: np.ndarray) -> float:
        """Turn, line up and go down around the object. Returns how far beside it the hand was at the last look."""
        assert self.eye is not None
        here = self.tcp()
        self.go((here[0], here[1], self.table_z + HOVER_M), straight=False)
        self.line_up(target_px, self.table_z + HOVER_M)
        here, seen = self.tcp(), self.hand()
        self.open()
        low = self.go((here[0], here[1], self.table_z + NEAR_M))
        self.eye.learn(low - here, self.hand() - seen)  # going down moves the hand in the picture too
        beside = self.line_up(target_px, self.table_z + NEAR_M)
        here = self.tcp()
        self.open()
        self.go((here[0], here[1], self.table_z + GRIP_M))
        return beside

    def close(self, firmness: str, target_px: np.ndarray) -> dict[str, Any]:
        assert self.eye is not None
        size = 2.2 * float(np.linalg.norm(self.eye.pixels((0.0, self.robot.gripper_gap_m(100.0), 0.0))))

        def outline(rgb: np.ndarray) -> np.ndarray | None:
            found = self.outlines(rgb)
            near = min(found, key=lambda i: np.linalg.norm(np.subtract(i.centroid_px, target_px)), default=None)
            return None if near is None else rle_decode(near.mask_rle)

        with GripWatch(self.model, self.prompt, self.picture, outline, target_px, size) as watch:
            closed = close_until_held(self.robot, FIRMNESS[firmness], watch.verdict)
        return {**closed, "vision_model": watch.summary()}

    def came_along(self, target_px: np.ndarray, lift_m: float) -> dict[str, Any]:
        """Lift, move sideways and look whether the object moved like the hand."""
        assert self.eye is not None
        start = self.tcp()
        self.go(start + (0, 0, lift_m))
        side = -SIDEWAYS_M if start[1] > 0 else SIDEWAYS_M  # towards the middle, where there is room
        now = self.go(start + (0, side, lift_m))
        way = self.eye.pixels(now - start)
        rgb = self.picture()
        moved = [np.subtract(i.centroid_px, target_px) for i in self.outlines(rgb)]
        shares = [float(m @ way) / float(way @ way) for m in moved]
        beside = [float(np.linalg.norm(m - s * way)) for m, s in zip(moved, shares, strict=True)]
        near = [s for s, b in zip(shares, beside, strict=True) if b < 0.5 * np.linalg.norm(way)]
        followed = min(near, key=lambda s: min(abs(s), abs(s - 1)), default=None)
        size = 2.2 * float(np.linalg.norm(self.eye.pixels((0.0, self.robot.gripper_gap_m(100.0), 0.0))))
        said = self.model.pick("held", self.prompt, close_up(rgb, target_px + way, size), ("YES", "NO"))
        return {
            "sam_followed": None if followed is None else round(followed, 2),
            "vision_model_says_held": None if said is None else said == "YES",
        }


def _beside_arm(spot: np.ndarray, hand: np.ndarray) -> float:
    """How far a place is from the line between the robot base and the hand, seen from above."""
    share = float(np.clip(spot @ hand / max(1e-6, hand @ hand), 0.0, 1.0))
    return float(np.linalg.norm(spot - share * hand))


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
    camera: str = "overhead",
    firmness: str = "normal",
    lift_m: float = 0.06,
    attempts: int = 2,
    surface_z_m: float | None = None,
) -> dict[str, Any]:
    config = ctx.services.config
    table = float(config.perception.table_height_m if surface_z_m is None else surface_z_m)
    try:
        grip = _Grip(ctx, object_prompt, camera, table)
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
    result = {"ok": held is not False, **outcome, "attempts": tried, "notes": grip.notes, "message": message}
    ctx.emit("robot.grasp", {"robot_id": grip.robot.robot_id, **result}, source="control")
    return result


def _width(robot: Any, closed: dict[str, Any]) -> float | None:
    """How wide the object is between the fingers, when the gripper knows its own opening in metres."""
    if closed["contact_opening_percent"] is None:
        return None
    try:
        return round(robot.gripper_gap_m(closed["contact_opening_percent"]), 3)
    except RobotError:
        return None


def _attempt(grip: _Grip, firmness: str, lift_m: float) -> dict[str, Any]:
    grip.pitch, grip.yaw = PITCHES[0], 0.0
    grip.rise()
    if grip.eye is None:
        grip.learn()
    mask, target = grip.look()
    ways = grip.ways_to_grip(mask, target)
    for grip.yaw, grip.pitch in ways:
        try:
            beside = grip.approach(target)
            break
        except ToolError as exc:
            if exc.code not in ("ik_unreachable", "unsafe_motion") or (grip.yaw, grip.pitch) == ways[-1]:
                raise
            grip.pitch, grip.yaw = PITCHES[0], 0.0
            grip.rise()
    closed = grip.close(firmness, target)
    outcome = {
        **closed,
        "width_m": _width(grip.robot, closed),
        "lined_up_within_m": round(beside, 3),
        "sam_followed": None,
        "vision_model_says_held": None,
        "held": False,
    }
    if closed["state"] == "held":
        look = grip.came_along(target, lift_m)
        state = grip.robot.get_state()
        measured = grip.robot.get_capabilities().gripper_joint not in state.extra.get("unmeasured_joints", ())
        opening = float(state.gripper_open_percent) if measured else None
        outcome.update(look, held=_judge(closed, look, opening))
    return outcome


def visual_grasp_tools() -> list[Tool]:
    """Build the tool that grips by sight."""
    return [
        Tool(
            name="grip_by_sight",
            category="control",
            destructive=True,
            description=(
                "Pick up an object in one call with a colour camera. Needs no depth and no camera position. SAM "
                "finds object_prompt, the pictures steer the open gripper above it, and the gripper closes in one "
                "motion that stops by itself when the fingers hold something. Then it lifts and looks whether the "
                "object came along: 'held' is true, false, or null when the picture does not show it. The object must "
                "stand on the table, and the camera must see the fingers from above or from the side."
            ),
            input_schema=tool_schema(
                {
                    "object_prompt": prop("string", "What to pick up, e.g. 'red cube'.", minLength=1, maxLength=200),
                    "camera": prop("string", "Camera that sees the object and the gripper.", default="overhead"),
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
            "sam_followed (1 = moved with the hand, 0 = stayed), vision_model_says_held, vision_model, attempts, message",
            timeout_s=180.0,
        )
    ]
