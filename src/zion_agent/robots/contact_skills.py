"""Force-regulated skills: the fast loop under tools such as ``insert_part``.

A language model is too slow to react to contact. It chooses a skill, a direction and a force
limit; the loop here runs about 100 times a second until the skill ends by itself. Nothing in this
module knows about MuJoCo or motors: a robot takes part by implementing :class:`ContactArm`.

Conventions: metres, newtons, base frame. ``axis`` is the direction of work. Forces are those the
world applies to the hand, so pushing into a wall along ``axis`` gives a positive ``push``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from ..mathutil import quat_conj, quat_mul, quat_normalize, quat_rotate

# The tools that run these skills. Training and recording count them as motions.
CONTACT_SKILLS = (
    "plug_in",
    "search_hole",
    "insert_part",
    "press_part",
    "pull_part",
    "pull_test",
    "turn_part",
    "slide_contact",
)
# Metres per second of motion for each newton of force error. Low enough to stay stable against
# a rigid surface at 100 Hz, high enough to build 10 N within about a second.
FORCE_GAIN = 0.0015
# Sideways motion for each newton of side force, which lets a part slide into its hole.
SIDE_GAIN = 0.0012
SIDE_DEADBAND_N = 0.4
MAX_SIDE_SHIFT_M = 0.004
# Weight of the newest sample. Smooths contact noise over about 30 ms.
FORCE_FILTER = 0.35
# How far the commanded pose may run ahead of the real one before the loop stops pushing harder.
MAX_LEAD_M = 0.03
# A force above this is a touch. It is more than what moving a held part in free air shows.
TOUCH_N = 0.5
WIDTH_LOST_M = 0.004
# The arm sags this much under load, so the last bit of a distance is not worth waiting for.
ARRIVED_M = 0.0005


@dataclass
class Reading:
    """What the arm feels and where it is, once per control tick."""

    position: np.ndarray
    quaternion: np.ndarray
    force: np.ndarray
    torque: np.ndarray  # about the TCP
    width_m: float | None = None


class ContactArm(Protocol):
    """What a robot must offer to run contact skills."""

    tick_s: float

    def read(self) -> Reading:
        """Return the current pose and the force on the hand."""

    def command(self, position: np.ndarray, quaternion: np.ndarray) -> bool:
        """Aim at a TCP pose and let one tick pass. False when a joint limit blocks the pose."""

    def interrupted(self) -> str | None:
        """Return ``estop``, ``stopped`` or ``timeout`` when the motion must end now."""

    def relax(self) -> None:
        """Hold the present pose without pushing, keeping the grip."""


@dataclass
class Sense:
    """One reading expressed along the direction of work."""

    t: float
    advance: float
    push: float
    side: float
    angle: float = 0.0
    twist: float = 0.0
    lateral: np.ndarray = field(default_factory=lambda: np.zeros(3))


@dataclass
class Drive:
    """What the skill wants during the next tick."""

    push_n: float | None = None  # regulate this push; None holds the depth
    speed: float = 0.01
    offset: np.ndarray | None = None  # sideways pattern around the start line
    comply: bool = False
    angle: float = 0.0


@dataclass
class Outcome:
    """How a skill ended. ``result`` is one word; ``next_step`` tells the caller what to try."""

    ok: bool
    result: str
    next_step: str = ""


def unit(v: Any) -> np.ndarray:
    a = np.asarray(v, dtype=float).reshape(3)
    n = float(np.linalg.norm(a))
    if not math.isfinite(n) or n < 1e-9:
        raise ValueError(
            "direction must be a finite, non-zero [x, y, z]. It says which way to go: [0, 0, -1] is down, [1, 0, 0] forward."
        )
    return a / n


def _sideways(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    helper = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = unit(np.cross(axis, helper))
    return u, np.cross(axis, u)


class Skill:
    """Base class. ``update`` returns the next :class:`Drive`, or an :class:`Outcome` to end."""

    def __init__(self, axis: Any, *, max_force_n: float, max_travel_m: float, time_limit_s: float):
        self.axis = unit(axis)
        self.max_force_n = float(max_force_n)
        self.max_travel_m = float(max_travel_m)
        self.time_limit_s = float(time_limit_s)
        self.point: np.ndarray | None = None  # centre of rotation; None is the TCP

    def update(self, s: Sense) -> Drive | Outcome:
        raise NotImplementedError


class Search(Skill):
    """Press lightly and spiral outwards until the part drops into the opening."""

    def __init__(self, axis: Any, *, press_n: float, radius_m: float, step_m: float, drop_m: float, **limits: float):
        super().__init__(axis, **limits)
        self.press_n, self.radius_m, self.step_m, self.drop_m = press_n, radius_m, step_m, drop_m
        self.u, self.v = _sideways(self.axis)
        self.surface: float | None = None
        self.settled = 0.0
        self.speed = 0.008
        self.phase = 0.0
        self.last_t = 0.0

    def update(self, s: Sense) -> Drive | Outcome:
        dt, self.last_t = s.t - self.last_t, s.t
        if self.surface is None:
            self.settled = self.settled + dt if s.push > 0.5 * self.press_n else 0.0
            if s.advance > self.max_travel_m:
                return Outcome(False, "no_contact", "Nothing was touched. Measure the target again and start closer.")
            if self.settled >= 0.15:
                self.surface = s.advance
            return Drive(push_n=self.press_n, speed=0.01)
        if s.advance - self.surface >= self.drop_m:
            return Outcome(True, "found", "Call insert_part in the same direction.")
        if s.push > 0.6 * self.press_n:
            # The part can creep up between the fingers. Only a sudden drop is an opening.
            self.surface += (s.advance - self.surface) * min(1.0, dt / 1.0)
        # Archimedean spiral at a constant speed, one turn wider by step_m each round.
        pitch = self.step_m / (2.0 * math.pi)
        radius = pitch * self.phase
        if s.push > 0.5 * self.press_n:  # losing the push means an edge or the opening: wait there
            self.phase += self.speed * dt / max(math.hypot(radius, pitch), 5e-4)
        if radius > self.radius_m:
            return Outcome(False, "not_found", "Back off, look again and correct the position before a new search.")
        offset = radius * (math.cos(self.phase) * self.u + math.sin(self.phase) * self.v)
        return Drive(push_n=self.press_n, speed=0.01, offset=offset)


class Insert(Skill):
    """Push with a limited force and give way sideways. When stuck, wiggle for a moment."""

    def __init__(
        self,
        axis: Any,
        *,
        depth_m: float,
        push_n: float,
        wiggle: bool = True,
        tolerance_m: float = 0.001,
        **limits: float,
    ):
        super().__init__(axis, **limits)
        self.depth_m, self.push_n = depth_m, push_n
        self.patience_s, self.tolerance_m = (2.5 if wiggle else 0.4), tolerance_m
        self.u, self.v = _sideways(self.axis)
        self.deepest, self.moved_at = 0.0, 0.0
        self.wiggle_from: float | None = None

    def update(self, s: Sense) -> Drive | Outcome:
        if s.advance > self.deepest + 2e-4:
            self.deepest, self.moved_at = s.advance, s.t
        if s.advance >= self.depth_m - ARRIVED_M:
            return Outcome(True, "inserted", "Look: the part must be in place, not pushed up between the fingers.")
        stuck_s = s.t - self.moved_at
        pushing = s.push > 0.8 * self.push_n
        if pushing and stuck_s > 0.25 and s.advance >= self.depth_m - self.tolerance_m:
            return Outcome(True, "seated", "It met a firm stop at the expected depth. Open the gripper and look.")
        if pushing and stuck_s > self.patience_s:
            return Outcome(False, "jammed", "Pull back 0.003 m with pull_part, then use search_hole.")
        offset = None
        if self.wiggle_from is None and pushing and stuck_s > 0.3 and self.patience_s > 1.0:
            self.wiggle_from = s.t
        if self.wiggle_from is not None:
            w = s.t - self.wiggle_from
            offset = 6e-4 * min(1.0, w) * (math.cos(12.0 * w) * self.u + math.sin(12.0 * w) * self.v)
        return Drive(push_n=self.push_n, speed=0.012, offset=offset, comply=True)


class Retreat(Skill):
    """Lift off without regulating force and return sideways by ``back``."""

    def __init__(self, axis: Any, *, distance_m: float, back: np.ndarray, **limits: float):
        super().__init__(axis, **limits)
        self.distance_m, self.back = distance_m, back

    def update(self, s: Sense) -> Drive | Outcome:
        share = min(1.0, s.t / 0.6)
        lift = share * self.distance_m * self.axis  # first half lifts, so that nothing scrapes
        if s.t > 1.0:
            return Outcome(True, "moved")
        return Drive(offset=lift + max(0.0, 2.0 * share - 1.0) * self.back)


class Press(Skill):
    """Press until the force is reached and held, and notice a click on the way."""

    def __init__(self, axis: Any, *, force_n: float, hold_s: float, **limits: float):
        super().__init__(axis, **limits)
        self.force_n, self.hold_s = force_n, hold_s
        self.peak, self.peak_at, self.held = 0.0, 0.0, 0.0
        self.last_t = 0.0

    def update(self, s: Sense) -> Drive | Outcome:
        dt, self.last_t = s.t - self.last_t, s.t
        if s.push > self.peak:
            self.peak, self.peak_at = s.push, s.advance
        if self.peak > 0.3 * self.force_n and s.push < 0.5 * self.peak and s.advance > self.peak_at + 5e-4:
            return Outcome(True, "clicked", "Look or measure to confirm the new state.")
        self.held = self.held + dt if s.push >= 0.9 * self.force_n else 0.0
        if self.held >= self.hold_s:
            return Outcome(True, "pressed", "Look or measure to confirm the new state.")
        if s.advance > self.max_travel_m:
            return Outcome(False, "no_contact", "The force was not reached. Measure the target again.")
        return Drive(push_n=self.force_n, speed=0.012)


class Pull(Skill):
    """Pull with a limited force until the part comes free or the distance is covered."""

    def __init__(self, axis: Any, *, distance_m: float, pull_n: float, **limits: float):
        super().__init__(axis, **limits)
        self.distance_m, self.pull_n = distance_m, pull_n
        self.furthest, self.moved_at = 0.0, 0.0

    def update(self, s: Sense) -> Drive | Outcome:
        if s.advance >= self.distance_m:
            return Outcome(True, "moved", "Check that the part came along.")
        if s.advance > self.furthest + 2e-4:
            self.furthest, self.moved_at = s.advance, s.t
        if s.push > 0.8 * self.pull_n and s.t - self.moved_at > 1.0:
            return Outcome(False, "stuck", "Release a latch or lock first, or allow more force.")
        return Drive(push_n=self.pull_n, speed=0.02, comply=True)


class PullTest(Skill):
    """Tug on a part. It passes when the part resists without following."""

    def __init__(self, axis: Any, *, pull_n: float, **limits: float):
        super().__init__(axis, **limits)
        self.pull_n = pull_n
        self.held, self.last_t = 0.0, 0.0

    def update(self, s: Sense) -> Drive | Outcome:
        dt, self.last_t = s.t - self.last_t, s.t
        if s.advance > self.max_travel_m:
            return Outcome(
                False,
                "loose",
                "Nothing held it, and it is now about 0.002 m further out. If it should lock, insert it again.",
            )
        self.held = self.held + dt if s.push >= 0.85 * self.pull_n else 0.0
        if self.held >= 0.2:
            return Outcome(True, "held", "The part resists. Open the gripper and look.")
        return Drive(push_n=self.pull_n, speed=0.006)


class Turn(Skill):
    """Turn the hand about an axis, stopping at an angle or at a torque."""

    def __init__(self, axis: Any, *, angle_rad: float, max_torque_nm: float, press_n: float, **limits: float):
        super().__init__(axis, **limits)
        self.goal, self.max_torque_nm, self.press_n = angle_rad, max_torque_nm, press_n
        self.aim, self.last_t = 0.0, 0.0

    def update(self, s: Sense) -> Drive | Outcome:
        dt, self.last_t = s.t - self.last_t, s.t
        sign = 1.0 if self.goal >= 0 else -1.0
        if sign * (self.goal - s.angle) <= math.radians(1.0):
            return Outcome(True, "turned", "Look or measure to confirm the new state.")
        if -sign * s.twist >= self.max_torque_nm:
            return Outcome(False, "torque_limit", "It is tight or blocked. That is success for a screw at its end.")
        # Do not wind up: wait when the hand lags behind the aim.
        if abs(self.aim - s.angle) < math.radians(12.0):
            self.aim = sign * min(abs(self.goal) + math.radians(2.0), abs(self.aim) + 0.6 * dt)
        return Drive(push_n=self.press_n if self.press_n > 0 else None, speed=0.005, angle=self.aim)


class Slide(Skill):
    """Move along a straight line on a surface while pressing with a constant force."""

    def __init__(self, axis: Any, *, path: np.ndarray, press_n: float, speed: float, **limits: float):
        super().__init__(axis, **limits)
        self.path = path - float(path @ self.axis) * self.axis
        self.length = float(np.linalg.norm(self.path))
        self.press_n, self.speed = press_n, speed
        self.touched, self.done_m, self.free_s, self.last_t = 0.0, 0.0, 0.0, 0.0

    def update(self, s: Sense) -> Drive | Outcome:
        dt, self.last_t = s.t - self.last_t, s.t
        if self.touched < 0.15:
            self.touched = self.touched + dt if s.push > 0.5 * self.press_n else 0.0
            if s.advance > self.max_travel_m:
                return Outcome(False, "no_contact", "Nothing was touched. Start closer to the surface.")
            return Drive(push_n=self.press_n, speed=0.01)
        self.free_s = self.free_s + dt if s.push < 0.15 * self.press_n else 0.0
        if self.free_s > 0.4:
            return Outcome(False, "lost_contact", "The surface ended or dropped. Measure it again.")
        direction = self.path / self.length
        if float(s.lateral @ direction) >= self.length - 0.0015:
            return Outcome(True, "slid", "Look to confirm the result.")
        # Friction can lift the push well above its target: wait for the force to settle again.
        pace = min(1.0, max(0.0, 2.0 - s.push / self.press_n))
        self.done_m = min(self.length + 0.004, self.done_m + pace * self.speed * dt)
        return Drive(push_n=self.press_n, speed=0.01, offset=self.done_m * direction)


def _rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    s = math.sin(angle / 2.0)
    return np.array([math.cos(angle / 2.0), *(axis * s)])


def _turned(q0: np.ndarray, q: np.ndarray, axis: np.ndarray) -> float:
    """Angle turned about ``axis`` since ``q0``."""
    d = np.asarray(quat_mul(q, quat_conj(q0)), dtype=float)
    return (2.0 * math.atan2(float(d[1:] @ axis), float(d[0])) + math.pi) % (2.0 * math.pi) - math.pi


def run_skill(arm: ContactArm, skill: Skill, *, bias: np.ndarray | None = None) -> dict[str, Any]:
    """Run ``skill`` until it ends by itself, meets a limit or is interrupted.

    ``bias`` is the force the hand feels in free air, mostly the weight of a held object. The
    arm is left holding its last pose without pushing.
    """
    axis = skill.axis
    start = arm.read()
    p0, q0 = start.position.copy(), np.asarray(quat_normalize(start.quaternion), dtype=float)
    centre = p0 if skill.point is None else np.asarray(skill.point, dtype=float)
    bias = np.zeros(3) if bias is None else np.asarray(bias, dtype=float)
    force = start.force - bias
    torque = start.torque.copy()
    depth, shift = 0.0, np.zeros(3)
    t, peak, blocked = 0.0, 0.0, 0
    outcome: Outcome | None = None
    sense = Sense(0.0, 0.0, 0.0, 0.0)
    while outcome is None:
        now = arm.read()
        force += FORCE_FILTER * (now.force - bias - force)
        torque += FORCE_FILTER * (now.torque - torque)
        moved = now.position - p0
        advance = float(moved @ axis)
        push = -float(force @ axis)
        side = force + push * axis
        twist = float((torque + np.cross(now.position - centre, force)) @ axis)
        angle = _turned(q0, now.quaternion, axis)
        if isinstance(skill, Turn):
            # The arc itself is not progress along the axis, and not a side step either.
            moved = moved - (quat_rotate(_rotation(axis, angle), p0 - centre) - (p0 - centre))
            advance = float(moved @ axis)
        sense = Sense(t, advance, push, float(np.linalg.norm(side)), angle, twist, moved - advance * axis)
        size = float(np.linalg.norm(force))
        peak = max(peak, size)
        stop = arm.interrupted()
        if stop:
            outcome = Outcome(False, stop, "The motion was interrupted.")
        elif size > skill.max_force_n:
            outcome = Outcome(False, "force_limit", "Too much force. Back off, look again and correct the alignment.")
        elif start.width_m is not None and now.width_m is not None and start.width_m - now.width_m > WIDTH_LOST_M:
            outcome = Outcome(False, "slipped", "The part left the fingers. Look for it and grasp it again.")
        elif t > skill.time_limit_s:
            outcome = Outcome(False, "timeout", "It took too long. Look again before another try.")
        elif blocked > 10:
            outcome = Outcome(
                False, "joint_limit", "The arm cannot go further this way. Regrasp or approach differently."
            )
        else:
            step = skill.update(sense)
            if isinstance(step, Outcome):
                outcome = step
                break
            if step.push_n is not None:
                # Nothing touched yet: the full approach speed. After that the force decides.
                v = step.speed
                if peak > TOUCH_N:
                    v = float(np.clip(FORCE_GAIN * (step.push_n - push), -step.speed, step.speed))
                if v < 0.0 or depth - advance < MAX_LEAD_M:
                    depth += v * arm.tick_s
            if step.comply and sense.side > SIDE_DEADBAND_N:
                shift += SIDE_GAIN * arm.tick_s * side * (1.0 - SIDE_DEADBAND_N / sense.side)
                far = float(np.linalg.norm(shift))
                if far > MAX_SIDE_SHIFT_M:
                    shift *= MAX_SIDE_SHIFT_M / far
            aim = p0 + depth * axis + shift + (step.offset if step.offset is not None else 0.0)
            quat = q0
            if isinstance(skill, Turn):
                turn = _rotation(axis, step.angle)
                aim = aim + quat_rotate(turn, p0 - centre) - (p0 - centre)
                quat = np.asarray(quat_normalize(quat_mul(turn, q0)), dtype=float)
            blocked = 0 if arm.command(aim, quat) else blocked + 1
            t += arm.tick_s
    arm.relax()
    end = arm.read()
    return {
        "ok": outcome.ok,
        "result": outcome.result,
        "next_step": outcome.next_step,
        "moved_m": round(float(sense.advance), 5),
        "side_moved_m": round(float(np.linalg.norm(sense.lateral)), 5),
        "turned_deg": round(math.degrees(sense.angle), 2),
        "push_n": round(sense.push, 2),
        "side_force_n": round(sense.side, 2),
        "torque_nm": round(sense.twist, 3),
        "peak_force_n": round(peak, 2),
        "duration_s": round(t, 2),
        "tcp_position_m": [round(float(v), 5) for v in end.position],
    }


def plug_in(
    arm: ContactArm,
    axis: Any,
    *,
    distance_m: float,
    press_n: float,
    push_n: float,
    radius_m: float,
    bias: np.ndarray | None = None,
    **limits: float,
) -> dict[str, Any]:
    """Move a held part ``distance_m`` along ``axis`` into its opening, searching when it is blocked.

    The part first goes straight in with a light push. When something stops it early, it searches
    for the opening from there and pushes on. A second search is finer and starts at the same place.
    """
    direction, home = unit(axis), arm.read().position
    travelled, peak, steps = 0.0, 0.0, []

    def run(skill: Skill, name: str) -> dict[str, Any]:
        nonlocal travelled, peak
        out = run_skill(arm, skill, bias=bias)
        travelled += out["moved_m"] * float(skill.axis @ direction)
        peak = max(peak, out["peak_force_n"])
        steps.append(f"{name}:{out['result']}")
        return out

    def insert(force: float, *, wiggle: bool) -> dict[str, Any]:
        left = max(0.0005, distance_m - travelled)
        skill = Insert(axis, depth_m=left, push_n=force, wiggle=wiggle, tolerance_m=0.002, **limits)
        return run(skill, "insert")

    report = insert(press_n, wiggle=False)
    for step_m in (0.0008, 0.0006):
        if report["result"] not in ("jammed", "not_found"):
            break
        if report["result"] == "not_found":
            back = home - arm.read().position
            run(
                Retreat(-direction, distance_m=0.002, back=back - float(back @ direction) * direction, **limits), "lift"
            )
        home = arm.read().position
        report = run(Search(axis, press_n=press_n, radius_m=radius_m, step_m=step_m, drop_m=0.0012, **limits), "search")
        if report["ok"]:
            report = insert(push_n, wiggle=True)
    return {**report, "moved_m": round(travelled, 5), "peak_force_n": peak, "steps": steps}
