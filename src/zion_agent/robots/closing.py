"""Close a gripper in one motion and stop when the fingers hold something.

A camera sees that the fingers are near an object, but not how hard they press. The gripper's own motor
notices first: the fingers stay behind the command as soon as something blocks them. That needs only a
position reading, no force sensor. Something that watches the picture can slow the motion down or stop it,
and it decides alone for a gripper that reports nothing.
"""

from __future__ import annotations

import statistics
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .base import RobotError, RobotInterface

TICK_S = 0.02
FAST_PERCENT_S = 40.0
SLOW_PERCENT_S = 10.0  # once the picture shows the fingers at the object
CONTACT_LAG_PERCENT = 2.0  # further behind the command than in free motion
MAX_LAG_PERCENT = 14.0  # never command the fingers further into an object than this
LEARN_TICKS = 10  # the lag of free motion is measured after the start
BLIND_SQUEEZE_PERCENT = 6.0
EMPTY_PERCENT = 1.5


@dataclass(frozen=True)
class Firmness:
    """How hard to hold. The force counts when the robot reports one, otherwise the lag."""

    force_n: float
    lag_percent: float


FIRMNESS = {"soft": Firmness(3.0, 3.0), "normal": Firmness(6.0, 5.0), "firm": Firmness(12.0, 9.0)}


def close_until_held(
    robot: RobotInterface, firmness: Firmness, watch: Callable[[], str | None] = lambda: None
) -> dict[str, Any]:
    """Close in one motion until the fingers hold something, are empty, or ``watch`` says to stop.

    Args:
        watch: What the picture shows now, asked in every step and answered at once: ``touching``,
            ``missed`` or None.

    Returns:
        ``state``: ``held``, ``empty`` or ``missed``. ``stopped_by``: ``motor``, ``picture`` or ``end``.

    Raises:
        RobotError: The motion failed or was stopped.
    """
    state = robot.get_state()
    measured = robot.get_capabilities().gripper_joint not in state.extra.get("unmeasured_joints", ())
    command = float(state.gripper_open_percent)
    free_lag: list[float] = []
    free_force: list[float] = []
    contact_at: float | None = None
    seen = False
    steps = 0

    def result(state_name: str, stopped_by: str, opening: float, force: float | None = None) -> dict[str, Any]:
        return {
            "state": state_name,
            "stopped_by": stopped_by,
            "contact_opening_percent": None if contact_at is None else round(contact_at, 1),
            "opening_percent": round(opening, 1),
            "grip_force_n": None if force is None else round(force, 1),
            "picture_saw_touch": seen,
            "duration_s": round(steps * TICK_S, 2),
        }

    while True:
        verdict = watch()
        if contact_at is None and verdict == "missed":
            return result("missed", "picture", command)
        if verdict == "touching" and not seen:
            seen = True
            if not measured:
                command = max(0.0, command - BLIND_SQUEEZE_PERCENT)
                _step(robot, command, BLIND_SQUEEZE_PERCENT / SLOW_PERCENT_S)
                return result("held", "picture", command)
        speed = SLOW_PERCENT_S if seen or contact_at is not None else FAST_PERCENT_S
        command = max(-MAX_LAG_PERCENT, command - speed * TICK_S)
        _step(robot, max(0.0, command), TICK_S)
        steps += 1
        if not measured:
            if command <= 0:
                return result("empty", "end", 0.0)
            continue

        effort = robot.get_effort()
        opening = float(effort["opening_percent"])
        lag, raw_force = opening - command, effort.get("contact_force_n")
        if contact_at is None and steps <= LEARN_TICKS:
            if steps > LEARN_TICKS // 2:
                free_lag.append(lag)
                free_force.append(float(raw_force or 0.0))
            if lag < 3 * CONTACT_LAG_PERCENT:
                continue
        usual = statistics.median(free_lag) if free_lag else 0.0
        extra = lag - usual
        if opening <= EMPTY_PERCENT:
            return result("empty", "end", opening)
        if contact_at is None and extra >= CONTACT_LAG_PERCENT:
            contact_at = opening
        if contact_at is None:
            continue
        # Friction in a motor looks like a force too, so only what is above the free motion counts.
        force = None if raw_force is None else max(0.0, float(raw_force) - statistics.median(free_force or [0.0]))
        enough = extra >= firmness.lag_percent if force is None else force >= firmness.force_n
        if enough or extra >= MAX_LAG_PERCENT or command <= 0:
            return result("held", "motor", opening, force)


def _step(robot: RobotInterface, percent: float, duration_s: float) -> None:
    if robot.stop_requested:
        raise RobotError("stopped", "The motion was stopped.")
    sent = robot.stream_gripper(percent, duration_s)
    if not sent.ok:
        raise RobotError(str((sent.error or {}).get("code", "gripper_error")), sent.message)
