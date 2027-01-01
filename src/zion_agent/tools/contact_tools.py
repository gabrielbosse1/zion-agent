"""Force skills: one call for a whole phase of contact.

``plug_in``, ``press_part``, ``pull_part``, ``turn_part`` and the others push with a limited force, give way
where they must and stop by themselves. The caller chooses what to touch, in which direction and how
hard at most. The fast loop is :mod:`zion_agent.robots.contact_skills`.

They are made for a small model: flat arguments with safe defaults, one word that says how it ended
(``result``) and one sentence with the next thing to try (``next_step``).
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

from ..mathutil import quat_mul, quat_rotate
from ..robots import contact_skills as skills
from ..robots.base import RobotError
from ..robots.end_effector import current_config, effective_pose_from_default
from .base import Tool, ToolContext, ToolError, prop, tool_schema
from .control import _safety_dict, ctx_timeout

# Fingers hold a part by friction. Pushing harder than this share of the grip makes it slide in them.
PUSH_PER_GRIP = 0.3
MAX_PUSH_PER_GRIP = 0.6
LIGHT_PUSH_N = 2.0
SKILL_TIME_S = 40.0
TURN_STEP_DEG = 15.0  # by position, a turn is made of short straight pieces
LOOK = "Look to confirm the new state."
CORRECT = "Something blocks it. Pull back, look again and correct the position."


def _limit(ctx: ToolContext, wanted_n: float) -> float:
    """Return the force at which the skill stops: above what it needs, never above the setting."""
    cfg = getattr(getattr(ctx, "services", None), "config", None)
    raw = getattr(getattr(cfg, "safety", None), "max_contact_force_n", None)
    ceiling = float(raw) if raw is not None else 25.0  # the configured default, for config-less callers
    if wanted_n > ceiling:
        raise ToolError("force_too_high", f"At most {ceiling:g} N is allowed.", {"max_force_n": ceiling})
    return min(ceiling, 1.5 * wanted_n + 2.0)


def _run(
    ctx: ToolContext, tool: str, skill: Callable[[skills.ContactArm, Any], dict[str, Any]], **shown: Any
) -> dict[str, Any]:
    robot = ctx.require_robot()
    if robot.estop_latched:
        raise ToolError("estop_latched", "The emergency stop is active.")
    speed = _safety_dict(ctx, current_config(ctx, robot))["max_velocity_deg_s"]
    try:
        report = robot.run_contact_skill(
            skill, timeout_s=max(60.0, ctx_timeout(ctx)), max_joint_speed_deg_s=float(speed)
        )
    except RobotError as exc:
        raise ToolError(exc.code, exc.message, exc.details) from exc
    ctx.emit(
        "robot.command",
        {"robot_id": robot.robot_id, "tool": tool, "targets": shown, "ok": report["ok"], "message": report["result"]},
    )
    return report


# Position fallback steps: small enough that one step cannot build up much force before the next look.
STEP_M = 0.002


def _tcp(robot: Any) -> tuple[np.ndarray, np.ndarray]:
    pose = robot.get_state().tcp_pose
    if pose is None:
        raise ToolError("unsupported", f"{robot.name} does not report a TCP pose.")
    return np.asarray(pose.position, dtype=float), np.asarray(pose.quaternion, dtype=float)


def _step_towards(robot: Any, target: np.ndarray, quaternion: Any = None) -> bool:
    """Move to ``target`` in small linear steps. False as soon as a step is not reached (something blocks it)."""
    here, facing = _tcp(robot)
    quat = facing if quaternion is None else np.asarray(quaternion, dtype=float)
    dist = float(np.linalg.norm(target - here))
    steps = max(1, math.ceil(dist / STEP_M)) if dist > 0 else 0
    for k in range(1, steps + 1):
        if robot.estop_latched:
            raise ToolError("estop_latched", "The emergency stop is active.")
        point = here + (target - here) * (k / steps)
        try:
            moved = robot.move_linear_cartesian(point.tolist(), quat.tolist())
        except RobotError as exc:
            raise ToolError(exc.code, exc.message, exc.details) from exc
        if not moved.ok or not getattr(moved, "reached", True):
            return False
    return True


def _position_arm(ctx: ToolContext) -> Any | None:
    """The robot when a skill can run by position: it feels no hand force but can move in Cartesian steps."""
    robot = ctx.require_robot()
    if robot.get_hand_force() is not None:
        return None
    get_caps = getattr(robot, "get_capabilities", None)
    if get_caps is not None and not get_caps().supports_cartesian:
        return None
    return robot


def _by_position(
    ctx: ToolContext, tool: str, done: skills.Outcome, blocked: skills.Outcome, *,
    way: np.ndarray | None = None, axis: Any = None, angle_deg: float = 0.0, point: Any = None,
) -> dict[str, Any] | None:  # fmt: skip
    """Do the work of a force skill without feeling a hand force, in small steps by position.

    ``way`` is a straight movement; otherwise the hand turns about ``axis`` through ``point``. None when the
    arm feels hand forces (the force skill decides) or cannot move in Cartesian steps at all.
    """
    robot = _position_arm(ctx)
    if robot is None:
        return None
    if robot.estop_latched:
        raise ToolError("estop_latched", "The emergency stop is active.")
    turned, reached = 0.0, True
    home, facing = _tcp(robot)
    if way is not None:
        reached = _step_towards(robot, home + np.asarray(way, dtype=float), facing)
    else:
        steps = max(1, math.ceil(abs(angle_deg) / TURN_STEP_DEG))
        centre = home if point is None else np.asarray(point, dtype=float)
        ax = np.asarray(axis, dtype=float)
        for step in range(1, steps + 1):
            angle = math.radians(angle_deg) * step / steps
            turn = np.array([math.cos(angle / 2.0), *(math.sin(angle / 2.0) * ax)])
            if not _step_towards(robot, centre + quat_rotate(turn, home - centre), quat_mul(turn, facing)):
                reached = False
                break
            turned = angle_deg * step / steps
    end, _ = _tcp(robot)
    outcome = done if reached else blocked
    ctx.emit(
        "robot.command",
        {"robot_id": robot.robot_id, "tool": tool, "ok": outcome.ok, "message": outcome.result},
    )
    return {
        "ok": outcome.ok,
        "result": outcome.result,
        "next_step": outcome.next_step,
        "moved_m": round(float(np.linalg.norm(end - home)), 5),
        "turned_deg": round(turned, 2),
        "force_source": "none",
        "note": "This arm feels no hand force, so it went by position in small steps until it arrived or was blocked.",
        "tcp_position_m": [round(float(v), 5) for v in end],
    }


def _direction(direction: list[float]) -> list[float]:
    try:
        return [float(v) for v in skills.unit(direction)]
    except ValueError as exc:
        raise ToolError("invalid_arguments", str(exc)) from exc


def _held_push(ctx: ToolContext, push_n: float | None) -> float:
    """Return the push for a held part: what the caller asks for, or what the grip can carry."""
    robot = ctx.require_robot()
    try:
        effort = robot.get_effort()
    except RobotError as exc:
        raise ToolError(exc.code, exc.message, exc.details) from exc
    # Only a measured grip force can be checked against the push. A motor-torque estimate (or no
    # force at all) says too little: the skill then runs by position in small steps instead.
    if effort.get("contact_force_n") is None or effort.get("force_source") not in ("contact_sensor", "sim_contact"):
        return float(push_n) if push_n is not None else LIGHT_PUSH_N
    grip = float(effort.get("contact_force_n") or 0.0)
    if robot.get_hand_force() is not None and grip < 0.5:
        raise ToolError("nothing_held", "The gripper holds nothing. Grasp the part with grasp_object first.")
    if push_n is None:
        return min(15.0, max(LIGHT_PUSH_N, PUSH_PER_GRIP * grip))
    if push_n > MAX_PUSH_PER_GRIP * grip:
        raise ToolError(
            "grip_too_weak",
            f"The grip of {grip:.1f} N cannot push with {push_n:g} N; the part would slide in the fingers. "
            f"Use grasp_object with target_force_n {math.ceil(push_n / MAX_PUSH_PER_GRIP)} or push less.",
            {"grip_force_n": round(grip, 2)},
        )
    return float(push_n)


def _search_offsets(radius_m: float) -> list[np.ndarray]:
    """Sideways probe points in rings out to ``radius_m`` (the centre, already tried, is left out)."""
    step = max(0.001, radius_m / 4.0)
    ring, out = step, []
    while ring <= radius_m + 1e-9 and len(out) < 40:
        for k in range(8):
            angle = k * math.pi / 4.0
            out.append((ring * math.cos(angle), ring * math.sin(angle)))
        ring += step
    return [np.array(o) for o in out]


def _position_report(
    ctx: ToolContext, robot: Any, tool: str, outcome: skills.Outcome, *, moved_m: float, note: str, **extra: Any
) -> dict[str, Any]:
    end, _ = _tcp(robot)
    ctx.emit(
        "robot.command",
        {"robot_id": robot.robot_id, "tool": tool, "ok": outcome.ok, "message": outcome.result},
    )
    return {
        "ok": outcome.ok,
        "result": outcome.result,
        "next_step": outcome.next_step,
        "moved_m": round(float(moved_m), 5),
        "side_moved_m": 0.0,
        "turned_deg": 0.0,
        "push_n": 0.0,
        "side_force_n": 0.0,
        "torque_nm": 0.0,
        "peak_force_n": 0.0,
        "force_source": "none",
        "note": note,
        "tcp_position_m": [round(float(v), 5) for v in end],
        **extra,
    }


def _plug_in_by_position(
    ctx: ToolContext, robot: Any, axis: np.ndarray, distance_m: float, search_radius_m: float
) -> dict[str, Any]:
    """Insert by small position steps; when blocked early, probe a small spiral for the opening."""
    # A closed gripper (opening ~0) cannot be holding a peg; on a force-less arm this opening
    # is the only held-ness evidence there is (a blind gripper reports its commanded opening).
    opening = getattr(robot.get_state(), "gripper_open_percent", None)
    if opening is not None and float(opening) <= 1.0:
        raise ToolError("nothing_held", "The gripper holds nothing. Grasp the part with grasp_object first.")
    home, facing = _tcp(robot)
    u, v = skills._sideways(axis)
    note = (
        "This arm feels no hand force, so it inserted by position in small steps and looked for the opening by probing."
    )
    if _step_towards(robot, home + axis * distance_m, facing):
        return _position_report(
            ctx,
            robot,
            "plug_in",
            skills.Outcome(True, "inserted", LOOK),
            moved_m=distance_m,
            note=note,
            steps=["insert:inserted"],
        )
    here, _ = _tcp(robot)
    depth = max(0.0, float((here - home) @ axis))
    probes = 0
    for off in _search_offsets(search_radius_m):
        probes += 1
        side = off[0] * u + off[1] * v
        mouth = home + side + axis * depth
        if not _step_towards(robot, mouth, facing):
            continue
        if _step_towards(robot, home + side + axis * distance_m, facing):
            return _position_report(
                ctx,
                robot,
                "plug_in",
                skills.Outcome(True, "inserted", LOOK),
                moved_m=distance_m,
                note=note,
                steps=["insert:inserted", f"search:{probes} probes"],
            )
    return _position_report(
        ctx,
        robot,
        "plug_in",
        skills.Outcome(False, "jammed", CORRECT),
        moved_m=depth,
        note=note,
        steps=[f"search:{probes} probes without reaching the depth"],
    )


def _plug_in(
    ctx: ToolContext,
    direction: list[float],
    distance_m: float,
    push_n: float | None = None,
    search_radius_m: float = 0.005,
) -> dict[str, Any]:
    axis = _direction(direction)
    if push_n is not None:
        _limit(ctx, push_n)  # the ask stays bounded even when the work is done by position
    if (robot := _position_arm(ctx)) is not None:
        return _plug_in_by_position(ctx, robot, np.asarray(axis), distance_m, search_radius_m)
    push = _held_push(ctx, push_n)
    limits = {"max_force_n": _limit(ctx, push), "max_travel_m": distance_m + 0.01, "time_limit_s": SKILL_TIME_S}

    def skill(arm: skills.ContactArm, bias: Any) -> dict[str, Any]:
        return skills.plug_in(
            arm,
            axis,
            distance_m=distance_m,
            press_n=min(LIGHT_PUSH_N, push),
            push_n=push,
            radius_m=search_radius_m,
            bias=bias,
            **limits,
        )

    report = _run(ctx, "plug_in", skill, direction=axis, distance_m=distance_m)
    if report["result"] == "jammed":
        report["next_step"] = "Pull back with pull_part, look again and correct the position or the angle."
    return report


def _search_hole_by_position(
    ctx: ToolContext, robot: Any, axis: np.ndarray, radius_m: float, max_distance_m: float
) -> dict[str, Any]:
    """Press by position until blocked (the surface), then probe sideways for where the part drops in."""
    home, facing = _tcp(robot)
    note = "This arm feels no hand force, so it pressed by position in small steps and probed for the opening."
    if _step_towards(robot, home + axis * max_distance_m, facing):
        return _position_report(
            ctx,
            robot,
            "search_hole",
            skills.Outcome(False, "no_contact", "Nothing was touched. Measure the target again and start closer."),
            moved_m=max_distance_m,
            note=note,
        )
    here, _ = _tcp(robot)
    depth = max(0.0, float((here - home) @ axis))
    u, v = skills._sideways(axis)
    for off in _search_offsets(radius_m):
        side = off[0] * u + off[1] * v
        spot = home + side + axis * depth
        if not _step_towards(robot, spot, facing):
            continue
        if _step_towards(robot, spot + axis * 0.0022, facing):  # dropped past the surface: an opening is there
            return _position_report(
                ctx,
                robot,
                "search_hole",
                skills.Outcome(True, "found", "Call insert_part in the same direction."),
                moved_m=depth,
                note=note,
            )
    return _position_report(
        ctx,
        robot,
        "search_hole",
        skills.Outcome(False, "not_found", "Back off, look again and correct the position before a new search."),
        moved_m=depth,
        note=note,
    )


def _search_hole(
    ctx: ToolContext,
    direction: list[float],
    radius_m: float = 0.005,
    press_n: float = LIGHT_PUSH_N,
    max_distance_m: float = 0.03,
) -> dict[str, Any]:
    axis = _direction(direction)
    if (robot := _position_arm(ctx)) is not None:
        _limit(ctx, press_n)
        return _search_hole_by_position(ctx, robot, np.asarray(axis), radius_m, max_distance_m)
    press = _held_push(ctx, press_n)
    skill = skills.Search(
        axis,
        press_n=press,
        radius_m=radius_m,
        step_m=0.0008,
        drop_m=0.0012,
        max_force_n=_limit(ctx, press),
        max_travel_m=max_distance_m,
        time_limit_s=SKILL_TIME_S,
    )
    return _run(ctx, "search_hole", lambda arm, bias: skills.run_skill(arm, skill, bias=bias), direction=axis)


def _insert_part(
    ctx: ToolContext, direction: list[float], distance_m: float, push_n: float | None = None
) -> dict[str, Any]:
    axis = _direction(direction)
    if push_n is not None:
        _limit(ctx, push_n)  # the ask stays bounded even when the work is done by position
    inserted, stuck = skills.Outcome(True, "inserted", LOOK), skills.Outcome(False, "jammed", CORRECT)
    if report := _by_position(ctx, "insert_part", inserted, stuck, way=distance_m * np.asarray(axis)):
        return report
    push = _held_push(ctx, push_n)
    skill = skills.Insert(
        axis,
        depth_m=distance_m,
        push_n=push,
        max_force_n=_limit(ctx, push),
        max_travel_m=distance_m,
        time_limit_s=SKILL_TIME_S,
    )
    return _run(ctx, "insert_part", lambda arm, bias: skills.run_skill(arm, skill, bias=bias), direction=axis)


def _press_part(
    ctx: ToolContext, direction: list[float], force_n: float = 5.0, max_distance_m: float = 0.03, hold_s: float = 0.3
) -> dict[str, Any]:
    axis = _direction(direction)
    _limit(ctx, force_n)  # the ask stays bounded even when the work is done by position
    far = skills.Outcome(True, "moved", "It went the whole distance. " + LOOK)
    pressed = skills.Outcome(True, "pressed", "Something stopped it. " + LOOK)
    if report := _by_position(ctx, "press_part", far, pressed, way=max_distance_m * np.asarray(axis)):
        return report
    skill = skills.Press(
        axis,
        force_n=force_n,
        hold_s=hold_s,
        max_force_n=_limit(ctx, force_n),
        max_travel_m=max_distance_m,
        time_limit_s=SKILL_TIME_S,
    )
    return _run(ctx, "press_part", lambda arm, bias: skills.run_skill(arm, skill, bias=bias), direction=axis)


def _pull_part(ctx: ToolContext, direction: list[float], distance_m: float, force_n: float = 8.0) -> dict[str, Any]:
    axis = _direction(direction)
    _limit(ctx, force_n)  # the ask stays bounded even when the work is done by position
    came, stuck = (
        skills.Outcome(True, "moved", "Check that the part came along."),
        skills.Outcome(False, "stuck", CORRECT),
    )
    if report := _by_position(ctx, "pull_part", came, stuck, way=distance_m * np.asarray(axis)):
        return report
    skill = skills.Pull(
        axis,
        distance_m=distance_m,
        pull_n=force_n,
        max_force_n=_limit(ctx, force_n),
        max_travel_m=distance_m,
        time_limit_s=SKILL_TIME_S,
    )
    return _run(ctx, "pull_part", lambda arm, bias: skills.run_skill(arm, skill, bias=bias), direction=axis)


def _pull_test(ctx: ToolContext, direction: list[float], force_n: float = 3.0) -> dict[str, Any]:
    axis = _direction(direction)
    if (robot := _position_arm(ctx)) is not None:
        _limit(ctx, force_n)
        home, facing = _tcp(robot)
        _step_towards(robot, home + np.asarray(axis) * 0.0025, facing)
        here, _ = _tcp(robot)
        advance = float((here - home) @ np.asarray(axis))
        note = (
            "This arm feels no hand force, so it pulled by position in small steps and saw how far the part followed."
        )
        if advance >= 0.0018:
            outcome = skills.Outcome(
                False,
                "loose",
                "Nothing held it, and it is now about 0.002 m further out. If it should lock, insert it again.",
            )
        else:
            outcome = skills.Outcome(True, "held", "The part resists. Open the gripper and look.")
        return _position_report(ctx, robot, "pull_test", outcome, moved_m=advance, note=note)
    pull = _held_push(ctx, force_n)
    skill = skills.PullTest(
        axis, pull_n=pull, max_force_n=_limit(ctx, pull), max_travel_m=0.002, time_limit_s=SKILL_TIME_S
    )
    return _run(ctx, "pull_test", lambda arm, bias: skills.run_skill(arm, skill, bias=bias), direction=axis)


def _turn_part(
    ctx: ToolContext,
    axis: list[float],
    angle_deg: float,
    max_torque_nm: float = 0.8,
    point: list[float] | None = None,
    press_n: float = 0.0,
) -> dict[str, Any]:
    line = _direction(axis)
    if abs(angle_deg) < 1.5:
        raise ToolError("invalid_arguments", "angle_deg must be at least 1.5 degrees either way.")
    turned, tight = (
        skills.Outcome(True, "turned", LOOK),
        skills.Outcome(False, "torque_limit", "It is tight or blocked. " + LOOK),
    )
    if by := _by_position(ctx, "turn_part", turned, tight, axis=line, angle_deg=angle_deg, point=point):
        return by
    robot = ctx.require_robot()
    if point is None:
        pose = robot.get_state().tcp_pose
        if pose is None:
            raise ToolError("unsupported", f"{robot.name} does not report a TCP pose.")
        point, _ = effective_pose_from_default(pose.position, pose.quaternion, current_config(ctx, robot))
    skill = skills.Turn(
        line,
        angle_rad=math.radians(angle_deg),
        max_torque_nm=max_torque_nm,
        press_n=press_n,
        max_force_n=float(ctx.services.config.safety.max_contact_force_n),
        max_travel_m=0.05,
        time_limit_s=SKILL_TIME_S,
    )
    skill.point = np.asarray(point, dtype=float)
    report = _run(ctx, "turn_part", lambda arm, bias: skills.run_skill(arm, skill, bias=bias), axis=line)
    if report["result"] == "joint_limit":
        report["next_step"] = "Open the gripper, turn the hand back, grasp again and repeat for the rest of the angle."
    return report


def _slide_contact(
    ctx: ToolContext, move: list[float], normal: list[float], press_n: float = 3.0, speed_m_s: float = 0.03
) -> dict[str, Any]:
    axis = _direction(normal)
    path = np.asarray(move, dtype=float)
    path = path - float(path @ np.asarray(axis)) * np.asarray(axis)
    if float(np.linalg.norm(path)) < 0.002:
        raise ToolError("invalid_arguments", "move must lead at least 0.002 m along the surface, not into it.")
    if (robot := _position_arm(ctx)) is not None:
        _limit(ctx, 2.0 * press_n)
        home, facing = _tcp(robot)
        note = "This arm feels no hand force, so it pressed and slid by position in small steps."
        if _step_towards(robot, home + np.asarray(axis) * 0.03, facing):
            return _position_report(
                ctx,
                robot,
                "slide_contact",
                skills.Outcome(False, "no_contact", "Nothing was touched. Start closer to the surface."),
                moved_m=0.03,
                note=note,
            )
        surface, _ = _tcp(robot)
        reached = _step_towards(robot, surface + path, facing)
        end, _ = _tcp(robot)
        along = float((end - surface) @ (path / np.linalg.norm(path)))
        outcome = (
            skills.Outcome(True, "slid", "Look to confirm the result.")
            if reached or along >= float(np.linalg.norm(path)) - 0.0015
            else skills.Outcome(False, "blocked", CORRECT)
        )
        return _position_report(ctx, robot, "slide_contact", outcome, moved_m=along, note=note)
    skill = skills.Slide(
        axis,
        path=np.asarray(move, dtype=float),
        press_n=press_n,
        speed=speed_m_s,
        max_force_n=_limit(ctx, 2.0 * press_n),  # friction adds to the push
        max_travel_m=0.03,
        time_limit_s=SKILL_TIME_S,
    )
    return _run(ctx, "slide_contact", lambda arm, bias: skills.run_skill(arm, skill, bias=bias), move=move)


def _vector(text: str) -> dict[str, Any]:
    return {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3, "description": text}


_RETURNS = (
    "ok, result, next_step, moved_m, side_moved_m, turned_deg, push_n, side_force_n, torque_nm, peak_force_n, "
    "tcp_position_m"
)
_COMMON = (
    " On an arm that feels the force on its hand it stops by itself at the force limit, when the part slips or when "
    "the arm cannot go on. On an arm without that sensor it works by position in small steps, stopping when a step "
    "is not reached. ok means that the motion ended as intended; look to confirm the task."
)
_DIRECTION = "Direction of the motion [x, y, z] in the base frame."


def contact_tools() -> list[Tool]:
    """Return the force skills."""

    def tool(
        name: str, handler: Callable[..., dict[str, Any]], text: str, args: dict[str, Any], needed: list[str]
    ) -> Tool:
        return Tool(
            name=name,
            category="control",
            destructive=True,
            description=text + _COMMON,
            input_schema=tool_schema(args, required=needed),
            handler=handler,
            returns=_RETURNS,
            side_effects="Moves the arm in contact with a limited force and leaves it holding still without pushing.",
            timeout_s=180.0,
        )

    push = prop("number", "Push in N. Leave it out to use what the grip can carry.", minimum=1.0, maximum=60.0)
    return [
        tool(
            "plug_in",
            _plug_in,
            "Put a held plug or part into its opening: go straight, search in a small spiral when blocked, then push "
            "in. Start in line with the opening, just in front of it.",
            {
                "direction": _vector(_DIRECTION),
                "distance_m": prop(
                    "number", "Way from here until the part is fully in (m).", minimum=0.002, maximum=0.1
                ),
                "push_n": push,
                "search_radius_m": prop(
                    "number", "How far to search sideways (m).", minimum=0.001, maximum=0.01, default=0.005
                ),
            },
            ["direction", "distance_m"],
        ),
        tool(
            "search_hole",
            _search_hole,
            "Press a held part lightly on a surface and spiral outwards until it drops into an opening.",
            {
                "direction": _vector(_DIRECTION),
                "radius_m": prop("number", "How far to search (m).", minimum=0.001, maximum=0.01, default=0.005),
                "press_n": prop("number", "Light push (N).", minimum=1.0, maximum=10.0, default=LIGHT_PUSH_N),
                "max_distance_m": prop(
                    "number", "Longest way to the surface (m).", minimum=0.002, maximum=0.1, default=0.03
                ),
            },
            ["direction"],
        ),
        tool(
            "insert_part",
            _insert_part,
            "Push a held part into an opening it is already in line with, giving way sideways.",
            {
                "direction": _vector(_DIRECTION),
                "distance_m": prop(
                    "number", "Way from here until the part is fully in (m).", minimum=0.002, maximum=0.1
                ),
                "push_n": push,
            },
            ["direction", "distance_m"],
        ),
        tool(
            "press_part",
            _press_part,
            "Press a button, switch, latch, clip or lid until the force is reached or it clicks.",
            {
                "direction": _vector(_DIRECTION),
                "force_n": prop("number", "Push to reach (N).", minimum=1.0, maximum=60.0, default=5.0),
                "max_distance_m": prop("number", "Longest way (m).", minimum=0.002, maximum=0.1, default=0.03),
                "hold_s": prop("number", "How long to hold the push (s).", minimum=0.0, maximum=5.0, default=0.3),
            },
            ["direction"],
        ),
        tool(
            "pull_part",
            _pull_part,
            "Pull a held plug, handle or drawer over a distance with a limited force. It follows sideways, so a "
            "handle may lead it.",
            {
                "direction": _vector(_DIRECTION),
                "distance_m": prop("number", "How far to pull (m).", minimum=0.002, maximum=0.2),
                "force_n": prop("number", "Strongest pull (N).", minimum=1.0, maximum=60.0, default=8.0),
            },
            ["direction", "distance_m"],
        ),
        tool(
            "pull_test",
            _pull_test,
            "Tug lightly on a part that should have locked in place, before letting go. ok means that it resisted; a loose part comes out by about 0.002 m.",
            {
                "direction": _vector("Direction out of the opening [x, y, z] in the base frame."),
                "force_n": prop("number", "Pull (N).", minimum=1.0, maximum=20.0, default=3.0),
            },
            ["direction"],
        ),
        tool(
            "turn_part",
            _turn_part,
            "Turn a held knob, valve, screwdriver or key about an axis until the angle or the torque limit.",
            {
                "axis": _vector("Axis to turn about [x, y, z] in the base frame, right-hand rule."),
                "angle_deg": prop("number", "Angle; negative turns the other way.", minimum=-180.0, maximum=180.0),
                "max_torque_nm": prop("number", "Torque to stop at (N*m).", minimum=0.05, maximum=5.0, default=0.8),
                "point": _vector("A point on the axis (m). Default: the gripper."),
                "press_n": prop("number", "Push along the axis meanwhile (N).", minimum=0.0, maximum=20.0, default=0.0),
            },
            ["axis", "angle_deg"],
        ),
        tool(
            "slide_contact",
            _slide_contact,
            "Slide along a surface while pressing with a constant force, for wiping or feeling along an edge.",
            {
                "move": _vector("Way along the surface [x, y, z] in m."),
                "normal": _vector("Direction to press [x, y, z], into the surface."),
                "press_n": prop("number", "Push (N).", minimum=1.0, maximum=20.0, default=3.0),
                "speed_m_s": prop("number", "Speed (m/s).", minimum=0.005, maximum=0.08, default=0.03),
            },
            ["move", "normal"],
        ),
    ]
