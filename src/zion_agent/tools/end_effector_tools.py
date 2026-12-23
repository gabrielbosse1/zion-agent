"""Script-scoped end-effector / IK configuration tools.

Available as normal Python functions inside Code-as-Policy scripts
(``configure_end_effector(...)``, ``get_end_effector_config()``,
``reset_end_effector_config()``).  The configuration is stored in the
per-execution :class:`~zion_agent.robots.end_effector.ScriptConfigContext`
attached to the tool context; it is never written to the robot adapter,
configuration files or global defaults, and is discarded automatically when
the script finishes (success, exception, timeout, cancellation or crash).

Calling these tools outside a Code-as-Policy execution (e.g. directly from the
UI/LLM) fails with ``not_in_script`` — temporary modifications only make sense
inside one script.
"""

from __future__ import annotations

from typing import Any

from ..robots.base import RobotError
from ..robots.end_effector import EndEffectorConfigError, current_config
from .base import Tool, ToolContext, ToolError, prop, tool_schema


def _script_ctx(ctx: ToolContext) -> Any:
    sc = getattr(ctx, "script_config", None)
    if sc is None:
        raise ToolError(
            "not_in_script",
            "End-effector configuration is strictly script-scoped. Call configure_end_effector / "
            "reset_end_effector_config inside an execute_python or run_script Code-as-Policy script; "
            "outside scripts the robot always uses its default configuration.",
        )
    return sc


def _wrap_err(exc: EndEffectorConfigError) -> None:
    raise ToolError(exc.code, exc.message, exc.details) from exc


def _frame_help() -> dict[str, Any]:
    return {
        "default_tcp_frame": (
            "The connected robot's default TCP frame as reported by get_robot_capabilities/get_tcp_pose "
            "(including its reported approach and finger axes). Inspect those reported axes rather than "
            "assuming a particular model layout."
        ),
        "effective_tcp_frame": (
            "While a script configuration is active, all pose-taking tools and get_tcp_pose operate on "
            "the effective TCP frame: T_base_eff = T_base_default * T_offset, where T_offset has "
            "translation tcp_offset_m expressed in the DEFAULT TCP frame and rotation "
            "Rz(yaw)*Ry(pitch)*Rx(roll) from tcp_rotation_rpy_deg. Example: tcp_offset_m=[0.08,0,0] "
            "places the effective TCP 8 cm further along the gripper approach axis."
        ),
        "tool_geometry_frame": (
            "Tool collision primitives are specified in the EFFECTIVE TCP frame with center_m and "
            "orientation_rpy_deg (Rz*Ry*Rx) and are transformed to world coordinates for "
            "check_collision, plan_trajectory and move_* validation."
        ),
        "units": "metres and degrees; RPY is intrinsic XYZ (Rz*Ry*Rx) in the stated frame.",
    }


def _config_payload(cfg: Any, robot: Any, *, message: str = "") -> dict[str, Any]:
    caps = None
    try:
        caps = robot.get_capabilities()
    except RobotError:
        caps = None
    out: dict[str, Any] = {
        "robot_id": getattr(robot, "robot_id", ""),
        "active_config": cfg.to_dict(),
        "frames": _frame_help(),
        "scoped_to_current_script": True,
        "note": (
            "Temporary: automatically discarded when this script finishes. Every new script "
            "starts from the robot's default configuration."
        ),
    }
    if caps is not None:
        out["robot_default"] = {
            "end_effector": caps.end_effector,
            "supports_collision_checking": caps.supports_collision_checking,
        }
    if message:
        out["message"] = message
    return out


def _get_end_effector_config(ctx: ToolContext) -> dict[str, Any]:
    _script_ctx(ctx)
    robot = ctx.require_robot()
    try:
        cfg = current_config(ctx, robot)
    except ToolError:
        raise
    return _config_payload(cfg, robot)


def _configure_end_effector(
    ctx: ToolContext,
    name: str | None = None,
    tcp_offset_m: list[float] | None = None,
    tcp_rotation_rpy_deg: list[float] | None = None,
    tool_geometry: list[dict[str, Any]] | None = None,
    ik_options: dict[str, Any] | None = None,
    constraints: dict[str, Any] | None = None,
    replace_all: bool = False,
) -> dict[str, Any]:
    sc = _script_ctx(ctx)
    robot = ctx.require_robot()
    try:
        cfg = sc.update(
            robot,
            name=name,
            tcp_offset_m=tcp_offset_m,
            tcp_rotation_rpy_deg=tcp_rotation_rpy_deg,
            tool_geometry=tool_geometry,
            ik_options=ik_options,
            constraints=constraints,
            replace_all=bool(replace_all),
        )
    except EndEffectorConfigError as exc:
        _wrap_err(exc)
        raise AssertionError("unreachable")
    ctx.emit(
        "script.end_effector_config_updated",
        {
            "robot_id": robot.robot_id,
            "config": cfg.summary(),
        },
        source="python",
    )
    return _config_payload(
        cfg,
        robot,
        message=(
            "Temporary end-effector configuration applied for this script only. "
            "It is automatically discarded when the script ends."
        ),
    )


def _reset_end_effector_config(ctx: ToolContext) -> dict[str, Any]:
    sc = _script_ctx(ctx)
    robot = ctx.require_robot()
    try:
        cfg = sc.reset(robot)
    except EndEffectorConfigError as exc:
        _wrap_err(exc)
        raise AssertionError("unreachable")
    ctx.emit(
        "script.end_effector_config_updated",
        {
            "robot_id": robot.robot_id,
            "config": cfg.summary(),
            "reset": True,
        },
        source="python",
    )
    return _config_payload(
        cfg, robot, message="Restored the robot's default end-effector configuration for this script."
    )


def end_effector_tools() -> list[Tool]:
    """Build script-scoped end-effector / IK configuration tools."""
    return [
        Tool(
            name="configure_end_effector",
            category="control",
            description=(
                "SCRIPT-SCOPED (only callable inside execute_python / run_script): temporarily adjust the "
                "effective TCP, tool collision geometry and IK/motion settings for the CURRENT script. "
                "Fields are partial updates: omitted fields keep their current value; pass tool_geometry=[] "
                "or ik_options={} to clear, or replace_all=true to start from robot defaults. "
                "tcp_offset_m [x,y,z] metres is the effective TCP position relative to the robot's DEFAULT "
                "TCP, expressed in the default TCP frame reported by get_robot_capabilities/get_robot_state; tcp_rotation_rpy_deg "
                "[roll,pitch,yaw] degrees rotates the effective TCP relative to the default TCP (Rz*Ry*Rx). "
                "While active, pose tools (get_tcp_pose, solve_ik, move_to_pose, move_linear, move_relative, "
                "plan_trajectory, move_trajectory, check_collision) interpret poses in the EFFECTIVE TCP "
                "frame and convert them to the robot flange/default TCP before IK. tool_geometry is a list "
                "(max 8) of collision primitives {type: box|sphere|cylinder|capsule, size_m, center_m, "
                "orientation_rpy_deg, name} in the effective TCP frame; sizes are box half-extents "
                "[hx,hy,hz], sphere [radius], cylinder/capsule [radius, half_height]. They are included in "
                "collision checking and trajectory validation (requires a robot with a geometric collision "
                "model). ik_options accepts position_tolerance_m, rotation_tolerance_rad, orientation_weight, "
                "damping, max_iterations, max_step_rad, try_ready_seed. constraints may only TIGHTEN safety: "
                "max_joint_travel_deg, min_limit_margin_deg (>= default), max_velocity_deg_s, "
                "max_acceleration_deg_s2. The configuration is isolated to this script and is automatically "
                "discarded when it ends (success, exception, timeout, cancellation or crash); the robot's "
                "permanent configuration is never modified."
            ),
            input_schema=tool_schema(
                {
                    "name": prop("string", "Optional label for this configuration.", maxLength=60),
                    "tcp_offset_m": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 3,
                        "maxItems": 3,
                        "description": "Effective TCP position offset [x,y,z] in metres, expressed in the default TCP frame.",
                    },
                    "tcp_rotation_rpy_deg": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 3,
                        "maxItems": 3,
                        "description": "Effective TCP rotation [roll,pitch,yaw] degrees relative to the default TCP frame (Rz*Ry*Rx).",
                    },
                    "tool_geometry": {
                        "type": "array",
                        "maxItems": 8,
                        "description": "Collision primitives attached to the effective TCP frame.",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["type", "size_m"],
                            "properties": {
                                "name": {"type": "string", "maxLength": 40, "description": "Primitive label."},
                                "type": {
                                    "type": "string",
                                    "enum": ["box", "sphere", "cylinder", "capsule"],
                                    "description": "Primitive shape.",
                                },
                                "size_m": {
                                    "type": "array",
                                    "items": {"type": "number"},
                                    "minItems": 1,
                                    "maxItems": 3,
                                    "description": "box: half extents [hx,hy,hz]; sphere: [radius]; cylinder/capsule: [radius, half_height].",
                                },
                                "center_m": {
                                    "type": "array",
                                    "items": {"type": "number"},
                                    "minItems": 3,
                                    "maxItems": 3,
                                    "description": "Primitive centre in the effective TCP frame (metres).",
                                },
                                "orientation_rpy_deg": {
                                    "type": "array",
                                    "items": {"type": "number"},
                                    "minItems": 3,
                                    "maxItems": 3,
                                    "description": "Primitive orientation relative to the effective TCP frame (degrees, Rz*Ry*Rx).",
                                },
                            },
                        },
                    },
                    "ik_options": {
                        "type": "object",
                        "additionalProperties": False,
                        "description": "Temporary IK tuning overrides (validated).",
                        "properties": {
                            "position_tolerance_m": {"type": "number", "minimum": 0.0005, "maximum": 0.05},
                            "rotation_tolerance_rad": {"type": "number", "minimum": 0.005, "maximum": 0.5},
                            "orientation_weight": {"type": "number", "minimum": 0.05, "maximum": 2.0},
                            "damping": {"type": "number", "minimum": 0.001, "maximum": 1.0},
                            "max_iterations": {"type": "integer", "minimum": 10, "maximum": 500},
                            "max_step_rad": {"type": "number", "minimum": 0.005, "maximum": 1.0},
                            "try_ready_seed": {"type": "boolean"},
                        },
                    },
                    "constraints": {
                        "type": "object",
                        "additionalProperties": False,
                        "description": "Optional motion constraints; may only make motion safer than the robot/global defaults.",
                        "properties": {
                            "max_joint_travel_deg": {"type": "number", "minimum": 0.1, "maximum": 360.0},
                            "min_limit_margin_deg": {"type": "number", "minimum": 0.0, "maximum": 45.0},
                            "max_velocity_deg_s": {"type": "number", "minimum": 0.5, "maximum": 360.0},
                            "max_acceleration_deg_s2": {"type": "number", "minimum": 1.0, "maximum": 5000.0},
                        },
                    },
                    "replace_all": prop(
                        "boolean",
                        "Start from the robot's default configuration before applying the given fields.",
                        default=False,
                    ),
                }
            ),
            handler=_configure_end_effector,
            side_effects="Updates only the current script execution's temporary end-effector configuration; never modifies the robot, files or global defaults.",
            returns="robot_id, active_config{name, tcp_offset_m, tcp_rotation_rpy_deg, tool_geometry, ik_options, constraints, is_default, default_tcp_frame}, frames{...}, robot_default, scoped_to_current_script=true, note",
        ),
        Tool(
            name="get_end_effector_config",
            category="observation",
            description=(
                "Inspect the CURRENT script-scoped end-effector / IK configuration (effective TCP offset and "
                "rotation, tool collision geometry, IK options, tightened constraints) together with frame "
                "conventions and the robot's default end-effector descriptions. Every new script starts from "
                "the robot's default configuration (is_default=true)."
            ),
            input_schema=tool_schema(),
            handler=_get_end_effector_config,
            returns="robot_id, active_config{...is_default}, frames{default_tcp_frame, effective_tcp_frame, tool_geometry_frame, units}, robot_default{end_effector, supports_collision_checking}",
        ),
        Tool(
            name="reset_end_effector_config",
            category="control",
            description=(
                "Reset the current script's temporary end-effector / IK configuration back to the robot's "
                "default configuration (offset/rotation zero, no tool geometry, no IK overrides/constraints). "
                "Script-scoped: only affects the running script."
            ),
            input_schema=tool_schema(),
            handler=_reset_end_effector_config,
            side_effects="Clears only the current script execution's temporary end-effector configuration.",
            returns="robot_id, active_config{...is_default=true}, frames{...}, robot_default, message",
        ),
    ]
