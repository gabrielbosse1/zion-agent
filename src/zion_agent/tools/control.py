"""Direct control tools: joint motion, end-effector IK motion, gripper, safe poses, stop, wait, reset.

End-effector (TCP) control
--------------------------
``solve_ik``          compute a joint solution for a target pose without moving the robot.
``move_to_pose``      IK + joint-space motion to a target pose.
``move_linear``       straight-line TCP motion (linear position, slerped orientation).
``move_relative``     offset the TCP from its current pose (optionally rotating it).

Gripper orientation convention (identical for all end-effector tools)
---------------------------------------------------------------------
The active TCP frame and its approach/finger axes are those reported by
get_robot_capabilities/get_robot_state.  Orientation arguments are resolved in the
base frame using this convention:

* ``approach_pitch_deg`` (0..180) – angle of the approach axis measured from **straight up**:
    0   = pointing straight up (+Z)
    90  = horizontal, parallel to the table
    135 = 45° below horizontal (pointing down toward the table at 45°)
    180 = straight down, vertically into the table
  ``approach_yaw_deg`` picks the horizontal direction the gripper leans toward:
    0 = +X (forward), 90 = +Y (left), 180 = −X (back), −90 = −Y (right).
  ``roll_deg`` spins the gripper about its approach axis (0 keeps the fingers opening
  horizontally, symmetric to the lean direction).
* ``approach_direction`` – explicit world-frame unit vector ``[x, y, z]`` the gripper points
  along (e.g. ``[0, 0, -1]`` straight down). Converted to pitch/yaw with roll 0.
* ``quaternion`` – full orientation ``[w, x, y, z]`` (any roll).
* ``euler_rpy_deg`` – ``[roll, pitch, yaw]`` in degrees (intrinsic XYZ, R = Rz·Ry·Rx).
* ``keep_orientation=true`` – keep the current TCP orientation (``move_to_pose``) or keep
  it while translating (``move_relative`` / default of ``move_linear``).
* nothing – position-only IK (orientation unconstrained) for ``solve_ik`` / ``move_to_pose``.

Joint conventions: arm joints in **degrees** (robot joint frame reported by the robot); in ``move_to_joints`` /
``move_joint`` the ``gripper`` target is an **open percentage** (0 closed .. 100 open).
"""

from __future__ import annotations

import logging
import math
from typing import Any

from ..mathutil import (
    approach_angles_from_direction,
    approach_quat,
    euler_rpy_to_quat,
    quat_mul,
    quat_normalize,
    quat_rotate,
)
from ..robots.base import (
    ARM_JOINT_NAMES,
    GRIPPER_RAW_DEG_MAX,
    CommandResult,
    RobotError,
    normalize_joint_name,
)
from ..robots.end_effector import (
    current_config,
    default_pose_from_effective,
    effective_constraint,
    effective_pose_from_default,
    merge_ik_options,
)
from ..robots.system import stop_arms
from ..sim2real import MODEL_ORIGINS
from .base import Tool, ToolContext, ToolError, prop, raise_robot_error, tool_schema

logger = logging.getLogger(__name__)

# Human/LLM readable convention text reused in tool descriptions and outputs.
ORIENTATION_CONVENTION = (
    "Inspect get_robot_capabilities/get_robot_state for the active TCP frame and its approach/finger axes. "
    "approach_pitch_deg is measured from straight UP: 0 = pointing up (+Z), 90 = horizontal, "
    "135 = 45 degrees BELOW horizontal, 180 = straight DOWN. approach_yaw_deg picks the horizontal direction: "
    "0 = +X forward, 90 = +Y left, 180 = -X back, -90 = -Y right. roll_deg spins the tool about its approach "
    "axis. Alternatively pass approach_direction [x,y,z] (world vector the tool points along), "
    "quaternion [w,x,y,z], euler_rpy_deg [roll,pitch,yaw], keep_orientation=true (keep current TCP orientation), "
    "or none of them (position-only IK, orientation free). Every result reports the resolved orientation object."
)


# Canonical implementation lives in tools.base; the alias keeps existing call sites.
_raise_robot_error = raise_robot_error


def _pct_to_raw(pct: float) -> float:
    return float(min(100.0, max(0.0, pct))) / 100.0 * GRIPPER_RAW_DEG_MAX


def _normalize_joint_for_robot(robot: Any, name: str) -> str:
    """Resolve a joint name/alias through the active robot adapter (B601 or generic)."""
    try:
        if robot is not None and hasattr(robot, "normalize_joint_name"):
            return str(robot.normalize_joint_name(name))
        return normalize_joint_name(name)
    except RobotError as exc:
        raise ToolError(exc.code, exc.message, exc.details) from exc


def ctx_timeout(ctx: ToolContext) -> float:
    cfg = getattr(ctx.services, "config", None)
    return float(getattr(getattr(cfg, "execution", None), "robot_motion_timeout_s", 20.0))


def _motion_result(
    ctx: ToolContext,
    robot: Any,
    res: CommandResult,
    tool: str,
    targets: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert a CommandResult to a tool payload and publish a ``robot.command`` event."""
    data = res.to_dict()
    if extra:
        data.update(extra)
    data["robot_id"] = robot.robot_id
    ctx.emit(
        "robot.command",
        {
            "robot_id": robot.robot_id,
            "tool": tool,
            "targets": targets or {},
            "ok": res.ok,
            "reached": res.reached,
            "message": res.message,
            "error": res.error,
            "duration_ms": res.duration_ms,
            **({"targets_deg": extra["targets_deg"]} if extra and "targets_deg" in extra else {}),
        },
        source="control",
    )
    return data


def _do_command(
    robot: Any,
    positions_deg: dict[str, float],
    duration_s: float | None,
    timeout_s: float,
    max_velocity_deg_s: float | None,
) -> CommandResult:
    try:
        return robot.command_joints(
            positions_deg, duration_s=duration_s, timeout_s=timeout_s, max_velocity_deg_s=max_velocity_deg_s
        )
    except RobotError as exc:
        _raise_robot_error(exc)
        raise AssertionError("unreachable")


def _safety_dict(ctx: ToolContext, ee_config: Any = None) -> dict[str, Any]:
    """Read the configured safety gates (tightened by script constraints when active)."""
    safety = getattr(getattr(ctx.services, "config", None), "safety", None)
    out = {
        "check_collisions": bool(getattr(safety, "check_collisions", True)),
        "collision_margin_m": float(getattr(safety, "collision_margin_m", 0.005)),
        "max_joint_travel_deg": float(getattr(safety, "max_joint_travel_deg", 270.0)),
        "min_limit_margin_deg": float(getattr(safety, "min_limit_margin_deg", 0.0)),
        "max_velocity_deg_s": float(getattr(safety, "max_velocity_deg_s", 60.0)),
        "max_acceleration_deg_s2": float(getattr(safety, "max_acceleration_deg_s2", 240.0)),
        "require_collision_model_for_cartesian": bool(getattr(safety, "require_collision_model_for_cartesian", True)),
        "table_safety_z_m": float(getattr(safety, "table_safety_z_m", 0.105)),
    }
    if ee_config is not None:
        for k in ("max_joint_travel_deg", "min_limit_margin_deg", "max_velocity_deg_s", "max_acceleration_deg_s2"):
            out[k] = effective_constraint(ee_config, out, k)
    return out


def _effective_motion_limits(
    safety: dict[str, Any], max_velocity_deg_s: float | None = None, max_acceleration_deg_s2: float | None = None
) -> tuple[float, float]:
    """Clamp requested motion limits to the configured safety limits (never loosen)."""
    vmax = float(safety["max_velocity_deg_s"])
    if max_velocity_deg_s is not None:
        vmax = min(vmax, float(max_velocity_deg_s))
    amax = float(safety["max_acceleration_deg_s2"])
    if max_acceleration_deg_s2 is not None:
        amax = min(amax, float(max_acceleration_deg_s2))
    return max(vmax, 1e-6), max(amax, 1e-6)


def _minimum_safe_duration(
    ctx: ToolContext,
    robot: Any,
    start_deg: dict[str, float],
    target_deg: dict[str, float],
    safety: dict[str, Any],
    vmax: float,
    amax: float,
) -> float:
    """Minimum duration keeping joint speed/acceleration under the safe limits.

    Uses a conservative cosine-profile peak estimate (peak velocity ~1.875*D/T
    for a minimum-jerk profile and peak acceleration ~4*D/T^2).  Gripper raw
    motion uses the configured gripper velocity bound.  Returns seconds (0 when
    no joint moves).
    """
    try:
        caps = robot.get_capabilities()
        arm_names = set(caps.arm_joint_names or ARM_JOINT_NAMES)
        gripper_name = caps.gripper_joint
    except Exception:
        arm_names = set(ARM_JOINT_NAMES)
        gripper_name = "gripper"
    max_delta = 0.0
    for j, v in target_deg.items():
        if j in arm_names:
            max_delta = max(max_delta, abs(float(v) - float(start_deg.get(j, 0.0))))
    t_v = 1.875 * max_delta / max(vmax, 1e-6) if max_delta > 0 else 0.0
    t_a = math.sqrt(4.0 * max_delta / max(amax, 1e-6)) if max_delta > 0 else 0.0
    t_g = 0.0
    if gripper_name and gripper_name in target_deg and gripper_name in start_deg:
        cfg = getattr(getattr(ctx.services, "config", None), "hardware", None)
        gvel = float(getattr(cfg, "rebot_max_gripper_velocity_deg_s", 120.0) or 120.0)
        gd = abs(float(target_deg[gripper_name]) - float(start_deg[gripper_name]))
        t_g = gd / max(gvel, 1e-6)
    return max(t_v, t_a, t_g)


def _safe_motion_duration(
    ctx: ToolContext,
    robot: Any,
    target_deg: dict[str, float],
    safety: dict[str, Any],
    *,
    requested_duration_s: float | None = None,
    max_velocity_deg_s: float | None = None,
    max_acceleration_deg_s2: float | None = None,
    start_deg: dict[str, float] | None = None,
) -> tuple[float, dict[str, Any]]:
    """Return a safe effective duration + timing metadata for a joint target.

    Requested shorter durations are extended to the minimum duration that keeps
    the motion within the velocity/acceleration limits; requested limits can
    only tighten the configured safety limits.  Refuses motions that would need
    > 30 s under the tightened limits instead of silently violating them.
    """
    vmax, amax = _effective_motion_limits(safety, max_velocity_deg_s, max_acceleration_deg_s2)
    try:
        start = dict(start_deg) if start_deg is not None else dict(robot.get_state().joint_positions_deg)
    except RobotError as exc:
        _raise_robot_error(exc)
        raise AssertionError("unreachable")
    min_d = _minimum_safe_duration(ctx, robot, start, target_deg, safety, vmax, amax)
    if min_d > 30.0:
        ctx.emit(
            "robot.motion_refused",
            {
                "robot_id": getattr(robot, "robot_id", ""),
                "label": "duration_limit",
                "violations": ["velocity_limit"],
                "minimum_safe_duration_s": round(min_d, 3),
            },
            source="control",
        )
        raise ToolError(
            "unsafe_motion",
            f"Motion refused: respecting the velocity/acceleration safety limits requires ~{min_d:.1f} s "
            "(longer than the 30 s maximum per command). Split the motion into smaller steps.",
            details={
                "violations": ["velocity_limit"],
                "minimum_safe_duration_s": round(min_d, 3),
                "max_velocity_deg_s": vmax,
                "max_acceleration_deg_s2": amax,
            },
        )
    requested = float(requested_duration_s) if requested_duration_s is not None else None
    effective = max(requested or 0.0, min_d)
    effective = max(effective, 0.02)
    meta = {
        "requested_duration_s": requested,
        "minimum_safe_duration_s": round(min_d, 4),
        "effective_duration_s": round(effective, 4),
        "duration_extended_for_safety": bool(requested is not None and effective > requested + 1e-6),
        "max_velocity_deg_s": round(vmax, 3),
        "max_acceleration_deg_s2": round(amax, 3),
    }
    return effective, meta


def _hardware_collision_gate(ctx: ToolContext, robot: Any, *, cartesian: bool) -> None:
    """Refuse Cartesian moves on hardware adapters without a geometric collision model."""
    if not cartesian:
        return
    safety = _safety_dict(ctx)
    if not safety["require_collision_model_for_cartesian"]:
        return
    caps = robot.get_capabilities()
    if caps.kind == "hardware" and not caps.supports_collision_checking:
        raise ToolError(
            "collision_model_unavailable",
            f"Refusing Cartesian motion on {robot.name}: the adapter has no geometric collision model, so "
            "collision safety cannot be established. Use move_to_joints with conservative limits or enable "
            "config.safety.require_collision_model_for_cartesian=false only with a human spotter.",
            details={"robot_id": robot.robot_id, "kind": caps.kind},
        )


def _validate_joint_target(
    ctx: ToolContext, robot: Any, target_joints: dict[str, float], *, label: str, enforce_travel: bool = True
) -> dict[str, Any]:
    """Validate a joint-space move (limits, travel, collision along interpolation) before motion.

    Returns a small summary dict; raises ``ToolError('unsafe_motion', ...)`` before any
    motion when a configured safety gate fails.
    """
    from .geometry import _safety, plan_joint_trajectory

    ee_cfg = current_config(ctx, robot)
    safety = _safety(ctx, ee_cfg)
    caps = robot.get_capabilities()
    if not caps.supports_collision_checking:
        return {
            "collision_checked": False,
            "collision_free": None,
            "end_effector_config": ee_cfg.summary() if not ee_cfg.is_default() else None,
        }
    # Collision-check overrides use gripper as open percent; tool targets use raw degrees.
    sim_target: dict[str, float] = {}
    for j, v in target_joints.items():
        if j == "gripper" or j.endswith("_gripper"):
            try:
                sim_target[j] = robot.gripper_raw_to_percent(float(v))
            except Exception:
                sim_target[j] = float(v)
        else:
            sim_target[j] = float(v)
    plan = plan_joint_trajectory(
        robot,
        sim_target,
        max_step_deg=15.0,
        check_collisions=bool(safety["check_collisions"]),
        collision_margin_m=safety["collision_margin_m"],
        max_joint_travel_deg=safety["max_joint_travel_deg"] if enforce_travel else None,
        min_limit_margin_deg=safety["min_limit_margin_deg"],
        end_effector_config=ee_cfg,
    )
    bad = [
        v
        for v in plan["violations"]
        if v in ("collision", "joint_travel") or v.startswith(("joint_limit", "limit_margin"))
    ]
    if bad:
        ctx.emit(
            "robot.motion_refused",
            {"robot_id": robot.robot_id, "label": label, "violations": bad, "collisions": plan["collisions"][:4]},
            source="control",
        )
        raise ToolError(
            "unsafe_motion",
            f"{label} refused before execution ({', '.join(bad)}). The robot did not move.",
            details={
                "violations": bad,
                "collisions": plan["collisions"][:4],
                "max_joint_travel_deg": plan["max_joint_travel_deg"],
            },
        )
    return {
        "collision_checked": plan["collision_checked"],
        "collision_free": plan["collision_free"],
        "end_effector_config": ee_cfg.summary() if not ee_cfg.is_default() else None,
    }


def _validate_linear_path(
    ctx: ToolContext, robot: Any, target_pos: list[float], target_quat: list[float] | None, *, max_step_m: float = 0.01
) -> dict[str, Any]:
    """Validate a straight-line TCP path (IK at sampled waypoints + collisions) before motion."""
    from ..mathutil import quat_angle_between, quat_normalize, quat_slerp
    from .geometry import _safety, plan_joint_trajectory

    ee_cfg = current_config(ctx, robot)
    safety = _safety(ctx, ee_cfg)
    caps = robot.get_capabilities()
    if not caps.supports_collision_checking:
        return {"collision_checked": False, "collision_free": None}
    try:
        state = robot.get_state()
    except RobotError as exc:
        _raise_robot_error(exc)
        raise AssertionError("unreachable")
    if state.tcp_pose is None:
        return {"collision_checked": False, "collision_free": None}
    p0 = [float(v) for v in state.tcp_pose.position]
    q0 = quat_normalize(list(state.tcp_pose.quaternion))
    q1 = quat_normalize(target_quat) if target_quat is not None else q0
    dist = math.dist(p0, target_pos)
    ang = quat_angle_between(q0, q1)
    n = max(1, int(math.ceil(dist / max(max_step_m, 1e-4))), int(math.ceil(ang / 0.08)))
    n = min(n, 40)
    seed = {j: float(state.joint_positions_deg.get(j, 0.0)) for j in caps.arm_joint_names}
    collisions: list[dict[str, Any]] = []
    path_ok = True
    final_ik: dict[str, float] | None = None
    for k in range(1, n + 1):
        s = k / float(n)
        wp_pos = [p0[i] + (target_pos[i] - p0[i]) * s for i in range(3)]
        wp_quat = quat_slerp(q0, q1, s)
        try:
            ik = robot.solve_ik(wp_pos, wp_quat, q_init_deg=seed, **merge_ik_options(ee_cfg))
        except RobotError as exc:
            _raise_robot_error(exc)
            raise AssertionError("unreachable")
        if not ik.converged:
            raise ToolError(
                "ik_unreachable",
                f"Straight-line path waypoint {k}/{n} is not reachable "
                f"({ik.position_error_m * 100:.2f} cm, {math.degrees(ik.rotation_error_rad):.1f} deg); the robot did not move.",
                details={"failed_waypoint": k - 1, "ik": ik.to_dict()},
            )
        seed = {j: float(ik.joint_positions_deg[j]) for j in caps.arm_joint_names}
        final_ik = seed
        if safety["check_collisions"]:
            try:
                rep = robot.check_collision(seed, margin_m=safety["collision_margin_m"], end_effector_config=ee_cfg)
            except RobotError:
                rep = {"supported": False}
            if rep.get("supported") and not rep.get("collision_free", True):
                path_ok = False
                collisions.append(
                    {
                        "waypoint": k,
                        "collisions": rep.get("collisions", []),
                        "self_collisions": rep.get("self_collisions", []),
                    }
                )
    if final_ik is not None:
        plan = plan_joint_trajectory(
            robot,
            final_ik,
            start_deg={j: float(state.joint_positions_deg.get(j, 0.0)) for j in caps.arm_joint_names},
            max_step_deg=15.0,
            check_collisions=False,
            max_joint_travel_deg=safety["max_joint_travel_deg"],
            min_limit_margin_deg=safety["min_limit_margin_deg"],
            end_effector_config=ee_cfg,
        )
        if any(v == "joint_travel" or v.startswith(("joint_limit", "limit_margin")) for v in plan["violations"]):
            ctx.emit(
                "robot.motion_refused",
                {"robot_id": robot.robot_id, "label": "move_linear", "violations": plan["violations"]},
                source="control",
            )
            raise ToolError(
                "unsafe_motion",
                f"Linear motion refused before execution ({', '.join(plan['violations'])}): solution would require "
                f"up to {plan['max_joint_travel_deg']:.1f} deg joint travel. The robot did not move.",
                details={"violations": plan["violations"], "max_joint_travel_deg": plan["max_joint_travel_deg"]},
            )
    if not path_ok:
        ctx.emit(
            "robot.motion_refused",
            {
                "robot_id": robot.robot_id,
                "label": "move_linear",
                "violations": ["collision"],
                "collisions": collisions[:4],
            },
            source="control",
        )
        raise ToolError(
            "unsafe_motion",
            "Linear motion refused before execution: the planned path collides with static environment or itself. "
            "The robot did not move.",
            details={"violations": ["collision"], "collisions": collisions[:4]},
        )
    return {"collision_checked": True, "collision_free": True, "final_ik_deg": final_ik}


def _preflight_pose(
    ctx: ToolContext, robot: Any, position: list[float], quaternion: list[float] | None, *, ee_config: Any = None
) -> dict[str, Any]:
    """Check IK safety (travel, limit margin, collision incl. tool geometry) before a Cartesian move.

    ``position`` / ``quaternion`` are in the DEFAULT (flange) TCP frame.  ``ee_config``
    is the active script-scoped configuration (for IK options, tool geometry and
    tightened constraints).
    """
    from .geometry import _rank_ik_solutions, _safety

    ee_cfg = ee_config if ee_config is not None else current_config(ctx, robot)
    safety = _safety(ctx, ee_cfg)
    _hardware_collision_gate(ctx, robot, cartesian=True)
    caps = robot.get_capabilities()
    opts = merge_ik_options(ee_cfg)
    try:
        state = robot.get_state()
        ref = {j: float(state.joint_positions_deg.get(j, 0.0)) for j in caps.arm_joint_names}
        sols = robot.find_ik_solutions(position, quaternion, **opts) if caps.supports_ik else []
    except RobotError as exc:
        _raise_robot_error(exc)
        raise AssertionError("unreachable")
    if not sols:
        return {
            "ranked": [],
            "chosen": None,
            "collision_checked": caps.supports_collision_checking,
            "end_effector_config": ee_cfg,
        }
    ranked = _rank_ik_solutions(ctx, robot, sols, ref, ee_config=ee_cfg)
    best = ranked[0]
    margin = best.get("limit_margin_deg")
    if margin is not None and margin < safety["min_limit_margin_deg"]:
        ctx.emit(
            "robot.motion_refused",
            {"robot_id": robot.robot_id, "label": "cartesian", "violations": ["limit_margin"]},
            source="control",
        )
        raise ToolError(
            "unsafe_motion",
            f"Refusing Cartesian move: best IK solution leaves only {margin:.2f} deg joint-limit margin "
            f"(minimum {safety['min_limit_margin_deg']:.2f} deg). The robot did not move.",
            details={"violations": ["limit_margin"], "ik": best},
        )
    if best.get("collision_free") is False:
        ctx.emit(
            "robot.motion_refused",
            {
                "robot_id": robot.robot_id,
                "label": "cartesian",
                "violations": ["collision"],
                "collisions": best.get("collisions", []),
            },
            source="control",
        )
        raise ToolError(
            "unsafe_motion",
            "Refusing Cartesian move: the best IK solution collides with static environment or itself "
            "(including script-scoped tool geometry), and no collision-free alternative was found. "
            "The robot did not move.",
            details={"violations": ["collision"], "ik": best, "alternatives": ranked[:4]},
        )
    if float(best.get("joint_travel_deg", 0.0)) > safety["max_joint_travel_deg"] + 1e-9:
        ctx.emit(
            "robot.motion_refused",
            {"robot_id": robot.robot_id, "label": "cartesian", "violations": ["joint_travel"]},
            source="control",
        )
        raise ToolError(
            "unsafe_motion",
            f"Refusing Cartesian move: IK solution requires {best['joint_travel_deg']:.1f} deg joint travel "
            f"(limit {safety['max_joint_travel_deg']:.1f} deg). Choose a closer pose or move joints in smaller steps.",
            details={"violations": ["joint_travel"], "ik": best, "alternatives": ranked[:4]},
        )
    if caps.supports_collision_checking and safety["check_collisions"]:
        path = _validate_joint_target(
            ctx,
            robot,
            {k: float(v) for k, v in best["joint_positions_deg"].items()},
            label="Cartesian move",
            enforce_travel=True,
        )
        best["path_collision_checked"] = path.get("collision_checked")
    return {
        "ranked": ranked,
        "chosen": best,
        "collision_checked": caps.supports_collision_checking,
        "end_effector_config": ee_cfg,
    }


# --------------------------------------------------------------------------- #
# Orientation resolution (grasp angle convention)
# --------------------------------------------------------------------------- #


def _orientation_props(*, default_keep_note: str = "", default_keep: bool = False) -> dict[str, Any]:
    """Schema properties shared by all end-effector tools."""
    return {
        "quaternion": prop(
            "array",
            "Full TCP orientation quaternion [w, x, y, z]. Overrides pitch/yaw/roll; mutually exclusive with them.",
            items={"type": "number"},
            minItems=4,
            maxItems=4,
        ),
        "euler_rpy_deg": prop(
            "array",
            "TCP orientation as [roll, pitch, yaw] degrees (intrinsic XYZ, world frame). Mutually exclusive with quaternion/pitch/yaw/roll.",
            items={"type": "number"},
            minItems=3,
            maxItems=3,
        ),
        "approach_pitch_deg": prop(
            "number",
            "Grasp angle from straight UP: 0 = pointing up, 90 = horizontal, 135 = 45 deg below horizontal, 180 = straight down. "
            + default_keep_note,
            minimum=0.0,
            maximum=180.0,
        ),
        "approach_yaw_deg": prop(
            "number",
            "Horizontal lean direction of the approach: 0 = +X (forward), 90 = +Y (left), 180 = -X (back), -90 = -Y (right). Only used with approach_pitch_deg.",
            minimum=-360.0,
            maximum=360.0,
        ),
        "roll_deg": prop(
            "number",
            "Spin about the approach axis in degrees. Only used with approach_pitch_deg.",
            minimum=-180.0,
            maximum=180.0,
        ),
        "approach_direction": prop(
            "array",
            "Explicit world-frame direction [x, y, z] the gripper points along (e.g. [0,0,-1] = straight down). Mutually exclusive with pitch/yaw/roll/quaternion.",
            items={"type": "number"},
            minItems=3,
            maxItems=3,
        ),
        "keep_orientation": prop(
            "boolean",
            "Keep the current TCP orientation (used only when no other orientation argument is given).",
            default=bool(default_keep),
        ),
    }


def _resolve_orientation(
    robot: Any,
    *,
    quaternion: Any = None,
    euler_rpy_deg: Any = None,
    approach_pitch_deg: float | None = None,
    approach_yaw_deg: float | None = None,
    roll_deg: float | None = None,
    approach_direction: Any = None,
    keep_orientation: bool = False,
    allow_keep: bool = True,
    ee_config: Any = None,
) -> tuple[list[float] | None, dict[str, Any]]:
    """Resolve orientation arguments into a quaternion (or ``None`` = orientation free).

    The returned quaternion describes the **effective TCP** orientation: when a
    script-scoped configuration is active its rotation offset is applied to the
    robot's default TCP orientation for ``keep_orientation`` (and explicit
    orientation arguments are interpreted in the effective TCP frame by the
    caller before conversion to the flange/default frame).

    Returns:
        ``(quaternion_wxyz | None, info)`` where ``info`` describes the resolved grasp
        orientation: mode, quaternion, world approach direction, pitch/yaw/roll and the
        convention reminder.  ``info['mode'] == 'free'`` when no orientation is constrained.

    Raises:
        ToolError: ``invalid_arguments`` for conflicting/invalid orientation arguments, or
            ``unsupported`` when ``keep_orientation`` is requested on a robot without TCP pose.
    """
    given = [
        name
        for name, val in (
            ("quaternion", quaternion),
            ("euler_rpy_deg", euler_rpy_deg),
            ("approach_pitch_deg", approach_pitch_deg),
            ("approach_direction", approach_direction),
        )
        if val is not None
    ]
    if len(given) > 1:
        raise ToolError(
            "invalid_arguments",
            f"Give at most one orientation specification, got: {', '.join(given)}. "
            "approach_yaw_deg/roll_deg only refine approach_pitch_deg.",
        )
    extra_angles_given = approach_yaw_deg is not None or roll_deg is not None
    q: list[float] | None = None
    mode = "free"
    pitch: float | None = None
    yaw: float | None = None
    roll: float | None = None

    if quaternion is not None:
        if not isinstance(quaternion, (list, tuple)) or len(quaternion) != 4:
            raise ToolError("invalid_arguments", "quaternion must be [w, x, y, z].")
        vals = [float(v) for v in quaternion]
        if not all(math.isfinite(v) for v in vals):
            raise ToolError("invalid_arguments", "quaternion must contain finite numbers.")
        norm = math.sqrt(sum(v * v for v in vals))
        if abs(norm - 1.0) > 0.1:
            raise ToolError("invalid_arguments", f"quaternion must be approximately unit length (norm={norm:.3f}).")
        q = [float(v) for v in quat_normalize(vals)]
        mode = "quaternion"
    elif euler_rpy_deg is not None:
        if not isinstance(euler_rpy_deg, (list, tuple)) or len(euler_rpy_deg) != 3:
            raise ToolError("invalid_arguments", "euler_rpy_deg must be [roll, pitch, yaw] in degrees.")
        r, p, yw = [math.radians(float(v)) for v in euler_rpy_deg]
        q = [float(v) for v in euler_rpy_to_quat(r, p, yw)]
        mode = "euler_rpy_deg"
    elif approach_direction is not None:
        if not isinstance(approach_direction, (list, tuple)) or len(approach_direction) != 3:
            raise ToolError("invalid_arguments", "approach_direction must be [x, y, z].")
        try:
            pitch, yaw = approach_angles_from_direction([float(v) for v in approach_direction])
        except ValueError as exc:
            raise ToolError("invalid_arguments", str(exc)) from exc
        roll = float(roll_deg or 0.0)
        q = [float(v) for v in approach_quat(pitch, yaw, roll)]
        mode = "approach_direction"
    elif approach_pitch_deg is not None or extra_angles_given:
        pitch = 90.0 if approach_pitch_deg is None else float(approach_pitch_deg)
        if not (0.0 <= pitch <= 180.0):
            raise ToolError("invalid_arguments", "approach_pitch_deg must be between 0 (up) and 180 (straight down).")
        yaw = float(approach_yaw_deg or 0.0)
        roll = float(roll_deg or 0.0)
        yaw_wrapped = ((yaw + 180.0) % 360.0) - 180.0
        yaw = 180.0 if yaw_wrapped == -180.0 else yaw_wrapped
        q = [float(v) for v in approach_quat(pitch, yaw, roll)]
        mode = "approach_pitch_deg"
    elif keep_orientation:
        if not allow_keep:
            raise ToolError("invalid_arguments", "keep_orientation is not supported by this tool.")
        if getattr(robot, "kind", "") == "mock" and robot.get_info().get("supports_cartesian") is False:
            pass
        try:
            state = robot.get_state()
        except RobotError as exc:
            _raise_robot_error(exc)
            raise AssertionError("unreachable")
        if state.tcp_pose is None:
            raise ToolError(
                "unsupported", f"{robot.name} does not report a TCP pose; cannot keep the current orientation."
            )
        q_raw = [float(v) for v in quat_normalize(state.tcp_pose.quaternion)]
        if ee_config is not None:
            q = [float(v) for v in quat_normalize(quat_mul(q_raw, ee_config.offset_quat()))]
        else:
            q = q_raw
        mode = "keep_current"

    if q is None:
        return None, {
            "mode": "free",
            "quaternion_wxyz": None,
            "approach_direction_world": None,
            "approach_pitch_deg": None,
            "approach_yaw_deg": None,
            "roll_deg": None,
            "note": "Position-only IK: orientation is unconstrained (the solver picks a feasible one). "
            "Use approach_pitch_deg/approach_yaw_deg/approach_direction/quaternion/keep_orientation to control the grasp orientation.",
        }
    direction = quat_rotate(q, [1.0, 0.0, 0.0])
    if mode in ("quaternion", "euler_rpy_deg", "keep_current"):
        dp, dy = approach_angles_from_direction(direction)
        pitch, yaw, roll = dp, dy, None
    info = {
        "mode": mode,
        "quaternion_wxyz": [round(float(v), 6) for v in q],
        "approach_direction_world": [round(float(v), 4) for v in direction],
        "approach_pitch_deg": round(float(pitch), 2) if pitch is not None else None,
        "approach_yaw_deg": round(float(yaw), 2) if yaw is not None else None,
        "roll_deg": round(float(roll), 2) if roll is not None else None,
        "convention": (
            "approach_direction_world is the unit vector the gripper points along (+X of TCP). "
            "pitch is from straight up: 0=up, 90=horizontal, 135=45 deg below horizontal, 180=straight down. "
            "yaw: 0=+X forward, 90=+Y left, 180=-X back, -90=-Y right."
        ),
    }
    return q, info


def _ik_options(
    ik_options: dict[str, Any] | None, *, pos_tol: float | None = None, rot_tol: float | None = None
) -> dict[str, Any]:
    out = {k: v for k, v in (ik_options or {}).items() if v is not None}
    if pos_tol is not None:
        out["position_tolerance_m"] = float(pos_tol)
    if rot_tol is not None:
        out["rotation_tolerance_rad"] = float(rot_tol)
    return out


# --------------------------------------------------------------------------- #
# Joint-space handlers
# --------------------------------------------------------------------------- #


def _move_to_joints(
    ctx: ToolContext,
    positions: dict[str, Any],
    duration_s: float | None = None,
    max_velocity_deg_s: float | None = None,
    timeout_s: float | None = None,
) -> dict[str, Any]:
    robot = ctx.require_robot()
    if not positions:
        raise ToolError("invalid_arguments", "positions must contain at least one joint target.")
    targets: dict[str, float] = {}
    for raw_name, value in positions.items():
        name = _normalize_joint_for_robot(robot, raw_name)
        if name == "gripper" or name.endswith("_gripper"):
            if not -0.5 <= float(value) <= 100.5:
                raise ToolError(
                    "invalid_arguments",
                    f"{raw_name} is given in percent, from 0 (closed) to 100 (open), not in degrees. Got {value}.",
                )
            targets[name] = robot.gripper_percent_to_raw(float(value))  # open percent -> raw joint target
        else:
            targets[name] = float(value)
    if duration_s is not None and duration_s <= 0:
        raise ToolError("invalid_arguments", "duration_s must be > 0 (or omitted for automatic duration).")
    limits = robot.get_joint_limits()
    requested_raw = dict(targets)
    pre = _validate_joint_target(ctx, robot, targets, label="move_to_joints")
    safety = _safety_dict(ctx, current_config(ctx, robot))
    eff_duration, timing = _safe_motion_duration(
        ctx,
        robot,
        targets,
        safety,
        requested_duration_s=duration_s,
        max_velocity_deg_s=max_velocity_deg_s,
    )
    res = _do_command(
        robot, targets, eff_duration, float(timeout_s or ctx_timeout(ctx)), float(timing["max_velocity_deg_s"])
    )
    ee_cfg = current_config(ctx, robot)
    extra_j = {
        "targets_deg": {k: round(v, 3) for k, v in requested_raw.items()},
        "safety": pre,
        "motion_timing": timing,
        "targets_note": "targets_deg uses raw gripper degrees for the gripper joint.",
    }
    if not ee_cfg.is_default():
        extra_j["end_effector_config"] = ee_cfg.summary()
    return _motion_result(
        ctx, robot, res, "move_to_joints", targets=_readable_targets(requested_raw, limits, robot), extra=extra_j
    )


def _readable_targets(
    targets_raw: dict[str, float], limits: dict[str, tuple[float, float]], robot: Any | None = None
) -> dict[str, float]:
    out: dict[str, float] = {}
    for k, v in targets_raw.items():
        if k == "gripper" or k.endswith("_gripper"):
            try:
                pct = robot.gripper_raw_to_percent(v) if robot is not None else v / GRIPPER_RAW_DEG_MAX * 100.0
            except Exception:
                pct = v / GRIPPER_RAW_DEG_MAX * 100.0
            out[k] = round(float(pct), 2)
        else:
            out[k] = round(v, 3)
    return out


def _move_joint(
    ctx: ToolContext, joint: str, position: float, duration_s: float | None = None, timeout_s: float | None = None
) -> dict[str, Any]:
    robot = ctx.require_robot()
    name = _normalize_joint_for_robot(robot, joint)
    return _move_to_joints(ctx, positions={name: float(position)}, duration_s=duration_s, timeout_s=timeout_s)


# --------------------------------------------------------------------------- #
# End-effector (IK) handlers
# --------------------------------------------------------------------------- #


def _require_cartesian(robot: Any) -> None:
    info = robot.get_info()
    if not info.get("supports_cartesian", False):
        raise ToolError(
            "unsupported",
            f"{robot.name} does not support end-effector (IK) control. Use move_to_joints / move_joint.",
        )


def _solve_ik(
    ctx: ToolContext,
    x: float,
    y: float,
    z: float,
    quaternion: list[float] | None = None,
    euler_rpy_deg: list[float] | None = None,
    approach_pitch_deg: float | None = None,
    approach_yaw_deg: float | None = None,
    roll_deg: float | None = None,
    approach_direction: list[float] | None = None,
    keep_orientation: bool = False,
    seed_joint_positions: dict[str, float] | None = None,
    max_iterations: int | None = None,
    position_tolerance_m: float | None = None,
    rotation_tolerance_rad: float | None = None,
    orientation_weight: float | None = None,
    try_restarts: bool = True,
) -> dict[str, Any]:
    robot = ctx.require_robot()
    _require_cartesian(robot)
    if keep_orientation:
        raise ToolError(
            "invalid_arguments",
            "keep_orientation is not applicable to solve_ik (which does not move the robot). Pass quaternion, "
            "euler_rpy_deg, approach_pitch_deg/yaw/roll, approach_direction, or omit all for position-only IK.",
        )
    ee_cfg = current_config(ctx, robot)
    q, info = _resolve_orientation(
        robot,
        quaternion=quaternion,
        euler_rpy_deg=euler_rpy_deg,
        approach_pitch_deg=approach_pitch_deg,
        approach_yaw_deg=approach_yaw_deg,
        roll_deg=roll_deg,
        approach_direction=approach_direction,
        keep_orientation=False,
        allow_keep=False,
        ee_config=ee_cfg,
    )
    target_eff = [float(x), float(y), float(z)]
    flange_pos, flange_q = default_pose_from_effective(target_eff, q, ee_cfg)
    info = {**info, "frame": "effective_tcp" if not ee_cfg.is_default() else "tcp"}
    seed: dict[str, float] | None = None
    if seed_joint_positions is not None:
        seed = {_normalize_joint_for_robot(robot, k): float(v) for k, v in seed_joint_positions.items()}
        bad = [k for k in seed if k not in robot.get_joint_limits()]
        if bad:
            raise ToolError("invalid_joint", f"Seed contains joints not on this robot: {bad}")
    else:
        try:
            state = robot.get_state()
            arm = list(robot.get_capabilities().arm_joint_names)
            seed = {j: float(state.joint_positions_deg[j]) for j in arm if j in state.joint_positions_deg}
        except RobotError:
            seed = None
    opts: dict[str, Any] = {}
    if max_iterations is not None:
        opts["max_iterations"] = int(max_iterations)
    if position_tolerance_m is not None:
        opts["position_tolerance_m"] = float(position_tolerance_m)
    if rotation_tolerance_rad is not None:
        opts["rotation_tolerance_rad"] = float(rotation_tolerance_rad)
    if orientation_weight is not None:
        opts["orientation_weight"] = float(orientation_weight)
    if not try_restarts:
        opts["try_ready_seed"] = False
    opts = merge_ik_options(ee_cfg, opts)
    if not (0.0 < float(opts.get("position_tolerance_m", 0.004)) <= 0.2):
        raise ToolError("invalid_arguments", "position_tolerance_m must be in (0, 0.2].")
    from .geometry import _rank_ik_solutions

    try:
        sols = robot.find_ik_solutions(flange_pos, flange_q, q_init_deg=seed, **opts)
        ik = robot.solve_ik(flange_pos, flange_q, q_init_deg=seed, **opts)
    except RobotError as exc:
        _raise_robot_error(exc)
        raise AssertionError("unreachable")
    data = ik.to_dict()
    try:
        ref = seed or {j: 0.0 for j in robot.get_capabilities().arm_joint_names}
        ranked = _rank_ik_solutions(ctx, robot, sols or ([ik] if ik.converged else []), ref, ee_config=ee_cfg)
    except Exception:  # pragma: no cover - metrics are auxiliary
        ranked = []
    chosen = ranked[0] if ranked else None
    if chosen is not None:
        for k in (
            "joint_positions_deg",
            "limit_margin_deg",
            "joint_travel_deg",
            "manipulability",
            "min_singular_value",
            "near_singularity",
            "collision_free",
            "collisions",
            "self_collisions",
            "min_clearance_m",
            "limit_margin_ok",
        ):
            if k in chosen:
                data[k] = chosen[k]
    ctx.emit(
        "robot.ik_solved",
        {
            "robot_id": robot.robot_id,
            "target": target_eff,
            "orientation_mode": info["mode"],
            "converged": data["converged"],
            "position_error_m": data["position_error_m"],
            "rotation_error_rad": data["rotation_error_rad"],
            "alternatives": len(ranked),
        },
        source="control",
    )
    out: dict[str, Any] = {
        "ok": bool(data["converged"]),
        "robot_id": robot.robot_id,
        "robot_moved": False,
        "target_position_m": target_eff,
        "flange_target_position_m": flange_pos,
        "flange_target_quaternion_wxyz": flange_q,
        "orientation": info,
        **data,
        "alternatives": [
            {
                k: e.get(k)
                for k in (
                    "rank",
                    "joint_positions_deg",
                    "joint_travel_deg",
                    "limit_margin_deg",
                    "collision_free",
                    "min_clearance_m",
                    "near_singularity",
                    "manipulability",
                    "position_error_m",
                    "rotation_error_rad",
                )
            }
            for e in ranked[:5]
        ],
        "note": (
            "IK solution only; the robot did NOT move. Solutions are ranked by safety (collision-free, limit "
            "margin, not near-singular, smallest joint travel from the current/seed pose). Pass "
            "joint_positions_deg to move_to_joints, or use move_to_pose / move_trajectory to validate and move."
            + (
                ""
                if data["converged"]
                else " The solver did not reach the requested tolerances; the returned joints are the best found."
            )
        ),
    }
    if not ee_cfg.is_default():
        out["end_effector_config"] = ee_cfg.summary()
        out["frame_convention"] = (
            "target_position_m is the EFFECTIVE TCP position; flange_target_position_m "
            "is the converted default TCP/flange pose given to IK."
        )
    return out


def _move_to_pose(
    ctx: ToolContext,
    x: float,
    y: float,
    z: float,
    quaternion: list[float] | None = None,
    euler_rpy_deg: list[float] | None = None,
    approach_pitch_deg: float | None = None,
    approach_yaw_deg: float | None = None,
    roll_deg: float | None = None,
    approach_direction: list[float] | None = None,
    keep_orientation: bool = False,
    duration_s: float | None = None,
    timeout_s: float | None = None,
    position_tolerance_m: float | None = None,
    rotation_tolerance_rad: float | None = None,
    max_iterations: int | None = None,
) -> dict[str, Any]:
    robot = ctx.require_robot()
    _require_cartesian(robot)
    orientation: dict[str, Any] = {
        "quaternion": quaternion,
        "euler_rpy_deg": euler_rpy_deg,
        "approach_pitch_deg": approach_pitch_deg,
        "approach_yaw_deg": approach_yaw_deg,
        "roll_deg": roll_deg,
        "approach_direction": approach_direction,
        "keep_orientation": keep_orientation,
    }
    if not robot.get_capabilities().supports_ik:  # such an arm has one way to get there: straight
        return _move_linear(ctx, x, y, z, **orientation, duration_s=duration_s, timeout_s=timeout_s)
    ee_cfg = current_config(ctx, robot)
    q_eff, info = _resolve_orientation(robot, **orientation, ee_config=ee_cfg)
    info = {**info, "frame": "effective_tcp" if not ee_cfg.is_default() else "tcp"}
    target_eff = [float(x), float(y), float(z)]
    zmin = _safety_dict(ctx, ee_cfg)["table_safety_z_m"]
    if target_eff[2] < zmin - 1e-9:
        raise ToolError(
            "invalid_arguments",
            f"Target pose would put the effective TCP at z={target_eff[2]:.3f} m, below the table safety height {zmin:.3f} m.",
        )
    opts: dict[str, Any] = {}
    if position_tolerance_m is not None:
        opts["position_tolerance_m"] = float(position_tolerance_m)
    if rotation_tolerance_rad is not None:
        opts["rotation_tolerance_rad"] = float(rotation_tolerance_rad)
    if max_iterations is not None:
        opts["max_iterations"] = int(max_iterations)
    opts = merge_ik_options(ee_cfg, opts)
    flange_pos, flange_q = default_pose_from_effective(target_eff, q_eff, ee_cfg)
    pre = _preflight_pose(ctx, robot, flange_pos, flange_q, ee_config=ee_cfg)
    chosen = pre.get("chosen")
    try:
        default_ik = robot.solve_ik(flange_pos, flange_q, **opts) if opts else robot.solve_ik(flange_pos, flange_q)
    except RobotError as exc:
        _raise_robot_error(exc)
        raise AssertionError("unreachable")
    use_chosen = False
    if chosen is not None and default_ik.converged:
        diff = max(
            (
                abs(float(chosen["joint_positions_deg"][j]) - float(default_ik.joint_positions_deg[j]))
                for j in chosen["joint_positions_deg"]
            ),
            default=0.0,
        )
        use_chosen = diff > 1.0
    if use_chosen:
        timing_target = {k: float(v) for k, v in chosen["joint_positions_deg"].items()}
    elif default_ik.converged:
        timing_target = {k: float(v) for k, v in default_ik.joint_positions_deg.items()}
    else:
        timing_target = None
    if timing_target is not None:
        eff_duration, timing = _safe_motion_duration(
            ctx, robot, timing_target, _safety_dict(ctx, ee_cfg), requested_duration_s=duration_s
        )
    else:
        eff_duration, timing = duration_s, None
    ee_extra: dict[str, Any] = {}
    if not ee_cfg.is_default():
        ee_extra = {
            "end_effector_config": ee_cfg.summary(),
            "flange_target_pose_m": flange_pos,
            "flange_target_quaternion_wxyz": flange_q,
            "frame_convention": "target_pose_m/orientation refer to the EFFECTIVE TCP frame",
        }
    if timing is not None:
        ee_extra["motion_timing"] = timing
    try:
        if use_chosen:
            # Execute the safely ranked alternative IK solution instead of the default solver pick.
            res = robot.command_joints(
                {k: float(v) for k, v in chosen["joint_positions_deg"].items()},
                duration_s=eff_duration,
                timeout_s=float(timeout_s or ctx_timeout(ctx)),
            )
            data = res.to_dict()
            data.update(
                {
                    "converged": True,
                    "ik": {"joint_positions_deg": chosen["joint_positions_deg"], "selected_by": "safety_ranking"},
                    "final_tcp_position_error_m": None,
                    "robot_id": robot.robot_id,
                    "target_pose_m": target_eff,
                    "target_quaternion_wxyz": q_eff,
                    "orientation": info,
                    **ee_extra,
                }
            )
            ctx.emit(
                "robot.command",
                {
                    "robot_id": robot.robot_id,
                    "tool": "move_to_pose",
                    "targets": target_eff,
                    "ok": res.ok,
                    "reached": res.reached,
                    "message": res.message,
                    "error": res.error,
                    "duration_ms": res.duration_ms,
                },
                source="control",
            )
            res_payload = data
        else:
            res = robot.move_cartesian(
                flange_pos,
                flange_q,
                duration_s=eff_duration,
                timeout_s=float(timeout_s or ctx_timeout(ctx)),
                ik_options=opts or None,
            )
            extra: dict[str, Any] = {
                "target_pose_m": target_eff,
                "target_quaternion_wxyz": q_eff,
                "orientation": info,
                "mode": "ik_move",
                "safety": {"collision_checked": pre.get("collision_checked"), "ik_ranked": len(pre.get("ranked", []))},
                **ee_extra,
            }
            if opts:
                extra["ik_options"] = opts
            res_payload = _motion_result(ctx, robot, res, "move_to_pose", targets=extra, extra=extra)
            if approach_pitch_deg is not None and not default_ik.converged and not res.ok:
                other = _approach_that_reaches(robot, target_eff, orientation, ee_cfg, opts)
                if other is not None:
                    res_payload["message"] = (
                        f"{res_payload.get('message') or ''} The robot did not move. The arm can reach this place "
                        f"with {other}."
                    ).strip()
    except RobotError as exc:
        _raise_robot_error(exc)
        raise AssertionError("unreachable")
    return res_payload


def _approach_that_reaches(
    robot: Any, target: list[float], orientation: dict[str, Any], ee_cfg: Any, opts: dict[str, Any]
) -> str | None:
    """Another direction from which the arm gets there: turned for a place behind it, tilted for one at its limit."""
    pitch, yaw = float(orientation["approach_pitch_deg"]), float(orientation["approach_yaw_deg"] or 0.0)
    tilts = [t for t in (150.0, 135.0, 120.0) if t != pitch] if pitch >= 120.0 else []
    for tilt in (pitch, *tilts):
        for turn in (0.0, 180.0, 90.0, -90.0):
            if (tilt, turn) == (pitch, 0.0):
                continue
            other = 180.0 - (180.0 - yaw - turn) % 360.0  # above -180, up to 180
            asked = {**orientation, "approach_pitch_deg": tilt, "approach_yaw_deg": other}
            q, _ = _resolve_orientation(robot, **asked, ee_config=ee_cfg)
            if robot.solve_ik(*default_pose_from_effective(target, q, ee_cfg), **opts).converged:
                return f"approach_pitch_deg={tilt:g} and approach_yaw_deg={other:g}"
    return None


def _move_linear(
    ctx: ToolContext,
    x: float,
    y: float,
    z: float,
    quaternion: list[float] | None = None,
    euler_rpy_deg: list[float] | None = None,
    approach_pitch_deg: float | None = None,
    approach_yaw_deg: float | None = None,
    roll_deg: float | None = None,
    approach_direction: list[float] | None = None,
    keep_orientation: bool = True,
    duration_s: float | None = None,
    timeout_s: float | None = None,
    max_step_m: float = 0.004,
    position_tolerance_m: float | None = None,
    rotation_tolerance_rad: float | None = None,
) -> dict[str, Any]:
    robot = ctx.require_robot()
    _require_cartesian(robot)
    ee_cfg = current_config(ctx, robot)
    q_eff, info = _resolve_orientation(
        robot,
        quaternion=quaternion,
        euler_rpy_deg=euler_rpy_deg,
        approach_pitch_deg=approach_pitch_deg,
        approach_yaw_deg=approach_yaw_deg,
        roll_deg=roll_deg,
        approach_direction=approach_direction,
        keep_orientation=keep_orientation,
        ee_config=ee_cfg,
    )
    info = {**info, "frame": "effective_tcp" if not ee_cfg.is_default() else "tcp"}
    target_eff = [float(x), float(y), float(z)]
    flange_pos, flange_q = default_pose_from_effective(target_eff, q_eff, ee_cfg)
    opts: dict[str, Any] = {"max_step_m": float(max_step_m)}
    merged = merge_ik_options(ee_cfg)
    if position_tolerance_m is not None:
        opts["position_tolerance_m"] = float(position_tolerance_m)
    elif "position_tolerance_m" in merged:
        opts["position_tolerance_m"] = float(merged["position_tolerance_m"])
    if rotation_tolerance_rad is not None:
        opts["rotation_tolerance_rad"] = float(rotation_tolerance_rad)
    elif "rotation_tolerance_rad" in merged:
        opts["rotation_tolerance_rad"] = float(merged["rotation_tolerance_rad"])
    _hardware_collision_gate(ctx, robot, cartesian=True)
    path_info: dict[str, Any] = {}
    try:
        path_info = _validate_linear_path(ctx, robot, flange_pos, flange_q, max_step_m=max(float(max_step_m), 0.01))
    except ToolError as exc:
        if exc.code != "ik_unreachable":
            raise
        # Let the adapter's planner produce the authoritative ik_unreachable motion result.
    timing = None
    eff_duration = duration_s
    if path_info.get("final_ik_deg"):
        eff_duration, timing = _safe_motion_duration(
            ctx, robot, path_info["final_ik_deg"], _safety_dict(ctx, ee_cfg), requested_duration_s=duration_s
        )
    try:
        res = robot.move_linear_cartesian(
            flange_pos,
            flange_q,
            duration_s=eff_duration,
            timeout_s=float(timeout_s or ctx_timeout(ctx)),
            keep_orientation=bool(keep_orientation and q_eff is not None),
            ik_options=opts,
        )
    except RobotError as exc:
        _raise_robot_error(exc)
        raise AssertionError("unreachable")
    extra: dict[str, Any] = {
        "target_pose_m": target_eff,
        "target_quaternion_wxyz": q_eff,
        "orientation": info,
        "path": "straight_line",
        "max_step_m": float(max_step_m),
        "safety": {"collision_checked": bool(robot.get_capabilities().supports_collision_checking)},
    }
    if timing is not None:
        extra["motion_timing"] = timing
    if not ee_cfg.is_default():
        extra.update(
            {
                "end_effector_config": ee_cfg.summary(),
                "flange_target_pose_m": flange_pos,
                "flange_target_quaternion_wxyz": flange_q,
                "frame_convention": "target_pose_m/orientation refer to the EFFECTIVE TCP frame",
            }
        )
    return _motion_result(ctx, robot, res, "move_linear", targets=extra, extra=extra)


def _move_relative(
    ctx: ToolContext,
    dx: float,
    dy: float,
    dz: float,
    droll_deg: float = 0.0,
    dpitch_deg: float = 0.0,
    dyaw_deg: float = 0.0,
    keep_orientation: bool = True,
    duration_s: float | None = None,
    timeout_s: float | None = None,
) -> dict[str, Any]:
    robot = ctx.require_robot()
    _require_cartesian(robot)
    ee_cfg = current_config(ctx, robot)
    try:
        state = robot.get_state()
    except RobotError as exc:
        _raise_robot_error(exc)
        raise AssertionError("unreachable")
    if state.tcp_pose is None:
        raise ToolError("unsupported", f"{robot.name} does not report a TCP pose.")
    p_eff, q_eff = effective_pose_from_default(state.tcp_pose.position, state.tcp_pose.quaternion, ee_cfg)
    target_eff = [float(p_eff[0]) + float(dx), float(p_eff[1]) + float(dy), float(p_eff[2]) + float(dz)]
    zmin = _safety_dict(ctx, ee_cfg)["table_safety_z_m"]
    if target_eff[2] < zmin:
        raise ToolError(
            "invalid_arguments",
            f"Relative move would put the effective TCP at z={target_eff[2]:.3f} m, below the table safety height {zmin:.3f} m.",
        )
    rot_delta_given = any(abs(float(v)) > 1e-9 for v in (droll_deg, dpitch_deg, dyaw_deg))
    q_eff_current = [float(v) for v in quat_normalize(q_eff)]
    if rot_delta_given:
        q_delta = euler_rpy_to_quat(
            math.radians(float(droll_deg)), math.radians(float(dpitch_deg)), math.radians(float(dyaw_deg))
        )
        q_eff_target: list[float] | None = [float(v) for v in quat_normalize(quat_mul(q_delta, q_eff_current))]
        mode = "relative_euler_delta"
    elif keep_orientation:
        q_eff_target = q_eff_current
        mode = "keep_current"
    else:
        q_eff_target = None
        mode = "free"
    flange_pos, flange_q = default_pose_from_effective(target_eff, q_eff_target, ee_cfg)
    info: dict[str, Any] = {
        "mode": mode,
        "frame": "effective_tcp" if not ee_cfg.is_default() else "tcp",
        "quaternion_wxyz": [round(v, 6) for v in q_eff_target] if q_eff_target is not None else None,
        "approach_direction_world": [round(float(v), 4) for v in quat_rotate(q_eff_target, [1.0, 0.0, 0.0])]
        if q_eff_target is not None
        else None,
        "delta_position_m": [float(dx), float(dy), float(dz)],
        "delta_rpy_deg": [float(droll_deg), float(dpitch_deg), float(dyaw_deg)],
        "note": (
            "Rotation deltas are applied in the world frame on top of the current effective TCP orientation: "
            "R_target = Rz(dyaw) * Ry(dpitch) * Rx(droll) * R_current. droll rotates about world X (not the approach axis)."
        ),
    }
    pre = _preflight_pose(ctx, robot, flange_pos, flange_q, ee_config=ee_cfg)
    # Adaptive IK tolerance: a small guarded step (e.g. 2 mm contact servo)
    # must not be swallowed by the default 4 mm position tolerance.
    ik_opts = merge_ik_options(ee_cfg)
    delta_dist = math.sqrt(float(dx) ** 2 + float(dy) ** 2 + float(dz) ** 2)
    delta_rot = max(
        abs(math.radians(float(droll_deg))), abs(math.radians(float(dpitch_deg))), abs(math.radians(float(dyaw_deg)))
    )
    if delta_dist > 1e-9:
        ik_opts["position_tolerance_m"] = max(
            0.0005, min(float(ik_opts.get("position_tolerance_m", 0.004)), delta_dist * 0.25)
        )
    if delta_rot > 1e-9:
        ik_opts["rotation_tolerance_rad"] = max(
            0.005, min(float(ik_opts.get("rotation_tolerance_rad", 0.04)), delta_rot * 0.25)
        )
    timing = None
    eff_duration = duration_s
    chosen = pre.get("chosen") if isinstance(pre, dict) else None
    if chosen is not None:
        timing_target = {k: float(v) for k, v in chosen["joint_positions_deg"].items()}
        eff_duration, timing = _safe_motion_duration(
            ctx, robot, timing_target, _safety_dict(ctx, ee_cfg), requested_duration_s=duration_s
        )
    try:
        res = robot.move_cartesian(
            flange_pos,
            flange_q,
            duration_s=eff_duration,
            timeout_s=float(timeout_s or ctx_timeout(ctx)),
            ik_options=ik_opts,
        )
    except RobotError as exc:
        _raise_robot_error(exc)
        raise AssertionError("unreachable")
    extra = {
        "target_pose_m": target_eff,
        "target_quaternion_wxyz": q_eff_target,
        "orientation": info,
        "mode": "ik_relative",
        "flange_target_pose_m": flange_pos,
    }
    if timing is not None:
        extra["motion_timing"] = timing
    if not ee_cfg.is_default():
        extra.update({"end_effector_config": ee_cfg.summary(), "flange_target_quaternion_wxyz": flange_q})
    return _motion_result(ctx, robot, res, "move_relative", targets=extra, extra=extra)


# --------------------------------------------------------------------------- #
# Gripper, presets, stop, wait, sim reset
# --------------------------------------------------------------------------- #


def _set_gripper(
    ctx: ToolContext, open_percent: float, duration_s: float | None = None, timeout_s: float | None = None
) -> dict[str, Any]:
    robot = ctx.require_robot()
    safety = _safety_dict(ctx, current_config(ctx, robot))
    try:
        start = dict(robot.get_state().joint_positions_deg)
    except RobotError as exc:
        _raise_robot_error(exc)
        raise AssertionError("unreachable")
    target = {"gripper": float(robot.gripper_percent_to_raw(float(open_percent)))}
    eff_duration, timing = _safe_motion_duration(
        ctx, robot, target, safety, requested_duration_s=duration_s, start_deg=start
    )
    try:
        res = robot.set_gripper(float(open_percent), duration_s=eff_duration, timeout_s=float(timeout_s or 5.0))
    except RobotError as exc:
        _raise_robot_error(exc)
        raise AssertionError("unreachable")
    return _motion_result(
        ctx,
        robot,
        res,
        "set_gripper",
        targets={"gripper_open_percent": float(open_percent)},
        extra={"motion_timing": timing},
    )


def _open_gripper(ctx: ToolContext, duration_s: float | None = None) -> dict[str, Any]:
    return _set_gripper(ctx, 100.0, duration_s=duration_s, timeout_s=5.0)


def _close_gripper(ctx: ToolContext, duration_s: float | None = None) -> dict[str, Any]:
    return _set_gripper(ctx, 0.0, duration_s=duration_s, timeout_s=6.0)


def _move_pose_preset(
    ctx: ToolContext, tool: str, pose: dict[str, float], duration_s: float, timeout_s: float | None
) -> dict[str, Any]:
    robot = ctx.require_robot()
    caps = robot.get_capabilities()
    available = set(caps.joint_names or robot.get_joint_limits())
    targets = {j: float(pose[j]) for j in available if j in pose}
    if not targets:
        raise ToolError("unsupported", f"Preset pose {tool} has no joints available on {robot.name}.")
    pre = _validate_joint_target(ctx, robot, targets, label=tool)
    safety = _safety_dict(ctx, current_config(ctx, robot))
    eff_duration, timing = _safe_motion_duration(ctx, robot, targets, safety, requested_duration_s=duration_s)
    res = _do_command(robot, targets, eff_duration, float(timeout_s or ctx_timeout(ctx)), None)
    return _motion_result(
        ctx,
        robot,
        res,
        tool,
        targets=_readable_targets(targets, {}, robot),
        extra={"targets_deg": {k: round(v, 3) for k, v in targets.items()}, "safety": pre, "motion_timing": timing},
    )


def _pose_from_robot(robot: Any, key: str) -> dict[str, float]:
    """A pose the robot itself defines. The angles of one arm mean another pose on every other arm."""
    pose = robot.get_info().get(key)
    if not pose:
        raise ToolError(
            "unsupported",
            f"{robot.name} has no {key.split('_')[0]} pose. Move its joints with move_to_joints instead.",
        )
    return {str(k): float(v) for k, v in pose.items()}


def _move_home(ctx: ToolContext, duration_s: float = 1.8, timeout_s: float | None = None) -> dict[str, Any]:
    robot = ctx.require_robot()
    return _move_pose_preset(ctx, "move_home", _pose_from_robot(robot, "home_pose_deg"), duration_s, timeout_s)


def _move_ready(ctx: ToolContext, duration_s: float = 1.5, timeout_s: float | None = None) -> dict[str, Any]:
    robot = ctx.require_robot()
    return _move_pose_preset(ctx, "move_ready", _pose_from_robot(robot, "ready_pose_deg"), duration_s, timeout_s)


def _system_or_robot(ctx: ToolContext, *, every: bool = False) -> list[tuple[str, Any]]:
    """Return all arms for system-wide safety actions (or the selected arm, unless ``every``)."""
    app = getattr(ctx.services, "app", None)
    system = getattr(app, "robot_system", None) if app is not None else None
    if system is not None and (every or getattr(ctx, "robot_selector", None) is None):
        return list(system.items())
    robot = ctx.require_robot()
    return [(str(getattr(robot, "arm_id", "main")), robot)]


def _cancel_policy(ctx: ToolContext) -> None:
    """A learned policy sends a new target every few milliseconds, so it has to end with the motion."""
    vla = getattr(ctx.services, "vla", None)
    if vla is not None:
        vla.cancel_active()


def _stop_motion(ctx: ToolContext, **_: Any) -> dict[str, Any]:
    arms = _system_or_robot(ctx)
    _cancel_policy(ctx)
    out = []
    for arm_id, robot in arms:
        robot.stop_motion()
        out.append({"arm_id": arm_id, "robot_id": robot.robot_id})
        ctx.emit("robot.stop", {"robot_id": robot.robot_id, "arm_id": arm_id}, source="control")
    return {
        "ok": True,
        "robot_id": out[0]["robot_id"],
        "arms": out,
        "message": "Stop requested; the robot arm(s) are holding current pose.",
    }


def _emergency_stop(ctx: ToolContext, **_: Any) -> dict[str, Any]:
    """Stop every robot, even when one was selected or one of them fails."""
    arms = _system_or_robot(ctx, every=True)
    system = getattr(getattr(ctx.services, "app", None), "robot_system", None)
    if system is not None:
        already = bool(system.estop_latched) and not system.stopped_by_model
        system.stopped_by_model = _from_model(ctx) and not already
    problems = system.emergency_stop() if system is not None else stop_arms(dict(arms))
    try:
        _cancel_policy(ctx)  # after the stop: a latched robot refuses the policy's targets anyway
    except Exception:
        logger.exception("The policy did not end after the emergency stop")
    warning = (
        "Emergency stop latched. Torque/pose behaviour depends on the connected robot; "
        "motor torque is disabled and the arm may fall. Call release_emergency_stop to resume."
    )
    out = []
    for arm_id, robot in arms:
        problem = problems.get(arm_id, "")
        out.append({"arm_id": arm_id, "robot_id": robot.robot_id, "kind": robot.kind})
        if problem:
            out[-1]["problem"] = problem
        ctx.emit(
            "robot.emergency_stop",
            {"robot_id": robot.robot_id, "arm_id": arm_id, "kind": robot.kind, "warning": problem or warning},
            source="control",
        )
    if problems:
        raise ToolError(
            "estop_incomplete",
            "Cut the power of these robots now, their motors may still have torque: "
            + " ".join(f"{arm_id}: {problem}" for arm_id, problem in problems.items()),
            {"arms": out},
        )
    return {"ok": True, "robot_id": out[0]["robot_id"], "arms": out, "estop_latched": True, "message": warning}


def _from_model(ctx: ToolContext) -> bool:
    return str(getattr(ctx, "origin", "")).lower() in MODEL_ORIGINS


def _release_emergency_stop(ctx: ToolContext, **_: Any) -> dict[str, Any]:
    arms = _system_or_robot(ctx)
    system = getattr(getattr(ctx.services, "app", None), "robot_system", None)
    if system is not None and system.estop_latched and _from_model(ctx) and not system.stopped_by_model:
        raise ToolError(
            "release_needs_person",
            "A person or a motor fault stopped the robots, so only a person can release them. Wait or ask.",
        )
    out = []
    failed: RobotError | None = None
    for arm_id, robot in arms:
        try:
            robot.release_emergency_stop()
        except RobotError as exc:
            failed = failed or exc
            continue
        out.append({"arm_id": arm_id, "robot_id": robot.robot_id})
        ctx.emit("robot.estop_released", {"robot_id": robot.robot_id, "arm_id": arm_id}, source="control")
    if failed is not None:
        _raise_robot_error(failed)
    return {
        "ok": True,
        "robot_id": out[0]["robot_id"],
        "arms": out,
        "estop_latched": False,
        "message": "Emergency stop released. The robot arm(s) hold present pose until the next command.",
    }


_METRICS = ("gripper_open_percent", "tcp_x_m", "tcp_y_m", "tcp_z_m", "gripper_force_n", "gripper_width_m")


def _wait_until(
    ctx: ToolContext,
    joint: str = "gripper_open_percent",
    operator: str = "ge",
    value: float = 0.0,
    timeout_s: float = 5.0,
    poll_s: float = 0.1,
) -> dict[str, Any]:
    robot = ctx.require_robot()
    metric = str(joint)
    if metric not in _METRICS:
        try:
            metric = _normalize_joint_for_robot(robot, metric)
        except ToolError as exc:
            raise ToolError(
                exc.code, f"Unsupported condition metric {joint!r}. Use a joint name or one of {_METRICS}."
            ) from exc

    def actual(state: Any) -> float:
        if metric == "gripper_open_percent":
            return float(state.gripper_open_percent)
        if metric in ("gripper_force_n", "gripper_width_m"):
            eff = robot.get_effort()
            if metric == "gripper_force_n":
                if eff.get("contact_force_n") is None:
                    raise ToolError("force_unavailable", "This robot provides no force feedback.")
                return float(eff["contact_force_n"])
            return float(eff.get("width_m") if eff.get("width_m") is not None else 0.0)
        if metric.startswith("tcp_"):
            if state.tcp_pose is None:
                raise ToolError("unsupported", "Robot does not report a TCP pose.")
            idx = {"tcp_x_m": 0, "tcp_y_m": 1, "tcp_z_m": 2}[metric]
            return float(state.tcp_pose.position[idx])
        return float(state.joint_positions_deg.get(metric, 0.0))

    def check(val: float) -> bool:
        return {
            "lt": val < value,
            "le": val <= value,
            "gt": val > value,
            "ge": val >= value,
            "abs_lt": abs(val) < abs(value),
        }[operator]

    if metric == "gripper_force_n":
        try:
            available = robot.get_effort().get("contact_force_n") is not None
        except RobotError:
            available = False
        if not available:
            # Waiting on a force that can never be read would just burn the timeout; say so at once.
            return {
                "satisfied": False,
                "metric": metric,
                "operator": operator,
                "value": float(value),
                "actual": None,
                "elapsed_s": 0.0,
                "samples": 0,
                "message": "This robot provides no gripper force, so that condition can never be met. "
                "Wait on gripper_width_m or gripper_open_percent instead.",
            }
    t0 = robot.clock_s()
    deadline = t0 + float(timeout_s)
    samples = 0
    last_val = float("nan")
    while True:
        if getattr(robot, "estop_latched", False):
            raise ToolError("estop_latched", "Emergency stop is latched while waiting for a condition.")
        try:
            state = robot.get_state()
        except RobotError as exc:
            _raise_robot_error(exc)
            raise AssertionError("unreachable")
        last_val = actual(state)
        samples += 1
        if check(last_val):
            return {
                "satisfied": True,
                "metric": metric,
                "operator": operator,
                "value": float(value),
                "actual": round(last_val, 4),
                "elapsed_s": round(robot.clock_s() - t0, 3),
                "samples": samples,
            }
        if robot.clock_s() >= deadline:
            return {
                "satisfied": False,
                "metric": metric,
                "operator": operator,
                "value": float(value),
                "actual": round(last_val, 4),
                "elapsed_s": round(robot.clock_s() - t0, 3),
                "samples": samples,
                "message": f"Condition not satisfied within {timeout_s:g} s.",
            }
        robot.advance(max(0.01, min(float(poll_s), deadline - robot.clock_s())))


def _reset_simulation(ctx: ToolContext, **_: Any) -> dict[str, Any]:
    robot = ctx.require_robot()
    if not hasattr(robot, "reset_simulation"):
        raise ToolError("unsupported", "reset_simulation is only available for simulated robots.")
    robot.reset_simulation()
    app = getattr(ctx.services, "app", None)
    snapshot = None
    if app is not None and hasattr(app, "note_simulation_reset"):
        snapshot = app.note_simulation_reset()
    ctx.emit(
        "robot.reset",
        {"robot_id": robot.robot_id, "simulation_generation": getattr(app, "simulation_generation", None)},
        source="control",
    )
    return {
        "ok": True,
        "robot_id": robot.robot_id,
        "message": "Simulation reset: arm at home pose, objects restored.",
        "state": robot.get_state().to_dict(),
        **(
            {"simulation_generation": snapshot.get("generation"), "simulation_scene": snapshot.get("scene")}
            if isinstance(snapshot, dict)
            else {}
        ),
    }


def _move_dual_arms(
    ctx: ToolContext,
    targets: dict[str, Any],
    duration_s: float | None = None,
    timeout_s: float | None = None,
    check_inter_robot_collision: bool = True,
) -> dict[str, Any]:
    """Move both arms of a dual-robot system concurrently with inter-arm validation.

    Validates target joint configurations and intermediate interpolated steps
    for inter-robot collisions *before* moving.  Each arm then executes through
    the same per-arm move_to_joints handler (individual safety gates preserved).
    """
    app = getattr(ctx.services, "app", None)
    system = getattr(app, "robot_system", None) if app is not None else None
    if system is None or not system.is_multi:
        raise ToolError("unsupported", "move_dual_arms requires at least two connected arms.")
    if not isinstance(targets, dict) or len(targets) < 2:
        raise ToolError(
            "invalid_arguments", "targets must map both arm ids to joint targets, e.g. {'left': {...}, 'right': {...}}."
        )
    resolved: dict[str, dict[str, float]] = {}
    for aid, tgt in targets.items():
        robot = system.resolve(aid)
        if not isinstance(tgt, dict) or not tgt:
            raise ToolError("invalid_arguments", f"Target for arm {aid!r} must be a non-empty joint mapping.")
        resolved[robot.arm_id] = {str(k): float(v) for k, v in tgt.items()}
    timeout = float(timeout_s if timeout_s is not None else ctx_timeout(ctx))
    if check_inter_robot_collision and system.engine is not None:
        # Interpolate current -> target in 5 steps per arm and check arm pair collisions.
        current = {aid: robot.get_state().joint_positions_deg for aid, robot in system.items()}
        for step in (0.25, 0.5, 0.75, 1.0):
            cfgs = {}
            for aid, tgt in resolved.items():
                cur = current[aid]
                cfgs[aid] = {}
                for j, v in tgt.items():
                    # gripper supplied as open percent on tools: interpolate directly
                    c0 = float(cur.get(j, 0.0))
                    if j == "gripper":
                        c0 = float(system.resolve(aid).get_state().gripper_open_percent)
                    cfgs[aid][j] = c0 + (float(v) - c0) * step
            rep = system.check_inter_robot_collision(cfgs, margin_m=0.005)
            if rep.get("supported") and not rep.get("collision_free", False):
                ctx.emit(
                    "robot.inter_robot_collision",
                    {
                        "tool": "move_dual_arms",
                        "stage": f"path_{step}",
                        "collisions": rep.get("inter_robot_collisions", []),
                    },
                    source="control",
                )
                raise ToolError(
                    "inter_robot_collision",
                    "Dual-arm motion refused: inter-robot collision detected along the planned path.",
                    details=rep,
                )
    from concurrent.futures import ThreadPoolExecutor

    def _run(aid: str, tgt: dict[str, float]) -> tuple[str, dict[str, Any]]:
        sub_ctx = ToolContext(
            ctx.services,
            session_id=ctx.session_id,
            origin=ctx.origin,
            script_config=ctx.script_config,
            robot_selector=aid,
        )
        try:
            return aid, _move_to_joints(sub_ctx, positions=tgt, duration_s=duration_s, timeout_s=timeout)
        except ToolError as exc:
            return aid, {"ok": False, "error": exc.to_dict()}
        except Exception as exc:  # pragma: no cover
            return aid, {"ok": False, "error": {"code": "internal_error", "message": str(exc)}}

    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(_run, aid, tgt) for aid, tgt in resolved.items()]
        results = dict(f.result() for f in futs)
    all_ok = all(bool(r.get("ok")) for r in results.values())
    return {
        "ok": all_ok,
        "arms": results,
        "arm_names": list(resolved.keys()),
        "reached": {aid: bool(r.get("reached", False)) for aid, r in results.items()},
        "synchronized": True,
        "duration_s": duration_s,
        "inter_robot_collision_checked": bool(check_inter_robot_collision and system.engine is not None),
        "message": ("Both arms completed" if all_ok else "One or both arms failed/refused; see per-arm results."),
    }


# --------------------------------------------------------------------------- #
# Registration
# --------------------------------------------------------------------------- #


def control_tools() -> list[Tool]:
    """Build the direct-control tool definitions."""
    return [
        Tool(
            name="move_to_joints",
            category="control",
            destructive=True,
            description=(
                "Move arm joints to target positions (degrees) in one smooth motion. Unspecified joints hold. "
                "The 'gripper' entry is an opening percentage (0 closed .. 100 open)."
            ),
            input_schema=tool_schema(
                {
                    "positions": {
                        "type": "object",
                        "minProperties": 1,
                        "additionalProperties": {"type": "number"},
                        "description": "Joint name -> target. Arm joints in degrees (robot joint frame); gripper in open percent.",
                    },
                    "duration_s": prop(
                        "number",
                        "Motion duration in seconds (omit for automatic, based on max velocity).",
                        minimum=0.02,
                        maximum=30.0,
                    ),
                    "max_velocity_deg_s": prop(
                        "number", "Maximum joint speed for automatic duration (deg/s).", minimum=1.0, maximum=360.0
                    ),
                    "timeout_s": prop(
                        "number", "Wall-clock timeout (default from config, 20 s).", minimum=0.5, maximum=60.0
                    ),
                },
                required=["positions"],
            ),
            handler=_move_to_joints,
            side_effects="Moves the connected robot in joint space after safety validation.",
            returns="ok, reached, message, final_state, clipped, targets_deg",
            timeout_s=30.0,
        ),
        Tool(
            name="move_joint",
            category="control",
            destructive=True,
            description="Move a single joint. Arm joints: degrees. Gripper: opening percentage 0..100.",
            input_schema=tool_schema(
                {
                    "joint": prop("string", "Joint name from the joint_names reported by get_robot_capabilities."),
                    "position": prop("number", "Target value (degrees for arm joints, open percent for gripper)."),
                    "duration_s": prop("number", "Motion duration in seconds.", minimum=0.02, maximum=30.0),
                    "timeout_s": prop("number", "Longest time the motion may take (s).", minimum=0.5, maximum=60.0),
                },
                required=["joint", "position"],
            ),
            handler=_move_joint,
            side_effects="Moves one robot joint.",
            returns="ok, reached, final_state",
            timeout_s=30.0,
        ),
        Tool(
            name="solve_ik",
            category="control",
            description=(
                "Compute an inverse-kinematics joint solution for a TCP pose WITHOUT moving the robot. "
                + ORIENTATION_CONVENTION
            ),
            input_schema=tool_schema(
                {
                    "x": prop("number", "Target TCP X in metres (base frame, +X forward).", minimum=-2.0, maximum=2.0),
                    "y": prop("number", "Target TCP Y in metres (+Y left).", minimum=-2.0, maximum=2.0),
                    "z": prop(
                        "number",
                        "Target TCP Z in metres (+Z up; workspace/table height is reported by get_robot_capabilities).",
                        minimum=-1.0,
                        maximum=2.0,
                    ),
                    **_orientation_props(),
                    "seed_joint_positions": {
                        "type": "object",
                        "additionalProperties": {"type": "number"},
                        "description": "Optional IK seed: joint name -> degrees (default: current robot joints).",
                    },
                    "max_iterations": prop(
                        "integer", "Iteration limit per seed (default 120).", minimum=10, maximum=500
                    ),
                    "position_tolerance_m": prop(
                        "number",
                        "Position convergence tolerance in metres (default 0.004).",
                        minimum=0.0005,
                        maximum=0.05,
                    ),
                    "rotation_tolerance_rad": prop(
                        "number",
                        "Orientation convergence tolerance in radians (default 0.04).",
                        minimum=0.005,
                        maximum=0.5,
                    ),
                    "orientation_weight": prop(
                        "number", "Weight of orientation vs position residual (default 0.5).", minimum=0.05, maximum=2.0
                    ),
                    "try_restarts": prop(
                        "boolean", "Also try deterministic alternative seeds when the first seed fails.", default=True
                    ),
                },
                required=["x", "y", "z"],
            ),
            handler=_solve_ik,
            side_effects="None (pure computation; the robot does not move).",
            returns="converged, joint_positions_deg, position_error_m, rotation_error_rad, iterations, orientation{quaternion_wxyz, approach_direction_world, approach_pitch_deg, approach_yaw_deg, roll_deg}, robot_moved=false",
        ),
        Tool(
            name="move_to_pose",
            category="control",
            destructive=True,
            description=(
                "Move the TCP to a Cartesian pose using IK + joint-space motion in one call. " + ORIENTATION_CONVENTION
            ),
            input_schema=tool_schema(
                {
                    "x": prop("number", "Target TCP X in metres.", minimum=-2.0, maximum=2.0),
                    "y": prop("number", "Target TCP Y in metres.", minimum=-2.0, maximum=2.0),
                    "z": prop(
                        "number",
                        "Target TCP Z in metres (use workspace/table height reported by get_robot_capabilities).",
                        minimum=-1.0,
                        maximum=2.0,
                    ),
                    **_orientation_props(),
                    "duration_s": prop("number", "Motion duration in seconds.", minimum=0.02, maximum=30.0),
                    "timeout_s": prop("number", "Longest time the motion may take (s).", minimum=0.5, maximum=60.0),
                    "position_tolerance_m": prop(
                        "number", "IK position tolerance in metres (default 0.004).", minimum=0.0005, maximum=0.05
                    ),
                    "rotation_tolerance_rad": prop(
                        "number", "IK orientation tolerance in radians (default 0.04).", minimum=0.005, maximum=0.5
                    ),
                    "max_iterations": prop(
                        "integer", "IK iteration limit per seed (default 120).", minimum=10, maximum=500
                    ),
                },
                required=["x", "y", "z"],
            ),
            handler=_move_to_pose,
            side_effects="Moves the robot arm via inverse kinematics (no motion if IK fails: error ik_unreachable).",
            returns="ok, reached, message, final_state, ik, converged, final_tcp_position_error_m, target_quaternion_wxyz, orientation, robot.command event",
            timeout_s=30.0,
        ),
        Tool(
            name="move_linear",
            category="control",
            destructive=True,
            description=(
                "Move the TCP along a STRAIGHT LINE to a target position, interpolating the orientation "
                "(slerp) and solving IK for every waypoint. Best for precise insertion/approach motions where "
                "the path must not arc. With no orientation arguments the current orientation is kept. "
                + ORIENTATION_CONVENTION
            ),
            input_schema=tool_schema(
                {
                    "x": prop("number", "Target TCP X in metres.", minimum=-2.0, maximum=2.0),
                    "y": prop("number", "Target TCP Y in metres.", minimum=-2.0, maximum=2.0),
                    "z": prop(
                        "number",
                        "Target TCP Z in metres (use workspace/table height reported by get_robot_capabilities).",
                        minimum=-1.0,
                        maximum=2.0,
                    ),
                    **_orientation_props(
                        default_keep_note="Default when omitted: keep the current TCP orientation.", default_keep=True
                    ),
                    "duration_s": prop(
                        "number",
                        "Total motion duration in seconds (omit for automatic from joint path length).",
                        minimum=0.05,
                        maximum=30.0,
                    ),
                    "timeout_s": prop("number", "Longest time the motion may take (s).", minimum=0.5, maximum=60.0),
                    "max_step_m": prop(
                        "number",
                        "Maximum TCP translation between IK waypoints in metres.",
                        minimum=0.001,
                        maximum=0.02,
                        default=0.004,
                    ),
                    "position_tolerance_m": prop(
                        "number",
                        "IK position tolerance per waypoint in metres (default 0.002).",
                        minimum=0.0005,
                        maximum=0.05,
                    ),
                    "rotation_tolerance_rad": prop(
                        "number",
                        "IK orientation tolerance per waypoint in radians (default 0.02).",
                        minimum=0.005,
                        maximum=0.5,
                    ),
                },
                required=["x", "y", "z"],
            ),
            handler=_move_linear,
            side_effects="Moves the robot arm along a planned straight-line path (no motion if any waypoint is unreachable).",
            returns="ok, reached, message, final_state, waypoints, path_length_m, final_tcp_position_error_m, final_tcp_orientation_error_rad, target_quaternion_wxyz, orientation",
            timeout_s=60.0,
        ),
        Tool(
            name="move_relative",
            category="control",
            destructive=True,
            description=(
                "Move the TCP by (dx, dy, dz) metres from where it is. X points forward, Y left and Z up in the base frame. "
                "The orientation stays unless droll_deg, dpitch_deg or dyaw_deg turn it about the X, Y or Z axis of the base "
                "frame. Use it for short steps, such as lifting an object or stepping back."
            ),
            input_schema=tool_schema(
                {
                    "dx": prop("number", "Offset along X in metres.", minimum=-0.5, maximum=0.5),
                    "dy": prop("number", "Offset along Y in metres.", minimum=-0.5, maximum=0.5),
                    "dz": prop("number", "Offset along Z in metres.", minimum=-0.5, maximum=0.5),
                    "droll_deg": prop(
                        "number", "World-frame rotation about X in degrees.", minimum=-180.0, maximum=180.0, default=0.0
                    ),
                    "dpitch_deg": prop(
                        "number", "World-frame rotation about Y in degrees.", minimum=-180.0, maximum=180.0, default=0.0
                    ),
                    "dyaw_deg": prop(
                        "number", "World-frame rotation about Z in degrees.", minimum=-180.0, maximum=180.0, default=0.0
                    ),
                    "keep_orientation": prop(
                        "boolean", "Keep the current orientation when no rotation delta is given.", default=True
                    ),
                    "duration_s": prop("number", "Motion duration in seconds.", minimum=0.02, maximum=30.0),
                    "timeout_s": prop("number", "Longest time the motion may take (s).", minimum=0.5, maximum=60.0),
                },
                required=["dx", "dy", "dz"],
            ),
            handler=_move_relative,
            side_effects="Moves the robot arm relative to its current TCP pose.",
            returns="ok, reached, final_state, target_pose_m, target_quaternion_wxyz, orientation",
            timeout_s=30.0,
        ),
        Tool(
            name="set_gripper",
            category="control",
            destructive=True,
            description=(
                "Open or close the gripper to a percentage: 0 is closed, 100 is open. It does not react to force, so use "
                "grasp_object to close on an object. localize_object and get_robot_capabilities help to choose the opening."
            ),
            input_schema=tool_schema(
                {
                    "open_percent": prop(
                        "number", "Gripper opening percentage (0 closed .. 100 open).", minimum=0.0, maximum=100.0
                    ),
                    "duration_s": prop("number", "Motion duration in seconds.", minimum=0.02, maximum=10.0),
                    "timeout_s": prop("number", "Longest time the motion may take (s).", minimum=0.5, maximum=20.0),
                },
                required=["open_percent"],
            ),
            handler=_set_gripper,
            side_effects="Opens or closes the gripper.",
            returns="ok, reached, final_state",
            timeout_s=20.0,
        ),
        Tool(
            name="open_gripper",
            category="control",
            destructive=True,
            description="Predefined safe action: fully open the gripper (100%).",
            input_schema=tool_schema(
                {"duration_s": prop("number", "Motion duration in seconds.", minimum=0.02, maximum=10.0)}
            ),
            handler=_open_gripper,
            side_effects="Opens the gripper fully.",
            returns="ok, reached, final_state",
        ),
        Tool(
            name="close_gripper",
            category="control",
            destructive=True,
            description="Predefined safe action: fully close the gripper (0%).",
            input_schema=tool_schema(
                {"duration_s": prop("number", "Motion duration in seconds.", minimum=0.02, maximum=10.0)}
            ),
            handler=_close_gripper,
            side_effects="Closes the gripper fully (grasps objects in between).",
            returns="ok, reached, final_state",
        ),
        Tool(
            name="move_home",
            category="control",
            destructive=True,
            description="Move to the connected robot's predefined home/transport pose (as configured/reported by the robot interface).",
            input_schema=tool_schema(
                {
                    "duration_s": prop("number", "Motion duration in seconds.", minimum=0.2, maximum=15.0, default=1.8),
                    "timeout_s": prop("number", "Longest time the motion may take (s).", minimum=1.0, maximum=40.0),
                }
            ),
            handler=_move_home,
            side_effects="Moves the arm to the folded home pose.",
            returns="ok, reached, final_state",
        ),
        Tool(
            name="move_ready",
            category="control",
            destructive=True,
            description="Move to the connected robot's predefined ready/observation pose (as configured/reported by the robot interface; gripper held).",
            input_schema=tool_schema(
                {
                    "duration_s": prop("number", "Motion duration in seconds.", minimum=0.2, maximum=15.0, default=1.5),
                    "timeout_s": prop("number", "Longest time the motion may take (s).", minimum=1.0, maximum=40.0),
                }
            ),
            handler=_move_ready,
            side_effects="Moves the arm to the ready pose.",
            returns="ok, reached, final_state",
        ),
        Tool(
            name="stop_motion",
            category="control",
            description="Stop the current motion and hold the present pose (does not latch an emergency stop).",
            input_schema=tool_schema(),
            handler=_stop_motion,
            side_effects="Brakes the current motion; the robot holds position.",
            returns="ok, message",
        ),
        Tool(
            name="emergency_stop",
            category="control",
            description="Latch the emergency stop immediately. Behaviour depends on the connected robot (it may hold pose or disable torque, in which case an arm can fall).",
            input_schema=tool_schema(),
            handler=_emergency_stop,
            side_effects="CRITICAL: stops all motion and latches e-stop until release_emergency_stop is called.",
            returns="ok, estop_latched, message",
        ),
        Tool(
            name="release_emergency_stop",
            category="control",
            description=(
                "Clear an emergency stop that you latched yourself. The robot does not move; the next command starts "
                "from the present pose. A stop by a person or a motor fault can only be released by a person."
            ),
            input_schema=tool_schema(),
            handler=_release_emergency_stop,
            side_effects="Clears the e-stop latch and re-enables hardware torque if connected.",
            returns="ok, estop_latched",
        ),
        Tool(
            name="wait_until",
            category="control",
            description=(
                "Wait until a robot condition becomes true, e.g. a joint reaches an angle or the gripper reaches an opening. "
                "Metrics: any joint name (with operator abs_lt for 'within'), gripper_open_percent, tcp_x_m, tcp_y_m, "
                "tcp_z_m, gripper_force_n (contact force in N), gripper_width_m (jaw gap in m)."
            ),
            input_schema=tool_schema(
                {
                    "joint": prop(
                        "string",
                        "Joint name or metric (gripper_open_percent, tcp_x_m, tcp_y_m, tcp_z_m, gripper_force_n, gripper_width_m).",
                        default="gripper_open_percent",
                    ),
                    "operator": prop(
                        "string", "Comparison operator.", enum=["lt", "le", "gt", "ge", "abs_lt"], default="ge"
                    ),
                    "value": prop("number", "Threshold value."),
                    "timeout_s": prop(
                        "number", "Maximum time to wait in seconds.", minimum=0.1, maximum=60.0, default=5.0
                    ),
                    "poll_s": prop("number", "Polling interval in seconds.", minimum=0.02, maximum=2.0, default=0.1),
                },
                required=["value"],
            ),
            handler=_wait_until,
            side_effects="Blocks (polling robot state) until the condition holds or times out.",
            returns="satisfied, metric, actual, elapsed_s, samples",
        ),
        Tool(
            name="reset_simulation",
            category="control",
            destructive=True,
            hidden=True,
            exposed_to_sandbox=False,
            description="Reset the active environment (robot home, objects initial) and clear the e-stop latch.",
            input_schema=tool_schema(),
            handler=_reset_simulation,
            side_effects="Resets the active environment.",
            returns="ok, state",
        ),
        Tool(
            name="move_dual_arms",
            category="control",
            destructive=True,
            description=(
                "Dual-robot coordination: move BOTH arms concurrently to target joint configurations after "
                "validating inter-robot collisions along the interpolated path. Targets map arm ids "
                "('left','right') to joint positions (degrees; gripper open percent). Refuses with "
                "inter_robot_collision before moving if the arms would collide."
            ),
            input_schema=tool_schema(
                {
                    "targets": {
                        "type": "object",
                        "minProperties": 2,
                        "additionalProperties": {"type": "object", "additionalProperties": {"type": "number"}},
                        "description": "Mapping arm_id -> {joint: target degrees (gripper open percent)}.",
                    },
                    "duration_s": prop(
                        "number", "Per-arm motion duration in seconds (omit for automatic).", minimum=0.02, maximum=30.0
                    ),
                    "timeout_s": prop("number", "Longest time each arm may take (s).", minimum=0.5, maximum=60.0),
                    "check_inter_robot_collision": prop(
                        "boolean", "Validate inter-arm collision along path before moving.", default=True
                    ),
                },
                required=["targets"],
            ),
            handler=_move_dual_arms,
            side_effects="Moves both robot arms concurrently after collision/safety validation.",
            returns="ok, arms{arm_id: move_result}, arm_names, reached{}, synchronized, inter_robot_collision_checked",
            timeout_s=60.0,
        ),
    ]
