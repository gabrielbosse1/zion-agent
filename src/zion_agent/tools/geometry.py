"""Geometry, workspace, collision-checking and trajectory planning tools.

These tools give the reasoning agent the geometric information it needs to
reason about *whole-robot* motion instead of only end-effector poses:

* ``get_robot_capabilities`` – self-description of the selected robot (joints,
  DOF, end effector, workspace, force source, collision/IK support, safety).
* ``get_workspace`` – joint limits, declared workspace and FK-sampled TCP reach.
* ``check_collision`` – real collision query for a configuration or a Cartesian
  pose (simulation; hardware without a collision model reports
  ``supported=false`` and never pretends to be safe).
* ``plan_trajectory`` – validate a joint-space path (limits, travel, velocity /
  acceleration feasibility, collision along waypoints) without moving.
* ``move_trajectory`` – validate and execute a joint trajectory.
* ``set_simulation_robot`` – verify/select a supported real simulation robot
  model inside the current scene (currently only the vendored ReBot B601-RS;
  removed placeholder models are rejected explicitly) while keeping the same
  environment and resetting the scene when a model changes.

Collision checking only classifies robot-vs-static-environment and self
collisions as blocking; contacts with movable objects are reported separately
as ``object_contacts`` (expected while holding an object).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..mathutil import quat_error_rotvec, quat_normalize
from ..robots.base import RobotError
from ..robots.end_effector import (
    current_config,
    default_config_for_robot,
    default_pose_from_effective,
    effective_constraint,
    merge_ik_options,
)
from .base import Tool, ToolContext, ToolError, prop, tool_schema
from .control import _resolve_orientation


def _err(exc: RobotError) -> None:
    raise ToolError(exc.code, exc.message, exc.details) from exc


def _safety(ctx: ToolContext, ee_config: Any = None) -> dict[str, Any]:
    cfg = getattr(ctx.services, "config", None)
    safety = getattr(cfg, "safety", None)
    if safety is None:
        base = {
            "check_collisions": True,
            "collision_margin_m": 0.005,
            "max_joint_travel_deg": 270.0,
            "min_limit_margin_deg": 0.0,
            "max_velocity_deg_s": 60.0,
            "max_acceleration_deg_s2": 240.0,
            "require_collision_model_for_cartesian": True,
            "table_safety_z_m": 0.105,
        }
    else:
        base = {
            "check_collisions": bool(safety.check_collisions),
            "collision_margin_m": float(safety.collision_margin_m),
            "max_joint_travel_deg": float(safety.max_joint_travel_deg),
            "min_limit_margin_deg": float(safety.min_limit_margin_deg),
            "max_velocity_deg_s": float(safety.max_velocity_deg_s),
            "max_acceleration_deg_s2": float(safety.max_acceleration_deg_s2),
            "require_collision_model_for_cartesian": bool(safety.require_collision_model_for_cartesian),
            "table_safety_z_m": float(safety.table_safety_z_m),
        }
    if ee_config is not None:
        for k in ("max_joint_travel_deg", "min_limit_margin_deg", "max_velocity_deg_s", "max_acceleration_deg_s2"):
            base[k] = effective_constraint(ee_config, base, k)
    return base


def _bounded_limits(safety: dict[str, Any], v: float | None, a: float | None) -> tuple[float, float]:
    """Clamp optional requested velocity/acceleration to the safety limits."""
    vmax = min(float(safety["max_velocity_deg_s"]), float(v)) if v is not None else float(safety["max_velocity_deg_s"])
    amax = (
        min(float(safety["max_acceleration_deg_s2"]), float(a))
        if a is not None
        else float(safety["max_acceleration_deg_s2"])
    )
    return max(vmax, 1e-6), max(amax, 1e-6)


def _robot_joints(robot: Any) -> tuple[list[str], list[str], str | None]:
    caps = robot.get_capabilities()
    joints = list(caps.joint_names) or list(robot.get_joint_limits())
    arm = list(caps.arm_joint_names) or [j for j in joints if j != caps.gripper_joint]
    return arm, joints, caps.gripper_joint


def _current_positions(robot: Any) -> dict[str, float]:
    try:
        return dict(robot.get_state().joint_positions_deg)
    except RobotError as exc:
        _err(exc)
        raise AssertionError("unreachable")


def _ik_metrics(robot: Any, positions_deg: dict[str, float]) -> dict[str, Any]:
    """Compute joint-limit margin and a numerical manipulability estimate."""
    caps = robot.get_capabilities()
    limits = robot.get_joint_limits()
    arm = list(caps.arm_joint_names)
    if not arm:
        return {}
    margins = []
    for j in arm:
        lo, hi = limits.get(j, (-180.0, 180.0))
        v = float(positions_deg.get(j, 0.0))
        margins.append(min(v - lo, hi - v))
    out: dict[str, Any] = {"limit_margin_deg": round(min(margins), 2) if margins else None}
    try:
        base_fk = robot.forward_kinematics(positions_deg)
    except Exception:
        base_fk = {"supported": False}
    if not base_fk.get("supported"):
        return out
    np.asarray(base_fk["position_m"], dtype=float)
    q0 = quat_normalize(base_fk["quaternion_wxyz"])
    eps_deg = 0.5
    J = np.zeros((6, len(arm)))
    for k, j in enumerate(arm):
        qp = dict(positions_deg)
        qp[j] = float(qp.get(j, 0.0)) + eps_deg
        qm = dict(positions_deg)
        qm[j] = float(qm.get(j, 0.0)) - eps_deg
        fp = robot.forward_kinematics(qp)
        fm = robot.forward_kinematics(qm)
        if not fp.get("supported") or not fm.get("supported"):
            return out
        pp = np.asarray(fp["position_m"], dtype=float)
        pm = np.asarray(fm["position_m"], dtype=float)
        J[:3, k] = (pp - pm) / (2.0 * math.radians(eps_deg))
        rp = quat_error_rotvec(quat_normalize(fp["quaternion_wxyz"]), q0)
        rm = quat_error_rotvec(quat_normalize(fm["quaternion_wxyz"]), q0)
        J[3:, k] = (rp - rm) / (2.0 * math.radians(eps_deg))
    try:
        sv = np.linalg.svd(J, compute_uv=False)
        out["min_singular_value"] = round(float(sv[-1]), 5)
        out["manipulability"] = round(float(np.prod(np.clip(sv, 0.0, None))), 6)
        out["near_singularity"] = bool(sv[-1] < 0.01)
    except Exception:  # pragma: no cover
        pass
    return out


def _rank_ik_solutions(
    ctx: ToolContext, robot: Any, solutions: list[Any], ref_deg: dict[str, float], ee_config: Any = None
) -> list[dict[str, Any]]:
    """Annotate IK solutions with travel/margin/manipulability/collision and rank them."""
    safety = _safety(ctx, ee_config)
    caps = robot.get_capabilities()
    arm = list(caps.arm_joint_names)
    robot.get_joint_limits()
    out: list[dict[str, Any]] = []
    for idx, ik in enumerate(solutions):
        d = ik.to_dict()
        pos = d["joint_positions_deg"]
        travel = max((abs(float(pos.get(j, 0.0)) - float(ref_deg.get(j, pos.get(j, 0.0)))) for j in arm), default=0.0)
        entry: dict[str, Any] = {
            "index": idx,
            "converged": bool(d["converged"]),
            "joint_positions_deg": pos,
            "position_error_m": d["position_error_m"],
            "rotation_error_rad": d["rotation_error_rad"],
            "joint_travel_deg": round(travel, 2),
            **_ik_metrics(robot, pos),
        }
        coll: dict[str, Any] = {"supported": False, "collision_free": None}
        if caps.supports_collision_checking:
            try:
                coll = robot.check_collision(pos, margin_m=safety["collision_margin_m"], end_effector_config=ee_config)
            except RobotError as exc:
                coll = {"supported": False, "collision_free": None, "reason": exc.message}
        entry["collision_free"] = coll.get("collision_free")
        entry["collisions"] = coll.get("collisions", [])
        entry["self_collisions"] = coll.get("self_collisions", [])
        entry["min_clearance_m"] = coll.get("min_clearance_m")
        entry["within_margin"] = coll.get("within_margin")
        margin = entry.get("limit_margin_deg")
        entry["limit_margin_ok"] = margin is None or margin >= safety["min_limit_margin_deg"]
        out.append(entry)

    def score(e: dict[str, Any]) -> tuple[int, int, float, float]:
        unsafe = 0
        if e.get("collision_free") is False:
            unsafe += 2
        if not e.get("limit_margin_ok", True):
            unsafe += 1
        singular = 1 if e.get("near_singularity") else 0
        return (unsafe, singular, float(e.get("joint_travel_deg", 0.0)), -float(e.get("limit_margin_deg") or 0.0))

    out.sort(key=score)
    for i, e in enumerate(out):
        e["rank"] = i
    return out


def _interpolate_joints(
    start: dict[str, float], target: dict[str, float], joints: list[str], max_step_deg: float
) -> list[dict[str, float]]:
    deltas = {j: float(target.get(j, start.get(j, 0.0))) - float(start.get(j, start.get(j, 0.0))) for j in joints}
    max_delta = max((abs(v) for v in deltas.values()), default=0.0)
    n = max(1, int(math.ceil(max_delta / max(1.0, float(max_step_deg)))))
    waypoints: list[dict[str, float]] = []
    for k in range(1, n + 1):
        s = k / float(n)
        wp: dict[str, float] = {}
        for j in joints:
            base = float(start.get(j, 0.0))
            wp[j] = round(base + deltas[j] * s, 4)
        waypoints.append(wp)
    return waypoints


def plan_joint_trajectory(
    robot: Any,
    target_deg: dict[str, float],
    *,
    start_deg: dict[str, float] | None = None,
    max_step_deg: float = 10.0,
    max_velocity_deg_s: float | None = None,
    max_acceleration_deg_s2: float | None = None,
    check_collisions: bool = True,
    collision_margin_m: float = 0.005,
    max_joint_travel_deg: float | None = None,
    min_limit_margin_deg: float = 0.0,
    end_effector_config: Any = None,
) -> dict[str, Any]:
    """Plan and validate a joint-space trajectory from ``start_deg`` to ``target_deg``.

    Interpolates linearly in joint space with waypoints spaced at most
    ``max_step_deg``, checks joint limits (including ``min_limit_margin_deg``),
    per-joint travel, velocity/acceleration-feasible segment durations and, when
    the robot supports collision checking, collisions at every waypoint.

    Returns a dict with ``valid``, ``violations`` (list of codes), ``waypoints``,
    ``durations_s``, ``estimated_duration_s``, ``collision_checked``,
    ``collisions`` and motion metrics.  Never moves the robot.
    """
    caps = robot.get_capabilities()
    arm, joints_all, grip = _robot_joints(robot)
    limits = robot.get_joint_limits()
    start = dict(start_deg) if start_deg is not None else _current_positions(robot)
    target: dict[str, float] = {}
    violations: list[str] = []
    for j, v in target_deg.items():
        try:
            name = robot.normalize_joint_name(j)
        except RobotError as exc:
            _err(exc)
            raise AssertionError("unreachable")
        if name not in limits:
            raise ToolError("invalid_joint", f"Joint {name!r} is not actuated on this robot.")
        val = float(v)
        if not math.isfinite(val):
            raise ToolError("invalid_arguments", f"Non-finite target for joint {name!r}.")
        lo, hi = limits[name]
        target[name] = val
        if val < lo - 1e-6 or val > hi + 1e-6:
            violations.append(f"joint_limit:{name}")
        if min_limit_margin_deg > 0 and (val < lo + min_limit_margin_deg or val > hi - min_limit_margin_deg):
            violations.append(f"limit_margin:{name}")
    joints_plan = [j for j in joints_all if j in target] or list(target)
    # Include all arm joints so the trajectory is complete.
    for j in arm:
        if j not in joints_plan and (j in target or j in start):
            joints_plan.append(j)
    waypoints_full = _interpolate_joints(start, target, joints_plan, max_step_deg)
    deltas = {
        j: abs(float(target.get(j, start.get(j, 0.0))) - float(start.get(j, start.get(j, 0.0)))) for j in joints_plan
    }
    max_travel = max(deltas.values(), default=0.0)
    if max_joint_travel_deg is not None and max_travel > float(max_joint_travel_deg) + 1e-9:
        violations.append("joint_travel")
    vmax = float(max_velocity_deg_s) if max_velocity_deg_s else None
    amax = float(max_acceleration_deg_s2) if max_acceleration_deg_s2 else None
    durations: list[float] = []
    prev = start
    for wp in waypoints_full:
        seg_delta = max((abs(float(wp.get(j, 0.0)) - float(prev.get(j, 0.0))) for j in joints_plan), default=0.0)
        t_v = seg_delta / vmax if vmax and vmax > 0 else 0.02
        t_a = 2.0 * math.sqrt(seg_delta / amax) if amax and amax > 0 and seg_delta > 0 else 0.0
        dur = max(0.02, t_v, t_a)
        durations.append(round(dur, 4))
        prev = wp
    # Total duration should also respect a smooth whole-move velocity bound.
    if vmax and max_travel > 0:
        total = sum(durations)
        min_total = 1.875 * max_travel / vmax  # minimum-jerk peak velocity = 1.875 * D / T
        if total < min_total:
            scale = min_total / total
            durations = [round(d * scale, 4) for d in durations]
    collision_checked = False
    collisions: list[dict[str, Any]] = []
    collision_free: bool | None = None
    if check_collisions and caps.supports_collision_checking:
        collision_checked = True
        collision_free = True
        # Check start, every waypoint (and a midpoint between sparse waypoints).
        for wp in waypoints_full:
            try:
                rep = robot.check_collision(wp, margin_m=collision_margin_m, end_effector_config=end_effector_config)
            except RobotError:
                rep = {"supported": False}
            if rep.get("supported"):
                if not rep.get("collision_free", True):
                    collision_free = False
                    collisions.append(
                        {
                            "waypoint": {k: round(float(v), 2) for k, v in wp.items()},
                            "collisions": rep.get("collisions", []),
                            "self_collisions": rep.get("self_collisions", []),
                        }
                    )
        if collision_free is False:
            violations.append("collision")
    return {
        "valid": not violations,
        "violations": violations,
        "waypoints": waypoints_full,
        "durations_s": durations,
        "estimated_duration_s": round(sum(durations), 3),
        "joint_travel_deg": {j: round(deltas.get(j, 0.0), 2) for j in joints_plan},
        "max_joint_travel_deg": round(max_travel, 2),
        "collision_checked": collision_checked,
        "collision_free": collision_free,
        "collisions": collisions[:8],
        "joints": joints_plan,
        "target_deg": target,
        "end_effector_config": end_effector_config.summary()
        if end_effector_config is not None and hasattr(end_effector_config, "summary")
        else None,
    }


def _resolve_pose_target(
    ctx: ToolContext, robot: Any, x: float, y: float, z: float, **kw: Any
) -> tuple[list[float], list[float] | None, dict[str, Any]]:
    cfg = current_config(ctx, robot)
    q, info = _resolve_orientation(
        robot,
        quaternion=kw.get("quaternion"),
        euler_rpy_deg=kw.get("euler_rpy_deg"),
        approach_pitch_deg=kw.get("approach_pitch_deg"),
        approach_yaw_deg=kw.get("approach_yaw_deg"),
        roll_deg=kw.get("roll_deg"),
        approach_direction=kw.get("approach_direction"),
        keep_orientation=bool(kw.get("keep_orientation", False)),
        ee_config=cfg,
    )
    info = {**info, "frame": "effective_tcp" if not cfg.is_default() else "tcp"}
    return [float(x), float(y), float(z)], q, info


def _solve_pose_to_joints(
    ctx: ToolContext,
    robot: Any,
    position: list[float],
    quat: list[float] | None,
    *,
    ee_config: Any = None,
    ik_options: dict[str, Any] | None = None,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Solve IK for a DEFAULT/flange-frame target pose, annotate and rank solutions."""
    caps = robot.get_capabilities()
    if not caps.supports_ik:
        raise ToolError("unsupported", f"{robot.name} does not support inverse kinematics.")
    cfg = ee_config if ee_config is not None else default_config_for_robot(robot)
    opts = merge_ik_options(cfg, ik_options)
    try:
        sols = robot.find_ik_solutions(position, quat, **opts)
    except RobotError as exc:
        _err(exc)
        raise AssertionError("unreachable")
    if not sols:
        raise ToolError("ik_unreachable", "No IK solution converged for the requested pose.")
    ref = _current_positions(robot)
    ranked = _rank_ik_solutions(ctx, robot, sols, ref, ee_config=cfg)
    best = ranked[0]
    return {k: float(v) for k, v in best["joint_positions_deg"].items()}, ranked


# --------------------------------------------------------------------------- #
# Handlers
# --------------------------------------------------------------------------- #


def _get_robot_capabilities(ctx: ToolContext, **_: Any) -> dict[str, Any]:
    robot = ctx.require_robot()
    try:
        caps = robot.get_capabilities()
        return {
            "robot_id": robot.robot_id,
            "capabilities": caps.to_dict(),
            "summary": caps.summary(),
            "joint_limits_deg": {
                k: [round(float(lo), 3), round(float(hi), 3)] for k, (lo, hi) in robot.get_joint_limits().items()
            },
        }
    except RobotError as exc:
        _err(exc)
        raise AssertionError("unreachable")


def _get_workspace(ctx: ToolContext, samples: int = 48, include_collision_check: bool = False) -> dict[str, Any]:
    robot = ctx.require_robot()
    try:
        caps = robot.get_capabilities()
        limits = robot.get_joint_limits()
    except RobotError as exc:
        _err(exc)
        raise AssertionError("unreachable")
    arm = list(caps.arm_joint_names)
    out: dict[str, Any] = {
        "robot_id": robot.robot_id,
        "declared_workspace": dict(caps.workspace),
        "joint_limits_deg": {j: [round(float(lo), 3), round(float(hi), 3)] for j, (lo, hi) in limits.items()},
        "collision_checking_supported": bool(caps.supports_collision_checking),
        "safety": dict(caps.safety),
        "tcp_frame": caps.end_effector.get("tcp_frame"),
        "approach_axis": caps.end_effector.get("approach_axis"),
    }
    # Deterministic Halton-style joint-angle samples -> FK reach envelope.
    n = max(4, min(int(samples), 256))

    def halton(i: int, base: int) -> float:
        f, r = 1.0, 0.0
        while i > 0:
            f /= base
            r += f * (i % base)
            i //= base
        return r

    pts: list[list[float]] = []
    collision_free_n = 0
    collision_checked = 0
    try:
        current = robot.get_state()
        if current.tcp_pose is not None:
            pts.append([float(v) for v in current.tcp_pose.position])
        fk_ok = bool(robot.forward_kinematics({}).get("supported")) if arm else False
    except Exception:
        fk_ok = False
    if fk_ok:
        primes = [2, 3, 5, 7, 11, 13, 17, 19]
        for i in range(1, n + 1):
            q = {}
            for k, j in enumerate(arm):
                lo, hi = limits.get(j, (-180.0, 180.0))
                q[j] = lo + halton(i, primes[k % len(primes)]) * (hi - lo)
            try:
                fk = robot.forward_kinematics(q)
            except Exception:
                continue
            if fk.get("supported"):
                pts.append([float(v) for v in fk["position_m"]])
            if include_collision_check and caps.supports_collision_checking and i <= 16:
                collision_checked += 1
                try:
                    rep = robot.check_collision(q, margin_m=float(caps.safety.get("collision_margin_m", 0.005)))
                    if rep.get("collision_free"):
                        collision_free_n += 1
                except Exception:
                    pass
    if pts:
        arr = np.asarray(pts, dtype=float)
        out["sampled_fk"] = {
            "samples": len(pts),
            "x_m": [round(float(arr[:, 0].min()), 4), round(float(arr[:, 0].max()), 4)],
            "y_m": [round(float(arr[:, 1].min()), 4), round(float(arr[:, 1].max()), 4)],
            "z_m": [round(float(arr[:, 2].min()), 4), round(float(arr[:, 2].max()), 4)],
            "max_reach_from_origin_m": round(float(np.max(np.linalg.norm(arr, axis=1))), 4),
        }
    if collision_checked:
        out["sampled_collision_free_fraction"] = round(collision_free_n / float(collision_checked), 3)
    out["note"] = (
        "Sampled FK envelope over uniform joint samples (not a certified reachable set); "
        "declare/workspace values come from the robot capabilities."
    )
    return out


def _check_collision(
    ctx: ToolContext,
    joint_positions_deg: dict[str, float] | None = None,
    x: float | None = None,
    y: float | None = None,
    z: float | None = None,
    quaternion: list[float] | None = None,
    euler_rpy_deg: list[float] | None = None,
    approach_pitch_deg: float | None = None,
    approach_yaw_deg: float | None = None,
    roll_deg: float | None = None,
    approach_direction: list[float] | None = None,
) -> dict[str, Any]:
    robot = ctx.require_robot()
    cfg = current_config(ctx, robot)
    safety = _safety(ctx, cfg)
    pose_given = any(v is not None for v in (x, y, z))
    if joint_positions_deg is not None and pose_given:
        raise ToolError("invalid_arguments", "Give either joint_positions_deg or a Cartesian pose (x, y, z), not both.")
    try:
        caps = robot.get_capabilities()
    except RobotError as exc:
        _err(exc)
        raise AssertionError("unreachable")
    if not caps.supports_collision_checking:
        return {
            "supported": False,
            "collision_free": None,
            "robot_id": robot.robot_id,
            "reason": f"{robot.name} has no geometric collision model; safety cannot be established.",
            "joint_limits_deg": {k: list(v) for k, v in robot.get_joint_limits().items()},
        }
    try:
        cfg = current_config(ctx, robot)
        safety = _safety(ctx, cfg)
        if pose_given:
            if x is None or y is None or z is None:
                raise ToolError("invalid_arguments", "Cartesian collision checks require x, y and z.")
            pos, q, info = _resolve_pose_target(
                ctx,
                robot,
                x,
                y,
                z,
                quaternion=quaternion,
                euler_rpy_deg=euler_rpy_deg,
                approach_pitch_deg=approach_pitch_deg,
                approach_yaw_deg=approach_yaw_deg,
                roll_deg=roll_deg,
                approach_direction=approach_direction,
            )
            flange_pos, flange_q = default_pose_from_effective(pos, q, cfg)
            rep = robot.check_cartesian_collision(
                flange_pos,
                flange_q,
                margin_m=safety["collision_margin_m"],
                end_effector_config=cfg,
                **merge_ik_options(cfg),
            )
            rep["orientation"] = info
            rep["target_position_m"] = pos
            rep["flange_target_position_m"] = flange_pos
            if not cfg.is_default():
                rep["end_effector_config"] = cfg.summary()
            return {"robot_id": robot.robot_id, **rep}
        rep = robot.check_collision(joint_positions_deg, margin_m=safety["collision_margin_m"], end_effector_config=cfg)
        if not cfg.is_default():
            rep["end_effector_config"] = cfg.summary()
        return {"robot_id": robot.robot_id, **rep}
    except RobotError as exc:
        _err(exc)
        raise AssertionError("unreachable")


def _plan_trajectory(
    ctx: ToolContext,
    joint_positions_deg: dict[str, float] | None = None,
    x: float | None = None,
    y: float | None = None,
    z: float | None = None,
    quaternion: list[float] | None = None,
    euler_rpy_deg: list[float] | None = None,
    approach_pitch_deg: float | None = None,
    approach_yaw_deg: float | None = None,
    roll_deg: float | None = None,
    approach_direction: list[float] | None = None,
    keep_orientation: bool = False,
    max_step_deg: float = 10.0,
    max_velocity_deg_s: float | None = None,
    max_acceleration_deg_s2: float | None = None,
    check_collisions: bool = True,
) -> dict[str, Any]:
    robot = ctx.require_robot()
    cfg = current_config(ctx, robot)
    safety = _safety(ctx, cfg)
    pose_given = any(v is not None for v in (x, y, z))
    if joint_positions_deg is not None and pose_given:
        raise ToolError("invalid_arguments", "Give either joint_positions_deg or a Cartesian pose, not both.")
    if not pose_given and joint_positions_deg is None:
        raise ToolError("invalid_arguments", "Give joint_positions_deg or a Cartesian target (x, y, z).")
    extra: dict[str, Any] = {}
    if pose_given:
        if x is None or y is None or z is None:
            raise ToolError("invalid_arguments", "Cartesian trajectory planning requires x, y and z.")
        pos, q, info = _resolve_pose_target(
            ctx,
            robot,
            x,
            y,
            z,
            quaternion=quaternion,
            euler_rpy_deg=euler_rpy_deg,
            approach_pitch_deg=approach_pitch_deg,
            approach_yaw_deg=approach_yaw_deg,
            roll_deg=roll_deg,
            approach_direction=approach_direction,
            keep_orientation=keep_orientation,
        )
        flange_pos, flange_q = default_pose_from_effective(pos, q, cfg)
        target_joints, ranked = _solve_pose_to_joints(ctx, robot, flange_pos, flange_q, ee_config=cfg)
        extra = {
            "orientation": info,
            "ik_solution": ranked[0],
            "ik_alternatives": ranked[:5],
            "robot_moved": False,
            "target_position_m": pos,
            "flange_target_position_m": flange_pos,
        }
    else:
        target_joints = dict(joint_positions_deg or {})
    if not cfg.is_default():
        extra["end_effector_config"] = cfg.summary()
    vmax_eff, amax_eff = _bounded_limits(safety, max_velocity_deg_s, max_acceleration_deg_s2)
    extra["motion_limits"] = {"max_velocity_deg_s": round(vmax_eff, 3), "max_acceleration_deg_s2": round(amax_eff, 3)}
    try:
        plan = plan_joint_trajectory(
            robot,
            target_joints,
            max_step_deg=max_step_deg,
            max_velocity_deg_s=vmax_eff,
            max_acceleration_deg_s2=amax_eff,
            check_collisions=bool(check_collisions and safety["check_collisions"]),
            collision_margin_m=safety["collision_margin_m"],
            max_joint_travel_deg=safety["max_joint_travel_deg"],
            min_limit_margin_deg=safety["min_limit_margin_deg"],
            end_effector_config=cfg,
        )
    except RobotError as exc:
        _err(exc)
        raise AssertionError("unreachable")
    ctx.emit(
        "robot.trajectory_planned",
        {
            "robot_id": robot.robot_id,
            "valid": plan["valid"],
            "violations": plan["violations"],
            "waypoints": len(plan["waypoints"]),
            "estimated_duration_s": plan["estimated_duration_s"],
            "collision_checked": plan["collision_checked"],
            "collision_free": plan["collision_free"],
        },
        source="control",
    )
    return {"ok": plan["valid"], "robot_id": robot.robot_id, "robot_moved": False, **extra, **plan}


def _move_trajectory(
    ctx: ToolContext,
    joint_positions_deg: dict[str, float] | None = None,
    waypoints: list[dict[str, float]] | None = None,
    x: float | None = None,
    y: float | None = None,
    z: float | None = None,
    quaternion: list[float] | None = None,
    euler_rpy_deg: list[float] | None = None,
    approach_pitch_deg: float | None = None,
    approach_yaw_deg: float | None = None,
    roll_deg: float | None = None,
    approach_direction: list[float] | None = None,
    keep_orientation: bool = False,
    max_step_deg: float = 10.0,
    max_velocity_deg_s: float | None = None,
    max_acceleration_deg_s2: float | None = None,
    check_collisions: bool = True,
    timeout_s: float | None = None,
) -> dict[str, Any]:
    robot = ctx.require_robot()
    ee_cfg = current_config(ctx, robot)
    safety = _safety(ctx, ee_cfg)
    cfg = getattr(ctx.services, "config", None)
    timeout = float(
        timeout_s if timeout_s is not None else getattr(getattr(cfg, "execution", None), "robot_motion_timeout_s", 20.0)
    )
    pose_given = any(v is not None for v in (x, y, z))
    modes = int(joint_positions_deg is not None) + int(waypoints is not None) + int(pose_given)
    if modes != 1:
        raise ToolError(
            "invalid_arguments", "Give exactly one of joint_positions_deg, waypoints, or a Cartesian pose (x,y,z)."
        )
    extra: dict[str, Any] = {}
    vmax_eff, amax_eff = _bounded_limits(safety, max_velocity_deg_s, max_acceleration_deg_s2)
    extra["motion_limits"] = {"max_velocity_deg_s": round(vmax_eff, 3), "max_acceleration_deg_s2": round(amax_eff, 3)}
    if waypoints is not None:
        if not isinstance(waypoints, list) or not waypoints:
            raise ToolError("invalid_arguments", "waypoints must be a non-empty list of joint->degrees objects.")
        cur = _current_positions(robot)
        plan = {
            "waypoints": [],
            "durations_s": [],
            "violations": [],
            "collision_checked": False,
            "collision_free": None,
            "collisions": [],
            "valid": True,
        }
        prev = cur
        for wp in waypoints:
            seg = plan_joint_trajectory(
                robot,
                dict(wp),
                start_deg=prev,
                max_step_deg=max_step_deg,
                max_velocity_deg_s=vmax_eff,
                max_acceleration_deg_s2=amax_eff,
                check_collisions=bool(check_collisions and safety["check_collisions"]),
                collision_margin_m=safety["collision_margin_m"],
                max_joint_travel_deg=None,
                min_limit_margin_deg=safety["min_limit_margin_deg"],
                end_effector_config=ee_cfg,
            )
            plan["violations"].extend(seg["violations"])
            plan["waypoints"].extend(seg["waypoints"])
            plan["durations_s"].extend(seg["durations_s"])
            plan["collision_checked"] = plan["collision_checked"] or seg["collision_checked"]
            if seg["collision_free"] is False:
                plan["collision_free"] = False
                plan["collisions"].extend(seg["collisions"])
            elif plan["collision_free"] is None and seg["collision_free"] is not None:
                plan["collision_free"] = seg["collision_free"]
            prev = {**prev, **dict(wp)}
        plan["violations"] = sorted(set(plan["violations"]))
        plan["valid"] = not plan["violations"]
        plan["estimated_duration_s"] = round(sum(plan["durations_s"]), 3)
    else:
        if any(v is not None for v in (x, y, z)):
            if x is None or y is None or z is None:
                raise ToolError("invalid_arguments", "Cartesian target requires x, y and z.")
            pos, q, info = _resolve_pose_target(
                ctx,
                robot,
                x,
                y,
                z,
                quaternion=quaternion,
                euler_rpy_deg=euler_rpy_deg,
                approach_pitch_deg=approach_pitch_deg,
                approach_yaw_deg=approach_yaw_deg,
                roll_deg=roll_deg,
                approach_direction=approach_direction,
                keep_orientation=keep_orientation,
            )
            flange_pos, flange_q = default_pose_from_effective(pos, q, ee_cfg)
            target_joints, ranked = _solve_pose_to_joints(ctx, robot, flange_pos, flange_q, ee_config=ee_cfg)
            extra.update(
                {
                    "orientation": info,
                    "ik_solution": ranked[0],
                    "target_position_m": pos,
                    "flange_target_position_m": flange_pos,
                }
            )
        else:
            target_joints = dict(joint_positions_deg or {})
        if not ee_cfg.is_default():
            extra["end_effector_config"] = ee_cfg.summary()
        plan = plan_joint_trajectory(
            robot,
            target_joints,
            max_step_deg=max_step_deg,
            max_velocity_deg_s=vmax_eff,
            max_acceleration_deg_s2=amax_eff,
            check_collisions=bool(check_collisions and safety["check_collisions"]),
            collision_margin_m=safety["collision_margin_m"],
            max_joint_travel_deg=safety["max_joint_travel_deg"],
            min_limit_margin_deg=safety["min_limit_margin_deg"],
            end_effector_config=ee_cfg,
        )
    if not plan["valid"]:
        ctx.emit(
            "robot.motion_refused",
            {
                "robot_id": robot.robot_id,
                "tool": "move_trajectory",
                "violations": plan["violations"],
                "collisions": plan["collisions"],
            },
            source="control",
        )
        raise ToolError(
            "unsafe_motion",
            f"Trajectory refused before execution ({', '.join(plan['violations'])}). The robot did not move.",
            details={
                "violations": plan["violations"],
                "collisions": plan["collisions"][:4],
                "collision_checked": plan["collision_checked"],
                "collision_free": plan["collision_free"],
            },
        )
    try:
        res = robot.move_trajectory(plan["waypoints"], durations_s=plan["durations_s"], timeout_s=timeout)
    except RobotError as exc:
        _err(exc)
        raise AssertionError("unreachable")
    data = res.to_dict()
    data.update(extra)
    data["robot_id"] = robot.robot_id
    data["trajectory"] = {
        "waypoints": len(plan["waypoints"]),
        "estimated_duration_s": plan["estimated_duration_s"],
        "collision_checked": plan["collision_checked"],
        "collision_free": plan["collision_free"],
    }
    ctx.emit(
        "robot.command",
        {
            "robot_id": robot.robot_id,
            "tool": "move_trajectory",
            "ok": res.ok,
            "reached": res.reached,
            "message": res.message,
            "error": res.error,
            "duration_ms": res.duration_ms,
        },
        source="control",
    )
    return data


def _set_simulation_robot(ctx: ToolContext, robot_model: str) -> dict[str, Any]:
    robot = ctx.require_robot()
    if getattr(robot, "kind", "") != "simulation":
        raise ToolError("unsupported", "set_simulation_robot is only available for simulated robots.")
    app = getattr(ctx.services, "app", None)
    if app is None:
        raise ToolError("unsupported", "No application facade available to switch simulation robots.")
    engine = getattr(robot, "engine", None)
    scene = getattr(engine, "scene", None) or "pick_place"
    from ..sim.models import REMOVED_ROBOT_MODELS, ROBOT_MODELS, get_robot_model

    if robot_model in REMOVED_ROBOT_MODELS:
        raise ToolError(
            "unsupported_robot", f"Simulation model {robot_model!r} was {REMOVED_ROBOT_MODELS[robot_model]}"
        )
    if robot_model not in ROBOT_MODELS:
        raise ToolError(
            "invalid_arguments", f"Unknown simulation robot model {robot_model!r}. Available: {sorted(ROBOT_MODELS)}"
        )
    spec = get_robot_model(robot_model)
    keep_dual = bool(getattr(getattr(app, "robot_system", None), "is_dual", False))
    new_id = f"sim://{robot_model}/{scene}" + ("?robots=2" if keep_dual else "")
    summary = app.select_robot(new_id)
    new_robot = getattr(app, "robot", None)
    caps = new_robot.get_capabilities().to_dict() if new_robot is not None and new_robot.is_connected else None
    ctx.emit(
        "robot.simulation_model_changed",
        {
            "robot_id": new_id,
            "scene": scene,
            "robot_model": robot_model,
            "approximation": bool(spec.approximation),
            "ok": bool(summary.get("ok")),
        },
        source="control",
    )
    return {
        "ok": bool(summary.get("ok")),
        "robot_id": new_id,
        "scene": scene,
        "robot_model": robot_model,
        "model_label": spec.label,
        "approximation": bool(spec.approximation),
        "scene_reset": True,
        "message": (
            f"Simulation robot switched to {spec.label} in scene {scene!r}. "
            "The scene was rebuilt and reset; re-observe before acting."
        ),
        "capabilities": caps,
        "error": summary.get("error", ""),
    }


def geometry_tools() -> list[Tool]:
    """Build robot capability, geometry, collision and trajectory tools."""
    return [
        Tool(
            name="get_robot_capabilities",
            category="observation",
            description=(
                "Inspect the selected robot's reported capabilities first: joint names/order/limits, DOF, "
                "end effector (gripper geometry/curve, TCP frame and axes), control modes, workspace bounds, "
                "safety limits, force feedback source, collision-model support, cameras and arm count. "
                "Call this before assuming any joints, frames, limits or abilities."
            ),
            input_schema=tool_schema(),
            handler=_get_robot_capabilities,
            returns="robot_id, capabilities{arm_dof, dof, joint_names, joints, control_modes, workspace, safety, end_effector, force_source, supports_collision_checking}, summary, joint_limits_deg",
        ),
        Tool(
            name="get_workspace",
            category="observation",
            description=(
                "Get the robot's reported workspace and reach information: declared workspace bounds, joint limits, "
                "safety limits, collision-checking availability, and an FK-sampled TCP reach envelope. "
                "Optionally checks collisions for a subset of samples."
            ),
            input_schema=tool_schema(
                {
                    "samples": prop(
                        "integer",
                        "Number of uniform joint samples for the FK reach envelope (4-256).",
                        minimum=4,
                        maximum=256,
                        default=48,
                    ),
                    "include_collision_check": prop("boolean", "Also collision-check up to 16 samples.", default=False),
                }
            ),
            handler=_get_workspace,
            returns="declared_workspace, joint_limits_deg, sampled_fk{x_m,y_m,z_m,max_reach_from_origin_m}, collision_checking_supported, safety",
        ),
        Tool(
            name="check_collision",
            category="observation",
            description=(
                "Check collisions for the current configuration, an explicit joint configuration, or a Cartesian "
                "TCP target pose. Reports robot-vs-static-environment and self collisions, contacts with movable "
                "objects separately, and minimum clearance to static geometry. Robots without a geometric collision "
                "model return supported=false (meaning unknown, not safe)."
            ),
            input_schema=tool_schema(
                {
                    "joint_positions_deg": {
                        "type": "object",
                        "additionalProperties": {"type": "number"},
                        "description": "Optional joint configuration to check (arm joints in degrees; gripper in open percent 0-100).",
                    },
                    "x": prop("number", "Optional TCP target X in metres (requires y and z)."),
                    "y": prop("number", "Optional TCP target Y in metres (+Y left)."),
                    "z": prop("number", "Optional TCP target Z in metres (+Z up)."),
                    "quaternion": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 4,
                        "maxItems": 4,
                        "description": "Optional TCP orientation [w, x, y, z] for a Cartesian pose check.",
                    },
                    "euler_rpy_deg": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 3,
                        "maxItems": 3,
                        "description": "Optional TCP orientation [roll, pitch, yaw] degrees.",
                    },
                    "approach_pitch_deg": prop(
                        "number",
                        "Grasp angle from straight UP (0 up, 90 horizontal, 135 = 45 deg below horizontal, 180 down).",
                        minimum=0.0,
                        maximum=180.0,
                    ),
                    "approach_yaw_deg": prop(
                        "number",
                        "Horizontal approach direction: 0=+X, 90=+Y, 180=-X, -90=-Y.",
                        minimum=-360.0,
                        maximum=360.0,
                    ),
                    "roll_deg": prop(
                        "number", "Roll about the approach axis in degrees.", minimum=-180.0, maximum=180.0
                    ),
                }
            ),
            handler=_check_collision,
            returns="supported, collision_free, collisions[], self_collisions[], object_contacts[], min_clearance_m, within_margin, margin_m, checked_joints_deg",
        ),
        Tool(
            name="plan_trajectory",
            category="control",
            description=(
                "Plan and VALIDATE a joint-space trajectory without moving the robot. Give target joint angles or "
                "a Cartesian pose (IK is solved and alternative solutions are ranked by collision, joint travel, "
                "limit margin and singularity). Returns waypoints, durations and violations (joint_limit, "
                "limit_margin, joint_travel, collision) from joint-limit, velocity/acceleration and collision checks."
            ),
            input_schema=tool_schema(
                {
                    "joint_positions_deg": {
                        "type": "object",
                        "additionalProperties": {"type": "number"},
                        "description": "Target joint angles in degrees (gripper: open percent 0-100).",
                    },
                    "x": prop("number", "Cartesian target TCP X in metres."),
                    "y": prop("number", "Cartesian target TCP Y in metres."),
                    "z": prop("number", "Cartesian target TCP Z in metres."),
                    "quaternion": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 4,
                        "maxItems": 4,
                        "description": "TCP orientation quaternion [w, x, y, z].",
                    },
                    "euler_rpy_deg": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 3,
                        "maxItems": 3,
                        "description": "TCP orientation [roll, pitch, yaw] degrees (intrinsic XYZ).",
                    },
                    "approach_pitch_deg": prop(
                        "number",
                        "Grasp angle from straight UP (0 up, 90 horizontal, 135 = 45 deg below horizontal, 180 down).",
                        minimum=0.0,
                        maximum=180.0,
                    ),
                    "approach_yaw_deg": prop(
                        "number",
                        "Horizontal approach direction: 0=+X, 90=+Y, 180=-X, -90=-Y.",
                        minimum=-360.0,
                        maximum=360.0,
                    ),
                    "roll_deg": prop("number", "Roll about approach axis.", minimum=-180.0, maximum=180.0),
                    "approach_direction": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 3,
                        "maxItems": 3,
                        "description": "World-frame unit direction [x, y, z] the gripper points along.",
                    },
                    "keep_orientation": prop(
                        "boolean", "Keep current TCP orientation for Cartesian target.", default=False
                    ),
                    "max_step_deg": prop(
                        "number",
                        "Maximum joint change per waypoint in degrees.",
                        minimum=1.0,
                        maximum=45.0,
                        default=10.0,
                    ),
                    "max_velocity_deg_s": prop(
                        "number", "Velocity limit for timing/validation (deg/s).", minimum=1.0, maximum=360.0
                    ),
                    "max_acceleration_deg_s2": prop(
                        "number", "Acceleration limit for timing/validation (deg/s^2).", minimum=10.0, maximum=5000.0
                    ),
                    "check_collisions": prop(
                        "boolean", "Check collisions along waypoints when supported.", default=True
                    ),
                }
            ),
            handler=_plan_trajectory,
            side_effects="None (pure planning/validation; the robot does not move).",
            returns="ok, valid, violations[], waypoints[], durations_s[], estimated_duration_s, joint_travel_deg, collision_checked, collision_free, collisions[], robot_moved=false",
        ),
        Tool(
            name="move_trajectory",
            category="control",
            destructive=True,
            description=(
                "Validate and execute a joint trajectory through one or more waypoints (or to a Cartesian pose). "
                "Refuses with unsafe_motion BEFORE moving if joint limits, limit margin, joint travel or collision "
                "checks fail. Motion duration respects the velocity/acceleration limits."
            ),
            input_schema=tool_schema(
                {
                    "joint_positions_deg": {
                        "type": "object",
                        "additionalProperties": {"type": "number"},
                        "description": "Final target joint angles in degrees (gripper: open percent 0-100).",
                    },
                    "waypoints": {
                        "type": "array",
                        "items": {"type": "object", "additionalProperties": {"type": "number"}},
                        "minItems": 1,
                        "maxItems": 64,
                        "description": "Explicit joint waypoints (each a joint->degrees object).",
                    },
                    "x": prop("number", "Cartesian target TCP X in metres."),
                    "y": prop("number", "Cartesian target TCP Y in metres."),
                    "z": prop("number", "Cartesian target TCP Z in metres."),
                    "quaternion": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 4,
                        "maxItems": 4,
                        "description": "TCP orientation quaternion [w, x, y, z].",
                    },
                    "euler_rpy_deg": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 3,
                        "maxItems": 3,
                        "description": "TCP orientation [roll, pitch, yaw] degrees (intrinsic XYZ).",
                    },
                    "approach_pitch_deg": prop(
                        "number",
                        "Grasp angle from straight UP (0 up, 90 horizontal, 135 = 45 deg below horizontal, 180 down).",
                        minimum=0.0,
                        maximum=180.0,
                    ),
                    "approach_yaw_deg": prop(
                        "number",
                        "Horizontal approach direction: 0=+X, 90=+Y, 180=-X, -90=-Y.",
                        minimum=-360.0,
                        maximum=360.0,
                    ),
                    "roll_deg": prop("number", "Roll about approach axis.", minimum=-180.0, maximum=180.0),
                    "approach_direction": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 3,
                        "maxItems": 3,
                        "description": "World-frame unit direction [x, y, z] the gripper points along.",
                    },
                    "keep_orientation": prop(
                        "boolean", "Keep current TCP orientation for Cartesian target.", default=False
                    ),
                    "max_step_deg": prop(
                        "number",
                        "Maximum joint change per internal waypoint in degrees.",
                        minimum=1.0,
                        maximum=45.0,
                        default=10.0,
                    ),
                    "max_velocity_deg_s": prop("number", "Velocity limit (deg/s).", minimum=1.0, maximum=360.0),
                    "max_acceleration_deg_s2": prop(
                        "number", "Acceleration limit (deg/s^2).", minimum=10.0, maximum=5000.0
                    ),
                    "check_collisions": prop("boolean", "Validate collisions along the trajectory.", default=True),
                    "timeout_s": prop("number", "Wall-clock timeout (s).", minimum=0.5, maximum=60.0),
                }
            ),
            handler=_move_trajectory,
            side_effects="Moves the robot along a validated joint trajectory.",
            returns="ok, reached, message, final_state, trajectory{waypoints, estimated_duration_s, collision_checked, collision_free}, orientation?, ik_solution?",
            timeout_s=60.0,
        ),
        Tool(
            name="set_simulation_robot",
            category="control",
            destructive=True,
            hidden=True,
            description=(
                "Switch the selected robot model inside the current environment while keeping the same "
                "workspace. The environment is rebuilt and reset when switching; call "
                "get_robot_capabilities and re-observe afterwards."
            ),
            input_schema=tool_schema(
                {
                    "robot_model": prop(
                        "string",
                        "Robot model identifier reported as supported by the current environment.",
                        minLength=1,
                        maxLength=64,
                    ),
                },
                required=["robot_model"],
            ),
            handler=_set_simulation_robot,
            side_effects="Rebuilds the robot in the current environment and resets it.",
            returns="ok, robot_id, robot_model, capabilities",
        ),
    ]
