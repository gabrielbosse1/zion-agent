"""Recovery and contact-hardening tools.

Adds the capabilities the reasoning agent genuinely needs for contact-rich
real-world recovery without duplicating existing implementations:

* ``inspect_multiview`` – capture several camera views (and optional
  localisation overlays) in one call for re-observation after a failed grasp
  or an occluded/ambiguous object.
* ``assess_grip_stability`` – turn force/opening/slip telemetry into a bounded
  closed-loop force recommendation (ramp up within the object's fracture limit,
  hold, or back off) for slippery/oily/partial-contact objects.
* ``rotate_tcp`` – roll/reorient the tool about the current approach axis (or
  a world axis) with the same IK/collision/safety preflight as other motion
  tools, for cable/plug alignment.
* ``servo_contact_move`` – guarded incremental linear motion until a target
  contact force is reached, automatically stopping and backing off on force
  spikes (latch depression, seating, clip actuation).
* ``plan_regrasp`` – measure the object again from the camera, generate and
  rank alternative grasp candidates with IK/collision checks and recommend a
  force strategy after slip/failure, without moving the robot.

Every handler goes through the same RobotInterface/ToolRegistry path as the
other tools; model-facing payloads are sanitized centrally in
:class:`zion_agent.tools.base.ToolRegistry`.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from ..mathutil import (
    quat_angle_between,
    quat_mul,
    quat_normalize,
    quat_rotate,
)
from ..robots.base import RobotError
from ..robots.end_effector import current_config, default_pose_from_effective, effective_pose_from_default
from .base import Tool, ToolContext, ToolError, prop, tool_schema
from .control import (
    _motion_result,
    _preflight_pose,
    _safe_motion_duration,
    _safety_dict,
    ctx_timeout,
)
from .perception_tools import SURFACE_Z, _localize_object


def _robot_error(exc: RobotError) -> None:
    raise ToolError(exc.code, exc.message, exc.details) from exc


# --------------------------------------------------------------------------- #
# inspect_multiview
# --------------------------------------------------------------------------- #


def _inspect_multiview(
    ctx: ToolContext,
    cameras: Any = None,
    prompts: Any = None,
    width: int = 0,
    height: int = 0,
    quality: int = 85,
    max_views: int = 4,
    auto_relax_threshold: bool = True,
) -> dict[str, Any]:
    """Capture up to ``max_views`` camera views (+ optional localisation)."""
    from .observation import _get_image

    cams_mgr = ctx.require_cameras()
    if cameras is None:
        names = []
        for meta in cams_mgr.list_cameras():
            if meta.get("enabled", True):
                names.append(str(meta.get("alias") or meta.get("camera_id")))
    elif isinstance(cameras, str):
        names = [cameras]
    else:
        names = [str(c) for c in cameras]
    names = [n for n in names if n][: max(1, min(int(max_views), 4))]
    if not names:
        raise ToolError("cameras_unavailable", "No enabled cameras available for multi-view inspection.")
    views: list[dict[str, Any]] = []
    llm_images: list[dict[str, Any]] = []
    for name in names:
        entry: dict[str, Any] = {"camera": name}
        try:
            img = _get_image(
                ctx, camera=name, width=int(width), height=int(height), format="jpeg_file", quality=int(quality)
            )
            entry["image"] = {k: img.get(k) for k in ("saved_path", "width", "height", "frame_id", "intrinsics", "ts")}
            for ref in img.get("llm_images") or []:
                if len(llm_images) < 4:
                    llm_images.append(ref)
        except ToolError as exc:
            entry["image_error"] = exc.to_dict()
        if prompts is not None and (not isinstance(prompts, list) or prompts):
            try:
                loc = _localize_object(
                    ctx,
                    camera=name,
                    prompts=prompts,
                    compute_spatial=True,
                    save_overlay=True,
                    include_masks=False,
                    auto_relax_threshold=bool(auto_relax_threshold),
                )
                entry["localization"] = {
                    "provider": loc.get("provider"),
                    "model_id": loc.get("model_id"),
                    "backend_kind": loc.get("backend_kind"),
                    "is_sam31": loc.get("is_sam31"),
                    "instance_count": loc.get("instance_count"),
                    "instances": [
                        {k: i.get(k) for k in ("id", "label", "score", "bbox_xyxy", "centroid_px", "spatial", "pose")}
                        for i in (loc.get("instances") or [])[:8]
                    ],
                    "overlay_path": loc.get("overlay_path"),
                    "threshold_relaxation": loc.get("threshold_relaxation"),
                    "tracking": loc.get("tracking"),
                }
                for ref in loc.get("llm_images") or []:
                    if len(llm_images) < 4 and all(r.get("path") != ref.get("path") for r in llm_images):
                        llm_images.append(ref)
            except ToolError as exc:
                entry["localization_error"] = exc.to_dict()
        views.append(entry)
    return {
        "ok": all("image" in v for v in views),
        "camera_count": len(views),
        "views": views,
        "llm_images": llm_images,
        "note": (
            "Multi-view RGB (and optional segmentation overlays composited on the same RGB frames); "
            "no standalone mask images. Re-observe after failures or occlusion before replanning."
        ),
    }


# --------------------------------------------------------------------------- #
# assess_grip_stability
# --------------------------------------------------------------------------- #


def _assess_grip_stability(
    ctx: ToolContext,
    regrasp: bool = False,
    max_force_n: float | None = None,
    min_force_n: float | None = None,
    proposed_increment_n: float = 1.0,
) -> dict[str, Any]:
    """Assess slip/force margin and recommend a bounded grip-force change."""
    robot = ctx.require_robot()
    try:
        eff = robot.get_effort()
        state = robot.get_state()
        tel = robot.get_force_telemetry() if hasattr(robot, "get_force_telemetry") else eff
    except RobotError as exc:
        _robot_error(exc)
        raise AssertionError("unreachable")
    force_source = eff.get("force_source") or tel.get("force_source") or "none"
    force = eff.get("contact_force_n")
    if force is None:
        force = tel.get("contact_force_n")
    force = None if force is None else float(force)
    opening = float(
        eff.get("opening_percent") if eff.get("opening_percent") is not None else state.gripper_open_percent
    )
    width = eff.get("width_m") if eff.get("width_m") is not None else tel.get("width_m")
    limits = (tel.get("limits") or {}) if isinstance(tel, dict) else {}
    configured = (tel.get("configured_force_limits") or {}) if isinstance(tel, dict) else {}
    body_limits: dict[str, dict[str, Any]] = {}
    for src in (configured, limits):
        for body, vals in (src or {}).items():
            if isinstance(vals, dict):
                body_limits.setdefault(str(body), {}).update(vals)
    # Which bodies are currently in contact (informatics only; names are opaque
    # in task scenes and are reported by real contact/force telemetry).
    contact_bodies = [
        str(i.get("body")) for i in (tel.get("contact_impulses_ns") or []) if isinstance(i, dict) and i.get("body")
    ]
    slip_bodies: list[str] = []
    active_slip_bodies: list[str] = []
    if isinstance(tel, dict):
        slip_bodies = [str(b) for b in (tel.get("slip_bodies") or [])]
        active_slip_bodies = [str(b) for b in (tel.get("active_slip_bodies") or [])]
        for b, rec in (tel.get("bodies") or {}).items():
            if isinstance(rec, dict) and rec.get("slip") and str(b) not in slip_bodies:
                slip_bodies.append(str(b))
    slip_history = bool((isinstance(tel, dict) and tel.get("slip")) or slip_bodies)
    slip_active = bool(
        (isinstance(tel, dict) and tel.get("active_slip"))
        or active_slip_bodies
        or (isinstance(eff, dict) and eff.get("slip_detected"))
    )
    damaged = bool(isinstance(tel, dict) and (tel.get("damage") or {}).get("damaged"))
    overload = bool(isinstance(tel, dict) and tel.get("overload"))
    # Historical slip is still a slip when the object is no longer being held
    # (force dropped); once a fresh contact carries >= min_target stably, the
    # grip is considered recovered unless slip is currently active.
    slip_detected = bool(
        slip_active
        or (slip_history and (force is None or float(force) < (0.25 if min_force_n is None else float(min_force_n))))
    )
    # Safe upper bound: explicit argument > tightest active-body limit (80 % of
    # the fracture force limit) > default conservative 12 N.
    candidates: list[float] = []
    if max_force_n is not None:
        candidates.append(float(max_force_n))
    for body in set(contact_bodies + slip_bodies) or set(body_limits):
        lim = body_limits.get(body) or {}
        if lim.get("max_force_n") is not None:
            candidates.append(0.8 * float(lim["max_force_n"]))
        elif lim.get("fragile_force_n") is not None:
            candidates.append(0.75 * float(lim["fragile_force_n"]))
    safe_max = min(candidates) if candidates else 12.0
    if max_force_n is not None:
        safe_max = min(safe_max, float(max_force_n))
    min_target = 0.25 if min_force_n is None else float(min_force_n)
    increment = max(0.0, float(proposed_increment_n))
    current = 0.0 if force is None else force
    limit_body = None
    if contact_bodies and body_limits:
        try:
            limit_body = min(
                body_limits,
                key=lambda b: float(body_limits[b].get("fragile_force_n", body_limits[b].get("max_force_n", 1e9))),
            )
        except Exception:
            limit_body = None
    if force_source == "none" or (force is None and opening <= 0.5):
        action = "no_force_feedback"
        suggested = None
        rationale = (
            "No force/contact feedback is available or fingers appear fully closed; "
            "use localize_object + verify_grasp or set_gripper with a predicted opening."
        )
    elif damaged or overload:
        action = "back_off"
        suggested = max(0.0, current - max(increment, 0.5))
        rationale = "Overload/damage telemetry is active; relieve force and re-observe before continuing."
    elif slip_detected and force is not None and current >= safe_max - 1e-6:
        action = "release_and_regrasp" if regrasp else "reposition"
        suggested = None
        rationale = (
            "Slip persists at the safe force ceiling; do not exceed the fracture limit — "
            "reposition/re-grasp on a better surface instead of squeezing harder."
        )
    elif slip_detected and current < safe_max - 1e-6:
        # Ramp toward the safe cap in bounded increments; after a drop (no
        # current contact) start at a firm mid-high force below the safe cap.
        if current <= 0.1:
            step = max(max(increment, 0.5), 0.75 * safe_max)
        else:
            step = min(max(increment, 0.5), max(0.25, safe_max - current))
        suggested = round(min(safe_max, current + step), 3)
        action = "increase_grip"
        rationale = (
            "Slip/micro-slide detected; increase grip force within the connector's force limit, "
            "then re-verify the hold before moving."
        )
    elif force is not None and current >= 0.95 * safe_max:
        action = "back_off"
        suggested = round(0.75 * safe_max, 3)
        rationale = "Current force is at/near the safe force ceiling; back off to avoid crushing."
    elif force is not None and current >= min_target:
        action = "hold"
        suggested = round(current, 3)
        rationale = "Contact is stable with margin; maintain this force while moving and verify again after lift."
    else:
        action = "increase_grip"
        suggested = round(min(safe_max, max(min_target, current + max(increment, 0.25))), 3)
        rationale = "Contact force is below the minimum firm-grip threshold; close further in small steps."
    return {
        "ok": True,
        "force_source": force_source,
        "slip_detected": bool(slip_detected),
        "slip_active": bool(slip_active),
        "slip_history": bool(slip_history),
        "slipping_bodies": slip_bodies,
        "contact_bodies": contact_bodies,
        "current_force_n": None if force is None else round(float(force), 4),
        "opening_percent": round(opening, 2),
        "width_m": round(float(width), 4) if width is not None else None,
        "overload": overload,
        "damaged": damaged,
        "safe_max_force_n": round(float(safe_max), 3),
        "limit_body": limit_body,
        "body_limits": body_limits,
        "recommended_action": action,
        "suggested_target_force_n": suggested,
        "rationale": rationale,
        "note": (
            "Force limits are configured safety thresholds; for hardware force_source='motor_torque' is an "
            "estimate without an F/T sensor. Always re-verify hold with verify_grasp after adjusting."
        ),
    }


# --------------------------------------------------------------------------- #
# rotate_tcp
# --------------------------------------------------------------------------- #


def _rotate_tcp(
    ctx: ToolContext,
    angle_deg: float,
    axis: str = "approach",
    duration_s: float | None = None,
    timeout_s: float | None = None,
) -> dict[str, Any]:
    """Rotate the effective TCP in place about the approach axis or a world axis."""
    robot = ctx.require_robot()
    caps = robot.get_capabilities()
    if not caps.supports_cartesian:
        raise ToolError("unsupported", f"{robot.name} does not support Cartesian orientation control.")
    if abs(float(angle_deg)) > 180.0:
        raise ToolError("invalid_arguments", "angle_deg must be within [-180, 180].")
    if axis not in ("approach", "tcp_x", "tcp_y", "tcp_z", "world_x", "world_y", "world_z"):
        raise ToolError("invalid_arguments", "axis must be approach/tcp_x/tcp_y/tcp_z/world_x/world_y/world_z.")
    ee_cfg = current_config(ctx, robot)
    try:
        state = robot.get_state()
    except RobotError as exc:
        _robot_error(exc)
        raise AssertionError("unreachable")
    if state.tcp_pose is None:
        raise ToolError("unsupported", f"{robot.name} does not report a TCP pose.")
    p_eff, q_eff = effective_pose_from_default(state.tcp_pose.position, state.tcp_pose.quaternion, ee_cfg)
    q_cur = quat_normalize([float(v) for v in q_eff])
    if axis.startswith("world_"):
        idx = {"world_x": 0, "world_y": 1, "world_z": 2}[axis]
        ax = [0.0, 0.0, 0.0]
        ax[idx] = 1.0
    else:
        local_idx = {"approach": 0, "tcp_x": 0, "tcp_y": 1, "tcp_z": 2}[axis]
        local = [0.0, 0.0, 0.0]
        local[local_idx] = 1.0
        ax = [float(v) for v in quat_rotate(q_cur, local)]
    half = math.radians(float(angle_deg)) / 2.0
    s = math.sin(half)
    q_delta = [math.cos(half), ax[0] * s, ax[1] * s, ax[2] * s]
    q_target = [float(v) for v in quat_normalize(quat_mul(q_delta, q_cur))]
    target_eff = [float(v) for v in p_eff]
    flange_pos, flange_q = default_pose_from_effective(target_eff, q_target, ee_cfg)
    pre = _preflight_pose(ctx, robot, flange_pos, flange_q, ee_config=ee_cfg)
    timing = None
    eff_duration = duration_s
    chosen = pre.get("chosen") if isinstance(pre, dict) else None
    if chosen is not None:
        eff_duration, timing = _safe_motion_duration(
            ctx,
            robot,
            {k: float(v) for k, v in chosen["joint_positions_deg"].items()},
            _safety_dict(ctx, ee_cfg),
            requested_duration_s=duration_s,
        )
    try:
        res = robot.move_cartesian(
            flange_pos, flange_q, duration_s=eff_duration, timeout_s=float(timeout_s or ctx_timeout(ctx))
        )
    except RobotError as exc:
        _robot_error(exc)
        raise AssertionError("unreachable")
    orientation = {
        "mode": f"rotate_{axis}",
        "axis_world": [round(float(v), 5) for v in ax],
        "angle_deg": float(angle_deg),
        "quaternion_wxyz": [round(float(v), 6) for v in q_target],
        "rotation_error_rad": round(float(quat_angle_between(q_cur, q_target)), 5),
        "approach_direction_world": [round(float(v), 4) for v in quat_rotate(q_target, [1.0, 0.0, 0.0])],
    }
    extra = {
        "target_pose_m": target_eff,
        "target_quaternion_wxyz": q_target,
        "flange_target_pose_m": flange_pos,
        "orientation": orientation,
        "mode": "rotate_in_place",
    }
    if timing is not None:
        extra["motion_timing"] = timing
    if not ee_cfg.is_default():
        extra.update({"end_effector_config": ee_cfg.summary(), "flange_target_quaternion_wxyz": flange_q})
    return _motion_result(ctx, robot, res, "rotate_tcp", targets=extra, extra=extra)


# --------------------------------------------------------------------------- #
# servo_contact_move
# --------------------------------------------------------------------------- #


def _servo_contact_move(
    ctx: ToolContext,
    direction: list[float],
    max_distance_m: float = 0.02,
    target_force_n: float = 2.0,
    max_force_n: float = 8.0,
    step_m: float = 0.002,
    step_duration_s: float = 0.12,
    timeout_s: float | None = None,
) -> dict[str, Any]:
    """Move incrementally along ``direction`` until contact force or stop/backoff."""
    from ..robots.end_effector import current_config, effective_pose_from_default
    from .control import _move_linear

    robot = ctx.require_robot()
    if len(direction) != 3 or not all(math.isfinite(float(v)) for v in direction):
        raise ToolError("invalid_arguments", "direction must be [x, y, z] finite.")
    vec = np.asarray([float(v) for v in direction], dtype=float)
    n = float(np.linalg.norm(vec))
    if n < 1e-9:
        raise ToolError("invalid_arguments", "direction must be non-zero.")
    vec = vec / n
    if max_distance_m <= 0 or step_m <= 0 or step_m > max_distance_m:
        raise ToolError("invalid_arguments", "Require 0 < step_m <= max_distance_m.")
    if target_force_n <= 0 or max_force_n <= 0:
        raise ToolError("invalid_arguments", "target_force_n and max_force_n must be > 0.")
    if max_force_n < target_force_n:
        raise ToolError("invalid_arguments", "max_force_n must be >= target_force_n.")
    if max_distance_m > 0.15:
        raise ToolError(
            "invalid_arguments", "max_distance_m is limited to 0.15 m per guarded move; split longer moves."
        )
    limit_s = float(timeout_s or ctx_timeout(ctx))
    sim_start, wall_start = getattr(robot.get_state(), "sim_time", None), time.monotonic()

    def _remaining() -> float:
        """Time left. A simulation counts its own time, so a slow computer gives the same result."""
        if sim_start is None:
            return limit_s - (time.monotonic() - wall_start)
        return limit_s - (float(robot.get_state().sim_time) - sim_start)

    try:
        eff0 = robot.get_effort()
    except RobotError as exc:
        _robot_error(exc)
        raise AssertionError("unreachable")
    if eff0.get("force_source", "none") == "none" and eff0.get("contact_force_n") is None:
        raise ToolError(
            "force_unavailable", "Guarded contact move needs force feedback (or use short move_linear steps)."
        )
    grip_at_start = float(eff0.get("contact_force_n") or 0.0)
    felt = robot.get_hand_force() is not None

    def _contact_force(eff: dict[str, Any]) -> float:
        """Force against the motion. The squeeze on a held object is not contact with the world."""
        hand = robot.get_hand_force() if felt else None
        if hand is not None:
            return max(0.0, -float(np.dot(hand, vec)))
        return max(0.0, float(eff.get("contact_force_n") or 0.0) - grip_at_start)

    trace: list[dict[str, Any]] = []
    travelled = 0.0
    backed_off = False
    reason = "max_distance"
    steps = int(math.ceil(max_distance_m / step_m))
    last_force = _contact_force(eff0)

    def _step(delta_vec: np.ndarray, duration: float, timeout: float) -> dict[str, Any]:
        # Compute the target from the current EFFECTIVE TCP so script-scoped
        # tool offsets are respected, then move via move_linear with a tight
        # per-step IK tolerance (default 4 mm tolerance would swallow small
        # guarded steps).
        state = robot.get_state()
        if state.tcp_pose is None:
            raise ToolError("unsupported", f"{robot.name} does not report a TCP pose.")
        ee_cfg = current_config(ctx, robot)
        p_eff, _ = effective_pose_from_default(state.tcp_pose.position, state.tcp_pose.quaternion, ee_cfg)
        tgt = [float(p_eff[i] + float(delta_vec[i])) for i in range(3)]
        d_norm = float(np.linalg.norm(delta_vec))
        tol = max(0.0005, min(0.001, max(d_norm * 0.3, 0.0005)))
        return _move_linear(
            ctx,
            x=tgt[0],
            y=tgt[1],
            z=tgt[2],
            keep_orientation=True,
            duration_s=float(duration),
            timeout_s=float(timeout),
            position_tolerance_m=tol,
            rotation_tolerance_rad=0.01,
        )

    for k in range(1, steps + 1):
        if getattr(robot, "estop_latched", False):
            reason = "estop"
            break
        if _remaining() < 0:
            reason = "timeout"
            break
        d = min(step_m, max_distance_m - travelled)
        if d <= 1e-9:
            break
        # Guarded incremental linear motion through the shared move_linear
        # handler (same safety preflight / collision checks).
        try:
            res = _step(vec * d, step_duration_s, max(1.0, _remaining()))
        except ToolError as exc:
            reason = f"motion_refused:{exc.code}"
            trace.append({"step": k, "error": exc.to_dict()})
            break
        if not res.get("ok") or not res.get("reached", res.get("ok")):
            reason = "motion_failed"
            trace.append({"step": k, "ok": False, "message": res.get("message")})
            break
        travelled += d
        try:
            eff = robot.get_effort()
            tel = robot.get_force_telemetry() if hasattr(robot, "get_force_telemetry") else {}
        except RobotError as exc:
            _robot_error(exc)
        force_now = _contact_force(eff)
        overload = bool(isinstance(tel, dict) and tel.get("overload"))
        trace.append(
            {
                "step": k,
                "distance_m": round(travelled, 4),
                "contact_force_n": round(force_now, 4),
                "opening_percent": eff.get("opening_percent"),
                "overload": overload,
            }
        )
        spike = force_now - last_force > max(0.5, target_force_n)
        if overload or force_now > max_force_n or spike:
            # Back off one step in the opposite direction; never keep pushing
            # through a contact spike or an overloaded fragile body.
            reason = (
                "overload_backoff"
                if overload
                else ("force_limit_backoff" if force_now > max_force_n else "contact_spike_backoff")
            )
            backed_off = True
            try:
                _step(vec * (-d), step_duration_s, max(1.0, min(2.0, _remaining())))
            except Exception:
                pass
            break
        if force_now >= target_force_n:
            reason = "contact_force_reached"
            last_force = force_now
            break
        last_force = force_now
    try:
        final_state = robot.get_state()
        final_tcp = final_state.tcp_pose.to_dict() if final_state.tcp_pose else None
        eff_final = robot.get_effort()
        last_force = _contact_force(eff_final)
    except RobotError as exc:
        _robot_error(exc)
    return {
        "ok": reason in ("contact_force_reached", "max_distance") and not backed_off,
        "reason": reason,
        "contact_reached": reason == "contact_force_reached",
        "backed_off": backed_off,
        "distance_moved_m": round(travelled, 4),
        "contact_force_n": round(last_force, 4),
        "grip_force_n": eff_final.get("contact_force_n"),
        "force_basis": "force_on_hand" if felt else "change_of_grip_force",
        "target_force_n": float(target_force_n),
        "max_force_n": float(max_force_n),
        "force_source": eff_final.get("force_source", eff0.get("force_source")),
        "steps": len(trace),
        "force_trace": trace[-20:],
        "final_tcp_pose": final_tcp,
        "note": (
            "Guarded incremental contact motion; backs off on overload/spike. "
            "Re-observe and verify seating/grasp after contact."
        ),
    }


# --------------------------------------------------------------------------- #
# plan_regrasp
# --------------------------------------------------------------------------- #


def _plan_regrasp(
    ctx: ToolContext,
    object_prompt: str,
    camera: str = "overhead",
    second_camera: str | None = None,
    surface_z_m: float | None = None,
    max_candidates: int = 6,
    slip_detected: bool = False,
    current_force_n: float | None = None,
    max_force_n: float | None = None,
) -> dict[str, Any]:
    """Measure the object and rank alternative regrasp candidates without moving."""
    robot = ctx.require_robot()
    caps = robot.get_capabilities()
    if not caps.supports_cartesian or not caps.supports_ik:
        raise ToolError("unsupported", f"{robot.name} does not support IK Cartesian regrasp planning.")
    loc = _localize_object(
        ctx,
        camera=camera,
        prompts=[object_prompt],
        compute_spatial=True,
        save_overlay=True,
        include_masks=False,
        second_camera=second_camera,
        surface_z_m=surface_z_m,
    )
    valid = [
        i
        for i in (loc.get("instances") or [])
        if (i.get("spatial") or {}).get("valid") and (i.get("spatial") or {}).get("centroid_world_m")
    ]
    if not valid:
        seen = bool(loc.get("instances"))
        return {
            "ok": False,
            "object_prompt": object_prompt,
            "reason": "position_unknown" if seen else "object_not_localised",
            "note": loc.get("spatial_note") or "",
            "localization": {"provider": loc.get("provider"), "instance_count": loc.get("instance_count")},
            "suggested_action": "Re-observe from another camera/view (inspect_multiview), adjust prompt/threshold, "
            "or clear occluders before trying a different grasp.",
            "robot_moved": False,
        }
    best = max(valid, key=lambda i: float(i.get("score", 0.0)))
    spatial = best.get("spatial") or {}
    pose = best.get("pose") or {}
    sug = pose.get("grasp_suggestion") or spatial.get("grasp_suggestion") or {}
    gp = [float(v) for v in (sug.get("grasp_point_world_m") or spatial.get("centroid_world_m"))]
    width = sug.get("expected_width_m") or spatial.get("footprint_m", [0.04])[0]
    candidates: list[dict[str, Any]] = []
    base_orients = []
    for cand in sug.get("candidate_orientations") or []:
        base_orients.append(
            (
                float(cand.get("approach_pitch_deg", 135.0)),
                float(cand.get("approach_yaw_deg", 0.0)),
                float(cand.get("roll_deg", 0.0)),
            )
        )
    if not base_orients:
        base_orients = [(135.0, 0.0, 0.0), (150.0, 0.0, 0.0), (90.0, 0.0, 0.0)]
    # Alternative regrasp hints: opposite approach yaw, wrist-roll spins for
    # tilted connectors/cables, and a slightly raised grasp point.
    expanded = []
    for pitch, yaw, roll in base_orients:
        expanded.append((pitch, yaw, roll, "nominal"))
        expanded.append((pitch, yaw + 180.0, roll, "opposite_yaw"))
        if abs(roll) < 1e-6:
            expanded.append((pitch, yaw, 90.0, "roll_90"))
    seen = set()
    from .control import _resolve_orientation
    from .geometry import _rank_ik_solutions

    ee_cfg = current_config(ctx, robot)
    try:
        ref = {j: float(robot.get_state().joint_positions_deg.get(j, 0.0)) for j in caps.arm_joint_names}
    except Exception:
        ref = {}
    for pitch, yaw, roll, label in expanded:
        key = (round(pitch, 1), round((yaw + 180.0) % 360.0 - 180.0, 1), round(roll, 1))
        if key in seen:
            continue
        seen.add(key)
        try:
            q_eff, info = _resolve_orientation(
                robot, approach_pitch_deg=pitch, approach_yaw_deg=yaw, roll_deg=roll, ee_config=ee_cfg
            )
            flange_pos, flange_q = default_pose_from_effective(gp, q_eff, ee_cfg)
            from ..robots.end_effector import merge_ik_options

            sols = robot.find_ik_solutions(flange_pos, flange_q, **merge_ik_options(ee_cfg))
            if not sols:
                continue
            ranked = _rank_ik_solutions(ctx, robot, sols, ref, ee_config=ee_cfg)
            top = ranked[0]
            candidates.append(
                {
                    "label": label,
                    "approach_pitch_deg": pitch,
                    "approach_yaw_deg": yaw,
                    "roll_deg": roll,
                    "orientation": info,
                    "grasp_point_world_m": [round(float(v), 4) for v in gp],
                    "pre_hover_m": [round(float(gp[0]), 4), round(float(gp[1]), 4), round(float(gp[2]) + 0.08, 4)],
                    "expected_width_m": round(float(width), 4) if width else None,
                    "joint_positions_deg": top.get("joint_positions_deg"),
                    "position_error_m": top.get("position_error_m"),
                    "rotation_error_rad": top.get("rotation_error_rad"),
                    "collision_free": top.get("collision_free"),
                    "limit_margin_deg": top.get("limit_margin_deg"),
                    "joint_travel_deg": top.get("joint_travel_deg"),
                    "near_singularity": top.get("near_singularity"),
                    "score": [
                        0 if top.get("collision_free") is False else 1,
                        0 if top.get("near_singularity") else 1,
                        -float(top.get("joint_travel_deg") or 999.0),
                    ],
                }
            )
        except (RobotError, ToolError):
            continue
    candidates.sort(key=lambda c: tuple(c.get("score", [])))
    safe_max = float(max_force_n) if max_force_n is not None else 8.0
    if slip_detected:
        action = (
            "open, re-observe and re-grasp at a candidate orientation/point; ramp grip in increments "
            f"up to {min(safe_max, (float(current_force_n or 0.0) + 2.0)):.2f} N and never exceed {safe_max:.2f} N"
        )
    else:
        action = "approach the top candidate, close with force feedback, then verify_grasp before lifting"
    return {
        "ok": bool(candidates),
        "object_prompt": object_prompt,
        "provider": loc.get("provider"),
        "model_id": loc.get("model_id"),
        "is_sam31": loc.get("is_sam31"),
        "object_world_m": [round(float(v), 4) for v in spatial.get("centroid_world_m", [])],
        "expected_width_m": round(float(width), 4) if width else None,
        "candidates": candidates[: max(1, int(max_candidates))],
        "candidate_count": len(candidates),
        "overlay_path": loc.get("overlay_path"),
        "llm_images": loc.get("llm_images") or [],
        "suggested_action": action,
        **{k: spatial[k] for k in ("estimated", "method", "position_error_m", "width_error_m") if k in spatial},
        "force_plan": {
            "slip_detected": bool(slip_detected),
            "current_force_n": current_force_n,
            "safe_max_force_n": safe_max,
        },
        "robot_moved": False,
        "message": (
            "Regrasp candidates ranked by collision-free status, singularity and joint travel. "
            "The robot did not move; approach the chosen candidate and verify the grasp."
        ),
    }


def recovery_tools() -> list[Tool]:
    """Build recovery/contact-hardening tool definitions."""
    return [
        Tool(
            name="inspect_multiview",
            category="observation",
            description=(
                "Capture RGB from several cameras in one call (default: all enabled cameras, up to 4) and, when "
                "prompts are given, localize objects in each view with annotated overlays composited on the real "
                "images. Use to re-observe an occluded/moved object, check cable/port alignment from second angles, "
                "or verify an action from multiple viewpoints. Requires no prior model of the robot; inspect "
                "get_robot_capabilities/get_robot_state first."
            ),
            input_schema=tool_schema(
                {
                    "cameras": {
                        "type": ["string", "array"],
                        "items": {"type": "string"},
                        "description": "Camera id/alias or list (default all enabled cameras).",
                    },
                    "prompts": {
                        "type": ["string", "array"],
                        "items": {"type": "string"},
                        "description": "Optional segmentation prompts to localize in every view.",
                    },
                    "width": prop("integer", "Capture width (0 = configured).", minimum=0, maximum=2048, default=0),
                    "height": prop("integer", "Capture height (0 = configured).", minimum=0, maximum=2048, default=0),
                    "quality": prop("integer", "JPEG quality.", minimum=30, maximum=95, default=85),
                    "max_views": prop("integer", "Maximum number of views.", minimum=1, maximum=4, default=4),
                    "auto_relax_threshold": prop(
                        "boolean", "Allow one threshold relaxation for empty localization.", default=True
                    ),
                }
            ),
            handler=_inspect_multiview,
            returns="ok, camera_count, views[{camera, image, localization|localization_error}], llm_images",
            side_effects="Captures camera frames and (with prompts) saves overlays; records frames if an episode is active.",
            exposed_to_sandbox=True,
        ),
        Tool(
            name="assess_grip_stability",
            category="observation",
            description=(
                "Assess current grip contact from force/opening/telemetry: detects slip/micro-slide, overload or "
                "damage, computes the safe maximum force from the contacted object's fracture limit, and returns a "
                "bounded recommended action (increase_grip within limit, hold, back_off, release_and_regrasp). "
                "Use in a closed loop after lifting/slipping instead of blindly squeezing."
            ),
            input_schema=tool_schema(
                {
                    "regrasp": prop(
                        "boolean",
                        "Hint that a regrasp is possible if slip persists at the force ceiling.",
                        default=False,
                    ),
                    "max_force_n": prop(
                        "number",
                        "Optional explicit safe force ceiling (N); tighter than object limit.",
                        minimum=0.1,
                        maximum=60.0,
                    ),
                    "min_force_n": prop("number", "Minimum firm-grip force threshold (N).", minimum=0.05, maximum=30.0),
                    "proposed_increment_n": prop(
                        "number",
                        "Grip force increment to recommend on slip (N).",
                        minimum=0.05,
                        maximum=10.0,
                        default=1.0,
                    ),
                }
            ),
            handler=_assess_grip_stability,
            returns="force_source, slip_detected, current_force_n, safe_max_force_n, recommended_action, suggested_target_force_n, rationale",
            side_effects="Reads robot effort/state/telemetry only.",
            exposed_to_sandbox=True,
        ),
        Tool(
            name="rotate_tcp",
            category="control",
            destructive=True,
            description=(
                "Rotate the tool in place about the current effective-TCP approach axis (default; spins the gripper "
                "like wrist roll) or a TCP/world axis, with the same IK, collision and safety preflight as move_* tools. "
                "Useful for aligning USB/RJ45 plugs, cable bends and latch/roll orientations without translating."
            ),
            input_schema=tool_schema(
                {
                    "angle_deg": prop(
                        "number",
                        "Rotation angle in degrees (positive = right-hand rule about the axis).",
                        minimum=-180.0,
                        maximum=180.0,
                    ),
                    "axis": prop(
                        "string",
                        "Rotation axis.",
                        enum=["approach", "tcp_x", "tcp_y", "tcp_z", "world_x", "world_y", "world_z"],
                        default="approach",
                    ),
                    "duration_s": prop(
                        "number", "Motion duration in seconds (omit for safe automatic).", minimum=0.02, maximum=30.0
                    ),
                    "timeout_s": prop("number", "Wall-clock timeout in seconds.", minimum=0.5, maximum=60.0),
                },
                required=["angle_deg"],
            ),
            handler=_rotate_tcp,
            returns="ok, reached, final_state, orientation{axis_world, angle_deg, quaternion_wxyz, approach_direction_world}, motion_timing",
            side_effects="Moves the robot wrist/arm in place after safety preflight; no motion on IK/collision refusal.",
            timeout_s=30.0,
        ),
        Tool(
            name="servo_contact_move",
            category="control",
            destructive=True,
            description=(
                "Guarded incremental linear motion along a world/base-frame direction until contact force reaches "
                "target_force_n, max_distance_m is travelled, a force spike/overload occurs (back off one step) or "
                "motion is refused. Use it to approach a surface you cannot place exactly. The force is what pushes "
                "against the motion, not the grip on a held object. To press, insert, pull or turn, use the force "
                "skills (press_part, plug_in, pull_part, turn_part)."
            ),
            input_schema=tool_schema(
                {
                    "direction": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 3,
                        "maxItems": 3,
                        "description": "World-frame direction [x, y, z] (normalised internally).",
                    },
                    "max_distance_m": prop(
                        "number",
                        "Maximum travel along direction (<= 0.15 m).",
                        minimum=0.0005,
                        maximum=0.15,
                        default=0.02,
                    ),
                    "target_force_n": prop(
                        "number",
                        "Stop when contact force reaches this value (N).",
                        minimum=0.1,
                        maximum=60.0,
                        default=2.0,
                    ),
                    "max_force_n": prop(
                        "number",
                        "Force ceiling; exceed -> back off one step (N).",
                        minimum=0.1,
                        maximum=60.0,
                        default=8.0,
                    ),
                    "step_m": prop(
                        "number", "Incremental step distance (m).", minimum=0.0005, maximum=0.02, default=0.002
                    ),
                    "step_duration_s": prop(
                        "number", "Duration per incremental step (s).", minimum=0.02, maximum=1.0, default=0.12
                    ),
                    "timeout_s": prop("number", "Wall-clock timeout (s).", minimum=1.0, maximum=120.0),
                },
                required=["direction"],
            ),
            handler=_servo_contact_move,
            returns="ok, reason, contact_reached, backed_off, distance_moved_m, contact_force_n, force_trace, final_tcp_pose",
            side_effects="Moves the TCP incrementally via move_relative with full safety preflight; backs off on contact spike/overload.",
            timeout_s=120.0,
        ),
        Tool(
            name="plan_regrasp",
            category="control",
            description=(
                "Re-localize an object from the camera and plan alternative grasp candidates (nominal, opposite-yaw, "
                "90-deg wrist-roll spins, tilted approaches) with IK, collision, limit-margin and travel checks. "
                "Returns a ranked plan and a force strategy after slip; never moves the robot."
            ),
            input_schema=tool_schema(
                {
                    "object_prompt": prop(
                        "string", "Segmentation prompt identifying the object/connector.", minLength=1, maxLength=200
                    ),
                    "camera": prop("string", "Camera id/alias.", default="overhead"),
                    "second_camera": prop("string", "Only for cameras without depth, as in localize_object."),
                    "surface_z_m": SURFACE_Z,
                    "max_candidates": prop(
                        "integer", "Maximum ranked candidates returned.", minimum=1, maximum=12, default=6
                    ),
                    "slip_detected": prop("boolean", "True when the previous grasp slipped.", default=False),
                    "current_force_n": prop(
                        "number", "Force measured during the failed/slipping grasp (N).", minimum=0.0, maximum=60.0
                    ),
                    "max_force_n": prop("number", "Safe object force ceiling (N).", minimum=0.1, maximum=60.0),
                },
                required=["object_prompt"],
            ),
            handler=_plan_regrasp,
            returns="ok, object_world_m, expected_width_m, candidates[{label, orientation, grasp_point_world_m, pre_hover_m, joint_positions_deg, collision_free, limit_margin_deg, joint_travel_deg}], suggested_action, robot_moved=false",
            side_effects="Runs perception/localization and IK queries only; saves an overlay image; does not move the robot.",
            timeout_s=120.0,
        ),
    ]
