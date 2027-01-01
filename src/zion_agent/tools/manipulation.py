"""Force-aware grasping tools: ``grasp_object``, ``verify_grasp`` and ``get_effort``.

Workflow the reasoning agent / code-as-policy is expected to follow ("predict → close with
force feedback → look → confirm"):

1. Observe with ``localize_object`` → each instance carries a ``grasp_suggestion`` with the
   predicted jaw width (``expected_width_m``) and a grasp orientation (``approach_pitch_deg``
   / ``approach_yaw_deg``).
2. ``grasp_object(expected_width_m=..., target_force_n=...)`` closes the gripper in small
   steps, reading force feedback after every step and stopping as soon as the contact force
   reaches the target (or the gripper is fully closed / times out).  It compares the measured
   jaw width against the prediction, records the trajectory and holds at the contact opening
   instead of crushing the object.  It never claims a grasp is confirmed.
3. ``verify_grasp(object_prompt=..., lift_m=...)`` **looks**: it localises the object before
   lifting, lifts the TCP by a small amount, localises again and checks that the object rose
   with the gripper, combining that with the force and opening evidence.  Only a passing
   ``verify_grasp`` should be treated as a confirmed firm grip.

Force sources: measured contact sensor → ``contact_sensor`` (sum of normal contact forces
on both fingers); motor-effort estimate → ``motor_torque`` (no force/torque sensor) or
``none``.  Without force feedback ``grasp_object`` still closes the gripper: to just under
``expected_width_m`` when the caller predicts the width, otherwise in small steps that stop
when the measured opening stops following the command — contact showing in the position
reading instead of a force sensor. Only looking (``verify_grasp``) confirms either way.
"""

from __future__ import annotations

from math import dist
from typing import Any

from ..perception.colour_only import distance_from_ray, moved_with_gripper
from ..robots.base import (
    GRIPPER_GAP_CLOSED_M,
    GRIPPER_GAP_TRAVEL_M,
    RobotError,
)
from ..robots.end_effector import current_config
from .base import CAMERA, Tool, ToolContext, ToolError, prop, raise_robot_error, tool_schema

# Force below which the fingers are considered not yet touching an object (newtons, total).
_CONTACT_EPS_N = 0.05
# A squeeze raises the (estimated) force by at least this much in one closing step, while the
# free-motion friction bias of a motor-torque estimate sits flat (jitter only) from step to
# step. Used to tell contact apart from the bias level while closing (see _grasp_object).
_CONTACT_RISE_EPS_N = 0.15

# How much tighter than the object a gripper without force feedback closes. The motors press that much.
_WIDTH_SQUEEZE_M = 0.004
_HELD_WITHIN_M = 0.06  # an object in the gripper is seen this close to the fingertips
# Closing without force feedback: the fingers are on something once the measured opening lags the
# command by this much, and closing stops there, so the squeeze past first touch stays small.
_STALL_LAG_PERCENT = 8.0
_CONTACT_LAG_PERCENT = 2.0


# Canonical implementation lives in tools.base; the alias keeps existing call sites.
_robot_error = raise_robot_error


def _get_effort(ctx: ToolContext, **_: Any) -> dict[str, Any]:
    """Return the robot's gripper force/effort feedback (raw dict from ``RobotInterface.get_effort``)."""
    robot = ctx.require_robot()
    try:
        eff = robot.get_effort()
    except RobotError as exc:
        _robot_error(exc)
        raise AssertionError("unreachable")
    try:
        state = robot.get_state()
        eff = {
            **eff,
            "tcp_pose": state.tcp_pose.to_dict() if state.tcp_pose else None,
            "gripper_open_percent": round(float(state.gripper_open_percent), 2),
        }
    except RobotError:
        pass
    try:
        eff["force_telemetry"] = robot.get_measured_telemetry()
    except RobotError:
        pass
    return {"robot_id": robot.robot_id, "arm_id": getattr(robot, "arm_id", "main"), **eff}


def _need_gripper(robot: Any) -> None:
    if not robot.get_capabilities().gripper_joint:
        raise ToolError("unsupported", f"{robot.name} has no gripper, so it cannot hold an object.")


def _grasp_object(
    ctx: ToolContext,
    expected_width_m: float | None = None,
    target_force_n: float = 4.0,
    open_first: bool = True,
    open_percent: float = 100.0,
    step_percent: float = 5.0,
    fine_step_percent: float = 1.0,
    step_duration_s: float = 0.12,
    min_open_percent: float = 0.0,
    timeout_s: float | None = None,
) -> dict[str, Any]:
    """Close the gripper with force feedback until ``target_force_n`` is reached.

    See the module docstring for the intended workflow.  The optional ``expected_width_m``
    is the model's prediction of the object width across the fingers (from
    ``localize_object``'s ``grasp_suggestion.expected_width_m`` or its own estimate); the
    tool predicts the corresponding opening percentage and reports the prediction error
    after closing.
    """
    robot = ctx.require_robot()
    _need_gripper(robot)
    cfg = getattr(ctx.services, "config", None)
    timeout = float(
        timeout_s if timeout_s is not None else getattr(getattr(cfg, "execution", None), "robot_motion_timeout_s", 20.0)
    )
    deadline = robot.clock_s() + max(1.0, timeout)
    t0 = robot.clock_s()
    if target_force_n <= 0:
        raise ToolError("invalid_arguments", "target_force_n must be > 0 (newtons, total force on both fingers).")
    if not (0.0 <= min_open_percent < 100.0):
        raise ToolError("invalid_arguments", "min_open_percent must be in [0, 100).")
    try:
        eff0 = robot.get_effort()
    except RobotError as exc:
        _robot_error(exc)
        raise AssertionError("unreachable")
    if eff0.get("force_source", "none") == "none" or eff0.get("contact_force_n") is None:
        # No force feedback: close by the predicted width when the caller has one, otherwise in
        # small steps that stop when the fingers stop following the command (see _grasp_incremental).
        if expected_width_m is not None:
            return _grasp_by_width(ctx, robot, expected_width_m, open_first, open_percent, min_open_percent, timeout)
        return _grasp_incremental(
            ctx,
            robot,
            open_first,
            open_percent,
            step_percent,
            fine_step_percent,
            step_duration_s,
            min_open_percent,
            timeout,
        )
    prediction: dict[str, Any] | None = None
    if expected_width_m is not None:
        if not (0.0 < float(expected_width_m) <= 0.25):
            raise ToolError("invalid_arguments", "expected_width_m must be in (0, 0.25] metres.")
        try:
            exp_pct = robot.gripper_percent_for_gap_m(float(expected_width_m))
        except RobotError as exc:
            _robot_error(exc)
            raise AssertionError("unreachable")
        prediction = {
            "expected_width_m": round(float(expected_width_m), 4),
            "predicted_opening_percent": round(exp_pct, 1),
            "note": (
                "Prediction of the jaw gap needed to just touch the object. If the measured opening at contact "
                "is much smaller, the fingers closed further than predicted (object narrower/slipped); if the "
                "target force is never reached the object may be wider than predicted."
            ),
        }
    try:
        if open_first:
            res_open = robot.set_gripper(float(open_percent), timeout_s=min(6.0, max(1.0, deadline - robot.clock_s())))
            if not res_open.ok:
                raise ToolError("gripper_error", f"Opening the gripper first failed: {res_open.message}")
        eff = robot.get_effort()
        start_open = float(eff.get("opening_percent") or 0.0)
        # A motor-torque estimate already reads friction in free motion; only the force above
        # that bias counts as the fingers pressing an object. The reading with the gripper held
        # open is a poor baseline: settled, it reads near zero, while closing in steps reads a
        # flat bias near a newton — subtracting the settled value makes the bias itself look
        # like contact at the first step, and the close then creeps in fine steps until the
        # deadline. So until contact is seen the baseline tracks the flat free-motion level
        # step by step (below, at each post-step reading) and freezes when the estimate
        # actually rises: a squeeze adds far more per step than the bias jitters.
        baseline = float(eff.get("contact_force_n") or 0.0) if open_first else 0.0
        prev_est: float | None = None  # previous post-step estimate; None until the first step lands
        command = start_open
        samples: list[dict[str, Any]] = []
        reason = "timeout"
        contact_seen = False
        while True:
            if robot.clock_s() > deadline:
                reason = "timeout"
                break
            if getattr(robot, "estop_latched", False):
                raise ToolError("estop_latched", "Emergency stop is latched during grasp_object.")
            force_now = max(0.0, float(eff.get("contact_force_n") or 0.0) - baseline)
            if force_now >= target_force_n:
                reason = "force_reached"
                break
            if (
                command <= float(min_open_percent) + 1e-9
                or float(eff.get("opening_percent") or 0.0) <= float(min_open_percent) + 0.5
                and command <= float(min_open_percent) + fine_step_percent
            ):
                reason = "closed"
                break
            step = fine_step_percent if contact_seen else step_percent
            command = max(float(min_open_percent), command - float(step))
            try:
                res = robot.set_gripper(
                    command,
                    duration_s=float(step_duration_s),
                    timeout_s=min(4.0, max(0.3, deadline - robot.clock_s())),
                )
            except RobotError as exc:
                _robot_error(exc)
                raise AssertionError("unreachable")
            if not res.ok:
                err = res.error or {}
                raise ToolError(err.get("code", "gripper_error"), f"Gripper motion failed during grasp: {res.message}")
            eff = robot.get_effort()
            est_raw = float(eff.get("contact_force_n") or 0.0)
            if not contact_seen:
                if (
                    prev_est is not None
                    and est_raw - prev_est >= _CONTACT_RISE_EPS_N
                    and est_raw - baseline >= _CONTACT_EPS_N
                ):
                    contact_seen = True  # the estimate rose like a squeeze, not like bias jitter
                elif prev_est is None or est_raw - prev_est < _CONTACT_RISE_EPS_N:
                    baseline = max(baseline, est_raw)
            prev_est = est_raw
            samples.append(
                {
                    "commanded_percent": round(command, 2),
                    "opening_percent": round(float(eff.get("opening_percent") or 0.0), 2),
                    "contact_force_n": round(max(0.0, est_raw - baseline), 3),
                    "width_m": round(float(eff.get("width_m") or 0.0), 4),
                }
            )
            if len(samples) > 80:  # bounded history (timeout guard for tiny step sizes)
                samples = samples[-80:]
        # Stop commanding further closing as soon as the force target is reached; the last
        # commanded opening (slightly inside the object) holds the measured contact force.
        final_open = float(eff.get("opening_percent") or 0.0)
        final_width = float(eff.get("width_m") or robot.gripper_gap_m(final_open))
        final_force = max(0.0, float(eff.get("contact_force_n") or 0.0) - baseline)
        robot.last_grasp = {
            "force_n": round(final_force, 4),
            "target_force_n": float(target_force_n),
            "opening_percent": final_open,
            "width_m": round(final_width, 4),
        }
        force_torque = eff.get("gripper_torque_nm")
        closing_percent = start_open - final_open
        width_error = (final_width - float(expected_width_m)) if expected_width_m is not None else None
        result: dict[str, Any] = {
            "ok": reason == "force_reached",
            "state": reason,
            "force_reached": reason == "force_reached",
            "target_force_n": float(target_force_n),
            "contact_force_n": round(final_force, 4),
            "force_baseline_n": round(baseline, 4),
            "left_force_n": eff.get("left_force_n"),
            "right_force_n": eff.get("right_force_n"),
            "gripper_torque_nm": force_torque,
            "force_source": eff.get("force_source"),
            "start_opening_percent": round(start_open, 2),
            "final_opening_percent": round(final_open, 2),
            "closing_percent": round(closing_percent, 2),
            "final_width_m": round(final_width, 4),
            "jaw_gap_curve": {"closed_m": GRIPPER_GAP_CLOSED_M, "travel_m": GRIPPER_GAP_TRAVEL_M},
            "prediction": prediction,
            "width_error_m": round(width_error, 4) if width_error is not None else None,
            "prediction_matches": (abs(width_error) <= 0.008) if width_error is not None else None,
            "steps": len(samples),
            "samples": samples[-20:],
            "duration_s": round(robot.clock_s() - t0, 3),
            "confirmed": False,
            "awaiting_verification": True,
            "message": (
                "Contact force target reached and the gripper stopped closing. NOT yet confirmed: call verify_grasp "
                "(look before confirming) to check that the object actually rose with the gripper."
                if reason == "force_reached"
                else f"Gripper stopped ({reason}) without reaching the target force ({final_force:.2f} N of {target_force_n:.2f} N). "
                "Nothing may be between the fingers, or the object is narrower/wider than expected; inspect and retry "
                "or use set_gripper directly."
            ),
        }
        if (
            reason == "force_reached"
            and abs((eff.get("opening_percent") or 0.0) - float(min_open_percent)) < 0.5
            and final_force < target_force_n
        ):
            result["ok"] = False
        ctx.emit(
            "robot.grasp",
            {
                "robot_id": robot.robot_id,
                "state": reason,
                "force_reached": result["force_reached"],
                "contact_force_n": result["contact_force_n"],
                "target_force_n": float(target_force_n),
                "final_opening_percent": result["final_opening_percent"],
                "closing_percent": result["closing_percent"],
                "predicted_width_m": (prediction or {}).get("expected_width_m"),
                "final_width_m": result["final_width_m"],
                "width_error_m": result["width_error_m"],
                "force_source": result["force_source"],
            },
            source="control",
        )
        return result
    except ToolError:
        raise
    except RobotError as exc:
        _robot_error(exc)
        raise AssertionError("unreachable")
    except Exception as exc:  # pragma: no cover - unexpected driver failure
        raise ToolError("grasp_failed", f"Force-feedback grasp failed: {exc}") from exc


def _grasp_by_width(
    ctx: ToolContext,
    robot: Any,
    expected_width_m: float | None,
    open_first: bool,
    open_percent: float,
    min_open_percent: float,
    timeout_s: float,
) -> dict[str, Any]:
    """Close to a little less than the object's width, for a gripper that cannot feel the object."""
    if expected_width_m is None:
        raise ToolError(
            "force_unavailable",
            "This robot has no force feedback (force_source='none'). Pass expected_width_m, for example from "
            "localize_object, to close around the object by width, or use set_gripper with an opening percentage.",
        )
    if not (0.0 < float(expected_width_m) <= 0.25):
        raise ToolError("invalid_arguments", "expected_width_m must be in (0, 0.25] metres.")
    began = robot.clock_s()
    try:
        opening = robot.gripper_percent_for_gap_m(max(0.0, float(expected_width_m) - _WIDTH_SQUEEZE_M))
        opening = max(float(min_open_percent), opening)
        for target in ([float(open_percent)] if open_first else []) + [opening]:
            res = robot.set_gripper(target, timeout_s=max(1.0, timeout_s - (robot.clock_s() - began)))
            if not res.ok:
                raise ToolError((res.error or {}).get("code", "gripper_error"), f"Gripper motion failed: {res.message}")
        final = float(robot.get_state().gripper_open_percent)
    except RobotError as exc:
        _robot_error(exc)
        raise AssertionError("unreachable")
    result = {
        "ok": True,
        "state": "closed_to_width",
        "force_reached": False,
        "contact_force_n": None,
        "force_source": "none",
        "expected_width_m": round(float(expected_width_m), 4),
        "commanded_opening_percent": round(opening, 2),
        "final_opening_percent": round(final, 2),
        "duration_s": round(robot.clock_s() - began, 3),
        "confirmed": False,
        "awaiting_verification": True,
        "message": (
            "The gripper closed to just under the expected width. This robot cannot feel the object, so nothing "
            "shows yet that it is held: call verify_grasp with object_prompt to look."
        ),
    }
    try:
        width = float(robot.get_effort().get("width_m") or robot.gripper_gap_m(final))
    except Exception:  # the jaw geometry of this robot is unknown
        width = max(0.0, float(expected_width_m) - _WIDTH_SQUEEZE_M)
    robot.last_grasp = {
        "force_n": None,
        "target_force_n": None,
        "opening_percent": final,
        "width_m": round(width, 4),
    }
    ctx.emit("robot.grasp", {"robot_id": robot.robot_id, **result}, source="control")
    return result


def _grasp_incremental(
    ctx: ToolContext,
    robot: Any,
    open_first: bool,
    open_percent: float,
    step_percent: float,
    fine_step_percent: float,
    step_duration_s: float,
    min_open_percent: float,
    timeout_s: float,
) -> dict[str, Any]:
    """Close in small steps without force feedback, stopping when the fingers stop following.

    The measured opening is asked after every step, like a force reading: while the fingers move
    freely it follows the command; against an object it stays behind. Two steps without progress
    (or a lag of ``_STALL_LAG_PERCENT``) end the close, so the squeeze past first touch is a few
    percent of opening at most — the object is held, not crushed. A gripper that also reports no
    opening cannot show contact at all; there the caller must say how far to close (width).
    """
    try:
        state0 = robot.get_state()
    except RobotError as exc:
        _robot_error(exc)
        raise AssertionError("unreachable")
    measured = robot.get_capabilities().gripper_joint not in state0.extra.get("unmeasured_joints", ())
    if not measured:
        raise ToolError(
            "force_unavailable",
            "This gripper reports neither force nor opening, so nothing can show when the fingers touch "
            "an object. Pass expected_width_m to say how far to close, or use set_gripper with an opening "
            "percentage.",
        )
    began = robot.clock_s()
    deadline = began + max(1.0, timeout_s)
    try:
        if open_first:
            res_open = robot.set_gripper(float(open_percent), timeout_s=min(6.0, max(1.0, deadline - robot.clock_s())))
            if not res_open.ok:
                raise ToolError("gripper_error", f"Opening the gripper first failed: {res_open.message}")
        eff = robot.get_effort()
        start_open = float(eff.get("opening_percent") or robot.get_state().gripper_open_percent)
        command = start_open
        prev_opening: float | None = None
        prev_command = command
        stalls = 0
        contact_seen = False
        samples: list[dict[str, Any]] = []
        reason = "timeout"
        while True:
            if robot.clock_s() > deadline:
                reason = "timeout"
                break
            if getattr(robot, "estop_latched", False):
                raise ToolError("estop_latched", "Emergency stop is latched during grasp_object.")
            eff = robot.get_effort()
            opening = float(eff.get("opening_percent") or robot.get_state().gripper_open_percent or 0.0)
            lag = opening - command
            commanded = prev_command - command
            if prev_opening is not None and commanded > 0 and prev_opening - opening < 0.25 * commanded:
                stalls += 1
            else:
                stalls = 0
            prev_opening, prev_command = opening, command
            contact_seen = contact_seen or lag >= _CONTACT_LAG_PERCENT
            if stalls >= 2 or lag >= _STALL_LAG_PERCENT:
                reason = "held_by_position"
                break
            if command <= float(min_open_percent) + 1e-9:
                reason = "closed"
                break
            step = fine_step_percent if contact_seen else step_percent
            command = max(float(min_open_percent), command - float(step))
            res = robot.set_gripper(
                command,
                duration_s=float(step_duration_s),
                timeout_s=min(4.0, max(0.3, deadline - robot.clock_s())),
            )
            if not res.ok:
                err = res.error or {}
                raise ToolError(err.get("code", "gripper_error"), f"Gripper motion failed during grasp: {res.message}")
            samples.append(
                {
                    "commanded_percent": round(command, 2),
                    "opening_percent": round(opening, 2),
                    "lag_percent": round(lag, 2),
                    "width_m": round(float(eff.get("width_m") or robot.gripper_gap_m(opening)), 4),
                }
            )
            if len(samples) > 80:
                samples = samples[-80:]
        eff = robot.get_effort()
        final_open = float(eff.get("opening_percent") or robot.get_state().gripper_open_percent or 0.0)
        final_width = float(eff.get("width_m") or robot.gripper_gap_m(final_open))
    except ToolError:
        raise
    except RobotError as exc:
        _robot_error(exc)
        raise AssertionError("unreachable")
    held = reason == "held_by_position"
    robot.last_grasp = {
        "force_n": None,
        "target_force_n": None,
        "opening_percent": final_open,
        "width_m": round(final_width, 4),
    }
    result = {
        "ok": held,
        "state": reason,
        "force_reached": False,
        "contact_force_n": None,
        "force_source": "none",
        "start_opening_percent": round(start_open, 2),
        "final_opening_percent": round(final_open, 2),
        "closing_percent": round(start_open - final_open, 2),
        "final_width_m": round(final_width, 4),
        "steps": len(samples),
        "samples": samples[-20:],
        "duration_s": round(robot.clock_s() - began, 3),
        "confirmed": False,
        "awaiting_verification": True,
        "message": (
            "The fingers stopped following the command, so they are on something, and closing stopped there. "
            "NOT yet confirmed: call verify_grasp (look before confirming) to check that the object actually "
            "rose with the gripper."
            if held
            else f"Gripper closed fully without meeting anything ({reason}). Nothing may be between the fingers; "
            "inspect and retry, pass expected_width_m, or use set_gripper directly."
        ),
    }
    ctx.emit(
        "robot.grasp",
        {
            "robot_id": robot.robot_id,
            "state": reason,
            "force_reached": False,
            "contact_force_n": None,
            "target_force_n": None,
            "final_opening_percent": result["final_opening_percent"],
            "closing_percent": result["closing_percent"],
            "final_width_m": result["final_width_m"],
            "force_source": "none",
        },
        source="control",
    )
    return result


def _verify_grasp(
    ctx: ToolContext,
    object_prompt: str | None = None,
    camera: str = "",
    lift_m: float = 0.02,
    min_force_n: float | None = None,
    min_opening_percent: float = 1.5,
    lift_duration_s: float = 0.4,
    timeout_s: float | None = None,
) -> dict[str, Any]:
    """Look and confirm whether the gripper is actually holding an object.

    Evidence combined:
      * force: contact force ≥ ``min_force_n`` (default 0.25 N, or half the last grasp target
        when known) when force feedback is available;
      * opening: fingers are not fully closed (opening > ``min_opening_percent``);
      * visual (when ``object_prompt`` is given and a camera + available segmentation provider
        exist): localise the object before the lift, lift the TCP by ``lift_m``, localise
        again and check that the object's world position rose with the gripper.

    Returns ``confirmed`` plus the individual evidence.  Never modifies the verification of
    any TODO by itself.
    """
    robot = ctx.require_robot()
    _need_gripper(robot)
    cfg = getattr(ctx.services, "config", None)
    timeout = float(
        timeout_s if timeout_s is not None else getattr(getattr(cfg, "execution", None), "robot_motion_timeout_s", 20.0)
    )
    deadline = robot.clock_s() + max(2.0, timeout)
    try:
        eff = robot.get_effort()
        state = robot.get_state()
    except RobotError as exc:
        _robot_error(exc)
        raise AssertionError("unreachable")
    if state.tcp_pose is None:
        raise ToolError("unsupported", f"{robot.name} does not report a TCP pose; cannot lift to verify a grasp.")
    opening = float(
        eff.get("opening_percent") if eff.get("opening_percent") is not None else state.gripper_open_percent
    )
    force = eff.get("contact_force_n")
    force_available = force is not None
    if min_force_n is None:
        min_force_n = 0.25
    force_ok: bool | None = (float(force) >= float(min_force_n)) if force_available else None
    # The last command is no evidence: the fingers of such a robot report nothing.
    opening_measured = robot.get_capabilities().gripper_joint not in state.extra.get("unmeasured_joints", ())
    fingers_holding = opening > float(min_opening_percent) if opening_measured else None
    notes: list[str] = []
    if not opening_measured:
        notes.append("This gripper reports no position, so only looking or force can confirm a grasp.")
    visual: dict[str, Any] = {"checked": False, "object_prompt": object_prompt, "camera": camera}
    lift_info: dict[str, Any] = {"lift_m": float(lift_m), "performed": False}
    tcp_before = [float(v) for v in state.tcp_pose.position]
    q_before = [float(v) for v in state.tcp_pose.quaternion]
    tcp_after = tcp_before
    visual_ok: bool | None = None

    def _localise(tcp: list[float]) -> dict[str, Any] | None:
        cameras = ctx.services.cameras
        perception = ctx.services.perception
        if cameras is None or perception is None:
            return None
        st = perception.status()
        if not st.get("available"):
            return None
        res = perception.segment(
            cameras,
            camera,
            [object_prompt],
            compute_spatial_info=True,
            save_overlay=False,
            save_source=False,
            include_rle=False,
        )
        instances = res.get("instances") or []
        view = res.get("view")
        if instances and not view:
            notes.append("The object is seen, but this camera cannot tell its position in metres.")
        if not instances or not view:
            return None

        def measured(instance: dict[str, Any]) -> list[float] | None:
            spatial = instance.get("spatial") or {}
            # An estimate assumes that the object stands on the table, which a held one does not.
            return None if spatial.get("estimated") else spatial.get("centroid_world_m")

        def from_gripper(instance: dict[str, Any]) -> float:
            place = measured(instance)
            return dist(place, tcp) if place else distance_from_ray(view, instance["centroid_px"], tcp)

        # Of several alike, the one at the gripper is the one to follow, not the one with the best score.
        near = min(instances, key=from_gripper)
        spatial = near.get("spatial") or {}
        return {
            "centroid_world_m": measured(near),
            "centroid_px": near["centroid_px"],
            "view": view,
            "from_gripper_m": round(from_gripper(near), 4),
            "extent_m": spatial.get("extent_m") if measured(near) else None,
            **{k: near.get(k) for k in ("score", "label")},
            **{k: res.get(k) for k in ("provider", "model_id")},
        }

    if object_prompt:
        before = None
        try:
            before = _localise(tcp_before)
        except Exception as exc:  # perception failures must not crash verification
            notes.append(f"Segmentation before lift failed: {exc}")
        visual["before"] = before
        if before is None:
            notes.append(
                "Object could not be localised before the lift (provider unavailable or no valid instance); "
                "visual confirmation skipped."
            )
        if before is not None and lift_m > 0:
            target = [tcp_before[0], tcp_before[1], tcp_before[2] + float(lift_m)]
            # Account for active script-scoped tool geometry before lifting.
            ee_cfg = current_config(ctx, robot)
            caps = robot.get_capabilities()
            if caps.supports_collision_checking and getattr(ee_cfg, "tool_geometry", ()):
                try:
                    safety = getattr(getattr(ctx.services, "config", None), "safety", None)
                    margin = float(getattr(safety, "collision_margin_m", 0.005))
                    rep = robot.check_cartesian_collision(target, q_before, margin_m=margin, end_effector_config=ee_cfg)
                    if not rep.get("collision_free", True):
                        raise ToolError(
                            "unsafe_motion",
                            "Grasp verification lift refused: the configured tool geometry collides with the "
                            "environment along the lift.",
                            details={"collisions": rep.get("collisions", [])[:4]},
                        )
                except RobotError as exc:
                    if exc.code != "not_connected":
                        raise ToolError(exc.code, exc.message, exc.details) from exc
            try:
                remaining = max(0.5, deadline - robot.clock_s())
                res_lift = robot.move_linear_cartesian(
                    target,
                    None,
                    duration_s=float(lift_duration_s),
                    timeout_s=remaining,
                    keep_orientation=True,
                    ik_options={"max_step_m": 0.004},
                )
            except RobotError as exc:
                res_lift = None
                notes.append(f"Lift move raised {exc.code}: {exc.message}")
            if res_lift is not None:
                lift_info.update(
                    {
                        "performed": True,
                        "ok": bool(res_lift.ok),
                        "reached": bool(res_lift.reached),
                        "message": res_lift.message,
                        "target_m": [round(v, 4) for v in target],
                    }
                )
                if not res_lift.ok:
                    notes.append(f"Lift move failed: {res_lift.message}")
            try:
                st2 = robot.get_state()
                if st2.tcp_pose is not None:
                    tcp_after = [float(v) for v in st2.tcp_pose.position]
            except RobotError:
                pass
            after = None
            try:
                after = _localise(tcp_after)
            except Exception as exc:
                notes.append(f"Segmentation after lift failed: {exc}")
            visual["after"] = after
            if after is not None and before["centroid_world_m"] and after["centroid_world_m"]:
                dz = after["centroid_world_m"][2] - before["centroid_world_m"][2]
                dxy = (
                    (after["centroid_world_m"][0] - before["centroid_world_m"][0]) ** 2
                    + (after["centroid_world_m"][1] - before["centroid_world_m"][1]) ** 2
                ) ** 0.5
                tcp_dz = tcp_after[2] - tcp_before[2]
                moved = dz >= max(0.006, 0.35 * float(lift_m)) and (tcp_dz <= 0 or dz >= 0.35 * tcp_dz)
                away = dxy <= 0.06
                visual_ok = bool(moved and away)
                visual.update(
                    {
                        "method": "depth",
                        "delta_z_m": round(dz, 4),
                        "delta_xy_m": round(dxy, 4),
                        "tcp_delta_z_m": round(tcp_dz, 4),
                        "object_rose_with_gripper": bool(moved),
                        "visual_ok": visual_ok,
                    }
                )
                if not visual_ok:
                    notes.append(
                        "The object did not rise with the gripper (it stayed on the table or moved away) — grasp failed."
                    )
            elif after is not None:
                views = before["view"], after["view"]
                seen = moved_with_gripper(before["centroid_px"], after["centroid_px"], *views, tcp_before, tcp_after)
                followed = seen["followed"]
                near = after["from_gripper_m"] <= _HELD_WITHIN_M + views[1]["error_m"]
                if followed is not None:
                    visual_ok = followed >= 0.5 and near and seen["beside_px"] <= max(6.0, seen["seen_px"])
                visual.update(seen, visual_ok=visual_ok, method="two_pictures_without_depth")
                if visual_ok is None:
                    notes.append(
                        "Without depth on the object, this camera sees too little of the lift to tell whether it "
                        "followed. Use a camera that looks from the side, or a larger lift_m."
                    )
                elif not visual_ok:
                    notes.append("The object did not follow the gripper in the pictures: grasp failed.")
            else:
                notes.append(
                    "Object was not visible after the lift (occluded by the gripper or lost); visual confirmation "
                    "inconclusive, falling back to force/opening evidence."
                )
    else:
        notes.append(
            "No object_prompt given: confirmation uses force and opening evidence only; pass object_prompt to look."
        )

    for record in (visual.get("before"), visual.get("after")):
        (record or {}).pop("view", None)
    if visual_ok is not None:
        confirmed = bool(visual_ok and (force_ok is not False) and (fingers_holding is not False or lift_m <= 0))
    else:
        confirmed = bool(force_ok is not False and fingers_holding is not False and (force_ok or fingers_holding))
    evidence = (("force", force_available), ("opening", opening_measured), ("visual", visual_ok is not None))
    basis = "+".join(name for name, used in evidence if used) or "none"

    try:
        width = eff.get("width_m") or robot.gripper_gap_m(opening)
    except RobotError:
        width = None  # the jaw geometry of this robot is unknown
    result = {
        "confirmed": confirmed,
        "basis": basis,
        "force": {
            k: eff.get(k)
            for k in ("force_source", "contact_force_n", "left_force_n", "right_force_n", "gripper_torque_nm")
        },
        "force_available": force_available,
        "force_ok": force_ok,
        "min_force_n": float(min_force_n),
        "opening_percent": round(opening, 2),
        "width_m": round(float(width), 4) if width is not None else None,
        "fingers_holding": fingers_holding,
        "visual": visual,
        "lift": lift_info,
        "tcp_before_m": [round(v, 4) for v in tcp_before],
        "tcp_after_m": [round(v, 4) for v in tcp_after],
        "notes": notes,
        "message": (
            "Grasp CONFIRMED by the available evidence."
            if confirmed
            else "Grasp NOT confirmed — see force/opening/visual evidence and retry or recover."
        ),
    }
    try:
        ee_cfg_now = current_config(ctx, robot)
        if not ee_cfg_now.is_default():
            result["end_effector_config"] = ee_cfg_now.summary()
    except Exception:  # pragma: no cover - config is auxiliary
        pass
    ctx.emit(
        "robot.grasp_verified",
        {
            "robot_id": robot.robot_id,
            "object_prompt": object_prompt,
            "confirmed": confirmed,
            "basis": basis,
            "force_ok": force_ok,
            "visual_ok": visual_ok,
            "opening_percent": result["opening_percent"],
            "contact_force_n": eff.get("contact_force_n"),
            "lifted": lift_info.get("performed"),
        },
        source="control",
    )
    return result


def manipulation_tools() -> list[Tool]:
    """Build force-aware grasping and effort observation tools."""
    return [
        Tool(
            name="get_effort",
            category="observation",
            description=(
                "Read gripper force/effort feedback: contact force on the fingers (newtons), opening percent, jaw width "
                "(metres) and actuator torque. 'force_source' reports the source: 'contact_sensor' (measured contact "
                "force), 'motor_torque' (estimate from motor torque; no force/torque sensor) or 'none'."
            ),
            input_schema=tool_schema(),
            handler=_get_effort,
            returns="force_source, contact_force_n, left_force_n?, right_force_n?, gripper_torque_nm, opening_percent, width_m, tcp_pose",
        ),
        Tool(
            name="grasp_object",
            category="control",
            destructive=True,
            description=(
                "Close the gripper on an object. With force feedback it closes in steps, reads the finger contact "
                "force after each step and stops when the total contact force reaches target_force_n (then holds at "
                "the contact opening). Pass expected_width_m = your predicted object width across the fingers (e.g. "
                "localize_object's grasp_suggestion.expected_width_m) to test the prediction: the result reports "
                "predicted opening, measured opening/width and the width error. Force is total normal force on both "
                "fingers (left+right). Without force feedback it still closes: to just under expected_width_m when "
                "you pass it, otherwise in small steps that stop when the fingers stop following the command (contact "
                "showing in the opening); a gripper that reports neither force nor opening needs expected_width_m to "
                "say how far to close. This tool does NOT confirm the grasp: call verify_grasp to look and confirm. "
                "Use the gripper geometry/curve reported by get_robot_capabilities to interpret opening/width."
            ),
            input_schema=tool_schema(
                {
                    "expected_width_m": prop(
                        "number",
                        "Predicted object width across the fingers in metres (jaw gap at first contact).",
                        minimum=0.001,
                        maximum=0.25,
                    ),
                    "target_force_n": prop(
                        "number",
                        "Target total contact force on both fingers in newtons.",
                        minimum=0.1,
                        maximum=60.0,
                        default=4.0,
                    ),
                    "open_first": prop("boolean", "Fully open the gripper before closing.", default=True),
                    "open_percent": prop(
                        "number", "Opening used when open_first is true.", minimum=0.0, maximum=100.0, default=100.0
                    ),
                    "step_percent": prop(
                        "number", "Opening step before contact is detected.", minimum=0.5, maximum=20.0, default=5.0
                    ),
                    "fine_step_percent": prop(
                        "number", "Opening step after contact is detected.", minimum=0.25, maximum=5.0, default=1.0
                    ),
                    "step_duration_s": prop(
                        "number", "Time per closing step in seconds.", minimum=0.02, maximum=1.0, default=0.12
                    ),
                    "min_open_percent": prop(
                        "number",
                        "Never command an opening below this percentage.",
                        minimum=0.0,
                        maximum=95.0,
                        default=0.0,
                    ),
                    "timeout_s": prop("number", "Longest time the motion may take (s).", minimum=1.0, maximum=60.0),
                }
            ),
            handler=_grasp_object,
            side_effects="Closes the gripper until the target force, the expected width, or finger contact by position stops it. Never confirms a grasp by itself.",
            returns="ok, state (force_reached/closed/timeout/closed_to_width/held_by_position), contact_force_n, target_force_n, final_opening_percent, final_width_m, closing_percent, prediction, width_error_m, prediction_matches, samples, awaiting_verification=true",
            timeout_s=60.0,
        ),
        Tool(
            name="verify_grasp",
            category="control",
            destructive=True,
            description=(
                "Look before confirming a grasp: reads force + opening, and when object_prompt is given, localises the "
                "object with localize_object, MOVES the arm up by lift_m, localises it again and checks "
                "that the object rose with the gripper (without depth on the object: that it followed in the picture, which needs a "
                "camera that sees the lift from the side). Returns confirmed=true only when the evidence agrees "
                "(visual + force/opening, or force/opening when looking is unavailable/inconclusive)."
            ),
            input_schema=tool_schema(
                {
                    "object_prompt": prop(
                        "string",
                        "Prompt identifying the grasped object (e.g. 'red cube'). Omit for force/opening-only confirmation.",
                        maxLength=200,
                    ),
                    "camera": CAMERA,
                    "lift_m": prop(
                        "number",
                        "Small upward lift used to test the grasp, in metres (0 disables the lift).",
                        minimum=0.0,
                        maximum=0.15,
                        default=0.02,
                    ),
                    "min_force_n": prop(
                        "number",
                        "Minimum total contact force for a firm grip (default 0.25 N).",
                        minimum=0.0,
                        maximum=60.0,
                    ),
                    "min_opening_percent": prop(
                        "number",
                        "Opening above which the fingers count as not fully closed.",
                        minimum=0.0,
                        maximum=50.0,
                        default=1.5,
                    ),
                    "lift_duration_s": prop(
                        "number",
                        "Duration of the verification lift in seconds.",
                        minimum=0.05,
                        maximum=5.0,
                        default=0.4,
                    ),
                    "timeout_s": prop(
                        "number", "Wall-clock timeout for the verification (s).", minimum=2.0, maximum=60.0
                    ),
                }
            ),
            handler=_verify_grasp,
            side_effects="Lifts the TCP by lift_m (when looking is possible) and captures camera/segmentation observations.",
            returns="confirmed, basis, force{...}, force_ok, opening_percent, fingers_holding, visual{before, after, delta_z_m, visual_ok, ...}, lift{...}, tcp_before_m, tcp_after_m, notes, message",
            timeout_s=60.0,
        ),
    ]
