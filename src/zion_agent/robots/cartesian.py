"""Cartesian motion for adapters that have a :class:`ChainKinematics` and can move joints."""

from __future__ import annotations

import math
import time
from typing import Any

from ..mathutil import quat_angle_between, quat_normalize
from .base import CommandResult, Pose, RobotError, RobotInterface, RobotState
from .kinematics import ChainKinematics


class ChainCartesianMixin(RobotInterface):
    """IK, Cartesian and straight-line motion on top of ``command_joints``.

    The adapter provides ``_kin()`` and ``_arm_soft_limits()``, and reports ``tcp_pose`` in its state.
    Every motion is planned completely before the first motor command.
    """

    def _kin(self) -> ChainKinematics:
        raise NotImplementedError

    def _arm_soft_limits(self) -> dict[str, tuple[float, float]]:
        raise NotImplementedError

    @staticmethod
    def _filter_ik_options(ik_options: dict[str, Any] | None) -> dict[str, Any]:
        allowed = {
            "max_iterations",
            "position_tolerance_m",
            "rotation_tolerance_rad",
            "damping",
            "orientation_weight",
            "max_step_rad",
            "try_ready_seed",
        }
        return {k: v for k, v in (ik_options or {}).items() if k in allowed and v is not None}

    def solve_ik(
        self,
        position_m: list[float],
        quaternion_wxyz: list[float] | None = None,
        *,
        q_init_deg: dict[str, float] | list[float] | None = None,
        **ik_options: Any,
    ) -> Any:
        """Solve IK within the adapter's soft limits."""
        if len(position_m) != 3:
            raise RobotError("invalid_argument", "position_m must be [x, y, z] in metres.")
        try:
            return self._kin().solve_ik(
                position_m,
                quaternion_wxyz,
                q_init_deg=q_init_deg,
                limits_deg=self._arm_soft_limits(),
                **self._filter_ik_options(ik_options),
            )
        except ValueError as exc:
            raise RobotError("invalid_argument", str(exc)) from exc

    def find_ik_solutions(
        self,
        position_m: list[float],
        quaternion_wxyz: list[float] | None = None,
        *,
        q_init_deg: dict[str, float] | list[float] | None = None,
        **ik_options: Any,
    ) -> list[Any]:
        """Return distinct converged IK solutions from deterministic multi-start seeds."""
        if len(position_m) != 3:
            raise RobotError("invalid_argument", "position_m must be [x, y, z] in metres.")
        joints = self._kin().joint_names
        opts = self._filter_ik_options(ik_options)
        seeds: list[Any] = []
        if q_init_deg is not None:
            seeds.append(q_init_deg)
        else:
            try:
                seeds.append(self._current_arm_seed()[0])
            except Exception:
                seeds.append([0.0] * len(joints))
        for sd in self._kin().seeds:
            seeds.append(list(sd))
        found: list[Any] = []
        for seed in seeds:
            try:
                res = self._kin().solve_ik(
                    position_m,
                    quaternion_wxyz,
                    q_init_deg=seed,
                    limits_deg=self._arm_soft_limits(),
                    try_ready_seed=False,
                    **opts,
                )
            except ValueError as exc:
                raise RobotError("invalid_argument", str(exc)) from exc
            if not res.converged:
                continue
            q = [res.joint_positions_deg[j] for j in joints]
            if any(max(abs(q[i] - f.joint_positions_deg[j]) for i, j in enumerate(joints)) < 1.0 for f in found):
                continue
            found.append(res)
            if len(found) >= 8:
                break
        return found

    def _current_arm_seed(self) -> tuple[dict[str, float], Pose]:
        state = self.get_state()
        if state.tcp_pose is None:  # pragma: no cover - kinematics always available
            raise RobotError("unsupported", "TCP pose is unavailable.")
        return dict(state.joint_positions_deg), state.tcp_pose

    def move_cartesian(
        self,
        position_m: list[float],
        quaternion_wxyz: list[float] | None = None,
        *,
        duration_s: float | None = None,
        timeout_s: float = 10.0,
        ik_options: dict[str, Any] | None = None,
    ) -> CommandResult:
        """IK + joint-space motion of the TCP.

        The IK is solved with the kinematic model against the adapter's soft
        limits before any motor command is sent; unreachable targets do not move the arm.
        """
        t0 = time.perf_counter()
        self._begin_motion()
        if len(position_m) != 3:
            raise RobotError("invalid_argument", "position_m must be [x, y, z] in metres.")
        try:
            state = self.get_state()
        except RobotError as exc:
            return CommandResult(ok=False, message=exc.message, error=exc.to_dict())
        if state.tcp_pose is None:  # pragma: no cover
            return CommandResult(
                ok=False,
                message="TCP pose unavailable.",
                error={"code": "unsupported", "message": "TCP pose unavailable."},
            )
        ik_options = dict(ik_options or {})
        seed = ik_options.pop("q_init_deg", None) or self._current_arm_seed()[0]
        ik = self.solve_ik(position_m, quaternion_wxyz, q_init_deg=seed, **ik_options)
        if not ik.converged and ik.position_error_m > 0.015:
            return CommandResult(
                ok=False,
                message=f"IK did not converge: position error {ik.position_error_m * 100:.2f} cm",
                error={
                    "code": "ik_unreachable",
                    "message": f"IK did not converge: position error {ik.position_error_m * 100:.2f} cm",
                    "details": {"ik": ik.to_dict()},
                },
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                details={"ik": ik.to_dict(), "converged": False},
            )
        remaining = max(0.5, float(timeout_s) - (time.perf_counter() - t0))
        res = self.command_joints(ik.joint_positions_deg, duration_s=duration_s, timeout_s=remaining)
        target = [float(v) for v in position_m]
        final_pose = res.final_state.tcp_pose if res.final_state is not None else None
        details: dict[str, Any] = {"ik": ik.to_dict(), "converged": bool(ik.converged)}
        if final_pose is not None:
            pos_err = float(math.dist(target, [float(v) for v in final_pose.position]))
            rot_err = quat_angle_between(final_pose.quaternion, quaternion_wxyz) if quaternion_wxyz is not None else 0.0
            details.update({"final_tcp_position_error_m": pos_err, "final_tcp_orientation_error_rad": rot_err})
            res.reached = bool(res.reached and pos_err < 0.015)
        res.details.update(details)
        res.duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return res

    def move_linear_cartesian(
        self,
        position_m: list[float],
        quaternion_wxyz: list[float] | None = None,
        *,
        duration_s: float | None = None,
        timeout_s: float = 10.0,
        keep_orientation: bool = True,
        ik_options: dict[str, Any] | None = None,
    ) -> CommandResult:
        """Straight-line TCP move: plan all IK waypoints, then stream them.

        The whole path is planned with the kinematic model first; if any waypoint is
        unreachable nothing is sent to the motors.
        """
        t0 = time.perf_counter()
        self._begin_motion()
        if len(position_m) != 3:
            raise RobotError("invalid_argument", "position_m must be [x, y, z] in metres.")
        try:
            state = self.get_state()
        except RobotError as exc:
            return CommandResult(ok=False, message=exc.message, error=exc.to_dict())
        if state.tcp_pose is None:  # pragma: no cover
            return CommandResult(
                ok=False,
                message="TCP pose unavailable.",
                error={"code": "unsupported", "message": "TCP pose unavailable."},
            )
        p0, q0 = state.tcp_pose.position, quat_normalize(state.tcp_pose.quaternion)
        if quaternion_wxyz is not None:
            q1: list[float] | None = quat_normalize(quaternion_wxyz).tolist()
        elif keep_orientation:
            q1 = q0.tolist()
        else:
            q1 = None
        opts = {
            k: v
            for k, v in (ik_options or {}).items()
            if k
            in ("max_step_m", "max_rot_step_rad", "max_waypoints", "position_tolerance_m", "rotation_tolerance_rad")
            and v is not None
        }
        if q1 is None and quat_angle_between(q0, q0) == 0.0 and keep_orientation is False and quaternion_wxyz is None:
            # free-orientation path: the planner keeps the start orientation per waypoint;
            # orientation freedom is only honoured for direct joint commands.
            q1 = q0.tolist()
        plan = self._kin().plan_linear_path(
            p0,
            q0.tolist(),
            [float(v) for v in position_m],
            q1,
            q_start_deg=state.joint_positions_deg,
            limits_deg=self._arm_soft_limits(),
            **opts,
        )
        if not plan["ok"]:
            return CommandResult(
                ok=False,
                message=plan["message"],
                reached=False,
                error={
                    "code": "ik_unreachable",
                    "message": plan["message"],
                    "details": {
                        "failed_index": plan.get("failed_index"),
                        "position_error_m": plan.get("position_error_m"),
                        "rotation_error_rad": plan.get("rotation_error_rad"),
                    },
                },
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                details={"waypoints": 0, "path_length_m": plan.get("path_length_m")},
            )
        joints = self._kin().joint_names
        waypoints: list[list[float]] = plan["waypoints_deg"]
        n = len(waypoints)
        prev = [float(state.joint_positions_deg.get(j, 0.0)) for j in joints]
        path_deg = 0.0
        for wp in waypoints:
            path_deg += max(abs(wp[i] - prev[i]) for i in range(len(joints)))
            prev = wp
        total_dur = float(duration_s) if duration_s is not None else min(15.0, max(0.3, path_deg / 60.0))
        seg_dur = max(0.02, total_dur / max(1, n))
        deadline = time.monotonic() + max(1.0, float(timeout_s))
        sent = 0
        final_state: RobotState | None = None
        for idx, wp in enumerate(waypoints):
            if self._estop.is_set():
                return CommandResult(
                    ok=False,
                    message="Emergency stop latched during linear motion.",
                    error={"code": "estop_latched", "message": "Emergency stop latched during linear motion."},
                    details={"waypoints_sent": sent, "waypoints_planned": n},
                )
            if self._stop.is_set():
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0.05:
                return CommandResult(
                    ok=False,
                    message=f"Linear motion timed out after {timeout_s:g} s.",
                    error={"code": "timeout", "message": "Linear motion timed out."},
                    details={"waypoints_sent": sent, "waypoints_planned": n},
                )
            try:
                res = self.command_joints(
                    {j: wp[i] for i, j in enumerate(joints)}, duration_s=seg_dur, timeout_s=max(0.2, remaining)
                )
            except RobotError as exc:
                return CommandResult(
                    ok=False,
                    message=exc.message,
                    error=exc.to_dict(),
                    details={"waypoints_sent": sent, "waypoints_planned": n},
                )
            final_state = res.final_state or final_state
            sent += 1
            if not res.ok:
                return CommandResult(
                    ok=False,
                    message=res.message,
                    reached=False,
                    final_state=final_state,
                    error=res.error,
                    details={"waypoints_sent": sent, "waypoints_planned": n, "path_length_m": plan["path_length_m"]},
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )
        stop_requested = self._stop.is_set() and sent < n
        final_pose = final_state.tcp_pose if final_state is not None else None
        pos_err = (
            float(math.dist([float(v) for v in position_m], [float(v) for v in final_pose.position]))
            if final_pose
            else float("nan")
        )
        rot_err = quat_angle_between(final_pose.quaternion, q1) if (final_pose is not None and q1 is not None) else 0.0
        reached = bool(
            not stop_requested and final_pose is not None and pos_err <= 0.015 and (q1 is None or rot_err <= 0.08)
        )
        return CommandResult(
            ok=True,
            reached=reached,
            message=(
                "stopped by request; holding current pose"
                if stop_requested
                else (
                    "reached target along straight-line path"
                    if reached
                    else f"finished linear path (TCP error {pos_err * 1000:.1f} mm)"
                )
            ),
            final_state=final_state,
            details={
                "waypoints": n,
                "waypoints_sent": sent,
                "path_length_m": plan["path_length_m"],
                "final_tcp_position_error_m": pos_err,
                "final_tcp_orientation_error_rad": rot_err,
                "target_pose_m": [round(float(v), 5) for v in position_m],
                "target_quaternion_wxyz": [round(float(v), 6) for v in q1] if q1 is not None else None,
            },
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
