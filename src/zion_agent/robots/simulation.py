"""Robot adapter that exposes a MuJoCo simulation through :class:`RobotInterface`.

The harness (tools, UI, Python sandbox, reasoning LLM) only ever talks to this
adapter through the standard robot interface – exactly like the physical
ReBot B601-RS or LeRobot arm adapters.  The simulation therefore cannot leak
privileged object information into the decision pipeline.

The adapter is **robot-model agnostic**: the selected ``RobotModelSpec`` (the
real vendored ``rebot_b601_rs`` model) determines the joint names, DOF,
kinematics, gripper geometry, workspace and safety limits reported through
:meth:`get_capabilities`.  The LeRobot parity record (joint order/directions,
limits, scaling, zero/home offsets, calibration fields) comes from
:mod:`zion_agent.robots.rebot_b601_config` and is identical to the physical
adapter's record.
"""

from __future__ import annotations

import time
from typing import Any

from ..sim.engine import MuJoCoEngine, SimError
from .base import (
    CommandResult,
    HealthStatus,
    Pose,
    RobotError,
    RobotInterface,
    RobotState,
    measured_telemetry,
)
from .capabilities import RobotCapabilities


class SimRobot(RobotInterface):
    """Simulated robot driven by a MuJoCo engine (any registered robot model).

    Args:
        engine: Shared :class:`MuJoCoEngine` (shared with simulation cameras).
        robot_id: Registry id, e.g. ``sim://rebot_b601_rs/pick_place``.
        scene_label: Human readable scene label.
    """

    def __init__(
        self,
        engine: MuJoCoEngine,
        robot_id: str,
        scene_label: str = "",
        *,
        arm_id: str | None = None,
        arm_label: str = "",
    ):
        super().__init__()
        self.engine = engine
        self.robot_id = robot_id
        self.arm_id = arm_id or (engine.arm_names[0] if getattr(engine, "arm_names", None) else "main")
        self.scene_label = scene_label or engine.scene_spec.label
        suffix = (
            f" [{arm_label or self.arm_id}]"
            if getattr(engine, "arm_names", ("main",)) and len(engine.arm_names) > 1
            else ""
        )
        self.name = f"{engine.robot_model.label} (Simulation: {self.scene_label}){suffix}"
        self.kind = "simulation"
        self._hand_bias: Any = None  # force in free air since the last gripper command

    def _use(self):
        """Context manager selecting this arm on the shared engine."""
        return self.engine.arm_context(self.arm_id)

    # -- lifecycle ---------------------------------------------------------- #

    def camera_names(self) -> list[str]:
        """Cameras provided by the scene (wrist cameras are arm-prefixed in dual scenes)."""
        return self.engine.camera_names()

    def connect(self) -> None:
        """Reset the scene to a known initial state and mark connected."""
        self._hand_bias = None
        self.engine.reset()
        self.engine.settle(0.1)
        self._estop.clear()
        self._stop.clear()
        self._connected = True

    def disconnect(self) -> None:
        """Hold the arm and mark disconnected (engine stays alive for cameras)."""
        if self._connected:
            try:
                with self._use():
                    self.engine.hold_current_position()
            except Exception:  # pragma: no cover
                pass
        self._connected = False

    def health_check(self) -> HealthStatus:
        """Report health: connected and not latched in emergency stop."""
        t0 = time.perf_counter()
        if not self._connected:
            return HealthStatus(ok=False, connected=False, message="not connected", last_error=self._last_error)
        try:
            self.get_state()
        except Exception as exc:  # pragma: no cover - defensive
            self._last_error = str(exc)
            return HealthStatus(ok=False, connected=True, message="state read failed", last_error=str(exc))
        lat = round((time.perf_counter() - t0) * 1000.0, 2)
        if self._estop.is_set():
            return HealthStatus(
                ok=False,
                connected=True,
                message="emergency stop latched",
                latency_ms=lat,
                details={"estop_latched": True},
            )
        return HealthStatus(ok=True, connected=True, message="ok", latency_ms=lat, details={"estop_latched": False})

    # -- introspection ------------------------------------------------------ #

    def get_info(self) -> dict[str, Any]:
        spec = self.engine.robot_model
        is_b601 = spec.name == "rebot_b601_rs"
        if is_b601:
            from .rebot_b601_config import (
                DEFAULT_CALIBRATION,
                DEFAULT_JOINT_OFFSETS_DEG,
                JOINT_NAMES,
                lerobot_config_dict,
                model_files_report,
            )

            calibration = {
                "fields": {j: dict(DEFAULT_CALIBRATION[j]) for j in JOINT_NAMES},
                "joint_offsets_deg": dict(DEFAULT_JOINT_OFFSETS_DEG),
                "note": "LeRobot MotorCalibration defaults (id/drive_mode/homing_offset/range_min/range_max); "
                "canonical = raw_canonical - offset; raw = -motor_radians",
            }
            files = model_files_report()
            lerobot_cfg = lerobot_config_dict()
            joint_frame = "raw/URDF/MJCF frame (LeRobot motor frame); LeRobot public frame = -1 * canonical"
        else:
            from ..sim.menagerie import model_manifest

            calibration = {}
            files = {
                "source": spec.source,
                "xml": str(spec.xml_path),
                "robot_dir": spec.robot_dir,
                "license": spec.license,
                "manifest": model_manifest(spec.robot_dir) if spec.robot_dir else {},
            }
            lerobot_cfg = {}
            joint_frame = "MJCF joint frame (degrees); TCP frame standardized (+X approach, +/-Y fingers)"
        return {
            "robot_id": self.robot_id,
            "arm_id": self.arm_id,
            "robot_count": len(getattr(self.engine, "arm_names", ("main",))),
            "name": self.name,
            "kind": self.kind,
            "model": spec.name,
            "model_label": spec.label,
            "manufacturer": spec.manufacturer,
            "model_source": spec.source,
            "scene": self.engine.scene,
            "scene_label": self.engine.scene_spec.label,
            "dof": len(self.engine.joint_names),
            "arm_dof": self.engine.n_arm,
            "joints": list(self.engine.joint_names),
            "arm_joints": list(spec.arm_joints),
            "gripper_type": spec.gripper_type,
            "actuator_types": dict(spec.actuator_types),
            "transport": "MuJoCo physics (in-process)",
            "supports_cartesian": True,
            "supports_ik": True,
            "supports_linear_cartesian": True,
            "supports_collision_checking": True,
            "supports_simulation": True,
            "force_source": self._force_feedback_mode(),
            "physics_timestep_s": self.engine.dt,
            "cameras": self.engine.camera_names(),
            "arm_cameras": [
                c
                for c in self.engine.camera_names()
                if not (
                    len(getattr(self.engine, "arm_names", ("main",))) > 1
                    and any(c.startswith(f"{a}_") for a in self.engine.arm_names)
                    and not c.startswith(f"{self.arm_id}_")
                )
            ],
            "joint_frame": joint_frame,
            "lerobot_config": lerobot_cfg,
            "calibration": calibration,
            "model_files": files,
            "home_pose_deg": dict(spec.home_pose_deg),
            "ready_pose_deg": dict(spec.ready_pose_deg),
            "workspace": dict(spec.workspace),
            "safety": dict(spec.safety),
            "approximation": bool(spec.approximation),
            "notes": " ".join(spec.notes),
            "notes_list": list(spec.notes),
            "notes_safety": (
                "Simulation holds position on emergency stop; the physical arm falls when motors are disabled."
            ),
        }

    def get_joint_limits(self) -> dict[str, tuple[float, float]]:
        with self._use():
            return self.engine.get_joint_limits_deg()

    def normalize_joint_name(self, name: str) -> str:
        try:
            with self._use():
                return self.engine._normalize_joint(name)
        except RobotError as exc:
            raise exc

    def gripper_gap_m(self, open_percent: float) -> float:
        return self.engine.robot_model.gap_for_percent(open_percent)

    def gripper_percent_for_gap_m(self, gap_m: float) -> float:
        return self.engine.robot_model.percent_for_gap(gap_m)

    def gripper_percent_to_raw(self, open_percent: float) -> float:
        return min(100.0, max(0.0, float(open_percent))) / 100.0 * float(self.engine.robot_model.gripper_raw_deg_max)

    def gripper_raw_to_percent(self, raw_deg: float) -> float:
        return float(raw_deg) / float(self.engine.robot_model.gripper_raw_deg_max) * 100.0

    def get_capabilities(self) -> RobotCapabilities:
        spec = self.engine.robot_model
        info = self.get_info()
        limits = self.get_joint_limits()
        joints = {k: {"limit_deg": [float(lo), float(hi)], "units": "degrees"} for k, (lo, hi) in limits.items()}
        has_gripper = bool(spec.gripper_name)
        ee_type = spec.gripper_type if has_gripper else "none"
        modes = ["joint_position", "cartesian_ik", "cartesian_linear", "trajectory"]
        if has_gripper:
            modes.append("gripper")
        if spec.name == "rebot_b601_rs":
            end_effector = {
                "type": "parallel_jaw",
                "name": f"{spec.label} parallel-jaw gripper",
                "tcp_frame": "tcp site (gripper_end)",
                "approach_axis": "+X of TCP (wrist -> fingertips)",
                "fingers_open_axis": "+/-Y of TCP",
                "jaw_gap_closed_m": float(spec.gripper_gap_closed_m),
                "jaw_gap_travel_m": float(spec.gripper_gap_travel_m),
                "max_width_m": float(spec.gripper_gap_closed_m + spec.gripper_gap_travel_m),
                "raw_deg_at_100_percent": float(spec.gripper_raw_deg_max),
            }
        else:
            end_effector = {
                "type": ee_type,
                "name": (f"{spec.label} {ee_type.replace('_', ' ')}" if has_gripper else f"{spec.label} flange"),
                "tcp_frame": f"tcp site ({spec.tcp_site})",
                "approach_axis": "+X of TCP (wrist -> fingertips)",
                "fingers_open_axis": "+/-Y of TCP",
                "jaw_gap_closed_m": float(spec.gripper_gap_closed_m),
                "jaw_gap_travel_m": float(spec.gripper_gap_travel_m),
                "max_width_m": float(spec.gripper_gap_closed_m + spec.gripper_gap_travel_m),
                "raw_deg_at_100_percent": float(spec.gripper_raw_deg_max),
            }
        return RobotCapabilities(
            robot_id=self.robot_id,
            name=self.name,
            kind=self.kind,
            model=spec.name,
            manufacturer=spec.manufacturer,
            arm_dof=self.engine.n_arm,
            dof=len(limits),
            joint_names=list(self.engine.joint_names),
            arm_joint_names=list(self.engine.arm_joints),
            gripper_joint=spec.gripper_name,
            gripper_type=ee_type,
            joints=joints,
            control_modes=modes,
            transport=str(info["transport"]),
            supports_cartesian=True,
            supports_ik=True,
            supports_linear_cartesian=True,
            supports_trajectory=True,
            supports_collision_checking=True,
            force_source=self._force_feedback_mode(),
            has_force_feedback=self._force_feedback_mode() != "none",
            supports_force_skills=self._force_feedback_mode() == "sim_contact",
            workspace=dict(spec.workspace),
            safety=dict(spec.safety),
            end_effector=end_effector,
            cameras=list(self.engine.camera_names()),
            calibration_required=False,
            mobile=bool("mobile_platform" in spec.tags),
            humanoid=False,
            approximation=bool(spec.approximation),
            notes=list(spec.notes) + [str(info["notes_safety"])],
        )

    # -- state -------------------------------------------------------------- #

    def get_state(self) -> RobotState:
        if not self._connected:
            raise RobotError("not_connected", f"{self.name} is not connected.")
        with self._use():
            joints = self.engine.get_joint_positions_deg()
            vels = self.engine.get_joint_velocities_deg_s()
            tcp = self.engine.get_tcp_pose()
            grip_pct = self.engine.get_gripper_open_percent()
            effort = self._measured_effort(self.engine.get_gripper_effort())
            telemetry = self.engine.get_force_telemetry()
            torques = dict(telemetry.get("torque_nm") or {})
            sim_time = float(self.engine.data.time)
        return RobotState(
            ts=time.time(),
            joint_positions_deg=joints,
            joint_velocities_deg_s=vels,
            gripper_open_percent=grip_pct,
            tcp_pose=Pose(position=tcp["position"], quaternion=tcp["quaternion"]),
            torques_nm=torques,
            estop_latched=self._estop.is_set(),
            sim_time=sim_time,
            extra={
                "scene": self.engine.scene,
                "robot_model": self.engine.robot_model_name,
                "arm_id": self.arm_id,
                "robot_count": len(getattr(self.engine, "arm_names", ("main",))),
                "effort": effort,
                "physics_steps": int(round(sim_time / self.engine.dt)),
            },
            force_telemetry=measured_telemetry(self._measured_telemetry(telemetry)),
        )

    # -- motion ------------------------------------------------------------- #

    def command_joints(
        self,
        positions_deg: dict[str, float],
        *,
        duration_s: float | None = None,
        timeout_s: float = 10.0,
        max_velocity_deg_s: float | None = None,
    ) -> CommandResult:
        t0 = time.perf_counter()
        self._begin_motion()
        targets, clipped = self._clip_to_limits(positions_deg)
        try:
            with self._use():
                res = self.engine.move_to_joints(
                    targets,
                    duration_s=duration_s,
                    max_velocity_deg_s=max_velocity_deg_s,
                    stop_event=self._stop,
                    estop_event=self._estop,
                )
        except RobotError:
            raise
        except SimError as exc:
            return CommandResult(ok=False, message=exc.message, error={"code": exc.code, "message": exc.message})
        ok = bool(res["ok"])
        return CommandResult(
            ok=ok,
            message=str(res.get("message", "")),
            reached=bool(res.get("reached", False)),
            clipped=clipped,
            final_state=self.get_state(),
            error=None if ok else {"code": res.get("code", "error"), "message": str(res.get("message", ""))},
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    def set_gripper(
        self, open_percent: float, *, duration_s: float | None = None, timeout_s: float = 5.0
    ) -> CommandResult:
        t0 = time.perf_counter()
        self._hand_bias = None  # the hand may hold something else afterwards
        self._begin_motion()
        try:
            with self._use():
                res = self.engine.set_gripper_open_percent(
                    open_percent,
                    duration_s=duration_s,
                    stop_event=self._stop,
                    estop_event=self._estop,
                )
        except RobotError:
            raise
        except SimError as exc:
            return CommandResult(ok=False, message=exc.message, error={"code": exc.code, "message": exc.message})
        ok = bool(res["ok"])
        return CommandResult(
            ok=ok,
            message=str(res.get("message", "")),
            reached=bool(res.get("reached", False)),
            final_state=self.get_state(),
            error=None if ok else {"code": res.get("code", "error"), "message": str(res.get("message", ""))},
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    def stream_gripper(self, open_percent: float, duration_s: float) -> CommandResult:
        self._begin_motion()
        with self._use():
            self.engine.stream_gripper(open_percent, duration_s, lambda: self.stop_requested)
        return self._streamed()

    @property
    def supports_cartesian(self) -> bool:
        """Simulation supports full IK end-effector control for the selected model."""
        return True

    def _force_feedback_mode(self) -> str:
        """Force feedback this simulated robot reports, exactly as its real counterpart.

        Strict sim==real: the physical B601 has no F/T sensor, so the simulation reports a
        motor-torque gripper-force estimate (``force_source="motor_torque"``) and no hand
        force; LeRobot-class models report ``"none"``. Only models whose real counterpart
        has a force sensor report the simulated contact sensor (``"sim_contact"``), which
        also enables the contact force skills. True simulated forces stay internal to the
        engine (rewards, verification, telemetry stripping) and are never presented here.
        """
        mode = str(getattr(self.engine.robot_model, "force_feedback", "sim_contact") or "sim_contact")
        return mode if mode in ("sim_contact", "motor_torque", "none") else "sim_contact"

    def _measured_effort(self, exact: dict[str, Any]) -> dict[str, Any]:
        """Effort as this robot's sensors/motors would report it — never exact contact force
        unless the model itself declares a simulated contact sensor (``sim_contact``)."""
        mode = self._force_feedback_mode()
        if mode == "sim_contact":
            return exact
        out = dict(exact)
        out["force_source"] = mode
        out["contact_count"] = None  # exact finger contacts are privileged; motors do not count them
        if mode == "motor_torque":
            tau = abs(float(exact.get("gripper_torque_nm") or 0.0))
            scale = float(getattr(self.engine.robot_model, "gripper_torque_scale_n_per_nm", 1.0) or 1.0)
            est = tau * scale
            out["contact_force_n"] = round(est, 4)
            out["grip_strength_n"] = round(est, 4)
            out["left_force_n"] = out["right_force_n"] = round(est / 2.0, 4)
            out["note"] = "Gripper force estimated from gripper motor torque (no force/torque sensor on this robot)."
        else:  # "none": no force feedback at all; motor torques are still reported
            out["contact_force_n"] = None
            out["grip_strength_n"] = None
            out["left_force_n"] = None
            out["right_force_n"] = None
            out["note"] = "This robot has no force feedback."
        return out

    def _measured_telemetry(self, telemetry: dict[str, Any]) -> dict[str, Any]:
        """Force fields of engine telemetry replaced by what this robot would measure.

        Internal telemetry (overload/slip/damage, peak true force) is untouched here and
        still stripped by :func:`measured_telemetry` before reaching the policy; the
        measured contact/grip values follow the declared force mode.
        """
        mode = self._force_feedback_mode()
        if mode == "sim_contact":
            telemetry = dict(telemetry)
            telemetry["force_source"] = mode
            return telemetry
        out = dict(telemetry)
        out["force_source"] = mode
        if mode == "motor_torque":
            tau = abs(float(telemetry.get("gripper_torque_nm") or 0.0))
            scale = float(getattr(self.engine.robot_model, "gripper_torque_scale_n_per_nm", 1.0) or 1.0)
            est = round(tau * scale, 4)
            out["contact_force_n"] = est
            out["applied_force_n"] = est
            out["grip_strength_n"] = est
            out["left_force_n"] = out["right_force_n"] = round(est / 2.0, 4)
        else:
            for key in ("contact_force_n", "applied_force_n", "grip_strength_n", "left_force_n", "right_force_n"):
                out[key] = None
        return out

    def get_effort(self) -> dict[str, Any]:
        """Gripper effort as measured by this robot: simulated contact force only for models
        declaring ``sim_contact``; a motor-torque estimate for ``motor_torque``; no force
        fields (``None``) for models without force feedback."""
        if not self._connected:
            raise RobotError("not_connected", f"{self.name} is not connected.")
        with self._use():
            return self._measured_effort(self.engine.get_gripper_effort())

    def get_hand_force(self) -> list[float] | None:
        """Force on the hand in newtons, base frame, without the weight of a held object.

        ``None`` when the robot has no hand force sensor (B601-class and force-less models);
        the exact simulated wrench is reported only for ``sim_contact`` models.
        """
        if not self._connected:
            raise RobotError("not_connected", f"{self.name} is not connected.")
        if self._force_feedback_mode() != "sim_contact":
            return None
        with self._use(), self.engine.lock:
            force = self.engine.get_hand_wrench()[0]
            if self._hand_bias is None:
                self._hand_bias = force.copy()
            return [float(v) for v in force - self._hand_bias]

    def run_contact_skill(self, skill: Any, *, timeout_s: float, max_joint_speed_deg_s: float) -> dict[str, Any]:
        """Run a skill of :mod:`zion_agent.robots.contact_skills` on this arm."""
        from ..sim.contact_arm import SimContactArm

        self._begin_motion()
        self.get_hand_force()  # weighs a newly grasped object
        with self._use(), self.engine.lock:
            arm = SimContactArm(
                self.engine,
                stop=self._stop,
                estop=self._estop,
                timeout_s=timeout_s,
                max_joint_speed_deg_s=max_joint_speed_deg_s,
            )
            return skill(arm, self._hand_bias)

    def get_force_telemetry(self) -> dict[str, Any]:
        """Forces and torques of this arm, and what only a simulation knows: overload, slip and damage."""
        if not self._connected:
            raise RobotError("not_connected", f"{self.name} is not connected.")
        with self._use():
            out = self.engine.get_force_telemetry()
        out["robot_id"] = self.robot_id
        out["arm_id"] = self.arm_id
        return out

    def get_measured_telemetry(self) -> dict[str, Any]:
        out = self.get_force_telemetry()
        self.engine.note_force_read(out["peak_force_n"])  # a verifier wants it, the policy must not see it
        return measured_telemetry(self._measured_telemetry(out))

    def check_inter_robot_collision(
        self, configurations: dict[str, dict[str, float]] | None = None, *, margin_m: float = 0.005
    ) -> dict[str, Any]:
        """Inter-arm collision/clearance report from the shared dual-robot engine."""
        if not self._connected:
            raise RobotError("not_connected", f"{self.name} is not connected.")
        return self.engine.check_inter_robot_collision(configurations, margin_m=margin_m)

    def solve_ik(
        self,
        position_m: list[float],
        quaternion_wxyz: list[float] | None = None,
        *,
        q_init_deg: dict[str, float] | list[float] | None = None,
        **ik_options: Any,
    ) -> Any:
        """Run the simulation's DLS IK without moving the robot."""
        if len(position_m) != 3:
            raise RobotError("invalid_argument", "position_m must be [x, y, z] in metres.")
        allowed = {
            "max_iterations",
            "position_tolerance_m",
            "rotation_tolerance_rad",
            "damping",
            "orientation_weight",
            "max_step_rad",
            "try_ready_seed",
        }
        opts = {k: v for k, v in ik_options.items() if k in allowed and v is not None}
        with self._use():
            return self.engine.solve_ik(position_m, quaternion_wxyz, q_init_deg=q_init_deg, **opts)

    def find_ik_solutions(
        self,
        position_m: list[float],
        quaternion_wxyz: list[float] | None = None,
        *,
        q_init_deg: dict[str, float] | list[float] | None = None,
        **ik_options: Any,
    ) -> list[Any]:
        """Return distinct converged IK solutions (empty when unreachable)."""
        if len(position_m) != 3:
            raise RobotError("invalid_argument", "position_m must be [x, y, z] in metres.")
        allowed = {
            "max_iterations",
            "position_tolerance_m",
            "rotation_tolerance_rad",
            "damping",
            "orientation_weight",
            "max_step_rad",
            "try_ready_seed",
            "max_solutions",
        }
        opts = {k: v for k, v in ik_options.items() if k in allowed and v is not None}
        with self._use():
            return self.engine.find_ik_solutions(position_m, quaternion_wxyz, q_init_deg=q_init_deg, **opts)

    def forward_kinematics(self, positions_deg: dict[str, float] | None = None) -> dict[str, Any]:
        """TCP pose for a joint configuration without moving the robot."""
        if not self._connected:
            raise RobotError("not_connected", f"{self.name} is not connected.")
        with self._use():
            return self.engine.forward_kinematics(positions_deg)

    def move_trajectory(
        self,
        waypoints_deg: list[dict[str, float]],
        *,
        durations_s: list[float] | None = None,
        timeout_s: float = 20.0,
    ) -> CommandResult:
        """Execute joint waypoints in one continuous simulated trajectory."""
        t0 = time.perf_counter()
        self._begin_motion()
        try:
            with self._use():
                res = self.engine.move_trajectory(
                    waypoints_deg,
                    durations_s=durations_s,
                    stop_event=self._stop,
                    estop_event=self._estop,
                )
        except (RobotError, SimError) as exc:
            if isinstance(exc, SimError):
                return CommandResult(ok=False, message=exc.message, error={"code": exc.code, "message": exc.message})
            raise
        ok = bool(res.get("ok"))
        return CommandResult(
            ok=ok,
            message=str(res.get("message", "")),
            reached=bool(res.get("reached", False)),
            final_state=self.get_state(),
            error=None if ok else {"code": res.get("code", "error"), "message": str(res.get("message", ""))},
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            details={k: v for k, v in res.items() if k not in ("ok", "message", "reached", "final_positions_deg")},
        )

    def check_collision(
        self, positions_deg: dict[str, float] | None = None, *, margin_m: float = 0.005, end_effector_config: Any = None
    ) -> dict[str, Any]:
        """Check a joint configuration (or the current one) for collisions in the scene."""
        if not self._connected:
            raise RobotError("not_connected", f"{self.name} is not connected.")
        try:
            with self._use():
                return self.engine.check_collision(
                    positions_deg, margin_m=margin_m, end_effector_config=end_effector_config
                )
        except SimError as exc:
            raise RobotError(exc.code, exc.message) from exc

    def check_cartesian_collision(
        self,
        position_m: list[float],
        quaternion_wxyz: list[float] | None = None,
        *,
        margin_m: float = 0.005,
        end_effector_config: Any = None,
        **ik_options: Any,
    ) -> dict[str, Any]:
        """Solve IK for a pose and check the resulting configuration for collisions."""
        if not self._connected:
            raise RobotError("not_connected", f"{self.name} is not connected.")
        allowed = {
            "max_iterations",
            "position_tolerance_m",
            "rotation_tolerance_rad",
            "damping",
            "orientation_weight",
            "max_step_rad",
            "try_ready_seed",
        }
        opts = {k: v for k, v in ik_options.items() if k in allowed and v is not None}
        with self._use():
            return self.engine.check_cartesian_collision(
                position_m, quaternion_wxyz, margin_m=margin_m, end_effector_config=end_effector_config, **opts
            )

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
        """Straight-line TCP motion with orientation slerp (see ``MuJoCoEngine.move_linear``)."""
        t0 = time.perf_counter()
        self._begin_motion()
        if len(position_m) != 3:
            raise RobotError("invalid_argument", "position_m must be [x, y, z] in metres.")
        blocked = self._cartesian_preflight(position_m, quaternion_wxyz)
        if blocked is not None:
            return blocked
        opts = dict(ik_options or {})
        allowed = {
            "max_step_m",
            "max_rot_step_rad",
            "max_waypoints",
            "position_tolerance_m",
            "rotation_tolerance_rad",
            "final_position_tolerance_m",
        }
        opts = {k: v for k, v in opts.items() if k in allowed and v is not None}
        try:
            with self._use():
                res = self.engine.move_linear(
                    position_m,
                    quaternion_wxyz,
                    duration_s=duration_s,
                    stop_event=self._stop,
                    estop_event=self._estop,
                    keep_orientation=keep_orientation,
                    **opts,
                )
        except RobotError:
            raise
        except SimError as exc:
            return CommandResult(ok=False, message=exc.message, error={"code": exc.code, "message": exc.message})
        ok = bool(res.get("ok"))
        extra = {k: v for k, v in res.items() if k not in ("ok", "message", "final_tcp_pose", "final_state")}
        return CommandResult(
            ok=ok,
            message=str(res.get("message", "")),
            reached=bool(res.get("reached", False)),
            final_state=self.get_state(),
            error=None
            if ok
            else {
                "code": res.get("code", "error"),
                "message": str(res.get("message", "")),
                "details": {
                    k: extra.get(k) for k in ("failed_waypoint", "ik", "waypoints", "path_length_m") if k in extra
                },
            },
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            details=extra,
        )

    def _cartesian_preflight(
        self, position_m: list[float], quaternion_wxyz: list[float] | None, *, margin_m: float = 0.005
    ) -> CommandResult | None:
        """Refuse a direct adapter Cartesian move that collides (same gate as tools).

        Tools run a richer preflight, but VLA/backends and tests can call the
        adapter directly; simulation Cartesian motion must never bypass
        collision checks (sim-to-real parity with the shared safety contract).
        """
        try:
            with self._use():
                rep = self.engine.check_cartesian_collision(position_m, quaternion_wxyz, margin_m=margin_m)
        except Exception:
            return None
        if rep.get("supported") and rep.get("collision_free") is False:
            ik = rep.get("ik") or {}
            if not ik.get("converged", False):
                # Let the normal IK path return its structured ik_unreachable.
                return None
            collisions = rep.get("collisions") or []
            self_collisions = rep.get("self_collisions") or []
            if collisions or self_collisions:
                return CommandResult(
                    ok=False,
                    message=(
                        "Direct Cartesian move refused: the planned configuration collides "
                        "with static environment or itself."
                    ),
                    error={
                        "code": "unsafe_motion",
                        "message": "Cartesian collision preflight failed.",
                        "details": {"collisions": collisions[:4], "self_collisions": self_collisions[:4]},
                    },
                )
        return None

    def move_cartesian(
        self,
        position_m: list[float],
        quaternion_wxyz: list[float] | None = None,
        *,
        duration_s: float | None = None,
        timeout_s: float = 10.0,
        ik_options: dict[str, Any] | None = None,
    ) -> CommandResult:
        t0 = time.perf_counter()
        self._begin_motion()
        if len(position_m) != 3:
            raise RobotError("invalid_argument", "position_m must be [x, y, z] in metres.")
        blocked = self._cartesian_preflight(position_m, quaternion_wxyz)
        if blocked is not None:
            return blocked
        allowed = {
            "max_iterations",
            "position_tolerance_m",
            "rotation_tolerance_rad",
            "damping",
            "orientation_weight",
            "max_step_rad",
            "try_ready_seed",
        }
        opts = {k: v for k, v in (ik_options or {}).items() if k in allowed and v is not None}
        try:
            with self._use():
                res = self.engine.move_to_pose(
                    position_m,
                    quaternion_wxyz,
                    duration_s=duration_s,
                    stop_event=self._stop,
                    estop_event=self._estop,
                    **opts,
                )
        except RobotError:
            raise
        except SimError as exc:
            return CommandResult(ok=False, message=exc.message, error={"code": exc.code, "message": exc.message})
        ok = bool(res.get("ok"))
        return CommandResult(
            ok=ok,
            message=str(res.get("message", "")),
            reached=bool(res.get("reached", False)),
            final_state=self.get_state(),
            error=None
            if ok
            else {
                "code": res.get("code", "error"),
                "message": str(res.get("message", "")),
                "details": {"ik": res.get("ik")},
            },
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            details={k: res.get(k) for k in ("ik", "converged", "final_tcp_position_error_m") if k in res},
        )

    def stop_motion(self) -> None:
        self._stop.set()
        if self._connected:
            with self._use():
                self.engine.hold_current_position()

    def emergency_stop(self) -> None:
        self._estop.set()
        self._stop.set()
        if self._connected:
            # In simulation the brakes hold the arm at its present pose.
            with self._use():
                self.engine.hold_current_position()

    def release_emergency_stop(self) -> None:
        self._estop.clear()
        self._stop.clear()

    # -- simulation-only helpers (not part of RobotInterface) --------------- #

    def reset_simulation(self) -> None:
        """Reset the scene (arm home, objects initial).  Clears the e-stop latch."""
        self._hand_bias = None
        self.last_grasp = None
        self._estop.clear()
        self._stop.clear()
        self.engine.reset()
        self.engine.settle(0.1)

    def clock_s(self) -> float:
        """Simulated time, so that a slow or busy computer gives the same result.

        The simulation lets every motion settle before it returns. A real robot does not, so that is not counted.
        """
        return float(self.engine.data.time) - self.engine.settled_s

    def advance(self, seconds: float) -> None:
        """Let physics run for ``seconds`` holding current control targets."""
        with self._use():
            self.engine.settle(seconds)
