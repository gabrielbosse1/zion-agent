"""Hardware adapter for the physical Seeed reBot Arm B601-RS (RobStride motors, CAN).

Verified upstream facts (see ``docs/hardware_rebot_b601.md`` for sources):

* 6-DOF arm + gripper = 7 RobStride actuators on one CAN 1 Mbps bus:
  RS06 on J1–J3 (CAN IDs 1–3), RS00 on J4–J6 + gripper (CAN IDs 4–7).
* RobStride motors reply to host/feedback ID ``0xFD``.  LeRobot's
  ``rebot_b601_follower`` (``motor_family="rs"``) uses MotorBridge's native
  SocketCAN transport (``can0``), MIT control mode and the MIT gains below.
* LeRobot exposes joints in a *public* frame that is the negative of the raw
  motor/URDF frame (``joint_directions = -1`` for every joint).  This adapter
  uses the raw/URDF frame as the harness canonical frame, so positions and
  commands are converted with ``motor_rad = radians(-canonical_deg)``.
* Upstream safety notes: the arm **falls when motors are disabled or lose
  power**; there is no hardware emergency stop that holds position.  Keep the
  arm within ~70 % of its workspace and clear the area below it.

Status: implemented and unit-tested against a fake MotorBridge controller that
mirrors the real API.  **Not tested on physical hardware** (no arm/CAN adapter
available in the development environment).
"""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from ..mathutil import quat_angle_between, quat_normalize
from .b601_kinematics import B601Kinematics, default_b601_kinematics
from .base import (
    ARM_JOINT_NAMES,
    JOINT_NAMES,
    CommandResult,
    Pose,
    RobotError,
    RobotInterface,
    RobotState,
    gripper_gap_m,
    normalize_joint_name,
)
from .rebot_b601_config import ARM_JOINT_NAMES as B601_ARM_JOINT_NAMES
from .rebot_b601_config import (
    DEFAULT_CALIBRATION,
    DEFAULT_JOINT_OFFSETS_DEG,
    EFFECTIVE_LIMITS_DEG,
)
from .rebot_b601_config import GRIPPER_RAW_DEG_MAX as B601_GRIPPER_RAW_DEG_MAX
from .rebot_b601_config import HOME_POSE_DEG as B601_HOME_POSE_DEG
from .rebot_b601_config import JOINT_NAMES as B601_JOINT_NAMES
from .rebot_b601_config import MIT_KD as B601_MIT_KD
from .rebot_b601_config import MIT_KP as B601_MIT_KP
from .rebot_b601_config import MOTOR_CAN_IDS as B601_MOTOR_CAN_IDS
from .rebot_b601_config import MOTOR_MODELS as B601_MOTOR_MODELS
from .rebot_b601_config import READY_POSE_DEG as B601_READY_POSE_DEG
from .rebot_b601_config import WORKSPACE as B601_WORKSPACE
from .rebot_b601_config import lerobot_config_dict as b601_lerobot_config_dict

logger = logging.getLogger(__name__)

# Motor mapping (published reBot B601-RS + LeRobot RS profile, single source in
# rebot_b601_config.py so simulation and hardware report the same fields).
REBOT_RS_MOTORS: dict[str, tuple[int, str]] = {
    j: (int(B601_MOTOR_CAN_IDS[j][0]), B601_MOTOR_MODELS[j]) for j in B601_JOINT_NAMES
}
REBOT_RS_FEEDBACK_ID = int(B601_MOTOR_CAN_IDS["shoulder_pan"][1])

# Canonical (raw/URDF) effective soft limits in degrees: LeRobot RS profile raw
# limits intersected with the real vendored URDF/MJCF mechanical envelope.  The
# simulation uses the exact same dict so sim == hardware.
REBOT_RS_CANONICAL_LIMITS: dict[str, tuple[float, float]] = dict(EFFECTIVE_LIMITS_DEG)

# MIT gains from LeRobot's RS profile.
REBOT_RS_MIT_KP: dict[str, float] = dict(B601_MIT_KP)
REBOT_RS_MIT_KD: dict[str, float] = dict(B601_MIT_KD)

GRIPPER_RAW_DEG_MAX = float(B601_GRIPPER_RAW_DEG_MAX)


@dataclass
class ReBotB601Config:
    """Adapter configuration for the physical arm.

    Attributes:
        port: SocketCAN interface name (``can0``) configured at 1 Mbps.
        command_rate_hz: Control loop frequency while moving/holding.
        max_velocity_deg_s: Default arm joint velocity when duration is omitted.
        max_gripper_velocity_deg_s: Default gripper velocity (raw deg/s).
        position_tolerance_deg: Arm error considered "reached".
        feedback_timeout_s: Maximum time to wait for fresh feedback.
        warn_temperature_c: MOS temperature warning threshold.
        fault_temperature_c: MOS temperature at which torque is disabled.
        stop_on_fault: Latch e-stop when a motor reports a fault code.
        disable_torque_on_disconnect: Disable motors on disconnect (arm falls).
        kp / kd: Optional MIT gain overrides.
    """

    port: str = "can0"
    command_rate_hz: float = 100.0
    max_velocity_deg_s: float = 40.0
    max_gripper_velocity_deg_s: float = 120.0
    position_tolerance_deg: float = 3.0
    feedback_timeout_s: float = 0.5
    warn_temperature_c: float = 70.0
    fault_temperature_c: float = 95.0
    stop_on_fault: bool = True
    disable_torque_on_disconnect: bool = True
    kp: dict[str, float] = field(default_factory=lambda: dict(REBOT_RS_MIT_KP))
    kd: dict[str, float] = field(default_factory=lambda: dict(REBOT_RS_MIT_KD))
    # Multi-robot / per-device identity and calibration (all optional; defaults
    # preserve the single-arm legacy behaviour).
    arm_id: str = "main"
    joint_offsets_deg: dict[str, float] = field(default_factory=dict)
    # Per-robot soft limits (may only tighten REBOT_RS_CANONICAL_LIMITS).
    joint_limits_deg: dict[str, tuple[float, float]] = field(default_factory=dict)
    # Torque overload telemetry threshold estimate (N*m) per joint; used only
    # for telemetry warnings, never to auto-stop.
    torque_warn_nm: float = 12.0


class ReBotB601RSAdapter(RobotInterface):
    """Standardised robot interface for the physical reBot Arm B601-RS.

    Args:
        config: :class:`ReBotB601Config`.
        controller_factory: Optional callable ``(port) -> Controller`` used to
            construct the MotorBridge controller (injected by tests).
        mode_enum: Optional MotorBridge ``Mode`` enum (injected by tests).
        robot_id: Registry id (default ``hardware://rebot_b601_rs``).
    """

    def __init__(
        self,
        config: ReBotB601Config | None = None,
        *,
        controller_factory: Callable[[str], Any] | None = None,
        mode_enum: Any = None,
        robot_id: str = "hardware://rebot_b601_rs",
    ):
        super().__init__()
        self.config = config or ReBotB601Config()
        self.arm_id = str(self.config.arm_id or "main")
        self.robot_id = robot_id
        suffix = f" [{self.arm_id}]" if self.arm_id not in ("", "main") else ""
        self.name = f"ReBot Arm B601-RS (Physical, CAN, {self.config.port}){suffix}"
        self.kind = "hardware"
        self._controller_factory = controller_factory
        self._mode_enum = mode_enum
        self._bus: Any = None
        self._motors: dict[str, Any] = {}
        self._io_lock = threading.RLock()
        self._faults = 0
        self._last_move_error = ""
        self._connected_at: float | None = None
        self._kinematics: B601Kinematics | None = None
        # Last commanded target per joint (canonical degrees) so moving the arm
        # without a gripper entry preserves the grip preload instead of
        # relaxing the gripper to its measured position.
        self._last_command_deg: dict[str, float] = {}

    def _kin(self) -> B601Kinematics:
        """Lazily load the pure-NumPy kinematic model (no MuJoCo / meshes)."""
        if self._kinematics is None:
            self._kinematics = default_b601_kinematics()
        return self._kinematics

    def _effective_limits(self) -> dict[str, tuple[float, float]]:
        """Per-device limits: configured per-robot values may only tighten defaults."""
        limits = dict(REBOT_RS_CANONICAL_LIMITS)
        for j, rng in (self.config.joint_limits_deg or {}).items():
            name = normalize_joint_name(j)
            if name not in limits:
                continue
            lo0, hi0 = limits[name]
            try:
                lo1, hi1 = float(rng[0]), float(rng[1])
            except Exception:
                continue
            limits[name] = (max(lo0, lo1), min(hi0, hi1))
        return limits

    def _arm_soft_limits(self) -> dict[str, tuple[float, float]]:
        """Conservative soft limits used by IK (gripper excluded)."""
        eff = self._effective_limits()
        return {j: eff[j] for j in ARM_JOINT_NAMES}

    # -- lifecycle ---------------------------------------------------------- #

    def connect(self) -> None:
        """Open the CAN bus, configure RobStride motors in MIT mode and enable torque."""
        with self._io_lock:
            if self._connected:
                return
            factory, mode_enum = self._resolve_driver()
            try:
                self._bus = factory(self.config.port)
            except Exception as exc:
                raise RobotError(
                    "hardware_error",
                    f"Could not open CAN interface {self.config.port!r}: {exc}. "
                    "Configure SocketCAN at 1 Mbps (e.g. 'sudo ip link set can0 up type can bitrate 1000000').",
                ) from exc
            try:
                self._bus.disable_all()
                for joint, (send_id, model) in REBOT_RS_MOTORS.items():
                    motor = self._bus.add_robstride_motor(send_id, REBOT_RS_FEEDBACK_ID, model)
                    motor.ensure_mode(mode_enum.MIT)
                    self._motors[joint] = motor
                self._bus.enable_all()
                self._read_state_locked()  # verify feedback is alive before reporting success
            except RobotError:
                self._safe_close_locked()
                raise
            except Exception as exc:
                self._safe_close_locked()
                raise RobotError("hardware_error", f"Failed to initialise RobStride motors: {exc}") from exc
            self._connected = True
            self._connected_at = time.time()
            self._faults = 0
            self._last_command_deg = {}

    def disconnect(self) -> None:
        """Disable torque (per config), clear errors and close the CAN bus."""
        with self._io_lock:
            if self._connected and not self._estop.is_set():
                try:
                    # Command the present position briefly so the arm does not jump before disabling.
                    self._hold_current_locked()
                except Exception:  # pragma: no cover - best effort
                    pass
            self._safe_close_locked()
            self._connected = False
            self._stop.set()

    def _safe_close_locked(self) -> None:
        if self._bus is None:
            return
        for motor in self._motors.values():
            try:
                if self.config.disable_torque_on_disconnect:
                    motor.disable()
                motor.clear_error()
                motor.close()
            except Exception:  # pragma: no cover - best effort cleanup
                logger.exception("Error while closing motor handle")
        try:
            self._bus.close()
        except Exception:  # pragma: no cover
            logger.exception("Error while closing CAN controller")
        self._motors = {}
        self._bus = None

    def _resolve_driver(self) -> tuple[Callable[[str], Any], Any]:
        if self._controller_factory is not None and self._mode_enum is not None:
            return self._controller_factory, self._mode_enum
        try:
            from motorbridge import Controller, Mode  # type: ignore
        except Exception as exc:
            raise RobotError(
                "driver_missing",
                "The optional 'motorbridge' package is required for the physical reBot B601-RS adapter "
                f"(pip install motorbridge): {exc}",
            ) from exc
        return Controller, Mode

    # -- introspection ------------------------------------------------------ #

    def get_info(self) -> dict[str, Any]:
        offsets = dict(DEFAULT_JOINT_OFFSETS_DEG)
        for k, v in (self.config.joint_offsets_deg or {}).items():
            offsets[str(k)] = float(v)
        calibration = {
            "fields": {j: dict(DEFAULT_CALIBRATION[j]) for j in JOINT_NAMES},
            "joint_offsets_deg": offsets,
            "note": "LeRobot MotorCalibration defaults (id/drive_mode/homing_offset/range_min/range_max); "
            "canonical = raw_canonical - offset; raw = -motor_radians",
        }
        return {
            "robot_id": self.robot_id,
            "arm_id": self.arm_id,
            "port": self.config.port,
            "name": self.name,
            "kind": self.kind,
            "model": "rebot_b601_rs",
            "model_label": "ReBot Arm B601-RS",
            "manufacturer": "Seeed Studio / reBot-DevArm",
            "model_description": "Seeed reBot Arm B601-RS (RobStride RS06 x3, RS00 x4)",
            "dof": 7,
            "arm_dof": 6,
            "joints": list(JOINT_NAMES),
            "arm_joints": list(B601_ARM_JOINT_NAMES),
            "transport": f"SocketCAN 1 Mbps ({self.config.port}) via motorbridge",
            "supports_cartesian": True,
            "supports_simulation": False,
            "kinematics": "Pure-NumPy FK/IK parsed from the vendored reBot B601-RS MJCF joint chain (TCP = gripper_end frame, same as simulation)",
            "cartesian_features": ["solve_ik", "move_cartesian", "move_linear_cartesian"],
            "motor_can_ids": {j: int(v[0]) for j, v in REBOT_RS_MOTORS.items()},
            "motor_models": {j: v[1] for j, v in REBOT_RS_MOTORS.items()},
            "control_mode": "MIT position (per-joint PD, software ramp)",
            "joint_frame": "raw/URDF/MJCF frame (LeRobot motor frame); LeRobot public frame = -1 * canonical",
            "lerobot_config": b601_lerobot_config_dict(),
            "approximation": False,
            "home_pose_deg": dict(B601_HOME_POSE_DEG),
            "ready_pose_deg": dict(B601_READY_POSE_DEG),
            "calibration": calibration,
            "torque_on_disconnect": not self.config.disable_torque_on_disconnect,
            "safety_overrides": {
                "max_velocity_deg_s": float(self.config.max_velocity_deg_s),
                "max_gripper_velocity_deg_s": float(self.config.max_gripper_velocity_deg_s),
                "warn_temperature_c": float(self.config.warn_temperature_c),
                "fault_temperature_c": float(self.config.fault_temperature_c),
            },
            "safety": {
                "max_velocity_deg_s": float(self.config.max_velocity_deg_s),
                "max_acceleration_deg_s2": 240.0,
                "min_limit_margin_deg": 0.0,
                "max_joint_travel_deg": 270.0,
                "collision_margin_m": 0.005,
            },
            "workspace": dict(B601_WORKSPACE),
            "notes": (
                "The physical arm FALLS when motors are disabled or power is lost. "
                "Emergency stop disables torque (no hardware brake)."
            ),
        }

    def get_joint_limits(self) -> dict[str, tuple[float, float]]:
        return self._effective_limits()

    def forward_kinematics(self, positions_deg: dict[str, float]) -> dict[str, Any]:
        """Pure-NumPy FK of the vendored B601 chain (TCP = gripper_end)."""
        try:
            pos, quat = self._kin().forward(positions_deg)
        except Exception as exc:  # pragma: no cover
            return {"supported": False, "reason": str(exc)}
        out = {
            "supported": True,
            "position_m": [round(float(v), 5) for v in pos],
            "quaternion_wxyz": [round(float(v), 6) for v in quat],
        }
        return out

    def get_capabilities(self) -> Any:
        from .capabilities import RobotCapabilities

        info = self.get_info()
        limits = self.get_joint_limits()
        joints = {k: {"limit_deg": [float(lo), float(hi)], "units": "degrees"} for k, (lo, hi) in limits.items()}
        return RobotCapabilities(
            robot_id=self.robot_id,
            name=self.name,
            kind=self.kind,
            model="rebot_b601_rs",
            manufacturer="Seeed Studio / reBot-DevArm",
            arm_dof=6,
            dof=7,
            joint_names=list(JOINT_NAMES),
            arm_joint_names=list(ARM_JOINT_NAMES),
            gripper_joint="gripper",
            gripper_type="parallel_jaw",
            joints=joints,
            control_modes=["joint_position", "cartesian_ik", "cartesian_linear", "trajectory", "gripper"],
            transport=str(info["transport"]),
            supports_cartesian=True,
            supports_ik=True,
            supports_linear_cartesian=True,
            supports_trajectory=True,
            supports_collision_checking=False,
            force_source="motor_torque",
            has_force_feedback=True,
            workspace=dict(B601_WORKSPACE, note="nominal B601 workspace; keep within ~70% in practice (hardware docs)"),
            safety={
                "max_velocity_deg_s": float(self.config.max_velocity_deg_s),
                "max_gripper_velocity_deg_s": float(self.config.max_gripper_velocity_deg_s),
                "position_tolerance_deg": float(self.config.position_tolerance_deg),
                "min_limit_margin_deg": 0.0,
                "estop_behavior": "disables motor torque; THE ARM FALLS (no brake)",
                "hardware_verified": False,
            },
            end_effector={
                "type": "parallel_jaw",
                "name": "ReBot Arm B601-RS parallel-jaw gripper",
                "tcp_frame": "tcp site (gripper_end)",
                "approach_axis": "+X of TCP (wrist -> fingertips)",
                "fingers_open_axis": "+/-Y of TCP",
                "jaw_gap_closed_m": 0.0,
                "jaw_gap_travel_m": 0.100,
                "max_width_m": 0.100,
                "raw_deg_at_100_percent": float(GRIPPER_RAW_DEG_MAX),
            },
            cameras=[],
            calibration_required=False,
            mobile=False,
            humanoid=False,
            approximation=False,
            notes=[
                "Physical arm: FALLS when motors are disabled or power is lost; e-stop disables torque.",
                "No force/torque sensor: get_effort reports force_source='motor_torque' (estimate, "
                "assumed 30 mm finger lever arm).",
                "No geometric collision model in the adapter: check_collision returns supported=false and "
                "Cartesian tools refuse unless config.safety.require_collision_model_for_cartesian=false.",
                "Pure-NumPy FK/IK from the vendored MJCF chain; untested on physical hardware in this environment.",
            ],
        )

    # -- feedback ----------------------------------------------------------- #

    def _read_state_locked(self) -> RobotState:
        if self._bus is None or not self._motors:
            raise RobotError("not_connected", "reBot B601-RS is not connected.")
        try:
            for motor in self._motors.values():
                motor.request_feedback()
            self._bus.poll_feedback_once()
            raw = {j: motor.get_state() for j, motor in self._motors.items()}
        except Exception as exc:
            self._faults += 1
            self._last_move_error = str(exc)
            raise RobotError("feedback_error", f"Motor feedback failed: {exc}") from exc
        missing = [j for j, s in raw.items() if s is None]
        if missing:
            self._faults += 1
            raise RobotError("feedback_error", f"No feedback from motors: {', '.join(missing)}")
        self._faults = 0
        joints: dict[str, float] = {}
        vels: dict[str, float] = {}
        temps: dict[str, float] = {}
        torques: dict[str, float] = {}
        faults: dict[str, int] = {}
        for j, st in raw.items():
            # canonical = -public, and motor radians == public radians -> canonical = -deg(motor rad)
            # per-robot calibration: canonical = raw_canonical - joint_offset
            off = float((self.config.joint_offsets_deg or {}).get(j, 0.0) or 0.0)
            joints[j] = -math.degrees(float(st.pos)) - off
            vels[j] = -math.degrees(float(st.vel))
            temps[j] = float(getattr(st, "t_mos", 0.0))
            torques[j] = float(getattr(st, "torq", 0.0))
            faults[j] = int(getattr(st, "fault_code", 0) or 0)
        grip_pct = max(0.0, min(100.0, joints["gripper"] / GRIPPER_RAW_DEG_MAX * 100.0))
        tcp: Pose | None = None
        try:
            pos, quat = self._kin().forward(joints)
            tcp = Pose(position=[float(v) for v in pos], quaternion=[float(v) for v in quat])
        except Exception:  # pragma: no cover - kinematics must never break state reads
            tcp = None
        return RobotState(
            ts=time.time(),
            joint_positions_deg=joints,
            joint_velocities_deg_s=vels,
            gripper_open_percent=grip_pct,
            tcp_pose=tcp,
            temperatures_c=temps,
            torques_nm=torques,
            estop_latched=self._estop.is_set(),
            extra={"fault_codes": faults, "can_port": self.config.port, "mock": False},
        )

    def get_state(self) -> RobotState:
        if not self._connected:
            raise RobotError("not_connected", f"{self.name} is not connected.")
        with self._io_lock:
            state = self._read_state_locked()
        self._check_thermal_safety(state)
        return state

    def health_check(self) -> Any:
        from .base import HealthStatus

        t0 = time.perf_counter()
        if not self._connected:
            return HealthStatus(ok=False, connected=False, message="not connected", last_error=self._last_error)
        try:
            with self._io_lock:
                state = self._read_state_locked()
            lat = (time.perf_counter() - t0) * 1000.0
            max_t = max(state.temperatures_c.values()) if state.temperatures_c else 0.0
            faults = state.extra.get("fault_codes", {})
            bad = {j: c for j, c in faults.items() if c}
            ok = not bad and not self._estop.is_set()
            msg = "ok" if ok else ("emergency stop latched" if self._estop.is_set() else f"motor faults: {bad}")
            return HealthStatus(
                ok=ok,
                connected=True,
                message=msg,
                latency_ms=round(lat, 2),
                consecutive_failures=self._faults,
                details={"max_temperature_c": max_t, "fault_codes": faults, "estop_latched": self._estop.is_set()},
            )
        except RobotError as exc:
            self._last_error = exc.message
            return HealthStatus(
                ok=False,
                connected=True,
                message="feedback failure",
                last_error=exc.message,
                consecutive_failures=self._faults,
            )

    def _check_thermal_safety(self, state: RobotState) -> None:
        max_t = max(state.temperatures_c.values()) if state.temperatures_c else 0.0
        if state.estop_latched:
            return
        if max_t >= self.config.fault_temperature_c:
            logger.error("Motor temperature %.1f C exceeds fault threshold; disabling torque.", max_t)
            self._emergency_disable("overtemperature")
        elif max_t >= self.config.warn_temperature_c:
            logger.warning("Motor temperature %.1f C above warning threshold.", max_t)
        if self.config.stop_on_fault:
            faults = {j: c for j, c in state.extra.get("fault_codes", {}).items() if c}
            if faults:
                logger.error("Motor fault codes reported: %s; disabling torque.", faults)
                self._emergency_disable(f"motor_fault:{faults}")

    # -- commands ----------------------------------------------------------- #

    def _send_target_locked(self, canonical_deg: dict[str, float]) -> None:
        offsets = self.config.joint_offsets_deg or {}
        for joint, motor in self._motors.items():
            off = float(offsets.get(joint, 0.0) or 0.0)
            motor_pos_rad = math.radians(-(float(canonical_deg[joint]) + off))
            motor.send_mit(motor_pos_rad, 0.0, float(self.config.kp[joint]), float(self.config.kd[joint]), 0.0)

    def _hold_current_locked(self) -> None:
        state = self._read_state_locked()
        self._send_target_locked(state.joint_positions_deg)

    def command_joints(
        self,
        positions_deg: dict[str, float],
        *,
        duration_s: float | None = None,
        timeout_s: float = 10.0,
        max_velocity_deg_s: float | None = None,
    ) -> CommandResult:
        """Ramp joints to targets with a cosine profile, streaming MIT commands."""
        t_start = time.perf_counter()
        with self._io_lock:
            self._begin_motion()
            targets_in, clipped = self._clip_to_limits(positions_deg)
            try:
                start_state = self._read_state_locked()
            except RobotError as exc:
                return CommandResult(ok=False, message=exc.message, error=exc.to_dict())
            self._check_thermal_safety(start_state)
            start = dict(start_state.joint_positions_deg)
            goal = {}
            for j in JOINT_NAMES:
                if j in targets_in:
                    goal[j] = targets_in[j]
                elif j == "gripper":
                    # Preserve the last commanded gripper target (grip preload).
                    goal[j] = float(self._last_command_deg.get(j, start[j]))
                else:
                    goal[j] = start[j]
            # Configured velocity bounds are safety limits: callers may tighten them but
            # never loosen them, and an explicit short duration is extended to respect them.
            vmax_requested = (
                float(max_velocity_deg_s) if max_velocity_deg_s is not None else float(self.config.max_velocity_deg_s)
            )
            vmax_arm = min(max(vmax_requested, 1e-6), max(float(self.config.max_velocity_deg_s), 1e-6))
            vmax_grip = max(float(self.config.max_gripper_velocity_deg_s), 1e-6)
            deltas = {j: goal[j] - start[j] for j in JOINT_NAMES}
            t_arm = max(abs(deltas[j]) for j in ARM_JOINT_NAMES) / vmax_arm
            t_grip = abs(deltas["gripper"]) / vmax_grip
            min_dur = max(0.02, t_arm, t_grip)
            if duration_s is None:
                dur = min(10.0, max(0.1, min_dur))
            else:
                dur = min(30.0, max(0.02, float(duration_s), min_dur))
            rate = max(10.0, float(self.config.command_rate_hz))
            period = 1.0 / rate
            deadline = time.monotonic() + max(dur + 1.0, float(timeout_s))
            next_tick = time.monotonic()
            aborted: str | None = None
            state: RobotState | None = None
            phase_start = time.monotonic()
            tol = float(self.config.position_tolerance_deg)
            while True:
                now = time.monotonic()
                if self._estop.is_set():
                    aborted = "estop"
                    break
                if self._stop.is_set():
                    aborted = "stopped"
                    break
                if now > deadline:
                    aborted = "timeout"
                    break
                elapsed = now - phase_start
                s = min(1.0, elapsed / dur) if dur > 0 else 1.0
                blend = 0.5 - 0.5 * math.cos(math.pi * s)
                cmd = {j: start[j] + deltas[j] * blend for j in JOINT_NAMES}
                try:
                    self._send_target_locked(cmd)
                    time.sleep(max(0.0, next_tick - time.monotonic()))
                    state = self._read_state_locked()
                except RobotError as exc:
                    self._last_move_error = exc.message
                    self._disable_all_quietly()
                    return CommandResult(
                        ok=False,
                        message=exc.message,
                        error=exc.to_dict(),
                        clipped=clipped,
                        final_state=None,
                        duration_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                    )
                self._check_thermal_safety(state)
                if elapsed >= dur:
                    arm_err = max(abs(state.joint_positions_deg[j] - goal[j]) for j in ARM_JOINT_NAMES)
                    if arm_err <= tol:
                        break
                next_tick = max(next_tick + period, time.monotonic())
            if aborted == "estop":
                ok, reached, msg = False, False, "Emergency stop latched during motion."
            elif aborted == "timeout":
                ok, reached, msg = False, False, f"Motion timed out after {timeout_s:g} s."
            elif aborted == "stopped":
                ok, reached, msg = True, False, "Motion stopped by request; holding present pose."
            else:
                ok = True
                arm_err = max(abs(state.joint_positions_deg[j] - goal[j]) for j in ARM_JOINT_NAMES) if state else 0.0
                reached = arm_err <= tol
                msg = "reached target" if reached else f"holding near target (max arm error {arm_err:.2f} deg)"
            if aborted == "timeout":
                try:
                    self._hold_current_locked()
                except Exception:  # pragma: no cover
                    pass
            try:
                final_state = state or self.get_state()
            except RobotError:
                final_state = None
            if ok:
                self._last_command_deg = dict(goal)
            return CommandResult(
                ok=ok,
                message=msg,
                reached=reached,
                clipped=clipped,
                final_state=final_state,
                error=None if ok else {"code": {"estop": "estop_latched"}.get(aborted, "timeout"), "message": msg},
                duration_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
            )

    def set_gripper(
        self, open_percent: float, *, duration_s: float | None = None, timeout_s: float = 5.0
    ) -> CommandResult:
        pct = float(min(100.0, max(0.0, open_percent)))
        return self.command_joints(
            {"gripper": pct / 100.0 * GRIPPER_RAW_DEG_MAX},
            duration_s=duration_s,
            timeout_s=timeout_s,
            max_velocity_deg_s=self.config.max_gripper_velocity_deg_s,
        )

    # -- end-effector (IK) control ------------------------------------------ #

    @property
    def supports_cartesian(self) -> bool:
        """The adapter computes IK from the vendored URDF/MJCF chain (pure NumPy)."""
        return True

    def get_effort(self) -> dict[str, Any]:
        """Gripper effort estimated from the RobStride actuator torque (no F/T sensor on the arm).

        ``contact_force_n`` is an *estimate*: ``2 * |gripper torque| / lever arm`` with a
        nominal 30 mm finger lever arm; ``force_source`` is ``"motor_torque"``.  Torque
        feedback is only meaningful while the gripper is powered (MIT mode sends
        ``tau = kp*(q_target - q) - kd*qd``, so contact force appears as tracking torque).
        """
        state = self.get_state()
        torque = state.torques_nm.get("gripper")
        pct = float(state.gripper_open_percent)
        out: dict[str, Any] = {
            "force_source": "motor_torque" if torque is not None else "none",
            "contact_force_n": None,
            "gripper_torque_nm": None,
            "opening_percent": round(pct, 2),
            "width_m": round(gripper_gap_m(pct), 4),
            "note": "Estimated from motor torque (no force/torque sensor); lever arm assumed 0.03 m.",
        }
        if torque is not None:
            out["gripper_torque_nm"] = round(float(torque), 4)
            lever_m = 0.03
            out["contact_force_n"] = round(abs(float(torque)) * 2.0 / lever_m, 4)
            out["left_force_n"] = out["right_force_n"] = round(abs(float(torque)) / lever_m, 4)
        try:
            torques = {j: round(float(v), 4) for j, v in state.torques_nm.items()}
            limit = float(self.config.torque_warn_nm)
            out["torque_nm"] = torques
            out["overload"] = bool(torques and max(abs(v) for v in torques.values()) >= limit)
            out["torque_limit_nm"] = limit
            out["note"] = (
                str(out.get("note", "")) + f" Joint torque warning threshold {limit:g} N*m (estimate, no F/T sensor)."
            )
        except Exception:  # pragma: no cover
            pass
        return out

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
        """Solve IK with the pure-NumPy B601 kinematics (uses the adapter's soft limits)."""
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
        from .b601_kinematics import _IK_SEEDS_DEG

        if len(position_m) != 3:
            raise RobotError("invalid_argument", "position_m must be [x, y, z] in metres.")
        opts = self._filter_ik_options(ik_options)
        seeds: list[Any] = []
        if q_init_deg is not None:
            seeds.append(q_init_deg)
        else:
            try:
                seeds.append(self._current_arm_seed()[0])
            except Exception:
                seeds.append([0.0] * 6)
        for sd in _IK_SEEDS_DEG:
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
            q = [res.joint_positions_deg[j] for j in ARM_JOINT_NAMES]
            if any(
                max(abs(q[i] - f.joint_positions_deg[j]) for i, j in enumerate(ARM_JOINT_NAMES)) < 1.0 for f in found
            ):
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
        """IK + joint-space motion of the TCP on the physical arm.

        The IK is solved with the pure-NumPy kinematic model against the adapter's soft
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
        """Straight-line TCP move on the physical arm: plan all IK waypoints, then stream them.

        The whole path is planned with the pure-NumPy kinematics first; if any waypoint is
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
        waypoints: list[list[float]] = plan["waypoints_deg"]
        n = len(waypoints)
        prev = [float(state.joint_positions_deg.get(j, 0.0)) for j in ARM_JOINT_NAMES]
        path_deg = 0.0
        for wp in waypoints:
            path_deg += max(abs(wp[i] - prev[i]) for i in range(6))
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
                    {j: wp[i] for i, j in enumerate(ARM_JOINT_NAMES)}, duration_s=seg_dur, timeout_s=max(0.2, remaining)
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

    def _disable_all_quietly(self) -> None:
        try:
            if self._bus is not None:
                self._bus.disable_all()
        except Exception:  # pragma: no cover
            logger.exception("Failed to disable motors")

    def _emergency_disable(self, reason: str) -> None:
        self._estop.set()
        self._stop.set()
        self._last_move_error = reason
        self._disable_all_quietly()

    def stop_motion(self) -> None:
        self._stop.set()

    def emergency_stop(self) -> None:
        """Latch e-stop and disable motor torque.

        WARNING: the physical arm has no brake; it will fall when torque is
        removed.  Keep the workspace below the arm clear.
        """
        self._emergency_disable("emergency_stop")

    def release_emergency_stop(self) -> None:
        """Clear the latch and re-enable motors in MIT mode (does not move)."""
        with self._io_lock:
            if self._connected:
                try:
                    self._bus.enable_all()
                except Exception as exc:
                    raise RobotError("hardware_error", f"Could not re-enable motors: {exc}") from exc
            self._estop.clear()
            self._stop.clear()
