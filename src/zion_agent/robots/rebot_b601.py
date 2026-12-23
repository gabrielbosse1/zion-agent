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

from .b601_kinematics import B601Kinematics, default_b601_kinematics
from .base import (
    ARM_JOINT_NAMES,
    JOINT_NAMES,
    CommandResult,
    Pose,
    RobotError,
    RobotState,
    gripper_gap_m,
    normalize_joint_name,
)
from .cartesian import ChainCartesianMixin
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


class ReBotB601RSAdapter(ChainCartesianMixin):
    """Standardised robot interface for the physical reBot Arm B601-RS.

    Args:
        config: :class:`ReBotB601Config`.
        controller_factory: Optional callable ``(port) -> Controller`` used to
            construct the MotorBridge controller (injected by tests).
        mode_enum: Optional MotorBridge ``Mode`` enum (injected by tests).
        robot_id: Registry id (default ``hardware://rebot_b601_rs``).
        require_calibration: Raises ``calibration_required`` until this arm is calibrated.
    """

    def __init__(
        self,
        config: ReBotB601Config | None = None,
        *,
        controller_factory: Callable[[str], Any] | None = None,
        mode_enum: Any = None,
        robot_id: str = "hardware://rebot_b601_rs",
        require_calibration: Callable[[], None] | None = None,
    ):
        super().__init__()
        self._require_calibration = require_calibration
        self.config = config or ReBotB601Config()
        self.arm_id = str(self.config.arm_id or "main")
        self.robot_id = robot_id
        suffix = f" [{self.arm_id}]" if self.arm_id not in ("", "main") else ""
        self.name = f"ReBot Arm B601-RS (Physical, CAN, {self.config.port}){suffix}"
        self.kind = "hardware"
        self._controller_factory = controller_factory
        self._mode_enum = mode_enum
        self._bus: Any = None
        self._torque_on = False  # stays true until every motor is known to be off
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

    def check_ready(self) -> None:
        if self._require_calibration is not None:
            self._require_calibration()

    def open_unpowered(self) -> None:
        """Open the bus with every motor off, to read an arm that is moved by hand."""
        with self._io_lock:
            if self._connected:
                raise RobotError("already_connected", "Disconnect the robot before calibrating it.")
            factory, _ = self._resolve_driver()
            try:
                self._bus = factory(self.config.port)
                self._bus.disable_all()
                for joint, (send_id, model) in REBOT_RS_MOTORS.items():
                    self._motors[joint] = self._bus.add_robstride_motor(send_id, REBOT_RS_FEEDBACK_ID, model)
            except Exception as exc:
                self._safe_close_locked()
                raise RobotError("hardware_error", f"Could not open {self.config.port!r}: {exc}") from exc

    def read_unpowered(self) -> dict[str, float]:
        """Joint angles after :meth:`open_unpowered`."""
        with self._io_lock:
            return dict(self._read_state_locked().joint_positions_deg)

    def close_unpowered(self) -> None:
        """Close a bus opened with :meth:`open_unpowered`."""
        with self._io_lock:
            if not self._connected:
                self._safe_close_locked()

    def connect(self) -> None:
        """Open the CAN bus, configure RobStride motors in MIT mode and enable torque."""
        with self._io_lock:
            if self._connected:
                return
            self.check_ready()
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
                self._refuse_when_latched()
                self._torque_on = True
                self._bus.enable_all()
                self._read_state_locked()  # verify feedback is alive before reporting success
                self._refuse_when_latched()  # pressed while the motors were being switched on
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

    def _refuse_when_latched(self) -> None:
        if self._estop.is_set():
            raise RobotError("estop_latched", "Emergency stop is latched. Release it before connecting.")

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
        off = bool(self._motors) and self.config.disable_torque_on_disconnect
        for motor in self._motors.values():
            if self.config.disable_torque_on_disconnect:
                try:
                    motor.disable()
                except Exception:
                    off = False
                    logger.exception("A motor could not be disabled")
            try:
                motor.clear_error()
                motor.close()
            except Exception:  # pragma: no cover - best effort cleanup
                logger.exception("Error while closing motor handle")
        try:
            self._bus.close()
        except Exception:  # pragma: no cover
            logger.exception("Error while closing CAN controller")
        if off:
            self._torque_on = False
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
            if self._estop.is_set():  # it can be pressed between two motors
                raise RobotError("estop_latched", "Emergency stop latched during motion.")
            off = float(offsets.get(joint, 0.0) or 0.0)
            motor_pos_rad = math.radians(-(float(canonical_deg[joint]) + off))
            try:
                motor.send_mit(motor_pos_rad, 0.0, float(self.config.kp[joint]), float(self.config.kd[joint]), 0.0)
            except Exception as exc:
                if self._estop.is_set():
                    raise RobotError("estop_latched", "Emergency stop latched during motion.") from exc
                raise RobotError("hardware_error", f"Motor {joint} did not take the command: {exc}") from exc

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
                    if self._estop.is_set():
                        aborted = "estop"
                        break
                    logger.error("Motion ended by a motor error; disabling torque: %s", exc.message)
                    self._emergency_disable(exc.message)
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
                self._disable_all()  # after the last command, in case it crossed the stop on the bus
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

    def stream_joints(self, positions_deg: dict[str, float], duration_s: float) -> CommandResult:
        with self._io_lock:
            self._begin_motion()
            targets, clipped = self._clip_to_limits(positions_deg)
            try:
                state = self._read_state_locked()
                self._check_thermal_safety(state)
                start = {j: float(self._last_command_deg.get(j, state.joint_positions_deg[j])) for j in JOINT_NAMES}
                speeds = dict.fromkeys(JOINT_NAMES, float(self.config.max_velocity_deg_s))
                speeds["gripper"] = float(self.config.max_gripper_velocity_deg_s)

                def send(step: dict[str, float]) -> None:
                    self._send_target_locked(step)
                    self._last_command_deg = step

                result = self._stream(start, targets, speeds, duration_s, float(self.config.command_rate_hz), send)
            except RobotError as exc:
                return CommandResult(ok=False, message=exc.message, error=exc.to_dict(), clipped=clipped)
            result.clipped = clipped
            return result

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

    def _disable_all(self) -> str:
        """Remove torque from every motor. Returns what is wrong when that may not have worked."""
        bus, motors = self._bus, dict(self._motors)
        if bus is None:
            return "The CAN connection is closed and the motors were left on." if self._torque_on else ""
        for _ in range(3):
            try:
                bus.disable_all()
                self._torque_on = False
                return ""
            except Exception:
                logger.exception("Failed to disable all motors at once")
        failed = []
        for joint, motor in motors.items():
            try:
                motor.disable()
            except Exception:
                logger.exception("Failed to disable motor %s", joint)
                failed.append(joint)
        if not failed and motors:
            self._torque_on = False
            return ""
        return f"These motors did not switch off: {', '.join(failed) or 'all'}."

    def _emergency_disable(self, reason: str) -> str:
        self._estop.set()
        self._stop.set()
        self._last_move_error = reason
        problem = self._disable_all()
        if problem:
            self._last_error = f"{problem} Cut the power of {self.name}."
            logger.critical(self._last_error)
        return problem

    def stop_motion(self) -> None:
        self._stop.set()

    def emergency_stop(self) -> None:
        """Latch e-stop and disable motor torque.

        WARNING: the physical arm has no brake; it will fall when torque is
        removed.  Keep the workspace below the arm clear.

        Raises:
            RobotError: ``estop_incomplete`` when motors may still have torque.
        """
        if self._emergency_disable("emergency_stop"):
            raise RobotError("estop_incomplete", self._last_error)

    def release_emergency_stop(self) -> None:
        """Clear the latch, re-enable the motors in MIT mode and hold the pose the arm is in now."""
        with self._io_lock:
            self._estop.clear()
            self._stop.clear()
            self._last_command_deg = {}  # the arm may have fallen since the last command
            if not self._connected:
                return
            try:
                self._torque_on = True
                self._bus.enable_all()
                self._hold_current_locked()
                if self._estop.is_set():
                    raise RobotError("estop_latched", "Emergency stop was pressed again.")
            except Exception as exc:
                self._emergency_disable("release_failed")
                if isinstance(exc, RobotError):
                    raise
                raise RobotError("hardware_error", f"Could not re-enable motors: {exc}") from exc
