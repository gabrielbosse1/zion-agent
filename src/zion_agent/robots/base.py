"""Standardised robot interface shared by simulations and physical robots.

Conventions (canonical frame used by every tool, the UI and the simulation):

* **Joint names** follow LeRobot's reBot B601 naming:
  ``shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_yaw, wrist_roll, gripper``.
  ``J1..J7`` / ``joint1..joint7`` are accepted as aliases in tool inputs.
* **Arm joint positions/commands are in degrees** in the URDF/MJCF joint frame
  (the same frame as the vendor's raw motor angles).  The hardware adapter
  converts to/from LeRobot's public frame using the sign convention documented
  in ``docs/hardware_rebot_b601.md``.
* **Gripper** is exposed as ``gripper_open_percent`` in ``[0, 100]``
  (0 = closed, 100 = fully open) in addition to its raw joint value.
* **Cartesian pose**: metres, quaternion ``[w, x, y, z]``, world frame = robot
  base frame (X forward, Y left, Z up).

Every robot (MuJoCo simulation, physical ReBot B601-RS over CAN, mock) is
wrapped in a :class:`RobotInterface`.  Hardware-specific code lives only in
adapters; the harness never branches on a concrete robot class.
"""

from __future__ import annotations

import abc
import math
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

JOINT_NAMES: tuple[str, ...] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_yaw",
    "wrist_roll",
    "gripper",
)
ARM_JOINT_NAMES: tuple[str, ...] = JOINT_NAMES[:6]

# Predefined safe poses in canonical (URDF/MJCF) degrees.
# home  = folded transport pose.  ready = vendor "ready" pose (TCP ~0.344 m forward, 0.441 m up).
HOME_POSE_DEG: dict[str, float] = {j: 0.0 for j in ARM_JOINT_NAMES}
READY_POSE_DEG: dict[str, float] = {
    "shoulder_pan": 0.0,
    "shoulder_lift": 45.0,
    "elbow_flex": 60.0,
    "wrist_flex": -15.0,
    "wrist_yaw": 0.0,
    "wrist_roll": 0.0,
}
# Gripper raw joint degrees for 0 % (closed) and 100 % (open).
GRIPPER_RAW_DEG_MAX = 270.0

# Jaw geometry (metres of clear gap between the finger pads): 0 mm when fully closed and
# 100 mm of travel across the 0..100 % opening range (each finger travels 50 mm, per the
# upstream B601-RS description).  Measured in the simulation: finger collision-geom centres
# are 0.012 m apart at 0 % (pad thickness) and 0.112 m at 100 %, and a 0.045 m cube is held
# at ~45 % opening — so the clear gap follows 0.100 m * opening / 100.  Used to convert
# gripper opening into an expected grasp width.
GRIPPER_GAP_CLOSED_M = 0.0
GRIPPER_GAP_TRAVEL_M = 0.100


def gripper_gap_m(open_percent: float) -> float:
    """Jaw gap in metres for a gripper opening percentage (0..100)."""
    pct = min(100.0, max(0.0, float(open_percent)))
    return GRIPPER_GAP_CLOSED_M + GRIPPER_GAP_TRAVEL_M * pct / 100.0


def gripper_percent_for_gap_m(gap_m: float) -> float:
    """Inverse of :func:`gripper_gap_m`: opening percentage that gives a jaw gap of ``gap_m``."""
    pct = (float(gap_m) - GRIPPER_GAP_CLOSED_M) / GRIPPER_GAP_TRAVEL_M * 100.0
    return min(100.0, max(0.0, pct))


_ALIASES: dict[str, str] = {
    "j1": "shoulder_pan",
    "joint1": "shoulder_pan",
    "base": "shoulder_pan",
    "base_rotation": "shoulder_pan",
    "j2": "shoulder_lift",
    "joint2": "shoulder_lift",
    "shoulder": "shoulder_lift",
    "j3": "elbow_flex",
    "joint3": "elbow_flex",
    "elbow": "elbow_flex",
    "j4": "wrist_flex",
    "joint4": "wrist_flex",
    "wrist_pitch": "wrist_flex",
    "j5": "wrist_yaw",
    "joint5": "wrist_yaw",
    "wrist_yaw_joint": "wrist_yaw",
    "j6": "wrist_roll",
    "joint6": "wrist_roll",
    "j7": "gripper",
    "joint7": "gripper",
    "gripper_joint": "gripper",
}


def normalize_joint_name(name: str) -> str:
    """Map a joint name or alias to its canonical name.

    Raises:
        RobotError: ``invalid_joint`` for unknown names.
    """
    key = str(name).strip().lower().replace("-", "_").replace(" ", "_")
    if key in JOINT_NAMES:
        return key
    if key in _ALIASES:
        return _ALIASES[key]
    raise RobotError("invalid_joint", f"Unknown joint {name!r}. Valid joints: {', '.join(JOINT_NAMES)}")


# --------------------------------------------------------------------------- #
# Data types
# --------------------------------------------------------------------------- #


class RobotError(Exception):
    """Error raised by robot adapters.

    Attributes:
        code: Machine readable code (``not_connected``, ``estop_latched``,
            ``invalid_joint``, ``out_of_limits``, ``timeout``,
            ``unsupported``, ``hardware_error``).
    """

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}


@dataclass
class Pose:
    """Cartesian pose in metres and quaternion ``[w, x, y, z]``."""

    position: list[float]
    quaternion: list[float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "position_m": [round(float(v), 5) for v in self.position],
            "quaternion_wxyz": [round(float(v), 6) for v in self.quaternion],
            "euler_rpy_deg": [round(math.degrees(v), 2) for v in quat_to_euler(self.quaternion)],
        }


def quat_to_euler(q: list[float]) -> tuple[float, float, float]:
    """Convert quaternion ``[w,x,y,z]`` to intrinsic XYZ (roll, pitch, yaw) radians."""
    w, x, y, z = [float(v) for v in q]
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    sinp = 2.0 * (w * y - z * x)
    pitch = math.copysign(math.pi / 2.0, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


@dataclass
class RobotDescriptor:
    """Discovery record for a selectable robot / simulation."""

    robot_id: str
    label: str
    kind: str  # "simulation" | "hardware" | "mock"
    available: bool
    reason: str = ""
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


MEASURED_TELEMETRY = (
    "arm_id",
    "robot_id",
    "force_source",
    "applied_force_n",
    "contact_force_n",
    "grip_strength_n",
    "left_force_n",
    "right_force_n",
    "torque_nm",
    "per_joint_torque_nm",
    "gripper_torque_nm",
    "torque_limit_nm",
    "opening_percent",
    "width_m",
)


def measured_telemetry(telemetry: dict[str, Any]) -> dict[str, Any]:
    """Keep what sensors or motors of a real robot report.

    A simulation also knows the force limit of each object, whether it slips and whether it broke. A policy
    that learns from those has nothing to go by on a real robot. ``overload`` stays only where it compares
    joint torques with a known limit.
    """
    out = {k: telemetry[k] for k in MEASURED_TELEMETRY if k in telemetry}
    if telemetry.get("torque_limit_nm") is not None:
        out["overload"] = bool(telemetry.get("overload"))
    return out


@dataclass
class RobotState:
    """One coherent snapshot of robot state.

    Attributes:
        ts: Unix timestamp.
        joint_positions_deg: Joint name -> position in degrees (includes gripper joint).
        joint_velocities_deg_s: Joint name -> velocity in deg/s.
        gripper_open_percent: 0 (closed) .. 100 (open).
        tcp_pose: Tool-centre-point pose in base frame (None if unsupported).
        temperatures_c: Motor MOS temperatures when reported by hardware.
        torques_nm: Motor torques when reported.
        estop_latched: True if an emergency stop is latched.
        sim_time: Simulation time in seconds (simulation only).
        extra: Adapter-specific extras (e.g. ``reached``).
    """

    ts: float = field(default_factory=time.time)
    joint_positions_deg: dict[str, float] = field(default_factory=dict)
    joint_velocities_deg_s: dict[str, float] = field(default_factory=dict)
    gripper_open_percent: float = 0.0
    tcp_pose: Pose | None = None
    temperatures_c: dict[str, float] = field(default_factory=dict)
    torques_nm: dict[str, float] = field(default_factory=dict)
    estop_latched: bool = False
    sim_time: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    force_telemetry: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ts": self.ts,
            "joint_positions_deg": {k: round(float(v), 3) for k, v in self.joint_positions_deg.items()},
            "joint_velocities_deg_s": {k: round(float(v), 3) for k, v in self.joint_velocities_deg_s.items()},
            "gripper_open_percent": round(float(self.gripper_open_percent), 2),
            "tcp_pose": self.tcp_pose.to_dict() if self.tcp_pose else None,
            "temperatures_c": {k: round(float(v), 1) for k, v in self.temperatures_c.items()},
            "torques_nm": {k: round(float(v), 3) for k, v in self.torques_nm.items()},
            "estop_latched": self.estop_latched,
            "sim_time": round(self.sim_time, 4) if self.sim_time is not None else None,
            "extra": self.extra,
            "force_telemetry": self.force_telemetry,
        }


@dataclass
class HealthStatus:
    """Connection health of a robot adapter."""

    ok: bool
    connected: bool
    message: str = ""
    last_error: str = ""
    latency_ms: float | None = None
    consecutive_failures: int = 0
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CommandResult:
    """Result of a motion command."""

    ok: bool
    message: str = ""
    reached: bool = False
    clipped: dict[str, float] = field(default_factory=dict)
    final_state: RobotState | None = None
    error: dict[str, Any] | None = None
    duration_ms: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = {
            "ok": self.ok,
            "message": self.message,
            "reached": self.reached,
            "clipped": self.clipped,
            "final_state": self.final_state.to_dict() if self.final_state else None,
            "error": self.error,
            "duration_ms": self.duration_ms,
        }
        if self.details:
            d.update(self.details)
        return d


# --------------------------------------------------------------------------- #
# Robot interface
# --------------------------------------------------------------------------- #


class RobotInterface(abc.ABC):
    """Abstract base class for every robot adapter.

    Implementations must be safe to call from multiple threads (the UI and
    tool calls share one adapter instance).  Long-running motion commands are
    blocking and accept a timeout; they should also react to :meth:`stop_motion`
    and :meth:`emergency_stop` issued from another thread.
    """

    robot_id: str = "robot"
    name: str = "robot"
    kind: str = "generic"
    # What the gripper felt when grasp_object stopped: force_n, target_force_n, width_m, opening_percent.
    last_grasp: dict[str, float] | None = None

    # The fastest a joint follows a stream. Adapters of real arms use the limits in their configuration.
    stream_speed_deg_s = 60.0

    def __init__(self) -> None:
        self._connected = False
        self._estop = threading.Event()
        self._stop = threading.Event()
        self._last_error = ""

    # -- time ---------------------------------------------------------------- #

    def clock_s(self) -> float:
        """Seconds on the clock that this robot moves by. Only differences mean something."""
        return time.monotonic()

    def advance(self, seconds: float) -> None:
        """Let time pass while the robot holds still."""
        time.sleep(seconds)

    # -- lifecycle ---------------------------------------------------------- #

    @abc.abstractmethod
    def connect(self) -> None:
        """Connect to the robot/simulation; raise :class:`RobotError` on failure."""

    def check_ready(self) -> None:
        """Raise :class:`RobotError` when the robot must not be connected yet, such as uncalibrated.

        A system calls it on every arm before connecting any, because undoing a partial connection
        would remove torque from the arms already connected.
        """

    @abc.abstractmethod
    def disconnect(self) -> None:
        """Stop motion, release resources and disconnect (idempotent)."""

    @property
    def is_connected(self) -> bool:
        """Whether the adapter is connected."""
        return self._connected

    @property
    def estop_latched(self) -> bool:
        """Whether the emergency stop is currently latched."""
        return self._estop.is_set()

    @property
    def stop_requested(self) -> bool:
        """Whether someone stopped the robot since the last motion began. The next motion clears it."""
        return self._stop.is_set() or self._estop.is_set()

    # -- introspection ------------------------------------------------------ #

    @abc.abstractmethod
    def get_info(self) -> dict[str, Any]:
        """Return static robot information (name, model, dof, transport, ...)."""

    @abc.abstractmethod
    def get_joint_limits(self) -> dict[str, tuple[float, float]]:
        """Return canonical joint limits in degrees (``gripper`` in raw degrees too)."""

    def get_gripper_limits_percent(self) -> tuple[float, float]:
        """Gripper travel limits in percent (default 0..100)."""
        return (0.0, 100.0)

    def normalize_joint_name(self, name: str) -> str:
        """Map a joint name or alias to the canonical name for this robot.

        The base implementation accepts all canonical names and the B601 ``J1..J7``
        aliases; adapters with different joint layouts override it so aliases
        resolve to their own joints (or raise ``invalid_joint``).
        """
        return normalize_joint_name(name)

    def gripper_gap_m(self, open_percent: float) -> float:
        """Clear jaw gap in metres for an opening percentage.

        The default is the calibrated B601-RS parallel-jaw curve
        (``0.100 m * opening / 100``); adapters with a different end effector
        override this and advertise the curve in :meth:`get_capabilities`.
        """
        return gripper_gap_m(open_percent)

    def gripper_percent_for_gap_m(self, gap_m: float) -> float:
        """Inverse of :meth:`gripper_gap_m` (opening percentage for a jaw gap)."""
        return gripper_percent_for_gap_m(gap_m)

    def gripper_percent_to_raw(self, open_percent: float) -> float:
        """Convert gripper opening percentage to the raw gripper joint target."""
        return float(min(100.0, max(0.0, open_percent))) / 100.0 * GRIPPER_RAW_DEG_MAX

    def gripper_raw_to_percent(self, raw_deg: float) -> float:
        """Convert a raw gripper joint value back to opening percentage."""
        return float(raw_deg) / GRIPPER_RAW_DEG_MAX * 100.0

    def get_capabilities(self) -> Any:
        """Return a :class:`~zion_agent.robots.capabilities.RobotCapabilities` record.

        The default derives a conservative description from :meth:`get_info`
        and :meth:`get_joint_limits`; adapters override it with accurate
        per-model metadata (DOF, gripper geometry, workspace, safety limits and
        whether a real collision model exists).
        """
        from .capabilities import RobotCapabilities

        info = self.get_info()
        limits = self.get_joint_limits()
        joints = {k: {"limit_deg": [float(lo), float(hi)], "units": "degrees"} for k, (lo, hi) in limits.items()}
        arm = [j for j in limits if j != "gripper"]
        has_gripper = "gripper" in limits
        modes = ["joint_position"] + (["gripper"] if has_gripper else [])
        cart = bool(self.supports_cartesian)
        if cart:
            modes.append("cartesian_ik")
        effort = self.get_info().get("force_source", "none")
        return RobotCapabilities(
            robot_id=self.robot_id,
            name=self.name,
            kind=self.kind,
            model=str(info.get("model", self.robot_id)),
            manufacturer=str(info.get("manufacturer", "")),
            arm_dof=len(arm),
            dof=len(limits),
            joint_names=list(limits),
            arm_joint_names=arm,
            gripper_joint="gripper" if has_gripper else None,
            gripper_type="parallel_jaw" if has_gripper else "none",
            joints=joints,
            control_modes=modes,
            transport=str(info.get("transport", "")),
            supports_cartesian=cart,
            supports_ik=cart,
            supports_linear_cartesian=cart,
            supports_trajectory=True,
            supports_collision_checking=False,
            force_source=effort if effort in ("sim_contact", "motor_torque") else "none",
            has_force_feedback=effort in ("sim_contact", "motor_torque"),
            workspace=dict(info.get("workspace", {}) or {}),
            safety=dict(info.get("safety", {}) or {}),
            end_effector={
                "type": "parallel_jaw" if has_gripper else "none",
                "tcp_frame": "gripper_end",
                "approach_axis": "+X of TCP",
                "jaw_gap_closed_m": GRIPPER_GAP_CLOSED_M,
                "jaw_gap_travel_m": GRIPPER_GAP_TRAVEL_M,
                "max_width_m": GRIPPER_GAP_CLOSED_M + GRIPPER_GAP_TRAVEL_M,
            },
            cameras=list(info.get("cameras", []) or []),
            calibration_required=bool(info.get("calibration_required", False)),
            mobile=bool(info.get("mobile", False)),
            humanoid=bool(info.get("humanoid", False)),
            approximation=bool(info.get("approximation", False)),
            notes=list(info.get("notes_list", []) or ([] if not info.get("notes") else [str(info["notes"])])),
        )

    @property
    def supports_cartesian(self) -> bool:
        """Whether the adapter implements IK-based end-effector control (Cartesian moves)."""
        return bool(self.get_info().get("supports_cartesian", False))

    def get_effort(self) -> dict[str, Any]:
        """Return gripper force/effort feedback.

        Returns a dict with at least:
            ``force_source``: ``"sim_contact"`` (simulated contact normals),
                ``"motor_torque"`` (hardware actuator torque estimate) or ``"none"``.
            ``contact_force_n``: total normal contact force on both fingers in newtons
                (``None`` when no force sensing is available).
            ``opening_percent`` / ``width_m``: current gripper opening and jaw gap.
            ``gripper_torque_nm``: actuator torque when reported.

        The base implementation derives opening/width from the state and reports
        ``force_source="none"``; adapters with force information override it.
        """
        out: dict[str, Any] = {
            "force_source": "none",
            "contact_force_n": None,
            "opening_percent": None,
            "width_m": None,
            "gripper_torque_nm": None,
        }
        try:
            state = self.get_state()
            out["opening_percent"] = float(state.gripper_open_percent)
            out["gripper_torque_nm"] = state.torques_nm.get("gripper")
            out["width_m"] = self.gripper_gap_m(state.gripper_open_percent)
        except Exception:  # pragma: no cover - effort queries must not raise
            pass
        return out

    def get_hand_force(self) -> list[float] | None:
        """Force the world applies to the hand, ``[x, y, z]`` in newtons in the base frame.

        The weight of a held object and the squeeze of the fingers are not part of it, so it says
        whether a held part touches something. ``None`` when the robot cannot feel this: the torque
        of the gripper motor alone only shows how hard the fingers squeeze.
        """
        return None

    # A movement ends by itself, and without harm, when something is in its way. Such an arm can press, pull and
    # turn by position although it feels no force. Never set it for motors that go on pushing.
    yields = False

    def run_contact_skill(self, skill: Any, *, timeout_s: float, max_joint_speed_deg_s: float) -> dict[str, Any]:
        """Run ``skill(arm, bias)`` with this robot as its ``ContactArm`` (see ``contact_skills``).

        The base implementation has no fast contact loop. Tools fall back to small position steps on
        such arms (see ``tools.contact_tools``); this raise is only the last resort for an arm that
        neither feels its hand force nor moves in Cartesian steps.
        """
        raise RobotError(
            "force_unavailable",
            f"{self.name} does not feel the force on its hand and has no fast contact loop, so force skills "
            "cannot run on it. Use short move steps and look after each one.",
        )

    def get_force_telemetry(self) -> dict[str, Any]:
        """Return structured force/torque/impulse telemetry for this robot/arm.

        Aggregates gripper effort with per-joint actuator torques where the
        adapter reports them.  Adapters without a force source report
        ``force_source="none"`` and no fabricated values.  Safe to call even
        when only torque feedback exists.

        Returns:
            Dict with ``arm_id``, ``force_source``, ``applied_force_n``,
            ``contact_force_n``, ``grip_strength_n``, ``torque_nm`` (mapping),
            ``contact_impulses_ns``, ``opening_percent``, ``width_m``,
            ``overload`` where a joint torque limit is known. Whether an object slips or breaks is not
            measured by any robot, so it is left out; a simulation adds it for the interface and verifiers.
        """
        out: dict[str, Any] = {
            "arm_id": str(getattr(self, "arm_id", "main")),
            "force_source": "none",
            "applied_force_n": None,
            "contact_force_n": None,
            "grip_strength_n": None,
            "torque_nm": {},
            "contact_impulses_ns": [],
            "opening_percent": None,
            "width_m": None,
        }
        try:
            effort = self.get_effort()
            out.update(
                {
                    "force_source": effort.get("force_source", "none"),
                    "applied_force_n": effort.get("contact_force_n"),
                    "contact_force_n": effort.get("contact_force_n"),
                    "grip_strength_n": effort.get("contact_force_n"),
                    "opening_percent": effort.get("opening_percent"),
                    "width_m": effort.get("width_m"),
                }
            )
            for k in (
                "left_force_n",
                "right_force_n",
                "contact_count",
                "gripper_torque_nm",
                "torque_limit_nm",
                "overload",
                "slip",
                "damage",
                "limits",
                "peak_force_n",
                "contact_impulses_ns",
                "per_joint_torque_nm",
            ):
                if k in effort:
                    out[k] = effort[k]
            if isinstance(out.get("torque_nm"), dict) and "gripper_torque_nm" in effort:
                out["torque_nm"].setdefault("gripper", effort["gripper_torque_nm"])
        except Exception:
            pass
        try:
            state = self.get_state()
            if state.torques_nm:
                out["torque_nm"] = {k: round(float(v), 4) for k, v in state.torques_nm.items()}
            if state.force_telemetry:
                merged = dict(state.force_telemetry)
                merged.update({k: v for k, v in out.items() if v not in (None, {}, [])})
                out = merged
        except Exception:
            pass
        return out

    def get_measured_telemetry(self) -> dict[str, Any]:
        """The part of :meth:`get_force_telemetry` that a real robot can measure. Tools use only this."""
        return measured_telemetry(self.get_force_telemetry())

    def check_inter_robot_collision(self, **_: Any) -> dict[str, Any]:
        """Check collisions against other robots in a multi-robot system.

        Single-arm adapters return ``supported=False``; multi-arm simulation
        adapters delegate to the shared physics engine.
        """
        return {
            "supported": False,
            "collision_free": None,
            "reason": "single-arm adapter has no multi-robot collision model",
        }

    def solve_ik(
        self,
        position_m: list[float],
        quaternion_wxyz: list[float] | None = None,
        *,
        q_init_deg: dict[str, float] | list[float] | None = None,
        **ik_options: Any,
    ) -> Any:
        """Solve inverse kinematics for a TCP pose **without moving** the robot.

        Args:
            position_m: Target TCP position ``[x, y, z]`` in metres (base frame).
            quaternion_wxyz: Target orientation ``[w, x, y, z]``; ``None`` = position only.
            q_init_deg: Optional seed (dict of arm joints in degrees or list of 6 values).
            **ik_options: Adapter-specific tolerances / iteration limits
                (``max_iterations``, ``position_tolerance_m``, ``rotation_tolerance_rad``,
                ``orientation_weight``, ``damping``, ``max_step_rad``, ``try_ready_seed``).

        Returns:
            An IK result object with ``converged``, ``joint_positions_deg``,
            ``position_error_m``, ``rotation_error_rad``, ``iterations``, ``message`` and
            ``to_dict()``.

        Raises:
            RobotError: ``unsupported`` when the adapter has no kinematic model, or
                ``invalid_argument`` for invalid targets.
        """
        raise RobotError("unsupported", f"{self.name} does not provide inverse kinematics.")

    def move_linear_cartesian(
        self,
        position_m: list[float],
        quaternion_wxyz: list[float] | None = None,
        *,
        duration_s: float | None = None,
        timeout_s: float = 10.0,
        keep_orientation: bool = True,
        ik_options: dict[str, Any] | None = None,
    ) -> "CommandResult":
        """Move the TCP along a straight line to ``position_m`` (orientation slerp).

        ``quaternion_wxyz=None`` with ``keep_orientation=True`` keeps the current TCP
        orientation (pure translation); ``keep_orientation=False`` leaves orientation free.
        Not every adapter supports this; the default returns an ``unsupported`` result.
        """
        return CommandResult(
            ok=False,
            message=f"{self.name} does not support linear Cartesian motion.",
            error={"code": "unsupported", "message": "Linear Cartesian motion is not implemented by this adapter."},
        )

    # -- state -------------------------------------------------------------- #

    @abc.abstractmethod
    def get_state(self) -> RobotState:
        """Read the current robot state; raise :class:`RobotError` when disconnected."""

    def health_check(self) -> HealthStatus:
        """Ping the robot and report connection health."""
        t0 = time.perf_counter()
        if not self._connected:
            return HealthStatus(ok=False, connected=False, message="not connected", last_error=self._last_error)
        try:
            self.get_state()
            lat = (time.perf_counter() - t0) * 1000.0
            return HealthStatus(ok=True, connected=True, message="ok", latency_ms=round(lat, 2))
        except Exception as exc:
            self._last_error = str(exc)
            return HealthStatus(ok=False, connected=True, message="health check failed", last_error=str(exc))

    # -- motion ------------------------------------------------------------- #

    @abc.abstractmethod
    def command_joints(
        self,
        positions_deg: dict[str, float],
        *,
        duration_s: float | None = None,
        timeout_s: float = 10.0,
        max_velocity_deg_s: float | None = None,
    ) -> CommandResult:
        """Move the arm joints to ``positions_deg`` (canonical names, degrees).

        ``gripper`` may be supplied either as raw joint degrees or via
        :meth:`set_gripper`; implementations treat a ``gripper`` entry in
        ``positions_deg`` as the raw gripper joint target in degrees.
        """

    @abc.abstractmethod
    def set_gripper(
        self, open_percent: float, *, duration_s: float | None = None, timeout_s: float = 5.0
    ) -> CommandResult:
        """Open (100) or close (0) the gripper."""

    def stream_joints(self, positions_deg: dict[str, float], duration_s: float) -> CommandResult:
        """Follow one step of a continuous motion, such as a learned policy's, and return after ``duration_s``.

        The step moves at constant speed, so consecutive steps join smoothly, and it does not wait for
        the arm to arrive. A step that is too fast for the speed limit ends short of its target.
        """
        targets, clipped = self._clip_to_limits(positions_deg)
        limits, now = self.get_joint_limits(), self.get_state().joint_positions_deg
        goal = {}
        for joint, target in targets.items():
            lo, hi = limits[joint]
            # A gripper's numbers are not always degrees, so it may use its whole range in one second.
            speed = hi - lo if joint == "gripper" or joint.endswith("_gripper") else self.stream_speed_deg_s
            goal[joint] = max(now[joint] - speed * duration_s, min(now[joint] + speed * duration_s, target))
        result = self.command_joints(goal, duration_s=duration_s, timeout_s=duration_s + 2.0)
        result.clipped = clipped
        if result.ok and any(abs(goal[j] - v) > 1e-6 for j, v in targets.items()):
            result.reached, result.message = False, "slowed to the speed limit"
        return result

    def stream_gripper(self, open_percent: float, duration_s: float) -> CommandResult:
        """Follow one step of a continuous gripper motion and return after ``duration_s``.

        Consecutive steps join into one motion. The fingers may lag behind or be blocked by an object, which
        is not an error: read the state to find out.
        """
        joint = self.get_capabilities().gripper_joint
        if joint is None:
            raise RobotError("unsupported", f"{self.name} has no gripper.")
        return self.stream_joints({joint: self.gripper_percent_to_raw(open_percent)}, duration_s)

    def _streamed(self) -> CommandResult:
        """The result of a step that ended early only when a stop was asked for."""
        if self.stop_requested:
            code = "estop_latched" if self._estop.is_set() else "stopped"
            message = "Emergency stop latched during motion." if self._estop.is_set() else "Motion was stopped."
            return CommandResult(ok=False, message=message, error={"code": code, "message": message})
        return CommandResult(ok=True, reached=True, message="step sent")

    def _stream(
        self,
        start: dict[str, float],
        targets: dict[str, float],
        speeds: dict[str, float],
        duration_s: float,
        rate_hz: float,
        send: Callable[[dict[str, float]], None],
    ) -> CommandResult:
        """Send ``start`` to ``targets`` in equal steps, never faster than ``speeds`` (per second)."""
        reach = {j: speeds[j] * duration_s for j in targets}
        goal = {j: max(start[j] - reach[j], min(start[j] + reach[j], v)) for j, v in targets.items()}
        steps = max(1, round(duration_s * rate_hz))
        begin = time.monotonic()
        for i in range(1, steps + 1):
            if not (streamed := self._streamed()).ok:
                return streamed
            send({j: start[j] + (goal.get(j, start[j]) - start[j]) * i / steps for j in start})
            time.sleep(max(0.0, begin + duration_s * i / steps - time.monotonic()))
        reached = all(abs(goal[j] - v) < 1e-6 for j, v in targets.items())
        return CommandResult(ok=True, reached=reached, message="step sent" if reached else "slowed to the speed limit")

    @abc.abstractmethod
    def move_cartesian(
        self,
        position_m: list[float],
        quaternion_wxyz: list[float] | None = None,
        *,
        duration_s: float | None = None,
        timeout_s: float = 10.0,
        ik_options: dict[str, Any] | None = None,
    ) -> CommandResult:
        """Move the tool centre point to a Cartesian pose (IK + motion).

        Args:
            position_m: Target TCP position ``[x, y, z]`` in metres (base frame).
            quaternion_wxyz: Target orientation ``[w, x, y, z]``; ``None`` = position only.
            duration_s: Optional motion duration (adapter default when omitted).
            timeout_s: Wall-clock limit for the whole call.
            ik_options: Optional IK tuning passed to :meth:`solve_ik`
                (``position_tolerance_m``, ``rotation_tolerance_rad``, ``max_iterations``, ...).
        """

    def stop_motion(self) -> None:
        """Request the current motion to stop and hold position (cooperative)."""
        self._stop.set()

    def find_ik_solutions(
        self,
        position_m: list[float],
        quaternion_wxyz: list[float] | None = None,
        *,
        q_init_deg: dict[str, float] | list[float] | None = None,
        **ik_options: Any,
    ) -> list[Any]:
        """Return distinct converged IK solutions (default: the single solver result)."""
        try:
            ik = self.solve_ik(position_m, quaternion_wxyz, q_init_deg=q_init_deg, **ik_options)
        except RobotError:
            return []
        return [ik] if getattr(ik, "converged", False) else []

    def forward_kinematics(self, positions_deg: dict[str, float]) -> dict[str, Any]:
        """Return ``position_m`` and ``quaternion_wxyz`` of the TCP for a joint configuration, without moving.

        The base implementation reports ``supported=False``; adapters with a
        kinematic model override it.
        """
        return {"supported": False, "reason": f"{self.name} does not expose forward kinematics."}

    def move_trajectory(
        self,
        waypoints_deg: list[dict[str, float]],
        *,
        durations_s: list[float] | None = None,
        timeout_s: float = 20.0,
    ) -> CommandResult:
        """Execute a sequence of joint waypoints (default: sequential joint commands).

        Adapters with a native trajectory executor (simulation) override this.
        Stops at the first failed waypoint and returns the last state.
        """
        last: CommandResult | None = None
        for i, wp in enumerate(waypoints_deg):
            dur = durations_s[i] if durations_s and i < len(durations_s) else None
            res = self.command_joints(wp, duration_s=dur, timeout_s=timeout_s)
            last = res
            if not res.ok:
                return res
        return last or CommandResult(
            ok=True, message="Empty trajectory (no motion).", reached=True, final_state=self.get_state()
        )

    def check_collision(
        self,
        positions_deg: dict[str, float] | None = None,
        *,
        margin_m: float = 0.005,
        end_effector_config: Any = None,
    ) -> dict[str, Any]:
        """Check a joint configuration (or the current one) for collisions.

        Returns ``{"supported": bool, "collision_free": bool|None, ...}``.
        The base implementation has no geometry model and therefore reports
        ``supported=False`` with ``collision_free=None`` — adapters must never
        pretend that an unchecked configuration is collision-free.
        """
        return {
            "supported": False,
            "collision_free": None,
            "reason": f"{self.name} has no geometric collision model.",
        }

    def check_cartesian_collision(
        self,
        position_m: list[float],
        quaternion_wxyz: list[float] | None = None,
        *,
        margin_m: float = 0.005,
        end_effector_config: Any = None,
        **ik_options: Any,
    ) -> dict[str, Any]:
        """Solve IK for a target pose and check the resulting configuration for collisions."""
        return {
            "supported": False,
            "collision_free": None,
            "reason": f"{self.name} has no geometric collision model.",
        }

    @abc.abstractmethod
    def emergency_stop(self) -> None:
        """Immediately stop motion and latch the emergency stop.

        Simulation: hold the current pose with strong brakes.
        Hardware: send zero-torque/damping commands and disable motors if
        supported (the arm may fall — see hardware docs).
        """

    @abc.abstractmethod
    def release_emergency_stop(self) -> None:
        """Clear a latched emergency stop (does not resume motion)."""

    # -- helpers ------------------------------------------------------------ #

    def _begin_motion(self) -> None:
        """Reset cooperative stop flag; raise if e-stop latched or disconnected."""
        if not self._connected:
            raise RobotError("not_connected", f"{self.name} is not connected.")
        if self._estop.is_set():
            raise RobotError("estop_latched", "Emergency stop is latched. Call release_emergency_stop first.")
        self._stop.clear()

    def _clip_to_limits(self, positions_deg: dict[str, float]) -> tuple[dict[str, float], dict[str, float]]:
        """Normalise joint names and clip targets to limits.

        Returns:
            ``(targets, clipped)`` where ``clipped`` maps joint -> original
            requested value for every joint that was out of range.
        """
        limits = self.get_joint_limits()
        targets: dict[str, float] = {}
        clipped: dict[str, float] = {}
        for raw_name, value in positions_deg.items():
            name = self.normalize_joint_name(raw_name)
            if name not in limits:
                raise RobotError("invalid_joint", f"Joint {name!r} is not actuated on {self.name}.")
            v = float(value)
            if not math.isfinite(v):
                raise RobotError("invalid_argument", f"Non-finite target for joint {name!r}.")
            lo, hi = limits[name]
            if v < lo or v > hi:
                clipped[name] = v
                v = min(max(v, lo), hi)
            targets[name] = v
        return targets, clipped
