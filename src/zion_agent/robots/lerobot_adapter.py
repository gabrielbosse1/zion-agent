"""Disabled generic adapter for LeRobot arms (removed under strict parity rule).

The previous generic adapter guessed conservative joint limits and relied on
LeRobot's dynamic feature discovery without a real robot model (URDF/MJCF/
meshes) in this repository.  That cannot guarantee the required strict
simulation == real LeRobot configuration parity (joint names/order, limits,
scaling, zero/home offsets and calibration fields).

Therefore **support for all generic LeRobot platforms (SO-101, SO-100, Koch,
OpenArm, OMX, HopeJR Arm, YAM and the mobile/humanoid platforms) is removed**:
:class:`~zion_agent.robots.registry.RobotRegistry` reports them as
unsupported/removed in the selector/UI and construction raises
``RobotError("unsupported")``.  Only the real vendored reBot Arm B601-RS
simulation/hardware pair is supported, sharing one canonical LeRobot RS
configuration (:mod:`zion_agent.robots.rebot_b601_config`).

The metadata and class skeleton are kept solely so callers get explicit,
honest "removed/unsupported" errors (and so historical configs can be
inspected) — never as a selectable hardware adapter.
"""

from __future__ import annotations

import importlib
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from .base import (
    JOINT_NAMES,
    CommandResult,
    RobotError,
    RobotInterface,
    RobotState,
    normalize_joint_name,
)
from .capabilities import RobotCapabilities

REMOVED_ROBOT_REASON = (
    "removed under strict sim==real parity: no real URDF/MJCF/meshes for this platform are "
    "present in the repository and the previous generic LeRobot adapter could not match the "
    "LeRobot configuration identically in simulation and real hardware"
)
REMOVED_ROBOT_TYPES: tuple[str, ...] = (
    "so101",
    "so100",
    "koch",
    "openarm",
    "omx",
    "hope_jr_arm",
    "yam",
    "lekiwi",
    "reachy2",
    "unitree_g1",
    "earthrover_mini",
)


@dataclass(frozen=True)
class LeRobotRobotSpec:
    """Known LeRobot arm platform metadata (documented facts, not guesses)."""

    robot_type: str
    label: str
    family: str
    motors: str
    transport: str
    class_candidates: tuple[tuple[str, str, str], ...] = ()  # (module, class, config class)
    default_joints: tuple[str, ...] = ()
    arm_dof: int | None = None
    gripper: bool = True
    calibration_required: bool = True
    arm: bool = True
    mobile: bool = False
    humanoid: bool = False
    notes: tuple[str, ...] = ()


_SO_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")

LEROBOT_ROBOTS: dict[str, LeRobotRobotSpec] = {
    "so101": LeRobotRobotSpec(
        robot_type="so101",
        label="LeRobot SO-101 Follower",
        family="SO-10X",
        motors="Feetech STS3215",
        transport="USB serial (Feetech bus)",
        class_candidates=(
            ("lerobot.robots.so101_follower.so101_follower", "SO101Follower", "SO101FollowerConfig"),
            ("lerobot.robots.so_follower.so_follower", "SO101Follower", "SO101FollowerConfig"),
            ("lerobot.robots.so_follower", "SOFollower", "SOFollowerConfig"),
        ),
        default_joints=_SO_JOINTS,
        arm_dof=5,
    ),
    "so100": LeRobotRobotSpec(
        robot_type="so100",
        label="LeRobot SO-100 Follower",
        family="SO-10X",
        motors="Feetech STS3215",
        transport="USB serial (Feetech bus)",
        class_candidates=(
            ("lerobot.robots.so100_follower.so100_follower", "SO100Follower", "SO100FollowerConfig"),
            ("lerobot.robots.so_follower.so_follower", "SO100Follower", "SO100FollowerConfig"),
            ("lerobot.robots.so_follower", "SOFollower", "SOFollowerConfig"),
        ),
        default_joints=_SO_JOINTS,
        arm_dof=5,
    ),
    "koch": LeRobotRobotSpec(
        robot_type="koch",
        label="LeRobot Koch v1.1 Follower",
        family="Koch",
        motors="Dynamixel",
        transport="USB serial (Dynamixel bus)",
        class_candidates=(
            ("lerobot.robots.koch_follower.koch_follower", "KochFollower", "KochFollowerConfig"),
            ("lerobot.robots.koch_follower", "KochFollower", "KochFollowerConfig"),
        ),
        default_joints=_SO_JOINTS,
        arm_dof=5,
    ),
    "openarm": LeRobotRobotSpec(
        robot_type="openarm",
        label="LeRobot OpenArm",
        family="OpenArm",
        motors="Damiao (CAN-FD)",
        transport="CAN-FD (python-can)",
        class_candidates=(
            ("lerobot.robots.openarm_follower.openarm_follower", "OpenArmFollower", "OpenArmFollowerConfig"),
            ("lerobot.robots.openarm_follower", "OpenArmFollower", "OpenArmFollowerConfig"),
        ),
        default_joints=(),
        arm_dof=7,
        notes=("Joint keys are discovered from observation features at connect; bimanual prefixes are kept.",),
    ),
    "omx": LeRobotRobotSpec(
        robot_type="omx",
        label="LeRobot OMX",
        family="OMX",
        motors="Dynamixel",
        transport="USB serial (Dynamixel bus)",
        class_candidates=(
            ("lerobot.robots.omx_follower.omx_follower", "OMXFollower", "OMXFollowerConfig"),
            ("lerobot.robots.omx_follower", "OMXFollower", "OMXFollowerConfig"),
        ),
        default_joints=(),
        notes=("Joint keys are discovered from observation features at connect.",),
    ),
    "hope_jr_arm": LeRobotRobotSpec(
        robot_type="hope_jr_arm",
        label="LeRobot HopeJR Arm",
        family="HopeJR",
        motors="Feetech",
        transport="USB serial (Feetech bus)",
        class_candidates=(
            ("lerobot.robots.hope_jr.hope_jr_arm", "HopeJRArm", "HopeJRArmConfig"),
            ("lerobot.robots.hope_jr", "HopeJRArm", "HopeJRArmConfig"),
        ),
        default_joints=(),
        arm_dof=7,
        notes=("Arm only; the HopeJR dexterous hand is not exposed by this adapter.",),
    ),
    "yam": LeRobotRobotSpec(
        robot_type="yam",
        label="LeRobot YAM",
        family="YAM",
        motors="vendor",
        transport="LeRobot Robot API",
        class_candidates=(
            ("lerobot.robots.yam_follower.yam_follower", "YAMFollower", "YAMFollowerConfig"),
            ("lerobot.robots.yam_follower", "YAMFollower", "YAMFollowerConfig"),
        ),
        default_joints=(),
        notes=("Joint keys are discovered from observation features at connect.",),
    ),
    # Non-single-arm platforms: listed honestly as not supported by the arm adapter.
    "lekiwi": LeRobotRobotSpec(
        robot_type="lekiwi",
        label="LeRobot LeKiwi (mobile manipulator)",
        family="LeKiwi",
        motors="Feetech + omni base",
        transport="USB serial",
        arm=False,
        mobile=True,
        notes=(
            "Mobile base + 6-joint SO follower arm (9 DoF). Base control is not implemented in "
            "this harness; not selectable as an arm.",
        ),
    ),
    "reachy2": LeRobotRobotSpec(
        robot_type="reachy2",
        label="LeRobot Reachy 2 (humanoid)",
        family="Reachy",
        motors="Dynamixel",
        transport="vendor SDK",
        arm=False,
        humanoid=True,
        notes=("Humanoid (dual arm + head + mobile base); no adapter implemented.",),
    ),
    "unitree_g1": LeRobotRobotSpec(
        robot_type="unitree_g1",
        label="LeRobot Unitree G1 (humanoid)",
        family="Unitree",
        motors="Unitree",
        transport="vendor SDK",
        arm=False,
        humanoid=True,
        notes=("Full-body humanoid with locomotion; no adapter implemented.",),
    ),
    "earthrover_mini": LeRobotRobotSpec(
        robot_type="earthrover_mini",
        label="LeRobot Earth Rover Mini (mobile)",
        family="EarthRover",
        motors="Frodobots SDK",
        transport="cloud SDK",
        arm=False,
        mobile=True,
        notes=("Mobile rover without arm; no adapter implemented.",),
    ),
}

ARM_TYPES: tuple[str, ...] = ()  # all generic LeRobot arm platforms removed/unsupported


@dataclass
class LeRobotAdapterConfig:
    """Settings for :class:`LeRobotAdapter`.

    Attributes:
        port: Serial port / CAN interface passed to the LeRobot config.
        use_degrees: When True the robot's values are degrees (LeRobot
            ``use_degrees=True``); otherwise values in ``norm_range`` are mapped
            linearly onto the declared joint limits.
        norm_range: Normalized value range used when ``use_degrees`` is False
            (LeRobot's default is ``(-100, 100)``).
        command_rate_hz: Control loop rate while streaming joint commands.
        max_velocity_deg_s: Default velocity when motion duration is omitted.
        robot_config_kwargs: Extra keyword arguments for the LeRobot config class.
    """

    port: str = ""
    use_degrees: bool = True
    norm_range: tuple[float, float] = (-100.0, 100.0)
    command_rate_hz: float = 50.0
    max_velocity_deg_s: float = 40.0
    robot_config_kwargs: dict[str, Any] = field(default_factory=dict)
    arm_id: str = "main"
    joint_offsets_deg: dict[str, float] = field(default_factory=dict)
    joint_limits_deg: dict[str, tuple[float, float]] = field(default_factory=dict)


def _key_to_joint(key: str) -> str:
    """Map a LeRobot feature key (``shoulder_pan.pos`` / ``left_shoulder_pan.pos``) to a joint name."""
    base = key
    if base.endswith(".pos"):
        base = base[:-4]
    return base.strip()


class LeRobotAdapter(RobotInterface):
    """Standardised :class:`RobotInterface` around a LeRobot ``Robot`` instance.

    Args:
        robot_type: Key in :data:`LEROBOT_ROBOTS` (e.g. ``"so101"``).
        config: :class:`LeRobotAdapterConfig`.
        robot_factory: Optional callable ``(spec, config) -> Robot`` used by tests
            or for a custom LeRobot configuration.  When omitted the adapter
            imports the LeRobot class lazily.
        robot_id: Registry id (default ``hardware://lerobot/<type>``).
    """

    def __init__(
        self,
        robot_type: str = "so101",
        config: LeRobotAdapterConfig | None = None,
        *,
        robot_factory: Callable[[LeRobotRobotSpec, LeRobotAdapterConfig], Any] | None = None,
        robot_id: str | None = None,
    ):
        super().__init__()
        if robot_type not in LEROBOT_ROBOTS:
            raise RobotError(
                "unsupported", f"Unknown LeRobot robot type {robot_type!r}. Known: {', '.join(LEROBOT_ROBOTS)}"
            )
        spec = LEROBOT_ROBOTS[robot_type]
        raise RobotError(
            "unsupported",
            f"{spec.label} support was removed: {REMOVED_ROBOT_REASON}. "
            "Supported robot: reBot Arm B601-RS (simulation and hardware).",
        )
        # Unreachable legacy initialiser below kept only for API reference.
        self.spec = spec
        self.config = config or LeRobotAdapterConfig()
        self._factory = robot_factory
        self.robot_id = robot_id or f"hardware://lerobot/{spec.robot_type}"
        self.arm_id = str(self.config.arm_id or "main")
        suffix = f" [{self.arm_id}]" if self.arm_id not in ("", "main") else ""
        self.name = f"{spec.label} @ {self.config.port or 'unconfigured port'}{suffix}"
        self.kind = "hardware"
        self._robot: Any = None
        self._io_lock = threading.RLock()
        self._joints: tuple[str, ...] = tuple(spec.default_joints)
        self._arm_joints: tuple[str, ...] = tuple(j for j in self._joints if j != "gripper")
        self._action_keys: dict[str, str] = {j: f"{j}.pos" for j in self._joints}
        self._limits: dict[str, tuple[float, float]] = {}
        self._last_feedback_ts = 0.0
        self._last_error = ""

    # -- lifecycle ---------------------------------------------------------- #

    def _default_limits(self, joints: tuple[str, ...]) -> dict[str, tuple[float, float]]:
        limits: dict[str, tuple[float, float]] = {}
        for j in joints:
            canon = j.split("_")[-1] if j.startswith(("left_", "right_")) else j
            if canon == "gripper":
                limits[j] = (0.0, 100.0 if self.config.use_degrees else 100.0)
            else:
                limits[j] = (-180.0, 180.0)
        return limits

    def _build_robot(self) -> Any:
        if self._factory is not None:
            return self._factory(self.spec, self.config)
        last_exc: Exception | None = None
        for mod_name, cls_name, cfg_name in self.spec.class_candidates:
            try:
                mod = importlib.import_module(mod_name)
            except Exception as exc:  # pragma: no cover - requires optional lerobot
                last_exc = exc
                continue
            cls = getattr(mod, cls_name, None)
            cfg_cls = getattr(mod, cfg_name, None)
            if cls is None or cfg_cls is None:
                continue
            kwargs = dict(self.config.robot_config_kwargs)
            if self.config.port:
                kwargs.setdefault("port", self.config.port)
            # Prefer use_degrees when the LeRobot config supports it.
            try:
                cfg = cfg_cls(**kwargs)
            except TypeError:
                kwargs.pop("use_degrees", None)
                cfg = cfg_cls(**kwargs)
            if hasattr(cfg, "use_degrees"):
                try:
                    cfg.use_degrees = bool(self.config.use_degrees)
                except Exception:
                    pass
            return cls(cfg)
        raise RobotError(
            "not_installed",
            f"Could not import the LeRobot class for {self.spec.label} (tried: "
            f"{[f'{m}.{c}' for m, c, _ in self.spec.class_candidates]}). "
            f"Install LeRobot (pip install lerobot) or inject a robot_factory. Last error: {last_exc}",
        )

    def _discover_joints(self, robot: Any) -> None:
        """Read observation/action feature keys from the connected LeRobot robot."""
        features: dict[str, Any] = {}
        for attr in ("observation_features", "action_features"):
            f = getattr(robot, attr, None)
            if isinstance(f, dict):
                features.update(f)
        obs_fn = getattr(robot, "get_observation", None)
        if not features and callable(obs_fn):
            try:
                obs = obs_fn()
                if isinstance(obs, dict):
                    features.update({k: None for k in obs})
            except Exception:
                pass
        keys = [k for k in features if str(k).endswith(".pos")]
        if not keys:
            # Fall back to the documented default joint layout.
            if self._joints:
                return
            raise RobotError(
                "hardware_error",
                f"Could not discover joint features for {self.spec.label} "
                "(no '*.pos' keys in observation/action features).",
            )
        joints = tuple(_key_to_joint(k) for k in keys)
        # Canonicalize the standard single-arm names to the harness's canonical order.
        order = {j: i for i, j in enumerate(JOINT_NAMES)}
        prefixed = any(j.startswith(("left_", "right_")) for j in joints)
        if not prefixed:
            canon: list[str] = []
            for j in joints:
                try:
                    c = normalize_joint_name(j)
                except RobotError:
                    c = j
                canon.append(c)
            joints = tuple(sorted(dict.fromkeys(canon), key=lambda x: order.get(x, 99)))
        self._joints = joints
        self._arm_joints = tuple(j for j in joints if not j.endswith("gripper"))
        self._action_keys = {j: f"{j}.pos" for j in joints}
        # Use robot-provided global limits/calibration when available, else conservative defaults.
        self._limits = self._default_limits(joints)
        motors = getattr(getattr(robot, "config", None), "motors", None)
        if isinstance(motors, dict):
            for j in joints:
                m = motors.get(j) or motors.get(j.split("_")[-1] if j.startswith(("left_", "right_")) else j)
                if isinstance(m, dict):
                    rng = m.get("range") or m.get("limits")
                    if isinstance(rng, (list, tuple)) and len(rng) == 2:
                        try:
                            self._limits[j] = (float(rng[0]), float(rng[1]))
                        except Exception:
                            pass

    def connect(self) -> None:
        """Connect through LeRobot and discover joint features."""
        with self._io_lock:
            if self._connected:
                return
            robot = self._build_robot()
            try:
                robot.connect()
                self._discover_joints(robot)
                if not self._joints:
                    robot.disconnect()
                    raise RobotError("hardware_error", f"No joints discovered for {self.spec.label}.")
                self._robot = robot
                self._connected = True
                self._last_error = ""
                # Verify feedback is readable before reporting success.
                self.get_state()
            except RobotError:
                self._safe_close(robot)
                raise
            except Exception as exc:
                self._safe_close(robot)
                raise RobotError("hardware_error", f"Failed to connect {self.spec.label}: {exc}") from exc

    def _safe_close(self, robot: Any) -> None:
        try:
            robot.disconnect()
        except Exception:  # pragma: no cover - best effort
            pass

    def disconnect(self) -> None:
        """Disconnect the LeRobot robot (best effort)."""
        with self._io_lock:
            if self._robot is not None:
                self._safe_close(self._robot)
            self._robot = None
            self._connected = False
            self._stop.set()

    def health_check(self) -> Any:
        from .base import HealthStatus

        t0 = time.perf_counter()
        if not self._connected:
            return HealthStatus(ok=False, connected=False, message="not connected", last_error=self._last_error)
        try:
            self.get_state()
        except Exception as exc:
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
        return HealthStatus(
            ok=True,
            connected=True,
            message="ok",
            latency_ms=lat,
            details={"estop_latched": False, "calibration_required": self.spec.calibration_required},
        )

    # -- introspection ------------------------------------------------------ #

    def get_info(self) -> dict[str, Any]:
        return {
            "robot_id": self.robot_id,
            "name": self.name,
            "kind": self.kind,
            "arm_id": self.arm_id,
            "port": self.config.port,
            "calibration": {
                "joint_offsets_deg": {str(k): float(v) for k, v in (self.config.joint_offsets_deg or {}).items()}
            },
            "safety_overrides": {"max_velocity_deg_s": float(self.config.max_velocity_deg_s)},
            "model": self.spec.robot_type,
            "model_label": self.spec.label,
            "manufacturer": self.spec.family,
            "dof": len(self._joints) or ((self.spec.arm_dof + 1) if self.spec.arm_dof else None),
            "arm_dof": len(self._arm_joints) or self.spec.arm_dof,
            "joints": list(self._joints),
            "transport": self.spec.transport,
            "motors": self.spec.motors,
            "supports_cartesian": False,
            "supports_ik": False,
            "supports_collision_checking": False,
            "force_source": "none",
            "calibration_required": self.spec.calibration_required,
            "approximation": False,
            "notes": " ".join(self.spec.notes),
            "notes_list": list(self.spec.notes)
            + [
                "Generic LeRobot adapter: tested with a fake LeRobot robot, not on physical hardware.",
                "No inverse kinematics / collision model for arbitrary LeRobot arms: use move_to_joints and "
                "keep conservative speeds. Force feedback is unavailable unless the adapter is extended.",
            ],
        }

    def get_joint_limits(self) -> dict[str, tuple[float, float]]:
        if self._limits:
            limits = dict(self._limits)
        else:
            joints = self._joints or self.spec.default_joints
            limits = self._default_limits(joints)
        for raw_j, rng in (self.config.joint_limits_deg or {}).items():
            # Accept either exact discovered joint name or canonical suffix.
            key = raw_j if raw_j in limits else next((j for j in limits if j.endswith(f"_{raw_j}") or j == raw_j), None)
            if key is None:
                continue
            try:
                lo1, hi1 = float(rng[0]), float(rng[1])
                lo0, hi0 = limits[key]
                limits[key] = (max(lo0, lo1), min(hi0, hi1))
            except Exception:
                continue
        return limits

    def get_gripper_limits_percent(self) -> tuple[float, float]:
        return (0.0, 100.0)

    def normalize_joint_name(self, name: str) -> str:
        raw = str(name).strip()
        if raw in self.get_joint_limits():
            return raw
        try:
            canonical = normalize_joint_name(raw)
        except RobotError:
            canonical = raw
        if canonical in self.get_joint_limits():
            return canonical
        raise RobotError("invalid_joint", f"Unknown joint {name!r}. Available: {', '.join(self.get_joint_limits())}")

    def get_capabilities(self) -> RobotCapabilities:
        info = self.get_info()
        limits = self.get_joint_limits()
        joints = {k: {"limit_deg": [float(lo), float(hi)], "units": "degrees"} for k, (lo, hi) in limits.items()}
        joints_out = list(self._joints or self.spec.default_joints)
        arm = list(self._arm_joints) if self._arm_joints else [j for j in joints_out if j != "gripper"]
        grip = next((j for j in joints_out if j == "gripper" or j.endswith("_gripper")), None)
        return RobotCapabilities(
            robot_id=self.robot_id,
            name=self.name,
            kind=self.kind,
            model=self.spec.robot_type,
            manufacturer=self.spec.family,
            arm_dof=len(arm),
            dof=len(joints_out),
            joint_names=joints_out,
            arm_joint_names=arm,
            gripper_joint=grip,
            gripper_type="parallel_jaw" if grip else "none",
            joints=joints,
            control_modes=["joint_position"] + (["gripper"] if grip else []),
            transport=f"{self.spec.transport} ({self.spec.motors})",
            supports_cartesian=False,
            supports_ik=False,
            supports_linear_cartesian=False,
            supports_trajectory=True,
            supports_collision_checking=False,
            force_source="none",
            has_force_feedback=False,
            workspace={"notes": "not modelled for generic LeRobot arms; keep within observed joint ranges"},
            safety={
                "max_velocity_deg_s": float(self.config.max_velocity_deg_s),
                "estop_behavior": "best effort: stops streaming commands and disconnects; not safety-rated",
            },
            end_effector={
                "type": "parallel_jaw" if grip else "none",
                "tcp_frame": "not modelled (no kinematics)",
                "jaw_gap_closed_m": None,
                "jaw_gap_travel_m": None,
                "max_width_m": None,
            },
            cameras=[],
            calibration_required=bool(self.spec.calibration_required),
            mobile=bool(self.spec.mobile),
            humanoid=bool(self.spec.humanoid),
            approximation=False,
            notes=info["notes_list"],
        )

    # -- unit conversion ---------------------------------------------------- #

    def _offset_for(self, joint: str) -> float:
        offs = self.config.joint_offsets_deg or {}
        return float(
            offs.get(joint, offs.get(joint.split("_")[-1] if joint.startswith(("left_", "right_")) else joint, 0.0))
            or 0.0
        )

    def _to_robot_value(self, joint: str, deg: float) -> float:
        deg = float(deg) + self._offset_for(joint)
        if self.config.use_degrees:
            return float(deg)
        lo, hi = self.get_joint_limits()[joint]
        nlo, nhi = self.config.norm_range
        span = (hi - lo) or 1.0
        frac = (float(deg) - lo) / span
        return nlo + frac * (nhi - nlo)

    def _from_robot_value(self, joint: str, value: float) -> float:
        raw = float(value)
        if not self.config.use_degrees:
            lo, hi = self.get_joint_limits()[joint]
            nlo, nhi = self.config.norm_range
            nspan = (nhi - nlo) or 1.0
            frac = (raw - nlo) / nspan
            raw = lo + frac * (hi - lo)
        return raw - self._offset_for(joint)

    def gripper_percent_to_raw(self, open_percent: float) -> float:
        joint = next((j for j in self.get_joint_limits() if j == "gripper" or j.endswith("_gripper")), None)
        lo, hi = self.get_joint_limits().get(joint, (0.0, 100.0)) if joint else (0.0, 100.0)
        pct = min(100.0, max(0.0, float(open_percent))) / 100.0
        return lo + pct * (hi - lo)

    def gripper_raw_to_percent(self, raw_deg: float) -> float:
        joint = next((j for j in self.get_joint_limits() if j == "gripper" or j.endswith("_gripper")), None)
        lo, hi = self.get_joint_limits().get(joint, (0.0, 100.0)) if joint else (0.0, 100.0)
        span = (hi - lo) or 1.0
        return min(100.0, max(0.0, (float(raw_deg) - lo) / span * 100.0))

    # -- state -------------------------------------------------------------- #

    def get_state(self) -> RobotState:
        with self._io_lock:
            if not self._connected or self._robot is None:
                raise RobotError("not_connected", f"{self.name} is not connected.")
            try:
                obs = self._robot.get_observation()
            except Exception as exc:
                raise RobotError("hardware_error", f"Reading observation failed: {exc}") from exc
            if not isinstance(obs, dict):
                raise RobotError("hardware_error", "LeRobot get_observation() did not return a dict.")
            positions: dict[str, float] = {}
            for j in self._joints:
                key = f"{j}.pos"
                if key not in obs:
                    raise RobotError("hardware_error", f"Observation is missing {key!r}.")
                positions[j] = self._from_robot_value(j, float(obs[key]))
            grip_joint = next((j for j in self._joints if j == "gripper" or j.endswith("_gripper")), None)
            grip_pct = self.gripper_raw_to_percent(positions[grip_joint]) if grip_joint else 0.0
            self._last_feedback_ts = time.time()
            return RobotState(
                ts=self._last_feedback_ts,
                joint_positions_deg=positions,
                joint_velocities_deg_s={},
                gripper_open_percent=grip_pct,
                tcp_pose=None,
                estop_latched=self._estop.is_set(),
                extra={
                    "robot_type": self.spec.robot_type,
                    "units": "degrees" if self.config.use_degrees else "normalized",
                },
            )

    # -- motion ------------------------------------------------------------- #

    def _send_positions(self, targets_deg: dict[str, float]) -> None:
        action: dict[str, float] = {}
        for j, deg in targets_deg.items():
            key = self._action_keys.get(j, f"{j}.pos")
            action[key] = self._to_robot_value(j, deg)
        try:
            self._robot.send_action(action)
        except Exception as exc:
            raise RobotError("hardware_error", f"send_action failed: {exc}") from exc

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
        with self._io_lock:
            if not self._connected:
                raise RobotError("not_connected", f"{self.name} is not connected.")
            try:
                state = self.get_state()
            except RobotError:
                state = None
            current = state.joint_positions_deg if state else {}
            start: dict[str, float] = {}
            for j in self.get_joint_limits():
                if j in targets:
                    start[j] = float(current.get(j, targets[j]))
                else:
                    start[j] = float(current.get(j, 0.0))
            max_delta = max((abs(targets.get(j, start[j]) - start[j]) for j in start), default=0.0)
            vmax = float(max_velocity_deg_s or self.config.max_velocity_deg_s)
            dur = float(duration_s) if duration_s is not None else min(8.0, max(0.05, max_delta / max(vmax, 1.0)))
            deadline = time.monotonic() + max(0.1, float(timeout_s))
            rate = max(1.0, float(self.config.command_rate_hz))
            n = max(1, int(round(dur * rate)))
            aborted: str | None = None
            try:
                for k in range(1, n + 1):
                    if self._estop.is_set():
                        aborted = "estop"
                        break
                    if self._stop.is_set():
                        aborted = "stopped"
                        break
                    if time.monotonic() > deadline:
                        aborted = "timeout"
                        break
                    s = 0.5 - 0.5 * math.cos(math.pi * k / n)
                    cmd = {j: start[j] + (targets.get(j, start[j]) - start[j]) * s for j in start}
                    # Only send joints that are being commanded or held.
                    self._send_positions(cmd)
                    time.sleep(1.0 / rate)
            except RobotError as exc:
                return CommandResult(ok=False, message=exc.message, error=exc.to_dict())
            if aborted == "estop":
                return CommandResult(
                    ok=False,
                    reached=False,
                    message="Emergency stop latched during motion.",
                    error={"code": "estop", "message": "Emergency stop latched during motion."},
                )
            if aborted == "stopped":
                return CommandResult(ok=True, reached=False, message="Motion stopped by request; holding current pose.")
            if aborted == "timeout":
                return CommandResult(
                    ok=False,
                    reached=False,
                    message=f"Motion timed out after {timeout_s:g} s.",
                    error={"code": "timeout", "message": "Motion timed out."},
                )
            try:
                final = self.get_state()
            except RobotError:
                final = None
            reached = False
            if final is not None:
                errs = [abs(final.joint_positions_deg.get(j, targets[j]) - v) for j, v in targets.items()]
                reached = max(errs, default=0.0) <= 3.0
            return CommandResult(
                ok=True,
                reached=reached,
                final_state=final,
                message="reached target" if reached else "commands streamed",
                clipped=clipped,
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

    def set_gripper(
        self, open_percent: float, *, duration_s: float | None = None, timeout_s: float = 5.0
    ) -> CommandResult:
        grip = next((j for j in self.get_joint_limits() if j == "gripper" or j.endswith("_gripper")), None)
        if grip is None:
            raise RobotError("unsupported", f"{self.name} has no gripper joint.")
        return self.command_joints(
            {grip: self.gripper_percent_to_raw(open_percent)}, duration_s=duration_s, timeout_s=timeout_s
        )

    def move_cartesian(
        self,
        position_m: list[float],
        quaternion_wxyz: list[float] | None = None,
        *,
        duration_s: float | None = None,
        timeout_s: float = 10.0,
        ik_options: dict[str, Any] | None = None,
    ) -> CommandResult:
        return CommandResult(
            ok=False,
            message=f"{self.name} has no kinematics/Cartesian control implemented.",
            error={"code": "unsupported", "message": "Use move_to_joints with conservative moves."},
        )

    def emergency_stop(self) -> None:
        self._estop.set()
        self._stop.set()
        # Best effort: stop streaming and disconnect the robot so no further commands are sent.
        with self._io_lock:
            if self._robot is not None:
                self._safe_close(self._robot)

    def release_emergency_stop(self) -> None:
        self._estop.clear()
        self._stop.clear()
        self._last_error = (
            "Emergency stop released; reconnect the LeRobot robot before sending commands if it was disconnected."
        )
