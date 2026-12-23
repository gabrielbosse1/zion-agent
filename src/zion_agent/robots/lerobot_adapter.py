"""Any LeRobot arm as a standard robot of this application.

LeRobot runs in its own process (:mod:`zion_agent.lerobot_bridge`). The adapter sends it small steps
towards each target, so a stop request takes effect within one step. Arm joints are degrees, in
LeRobot's own joint names. IK comes from the arm's URDF (:mod:`.urdf_catalog`, or a file from the user).
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..lerobot_bridge.client import WorkerError
from .base import CommandResult, HealthStatus, Pose, RobotError, RobotState, normalize_joint_name
from .capabilities import RobotCapabilities
from .cartesian import ChainCartesianMixin
from .kinematics import ChainKinematics
from .urdf import UrdfError, build_kinematics, load_urdf
from .urdf_catalog import VENDORED_B601, arm_model, load_arm


@dataclass(frozen=True)
class LeRobotRobotSpec:
    """What is known about a LeRobot robot type before connecting to it."""

    label: str
    transport: str = "USB"  # what the port field means: "USB", "CAN" or "network"
    supported: bool = True
    note: str = ""


# Only for labels and advice: other types, including plugins, work when they have arm joints.
LEROBOT_ROBOTS: dict[str, LeRobotRobotSpec] = {
    "so101_follower": LeRobotRobotSpec("SO-101"),
    "so100_follower": LeRobotRobotSpec("SO-100"),
    "koch_follower": LeRobotRobotSpec("Koch v1.1"),
    "omx_follower": LeRobotRobotSpec("ROBOTIS OMX"),
    "openarm_follower": LeRobotRobotSpec("OpenArm", "CAN", note="Set the option 'side' to left or right."),
    "yam_follower": LeRobotRobotSpec("I2RT YAM", "CAN", note="Start with the arm in its rest pose."),
    "metal_follower": LeRobotRobotSpec("Metal", "CAN", note="Start with the arm folded in its rest pose."),
    "rebot_b601_follower": LeRobotRobotSpec("reBot B601 (through LeRobot)", "CAN"),
    "hope_jr_arm": LeRobotRobotSpec("HopeJR arm", note="LeRobot opens its own calibration window for this arm."),
    "lekiwi": LeRobotRobotSpec("LeKiwi", note="The arm can be moved; the wheels stay still."),
    "lekiwi_client": LeRobotRobotSpec(
        "LeKiwi over the network",
        "network",
        note="Start LeRobot's LeKiwi host on the robot first. The arm can be moved; the wheels stay still.",
    ),
    **{
        f"bi_{name}_follower": LeRobotRobotSpec(
            f"Two {label} arms",
            supported=False,
            note=f"Add two {label} robots instead, so that each arm has its own port and calibration.",
        )
        for name, label in (
            ("so", "SO-101"),
            ("openarm", "OpenArm"),
            ("yam", "YAM"),
            ("metal", "Metal"),
            ("rebot_b601", "reBot B601"),
        )
    },
    "hope_jr_hand": LeRobotRobotSpec("HopeJR hand", supported=False, note="A hand without an arm."),
    "unitree_g1": LeRobotRobotSpec("Unitree G1", "network", False, "Walking robots are not supported."),
    "asimov": LeRobotRobotSpec("Asimov", "network", False, "Walking robots are not supported."),
    "earthrover_mini_plus": LeRobotRobotSpec("Earth Rover Mini+", "network", False, "It has no arm."),
    "sim": LeRobotRobotSpec(
        "LeRobot simulation", "network", False, "Use the simulations of this application or the benchmarks instead."
    ),
}


def needs_port(robot_type: str) -> bool:
    """Whether a robot is on a USB or CAN port. For types nobody listed here, LeRobot itself checks its options."""
    spec = LEROBOT_ROBOTS.get(robot_type)
    return spec is not None and spec.transport != "network"


@dataclass
class LeRobotAdapterConfig:
    """Settings of one LeRobot arm.

    ``max_velocity_deg_s`` and ``joint_limits_deg`` are safety limits: a command can only be slower and a
    configured range can only be narrower than what the robot reports. ``start_pose_deg`` is where a person
    puts the joints that report no position before connecting (the gripper in LeRobot's units).
    """

    robot_type: str
    calibration_id: str
    calibration_dir: str
    port: str = ""
    arm_id: str = "main"
    label: str = ""
    options: dict[str, Any] = field(default_factory=dict)
    command_rate_hz: float = 50.0
    max_velocity_deg_s: float = 40.0
    max_gripper_velocity_percent_s: float = 100.0
    position_tolerance_deg: float = 3.0
    joint_limits_deg: dict[str, tuple[float, float]] = field(default_factory=dict)
    urdf_cache_dir: str = "data/robot_models"
    urdf_path: str = ""
    urdf_tip: str = ""
    tool_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    model_confirmed: bool = False
    gripper_max_width_m: float = 0.0
    start_pose_deg: dict[str, float] = field(default_factory=dict)


class LeRobotAdapter(ChainCartesianMixin):
    """One LeRobot arm.

    Args:
        config: :class:`LeRobotAdapterConfig`.
        worker: :class:`~zion_agent.lerobot_bridge.client.LeRobotWorker`, or an object with its methods.
        robot_id: Registry id.
        require_calibration: Raises ``calibration_required`` until this arm is calibrated.
    """

    def __init__(
        self,
        config: LeRobotAdapterConfig,
        worker: Any,
        *,
        robot_id: str = "",
        require_calibration: Callable[[], None] | None = None,
    ):
        super().__init__()
        self.config = config
        self.spec = LEROBOT_ROBOTS.get(config.robot_type, LeRobotRobotSpec(config.robot_type))
        self.arm_id = config.arm_id
        self.robot_id = robot_id or f"hardware://lerobot/{config.robot_type}"
        self.name = config.label or f"{self.spec.label} ({config.arm_id})"
        self.kind = "hardware"
        self._worker = worker
        self._require_calibration = require_calibration
        self._motion = threading.RLock()
        self._joints: tuple[str, ...] = ()
        self._unmeasured: tuple[str, ...] = ()  # joints whose motors report no position
        self._torque_on = False  # stays true until LeRobot confirmed that the motors are off
        self._limits: dict[str, tuple[float, float]] = {}
        self._own_speed = math.inf  # the speed at which the robot's own driver follows a target
        self._calibrated: dict[str, tuple[float, float]] = {}
        self._last_command: dict[str, float] = {}
        self._chain: ChainKinematics | None = None
        self._chain_reason = "Connect the robot to load its model."

    # -- lifecycle ---------------------------------------------------------- #

    def check_ready(self) -> None:
        if self._require_calibration is not None:
            self._require_calibration()

    def _call(self, op: str, **args: Any) -> Any:
        try:
            return self._worker.call(op, key=self.arm_id, **args)
        except WorkerError as exc:
            self._last_error = exc.message
            if exc.code in ("worker_lost", "not_connected"):
                self._connected = False
            code = "hardware_error" if exc.code in ("lerobot_error", "worker_lost") else exc.code
            details = {"arm_id": self.arm_id, "state": "mismatch"} if exc.code == "calibration_mismatch" else {}
            raise RobotError(code, f"{self.name}: {exc.message}", details) from exc

    def connect(self) -> None:
        """Connect through LeRobot. The arm holds its position; it does not move to a pose."""
        with self._motion:
            if self._connected:
                return
            if not self.spec.supported:
                raise RobotError("unsupported_robot", f"{self.spec.label} is not supported. {self.spec.note}")
            self.check_ready()
            self._refuse_when_latched()
            self._worker.retain(self.robot_id)
            options = dict(self.config.options)
            if self.config.port:
                options["port"] = self.config.port
            try:
                self._torque_on = True
                result = self._call(
                    "robot_connect",
                    timeout_s=self._worker.start_timeout_s,
                    robot_type=self.config.robot_type,
                    robot_id=self.config.calibration_id,
                    calibration_dir=str(Path(self.config.calibration_dir).resolve()),
                    options=options,
                )
                self._joints = tuple(result["joints"])
                self._unmeasured = tuple(result.get("unmeasured", ()))
                self._require_start_pose()
                self._load_model()
                self._limits = self._merge_limits(result["limits"])
                self._own_speed = float(result.get("max_speed_deg_s") or math.inf)
                measured = {j: (float(v[0]), float(v[1])) for j, v in result["limits"].items()}
                self._calibrated = {**self._limits, **measured}
                self._last_command = {}
                self._connected = True
                self.get_state()  # feedback must work before the robot counts as connected
                self._refuse_when_latched()  # pressed while the robot was connecting
            except BaseException as exc:
                self._close()
                if isinstance(exc, RobotError) and exc.code in ("calibration_required", "calibration_mismatch"):
                    self._torque_on = False  # refused before any motor was switched on
                raise

    def _refuse_when_latched(self) -> None:
        if self._estop.is_set():
            raise RobotError("estop_latched", "Emergency stop is latched. Release it before connecting.")

    def _require_start_pose(self) -> None:
        """Motion starts from where the arm is, so someone has to say it when the motors cannot."""
        self.config.start_pose_deg = {
            self.normalize_joint_name(j): float(v) for j, v in self.config.start_pose_deg.items()
        }
        missing = [j for j in self._unmeasured if j not in self.config.start_pose_deg]
        if missing:
            raise RobotError(
                "start_pose_required",
                f"{self.name} does not report the position of: {', '.join(missing)}. Enter its start pose under "
                "Advanced in the robot's settings, put the arm in that pose, then connect.",
                {"arm_id": self.arm_id, "joints": missing},
            )

    def _close(self) -> None:
        self._connected = False
        try:
            if self._call("robot_disconnect", start=False, timeout_s=30.0).get("closed"):
                self._torque_on = self.config.options.get("disable_torque_on_disconnect") is False
        except RobotError:
            pass  # the worker is gone, and with it the connection
        finally:
            self._worker.release(self.robot_id)

    def disconnect(self) -> None:
        """Disconnect. Most arms lose torque and fall; some fold to a rest pose first."""
        self._stop.set()
        with self._motion:
            if self._connected:
                self._close()

    def health_check(self) -> HealthStatus:
        status = super().health_check()
        if status.ok and self._estop.is_set():
            status.ok, status.message = False, "emergency stop latched"
        return status

    # -- model -------------------------------------------------------------- #

    @property
    def arm_joints(self) -> tuple[str, ...]:
        return tuple(j for j in self._joints if j != self._gripper)

    @property
    def _gripper(self) -> str | None:
        return next((j for j in self._joints if j == "gripper" or j.endswith("_gripper")), None)

    def _load_model(self) -> None:
        """Load the kinematic model, or remember why there is none. Joint control works either way."""
        self._chain, model, c = None, None, self.config
        try:
            if c.urdf_path:
                if not c.urdf_tip:
                    raise UrdfError("unknown_frame", "Choose the link that carries the tool in the robot's settings.")
                chain = build_kinematics(load_urdf(c.urdf_path), tip=c.urdf_tip, tool_xyz_m=c.tool_offset_m)
            elif c.robot_type == "rebot_b601_follower":
                chain = self._rebot_chain()
            else:
                model = arm_model(c.robot_type, str(c.options.get("side") or ""))
                if model is None:
                    raise UrdfError(
                        "no_model",
                        "There is no model of this robot. To move it to positions, add its URDF under Advanced in its settings.",
                    )
                chain = load_arm(model, c.urdf_cache_dir, tool_offset_m=c.tool_offset_m)
        except UrdfError as exc:
            self._chain_reason = exc.message
            return
        missing = sorted(set(chain.joint_names) - set(self._joints))
        if missing:
            self._chain_reason = f"The model has joints this robot does not have: {', '.join(missing)}."
            return
        documented = c.robot_type == "rebot_b601_follower" or (model is not None and model.confirmed)
        if not (documented or c.model_confirmed):
            self._chain_reason = (
                "Nothing documents that this model's joint zeros match the robot's calibration. Compare them and "
                "confirm the model in the robot's settings."
            )
            return
        self._chain, self._chain_reason = chain, ""

    def _rebot_chain(self) -> ChainKinematics:
        """The vendored model in LeRobot's joint direction, which depends on the motor family."""
        from .b601_kinematics import default_b601_kinematics
        from .urdf import JointMap

        sign = -1.0 if str(self.config.options.get("motor_family") or "dm").lower() == "rs" else 1.0
        reference = default_b601_kinematics()
        model = load_urdf(VENDORED_B601)
        moving = [j for j in model.joints if j.moves][: len(reference.joint_names)]
        joints = [JointMap(name, j.name, sign) for name, j in zip(reference.joint_names, moving)]
        flange = build_kinematics(model, tip=moving[-1].child, joints=joints)
        zeros = [0.0] * len(joints)
        import numpy as np

        # The URDF has no tool frame; the simulation's model, which describes the same arm, has one.
        flange.tool = flange.tool @ np.linalg.inv(flange.forward_matrix(zeros)) @ reference.forward_matrix(zeros)
        return flange

    def _merge_limits(self, reported: dict[str, list[float]]) -> dict[str, tuple[float, float]]:
        """The narrowest of LeRobot's, the model's and the configured ranges."""
        model = self._chain.get_joint_limits_deg() if self._chain is not None else {}
        out = {}
        for joint in self._joints:
            lo, hi = (0.0, 100.0) if joint == self._gripper else (-180.0, 180.0)
            if joint == self._gripper and joint in reported:
                lo, hi = reported[joint]
            for source in (reported, model, self.config.joint_limits_deg):
                if joint in source:
                    lo, hi = max(lo, float(source[joint][0])), min(hi, float(source[joint][1]))
            if lo >= hi:
                raise RobotError("invalid_limits", f"{self.name}: joint {joint} has no allowed range.")
            out[joint] = (lo, hi)
        return out

    def _kin(self) -> ChainKinematics:
        if self._chain is None:
            raise RobotError("unsupported", f"{self.name} has no inverse kinematics. {self._chain_reason}")
        return self._chain

    def _arm_soft_limits(self) -> dict[str, tuple[float, float]]:
        return {j: self._limits[j] for j in self._kin().joint_names}

    @property
    def supports_cartesian(self) -> bool:
        return self._chain is not None

    def forward_kinematics(self, positions_deg: dict[str, float]) -> dict[str, Any]:
        if self._chain is None:
            return {"supported": False, "reason": self._chain_reason}
        joints = {self.normalize_joint_name(k): float(v) for k, v in positions_deg.items()}
        pos, quat = self._chain.forward(joints)
        return {"supported": True, "position_m": pos.tolist(), "quaternion_wxyz": quat.tolist()}

    # -- introspection ------------------------------------------------------ #

    def get_info(self) -> dict[str, Any]:
        return {
            "robot_id": self.robot_id,
            "arm_id": self.arm_id,
            "name": self.name,
            "kind": self.kind,
            "port": self.config.port,
            "model": self.config.robot_type,
            "model_label": self.spec.label,
            "manufacturer": "LeRobot",
            "dof": len(self._joints),
            "arm_dof": len(self.arm_joints),
            "joints": list(self._joints),
            "arm_joints": list(self.arm_joints),
            "transport": f"LeRobot, {self.spec.transport}",
            "supports_cartesian": self.supports_cartesian,
            "cartesian_reason": self._chain_reason,
            "free_yaw": bool(self._chain is not None and self._chain.free_yaw),
            "force_source": "none",
            "calibration_required": True,
            "safety": {
                "max_velocity_deg_s": self._max_speed(),
                "estop_behavior": "removes torque where LeRobot can; the arm falls",
            },
            "notes": self.spec.note,
        }

    def _max_speed(self) -> float:
        """Targets that run ahead of what the robot follows would end the motion before it arrived."""
        return min(float(self.config.max_velocity_deg_s), self._own_speed)

    def get_joint_limits(self) -> dict[str, tuple[float, float]]:
        return dict(self._limits)

    def normalize_joint_name(self, name: str) -> str:
        raw = str(name).strip()
        for joint in self._joints:
            if raw.lower().replace("_", "") == joint.lower().replace("_", ""):
                return joint
        try:
            canonical = normalize_joint_name(raw)
        except RobotError:
            canonical = ""
        if canonical in self._joints:
            return canonical
        raise RobotError("invalid_joint", f"Unknown joint {name!r}. Available: {', '.join(self._joints)}")

    def get_capabilities(self) -> RobotCapabilities:
        caps = super().get_capabilities()
        gripper = self._gripper
        width = self.config.gripper_max_width_m or None
        caps.arm_joint_names = list(self.arm_joints)
        caps.arm_dof = len(self.arm_joints)
        caps.gripper_joint = gripper
        caps.gripper_type = "parallel_jaw" if gripper else "none"
        caps.end_effector.update(
            type=caps.gripper_type,
            jaw_gap_closed_m=0.0 if width else None,
            jaw_gap_travel_m=width,
            max_width_m=width,
        )
        notes = [self.spec.note, self._chain_reason]
        if self._chain is not None and self._chain.free_yaw:
            notes.append("This arm cannot choose its approach yaw: turning towards the target fixes it.")
        caps.unmeasured_joints = list(self._unmeasured)
        if self._unmeasured:
            some = set(self._unmeasured) != set(self._joints)
            caps.position_feedback = "partial" if some else "none"
            notes.append(
                f"These joints report no position: {', '.join(self._unmeasured)}. Their reported value is the last "
                "command, not a measurement. Confirm motion and grasps with a camera."
            )
        caps.notes = [n for n in notes if n]
        return caps

    # -- gripper ------------------------------------------------------------ #

    def _gripper_ends(self) -> tuple[float, float]:
        """Raw value when closed and when open. LeRobot arms are closed at the end nearest zero."""
        gripper = self._gripper
        if gripper is None:
            raise RobotError("unsupported", f"{self.name} has no gripper.")
        lo, hi = self._limits[gripper]
        return (lo, hi) if abs(lo) <= abs(hi) else (hi, lo)

    def gripper_percent_to_raw(self, open_percent: float) -> float:
        closed, opened = self._gripper_ends()
        return closed + (opened - closed) * min(100.0, max(0.0, float(open_percent))) / 100.0

    def gripper_raw_to_percent(self, raw_deg: float) -> float:
        closed, opened = self._gripper_ends()
        return min(100.0, max(0.0, (float(raw_deg) - closed) / (opened - closed) * 100.0))

    def _gripper_width(self) -> float:
        if self.config.gripper_max_width_m <= 0:
            raise RobotError(
                "unsupported", f"The gripper width of {self.name} is unknown. Enter it in the robot's settings."
            )
        return self.config.gripper_max_width_m

    def gripper_gap_m(self, open_percent: float) -> float:
        return self._gripper_width() * min(100.0, max(0.0, float(open_percent))) / 100.0

    def gripper_percent_for_gap_m(self, gap_m: float) -> float:
        return min(100.0, max(0.0, float(gap_m) / self._gripper_width() * 100.0))

    # -- state -------------------------------------------------------------- #

    def get_state(self) -> RobotState:
        if not self._connected:
            raise RobotError("not_connected", f"{self.name} is not connected.")
        obs = self._call("robot_observe")
        values = obs["values"]
        # What a joint without feedback was last told; nobody measured that it got there.
        commanded = {j: self._last_command.get(j, self.config.start_pose_deg[j]) for j in self._unmeasured}
        missing = [j for j in self._joints if f"{j}.pos" not in values and j not in commanded]
        if missing:
            raise RobotError("hardware_error", f"{self.name} did not report: {', '.join(missing)}")
        joints = {j: float(commanded[j] if j in commanded else values[f"{j}.pos"]) for j in self._joints}
        if not all(math.isfinite(v) for v in joints.values()):
            raise RobotError("hardware_error", f"{self.name} reported an invalid joint position.")
        pose = None
        if self._chain is not None:
            pos, quat = self._chain.forward(joints)
            pose = Pose(pos.tolist(), quat.tolist())
        gripper = self._gripper
        return RobotState(
            ts=float(obs["ts"]),
            joint_positions_deg=joints,
            gripper_open_percent=self.gripper_raw_to_percent(joints[gripper]) if gripper else 0.0,
            tcp_pose=pose,
            estop_latched=self._estop.is_set(),
            extra={"unmeasured_joints": list(self._unmeasured)} if self._unmeasured else {},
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
        started = time.perf_counter()
        with self._motion:
            self._begin_motion()
            targets, clipped = self._clip_to_limits(positions_deg)
            state = self.get_state()
            # Joints that are not commanded keep their last target, so a held object is not released.
            start = {j: state.joint_positions_deg[j] for j in self._joints}
            goal = {j: targets.get(j, self._last_command.get(j, start[j])) for j in self._joints}
            limit = self._max_speed()
            arm_speed = max(1e-6, min(limit, float(max_velocity_deg_s or limit)))
            gripper = self._gripper
            times = [0.05]
            for j in self._joints:
                speed = arm_speed
                if j == gripper:
                    lo, hi = self._limits[j]
                    speed = max(1e-6, self.config.max_gripper_velocity_percent_s * (hi - lo) / 100.0)
                # The cosine profile peaks at pi/2 times its mean speed; the peak must obey the limit.
                times.append(abs(goal[j] - start[j]) / speed * math.pi / 2.0)
            duration = max(max(times), float(duration_s or 0.0))
            period = 1.0 / max(1.0, float(self.config.command_rate_hz))
            # A speed limit can make the motion longer than the caller expected; that is not a fault.
            timeout_s = max(float(timeout_s), duration + 1.0)
            deadline = time.monotonic() + timeout_s
            begin = time.monotonic()
            aborted = ""
            while True:
                if self._estop.is_set():
                    aborted = "estop_latched"
                elif self._stop.is_set():
                    aborted = "stopped"
                elif time.monotonic() > deadline:
                    aborted = "timeout"
                if aborted:
                    break
                s = min(1.0, (time.monotonic() - begin) / duration)
                blend = 0.5 - 0.5 * math.cos(math.pi * s)
                step = {j: start[j] + (goal[j] - start[j]) * blend for j in self._joints}
                try:
                    self._call("robot_act", positions=step)
                except RobotError as exc:
                    if exc.code == "estop_latched":
                        aborted = exc.code
                        break
                    return CommandResult(ok=False, message=exc.message, error=exc.to_dict(), clipped=clipped)
                self._last_command = step
                if s >= 1.0:
                    break
                time.sleep(period)
            final = self._settle(targets) if not aborted else None
            if final is None and aborted != "estop_latched":
                final = self.get_state()
            error = (
                max((abs(final.joint_positions_deg[j] - v) for j, v in targets.items() if j != gripper), default=0.0)
                if final
                else 0.0
            )
            reached = not aborted and error <= self.config.position_tolerance_deg
            messages = {
                "estop_latched": "Emergency stop latched during motion.",
                "stopped": "Motion stopped by request; holding the current pose.",
                "timeout": f"Motion timed out after {timeout_s:g} s; holding the current pose.",
                "": "reached target" if reached else f"holding near the target (largest arm error {error:.1f} deg)",
            }
            details: dict[str, Any] = {}
            if self._unmeasured:
                details = {"arrival_measured": False, "unmeasured_joints": list(self._unmeasured)}
                if not aborted:
                    messages[""] = (
                        "The command was sent. Arrival was not measured, because these joints report no position: "
                        f"{', '.join(self._unmeasured)}. Look with a camera to check."
                    )
            ok = aborted in ("", "stopped")
            return CommandResult(
                ok=ok,
                message=messages[aborted],
                reached=reached,
                clipped=clipped,
                final_state=final,
                error=None if ok else {"code": aborted, "message": messages[aborted]},
                duration_ms=round((time.perf_counter() - started) * 1000.0, 2),
                details=details,
            )

    def stream_joints(self, positions_deg: dict[str, float], duration_s: float) -> CommandResult:
        with self._motion:
            self._begin_motion()
            targets, clipped = self._clip_to_limits(positions_deg)
            start = dict(self._last_command) or dict(self.get_state().joint_positions_deg)
            speeds = dict.fromkeys(self._joints, self._max_speed())
            if self._gripper:
                lo, hi = self._limits[self._gripper]
                speeds[self._gripper] = self.config.max_gripper_velocity_percent_s * (hi - lo) / 100.0

            def send(step: dict[str, float]) -> None:
                self._call("robot_act", positions=step)
                self._last_command = step

            try:
                result = self._stream(start, targets, speeds, duration_s, self.config.command_rate_hz, send)
            except RobotError as exc:
                return CommandResult(ok=False, message=exc.message, error=exc.to_dict(), clipped=clipped)
            result.clipped = clipped
            return result

    @property
    def calibrated_range_deg(self) -> dict[str, tuple[float, float]]:
        """The range measured during calibration, on which LeRobot's -100 to 100 scale is based."""
        return dict(self._calibrated)

    def _settle(self, targets: dict[str, float], wait_s: float = 0.5) -> RobotState:
        """Wait briefly for the arm to catch up with the last command."""
        until = time.monotonic() + wait_s
        while True:
            state = self.get_state()
            behind = any(
                abs(state.joint_positions_deg[j] - v) > self.config.position_tolerance_deg
                for j, v in targets.items()
                if j != self._gripper
            )
            if not behind or time.monotonic() > until or self._stop.is_set():
                return state
            time.sleep(0.05)

    def set_gripper(
        self, open_percent: float, *, duration_s: float | None = None, timeout_s: float = 5.0
    ) -> CommandResult:
        raw = self.gripper_percent_to_raw(open_percent)
        return self.command_joints({str(self._gripper): raw}, duration_s=duration_s, timeout_s=timeout_s)

    def move_cartesian(self, position_m: list[float], quaternion_wxyz: list[float] | None = None, **kw: Any) -> Any:
        self._kin()  # explains why there is no Cartesian motion before anything else is checked
        return super().move_cartesian(position_m, quaternion_wxyz, **kw)

    def emergency_stop(self) -> None:
        """Latch the stop, then remove torque. The arm falls; keep the space below it clear.

        Raises:
            RobotError: ``estop_incomplete`` when the motors may still have torque, also when the
                connection to them was lost before.
        """
        self._estop.set()
        self._stop.set()
        if not self._torque_on:
            return
        try:
            result = self._call("robot_stop", start=False, timeout_s=3.0)
            problem = {"off": "", "holding": "LeRobot has no way to switch the motors of this robot off."}.get(
                result["torque"], f"The motors did not answer ({'; '.join(result.get('errors', []))})."
            )
        except RobotError as exc:
            problem = exc.message
        if problem:
            self._last_error = f"Torque could not be removed. {problem} Cut the power of {self.name}."
            raise RobotError("estop_incomplete", self._last_error)
        self._torque_on = False

    def release_emergency_stop(self) -> None:
        """Clear the stop and reconnect, which turns torque on where the arm now is.

        Raises:
            RobotError: ``position_unknown`` when the arm cannot tell where it fell to.
        """
        with self._motion:
            if self._connected and self._unmeasured:
                raise RobotError(
                    "position_unknown",
                    f"{self.name} may have fallen and does not report its position. A person has to put it back in its "
                    "start pose, then disconnect and connect it.",
                    {"arm_id": self.arm_id},
                )
            if self._connected:
                self._close()
                self._estop.clear()
                self._stop.clear()
                try:
                    self.connect()
                except BaseException:
                    self._estop.set()
                    raise
            self._estop.clear()
            self._stop.clear()
