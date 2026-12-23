"""Self-describing robot capabilities.

The reasoning LLM must be able to inspect what the *currently selected* robot can
actually do instead of assuming a ReBot B601-RS with six joints and a parallel jaw
gripper.  Every adapter (simulation, physical reBot, generic LeRobot arm, mock)
implements :meth:`RobotInterface.get_capabilities` and returns a
:class:`RobotCapabilities` record.

Capabilities are *descriptive*: they never turn an untested feature into a
claim.  ``approximation`` marks simulation models that are documented
approximations rather than manufacturer models, and ``notes`` lists known
limitations (e.g. no F/T sensor, no environmental collision model).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class RobotCapabilities:
    """Machine-readable description of one robot's hardware and control surface.

    Attributes:
        robot_id: Registry id of the selected robot.
        name: Human readable name.
        kind: ``simulation`` | ``hardware`` | ``mock``.
        model: Model identifier (e.g. ``rebot_b601_rs``, ``so101``).
        manufacturer: Manufacturer / project name when known.
        arm_dof: Number of actuated arm joints (excluding the gripper).
        dof: Total number of actuated joints (including the gripper).
        joint_names: All canonical joint names exposed by tools.
        arm_joint_names: Arm joints only (canonical order).
        gripper_joint: Name of the gripper joint or ``None``.
        gripper_type: ``parallel_jaw`` | ``none`` | ``unknown`` | ``dexterous_hand``.
        joints: Per-joint metadata ``{limit_deg: [lo, hi], units: "degrees"}``.
        control_modes: Supported control primitives (``joint_position``,
            ``cartesian_ik``, ``cartesian_linear``, ``trajectory``, ``gripper``).
        transport: Communication / physics backend description.
        supports_cartesian: True if IK-based TCP control is implemented.
        supports_ik: True if :meth:`RobotInterface.solve_ik` is implemented.
        supports_linear_cartesian: True if straight-line Cartesian motion exists.
        supports_trajectory: True if validated joint trajectories can be executed.
        supports_collision_checking: True only when a real collision model
            (robot geoms + environment) can be queried.  Never fake this.
        force_source: ``sim_contact`` | ``motor_torque`` | ``none``.
        has_force_feedback: True when ``force_source`` is not ``none``.
        supports_force_skills: True when the robot feels the force on its hand while it moves, which
            ``plug_in``, ``press_part`` and the other force skills need. The squeeze of the gripper alone
            is not enough.
        position_feedback: ``measured`` | ``partial`` | ``none``. Without it a reported position is
            the last command, so arrival is never confirmed by the robot itself.
        unmeasured_joints: Joints whose motors report no position.
        workspace: Workspace description (bounds, reach, table height, notes).
        safety: Safety limits and behaviour (velocity/acceleration limits,
            limit margin, collision margin, e-stop behaviour, max joint travel).
        end_effector: Gripper geometry (jaw gap curve, TCP frame, approach axis).
        cameras: Camera names expected from the robot / simulation.
        calibration_required: True when the physical robot needs calibration.
        mobile: True for mobile-base platforms.
        humanoid: True for humanoid platforms.
        approximation: True when the model/kinematics are documented approximations.
        notes: Human readable caveats (displayed to the LLM and UI).
    """

    robot_id: str
    name: str
    kind: str
    model: str
    manufacturer: str = ""
    arm_dof: int = 0
    dof: int = 0
    joint_names: list[str] = field(default_factory=list)
    arm_joint_names: list[str] = field(default_factory=list)
    gripper_joint: str | None = None
    gripper_type: str = "unknown"
    joints: dict[str, dict[str, Any]] = field(default_factory=dict)
    control_modes: list[str] = field(default_factory=list)
    transport: str = ""
    supports_cartesian: bool = False
    supports_ik: bool = False
    supports_linear_cartesian: bool = False
    supports_trajectory: bool = True
    supports_collision_checking: bool = False
    force_source: str = "none"
    has_force_feedback: bool = False
    supports_force_skills: bool = False
    position_feedback: str = "measured"
    unmeasured_joints: list[str] = field(default_factory=list)
    workspace: dict[str, Any] = field(default_factory=dict)
    safety: dict[str, Any] = field(default_factory=dict)
    end_effector: dict[str, Any] = field(default_factory=dict)
    cameras: list[str] = field(default_factory=list)
    calibration_required: bool = False
    mobile: bool = False
    humanoid: bool = False
    approximation: bool = False
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def summary(self) -> str:
        """Compact one-paragraph summary suitable for a system prompt."""
        modes = ", ".join(self.control_modes) or "joint position"
        lines = [
            f"Robot: {self.name} ({self.robot_id}, kind={self.kind}, model={self.model})",
            f"Joints ({self.arm_dof} arm + gripper={self.gripper_joint or 'none'}): "
            + ", ".join(
                f"{j} [{self.joints[j]['limit_deg'][0]:.0f},{self.joints[j]['limit_deg'][1]:.0f}]deg"
                if j in self.joints
                else j
                for j in self.joint_names
            ),
            f"Control modes: {modes}; cartesian={self.supports_cartesian}; "
            f"collision_checking={self.supports_collision_checking}; force={self.force_source}; "
            f"force_skills={self.supports_force_skills}; "
            f"position_feedback={self.position_feedback}",
        ]
        if self.workspace:
            lines.append("Workspace: " + ", ".join(f"{k}={v}" for k, v in self.workspace.items()))
        if self.notes:
            lines.append("Notes: " + "; ".join(self.notes))
        return "\n".join(lines)
