"""Dependency-free virtual robot used for tests and hardware-less demos.

:class:`MockReBot` implements the same :class:`RobotInterface` as the MuJoCo
simulation and the physical adapter.  Motion is instantaneous (clipped to
limits) with a simple forward-kinematics placeholder for the TCP so the whole
harness can be exercised without MuJoCo, CAN hardware or any model weights.

It is never presented as a simulation of the real arm; its registry label
says "Mock (no physics)".
"""

from __future__ import annotations

import time
from typing import Any

from .base import (
    HOME_POSE_DEG,
    JOINT_NAMES,
    READY_POSE_DEG,
    CommandResult,
    Pose,
    RobotError,
    RobotInterface,
    RobotState,
)

# Test-double limits: use the same canonical effective limits as the real
# B601 simulation/hardware adapters so tests never exercise a mismatched range.
from .rebot_b601_config import EFFECTIVE_LIMITS_DEG

MOCK_LIMITS: dict[str, tuple[float, float]] = dict(EFFECTIVE_LIMITS_DEG)


class MockReBot(RobotInterface):
    """In-memory B601-RS-shaped robot with instant, limit-clipped motion."""

    def __init__(self, robot_id: str = "mock://rebot_b601_rs"):
        super().__init__()
        self.robot_id = robot_id
        self.name = "ReBot Arm B601-RS (Mock, no physics)"
        self.kind = "mock"
        self._joints: dict[str, float] = {j: 0.0 for j in JOINT_NAMES}
        self._cmd_count = 0

    def connect(self) -> None:
        self._connected = True
        self._estop.clear()
        self._stop.clear()

    def disconnect(self) -> None:
        self._connected = False

    def get_info(self) -> dict[str, Any]:
        return {
            "robot_id": self.robot_id,
            "name": self.name,
            "kind": self.kind,
            "model": "MockReBot (B601-RS joint layout, no physics)",
            "dof": 7,
            "joints": list(JOINT_NAMES),
            "home_pose_deg": dict(HOME_POSE_DEG),
            "ready_pose_deg": dict(READY_POSE_DEG),
            "transport": "in-memory",
            "supports_cartesian": False,
            "supports_simulation": False,
            "notes": "For unit tests and UI demos without MuJoCo; not a physics simulation.",
        }

    def get_joint_limits(self) -> dict[str, tuple[float, float]]:
        return dict(MOCK_LIMITS)

    def get_state(self) -> RobotState:
        if not self._connected:
            raise RobotError("not_connected", "MockReBot is not connected.")
        grip_pct = self._joints["gripper"] / 270.0 * 100.0
        return RobotState(
            ts=time.time(),
            joint_positions_deg=dict(self._joints),
            joint_velocities_deg_s={j: 0.0 for j in JOINT_NAMES},
            gripper_open_percent=grip_pct,
            tcp_pose=Pose(
                position=[0.35, 0.0, 0.30 + 0.001 * self._joints["shoulder_lift"]], quaternion=[1.0, 0.0, 0.0, 0.0]
            ),
            estop_latched=self._estop.is_set(),
            extra={"commands": self._cmd_count, "mock": True},
        )

    def command_joints(
        self,
        positions_deg: dict[str, float],
        *,
        duration_s: float | None = None,
        timeout_s: float = 10.0,
        max_velocity_deg_s: float | None = None,
    ) -> CommandResult:
        self._begin_motion()
        targets, clipped = self._clip_to_limits(positions_deg)
        self._joints.update(targets)
        self._cmd_count += 1
        return CommandResult(
            ok=True,
            message="mock motion applied",
            reached=True,
            clipped=clipped,
            final_state=self.get_state(),
            duration_ms=0.0,
        )

    def set_gripper(
        self, open_percent: float, *, duration_s: float | None = None, timeout_s: float = 5.0
    ) -> CommandResult:
        return self.command_joints({"gripper": min(100.0, max(0.0, float(open_percent))) / 100.0 * 270.0})

    def move_cartesian(
        self,
        position_m: list[float],
        quaternion_wxyz: list[float] | None = None,
        *,
        duration_s: float | None = None,
        timeout_s: float = 10.0,
        ik_options: dict[str, Any] | None = None,
    ) -> CommandResult:
        self._begin_motion()
        return CommandResult(
            ok=False,
            message="Cartesian motion is not supported by the mock robot.",
            error={"code": "unsupported", "message": "MockReBot has no kinematics; use move_to_joints."},
        )

    def stop_motion(self) -> None:
        self._stop.set()

    def emergency_stop(self) -> None:
        self._estop.set()
        self._stop.set()

    def release_emergency_stop(self) -> None:
        self._estop.clear()
        self._stop.clear()
