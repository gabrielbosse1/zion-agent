"""Robot interfaces and adapters (simulation, physical ReBot B601-RS, mock).

Import :mod:`zion_agent.robots.registry` explicitly for discovery/construction;
keeping this package initialiser free of adapter imports avoids circular
imports between ``zion_agent.sim.engine`` and the robot adapters.
"""

from .base import (  # noqa: F401
    ARM_JOINT_NAMES,
    JOINT_NAMES,
    CommandResult,
    HealthStatus,
    Pose,
    RobotDescriptor,
    RobotError,
    RobotInterface,
    RobotState,
    normalize_joint_name,
)
