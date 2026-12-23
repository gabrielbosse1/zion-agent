"""An arm that LeRobot never calibrates, like Metal."""

from dataclasses import dataclass

from lerobot.robots import RobotConfig


@RobotConfig.register_subclass("metal_follower")
@dataclass(kw_only=True)
class FixedArmConfig(RobotConfig):
    port: str


class FixedArm:
    calibration = {}
    is_calibrated = True
    action_features = {"joint_1.pos": float}

    def __init__(self, config):
        self.config = config
