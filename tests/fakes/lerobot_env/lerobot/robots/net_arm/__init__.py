"""An arm on the network, like LeKiwi's client: no port, default webcams, and motors that follow slowly."""

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from lerobot.robots import RobotConfig

JOINTS = ("arm_shoulder_pan", "arm_elbow_flex", "arm_gripper")


@RobotConfig.register_subclass("lekiwi_client")
@dataclass(kw_only=True)
class NetArmConfig(RobotConfig):
    remote_ip: str
    cameras: dict = field(default_factory=lambda: {"front": "/dev/video0"})
    max_joint_speed_deg_s: float = 30.0


class NetArm:
    calibration = {}
    is_calibrated = True
    action_features = {**{f"{j}.pos": float for j in JOINTS}, "x.vel": float}
    observation_features = action_features

    def __init__(self, config):
        self.config, self.sent = config, []
        self.now, self.at = dict.fromkeys(JOINTS, 0.0), time.monotonic()
        self.goal = dict(self.now)

    def connect(self, calibrate=True):
        if self.config.cameras:
            raise ConnectionError("/dev/video0 is used by another program")

    def _follow(self):
        step, self.at = self.config.max_joint_speed_deg_s * (time.monotonic() - self.at), time.monotonic()
        for joint, goal in self.goal.items():
            self.now[joint] += max(-step, min(step, goal - self.now[joint]))

    def get_observation(self):
        self._follow()
        return {f"{j}.pos": v for j, v in self.now.items()}

    def send_action(self, action):
        self._follow()
        self.goal = {j: action[f"{j}.pos"] for j in JOINTS}
        Path(self.config.remote_ip).write_text(json.dumps(action))  # the address is a file in the tests
        return action

    def disconnect(self):
        pass
