"""An arm of hobby servos: it takes positions and reports none. Its device is a file."""

import json
from dataclasses import dataclass
from pathlib import Path

from lerobot.motors.motors_bus import update_device
from lerobot.robots import RobotConfig

JOINTS = ("shoulder_pan", "elbow_flex", "gripper")


@RobotConfig.register_subclass("pwm_arm")
@dataclass(kw_only=True)
class PwmArmConfig(RobotConfig):
    port: str


class PwmBus:
    def __init__(self, port):
        self.port = port

    def _log(self, event):
        update_device(self.port, lambda device: {"log": [*device["log"], event]})

    def disable_torque(self):
        if json.loads(Path(self.port).read_text()).get("deaf"):
            raise ConnectionError("no answer")
        self._log("torque_off")

    def disconnect(self):
        self.disable_torque()


class PwmArm:
    calibration = {}
    is_calibrated = True
    action_features = {f"{j}.pos": float for j in JOINTS}
    observation_features = {}

    def __init__(self, config):
        self.config = config
        self.bus = PwmBus(config.port)

    def connect(self, calibrate=True):
        self.bus._log("torque_on")

    def get_observation(self):
        return {}

    def send_action(self, action):
        update_device(self.config.port, lambda device: {"sent": device["sent"] + 1, "goal": action})
        return action

    def disconnect(self):
        self.bus.disable_torque()
