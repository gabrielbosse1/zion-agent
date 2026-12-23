import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from lerobot.motors.motors_bus import MotorCalibration, SerialMotorsBus
from lerobot.robots import RobotConfig

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")


@RobotConfig.register_subclass("so101_follower")
@dataclass(kw_only=True)
class SOFollowerConfig(RobotConfig):
    port: str
    disable_torque_on_disconnect: bool = True
    cameras: dict = field(default_factory=dict)
    use_degrees: bool = False


class SOFollower:
    def __init__(self, config):
        self.config = config
        self.calibration_fpath = Path(config.calibration_dir) / f"{config.id}.json"
        self.calibration = {}
        if self.calibration_fpath.is_file():
            saved = json.loads(self.calibration_fpath.read_text())
            self.calibration = {k: MotorCalibration(**v) for k, v in saved.items()}
        body = "degrees" if config.use_degrees else "range_m100_100"
        self.bus = SerialMotorsBus(
            config.port, {**dict.fromkeys(JOINTS, body), "gripper": "range_0_100"}, self.calibration
        )

    @property
    def action_features(self):
        return {f"{m}.pos": float for m in self.bus.motors}

    @property
    def observation_features(self):
        return self.action_features

    @property
    def is_calibrated(self):
        return self.bus.is_calibrated

    def connect(self, calibrate=True):
        self.bus.connect()
        if not self.is_calibrated and calibrate:
            self.calibrate()
        with self.bus.torque_disabled():
            pass

    def calibrate(self):
        if self.calibration:
            answer = input("Press ENTER to use provided calibration file, or type 'c' to run calibration: ")
            if answer.strip().lower() != "c":
                self.bus.disable_torque()
                self.bus.write_calibration(self.calibration)
                return
        self.calibration = self.bus.record_calibration(full_turn_motors=["wrist_roll"])
        self.bus.write_calibration(self.calibration)
        self.calibration_fpath.parent.mkdir(parents=True, exist_ok=True)
        self.calibration_fpath.write_text(json.dumps({k: asdict(v) for k, v in self.calibration.items()}))

    def get_observation(self):
        return {f"{m}.pos": v for m, v in self.bus.read().items()}

    def send_action(self, action):
        self.bus.send({k.removesuffix(".pos"): v for k, v in action.items()})
        return action

    def disconnect(self):
        if not self.bus.is_connected:
            raise ConnectionError("not connected")
        self.bus.disconnect(self.config.disable_torque_on_disconnect)
