"""Follows LeRobot 0.7: calibration in the motors, prompts through input() and enter_pressed()."""

import fcntl
import json
import os
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace

from lerobot.utils.utils import enter_pressed, move_cursor_up


@dataclass
class MotorCalibration:
    id: int
    drive_mode: int
    homing_offset: int
    range_min: int
    range_max: int


def update_device(path, change):
    """Change the device file. The test and the worker both write it, so it is locked and never half written."""
    with open(f"{path}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        device = json.loads(Path(path).read_text())
        new = Path(f"{path}.new")
        new.write_text(json.dumps({**device, **change(device)}))
        os.replace(new, path)


class SerialMotorsBus:
    def __init__(self, port, motors, calibration):
        self.port, self.calibration, self.is_connected = Path(port), calibration, False
        self.motors = {m: SimpleNamespace(model="sts3215", norm_mode=mode) for m, mode in motors.items()}

    def resolution(self, model):
        return 4096

    def _device(self):
        return json.loads(self.port.read_text())

    def _write(self, **values):
        update_device(self.port, lambda device: values)

    def _log(self, event):
        update_device(self.port, lambda device: {"log": [*device["log"], event]})

    def connect(self):
        self._device()
        self.is_connected = True
        self._log("open")

    def disconnect(self, disable_torque=True):
        if self.is_connected:
            if disable_torque:
                self.disable_torque()
            self.is_connected = False
            self._log("close")

    @property
    def is_calibrated(self):
        if not self.is_connected:
            raise ConnectionError("not connected")
        return self._device()["calibration"] == {k: asdict(v) for k, v in self.calibration.items()}

    def write_calibration(self, calibration):
        self.calibration = calibration
        self._write(calibration={k: asdict(v) for k, v in calibration.items()})

    def disable_torque(self):
        self._log("torque_off")

    @contextmanager
    def torque_disabled(self):
        self.disable_torque()
        yield
        self._log("torque_on")

    def read(self):
        raw = self._device()["raw"]
        out = {}
        for m, motor in self.motors.items():
            c = self.calibration[m]
            if motor.norm_mode == "degrees":
                out[m] = (raw[m] - (c.range_min + c.range_max) / 2) * 360 / 4095
            else:
                out[m] = (raw[m] - c.range_min) / (c.range_max - c.range_min) * 100
        return out

    def send(self, goal):
        raw = self._device()["raw"]
        for m, value in goal.items():
            c = self.calibration[m]
            if self.motors[m].norm_mode == "degrees":
                raw[m] = value * 4095 / 360 + (c.range_min + c.range_max) / 2
            else:
                raw[m] = c.range_min + value / 100 * (c.range_max - c.range_min)
        self._write(raw=raw, sent=self._device()["sent"] + 1)

    def record_calibration(self, full_turn_motors=()):
        self.disable_torque()
        input("Move the joints to the middle of their range of motion and press ENTER....")
        print("Move all joints sequentially through their entire ranges of motion.\nRecording positions.")
        lo, hi = dict(self._device()["raw"]), dict(self._device()["raw"])
        while True:
            now = self._device()["raw"]
            lo = {m: min(lo[m], now[m]) for m in now}
            hi = {m: max(hi[m], now[m]) for m in now}
            print("\n-------------------------------------------")
            print(f"{'NAME':<15} | {'MIN':>6} | {'POS':>6} | {'MAX':>6}")
            for m in now:
                print(f"{m:<15} | {lo[m]:>6} | {now[m]:>6} | {hi[m]:>6}")
            if enter_pressed():
                break
            move_cursor_up(len(now) + 3)
            time.sleep(0.01)
        if any(lo[m] == hi[m] for m in lo if m not in full_turn_motors):
            raise ValueError("Some motors have the same min and max values")
        for m in full_turn_motors:
            lo[m], hi[m] = 0, 4095
        return {m: MotorCalibration(i, 0, 0, lo[m], hi[m]) for i, m in enumerate(lo, start=1)}
