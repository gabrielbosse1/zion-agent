"""Webcams that are files: ``{"color": [r, g, b], "log": []}``. A missing file is an unplugged camera."""

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lerobot.cameras import CameraConfig


@dataclass(kw_only=True)
class OpenCVCameraConfig(CameraConfig):
    index_or_path: str
    color_mode: str = "bgr"
    rotation: int = 0


CameraConfig._choices["opencv"] = OpenCVCameraConfig


class Camera:
    @staticmethod
    def find_cameras():
        """LeRobot's base class returns nothing, and every camera module imports it."""


class OpenCVCamera(Camera):
    def __init__(self, config):
        self.config, self.path = config, Path(config.index_or_path)

    def _log(self, event):
        device = json.loads(self.path.read_text())
        new = Path(f"{self.path}.new")  # replaced whole, because the test reads it at the same time
        new.write_text(json.dumps({**device, "log": [*device["log"], event]}))
        os.replace(new, self.path)

    def connect(self):
        self._log("open")

    def disconnect(self):
        self._log("close")

    def async_read(self, timeout_ms=200):
        color = json.loads(self.path.read_text())["color"]
        if self.config.color_mode == "bgr":
            color = color[::-1]
        self.latest_timestamp = time.perf_counter()
        return np.full((480, 640, 3), color, dtype=np.uint8)

    @staticmethod
    def find_cameras():
        return [{"name": "Webcam", "type": "OpenCV", "id": "/dev/video77", "default_stream_profile": {"width": 640}}]
