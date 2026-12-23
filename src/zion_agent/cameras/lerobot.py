"""Cameras read through LeRobot: webcams and capture cards, network (ZMQ) cameras and plugins.

The device belongs to the LeRobot worker. It opens on the first capture and closes again when nobody
has read it for a while, so many cameras can be configured without all of them using USB bandwidth.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from ..lerobot_bridge.client import LeRobotWorker, WorkerError
from .base import CameraError, CameraFrame, CameraSource
from .placement import fit_to_size


class LeRobotCameraSource(CameraSource):
    """One camera of any LeRobot type.

    Args:
        camera_id: Id used by tools and views.
        camera_type: LeRobot type, such as ``opencv`` or ``zmq``.
        options: LeRobot's options for that type, such as ``index_or_path``.
        worker: The LeRobot process.
        idle_close_s: Close the device after this long without a capture.
        open_timeout_s: Time allowed for a capture that has to open the device first.
    """

    kind = "lerobot"

    def __init__(
        self,
        camera_id: str,
        *,
        camera_type: str,
        options: dict[str, Any],
        worker: LeRobotWorker,
        idle_close_s: float = 30.0,
        open_timeout_s: float = 20.0,
    ):
        self.camera_id = camera_id
        self.camera_type = camera_type
        self.options = dict(options)
        self.alias = ""
        self.robot_id = ""
        self.supports_depth = bool(options.get("use_depth"))
        self._worker = worker
        self._idle_close_s = idle_close_s
        self._open_timeout_s = open_timeout_s
        self._connected = False
        self._last_error = ""
        self._size = (0, 0)
        self._lens: dict[str, float] | None = None
        self._frame_id = 0

    def connect(self) -> None:
        """Read one frame, so a camera that does not work is reported at once."""
        self.capture(timeout_s=self._open_timeout_s).release()

    def disconnect(self) -> None:
        self._connected = False
        try:
            self._worker.call("camera_close", key=self.camera_id, start=False)
        except WorkerError:
            pass  # the process is gone, and the camera with it

    @property
    def connected(self) -> bool:
        """Whether the last capture worked."""
        return self._connected

    def info(self, width: int | None = None, height: int | None = None) -> dict[str, Any]:
        return {
            "camera_id": self.camera_id,
            "name": self.alias or self.camera_id,
            "alias": self.alias,
            "display_name": self.alias or self.camera_id,
            "kind": self.kind,
            "type": self.camera_type,
            "robot_id": self.robot_id,
            "connected": self._connected,
            "supports_depth": self.supports_depth,
            "width": self._size[0],
            "height": self._size[1],
            "intrinsics": self._lens,
            "camera_pose": None,
            "last_error": self._last_error,
        }

    def capture(
        self,
        *,
        width: int | None = None,
        height: int | None = None,
        rgb: bool = True,
        depth: bool = False,
        timeout_s: float = 2.0,
    ) -> CameraFrame:
        """Return the next frame, scaled down to fit ``width`` x ``height`` without distortion."""
        try:
            reply = self._worker.call(
                "camera_read",
                # The first read also opens the device, which takes a second or more.
                timeout_s=max(timeout_s, self._open_timeout_s),
                key=self.camera_id,
                camera_type=self.camera_type,
                options=self.options,
                width=int(width or 0),
                height=int(height or 0),
                depth=bool(depth and self.supports_depth),
                wait_ms=int(timeout_s * 1000),
                idle_close_s=self._idle_close_s,
            )
        except WorkerError as exc:
            self._connected, self._last_error = False, exc.message
            raise CameraError(exc.code, exc.message) from exc
        self._connected, self._last_error = True, ""
        self._frame_id += 1
        image: np.ndarray = reply["rgb"]
        self._size = (image.shape[1], image.shape[0])
        lens = reply.get("lens")
        self._lens = fit_to_size({"intrinsics": lens}, *self._size) if lens else None
        distance = reply.get("depth")
        return CameraFrame(
            camera=self.camera_id,
            ts=time.time() - float(reply["age_s"]),
            frame_id=self._frame_id,
            rgb=image if rgb else None,
            depth=None if distance is None else distance.astype(np.float32) * np.float32(reply["depth_unit_m"]),
            width=image.shape[1],
            height=image.shape[0],
            intrinsics=self._lens,
            source_kind=self.kind,
            extra={"type": self.camera_type, "device_size": reply["device_size"]},
        )
