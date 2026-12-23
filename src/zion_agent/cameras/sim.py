"""Simulation camera source backed by MuJoCo offscreen rendering.

Frames come from the same RGB and metric depth renderer used for every
simulation scene; nothing about the scene's objects is injected into camera
metadata.  Capture is pull-based, so no image is held in memory between
requests.
"""

from __future__ import annotations

import threading
import time
from typing import Any

from .base import CameraError, CameraFrame, CameraSource
from .depth_error import DepthError

# Friendly default aliases for the known scene cameras.
_SIM_ALIASES = {"overhead_rgb": "overhead", "wrist_rgb": "wrist"}


def default_sim_alias(camera_name: str) -> str:
    """Default friendly alias for a simulation camera name (arm-aware for dual scenes)."""
    if camera_name in _SIM_ALIASES:
        return _SIM_ALIASES[camera_name]
    if camera_name.endswith("_wrist_rgb"):
        return camera_name[: -len("_wrist_rgb")] + "_wrist"
    return camera_name


class SimCameraSource(CameraSource):
    """RGB-D camera inside a :class:`MuJoCoEngine` scene.

    Args:
        engine: Shared simulation engine.
        camera_name: MuJoCo camera name (e.g. ``overhead_rgb``, ``wrist_rgb``).
        scene: Scene name used in the camera id.
        robot_id: Robot id this camera belongs to.
        width / height / fps: Default capture settings (per-mode preset).
    """

    kind = "simulation"

    def __init__(
        self,
        engine: Any,
        camera_name: str,
        *,
        scene: str,
        robot_id: str,
        width: int = 320,
        height: int = 240,
        fps: float = 8.0,
    ):
        self.engine = engine
        self.camera_name = camera_name
        self.scene = scene
        self.robot_id = robot_id
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self.camera_id = f"sim:{scene}:{camera_name}"
        self.supports_depth = True
        self.alias = _SIM_ALIASES.get(camera_name, camera_name)
        self._connected = False
        self._frame_id = 0
        self._error_frame = 0
        self.depth_error: DepthError | None = None
        self._lock = threading.Lock()
        self._last_error = ""

    def set_depth_error(self, error: DepthError | None) -> None:
        """Start a new episode of simulated depth error, or remove it."""
        with self._lock:
            self.depth_error, self._error_frame = error, 0

    @property
    def connected(self) -> bool:
        return self._connected

    def connect(self) -> None:
        if self.engine is None:
            raise CameraError("not_connected", "Simulation camera has no engine.")
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    def info(self, width: int | None = None, height: int | None = None) -> dict[str, Any]:
        w = int(width or self.width)
        h = int(height or self.height)
        try:
            ci = self.engine.camera_info(self.camera_name, w, h)
        except Exception as exc:
            raise CameraError("capture_failed", f"Simulation camera info failed: {exc}") from exc
        return {
            "camera_id": self.camera_id,
            "name": self.camera_name,
            "display_name": self.alias,
            "alias": self.alias,
            "kind": self.kind,
            "robot_id": self.robot_id,
            "connected": self._connected,
            "supports_depth": True,
            "width": w,
            "height": h,
            "fps": self.fps,
            "intrinsics": {
                "width": w,
                "height": h,
                "fx": ci["fx"],
                "fy": ci["fy"],
                "cx": ci["cx"],
                "cy": ci["cy"],
            },
            "fovy_deg": ci["fovy_deg"],
            "camera_pose": {
                "position_m": ci["position_m"],
                "quaternion_wxyz": ci["quaternion_wxyz"],
                "frame_convention": ci["frame_convention"],
            },
            "frame_convention": "world frame = robot base frame; OpenGL camera axes",
            "note": "Rendered on demand by MuJoCo (CPU/software OpenGL); no pixels cached.",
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
        if not self._connected:
            raise CameraError("not_connected", f"Simulation camera {self.camera_id} is not connected.")
        w = int(width or self.width)
        h = int(height or self.height)
        want_depth = bool(depth and self.supports_depth)
        info = self.info(w, h)
        t0 = time.perf_counter()
        try:
            rgb_arr, depth_arr = self.engine.render(self.camera_name, width=w, height=h, depth=want_depth)
        except Exception as exc:
            self._last_error = str(exc)
            raise CameraError("capture_failed", f"Simulation render failed: {exc}") from exc
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        with self._lock:
            self._frame_id += 1
            fid = self._frame_id
            if want_depth and self.depth_error is not None:
                depth_arr = self.depth_error.apply(depth_arr, self.camera_name, self._error_frame)
                self._error_frame += 1
        return CameraFrame(
            camera=self.camera_id,
            ts=time.time(),
            frame_id=fid,
            rgb=rgb_arr if rgb else None,
            depth=depth_arr if want_depth else None,
            width=w,
            height=h,
            intrinsics=info["intrinsics"],
            camera_pose=info["camera_pose"],
            source_kind=self.kind,
            extra={
                "camera_name": self.camera_name,
                "render_ms": round(elapsed_ms, 2),
                "sim_generation": getattr(self.engine, "generation", None),
                "sim_scene": self.scene,
            },
        )
