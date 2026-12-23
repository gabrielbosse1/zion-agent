"""Simulation camera source backed by MuJoCo offscreen rendering.

Frames come from the same RGB and metric depth renderer used for every
simulation scene; nothing about the scene's objects is injected into camera
metadata.  Capture is pull-based, so no image is held in memory between
requests.

A plain simulated camera is better than any real one: it always has depth and
knows its exact place. :class:`CameraVariation` takes that away.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..rng import generator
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


@dataclass(frozen=True)
class CameraVariation:
    """How one simulated camera differs from the one in the scene file.

    Attributes:
        depth: False for a camera that only gives colour.
        place_known: False for a camera nobody measured. It reports no pose, and without depth no lens
            either, as an ordinary USB camera. A place that the person set still counts.
        shift_m: Moves the camera along its own axes: right, up, back.
        turn_deg: Turns it about the same axes. The camera reports its new place.
        place_error_m: How far the reported place is from the true one, as after an imperfect calibration.
        seed: Chooses the direction of that error.
    """

    depth: bool = True
    place_known: bool = True
    shift_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    turn_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    place_error_m: float = 0.0
    seed: int = 0

    def __post_init__(self) -> None:
        if len(self.shift_m) != 3 or len(self.turn_deg) != 3 or self.place_error_m < 0:
            raise ValueError(f"Invalid camera variation: {self}")

    def reported_position(self, position: list[float], camera: str) -> list[float]:
        """The position that the camera claims to have."""
        if not self.place_error_m:
            return position
        way = generator(self.seed, "camera_place", camera).normal(size=3)
        return [float(v) for v in np.asarray(position) + way * self.place_error_m / np.linalg.norm(way)]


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
        self.alias = _SIM_ALIASES.get(camera_name, camera_name)
        self._connected = False
        self._frame_id = 0
        self._error_frame = 0
        self.depth_error: DepthError | None = None
        self.variation = CameraVariation()
        self._lock = threading.Lock()
        self._last_error = ""

    def set_depth_error(self, error: DepthError | None) -> None:
        """Start a new episode of simulated depth error, or remove it."""
        with self._lock:
            self.depth_error, self._error_frame = error, 0

    def set_variation(self, variation: CameraVariation | None) -> None:
        """Replace the variation of this camera. None gives back the camera of the scene file."""
        chosen = variation or CameraVariation()
        self.engine.move_camera(self.camera_name, chosen.shift_m, chosen.turn_deg)
        self.variation = chosen

    @property
    def supports_depth(self) -> bool:  # type: ignore[override]
        return self.variation.depth

    def _size(self, width: int | None, height: int | None) -> tuple[int, int]:
        """The size to render. Like a real camera, one that cannot give a size gives a smaller picture."""
        w, h = int(width or self.width), int(height or self.height)
        screen = self.engine.model.vis.global_
        scale = min(1.0, screen.offwidth / w, screen.offheight / h)
        return max(1, int(w * scale)), max(1, int(h * scale))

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
        w, h = self._size(width, height)
        varied = self.variation
        try:
            ci = self.engine.camera_info(self.camera_name, w, h)
        except Exception as exc:
            raise CameraError("capture_failed", f"Simulation camera info failed: {exc}") from exc
        out = {
            "camera_id": self.camera_id,
            "name": self.camera_name,
            "display_name": self.alias,
            "alias": self.alias,
            "kind": self.kind,
            "robot_id": self.robot_id,
            "connected": self._connected,
            "supports_depth": self.supports_depth,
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
                "position_m": varied.reported_position(ci["position_m"], self.camera_name),
                "quaternion_wxyz": ci["quaternion_wxyz"],
                "frame_convention": ci["frame_convention"],
            },
            "frame_convention": "world frame = robot base frame; OpenGL camera axes",
            "note": "Rendered on demand by MuJoCo (CPU/software OpenGL); no pixels cached.",
        }
        if varied.place_error_m:
            out["placement_error_m"] = varied.place_error_m
        if not varied.place_known:
            out["camera_pose"] = None
            if not varied.depth:
                out["intrinsics"] = None
                del out["fovy_deg"]
        return out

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
        w, h = self._size(width, height)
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
                **({"placement_error_m": self.variation.place_error_m} if self.variation.place_error_m else {}),
                "camera_name": self.camera_name,
                "render_ms": round(elapsed_ms, 2),
                "sim_generation": getattr(self.engine, "generation", None),
                "sim_scene": self.scene,
            },
        )
