"""Camera abstractions: frames, bounded buffers and the source interface.

Memory rules for the 8 GB target:
    * Frames are **pull-based** wherever possible; simulation cameras render on
      demand so no background thread holds images.
    * Threaded sources (RealSense) use a :class:`FrameBuffer` with capacity 1-4
      that drops old frames when the consumer is slower than the camera.
    * Frames are plain ``numpy`` arrays with explicit ownership; call
      :meth:`CameraFrame.release` to drop references promptly.
    * Depth is single-channel ``float32`` metres, rendered at the configured
      (lower) depth resolution.
"""

from __future__ import annotations

import abc
import io
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np


class CameraError(Exception):
    """Camera error with a machine-readable ``code``.

    Codes: ``unknown_camera``, ``not_connected``, ``timeout``,
    ``disconnected``, ``unsupported``, ``driver_missing``, ``capture_failed``.
    """

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}


@dataclass
class CameraFrame:
    """One captured RGB-D frame.

    Attributes:
        camera: Camera id that produced the frame.
        ts: Capture timestamp (Unix seconds).
        frame_id: Per-source monotonically increasing frame counter.
        rgb: ``uint8 (H, W, 3)`` RGB image or ``None``.
        depth: ``float32 (H, W)`` metric depth in metres or ``None``.
        width / height: RGB dimensions (depth may have different resolution).
        intrinsics: ``{width, height, fx, fy, cx, cy}`` for the RGB image.
        camera_pose: Optional extrinsics ``{position_m, quaternion_wxyz,
            frame_convention}`` of the camera in world/base frame.
        source_kind: ``simulation`` | ``realsense`` | ...
        extra: Source-specific metadata.
    """

    camera: str
    ts: float = field(default_factory=time.time)
    frame_id: int = 0
    rgb: np.ndarray | None = None
    depth: np.ndarray | None = None
    width: int = 0
    height: int = 0
    intrinsics: dict[str, float] | None = None
    camera_pose: dict[str, Any] | None = None
    source_kind: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def has_rgb(self) -> bool:
        return self.rgb is not None

    @property
    def has_depth(self) -> bool:
        return self.depth is not None

    def view(self) -> dict[str, Any]:
        """Lens and place of the camera, and how far off that place can be (``error_m``)."""
        return {
            "intrinsics": self.intrinsics,
            "camera_pose": self.camera_pose,
            "error_m": float(self.extra.get("placement_error_m", 0.0)),
        }

    def release(self) -> None:
        """Drop pixel buffers so they can be freed immediately."""
        self.rgb = None
        self.depth = None

    def depth_stats(self) -> dict[str, Any] | None:
        """Summary statistics of the depth map (no full copy retained)."""
        if self.depth is None:
            return None
        d = self.depth
        valid = d[np.isfinite(d) & (d > 0)]
        if valid.size == 0:
            return {"valid_fraction": 0.0, "min_m": None, "max_m": None, "median_m": None}
        return {
            "valid_fraction": round(float(valid.size) / float(d.size), 4),
            "min_m": round(float(valid.min()), 4),
            "max_m": round(float(valid.max()), 4),
            "median_m": round(float(np.median(valid)), 4),
        }

    def jpeg_bytes(self, quality: int = 85) -> bytes:
        """Encode the RGB image as JPEG bytes (requires Pillow)."""
        if self.rgb is None:
            raise CameraError("capture_failed", "Frame has no RGB image.")
        from PIL import Image

        buf = io.BytesIO()
        Image.fromarray(self.rgb, mode="RGB").save(buf, format="JPEG", quality=int(quality))
        return buf.getvalue()

    def metadata(self, include_intrinsics: bool = True) -> dict[str, Any]:
        """JSON-serialisable metadata (no pixel data)."""
        meta: dict[str, Any] = {
            "camera": self.camera,
            "frame_id": self.frame_id,
            "ts": self.ts,
            "width": self.width,
            "height": self.height,
            "has_rgb": self.has_rgb,
            "has_depth": self.has_depth,
            "source_kind": self.source_kind,
        }
        if include_intrinsics and self.intrinsics:
            meta["intrinsics"] = self.intrinsics
        if self.camera_pose:
            meta["camera_pose"] = self.camera_pose
        if self.depth is not None:
            meta["depth_resolution"] = [int(self.depth.shape[1]), int(self.depth.shape[0])]
            meta["depth_stats"] = self.depth_stats()
        if self.extra:
            meta["extra"] = self.extra
        return meta


class FrameBuffer:
    """Bounded thread-safe frame queue that drops the oldest frame when full."""

    def __init__(self, maxlen: int = 2):
        if int(maxlen) < 1:
            raise ValueError("FrameBuffer maxlen must be >= 1")
        self._buf: deque[CameraFrame] = deque(maxlen=int(maxlen))
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._dropped = 0
        self._pushed = 0

    def push(self, frame: CameraFrame) -> bool:
        """Insert a frame; returns True if the oldest frame was dropped."""
        dropped = False
        with self._cond:
            if self._buf.maxlen is not None and len(self._buf) >= self._buf.maxlen:
                old = self._buf.popleft()
                old.release()
                self._dropped += 1
                dropped = True
            self._buf.append(frame)
            self._pushed += 1
            self._cond.notify_all()
        return dropped

    def latest(self) -> CameraFrame | None:
        """Most recent frame (not removed) or None."""
        with self._lock:
            return self._buf[-1] if self._buf else None

    def wait_for_frame(self, after_frame_id: int, timeout_s: float = 2.0) -> CameraFrame | None:
        """Wait until a frame newer than ``after_frame_id`` exists, or time out."""
        deadline = time.monotonic() + timeout_s
        with self._cond:
            while True:
                if self._buf and self._buf[-1].frame_id > after_frame_id:
                    return self._buf[-1]
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._cond.wait(remaining)

    def clear(self) -> None:
        with self._lock:
            while self._buf:
                self._buf.popleft().release()

    @property
    def dropped(self) -> int:
        with self._lock:
            return self._dropped

    @property
    def pushed(self) -> int:
        with self._lock:
            return self._pushed

    def __len__(self) -> int:
        with self._lock:
            return len(self._buf)


class CameraSource(abc.ABC):
    """Abstract RGB-D camera source.

    Subclasses must be safe to call from UI and tool threads; slow hardware
    I/O belongs in the source's own worker thread, not in :meth:`capture`.
    """

    camera_id: str = "camera"
    kind: str = "generic"
    supports_depth: bool = False

    @abc.abstractmethod
    def connect(self) -> None:
        """Open the device / prepare rendering resources."""

    @abc.abstractmethod
    def disconnect(self) -> None:
        """Stop background threads and release device resources."""

    @property
    @abc.abstractmethod
    def connected(self) -> bool:
        """Whether the source is ready to capture."""

    @abc.abstractmethod
    def info(self, width: int | None = None, height: int | None = None) -> dict[str, Any]:
        """Camera metadata: id, name, kind, resolution, fps, depth support, intrinsics, pose."""

    @abc.abstractmethod
    def capture(
        self,
        *,
        width: int | None = None,
        height: int | None = None,
        rgb: bool = True,
        depth: bool = False,
        timeout_s: float = 2.0,
    ) -> CameraFrame:
        """Return a fresh :class:`CameraFrame` (raises :class:`CameraError`)."""


def new_frame_id() -> str:
    """Unique id for a saved observation frame."""
    return "f_" + uuid.uuid4().hex[:12]
