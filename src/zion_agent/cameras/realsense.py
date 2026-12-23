"""Intel RealSense camera discovery and RGB-D capture (pyrealsense2, optional).

Design notes for the 8 GB CPU-only target:
    * ``pyrealsense2`` and the hardware are optional; importing this module
      never imports pyrealsense2 and never opens a device.
    * ``discover_realsense`` enumerates devices through a context and returns
      plain dicts; failures yield an empty list plus an error string.
    * ``RealSenseCameraSource`` negotiates the closest **device-advertised**
      stream profiles for the requested resolution/FPS.  On USB 2.0 the device
      advertises limited modes (typically depth 640x480 or 480x270 at 15-30 fps
      and colour 640x480 at 30 fps); selecting only advertised profiles means
      USB 2.0 bandwidth limits are respected automatically.  Prefer USB 3.0.
    * Frames arrive in a background daemon thread and are placed in a bounded
      :class:`FrameBuffer`; old frames are dropped when the consumer lags.
      Depth is converted to metres (float32) immediately.
    * The depth sensor sits beside the colour sensor and sees another part of the
      scene. Depth is aligned to the colour picture, so one pixel is one point in both.
    * A device that is unplugged is opened again by the next capture.

Status: unit-tested with a fake ``pyrealsense2`` module and with the software
device of the real library; **not tested on a physical RealSense device** (none
attached to the development machine).
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

import numpy as np

from .base import CameraError, CameraFrame, CameraSource, FrameBuffer

logger = logging.getLogger(__name__)

# Formats accepted per stream, in order of preference.
DEPTH_FORMATS = ("Z16",)
COLOR_FORMATS = ("RGB8", "BGR8")

USB_BANDWIDTH_NOTES = {
    "2.0": "USB 2.0: choose depth <= 640x480 @ 15-30 fps and colour <= 640x480 @ 30 fps; high modes need USB 3.",
    "3.0": "USB 3.x: full profile set available.",
}


def _enum_name(value: Any) -> str:
    """Return the trailing enum name of a pyrealsense2 enum, e.g. ``RS2_STREAM_DEPTH -> DEPTH``."""
    text = str(value)
    if "." in text:
        text = text.split(".")[-1]
    if text.startswith("RS2_STREAM_"):
        text = text[len("RS2_STREAM_") :]
    if text.startswith("RS2_FORMAT_"):
        text = text[len("RS2_FORMAT_") :]
    return text.upper()


def _import_rs(rs_module: Any = None) -> Any:
    if rs_module is not None:
        return rs_module
    try:
        import pyrealsense2 as rs  # type: ignore
    except Exception as exc:
        raise CameraError(
            "driver_missing",
            f"pyrealsense2 is not installed ({exc}). Install with: pip install pyrealsense2",
        ) from exc
    return rs


def select_stream_profile(
    profiles: Any,
    stream: str,
    width: int,
    height: int,
    fps: float,
    formats: tuple[str, ...] = COLOR_FORMATS,
) -> Any | None:
    """Pick the best advertised video stream profile for a request.

    Scoring prefers (1) resolution closest to the request, (2) not exceeding
    the requested resolution, (3) frame rate closest to the request, (4) not
    exceeding the requested frame rate, (5) format preference order.

    Args:
        profiles: Iterable of pyrealsense2 stream profiles (or test doubles
            implementing ``stream_type()``, ``format()``, ``fps()`` and
            ``as_video_stream_profile().width()/height()``).
        stream: ``"depth"`` or ``"color"``.
        width / height: Requested resolution.
        fps: Requested frame rate.
        formats: Accepted formats in preference order.

    Returns:
        The selected profile or ``None`` when no advertised profile matches.
    """
    want_stream = stream.upper()
    best: tuple[Any, Any] | None = None
    for p in profiles:
        try:
            if _enum_name(p.stream_type()) != want_stream:
                continue
            fmt_name = _enum_name(p.format())
            if fmt_name not in formats:
                continue
            vp = p.as_video_stream_profile()
            w, h = int(vp.width()), int(vp.height())
            f = float(p.fps())
        except Exception:  # ignore exotic profile types (motion, metadata, ...)
            continue
        fmt_rank = formats.index(fmt_name)
        score = (
            1 if (w > width or h > height) else 0,
            abs(w - width) + abs(h - height),
            1 if f > fps + 1e-6 else 0,
            abs(f - fps),
            fmt_rank,
        )
        if best is None or score < best[0]:
            best = (score, p)
    return best[1] if best else None


def discover_realsense(rs_module: Any = None) -> tuple[list[dict[str, Any]], str]:
    """Enumerate connected RealSense devices.

    Returns:
        ``(devices, error)`` where ``devices`` is a list of metadata dicts and
        ``error`` is an empty string on success or a readable reason otherwise
        (missing driver, no device, runtime failure).  Never raises.
    """
    try:
        rs = _import_rs(rs_module)
        ctx = rs.context()
        devices = ctx.query_devices()
        out: list[dict[str, Any]] = []
        for dev in devices:

            def _get(key: Any) -> str:
                try:
                    return str(dev.get_info(key))  # noqa: B023
                except Exception:
                    return ""

            name = _get(getattr(rs.camera_info, "name", None))
            serial = _get(getattr(rs.camera_info, "serial_number", None))
            usb = _get(getattr(rs.camera_info, "usb_type_descriptor", None))
            sensors: list[str] = []
            try:
                sensors = [s.get_info(rs.camera_info.name) for s in dev.query_sensors()]
            except Exception:
                pass
            out.append(
                {
                    "camera_id": f"realsense:{serial or len(out)}",
                    "name": name or "Intel RealSense",
                    "serial": serial,
                    "usb_type": usb,
                    "physical_port": _get(getattr(rs.camera_info, "physical_port", None)),
                    "firmware_version": _get(getattr(rs.camera_info, "firmware_version", None)),
                    "product_line": _get(getattr(rs.camera_info, "product_line", None)),
                    "sensors": sensors,
                    "kind": "realsense",
                }
            )
        if not out:
            return [], "No Intel RealSense device detected."
        return out, ""
    except CameraError as exc:
        return [], exc.message
    except Exception as exc:  # library/runtime failure
        return [], f"RealSense discovery failed: {exc}"


class RealSenseCameraSource(CameraSource):
    """RGB-D source for one Intel RealSense device.

    Args:
        camera_id: Id (``realsense:<serial>`` by convention).
        serial: Device serial number; ``None`` selects the first device.
        width / height / fps: Requested colour stream settings.
        depth: Also stream depth.
        depth_width / depth_height / depth_fps: Requested depth stream settings
            (defaults to the colour request).
        queue_size: Bound of the frame buffer.
        rs_module: Optional injected pyrealsense2 module (tests).
    """

    kind = "realsense"

    def __init__(
        self,
        camera_id: str = "realsense:0",
        *,
        serial: str | None = None,
        width: int = 640,
        height: int = 480,
        fps: float = 15.0,
        depth: bool = True,
        depth_width: int | None = None,
        depth_height: int | None = None,
        depth_fps: float | None = None,
        queue_size: int = 2,
        rs_module: Any = None,
    ):
        self.camera_id = camera_id
        self.serial = serial
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self.want_depth = bool(depth)
        self.supports_depth = self.want_depth
        self.depth_width = int(depth_width or width)
        self.depth_height = int(depth_height or height)
        self.depth_fps = float(depth_fps or fps)
        self._rs_module = rs_module
        self._buffer = FrameBuffer(maxlen=queue_size)
        self._rs: Any = None
        self._pipeline: Any = None
        self._thread: threading.Thread | None = None
        self._stop_evt = threading.Event()
        self._connected = False
        self._life = threading.RLock()  # held while the device opens or closes
        self._wanted = False  # between connect() and disconnect(), also while the device is unplugged
        self._frame_id = 0
        self._last_error = ""
        self._consecutive_errors = 0
        self._depth_scale = 0.001
        self._color_intrinsics: dict[str, float] | None = None
        self._depth_intrinsics: dict[str, float] | None = None
        self._device_info: dict[str, Any] = {}
        self._color_format = "RGB8"
        self._negotiated: dict[str, Any] = {}

    # -- lifecycle ---------------------------------------------------------- #

    @property
    def connected(self) -> bool:
        return self._connected

    def connect(self) -> None:
        """Open the device with the best advertised profiles and start streaming."""
        with self._life:
            self._close()
            self._open()
            self._wanted = True

    def _open(self) -> None:
        rs = _import_rs(self._rs_module)
        self._rs = rs
        try:
            ctx = rs.context()
            devices = list(ctx.query_devices())
        except Exception as exc:
            raise CameraError("not_connected", f"RealSense context failed: {exc}") from exc
        device = None
        for d in devices:
            try:
                serial = d.get_info(rs.camera_info.serial_number)
            except Exception:
                serial = ""
            if self.serial is None or serial == self.serial:
                device = d
                break
        if device is None:
            raise CameraError("not_connected", f"No RealSense device found (serial={self.serial!r}).")
        try:
            self.serial = str(device.get_info(rs.camera_info.serial_number))
            self._device_info = {
                "serial": self.serial,
                "name": str(device.get_info(rs.camera_info.name)),
                "usb_type": str(device.get_info(rs.camera_info.usb_type_descriptor))
                if hasattr(rs.camera_info, "usb_type_descriptor")
                else "",
                "firmware_version": str(device.get_info(rs.camera_info.firmware_version)),
            }
        except Exception:
            self._device_info = {"serial": self.serial or ""}
        config = rs.config()
        config.enable_device(self.serial)
        self._negotiated = {}
        chosen_color = self._choose_stream(rs, device, "color", self.width, self.height, self.fps, COLOR_FORMATS)
        chosen_depth = None
        if self.want_depth:
            chosen_depth = self._choose_stream(
                rs, device, "depth", self.depth_width, self.depth_height, self.depth_fps, DEPTH_FORMATS
            )
        if chosen_color is None:
            raise CameraError("unsupported", "RealSense device advertises no usable colour stream profile.")
        self._color_intrinsics = self._depth_intrinsics = None
        try:
            self._enable(config, chosen_color["profile"])
            self._color_format = chosen_color["format"]
            self._negotiated["color"] = {
                "width": chosen_color["width"],
                "height": chosen_color["height"],
                "fps": chosen_color["fps"],
                "format": self._color_format,
            }
            if chosen_depth is not None:
                self._enable(config, chosen_depth["profile"])
                self._negotiated["depth"] = {
                    "width": chosen_depth["width"],
                    "height": chosen_depth["height"],
                    "fps": chosen_depth["fps"],
                    "format": chosen_depth["format"],
                }
            self._pipeline = rs.pipeline(ctx)
            profile = self._pipeline.start(config)
            self._extract_active_profile(profile)
        except Exception as exc:
            self._pipeline = None
            raise CameraError("not_connected", f"Failed to start RealSense pipeline: {exc}") from exc
        self.supports_depth = chosen_depth is not None
        self._stop_evt = threading.Event()
        self._connected = True
        self._consecutive_errors = 0
        self._last_error = ""
        self._thread = threading.Thread(
            target=self._capture_loop,
            args=(self._pipeline, self._stop_evt, rs.align(rs.stream.color) if chosen_depth else None),
            name=f"realsense-{self.serial}",
            daemon=True,
        )
        self._thread.start()

    @staticmethod
    def _enable(config: Any, profile: Any) -> None:
        video = profile.as_video_stream_profile()
        config.enable_stream(
            profile.stream_type(),
            profile.stream_index(),
            int(video.width()),
            int(video.height()),
            profile.format(),
            int(profile.fps()),
        )

    def _choose_stream(
        self, rs: Any, device: Any, stream: str, width: int, height: int, fps: float, formats: tuple[str, ...]
    ) -> dict[str, Any] | None:
        for sensor in device.query_sensors():
            try:
                profiles = sensor.get_stream_profiles()
            except Exception:
                continue
            profile = select_stream_profile(profiles, stream, width, height, fps, formats)
            if profile is not None:
                vp = profile.as_video_stream_profile()
                return {
                    "profile": profile,
                    "width": int(vp.width()),
                    "height": int(vp.height()),
                    "fps": float(profile.fps()),
                    "format": _enum_name(profile.format()),
                }
        return None

    def _extract_active_profile(self, profile: Any) -> None:
        """Read negotiated intrinsics and depth scale from the active pipeline profile."""
        try:
            depth_sensor = profile.get_device().first_depth_sensor()
            self._depth_scale = float(depth_sensor.get_depth_scale())
        except Exception:
            self._depth_scale = 0.001
        try:
            for s in profile.get_streams():
                sname = _enum_name(s.stream_type())
                intr = s.as_video_stream_profile().intrinsics
                d = {
                    "width": int(intr.width),
                    "height": int(intr.height),
                    "fx": float(intr.fx),
                    "fy": float(intr.fy),
                    "cx": float(intr.ppx),
                    "cy": float(intr.ppy),
                }
                if sname == "COLOR":
                    self._color_intrinsics = d
                elif sname == "DEPTH":
                    self._depth_intrinsics = d
        except Exception:
            pass

    def _capture_loop(self, pipeline: Any, stop: threading.Event, align: Any) -> None:
        rs = self._rs
        try:
            color_sensor = (
                pipeline.get_active_profile().get_device().first_color_sensor()
                if hasattr(pipeline, "get_active_profile")
                else None
            )
            if color_sensor is not None and hasattr(color_sensor, "set_option") and hasattr(rs, "option"):
                try:
                    color_sensor.set_option(rs.option.global_time_enabled, 0)
                except Exception:
                    pass
        except Exception:
            pass
        while not stop.is_set():
            try:
                frames = pipeline.wait_for_frames(1000)
                if frames is None:
                    continue
                if align is not None and frames.get_color_frame() and frames.get_depth_frame():
                    frames = align.process(frames)
                    depth_frame = frames.get_depth_frame()
                else:
                    depth_frame = None  # without its colour picture, depth cannot be lined up
                color_frame = frames.get_color_frame()
                rgb = None
                if color_frame:
                    data = np.asanyarray(color_frame.get_data())
                    rgb = np.ascontiguousarray(
                        data[..., ::-1] if self._color_format == "BGR8" else data, dtype=np.uint8
                    ).copy()
                depth = None
                if depth_frame:
                    raw = np.asanyarray(depth_frame.get_data())
                    depth = (raw.astype(np.float32) * np.float32(self._depth_scale)).copy()
                if rgb is None and depth is None:
                    continue
                self._frame_id += 1
                frame = CameraFrame(
                    camera=self.camera_id,
                    ts=time.time(),
                    frame_id=self._frame_id,
                    rgb=rgb,
                    depth=depth,
                    width=int(rgb.shape[1]) if rgb is not None else int(depth.shape[1]),
                    height=int(rgb.shape[0]) if rgb is not None else int(depth.shape[0]),
                    intrinsics=dict(self._color_intrinsics) if self._color_intrinsics else None,
                    camera_pose=None,
                    source_kind=self.kind,
                    extra={"depth_scale_m": self._depth_scale, "usb_type": self._device_info.get("usb_type", "")},
                )
                self._buffer.push(frame)
                self._consecutive_errors = 0
            except Exception as exc:
                if stop.is_set():
                    break
                self._consecutive_errors += 1
                self._last_error = str(exc)
                if self._consecutive_errors >= 3:
                    logger.error("RealSense stream failed repeatedly (%s); marking disconnected.", exc)
                    self._connected = False
                    break
                time.sleep(0.05)

    def disconnect(self) -> None:
        """Stop streaming, close the pipeline and release buffered frames."""
        with self._life:
            self._wanted = False
            self._close()

    def _close(self) -> None:
        self._connected = False
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._pipeline is not None:
            try:
                self._pipeline.stop()
            except Exception:  # pragma: no cover - device may already be gone
                pass
            self._pipeline = None
        self._buffer.clear()

    # -- metadata & capture ------------------------------------------------- #

    def info(self, width: int | None = None, height: int | None = None) -> dict[str, Any]:
        # The lens is known once the device is open. Until then it is better to say nothing than to guess.
        intr = dict(self._color_intrinsics) if self._color_intrinsics else None
        usb = self._device_info.get("usb_type", "")
        usb_key = (
            usb
            if usb in USB_BANDWIDTH_NOTES
            else ("2.0" if usb.startswith("2") else "3.0" if usb.startswith("3") else "")
        )
        return {
            "camera_id": self.camera_id,
            "name": self._device_info.get("name", "Intel RealSense"),
            "display_name": f"RealSense {self._device_info.get('serial', self.serial or '')}".strip(),
            "alias": "",
            "kind": self.kind,
            "robot_id": "",
            "connected": self._connected,
            "supports_depth": self.supports_depth,
            "width": self._negotiated.get("color", {}).get("width", self.width),
            "height": self._negotiated.get("color", {}).get("height", self.height),
            "fps": self._negotiated.get("color", {}).get("fps", self.fps),
            "intrinsics": intr,
            "depth_intrinsics": self._depth_intrinsics,
            "depth_scale_m": self._depth_scale,
            "serial": self._device_info.get("serial", self.serial or ""),
            "usb_type": usb,
            "firmware": self._device_info.get("firmware_version", ""),
            "negotiated_streams": dict(self._negotiated),
            "bandwidth_note": USB_BANDWIDTH_NOTES.get(usb_key, "Check USB link speed; USB 3.x is preferred."),
            "buffer_dropped": self._buffer.dropped,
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
        """Return a picture that arrived after this call. Opens the device again after it was unplugged."""
        if not self._connected:
            with self._life:
                if not self._wanted:
                    raise CameraError("disconnected", f"{self.camera_id} is not streaming. {self._last_error}".strip())
                if not self._connected:  # another capture may have opened it meanwhile
                    self._close()
                    self._open()
                    timeout_s = max(timeout_s, 5.0)  # the first picture takes a second or more
        need_depth = bool(depth and self.supports_depth)
        deadline = time.monotonic() + max(0.05, timeout_s)
        seen = self._frame_id
        while True:
            latest = self._buffer.wait_for_frame(seen, max(0.01, deadline - time.monotonic()))
            if latest is None and not self._connected:
                raise CameraError("disconnected", f"{self.camera_id} disconnected. {self._last_error}".strip())
            if latest is None:
                what = "frame with depth" if need_depth and self._frame_id > seen else "frame"
                raise CameraError("timeout", f"No {what} from {self.camera_id} within {timeout_s:g} s.")
            out = self._copy(latest, rgb, need_depth)
            # Incomplete when the depth is missing, or when newer frames pushed this one out of the buffer.
            if (out.has_rgb or not rgb) and (out.has_depth or not need_depth):
                return out
            seen = latest.frame_id

    def _copy(self, latest: CameraFrame, rgb: bool, need_depth: bool) -> CameraFrame:
        # Return a shallow copy with the requested pixel views so callers can
        # release their frame without affecting the buffer's reference.
        return CameraFrame(
            camera=self.camera_id,
            ts=latest.ts,
            frame_id=latest.frame_id,
            rgb=latest.rgb if rgb else None,
            depth=latest.depth if need_depth else None,
            width=latest.width,
            height=latest.height,
            intrinsics=latest.intrinsics,
            camera_pose=latest.camera_pose,
            source_kind=latest.source_kind,
            extra=dict(latest.extra),
        )
