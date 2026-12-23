"""Webcams, capture cards and network streams, read with OpenCV and without LeRobot.

One thread per open camera keeps only the newest picture, so a slow reader never gets an old one. The
device opens on the first capture and closes when nobody has read it for a while.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit, urlunsplit

import numpy as np

from .base import CameraError, CameraFrame, CameraSource

VIDEO_CLASS = Path("/sys/class/video4linux")
STABLE_NAMES = (Path("/dev/v4l/by-id"), Path("/dev/v4l/by-path"))
PROBED_INDICES = 6  # where the system has no list of cameras, the first device numbers are tried
_TURNS = {90: 3, 180: 2, 270: 1}  # clockwise degrees to numpy's counterclockwise quarter turns

_ROTATION = {"name": "rotation", "type": "int", "required": False, "default": 0}
_FORMAT = {"name": "pixel_format", "type": "str", "required": False, "default": ""}
_VIEW = {"name": "view", "type": "str", "required": False, "default": ""}
_LOGIN = {"name": "login_variable", "type": "str", "required": False, "default": ""}

#: Camera types of this module and their options, in the form LeRobot describes its own.
VIDEO_TYPES: dict[str, dict[str, Any]] = {
    "usb": {
        "options": [
            {"name": "device", "type": "int | str", "required": True, "default": None},
            _FORMAT,
            _VIEW,
            _ROTATION,
        ],
        "help": "The device is a path such as /dev/video0, or a number. A pixel format such as MJPG lets a USB 2 "
        "camera send larger pictures. For a stereo camera that sends two pictures side by side, such as a ZED, the "
        "view is left or right. Rotation is 0, 90, 180 or 270 degrees.",
    },
    "stream": {
        "options": [{"name": "address", "type": "str", "required": True, "default": None}, _LOGIN, _VIEW, _ROTATION],
        "help": "The address starts with rtsp:// or http://. When the camera wants a login, put user:password in an "
        "environment variable and write the name of the variable here.",
    },
}


def _cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:
        raise CameraError(
            "driver_missing", "OpenCV is not installed. Add the Python package opencv-python-headless and restart."
        ) from exc
    return cv2


def stream_address(options: dict[str, Any]) -> str:
    """The address with the login from the environment, for the driver only: never show or save it.

    Raises:
        CameraError: The address cannot be used, holds a password, or its login is not set.
    """
    address = str(options.get("address") or "").strip()
    parts = urlsplit(address)
    if parts.scheme not in ("rtsp", "rtsps", "http", "https") or not parts.hostname:
        raise CameraError("invalid_options", "The address must look like rtsp://192.0.2.10/stream.")
    if parts.username or parts.password:
        raise CameraError(
            "invalid_options", "Remove the login from the address. Put it in an environment variable and name that."
        )
    variable = str(options.get("login_variable") or "").strip()
    if not variable:
        return address
    user, colon, password = os.environ.get(variable, "").partition(":")
    if not colon:
        raise CameraError("invalid_options", f"The environment variable {variable} must hold user:password.")
    return urlunsplit(parts._replace(netloc=f"{quote(user, safe='')}:{quote(password, safe='')}@{parts.netloc}"))


class VideoCameraSource(CameraSource):
    """One webcam, capture card or network stream.

    Args:
        camera_id: Id used by tools and views.
        camera_type: ``usb`` or ``stream``.
        options: Values for the options in :data:`VIDEO_TYPES`.
        width / height / fps: Mode to ask the device for. 0 keeps its own.
        idle_close_s: Close the device after this long without a capture.
        open_timeout_s: Longest wait for the first picture.
        cv2_module: Stand-in for OpenCV in tests.
    """

    kind = "video"
    supports_depth = False

    def __init__(
        self,
        camera_id: str,
        *,
        camera_type: str,
        options: dict[str, Any],
        width: int = 0,
        height: int = 0,
        fps: float = 0.0,
        idle_close_s: float = 30.0,
        open_timeout_s: float = 20.0,
        cv2_module: Any = None,
    ):
        self.camera_id = camera_id
        self.camera_type = camera_type
        self.options = dict(options)
        self.alias = ""
        self.robot_id = ""
        self._mode = (int(width), int(height), float(fps))
        self._idle_close_s = idle_close_s
        self._open_timeout_s = open_timeout_s
        self._module = cv2_module
        self._news = threading.Condition()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._image: np.ndarray | None = None
        self._taken = 0.0  # monotonic
        self._last_read = 0.0
        self._frame_id = 0
        self._size = (0, 0)
        self._connected = False
        self._error: CameraError | None = None

    # -- device ------------------------------------------------------------------ #

    def _open(self) -> Any:
        """Open the device.

        Raises:
            CameraError: It does not open. The message never holds a login.
        """
        cv2 = self._module or _cv2()
        known = {o["name"] for o in VIDEO_TYPES[self.camera_type]["options"]}
        for name in self.options:
            if name not in known:
                raise CameraError("invalid_options", f"This camera has no option {name}.")
        rotation = self.options.get("rotation") or 0
        if rotation not in (0, *_TURNS):
            raise CameraError("invalid_options", "Rotation must be 0, 90, 180 or 270.")
        if self.options.get("view") not in (None, "", "left", "right"):
            raise CameraError("invalid_options", "The view must be left, right or empty.")
        limits = [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
            int(self._open_timeout_s * 1000),
            cv2.CAP_PROP_READ_TIMEOUT_MSEC,
            5000,
        ]
        if self.camera_type == "stream":
            where = str(self.options.get("address") or "")
            device = cv2.VideoCapture(stream_address(self.options), cv2.CAP_FFMPEG, limits)
        else:
            chosen = self.options.get("device")
            if chosen in (None, ""):
                raise CameraError("invalid_options", "Choose the device, such as /dev/video0.")
            where = str(chosen)
            if where.isdigit():
                device = cv2.VideoCapture(int(where))
            elif sys.platform.startswith("linux"):
                device = cv2.VideoCapture(os.path.realpath(where), cv2.CAP_V4L2)
            else:
                device = cv2.VideoCapture(where)
        if not device.isOpened():
            device.release()
            raise CameraError(
                "not_connected",
                f"{where} did not open. Check that it is connected and that no other program uses it.",
            )
        if self.camera_type == "usb":
            pixels = str(self.options.get("pixel_format") or "")
            if pixels:
                if len(pixels) != 4:
                    device.release()
                    raise CameraError("invalid_options", "A pixel format has four letters, such as MJPG.")
                device.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*pixels.upper()))
            for prop, value in zip((cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS), self._mode):
                if value:
                    device.set(prop, value)  # the device takes its nearest mode
        return device

    def _run(self, stop: threading.Event) -> None:
        """Read until the camera is not needed, is unplugged, or has to stop."""
        device = None
        error: CameraError | None = None
        turns, view = _TURNS.get(self.options.get("rotation") or 0, 0), self.options.get("view")
        try:
            device = self._open()
            while not stop.is_set() and time.monotonic() - self._last_read < self._idle_close_s:
                ok, image = device.read()
                if not ok or image is None:
                    raise CameraError("disconnected", "The camera stopped sending pictures.")
                rgb = np.ascontiguousarray(np.rot90(_as_rgb(image, view), turns))
                with self._news:
                    self._image, self._taken = rgb, time.monotonic()
                    self._frame_id += 1
                    self._size = (rgb.shape[1], rgb.shape[0])
                    self._connected = True
                    self._news.notify_all()
        except CameraError as exc:
            error = exc
        except Exception as exc:
            error = CameraError("disconnected", f"The camera failed: {type(exc).__name__}.")
        finally:
            if device is not None:
                device.release()
            with self._news:
                if self._stop is stop:
                    self._thread, self._image = None, None
                    if error is not None:
                        self._error, self._connected = error, False
                    self._news.notify_all()

    def connect(self) -> None:
        """Read one picture, so a camera that does not work is reported at once."""
        self.capture(timeout_s=self._open_timeout_s).release()

    def disconnect(self) -> None:
        with self._news:
            thread, self._thread = self._thread, None
            self._stop.set()
            self._stop = threading.Event()
            self._image, self._connected = None, False
            self._news.notify_all()
        if thread is not None:
            thread.join(timeout=6.0)  # one read of a stream that hangs takes five seconds

    @property
    def connected(self) -> bool:
        """Whether the last picture arrived. A camera that closed because nobody reads it still counts."""
        return self._connected

    # -- pictures ------------------------------------------------------------------ #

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
            "supports_depth": False,
            "width": self._size[0],
            "height": self._size[1],
            "intrinsics": None,
            "camera_pose": None,
            "last_error": self._error.message if self._error is not None else "",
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
        """Return a picture taken after this call, scaled down to fit without distortion."""
        asked = time.monotonic()
        with self._news:
            self._last_read = asked
            if self._thread is None:
                self._error = None
                self._thread = threading.Thread(
                    target=self._run, args=(self._stop,), name=f"camera-{self.camera_id}", daemon=True
                )
                self._thread.start()
            # Opening takes a second or more. After that a picture has to come in time.
            limit = timeout_s if self._image is not None else max(timeout_s, self._open_timeout_s)
            stop = self._stop
            while self._image is None or self._taken < asked:
                left = asked + limit - time.monotonic()
                if self._stop is not stop:
                    raise CameraError("not_connected", "The camera was closed.")
                if self._thread is None:
                    raise self._error or CameraError("not_connected", "The camera closed. Try again.")
                if left <= 0:
                    raise CameraError("timeout", f"No picture arrived within {limit:g} s.")
                self._news.wait(left)
            image, taken, frame_id = self._image, self._taken, self._frame_id
        size = [int(image.shape[1]), int(image.shape[0])]
        image = _shrink(image, int(width or 0), int(height or 0))
        return CameraFrame(
            camera=self.camera_id,
            ts=time.time() - (time.monotonic() - taken),
            frame_id=frame_id,
            rgb=image if rgb else None,
            depth=None,
            width=image.shape[1],
            height=image.shape[0],
            source_kind=self.kind,
            extra={"type": self.camera_type, "device_size": size},
        )


def _as_rgb(image: np.ndarray, view: str | None = None) -> np.ndarray:
    """OpenCV's blue-green-red, grey or transparent picture as red-green-blue, or one half of a stereo picture."""
    if view:
        half = image.shape[1] // 2
        image = image[:, :half] if view == "left" else image[:, half : 2 * half]
    if image.ndim == 2 or image.shape[2] == 1:
        return np.repeat(image.reshape(*image.shape[:2], 1), 3, axis=2)
    return image[..., 2::-1]


def _shrink(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Scale down to fit ``width`` x ``height``. Never enlarge or stretch."""
    h, w = image.shape[:2]
    scale = min(width / w if width else 1.0, height / h if height else 1.0, 1.0)
    if scale >= 1.0:
        return image
    from PIL import Image

    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return np.asarray(Image.fromarray(image).resize(size, Image.Resampling.BOX))


def _stable_path(device: str) -> str:
    """A name for /dev/videoN that survives replugging, when the system offers one."""
    for folder in STABLE_NAMES:
        for link in sorted(folder.glob("*")):
            if os.path.realpath(link) == device:
                return str(link)
    return device


def find_usb_cameras(cv2_module: Any = None) -> list[dict[str, Any]]:
    """Connected webcams and capture cards as ``{"device", "name", "serial", "detail"}``.

    On Linux no device is opened. RealSense cameras are left to their own driver.

    Raises:
        CameraError: The system has no list of cameras and OpenCV is missing.
    """
    found: list[dict[str, Any]] = []
    if sys.platform.startswith("linux"):
        for entry in sorted(VIDEO_CLASS.glob("video*"), key=lambda p: (len(p.name), p.name)):
            try:
                name = (entry / "name").read_text().strip()
                first = (entry / "index").read_text().strip() == "0"  # the others carry metadata
            except OSError:
                continue
            if not first or "realsense" in name.lower():
                continue
            path = _stable_path(f"/dev/{entry.name}")
            found.append({"device": path, "name": name, "serial": Path(path).name, "detail": f"/dev/{entry.name}"})
        return found
    cv2 = cv2_module or _cv2()
    for index in range(PROBED_INDICES):
        device = cv2.VideoCapture(index)
        if device.isOpened():
            found.append({"device": index, "name": f"Camera {index}", "serial": str(index), "detail": ""})
        device.release()
    return found
