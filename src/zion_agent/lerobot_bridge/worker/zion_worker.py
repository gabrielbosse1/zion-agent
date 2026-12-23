"""LeRobot side of the bridge. Started by :mod:`zion_agent.lerobot_bridge.client`, never imported by it.

Runs in LeRobot's environment, where ``zion_agent`` is not installed. The first line on standard input
is the connection key; the first line on standard output is the port. When standard input closes, the
application is gone: every robot is disconnected and the process ends.

Safety: LeRobot's ``connect()`` turns torque on even when it skipped calibration. So calibration is
checked first, and an uncalibrated robot is refused before any motor is enabled.
"""

from __future__ import annotations

import builtins
import contextlib
import dataclasses
import importlib
import json
import os
import pkgutil
import re
import shutil
import sys
import tempfile
import threading
import time
import traceback
from multiprocessing.connection import Listener
from pathlib import Path
from typing import Any, Callable

import zion_dataset
import zion_policy
import zion_robocasa
import zion_wire

_TABLE_ROW = re.compile(r"^(\S+)\s*\|\s*(-?[\d.]+)\s*\|\s*(-?[\d.]+)\s*\|\s*(-?[\d.]+)\s*$")
_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_OPERATOR_WAIT_S = 1800.0

OPS: dict[str, Callable[..., Any]] = {}


class BridgeError(Exception):
    """An error with a code the application understands."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def op(fn: Callable[..., Any]) -> Callable[..., Any]:
    OPS[fn.__name__] = fn
    return fn


# -- robot and camera types --------------------------------------------------- #

_import_errors: dict[str, dict[str, str]] = {"robots": {}, "cameras": {}, "envs": {}}
_types_lock = threading.Lock()


def _config_class(group: str) -> Any:
    """LeRobot's config registry of ``robots``, ``cameras`` or ``envs``, after importing every package and plugin."""
    with _types_lock:
        package = importlib.import_module(f"lerobot.{group}")
        if not getattr(package, "_zion_imported", False):
            for info in pkgutil.iter_modules(package.__path__):
                if not info.ispkg:
                    continue
                try:
                    importlib.import_module(f"lerobot.{group}.{info.name}")
                except Exception as exc:  # a missing driver must not hide the other types
                    _import_errors[group][info.name] = f"{type(exc).__name__}: {exc}"
            with contextlib.suppress(ImportError, AttributeError):
                importlib.import_module("lerobot.utils.import_utils").register_third_party_plugins()
            package._zion_imported = True
        return getattr(package, {"robots": "RobotConfig", "cameras": "CameraConfig", "envs": "EnvConfig"}[group])


def _plain(value: Any) -> Any:
    """A JSON value for a config default, or None."""
    value = getattr(value, "value", value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    return str(value)


def _types(group: str) -> dict[str, Any]:
    types = {}
    for name, cls in _config_class(group).get_known_choices().items():
        options = []
        for f in dataclasses.fields(cls):
            if f.name in ("id", "calibration_dir", "cameras", "color_mode", "features", "features_map"):
                continue
            required = f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING
            default = None
            if f.default is not dataclasses.MISSING:
                default = _plain(f.default)
            elif f.default_factory is not dataclasses.MISSING:
                default = _plain(f.default_factory())
            kind = f.type if isinstance(f.type, str) else getattr(f.type, "__name__", str(f.type))
            options.append({"name": f.name, "type": str(kind), "required": required, "default": default})
        types[name] = {"options": options}
    return {"types": types, "unavailable": dict(_import_errors[group])}


def _decode(group: str, type_name: str, options: dict[str, Any], **fixed: Any) -> Any:
    """Build a LeRobot config from plain options, with errors an operator can act on."""
    config_class = _config_class(group)
    choices = config_class.get_known_choices()
    kind = group[:-1]
    if type_name not in choices:
        reason = _import_errors[group].get(type_name, "")
        raise BridgeError(f"unknown_{kind}_type", f"LeRobot has no {kind} type {type_name!r}. {reason}".strip())
    names = {f.name for f in dataclasses.fields(choices[type_name])}
    unknown = sorted(set(options) - names)
    if unknown:
        raise BridgeError("invalid_option", f"{type_name} has no option {', '.join(unknown)}")
    values = {k: v for k, v in options.items() if v not in (None, "")}
    values.update({k: v for k, v in fixed.items() if k in names})
    try:
        return importlib.import_module("draccus").decode(config_class, {"type": type_name, **values})
    except Exception as exc:
        raise BridgeError("invalid_option", f"{type_name} options were refused: {exc}") from exc


@op
def robot_types() -> dict[str, Any]:
    """Every robot type of this LeRobot, with its options and their defaults."""
    return _types("robots")


# -- cameras ------------------------------------------------------------------- #


@dataclasses.dataclass
class OpenCamera:
    spec: str = ""
    camera: Any = None
    lens: dict[str, float] | None = None  # of the picture as the camera returns it, when the camera knows
    depth_unit_m: float = 0.001
    last_read: float = 0.0
    idle_close_s: float = 30.0
    lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)

    def close(self) -> None:
        camera, self.camera = self.camera, None
        if camera is not None:
            with contextlib.suppress(Exception):
                camera.disconnect()


_cameras: dict[str, OpenCamera] = {}
_cameras_lock = threading.Lock()


def _close_unused_cameras() -> None:
    while True:
        time.sleep(0.25)
        with _cameras_lock:
            held = list(_cameras.values())
        for cam in held:
            if cam.camera is not None and time.monotonic() - cam.last_read > cam.idle_close_s:
                if cam.lock.acquire(blocking=False):
                    try:
                        cam.close()
                    finally:
                        cam.lock.release()


def _shrink(image: Any, width: int, height: int, exact: bool = False) -> Any:
    """Fit an image inside a size, keeping its shape and never enlarging it."""
    import numpy as np
    from PIL import Image

    h, w = image.shape[:2]
    scale = min(width / w if width else 1.0, height / h if height else 1.0, 1.0)
    if scale >= 1.0:
        return image
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    if exact:  # averaging depth would invent surfaces between two objects
        rows = np.arange(size[1]) * h // size[1]
        return image[rows][:, np.arange(size[0]) * w // size[0]]
    return np.asarray(Image.fromarray(image).resize(size, Image.Resampling.BOX))


def _open_camera(held: OpenCamera, camera_type: str, options: dict[str, Any]) -> None:
    config = _decode("cameras", camera_type, options, color_mode="rgb")
    camera = importlib.import_module("lerobot.cameras.utils").make_cameras_from_configs({"camera": config})["camera"]
    realsense = camera_type == "intelrealsense"
    if realsense and config.use_depth and config.use_rgb:
        # LeRobot returns depth as its sensor sees it, beside the colour picture and sometimes in another size.
        rs = importlib.import_module("pyrealsense2")
        align, read = rs.align(rs.stream.color), camera._read_from_hardware
        camera._read_from_hardware = lambda: align.process(read())
    try:
        camera.connect()
    except Exception as exc:
        with contextlib.suppress(Exception):
            camera.disconnect()
        raise BridgeError("not_connected", f"The camera could not be opened: {exc}") from exc
    held.camera, held.lens, held.depth_unit_m = camera, None, 0.001
    if realsense and config.use_rgb:
        try:
            held.lens = _realsense_lens(camera)
            if config.use_depth:
                sensor = camera.rs_profile.get_device().first_depth_sensor()
                held.depth_unit_m = float(sensor.get_depth_scale())  # not a millimetre on every model
        except Exception as exc:
            held.close()
            raise BridgeError("not_connected", f"The camera did not describe its lens and depth: {exc}") from exc


def _realsense_lens(camera: Any) -> dict[str, float]:
    rs = importlib.import_module("pyrealsense2")
    raw = camera.rs_profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    w, h, fx, fy, cx, cy = raw.width, raw.height, raw.fx, raw.fy, raw.ppx, raw.ppy
    degrees = int(getattr(camera.config.rotation, "value", 0)) % 360  # clockwise
    if degrees == 90:
        w, h, fx, fy, cx, cy = h, w, fy, fx, h - cy, cx
    elif degrees == 180:
        cx, cy = w - cx, h - cy
    elif degrees == 270:
        w, h, fx, fy, cx, cy = h, w, fy, fx, cy, w - cx
    return {k: float(v) for k, v in zip(("width", "height", "fx", "fy", "cx", "cy"), (w, h, fx, fy, cx, cy))}


def _read_pair(camera: Any, wait_ms: int) -> tuple[Any, Any]:
    """The next picture and its depth. Two separate reads can come from different moments."""
    image = camera.async_read(timeout_ms=wait_ms)
    if hasattr(camera, "frame_lock") and hasattr(camera, "latest_depth_frame"):
        with camera.frame_lock:
            newest, depth = getattr(camera, "latest_color_frame", None), camera.latest_depth_frame
        if newest is not None and depth is not None:
            return newest, depth
    return image, camera.async_read_depth(timeout_ms=wait_ms)


@op
def camera_types() -> dict[str, Any]:
    """Every camera type of this LeRobot, with its options and their defaults."""
    return _types("cameras")


@op
def camera_read(
    key: str,
    camera_type: str,
    options: dict,
    width: int = 0,
    height: int = 0,
    depth: bool = False,
    wait_ms: int = 2000,
    idle_close_s: float = 30.0,
) -> dict[str, Any]:
    """Read the next frame of a camera, opening it first when needed."""
    with _cameras_lock:
        held = _cameras.setdefault(key, OpenCamera())
    spec = json.dumps([camera_type, options], sort_keys=True)
    with held.lock:
        held.idle_close_s = idle_close_s
        held.last_read = time.monotonic()
        if held.camera is not None and held.spec != spec:
            held.close()
        if held.camera is None:
            _open_camera(held, camera_type, options)
            held.spec = spec
        try:
            if depth:
                image, distance = _read_pair(held.camera, wait_ms)
            else:
                image, distance = held.camera.async_read(timeout_ms=wait_ms), None
        except Exception as exc:
            held.close()  # the next read opens it again, so a replugged camera comes back
            raise BridgeError("disconnected", f"The camera stopped sending images: {exc}") from exc
        taken = getattr(held.camera, "latest_timestamp", None)
        age = max(0.0, time.perf_counter() - taken) if taken else 0.0
        held.last_read = time.monotonic()
        lens, unit = held.lens, held.depth_unit_m
    out = {
        "rgb": _shrink(image, width, height),
        "age_s": age,
        "device_size": [int(image.shape[1]), int(image.shape[0])],
        "lens": lens,
    }
    if distance is not None:
        out["depth"] = _shrink(distance.reshape(distance.shape[:2]), width, height, exact=True)
        out["depth_unit_m"] = unit
    return out


@op
def camera_close(key: str) -> None:
    with _cameras_lock:
        held = _cameras.pop(key, None)
    if held is not None:
        with held.lock:
            held.close()


def _stable_path(device: str) -> str:
    """A name for /dev/videoN that survives replugging, when the system offers one."""
    for folder in ("/dev/v4l/by-id", "/dev/v4l/by-path"):
        for link in sorted(Path(folder).glob("*")):
            if os.path.realpath(link) == device:
                return str(link)
    return device


@op
def camera_find() -> dict[str, Any]:
    """Search for cameras of every type that can be searched. Cameras in use are not listed."""
    found: list[dict[str, Any]] = []
    problems = dict(_types("cameras")["unavailable"])
    classes = []
    for info in pkgutil.iter_modules(importlib.import_module("lerobot.cameras").__path__):
        module = sys.modules.get(f"lerobot.cameras.{info.name}")
        classes += (
            [c for c in vars(module).values() if isinstance(c, type) and hasattr(c, "find_cameras")] if module else []
        )
    for cls in dict.fromkeys(classes):
        try:
            devices = cls.find_cameras() or []  # LeRobot's base class returns nothing
        except NotImplementedError:
            continue
        except Exception as exc:
            problems[cls.__name__] = f"{type(exc).__name__}: {exc}"
            continue
        for d in devices:
            kind, device = str(d.get("type", "")).lower(), d.get("id")
            profile = d.get("default_stream_profile") or {}
            item = {"name": str(d.get("name") or device), "size": [profile.get("width"), profile.get("height")]}
            if kind == "opencv":
                name_file = Path("/sys/class/video4linux") / Path(str(device)).name / "name"
                if name_file.exists():
                    item["name"] = name_file.read_text().strip()
                if "realsense" in item["name"].lower():
                    continue  # its depth and infrared streams also look like webcams
                path = _stable_path(device) if isinstance(device, str) else device
                item.update(type="opencv", options={"index_or_path": path}, serial=Path(str(path)).name)
            elif kind == "realsense":
                item.update(type="intelrealsense", options={"serial_number_or_name": str(device)}, serial=str(device))
            else:
                continue
            found.append(item)
    return {"cameras": found, "problems": problems}


# -- policies ------------------------------------------------------------------ #

_policy = zion_policy.PolicyRuntime()


@op
def policy_types() -> list[str]:
    return zion_policy.policy_types()


@op
def policy_search(query: str = "", limit: int = 30) -> list[dict[str, Any]]:
    """LeRobot policies on the Hub."""
    return zion_policy.search(query, limit)


@op
def policy_load(path: str, revision: str = "", device: str = "auto", allow_low_memory: bool = False) -> dict[str, Any]:
    return _policy.load(path, revision, device, allow_low_memory)


@op
def policy_reset() -> None:
    _policy.reset()


@op
def policy_predict(images: dict, state: Any = None, task: str = "") -> Any:
    return _policy.predict(images, state, task)


# -- datasets and simulations --------------------------------------------------- #


@op
def dataset_search(query: str = "", limit: int = 30) -> list[dict[str, Any]]:
    """LeRobot datasets on the Hub."""
    return zion_dataset.search(query, limit)


@op
def dataset_local() -> list[str]:
    return zion_dataset.on_this_computer()


@op
def dataset_describe(path: str, revision: str = "", offset: int = 0, limit: int = 1000) -> dict[str, Any]:
    return zion_dataset.describe(path, revision, offset, limit)


@op
def dataset_episode(path: str, episode: int, revision: str = "") -> dict[str, Any]:
    return zion_dataset.episode_data(path, episode, revision)


@op
def dataset_frames(
    path: str, episode: int, first: int, count: int, cameras: list, revision: str = "", width: int = 0
) -> dict[str, Any]:
    """Pictures of each camera, scaled down to ``width``."""
    import numpy as np

    pictures = zion_dataset.frames(path, episode, first, count, cameras, revision)
    return {k: np.stack([_shrink(image, width, 0) for image in v]) for k, v in pictures.items()}


@op
def env_types() -> dict[str, Any]:
    """Every simulation type of this LeRobot, with its options and their defaults."""
    return _types("envs")


@op
def libero_plus_installed() -> bool:
    """Whether ``libero`` is the LIBERO-plus fork. The original has the same module name and fewer tasks."""
    metadata = importlib.import_module("importlib.metadata")
    names = metadata.packages_distributions().get("libero", [])
    return not any(name.lower().replace("_", "-") == "hf-libero" for name in names)


# -- robots ----------------------------------------------------------------- #


@dataclasses.dataclass
class Held:
    robot: Any
    joints: list[str]
    extra_action: dict[str, float]
    lock: threading.RLock = dataclasses.field(default_factory=threading.RLock)
    stopped: threading.Event = dataclasses.field(default_factory=threading.Event)


_robots: dict[str, Held] = {}
_robots_lock = threading.Lock()


def _make_robot(robot_type: str, robot_id: str, calibration_dir: str, options: dict[str, Any]) -> Any:
    # The application reads the cameras itself. LeKiwi would otherwise open two webcams by default.
    fixed = {"id": robot_id, "calibration_dir": calibration_dir, "use_degrees": True, "cameras": {}}
    config = _decode("robots", robot_type, options, **fixed)
    return importlib.import_module("lerobot.robots.utils").make_robot_from_config(config)


def _serial_bus(robot: Any) -> Any:
    """The robot's bus when its motors store the calibration themselves (Feetech, Dynamixel)."""
    bus = getattr(robot, "bus", None)
    serial = getattr(importlib.import_module("lerobot.motors.motors_bus"), "SerialMotorsBus", None)
    return bus if serial is not None and isinstance(bus, serial) else None


def _calibration_state(robot: Any) -> str:
    """``ok``, ``missing``, ``mismatch`` or ``not_needed``. Never enables torque."""
    if not getattr(robot, "calibration", None):
        try:
            return "not_needed" if robot.is_calibrated else "missing"
        except Exception:  # needs an open connection to answer, so it has motors to calibrate
            return "missing"
    bus = _serial_bus(robot)
    if bus is None:
        return "ok"
    bus.connect()
    try:
        return "ok" if robot.is_calibrated else "mismatch"
    finally:
        bus.disconnect(disable_torque=False)


def _limits(robot: Any, joints: list[str]) -> dict[str, list[float]]:
    """Joint ranges LeRobot knows, in the units of its actions. Unknown ranges are left out."""
    out: dict[str, list[float]] = {}
    configured = getattr(robot, "_joint_limits", None) or getattr(robot.config, "joint_limits", None)
    if isinstance(configured, dict):
        out.update({k: [float(v[0]), float(v[1])] for k, v in configured.items() if k in joints})
    bus = _serial_bus(robot)
    for name, cal in (getattr(robot, "calibration", None) or {}).items():
        motor = getattr(bus, "motors", {}).get(name) if bus is not None else None
        if name not in joints or motor is None:
            continue
        mode = str(getattr(motor.norm_mode, "value", motor.norm_mode)).lower()
        if "degrees" in mode:
            # Zero is the middle of the recorded range.
            resolution = float(bus.resolution(motor.model)) - 1.0
            half = (cal.range_max - cal.range_min) * 180.0 / resolution
            lo, hi = out.get(name, [-half, half])
            out[name] = [max(lo, -half), min(hi, half)]
        elif "m100_100" in mode:
            out.setdefault(name, [-100.0, 100.0])
        elif "0_100" in mode:
            out.setdefault(name, [0.0, 100.0])
    return out


@op
def robot_describe(robot_type: str, options: dict) -> dict[str, Any]:
    """Joints of a robot type, without opening its port."""
    with tempfile.TemporaryDirectory(prefix="zion-describe-") as tmp:
        robot = _make_robot(robot_type, "describe", tmp, options)
        joints = [k[:-4] for k in robot.action_features if k.endswith(".pos")]
        return {"joints": joints, "limits": _limits(robot, joints)}


def _close(robot: Any) -> bool:
    """Disconnect, falling back to the bus when the robot thinks it is not connected."""
    for part in (robot, getattr(robot, "bus", None)):
        if part is not None:
            with contextlib.suppress(Exception):
                part.disconnect()
                return True
    return False


@op
def robot_connect(key: str, robot_type: str, robot_id: str, calibration_dir: str, options: dict) -> dict[str, Any]:
    """Connect a calibrated robot. Refuses, without enabling torque, when it is not calibrated."""
    with _robots_lock:
        if key in _robots:
            raise BridgeError("already_connected", f"{key} is already connected")
        if _calibration.busy(key):
            raise BridgeError("calibrating", f"{key} is being calibrated")
    robot = _make_robot(robot_type, robot_id, calibration_dir, options)
    state = _calibration_state(robot)
    if state == "missing":
        raise BridgeError("calibration_required", "This robot has not been calibrated yet.")
    if state == "mismatch":
        raise BridgeError(
            "calibration_mismatch",
            "The motors hold a different calibration from the saved one. Another robot may be on this port. "
            "Restore the saved calibration or calibrate again.",
        )
    joints = [k[:-4] for k in robot.action_features if k.endswith(".pos")]
    if not joints:
        raise BridgeError("unsupported_robot", f"{robot_type} has no joints this application can move.")
    try:
        robot.connect(calibrate=False)
    except BaseException:
        _close(robot)
        raise
    extra = {k: 0.0 for k in robot.action_features if not k.endswith(".pos")}
    held = Held(robot, joints, extra)
    with _robots_lock:
        _robots[key] = held
    measured = robot.observation_features
    return {
        "joints": joints,
        "unmeasured": [j for j in joints if f"{j}.pos" not in measured],
        "limits": _limits(robot, joints),
        "max_speed_deg_s": getattr(robot.config, "max_joint_speed_deg_s", None),
        "calibration": state,
    }


def _held(key: str) -> Held:
    held = _robots.get(key)
    if held is None:
        raise BridgeError("not_connected", f"{key} is not connected")
    return held


@op
def robot_observe(key: str) -> dict[str, Any]:
    """Joint positions and other scalar readings."""
    held = _held(key)
    with held.lock:
        obs = held.robot.get_observation()
    scalars = {k: float(v) for k, v in obs.items() if getattr(v, "ndim", 0) == 0 and not isinstance(v, str)}
    return {"ts": time.time(), "values": scalars}


@op
def robot_act(key: str, positions: dict[str, float]) -> dict[str, Any]:
    """Send one joint target, in LeRobot's units."""
    held = _held(key)
    with held.lock:
        # Checked inside the lock: a target that waited during an emergency stop is never sent.
        if held.stopped.is_set():
            raise BridgeError("estop_latched", "Emergency stop is latched")
        sent = held.robot.send_action({**held.extra_action, **{f"{k}.pos": float(v) for k, v in positions.items()}})
    return {"sent": {k[:-4]: float(v) for k, v in (sent or {}).items() if k.endswith(".pos")}}


@op
def robot_stop(key: str) -> dict[str, Any]:
    """Emergency stop: refuse further targets, then remove torque where LeRobot offers a way."""
    held = _held(key)
    held.stopped.set()
    got = held.lock.acquire(timeout=0.5)  # a stuck read must not block the stop
    try:
        errors = []
        for owner, name in (
            (getattr(held.robot, "controller", None), "stop"),
            (getattr(held.robot, "bus", None), "disable_torque"),
            (getattr(held.robot, "bus", None), "disable_all"),
        ):
            method = getattr(owner, name, None)
            for _ in range(3 if callable(method) else 0):  # one lost packet must not leave a motor on
                try:
                    method()
                    return {"torque": "off"}
                except Exception as exc:
                    errors.append(f"{name}: {exc}")
        return {"torque": "unknown" if errors else "holding", "errors": errors}
    finally:
        if got:
            held.lock.release()


@op
def robot_disconnect(key: str) -> dict[str, Any]:
    """Disconnect the way LeRobot does: most arms lose torque, some fold to a rest pose first."""
    with _robots_lock:
        held = _robots.pop(key, None)
    if held is None:
        return {"closed": False}
    held.stopped.set()
    with held.lock:
        return {"closed": _close(held.robot)}


# -- calibration ------------------------------------------------------------ #


class Cancelled(BaseException):
    """The operator cancelled. A BaseException, so LeRobot's own handlers let it through."""


class Finished(BaseException):
    """Raised right after calibrating, so that ``connect()`` never goes on to enable torque."""


class Calibration:
    """One calibration in its own thread, with LeRobot's prompts and prints turned into state."""

    def __init__(self, key: str, args: dict[str, Any], restore: bool):
        self.key, self.args, self.restore = key, args, restore
        self.status, self.error, self.procedure = "running", "", "lerobot"
        self.prompt = ""
        self.prompt_id = 0
        self.recording = False
        self.messages: list[str] = []
        self.table: dict[str, list[float]] = {}
        self.cancelled = threading.Event()
        self._answers: list[str] = []
        self._ready = threading.Condition()
        self.thread = threading.Thread(target=self._run, name=f"calibrate-{key}", daemon=True)

    # Called from LeRobot code on the calibration thread.

    def on_print(self, text: str) -> None:
        for line in _ANSI.sub("", text).splitlines():
            row = _TABLE_ROW.match(line.strip())
            if row:
                self.table[row[1]] = [float(row[2]), float(row[3]), float(row[4])]
            elif line.strip(" -") and not line.startswith("NAME"):
                self.messages = [*self.messages, line.rstrip()][-60:]

    def _wait(self) -> str:
        deadline = time.monotonic() + _OPERATOR_WAIT_S
        with self._ready:
            while not self._answers:
                if self.cancelled.is_set() or time.monotonic() > deadline:
                    raise Cancelled
                self._ready.wait(0.2)
            return self._answers.pop(0)

    def on_input(self, prompt: str) -> str:
        if self.restore:
            return ""  # LeRobot's only question here is whether to keep the saved file
        with self._ready:
            self._answers.clear()
            self.prompt, self.prompt_id = prompt.strip(), self.prompt_id + 1
        try:
            return self._wait()
        finally:
            self.prompt = ""

    def on_enter_pressed(self) -> bool:
        if self.cancelled.is_set():
            raise Cancelled
        with self._ready:
            if not self.recording:
                self.recording, self.prompt_id = True, self.prompt_id + 1
                self._answers.clear()
                return False
            if self._answers:
                self._answers.clear()
                self.recording = False
                return True
        return False

    # Called from connections.

    def answer(self, prompt_id: int, text: str) -> None:
        with self._ready:
            if prompt_id != self.prompt_id:
                raise BridgeError("stale_answer", "That step is already over.")
            self._answers.append(text)
            self._ready.notify_all()

    def state(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "error": self.error,
            "procedure": self.procedure,
            "prompt": self.prompt,
            "prompt_id": self.prompt_id,
            "recording": self.recording,
            "messages": list(self.messages),
            "table": {k: list(v) for k, v in self.table.items()},
        }

    def _run(self) -> None:
        _session.current = self
        try:
            self._calibrate()
            self.status = "done"
        except Cancelled:
            self.status = "cancelled"
        except BaseException as exc:
            _session.current = None  # the traceback belongs in the log, not in front of the operator
            traceback.print_exc()
            self.error = f"{type(exc).__name__}: {exc}"
            self.status = "failed"
        finally:
            _session.current = None

    def _calibrate(self) -> None:
        final = Path(self.args["calibration_dir"])
        name = f"{self.args['robot_id']}.json"
        with tempfile.TemporaryDirectory(prefix="zion-calibration-") as tmp:
            # A new calibration starts from an empty folder and replaces the saved one only at the end.
            robot = _make_robot(**{**self.args, "calibration_dir": str(final) if self.restore else tmp})
            _patch_enter_pressed()
            if _calibration_state(robot) == "not_needed":
                self.procedure = "none"
                return
            # connect() must always choose to calibrate: otherwise it would go on to enable torque.
            cls = type(robot)
            robot.__class__ = type(cls.__name__, (cls,), {"is_calibrated": property(lambda self: False)})
            original = robot.calibrate

            def calibrate_then_stop() -> None:
                original()
                raise Finished

            robot.calibrate = calibrate_then_stop
            try:
                robot.connect(calibrate=True)
                raise BridgeError("not_calibrated", "LeRobot connected without calibrating.")
            except Finished:
                pass
            finally:
                _close(robot)
            if self.restore:
                return
            made = Path(tmp) / name
            if not made.is_file():
                raise BridgeError("not_calibrated", "LeRobot did not save a calibration.")
            final.mkdir(parents=True, exist_ok=True)
            if (final / name).is_file():
                shutil.copy2(final / name, final / f"{name}.previous")
            staged = final / f"{name}.new"
            shutil.copy2(made, staged)
            os.replace(staged, final / name)


class Calibrations:
    def __init__(self) -> None:
        self._sessions: dict[str, Calibration] = {}
        self._lock = threading.Lock()

    def busy(self, key: str) -> bool:
        session = self._sessions.get(key)
        return session is not None and session.thread.is_alive()

    def start(self, key: str, args: dict[str, Any], restore: bool) -> Calibration:
        with self._lock:
            if self.busy(key):
                raise BridgeError("calibrating", f"{key} is already being calibrated")
            if key in _robots:
                raise BridgeError("already_connected", "Disconnect the robot before calibrating it.")
            session = self._sessions[key] = Calibration(key, args, restore)
            session.thread.start()
            return session

    def get(self, key: str) -> Calibration:
        if key not in self._sessions:
            raise BridgeError("not_calibrating", f"{key} is not being calibrated")
        return self._sessions[key]

    def cancel_all(self) -> None:
        for session in self._sessions.values():
            session.cancelled.set()
        for session in self._sessions.values():
            session.thread.join(5.0)


_calibration = Calibrations()
_session = threading.local()
_real_input, _real_print = builtins.input, builtins.print


def _input(prompt: Any = "") -> str:
    session = getattr(_session, "current", None)
    if session is None:
        raise RuntimeError(f"A robot asked a question outside calibration: {prompt}")
    return session.on_input(str(prompt))


def _print(*args: Any, **kwargs: Any) -> None:
    session = getattr(_session, "current", None)
    if session is not None and kwargs.get("file") in (None, sys.stdout, sys.stderr):
        session.on_print(str(kwargs.get("sep") or " ").join(str(a) for a in args))
        return
    _real_print(*args, **kwargs)


def _enter_pressed() -> bool:
    session = getattr(_session, "current", None)
    return session.on_enter_pressed() if session is not None else False


def _patch_enter_pressed() -> None:
    """LeRobot modules import the function by name, so it is replaced in each of them."""
    for name, module in list(sys.modules.items()):
        if name.startswith("lerobot") and hasattr(module, "enter_pressed"):
            module.enter_pressed = _enter_pressed


@op
def calibration_start(
    key: str, robot_type: str, robot_id: str, calibration_dir: str, options: dict, restore: bool = False
) -> dict[str, Any]:
    """Begin calibrating, or write the saved calibration back to the motors with ``restore``."""
    args = {
        "robot_type": robot_type,
        "robot_id": robot_id,
        "calibration_dir": calibration_dir,
        "options": options,
    }
    return _calibration.start(key, args, restore).state()


@op
def calibration_state(key: str) -> dict[str, Any]:
    return _calibration.get(key).state()


@op
def calibration_answer(key: str, prompt_id: int, text: str = "") -> dict[str, Any]:
    session = _calibration.get(key)
    session.answer(prompt_id, text)
    return session.state()


@op
def calibration_cancel(key: str) -> dict[str, Any]:
    session = _calibration.get(key)
    session.cancelled.set()
    session.thread.join(10.0)
    return session.state()


# -- RoboCasa, played with the application's tools ------------------------------- #


@op
def robocasa_reset(task: str, seed: int) -> dict[str, Any]:
    return zion_robocasa.reset(task, seed)


@op
def robocasa_step(action: Any) -> dict[str, Any]:
    return zion_robocasa.step(action)


@op
def robocasa_solve(
    position: Any, rotation: Any, start_deg: Any, tolerance: list[float], iterations: int
) -> dict[str, Any]:
    return zion_robocasa.solve(position, rotation, start_deg, tolerance, iterations)


@op
def robocasa_camera(name: str) -> dict[str, Any]:
    return zion_robocasa.camera(name)


@op
def robocasa_picture(name: str, width: int, height: int) -> Any:
    return zion_robocasa.picture(name, width, height)


@op
def robocasa_close() -> None:
    zion_robocasa.close()


# -- server ----------------------------------------------------------------- #


@op
def info() -> dict[str, Any]:
    from importlib.metadata import PackageNotFoundError, version

    try:
        lerobot = version("lerobot")
    except PackageNotFoundError:
        raise BridgeError("lerobot_missing", f"LeRobot is not installed in {sys.executable}") from None
    return {"lerobot": lerobot, "python": sys.version.split()[0], "executable": sys.executable, "pid": os.getpid()}


def _serve(conn: Any) -> None:
    with conn:
        while True:
            try:
                request = zion_wire.receive(conn)
            except (EOFError, OSError):
                return
            try:
                handler = OPS.get(request["op"])
                if handler is None:
                    raise BridgeError("unknown_op", f"Unknown operation {request['op']!r}")
                reply = {"ok": True, "result": handler(**request["args"])}
            except (BridgeError, zion_policy.PolicyError, zion_dataset.DatasetError) as exc:
                reply = {"ok": False, "code": exc.code, "message": str(exc)}
            except Exception as exc:
                traceback.print_exc()
                reply = {"ok": False, "code": "lerobot_error", "message": f"{type(exc).__name__}: {exc}"}
            try:
                zion_wire.send(conn, reply)
            except OSError:
                return


def _accept(listener: Listener) -> None:
    while True:
        try:
            conn = listener.accept()
        except (OSError, EOFError):
            return
        except Exception:  # wrong key
            continue
        threading.Thread(target=_serve, args=(conn,), daemon=True).start()


def main() -> None:
    key = bytes.fromhex(sys.stdin.readline().strip())
    hello, sys.stdout = sys.stdout, sys.stderr  # nothing LeRobot prints may reach the first line
    builtins.input, builtins.print = _input, _print
    listener = Listener(("127.0.0.1", 0), authkey=key)
    hello.write(json.dumps({"port": listener.address[1]}) + "\n")
    hello.flush()
    threading.Thread(target=_close_unused_cameras, daemon=True).start()
    threading.Thread(target=_accept, args=(listener,), daemon=True).start()
    while sys.stdin.readline():
        pass
    _calibration.cancel_all()
    for name in list(_robots):
        with contextlib.suppress(Exception):
            robot_disconnect(name)
    for held in list(_cameras.values()):
        held.close()
    os._exit(0)


if __name__ == "__main__":
    main()
