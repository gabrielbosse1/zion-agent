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


# -- robot types ------------------------------------------------------------ #

_import_errors: dict[str, str] = {}
_types_lock = threading.Lock()


def _robot_config_class() -> Any:
    """LeRobot's config registry, after importing every robot package and plugin."""
    with _types_lock:
        package = importlib.import_module("lerobot.robots")
        if not getattr(package, "_zion_imported", False):
            for info in pkgutil.iter_modules(package.__path__):
                if not info.ispkg:
                    continue
                try:
                    importlib.import_module(f"lerobot.robots.{info.name}")
                except Exception as exc:  # a missing driver must not hide the other robots
                    _import_errors[info.name] = f"{type(exc).__name__}: {exc}"
            with contextlib.suppress(ImportError, AttributeError):
                importlib.import_module("lerobot.utils.import_utils").register_third_party_plugins()
            package._zion_imported = True
        return package.RobotConfig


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


@op
def robot_types() -> dict[str, Any]:
    """Every robot type of this LeRobot, with its options and their defaults."""
    types = {}
    for name, cls in _robot_config_class().get_known_choices().items():
        options = []
        for f in dataclasses.fields(cls):
            if f.name in ("id", "calibration_dir", "cameras"):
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
    return {"types": types, "unavailable": dict(_import_errors)}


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
    config_class = _robot_config_class()
    choices = config_class.get_known_choices()
    if robot_type not in choices:
        reason = _import_errors.get(robot_type, "")
        raise BridgeError("unknown_robot_type", f"LeRobot has no robot type {robot_type!r}. {reason}".strip())
    names = {f.name for f in dataclasses.fields(choices[robot_type])}
    unknown = sorted(set(options) - names)
    if unknown:
        raise BridgeError("invalid_option", f"{robot_type} has no option {', '.join(unknown)}")
    values = {k: v for k, v in options.items() if v not in (None, "")}
    if "use_degrees" in names:
        values["use_degrees"] = True
    draccus = importlib.import_module("draccus")
    try:
        config = draccus.decode(
            config_class, {"type": robot_type, "id": robot_id, "calibration_dir": calibration_dir, **values}
        )
    except Exception as exc:
        raise BridgeError("invalid_option", f"{robot_type} options were refused: {exc}") from exc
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


def _close(robot: Any) -> None:
    """Disconnect, falling back to the bus when the robot thinks it is not connected."""
    try:
        robot.disconnect()
    except Exception:
        bus = getattr(robot, "bus", None)
        if bus is not None:
            with contextlib.suppress(Exception):
                bus.disconnect()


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
    return {"joints": joints, "limits": _limits(robot, joints), "calibration": state}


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
            if not callable(method):
                continue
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
    if held is not None:
        held.stopped.set()
        with held.lock:
            _close(held.robot)
    return {}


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
            except BridgeError as exc:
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
    threading.Thread(target=_accept, args=(listener,), daemon=True).start()
    while sys.stdin.readline():
        pass
    _calibration.cancel_all()
    for name in list(_robots):
        with contextlib.suppress(Exception):
            robot_disconnect(name)
    os._exit(0)


if __name__ == "__main__":
    main()
