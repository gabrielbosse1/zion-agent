"""Calibration of physical robots: who needs it, how it runs, and what is remembered.

Every physical robot must be calibrated before its first connection. Each robot profile has its own
calibration, stored under ``<data dir>/calibration/<robot type>/`` together with a small record of when
it was made and on which USB device, so an arm plugged into another arm's profile is noticed.

Calibration turns motors off and is guided by a person, so it is offered in the interface only. It is
deliberately not a tool: a language model cannot start it.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

from ..config import AppConfig, RobotSlotConfig
from .base import RobotError

SERIAL_BY_ID = Path("/dev/serial/by-id")
LEROBOT_KIND = "lerobot/"
B601_KIND = "rebot_b601_rs"


def lerobot_type(kind: str) -> str:
    """LeRobot's name for a slot kind such as ``lerobot/so101``; empty for other kinds."""
    if not kind.startswith(LEROBOT_KIND):
        return ""
    name = kind[len(LEROBOT_KIND) :]
    short = {"so100", "so101", "koch", "omx", "openarm", "yam", "metal", "rebot_b601"}
    return f"{name}_follower" if name in short else name


def resolve_port(slot: RobotSlotConfig) -> str:
    """Port of a slot. A known USB device id wins: /dev/ttyACM numbers change between plugs."""
    if slot.device_id:
        stable = SERIAL_BY_ID / slot.device_id
        if "/" not in slot.device_id and stable.exists():
            return str(stable)
    return slot.port


def device_identity(slot: RobotSlotConfig) -> str:
    """USB identity of the device on the slot's port, or empty when it has none (CAN)."""
    port = resolve_port(slot)
    if port.startswith(str(SERIAL_BY_ID)):
        return Path(port).name
    if SERIAL_BY_ID.is_dir():
        for link in SERIAL_BY_ID.iterdir():
            if os.path.realpath(link) == os.path.realpath(port):
                return link.name
    return slot.device_id


@dataclass
class CalibrationRecord:
    """What is remembered about one robot's calibration."""

    kind: str
    device: str = ""
    procedure: str = ""
    calibrated_at: float = 0.0
    joint_offsets_deg: dict[str, float] = field(default_factory=dict)


class CalibrationStore:
    """Calibration files of every robot profile."""

    def __init__(self, root: str | Path):
        self.root = Path(root)

    @staticmethod
    def robot_id(slot: RobotSlotConfig) -> str:
        """File name of a profile. Two names that only differ in odd characters stay apart."""
        arm = str(slot.arm_id)
        safe = re.sub(r"[^A-Za-z0-9_-]", "_", arm)
        return safe if safe == arm else f"{safe}-{arm.encode().hex()[:16]}"

    def folder(self, slot: RobotSlotConfig) -> Path:
        return self.root / (lerobot_type(slot.kind) or re.sub(r"[^A-Za-z0-9_-]", "_", slot.kind))

    def _record_path(self, slot: RobotSlotConfig) -> Path:
        # Not "<id>.json": that name is LeRobot's own calibration file.
        return self.folder(slot) / f"{self.robot_id(slot)}.record"

    def load(self, slot: RobotSlotConfig) -> CalibrationRecord | None:
        """The record of a profile, or None. An unreadable record counts as not calibrated."""
        try:
            data = json.loads(self._record_path(slot).read_text())
            return CalibrationRecord(
                kind=str(data["kind"]),
                device=str(data["device"]),
                procedure=str(data["procedure"]),
                calibrated_at=float(data["calibrated_at"]),
                joint_offsets_deg={str(k): float(v) for k, v in data["joint_offsets_deg"].items()},
            )
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return None

    def save(self, slot: RobotSlotConfig, procedure: str, offsets: dict[str, float] | None = None) -> None:
        path = self._record_path(slot)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "kind": slot.kind,
            "device": device_identity(slot),
            "procedure": procedure,
            "calibrated_at": time.time(),
            "joint_offsets_deg": offsets or {},
        }
        tmp = path.with_suffix(".record.new")
        tmp.write_text(json.dumps(data, indent=2))
        os.replace(tmp, path)

    def status(self, slot: RobotSlotConfig) -> dict[str, Any]:
        """``{"state": "ok" | "missing" | "other_device", "message", "calibrated_at"}``."""
        record = self.load(slot)
        name = slot.name or slot.arm_id
        if record is None:
            return {"state": "missing", "message": f"{name} has not been calibrated yet.", "calibrated_at": None}
        device = device_identity(slot)
        if record.device and device and record.device != device:
            return {
                "state": "other_device",
                "message": f"{name} was calibrated on a different USB device ({record.device}). "
                "Check which arm is plugged in, or calibrate this one.",
                "calibrated_at": record.calibrated_at,
            }
        return {"state": "ok", "message": "", "calibrated_at": record.calibrated_at}

    def require(self, slot: RobotSlotConfig) -> None:
        """Refuse a robot that has no calibration of its own.

        Raises:
            RobotError: ``calibration_required``.
        """
        status = self.status(slot)
        if status["state"] != "ok":
            raise RobotError(
                "calibration_required", status["message"], {"arm_id": slot.arm_id, "state": status["state"]}
            )


class CalibrationSession(Protocol):
    """A running calibration. ``state()`` has the fields of the worker's ``Calibration.state``."""

    def state(self) -> dict[str, Any]: ...

    def answer(self, prompt_id: int, text: str = "") -> dict[str, Any]: ...

    def cancel(self) -> dict[str, Any]: ...


class LeRobotCalibration:
    """LeRobot's own calibration of one robot, running in the worker."""

    def __init__(self, worker: Any, slot: RobotSlotConfig, store: CalibrationStore, *, restore: bool = False):
        self._worker, self._slot, self._store = worker, slot, store
        self._key = f"calibrate:{slot.arm_id}"
        self._recorded = False
        self._last: dict[str, Any] = {}
        worker.retain(self._key)
        try:
            self._start(restore)
        except BaseException:
            worker.release(self._key)
            raise

    def _start(self, restore: bool) -> None:
        options = dict(self._slot.options)
        port = resolve_port(self._slot)
        if port:  # robots on the network have none
            options["port"] = port
        self._worker.call(
            "calibration_start",
            timeout_s=self._worker.start_timeout_s,
            key=self._slot.arm_id,
            robot_type=lerobot_type(self._slot.kind),
            robot_id=self._store.robot_id(self._slot),
            calibration_dir=str(self._store.folder(self._slot).resolve()),
            options=options,
            restore=restore,
        )

    def _finish(self, state: dict[str, Any]) -> dict[str, Any]:
        if state["status"] != "running" and not self._recorded:
            self._recorded = True
            if state["status"] == "done":
                self._store.save(self._slot, state["procedure"])
            self._last = state
            self._worker.release(self._key)
        return state

    def state(self) -> dict[str, Any]:
        if self._recorded:
            return self._last  # asking again would start LeRobot after it stopped
        return self._finish(self._worker.call("calibration_state", key=self._slot.arm_id))

    def answer(self, prompt_id: int, text: str = "") -> dict[str, Any]:
        return self._finish(
            self._worker.call("calibration_answer", key=self._slot.arm_id, prompt_id=prompt_id, text=text)
        )

    def cancel(self) -> dict[str, Any]:
        return self._finish(self._worker.call("calibration_cancel", key=self._slot.arm_id, timeout_s=20.0))


class ZeroPoseCalibration:
    """Zero-pose calibration of the reBot B601 driven directly over CAN.

    The person holds the arm in its zero pose with the motors off. The angles read there become this
    robot's joint offsets. Nothing is written to the motors.
    """

    MAX_OFFSET_DEG = 45.0  # the limit validate_slot_parity accepts; more means a wrong pose

    def __init__(
        self,
        motors_off: Callable[[], None],
        read_positions: Callable[[], dict[str, float]],
        slot: RobotSlotConfig,
        store: CalibrationStore,
        close: Callable[[], None] = lambda: None,
    ):
        self._motors_off, self._read, self._slot, self._store = motors_off, read_positions, slot, store
        self._close = close
        self._motors_are_off = False
        self._lock = threading.Lock()
        self._state: dict[str, Any] = {
            "status": "running",
            "error": "",
            "procedure": "zero_pose",
            "prompt": "Support the arm with your hands. The motors turn off next, and an arm that is not "
            "supported falls.",
            "prompt_id": 1,
            "recording": False,
            "messages": [],
            "table": {},
        }

    def state(self) -> dict[str, Any]:
        with self._lock:
            return {**self._state, "messages": list(self._state["messages"])}

    def answer(self, prompt_id: int, text: str = "") -> dict[str, Any]:
        with self._lock:
            if self._state["status"] != "running" or prompt_id != self._state["prompt_id"]:
                raise RobotError("stale_answer", "That step is already over.")
            try:
                if not self._motors_are_off:
                    self._motors_off()
                    self._motors_are_off = True
                    self._state["prompt_id"] += 1
                    self._state["prompt"] = (
                        "Move the arm to its zero pose, the folded rest pose in the manual, close the gripper and "
                        "hold it there."
                    )
                    return dict(self._state)
                offsets = self._read()
            except RobotError as exc:
                self._close()
                self._state.update(status="failed", error=exc.message, prompt="")
                return dict(self._state)
            far = {j: v for j, v in offsets.items() if abs(v) > self.MAX_OFFSET_DEG}
            if far:
                self._state["prompt_id"] += 1
                worst = ", ".join(f"{j} {v:.0f}°" for j, v in far.items())
                self._state["messages"].append(
                    f"Not saved: {worst} is too far from zero. Check the pose and read it again."
                )
                return dict(self._state)
            self._store.save(self._slot, "zero_pose", {j: round(v, 3) for j, v in offsets.items()})
            self._close()
            self._state.update(status="done", prompt="")
            return dict(self._state)

    def cancel(self) -> dict[str, Any]:
        with self._lock:
            if self._state["status"] == "running":
                self._close()
                self._state.update(status="cancelled", prompt="")
            return dict(self._state)


class CalibrationManager:
    """Calibrations the interface starts, one at a time per robot.

    Args:
        config: Application settings; robots are looked up in ``hardware.usb_robots``.
        connected: Returns the robots currently in use, by arm id.
        worker: LeRobot worker for tests; the shared one when omitted.
        controller_factory / mode_enum: CAN driver for tests, as in the ReBot adapter.
    """

    def __init__(
        self,
        config: AppConfig,
        connected: Callable[[], dict[str, Any]],
        *,
        worker: Any = None,
        controller_factory: Any = None,
        mode_enum: Any = None,
    ):
        self._config, self._connected, self._worker = config, connected, worker
        self._controller_factory, self._mode_enum = controller_factory, mode_enum
        self._sessions: dict[str, CalibrationSession] = {}

    @property
    def store(self) -> CalibrationStore:
        return CalibrationStore(self._config.data_path("calibration"))

    def _slot(self, arm_id: str) -> RobotSlotConfig:
        for slot in self._config.hardware.usb_robots:
            if slot.arm_id == arm_id:
                return slot
        if arm_id == "main" and not self._config.hardware.usb_robots:
            return RobotSlotConfig(arm_id="main", port=self._config.hardware.rebot_port)
        raise RobotError("unknown_arm", f"No robot named {arm_id!r} is configured.")

    def status(self) -> dict[str, dict[str, Any]]:
        """Calibration status of every configured robot, by arm id."""
        return {slot.arm_id: self.store.status(slot) for slot in self._config.hardware.usb_robots}

    def start(self, arm_id: str, *, restore: bool = False) -> dict[str, Any]:
        """Begin calibrating a robot that is not connected.

        ``restore`` writes the saved LeRobot calibration back to the motors instead of making a new one.
        """
        slot = self._slot(arm_id)
        if getattr(self._connected().get(arm_id), "is_connected", False):
            raise RobotError("already_connected", "Disconnect the robot before calibrating it.")
        running = self._sessions.get(arm_id)
        if running is not None and running.state()["status"] == "running":
            raise RobotError("calibrating", "This robot is already being calibrated.")
        session: CalibrationSession
        if lerobot_type(slot.kind):
            worker = self._worker
            if worker is None:
                from ..lerobot_bridge.client import shared_worker

                worker = shared_worker(self._config)
            session = LeRobotCalibration(worker, slot, self.store, restore=restore)
        else:
            from .rebot_b601 import ReBotB601Config, ReBotB601RSAdapter

            arm = ReBotB601RSAdapter(
                ReBotB601Config(port=resolve_port(slot), arm_id=arm_id),
                controller_factory=self._controller_factory,
                mode_enum=self._mode_enum,
            )
            session = ZeroPoseCalibration(arm.open_unpowered, arm.read_unpowered, slot, self.store, arm.close_unpowered)
        self._sessions[arm_id] = session
        return session.state()

    def _session(self, arm_id: str) -> CalibrationSession:
        if arm_id not in self._sessions:
            raise RobotError("not_calibrating", f"{arm_id} is not being calibrated.")
        return self._sessions[arm_id]

    def state(self, arm_id: str) -> dict[str, Any]:
        return self._session(arm_id).state()

    def answer(self, arm_id: str, prompt_id: int, text: str = "") -> dict[str, Any]:
        """Continue after a prompt. ``prompt_id`` keeps a double click from answering the next step."""
        return self._session(arm_id).answer(prompt_id, text)

    def cancel(self, arm_id: str) -> dict[str, Any]:
        return self._session(arm_id).cancel()

    def close(self) -> None:
        """Cancel everything still running."""
        for session in self._sessions.values():
            try:
                session.cancel()
            except Exception:  # the worker may already be gone
                pass
        self._sessions.clear()
