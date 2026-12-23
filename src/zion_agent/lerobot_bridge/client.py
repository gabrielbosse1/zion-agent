"""Starts the LeRobot worker process and calls it.

The process starts with the first call and stops after a while without robots, so LeRobot takes no
memory until it is used.
"""

from __future__ import annotations

import atexit
import json
import logging
import os
import secrets
import shutil
import subprocess
import threading
import time
from multiprocessing.connection import Client
from pathlib import Path
from typing import Any

from .worker import zion_wire

logger = logging.getLogger(__name__)

WORKER = Path(__file__).with_name("worker") / "zion_worker.py"
SETUP_HINT = (
    "Create an environment for it with 'uv venv --python 3.12 .venv-lerobot' and "
    "'uv pip install --no-config --python .venv-lerobot lerobot', then set its Python under Settings, LeRobot."
)


class WorkerError(Exception):
    """A LeRobot call failed. ``code`` says how."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def find_python(configured: str = "") -> str:
    """Python of LeRobot's environment: the configured one, or ``.venv-lerobot`` in the project.

    Raises:
        WorkerError: ``lerobot_missing``, with what to install.
    """
    if configured:
        found = shutil.which(str(Path(configured).expanduser()))
        if found is None:
            raise WorkerError("lerobot_missing", f"The LeRobot Python was not found: {configured}. {SETUP_HINT}")
        return found
    folder = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    for root in (Path.cwd(), *Path(__file__).resolve().parents[3:4]):
        candidate = root / ".venv-lerobot" / folder
        if candidate.is_file():
            return str(candidate)
    raise WorkerError("lerobot_missing", f"LeRobot is not set up. {SETUP_HINT}")


class LeRobotWorker:
    """One worker process, shared by every LeRobot robot of the application.

    Args:
        python: Python of LeRobot's environment; empty looks for ``.venv-lerobot``.
        log_path: File that receives everything LeRobot prints.
        min_free_memory_mb: Refuse to start with less memory available.
        start_timeout_s: Time allowed for the process to answer.
        call_timeout_s: Default time allowed for a call.
        idle_stop_s: Stop the process after this long without robots or calls; 0 keeps it.
    """

    def __init__(
        self,
        python: str = "",
        *,
        log_path: str | Path = "data/logs/lerobot.log",
        min_free_memory_mb: int = 1000,
        start_timeout_s: float = 60.0,
        call_timeout_s: float = 10.0,
        idle_stop_s: float = 300.0,
        env: dict[str, str] | None = None,
    ):
        self.python = python
        self.log_path = Path(log_path)
        self.min_free_memory_mb = min_free_memory_mb
        self.start_timeout_s = start_timeout_s
        self.call_timeout_s = call_timeout_s
        self.idle_stop_s = idle_stop_s
        self._env = env
        self._process: subprocess.Popen[str] | None = None
        self._address: tuple[str, int] = ("127.0.0.1", 0)
        self._key = b""
        self._idle: list[Any] = []
        self._lock = threading.RLock()
        self._users: dict[str, Any] = {}  # with the process that each one relies on, None before it started
        self._active = 0
        self._last_used = time.monotonic()
        atexit.register(self.close)

    @property
    def running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    @property
    def pid(self) -> int | None:
        return self._process.pid if self.running and self._process is not None else None

    def retain(self, user: str) -> None:
        """Keep the process alive while ``user`` (a robot or a calibration) needs it."""
        with self._lock:
            self._users[user] = self._process if self.running else None

    def release(self, user: str) -> None:
        with self._lock:
            self._users.pop(user, None)
            self._last_used = time.monotonic()

    def problem(self) -> str:
        """Why the process cannot be started, or an empty string. Starts nothing."""
        try:
            find_python(self.python)
        except WorkerError as exc:
            return exc.message
        return ""

    # -- process ------------------------------------------------------------ #

    def _start(self) -> None:
        python = find_python(self.python)
        try:
            import psutil

            free_mb = psutil.virtual_memory().available / 1e6
        except ImportError:  # pragma: no cover - psutil is a dependency
            free_mb = float("inf")
        if free_mb < self.min_free_memory_mb:
            raise WorkerError(
                "low_memory",
                f"LeRobot needs about {self.min_free_memory_mb} MB of free memory and {free_mb:.0f} MB is available. "
                "Close other programs, or lower the limit under Settings, LeRobot.",
            )
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._drop_connections()
        self._key = secrets.token_bytes(32)
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
        env.update(self._env or {})
        with self.log_path.open("w") as log:
            process = subprocess.Popen(
                [python, "-u", str(WORKER)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log,
                text=True,
                env=env,
            )
        self._process = process
        assert process.stdin is not None and process.stdout is not None
        # The key goes through the pipe, so it never appears in the process list.
        process.stdin.write(self._key.hex() + "\n")
        process.stdin.flush()
        lines: list[str] = []
        reader = threading.Thread(target=lambda: lines.append(process.stdout.readline()), daemon=True)  # type: ignore[union-attr]
        reader.start()
        reader.join(self.start_timeout_s)
        try:
            self._address = ("127.0.0.1", int(json.loads(lines[0])["port"]))
        except (IndexError, ValueError, KeyError) as exc:
            self._kill()
            raise WorkerError("worker_failed", f"LeRobot did not start. See {self.log_path}.") from exc
        self._users = dict.fromkeys(self._users, process)
        if self.idle_stop_s > 0:
            threading.Thread(target=self._stop_when_idle, args=(process,), daemon=True).start()

    def _stop_when_idle(self, process: Any) -> None:
        while process.poll() is None:
            time.sleep(min(5.0, self.idle_stop_s))
            with self._lock:
                if process is not self._process:
                    return
                idle = time.monotonic() - self._last_used
                if not self._users and not self._active and idle >= self.idle_stop_s:
                    self.close()
                    return

    def _drop_connections(self) -> None:
        for conn in self._idle:
            conn.close()
        self._idle.clear()

    def _kill(self) -> None:
        process, self._process = self._process, None
        if process is None:
            return
        for pipe in (process.stdin, process.stdout):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass
        try:
            process.wait(5.0)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(5.0)

    def close(self) -> None:
        """Stop the process. It disconnects its robots first, so arms may lose torque."""
        with self._lock:
            self._drop_connections()
            process = self._process
            if process is not None and process.poll() is None and process.stdin is not None:
                try:
                    process.stdin.close()  # the worker takes this as the signal to finish
                    process.wait(20.0)
                except (OSError, subprocess.TimeoutExpired):
                    logger.warning("The LeRobot worker did not finish in time and was stopped")
            self._kill()
            self._users.clear()

    # -- calls -------------------------------------------------------------- #

    def call(self, op: str, *, timeout_s: float | None = None, start: bool = True, **args: Any) -> Any:
        """Run one operation in the worker and return its result.

        Raises:
            WorkerError: With the worker's own code, or ``worker_lost`` / ``timeout``.
        """
        with self._lock:
            if not self.running:
                left_alone = [user for user, process in self._users.items() if process is not None]
                if left_alone:
                    for user in left_alone:
                        del self._users[user]
                    self._drop_connections()
                    raise WorkerError("worker_lost", f"LeRobot stopped unexpectedly. See {self.log_path}.")
                if not start:
                    raise WorkerError("worker_lost", "LeRobot is not running.")
                self._start()
            conn = self._idle.pop() if self._idle else None
            self._active += 1
            process = self._process
        limit = self.call_timeout_s if timeout_s is None else timeout_s
        healthy = False
        try:
            if conn is None:
                conn = Client(self._address, authkey=self._key)
            zion_wire.send(conn, {"op": op, "args": args})
            if not conn.poll(limit):
                raise WorkerError("timeout", f"LeRobot did not answer '{op}' within {limit:g} s.")
            reply = zion_wire.receive(conn)
            healthy = True
        except (EOFError, OSError) as exc:
            raise WorkerError("worker_lost", f"The connection to LeRobot was lost. See {self.log_path}.") from exc
        finally:
            with self._lock:
                self._active -= 1
                self._last_used = time.monotonic()
                # A connection that timed out may still receive the old reply, so it is not reused.
                if conn is not None and healthy and process is self._process:
                    self._idle.append(conn)
                elif conn is not None:
                    conn.close()
        if not reply["ok"]:
            raise WorkerError(reply["code"], reply["message"])
        return reply["result"]


_shared: dict[tuple[Any, ...], LeRobotWorker] = {}
_shared_lock = threading.Lock()


def shared_worker(config: Any, role: str = "robots") -> LeRobotWorker:
    """The application's worker for the current LeRobot settings (``AppConfig``).

    Robots and cameras share one process. Policies have another (``role="policy"``), because a model that
    exhausts the memory ends its process, and a robot must not lose its connection for that. Datasets are
    read in a third (``role="data"``).
    """
    s = config.lerobot
    policy = role == "policy"
    log_path = config.data_path("logs", "lerobot.log" if role == "robots" else f"lerobot_{role}.log")
    memory_mb = config.vla.required_free_ram_mb if policy else s.min_free_memory_mb
    key = (s.python, str(log_path), memory_mb, s.start_timeout_s, s.call_timeout_s, s.idle_stop_s)
    with _shared_lock:
        if key not in _shared:
            _shared[key] = LeRobotWorker(
                s.python,
                log_path=log_path,
                min_free_memory_mb=memory_mb,
                start_timeout_s=s.start_timeout_s,
                call_timeout_s=s.call_timeout_s,
                idle_stop_s=s.idle_stop_s,
            )
        return _shared[key]


def close_shared_workers() -> None:
    """Stop every worker this application started."""
    with _shared_lock:
        workers = list(_shared.values())
        _shared.clear()
    for worker in workers:
        worker.close()
