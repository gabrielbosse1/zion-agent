"""Run LeRobot's simulations and benchmarks with a policy.

A run is LeRobot's own ``lerobot-eval`` in a separate process, so the numbers are comparable with published
ones. Success is decided by the simulation, not by the policy or by this application.
"""

from __future__ import annotations

import json
import logging
import os
import re
import signal
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import psutil

from .client import LeRobotWorker, WorkerError, find_python, shared_worker

logger = logging.getLogger(__name__)

_PROGRESS = re.compile(r"(\d+)/(\d+)")


class BenchmarkRunner:
    """Starts, stops and lists benchmark runs. One runs at a time, because each needs much memory.

    Args:
        config: ``AppConfig``.
        worker: Replaces the shared LeRobot process in tests.
        command: Replaces ``python -m lerobot.scripts.lerobot_eval`` in tests.
    """

    def __init__(self, config: Any, worker: LeRobotWorker | None = None, command: list[str] | None = None):
        self.config = config
        self.worker = worker
        self._command = command
        self._lock = threading.Lock()
        self._process: subprocess.Popen[bytes] | None = None
        self._current = ""

    @property
    def folder(self) -> Path:
        path: Path = self.config.data_path("lerobot_eval")
        return path

    def environments(self) -> dict[str, Any]:
        """Every simulation type of this LeRobot with its options (``types``)."""
        worker = self.worker or shared_worker(self.config, role="data")
        types: dict[str, Any] = worker.call("env_types", timeout_s=120.0)
        return types

    def start(
        self,
        policy: str,
        env_type: str,
        *,
        revision: str = "",
        device: str = "",
        episodes: int = 10,
        seed: int = 1000,
        options: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Start a run and return its record.

        Args:
            policy: Policy on the Hub or in a folder.
            env_type: One of :meth:`environments`, such as ``pusht``.
            options: Settings of that environment, such as ``{"task": "libero_10"}``.

        Raises:
            WorkerError: ``busy``, ``low_memory``, ``lerobot_missing`` or ``invalid_option``.
        """
        options = dict(options or {})
        for name in (env_type, *options):
            if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.]*", name):
                raise WorkerError("invalid_option", f"{name!r} is not a valid name.")
        if not policy or episodes < 1:
            raise WorkerError("invalid_option", "Choose a policy and at least one episode.")
        if options.get("trust_remote_code") and not self.config.lerobot.trust_simulation_code:
            raise WorkerError(
                "untrusted_code",
                "This simulation runs program code from the Hub. Read that code first, then allow it under "
                "Settings, LeRobot.",
            )
        command = self._command or [find_python(self.config.lerobot.python), "-m", "lerobot.scripts.lerobot_eval"]
        with self._lock:
            if self._process is not None and self._process.poll() is None:
                raise WorkerError("busy", "A benchmark is already running. Stop it or wait for it.")
            needed, free = self.config.vla.required_free_ram_mb, psutil.virtual_memory().available / 1e6
            if free < needed:
                raise WorkerError(
                    "low_memory", f"A benchmark needs about {needed} MB of memory and {free:.0f} MB is free."
                )
            run_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
            folder = self.folder / run_id
            folder.mkdir(parents=True)
            arguments = {
                "policy.path": policy,
                "policy.pretrained_revision": revision,
                "policy.device": device,
                "env.type": env_type,
                **{f"env.{k}": v for k, v in options.items()},
                "eval.n_episodes": episodes,
                "eval.batch_size": 1,
                "eval.use_async_envs": False,
                "seed": seed,
                "output_dir": folder / "output",
            }
            command = [*command, *(f"--{k}={_text(v)}" for k, v in arguments.items() if v not in (None, ""))]
            record = {
                "id": run_id,
                "policy": policy,
                "revision": revision,
                "environment": env_type,
                "options": options,
                "episodes": episodes,
                "seed": seed,
                "started_at": time.time(),
                "state": "running",
            }
            env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
            env.setdefault("MUJOCO_GL", "egl")
            with (folder / "log.txt").open("wb") as log:
                # Its own process group, because simulations start more processes.
                process = subprocess.Popen(command, stdout=log, stderr=log, env=env, start_new_session=True)
            _write(folder, record)
            self._process, self._current = process, run_id
        threading.Thread(target=self._watch, args=(process, folder), name="lerobot-eval", daemon=True).start()
        return record

    def _watch(self, process: subprocess.Popen[bytes], folder: Path) -> None:
        code = process.wait()
        with self._lock:
            record = _read(folder)
            if record.get("state") != "running":
                return
            finished = code == 0 and (folder / "output" / "eval_info.json").is_file()
            record.update(state="finished" if finished else "failed", finished_at=time.time())
            if not finished:
                record["message"] = _last_line(folder / "log.txt") or f"LeRobot ended with code {code}."
            _write(folder, record)

    def stop(self) -> None:
        """Stop the running benchmark. Episodes it finished are not counted."""
        with self._lock:
            process = self._process
            if process is None or process.poll() is not None:
                return
            folder = self.folder / self._current
            _write(folder, {**_read(folder), "state": "stopped", "finished_at": time.time()})
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(10.0)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()

    def get(self, run_id: str) -> dict[str, Any]:
        """A run with its results: success rate, videos and progress.

        Raises:
            WorkerError: ``not_found``.
        """
        folder = self.folder / Path(run_id).name
        record = _read(folder)
        if not record:
            raise WorkerError("not_found", f"There is no benchmark run {run_id!r}.")
        if record["state"] == "running" and (self._current != record["id"] or self._process is None):
            record["state"] = "stopped"  # the application was closed during the run
        if record["state"] == "running":
            done = _PROGRESS.findall(_tail(folder / "log.txt"))
            record["progress"] = [int(v) for v in done[-1]] if done else None
        record["videos"] = [str(p) for p in sorted((folder / "output").glob("**/*.mp4"))]
        info = folder / "output" / "eval_info.json"
        if info.is_file():
            data = json.loads(info.read_text())
            overall = data.get("overall") or {}
            record["success_percent"] = overall.get("pc_success")
            record["success_interval"] = overall.get("pc_success_ci95")
            record["average_reward"] = overall.get("avg_sum_reward")
            record["episodes_run"] = overall.get("n_episodes")
        return record

    def list(self, limit: int = 100) -> list[dict[str, Any]]:
        """Runs, newest first."""
        folders = sorted((p.parent for p in self.folder.glob("*/run.json")), reverse=True)
        return [self.get(p.name) for p in folders[:limit]]

    def close(self) -> None:
        self.stop()


def _text(value: Any) -> str:
    """A value the way LeRobot's command line reads it."""
    if isinstance(value, (bool, list, dict)):
        return json.dumps(value)
    return str(value)


def _write(folder: Path, record: dict[str, Any]) -> None:
    temporary = folder / "run.json.new"
    temporary.write_text(json.dumps(record, indent=2))
    temporary.replace(folder / "run.json")


def _read(folder: Path) -> dict[str, Any]:
    try:
        data = json.loads((folder / "run.json").read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _tail(path: Path, size: int = 4000) -> str:
    try:
        with path.open("rb") as f:
            f.seek(max(0, path.stat().st_size - size))
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


def _last_line(path: Path) -> str:
    lines = [line.strip() for line in re.split(r"[\r\n]", _tail(path)) if line.strip()]
    return lines[-1][:500] if lines else ""
