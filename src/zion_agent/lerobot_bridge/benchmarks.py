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
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import psutil

from .client import LeRobotWorker, WorkerError, find_python, shared_worker

logger = logging.getLogger(__name__)

# LeRobot also counts the steps of each episode; only this bar counts episodes. It starts again for every task.
_PROGRESS = re.compile(r"Stepping through eval batches:[^|\r\n]*\|[^|\r\n]*\|\s*(\d+)/(\d+)")
# LeRobot registers these as simulations, but lerobot-eval cannot test a policy in them.
_NOT_BENCHMARKS = {
    "gym_manipulator": "it moves a real robot",
    "unitree_g1_mujoco": "it simulates the robot for LeRobot's own controllers, without a task that can succeed",
}


def _cameras(**names: str) -> dict[str, str]:
    prefix = "observation.images."
    return {prefix + simulation: prefix + policy for simulation, policy in names.items()}


# Camera names of LeRobot's own policies ``lerobot/smolvla_<simulation>``, from its benchmarks/benchmarks.yaml.
PUBLISHED_CAMERAS: dict[str, dict[str, str]] = {
    "libero": _cameras(image="camera1", image2="camera2"),
    "libero_plus": _cameras(image="camera1", image2="camera2"),
    "robocerebra": _cameras(image="camera1", wrist_image="camera2"),
    "metaworld": {"observation.image": "observation.images.camera1"},
    "robotwin": _cameras(head_camera="camera1", left_camera="camera2", right_camera="camera3"),
    "robocasa": _cameras(
        robot0_agentview_left="camera1", robot0_agentview_right="camera2", robot0_eye_in_hand="camera3"
    ),
    "vlabench": _cameras(image="camera1", second_image="camera2", wrist_image="camera3"),
}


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
        found: dict[str, Any] = worker.call("env_types", timeout_s=120.0)
        return {**found, "types": {k: v for k, v in found["types"].items() if k not in _NOT_BENCHMARKS}}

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
        cameras: dict[str, str] | None = None,
        max_steps: int = 0,
    ) -> dict[str, Any]:
        """Start a run and return its record.

        Args:
            policy: Policy on the Hub or in a folder.
            env_type: One of :meth:`environments`, such as ``pusht``.
            episodes: Episodes of each task. A suite such as ``libero_10`` has several tasks.
            options: Settings of that environment, such as ``{"task": "libero_10"}``. ``server.endpoint``
                uses a simulation that ``lerobot-env-server`` runs, such as ``tcp/127.0.0.1:7448``.
            cameras: The policy's name for each of the simulation's observations, where they differ. Empty
                uses :data:`PUBLISHED_CAMERAS` for LeRobot's own policies.
            max_steps: End each episode after this many steps, to test a setup; 0 leaves it to the simulation.

        Raises:
            WorkerError: ``busy``, ``low_memory``, ``lerobot_missing``, ``invalid_option``, ``untrusted_code``
                or ``wrong_simulation``.
        """
        options = dict(options or {})
        if not cameras and policy == f"lerobot/smolvla_{env_type}":
            cameras = PUBLISHED_CAMERAS.get(env_type)
        for name in (env_type, *options):
            if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.]*", name):
                raise WorkerError("invalid_option", f"{name!r} is not a valid name.")
        if not policy or episodes < 1:
            raise WorkerError("invalid_option", "Choose a policy and at least one episode.")
        if env_type in _NOT_BENCHMARKS:
            raise WorkerError("invalid_option", f"{env_type} is not a benchmark: {_NOT_BENCHMARKS[env_type]}.")
        if options.get("trust_remote_code") and not self.config.lerobot.trust_simulation_code:
            raise WorkerError(
                "untrusted_code",
                "This simulation runs program code from the Hub. Read that code first, then allow it under "
                "Settings, LeRobot.",
            )
        if env_type == "libero_plus" and not options.get("server.endpoint"):
            worker = self.worker or shared_worker(self.config, role="data")
            if not worker.call("libero_plus_installed", timeout_s=120.0):
                raise WorkerError(
                    "wrong_simulation",
                    "LeRobot's environment has the original LIBERO, and LeRobot would run that under the name of "
                    "LIBERO-plus. Run LIBERO-plus on a simulation server, see docs/lerobot_datasets.md.",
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
                "eval.max_episode_steps": max_steps or None,
                "rename_map": cameras or None,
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
                "cameras": dict(cameras or {}),
                "max_steps": max_steps,
                "episodes": episodes,
                "seed": seed,
                "started_at": time.time(),
                "state": "running",
            }
            env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
            if sys.platform == "linux":  # the only system with EGL
                env.setdefault("MUJOCO_GL", "egl")
            env.setdefault("TQDM_MININTERVAL", "5")  # seconds; keeps the log of a long run small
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
                record["message"] = _reason(folder / "log.txt") or f"LeRobot ended with code {code}."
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
            record.update(_progress(folder / "log.txt"))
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


def _progress(path: Path) -> dict[str, Any]:
    """Finished episodes of the current task (``progress``) and the number of that task, from 1 (``task_number``)."""
    try:
        bars = _PROGRESS.findall(path.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        bars = []
    counts = [(int(done), int(total)) for done, total in bars]
    if not counts:
        return {"progress": None, "task_number": 1}
    restarts = sum(after[0] < before[0] for before, after in zip(counts, counts[1:], strict=False))
    return {"progress": list(counts[-1]), "task_number": 1 + restarts}


def _reason(path: Path) -> str:
    """The last line of the log, with the names this application uses for LeRobot's options."""
    lines = [line.strip() for line in re.split(r"[\r\n]", _tail(path)) if line.strip()]
    return lines[-1][:500].replace("--rename_map", "Camera names") if lines else ""
