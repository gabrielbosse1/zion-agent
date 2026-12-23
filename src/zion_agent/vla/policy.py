"""Learned policies (ACT, diffusion, SmolVLA, pi0 and every other LeRobot type) as execution backends.

:class:`LeRobotPolicyBackend` runs the model on this computer in LeRobot's own process.
:class:`RemotePolicyBackend` asks ``scripts/vla_server.py`` on another one. In both cases the model only
suggests actions. This side reads the robot, applies its limits and sends the commands.
"""

from __future__ import annotations

import abc
import base64
import io
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

import numpy as np

from ..config import PolicyProfile, VLAConfig
from ..lerobot_bridge.client import LeRobotWorker, WorkerError
from ..robots.base import RobotError
from .base import VLABackend, VLAError, VLAExecution, VLAHooks, VLARequest, VLAStatus
from .binding import Binding, bind

DEFAULT_FPS = 5.0


class PolicyBackend(VLABackend):
    """The control loop shared by local and remote policies.

    Args:
        config: ``AppConfig.vla``.
        context_provider: Returns ``robots``, ``robot`` and ``cameras`` of the application.
    """

    def __init__(self, config: VLAConfig, context_provider: Callable[[], dict[str, Any]] | None = None):
        self.config = config
        self._ctx = context_provider or (lambda: {})
        self.spec: dict[str, Any] = {}
        self._loaded_profile: PolicyProfile | None = None

    @property
    def profile(self) -> PolicyProfile:
        return self.config.active_policy()

    @property
    def is_loaded(self) -> bool:
        return bool(self.spec) and self._loaded_profile == self.profile

    @property
    def is_smolvla(self) -> bool:  # type: ignore[override]
        return self.spec.get("type") == "smolvla"

    @abc.abstractmethod
    def _load(self, profile: PolicyProfile) -> dict[str, Any]:
        """Load the model and return its description."""

    @abc.abstractmethod
    def _predict(
        self, images: dict[str, np.ndarray], state: np.ndarray | None, task: str, limit_s: float
    ) -> np.ndarray:
        """Return the next actions, one row each."""

    @abc.abstractmethod
    def _reset(self) -> None:
        """Forget the previous task."""

    def load(self, *, force: bool = False) -> None:
        profile = self.profile
        if not profile.path:
            raise VLAError("unavailable", "Choose a policy first.")
        if force or not self.is_loaded:
            self.spec = self._load(profile)
            self._loaded_profile = profile

    def _details(self) -> dict[str, Any]:
        p = self.profile
        return {"policy": p.name, "path": p.path, "instruction": p.description, "spec": self.spec}

    def bind(self, cameras: list[str] | None = None) -> Binding:
        """Match the loaded policy with the robots and cameras in use."""
        ctx = self._ctx() or {}
        robots = dict(ctx.get("robots") or {})
        if not robots and ctx.get("robot") is not None:
            robots = {getattr(ctx["robot"], "arm_id", "main"): ctx["robot"]}
        if ctx.get("cameras") is None:
            raise VLAError("unavailable", "There are no cameras.")
        return bind(self.spec, self.profile, robots, ctx["cameras"], cameras)

    def _pictures(self, binding: Binding) -> dict[str, np.ndarray]:
        manager, images = self._ctx()["cameras"], {}
        for key, camera in binding.cameras.items():
            width, height = binding.sizes[key]
            frame = manager.capture(camera, width=width, height=height, emit_event=False)
            if frame.rgb is None:
                raise VLAError("execution_failed", f"Camera {camera} returned no picture.")
            images[key] = frame.rgb
        return images

    def run(self, execution: VLAExecution, request: VLARequest, hooks: VLAHooks) -> dict[str, Any]:
        started = time.monotonic()
        if not self.is_loaded:
            hooks.progress(0.0, "Loading the policy")
        self.load()
        hooks.deadline += time.monotonic() - started  # the time limit is for the task, not for loading
        execution.is_smolvla = self.is_smolvla
        binding = self.bind(request.cameras)
        profile = self.profile
        fps = profile.control_fps or self.config.control_fps or self.spec.get("fps") or DEFAULT_FPS
        dt = 1.0 / fps
        max_steps = int(request.max_steps or execution.max_steps)
        hooks.log("ready", "ok", policy=profile.path, fps=fps, cameras=binding.cameras, notes=binding.notes)
        self._reset()
        step = predictions = 0
        latency_ms = 0.0
        with ThreadPoolExecutor(len(binding.arms), thread_name_prefix="policy-arm") as pool:
            while step < max_steps:
                hooks.check()
                images, state = self._pictures(binding), binding.read_state()
                before = time.perf_counter()
                actions = self._predict(images, state, request.task, max(1.0, hooks.remaining_s()))
                latency_ms = round((time.perf_counter() - before) * 1000.0, 1)
                predictions += 1
                if len(actions) == 0:
                    raise VLAError("execution_failed", "The policy returned no actions.")
                if self.config.chunk_size:
                    actions = actions[: self.config.chunk_size]
                hooks.log("predict", "ok", actions=len(actions), latency_ms=latency_ms)
                for action in actions:
                    hooks.check()
                    self._move(binding, action, dt, pool)
                    step += 1
                    hooks.progress(min(0.99, step / max_steps), f"Step {step} of at most {max_steps}")
                    if step >= max_steps:
                        break
        return {
            "state": "succeeded",
            "message": f"The policy ran {step} steps. Nothing has checked whether the task was done.",
            "result": {
                "steps_executed": step,
                "prediction_chunks": predictions,
                "last_prediction_latency_ms": latency_ms,
                "model_id": self.spec.get("path") or profile.path,
                "revision": self.spec.get("revision", ""),
                "arms": binding.arms,
            },
            "warnings": binding.notes,
        }

    @staticmethod
    def _move(binding: Binding, action: Any, dt: float, pool: ThreadPoolExecutor) -> None:
        """Run one action on every arm at the same time. Returns after ``dt``."""

        def one(arm: str, targets: dict[str, float]) -> None:
            try:
                result = binding.robots[arm].stream_joints(targets, dt)
            except RobotError as exc:
                raise VLAError("execution_failed", f"{arm}: {exc.message}", {"code": exc.code}) from exc
            if not result.ok:
                raise VLAError("execution_failed", f"{arm}: {result.message}", dict(result.error or {}))

        moves = [pool.submit(one, arm, targets) for arm, targets in binding.targets(action).items()]
        for move in moves:
            move.result()


class LeRobotPolicyBackend(PolicyBackend):
    """A policy in LeRobot's process on this computer.

    It has a process of its own, so a model that runs out of memory cannot take a robot's connection with it.
    """

    name = "lerobot"
    kind = "lerobot_policy"

    def __init__(self, config: VLAConfig, worker: LeRobotWorker, context_provider: Any = None):
        super().__init__(config, context_provider)
        self.worker = worker

    def _call(self, op: str, limit_s: float, **args: Any) -> Any:
        try:
            return self.worker.call(op, timeout_s=limit_s, **args)
        except WorkerError as exc:
            if exc.code in ("worker_lost", "not_loaded"):
                self.spec = {}
            code = "timeout" if exc.code == "timeout" else "unavailable" if op == "policy_load" else "execution_failed"
            raise VLAError(code, exc.message, {"code": exc.code}) from exc

    def _load(self, profile: PolicyProfile) -> dict[str, Any]:
        spec: dict[str, Any] = self._call(
            "policy_load",
            self.config.load_timeout_s,
            path=profile.path,
            revision=profile.revision,
            device=profile.device,
            allow_low_memory=self.config.allow_low_memory,
        )
        self.worker.retain("policy")
        return spec

    def _predict(
        self, images: dict[str, np.ndarray], state: np.ndarray | None, task: str, limit_s: float
    ) -> np.ndarray:
        actions: np.ndarray = self._call("policy_predict", limit_s, images=images, state=state, task=task)
        return actions

    def _reset(self) -> None:
        self._call("policy_reset", 10.0)

    def unload(self) -> None:
        """Stop the process, which returns all of the model's memory."""
        self.spec = {}
        self.worker.close()

    def status(self) -> VLAStatus:
        reason = self.worker.problem() if not self.worker.running else ""
        path = self.profile.path
        if not path:
            reason = "Choose a policy first."
        return VLAStatus(
            backend=self.name,
            kind=self.kind,
            is_smolvla=self.is_smolvla,
            available=not reason,
            loaded=self.is_loaded and self.worker.running,
            reason=reason or ("Loaded." if self.is_loaded else "Loads when it is first used."),
            model_id=path,
            details=self._details(),
        )


class RemotePolicyBackend(PolicyBackend):
    """A policy on another computer, served by ``scripts/vla_server.py``."""

    name = "remote"
    kind = "remote_policy"

    def _request(self, method: str, path: str, body: dict[str, Any] | None = None, limit_s: float = 3.0) -> dict:
        import requests

        url = self.config.remote_url.rstrip("/") + path
        try:
            token = os.environ.get("ZION_AGENT_VLA_TOKEN", "")
            headers = {"Authorization": f"Bearer {token}"} if token else {}
            response = requests.request(method, url, json=body, headers=headers, timeout=limit_s)
            data = response.json()
        except requests.exceptions.Timeout as exc:
            raise VLAError("timeout", f"The policy server at {self.config.remote_url} did not answer in time.") from exc
        except requests.exceptions.ConnectionError as exc:
            raise VLAError("unavailable", f"No policy server answers at {self.config.remote_url}.") from exc
        except ValueError as exc:
            raise VLAError("invalid_response", "The policy server sent an answer that is not JSON.") from exc
        if response.status_code >= 400 or not isinstance(data, dict):
            error = data.get("error") if isinstance(data, dict) else None
            message = error.get("message") if isinstance(error, dict) else f"HTTP {response.status_code}"
            raise VLAError("execution_failed", f"The policy server reported: {message}")
        return data

    def _load(self, profile: PolicyProfile) -> dict[str, Any]:
        body = {"path": profile.path, "revision": profile.revision, "device": profile.device}
        spec: dict[str, Any] = self._request("POST", "/load", body, self.config.load_timeout_s)["spec"]
        return spec

    def _predict(
        self, images: dict[str, np.ndarray], state: np.ndarray | None, task: str, limit_s: float
    ) -> np.ndarray:
        from PIL import Image

        encoded = {}
        for key, image in images.items():
            buffer = io.BytesIO()
            Image.fromarray(image).save(buffer, format="JPEG", quality=90)
            encoded[key] = base64.b64encode(buffer.getvalue()).decode("ascii")
        body = {"task": task, "images": encoded, "state": None if state is None else [float(v) for v in state]}
        reply = self._request("POST", "/predict", body, min(self.config.remote_timeout_s, limit_s))
        try:
            return np.asarray(reply["actions"], dtype=np.float32)
        except (KeyError, ValueError) as exc:
            raise VLAError("invalid_response", "The policy server returned no usable actions.") from exc

    def _reset(self) -> None:
        self._request("POST", "/reset", {}, 10.0)

    def unload(self) -> None:
        self.spec = {}
        try:
            self._request("POST", "/unload", {}, 10.0)
        except VLAError:
            pass  # the server is gone, and the model with it

    def status(self) -> VLAStatus:
        reason, health = "", {}
        try:
            health = self._request("GET", "/health")
        except VLAError as exc:
            reason = exc.message
        if not self.profile.path:
            reason = reason or "Choose a policy first."
        details = {**self._details(), "url": self.config.remote_url, "ram_mb": health.get("ram_mb")}
        loaded = self.is_loaded and bool(health.get("loaded"))
        return VLAStatus(
            backend=self.name,
            kind=self.kind,
            is_smolvla=self.is_smolvla,
            available=not reason,
            loaded=loaded,
            reason=reason or ("Loaded." if loaded else "Loads when it is first used."),
            model_id=self.profile.path,
            details=details,
        )
