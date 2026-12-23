"""VLA execution manager: lifecycle, timeouts, cancellation and verification notices.

One execution runs at a time (concurrent manipulation of the same robot is
unsafe).  Each execution runs on a daemon worker thread; the manager owns the
state machine and emits events:

* ``vla.started``            – execution began
* ``vla.progress`` (optional)– progress updates come from the execution record
* ``vla.finished``           – backend finished; ``needs_verification=True``
* ``vla.failed`` / ``vla.timed_out`` / ``vla.cancelled``

When a backend reports ``succeeded`` the manager **never** marks the underlying
task as achieved.  It sets ``needs_verification=True``, emits ``vla.finished``
with a verification notice and keeps the execution queryable through
``wam_status`` / ``wam_wait`` so the agent can inspect the environment and
verify the outcome itself.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections import deque
from typing import Any, Callable

from ..config import AppConfig, PolicyProfile
from ..events import Event, EventBus
from ..lerobot_bridge.client import LeRobotWorker, WorkerError, shared_worker
from ..lerobot_bridge.datasets import DatasetBrowser
from ..resources import MemoryMonitor
from .base import (
    VLABackend,
    VLAError,
    VLAExecution,
    VLAHooks,
    VLARequest,
    VLAStatus,
    VLAStop,
)
from .demonstration import DemonstrationVLABackend
from .policy import LeRobotPolicyBackend, PolicyBackend, RemotePolicyBackend
from .replay import ReplayBackend

logger = logging.getLogger(__name__)

VLA_BACKENDS = ("none", "demonstration", "lerobot", "remote", "mock")


class MockVLABackend(VLABackend):
    """Controllable fake VLA backend for tests (no robot motion)."""

    name = "mock_vla"
    kind = "mock"
    is_smolvla = False
    model_id = "mock-vla (NOT SmolVLA)"

    def __init__(
        self,
        *,
        duration_s: float = 0.02,
        steps: int = 3,
        fail_with: str | None = None,
        state: str = "succeeded",
        available: bool = True,
        loaded: bool = False,
    ):
        self.duration_s = float(duration_s)
        self.steps = int(steps)
        self.fail_with = fail_with
        self.result_state = state
        self.available = available
        self._loaded = loaded
        self.unload_calls = 0
        self.load_calls = 0

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self, *, force: bool = False) -> None:
        self.load_calls += 1
        self._loaded = True

    def unload(self) -> None:
        self.unload_calls += 1
        self._loaded = False

    def status(self) -> VLAStatus:
        return VLAStatus(
            backend=self.name,
            kind=self.kind,
            is_smolvla=False,
            available=self.available,
            loaded=self._loaded,
            reason="mock backend" if self.available else "mock backend unavailable",
            model_id=self.model_id,
        )

    def run(self, execution: VLAExecution, request: VLARequest, hooks: VLAHooks) -> dict[str, Any]:
        n = max(1, self.steps)
        per = self.duration_s / n
        for i in range(n):
            hooks.check()
            time.sleep(max(0.0, per))
            hooks.progress((i + 1) / n, f"mock step {i + 1}/{n}")
            hooks.log("mock_step", "ok", index=i + 1)
        hooks.check()
        if self.fail_with:
            raise VLAError("execution_failed", self.fail_with)
        return {
            "state": self.result_state,
            "message": "Mock VLA execution finished; verification required.",
            "result": {"mock": True, "steps": n},
            "warnings": ["Mock VLA backend for tests only."],
        }


class VLAManager:
    """Starts, tracks, cancels and notifies VLA executions.

    Args:
        config: Application config (``config.vla``).
        event_bus: Optional event bus for ``vla.*`` events.
        session_id: Session id stamped on events.
        context_provider: Callable returning ``{"robot", "cameras", "perception"}``
            for the currently selected robot (used by demonstration/remote/local backends).
        monitor: Memory monitor for local SmolVLA admission checks.
        data_dir: Unused placeholder kept for symmetry with other managers.
    """

    def __init__(
        self,
        config: AppConfig,
        event_bus: EventBus | None = None,
        session_id: str = "",
        context_provider: Callable[[], dict[str, Any]] | None = None,
        monitor: MemoryMonitor | None = None,
        data_dir: Any = None,
    ):
        self.config = config
        self.cfg = config.vla
        self.events = event_bus
        self.session_id = session_id
        self._ctx = context_provider or (lambda: {})
        self.monitor = monitor or MemoryMonitor()
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._executions: dict[str, VLAExecution] = {}
        self._order: deque[str] = deque(maxlen=40)
        self._hooks: dict[str, VLAHooks] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._active_id: str | None = None
        self.lerobot_worker: LeRobotWorker | None = None  # replaced in tests
        self._backend: VLABackend | None = self._build_backend(self.cfg.backend)

    # -- events ------------------------------------------------------------- #

    def _emit(self, kind: str, data: dict[str, Any]) -> None:
        if self.events is not None:
            self.events.publish(Event(kind=kind, data=data, source="vla", session_id=self.session_id))

    # -- backend management ------------------------------------------------- #

    def _build_backend(self, name: str) -> VLABackend | None:
        name = (name or "none").lower()
        cfg = self.cfg
        self._built = name
        if name == "none":
            return None
        if name == "demonstration":
            return DemonstrationVLABackend(self._ctx)
        if name == "remote":
            return RemotePolicyBackend(cfg, self._ctx)
        if name == "lerobot":
            worker = self.lerobot_worker or shared_worker(self.config, role="policy")
            return LeRobotPolicyBackend(cfg, worker, self._ctx)
        if name == "mock":
            return MockVLABackend()
        raise VLAError("invalid_arguments", f"Unknown VLA backend {name!r}. Valid: {VLA_BACKENDS}")

    @property
    def backend(self) -> VLABackend | None:
        return self._backend

    @property
    def enabled(self) -> bool:
        """Whether a policy backend is switched on. Models see the policy tools only then."""
        return self._backend is not None

    def set_backend(self, name: str) -> dict[str, Any]:
        """Switch the active VLA backend (refused while an execution is running)."""
        name = (name or "none").lower()
        if name not in VLA_BACKENDS:
            raise VLAError("invalid_arguments", f"Unknown VLA backend {name!r}. Valid: {VLA_BACKENDS}")
        with self._lock:
            if self._active_id is not None:
                raise VLAError("busy", f"Execution {self._active_id} is still running; wait or cancel it first.")
            if self._backend is not None:
                try:
                    self._backend.unload()
                except Exception:  # pragma: no cover
                    logger.exception("Error unloading previous VLA backend")
            self.cfg.backend = name
            self._backend = self._build_backend(name)
        status = self.status()
        self._emit("vla.backend_changed", {"backend": name, "status": status})
        return status

    def apply_config(self) -> None:
        """Use changed settings. A loaded policy stays loaded unless its own settings changed."""
        self.cfg = self.config.vla
        backend = self._backend
        wanted = (self.cfg.backend or "none").lower()
        if isinstance(backend, PolicyBackend) and backend.name == wanted:
            backend.config = self.cfg
        elif self._active_id is None and wanted != self._built:
            self.set_backend(wanted)

    def start_replay(
        self, dataset: str, episode: int, *, arm: str = "", units: str = "robot", speed: float = 1.0, **task: Any
    ) -> dict[str, Any]:
        """Move the robot through the recorded actions of a LeRobot dataset's episode.

        Args:
            dataset: Dataset on the Hub or its folder.
            arm: Arm to move when the recording does not name one.
            units: Units of the recording, as in :class:`~zion_agent.config.PolicyProfile`.
            speed: 1 is the recorded speed. Faster than recorded is refused.
            task: ``origin`` and ``timeout_s`` of :meth:`start_task`.
        """
        if not 0.05 <= speed <= 1.0:
            raise VLAError("invalid_arguments", "speed must be between 0.05 and 1.")
        datasets = DatasetBrowser(self.config, self.lerobot_worker)
        try:
            profile = PolicyProfile(name="replay", path=dataset, arm=arm, units=units)
            info = datasets.describe(dataset, limit=1)
            length = len(datasets.episode(dataset, episode)["timestamps"])
        except ValueError as exc:
            raise VLAError("invalid_arguments", str(exc)) from exc
        except WorkerError as exc:
            raise VLAError("unavailable", exc.message, {"code": exc.code}) from exc
        profile.control_fps = max(0.1, info["fps"] * speed)
        runner = ReplayBackend(self.cfg, datasets, profile, episode, self._ctx)
        task.setdefault("timeout_s", min(3600.0, length / profile.control_fps * 1.5 + 60.0))
        return self.start_task(
            f"Replay episode {episode} of {dataset}", max_steps=min(length, 10000), runner=runner, **task
        )

    def select_policy(self, name: str) -> None:
        """Choose one of the configured policies. It loads when it is used."""
        names = [p.name for p in self.cfg.policies]
        if name not in names:
            raise VLAError(
                "invalid_arguments", f"No policy is called {name!r}. Available: {', '.join(names) or 'none'}."
            )
        with self._lock:
            if self._active_id is not None and name != self.cfg.active_policy().name:
                raise VLAError("busy", f"Execution {self._active_id} is still running; wait or cancel it first.")
            self.cfg.policy = name

    def cancel_active(self) -> None:
        """Cancel the running execution, if any. A stopped robot must not be moved on by its policy.

        Takes no lock, because an emergency stop must not wait for one.
        """
        hooks = self._hooks.get(self._active_id or "")
        if hooks is not None:
            hooks.cancel()

    def status(self) -> dict[str, Any]:
        """Status of the active backend plus running execution info."""
        if self._backend is None:
            st = VLAStatus(
                backend="none",
                kind="none",
                is_smolvla=False,
                available=False,
                loaded=False,
                reason="VLA delegation is disabled (backend='none').",
            )
        else:
            try:
                st = self._backend.status()
            except Exception as exc:  # pragma: no cover
                st = VLAStatus(
                    backend=self.cfg.backend,
                    kind="error",
                    is_smolvla=False,
                    available=False,
                    loaded=False,
                    reason=f"status failed: {exc}",
                )
        d = st.to_dict()
        d["configured_backend"] = self.cfg.backend
        active = self.cfg.active_policy()
        d["policies"] = [
            {"name": p.name, "description": p.description, "path": p.path, "selected": p.name == active.name}
            for p in self.cfg.policies
        ]
        with self._lock:
            d["running_execution_id"] = self._active_id
            d["recent_executions"] = len(self._order)
        return d

    def load(self, *, force: bool = False) -> dict[str, Any]:
        """Load the active backend (raises :class:`VLAError` on failure)."""
        if self._backend is None:
            raise VLAError("unavailable", "No VLA backend is configured.")
        self._backend.load(force=force)
        return self.status()

    def unload(self) -> dict[str, Any]:
        """Unload the active backend."""
        if self._backend is not None:
            self._backend.unload()
        return self.status()

    # -- execution ---------------------------------------------------------- #

    def start_task(
        self,
        task: str | VLARequest,
        *,
        origin: str = "tool",
        timeout_s: float | None = None,
        max_steps: int | None = None,
        cameras: list[str] | None = None,
        options: dict[str, Any] | None = None,
        policy: str = "",
        runner: VLABackend | None = None,
    ) -> dict[str, Any]:
        """Start a delegated task asynchronously and return the execution record.

        Raises:
            VLAError: ``invalid_arguments`` (empty task), ``unavailable`` (no
                backend / backend not available), ``busy`` (another execution
                is running).
        """
        if isinstance(task, VLARequest):
            req = task
            req.requested_by = req.requested_by or origin
        else:
            req = VLARequest(
                task=task,
                cameras=cameras,
                timeout_s=timeout_s,
                max_steps=max_steps,
                options=dict(options or {}),
                requested_by=origin,
            )
        req.task = (req.task or "").strip()
        if not req.task:
            raise VLAError("invalid_arguments", "task must be a non-empty natural-language instruction.")
        if policy:
            self.select_policy(policy)
        with self._lock:
            backend = runner or self._backend
            if backend is None:
                raise VLAError("unavailable", "VLA delegation is disabled (backend='none').")
            if self._active_id is not None:
                raise VLAError(
                    "busy",
                    f"VLA execution {self._active_id} is still running.",
                    {"running_execution_id": self._active_id},
                )
            st = backend.status()
            if not st.available:
                raise VLAError("unavailable", f"VLA backend {backend.name!r} is not available: {st.reason}")
            eff_timeout = float(req.timeout_s if req.timeout_s is not None else self.cfg.max_duration_s)
            eff_steps = int(req.max_steps if req.max_steps is not None else self.cfg.max_steps)
            if not (0.1 <= eff_timeout <= 3600):
                raise VLAError("invalid_arguments", "timeout_s must be between 0.1 and 3600 seconds.")
            if not (1 <= eff_steps <= 10000):
                raise VLAError("invalid_arguments", "max_steps must be between 1 and 10000.")
            exec_id = "vla_" + uuid.uuid4().hex[:10]
            execution = VLAExecution(
                id=exec_id,
                task=req.task,
                backend=backend.name,
                backend_kind=backend.kind,
                is_smolvla=bool(backend.is_smolvla),
                state="queued",
                timeout_s=eff_timeout,
                max_steps=eff_steps,
                request=req.to_dict(),
            )
            hooks = VLAHooks(execution, time.monotonic() + eff_timeout)
            self._executions[exec_id] = execution
            self._order.append(exec_id)
            # Drop oldest finished records beyond the bounded order.
            for old in list(self._executions):
                if old not in self._order:
                    self._executions.pop(old, None)
            self._hooks[exec_id] = hooks
            self._active_id = exec_id
            self._cond.notify_all()
        self._emit(
            "vla.started",
            {
                "execution_id": exec_id,
                "task": req.task,
                "backend": backend.name,
                "backend_kind": backend.kind,
                "is_smolvla": bool(backend.is_smolvla),
                "timeout_s": eff_timeout,
                "max_steps": eff_steps,
                "requested_by": req.requested_by,
            },
        )
        thread = threading.Thread(
            target=self._worker,
            args=(execution, req, hooks, backend),
            name=f"vla-{exec_id}",
            daemon=True,
        )
        with self._lock:
            self._threads[exec_id] = thread
        thread.start()
        return execution.to_dict()

    def _worker(self, execution: VLAExecution, req: VLARequest, hooks: VLAHooks, backend: VLABackend) -> None:
        with self._lock:
            execution.state = "running"
            execution.started_at = time.time()
            execution.message = "Execution started"
        state = "failed"
        message = ""
        error: dict[str, Any] | None = None
        result: dict[str, Any] = {}
        warnings: list[str] = []
        try:
            out = backend.run(execution, req, hooks) or {}
            state = str(out.get("state", "succeeded"))
            if state not in ("succeeded", "failed"):
                state = "succeeded"
            message = str(out.get("message", "Execution finished; verification required."))
            result = dict(out.get("result") or {})
            warnings = list(out.get("warnings") or [])
            if state == "failed":
                error = {"code": "execution_failed", "message": message}
        except VLAStop as stop:
            state = "cancelled" if stop.reason == "cancelled" else "timed_out"
            message = (
                "Execution was cancelled."
                if state == "cancelled"
                else f"Execution exceeded its {execution.timeout_s:g} s timeout."
            )
            error = {"code": state, "message": message}
        except VLAError as exc:
            state = "timed_out" if exc.code == "timeout" else "failed"
            message = exc.message
            error = exc.to_dict()
        except Exception as exc:  # defensive: backend bug
            logger.exception("VLA backend crashed")
            state = "failed"
            message = f"VLA backend error: {type(exc).__name__}: {exc}"
            error = {"code": "internal_error", "message": message}
        finally:
            now = time.time()
            with self._lock:
                execution.state = state
                execution.finished_at = now
                if state == "succeeded":
                    # Never assume success: the main agent must verify the environment.
                    execution.needs_verification = True
                    execution.progress = 1.0
                    execution.message = message or "Execution finished. NOT verified: inspect the environment."
                elif state == "failed":
                    execution.needs_verification = False
                    execution.message = message or "Execution failed."
                else:
                    execution.needs_verification = False
                    execution.message = message
                execution.error = error
                execution.result = result
                execution.warnings = warnings
                if self._active_id == execution.id:
                    self._active_id = None
                self._hooks.pop(execution.id, None)
                self._threads.pop(execution.id, None)
                snapshot = execution.to_dict(include_steps=False)
            event_kind = {
                "succeeded": "vla.finished",
                "failed": "vla.failed",
                "timed_out": "vla.timed_out",
                "cancelled": "vla.cancelled",
            }[state]
            self._emit(
                event_kind,
                {
                    "execution_id": execution.id,
                    "task": execution.task,
                    "state": state,
                    "backend": execution.backend,
                    "backend_kind": execution.backend_kind,
                    "is_smolvla": execution.is_smolvla,
                    "needs_verification": execution.needs_verification,
                    "message": execution.message,
                    "error": error,
                    "result": {k: v for k, v in result.items() if not isinstance(v, (bytes, bytearray))},
                    "warnings": warnings,
                    "duration_s": snapshot["duration_s"],
                    "steps": len(execution.steps),
                },
            )
            if state == "succeeded":
                self._emit(
                    "vla.verification_required",
                    {
                        "execution_id": execution.id,
                        "task": execution.task,
                        "instruction": (
                            "The VLA execution finished. Capture fresh observations and verify that the "
                            "objective was actually achieved before marking any task complete."
                        ),
                    },
                )
            with self._lock:
                self._cond.notify_all()

    def get_execution(self, execution_id: str) -> dict[str, Any]:
        """Return an execution record (raises :class:`VLAError` ``not_found``)."""
        with self._lock:
            ex = self._executions.get(execution_id)
            if ex is None:
                raise VLAError(
                    "not_found", f"VLA execution {execution_id!r} does not exist.", {"known": list(self._executions)}
                )
            return ex.to_dict()

    def list_executions(self, limit: int = 10) -> list[dict[str, Any]]:
        """Most recent executions (newest first, without step lists)."""
        with self._lock:
            ids = list(self._order)[-max(1, int(limit)) :]
            return [self._executions[i].to_dict(include_steps=False) for i in reversed(ids) if i in self._executions]

    def wait(self, execution_id: str, timeout_s: float | None = None) -> dict[str, Any]:
        """Block until the execution finishes or ``timeout_s`` elapses.

        Returns the current record either way (check ``finished``/``state``).
        """
        deadline = None if timeout_s is None else time.monotonic() + max(0.0, float(timeout_s))
        with self._cond:
            ex = self._executions.get(execution_id)
            if ex is None:
                raise VLAError("not_found", f"VLA execution {execution_id!r} does not exist.")
            while not ex.finished:
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    self._cond.wait(remaining)
                else:
                    self._cond.wait(0.25)
            return ex.to_dict()

    def cancel(self, execution_id: str) -> dict[str, Any]:
        """Request cancellation of a running execution (cooperative)."""
        with self._lock:
            ex = self._executions.get(execution_id)
            if ex is None:
                raise VLAError("not_found", f"VLA execution {execution_id!r} does not exist.")
            hooks = self._hooks.get(execution_id)
            if ex.finished or hooks is None:
                return ex.to_dict()
            hooks.cancel()
            ex.message = "Cancellation requested"
            if self._backend is not None:
                try:
                    self._backend.cancel_running()
                except Exception:  # pragma: no cover
                    pass
            return ex.to_dict()

    def close(self) -> None:
        """Cancel any running execution and unload the backend."""
        with self._lock:
            active = self._active_id
        if active:
            try:
                self.cancel(active)
                self.wait(active, timeout_s=5.0)
            except Exception:  # pragma: no cover
                pass
        if self._backend is not None:
            try:
                self._backend.unload()
            except Exception:  # pragma: no cover
                pass
