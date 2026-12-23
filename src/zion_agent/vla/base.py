"""The interface of everything that can move the robot by itself for one task.

Learned policies (:mod:`zion_agent.vla.policy`) are the main use. An execution goes through

    queued -> running -> succeeded | failed | timed_out | cancelled

``succeeded`` only means that the backend finished. Every finished execution carries
``needs_verification=True``, and the caller has to look at the scene and decide.

The ``demonstration`` backend is a scripted pick and place, not a learned policy. It exercises the same
steps without a model.
"""

from __future__ import annotations

import abc
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any


class VLAError(Exception):
    """Structured VLA error (``unavailable``, ``busy``, ``unsupported``,
    ``execution_failed``, ``timeout``, ``cancelled``, ``invalid_arguments``)."""

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}


class VLAStop(Exception):
    """Raised inside a backend when the execution must stop (cancel/timeout)."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason  # "cancelled" | "timed_out"


@dataclass
class VLARequest:
    """Delegation request passed to a VLA backend.

    Attributes:
        task: Natural-language manipulation instruction (e.g. "pick up the red cube").
        cameras: Camera names/ids to include as observations (None = all enabled).
        timeout_s: Wall-clock timeout for the whole execution.
        max_steps: Maximum action steps / control iterations.
        options: Backend-specific options.
        requested_by: Origin of the request (``tool``, ``ui``, ``llm``).
    """

    task: str
    cameras: list[str] | None = None
    timeout_s: float | None = None
    max_steps: int | None = None
    options: dict[str, Any] = field(default_factory=dict)
    requested_by: str = "tool"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VLAStepRecord:
    """One phase/step recorded during execution."""

    index: int
    phase: str
    status: str
    ts: float
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class VLAExecution:
    """State of one VLA execution (safe to serialise for tools/UI/events)."""

    id: str
    task: str
    backend: str
    backend_kind: str
    is_smolvla: bool = False
    state: str = "queued"
    progress: float = 0.0
    needs_verification: bool = False
    verified: bool | None = None
    message: str = ""
    error: dict[str, Any] | None = None
    result: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    steps: list[VLAStepRecord] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    timeout_s: float = 60.0
    max_steps: int = 1
    request: dict[str, Any] = field(default_factory=dict)

    @property
    def finished(self) -> bool:
        return self.state in ("succeeded", "failed", "timed_out", "cancelled")

    def to_dict(self, include_steps: bool = True) -> dict[str, Any]:
        d = {
            "execution_id": self.id,
            "task": self.task,
            "backend": self.backend,
            "backend_kind": self.backend_kind,
            "is_smolvla": self.is_smolvla,
            "state": self.state,
            "finished": self.finished,
            "progress": round(float(self.progress), 3),
            "needs_verification": self.needs_verification,
            "verified": self.verified,
            "message": self.message,
            "error": self.error,
            "result": self.result,
            "warnings": list(self.warnings),
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration_s": round((self.finished_at or time.time()) - (self.started_at or self.created_at), 3),
            "timeout_s": self.timeout_s,
            "max_steps": self.max_steps,
        }
        if include_steps:
            d["steps"] = [asdict(s) for s in self.steps]
        return d


class VLAHooks:
    """Cooperative control object given to a backend's ``run`` method.

    Backends call :meth:`check` between steps/actions; the manager sets the
    cancel/timeout flags from other threads.
    """

    def __init__(self, execution: VLAExecution, deadline: float):
        self.execution = execution
        self.deadline = deadline
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    @property
    def timed_out(self) -> bool:
        return time.monotonic() > self.deadline

    def check(self) -> None:
        """Raise :class:`VLAStop` if cancellation or timeout was requested."""
        if self._cancel.is_set():
            raise VLAStop("cancelled")
        if time.monotonic() > self.deadline:
            raise VLAStop("timed_out")

    def remaining_s(self) -> float:
        return max(0.0, self.deadline - time.monotonic())

    def progress(self, value: float, message: str | None = None) -> None:
        """Update progress in ``[0, 1]`` and optionally the status message."""
        self.execution.progress = float(min(1.0, max(0.0, value)))
        if message is not None:
            self.execution.message = message

    def log(self, phase: str, status: str = "ok", **detail: Any) -> None:
        """Record a bounded execution step (max 80 retained)."""
        if len(self.execution.steps) >= 80:
            return
        self.execution.steps.append(
            VLAStepRecord(index=len(self.execution.steps), phase=phase, status=status, ts=time.time(), detail=detail)
        )


@dataclass
class VLAStatus:
    """Status of the active VLA backend."""

    backend: str
    kind: str
    is_smolvla: bool
    available: bool
    loaded: bool
    reason: str = ""
    model_id: str = ""
    running_execution_id: str | None = None
    memory_mb_estimate: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class VLABackend(abc.ABC):
    """Abstract VLA execution backend.

    ``run`` is called on a worker thread and must block until the execution
    finishes, fails, is cancelled or times out.  It should call
    ``hooks.check()`` frequently, update ``hooks.progress`` / ``hooks.log``
    and raise :class:`~zion_agent.vla.base.VLAError` for failures.

    Return value: a dict that may contain ``state`` (default ``"succeeded"``),
    ``message``, ``result`` and ``warnings``.
    """

    name: str = "vla"
    kind: str = "generic"  # demonstration | lerobot_policy | remote_policy | mock
    is_smolvla: bool = False

    @property
    def is_loaded(self) -> bool:
        return True

    def load(self, *, force: bool = False) -> None:
        """Load model resources (no-op for backends without local weights)."""

    def unload(self) -> None:
        """Release model resources (no-op for remote/scripted backends)."""

    @abc.abstractmethod
    def status(self) -> VLAStatus:
        """Return availability/load status without loading weights."""

    @abc.abstractmethod
    def run(self, execution: VLAExecution, request: VLARequest, hooks: VLAHooks) -> dict[str, Any]:
        """Execute the delegated task (blocking)."""

    def cancel_running(self) -> None:
        """Optional backend hook to abort blocking I/O (e.g. close an HTTP call)."""
