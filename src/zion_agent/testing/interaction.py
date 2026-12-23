"""Manual / autonomous LLM-POV interaction session.

A :class:`POVSession` reproduces exactly the model-facing interface used by the
production :class:`~zion_agent.agent.loop.AgentSession`:

* the same system prompt builder and live task context,
* the same initial user observation message and environment snapshot,
* the same registered tool definitions and provider-dialect schemas,
* the same ``ToolRegistry.execute`` validation/safety/execution path,
* the same ``llm_images`` attachment behaviour for vision-capable providers.

A human operator (UI/API) or the autonomous tester can submit assistant text or
one or more structured tool calls through this session.  Every request, message,
tool call, raw result, observation reference and execution error is recorded so
the interaction can be inspected, exported and replayed.

No simulator ground truth or privileged engine object is reachable from this
session; the model-facing context is built only from the harness prompt
builders, ``environment_snapshot()`` and tool results.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from ..agent.model_interface import (
    build_initial_user_message,
    build_system_prompt_now,
    call_from_dict,
    collect_tool_images,
    result_to_tool_message,
)
from ..context import estimate_tokens
from ..events import Event, json_dumps
from ..llm.base import LLMMessage, LLMResponse, LLMToolCall, LLMUsage
from ..llm.normalize import normalize_tool_schemas
from ..tools.base import ToolContext, ToolResult

_INSPECTABLE_TOOLS = {
    "get_image",
    "get_depth_map",
    "localize_object",
    "get_segmentation_overlay",
    "probe_geometry",
    "get_camera_list",
    "get_camera_intrinsics",
    "get_perception_status",
    "get_tracked_objects",
    "get_robot_state",
    "get_joint_positions",
    "get_tcp_pose",
    "get_robot_status",
    "get_robot_capabilities",
    "get_workspace",
    "get_effort",
    "get_end_effector_config",
    "solve_ik",
    "check_collision",
    "plan_trajectory",
    "grasp_object",
    "grip_by_sight",
    "verify_grasp",
    "configure_end_effector",
    "get_environment_state",
}


def _is_inspectable_tool(name: str, data: dict[str, Any]) -> bool:
    if name in _INSPECTABLE_TOOLS:
        return True
    return any(k in data for k in ("overlay_path", "source_image_path", "saved_path", "npy_path", "instances"))


def _observation_kind(name: str) -> str:
    if name == "get_depth_map":
        return "depth_map"
    if name == "get_image":
        return "camera_image"
    if name == "probe_geometry":
        return "surface_geometry"
    if name in ("localize_object", "get_segmentation_overlay"):
        return "segmentation"
    if name in ("solve_ik", "check_collision", "plan_trajectory"):
        return "motion_planning"
    if name in ("get_robot_state", "get_joint_positions", "get_tcp_pose"):
        return "robot_state"
    return "tool_observation"


_RAW_MESSAGE_FIELDS = ("role", "content", "tool_calls", "tool_call_id", "name", "images")


class POVError(Exception):
    """Structured error raised by POVSession operations."""

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}


def message_to_raw(message: LLMMessage, *, include_image_data: bool = True) -> dict[str, Any]:
    """Serialise an :class:`LLMMessage` preserving roles, boundaries and images.

    Unlike :meth:`LLMMessage.to_dict` (intended for logs), this includes the full
    multimodal payload by default.  When ``include_image_data`` is False image
    entries carry ``data_omitted: true`` instead of silently dropping the field.
    """
    out: dict[str, Any] = {"role": message.role, "content": message.content}
    if message.tool_calls:
        out["tool_calls"] = [
            {
                "id": c.id,
                "name": c.name,
                "arguments": c.arguments,
                "raw_arguments": c.raw_arguments,
                "parse_error": c.parse_error,
            }
            for c in message.tool_calls
        ]
    if message.tool_call_id is not None:
        out["tool_call_id"] = message.tool_call_id
    if message.name is not None:
        out["name"] = message.name
    if message.images:
        imgs: list[dict[str, Any]] = []
        for im in message.images:
            entry: dict[str, Any] = {"media_type": im.get("media_type", "image/jpeg")}
            for key in ("path", "kind", "caption"):
                if key in im:
                    entry[key] = im[key]
            if include_image_data and "data" in im:
                entry["data"] = im.get("data", "")
                entry["base64_length"] = len(entry["data"])
            else:
                entry["base64_length"] = len(im.get("data", ""))
                entry["data_omitted"] = True
            imgs.append(entry)
        out["images"] = imgs
    return out


class POVSession:
    """One model-facing interaction session (manual or autonomous).

    Args:
        harness: :class:`~zion_agent.app.HarnessApp` (or compatible double).
        session_id: Optional explicit id (generated when omitted).
        execution_lock: Optional lock serialising mutating tool execution across
            concurrent sessions on the shared robot.
        origin: ToolContext origin recorded on tool calls (default ``"llm"`` so
            manual calls are indistinguishable from model calls).
        metadata: Optional JSON-serialisable metadata (e.g. ``manual=True``).
    """

    def __init__(
        self,
        harness: Any,
        *,
        session_id: str | None = None,
        execution_lock: threading.RLock | None = None,
        origin: str = "llm",
        metadata: dict[str, Any] | None = None,
    ):
        self.harness = harness
        self.session_id = session_id or "pov_" + uuid.uuid4().hex[:12]
        self.execution_lock = execution_lock or threading.RLock()
        self.origin = origin
        self.metadata: dict[str, Any] = dict(metadata or {})
        self._lock = threading.RLock()
        self.status = "new"  # new | active | ended | interrupted
        self.objective = ""
        self.take_over = False
        self.created_at = time.time()
        self.updated_at = self.created_at
        self.started_at = 0.0
        self.ended_at = 0.0
        self.stop_reason = ""
        self.final_text = ""
        self.messages: list[LLMMessage] = []
        self.env: dict[str, Any] | None = None
        self.tool_call_trace: list[dict[str, Any]] = []
        self.turn_requests: list[dict[str, Any]] = []
        self._prompt_store: list[str] = []
        self._prompt_index: dict[str, int] = {}
        self._tools_cache: list[dict[str, Any]] | None = None
        self.usage = LLMUsage.unavailable()
        self.usage_records: list[dict[str, Any]] = []
        self.resets: list[dict[str, Any]] = []
        self.interrupt_reason = ""
        self._interrupt_event = threading.Event()
        self._last_request_key: tuple[Any, ...] | None = None
        # Optional per-turn training annotations (label/phase/loss-mask hints);
        # recording hook only — never sent to the model.
        self.training_annotations: list[dict[str, Any]] = []

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #

    def start(self, objective: str, *, take_over: bool = False, include_environment: bool = True) -> dict[str, Any]:
        """Start a fresh interaction (or take over the existing harness task).

        ``take_over=True`` uses the objective already persisted in the harness
        TODO/context state when ``objective`` is empty, and keeps the existing
        TODO/context history in the model-facing system prompt.
        """
        with self._lock:
            if self.status == "active":
                raise POVError("session_active", "Session is already active; end, interrupt or reset it first.")
            obj = str(objective or "").strip()
            if take_over:
                obj = obj or str(self.harness.todo_manager.get_objective() or "").strip()
                if not obj:
                    try:
                        obj = str(self.harness.context_manager.state.objective or "").strip()
                    except Exception:
                        obj = ""
                if not obj:
                    raise POVError("invalid_objective", "No existing objective to take over; provide an objective.")
            if not obj:
                raise POVError("invalid_objective", "Objective must not be empty.")
            self.objective = obj
            self.take_over = bool(take_over)
            self.status = "active"
            self.started_at = time.time()
            self.updated_at = self.started_at
            self.ended_at = 0.0
            self.stop_reason = ""
            self.final_text = ""
            self.messages = []
            self.tool_call_trace = []
            self.turn_requests = []
            self._last_request_key = None
            self.usage = LLMUsage.unavailable()
            self.usage_records = []
            self.training_annotations = []
            self._interrupt_event.clear()
            self.interrupt_reason = ""
            self._tools_cache = None
            # Match production AgentSession setup exactly.
            self.harness.todo_manager.set_objective(obj)
            self.harness.context_manager.ingest(
                self.harness.make_event("todo.objective_set", {"objective": obj}, "agent")
            )
            user_text, env = build_initial_user_message(self.harness, obj, include_environment=include_environment)
            self.env = env
            self.messages.append(LLMMessage(role="user", content=user_text))
            self._record_request()
            event = self._emit(
                "testing.session_started",
                {
                    "objective": obj,
                    "take_over": bool(take_over),
                    "manual": bool(self.metadata.get("manual")),
                },
            )
            self._persist()
            return {
                "session_id": self.session_id,
                "objective": obj,
                "status": self.status,
                "take_over": bool(take_over),
                "event_id": event.id,
            }

    def _require_active(self) -> None:
        if self.status != "active":
            raise POVError("session_not_active", f"Session {self.session_id} is {self.status!r}, not active.")

    def interrupt(self, reason: str = "operator_interrupt") -> dict[str, Any]:
        """Interrupt the current interaction; no further responses execute."""
        with self._lock:
            if self.status == "active":
                self.status = "interrupted"
                self.interrupt_reason = str(reason)
                self.stop_reason = "interrupted"
                self.ended_at = time.time()
                self.updated_at = self.ended_at
                self._interrupt_event.set()
                self._emit("testing.session_interrupted", {"reason": self.interrupt_reason})
                self._persist()
            return {"session_id": self.session_id, "status": self.status, "reason": self.interrupt_reason}

    def reset(
        self, objective: str | None = None, *, take_over: bool = False, include_environment: bool = True
    ) -> dict[str, Any]:
        """Archive the current interaction and start a fresh one in this session id."""
        with self._lock:
            archive = {
                "ts": time.time(),
                "objective": self.objective,
                "status": self.status,
                "stop_reason": self.stop_reason,
                "turns": len(self.turn_requests),
                "tool_calls": len(self.tool_call_trace),
                "final_text": self.final_text,
                "messages": [message_to_raw(m) for m in self.messages],
            }
            self.resets.append({"archive": archive, "objective": objective})
            previous = self.objective
            self.status = "new"
            self._interrupt_event.clear()
            obj = objective if objective is not None else previous
            out = self.start(obj, take_over=take_over, include_environment=include_environment)
            self._emit("testing.session_reset", {"objective": self.objective, "resets": len(self.resets)})
            return out

    def _finish(self, stop_reason: str, final_text: str) -> None:
        self.status = "ended"
        self.stop_reason = stop_reason
        self.final_text = final_text
        self.ended_at = time.time()
        self.updated_at = self.ended_at
        self._emit(
            "testing.session_ended",
            {
                "objective": self.objective,
                "stop_reason": stop_reason,
                "final_text": final_text[:2000],
                "turns": len(self.turn_requests),
                "tool_calls": len(self.tool_call_trace),
            },
        )
        self._persist()

    # ------------------------------------------------------------------ #
    # Model request construction
    # ------------------------------------------------------------------ #

    def _active_provider(self) -> Any:
        llm = getattr(self.harness, "llm", None)
        return getattr(llm, "provider", None)

    def current_tools(self) -> list[dict[str, Any]]:
        """Serialisable canonical definitions of every model-facing registered tool."""
        if self._tools_cache is None:
            from ..sim2real import sanitize_tool_definition

            self._tools_cache = [sanitize_tool_definition(t.to_dict()) for t in self.harness.tool_registry.list()]
        return self._tools_cache

    def _provider_info(self) -> dict[str, Any]:
        provider = self._active_provider()
        if provider is None:
            return {
                "name": "none",
                "model": "",
                "configured": False,
                "available": False,
                "reason": "No reasoning LLM provider is active (manual operator is the model).",
                "capabilities": {},
            }
        try:
            return provider.info().to_dict()
        except Exception as exc:  # pragma: no cover - defensive
            return {
                "name": getattr(provider, "name", "unknown"),
                "model": getattr(provider, "model", ""),
                "configured": False,
                "available": False,
                "reason": str(exc),
                "capabilities": {},
            }

    def _dialect_tools(self, tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        provider = self._active_provider()
        caps = getattr(provider, "capabilities", None)
        dialect = getattr(caps, "tool_schema_dialect", "openai") or "openai"
        try:
            return normalize_tool_schemas(tools, dialect)
        except Exception:
            return normalize_tool_schemas(tools, "openai")

    def _wire_request(
        self, system_prompt: str, messages_raw: list[dict[str, Any]], tools_canonical: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Best-effort exact wire-format preview for the active provider dialect.

        Contains no credentials/headers.  Messages stay in the canonical shape
        plus their provider encoding when the active provider exposes an
        encoder; this is what the inspection interface shows as model-facing.
        """
        provider = self._active_provider()
        dialect = getattr(getattr(provider, "capabilities", None), "tool_schema_dialect", "openai") or "openai"
        wire: dict[str, Any] = {
            "dialect": dialect,
            "messages_canonical": messages_raw,
            "tools": self._dialect_tools(tools_canonical),
            "note": "Provider-encoded request as constructed from the canonical messages; no auth headers included.",
        }
        if provider is not None and hasattr(provider, "_encode_messages"):
            try:
                # Rebuild LLMMessage objects from the live history for encoders.
                system, encoded = provider._encode_messages(self._live_request_messages(system_prompt))
                if isinstance(encoded, list):
                    wire["messages_provider_encoded"] = encoded
                if system:
                    wire["system_provider_encoded"] = system
            except Exception:
                pass
        return wire

    def _live_request_messages(self, system_prompt: str) -> list[LLMMessage]:
        return [LLMMessage(role="system", content=system_prompt), *self.messages]

    def request_llm_messages(self) -> list[LLMMessage]:
        """Return the live model-facing message list (system prompt + history)."""
        with self._lock:
            system_prompt = build_system_prompt_now(self.harness, env=self.env)
            return self._live_request_messages(system_prompt)

    def model_request(self) -> dict[str, Any]:
        """Return the exact current model-facing request (without inspection extras)."""
        with self._lock:
            if self.status == "new":
                raise POVError("session_not_started", "Start the session before requesting model input.")
            system_prompt = build_system_prompt_now(self.harness, env=self.env)
            messages = self._live_request_messages(system_prompt)
            messages_raw = [message_to_raw(m) for m in messages]
            tools = self.current_tools()
            provider_info = self._provider_info()
            ctx_estimate = estimate_tokens(
                {
                    "system": system_prompt,
                    "messages": messages_raw,
                    "tools": tools,
                }
            )
            window = int((provider_info.get("capabilities") or {}).get("context_window") or 0)
            reported_available = bool(self.usage.available)
            reported_total = self.usage.total_tokens if reported_available else None
            return {
                "provider": provider_info,
                "system_prompt": system_prompt,
                "messages": messages_raw,
                "tools": tools,
                "tools_provider_dialect": self._dialect_tools(tools),
                "wire_request": self._wire_request(system_prompt, messages_raw, tools),
                "context": {
                    "context_window": window,
                    "context_estimated_tokens": int(ctx_estimate),
                    "context_estimated": True,
                    "context_utilization_estimated": round(min(1.0, ctx_estimate / window), 4) if window > 0 else None,
                    "reported_usage": self.usage.to_dict() if reported_available else LLMUsage.unavailable().to_dict(),
                    "reported_usage_available": reported_available,
                    "reported_total_tokens": reported_total,
                    "note": (
                        "Provider-reported token counts are available for calls made by this session."
                        if reported_available
                        else "Unavailable: no provider usage was reported for this session; context size is an estimate."
                    ),
                },
            }

    def model_snapshot(self) -> dict[str, Any]:
        """Complete inspection snapshot split into model-facing and inspection-only data."""
        with self._lock:
            request = self.model_request()
            harness = self.harness
            context_payload = harness.context_manager.prompt_payload()
            context_summary = harness.context_manager.summary_text()
            ctx_state = harness.context_manager.state.to_dict()
            llm_status = harness.llm.status() if getattr(harness, "llm", None) is not None else {}
            from .versioning import version_bundle

            observation_ids: list[str] = []
            policies: list[dict[str, Any]] = []
            for tr in self.tool_call_trace:
                observation_ids.extend(tr.get("observation_ids") or [])
                if tr.get("name") in ("execute_python", "run_script"):
                    result_data = (tr.get("result") or {}).get("data") or {}
                    policies.append(
                        {
                            "tool": tr.get("name"),
                            "tool_call_id": tr.get("id"),
                            "script": result_data.get("script"),
                            "code": (tr.get("arguments") or {}).get("code")
                            or (result_data.get("code") if isinstance(result_data, dict) else None),
                            "result": result_data,
                        }
                    )
            tool_metadata = [
                {**t.to_dict(), "category": t.category, "returns": t.returns, "destructive": t.destructive}
                for t in harness.tool_registry.list()
            ]
            # Policy scripts run via run_script carry code from the library; fill it in from trace result.
            for p in policies:
                if not p.get("code") and isinstance(p.get("result"), dict):
                    p["code"] = p["result"].get("source_code")
            return {
                "session_id": self.session_id,
                "objective": self.objective,
                "status": self.status,
                "stop_reason": self.stop_reason,
                "final_text": self.final_text,
                "turn_index": len(self.turn_requests),
                "started_at": self.started_at,
                "created_at": self.created_at,
                "updated_at": self.updated_at,
                "ended_at": self.ended_at,
                "model_facing": request,
                "inspection_only": {
                    "note": (
                        "This section is available only to the human/OpenCode inspection "
                        "interface and is NOT sent to the model as fields.  Context state is "
                        "rendered into the system prompt; tool results are sent verbatim."
                    ),
                    "context_payload": context_payload,
                    "context_summary_text": context_summary,
                    "context_state": ctx_state,
                    "version": version_bundle(harness, system_prompt=request["system_prompt"]),
                    "tools_metadata": tool_metadata,
                    "llm_manager_status": llm_status,
                    "environment_initial": self.env,
                    "observation_ids": sorted(set(observation_ids)),
                    "tool_call_trace": self.tool_call_trace,
                    "policies": policies,
                    "turn_requests": self.turn_requests,
                    "usage_records": self.usage_records,
                    "resets": self.resets,
                    "training_annotations": list(self.training_annotations),
                    "metadata": self.metadata,
                    "readable_transcript": self.readable_transcript(),
                },
            }

    def readable_transcript(self) -> str:
        """Human-readable rendering of the exact message history (not a replacement for raw JSON)."""
        lines: list[str] = []
        for i, m in enumerate(self.messages):
            lines.append(f"===== message[{i}] role={m.role} =====")
            if m.name:
                lines.append(f"name: {m.name}")
            if m.tool_call_id:
                lines.append(f"tool_call_id: {m.tool_call_id}")
            if m.role == "tool":
                try:
                    parsed = json.loads(m.content)
                    lines.append(json.dumps(parsed, indent=2, default=str))
                except Exception:
                    lines.append(m.content)
            else:
                lines.append(m.content)
            for c in m.tool_calls:
                lines.append(
                    f"tool_call id={c.id} name={c.name} arguments={json.dumps(c.arguments, default=str)}"
                    + (f" parse_error={c.parse_error}" if c.parse_error else "")
                )
            for im in m.images:
                lines.append(
                    f"[image media_type={im.get('media_type')} kind={im.get('kind', '')} "
                    f"path={im.get('path', '')} caption={im.get('caption', '')!r} "
                    f"base64_length={len(im.get('data', ''))}]"
                )
        return "\n".join(lines)

    def _record_request(self) -> dict[str, Any]:
        """Record a unique model request snapshot for replay/audit."""
        import hashlib

        system_prompt = build_system_prompt_now(self.harness, env=self.env)
        key = (
            len(self.messages),
            hashlib.sha256(system_prompt.encode()).hexdigest()[:16],
            self.tool_call_trace[-1]["id"] if self.tool_call_trace else None,
        )
        if key == self._last_request_key:
            return self.turn_requests[-1] if self.turn_requests else {}
        self._last_request_key = key
        if system_prompt not in self._prompt_index:
            self._prompt_index[system_prompt] = len(self._prompt_store)
            self._prompt_store.append(system_prompt)
        tools = self.current_tools()
        request = self.model_request() if self.status != "new" and self.messages else None
        ctx = request["context"] if request else {}
        rec = {
            "turn_index": len(self.turn_requests),
            "ts": time.time(),
            "system_prompt_index": self._prompt_index[system_prompt],
            "history_message_count": len(self.messages),
            "context_estimated_tokens": ctx.get("context_estimated_tokens"),
            "context_window": ctx.get("context_window"),
            "tools_sha256": None,
            "provider": self._provider_info().get("name"),
            "model": self._provider_info().get("model"),
        }
        import hashlib

        rec["tools_sha256"] = hashlib.sha256(json_dumps(tools).encode("utf-8")).hexdigest()[:16]
        self.turn_requests.append(rec)
        return rec

    # ------------------------------------------------------------------ #
    # Response submission
    # ------------------------------------------------------------------ #

    def submit_tool_calls(
        self,
        calls: list[dict[str, Any] | LLMToolCall],
        *,
        assistant_text: str = "",
        finish_reason: str = "tool_calls",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Issue one or more structured tool calls from the assistant.

        Every call is executed through the production :class:`ToolRegistry`
        with the same validation, safety checks and event logging as a model
        call.  Returns per-call results and the updated session status.
        """
        with self._lock:
            self._require_active()
            if not isinstance(calls, list) or not calls:
                raise POVError("invalid_arguments", "calls must be a non-empty list.")
            normalized = [call_from_dict(c, i) for i, c in enumerate(calls)]
            turn_index = len(self.turn_requests)
            self._emit(
                "testing.response_submitted",
                {
                    "kind": "tool_calls",
                    "count": len(normalized),
                    "tools": [c.name for c in normalized],
                    "text_preview": str(assistant_text)[:500],
                    "manual": bool(self.metadata.get("manual")),
                    **(metadata or {}),
                },
            )
            assistant_msg = LLMMessage(role="assistant", content=assistant_text, tool_calls=normalized)
            self.messages.append(assistant_msg)
            tool_ctx = ToolContext(self.harness.services, session_id=self.session_id, origin=self.origin)
            results: list[dict[str, Any]] = []
            pending_images: list[dict[str, str]] = []
            image_captions: list[str] = []
            for call in normalized:
                if self._interrupt_event.is_set():
                    break
                with self.execution_lock:
                    try:
                        res = self.harness.tool_registry.execute(call.name, call.arguments, tool_ctx)
                    except Exception as exc:  # pragma: no cover - registry never raises; be defensive
                        err = {"code": "internal_error", "message": f"{type(exc).__name__}: {exc}"}
                        res = ToolResult(ok=False, tool=call.name, data={}, error=err)
                result_dict = res.to_dict()
                tool_msg = result_to_tool_message(call.name, call.id, res)
                self.messages.append(tool_msg)
                obs_ids: list[str] = []
                if res.ok:
                    res_data = result_dict.get("data") if isinstance(result_dict.get("data"), dict) else {}
                    refs = res_data.get("llm_images") if isinstance(res_data.get("llm_images"), list) else []
                    if refs or _is_inspectable_tool(call.name, res_data):
                        obs_ids.extend(self._emit_observation_events(call, res, refs))
                    for img, path in collect_tool_images(res_data, self.harness.config.llm.max_images_per_turn):
                        if len(pending_images) < self.harness.config.llm.max_images_per_turn:
                            pending_images.append(
                                {
                                    "data": img.get("data", ""),
                                    "media_type": img.get("media_type", "image/jpeg"),
                                    "path": path,
                                    "kind": "tool_result_image",
                                    "caption": f"{call.name}: {path}",
                                }
                            )
                            image_captions.append(f"{call.name}: {path}")
                trace_rec = {
                    "turn_index": turn_index,
                    "id": call.id,
                    "name": call.name,
                    "arguments": call.arguments,
                    "raw_arguments": call.raw_arguments,
                    "ok": res.ok,
                    "error": res.error,
                    "duration_ms": res.duration_ms,
                    "started_at": res.started_at,
                    "finished_at": res.finished_at,
                    "result": result_dict,
                    "parse_error": call.parse_error,
                    "observation_ids": obs_ids,
                    "manual": bool(self.metadata.get("manual")),
                    "metadata": dict(metadata or {}),
                }
                self.tool_call_trace.append(trace_rec)
                results.append(
                    {
                        "id": call.id,
                        "name": call.name,
                        "ok": res.ok,
                        "error": res.error,
                        "data": res.data,
                        "duration_ms": res.duration_ms,
                        "raw": result_dict,
                        "trace_id": f"{self.session_id}:{len(self.tool_call_trace) - 1}",
                    }
                )
                self._emit(
                    "testing.tool_call",
                    {
                        "tool": call.name,
                        "ok": res.ok,
                        "duration_ms": res.duration_ms,
                        "error": res.error,
                        "turn_index": turn_index,
                        "manual": bool(self.metadata.get("manual")),
                        "arguments_preview": json_dumps(call.arguments)[:300],
                    },
                )
            # Same image attachment rule as production AgentSession: only when provider vision.
            provider = self._active_provider()
            supports_vision = bool(getattr(getattr(provider, "capabilities", None), "vision", False))
            if pending_images and supports_vision:
                self.messages.append(
                    LLMMessage(
                        role="user",
                        content=(
                            "Images returned by the tool call(s) above (masked/annotated overlays show '#index label score', "
                            "centroid pixel coordinates and a pixel grid): " + "; ".join(image_captions)
                        ),
                        images=pending_images,
                    )
                )
                self._emit(
                    "testing.images_attached",
                    {
                        "count": len(pending_images),
                        "tool_images": len(image_captions),
                        "turn_index": turn_index,
                    },
                )
            try:
                self.harness.context_manager.maybe_compact()
            except Exception:  # pragma: no cover
                pass
            self.updated_at = time.time()
            self._record_request()
            self._persist()
            return {
                "session_id": self.session_id,
                "status": self.status,
                "results": results,
                "assistant_message": message_to_raw(assistant_msg),
                "turn_index": turn_index,
                "validation": "executed_through_tool_registry",
            }

    def _emit_observation_events(self, call: LLMToolCall, res: ToolResult, refs: list[Any]) -> list[str]:
        """Publish lightweight observation-reference events and return obs ids."""
        observation_ids: list[str] = []
        obs_mgr = getattr(self.harness, "testing", None)
        res_data = res.data if isinstance(res.data, dict) else {}
        items: list[dict[str, Any]] = []
        if refs:
            for ref in refs:
                if isinstance(ref, dict):
                    items.append(ref)
        else:
            items.append(
                {
                    "kind": _observation_kind(call.name),
                    "path": res_data.get("saved_path")
                    or res_data.get("source_image_path")
                    or res_data.get("overlay_path")
                    or res_data.get("npy_path"),
                    "caption": f"{call.name} result observation",
                }
            )
        for i, ref in enumerate(items):
            path = ref.get("path")
            if not path:
                path = (
                    res_data.get("saved_path")
                    or res_data.get("source_image_path")
                    or res_data.get("overlay_path")
                    or res_data.get("npy_path")
                )
            obs_id = f"obs_{self.session_id}_{len(self.tool_call_trace)}_{i}"
            observation_ids.append(obs_id)
            # Observation-inspector records keep generation metadata for cache
            # invalidation/UI, while the model-facing tool result in the tool
            # message stays sanitized by the sim-to-real contract.
            obs_data = dict(res_data)
            if obs_data.get("sim_generation") is None:
                try:
                    app = self.harness
                    if hasattr(app, "simulation_generation"):
                        obs_data["sim_generation"] = app.simulation_generation
                        eng = getattr(app, "engine", None)
                        if eng is not None:
                            obs_data["sim_scene"] = getattr(eng, "scene", "")
                except Exception:  # pragma: no cover
                    pass
            payload = {
                "observation_id": obs_id,
                "session_id": self.session_id,
                "tool": call.name,
                "kind": ref.get("kind", "image"),
                "path": path,
                "caption": ref.get("caption", ""),
                "source": "tool_result",
                "turn_index": len(self.turn_requests),
                "result_data": obs_data,
                "arguments": call.arguments,
            }
            # Events stay small; the full observation record is kept by the inspector.
            self._emit(
                "testing.observation",
                {
                    "observation_id": obs_id,
                    "session_id": self.session_id,
                    "tool": call.name,
                    "kind": payload["kind"],
                    "path": payload["path"],
                    "caption": payload["caption"][:300],
                    "turn_index": payload["turn_index"],
                },
            )
            if obs_mgr is not None and hasattr(obs_mgr, "observations"):
                try:
                    obs_mgr.observations.register(self.session_id, payload)
                except Exception:  # pragma: no cover - inspection must never break execution
                    pass
        return observation_ids

    def submit_text(
        self, text: str, *, end: bool = True, stop_reason: str = "final_answer", metadata: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Submit a normal assistant text response (final answer by default)."""
        with self._lock:
            self._require_active()
            self._emit(
                "testing.response_submitted",
                {
                    "kind": "text",
                    "text_preview": str(text)[:1000],
                    "end": bool(end),
                    "manual": bool(self.metadata.get("manual")),
                    **(metadata or {}),
                },
            )
            self.messages.append(LLMMessage(role="assistant", content=str(text)))
            self.updated_at = time.time()
            if end:
                self._finish(stop_reason, str(text))
            else:
                self._emit("testing.assistant_text", {"text": str(text)[:2000]})
                self._persist()
            return {
                "session_id": self.session_id,
                "status": self.status,
                "stop_reason": self.stop_reason,
                "final_text": self.final_text,
            }

    def annotate_turn(
        self,
        turn_index: int | None = None,
        *,
        label: str = "",
        phase: str = "",
        masked_tool_call_ids: list[str] | None = None,
        note: str = "",
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Record a training-data annotation for a turn (never sent to the model).

        This is the data-recording hook used by the dataset generator to tag
        one-shot/autocorrected/recovery phases and which assistant tool calls in
        a recovery turn must be masked out of the SFT loss.
        """
        with self._lock:
            rec = {
                "ts": time.time(),
                "turn_index": int(turn_index) if turn_index is not None else max(0, len(self.turn_requests) - 1),
                "label": str(label or ""),
                "phase": str(phase or ""),
                "masked_tool_call_ids": [str(x) for x in (masked_tool_call_ids or [])],
                "note": str(note or ""),
                "extra": dict(extra or {}),
            }
            self.training_annotations.append(rec)
            return dict(rec)

    def submit_final_answer(self, text: str, *, eos: bool = True) -> dict[str, Any]:
        """Explicit EOS/final-answer action."""
        if not eos:
            return self.submit_text(text, end=False)
        return self.submit_text(text, end=True, stop_reason="final_answer")

    def submit_response(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Unified manual/API submission: ``{"text": ..., "tool_calls": [...]}``.

        A payload containing ``tool_calls`` executes them in one assistant turn.
        Otherwise the text is treated as a normal assistant response (final when
        ``end`` is omitted/True).
        """
        if not isinstance(payload, dict):
            raise POVError("invalid_arguments", "Response payload must be a JSON object.")
        action = str(payload.get("action") or payload.get("kind") or "").lower()
        if action in ("interrupt", "stop"):
            return self.interrupt(str(payload.get("reason", "operator_interrupt")))
        if action == "final":
            return self.submit_final_answer(str(payload.get("text", "")), eos=bool(payload.get("eos", True)))
        calls = payload.get("tool_calls")
        if calls is not None and not isinstance(calls, list):
            raise POVError("invalid_arguments", "tool_calls must be a list.")
        if calls:
            return self.submit_tool_calls(
                calls,
                assistant_text=str(payload.get("text", "")),
                finish_reason=str(payload.get("finish_reason", "tool_calls")),
            )
        if "text" not in payload:
            raise POVError("invalid_arguments", "Payload must contain 'text' or 'tool_calls'.")
        return self.submit_text(
            str(payload.get("text", "")),
            end=bool(payload.get("end", True)),
            stop_reason=str(payload.get("stop_reason", "final_answer")),
        )

    def submit_provider_response(
        self, response: LLMResponse, *, metadata: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Submit a provider :class:`LLMResponse` (used by the autonomous tester)."""
        with self._lock:
            if response.usage.available or response.usage.estimated:
                self.usage = self.usage.add(response.usage) if self.usage.available else response.usage
            self.usage_records.append(
                {
                    "ts": time.time(),
                    "provider": response.provider,
                    "model": response.model,
                    "usage": response.usage.to_dict(),
                    "finish_reason": response.finish_reason,
                    "latency_ms": response.latency_ms,
                    "reasoning_available": response.reasoning_available,
                    "reasoning": response.reasoning,
                    "raw_finish_reason": response.raw_finish_reason,
                }
            )
            if response.tool_calls:
                return self.submit_tool_calls(
                    response.tool_calls,
                    assistant_text=response.text,
                    finish_reason=response.finish_reason,
                    metadata=metadata,
                )
            if response.finish_reason == "length":
                return self.submit_text(response.text, end=True, stop_reason="length")
            if response.finish_reason == "content_filter":
                return self.submit_text(response.text, end=True, stop_reason="content_filter")
            return self.submit_text(response.text, end=True, stop_reason="final_answer")

    # ------------------------------------------------------------------ #
    # Events, persistence, export
    # ------------------------------------------------------------------ #

    def _emit(self, kind: str, data: dict[str, Any]) -> Event:
        ev = self.harness.make_event(kind, data, "testing")
        self.harness.events.publish(ev)
        return ev

    def _persist_path(self) -> Path | None:
        testing = getattr(self.harness, "testing", None)
        if testing is None or not hasattr(testing, "sessions_dir"):
            return None
        return Path(testing.sessions_dir) / f"{self.session_id}.json"

    def _persist(self) -> None:
        path = self._persist_path()
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self.to_dict(include_image_data=True), default=str), encoding="utf-8")
            tmp.replace(path)
        except Exception:  # pragma: no cover - persistence must not break control
            pass

    def to_dict(self, *, include_image_data: bool = True) -> dict[str, Any]:
        """Complete exportable session record (history, prompts, traces, versions)."""
        with self._lock:
            try:
                system_prompt = build_system_prompt_now(self.harness, env=self.env) if self.status != "new" else ""
            except Exception:
                system_prompt = ""
            from .versioning import version_bundle

            return {
                "format": "zion_agent.pov_session.v1",
                "session_id": self.session_id,
                "kind": "manual" if self.metadata.get("manual") else "automated",
                "objective": self.objective,
                "take_over": self.take_over,
                "status": self.status,
                "stop_reason": self.stop_reason,
                "final_text": self.final_text,
                "interrupt_reason": self.interrupt_reason,
                "created_at": self.created_at,
                "started_at": self.started_at,
                "updated_at": self.updated_at,
                "ended_at": self.ended_at,
                "messages": [message_to_raw(m, include_image_data=include_image_data) for m in self.messages],
                "system_prompts": list(self._prompt_store),
                "system_prompt": system_prompt,
                "tools": self.current_tools(),
                "tool_schema_version": version_bundle(self.harness, system_prompt=system_prompt),
                "turn_requests": self.turn_requests,
                "tool_calls": self.tool_call_trace,
                "usage": self.usage.to_dict(),
                "usage_records": self.usage_records,
                "resets": self.resets,
                "training_annotations": list(self.training_annotations),
                "environment_initial": self.env,
                "context_payload": self.harness.context_manager.prompt_payload(),
                "metadata": self.metadata,
            }

    def save(self, path: str | Path, *, include_image_data: bool = True) -> str:
        """Write the full session record as JSON to ``path``."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps(self.to_dict(include_image_data=include_image_data), indent=2, default=str), encoding="utf-8"
        )
        return str(p)


def load_session_record(path: str | Path) -> dict[str, Any]:
    """Load a session record exported by :meth:`POVSession.save`."""
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("format") != "zion_agent.pov_session.v1":
        raise POVError("invalid_session_file", f"{p} is not a zion_agent.pov_session.v1 record.")
    return data


def replay_transcript(record: dict[str, Any]) -> dict[str, Any]:
    """Deterministic transcript replay of a recorded session (no tool execution).

    Verifies structural invariants (roles, tool_call/result pairing) and returns
    a sequence of replay steps with the recorded raw results.  Use
    ``TestingManager.replay_session(..., execute_tools=True)`` to re-execute
    tool calls against a reset harness.
    """
    messages = record.get("messages") or []
    steps: list[dict[str, Any]] = []
    pending: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    for i, m in enumerate(messages):
        role = m.get("role")
        if role == "assistant":
            for c in m.get("tool_calls") or []:
                cid = str(c.get("id"))
                if cid in pending:
                    errors.append(f"duplicate tool_call id {cid} at message {i}")
                pending[cid] = c
                steps.append(
                    {
                        "index": i,
                        "type": "assistant_tool_call",
                        "id": cid,
                        "name": c.get("name"),
                        "arguments": c.get("arguments"),
                    }
                )
            if not m.get("tool_calls") and m.get("content"):
                steps.append({"index": i, "type": "assistant_text", "text": m.get("content")})
        elif role == "tool":
            cid = str(m.get("tool_call_id"))
            if cid not in pending:
                errors.append(f"tool message at {i} has no preceding assistant tool_call {cid}")
            else:
                pending.pop(cid)
            content = m.get("content", "")
            try:
                parsed = json.loads(content)
            except Exception:
                parsed = {"raw": content}
            steps.append({"index": i, "type": "tool_result", "id": cid, "name": m.get("name"), "result": parsed})
        elif role == "user":
            steps.append(
                {
                    "index": i,
                    "type": "user",
                    "image_count": len(m.get("images") or []),
                    "content_preview": str(m.get("content", ""))[:200],
                }
            )
        elif role == "system":
            steps.append(
                {
                    "index": i,
                    "type": "system",
                    "content_sha256": hashlib.sha256(str(m.get("content", "")).encode()).hexdigest(),
                }
            )
    if pending:
        errors.append(f"unresolved tool calls: {sorted(pending)}")
    return {
        "session_id": record.get("session_id"),
        "objective": record.get("objective"),
        "message_count": len(messages),
        "steps": steps,
        "tool_call_count": sum(1 for s in steps if s["type"] == "assistant_tool_call"),
        "valid": not errors,
        "errors": errors,
    }
