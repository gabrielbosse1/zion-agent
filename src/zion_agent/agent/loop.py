"""Observe–reason–act loop for a future reasoning LLM (works with any provider).

Stage 1 does not require this loop, but it is fully implemented and tested with
:class:`~zion_agent.llm.providers.MockLLMProvider`: the LLM receives the same
tools as the UI and sandbox, its tool calls are validated and executed through
the :class:`~zion_agent.tools.base.ToolRegistry`, results are appended as tool
messages, TODO state and context compaction are updated every iteration, and
the session stops on a final text answer, ``max_iterations`` or a stop request.

Usage (future)::

    session = AgentSession(harness, harness.llm_manager)
    result = session.run("Pick up the red cube and put it in the bin.")

Nothing here fabricates reasoning: provider-supplied ``reasoning`` text is
recorded as-is in ``agent.llm_response`` events; when absent it is omitted.
"""

from __future__ import annotations

import base64
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..events import json_dumps
from ..llm.base import LLMError, LLMMessage, LLMResponse
from ..llm.normalize import parse_structured_output
from ..tools.base import ToolContext
from .model_interface import is_mask_image_ref
from .prompts import build_observation_message, build_system_prompt

_MAX_IMAGES_PER_TURN = 4
_MAX_IMAGE_BYTES = 6 * 1024 * 1024
_LOOK_CATEGORIES = ("observation", "perception")  # tools that cannot move a robot
_LOOK_NOTE = (
    "\n\nThis is a question from the operator. Look with the tools you have and answer in plain sentences. "
    "You cannot move the robot now. Say so when the answer would need a movement."
)


def _collect_tool_images(data: Any) -> list[tuple[dict[str, str], str]]:
    """Read image attachments referenced by a tool result's ``llm_images`` list.

    Returns a list of ``({"data": base64, "media_type": ...}, path)`` pairs. Files that are
    missing or too large are skipped (the path remains in the JSON tool result).
    """
    if not isinstance(data, dict):
        return []
    refs = data.get("llm_images")
    if not isinstance(refs, list):
        return []
    out: list[tuple[dict[str, str], str]] = []
    for ref in refs:
        if len(out) >= _MAX_IMAGES_PER_TURN:
            break
        if is_mask_image_ref(ref):
            continue
        path = ref.get("path") if isinstance(ref, dict) else None
        if not path:
            continue
        p = Path(str(path))
        try:
            raw = p.read_bytes()
        except OSError:
            continue
        if not raw or len(raw) > _MAX_IMAGE_BYTES:
            continue
        media = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
        out.append(({"data": base64.b64encode(raw).decode("ascii"), "media_type": media}, str(p)))
    return out


@dataclass
class AgentRunResult:
    """Outcome of one :meth:`AgentSession.run` invocation."""

    ok: bool
    objective: str
    final_text: str = ""
    iterations: int = 0
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    stop_reason: str = ""
    error: dict[str, Any] | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    duration_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AgentSession:
    """Runs the tool-calling loop between an LLM provider and the harness.

    Args:
        harness: :class:`zion_agent.app.HarnessApp` (registry, context, todos, events, llm_manager).
        session_id: Session id for events.
        max_iterations: Upper bound on LLM turns (default from config).
    """

    def __init__(
        self, harness: Any, session_id: str = "", max_iterations: int | None = None, *, look_only: bool = False
    ):
        self.harness = harness
        self.look_only = look_only
        self.session_id = session_id or f"ses_{uuid.uuid4().hex[:10]}"
        self.max_iterations = int(max_iterations or getattr(harness.config.llm, "max_agent_iterations", 25))
        self._stop = threading.Event()
        self.events: list[dict[str, Any]] = []

    def request_stop(self) -> None:
        """Ask the loop to stop after the current provider/tool call."""
        self._stop.set()

    def run(
        self, objective: str, *, response_schema: dict[str, Any] | None = None, include_environment: bool = True
    ) -> AgentRunResult:
        """Run the loop until a final answer or a limit is reached.

        Args:
            objective: Natural-language objective; persisted via the TODO manager.
            response_schema: Optional JSON schema; when given the final response
                must contain a JSON value validating against it.
            include_environment: Include a compact environment snapshot in the
                first user message.

        Returns:
            :class:`AgentRunResult` – never raises for provider/tool errors.
        """
        t0 = time.time()
        h = self.harness
        objective = (objective or "").strip()
        if not objective:
            return AgentRunResult(
                ok=False,
                objective="",
                stop_reason="invalid_objective",
                error={"code": "invalid_arguments", "message": "Objective must not be empty."},
            )
        if not self.look_only:  # a question does not replace the task
            h.todo_manager.set_objective(objective)
            h.context_manager.ingest(h.make_event("todo.objective_set", {"objective": objective}, "agent"))
        h.events.publish(
            h.make_event(
                "agent.start",
                {"objective": objective, "session_id": self.session_id, "look_only": self.look_only},
                "agent",
            )
        )
        tools = [t for t in h.tool_registry.list() if not self.look_only or t.category in _LOOK_CATEGORIES]
        allowed = {t.name for t in tools}
        result = AgentRunResult(ok=False, objective=objective)
        tool_ctx = ToolContext(h.services, session_id=self.session_id, origin="llm")
        messages: list[LLMMessage] = []
        env = h.environment_snapshot() if include_environment else None
        from ..sim2real import sanitize_model_payload

        safe_env = sanitize_model_payload(env) if env is not None else None
        user_msg = build_observation_message(objective, env) + (_LOOK_NOTE if self.look_only else "")

        for iteration in range(1, self.max_iterations + 1):
            if self._stop.is_set():
                result.stop_reason = "stop_requested"
                break
            result.iterations = iteration
            ctx_text = h.context_manager.summary_text()
            robot_summary = ""
            if isinstance(safe_env, dict):
                robot_summary = str((safe_env.get("robot") or {}).get("capabilities_summary") or "")
            messages_now = [
                LLMMessage(
                    role="system", content=build_system_prompt(ctx_text, robot_capabilities_summary=robot_summary)
                ),
                LLMMessage(role="user", content=user_msg),
            ]
            messages_now.extend(m for m in messages if m.role != "system")
            response_format = None
            if response_schema is not None:
                response_format = {
                    "type": "json_schema",
                    "json_schema": {"name": "final_response", "schema": response_schema, "strict": True},
                }
            try:
                resp: LLMResponse = h.llm_manager.complete(
                    messages_now,
                    tools,
                    response_format=response_format,
                    context_tokens_estimate=h.context_manager.estimated_tokens(),
                )
            except LLMError as exc:
                result.error = exc.to_dict()
                result.stop_reason = "llm_error"
                break
            h.events.publish(
                h.make_event(
                    "agent.llm_response",
                    {
                        "iteration": iteration,
                        "text": resp.text[:2000],
                        "tool_calls": [c.name for c in resp.tool_calls],
                        "finish_reason": resp.finish_reason,
                        "reasoning": resp.reasoning,
                        "reasoning_available": resp.reasoning_available,
                    },
                    "agent",
                )
            )
            assistant_msg = LLMMessage(role="assistant", content=resp.text, tool_calls=resp.tool_calls)
            if resp.tool_calls:
                messages.append(assistant_msg)
                pending_images: list[dict[str, str]] = []
                image_captions: list[str] = []
                for call in resp.tool_calls:
                    if self._stop.is_set():
                        break
                    refusal = None
                    if call.parse_error:
                        refusal = {"code": "invalid_arguments", "message": call.parse_error}
                    elif self.look_only and call.name not in allowed:
                        refusal = {"code": "not_allowed", "message": f"{call.name} is not available for a question."}
                    if refusal is not None:
                        tr = {"ok": False, "tool": call.name, "data": {}, "error": refusal}
                        result.tool_calls.append(
                            {
                                "iteration": iteration,
                                "tool": call.name,
                                "arguments": {},
                                "ok": False,
                                "error": tr["error"],
                            }
                        )
                    else:
                        res = h.tool_registry.execute(call.name, call.arguments, tool_ctx)
                        tr = res.to_dict()
                        result.tool_calls.append(
                            {
                                "iteration": iteration,
                                "tool": call.name,
                                "arguments": call.arguments,
                                "ok": res.ok,
                                "error": res.error,
                            }
                        )
                        if res.ok:
                            for img, path in _collect_tool_images(tr.get("data")):
                                if len(pending_images) < _MAX_IMAGES_PER_TURN:
                                    pending_images.append(img)
                                    image_captions.append(f"{call.name}: {path}")
                    from ..sim2real import sanitize_tool_result_dict

                    messages.append(
                        LLMMessage(
                            role="tool",
                            content=json_dumps(sanitize_tool_result_dict(tr)),
                            tool_call_id=call.id,
                            name=call.name,
                        )
                    )
                # Attach annotated/camera images from tools for vision-capable providers,
                # after all tool messages of this assistant turn (provider message ordering).
                provider = getattr(h.llm_manager, "provider", None)
                supports_vision = bool(getattr(getattr(provider, "capabilities", None), "vision", False))
                if pending_images and supports_vision:
                    messages.append(
                        LLMMessage(
                            role="user",
                            content=(
                                "Images returned by the tool call(s) above (masked/annotated overlays show '#index label score', "
                                "centroid pixel coordinates and a pixel grid): " + "; ".join(image_captions)
                            ),
                            images=pending_images,
                        )
                    )
                    h.events.publish(
                        h.make_event(
                            "agent.images_attached",
                            {
                                "iteration": iteration,
                                "count": len(pending_images),
                                "tool_images": len(image_captions),
                            },
                            "agent",
                        )
                    )
                # Context compaction between iterations (deterministic, LLM-free).
                try:
                    h.context_manager.maybe_compact()
                except Exception:  # pragma: no cover
                    pass
                continue
            # Final text answer.
            messages.append(assistant_msg)
            if response_schema is not None:
                value, errors = parse_structured_output(resp.text, response_schema)
                if errors:
                    result.error = {"code": "invalid_structured_output", "message": "; ".join(errors)}
                    result.stop_reason = "invalid_structured_output"
                    result.final_text = resp.text
                    messages.append(
                        LLMMessage(
                            role="user",
                            content=(
                                "Your response did not validate against the required JSON schema: "
                                + "; ".join(errors)
                                + ". Respond again with only valid JSON."
                            ),
                        )
                    )
                    continue
                result.final_text = json_dumps(value)
            else:
                result.final_text = resp.text
            result.ok = resp.finish_reason in ("stop", "length")
            result.stop_reason = "final_answer" if result.ok else resp.finish_reason
            break
        else:
            if (result.error or {}).get("code") == "invalid_structured_output":
                result.stop_reason = "invalid_structured_output"
            else:
                result.stop_reason = "max_iterations"
                if result.error is None:
                    result.error = {
                        "code": "max_iterations",
                        "message": f"Reached {self.max_iterations} iterations without a final answer.",
                    }

        result.duration_s = round(time.time() - t0, 3)
        usage_status = h.llm_manager.status()
        result.usage = usage_status.get("tokens", {})
        h.events.publish(
            h.make_event(
                "agent.finish",
                {
                    "objective": objective,
                    "ok": result.ok,
                    "stop_reason": result.stop_reason,
                    "iterations": result.iterations,
                    "duration_s": result.duration_s,
                    "final_text": result.final_text[:1000],
                },
                "agent",
            )
        )
        return result
