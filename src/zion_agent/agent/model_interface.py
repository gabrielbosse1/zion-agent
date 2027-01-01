"""Shared model-facing request construction and tool-call execution.

Both the production :class:`~zion_agent.agent.loop.AgentSession`, the manual
LLM-POV testing session and the autonomous harness tester use these helpers so
the system prompt, environment snapshot, tool definitions and tool execution
path are identical regardless of who supplies the assistant response.
"""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import Any

from ..llm.base import LLMMessage, LLMToolCall
from ..sim2real import sanitize_model_payload
from ..tools.base import ToolContext, ToolResult
from .prompts import build_observation_message, build_system_prompt

MAX_IMAGE_BYTES = 6 * 1024 * 1024


def is_mask_image_ref(ref: Any) -> bool:
    """True when an image reference points to a standalone binary mask.

    Standalone black-and-white mask images are never sent to the model; only
    images composited onto the original frame (camera images and SAM 3.1
    overlays) are allowed as multimodal attachments.
    """
    if not isinstance(ref, dict):
        return False
    kind = str(ref.get("kind") or "").lower()
    if kind in ("mask", "binary_mask", "mask_png", "standalone_mask"):
        return True
    path = str(ref.get("path") or "").replace("\\", "/").lower()
    if kind != "segmentation_overlay" and ("/perception/masks/" in path or path.endswith("_mask.png")):
        return True
    return False


# The words that open every picture notice, whatever its parenthetical or captions say.
IMAGE_NOTICE_LEAD = "Images returned by the tool call(s) above"
IMAGE_OBSERVATION_PREFIX = (
    "Images returned by the tool call(s) above (masked/annotated overlays show '#index label score', "
    "centroid pixel coordinates and a pixel grid): "
)
_MEDIA_PATH_RE = re.compile(r"(?:\S*/)?media/[^\s\"'<>]+")


def scrub_media_paths(text: Any) -> str:
    """Replace local media file paths with ``[image]``; the model never needs a filename."""
    return _MEDIA_PATH_RE.sub("[image]", str(text or ""))


def image_observation_text(captions: list[str]) -> str:
    """The text that introduces the pictures of one assistant turn.

    Production (``AgentSession``, the manual POV session) and every training stage build the
    message with this one function, so the wording and the path handling cannot drift apart.
    """
    return scrub_media_paths(IMAGE_OBSERVATION_PREFIX + "; ".join(captions))


def collect_tool_images(data: Any, most: int) -> list[tuple[dict[str, str], str]]:
    """Read image attachments referenced by a tool result's ``llm_images`` list.

    Returns a list of ``({"data": base64, "media_type": ...}, path)`` pairs.
    At most ``most`` are read. Files that are missing or too large are skipped (the path remains in the JSON
    tool result).  A ``path`` that cannot be read is ignored, never replaced by a
    fabricated image.  Standalone binary mask images are excluded by policy.
    """
    if not isinstance(data, dict):
        return []
    refs = data.get("llm_images")
    if not isinstance(refs, list):
        return []
    out: list[tuple[dict[str, str], str]] = []
    for ref in refs:
        if len(out) >= most:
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
        if not raw or len(raw) > MAX_IMAGE_BYTES:
            continue
        media = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
        out.append(({"data": base64.b64encode(raw).decode("ascii"), "media_type": media}, str(p)))
    return out


def build_system_prompt_now(harness: Any, *, env: dict[str, Any] | None = None) -> str:
    """Build the live system prompt exactly as the production agent loop does."""
    ctx_text = harness.context_manager.summary_text()
    robot_summary = ""
    if isinstance(env, dict):
        safe_env = sanitize_model_payload(env)
        robot_summary = str((safe_env.get("robot") or {}).get("capabilities_summary") or "")
    return build_system_prompt(
        ctx_text,
        max_context_chars=harness.config.context.max_prompt_chars,
        robot_capabilities_summary=robot_summary,
        policies=harness.vla.enabled,
    )


def build_initial_user_message(
    harness: Any, objective: str, *, include_environment: bool = True
) -> tuple[str, dict[str, Any] | None]:
    """Return ``(user_text, environment_snapshot_or_None)`` for a fresh task."""
    env = harness.environment_snapshot() if include_environment else None
    return build_observation_message(objective, env), env


def build_model_observation_text(objective: str, environment: dict[str, Any] | None = None) -> str:
    """Observation message with simulator-only environment fields removed."""
    return build_observation_message(objective, sanitize_model_payload(environment) if environment else None)


def build_request_messages(
    harness: Any, objective: str, history: list[LLMMessage], *, env: dict[str, Any] | None = None
) -> list[LLMMessage]:
    """Assemble the exact ``LLMMessage`` list sent to a provider for one turn."""
    system_prompt = build_system_prompt_now(harness, env=env)
    first_user = next((m for m in history if m.role == "user"), None)
    user_text = first_user.content if first_user is not None else build_observation_message(objective, env)
    messages: list[LLMMessage] = [
        LLMMessage(role="system", content=system_prompt),
        LLMMessage(role="user", content=user_text),
    ]
    # Preserve any images attached to the first user message (normally none).
    if first_user is not None and first_user.images:
        messages[1].images = list(first_user.images)
    for m in history:
        if m is first_user or m.role == "system":
            continue
        if m.role == "user" and m is first_user:
            continue
        messages.append(m)
    return messages


def execute_model_tool_call(
    harness: Any, tool_ctx: ToolContext, call: LLMToolCall
) -> tuple[ToolResult, dict[str, Any]]:
    """Execute one model-requested tool call through the production registry.

    Returns:
        ``(ToolResult, serialisable_trace_record)``.  Both valid and malformed
        calls go through the normal validation path; a provider parse error is
        converted into an ``invalid_arguments`` failure without touching the
        handler.
    """
    if getattr(call, "parse_error", ""):
        raw_arguments = getattr(call, "raw_arguments", None)
        err = {"code": "invalid_arguments", "message": call.parse_error}
        res = ToolResult(ok=False, tool=call.name, data={}, error=err)
        trace = {
            "id": call.id,
            "name": call.name,
            "arguments": {},
            "raw_arguments": raw_arguments,
            "ok": False,
            "error": err,
            "duration_ms": 0.0,
            "parse_error": call.parse_error,
        }
        return res, trace
    res = harness.tool_registry.execute(call.name, call.arguments, tool_ctx)
    trace = {
        "id": call.id,
        "name": call.name,
        "arguments": call.arguments,
        "raw_arguments": getattr(call, "raw_arguments", None),
        "ok": res.ok,
        "error": res.error,
        "duration_ms": res.duration_ms,
        "result": res.to_dict(),
    }
    return res, trace


def result_to_tool_message(name: str, call_id: str, result: ToolResult) -> LLMMessage:
    """Serialise a :class:`ToolResult` as the exact tool message sent to the model.

    Sanitizes internal/provider bookkeeping and drops volatile timing fields so
    the model sees only clean, deterministic observables.
    """
    from ..events import json_dumps
    from ..sim2real import sanitize_tool_result_dict

    return LLMMessage(
        role="tool", content=json_dumps(sanitize_tool_result_dict(result.to_dict())), tool_call_id=call_id, name=name
    )


def call_from_dict(raw: dict[str, Any] | LLMToolCall, index: int = 0) -> LLMToolCall:
    """Normalise a manual/API tool-call submission into :class:`LLMToolCall`."""
    if isinstance(raw, LLMToolCall):
        return raw
    from ..llm.normalize import normalize_tool_call

    cid = str(raw.get("id") or f"call_{index}")
    name = str(raw.get("name", ""))
    args = raw.get("arguments", raw.get("input", {}))
    if isinstance(args, str):
        return normalize_tool_call(cid, name, args)
    from ..llm.normalize import normalize_tool_name

    norm_name = normalize_tool_name(name)
    if args is None:
        args = {}
    if not isinstance(args, dict):
        # Mark as parse error rather than coercing silently.
        return LLMToolCall(
            id=cid,
            name=norm_name,
            arguments={},
            raw_arguments=json.dumps(args, default=str),
            parse_error="Tool arguments must be a JSON object.",
        )
    return LLMToolCall(id=cid, name=norm_name, arguments=args, raw_arguments=args)
