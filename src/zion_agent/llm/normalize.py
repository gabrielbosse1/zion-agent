"""Normalisation layer between providers, tools and structured outputs.

Different LLM APIs disagree on tool schema shape, tool-call argument encoding,
finish reasons, token-usage field names, reasoning fields and how structured
JSON output is returned.  This module centralises those conversions so the
agent loop and tools never depend on one provider's format.

Functions:
    * :func:`normalize_tool_schemas` – convert tool definitions to the
      ``openai``, ``anthropic``, ``gemini`` or ``generic`` dialect.
    * :func:`parse_tool_arguments` – robustly parse tool arguments (dict, JSON
      string, double-encoded JSON, fenced JSON) into a dict.
    * :func:`normalize_tool_name` – strip provider namespaces
      (``functions.foo``, ``default_api:foo``) and suffixes.
    * :func:`normalize_finish_reason` – map provider strings to
      ``stop|tool_calls|length|content_filter|error|unknown``.
    * :func:`normalize_usage` – map common usage field names (OpenAI,
      Anthropic, Gemini, Ollama) to :class:`~zion_agent.llm.base.LLMUsage`.
    * :func:`extract_json` / :func:`parse_structured_output` – extract and
      validate JSON from free-form text against a JSON-Schema subset.
"""

from __future__ import annotations

import json
import re
from typing import Any

from ..tools.base import validate_schema
from .base import LLMToolCall, LLMUsage

# --------------------------------------------------------------------------- #
# Tool schema dialects
# --------------------------------------------------------------------------- #


def canonical_schema(value: Any) -> Any:
    """A JSON schema with its object keys in sorted order, at every depth (list order is kept).

    The model reads the schema as text, so the key order is part of the prompt. Every path that
    sends tools to a model (training, evaluation, RL and deployment) uses this one order, so the
    bytes do not depend on how a definition was stored or loaded.
    """
    if isinstance(value, dict):
        return {k: canonical_schema(value[k]) for k in sorted(value)}
    if isinstance(value, list):
        return [canonical_schema(v) for v in value]
    return value


def _tool_dict(tool: Any) -> dict[str, Any]:
    """Accept Tool objects or plain dicts."""
    if isinstance(tool, dict):
        d = dict(tool)
        # Already in some provider format? Normalise to plain fields.
        if "function" in d and isinstance(d["function"], dict):
            fn = d["function"]
            return {
                "name": fn.get("name", d.get("name", "")),
                "description": fn.get("description", ""),
                "input_schema": fn.get("parameters", {}),
            }
        return {
            "name": d.get("name", ""),
            "description": d.get("description", ""),
            "input_schema": d.get("input_schema") or d.get("parameters") or d.get("inputSchema") or {},
        }
    # A registry tool: its model-facing definition (sanitised text, the same one training uses).
    if hasattr(tool, "to_dict"):
        d = tool.to_dict()
        return {
            "name": d.get("name", tool.name),
            "description": d.get("description", ""),
            "input_schema": d.get("input_schema") or {},
        }
    return {"name": tool.name, "description": tool.description, "input_schema": tool.input_schema}


def normalize_tool_schemas(tools: list[Any] | None, dialect: str = "openai") -> list[dict[str, Any]]:
    """Convert tool definitions to a provider dialect.

    Args:
        tools: List of :class:`~zion_agent.tools.base.Tool` or dicts.
        dialect: ``openai`` (also used by Ollama/OpenAI-compatible APIs),
            ``anthropic``, ``gemini`` or ``generic``.

    Returns:
        List of schema dicts in the requested dialect.
    """
    out: list[dict[str, Any]] = []
    for t in tools or []:
        d = _tool_dict(t)
        name, desc = d["name"], d["description"]
        schema = canonical_schema(d["input_schema"] or {"type": "object", "properties": {}})
        if dialect == "openai":
            out.append({"type": "function", "function": {"name": name, "description": desc, "parameters": schema}})
        elif dialect == "anthropic":
            out.append({"name": name, "description": desc, "input_schema": schema})
        elif dialect == "gemini":
            clean = _gemini_schema(schema)
            out.append({"name": name, "description": desc, "parameters": clean})
        elif dialect == "generic":
            out.append({"name": name, "description": desc, "parameters": schema})
        else:
            raise ValueError(f"Unknown tool schema dialect {dialect!r}")
    return out


def _gemini_schema(schema: Any) -> Any:
    """Gemini accepts an OpenAPI subset: drop unsupported keywords, uppercase types."""
    if not isinstance(schema, dict):
        return schema
    out: dict[str, Any] = {}
    for k, v in schema.items():
        if k in ("additionalProperties", "$schema", "default", "oneOf", "anyOf", "allOf"):
            continue
        if k == "type":
            if isinstance(v, list):
                v = next((x for x in v if x != "null"), "string")
            out["type"] = (
                str(v).upper()
                if str(v).lower() in ("object", "array", "string", "integer", "number", "boolean")
                else "STRING"
            )
        elif k == "properties" and isinstance(v, dict):
            out["properties"] = {pk: _gemini_schema(pv) for pk, pv in v.items()}
        elif k == "items":
            out["items"] = _gemini_schema(v)
        else:
            out[k] = v
    return out


# --------------------------------------------------------------------------- #
# Tool names & arguments
# --------------------------------------------------------------------------- #


def normalize_tool_name(name: str) -> str:
    """Strip provider namespaces/suffixes from a tool name.

    Examples: ``functions.move_to_joints -> move_to_joints``,
    ``default_api:move_to_joints -> move_to_joints``, ``move_to_joints__call -> move_to_joints``.
    """
    n = str(name or "").strip()
    if ":" in n:
        n = n.split(":")[-1]
    if "." in n:
        n = n.split(".")[-1]
    if n.endswith("__call"):
        n = n[: -len("__call")]
    # Tool names are snake_case; tolerate models that capitalise or upper-case them.
    return n.strip().lower()


def parse_tool_arguments(raw: Any) -> tuple[dict[str, Any], str]:
    """Parse tool-call arguments into a dict.

    Handles: dict (returned as-is), JSON object string, double-encoded JSON
    string, JSON wrapped in markdown fences.  Empty/None becomes ``{}``.
    Non-object JSON (list, number, string) is an error because tools take
    keyword arguments.

    Returns:
        ``(arguments_dict, error_message)``; ``error_message`` is ``""`` on success.
    """
    if raw is None or raw == "":
        return {}, ""
    value = raw
    for _ in range(3):  # unwrap nested JSON strings
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return {}, ""
            if text.startswith("```"):
                text = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", text)
                text = re.sub(r"\s*```$", "", text).strip()
            try:
                value = json.loads(text)
            except json.JSONDecodeError as exc:
                return {}, f"Invalid JSON in tool arguments: {exc}"
        elif isinstance(value, dict):
            return dict(value), ""
        else:
            break
    if isinstance(value, list):
        return {}, "Tool arguments must be a JSON object, got a list."
    return {}, f"Tool arguments must be a JSON object, got {type(value).__name__}."


def normalize_tool_call(call_id: str, name: str, raw_arguments: Any) -> LLMToolCall:
    """Build a normalised :class:`LLMToolCall` from provider fields."""
    parsed, err = parse_tool_arguments(raw_arguments)
    return LLMToolCall(
        id=str(call_id or ""),
        name=normalize_tool_name(name),
        arguments=parsed,
        raw_arguments=raw_arguments,
        parse_error=err,
    )


# --------------------------------------------------------------------------- #
# Finish reasons & usage
# --------------------------------------------------------------------------- #

_FINISH_MAP = {
    "stop": "stop",
    "end_turn": "stop",
    "complete": "stop",
    "completed": "stop",
    "eos": "stop",
    "length": "length",
    "max_tokens": "length",
    "max_output_tokens": "length",
    "model_length": "length",
    "tool_calls": "tool_calls",
    "function_call": "tool_calls",
    "tool_use": "tool_calls",
    "tool_call": "tool_calls",
    "content_filter": "content_filter",
    "safety": "content_filter",
    "recitation": "content_filter",
    "refusal": "content_filter",
    "error": "error",
    "failed": "error",
}


def normalize_finish_reason(raw: Any, *, has_tool_calls: bool = False) -> str:
    """Map a provider finish reason to the normalised set.

    When the provider says ``stop`` but tool calls are present, returns
    ``tool_calls``.  Unknown or missing values return ``unknown`` unless tool
    calls exist (then ``tool_calls``).
    """
    if raw is None or str(raw).strip() == "":
        return "tool_calls" if has_tool_calls else "unknown"
    key = str(raw).strip().lower()
    mapped = _FINISH_MAP.get(key, "unknown")
    if has_tool_calls and mapped in ("stop", "unknown"):
        return "tool_calls"
    return mapped


def _first_int(d: dict[str, Any], *keys: str) -> int | None:
    for k in keys:
        if k in d and d[k] is not None and not isinstance(d[k], bool):
            try:
                return int(d[k])
            except (TypeError, ValueError):
                continue
    return None


def normalize_usage(raw: Any) -> LLMUsage:
    """Normalise token usage from OpenAI / Anthropic / Gemini / Ollama payloads.

    Recognised shapes::

        {"prompt_tokens", "completion_tokens", "total_tokens",
         "prompt_tokens_details": {"cached_tokens"}, "completion_tokens_details": {"reasoning_tokens"}}
        {"input_tokens", "output_tokens", "cache_read_input_tokens", ...}
        {"prompt_eval_count", "eval_count"}                       (Ollama)
        {"promptTokenCount", "candidatesTokenCount", "totalTokenCount"} (Gemini)

    Returns:
        :class:`LLMUsage` with ``available=True`` only when at least one token
        count was found.
    """
    if not isinstance(raw, dict) or not raw:
        return LLMUsage.unavailable()
    inp = _first_int(raw, "prompt_tokens", "input_tokens", "prompt_eval_count", "promptTokenCount")
    out = _first_int(raw, "completion_tokens", "output_tokens", "eval_count", "candidatesTokenCount")
    total = _first_int(raw, "total_tokens", "totalTokenCount")
    cached = _first_int(raw, "cached_tokens", "cache_read_input_tokens", "cachedContentTokenCount")
    reasoning = _first_int(raw, "reasoning_tokens", "thoughtsTokenCount")
    for detail_key, kind in (
        ("prompt_tokens_details", "cached"),
        ("completion_tokens_details", "reasoning"),
        ("input_tokens_details", "cached"),
        ("output_tokens_details", "reasoning"),
    ):
        det = raw.get(detail_key)
        if isinstance(det, dict):
            if kind == "cached" and cached is None:
                cached = _first_int(det, "cached_tokens")
            if kind == "reasoning" and reasoning is None:
                reasoning = _first_int(det, "reasoning_tokens")
    if inp is None and out is None and total is None:
        return LLMUsage.unavailable()
    if total is None and (inp is not None or out is not None):
        total = int(inp or 0) + int(out or 0)
    return LLMUsage(
        input_tokens=inp,
        output_tokens=out,
        total_tokens=total,
        cached_input_tokens=cached,
        reasoning_tokens=reasoning,
        available=True,
        estimated=False,
    )


# --------------------------------------------------------------------------- #
# Structured outputs
# --------------------------------------------------------------------------- #


def extract_json(text: str) -> Any:
    """Extract the first JSON value from free-form model text.

    Tries: direct parse, fenced code block content, then the first balanced
    ``{...}`` or ``[...]`` span.  Raises ``ValueError`` when nothing parses.
    """
    if text is None:
        raise ValueError("No text to parse")
    s = str(text).strip()
    if not s:
        raise ValueError("Empty text")
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    for m in re.finditer(r"```(?:json|JSON)?\s*(.*?)```", s, flags=re.DOTALL):
        try:
            return json.loads(m.group(1).strip())
        except json.JSONDecodeError:
            continue
    start = None
    opener = closer = ""
    for i, ch in enumerate(s):
        if ch in "{[":
            start = i
            opener = ch
            closer = "}" if ch == "{" else "]"
            break
    if start is None:
        raise ValueError("No JSON object or array found in text")
    depth = 0
    in_str = False
    esc = False
    for j in range(start, len(s)):
        ch = s[j]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == opener:
            depth += 1
        elif ch == closer:
            depth -= 1
            if depth == 0:
                candidate = s[start : j + 1]
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Found JSON-like span but it failed to parse: {exc}") from exc
    raise ValueError("Unbalanced JSON in text")


def parse_structured_output(text: str, schema: dict[str, Any]) -> tuple[Any, list[str]]:
    """Extract JSON from ``text`` and validate it against ``schema``.

    Returns:
        ``(value, errors)``; ``value`` is ``None`` when extraction failed and
        ``errors`` is empty only when both extraction and validation passed.
    """
    try:
        value = extract_json(text)
    except ValueError as exc:
        return None, [f"extract_error: {exc}"]
    errors = validate_schema(value, schema, path="output")
    return value, errors
