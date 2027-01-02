"""Concrete LLM provider adapters (OpenAI-compatible, Anthropic, mock).

Only the standard library ``requests`` package is used.  Providers perform no
network I/O until :meth:`complete` is called.  Each adapter maps its wire
format to the normalised types in :mod:`zion_agent.llm.base` using
:mod:`zion_agent.llm.normalize`.

Stage 1 note: none of these providers is instantiated unless the user
configures ``llm.provider``; the rest of the harness works without them.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

from .base import (
    LLMCapabilities,
    LLMError,
    LLMMessage,
    LLMProvider,
    LLMProviderInfo,
    LLMResponse,
    LLMUsage,
)
from .normalize import (
    normalize_finish_reason,
    normalize_tool_call,
    normalize_tool_schemas,
    normalize_usage,
)


def _model_names(url: str, headers: dict[str, str]) -> list[str]:
    """Ids from a ``/models`` list, which OpenAI, Anthropic and compatible servers share."""
    return sorted(str(m["id"]) for m in _json(url, headers, None, 20.0).get("data") or [] if m.get("id"))


def _post_json(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    return _json(url, headers, payload, timeout)


def _json(url: str, headers: dict[str, str], payload: dict[str, Any] | None, timeout: float) -> dict[str, Any]:
    """Post ``payload``, or read ``url`` when there is none, and return the JSON object of the answer."""
    import requests

    try:
        if payload is None:
            resp = requests.get(url, headers=headers, timeout=timeout)
        else:
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
    except requests.exceptions.Timeout as exc:
        raise LLMError("timeout", f"LLM request to {url} timed out after {timeout:g} s.") from exc
    except requests.exceptions.ConnectionError as exc:
        raise LLMError("unavailable", f"Cannot reach LLM provider at {url}: {exc}") from exc
    except Exception as exc:
        raise LLMError("unavailable", f"LLM request failed: {exc}") from exc
    try:
        body = resp.json()
    except Exception:
        body = None
    if resp.status_code >= 400:
        msg = ""
        if isinstance(body, dict):
            err = body.get("error")
            msg = err.get("message", "") if isinstance(err, dict) else str(err or "")
        raise LLMError(
            "api_error",
            f"LLM API error HTTP {resp.status_code}: {msg or resp.text[:300]}",
            {"status": resp.status_code},
        )
    if not isinstance(body, dict):
        raise LLMError("invalid_response", "LLM provider returned a non-JSON response.")
    return body


# --------------------------------------------------------------------------- #
# OpenAI-compatible (OpenAI, Ollama, vLLM, LM Studio, OpenRouter, ...)
# --------------------------------------------------------------------------- #


class OpenAICompatibleProvider(LLMProvider):
    """Provider for ``/chat/completions`` APIs (OpenAI and compatible servers).

    Args:
        model: Model identifier.
        base_url: API root including ``/v1`` (default ``https://api.openai.com/v1``).
        api_key: Bearer token (may be empty for local servers such as Ollama).
        temperature / max_tokens / timeout_s: Request defaults.
        context_window: Known context window for usage display (0 = unknown).
        name: Provider name used in responses/events.
    """

    def __init__(
        self,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        api_key: str = "",
        *,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        timeout_s: float = 60.0,
        context_window: int = 0,
        name: str = "openai_compatible",
        enable_thinking: bool | None = None,
    ):
        self.name = name
        self.model = model
        # Sent as chat_template_kwargs to Qwen servers (see complete()): the trained policy
        # plans inside its <think> block, so deployment must ask the server for the same.
        self.enable_thinking = enable_thinking
        self.base_url = (base_url or "https://api.openai.com/v1").rstrip("/")
        self.api_key = api_key or ""
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.timeout_s = float(timeout_s)
        self.capabilities = LLMCapabilities(
            native_tool_calling=True,
            structured_output=True,
            streaming=False,
            reasoning_exposed=False,
            context_window=int(context_window),
            tool_schema_dialect="openai",
            tool_format="chat_completions",
            vision=True,
        )

    def info(self) -> LLMProviderInfo:
        configured = bool(self.model)
        return LLMProviderInfo(
            name=self.name,
            model=self.model,
            base_url=self.base_url,
            configured=configured,
            available=configured,
            reason="" if configured else "No model configured.",
            capabilities=self.capabilities,
        )

    def models(self) -> list[str]:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        return _model_names(f"{self.base_url}/models", headers)

    def _encode_messages(self, messages: list[LLMMessage]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m in messages:
            if m.role == "assistant":
                entry: dict[str, Any] = {"role": "assistant", "content": m.content or ""}
                if m.reasoning:
                    entry["reasoning_content"] = m.reasoning
                if m.tool_calls:
                    entry["tool_calls"] = [
                        {
                            "id": c.id,
                            "type": "function",
                            "function": {"name": c.name, "arguments": json.dumps(c.arguments, ensure_ascii=False)},
                        }
                        for c in m.tool_calls
                    ]
                out.append(entry)
            elif m.role == "tool":
                out.append({"role": "tool", "tool_call_id": m.tool_call_id or "", "content": m.content})
            elif m.role == "user" and m.images:
                parts: list[dict[str, Any]] = []
                if m.content:
                    parts.append({"type": "text", "text": m.content})
                for im in m.images:
                    media = im.get("media_type", "image/jpeg")
                    parts.append(
                        {"type": "image_url", "image_url": {"url": f"data:{media};base64,{im.get('data', '')}"}}
                    )
                out.append({"role": "user", "content": parts})
            else:
                out.append({"role": m.role, "content": m.content})
        return out

    def complete(
        self,
        messages: list[LLMMessage],
        tools: list[Any] | None = None,
        *,
        response_format: dict[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout_s: float | None = None,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self._encode_messages(messages),
            "temperature": self.temperature if temperature is None else float(temperature),
            "max_tokens": self.max_tokens if max_tokens is None else int(max_tokens),
        }
        if tools:
            payload["tools"] = normalize_tool_schemas(tools, "openai")
            payload["tool_choice"] = "auto"
        # Qwen chat templates take enable_thinking; without it the server default (often on)
        # renders a different prompt than the one the policy was trained with. Other servers
        # never see the field, so their behaviour is unchanged.
        if self.enable_thinking is not None and "qwen" in self.model.lower():
            payload["chat_template_kwargs"] = {"enable_thinking": bool(self.enable_thinking)}
        if response_format:
            payload["response_format"] = response_format
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        t0 = time.perf_counter()
        body = _post_json(f"{self.base_url}/chat/completions", headers, payload, timeout_s or self.timeout_s)
        latency = (time.perf_counter() - t0) * 1000.0
        choices = body.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMError("invalid_response", "LLM response contains no choices.")
        msg = choices[0].get("message") or {}
        content = msg.get("content")
        if isinstance(content, list):
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        tool_calls = []
        for i, tc in enumerate(msg.get("tool_calls") or []):
            fn = tc.get("function") or {}
            tool_calls.append(normalize_tool_call(tc.get("id") or f"call_{i}", fn.get("name", ""), fn.get("arguments")))
        # Reasoning is only surfaced when the API actually returns it.
        reasoning = msg.get("reasoning_content") or msg.get("reasoning")
        if reasoning is not None:
            reasoning = str(reasoning)
        raw_finish = choices[0].get("finish_reason")
        return LLMResponse(
            text=str(content or ""),
            tool_calls=tool_calls,
            finish_reason=normalize_finish_reason(raw_finish, has_tool_calls=bool(tool_calls)),
            usage=normalize_usage(body.get("usage")),
            reasoning=reasoning,
            reasoning_available=reasoning is not None,
            model=str(body.get("model") or self.model),
            provider=self.name,
            latency_ms=round(latency, 2),
            raw_finish_reason=str(raw_finish or ""),
        )


# --------------------------------------------------------------------------- #
# Anthropic Messages API
# --------------------------------------------------------------------------- #


class AnthropicProvider(LLMProvider):
    """Provider for Anthropic's ``/v1/messages`` API."""

    def __init__(
        self,
        model: str,
        api_key: str = "",
        *,
        base_url: str = "https://api.anthropic.com",
        anthropic_version: str = "2023-06-01",
        temperature: float = 0.2,
        max_tokens: int = 2048,
        timeout_s: float = 60.0,
        context_window: int = 0,
    ):
        self.name = "anthropic"
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.anthropic_version = anthropic_version
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.timeout_s = float(timeout_s)
        self.capabilities = LLMCapabilities(
            native_tool_calling=True,
            structured_output=False,
            streaming=False,
            reasoning_exposed=False,
            context_window=int(context_window),
            tool_schema_dialect="anthropic",
            tool_format="messages",
            vision=True,
        )

    def info(self) -> LLMProviderInfo:
        configured = bool(self.model)
        available = configured and bool(self.api_key)
        reason = "" if available else ("No model configured." if not configured else "Missing API key.")
        return LLMProviderInfo(
            name=self.name,
            model=self.model,
            base_url=self.base_url,
            configured=configured,
            available=available,
            reason=reason,
            capabilities=self.capabilities,
        )

    def models(self) -> list[str]:
        if not self.api_key:
            raise LLMError("unauthorized", "Missing API key.")
        headers = {"x-api-key": self.api_key, "anthropic-version": self.anthropic_version}
        return _model_names(f"{self.base_url}/v1/models?limit=1000", headers)

    def _encode_messages(self, messages: list[LLMMessage]) -> tuple[str, list[dict[str, Any]]]:
        system_parts: list[str] = []
        out: list[dict[str, Any]] = []
        for m in messages:
            if m.role == "system":
                system_parts.append(m.content)
            elif m.role == "assistant":
                blocks: list[dict[str, Any]] = []
                if m.content:
                    blocks.append({"type": "text", "text": m.content})
                for c in m.tool_calls:
                    blocks.append({"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments})
                if blocks:
                    out.append({"role": "assistant", "content": blocks})
            elif m.role == "tool":
                block = {"type": "tool_result", "tool_use_id": m.tool_call_id or "", "content": m.content}
                if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                    out[-1]["content"].append(block)
                else:
                    out.append({"role": "user", "content": [block]})
            else:  # user
                blocks: list[dict[str, Any]] = []
                if m.content:
                    blocks.append({"type": "text", "text": m.content})
                for im in m.images:
                    blocks.append(
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": im.get("media_type", "image/jpeg"),
                                "data": im.get("data", ""),
                            },
                        }
                    )
                if not blocks:
                    blocks.append({"type": "text", "text": ""})
                if out and out[-1]["role"] == "user":
                    prev = out[-1]["content"]
                    if isinstance(prev, str):
                        out[-1]["content"] = [{"type": "text", "text": prev}]
                    out[-1]["content"].extend(blocks)
                else:
                    out.append({"role": "user", "content": blocks})
        return "\n\n".join(system_parts), out

    def complete(
        self,
        messages: list[LLMMessage],
        tools: list[Any] | None = None,
        *,
        response_format: dict[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout_s: float | None = None,
    ) -> LLMResponse:
        system, encoded = self._encode_messages(messages)
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens if max_tokens is None else int(max_tokens),
            "temperature": self.temperature if temperature is None else float(temperature),
            "messages": encoded,
        }
        if system:
            payload["system"] = system
        if tools:
            payload["tools"] = normalize_tool_schemas(tools, "anthropic")
        if response_format and response_format.get("type") == "json_schema":
            # Anthropic has no response_format; structured output is prompted and
            # parsed by the caller (parse_structured_output).
            schema_text = json.dumps(response_format.get("json_schema", {}).get("schema", {}))[:4000]
            payload["system"] = (system + "\n\n" if system else "") + (
                "Respond with a single JSON value that validates against this JSON Schema: " + schema_text
            )
        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": self.anthropic_version,
        }
        t0 = time.perf_counter()
        body = _post_json(f"{self.base_url}/v1/messages", headers, payload, timeout_s or self.timeout_s)
        latency = (time.perf_counter() - t0) * 1000.0
        blocks = body.get("content")
        if not isinstance(blocks, list):
            raise LLMError("invalid_response", "Anthropic response contains no content blocks.")
        texts: list[str] = []
        tool_calls = []
        reasoning_parts: list[str] = []
        for i, b in enumerate(blocks):
            btype = b.get("type")
            if btype == "text":
                texts.append(str(b.get("text", "")))
            elif btype == "tool_use":
                tool_calls.append(
                    normalize_tool_call(b.get("id") or f"call_{i}", b.get("name", ""), b.get("input") or {})
                )
            elif btype in ("thinking", "redacted_thinking"):
                if b.get("thinking"):
                    reasoning_parts.append(str(b["thinking"]))
        reasoning = "\n".join(reasoning_parts) if reasoning_parts else None
        raw_finish = body.get("stop_reason")
        return LLMResponse(
            text="".join(texts),
            tool_calls=tool_calls,
            finish_reason=normalize_finish_reason(raw_finish, has_tool_calls=bool(tool_calls)),
            usage=normalize_usage(body.get("usage")),
            reasoning=reasoning,
            reasoning_available=reasoning is not None,
            model=str(body.get("model") or self.model),
            provider=self.name,
            latency_ms=round(latency, 2),
            raw_finish_reason=str(raw_finish or ""),
        )


# --------------------------------------------------------------------------- #
# Scripted mock provider (tests / offline demos)
# --------------------------------------------------------------------------- #


class MockLLMProvider(LLMProvider):
    """Deterministic provider that replays a queue of scripted responses.

    Each queue item may be an :class:`LLMResponse`, a dict with ``text`` /
    ``tool_calls`` (list of ``{"id","name","arguments"}``) / ``usage`` /
    ``finish_reason`` / ``reasoning``, a plain string (final text), or an
    exception instance (raised from ``complete``).  When the queue is empty a
    default final response ``"done"`` is returned.
    """

    def __init__(
        self,
        responses: list[Any] | None = None,
        *,
        model: str = "mock-model",
        context_window: int = 8192,
        reasoning_exposed: bool = False,
    ):
        self.name = "mock"
        self.model = model
        self._queue: list[Any] = list(responses or [])
        self.calls: list[dict[str, Any]] = []
        self.capabilities = LLMCapabilities(
            native_tool_calling=True,
            structured_output=True,
            streaming=False,
            reasoning_exposed=reasoning_exposed,
            context_window=context_window,
            tool_schema_dialect="openai",
            tool_format="mock",
            vision=True,
        )

    def info(self) -> LLMProviderInfo:
        return LLMProviderInfo(
            name=self.name,
            model=self.model,
            configured=True,
            available=True,
            reason="scripted mock provider",
            capabilities=self.capabilities,
        )

    def complete(
        self,
        messages: list[LLMMessage],
        tools: list[Any] | None = None,
        *,
        response_format: dict[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout_s: float | None = None,
    ) -> LLMResponse:
        self.calls.append(
            {
                "messages": [m.to_dict() for m in messages],
                "tools": [getattr(t, "name", None) for t in (tools or [])],
                "response_format": response_format,
            }
        )
        item = self._queue.pop(0) if self._queue else "done"
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, LLMResponse):
            return item
        if isinstance(item, str):
            return LLMResponse(
                text=item, finish_reason="stop", usage=LLMUsage.unavailable(), model=self.model, provider=self.name
            )
        if isinstance(item, dict):
            tcs = [
                normalize_tool_call(c.get("id") or f"call_{i}", c.get("name", ""), c.get("arguments", {}))
                for i, c in enumerate(item.get("tool_calls") or [])
            ]
            usage = item.get("usage")
            if isinstance(usage, LLMUsage):
                u = usage
            elif isinstance(usage, dict):
                u = normalize_usage(usage)
            else:
                u = LLMUsage.unavailable()
            reasoning = item.get("reasoning")
            raw_finish = item.get("raw_finish_reason") or item.get("finish_reason")
            if raw_finish is None:
                raw_finish = "tool_calls" if tcs else "stop"
            return LLMResponse(
                text=str(item.get("text", "")),
                tool_calls=tcs,
                finish_reason=normalize_finish_reason(raw_finish, has_tool_calls=bool(tcs)),
                usage=u,
                reasoning=reasoning,
                reasoning_available=reasoning is not None,
                model=self.model,
                provider=self.name,
                raw_finish_reason=str(raw_finish or ""),
            )
        raise LLMError("invalid_response", f"Unsupported mock response item: {type(item).__name__}")


def create_provider(cfg: Any) -> LLMProvider | None:
    """Instantiate a provider from :class:`zion_agent.config.LLMConfig` (or None).

    ``cfg.provider`` values: ``none``, ``openai_compatible`` (also covers
    Ollama/vLLM/LM Studio/OpenRouter via ``base_url``), ``anthropic``,
    ``opencode``, ``mock``.  The API key is read from the environment variable named by
    ``cfg.api_key_env`` unless ``cfg`` carries an explicit ``api_key``.
    """
    name = (getattr(cfg, "provider", "none") or "none").lower()
    if name == "none":
        return None
    api_key = getattr(cfg, "api_key", None) or os.environ.get(getattr(cfg, "api_key_env", ""), "")
    if name == "openai_compatible":
        return OpenAICompatibleProvider(
            cfg.model,
            cfg.base_url or "https://api.openai.com/v1",
            api_key,
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
            timeout_s=cfg.timeout_s,
            context_window=cfg.context_window,
            enable_thinking=getattr(cfg, "enable_thinking", True),
        )
    if name == "anthropic":
        return AnthropicProvider(
            cfg.model,
            api_key,
            base_url=cfg.base_url or "https://api.anthropic.com",
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
            timeout_s=cfg.timeout_s,
            context_window=cfg.context_window,
        )
    if name == "opencode":
        from .opencode import OpencodeProvider

        return OpencodeProvider(cfg.model, cfg.base_url, timeout_s=cfg.timeout_s, context_window=cfg.context_window)
    if name == "mock":
        return MockLLMProvider(model=cfg.model or "mock-model", context_window=cfg.context_window or 8192)
    raise LLMError("invalid_arguments", f"Unknown LLM provider {name!r}.")
