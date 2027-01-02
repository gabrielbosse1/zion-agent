"""Provider-independent reasoning-LLM interface (not used in Stage 1 operation).

The harness never requires an LLM to start or operate.  This layer exists so a
reasoning model can later drive exactly the same tools through a normalised
interface that hides provider differences:

* :class:`LLMProvider` – one ``complete()`` call returning an
  :class:`LLMResponse` with normalised text, tool calls, finish reason and
  usage.
* :mod:`zion_agent.llm.normalize` – tool-schema dialects, tool-argument
  parsing, finish-reason/usage normalisation and structured-output parsing.
* :mod:`zion_agent.llm.providers` – OpenAI-compatible, Anthropic and mock
  providers (plus a factory).
* :class:`~zion_agent.llm.manager.LLMManager` – config-driven provider lifecycle
  and session usage accounting (token counts are reported as unavailable when
  the provider does not supply them).

Reasoning/thinking text is only exposed when a provider's API actually returns
it; otherwise ``LLMResponse.reasoning`` is ``None`` and ``reasoning_available``
is False.  The harness never fabricates reasoning.
"""

from __future__ import annotations

import abc
from dataclasses import asdict, dataclass, field
from typing import Any


class LLMError(Exception):
    """Structured LLM error.

    Codes: ``not_configured``, ``unavailable``, ``timeout``, ``api_error``,
    ``invalid_response``, ``unsupported``, ``unauthorized``, ``model_not_found``.
    """

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}


@dataclass
class LLMCapabilities:
    """What a provider/model supports.

    Attributes:
        native_tool_calling: Provider accepts structured tool definitions.
        structured_output: Provider can enforce a JSON schema (or we fall back
            to JSON parsing of the text).
        streaming: Provider supports streaming deltas.
        reasoning_exposed: API returns reasoning/thinking text.
        context_window: Model context window in tokens (0 = unknown).
        tool_schema_dialect: ``openai`` | ``anthropic`` | ``gemini`` | ``generic``.
        vision: Whether the provider adapter can forward image attachments
            (``LLMMessage.images``) to the model.
    """

    native_tool_calling: bool = True
    structured_output: bool = False
    streaming: bool = False
    reasoning_exposed: bool = False
    context_window: int = 0
    tool_schema_dialect: str = "openai"
    tool_format: str = ""
    vision: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LLMToolCall:
    """A normalised tool call requested by the model.

    Attributes:
        id: Provider call id (generated locally when the provider has none).
        name: Tool name (provider namespaces stripped).
        arguments: Parsed arguments dict.
        raw_arguments: Original argument payload (string or dict) for debugging.
        parse_error: Set when the provider sent invalid JSON arguments.
    """

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    raw_arguments: Any = None
    parse_error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LLMUsage:
    """Token usage reported (or estimated) for one or more calls.

    ``available`` is False when the provider did not report usage; ``estimated``
    is True when values come from the harness' heuristic token estimate.
    """

    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    cached_input_tokens: int | None = None
    reasoning_tokens: int | None = None
    available: bool = False
    estimated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def unavailable(cls) -> "LLMUsage":
        return cls(available=False)

    def add(self, other: "LLMUsage") -> "LLMUsage":
        """Return the element-wise sum (None stays None, available = both/any)."""

        def s(a: int | None, b: int | None) -> int | None:
            if a is None and b is None:
                return None
            return int(a or 0) + int(b or 0)

        return LLMUsage(
            input_tokens=s(self.input_tokens, other.input_tokens),
            output_tokens=s(self.output_tokens, other.output_tokens),
            total_tokens=s(self.total_tokens, other.total_tokens),
            cached_input_tokens=s(self.cached_input_tokens, other.cached_input_tokens),
            reasoning_tokens=s(self.reasoning_tokens, other.reasoning_tokens),
            available=bool(self.available or other.available),
            estimated=bool(self.estimated or other.estimated),
        )


@dataclass
class LLMMessage:
    """Provider-neutral chat message.

    Roles: ``system``, ``user``, ``assistant``, ``tool``.  For tool results,
    ``tool_call_id`` and ``name`` link back to the assistant's tool call.
    ``images`` carries optional base64-encoded image attachments for user
    messages: ``[{"data": "<base64>", "media_type": "image/jpeg"}]``.
    """

    role: str
    content: str = ""
    reasoning: str = ""  # the model's <think> text on assistant turns; part of the trained history
    tool_calls: list[LLMToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None
    images: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.reasoning:
            d["reasoning_content"] = self.reasoning
        if self.tool_calls:
            d["tool_calls"] = [c.to_dict() for c in self.tool_calls]
        if self.tool_call_id:
            d["tool_call_id"] = self.tool_call_id
        if self.name:
            d["name"] = self.name
        if self.images:
            d["image_count"] = len(self.images)
            d["images"] = [
                {"media_type": im.get("media_type", "image/jpeg"), "base64_length": len(im.get("data", ""))}
                for im in self.images
            ]
        return d


@dataclass
class LLMResponse:
    """Normalised response from any provider.

    Attributes:
        text: Assistant text (may be empty when only tool calls are returned).
        tool_calls: Normalised tool calls.
        finish_reason: ``stop`` | ``tool_calls`` | ``length`` | ``content_filter`` | ``error`` | ``unknown``.
        usage: Normalised token usage (unavailable when not reported).
        reasoning: Provider-supplied reasoning/thinking text, or None.
        reasoning_available: Whether the provider exposed reasoning text.
        model: Model id reported by the provider.
        provider: Provider name.
        latency_ms: Round-trip latency.
        raw_finish_reason: Original finish reason string.
        raw: Raw provider payload (optional, for debugging).
    """

    text: str = ""
    tool_calls: list[LLMToolCall] = field(default_factory=list)
    finish_reason: str = "stop"
    usage: LLMUsage = field(default_factory=LLMUsage)
    reasoning: str | None = None
    reasoning_available: bool = False
    model: str = ""
    provider: str = ""
    latency_ms: float = 0.0
    raw_finish_reason: str = ""
    raw: Any = None

    def to_dict(self, include_raw: bool = False) -> dict[str, Any]:
        d = {
            "text": self.text,
            "tool_calls": [c.to_dict() for c in self.tool_calls],
            "finish_reason": self.finish_reason,
            "usage": self.usage.to_dict(),
            "reasoning": self.reasoning,
            "reasoning_available": self.reasoning_available,
            "model": self.model,
            "provider": self.provider,
            "latency_ms": self.latency_ms,
            "raw_finish_reason": self.raw_finish_reason,
        }
        if include_raw:
            d["raw"] = self.raw
        return d


@dataclass
class LLMProviderInfo:
    """Static provider description for the UI."""

    name: str
    model: str
    base_url: str = ""
    configured: bool = False
    available: bool = False
    reason: str = ""
    capabilities: LLMCapabilities = field(default_factory=LLMCapabilities)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d


class LLMProvider(abc.ABC):
    """Abstract chat-completion provider with tool calling.

    Implementations translate :class:`LLMMessage` lists and
    :class:`~zion_agent.tools.base.Tool` definitions into the provider's wire
    format (see :func:`zion_agent.llm.normalize.normalize_tool_schemas`) and
    normalise the response back into :class:`LLMResponse`.
    """

    name: str = "provider"
    capabilities: LLMCapabilities = LLMCapabilities()

    @abc.abstractmethod
    def info(self) -> LLMProviderInfo:
        """Describe configuration/availability without making network calls."""

    def models(self) -> list[str]:
        """Names of the models the service offers now. Asks the service, so it also checks the connection.

        Raises:
            LLMError: The service does not answer or has no list.
        """
        raise LLMError("unsupported", "This service has no list of models.")

    def close(self) -> None:
        """Release what the provider holds, such as a server it started."""

    @abc.abstractmethod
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
        """Run one completion; must raise :class:`LLMError` on failure."""
