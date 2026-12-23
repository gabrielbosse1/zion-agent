"""LLM manager: provider lifecycle, session usage accounting and status for the UI.

Token/context information handling:
    * usage is the sum of provider-reported token counts (``usage.available``);
    * when a provider does not report usage, ``available`` stays False and the
      UI shows "Unavailable"; the harness also keeps a heuristic estimate of
      the context size labelled ``estimated``;
    * context utilisation is only computed when the provider declares a
      context window.
"""

from __future__ import annotations

import threading
import time
from typing import Any

from ..config import AppConfig
from ..events import Event, EventBus
from ..tools.base import ToolRegistry
from .base import LLMError, LLMMessage, LLMProvider, LLMResponse, LLMUsage
from .providers import create_provider


class LLMManager:
    """Owns the optional reasoning-LLM provider and tracks session usage.

    Args:
        config: Application config (``config.llm`` is read at init and by
            :meth:`reconfigure`).
        event_bus: Optional bus for ``llm.*`` events.
        session_id: Session id stamped on events.
    """

    def __init__(self, config: AppConfig, event_bus: EventBus | None = None, session_id: str = ""):
        self.config = config
        self.events = event_bus
        self.session_id = session_id
        self._lock = threading.RLock()
        self._provider: LLMProvider | None = None
        self._init_error = ""
        self.started_at = time.time()
        self.calls = 0
        self.failures = 0
        self.usage = LLMUsage.unavailable()
        self.last_response_meta: dict[str, Any] | None = None
        self._context_tokens_estimate = 0
        try:
            self._provider = create_provider(config.llm)
        except LLMError as exc:
            self._init_error = exc.message

    def _emit(self, kind: str, data: dict[str, Any]) -> None:
        if self.events is not None:
            self.events.publish(Event(kind=kind, data=data, source="llm", session_id=self.session_id))

    @property
    def provider(self) -> LLMProvider | None:
        """Active provider instance (None when ``provider='none'``)."""
        return self._provider

    def set_provider(self, provider: LLMProvider | None) -> None:
        """Replace the provider (used by tests and reconfigure)."""
        with self._lock:
            self._provider = provider
            self._init_error = ""

    def reconfigure(self) -> dict[str, Any]:
        """Re-create the provider from the current ``config.llm``."""
        self.close()
        with self._lock:
            self._init_error = ""
            try:
                self._provider = create_provider(self.config.llm)
            except LLMError as exc:
                self._init_error = exc.message
            self.reset_usage()
        return self.status()

    def close(self) -> None:
        """Let go of the provider and stop a server it started."""
        with self._lock:
            provider, self._provider = self._provider, None
        if provider is not None:
            provider.close()

    def reset_usage(self) -> None:
        """Reset token counters and the call counter for a new session."""
        with self._lock:
            self.calls = 0
            self.failures = 0
            self.usage = LLMUsage.unavailable()
            self.last_response_meta = None
            self._context_tokens_estimate = 0
            self.started_at = time.time()

    def complete(
        self,
        messages: list[LLMMessage],
        tools: ToolRegistry | list[Any] | None = None,
        *,
        response_format: dict[str, Any] | None = None,
        context_tokens_estimate: int | None = None,
        max_tokens: int | None = None,
        timeout_s: float | None = None,
    ) -> LLMResponse:
        """Call the provider, accumulating usage and emitting ``llm.response``.

        ``max_tokens`` and ``timeout_s`` replace the configured ones, for a question that needs a short answer.

        Raises:
            LLMError: ``not_configured`` when no provider is configured, or the
                provider's own normalised error.
        """
        with self._lock:
            provider = self._provider
        if provider is None:
            raise LLMError("not_configured", self._init_error or "No LLM provider configured (llm.provider='none').")
        if isinstance(tools, ToolRegistry):
            tool_list = tools.list()
        else:
            tool_list = list(tools or [])
        if context_tokens_estimate is not None:
            self._context_tokens_estimate = int(context_tokens_estimate)
        cfg = self.config.llm
        try:
            resp = provider.complete(
                messages,
                tool_list or None,
                response_format=response_format,
                temperature=cfg.temperature,
                max_tokens=max_tokens or cfg.max_tokens,
                timeout_s=timeout_s or cfg.timeout_s,
            )
        except LLMError as exc:
            with self._lock:
                self.failures += 1
            self._emit("llm.error", {"provider": provider.name, "error": exc.to_dict()})
            raise
        except Exception as exc:
            with self._lock:
                self.failures += 1
            err = LLMError("api_error", f"{type(exc).__name__}: {exc}")
            self._emit("llm.error", {"provider": provider.name, "error": err.to_dict()})
            raise err from exc
        with self._lock:
            self.calls += 1
            if resp.usage.available:
                self.usage = self.usage.add(resp.usage) if self.usage.available else resp.usage
            self.last_response_meta = resp.to_dict(include_raw=False)
        self._emit(
            "llm.response",
            {
                "provider": resp.provider,
                "model": resp.model,
                "finish_reason": resp.finish_reason,
                "text_length": len(resp.text),
                "tool_calls": [c.name for c in resp.tool_calls],
                "latency_ms": resp.latency_ms,
                "usage": resp.usage.to_dict(),
                "reasoning_available": resp.reasoning_available,
            },
        )
        return resp

    def status(self) -> dict[str, Any]:
        """Provider/model/usage summary for the System screen (never makes network calls)."""
        with self._lock:
            provider = self._provider
            usage = self.usage
            calls, failures = self.calls, self.failures
            ctx_est = self._context_tokens_estimate
            last = self.last_response_meta
        if provider is None:
            info = {
                "name": "none",
                "model": self.config.llm.model,
                "base_url": self.config.llm.base_url,
                "configured": False,
                "available": False,
                "reason": self._init_error or "No language model is connected. Choose one in Settings.",
                "capabilities": {},
            }
            return {
                "connected": False,
                "provider": info,
                "tokens": {
                    "input": None,
                    "output": None,
                    "total": None,
                    "available": False,
                    "estimated": False,
                    "note": "Unavailable: no LLM provider connected.",
                },
                "calls": calls,
                "failures": failures,
                "context_window": 0,
                "context_used_reported": None,
                "context_used_estimated": ctx_est,
                "context_utilization": None,
                "last_response": last,
                "session_duration_s": round(time.time() - self.started_at, 1),
            }
        info = provider.info().to_dict()
        caps = info.get("capabilities") or {}
        window = int(caps.get("context_window") or 0)
        used_reported = usage.total_tokens if usage.available else None
        utilization = None
        if window > 0:
            ref = used_reported if used_reported is not None else ctx_est
            utilization = round(min(1.0, float(ref) / float(window)), 4)
        return {
            "connected": bool(info.get("available", False)),
            "provider": info,
            "tokens": {
                "input": usage.input_tokens,
                "output": usage.output_tokens,
                "total": used_reported,
                "cached_input": usage.cached_input_tokens,
                "reasoning": usage.reasoning_tokens,
                "available": bool(usage.available),
                "estimated": bool(usage.estimated),
                "note": (
                    "" if usage.available else "Unavailable from provider: token counts are not reported by this API."
                ),
            },
            "calls": calls,
            "failures": failures,
            "context_window": window,
            "context_used_reported": used_reported,
            "context_used_estimated": ctx_est,
            "context_utilization": utilization,
            "last_response": last,
            "session_duration_s": round(time.time() - self.started_at, 1),
        }
