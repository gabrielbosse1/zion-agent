"""Provider-independent LLM integration layer (optional in Stage 1)."""

from .base import (  # noqa: F401
    LLMCapabilities,
    LLMError,
    LLMMessage,
    LLMProvider,
    LLMProviderInfo,
    LLMResponse,
    LLMToolCall,
    LLMUsage,
)
from .manager import LLMManager  # noqa: F401
from .normalize import (  # noqa: F401
    extract_json,
    normalize_finish_reason,
    normalize_tool_call,
    normalize_tool_name,
    normalize_tool_schemas,
    normalize_usage,
    parse_structured_output,
    parse_tool_arguments,
)
