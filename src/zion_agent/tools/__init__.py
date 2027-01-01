"""Unified tool system: base classes, built-in tools and registration helper."""

from __future__ import annotations

from .base import (
    Services,
    Tool,
    ToolContext,
    ToolError,
    ToolRegistry,
    ToolResult,
    prop,
    raise_robot_error,
    tool_schema,
    validate_schema,
)
from .contact_tools import contact_tools
from .control import control_tools
from .end_effector_tools import end_effector_tools
from .geometry import geometry_tools
from .manipulation import manipulation_tools
from .meta import meta_tools
from .observation import observation_tools
from .perception_tools import perception_tools
from .recovery import recovery_tools
from .script_tools import script_tools
from .todo_tools import todo_tools
from .visual_grasp import visual_grasp_tools
from .vla_tools import vla_tools


def register_builtin_tools(registry: ToolRegistry) -> ToolRegistry:
    """Register every built-in tool on ``registry`` and return it.

    Tool names are unique; registration order is observation → control →
    perception → vla → task → code → meta so the UI lists them naturally.
    """
    for factory in (
        observation_tools,
        control_tools,
        end_effector_tools,
        geometry_tools,
        manipulation_tools,
        visual_grasp_tools,
        perception_tools,
        recovery_tools,
        contact_tools,
        vla_tools,
        todo_tools,
        script_tools,
        meta_tools,
    ):
        for tool in factory():
            registry.register(tool)
    return registry


__all__ = [
    "Services",
    "Tool",
    "ToolContext",
    "ToolError",
    "ToolRegistry",
    "ToolResult",
    "prop",
    "raise_robot_error",
    "tool_schema",
    "validate_schema",
    "register_builtin_tools",
]
