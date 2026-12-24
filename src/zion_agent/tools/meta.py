"""Meta tools: tool discovery, sandboxed Python execution and simple waits."""

from __future__ import annotations

import time
from typing import Any

from .base import Tool, ToolContext, ToolError, prop, tool_schema


def _list_tools(ctx: ToolContext, category: str | None = None) -> dict[str, Any]:
    registry = _registry(ctx)
    categories = registry.categories()
    if category is not None and category not in categories:
        raise ToolError("invalid_arguments", f"Unknown category {category!r}.", {"available": sorted(categories)})
    tools = registry.list(category=category)
    return {
        "count": len(tools),
        "categories": categories,
        "tools": [
            {
                "name": t.name,
                "category": t.category,
                "description": t.description,
                "side_effects": t.side_effects,
                "destructive": t.destructive,
                "required": t.input_schema.get("required", []),
                "parameters": list((t.input_schema.get("properties") or {}).keys()),
            }
            for t in tools
        ],
    }


def _registry(ctx: ToolContext) -> Any:
    reg = getattr(ctx.services, "registry", None)
    if reg is None:
        raise ToolError("internal_error", "Tool registry is not attached to this context.")
    return reg


def _get_tool_schema(ctx: ToolContext, name: str) -> dict[str, Any]:
    registry = _registry(ctx)
    listed = {t.name: t for t in registry.list()}
    if name not in listed:
        raise ToolError("unknown_tool", f"Tool {name!r} is not registered.", {"available": sorted(listed)})
    return listed[name].to_dict()


def _execute_python(ctx: ToolContext, code: str, timeout_s: float | None = None) -> dict[str, Any]:
    sandbox = getattr(ctx.services, "sandbox", None)
    cfg = getattr(ctx.services, "config", None)
    if sandbox is None:
        raise ToolError("python_unavailable", "Python execution sandbox is not available.")
    limit = float(
        timeout_s if timeout_s is not None else getattr(getattr(cfg, "execution", None), "python_timeout_s", 10.0)
    )
    limit = min(max(limit, 0.1), 300.0)
    memory_mb = int(getattr(getattr(cfg, "execution", None), "python_memory_mb", 768))
    res = sandbox.run(code, ctx, timeout_s=limit, memory_mb=memory_mb)
    payload = res.to_dict()
    ctx.emit(
        "python.executed",
        {
            "ok": res.ok,
            "duration_ms": res.duration_ms,
            "timed_out": res.timed_out,
            "tool_calls": res.tool_calls,
            "code": code[:4000],
            "code_length": len(code),
            "stdout_excerpt": res.stdout[:600],
            "error": res.error,
            "result_excerpt": str(res.result_repr)[:300],
        },
        source="sandbox",
    )
    return payload


def _wait(ctx: ToolContext, seconds: float) -> dict[str, Any]:
    robot = ctx.services.robot_provider() if ctx.services.robot_provider else None
    if robot is not None and robot.is_connected:
        robot.advance(float(seconds))
    else:
        time.sleep(float(seconds))
    return {"waited_s": round(float(seconds), 3)}


def meta_tools() -> list[Tool]:
    """Build meta tool definitions."""
    return [
        Tool(
            name="list_tools",
            category="meta",
            description="List registered tools with categories, descriptions, side effects and parameter names.",
            input_schema=tool_schema(
                {"category": prop("string", "Optional filter: one of the categories in the result.")}
            ),
            handler=_list_tools,
            returns="count, categories, tools[]",
        ),
        Tool(
            name="get_tool_schema",
            category="meta",
            description="Get the full JSON schema and documentation of one tool.",
            input_schema=tool_schema({"name": prop("string", "Tool name.")}, required=["name"]),
            handler=_get_tool_schema,
            returns="tool schema",
        ),
        Tool(
            name="execute_python",
            category="code",
            exposed_to_sandbox=False,
            description=(
                "Execute Python code in a restricted child-process sandbox. The same robotics tool functions are "
                "available as Python functions (e.g. get_robot_state(), move_to_joints(positions={...}), localize_object(...)) "
                "or via call_tool(name, **kwargs). Allowed imports: math, statistics, json, itertools, functools, "
                "collections, random, re, time, decimal, fractions. The value of a trailing expression is returned."
            ),
            input_schema=tool_schema(
                {
                    "code": prop("string", "Python source code to execute.", minLength=1, maxLength=50000),
                    "timeout_s": prop(
                        "number", "Wall-clock timeout in seconds (default from config).", minimum=0.1, maximum=300.0
                    ),
                },
                required=["code"],
            ),
            handler=_execute_python,
            side_effects="Runs code in a child process; code may invoke any sandbox-exposed tool (including robot motion).",
            returns="{ok, result, result_repr, stdout, error, duration_ms, timed_out, tool_calls}",
            timeout_s=300.0,
        ),
        Tool(
            name="wait",
            category="meta",
            description="Pause for a number of seconds (useful between observations).",
            input_schema=tool_schema(
                {"seconds": prop("number", "Seconds to wait (0-30).", minimum=0.0, maximum=30.0)}, required=["seconds"]
            ),
            handler=_wait,
            side_effects="Blocks for the requested time.",
            returns="waited_s",
        ),
    ]
