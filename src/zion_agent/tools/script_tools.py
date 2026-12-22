"""Code-as-policy script library tools: ``save_script``, ``list_scripts``, ``get_script``,
``run_script`` and ``delete_script``.

The reasoning LLM saves reusable Python policies through ``save_script`` into organized
folders under ``data/scripts/<folder>/<name>.py``; any of them can be executed later with
``run_script`` (same sandbox and tool bridge as ``execute_python``).  These tools are in the
``code`` category and therefore never exposed inside the sandbox itself.
"""

from __future__ import annotations

from typing import Any

from ..script_library import ScriptLibraryError, scripts_from_services
from .base import Tool, ToolContext, ToolError, prop, tool_schema


def _raise(exc: ScriptLibraryError) -> None:
    raise ToolError(exc.code, exc.message, exc.details) from exc


def _save_script(
    ctx: ToolContext,
    name: str,
    code: str,
    folder: str = "general",
    description: str | None = None,
    tags: list[str] | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    lib = scripts_from_services(ctx)
    try:
        meta = lib.save(name, code, folder=folder, description=description, tags=tags, overwrite=overwrite)
    except ScriptLibraryError as exc:
        _raise(exc)
        raise AssertionError("unreachable")
    ctx.emit(
        "script.saved",
        {
            "folder": meta["folder"],
            "name": meta["name"],
            "version": meta["version"],
            "lines": meta["lines"],
            "description": meta["description"][:200],
        },
        source="code",
    )
    return {**meta, "message": f"Saved {meta['folder']}/{meta['name']} (version {meta['version']})."}


def _list_scripts(ctx: ToolContext, folder: str | None = None) -> dict[str, Any]:
    lib = scripts_from_services(ctx)
    try:
        return lib.list(folder=folder)
    except ScriptLibraryError as exc:
        _raise(exc)
        raise AssertionError("unreachable")


def _get_script(ctx: ToolContext, name: str, folder: str | None = None) -> dict[str, Any]:
    lib = scripts_from_services(ctx)
    try:
        return lib.get(name, folder=folder)
    except ScriptLibraryError as exc:
        _raise(exc)
        raise AssertionError("unreachable")


def _delete_script(ctx: ToolContext, name: str, folder: str | None = None) -> dict[str, Any]:
    lib = scripts_from_services(ctx)
    try:
        meta = lib.delete(name, folder=folder)
    except ScriptLibraryError as exc:
        _raise(exc)
        raise AssertionError("unreachable")
    ctx.emit("script.deleted", {"folder": meta["folder"], "name": meta["name"]}, source="code")
    return {**meta, "deleted": True}


def _run_script(
    ctx: ToolContext, name: str, folder: str | None = None, timeout_s: float | None = None
) -> dict[str, Any]:
    lib = scripts_from_services(ctx)
    try:
        meta = lib.get(name, folder=folder)
    except ScriptLibraryError as exc:
        _raise(exc)
        raise AssertionError("unreachable")
    sandbox = getattr(ctx.services, "sandbox", None)
    cfg = getattr(ctx.services, "config", None)
    if sandbox is None:
        raise ToolError("python_unavailable", "Python execution sandbox is not available.")
    limit = float(
        timeout_s if timeout_s is not None else getattr(getattr(cfg, "execution", None), "python_timeout_s", 10.0)
    )
    limit = min(max(limit, 0.1), 300.0)
    memory_mb = int(getattr(getattr(cfg, "execution", None), "python_memory_mb", 768))
    res = sandbox.run(meta["code"], ctx, timeout_s=limit, memory_mb=memory_mb)
    payload = res.to_dict()
    payload["script"] = {"folder": meta["folder"], "name": meta["name"], "version": meta["version"]}
    payload["code"] = meta["code"]
    ctx.emit(
        "python.executed",
        {
            "ok": res.ok,
            "duration_ms": res.duration_ms,
            "timed_out": res.timed_out,
            "tool_calls": res.tool_calls,
            "script": f"{meta['folder']}/{meta['name']}",
            "stdout_excerpt": res.stdout[:600],
            "error": res.error,
            "result_excerpt": str(res.result_repr)[:300],
        },
        source="sandbox",
    )
    return payload


def script_tools() -> list[Tool]:
    """Build the script-library tool definitions (category ``code``)."""
    return [
        Tool(
            name="save_script",
            category="code",
            exposed_to_sandbox=False,
            description=(
                "Save a reusable code-as-policy Python script into an organized folder under data/scripts/<folder>/<name>.py. "
                "The code is statically validated with the sandbox rules (allowed imports: math, statistics, json, itertools, "
                "functools, collections, random, re, time, decimal, fractions; any sandbox tool callable as a function). "
                "Saving an existing script requires overwrite=true and increments its version. Folders are e.g. 'grasping', "
                "'sorting', 'folding', 'cables'; names should be snake_case verbs."
            ),
            input_schema=tool_schema(
                {
                    "name": prop(
                        "string",
                        "Script name (snake_case identifier, e.g. 'pick_and_verify').",
                        minLength=1,
                        maxLength=40,
                    ),
                    "code": prop("string", "Python source code of the policy.", minLength=1, maxLength=50000),
                    "folder": prop(
                        "string",
                        "Organizing folder (e.g. 'grasping', 'sorting', 'folding', 'cables').",
                        default="general",
                        maxLength=40,
                    ),
                    "description": prop(
                        "string",
                        "Short description of what the script does (kept on overwrite when omitted).",
                        maxLength=500,
                    ),
                    "tags": prop("array", "Optional tags for discoverability.", items={"type": "string"}, maxItems=20),
                    "overwrite": prop("boolean", "Replace an existing script of the same folder/name.", default=False),
                },
                required=["name", "code"],
            ),
            handler=_save_script,
            side_effects="Writes a validated Python file under data/scripts/<folder>/ and updates the script index.",
            returns="name, folder, description, tags, version, path, size_bytes, lines, created_at, updated_at, message",
        ),
        Tool(
            name="list_scripts",
            category="code",
            exposed_to_sandbox=False,
            description="List saved code-as-policy scripts and folders (metadata only; use get_script for source).",
            input_schema=tool_schema({"folder": prop("string", "Optional folder filter.")}),
            handler=_list_scripts,
            returns="root, count, folders{}, scripts[]",
        ),
        Tool(
            name="get_script",
            category="code",
            exposed_to_sandbox=False,
            description="Get one saved script's metadata and full source code.",
            input_schema=tool_schema(
                {
                    "name": prop("string", "Script name.", minLength=1),
                    "folder": prop("string", "Folder (optional when the name is unique)."),
                },
                required=["name"],
            ),
            handler=_get_script,
            returns="name, folder, description, tags, version, path, code, ...",
        ),
        Tool(
            name="run_script",
            category="code",
            exposed_to_sandbox=False,
            destructive=True,
            description="Execute a saved code-as-policy script in the Python sandbox (same tool bridge as execute_python).",
            input_schema=tool_schema(
                {
                    "name": prop("string", "Script name.", minLength=1),
                    "folder": prop("string", "Folder (optional when the name is unique)."),
                    "timeout_s": prop(
                        "number", "Wall-clock timeout in seconds (default from config).", minimum=0.1, maximum=300.0
                    ),
                },
                required=["name"],
            ),
            handler=_run_script,
            side_effects="Runs the stored Python code in a child process; code may invoke any sandbox-exposed tool.",
            returns="{ok, result, result_repr, stdout, error, duration_ms, timed_out, tool_calls, script}",
            timeout_s=300.0,
        ),
        Tool(
            name="delete_script",
            category="code",
            exposed_to_sandbox=False,
            description="Delete a saved script from the library.",
            input_schema=tool_schema(
                {
                    "name": prop("string", "Script name.", minLength=1),
                    "folder": prop("string", "Folder (optional when the name is unique)."),
                },
                required=["name"],
            ),
            handler=_delete_script,
            side_effects="Deletes the script file and removes its index entry.",
            returns="deleted metadata, deleted=true",
        ),
    ]
