"""Persistent TODO tool set: the agent's durable plan and verification tracker."""

from __future__ import annotations

from typing import Any

from ..todo import VALID_STATUSES, TodoError
from .base import Tool, ToolContext, ToolError, prop, tool_schema


def _handle(ctx: ToolContext, action: str, fn, *args: Any, **kwargs: Any) -> dict[str, Any]:
    ctx.require_todos()
    try:
        result = fn(*args, **kwargs)
    except TodoError as exc:
        raise ToolError(exc.code, exc.message) from exc
    ctx.emit(f"todo.{action}", {"action": action, "task": result}, source="todo")
    return result


def _todo_set_objective(ctx: ToolContext, objective: str) -> dict[str, Any]:
    todos = ctx.require_todos()
    todos.set_objective(objective)
    result = {"objective": objective}
    ctx.emit("todo.objective_set", {"action": "objective_set", **result}, source="todo")
    return result


def _todo_get_objective(ctx: ToolContext, **_: Any) -> dict[str, Any]:
    todos = ctx.require_todos()
    return {"objective": todos.get_objective()}


def _todo_add(
    ctx: ToolContext,
    title: str,
    description: str = "",
    parent_id: str | None = None,
    depends_on: list[str] | None = None,
    priority: int = 0,
    verification_required: bool = False,
) -> dict[str, Any]:
    return _handle(
        ctx,
        "added",
        ctx.require_todos().add_task,
        title,
        description=description,
        parent_id=parent_id,
        depends_on=depends_on,
        priority=priority,
        verification_required=verification_required,
    )


def _todo_update(
    ctx: ToolContext,
    task_id: str,
    title: str | None = None,
    description: str | None = None,
    priority: int | None = None,
    depends_on: list[str] | None = None,
    parent_id: Any = ...,
    verification_required: bool | None = None,
    verification_note: str | None = None,
) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    for key, val in (
        ("title", title),
        ("description", description),
        ("priority", priority),
        ("depends_on", depends_on),
        ("verification_required", verification_required),
        ("verification_note", verification_note),
    ):
        if val is not None:
            fields[key] = val
    if parent_id is not ...:
        fields["parent_id"] = parent_id
    if not fields:
        raise ToolError("invalid_arguments", "Provide at least one field to update.")
    return _handle(ctx, "updated", ctx.require_todos().update_task, task_id, **fields)


def _todo_start(ctx: ToolContext, task_id: str, force: bool = False) -> dict[str, Any]:
    return _handle(ctx, "started", ctx.require_todos().start_task, task_id, force=force)


def _todo_complete(
    ctx: ToolContext, task_id: str, verified: bool = False, verification_note: str = "", force: bool = False
) -> dict[str, Any]:
    return _handle(
        ctx,
        "completed",
        ctx.require_todos().complete_task,
        task_id,
        verified=verified,
        verification_note=verification_note,
        force=force,
    )


def _todo_verify(ctx: ToolContext, task_id: str, passed: bool, note: str = "") -> dict[str, Any]:
    return _handle(ctx, "verified", ctx.require_todos().verify_task, task_id, passed=passed, note=note)


def _todo_fail(ctx: ToolContext, task_id: str, error: str) -> dict[str, Any]:
    return _handle(ctx, "failed", ctx.require_todos().fail_task, task_id, error=error)


def _todo_record_failure(ctx: ToolContext, task_id: str, error: str, set_failed: bool = False) -> dict[str, Any]:
    return _handle(ctx, "failure_recorded", ctx.require_todos().record_failure, task_id, error, set_failed=set_failed)


def _todo_reopen(ctx: ToolContext, task_id: str, reason: str = "") -> dict[str, Any]:
    return _handle(ctx, "reopened", ctx.require_todos().reopen_task, task_id, reason=reason)


def _todo_delete(ctx: ToolContext, task_id: str, recursive: bool = False) -> dict[str, Any]:
    return _handle(ctx, "deleted", ctx.require_todos().delete_task, task_id, recursive=recursive)


def _todo_reorder(
    ctx: ToolContext, task_id: str, before_id: str | None = None, after_id: str | None = None
) -> dict[str, Any]:
    return _handle(ctx, "reordered", ctx.require_todos().reorder, task_id, before_id=before_id, after_id=after_id)


def _todo_get(ctx: ToolContext, task_id: str) -> dict[str, Any]:
    todos = ctx.require_todos()
    try:
        return todos.get_task(task_id)
    except TodoError as exc:
        raise ToolError(exc.code, exc.message) from exc


def _todo_list(ctx: ToolContext, include_completed: bool = True, status: str | None = None) -> dict[str, Any]:
    todos = ctx.require_todos()
    return {
        "objective": todos.get_objective(),
        "counts": todos.counts(),
        "tree": todos.tree(include_completed=include_completed),
        "tasks": todos.list_tasks(status=status, include_completed=include_completed),
        "next_actionable": todos.next_actionable(),
        "blocked": todos.blocked_tasks(),
        "text": todos.render_text(include_completed=include_completed),
    }


def todo_tools() -> list[Tool]:
    """Build TODO tool definitions."""
    task_id = prop("string", "Task id (e.g. 't1_ab12cd').")
    return [
        Tool(
            name="todo_set_objective",
            category="task",
            description="Set (or replace) the overall natural-language objective for the current session. Persisted across restarts.",
            input_schema=tool_schema(
                {"objective": prop("string", "Overall objective.", minLength=1, maxLength=2000)}, required=["objective"]
            ),
            handler=_todo_set_objective,
            side_effects="Persists the objective and notifies subscribers.",
            returns="objective",
        ),
        Tool(
            name="todo_get_objective",
            category="task",
            description="Get the persisted overall objective.",
            input_schema=tool_schema(),
            handler=_todo_get_objective,
            returns="objective",
        ),
        Tool(
            name="todo_add",
            category="task",
            description="Add a TODO task. Supports subtasks (parent_id), dependencies (depends_on), priority and verification requirement.",
            input_schema=tool_schema(
                {
                    "title": prop("string", "Short imperative title.", minLength=1, maxLength=200),
                    "description": prop("string", "Optional details.", maxLength=2000, default=""),
                    "parent_id": prop("string", "Optional parent task id (makes this a subtask)."),
                    "depends_on": prop(
                        "array", "Task ids that must complete first.", items={"type": "string"}, default=[]
                    ),
                    "priority": prop(
                        "integer", "Priority, higher is more urgent.", minimum=-100, maximum=100, default=0
                    ),
                    "verification_required": prop(
                        "boolean", "Require explicit verification before the task counts as verified.", default=False
                    ),
                },
                required=["title"],
            ),
            handler=_todo_add,
            side_effects="Creates a persisted task; emits todo.added.",
            returns="task",
        ),
        Tool(
            name="todo_update",
            category="task",
            description="Update fields of a task (title, description, priority, depends_on, parent_id, verification_required, verification_note).",
            input_schema=tool_schema(
                {
                    "task_id": task_id,
                    "title": prop("string", "New title.", minLength=1, maxLength=200),
                    "description": prop("string", "New description.", maxLength=2000),
                    "priority": prop("integer", "New priority.", minimum=-100, maximum=100),
                    "depends_on": prop("array", "New dependency ids (replaces the list).", items={"type": "string"}),
                    "parent_id": {
                        "type": ["string", "null"],
                        "description": "New parent task id, or null to make it a root task.",
                    },
                    "verification_required": prop("boolean", "Whether verification is required."),
                    "verification_note": prop("string", "Verification note."),
                },
                required=["task_id"],
            ),
            handler=_todo_update,
            side_effects="Updates a persisted task.",
            returns="task",
        ),
        Tool(
            name="todo_start",
            category="task",
            description="Mark a task as in progress (checks dependencies).",
            input_schema=tool_schema(
                {
                    "task_id": task_id,
                    "force": prop("boolean", "Start even if dependencies are incomplete.", default=False),
                },
                required=["task_id"],
            ),
            handler=_todo_start,
            returns="task",
        ),
        Tool(
            name="todo_complete",
            category="task",
            description=(
                "Mark a task completed. Set verified=true only when you have evidence (e.g. a fresh observation) that "
                "the task goal is actually achieved; otherwise the task remains verification_status='unverified'."
            ),
            input_schema=tool_schema(
                {
                    "task_id": task_id,
                    "verified": prop("boolean", "True if the outcome was independently verified.", default=False),
                    "verification_note": prop(
                        "string", "Evidence / note describing how it was verified.", maxLength=1000, default=""
                    ),
                    "force": prop("boolean", "Complete even if dependencies are incomplete.", default=False),
                },
                required=["task_id"],
            ),
            handler=_todo_complete,
            side_effects="Updates task status and verification state.",
            returns="task",
        ),
        Tool(
            name="todo_verify",
            category="task",
            description="Record an independent verification outcome for a task without changing its status.",
            input_schema=tool_schema(
                {
                    "task_id": task_id,
                    "passed": prop("boolean", "Whether verification passed."),
                    "note": prop("string", "Evidence / note.", maxLength=1000, default=""),
                },
                required=["task_id", "passed"],
            ),
            handler=_todo_verify,
            returns="task",
        ),
        Tool(
            name="todo_fail",
            category="task",
            description="Mark a task as failed and record the error (increments failure count).",
            input_schema=tool_schema(
                {"task_id": task_id, "error": prop("string", "What went wrong.", minLength=1, maxLength=1000)},
                required=["task_id", "error"],
            ),
            handler=_todo_fail,
            returns="task",
        ),
        Tool(
            name="todo_record_failure",
            category="task",
            description="Record a non-fatal failure or recovery attempt on a task without changing its status.",
            input_schema=tool_schema(
                {
                    "task_id": task_id,
                    "error": prop("string", "What went wrong / recovery attempted.", minLength=1, maxLength=1000),
                    "set_failed": prop("boolean", "Also mark the task as failed.", default=False),
                },
                required=["task_id", "error"],
            ),
            handler=_todo_record_failure,
            returns="task",
        ),
        Tool(
            name="todo_reopen",
            category="task",
            description="Reopen a completed, failed or cancelled task (back to pending).",
            input_schema=tool_schema(
                {"task_id": task_id, "reason": prop("string", "Why it is reopened.", maxLength=500, default="")},
                required=["task_id"],
            ),
            handler=_todo_reopen,
            returns="task",
        ),
        Tool(
            name="todo_delete",
            category="task",
            description="Delete a task (recursive=true also deletes its subtasks).",
            input_schema=tool_schema(
                {"task_id": task_id, "recursive": prop("boolean", "Also delete subtasks.", default=False)},
                required=["task_id"],
            ),
            handler=_todo_delete,
            side_effects="Permanently removes the task(s) from persistent storage.",
            returns="deleted ids",
        ),
        Tool(
            name="todo_reorder",
            category="task",
            description="Move a task immediately before or after a sibling task.",
            input_schema=tool_schema(
                {
                    "task_id": task_id,
                    "before_id": prop("string", "Insert before this sibling."),
                    "after_id": prop("string", "Insert after this sibling."),
                },
                required=["task_id"],
            ),
            handler=_todo_reorder,
            returns="task",
        ),
        Tool(
            name="todo_get",
            category="task",
            description="Get one task by id.",
            input_schema=tool_schema({"task_id": task_id}, required=["task_id"]),
            handler=_todo_get,
            returns="task",
        ),
        Tool(
            name="todo_list",
            category="task",
            description="List the persistent TODO plan: tree, counts, next actionable and blocked tasks.",
            input_schema=tool_schema(
                {
                    "include_completed": prop("boolean", "Include completed/cancelled tasks.", default=True),
                    "status": prop("string", "Optional exact status filter.", enum=list(VALID_STATUSES)),
                }
            ),
            handler=_todo_list,
            returns="objective, counts, tree, tasks, next_actionable, blocked, text",
        ),
    ]
