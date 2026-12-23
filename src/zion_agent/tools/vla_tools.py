"""WAM / VLA delegation tools: ``wam_act``, ``stop_wam``, ``wam_status`` and ``wam_wait``.

The "WAM" (world-action-model / VLA) layer is the harness's delegated manipulation backend:
SmolVLA in production, or the explicitly labelled scripted demonstration backend in Stage 1.
The tools never report a delegated task as achieved.  ``wam_act`` and ``wam_wait`` return
``needs_verification: true`` when a backend finished; the caller (UI operator or reasoning
agent) must inspect the environment and verify the outcome itself.

Naming follows the Agentic GR00T 2 showcase (``wam_act`` / ``stop_wam``); internally the
backends and manager live in :mod:`zion_agent.vla`.
"""

from __future__ import annotations

from typing import Any

from ..vla.base import VLAError
from .base import Tool, ToolContext, ToolError, prop, tool_schema


def _raise(exc: VLAError) -> None:
    raise ToolError(exc.code, exc.message, exc.details) from exc


_VERIFY_NOTICE_DONE = (
    "Execution finished but the objective is NOT verified. Capture fresh observations "
    "(e.g. get_image / localize_object) and confirm the result before completing any task."
)
_VERIFY_NOTICE_FAILED = "Execution finished without success; inspect the scene and recover."
_VERIFY_NOTICE_RUNNING = "Execution is running in the background. Use wam_wait or wam_status, then verify the result."


def _notice(ex: dict[str, Any]) -> str:
    if ex.get("finished"):
        return _VERIFY_NOTICE_DONE if ex.get("needs_verification") else _VERIFY_NOTICE_FAILED
    return _VERIFY_NOTICE_RUNNING


def _wam_status(ctx: ToolContext, execution_id: str | None = None) -> dict[str, Any]:
    """With ``execution_id``: that execution's record.  Without: backend status + recent executions."""
    vla = ctx.require_vla()
    if execution_id:
        try:
            return vla.get_execution(execution_id)
        except VLAError as exc:
            _raise(exc)
            raise AssertionError("unreachable")
    status = vla.status()
    recent = vla.list_executions(limit=5)
    return {
        "status": status,
        "recent_executions": recent,
        "running_execution_id": status.get("running_execution_id"),
    }


def _wam_act(
    ctx: ToolContext,
    task: str,
    timeout_s: float | None = None,
    max_steps: int | None = None,
    wait: bool = False,
    cameras: list[str] | None = None,
    policy: str = "",
) -> dict[str, Any]:
    vla = ctx.require_vla()
    try:
        ex = vla.start_task(
            task, origin=ctx.origin, timeout_s=timeout_s, max_steps=max_steps, cameras=cameras, policy=policy
        )
        execution_id = ex["execution_id"]
        if wait:
            limit = (timeout_s or vla.cfg.max_duration_s) + vla.cfg.load_timeout_s + 5.0
            ex = vla.wait(execution_id, timeout_s=limit)  # returns as soon as it finishes
    except VLAError as exc:
        _raise(exc)
        raise AssertionError("unreachable")
    ex["verification_notice"] = _notice(ex)
    return ex


def _wam_wait(ctx: ToolContext, execution_id: str, timeout_s: float = 30.0) -> dict[str, Any]:
    vla = ctx.require_vla()
    try:
        ex = vla.wait(execution_id, timeout_s=timeout_s)
    except VLAError as exc:
        _raise(exc)
        raise AssertionError("unreachable")
    if not ex.get("finished"):
        ex["verification_notice"] = f"Still running after waiting {timeout_s:g} s; call wam_wait again or stop_wam."
    elif ex.get("needs_verification"):
        ex["verification_notice"] = (
            "Execution finished but the objective is NOT verified. Inspect the environment to confirm success."
        )
    return ex


def _wam_list_executions(ctx: ToolContext, limit: int = 10) -> dict[str, Any]:
    """List recent WAM/VLA execution records (newest first, without step lists)."""
    vla = ctx.require_vla()
    try:
        executions = vla.list_executions(limit=limit)
    except VLAError as exc:
        _raise(exc)
        raise AssertionError("unreachable")
    return {"count": len(executions), "executions": executions}


def _replay_episode(
    ctx: ToolContext, dataset: str, episode: int, arm: str = "", units: str = "robot", speed: float = 1.0
) -> dict[str, Any]:
    vla = ctx.require_vla()
    try:
        ex = vla.start_replay(dataset, episode, arm=arm, units=units, speed=speed, origin=ctx.origin)
    except VLAError as exc:
        _raise(exc)
        raise AssertionError("unreachable")
    ex["verification_notice"] = _notice(ex)
    return ex


def _stop_wam(ctx: ToolContext, execution_id: str | None = None) -> dict[str, Any]:
    """Stop a running WAM execution: the given id, or the currently running one when omitted."""
    vla = ctx.require_vla()
    try:
        if not execution_id:
            active = (vla.status() or {}).get("running_execution_id")
            if not active:
                return {
                    "ok": True,
                    "execution_id": None,
                    "message": "No WAM execution is currently running; nothing to stop.",
                    "state": "idle",
                }
            execution_id = str(active)
        ex = vla.cancel(execution_id)
        ex.setdefault("ok", True)
        return ex
    except VLAError as exc:
        _raise(exc)
        raise AssertionError("unreachable")


def vla_tools() -> list[Tool]:
    """Build the WAM / VLA tool definitions (``wam_act``, ``stop_wam``, ``wam_status``, ``wam_wait``)."""
    return [
        Tool(
            name="wam_act",
            category="vla",
            destructive=True,
            description=(
                "Let a learned policy move the robot for one manipulation task. wam_status lists the policies "
                "and what each can do. Starts asynchronously and returns an execution_id; set wait=true "
                "to block until the backend finishes. Finishing does NOT mean success: always verify the environment "
                "(get_image / localize_object) before treating the task as done. Use this only for contact-rich or "
                "dexterous steps that code-as-policy cannot handle reliably."
            ),
            input_schema=tool_schema(
                {
                    "task": prop("string", "Natural-language manipulation instruction.", minLength=1, maxLength=500),
                    "policy": prop(
                        "string",
                        "Name of the policy to use, from wam_status (default: the selected one).",
                        maxLength=80,
                    ),
                    "timeout_s": prop(
                        "number", "Execution timeout in seconds (default from config).", minimum=0.5, maximum=1800.0
                    ),
                    "max_steps": prop(
                        "integer", "Maximum action steps (default from config).", minimum=1, maximum=5000
                    ),
                    "wait": prop("boolean", "Block until the execution finishes or times out.", default=False),
                    "cameras": prop(
                        "array",
                        "Cameras to use, in the order the policy needs them (default: matched by name).",
                        items={"type": "string"},
                        maxItems=16,
                    ),
                },
                required=["task"],
            ),
            handler=_wam_act,
            side_effects="Runs manipulation actions on the robot until the backend finishes, fails, times out or is cancelled.",
            returns="execution_id, state, progress, needs_verification, verification_notice, result, steps",
            timeout_s=1800.0,
        ),
        Tool(
            name="stop_wam",
            category="vla",
            description=(
                "Stop a running WAM/VLA execution: pass execution_id, or omit it to stop the currently running "
                "execution. The robot holds its present pose; the execution ends as 'cancelled'."
            ),
            input_schema=tool_schema(
                {"execution_id": prop("string", "Execution id to cancel (omit to stop the running one).")}
            ),
            handler=_stop_wam,
            side_effects="Stops the delegated manipulation at the next safe checkpoint.",
            returns="execution record (state 'cancelled') or an idle notice",
        ),
        Tool(
            name="replay_episode",
            category="vla",
            destructive=True,
            description=(
                "Move the robot through the recorded actions of one episode of a LeRobot dataset. Objects are not "
                "put back where they were, so this repeats the motion, not the result. Returns an execution_id; "
                "stop_wam stops it."
            ),
            input_schema=tool_schema(
                {
                    "dataset": prop("string", "Dataset on the Hub (owner/name) or its folder.", minLength=1),
                    "episode": prop("integer", "Episode number, from 0.", minimum=0),
                    "arm": prop("string", "Arm to move, when the recording does not name one."),
                    "units": prop(
                        "string",
                        "Units of the recording: robot (degrees), gripper_percent or normalized.",
                        enum=["robot", "gripper_percent", "normalized"],
                    ),
                    "speed": prop("number", "1 is the recorded speed.", minimum=0.05, maximum=1.0),
                },
                required=["dataset", "episode"],
            ),
            handler=_replay_episode,
        ),
        Tool(
            name="wam_status",
            category="vla",
            description=(
                "Inspect the learned policies and executions. Without execution_id: the policies, availability, running "
                "execution id and the five most recent executions. With execution_id: the full record (state, "
                "progress, steps, result) of that execution."
            ),
            input_schema=tool_schema({"execution_id": prop("string", "Optional execution id returned by wam_act.")}),
            handler=_wam_status,
            returns="status + recent_executions (no id) or the execution record (with id)",
        ),
        Tool(
            name="wam_list_executions",
            category="vla",
            description="List the most recent WAM/VLA execution records (newest first; id, state, task, progress, verification flags).",
            input_schema=tool_schema(
                {"limit": prop("integer", "Maximum number of executions to return.", minimum=1, maximum=50, default=10)}
            ),
            handler=_wam_list_executions,
            returns="count, executions[]",
        ),
        Tool(
            name="wam_wait",
            category="vla",
            description="Wait for a WAM/VLA execution to finish (or for timeout_s to elapse) and return its record with a verification notice.",
            input_schema=tool_schema(
                {
                    "execution_id": prop("string", "Execution id."),
                    "timeout_s": prop("number", "Maximum seconds to wait.", minimum=0.1, maximum=1800.0, default=30.0),
                },
                required=["execution_id"],
            ),
            handler=_wam_wait,
            side_effects="Blocks until the execution finishes or the wait times out.",
            returns="execution record, verification_notice",
            timeout_s=1810.0,
        ),
    ]
