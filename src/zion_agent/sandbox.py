"""Controlled Python execution environment ("code-as-policy" runtime).

Generated or hand-written Python code runs in a **separate child process** with:

* a strict AST whitelist (no imports except safe pure modules, no dunder
  attribute access, no calls to dangerous builtins),
* a restricted ``__builtins__`` (no ``open``, ``eval``, ``exec``, ``getattr``,
  ``type``, ...),
* OS resource limits where available (address space + CPU time on POSIX),
* a hard wall-clock timeout enforced by the parent (the child is killed),
* the **same tool functions** used everywhere else: each registered tool is
  exposed as a Python function (``get_robot_state()``, ``move_to_joints(...)``)
  and through ``call_tool(name, **kwargs)``.  The child sends a JSON-RPC style
  request over stdout; the parent executes it through
  :class:`~zion_agent.tools.base.ToolRegistry` and answers over stdin.

Security boundary
-----------------
This is a *restricted execution environment* for generated robotics code, not
an OS-level sandbox against a malicious local user: the child runs with the
same OS user privileges, but has no file, network or process APIs exposed.
Tool calls are validated and logged by the parent exactly like UI/LLM calls.
The ``code`` category tools (``execute_python``) are never exposed to the
child, preventing recursion.
"""

from __future__ import annotations

import ast
import json
import logging
import os
import select
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Modules that may be imported inside sandboxed code (pure, no OS access).
ALLOWED_IMPORTS = {
    "math",
    "cmath",
    "statistics",
    "json",
    "itertools",
    "functools",
    "collections",
    "random",
    "re",
    "time",
    "decimal",
    "fractions",
}

# Builtins that are explicitly forbidden (defence in depth in addition to the
# restricted builtin dict in the worker).
FORBIDDEN_NAMES = {
    "eval",
    "exec",
    "compile",
    "open",
    "input",
    "breakpoint",
    "globals",
    "locals",
    "vars",
    "dir",
    "getattr",
    "setattr",
    "delattr",
    "hasattr",
    "type",
    "object",
    "super",
    "memoryview",
    "help",
    "exit",
    "quit",
    "license",
    "credits",
    "__import__",
    "__builtins__",
    "__loader__",
    "__spec__",
    "__file__",
    "__name__",
}

# Attribute names that are always forbidden even if not dunder.
FORBIDDEN_ATTRS = {
    "gi_frame",
    "gi_code",
    "cr_frame",
    "cr_code",
    "ag_frame",
    "ag_code",
    "f_globals",
    "f_locals",
    "f_builtins",
    "f_back",
    "f_code",
    "tb_frame",
    "tb_next",
    "mro",
    "func_globals",
    "func_code",
    "co_code",
}


class SandboxViolation(Exception):
    """Raised when source code violates the sandbox policy (static check)."""


def validate_code_ast(code: str) -> None:
    """Statically validate sandboxed source code.

    Raises:
        SandboxViolation: on syntax errors, disallowed imports, forbidden
            names/builtins, dunder attribute access, or frame/introspection
            attribute access.
    """
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise SandboxViolation(f"SyntaxError: {exc}") from exc
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in ALLOWED_IMPORTS:
                    raise SandboxViolation(
                        f"Import of module '{alias.name}' is not allowed. Allowed: {sorted(ALLOWED_IMPORTS)}"
                    )
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if node.level or root not in ALLOWED_IMPORTS:
                raise SandboxViolation(
                    f"Import from '{node.module}' is not allowed. Allowed: {sorted(ALLOWED_IMPORTS)}"
                )
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                raise SandboxViolation(f"Access to private attribute '{node.attr}' is not allowed.")
            if node.attr in FORBIDDEN_ATTRS:
                raise SandboxViolation(f"Access to attribute '{node.attr}' is not allowed.")
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES or node.id.startswith("__"):
                raise SandboxViolation(f"Use of name '{node.id}' is not allowed.")
        elif isinstance(node, ast.Global) or isinstance(node, ast.Nonlocal):
            raise SandboxViolation("global/nonlocal statements are not allowed.")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            # Block obvious dunder traversal strings used to escape via format/attr tricks.
            if "__" in node.value and ("class" in node.value or "subclasses" in node.value or "globals" in node.value):
                raise SandboxViolation("String appears to attempt introspection escape.")


def _execute_tool_with_deadline(
    registry: Any, name: str, args: dict[str, Any], ctx: Any, remaining_s: float
) -> tuple[dict[str, Any] | None, bool]:
    """Run a tool call on a helper thread, waiting at most ``remaining_s``.

    The wall-clock timeout of the sandbox must include time spent inside tool
    calls.  Tool handlers are ordinary synchronous Python functions, so the
    call is executed on a daemon thread; if it does not finish in time the
    sandbox reports a timeout and terminates the child.  The helper thread is
    left to finish on its own (robot motion tools enforce their own timeouts).

    Returns:
        ``(result_payload, timed_out)``.
    """
    box: dict[str, Any] = {}

    def _target() -> None:
        try:
            box["result"] = registry.execute(name, args, ctx).to_dict()
        except Exception as exc:  # pragma: no cover - registry.execute never raises
            box["result"] = {
                "ok": False,
                "tool": name,
                "data": {},
                "error": {"code": "internal_error", "message": str(exc)},
                "duration_ms": 0.0,
            }

    thread = threading.Thread(target=_target, name=f"sandbox-tool-{name}", daemon=True)
    thread.start()
    thread.join(timeout=max(0.0, remaining_s))
    if thread.is_alive():
        return None, True
    return box.get("result"), False


def _execute_ask_with_deadline(
    handler: Any, question: str, schema: dict[str, Any] | None, context: dict[str, Any] | None, remaining_s: float
) -> tuple[dict[str, Any], bool]:
    """Run an ``ask_model`` request on a helper thread bounded by the sandbox deadline."""
    box: dict[str, Any] = {}

    def _target() -> None:
        try:
            answer = handler(question, schema, context)
            box["reply"] = {"ok": True, "answer": answer}
        except Exception as exc:
            code = getattr(exc, "code", None) or "llm_error"
            message = getattr(exc, "message", None) or str(exc)
            box["reply"] = {"ok": False, "error": {"code": str(code), "message": str(message)}}

    thread = threading.Thread(target=_target, name="sandbox-ask-model", daemon=True)
    thread.start()
    thread.join(timeout=max(0.0, remaining_s))
    if thread.is_alive():
        return {"ok": False, "error": {"code": "timeout", "message": "ask_model timed out"}}, True
    return box.get("reply", {"ok": False, "error": {"code": "internal_error", "message": "no reply"}}), False


def _config_summary(script_config: Any, robot: Any) -> dict[str, Any] | None:
    """Return the script-scoped end-effector config summary while context is open."""
    if script_config is None:
        return None
    try:
        return script_config.get(robot).summary()
    except Exception:
        return None


def _safe_robot_state(robot: Any) -> dict[str, Any] | None:
    """Capture a compact robot state snapshot for inspection (never raises)."""
    if robot is None:
        return None
    try:
        if not getattr(robot, "is_connected", False):
            return None
        st = robot.get_state()
        if hasattr(st, "to_dict"):
            return st.to_dict()
        return dict(st)
    except Exception:
        return None


@dataclass
class SandboxResult:
    """Outcome of one sandboxed Python execution.

    Attributes:
        ok: True if code executed without error and before the timeout.
        result: JSON-serialisable value of the final expression (or None).
        result_repr: ``repr`` of the result for display.
        stdout: Captured standard output (truncated to the configured limit).
        error: ``{"type", "message", "traceback"}`` when ``ok`` is False.
        duration_ms: Wall-clock duration in milliseconds.
        timed_out: True when the wall-clock timeout killed the process.
        tool_calls: Names of tools invoked from the code, in order.
        model_queries: Bounded records of ``ask_model`` questions asked by the code.
        tool_exchanges: Complete tool calls made from the code (name, arguments,
            raw result, duration, script config snapshot, robot state).
        script_config_history: Script-scoped end-effector configuration summaries
            observed around tool calls and at completion.
        robot_state_before / robot_state_after: Robot state snapshots around the
            execution when a connected robot reports state.
        execution_environment: Sandbox limits, allowed imports and exposed tools.
    """

    ok: bool
    result: Any = None
    result_repr: str = ""
    stdout: str = ""
    error: dict[str, Any] | None = None
    duration_ms: float = 0.0
    timed_out: bool = False
    tool_calls: list[str] = field(default_factory=list)
    model_queries: list[dict[str, Any]] = field(default_factory=list)
    tool_exchanges: list[dict[str, Any]] = field(default_factory=list)
    script_config_history: list[dict[str, Any]] = field(default_factory=list)
    robot_state_before: dict[str, Any] | None = None
    robot_state_after: dict[str, Any] | None = None
    execution_environment: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PythonSandbox:
    """Runs sandboxed Python code in a child process with tool bridging.

    Args:
        registry: Tool registry whose tools are exposed to the code.
        max_output_chars: Truncation limit for captured stdout.
        python_executable: Interpreter for the child (defaults to ``sys.executable``).
        worker_path: Path to ``sandbox_worker.py`` (defaults to the sibling file).
    """

    def __init__(
        self,
        registry: Any,
        *,
        max_output_chars: int = 8000,
        python_executable: str | None = None,
        worker_path: str | Path | None = None,
        ask_model_handler: Any = None,
    ):
        self.registry = registry
        self.max_output_chars = max_output_chars
        self.python_executable = python_executable or sys.executable
        self.worker_path = str(worker_path or (Path(__file__).with_name("sandbox_worker.py")))
        # Callable (question: str, schema: dict|None, context: dict|None) -> JSON answer.
        # Wired by HarnessApp to the configured reasoning LLM; None means ask_model fails
        # cleanly with code 'not_configured'.
        self.ask_model_handler = ask_model_handler

    def run(
        self,
        code: str,
        ctx: Any,
        *,
        timeout_s: float = 10.0,
        memory_mb: int = 768,
        cancel_event: threading.Event | None = None,
    ) -> SandboxResult:
        """Execute ``code`` in the sandbox.

        Args:
            code: Python source.  The value of a trailing expression statement
                is returned as ``result``.
            ctx: :class:`~zion_agent.tools.base.ToolContext` used to execute
                tool calls made from the code (preserves session/origin).
            timeout_s: Hard wall-clock limit in seconds; the child is killed
                when exceeded.  Tool call time counts towards the limit.
            memory_mb: Address-space limit for the child on POSIX systems.
            cancel_event: Optional cooperative cancellation event; when set the
                child is killed, the execution reports ``CancelledError`` and the
                script-scoped configuration is discarded exactly like on timeout.

        Returns:
            :class:`SandboxResult` – never raises for user-code errors.
        """
        t0 = time.perf_counter()
        allowed_tools = sorted(t.name for t in self.registry.sandbox_tools())
        execution_environment = {
            "sandbox": "restricted_child_process",
            "allowed_imports": sorted(ALLOWED_IMPORTS),
            "exposed_tools": allowed_tools,
            "forbidden_names": sorted(FORBIDDEN_NAMES),
            "timeout_s": float(timeout_s),
            "memory_mb": int(memory_mb),
            "python_executable": self.python_executable,
            "worker_script": str(self.worker_path),
        }
        try:
            validate_code_ast(code)
        except SandboxViolation as exc:
            return SandboxResult(
                ok=False,
                error={"type": "SandboxViolation", "message": str(exc), "traceback": ""},
                duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                execution_environment=execution_environment,
            )

        # Fresh, isolated end-effector config context for THIS execution only. It is never
        # stored on the robot/app/globals; tool calls made by this child receive it via
        # ToolContext.script_config and it is closed/discarded in the finally block below
        # (normal completion, exception, timeout/cancel or worker crash alike).
        from .robots.end_effector import ScriptConfigContext

        robot = None
        if ctx is not None and getattr(ctx, "services", None) is not None and ctx.services.robot_provider:
            try:
                robot = ctx.services.robot_provider()
            except Exception:
                robot = None
        cfg_obj = getattr(getattr(ctx, "services", None), "config", None) if ctx is not None else None
        script_config = ScriptConfigContext(robot, safety=getattr(cfg_obj, "safety", None))
        robot_state_before = _safe_robot_state(robot)
        script_config_history: list[dict[str, Any]] = []
        try:
            script_config_history.append(
                {
                    "phase": "initial",
                    "ts": time.time(),
                    "config": script_config.get(robot).summary()
                    if robot is not None
                    else script_config._current.summary(),
                }
            )
        except Exception:
            pass

        tools_desc = {
            t.name: {"description": t.description, "parameters": list((t.input_schema.get("properties") or {}).keys())}
            for t in self.registry.sandbox_tools()
        }
        init = {
            "code": code,
            "tools": tools_desc,
            "timeout_s": float(timeout_s),
            "memory_mb": int(memory_mb),
        }
        env = {
            "PATH": os.environ.get("PATH", ""),
            "PYTHONIOENCODING": "utf-8",
            "PYTHONHASHSEED": "0",
            "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),  # Windows needs this for sockets/SSL
            "HOME": os.environ.get("HOME", ""),
        }
        creationflags = 0
        if os.name == "nt":  # pragma: no cover - Windows only
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            proc = subprocess.Popen(
                [self.python_executable, "-I", "-u", self.worker_path],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                bufsize=1,
                env=env,
                cwd=os.path.dirname(self.worker_path),
                creationflags=creationflags,
            )
        except OSError as exc:
            script_config.close()
            return SandboxResult(
                ok=False,
                error={"type": "SandboxStartError", "message": str(exc), "traceback": ""},
                duration_ms=round((time.perf_counter() - t0) * 1000, 2),
            )

        assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
        tool_calls: list[str] = []
        tool_exchanges: list[dict[str, Any]] = []
        model_queries: list[dict[str, Any]] = []
        deadline = time.monotonic() + max(0.05, float(timeout_s))
        done_msg: dict[str, Any] | None = None
        timed_out = False
        cancelled = False
        stderr_chunks: list[str] = []

        def _drain_stderr() -> None:
            try:
                for line in proc.stderr:  # type: ignore[union-attr]
                    stderr_chunks.append(line)
            except Exception:  # pragma: no cover
                pass

        err_thread = threading.Thread(target=_drain_stderr, daemon=True)
        err_thread.start()

        try:
            proc.stdin.write(json.dumps(init) + "\n")
            proc.stdin.flush()
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    timed_out = True
                    break
                wait = remaining if cancel_event is None else min(remaining, 0.05)
                ready, _, _ = select.select([proc.stdout], [], [], wait)
                if not ready:
                    if cancel_event is not None and not cancel_event.is_set():
                        continue
                    if cancel_event is None:
                        timed_out = True
                    else:
                        cancelled = True
                    break
                line = proc.stdout.readline()
                if line == "":
                    # Child exited without a done message.
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    logger.warning("Sandbox protocol: non-JSON output ignored: %r", line[:200])
                    continue
                mtype = msg.get("type")
                if mtype == "tool_call":
                    name = str(msg.get("name", ""))
                    args = msg.get("args") or {}
                    tool_calls.append(name)
                    allowed = {t.name for t in self.registry.sandbox_tools()}
                    started_ex = time.time()
                    if name not in allowed:
                        result_payload = {
                            "ok": False,
                            "tool": name,
                            "data": {},
                            "error": {
                                "code": "unknown_tool",
                                "message": f"Tool {name!r} is not callable from Python.",
                                "details": {},
                            },
                            "duration_ms": 0.0,
                        }
                    else:
                        origin_ctx = ctx
                        if ctx is not None:
                            from .tools.base import ToolContext

                            origin_ctx = ToolContext(
                                ctx.services, session_id=ctx.session_id, origin="python", script_config=script_config
                            )
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            timed_out = True
                            break
                        result_payload, tool_timed_out = _execute_tool_with_deadline(
                            self.registry, name, args, origin_ctx, remaining
                        )
                        if tool_timed_out:
                            result_payload = {
                                "ok": False,
                                "tool": name,
                                "data": {},
                                "error": {"code": "timeout", "message": "Tool call exceeded the sandbox deadline."},
                                "duration_ms": 0.0,
                            }
                            tool_exchanges.append(
                                {
                                    "name": name,
                                    "arguments": args,
                                    "result": result_payload,
                                    "started_at": started_ex,
                                    "finished_at": time.time(),
                                    "script_config": _config_summary(script_config, robot),
                                    "robot_state": _safe_robot_state(robot),
                                }
                            )
                            timed_out = True
                            break
                    try:
                        cfg_summary = _config_summary(script_config, robot)
                        if cfg_summary is not None:
                            prev = script_config_history[-1]["config"] if script_config_history else None
                            if prev != cfg_summary:
                                script_config_history.append(
                                    {
                                        "phase": f"after_tool:{name}",
                                        "ts": time.time(),
                                        "config": cfg_summary,
                                    }
                                )
                        tool_exchanges.append(
                            {
                                "name": name,
                                "arguments": args,
                                "result": result_payload,
                                "started_at": started_ex,
                                "finished_at": time.time(),
                                "script_config": cfg_summary,
                                "robot_state": _safe_robot_state(robot),
                            }
                        )
                    except Exception:  # pragma: no cover - inspection never breaks execution
                        pass
                    try:
                        proc.stdin.write(
                            json.dumps(
                                {"type": "tool_result", "id": msg.get("id"), "result": result_payload}, default=str
                            )
                            + "\n"
                        )
                        proc.stdin.flush()
                    except (BrokenPipeError, OSError):
                        break
                elif mtype == "ask_model":
                    question = str(msg.get("question", ""))[:4000]
                    schema = msg.get("schema") if isinstance(msg.get("schema"), dict) else None
                    qctx = msg.get("context") if isinstance(msg.get("context"), dict) else None
                    if not question.strip():
                        reply = {
                            "ok": False,
                            "error": {"code": "invalid_arguments", "message": "question must not be empty"},
                        }
                    elif self.ask_model_handler is None:
                        reply = {
                            "ok": False,
                            "error": {
                                "code": "not_configured",
                                "message": "No reasoning LLM is configured for ask_model.",
                            },
                        }
                    else:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            timed_out = True
                            break
                        reply, ask_timed_out = _execute_ask_with_deadline(
                            self.ask_model_handler, question, schema, qctx, min(remaining, 120.0)
                        )
                        if ask_timed_out:
                            timed_out = True
                            break
                    if len(model_queries) < 50:
                        model_queries.append(
                            {
                                "question": question[:500],
                                "schema_keys": sorted((schema or {}).get("properties", {}).keys()) if schema else [],
                                "ok": bool(reply.get("ok")),
                                "answer_excerpt": str(reply.get("answer"))[:500] if reply.get("ok") else None,
                            }
                        )
                    try:
                        proc.stdin.write(
                            json.dumps({"type": "ask_model_result", "id": msg.get("id"), **reply}, default=str) + "\n"
                        )
                        proc.stdin.flush()
                    except (BrokenPipeError, OSError):
                        break
                elif mtype == "done":
                    done_msg = msg
                    break
        finally:
            # Capture final script-scoped configuration and robot state before discarding the context.
            try:
                cfg_summary = _config_summary(script_config, robot)
                if cfg_summary is not None:
                    prev = script_config_history[-1]["config"] if script_config_history else None
                    if prev != cfg_summary:
                        script_config_history.append(
                            {
                                "phase": "final",
                                "ts": time.time(),
                                "config": cfg_summary,
                            }
                        )
                    else:
                        script_config_history.append(
                            {
                                "phase": "final",
                                "ts": time.time(),
                                "config": cfg_summary,
                            }
                        )
            except Exception:  # pragma: no cover
                pass
            robot_state_after = _safe_robot_state(robot)
            # Invalidate this execution's temporary configuration no matter how it ended
            # (normal return, exception, timeout/cancellation, crash). No state survives.
            try:
                script_config.close()
            except Exception:  # pragma: no cover
                pass
            if timed_out or cancelled or done_msg is None:
                try:
                    proc.kill()
                except Exception:  # pragma: no cover
                    pass
            try:
                proc.wait(timeout=2.0)
            except Exception:  # pragma: no cover
                pass
            try:
                if proc.stdin:
                    proc.stdin.close()
            except Exception:  # pragma: no cover
                pass
            err_thread.join(timeout=0.5)
            try:
                if proc.stdout:
                    proc.stdout.close()
                if proc.stderr:
                    proc.stderr.close()
            except Exception:  # pragma: no cover
                pass

        duration_ms = round((time.perf_counter() - t0) * 1000, 2)
        if done_msg is not None:
            stdout = str(done_msg.get("stdout", ""))
            if len(stdout) > self.max_output_chars:
                stdout = stdout[: self.max_output_chars] + f"\n...<truncated, {len(stdout)} chars total>"
            return SandboxResult(
                ok=bool(done_msg.get("ok")),
                result=done_msg.get("result"),
                result_repr=str(done_msg.get("result_repr", "")),
                stdout=stdout,
                error=done_msg.get("error"),
                duration_ms=duration_ms,
                timed_out=False,
                tool_calls=tool_calls,
                model_queries=model_queries,
                tool_exchanges=tool_exchanges,
                script_config_history=script_config_history,
                robot_state_before=robot_state_before,
                robot_state_after=robot_state_after,
                execution_environment=execution_environment,
            )
        if cancelled:
            return SandboxResult(
                ok=False,
                stdout="",
                error={"type": "CancelledError", "message": "Execution was cancelled and terminated.", "traceback": ""},
                duration_ms=duration_ms,
                timed_out=False,
                tool_calls=tool_calls,
                model_queries=model_queries,
                tool_exchanges=tool_exchanges,
                script_config_history=script_config_history,
                robot_state_before=robot_state_before,
                robot_state_after=robot_state_after,
                execution_environment=execution_environment,
            )
        if timed_out:
            return SandboxResult(
                ok=False,
                stdout="",
                error={
                    "type": "TimeoutError",
                    "message": f"Execution exceeded the {timeout_s:g} s timeout and was terminated.",
                    "traceback": "",
                },
                duration_ms=duration_ms,
                timed_out=True,
                tool_calls=tool_calls,
                model_queries=model_queries,
                tool_exchanges=tool_exchanges,
                script_config_history=script_config_history,
                robot_state_before=robot_state_before,
                robot_state_after=robot_state_after,
                execution_environment=execution_environment,
            )
        tail = "".join(stderr_chunks)[-1000:]
        return SandboxResult(
            ok=False,
            error={
                "type": "SandboxCrashedError",
                "message": "Sandbox worker exited unexpectedly." + (f" stderr: {tail}" if tail else ""),
                "traceback": tail,
            },
            duration_ms=duration_ms,
            tool_calls=tool_calls,
            model_queries=model_queries,
            tool_exchanges=tool_exchanges,
            script_config_history=script_config_history,
            robot_state_before=robot_state_before,
            robot_state_after=robot_state_after,
            execution_environment=execution_environment,
        )
