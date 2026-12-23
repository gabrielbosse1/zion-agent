"""Child-process worker for :mod:`zion_agent.sandbox`.

This file is executed as a standalone script (``python -I sandbox_worker.py``)
and must only depend on the Python standard library.  Protocol (one JSON
object per line):

parent -> worker
    first line: ``{"code", "tools": {name: {"description", "parameters"}}, "timeout_s", "memory_mb"}``
    reply:      ``{"type": "tool_result", "id": int, "result": {...}}``

worker -> parent
    ``{"type": "tool_call", "id": int, "name": str, "args": {...}}``
    ``{"type": "done", "ok": bool, "result": ..., "result_repr": str, "stdout": str, "error": {...}}``

Restrictions are enforced in three layers: the parent validates the AST before
spawning, this worker uses a restricted ``__builtins__`` with a whitelisted
``__import__``, and the parent enforces the wall-clock timeout by killing the
process.  The child never touches the filesystem, network or OS directly.
"""

from __future__ import annotations

import ast
import builtins as _builtins
import io
import json
import sys
import time
import traceback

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

# Protocol streams (kept separate from redirected user stdout).
_PROTO_OUT = sys.stdout
_PROTO_IN = sys.stdin


def _send(obj: dict) -> None:
    _PROTO_OUT.write(json.dumps(obj, default=str) + "\n")
    _PROTO_OUT.flush()


def _make_restricted_import():
    real_import = _builtins.__import__

    def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        root = str(name).split(".")[0]
        if level != 0 or root not in ALLOWED_IMPORTS:
            raise ImportError(f"Import of '{name}' is not allowed in the sandbox. Allowed: {sorted(ALLOWED_IMPORTS)}")
        return real_import(name, globals, locals, fromlist, level)

    return _safe_import


def _safe_print(*args, **kwargs):
    kwargs.setdefault("file", sys.stdout)
    return _builtins.print(*args, **kwargs)


SAFE_BUILTIN_NAMES = [
    "abs",
    "all",
    "any",
    "ascii",
    "bin",
    "bool",
    "bytearray",
    "bytes",
    "callable",
    "chr",
    "complex",
    "dict",
    "divmod",
    "enumerate",
    "filter",
    "float",
    "format",
    "frozenset",
    "hash",
    "hex",
    "int",
    "isinstance",
    "issubclass",
    "iter",
    "len",
    "list",
    "map",
    "max",
    "min",
    "next",
    "oct",
    "ord",
    "pow",
    "range",
    "repr",
    "reversed",
    "round",
    "set",
    "slice",
    "sorted",
    "str",
    "sum",
    "tuple",
    "zip",
    "Exception",
    "ArithmeticError",
    "AssertionError",
    "AttributeError",
    "IndexError",
    "KeyError",
    "LookupError",
    "MemoryError",
    "NameError",
    "NotImplementedError",
    "OverflowError",
    "RuntimeError",
    "StopIteration",
    "TimeoutError",
    "TypeError",
    "ValueError",
    "ZeroDivisionError",
    "True",
    "False",
    "None",
]


def _build_builtins() -> dict:
    safe = {name: getattr(_builtins, name) for name in SAFE_BUILTIN_NAMES if hasattr(_builtins, name)}
    safe["print"] = _safe_print
    safe["__import__"] = _make_restricted_import()
    return safe


def _apply_limits(memory_mb: int, timeout_s: float) -> None:
    """Apply POSIX resource limits; silently skipped on platforms without ``resource``."""
    try:
        import resource  # type: ignore

        mem_bytes = int(memory_mb) * 1024 * 1024
        if mem_bytes > 0:
            try:
                soft, hard = resource.getrlimit(resource.RLIMIT_AS)
                target = mem_bytes if hard == resource.RLIM_INFINITY else min(mem_bytes, hard)
                resource.setrlimit(resource.RLIMIT_AS, (target, hard))
            except (ValueError, OSError):
                pass
        cpu = int(timeout_s) + 2
        try:
            resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 1))
        except (ValueError, OSError):
            pass
    except ImportError:  # Windows
        pass


def _compile_last_expr(tree: ast.Module):
    """Split trailing expression statement so its value becomes ``result``."""
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last = tree.body[-1]
        body = ast.Module(body=tree.body[:-1], type_ignores=[])
        expr = ast.Expression(body=last.value)
        ast.fix_missing_locations(body)
        ast.fix_missing_locations(expr)
        return compile(body, "<sandbox>", "exec"), compile(expr, "<sandbox>", "eval")
    ast.fix_missing_locations(tree)
    return compile(tree, "<sandbox>", "exec"), None


def main() -> None:
    first = _PROTO_IN.readline()
    if not first:
        return
    init = json.loads(first)
    code: str = init.get("code", "")
    tools: dict = init.get("tools", {})
    timeout_s = float(init.get("timeout_s", 10.0))
    memory_mb = int(init.get("memory_mb", 768))
    _apply_limits(memory_mb, timeout_s)

    # Redirect user stdout/stderr to buffers; protocol uses the saved handles.
    user_out = io.StringIO()
    sys.stdout = user_out
    sys.stderr = user_out

    call_counter = {"n": 0}

    def call_tool(name, /, *args, **kwargs):
        """Invoke a harness tool by name and return its ``data`` payload.

        Raises ``RuntimeError`` if the tool fails.  Tool calls are validated
        and logged by the parent harness exactly like UI or LLM calls.
        """
        if name not in tools:
            raise RuntimeError(f"Unknown tool {name!r}. Available: {sorted(tools)}")
        params = tools[name].get("parameters", [])
        if len(args) > len(params):
            raise TypeError(f"{name}() takes at most {len(params)} positional arguments ({len(args)} given)")
        payload = dict(kwargs)
        for pname, val in zip(params, args):
            if pname in payload:
                raise TypeError(f"{name}() got multiple values for argument {pname!r}")
            payload[pname] = val
        call_counter["n"] += 1
        cid = call_counter["n"]
        _send({"type": "tool_call", "id": cid, "name": str(name), "args": payload})
        line = _PROTO_IN.readline()
        if not line:
            raise RuntimeError("Parent harness closed the sandbox connection.")
        reply = json.loads(line)
        result = reply.get("result") or {}
        if not result.get("ok"):
            err = result.get("error") or {}
            raise RuntimeError(
                f"Tool {name} failed [{err.get('code', 'error')}]: {err.get('message', 'unknown error')}"
            )
        return result.get("data", {})

    def _make_proxy(tool_name: str):
        def _proxy(*args, **kwargs):
            return call_tool(tool_name, *args, **kwargs)

        _proxy.__name__ = tool_name
        _proxy.__qualname__ = tool_name
        _proxy.__doc__ = tools[tool_name].get("description", "")
        return _proxy

    ask_counter = {"n": 0}

    def ask_model(question, schema=None, context=None):
        """Ask the reasoning LLM a question from inside a policy and return its JSON answer.

        Args:
            question: Natural-language question (e.g. "Is the grip firm?").
            schema: Optional JSON-Schema subset (plain dict) the answer must satisfy.
                When omitted the answer must be a JSON object.
            context: Optional JSON-serialisable context dict attached to the prompt.

        Returns:
            The parsed JSON answer (usually a dict).

        Raises:
            RuntimeError: if no LLM is configured, the call times out or the answer
                does not validate against ``schema``.
        """
        if not isinstance(question, str) or not question.strip():
            raise ValueError("ask_model: question must be a non-empty string")
        ask_counter["n"] += 1
        qid = ask_counter["n"]
        _send({"type": "ask_model", "id": qid, "question": question, "schema": schema, "context": context})
        line = _PROTO_IN.readline()
        if not line:
            raise RuntimeError("Parent harness closed the sandbox connection during ask_model.")
        reply = json.loads(line)
        if not reply.get("ok"):
            err = reply.get("error") or {}
            raise RuntimeError(f"ask_model failed [{err.get('code', 'error')}]: {err.get('message', 'unknown error')}")
        return reply.get("answer")

    globals_dict = {
        "__builtins__": _build_builtins(),
        "__name__": "__sandbox__",
        "call_tool": call_tool,
        "ask_model": ask_model,
    }
    for tool_name in tools:
        if tool_name.isidentifier() and tool_name not in globals_dict:
            globals_dict[tool_name] = _make_proxy(tool_name)

    started = time.perf_counter()
    ok = False
    result = None
    error = None
    try:
        tree = ast.parse(code, mode="exec")
        exec_code, eval_code = _compile_last_expr(tree)
        exec(exec_code, globals_dict)
        if eval_code is not None:
            result = eval(eval_code, globals_dict)
        ok = True
    except BaseException as exc:
        if isinstance(exc, KeyboardInterrupt):
            error = {"type": "KeyboardInterrupt", "message": "interrupted", "traceback": ""}
        else:
            tb = traceback.format_exc(limit=8)
            error = {"type": type(exc).__name__, "message": str(exc), "traceback": tb}
    # Serialise the result eagerly so unserialisable objects are surfaced as errors.
    result_json = None
    if ok and result is not None:
        try:
            result_json = json.loads(json.dumps(result, default=str))
        except Exception:  # pragma: no cover - default=str should prevent this
            result_json = repr(result)
    try:
        result_repr = repr(result)
        if len(result_repr) > 4000:
            result_repr = result_repr[:4000] + "...<truncated>"
    except Exception:  # pragma: no cover
        result_repr = "<unrepresentable>"
    _send(
        {
            "type": "done",
            "ok": ok,
            "result": result_json,
            "result_repr": result_repr,
            "stdout": user_out.getvalue()[-20000:],
            "error": error,
            "duration_ms": (time.perf_counter() - started) * 1000.0,
        }
    )


if __name__ == "__main__":
    main()
