import time

import pytest

from zion_agent.events import EventBus
from zion_agent.sandbox import PythonSandbox, SandboxViolation, validate_code_ast
from zion_agent.tools import Services, Tool, ToolContext, ToolError, ToolRegistry, prop, tool_schema


def make_registry(events=None):
    reg = ToolRegistry()

    def add(ctx, a=1, b=2):
        return {"sum": a + b, "origin": ctx.origin}

    def slow(ctx, seconds=0.2):
        time.sleep(seconds)
        return {"slept": seconds}

    def boom(ctx):
        raise ToolError("nope", "tool failed on purpose")

    reg.register(
        Tool(
            name="add_numbers",
            category="meta",
            description="Add",
            handler=add,
            input_schema=tool_schema({"a": prop("integer", "", default=1), "b": prop("integer", "", default=2)}),
        )
    )
    reg.register(
        Tool(
            name="slow_tool",
            category="meta",
            description="Sleep",
            handler=slow,
            input_schema=tool_schema({"seconds": prop("number", "", default=0.2)}),
        )
    )
    reg.register(
        Tool(name="failing_tool", category="meta", description="Fail", handler=boom, input_schema=tool_schema())
    )
    reg.register(
        Tool(
            name="state_tool",
            category="observation",
            description="State",
            handler=lambda ctx: {"hello": "world"},
            input_schema=tool_schema(),
        )
    )
    return reg


@pytest.fixture
def sandbox():
    reg = make_registry()
    return PythonSandbox(reg, max_output_chars=500), reg


def run(sandbox, code, **kw):
    return sandbox.run(code, ToolContext(Services(), origin="ui"), **kw)


# -- static validation ------------------------------------------------------ #


@pytest.mark.parametrize(
    "code",
    [
        "import os",
        "from os import path",
        "import subprocess",
        "__import__('os')",
        "open('/etc/passwd')",
        "eval('1+1')",
        "exec('x=1')",
        "x = ().__class__.__bases__",
        "print((1).__class__)",
        "getattr(x, 'y')",
        "globals()",
        "x = [c for c in ().__class__.__subclasses__()]",
        "def f():\n    global x\n    x=1",
        "().__class__.__mro__[1].__subclasses__()",
        "1 +",
    ],
)
def test_static_validator_rejects(code):
    with pytest.raises(SandboxViolation):
        validate_code_ast(code)


def test_static_validator_allows_normal_code():
    validate_code_ast("import math\nx = [math.sqrt(i) for i in range(4)]\nprint(x)\nresult = sum(x)")
    validate_code_ast("def f(a):\n    return a * 2\nf(3)")
    validate_code_ast("s = 'a__b'")  # harmless string


# -- execution -------------------------------------------------------------- #


def test_basic_execution_expression_stdout_and_imports(sandbox):
    sb, _ = sandbox
    r = run(sb, "import math\nprint('hello', math.floor(2.9))\n[math.sqrt(i) for i in range(4)]\n40 + 2")
    assert r.ok and r.result == 42
    assert "hello 2" in r.stdout
    r2 = run(sb, "import statistics, json\njson.dumps({'mean': statistics.mean([1, 2, 3])})")
    assert r2.ok and '"mean": 2' in r2.result


def test_syntax_and_runtime_errors_are_reported(sandbox):
    sb, _ = sandbox
    r = run(sb, "x = (")
    assert not r.ok and r.error["type"] == "SandboxViolation"
    r2 = run(sb, "1/0")
    assert not r2.ok and r2.error["type"] == "ZeroDivisionError" and "traceback" in r2.error
    r3 = run(sb, "raise ValueError('bad')")
    assert not r3.ok and "bad" in r3.error["message"]


def test_tool_bridging_kwargs_positional_call_tool_and_context(sandbox):
    sb, _ = sandbox
    r = run(
        sb,
        """
a = add_numbers(a=5, b=6)
b = add_numbers(5, 6)
c = call_tool('add_numbers', a=1, b=2)
d = state_tool()
print('called')
{'a': a, 'b': b, 'c': c, 'd': d}
""",
    )
    assert r.ok, r.error
    assert r.result["a"]["sum"] == 11 and r.result["b"]["sum"] == 11
    assert r.result["c"]["sum"] == 3 and r.result["d"] == {"hello": "world"}
    # Origin is rewritten to "python" for tool calls made from code.
    assert r.result["a"]["origin"] == "python"
    assert r.tool_calls == ["add_numbers", "add_numbers", "add_numbers", "state_tool"]
    assert "called" in r.stdout


def test_tool_failure_raises_inside_sandbox(sandbox):
    sb, _ = sandbox
    r = run(sb, "failing_tool()")
    assert not r.ok and r.error["type"] == "RuntimeError" and "nope" in r.error["message"]
    r2 = run(sb, "try:\n    failing_tool()\nexcept Exception as e:\n    msg = str(e)\nmsg")
    assert r2.ok and "tool failed on purpose" in r2.result


def test_unknown_tool_and_private_attr_blocked(sandbox):
    sb, _ = sandbox
    r = run(sb, "execute_python(code='1')")
    assert not r.ok  # NameError: not exposed
    r2 = run(sb, "call_tool('execute_python', code='1')")
    assert not r2.ok and "Unknown tool" in r2.error["message"]
    r3 = run(sb, "state_tool().__class__")
    assert not r3.ok and r3.error["type"] == "SandboxViolation"


def test_timeout_kills_infinite_loop(sandbox):
    sb, _ = sandbox
    t0 = time.monotonic()
    r = run(sb, "while True:\n    pass", timeout_s=0.6)
    dt = time.monotonic() - t0
    assert not r.ok and r.timed_out and r.error["type"] == "TimeoutError"
    assert dt < 3.0


def test_timeout_counts_tool_time(sandbox):
    sb, _ = sandbox
    t0 = time.monotonic()
    r = run(sb, "slow_tool(seconds=5)", timeout_s=0.4)
    assert not r.ok and r.timed_out and time.monotonic() - t0 < 3.0


def test_tool_call_events_are_logged(sandbox):
    sb, reg = sandbox
    bus = EventBus()
    ctx = ToolContext(Services(events=bus, registry=reg), origin="llm")
    r = sb.run("add_numbers(a=2, b=3)", ctx, timeout_s=5.0)
    assert r.ok and r.result["sum"] == 5
    kinds = [e.kind for e in bus.history()]
    assert kinds.count("tool.call") == 1 and kinds.count("tool.result") == 1
    assert bus.history()[0].data["origin"] == "python"


def test_memory_limit_and_output_truncation():
    reg = make_registry()
    sb = PythonSandbox(reg, max_output_chars=50)
    r = sb.run("print('x' * 5000)\n1", ToolContext(Services()), timeout_s=5.0, memory_mb=512)
    assert r.ok and len(r.stdout) <= 120 and "truncated" in r.stdout
    # Memory limit: allocating far beyond the address-space limit fails cleanly.
    r2 = sb.run(
        "blob = bytearray(2 * 1024 * 1024 * 1024)\nlen(blob)", ToolContext(Services()), timeout_s=5.0, memory_mb=128
    )
    assert not r2.ok and r2.error["type"] in ("MemoryError", "SandboxCrashedError", "OverflowError")


def test_result_serialisation_of_non_json_types(sandbox):
    sb, _ = sandbox
    r = run(sb, "import math\nmath.sqrt(2)")
    assert r.ok and isinstance(r.result, float) and abs(r.result - 1.41421356) < 1e-6
    r2 = run(sb, "s = {1, 2}\ns")
    assert r2.ok and r2.result == "{1, 2}"  # non-JSON objects are stringified
    r3 = run(sb, "object")
    assert not r3.ok  # 'object' builtin not exposed


def test_no_dunder_import_escape_via_functions(sandbox):
    sb, _ = sandbox
    for code in [
        "().__class__.__bases__[0].__subclasses__()",
        "str.__subclasses__()",
        "[].__class__",
        "call_tool.__globals__",
        "call_tool.__builtins__",
        "f = add_numbers\nf.__doc__",
    ]:
        r = run(sb, code)
        assert not r.ok, code
