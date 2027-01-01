import json
from pathlib import Path

import pytest

from zion_agent.tools import (
    Services,
    Tool,
    ToolContext,
    ToolError,
    ToolRegistry,
    prop,
    register_builtin_tools,
    tool_schema,
)
from zion_agent.tools.base import apply_defaults, validate_schema


def _echo_tool(**extra):
    def handler(ctx, text, times=1, upper=False):
        if text == "fail":
            raise ToolError("boom", "requested failure", {"x": 1})
        if text == "crash":
            raise RuntimeError("unexpected")
        out = " ".join([text] * times)
        return {"text": out.upper() if upper else out}

    return Tool(
        name="echo",
        category="meta",
        description="Echo text.",
        handler=handler,
        input_schema=tool_schema(
            {
                "text": prop("string", "Text to echo.", minLength=1, maxLength=20),
                "times": prop("integer", "Repetitions.", minimum=1, maximum=5, default=1),
                "upper": prop("boolean", "Uppercase.", default=False),
            },
            required=["text"],
        ),
        side_effects="none",
        **extra,
    )


# -- schema validation ------------------------------------------------------ #


def test_validate_schema_types_and_constraints():
    schema = tool_schema(
        {
            "s": prop("string", "", minLength=2, maxLength=4),
            "i": prop("integer", "", minimum=0, maximum=10),
            "n": prop("number", "", minimum=0.5),
            "b": prop("boolean", ""),
            "arr": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 2},
            "e": prop("string", "", enum=["a", "b"]),
            "obj": {"type": "object", "properties": {"k": {"type": "integer"}}, "additionalProperties": False},
        },
        required=["s"],
    )
    assert (
        validate_schema({"s": "abc", "i": 3, "n": 0.7, "b": True, "arr": ["x"], "e": "a", "obj": {"k": 1}}, schema)
        == []
    )
    cases = [
        ({}, "missing required"),
        ({"s": 5}, "expected string"),
        ({"s": "a"}, "length >= 2"),
        ({"s": "abcde"}, "length <= 4"),
        ({"s": "abc", "i": 1.5}, "expected integer"),
        ({"s": "abc", "i": True}, "expected integer"),
        ({"s": "abc", "i": 11}, "<= 10"),
        ({"s": "abc", "n": 0.1}, ">= 0.5"),
        ({"s": "abc", "b": "yes"}, "expected boolean"),
        ({"s": "abc", "arr": []}, "at least 1"),
        ({"s": "abc", "arr": ["a", "b", "c"]}, "at most 2"),
        ({"s": "abc", "arr": [1]}, "expected string"),
        ({"s": "abc", "e": "c"}, "must be one of"),
        ({"s": "abc", "obj": {"k": "x"}}, "expected integer"),
        ({"s": "abc", "obj": {"z": 1}}, "unexpected property"),
        ({"s": "abc", "extra": 1}, "unexpected property"),
    ]
    for value, expected in cases:
        errs = validate_schema(value, schema)
        assert any(expected in e for e in errs), (value, errs, expected)


def test_apply_defaults_fills_and_preserves():
    schema = tool_schema(
        {
            "a": prop("integer", "", default=3),
            "b": {"type": "object", "properties": {"c": prop("string", "", default="x")}},
        }
    )
    out = apply_defaults({"b": {}}, schema)
    assert out == {"a": 3, "b": {"c": "x"}}
    assert apply_defaults({"a": 7}, schema)["a"] == 7


# -- registry ---------------------------------------------------------------- #


def test_register_execute_and_result_structure():
    reg = ToolRegistry()
    reg.register(_echo_tool())
    res = reg.execute("echo", {"text": "hi", "times": 2}, ToolContext(Services()))
    assert res.ok and res.data == {"text": "hi hi"} and res.error is None
    assert res.duration_ms >= 0 and res.finished_at >= res.started_at
    assert res.to_dict()["tool"] == "echo"
    assert '"ok":true' in res.to_json().replace(" ", "")
    res2 = reg.execute("echo", {"text": "hi", "times": 3, "upper": True})
    assert res2.data == {"text": "HI HI HI"}  # default context created when omitted


def test_execute_invalid_unknown_and_error_mapping():
    reg = ToolRegistry()
    reg.register(_echo_tool())
    r = reg.execute("echo", {"text": "hi", "times": 99})
    assert (
        not r.ok and r.error["code"] == "invalid_arguments" and any("<= 5" in e for e in r.error["details"]["errors"])
    )
    r = reg.execute("echo", {"times": 1})
    assert not r.ok and "missing required property 'text'" in " ".join(r.error["details"]["errors"])
    r = reg.execute("echo", {"text": [5]})
    assert not r.ok
    r = reg.execute("nope", {})
    assert not r.ok and r.error["code"] == "unknown_tool" and "echo" in r.error["details"]["available"]
    r = reg.execute("echo", "not a dict")  # type: ignore[arg-type]
    assert not r.ok and r.error["code"] == "invalid_arguments"
    r = reg.execute("echo", {"text": "fail"})
    assert not r.ok and r.error == {"code": "boom", "message": "requested failure", "details": {"x": 1}}
    r = reg.execute("echo", {"text": "crash"})
    assert not r.ok and r.error["code"] == "internal_error" and "RuntimeError" in r.error["message"]


def test_duplicate_and_invalid_registration():
    reg = ToolRegistry()
    reg.register(_echo_tool())
    with pytest.raises(ValueError):
        reg.register(_echo_tool())
    reg.register(_echo_tool(), replace=True)
    bad = _echo_tool()
    bad.name = "not valid!"
    with pytest.raises(ValueError):
        reg.register(bad)
    bad2 = _echo_tool()
    bad2.name = "valid_name"
    bad2.category = "weird"
    with pytest.raises(ValueError):
        reg.register(bad2)


def test_listing_categories_and_hidden():
    reg = ToolRegistry()
    reg.register(_echo_tool())
    hidden = _echo_tool()
    hidden.name = "secret"
    hidden.hidden = True
    reg.register(hidden)
    assert reg.names() == ["echo"]
    assert "secret" in reg.names(include_hidden=True)
    assert reg.categories() == {"meta": ["echo"]}
    assert reg.list(category="control") == []
    assert reg.list(category="meta")[0].name == "echo"


def test_tool_format_converters():
    t = _echo_tool()
    oa = t.to_openai_tool()
    assert (
        oa["type"] == "function" and oa["function"]["name"] == "echo" and oa["function"]["parameters"] == t.input_schema
    )
    an = t.to_anthropic_tool()
    assert an["name"] == "echo" and an["input_schema"] == t.input_schema
    mc = t.to_mcp_tool()
    assert mc["inputSchema"] == t.input_schema
    d = t.to_dict()
    assert "handler" not in d and d["category"] == "meta"


def test_execution_publishes_events_and_records_nothing_when_no_bus():
    from zion_agent.events import EventBus

    bus = EventBus()
    reg = ToolRegistry()
    reg.register(_echo_tool())
    ctx = ToolContext(Services(events=bus), session_id="s", origin="ui")
    reg.execute("echo", {"text": "logged"}, ctx)
    kinds = [e.kind for e in bus.history()]
    assert kinds == ["tool.call", "tool.result"]
    assert bus.history()[0].data["origin"] == "ui" and bus.history()[0].data["tool"] == "echo"
    assert bus.history()[1].data["ok"] is True
    # record=False produces no events
    reg.execute("echo", {"text": "quiet"}, ctx, record=False)
    assert len(bus.history()) == 2


def test_every_tool_is_documented():
    text = (Path(__file__).parents[1] / "docs" / "tools.md").read_text(encoding="utf-8")
    reg = register_builtin_tools(ToolRegistry())
    names = reg.names(include_hidden=True)
    assert not [name for name in names if f"`{name}`" not in text]
    assert f"## Tools ({len(names)})" in text
    assert f"A model gets {len(reg.names())} of them" in text


def test_builtin_tools_registered_with_unique_names_and_valid_schemas():
    reg = register_builtin_tools(ToolRegistry())
    names = reg.names()
    all_names = reg.names(include_hidden=True)
    # Internal environment-reset/model-switch helpers are hidden from model-facing lists.
    assert len(all_names) == len(set(all_names)) >= 78
    assert len(names) == len(set(names)) >= 76
    assert "reset_simulation" in all_names and "reset_simulation" not in names
    assert "set_simulation_robot" in all_names and "set_simulation_robot" not in names
    cats = reg.categories()
    assert {"observation", "control", "perception", "vla", "task", "code", "meta"} <= set(cats)
    expected = {
        "inspect_multiview",
        "assess_grip_stability",
        "rotate_tcp",
        "servo_contact_move",
        "plan_regrasp",
        "get_robot_state",
        "get_robot_status",
        "get_joint_positions",
        "get_tcp_pose",
        "get_camera_list",
        "get_image",
        "get_depth_map",
        "get_environment_state",
        "get_camera_intrinsics",
        "move_to_joints",
        "move_joint",
        "solve_ik",
        "move_to_pose",
        "move_linear",
        "move_relative",
        "set_gripper",
        "open_gripper",
        "close_gripper",
        "move_home",
        "move_ready",
        "stop_motion",
        "emergency_stop",
        "release_emergency_stop",
        "wait_until",
        "localize_object",
        "get_perception_status",
        "get_segmentation_overlay",
        "wam_act",
        "wam_status",
        "wam_status",
        "wam_wait",
        "stop_wam",
        "wam_list_executions",
        "replay_episode",
        "todo_add",
        "todo_complete",
        "todo_list",
        "todo_reorder",
        "todo_fail",
        "todo_verify",
        "todo_reopen",
        "todo_set_objective",
        "execute_python",
        "list_tools",
        "get_tool_schema",
        "wait",
    }
    assert expected <= set(names)
    for t in reg.list():
        assert t.description and t.input_schema.get("type") == "object"
        assert t.handler is not None
        reg.get_tool_schema_by_name = None
    # execute_python and code tools are never exposed to the sandbox
    assert all(t.category != "code" for t in reg.sandbox_tools())
    assert "execute_python" not in [t.name for t in reg.sandbox_tools()]


def test_policy_tools_exist_for_a_model_only_while_a_policy_is_on(sim_app):
    from zion_agent.agent.model_interface import build_system_prompt_now

    app = sim_app
    wam = {"wam_act", "wam_status", "stop_wam", "wam_wait", "wam_list_executions", "replay_episode"}

    def known_to_the_model():
        prompt = build_system_prompt_now(app)
        texts = json.dumps([t.to_openai_tool() for t in app.tool_registry.list()]) + prompt
        texts += json.dumps(app.call_tool("list_tools", {}, origin="llm").data)
        return {name for name in wam if name in texts}

    assert app.vla.enabled and known_to_the_model() >= wam - {"replay_episode"}
    app.vla.set_backend("none")
    assert known_to_the_model() == set()
    assert not wam & {t.name for t in app.tool_registry.sandbox_tools()}
    for name, arguments in (("wam_status", {}), ("get_tool_schema", {"name": "wam_act"})):
        refused = app.call_tool(name, arguments, origin="llm")
        assert refused.error["code"] == "unknown_tool" and "wam_act" not in refused.error["details"]["available"]
    script = app.call_tool("execute_python", {"code": "wam_status()"}, origin="llm")
    assert not script.data.get("ok") and "NameError" in str(script.data)
    assert app.call_tool("list_tools", {"category": "vla"}, origin="llm").error["code"] == "invalid_arguments"
    assert app.call_tool("wam_status", {}, origin="ui").ok  # the interface keeps showing its status
    app.vla.set_backend("demonstration")
    assert known_to_the_model() >= wam - {"replay_episode"}


def test_tools_without_services_report_unavailable():
    reg = register_builtin_tools(ToolRegistry())
    ctx = ToolContext(Services(registry=reg))
    for name, args in (
        ("get_robot_state", {}),
        ("get_camera_list", {}),
        ("get_perception_status", {}),
        ("wam_status", {}),
        ("todo_list", {}),
        ("execute_python", {"code": "1+1"}),
    ):
        r = reg.execute(name, args, ctx)
        assert r.ok is False and r.error["code"] in (
            "robot_unavailable",
            "cameras_unavailable",
            "perception_unavailable",
            "vla_unavailable",
            "task_manager_unavailable",
            "python_unavailable",
        ), (name, r.error)


def test_list_tools_and_get_tool_schema():
    reg = register_builtin_tools(ToolRegistry())
    ctx = ToolContext(Services(registry=reg))
    r = reg.execute("list_tools", {"category": "control"}, ctx)
    assert r.ok and r.data["count"] >= 10 and all(t["category"] == "control" for t in r.data["tools"])
    r2 = reg.execute("get_tool_schema", {"name": "move_to_joints"}, ctx)
    assert r2.ok and r2.data["input_schema"]["required"] == ["positions"] and r2.data["side_effects"]
    r3 = reg.execute("get_tool_schema", {"name": "missing"}, ctx)
    assert not r3.ok and r3.error["code"] == "unknown_tool"


def test_one_robot_is_named_and_required_and_a_number_is_taken_as_its_name(sim_app):
    registry = sim_app.tool_registry
    listed = {t.name: t.input_schema for t in registry.list()}
    # Even a single arm is named in the schema: the model learns to state the arm every time.
    assert listed["get_joint_positions"]["properties"]["robot"]["enum"] == list(sim_app.robot_system.arm_names)
    assert "robot" in listed["get_joint_positions"]["required"] and "dx" in listed["move_relative"]["properties"]
    # A call without the selector still works: the primary arm.
    assert sim_app.call_tool("get_joint_positions", {}, origin="llm").ok
    assert sim_app.call_tool("get_joint_positions", {"robot": sim_app.robot.robot_id}, origin="llm").ok
    wrong = sim_app.call_tool("get_joint_positions", {"robot": 0}, origin="llm").error
    assert "'0'" in wrong["message"] and "Available" in wrong["message"]
    registry.robot_names = lambda: ("left", "right")
    listed = {t.name: t.input_schema["properties"] for t in registry.list()}
    assert listed["get_joint_positions"]["robot"]["enum"] == ["left", "right"]
