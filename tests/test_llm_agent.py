"""Provider-independent LLM layer tests: normalisation, adapters (mocked HTTP), manager, agent loop."""

from __future__ import annotations

import json

import pytest

from zion_agent.config import AppConfig, LLMConfig
from zion_agent.events import EventBus
from zion_agent.llm import (
    LLMError,
    LLMManager,
    LLMMessage,
    LLMToolCall,
    LLMUsage,
    extract_json,
    normalize_finish_reason,
    normalize_tool_call,
    normalize_tool_name,
    normalize_tool_schemas,
    normalize_usage,
    parse_structured_output,
    parse_tool_arguments,
)
from zion_agent.llm.providers import (
    AnthropicProvider,
    MockLLMProvider,
    OpenAICompatibleProvider,
    create_provider,
)

# --------------------------------------------------------------------------- #
# Normalisation
# --------------------------------------------------------------------------- #


def _sample_tools():
    return [
        {
            "name": "move_to_joints",
            "description": "Move joints",
            "input_schema": {
                "type": "object",
                "properties": {
                    "positions": {"type": "object", "additionalProperties": {"type": "number"}},
                    "duration_s": {"type": "number", "default": 1.0},
                },
                "required": ["positions"],
                "additionalProperties": False,
            },
        },
        {"name": "get_robot_state", "description": "State", "input_schema": {"type": "object", "properties": {}}},
    ]


def test_normalize_tool_schemas_dialects():
    tools = _sample_tools()
    oa = normalize_tool_schemas(tools, "openai")
    assert oa[0] == {
        "type": "function",
        "function": {"name": "move_to_joints", "description": "Move joints", "parameters": tools[0]["input_schema"]},
    }
    an = normalize_tool_schemas(tools, "anthropic")
    assert (
        an[0]["name"] == "move_to_joints"
        and an[0]["input_schema"] == tools[0]["input_schema"]
        and "function" not in an[0]
    )
    ge = normalize_tool_schemas(tools, "gemini")
    assert (
        ge[0]["parameters"]["type"] == "OBJECT" and ge[0]["parameters"]["properties"]["duration_s"]["type"] == "NUMBER"
    )
    assert (
        "additionalProperties" not in ge[0]["parameters"]
        and "default" not in ge[0]["parameters"]["properties"]["duration_s"]
    )
    gen = normalize_tool_schemas(tools, "generic")
    assert gen[0] == {"name": "move_to_joints", "description": "Move joints", "parameters": tools[0]["input_schema"]}
    with pytest.raises(ValueError):
        normalize_tool_schemas(tools, "carrier-pigeon")
    # Tool objects and already-openai-formatted dicts are accepted too.
    from zion_agent.tools import Tool, tool_schema

    t = Tool(name="noop", category="meta", description="d", handler=lambda ctx: {}, input_schema=tool_schema())
    assert normalize_tool_schemas([t], "openai")[0]["function"]["name"] == "noop"
    already = [{"type": "function", "function": {"name": "x", "description": "y", "parameters": {"type": "object"}}}]
    assert normalize_tool_schemas(already, "anthropic")[0]["input_schema"] == {"type": "object"}


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("functions.move_to_joints", "move_to_joints"),
        ("default_api:move_to_joints", "move_to_joints"),
        ("tools.move_to_joints__call", "move_to_joints"),
        ("get_robot_state", "get_robot_state"),
        ("", ""),
    ],
)
def test_normalize_tool_name(raw, expected):
    assert normalize_tool_name(raw) == expected


@pytest.mark.parametrize(
    "raw,expected,err",
    [
        ({"a": 1}, {"a": 1}, ""),
        ('{"a": 1, "b": [1, 2]}', {"a": 1, "b": [1, 2]}, ""),
        ('```json\n{"a": 2}\n```', {"a": 2}, ""),
        ('"{\\"a\\": 3}"', {"a": 3}, ""),
        ("", {}, ""),
        (None, {}, ""),
        ("{bad json", {}, "Invalid JSON"),
        ("[1, 2]", {}, "must be a JSON object"),
        ("42", {}, "must be a JSON object"),
    ],
)
def test_parse_tool_arguments(raw, expected, err):
    parsed, error = parse_tool_arguments(raw)
    assert parsed == expected
    if err:
        assert err in error
    else:
        assert error == ""


def test_normalize_tool_call_sets_parse_error():
    c = normalize_tool_call("call_1", "functions.move_to_joints", '{"positions": {"shoulder_pan": 10}}')
    assert c.name == "move_to_joints" and c.arguments == {"positions": {"shoulder_pan": 10}} and c.parse_error == ""
    bad = normalize_tool_call("c2", "move_to_joints", "{oops")
    assert bad.parse_error and bad.arguments == {}


@pytest.mark.parametrize(
    "raw,has_tc,expected",
    [
        ("stop", False, "stop"),
        ("end_turn", False, "stop"),
        ("tool_calls", True, "tool_calls"),
        ("tool_use", True, "tool_calls"),
        ("function_call", True, "tool_calls"),
        ("max_tokens", False, "length"),
        ("length", False, "length"),
        ("content_filter", False, "content_filter"),
        ("refusal", False, "content_filter"),
        ("stop", True, "tool_calls"),
        (None, True, "tool_calls"),
        (None, False, "unknown"),
        ("weird_new_value", False, "unknown"),
        ("TOOL_USE", False, "tool_calls"),
    ],
)
def test_normalize_finish_reason(raw, has_tc, expected):
    assert normalize_finish_reason(raw, has_tool_calls=has_tc) == expected


def test_normalize_usage_across_provider_formats():
    oa = normalize_usage(
        {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
            "prompt_tokens_details": {"cached_tokens": 4},
            "completion_tokens_details": {"reasoning_tokens": 2},
        }
    )
    assert oa.available and (
        oa.input_tokens,
        oa.output_tokens,
        oa.total_tokens,
        oa.cached_input_tokens,
        oa.reasoning_tokens,
    ) == (10, 5, 15, 4, 2)
    an = normalize_usage({"input_tokens": 7, "output_tokens": 3, "cache_read_input_tokens": 1})
    assert (an.input_tokens, an.output_tokens, an.total_tokens, an.cached_input_tokens) == (7, 3, 10, 1)
    ol = normalize_usage({"prompt_eval_count": 20, "eval_count": 8})
    assert (ol.input_tokens, ol.output_tokens, ol.total_tokens) == (20, 8, 28)
    ge = normalize_usage(
        {"promptTokenCount": 5, "candidatesTokenCount": 2, "totalTokenCount": 9, "cachedContentTokenCount": 1}
    )
    assert (ge.input_tokens, ge.output_tokens, ge.total_tokens, ge.cached_input_tokens) == (5, 2, 9, 1)
    for empty in (None, {}, {"foo": "bar"}, []):
        u = normalize_usage(empty)
        assert u.available is False and u.total_tokens is None
    acc = LLMUsage.unavailable().add(oa).add(an)
    assert acc.input_tokens == 17 and acc.available


def test_extract_json_and_structured_output():
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('Here you go:\n```json\n{"a": [1, 2]}\n```\nthanks') == {"a": [1, 2]}
    assert extract_json('prefix {"a": {"b": "}"}} suffix') == {"a": {"b": "}"}}
    assert extract_json("[1, 2, 3]") == [1, 2, 3]
    for bad in ("", "no json here", '{"unbalanced": 1', None):
        with pytest.raises(ValueError):
            extract_json(bad)
    schema = {
        "type": "object",
        "properties": {"summary": {"type": "string", "minLength": 1}, "ok": {"type": "boolean"}},
        "required": ["summary", "ok"],
        "additionalProperties": False,
    }
    value, errors = parse_structured_output('Result: {"summary": "done", "ok": true}', schema)
    assert errors == [] and value == {"summary": "done", "ok": True}
    value2, errors2 = parse_structured_output('{"summary": "", "ok": "yes", "extra": 1}', schema)
    assert value2 is not None and len(errors2) == 3 and any("summary" in e for e in errors2)
    value3, errors3 = parse_structured_output("not json", schema)
    assert value3 is None and errors3[0].startswith("extract_error")


# --------------------------------------------------------------------------- #
# Adapters with mocked HTTP
# --------------------------------------------------------------------------- #


class FakeResponse:
    def __init__(self, status_code, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload
        self.text = text or json.dumps(payload or {})

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


def test_openai_compatible_provider_request_and_response(monkeypatch):
    captured = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        captured.update({"url": url, "headers": headers, "json": json, "timeout": timeout})
        return FakeResponse(
            200,
            {
                "model": "test-model-1",
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_abc",
                                    "type": "function",
                                    "function": {
                                        "name": "functions.move_to_joints",
                                        "arguments": '{"positions": {"shoulder_pan": 10}}',
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            },
        )

    monkeypatch.setattr("requests.post", fake_post)
    p = OpenAICompatibleProvider(
        "test-model-1",
        "https://api.example.com/v1/",
        "sk-test",
        temperature=0.1,
        max_tokens=512,
        timeout_s=30,
        context_window=8192,
    )
    info = p.info()
    assert info.configured and info.available and info.capabilities.context_window == 8192
    msgs = [
        LLMMessage("system", "sys"),
        LLMMessage("user", "hi"),
        LLMMessage("assistant", "", tool_calls=[LLMToolCall("c0", "get_robot_state", {})]),
        LLMMessage("tool", '{"ok": true}', tool_call_id="c0", name="get_robot_state"),
    ]
    resp = p.complete(msgs, _sample_tools())
    assert captured["url"] == "https://api.example.com/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer sk-test" and captured["timeout"] == 30
    body = captured["json"]
    assert body["model"] == "test-model-1" and body["temperature"] == 0.1 and body["max_tokens"] == 512
    assert body["tools"][0]["type"] == "function" and body["tool_choice"] == "auto"
    assert body["messages"][2]["tool_calls"][0]["function"] == {"name": "get_robot_state", "arguments": "{}"}
    assert body["messages"][3] == {"role": "tool", "tool_call_id": "c0", "content": '{"ok": true}'}
    assert resp.text == "" and len(resp.tool_calls) == 1
    tc = resp.tool_calls[0]
    assert tc.id == "call_abc" and tc.name == "move_to_joints" and tc.arguments == {"positions": {"shoulder_pan": 10}}
    assert resp.finish_reason == "tool_calls" and resp.usage.input_tokens == 100 and resp.usage.total_tokens == 120
    assert resp.reasoning is None and resp.reasoning_available is False  # not fabricated
    assert resp.model == "test-model-1" and resp.provider == "openai_compatible" and resp.latency_ms >= 0


def test_openai_reasoning_only_when_provided_and_errors(monkeypatch):
    def fake_post(url, headers=None, json=None, timeout=None):
        return FakeResponse(
            200,
            {
                "choices": [
                    {"finish_reason": "stop", "message": {"content": "final", "reasoning_content": "thinking..."}}
                ]
            },
        )

    monkeypatch.setattr("requests.post", fake_post)
    p = OpenAICompatibleProvider("m", "http://localhost:11434/v1", "")
    r = p.complete([LLMMessage("user", "hi")])
    assert (
        r.text == "final"
        and r.finish_reason == "stop"
        and r.reasoning == "thinking..."
        and r.reasoning_available is True
    )
    assert r.usage.available is False and r.usage.total_tokens is None

    import requests

    monkeypatch.setattr("requests.post", lambda *a, **k: (_ for _ in ()).throw(requests.exceptions.Timeout("slow")))
    with pytest.raises(LLMError) as exc:
        p.complete([LLMMessage("user", "x")])
    assert exc.value.code == "timeout"
    monkeypatch.setattr(
        "requests.post", lambda *a, **k: (_ for _ in ()).throw(requests.exceptions.ConnectionError("down"))
    )
    with pytest.raises(LLMError) as exc:
        p.complete([LLMMessage("user", "x")])
    assert exc.value.code == "unavailable"
    monkeypatch.setattr("requests.post", lambda *a, **k: FakeResponse(429, {"error": {"message": "rate limited"}}))
    with pytest.raises(LLMError) as exc:
        p.complete([LLMMessage("user", "x")])
    assert exc.value.code == "api_error" and "rate limited" in exc.value.message
    monkeypatch.setattr("requests.post", lambda *a, **k: FakeResponse(200, {"choices": []}))
    with pytest.raises(LLMError) as exc:
        p.complete([LLMMessage("user", "x")])
    assert exc.value.code == "invalid_response"


def test_anthropic_provider_encoding_and_parsing(monkeypatch):
    captured = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        captured.update({"url": url, "headers": headers, "json": json})
        return FakeResponse(
            200,
            {
                "model": "claude-test",
                "stop_reason": "tool_use",
                "content": [
                    {"type": "text", "text": "Let me check."},
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "move_to_joints",
                        "input": {"positions": {"shoulder_lift": 20}},
                    },
                    {"type": "thinking", "thinking": "I should move first."},
                ],
                "usage": {"input_tokens": 50, "output_tokens": 12, "cache_read_input_tokens": 5},
            },
        )

    monkeypatch.setattr("requests.post", fake_post)
    p = AnthropicProvider(
        "claude-test", "sk-ant", base_url="https://api.anthropic.com/", max_tokens=1024, context_window=200000
    )
    assert p.info().available and p.capabilities.tool_schema_dialect == "anthropic"
    msgs = [
        LLMMessage("system", "sys"),
        LLMMessage("user", "hi"),
        LLMMessage("assistant", "", tool_calls=[LLMToolCall("t0", "get_robot_state", {})]),
        LLMMessage("tool", '{"ok": true}', tool_call_id="t0", name="get_robot_state"),
    ]
    r = p.complete(msgs, _sample_tools())
    assert captured["url"] == "https://api.anthropic.com/v1/messages"
    assert captured["headers"]["x-api-key"] == "sk-ant" and captured["headers"]["anthropic-version"] == "2023-06-01"
    body = captured["json"]
    assert body["system"] == "sys" and body["max_tokens"] == 1024
    assert body["tools"][0]["name"] == "move_to_joints" and "input_schema" in body["tools"][0]
    assert body["messages"][0] == {"role": "user", "content": [{"type": "text", "text": "hi"}]}
    assert body["messages"][1]["role"] == "assistant"
    assert body["messages"][1]["content"][0] == {"type": "tool_use", "id": "t0", "name": "get_robot_state", "input": {}}
    assert body["messages"][2] == {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "t0", "content": '{"ok": true}'}],
    }
    assert r.text == "Let me check." and r.finish_reason == "tool_calls"
    assert r.tool_calls[0].id == "toolu_1" and r.tool_calls[0].arguments == {"positions": {"shoulder_lift": 20}}
    assert r.reasoning == "I should move first." and r.reasoning_available is True
    assert r.usage.input_tokens == 50 and r.usage.output_tokens == 12 and r.usage.cached_input_tokens == 5
    # Consecutive user messages are merged for the Anthropic API.
    _system, encoded = p._encode_messages([LLMMessage("user", "a"), LLMMessage("user", "b")])
    assert len(encoded) == 1 and [b["text"] for b in encoded[0]["content"]] == ["a", "b"]
    # Missing API key -> unavailable info.
    assert AnthropicProvider("claude", "").info().available is False


def test_mock_provider_and_create_provider():
    m = MockLLMProvider(
        [
            "hello",
            {
                "tool_calls": [{"id": "1", "name": "x", "arguments": '{"a": 1}'}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 4},
            },
            LLMError("api_error", "boom"),
        ]
    )
    r1 = m.complete([LLMMessage("user", "x")])
    assert r1.text == "hello" and r1.finish_reason == "stop" and not r1.usage.available
    r2 = m.complete([LLMMessage("user", "x")], _sample_tools())
    assert r2.tool_calls[0].arguments == {"a": 1} and r2.finish_reason == "tool_calls" and r2.usage.total_tokens == 7
    with pytest.raises(LLMError):
        m.complete([])
    assert m.complete([]).text == "done"  # default when queue exhausted
    assert m.calls[0]["messages"][0]["role"] == "user"
    assert create_provider(LLMConfig(provider="none")) is None
    assert isinstance(create_provider(LLMConfig(provider="openai_compatible", model="m")), OpenAICompatibleProvider)
    assert isinstance(create_provider(LLMConfig(provider="anthropic", model="c")), AnthropicProvider)
    assert isinstance(create_provider(LLMConfig(provider="mock")), MockLLMProvider)
    with pytest.raises(LLMError):
        create_provider(LLMConfig(provider="telepathy"))


# --------------------------------------------------------------------------- #
# LLMManager
# --------------------------------------------------------------------------- #


def test_llm_manager_none_provider_status_reports_unavailable_tokens():
    bus = EventBus()
    mgr = LLMManager(AppConfig(llm=LLMConfig(provider="none")), bus)
    st = mgr.status()
    assert st["connected"] is False and st["tokens"]["available"] is False and st["tokens"]["total"] is None
    assert "Unavailable" in st["tokens"]["note"] and st["context_utilization"] is None and st["context_window"] == 0
    with pytest.raises(LLMError) as exc:
        mgr.complete([LLMMessage("user", "hi")])
    assert exc.value.code == "not_configured"


def test_llm_manager_tracks_usage_events_and_context_utilization():
    bus = EventBus()
    cfg = AppConfig(llm=LLMConfig(provider="mock", context_window=1000))
    mgr = LLMManager(cfg, bus)
    mgr.set_provider(
        MockLLMProvider(
            [
                {"text": "a", "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}},
                {"text": "b", "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60}},
            ],
            context_window=1000,
        )
    )
    mgr.complete([LLMMessage("user", "one")], context_tokens_estimate=200)
    st = mgr.status()
    assert st["calls"] == 1 and st["tokens"]["total"] == 120 and st["tokens"]["available"] is True
    assert st["tokens"]["input"] == 100 and st["tokens"]["output"] == 20
    assert st["context_window"] == 1000 and st["context_utilization"] == pytest.approx(0.12)
    mgr.complete([LLMMessage("user", "two")])
    st2 = mgr.status()
    assert st2["calls"] == 2 and st2["tokens"]["total"] == 180 and st2["tokens"]["input"] == 150
    assert st2["last_response"]["text"] == "b" and st2["session_duration_s"] >= 0
    assert [e.kind for e in bus.history()].count("llm.response") == 2
    # Provider without usage reporting: tokens stay unavailable; context estimate is labelled estimated.
    mgr.set_provider(MockLLMProvider(["plain answer"], context_window=1000))
    mgr.reset_usage()
    mgr.complete([LLMMessage("user", "x")], context_tokens_estimate=250)
    st3 = mgr.status()
    assert st3["tokens"]["available"] is False and st3["tokens"]["total"] is None
    assert st3["context_used_estimated"] == 250 and st3["context_utilization"] == pytest.approx(0.25)
    # Errors are counted and emitted.
    mgr.set_provider(MockLLMProvider([LLMError("api_error", "nope")]))
    with pytest.raises(LLMError):
        mgr.complete([LLMMessage("user", "x")])
    assert mgr.status()["failures"] == 1 and bus.history()[-1].kind == "llm.error"


# --------------------------------------------------------------------------- #
# Agent loop (Stage 2 readiness, exercised with mock providers only)
# --------------------------------------------------------------------------- #


def test_agent_loop_executes_tools_updates_todo_and_finishes(mock_app):
    app = mock_app
    provider = MockLLMProvider(
        [
            {
                "text": "Planning.",
                "tool_calls": [
                    {"id": "c1", "name": "functions.todo_add", "arguments": {"title": "Check the robot"}},
                    {"id": "c2", "name": "get_robot_state", "arguments": {}},
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 20},
            },
            {
                "tool_calls": [
                    {
                        "id": "c3",
                        "name": "execute_python",
                        "arguments": {"code": "s = get_robot_state()\ns['gripper_open_percent']"},
                    }
                ]
            },
            {"text": "All tasks are planned; robot state checked."},
        ]
    )
    result = app.run_agent("Inspect the robot and create a TODO", provider=provider)
    assert result.ok and result.stop_reason == "final_answer"
    assert result.iterations == 3 and result.final_text.startswith("All tasks are planned")
    assert len(result.tool_calls) == 3 and all(t["ok"] for t in result.tool_calls)
    assert [t["tool"] for t in result.tool_calls] == ["todo_add", "get_robot_state", "execute_python"]
    assert result.usage["total"] == 70
    # The TODO tool created a persisted task and the objective is stored.
    tasks = app.todo_manager.list_tasks()
    assert any(t["title"] == "Check the robot" for t in tasks)
    assert app.todo_manager.get_objective() == "Inspect the robot and create a TODO"
    # The second call saw tool results appended as tool messages.
    second_messages = provider.calls[1]["messages"]
    tool_msgs = [m for m in second_messages if m["role"] == "tool"]
    assert len(tool_msgs) == 2 and tool_msgs[0]["tool_call_id"] == "c1" and tool_msgs[0]["name"] == "todo_add"
    assert '"ok":true' in tool_msgs[1]["content"].replace(" ", "")
    assert provider.calls[0]["tools"] and "move_to_joints" in provider.calls[0]["tools"]
    kinds = [e.kind for e in app.events.history()]
    assert (
        "agent.start" in kinds and "agent.llm_response" in kinds and "agent.finish" in kinds and "llm.response" in kinds
    )
    # The harness was restored to its previous (none) provider after the injected run.
    assert app.llm.provider is None


def test_agent_loop_structured_output_retries_on_invalid_json(mock_app):
    schema = {
        "type": "object",
        "properties": {"summary": {"type": "string"}, "success": {"type": "boolean"}},
        "required": ["summary", "success"],
        "additionalProperties": False,
    }
    provider = MockLLMProvider(
        [
            {"text": "I think it worked."},  # invalid structured output -> retry
            {"text": '```json\n{"summary": "Inspected", "success": true}\n```'},
        ]
    )
    res = mock_app.run_agent("Report", provider=provider, response_schema=schema)
    assert res.ok and res.stop_reason == "final_answer" and res.iterations == 2
    assert json.loads(res.final_text) == {"summary": "Inspected", "success": True}
    retry_msgs = provider.calls[1]["messages"]
    assert "did not validate" in retry_msgs[-1]["content"] and retry_msgs[-1]["role"] == "user"
    assert provider.calls[0]["response_format"]["type"] == "json_schema"
    # Exhausting retries ends with invalid_structured_output.
    res2 = mock_app.run_agent(
        "Report again", provider=MockLLMProvider(["still not json"]), response_schema=schema, max_iterations=2
    )
    assert (
        not res2.ok
        and res2.stop_reason == "invalid_structured_output"
        and res2.error["code"] == "invalid_structured_output"
    )


def test_a_question_cannot_move_the_robot_or_replace_the_task(mock_app):
    mock_app.todo_manager.set_objective("Sort the cubes")
    before = mock_app.robot.get_state().joint_positions_deg
    calls = [
        {"id": "a", "name": "get_robot_state", "arguments": {}},
        {"id": "b", "name": "move_to_joints", "arguments": {"positions": {"shoulder_pan": 20}}},
        {"id": "c", "name": "execute_python", "arguments": {"code": "move_home()"}},
    ]
    provider = MockLLMProvider([{"tool_calls": calls}, {"text": "The arm is at rest."}])
    result = mock_app.run_agent("Where is the arm?", provider=provider, look_only=True)
    assert result.ok and [c["ok"] for c in result.tool_calls] == [True, False, False]
    assert result.tool_calls[1]["error"]["code"] == "not_allowed"
    assert mock_app.robot.get_state().joint_positions_deg == before
    assert mock_app.todo_manager.get_objective() == "Sort the cubes"


def test_the_agent_can_be_stopped_and_runs_once_at_a_time(mock_app):
    import threading

    started, go = threading.Event(), threading.Event()

    class Slow(MockLLMProvider):
        def complete(self, *args, **kwargs):
            started.set()
            assert go.wait(10)
            return super().complete(*args, **kwargs)

    provider = Slow([{"tool_calls": [{"id": "a", "name": "get_robot_state", "arguments": {}}]}] * 5)
    results = []
    thread = threading.Thread(target=lambda: results.append(mock_app.run_agent("Work", provider=provider)))
    thread.start()
    assert started.wait(10)
    assert mock_app.run_agent("Another").stop_reason == "busy"
    mock_app.stop_agent()
    go.set()
    thread.join(10)
    assert results[0].stop_reason == "stop_requested" and results[0].tool_calls == []
    mock_app.stop_agent()  # nothing is running: nothing happens


def test_agent_loop_limits_and_error_handling(mock_app):
    looping = MockLLMProvider([{"tool_calls": [{"id": "c", "name": "get_robot_state", "arguments": {}}]}] * 5)
    res = mock_app.run_agent("Loop forever", provider=looping, max_iterations=3)
    assert (
        not res.ok
        and res.stop_reason == "max_iterations"
        and res.iterations == 3
        and res.error["code"] == "max_iterations"
    )
    failing = MockLLMProvider([LLMError("api_error", "provider down")])
    res2 = mock_app.run_agent("Do something", provider=failing)
    assert not res2.ok and res2.stop_reason == "llm_error" and res2.error["message"] == "provider down"
    res3 = mock_app.run_agent("   ", provider=MockLLMProvider([]))
    assert not res3.ok and res3.stop_reason == "invalid_objective"
    # Unknown tool and malformed arguments become error tool results, not crashes.
    messy = MockLLMProvider(
        [
            {
                "tool_calls": [
                    {"id": "a", "name": "does_not_exist", "arguments": {}},
                    {"id": "b", "name": "move_to_joints", "arguments": "{not json"},
                    {"id": "c", "name": "move_to_joints", "arguments": {"positions": {"shoulder_pan": "fast"}}},
                ]
            },
            {"text": "recovered"},
        ]
    )
    res4 = mock_app.run_agent("Messy", provider=messy)
    assert res4.ok and [t["ok"] for t in res4.tool_calls] == [False, False, False]
    assert res4.tool_calls[0]["error"]["code"] == "unknown_tool"
    assert res4.tool_calls[1]["error"]["code"] == "invalid_arguments"
    assert res4.tool_calls[2]["error"]["code"] == "invalid_arguments"


def test_agent_loop_reasoning_only_exposed_when_provider_returns_it(mock_app):
    p1 = MockLLMProvider([{"text": "done", "reasoning": "step by step"}] + [], reasoning_exposed=True)
    res = mock_app.run_agent("Think", provider=p1)
    assert res.ok
    llm_resp = [e for e in mock_app.events.history() if e.kind == "agent.llm_response"][-1]
    assert llm_resp.data["reasoning"] == "step by step" and llm_resp.data["reasoning_available"] is True
    p2 = MockLLMProvider([{"text": "done without reasoning"}])
    mock_app.run_agent("Think again", provider=p2)
    llm_resp2 = [e for e in mock_app.events.history() if e.kind == "agent.llm_response"][-1]
    assert llm_resp2.data["reasoning"] is None and llm_resp2.data["reasoning_available"] is False


def test_openai_provider_sends_enable_thinking_only_to_qwen_servers(monkeypatch):
    captured: dict = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        captured["json"] = json
        return FakeResponse(200, {"choices": [{"finish_reason": "stop", "message": {"content": "ok"}}]})

    monkeypatch.setattr("requests.post", fake_post)
    qwen = OpenAICompatibleProvider("Qwen/Qwen3.5-0.8B", "http://localhost:8000/v1", "", enable_thinking=False)
    qwen.complete([LLMMessage("user", "hi")], _sample_tools())
    # The trained policy renders with thinking off; deployment must ask the server for the same.
    assert captured["json"]["chat_template_kwargs"] == {"enable_thinking": False}
    other = OpenAICompatibleProvider("some-other-model", "https://api.example.com/v1", "k", enable_thinking=False)
    other.complete([LLMMessage("user", "hi")], _sample_tools())
    assert "chat_template_kwargs" not in captured["json"]
