import pytest

from zion_agent.config import ContextConfig
from zion_agent.context import ContextManager, estimate_tokens
from zion_agent.events import Event
from zion_agent.todo import TodoManager


@pytest.fixture
def env(tmp_path):
    todos = TodoManager(tmp_path / "tasks.db")
    cfg = ContextConfig(
        max_events_before_compaction=20,
        keep_recent_events=5,
        max_observations=3,
        max_tool_outputs=3,
        max_failures=3,
        max_decisions=3,
    )
    ctx = ContextManager(todos, cfg)
    yield todos, ctx
    todos.close()


def ev(kind, data=None, source="test"):
    return Event(kind=kind, data=data or {}, source=source)


def test_estimate_tokens_is_monotonic():
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens({"a": "hello world"}) > 0
    assert estimate_tokens("x" * 400) > estimate_tokens("x" * 40)


def test_compaction_preserves_all_required_information(env):
    todos, ctx = env
    todos.set_objective("Sort the coloured objects")
    t1 = todos.add_task("Pick red cube")
    t2 = todos.add_task("Place red cube in green bin", depends_on=[t1["id"]])
    todos.start_task(t1["id"])
    ctx.ingest(ev("todo.added", {"task": t1}))
    # observations, decisions, failures, tool outputs
    for i in range(6):
        ctx.ingest(ev("perception.result", {"provider": "sam31_remote", "prompts": ["red cube"], "instance_count": 2}))
    ctx.ingest(ev("context.decision", {"decision": "Use top-down grasp", "reason": "object lies flat"}))
    ctx.ingest(ev("tool.call", {"tool": "move_to_joints", "arguments": {"positions": {"shoulder_lift": 45}}}))
    ctx.ingest(
        ev(
            "tool.result",
            {"tool": "move_to_joints", "ok": True, "duration_ms": 12.0, "data_summary": {"reached": True}},
        )
    )
    ctx.ingest(
        ev(
            "tool.result",
            {"tool": "move_to_pose", "ok": False, "error": {"code": "ik_unreachable", "message": "too low"}},
        )
    )
    ctx.ingest(ev("python.executed", {"ok": True, "code": "x=1", "duration_s": 0.1}))
    ctx.ingest(
        ev(
            "robot.command",
            {"tool": "move_ready", "reached": True, "joints": {"shoulder_lift": 45.0}, "gripper_open_percent": 50.0},
        )
    )
    ctx.ingest(
        ev(
            "vla.finished",
            {"execution_id": "vla_1", "task": "pick cube", "state": "succeeded", "needs_verification": True},
        )
    )
    for i in range(40):
        ctx.ingest(ev("tool.call", {"tool": "get_robot_state", "arguments": {}}))
        ctx.ingest(
            ev("tool.result", {"tool": "get_robot_state", "ok": True, "duration_ms": 1.0, "data_summary": {"rss": i}})
        )
    assert ctx.needs_compaction()
    rec = ctx.compact("test")
    payload = ctx.prompt_payload()
    # 1 objective
    assert payload["objective"] == "Sort the coloured objects"
    # 2 current task
    assert payload["current_task"]["id"] == t1["id"]
    # 3/4 completed & remaining todos
    assert payload["remaining_todos"] and payload["remaining_todos"][0]["id"] == t1["id"]
    todos.complete_task(t1["id"], verified=True, verification_note="seen")
    rec2 = ctx.compact("after-complete")
    assert [t["id"] for t in ctx.prompt_payload()["completed_tasks"]] == [t1["id"]]
    assert [t["id"] for t in ctx.prompt_payload()["remaining_todos"]] == [t2["id"]]
    # 5 observations (bounded, deduped counts)
    obs = payload["important_observations"]
    assert 1 <= len(obs) <= 3 and all(o["kind"] == "perception.result" for o in obs)
    assert any(o.get("count", 1) >= 2 for o in obs)
    # 6 environment state
    assert payload["environment_state"]["robot"]["joints"]["shoulder_lift"] == 45.0
    assert payload["environment_state"]["robot"]
    # 7 tool outputs bounded
    assert len(payload["important_tool_outputs"]) <= 3
    # 8 failures
    fails = payload["failures_and_recoveries"]
    assert any("ik_unreachable" in str(f.get("error", "")) for f in fails)
    # 9 decisions
    assert payload["decisions"][-1]["decision"] == "Use top-down grasp"
    # 10 history digest
    digest = payload["history_digest"]
    assert digest["counts_by_kind"]["tool.call"] >= 40
    assert any("move_to_joints" in a["summary"] for a in digest["key_actions"])
    assert (
        rec["events_compacted"] > 0
        and rec["total_compacted_events"] == rec2["total_compacted_events"] >= rec["events_compacted"]
    )
    # recent events kept bounded
    assert len(payload["recent_events"]) <= 5
    text = ctx.summary_text()
    for heading in (
        "Objective",
        "Current Task",
        "Completed Tasks",
        "Remaining TODOs",
        "Important Observations",
        "Environment State",
        "Important Tool Outputs",
        "Failures and Recoveries",
        "Important Decisions",
        "Execution History Digest",
        "Recent Events",
    ):
        assert heading in text
    assert "Sort the coloured objects" in text


def test_tokens_reduced_by_compaction(env):
    todos, ctx = env
    for i in range(60):
        ctx.ingest(ev("tool.call", {"tool": "get_robot_state", "arguments": {"verbose": "x" * 50}}))
        ctx.ingest(
            ev(
                "tool.result",
                {"tool": "get_robot_state", "ok": True, "duration_ms": 1.0, "data_summary": {"state": "y" * 80}},
            )
        )
    before = ctx.estimated_tokens()
    rec = ctx.compact()
    after = ctx.estimated_tokens()
    assert rec["tokens_after"] <= rec["tokens_before"]
    assert after < before
    # Compaction is repeatable and does not grow unboundedly.
    for _ in range(5):
        ctx.compact()
    assert len(ctx.prompt_payload()["recent_events"]) <= ctx.config.keep_recent_events
    assert len(ctx.compaction_log()) <= 10


def test_empty_compaction_and_maybe_compact(env):
    todos, ctx = env
    rec = ctx.compact("empty")
    assert rec["events_compacted"] == 0 and rec["trigger"] == "empty"
    assert ctx.maybe_compact() is None
    for i in range(25):
        ctx.ingest(ev("tool.call", {"tool": "wait", "arguments": {"seconds": 0}}))
    assert ctx.maybe_compact() is not None
    assert not ctx.needs_compaction()


def test_persistence_and_resume(tmp_path):
    db = tmp_path / "tasks.db"
    t1 = TodoManager(db)
    t1.set_objective("Resume me")
    a = t1.add_task("Step A")
    t1.start_task(a["id"])
    c1 = ContextManager(t1, ContextConfig(max_events_before_compaction=5, keep_recent_events=2))
    for i in range(10):
        c1.ingest(
            ev("tool.result", {"tool": "get_robot_state", "ok": True, "duration_ms": 1.0, "data_summary": {"i": i}})
        )
    c1.ingest(ev("context.decision", {"decision": "Keep going"}))
    rec = c1.compact("manual")
    t1.close()

    t2 = TodoManager(db)
    c2 = ContextManager(t2, ContextConfig())
    state = c2.resume()
    assert state["objective"] == "Resume me"
    assert state["compactions"] == 1
    payload = c2.prompt_payload()
    assert payload["current_task"]["id"] == a["id"]
    assert payload["decisions"][-1]["decision"] == "Keep going"
    assert payload["history_digest"]["counts_by_kind"]["tool.result"] >= 8
    assert c2.compaction_log()[-1]["id"] == rec["id"]
    t2.close()


def test_bounded_lists_with_many_events(env):
    todos, ctx = env
    cfg = ctx.config
    for i in range(500):
        ctx.ingest(ev("context.decision", {"decision": f"d{i}"}))
        ctx.ingest(ev("tool.result", {"tool": "t", "ok": False, "error": {"code": "e", "message": f"m{i}"}}))
    st = ctx.state
    assert len(st.decisions) <= cfg.max_decisions
    assert len(st.failures_and_recoveries) <= cfg.max_failures
    assert len(st.important_tool_outputs) <= cfg.max_tool_outputs
    assert len(st.recent_events) <= max(cfg.keep_recent_events * 4, 100)
