import pytest

from zion_agent.todo import TodoError, TodoManager


@pytest.fixture
def todos(tmp_path):
    mgr = TodoManager(tmp_path / "tasks.db")
    yield mgr
    mgr.close()


def test_add_get_update(todos):
    t = todos.add_task("Pick cube", description="red one", priority=2, verification_required=True)
    assert t["status"] == "pending" and t["verification_status"] == "unverified"
    assert todos.get_task(t["id"])["title"] == "Pick cube"
    u = todos.update_task(t["id"], title="Pick red cube", priority=5, description="updated", verification_note="note")
    assert u["title"] == "Pick red cube" and u["priority"] == 5 and u["verification_note"] == "note"
    with pytest.raises(TodoError) as exc:
        todos.update_task(t["id"], status="completed")
    assert exc.value.code == "invalid"
    with pytest.raises(TodoError):
        todos.update_task(t["id"], title="   ")
    with pytest.raises(TodoError):
        todos.add_task("   ")


def test_subtasks_and_tree(todos):
    parent = todos.add_task("Assemble")
    c1 = todos.add_subtask(parent["id"], "Attach wing")
    c2 = todos.add_subtask(parent["id"], "Attach wheel")
    tree = todos.tree()
    assert len(tree) == 1 and [c["id"] for c in tree[0]["children"]] == [c1["id"], c2["id"]]
    # Cycle protection.
    with pytest.raises(TodoError) as exc:
        todos.update_task(parent["id"], parent_id=c1["id"])
    assert exc.value.code == "cycle"


def test_dependencies_block_start_and_complete(todos):
    a = todos.add_task("A")
    b = todos.add_task("B", depends_on=[a["id"]])
    assert [t["id"] for t in todos.next_actionable()] == [a["id"]]
    assert [t["id"] for t in todos.blocked_tasks()] == [b["id"]]
    with pytest.raises(TodoError) as exc:
        todos.start_task(b["id"])
    assert exc.value.code == "dependency_not_met"
    todos.complete_task(a["id"], verified=True)
    assert [t["id"] for t in todos.next_actionable()] == [b["id"]]
    assert todos.blocked_tasks() == []
    # force bypass
    c = todos.add_task("C", depends_on=[a["id"]])
    d = todos.add_task("D")
    todos.complete_task(c["id"], force=True)
    assert todos.get_task(c["id"])["status"] == "completed"
    with pytest.raises(TodoError):
        todos.add_task("E", depends_on=["missing"])


def test_completion_verification_semantics(todos):
    plain = todos.add_task("Plain")
    done = todos.complete_task(plain["id"])
    assert done["status"] == "completed" and done["verification_status"] == "not_required"
    ver = todos.add_task("Verified", verification_required=True)
    todos.start_task(ver["id"])
    c1 = todos.complete_task(ver["id"])  # not verified
    assert c1["verification_status"] == "unverified"
    assert todos.counts()["verification_pending"] == 1
    todos.verify_task(ver["id"], False, "object not in bin")
    assert todos.get_task(ver["id"])["verification_status"] == "failed"
    todos.reopen_task(ver["id"], "retry")
    assert todos.get_task(ver["id"])["status"] == "pending"
    todos.start_task(ver["id"])
    c2 = todos.complete_task(ver["id"], verified=True, verification_note="seen in bin")
    assert c2["verification_status"] == "verified" and c2["verification_note"] == "seen in bin"
    assert todos.counts()["verification_pending"] == 0


def test_failure_recording_and_reopen(todos):
    t = todos.add_task("Grasp")
    todos.start_task(t["id"])
    f = todos.fail_task(t["id"], "gripper missed")
    assert f["status"] == "failed" and f["failure_count"] == 1 and f["last_error"] == "gripper missed"
    r = todos.record_failure(t["id"], "retry attempt")
    assert r["failure_count"] == 2 and r["status"] == "failed"
    r2 = todos.record_failure(t["id"], "non fatal")
    assert r2["failure_count"] == 3 and r2["last_error"] == "non fatal"
    ro = todos.reopen_task(t["id"], "try again")
    assert ro["status"] == "pending" and ro["failure_count"] == 3 and "reopened" in ro["last_error"]
    with pytest.raises(TodoError):
        todos.start_task("nope")


def test_reorder_and_move(todos):
    a, b, c = (todos.add_task(n) for n in "ABC")
    todos.reorder(c["id"], before_id=a["id"])
    assert [t["title"] for t in todos.list_tasks()] == ["C", "A", "B"]
    todos.reorder(c["id"], after_id=b["id"])
    assert [t["title"] for t in todos.list_tasks()] == ["A", "B", "C"]
    todos.move(c["id"], "up")
    assert [t["title"] for t in todos.list_tasks()] == ["A", "C", "B"]
    todos.move(a["id"], "up")  # already first: no-op
    assert [t["title"] for t in todos.list_tasks()] == ["A", "C", "B"]
    with pytest.raises(TodoError):
        todos.reorder(a["id"], before_id=b["id"], after_id=c["id"])
    with pytest.raises(TodoError):
        todos.reorder(a["id"], before_id=a["id"])


def test_delete_rules_and_dependency_cleanup(todos):
    a = todos.add_task("A")
    b = todos.add_subtask(a["id"], "B")
    c = todos.add_task("C", depends_on=[b["id"]])
    with pytest.raises(TodoError):
        todos.delete_task(a["id"])
    res = todos.delete_task(a["id"], recursive=True)
    assert set(res["deleted"]) == {a["id"], b["id"]}
    assert todos.get_task(c["id"])["depends_on"] == []
    assert todos.list_tasks(status=None, parent_id=None)[0]["id"] == c["id"]


def test_render_text_and_snapshot(todos):
    todos.set_objective("Sort objects")
    a = todos.add_task("Pick", verification_required=True, depends_on=[])
    b = todos.add_task("Place", depends_on=[a["id"]])
    todos.start_task(a["id"])
    text = todos.render_text()
    assert "[~]" in text and a["id"] in text and "needs verification" in text and "deps=" in text
    snap = todos.snapshot()
    assert snap["objective"] == "Sort objects"
    assert snap["next_actionable"] == [a["id"]]
    assert snap["counts"]["total"] == 2


def test_persistence_across_reopen(tmp_path):
    path = tmp_path / "tasks.db"
    m1 = TodoManager(path)
    m1.set_objective("Long task")
    a = m1.add_task("Step 1", verification_required=True)
    b = m1.add_task("Step 2", depends_on=[a["id"]], priority=3)
    m1.start_task(a["id"])
    m1.record_failure(a["id"], "temporary error")
    m1.set_state("custom", {"k": [1, 2, 3]})
    m1.close()
    m2 = TodoManager(path)
    assert m2.get_objective() == "Long task"
    assert m2.get_task(a["id"])["status"] == "in_progress"
    assert m2.get_task(b["id"])["depends_on"] == [a["id"]]
    assert m2.get_task(a["id"])["failure_count"] == 1
    assert m2.get_state("custom") == {"k": [1, 2, 3]}
    assert m2.get_state("missing", "d") == "d"
    m2.complete_task(a["id"], verified=True, verification_note="ok")
    m2.close()
    m3 = TodoManager(path)
    assert m3.get_task(a["id"])["verification_status"] == "verified"
    assert m3.next_actionable()[0]["id"] == b["id"]
    m3.close()


def test_on_change_callback(todos):
    events = []
    mgr = TodoManager(todos.db_path, on_change=lambda action, task: events.append((action, task.get("id"))))
    t = mgr.add_task("X")
    mgr.start_task(t["id"])
    mgr.complete_task(t["id"])
    assert [e[0] for e in events] == ["added", "started", "completed"]
    mgr.close()
