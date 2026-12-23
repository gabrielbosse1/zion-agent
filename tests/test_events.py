import json
import threading

from zion_agent.events import Event, EventBus, EventLogPipeline, EventStore


def test_event_roundtrip():
    e = Event(kind="tool.call", data={"tool": "x", "n": 1}, source="t", session_id="s", id="abc", ts=123.0)
    e2 = Event.from_dict(e.to_dict())
    assert e2.to_dict() == e.to_dict()


def test_bus_publish_subscribe_unsubscribe_and_bounded_history():
    bus = EventBus(maxlen=5)
    got = []
    unsub = bus.subscribe(got.append)
    for i in range(8):
        bus.publish("test.event", {"i": i})
    assert len(got) == 8
    assert [e.data["i"] for e in bus.history()] == [3, 4, 5, 6, 7]
    assert bus.published_count == 8
    unsub()
    bus.publish("test.event", {"i": 99})
    assert len(got) == 8


def test_bus_survives_faulty_subscriber():
    bus = EventBus()

    def bad(_e):
        raise RuntimeError("boom")

    good = []
    bus.subscribe(bad)
    bus.subscribe(good.append)
    bus.publish("k", {"a": 1})
    assert len(good) == 1


def test_bus_thread_safety_counts():
    bus = EventBus(maxlen=10000)
    n_threads, per = 6, 50

    def worker(t):
        for i in range(per):
            bus.publish("t", {"t": t, "i": i})

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert bus.published_count == n_threads * per
    assert len(bus.history()) == n_threads * per


def test_event_store_query_filters(tmp_path):
    store = EventStore(tmp_path / "events.db")
    for i in range(10):
        store.append(
            Event(
                kind="tool.call" if i % 2 == 0 else "robot.command",
                data={"i": i, "text": f"msg-{i}"},
                session_id="s1" if i < 5 else "s2",
            )
        )
    assert store.count() == 10
    assert store.count("tool.call") == 5
    assert store.last_seq() == 10
    assert [r["data"]["i"] for r in store.query(kind="tool.call")] == [0, 2, 4, 6, 8]
    assert [r["data"]["i"] for r in store.query(kind_prefix="robot.")] == [1, 3, 5, 7, 9]
    assert [r["data"]["i"] for r in store.query(session_id="s2", limit=3)] == [5, 6, 7]
    assert [r["data"]["i"] for r in store.query(kind="tool.call", ascending=False, limit=2)] == [8, 6]
    assert [r["data"]["i"] for r in store.query(since_seq=7)] == [7, 8, 9]
    assert [r["data"]["i"] for r in store.query(search="msg-3")] == [3]
    store.close()


def test_event_store_persists_across_reopen(tmp_path):
    path = tmp_path / "events.db"
    s1 = EventStore(path)
    s1.append(Event(kind="a", data={"x": 1}))
    s1.close()
    s2 = EventStore(path)
    assert s2.count() == 1
    assert s2.query()[0]["data"] == {"x": 1}
    s2.close()


def test_pipeline_mirrors_to_store_and_jsonl(tmp_path):
    bus = EventBus()
    store = EventStore(tmp_path / "e.db")
    jsonl = tmp_path / "events.jsonl"
    pipe = EventLogPipeline(bus, store, jsonl, session_id="ses_x")
    pipe.start()
    bus.publish("tool.call", {"tool": "a"})
    bus.publish("tool.result", {"tool": "a", "ok": True})
    pipe.stop()
    bus.publish("after.stop", {})
    assert store.count() == 2
    rows = store.query()
    assert all(r["session_id"] == "ses_x" for r in rows)
    lines = jsonl.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["kind"] == "tool.call"
    store.close()
