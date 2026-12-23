import json

import numpy as np
import pytest

from zion_agent.config import RecordingConfig
from zion_agent.dataset import DatasetRecorder
from zion_agent.events import Event, EventBus


@pytest.fixture
def rec(tmp_path):
    bus = EventBus()
    r = DatasetRecorder(
        tmp_path / "dataset.db",
        tmp_path,
        RecordingConfig(record_frames=True, record_depth=True, jpeg_quality=80),
        event_bus=bus,
    )
    yield r, bus, tmp_path
    r.close()


def rgb_frame(v=120):
    return np.full((24, 32, 3), v, dtype=np.uint8)


def depth_frame():
    return np.full((24, 32), 0.5, dtype=np.float32)


def test_no_active_episode_ignores_events_and_frames(rec):
    r, bus, _ = rec
    assert r.is_recording is False
    bus.publish("tool.call", {"tool": "x"})
    assert r.record_frame("cam", rgb=rgb_frame()) is None
    assert r.record_observation("cam", None) is None
    assert r.list_episodes() == []


def test_episode_records_events_frames_and_disk_files(rec):
    r, bus, root = rec
    ep = r.start_episode("Pick red cube", robot_id="sim://x", metadata={"mode": "lightweight"}, tags=["test"])
    assert r.is_recording and r.active_episode_id == ep
    bus.publish(Event(kind="tool.call", data={"tool": "get_robot_state"}))
    bus.publish(Event(kind="tool.result", data={"tool": "get_robot_state", "ok": False}))
    out = r.record_frame(
        "sim:pick:overhead_rgb",
        rgb=rgb_frame(200),
        depth=depth_frame(),
        robot_state={"joint_positions_deg": {"a": 1.0}},
        meta={"k": "v"},
    )
    assert out["rgb_path"] and out["depth_path"]
    rgb_file = root / out["rgb_path"]
    dep_file = root / out["depth_path"]
    assert rgb_file.exists() and dep_file.exists()
    loaded_depth = np.load(dep_file)
    assert loaded_depth.dtype == np.float16 and loaded_depth.shape == (24, 32)
    ep_rec = r.get_episode(ep)
    assert ep_rec["event_count"] == 2 and ep_rec["frame_count"] == 1
    assert ep_rec["metadata"] == {"mode": "lightweight"}
    end = r.end_episode("failed", {"verified": False, "note": "missed"})
    assert end["status"] == "failed" and end["verification"]["note"] == "missed"
    assert r.is_recording is False
    assert r.start_episode("unused") and r.end_episode("truncated")


def test_frame_every_n_and_flags(rec):
    r, _, _ = rec
    r.config.record_frames_every_n = 3
    r.config.record_depth = False
    r.start_episode("obj")
    got = []
    for i in range(7):
        got.append(r.record_frame("cam", rgb=rgb_frame(i), depth=depth_frame()))
    assert [g is not None for g in got] == [True, False, False, True, False, False, True]
    # depth disabled in config, and explicit override works
    assert all(g["depth_path"] is None for g in got if g)
    r.config.record_depth = True
    g = r.record_frame("cam2", rgb=None, depth=depth_frame(), record_rgb=False)
    assert g["rgb_path"] is None and g["depth_path"] is not None


def test_failures_are_kept_and_status_truncated_on_new_episode(rec):
    r, bus, _ = rec
    ep1 = r.start_episode("first")
    bus.publish(
        Event(kind="vla.failed", data={"execution_id": "v1", "task": "t", "error": {"code": "x", "message": "boom"}})
    )
    ep2 = r.start_episode("second")
    e1 = r.get_episode(ep1)
    assert e1["status"] == "truncated" and e1["event_count"] == 1
    assert r.active_episode_id == ep2


def test_queries_and_delete(rec):
    r, bus, root = rec
    ep = r.start_episode("Delete me")
    r.record_frame("cam", rgb=rgb_frame())
    r.end_episode("completed")
    assert (root / "episodes" / ep).exists()
    assert r.delete_episode(ep) is True
    assert r.get_episode(ep) is None and not (root / "episodes" / ep).exists()
    ep2 = r.start_episode("active")
    with pytest.raises(ValueError):
        r.delete_episode(ep2)
    r.end_episode()


def _make_two_episodes(tmp_path):
    bus = EventBus()
    r = DatasetRecorder(
        tmp_path / "dataset.db", tmp_path, RecordingConfig(record_frames=True, record_depth=True), event_bus=bus
    )
    for idx, objective in enumerate(["Pick red cube", "Sort blocks"]):
        r.start_episode(objective, robot_id="sim://rebot_b601_rs/pick_place")
        bus.publish(Event(kind="todo.added", data={"action": "added", "task": {"id": "t1", "title": "Pick"}}))
        for step in range(3):
            state = {
                "joint_positions_deg": {
                    j: float(step * 5 + k)
                    for k, j in enumerate(
                        [
                            "shoulder_pan",
                            "shoulder_lift",
                            "elbow_flex",
                            "wrist_flex",
                            "wrist_yaw",
                            "wrist_roll",
                            "gripper",
                        ]
                    )
                }
            }
            r.record_frame("sim:pick:overhead_rgb", rgb=rgb_frame(50 + step), depth=depth_frame(), robot_state=state)
            bus.publish(
                Event(
                    kind="tool.call",
                    data={
                        "tool": "move_to_joints",
                        "arguments": {"positions": {"shoulder_lift": step * 5}},
                        "origin": "llm",
                    },
                )
            )
            bus.publish(
                Event(
                    kind="tool.result",
                    data={
                        "tool": "move_to_joints",
                        "ok": step != 1,
                        "error": None if step != 1 else {"code": "x", "message": "fail"},
                    },
                )
            )
            bus.publish(Event(kind="tool.call", data={"tool": "move_ready", "arguments": {}, "origin": "ui"}))
            bus.publish(Event(kind="tool.result", data={"tool": "move_ready", "ok": True, "error": None}))
            bus.publish(
                Event(
                    kind="robot.command",
                    data={
                        "tool": "move_ready",
                        "targets_deg": {
                            j: float(step * 5 + k + 2)
                            for k, j in enumerate(
                                [
                                    "shoulder_pan",
                                    "shoulder_lift",
                                    "elbow_flex",
                                    "wrist_flex",
                                    "wrist_yaw",
                                    "wrist_roll",
                                    "gripper",
                                ]
                            )
                        },
                    },
                )
            )
        r.end_episode("failed" if idx == 0 else "completed", {"verified": idx == 1, "note": "n"})
    return r


def test_export_lerobot_layout(tmp_path):
    r = _make_two_episodes(tmp_path)
    out = tmp_path / "export" / "lerobot"
    man = r.export_lerobot(out)
    assert man["episodes"] == 2 and man["frames"] == 6
    assert man["validated_with_lerobot_loader"] is False
    info = json.loads((out / "meta" / "info.json").read_text())
    assert info["total_episodes"] == 2 and info["total_frames"] == 6 and info["total_tasks"] == 2
    tasks = [json.loads(l) for l in (out / "meta" / "tasks.jsonl").read_text().splitlines()]
    assert [t["task"] for t in tasks] == ["Pick red cube", "Sort blocks"]
    eps = [json.loads(l) for l in (out / "meta" / "episodes.jsonl").read_text().splitlines()]
    assert [e["length"] for e in eps] == [3, 3]
    rows = [json.loads(l) for l in (out / "data" / "chunk-000" / "episode_000000.jsonl").read_text().splitlines()]
    assert len(rows) == 3
    assert len(rows[0]["observation.state"]) == 7 and len(rows[0]["action"]) == 7
    assert rows[0]["action"] != rows[0]["observation.state"]  # next command used as action
    assert rows[0]["rgb_path"] and rows[0]["done"] is False and rows[2]["done"] is True
    assert (out / "README_EXPORT.md").exists()
    r.close()


def test_export_derived_datasets(tmp_path):
    r = _make_two_episodes(tmp_path)
    out = tmp_path / "export"
    man = r.export_all(out)
    assert set(man) >= {"lerobot", "vla_demonstrations", "tool_use", "planning", "verification", "failures"}
    vla_rows = [
        json.loads(l) for l in (out / "vla_demonstrations" / "vla_demonstrations.jsonl").read_text().splitlines()
    ]
    assert len(vla_rows) == 6
    assert {"observation.state", "action", "rgb_path", "objective", "outcome"} <= set(vla_rows[0])
    tool_rows = [json.loads(l) for l in (out / "tool_use" / "tool_use.jsonl").read_text().splitlines()]
    assert len(tool_rows) == 12
    assert tool_rows[2]["ok"] is False and tool_rows[2]["error"]["message"] == "fail"
    plan_rows = [json.loads(l) for l in (out / "planning" / "planning.jsonl").read_text().splitlines()]
    assert len(plan_rows) == 2 and len(plan_rows[0]["todo_transitions"]) == 1
    ver_rows = [json.loads(l) for l in (out / "verification" / "verification.jsonl").read_text().splitlines()]
    assert [v["verification"]["verified"] for v in ver_rows] == [False, True]
    fail_rows = [json.loads(l) for l in (out / "failures" / "failures.jsonl").read_text().splitlines()]
    assert len(fail_rows) == 2  # one failed move_to_joints per episode
    assert (out / "manifest.json").exists()
    r.close()


def test_context_manager_closes_active_episode(tmp_path):
    r = DatasetRecorder(tmp_path / "d.db", tmp_path, RecordingConfig())
    r.start_episode("x")
    r.close()
    r2 = DatasetRecorder(tmp_path / "d.db", tmp_path, RecordingConfig())
    eps = r2.list_episodes()
    assert eps[0]["status"] == "truncated"
    r2.close()


def _exported_rows(r, out):
    r.export_all(out)
    lerobot = out / "lerobot"
    rows = [json.loads(l) for l in (lerobot / "data" / "chunk-000" / "episode_000000.jsonl").read_text().splitlines()]
    return rows, json.loads((lerobot / "meta" / "info.json").read_text())


def test_actions_follow_the_motion_after_each_observation(rec):
    """Only joint moves report joint targets; the others must not borrow the target of a later move."""
    r, bus, root = rec
    r.start_episode("Move", robot_id="sim://arm/scene")

    def look(ts, pan, grip):
        state = {"ts": ts, "joint_positions_deg": {"gripper": grip, "shoulder_pan": pan}}
        for camera in ("overhead", "wrist"):
            r.record_frame(camera, rgb=rgb_frame(), ts=ts, robot_state=state)

    def command(ts, robot_id="sim://arm/scene", **targets):
        data = {"tool": "t", "robot_id": robot_id, **({"targets_deg": targets} if targets else {})}
        bus.publish(Event(kind="robot.command", ts=ts, data=data))

    look(100.0, 0.0, 0.0)
    command(100.2)  # a gripper move, without joint targets
    look(100.3, 0.0, 50.0)
    command(100.4, robot_id="sim://arm/scene#left", shoulder_pan=-90.0)  # another arm
    command(100.5, shoulder_pan=30.0)
    look(100.6, 29.9, 50.0)  # nothing follows
    r.record_frame("overhead", rgb=rgb_frame(), ts=100.7)  # no joint state
    r.end_episode()

    rows, info = _exported_rows(r, root / "out")
    assert info["features"]["action"] == {"dtype": "float32", "shape": [2], "names": ["shoulder_pan", "gripper"]}
    assert info["robot_type"] == "arm"
    assert [(x["action_source"], x["action"]) for x in rows[::2]] == [
        ("next_state", [0.0, 50.0]),
        ("next_command", [30.0, 50.0]),
        ("state_hold", [29.9, 50.0]),
    ]
    assert [x["action"] for x in rows[1::2]] == [x["action"] for x in rows[::2]]
    assert [x["frame_index"] for x in rows] == list(range(6)) == [x["index"] for x in rows]
    assert [x["done"] for x in rows] == [False] * 5 + [True]


def test_tool_results_belong_to_their_own_call(rec):
    r, bus, root = rec
    r.start_episode("Nested")
    for kind, tool in (
        ("call", "execute_python"),
        ("call", "get_image"),
        ("result", "get_image"),
        ("result", "no_such_tool"),
        ("result", "execute_python"),
    ):
        bus.publish(Event(kind=f"tool.{kind}", data={"tool": tool, "ok": tool != "no_such_tool", "data_summary": tool}))
    r.end_episode()
    r.export_tool_use(root / "out")
    rows = [json.loads(l) for l in (root / "out" / "tool_use.jsonl").read_text().splitlines()]
    assert [(x["tool"], x["result"], x["ok"]) for x in rows] == [
        ("execute_python", "execute_python", True),
        ("get_image", "get_image", True),
        ("no_such_tool", "no_such_tool", False),
    ]
