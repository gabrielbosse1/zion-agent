"""End-to-end integration tests: the full Stage 1 workflow on the real MuJoCo simulation."""

from __future__ import annotations

import json
from pathlib import Path

from helpers import GroundTruthSegmentationProvider
from zion_agent.app import HarnessApp
from zion_agent.config import AppConfig


def test_full_stage1_workflow_without_llm(sim_app, tmp_data):
    """Objective -> TODO plan -> tools -> Python -> perception -> VLA -> verification -> recording -> export."""
    app = sim_app
    # 1. Objective and persistent plan
    assert app.set_objective("Put the red cube into the green bin").ok
    t1 = app.call_tool("todo_add", {"title": "Locate the red cube and the bin", "verification_required": True}).data
    t2 = app.call_tool(
        "todo_add", {"title": "Move the red cube into the bin", "depends_on": [t1["id"]], "verification_required": True}
    ).data
    assert app.call_tool("todo_start", {"task_id": t1["id"]}).data["status"] == "in_progress"

    # 2. Start dataset recording (stores baseline observations)
    ep = app.start_recording()
    assert ep["status"] == "recording" and app.recorder.is_recording
    assert ep["frame_count"] >= 1  # initial observation was stored automatically

    # 3. Manual tool usage through the unified registry
    assert app.call_tool("move_ready", {}).data["reached"] is True
    assert app.call_tool("set_gripper", {"open_percent": 100}).data["ok"]
    img = app.call_tool("get_image", {"camera": "overhead", "format": "jpeg_base64"})
    assert img.ok and img.data["saved_path"] and img.data["image_base64"]
    assert Path(img.data["saved_path"]).exists()
    depth = app.call_tool("get_depth_map", {"camera": "overhead"})
    assert depth.ok and depth.data["stats"]["median_m"] > 0.2 and Path(depth.data["npy_path"]).exists()
    state = app.call_tool("get_robot_state", {}).data
    assert abs(state["joint_positions_deg"]["shoulder_lift"] - 45.0) < 2.0
    assert state["tcp_pose"] is not None

    # 4. Perception with the explicit fallback provider (clearly labelled, not SAM 3.1)
    app.perception.set_provider("fallback")
    seg = app.segment("overhead", ["red cube", "green bin"])
    assert seg["backend_kind"] == "fallback" and "NOT SAM 3.1" in seg["note"]
    assert seg["spatial_available"] and seg["instance_count"] >= 1
    assert seg["overlay_path"] and Path(seg["overlay_path"]).exists()
    # Every returned instance has valid 3-D centroid in the world frame
    for inst in seg["instances"]:
        sp = inst["spatial"]
        assert sp["valid"] and len(sp["centroid_world_m"]) == 3 and sp["median_depth_m"] > 0.2

    # 5. Sandboxed Python using the *same* tool functions
    py = app.run_python(
        "s0 = get_robot_state()\n"
        "move_to_joints(positions={'shoulder_pan': 12.0}, duration_s=0.3)\n"
        "s1 = get_robot_state()\n"
        "pan = s1['joint_positions_deg']['shoulder_pan']\n"
        "print('pan after move:', round(pan, 2))\n"
        "{'before': round(s0['joint_positions_deg']['shoulder_pan'], 2), 'after': round(pan, 2)}\n"
    )
    assert py.ok and py.data["ok"], py.data
    assert abs(py.data["result"]["after"] - 12.0) < 2.0 and "pan after move" in py.data["stdout"]
    assert "move_to_joints" in py.data["tool_calls"] and "get_robot_state" in py.data["tool_calls"]
    # Sandbox cannot escape
    bad = app.run_python("import os\nos.listdir('.')")
    assert bad.ok and bad.data["ok"] is False and bad.data["error"]["type"] == "SandboxViolation"

    # 6. VLA delegation with the scripted demonstration + an ideal (test-double) semantic segmenter
    app.perception._provider = GroundTruthSegmentationProvider(app.engine, "overhead_rgb")
    app.call_tool("move_ready", {})
    vla = app.call_tool(
        "wam_act", {"task": "pick up the red cube and place it in the green bin", "wait": True, "timeout_s": 60}
    )
    assert (
        vla.ok
        and vla.data["state"] == "succeeded"
        and vla.data["needs_verification"] is True
        and vla.data["verified"] is None
    )
    # 7. Verification using fresh observations (ground truth check + segmentation)
    cube = next(o for o in app.engine.ground_truth_objects() if o["name"] == "red_cube")
    x, y, z = cube["position_m"]
    inside = 0.405 <= x <= 0.535 and 0.135 <= y <= 0.305 and 0.11 <= z <= 0.22
    assert inside, cube
    app.call_tool(
        "todo_complete", {"task_id": t1["id"], "verified": True, "verification_note": "cube and bin localised"}
    )
    app.call_tool("todo_start", {"task_id": t2["id"]})
    app.call_tool(
        "todo_complete",
        {
            "task_id": t2["id"],
            "verified": True,
            "verification_note": f"cube observed inside bin at {[round(v, 3) for v in cube['position_m']]}",
        },
    )
    assert app.todo_manager.counts()["completed"] == 2 and app.todo_manager.counts()["verification_pending"] == 0

    # 8. Failure + recovery recorded in the plan
    tf = app.call_tool("todo_add", {"title": "Attempt unsupported rotation"}).data
    app.call_tool("todo_start", {"task_id": tf["id"]})
    app.call_tool("todo_fail", {"task_id": tf["id"], "error": "joint limit reached"})
    app.call_tool("todo_reopen", {"task_id": tf["id"], "reason": "use allowed range"})
    assert app.todo_manager.get_task(tf["id"])["failure_count"] == 1

    # 9. Context compaction while the task runs
    rec = app.context_manager.compact("test")
    payload = app.context_manager.prompt_payload()
    assert payload["objective"] == "Put the red cube into the green bin"
    assert any(t["id"] == t2["id"] for t in payload["completed_tasks"])
    assert payload["environment_state"].get("robot")
    assert payload["history_digest"]["counts_by_kind"].get("tool.result", 0) > 5
    assert rec["tokens_before"] >= rec["tokens_after"]

    # 10. Stop recording and export datasets
    ep_done = app.stop_recording("completed", {"verified": True, "evidence": "ground truth + segmentation"})
    assert ep_done["status"] == "completed" and ep_done["frame_count"] >= 2 and ep_done["event_count"] > 10
    manifest = app.export_dataset()
    out = Path(manifest["lerobot"]["out_dir"]).parent
    assert Path(manifest["lerobot"]["out_dir"]).exists() and (out / "manifest.json").exists()
    assert manifest["lerobot"]["episodes"] == 1 and manifest["lerobot"]["frames"] >= 2
    assert manifest["tool_use"]["rows"] >= 10
    assert (out / "failures" / "failures.jsonl").read_text().strip()  # the failed TODO/tool events exist
    lib_events = manifest["verification"]["rows"]
    assert lib_events == 1
    failed_todos = [json.loads(l) for l in (out / "planning" / "planning.jsonl").read_text().splitlines()]
    assert any(tr["kind"] == "todo.failed" for tr in failed_todos[0]["todo_transitions"])
    vla_rows = [
        json.loads(l) for l in (out / "vla_demonstrations" / "vla_demonstrations.jsonl").read_text().splitlines()
    ]
    assert len(vla_rows) >= 2 and all({"observation.state", "action", "rgb_path"} <= set(r) for r in vla_rows)

    # 11. Structured event log persisted in SQLite
    assert app.event_store.count("vla.finished") == 1 and app.event_store.count("tool.call") >= 15
    rows = app.event_store.query(kind="vla.finished")
    assert rows[0]["data"]["needs_verification"] is True
    jsonl = (Path(app.data_dir) / "logs" / "events.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(jsonl) >= app.event_store.count() - 2

    # 12. Memory reporting is live and bounded
    mem = app.memory_snapshot()
    assert (
        mem["process_rss_mb"] > 50 and mem["peak_rss_mb"] >= mem["process_rss_mb"] and len(app.monitor.history()) <= 240
    )


def test_restart_preserves_tasks_context_and_episodes(sim_app, tmp_data):
    """Uses the sim_app's data dir, shuts it down, then opens a fresh HarnessApp on the same data."""
    app = sim_app
    data_dir = app.data_dir
    app.set_objective("Resume the sorting task after restart")
    a = app.call_tool("todo_add", {"title": "Pick blue block", "verification_required": True}).data
    b = app.call_tool("todo_add", {"title": "Place blue block", "depends_on": [a["id"]]}).data
    app.call_tool("todo_start", {"task_id": a["id"]})
    app.call_tool("todo_record_failure", {"task_id": a["id"], "error": "gripper slipped once"})
    app.segment("overhead", ["red cube"])  # fallback provider, creates events/observations
    app.context_manager.compact("pre-restart")
    app.start_recording()
    app.call_tool("get_robot_state", {})
    app.stop_recording("completed")
    episodes_before = len(app.recorder.list_episodes())
    app.shutdown()

    cfg = AppConfig()
    cfg.storage.data_dir = str(data_dir)
    cfg.perception.provider = "fallback"
    app2 = HarnessApp(cfg)
    app2.start()
    try:
        assert app2.todo_manager.get_objective() == "Resume the sorting task after restart"
        assert app2.todo_manager.get_task(a["id"])["status"] == "in_progress"
        assert app2.todo_manager.get_task(a["id"])["failure_count"] == 1
        assert [t["id"] for t in app2.todo_manager.blocked_tasks()] == [b["id"]]
        resumed = app2.context_manager.resume()
        assert resumed["objective"] == "Resume the sorting task after restart" and resumed["compactions"] >= 1
        assert app2.context_manager.prompt_payload()["current_task"]["id"] == a["id"]
        assert len(app2.recorder.list_episodes()) == episodes_before
        # Event history from the previous session is still queryable.
        assert app2.event_store.count("app.started") >= 2
        # Completing the task after restart unblocks the dependent task.
        app2.call_tool("todo_complete", {"task_id": a["id"], "verified": False})
        assert app2.todo_manager.next_actionable()[0]["id"] == b["id"]
        assert app2.robot is not None and app2.robot.is_connected  # robot selection persisted in config
    finally:
        app2.shutdown()


def test_unified_robot_selection_switches_between_scenes_hardware_and_mock(sim_app):
    app = sim_app
    robots = app.list_robots()
    ids = [r["robot_id"] for r in robots]
    assert (
        "sim://rebot_b601_rs/pick_place" in ids
        and "sim://rebot_b601_rs/sorting" in ids
        and "mock://rebot_b601_rs" in ids
    )
    # Switch simulation scene through the same selector: cameras follow.
    res = app.select_robot("sim://rebot_b601_rs/sorting")
    assert res["ok"] and app.engine.scene == "sorting"
    assert sorted(c["camera_id"] for c in app.cameras.list_cameras()) == [
        "sim:sorting:overhead_rgb",
        "sim:sorting:wrist_rgb",
    ]
    assert any(o["name"] == "red_cube" for o in app.engine.ground_truth_objects())
    # Removed placeholder/mock/generic-LeRobot robots are refused explicitly (no silent fallback).
    for removed in ("mock://rebot_b601_rs", "sim://so101_approx/pick_place", "hardware://lerobot/so101"):
        res_removed = app.select_robot(removed)
        assert res_removed["ok"] is False and "removed" in res_removed["error"].lower()
    # Back to the real B601 simulation after refused selections.
    assert app.select_robot("sim://rebot_b601_rs/pick_place")["ok"]
    assert app.call_tool("move_to_joints", {"positions": {"shoulder_lift": 20}}).data["ok"]
    assert app.call_tool("move_to_pose", {"x": 0.3, "y": 0.0, "z": 0.3}).ok
    # Hardware without CAN: connection failure is reported, never raises, harness stays usable.
    res3 = app.select_robot("hardware://rebot_b601_rs")
    assert res3["ok"] is False and res3["connected"] is False and res3["error"]
    assert app.robot is not None and not app.robot.is_connected
    assert app.call_tool("todo_list", {}).ok  # non-robot tools still work
    # Unknown/removed simulation model is rejected explicitly.
    res4 = app.select_robot("sim://does-not-exist/pick_place")
    assert res4["ok"] is False and "unknown" in res4["error"].lower()
    # Connector scene is selectable too.
    res5 = app.select_robot("sim://rebot_b601_rs/connector")
    assert res5["ok"] and app.engine.scene == "connector"
    assert any("ethernet" in o["name"] for o in app.engine.ground_truth_objects())


def test_tool_level_python_and_recording_details(sim_app):
    app = sim_app
    # execute_python through the registry emits python.executed
    r = app.call_tool("execute_python", {"code": "print('hi')\n21 * 2"})
    assert r.ok and r.data["ok"] and r.data["result"] == 42 and "hi" in r.data["stdout"]
    kinds = [e.kind for e in app.events.history()]
    assert "python.executed" in kinds
    # wait_until condition satisfied immediately for gripper target
    app.call_tool("set_gripper", {"open_percent": 80})
    w = app.call_tool("wait_until", {"joint": "gripper_open_percent", "operator": "ge", "value": 70, "timeout_s": 1.0})
    assert w.ok and w.data["satisfied"] is True
    w2 = app.call_tool(
        "wait_until", {"joint": "gripper_open_percent", "operator": "lt", "value": 10, "timeout_s": 0.15}
    )
    assert w2.ok and w2.data["satisfied"] is False
    # Emergency stop latches and blocks motion; release restores control.
    es = app.call_tool("emergency_stop", {})
    assert es.ok and es.data["estop_latched"] is True
    blocked = app.call_tool("move_to_joints", {"positions": {"shoulder_pan": 10}})
    assert not blocked.ok and blocked.error["code"] == "estop_latched"
    assert app.robot.health_check().ok is False
    assert app.call_tool("release_emergency_stop", {}).data["estop_latched"] is False
    assert app.call_tool("move_to_joints", {"positions": {"shoulder_pan": 10}, "duration_s": 0.3}).ok
    # move_relative within table safety
    rel = app.call_tool("move_relative", {"dx": 0.0, "dy": 0.0, "dz": -0.5})
    assert not rel.ok and rel.error["code"] == "invalid_arguments"
    # Recording: captures go into the active episode; frames referenced on disk.
    app.call_tool("reset_simulation", {})
    ep = app.start_recording("Record details")
    app.call_tool("get_image", {"camera": "overhead"})
    app.segment("overhead", ["red cube"], save_overlay=False)
    app.record_observation("wrist", depth=True)
    done = app.stop_recording("completed")
    assert (
        done["frame_count"] >= 4
    )  # initial overhead (+wrist if depth on), camera image, segment source, wrist observation
    frames = app.recorder.get_frames(ep["id"])
    assert all((Path(app.data_dir) / f["rgb_path"]).exists() for f in frames if f["rgb_path"])
    assert any(f["depth_path"] for f in frames)
    # Deleting episodes & listing
    assert len(app.recorder.list_episodes()) == 1
    assert app.recorder.delete_episode(ep["id"]) is True
    assert app.recorder.list_episodes() == []


def test_mode_switching_and_config_replacement(sim_app, tmp_data):
    app = sim_app
    assert app.config.mode == "lightweight"
    r = app.set_mode("normal")
    assert r["mode"] == "normal" and app.config.camera_settings("sim:pick_place:overhead_rgb")["width"] == 640
    meta = app.cameras.get_meta("overhead")
    assert meta["configured"]["width"] == 640
    # Tools are identical across modes.
    tools_light = set(app.tool_registry.names())
    app.set_mode("remote")
    assert set(app.tool_registry.names()) == tools_light
    # replace_config applies an edited copy, rebuilds providers and saves YAML.
    new_cfg = app.config.copy()
    new_cfg.mode = "lightweight"
    new_cfg.perception.provider = "mock"
    new_cfg.recording.jpeg_quality = 70
    out = app.replace_config(new_cfg, save=True)
    assert out["ok"] and Path(out["saved_to"]).exists()
    assert app.perception.provider_name == "mock" and app.config.recording.jpeg_quality == 70
    reloaded = AppConfig.from_dict(__import__("yaml").safe_load(Path(out["saved_to"]).read_text()))
    assert reloaded.perception.provider == "mock" and reloaded.mode == "lightweight"


def test_voice_events_and_optional_llm_status_in_app(sim_app):
    app = sim_app
    r = app.voice.process_transcript("Dummy, move to the ready pose")
    assert r["wake"] is True and r["command"] == "move to the ready pose"
    assert any(e.kind == "voice.command_received" for e in app.events.history())
    st = app.llm.status()
    assert st["connected"] is False and st["tokens"]["available"] is False and "Unavailable" in st["tokens"]["note"]
    vst = app.voice.status()
    assert "wake_word" in vst and vst["wake_word"] == "Dum-E" and isinstance(vst["reason"], str)
