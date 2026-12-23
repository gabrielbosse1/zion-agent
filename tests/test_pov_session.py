"""POV interaction protocol, manual tool execution, observation inspection and replay tests."""

from __future__ import annotations

import json

import pytest

from zion_agent.llm.normalize import normalize_tool_call
from zion_agent.llm.providers import MockLLMProvider
from zion_agent.testing import POVError
from zion_agent.testing.observations import ObservationError


def test_pov_session_uses_production_prompt_tools_and_manual_protocol(mock_app):
    app = mock_app
    app.llm.set_provider(MockLLMProvider([], model="manual-vision-model"))
    session = app.testing.create_session("Inspect the robot and plan a safe action")
    snap = app.testing.snapshot(session.session_id)
    assert snap["status"] == "active" and snap["objective"] == "Inspect the robot and plan a safe action"
    mf = snap["model_facing"]
    insp = snap["inspection_only"]
    # Exact production prompt includes live robot capabilities and task context builders.
    assert "reasoning agent of a robotics harness" in mf["system_prompt"]
    assert "# Current Task Context" in mf["system_prompt"]
    assert "Objective: Inspect the robot and plan a safe action" in mf["messages"][1]["content"]
    names = [t["name"] for t in mf["tools"]]
    assert set(names) == set(app.tool_registry.names())
    assert all("input_schema" in t and "description" in t for t in mf["tools"])
    # The provider-dialect wire schemas are present too.
    assert mf["tools_provider_dialect"] and mf["wire_request"]["dialect"] == "openai"
    # Inspection-only data is clearly separated and labels unavailable provider usage.
    assert insp["context_payload"]["objective"] == "Inspect the robot and plan a safe action"
    assert insp["version"]["prompt_sha256"] and insp["version"]["tools_sha256"]
    assert "not sent to the model" in mf["context"]["note"].lower() or not mf["context"]["reported_usage_available"]
    assert mf["context"]["context_estimated"] is True
    assert mf["context"]["context_estimated_tokens"] > 0
    # No privileged ground-truth section anywhere in model-facing data.
    assert "ground_truth" not in json.dumps(mf)
    assert "context_payload" not in mf

    # Multiple tool calls in one assistant turn, through the real registry.
    out = app.testing.submit_tool_calls(
        session.session_id,
        [
            {"id": "c1", "name": "functions.get_robot_state", "arguments": {}},
            {"id": "c2", "name": "move_to_joints", "arguments": {"positions": {"shoulder_pan": "fast"}}},
            {"id": "c3", "name": "does_not_exist", "arguments": {}},
        ],
    )
    results = out["results"]
    assert [r["ok"] for r in results] == [True, False, False]
    assert results[1]["error"]["code"] == "invalid_arguments"
    assert results[2]["error"]["code"] == "unknown_tool"
    rec = app.testing.get_session_record(session.session_id)
    roles = [m["role"] for m in rec["messages"]]
    assert roles == ["user", "assistant", "tool", "tool", "tool"]
    assistant = rec["messages"][1]
    assert len(assistant["tool_calls"]) == 3
    assert rec["messages"][2]["tool_call_id"] == "c1"
    # Model-facing tool results are sanitized: neutral arm id, no simulator URI.
    raw_tool = json.loads(rec["messages"][2]["content"])
    assert raw_tool["ok"] is True and raw_tool["data"]["robot_id"] == "arm:main"
    assert "sim://" not in rec["messages"][2]["content"]
    assert len(rec["tool_calls"]) == 3
    assert rec["tool_calls"][1]["error"]["code"] == "invalid_arguments"

    # Provider parse error becomes invalid_arguments without bypassing validation.
    bad = app.testing.get_live_session(session.session_id).submit_tool_calls(
        [normalize_tool_call("bad", "move_to_joints", "{not json")]
    )
    assert bad["results"][0]["ok"] is False and bad["results"][0]["error"]["code"] == "invalid_arguments"

    # A normal assistant text response ends the interaction (EOS/final answer).
    end = app.testing.submit_response(session.session_id, {"text": "All inspected; final answer."})
    assert end["status"] == "ended" and end["stop_reason"] == "final_answer"
    assert app.testing.snapshot(session.session_id)["final_text"] == "All inspected; final answer."
    with pytest.raises(POVError) as exc:
        app.testing.execute_tool(session.session_id, "get_robot_state", {})
    assert exc.value.code == "session_not_active"

    # Reset archives the old interaction and starts a fresh active one.
    reset = app.testing.reset_session(session.session_id, "A fresh objective")
    assert reset["status"] == "active" and reset["objective"] == "A fresh objective"
    rec2 = app.testing.get_session_record(session.session_id)
    assert (
        len(rec2["resets"]) == 1
        and rec2["resets"][0]["archive"]["objective"] == "Inspect the robot and plan a safe action"
    )
    assert len(rec2["messages"]) == 1

    # Interrupt stops further execution.
    app.testing.interrupt(session.session_id, "operator_stop")
    assert app.testing.snapshot(session.session_id)["status"] == "interrupted"
    with pytest.raises(POVError):
        app.testing.submit_response(session.session_id, {"text": "late"})


def test_pov_take_over_uses_existing_task_and_sessions_are_isolated(mock_app):
    app = mock_app
    app.call_tool("todo_set_objective", {"objective": "Existing long task"})
    s1 = app.testing.create_session(take_over=True)
    assert s1.objective == "Existing long task" and s1.take_over is True
    s2 = app.testing.create_session("Second independent session")
    assert s1.session_id != s2.session_id
    app.testing.execute_tool(s1.session_id, "get_robot_state", {})
    assert len(app.testing.get_session_record(s1.session_id)["tool_calls"]) == 1
    assert len(app.testing.get_session_record(s2.session_id)["tool_calls"]) == 0
    # Exported session record is reproducible and replayable without acting.
    app.testing.submit_tool_calls(s2.session_id, [{"id": "x", "name": "get_robot_state", "arguments": {}}])
    app.testing.submit_response(s2.session_id, {"text": "done"})
    rep = app.testing.replay(s2.session_id, execute_tools=False)
    assert rep["mode"] == "transcript" and rep["reproducible"] is True
    assert rep["transcript"]["tool_call_count"] == 1
    # Live replay re-executes through the production pipeline and compares results.
    live = app.testing.replay(s2.session_id, execute_tools=True, reset_environment=False)
    assert live["mode"] == "live" and live["reproducible"] is True
    assert live["comparisons"] and live["comparisons"][0]["match"] is True
    assert live["replay_session_id"] != s2.session_id


def test_pov_usage_is_estimated_until_provider_reports_and_autonomous_uses_same_request(mock_app):
    app = mock_app
    provider = MockLLMProvider(
        [
            {
                "tool_calls": [{"id": "c1", "name": "get_robot_state", "arguments": {}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            },
            {"text": "final", "usage": {"prompt_tokens": 40, "completion_tokens": 5, "total_tokens": 45}},
        ],
        model="scripted-model",
        context_window=1000,
    )
    app.llm.set_provider(provider)
    session = app.testing.create_session("Check state")
    req0 = session.model_request()
    assert req0["context"]["context_window"] == 1000
    assert req0["context"]["reported_usage_available"] is False
    assert req0["context"]["context_estimated_tokens"] > 0
    # Drive via provider responses through the same POV session.
    msgs = session.request_llm_messages()
    resp = app.llm.complete(msgs, session.current_tools())
    session.submit_provider_response(resp)
    assert session.usage.available and session.usage.total_tokens == 120
    msgs = session.request_llm_messages()
    resp2 = app.llm.complete(msgs, session.current_tools())
    session.submit_provider_response(resp2)
    final_rec = app.testing.get_session_record(session.session_id)
    assert final_rec["usage"]["available"] is True and final_rec["usage"]["total_tokens"] == 165
    snap = app.testing.snapshot(session.session_id)
    assert snap["model_facing"]["context"]["reported_usage_available"] is True
    assert snap["model_facing"]["context"]["reported_total_tokens"] == 165
    assert len(provider.calls) == 2
    assert any(m["role"] == "tool" for m in provider.calls[1]["messages"])


def test_multimodal_observation_inspection_and_code_policy(sim_app):
    app = sim_app
    app.llm.set_provider(MockLLMProvider([], model="vision-model"))
    session = app.testing.create_session("Inspect the red cube with camera and depth")
    # Camera image (vision-capable provider attaches llm_images to a user message).
    r1 = app.testing.execute_tool(
        session.session_id, "get_image", {"camera": "overhead", "width": 160, "height": 120, "format": "jpeg_base64"}
    )
    assert r1["ok"] is True
    r2 = app.testing.execute_tool(
        session.session_id, "get_depth_map", {"camera": "overhead", "width": 160, "height": 120, "format": "png_base64"}
    )
    assert r2["ok"] is True
    r3 = app.testing.execute_tool(
        session.session_id, "localize_object", {"camera": "overhead", "prompts": ["red cube"], "max_masks": 2}
    )
    assert r3["ok"] is True
    rec = app.testing.get_session_record(session.session_id)
    assert any(m["role"] == "user" and m.get("images") for m in rec["messages"])
    attached = [m for m in rec["messages"] if m.get("images")][0]
    assert attached["images"][0]["base64_length"] > 0
    assert "path" in attached["images"][0]

    obs = app.testing.observations.list(session.session_id, include_raw=False)
    tools = [o["tool"] for o in obs]
    assert "get_image" in tools and "get_depth_map" in tools and "localize_object" in tools
    img_obs = next(o for o in obs if o["tool"] == "get_image")
    assert img_obs["original_image_path"] and img_obs["depth_available"] is False
    original, media, meta = app.testing.observations.asset_bytes(img_obs["observation_id"], "original")
    assert original[:2] == b"\xff\xd8" and media == "image/jpeg"
    # Depth observation exposes real metric metadata and derived preview.
    depth_obs = next(o for o in obs if o["tool"] == "get_depth_map")
    full_depth = app.testing.observations.get(depth_obs["observation_id"])
    assert full_depth["depth"]["available"] is True and full_depth["depth"]["units"] == "metres"
    assert full_depth["depth"]["scale"] == "metric_metres"
    assert full_depth["depth"]["stats"]["valid_fraction"] >= 0
    assert full_depth["depth"]["intrinsics"] and full_depth["depth"]["camera_pose"]
    preview, pmedia, pmeta = app.testing.observations.asset_bytes(depth_obs["observation_id"], "depth")
    assert pmedia == "image/png" and preview[:8] == b"\x89PNG\r\n\x1a\n"
    assert "derived" in pmeta["source"]
    npy, _, _ = app.testing.observations.asset_bytes(depth_obs["observation_id"], "depth_npy")
    assert npy[:6] == b"\x93NUMPY"
    pc = app.testing.observations.pointcloud(depth_obs["observation_id"], max_points=30)
    assert pc["available"] is True and pc["derived"] is True and len(pc["points"]) <= 30
    assert "base / world" in pc["frame"] or "camera" in pc["frame"]
    # Segmentation observation exposes masks individually with metadata and derived composites.
    seg_obs = next(o for o in obs if o["tool"] == "localize_object")
    full_seg = app.testing.observations.get(seg_obs["observation_id"])
    assert full_seg["masks"] and full_seg["original_image_path"] and full_seg["overlay_path"]
    m0 = full_seg["masks"][0]
    assert "score" in m0 and "mask_rle" in m0 and m0["mask_rle_available"] is True
    mask_png, mmedia, mmeta = app.testing.observations.asset_bytes(seg_obs["observation_id"], "mask", mask_index=0)
    assert mmedia == "image/png" and mask_png[:8] == b"\x89PNG\r\n\x1a\n"
    assert mmeta["mask"]["label"] == m0["label"]
    combined, cmedia, cmeta = app.testing.observations.asset_bytes(
        seg_obs["observation_id"], "combined", selected_masks=[0]
    )
    assert cmedia == "image/png" and cmeta["selected_masks"] == [0]
    # Segmentation without saved depth map reports it honestly rather than inventing one.
    assert full_seg["depth"]["available"] is False
    assert "fabricated" in full_seg["depth"]["reason"]
    with pytest.raises(ObservationError):
        app.testing.observations.asset_bytes(seg_obs["observation_id"], "depth")

    # Code-as-policy inspection: complete source, APIs, intermediate tool calls, config trace.
    code = "s = get_robot_state()\nprint('probe')\n{'joints': len(s['joint_positions_deg'])}"
    rp = app.testing.execute_tool(session.session_id, "execute_python", {"code": code, "timeout_s": 10})
    assert rp["ok"] is True
    data = rp["data"]
    assert data["ok"] is True and data["result"] == {"joints": 7}
    assert data["execution_environment"]["allowed_imports"]
    assert "get_robot_state" in data["execution_environment"]["exposed_tools"]
    assert data["tool_exchanges"] and data["tool_exchanges"][0]["name"] == "get_robot_state"
    assert data["tool_exchanges"][0]["result"]["ok"] is True
    assert data["robot_state_before"] and data["robot_state_after"]
    assert any(h["phase"] == "initial" for h in data["script_config_history"])
    snap = app.testing.snapshot(session.session_id)
    policies = snap["inspection_only"]["policies"]
    assert policies and policies[-1]["code"] == code
    assert policies[-1]["result"]["tool_exchanges"][0]["name"] == "get_robot_state"
    # Session export preserves complete multimodal data and can be reloaded.
    exported = app.testing.export_session(session.session_id)
    loaded = app.testing.get_session_record(session.session_id)
    assert exported["messages"] == len(loaded["messages"])
    assert loaded["tool_calls"][-1]["name"] == "execute_python"


def test_sandbox_timeout_and_config_history_are_exposed(mock_app):
    app = mock_app
    session = app.testing.create_session("Run a timed-out policy")
    code = "while True:\n    pass\n"
    # AST allows while True; timeout must terminate and preserve error metadata.
    res = app.testing.execute_tool(session.session_id, "execute_python", {"code": code, "timeout_s": 0.4})
    assert res["ok"] is True  # tool executed; sandbox result reports timeout
    data = res["data"]
    assert data["ok"] is False and data["timed_out"] is True
    assert data["error"]["type"] == "TimeoutError"
    assert data["script_config_history"]
    assert data["execution_environment"]["timeout_s"] == 0.4
