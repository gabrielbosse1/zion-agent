"""Tests for saved code-as-policy scripts, ask_model in the sandbox, force-aware grasps,
annotated vision images for the model and multimodal message encoding."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
import pytest

from helpers import GroundTruthSegmentationProvider
from zion_agent.llm import LLMMessage
from zion_agent.llm.providers import AnthropicProvider, MockLLMProvider, OpenAICompatibleProvider
from zion_agent.sandbox import PythonSandbox
from zion_agent.script_library import ScriptLibrary, ScriptLibraryError
from zion_agent.tools import Services, ToolContext, ToolRegistry

# --------------------------------------------------------------------------- #
# Script library
# --------------------------------------------------------------------------- #


def test_script_library_save_list_get_overwrite_delete(tmp_path):
    lib = ScriptLibrary(tmp_path)
    code = "s = get_robot_state()\nresult = s['gripper_open_percent']\n"
    meta = lib.save("pick_and_check", code, folder="grasping", description="Reads gripper", tags=["pick"])
    assert meta["folder"] == "grasping" and meta["name"] == "pick_and_check" and meta["version"] == 1
    assert Path(meta["path"]).exists() and meta["path"].endswith("scripts/grasping/pick_and_check.py")
    with pytest.raises(ScriptLibraryError) as exc:
        lib.save("pick_and_check", code, folder="grasping")
    assert exc.value.code == "already_exists"
    meta2 = lib.save("pick_and_check", code + "# v2\n", folder="grasping", overwrite=True)
    assert meta2["version"] == 2
    listing = lib.list()
    assert listing["count"] == 1 and listing["folders"] == {"grasping": 1}
    assert lib.list(folder="cables")["count"] == 0
    got = lib.get("pick_and_check")
    assert got["code"].endswith("# v2\n") and got["description"] == "Reads gripper"
    # Names are unique per folder; ambiguous lookup without folder is rejected.
    lib.save("pick_and_check", "1 + 1", folder="sorting")
    with pytest.raises(ScriptLibraryError) as exc2:
        lib.get("pick_and_check")
    assert exc2.value.code == "ambiguous"
    assert lib.get("pick_and_check", folder="sorting")["folder"] == "sorting"
    # Validation: identifiers and sandbox-safe code only.
    for bad in ("../escape", "bad name", ""):
        with pytest.raises(ScriptLibraryError) as e:
            lib.save(bad, "1", folder="general")
        assert e.value.code == "invalid_arguments"
    with pytest.raises(ScriptLibraryError) as e_folder:
        lib.save("valid_name", "1", folder="../escape")
    assert e_folder.value.code == "invalid_arguments"
    with pytest.raises(ScriptLibraryError) as e3:
        lib.save("evil", "import os\nos.listdir('.')", folder="general")
    assert e3.value.code == "invalid_code"
    assert lib.delete("pick_and_check", folder="grasping")["name"] == "pick_and_check"
    assert lib.list()["folders"] == {"sorting": 1}


def test_script_tools_save_list_get_run_delete_through_app(mock_app):
    app = mock_app
    code = "state = get_robot_state()\nans = state['gripper_open_percent']\nprint('script ran', ans)\nans\n"
    saved = app.call_tool(
        "save_script", {"name": "read_gripper", "folder": "diagnostics", "description": "Reads opening", "code": code}
    )
    assert saved.ok and saved.data["version"] == 1 and saved.data["folder"] == "diagnostics"
    assert Path(saved.data["path"]).exists()
    listed = app.call_tool("list_scripts", {})
    assert listed.ok and any(
        s["name"] == "read_gripper" and s["folder"] == "diagnostics" for s in listed.data["scripts"]
    )
    got = app.call_tool("get_script", {"name": "read_gripper"})
    assert got.ok and got.data["code"] == code
    app.call_tool("set_gripper", {"open_percent": 100})
    ran = app.call_tool("run_script", {"name": "read_gripper"})
    assert ran.ok and ran.data["ok"] and ran.data["result"] == 100.0
    assert ran.data["script"] == {"folder": "diagnostics", "name": "read_gripper", "version": 1}
    assert "script ran" in ran.data["stdout"]
    # Duplicate save requires overwrite; deleting removes it.
    dup = app.call_tool("save_script", {"name": "read_gripper", "folder": "diagnostics", "code": code})
    assert not dup.ok and dup.error["code"] == "already_exists"
    upd = app.call_tool(
        "save_script", {"name": "read_gripper", "folder": "diagnostics", "code": code, "overwrite": True}
    )
    assert upd.ok and upd.data["version"] == 2
    dele = app.call_tool("delete_script", {"name": "read_gripper"})
    assert dele.ok and dele.data["deleted"] is True
    missing = app.call_tool("run_script", {"name": "read_gripper"})
    assert not missing.ok and missing.error["code"] == "not_found"
    # Code-category tools are not callable from inside the sandbox.
    blocked = app.call_tool("execute_python", {"code": "save_script(name='x', code='1')"})
    assert blocked.ok and blocked.data["ok"] is False and blocked.data["error"]["type"] == "NameError"
    kinds = [e.kind for e in app.events.history()]
    assert "script.saved" in kinds and "script.deleted" in kinds


# --------------------------------------------------------------------------- #
# ask_model inside code-as-policy
# --------------------------------------------------------------------------- #


def test_sandbox_ask_model_success_error_and_deadline():
    reg = ToolRegistry()
    seen = {}

    def handler(question, schema, context):
        seen.update({"question": question, "schema": schema, "context": context})
        return {"firm": True, "reason": "force held"}

    sb = PythonSandbox(reg, ask_model_handler=handler)
    r = sb.run(
        "a = ask_model('Is the grip firm?', schema={'type': 'object', 'properties': {'firm': {'type': 'boolean'}}}, context={'force_n': 4.2})\na",
        ToolContext(Services()),
        timeout_s=5.0,
    )
    assert r.ok and r.result == {"firm": True, "reason": "force held"}
    assert seen["question"] == "Is the grip firm?" and seen["context"] == {"force_n": 4.2}
    assert r.model_queries and r.model_queries[0]["ok"] and r.model_queries[0]["schema_keys"] == ["firm"]

    def failing(question, schema, context):
        from zion_agent.llm.base import LLMError

        raise LLMError("not_configured", "no provider")

    sb2 = PythonSandbox(reg, ask_model_handler=failing)
    r2 = sb2.run("ask_model('q')", ToolContext(Services()), timeout_s=5.0)
    assert not r2.ok and "ask_model failed [not_configured]" in r2.error["message"]
    r3 = sb2.run(
        "try:\n    ask_model('q')\nexcept Exception as e:\n    msg = str(e)\nmsg",
        ToolContext(Services()),
        timeout_s=5.0,
    )
    assert r3.ok and "no provider" in r3.result

    sb3 = PythonSandbox(reg)  # no handler configured
    r4 = sb3.run("ask_model('q')", ToolContext(Services()), timeout_s=5.0)
    assert not r4.ok and "not_configured" in r4.error["message"]


def test_ask_model_from_policy_uses_configured_llm_with_schema_and_retry(mock_app):
    app = mock_app
    schema = {
        "type": "object",
        "properties": {"firm": {"type": "boolean"}, "reason": {"type": "string"}},
        "required": ["firm", "reason"],
        "additionalProperties": False,
    }
    provider = MockLLMProvider(
        [
            "not json at all",  # first answer invalid -> retry once
            '```json\n{"firm": true, "reason": "object lifted with gripper"}\n```',
        ]
    )
    app.llm.set_provider(provider)
    code = (
        "ans = ask_model('Is the grip firm? Reply JSON.', schema="
        + repr(schema)
        + ", context={'contact_force_n': 5.0, 'opening_percent': 45.0})\n"
        "ans\n"
    )
    res = app.call_tool("execute_python", {"code": code, "timeout_s": 10})
    assert res.ok and res.data["ok"], res.data
    assert res.data["result"] == {"firm": True, "reason": "object lifted with gripper"}
    assert len(provider.calls) == 2
    first = provider.calls[0]["messages"]
    assert first[0]["role"] == "system" and "JSON" in first[0]["content"]
    assert "Is the grip firm?" in first[1]["content"] and "5.0" in first[1]["content"]
    assert provider.calls[0]["response_format"]["type"] == "json_schema"
    assert provider.calls[0]["response_format"]["json_schema"]["schema"] == schema
    assert any(e.kind == "python.ask_model" and e.data["answer"]["firm"] is True for e in app.events.history())

    # No schema: answer must still be a JSON object; no provider -> clean sandbox error.
    app.llm.set_provider(MockLLMProvider(['{"port_id": "eth1", "confidence": 0.82}']))
    r2 = app.call_tool("execute_python", {"code": "ask_model('Which port should I plug into?')", "timeout_s": 10})
    assert r2.ok and r2.data["result"] == {"port_id": "eth1", "confidence": 0.82}
    app.llm.set_provider(None)
    r3 = app.call_tool("execute_python", {"code": "ask_model('Is the grip firm?')", "timeout_s": 10})
    assert r3.ok and not r3.data["ok"] and "not_configured" in r3.data["error"]["message"]


# --------------------------------------------------------------------------- #
# Force-feedback grasping and look-before-confirming in the real simulation
# --------------------------------------------------------------------------- #


def test_force_feedback_grasp_predict_look_confirm_and_negative_cases(sim_app):
    app = sim_app
    cube = next(o for o in app.engine.ground_truth_objects() if o["name"] == "red_cube")
    x, y, z = cube["position_m"]
    app.perception._provider = GroundTruthSegmentationProvider(app.engine)

    loc = app.call_tool("localize_object", {"camera": "overhead", "prompts": ["red cube"], "save_overlay": True})
    assert loc.ok and loc.data["instance_count"] >= 1
    inst = loc.data["instances"][0]
    sug = inst["grasp_suggestion"]
    assert sug["expected_width_m"] and sug["grasp_point_world_m"]
    assert sug["candidate_orientations"][0]["approach_pitch_deg"] == 135.0
    assert loc.data["llm_images"] and Path(loc.data["llm_images"][0]["path"]).exists()

    # Predict ("expected_width_m" from localize_object), position, close using force feedback.
    app.call_tool("set_gripper", {"open_percent": 100})
    mv = app.call_tool(
        "move_to_pose",
        {"x": x, "y": y, "z": z + 0.003, "approach_pitch_deg": 135.0, "approach_yaw_deg": 0.0, "duration_s": 0.5},
    )
    assert mv.ok and mv.data["reached"] is True
    g = app.call_tool(
        "grasp_object", {"expected_width_m": sug["expected_width_m"], "target_force_n": 4.0, "step_duration_s": 0.05}
    )
    assert g.ok and g.data["state"] == "force_reached" and g.data["force_reached"] is True
    # The simulated B601 reports a motor-torque force estimate like the real arm (no contact sensor).
    assert g.data["force_source"] == "motor_torque" and g.data["contact_force_n"] >= 4.0
    assert g.data["left_force_n"] > 0 and g.data["right_force_n"] > 0
    assert g.data["prediction"]["expected_width_m"] == sug["expected_width_m"]
    assert g.data["prediction"]["predicted_opening_percent"] == sug["expected_open_percent"]
    assert g.data["width_error_m"] is not None and g.data["prediction_matches"] is True
    assert g.data["confirmed"] is False and g.data["awaiting_verification"] is True
    assert len(g.data["samples"]) >= 2
    eff = app.call_tool("get_effort", {}).data
    assert eff["force_source"] == "motor_torque" and eff["contact_force_n"] >= 1.0 and eff["width_m"] > 0

    # Look before confirming: lifts the TCP and verifies the cube rose with the gripper.
    v = app.call_tool(
        "verify_grasp", {"object_prompt": "red cube", "camera": "overhead", "lift_m": 0.03, "lift_duration_s": 0.3}
    )
    assert v.ok and v.data["confirmed"] is True
    assert v.data["basis"] == "force+opening+visual" and v.data["force_ok"] is True
    assert v.data["visual"]["visual_ok"] is True and v.data["visual"]["object_rose_with_gripper"] is True
    assert v.data["lift"]["performed"] is True and v.data["lift"]["reached"] is True

    # Negative case: closing on empty air never reaches force and is never confirmed.
    app.call_tool(
        "move_to_pose",
        {"x": 0.32, "y": 0.12, "z": 0.25, "approach_pitch_deg": 135.0, "approach_yaw_deg": 0.0, "duration_s": 0.4},
    )
    app.call_tool("set_gripper", {"open_percent": 100})
    empty = app.call_tool("grasp_object", {"target_force_n": 4.0, "step_duration_s": 0.02})
    assert empty.ok and empty.data["state"] == "closed" and empty.data["force_reached"] is False
    assert empty.data["confirmed"] is False and empty.data["contact_force_n"] == 0.0
    v2 = app.call_tool("verify_grasp", {"lift_m": 0.0})
    assert v2.ok and v2.data["confirmed"] is False and v2.data["fingers_holding"] is False


# --------------------------------------------------------------------------- #
# Overlay + images for the model
# --------------------------------------------------------------------------- #


def test_render_overlay_has_labels_centroids_grid_and_jpeg_is_attached(sim_app):
    from zion_agent.perception.base import SegmentationInstance, rle_encode
    from zion_agent.perception.overlay import render_overlay

    mask = np.zeros((120, 160), dtype=bool)
    mask[40:80, 50:100] = True
    inst = SegmentationInstance(
        id=1,
        label="red cube",
        score=0.9,
        bbox_xyxy=[50, 40, 100, 80],
        area_px=int(mask.sum()),
        centroid_px=[75.0, 60.0],
        mask_rle=rle_encode(mask),
    )
    rgb = np.full((120, 160, 3), 60, dtype=np.uint8)
    out = render_overlay(rgb, [inst], alpha=0.4)
    assert out.shape == rgb.shape and out.dtype == np.uint8
    assert not np.array_equal(out, rgb)
    # Grid lines and label/centroid pixels differ from the plain image.
    assert out[0:120:15].sum() != rgb[0:120:15].sum()

    app = sim_app
    app.perception._provider = GroundTruthSegmentationProvider(app.engine)
    loc = app.call_tool("localize_object", {"camera": "overhead", "prompts": ["red cube"], "save_overlay": True})
    assert loc.ok and loc.data["llm_images"]
    img_ref = loc.data["llm_images"][0]
    assert Path(img_ref["path"]).exists() and Path(img_ref["path"]).stat().st_size > 1000
    over = app.call_tool("get_segmentation_overlay", {})
    assert over.ok and over.data["llm_images"][0]["path"] == img_ref["path"]
    raw = app.call_tool("get_image", {"camera": "overhead"})
    assert raw.ok and raw.data["llm_images"] and Path(raw.data["llm_images"][0]["path"]).exists()


def test_agent_loop_attaches_annotated_image_for_vision_provider(sim_app):
    app = sim_app
    app.perception._provider = GroundTruthSegmentationProvider(app.engine)
    provider = MockLLMProvider(
        [
            {
                "tool_calls": [
                    {
                        "id": "c1",
                        "name": "localize_object",
                        "arguments": {"camera": "overhead", "prompts": ["red cube"], "save_overlay": True},
                    }
                ]
            },
            {"text": "I can see the annotated mask for #0 red cube."},
        ]
    )
    res = app.run_agent("Inspect the red cube", provider=provider)
    assert res.ok and res.stop_reason == "final_answer"
    second = provider.calls[1]["messages"]
    assert any(m["role"] == "tool" and m["name"] == "localize_object" for m in second)
    imgs = [m for m in second if m.get("image_count")]
    assert len(imgs) == 1 and imgs[0]["image_count"] == 1 and imgs[0]["images"][0]["base64_length"] > 1000
    assert imgs[0]["role"] == "user" and "overlay" in imgs[0]["content"].lower()
    # The tool message still carries the overlay path / annotated metadata as JSON text.
    tool_msg = next(m for m in second if m["role"] == "tool" and m["name"] == "localize_object")
    assert "llm_images" in tool_msg["content"] and "grasp_suggestion" in tool_msg["content"]
    assert any(e.kind == "agent.images_attached" and e.data["count"] == 1 for e in app.events.history())


def test_llm_message_image_encoding_openai_and_anthropic():
    img = {"data": base64.b64encode(b"fakejpeg").decode("ascii"), "media_type": "image/jpeg"}
    msg = LLMMessage(role="user", content="Look at this overlay", images=[img])
    # OpenAI-compatible encode
    oa = OpenAICompatibleProvider(model="gpt-x", api_key="k")._encode_messages([msg])
    parts = oa[0]["content"]
    assert isinstance(parts, list) and parts[0] == {"type": "text", "text": "Look at this overlay"}
    assert parts[1]["type"] == "image_url" and parts[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    # Anthropic encode
    system, an = AnthropicProvider(model="claude-x", api_key="k")._encode_messages([msg])
    assert system == "" and an[0]["role"] == "user"
    blocks = an[0]["content"]
    assert blocks[0] == {"type": "text", "text": "Look at this overlay"}
    assert blocks[1]["type"] == "image" and blocks[1]["source"]["type"] == "base64"
    assert blocks[1]["source"]["media_type"] == "image/jpeg"
    # to_dict summarises images without leaking the base64 payload.
    d = msg.to_dict()
    assert d["image_count"] == 1 and d["images"][0]["base64_length"] == len(img["data"])
    assert base64.b64encode(b"fakejpeg").decode("ascii") not in json.dumps(d)
