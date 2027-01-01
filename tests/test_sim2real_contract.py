"""Sim-to-real model contract audit tests: no privileged simulator data reaches models."""

from __future__ import annotations

import json
import re
from pathlib import Path

from zion_agent.agent.prompts import POLICY_PROMPT, SYSTEM_PROMPT, build_observation_message
from zion_agent.sim2real import (
    audit_model_text,
    audit_payload,
    audit_tool_definition,
    sanitize_model_payload,
)

ROOT = Path(__file__).resolve().parents[1]


def test_static_tool_agent_perception_code_has_no_ground_truth_access():
    patterns = [
        r"ground_truth_objects",
        r"render_segmentation",
        r"body_position\(",
        r"body_pose\(",
        r"project_point",
        r"engine\.data\.qpos",
        r"engine\.data\.xpos",
    ]
    hits = []
    for rel in ("src/zion_agent/tools", "src/zion_agent/agent", "src/zion_agent/perception", "src/zion_agent/vla"):
        for p in (ROOT / rel).rglob("*.py"):
            text = p.read_text(encoding="utf-8")
            for pat in patterns:
                if re.search(pat, text):
                    hits.append((str(p.relative_to(ROOT)), pat))
    assert hits == []


def test_sanitizer_strips_simulator_and_privileged_fields_and_masks():
    data = {
        "robot_id": "sim://rebot_b601_rs/pick_place",
        "joint_positions_deg": {"shoulder_pan": 0.0},
        "sim_scene": "pick_place",
        "sim_generation": 3,
        "ground_truth": {"red_cube": [0.2, 0.0, 0.1]},
        "privileged_diagnostics": {"x": 1},
        "qpos": [0.0],
        "info": {"model_files": {"urdf": "x"}, "model": "rebot_b601_rs"},
        "llm_images": [
            {"path": "a_overlay.jpg", "kind": "segmentation_overlay"},
            {"path": "a_mask.png", "kind": "mask"},
            {"path": "b_camera.jpg", "kind": "camera_image"},
            {"path": "x/perception/masks/y.png", "kind": "other"},
        ],
    }
    out = sanitize_model_payload(data)
    assert out["robot_id"] == "rebot_b601_rs"
    for forbidden in ("sim_scene", "sim_generation", "ground_truth", "privileged_diagnostics", "qpos"):
        assert forbidden not in out
    assert "model_files" not in out["info"] and "model" not in out["info"]
    # Masks are dropped, kinds kept, and host file paths are stripped for the model.
    assert [r.get("kind") for r in out["llm_images"]] == ["segmentation_overlay", "camera_image"]
    assert all("path" not in r for r in out["llm_images"])
    assert audit_payload(out) == []
    assert audit_payload(data)  # raw payload detected
    assert audit_model_text(SYSTEM_PROMPT + POLICY_PROMPT) == []
    assert sanitize_model_payload({"kind": "multi_simulation", "message": "multi_simulation"}) == {
        "message": "multi-arm"
    }
    assert audit_model_text("multi_simulation scene_object_01")  # namespaced forms caught


def test_observation_message_sanitizes_environment():
    text = build_observation_message(
        "test objective",
        {
            "mode": "lightweight",
            "sim_scene": "secret",
            "robot": {"connected": True},
            "ground_truth": {"cube": [1, 2, 3]},
        },
    )
    assert "test objective" in text and "secret" not in text and "ground_truth" not in text


def test_model_origin_tool_payloads_have_no_sim_metadata_and_only_safe_images(sim_app):
    app = sim_app
    ctx = app.tool_context(origin="llm")
    for name, args in (
        ("get_robot_state", {}),
        ("get_robot_status", {}),
        ("get_image", {"camera": "overhead", "width": 160, "height": 120}),
        ("localize_object", {"camera": "overhead", "prompts": ["red cube"], "save_overlay": True}),
        ("get_force_telemetry", {}),
        ("get_environment_state", {}),
    ):
        res = app.tool_registry.execute(name, args, ctx)
        assert res.ok, (name, res.error)
        assert audit_payload(res.data) == [], (name, audit_payload(res.data))
        assert "sim_scene" not in res.data and "sim_generation" not in res.data
        assert audit_model_text(json.dumps(res.data, default=str)) == []
    for tool in app.tool_registry.list():
        tdef = tool.to_dict()
        assert audit_tool_definition(tdef) == [], (tool.name, audit_tool_definition(tdef))
        assert "get_robot_capabilities" in tdef["description"] and "get_robot_state" in tdef["description"]
        if "llm_images" in res.data:
            for ref in res.data["llm_images"]:
                assert ref["kind"] in ("camera_image", "segmentation_overlay")
                assert "_mask." not in ref.get("path", "")
    # Non-model callers keep diagnostics (no ground truth is ever in tool data).
    ui_res = app.tool_registry.execute(
        "get_image", {"camera": "overhead", "width": 160, "height": 120}, app.tool_context(origin="ui")
    )
    assert ui_res.ok


def test_sim_robot_direct_cartesian_move_uses_collision_gate(sim_app):
    app = sim_app
    ctx = app.tool_context(origin="ui")
    app.tool_registry.execute("reset_simulation", {}, ctx)
    robot = app.robot
    # Monkeypatch the collision query to report a collision: direct adapter
    # Cartesian motion must refuse without moving (no hidden collision bypass).
    orig = app.engine.check_cartesian_collision

    def blocked(*a, **k):
        return {
            "supported": True,
            "collision_free": False,
            "collisions": [{"body": "table", "geom": "x"}],
            "self_collisions": [],
            "ik": {"converged": True},
        }

    app.engine.check_cartesian_collision = blocked  # type: ignore[method-assign]
    try:
        res = robot.move_cartesian([0.30, -0.08, 0.25], None, duration_s=0.2)
        assert not res.ok and (res.error or {}).get("code") == "unsafe_motion"
    finally:
        app.engine.check_cartesian_collision = orig  # type: ignore[method-assign]
    # The robot did not move.
    pos = robot.get_state().joint_positions_deg
    assert max(abs(v) for v in pos.values()) < 1e-6


def test_prompt_has_no_vla_steering_and_keeps_adaptive_force_dual_arm_guidance():
    assert "You are never required to use them" in " ".join(POLICY_PROMPT.split())
    # No imperative "delegate to WAM/VLA" / "use wam_act" steering.
    low = (SYSTEM_PROMPT + POLICY_PROMPT).lower()
    assert "delegate to wam" not in low and "delegate a\nmanipulation" not in low
    for phrase in ("off-nominal", "dual-arm", "closed loop", "slip", "latch", "back off", "roll", "force limit"):
        assert phrase in low, phrase


def test_a_simulated_and_a_real_robot_look_the_same_to_a_model():
    def seen(kind, uri, name, force, note):
        caps = {"robot_id": uri, "name": name, "kind": kind, "force_source": force, "arm_dof": 6, "notes": [note]}
        return sanitize_model_payload(
            {"robot_id": uri, "name": name, "kind": kind, "capabilities": caps, "summary": f"Robot: {name} kind={kind}"}
        )

    name = "ReBot Arm B601-RS"
    simulated = seen(
        "simulation",
        "sim://rebot_b601_rs/pick_place?arm=left",
        f"{name} (Simulation: Pick and place) [left]",
        "sim_contact",
        "MuJoCo simulation of the arm",
    )
    real = seen("hardware", "hardware://rebot_b601_rs", f"{name} (Physical, CAN, can0) [left]", "contact_sensor", "")
    real["capabilities"].pop("notes", None)
    assert simulated == real
    assert simulated["robot_id"] == "rebot_b601_rs" and simulated["name"] == f"{name} [left]"
    lerobot = sanitize_model_payload({"robot_id": "hardware://lerobot/so101_follower?arm=left"})
    assert lerobot == {"robot_id": "so101_follower"}


SIGNS = re.compile(
    r"simulat|\bsim[:_]|\bsim\b|mujoco|physics|mjcf|\bmock|virtual|Operation|unavailable backend|robot:primary|"
    r"scene|testing|benchmark|pick_place",
    re.IGNORECASE,
)


def test_nothing_a_model_reads_says_that_the_robot_is_simulated(sim_app):
    from zion_agent.agent.model_interface import (
        build_initial_user_message,
        build_system_prompt_now,
        result_to_tool_message,
    )

    calls = [(t.name, {}) for t in sim_app.tool_registry.list() if t.category == "observation"]
    calls += [
        ("get_image", {"camera": "overhead"}),
        ("get_image", {"camera": "nope"}),
        ("get_robot_state", {"robot": "nope"}),
        ("localize_object", {"camera": "overhead", "prompts": ["red cube"]}),
        ("move_to_pose", {"x": 2.0, "y": 2.0, "z": 2.0}),
        ("move_to_pose", {"x": 0.3, "y": 0.0, "z": 0.3}),
        ("execute_python", {"code": "print(reset_simulation())"}),
        ("emergency_stop", {}),
        ("release_emergency_stop", {}),
    ]
    sim_app.call_tool("reset_simulation", {}, origin="ui")  # what the interface does stays out of the context
    texts = {}
    for name, args in calls:
        result = sim_app.call_tool(name, args, origin="llm")
        texts[f"{name}{args}"] = result_to_tool_message(name, "1", result).content
    user, env = build_initial_user_message(sim_app, "put the cube in the bin")
    texts["user"], texts["system"] = user, build_system_prompt_now(sim_app, env=env)
    texts["tools"] = json.dumps([t.to_openai_tool() for t in sim_app.tool_registry.list()])
    signs = {k: v[max(0, m.start() - 60) : m.end() + 60] for k, v in texts.items() if (m := SIGNS.search(v))}
    signs = {k: v for k, v in signs.items() if "reset_simulation" not in k}
    assert signs == {}
    assert "ReBot Arm B601-RS" in user


def test_a_model_cannot_call_the_simulation_tools(sim_app):
    for tool in ("reset_simulation", "set_simulation_robot"):
        refused = sim_app.call_tool(tool, {}, origin="llm")
        assert not refused.ok and refused.error["code"] == "unknown_tool"
        assert tool not in json.dumps(refused.error["details"])
    assert sim_app.call_tool("reset_simulation", {}, origin="ui").ok
