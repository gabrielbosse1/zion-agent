"""Simulation task campaign through the testing/POV framework (real MuJoCo + test-only segmenter)."""

from __future__ import annotations

import numpy as np
import pytest

from helpers import GroundTruthSegmentationProvider
from zion_agent.llm.providers import MockLLMProvider
from zion_agent.testing.scenarios import ScenarioDefinition, register_scenario, unregister_scenario


@pytest.fixture
def gt_app(make_config):
    """Real MuJoCo app with the test-only ground-truth segmenter (NOT SAM 3.1)."""
    from zion_agent.app import HarnessApp

    cfg = make_config()
    cfg.perception.provider = "fallback"
    cfg.vla.backend = "demonstration"
    app = HarnessApp(cfg)
    app.start()
    app.perception._provider = GroundTruthSegmentationProvider(app.engine, "overhead_rgb")
    yield app
    app.shutdown()


def _obj(app, name):
    return next(o for o in app.engine.ground_truth_objects() if o["name"] == name)["position_m"]


def test_manual_pov_grasp_cube_with_verified_lift(gt_app):
    app = gt_app
    session = app.testing.create_session("Pick up the red cube and verify the grasp")
    sid = session.session_id
    app.testing.execute_tool(sid, "reset_simulation", {})
    app.testing.execute_tool(sid, "move_ready", {"duration_s": 0.3})
    app.testing.execute_tool(sid, "set_gripper", {"open_percent": 100.0, "duration_s": 0.2})
    loc = app.testing.execute_tool(
        sid, "localize_object", {"camera": "overhead", "prompts": ["red cube"], "max_masks": 2}
    )
    assert loc["ok"] and loc["data"]["instances"], loc
    inst = max(loc["data"]["instances"], key=lambda i: i.get("score", 0.0))
    spatial = inst.get("spatial") or {}
    assert spatial.get("valid"), spatial
    ow = np.asarray(spatial["centroid_world_m"], dtype=float)
    before = np.asarray(_obj(app, "red_cube"), dtype=float)
    grasp_z = max(0.118, float(ow[2]) - 0.022)
    hover_z = grasp_z + 0.10
    from zion_agent.vla.demonstration import ORIENTATION_CANDIDATES

    approached = False
    for quat in ORIENTATION_CANDIDATES:
        args = {"x": float(ow[0]), "y": float(ow[1]), "z": float(hover_z), "duration_s": 0.5}
        if quat is not None:
            args["quaternion"] = quat
        r = app.testing.execute_tool(sid, "move_to_pose", args)
        if r["ok"] and (r.get("data") or {}).get("reached"):
            args2 = {"x": float(ow[0]), "y": float(ow[1]), "z": float(grasp_z), "duration_s": 0.4}
            if quat is not None:
                args2["quaternion"] = quat
            descended = app.testing.execute_tool(sid, "move_to_pose", args2)
            if descended["ok"] and (descended.get("data") or {}).get("reached"):
                approached = True
                break
    assert approached, "IK/approach failed for all candidate grasp orientations"
    expected_w = (inst.get("grasp_suggestion") or {}).get("expected_width_m", 0.04)
    grasp = app.testing.execute_tool(
        sid, "grasp_object", {"expected_width_m": float(expected_w), "target_force_n": 4.0, "timeout_s": 5.0}
    )
    assert grasp["ok"] and grasp["data"]["ok"] is True
    assert grasp["data"].get("confirmed") is False and grasp["data"].get("awaiting_verification") is True
    ver = app.testing.execute_tool(sid, "verify_grasp", {"object_prompt": "red cube", "lift_m": 0.04, "timeout_s": 6.0})
    assert ver["ok"]
    after = np.asarray(_obj(app, "red_cube"), dtype=float)
    lifted = float(after[2] - before[2])
    assert lifted > 0.03, (lifted, ver.get("data"))
    # Session recorded the complete interaction and observation assets.
    snap = app.testing.snapshot(sid)
    assert snap["inspection_only"]["tool_call_trace"]
    obs = app.testing.observations.list(sid)
    assert any(o["tool"] == "localize_object" and o["mask_count"] >= 1 for o in obs)
    # Tool result was not falsely auto-verified unless independent evidence agrees.
    assert grasp["data"].get("confirmed") in (False, None) or grasp["data"].get("force_source") == "sim_contact"


def test_demonstration_vla_pick_place_is_verified_independently(gt_app):
    app = gt_app
    session = app.testing.create_session("Delegate pick and place")
    sid = session.session_id
    app.testing.execute_tool(sid, "reset_simulation", {})
    app.testing.execute_tool(sid, "move_ready", {"duration_s": 0.3})
    r = app.testing.execute_tool(
        sid, "wam_act", {"task": "pick up the red cube and place it in the green bin", "wait": True, "timeout_s": 30.0}
    )
    assert r["ok"] and r["data"]["state"] == "succeeded"
    assert r["data"]["needs_verification"] is True
    assert "NOT verified" in r["data"]["message"] or "verification" in r["data"]["message"].lower()
    x, y, z = _obj(app, "red_cube")
    assert 0.405 <= x <= 0.535 and 0.135 <= y <= 0.305 and 0.118 <= z <= 0.22, (x, y, z)


def test_autonomous_evaluation_success_dataset_review_and_export(gt_app, tmp_path):
    app = gt_app
    scenario_id = "campaign_pick_place_into_bin"

    def verifier(ctx):
        x, y, z = (ctx.final_gt or {}).get("red_cube", [9, 9, 9])
        in_bin = 0.405 <= x <= 0.535 and 0.135 <= y <= 0.305 and 0.118 <= z <= 0.22
        trace = (ctx.session_record or {}).get("tool_calls") or []
        called_act = any(t.get("name") == "wam_act" and t.get("ok") for t in trace)
        return {
            "outcome": "success" if (in_bin and called_act) else "failure",
            "verified": True,
            "checks": [
                {
                    "id": "cube_in_bin",
                    "description": "red cube in green bin (ground truth)",
                    "passed": in_bin,
                    "evidence": {"position_m": [x, y, z]},
                },
                {"id": "vla_delegated", "description": "wam_act tool executed", "passed": called_act},
            ],
        }

    register_scenario(
        ScenarioDefinition(
            id=scenario_id,
            name="Campaign pick and place",
            description="place red cube in bin",
            objective="Pick up the red cube and place it in the green bin; verify the result.",
            category="campaign",
            scene="pick_place",
            criteria=[
                {"id": "cube_in_bin", "description": "red cube inside green bin"},
                {"id": "vla_delegated", "description": "delegation tool executed"},
            ],
            verifier=verifier,
        ),
        replace=True,
    )
    try:
        provider = MockLLMProvider(
            [
                {
                    "tool_calls": [
                        {
                            "id": "v1",
                            "name": "wam_act",
                            "arguments": {
                                "task": "pick up the red cube and place it in the green bin",
                                "wait": True,
                                "timeout_s": 30.0,
                            },
                        }
                    ]
                },
                {"text": "Pick-and-place completed; independently verify the cube is in the bin."},
            ]
        )
        rec = app.testing.evaluate_scenario(scenario_id, provider=provider, max_iterations=4)
        assert rec["classification"] == "success"
        assert rec["verification"]["verified"] is True and rec["verification"]["outcome"] == "success"
        sample = [s for s in app.testing.dataset.list_samples() if s["session_id"] == rec["session_id"]][0]
        assert sample["confirmation_status"] == "confirmed_successful"
        assert sample["suitable_for_training"] is False
        reviewed = app.testing.dataset.review(
            sample["id"], reviewer="campaign_reviewer", decision="approve", notes="verified in simulation"
        )
        assert reviewed["suitable_for_training"] is True
        out = app.testing.export_dataset(tmp_path / "campaign_export")
        assert out["qwen_sft"]["rows"] == 1
    finally:
        unregister_scenario(scenario_id)
