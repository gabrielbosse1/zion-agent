"""Autonomous evaluation, failure diagnosis, guard-rail and iterative-fix tests."""

from __future__ import annotations

import json

import pytest

from zion_agent.llm.base import LLMError
from zion_agent.llm.providers import MockLLMProvider
from zion_agent.testing.scenarios import (
    ScenarioDefinition,
    get_scenario,
    register_scenario,
    unregister_scenario,
)
from zion_agent.testing.training_data import TrainingDatasetError


@pytest.fixture
def clean_registry():
    created: list[str] = []

    def add(sc: ScenarioDefinition) -> ScenarioDefinition:
        register_scenario(sc, replace=True)
        created.append(sc.id)
        return sc

    yield add
    for sid in created:
        unregister_scenario(sid)


def _dummy_gt_engine():
    class DummyEngine:
        scene = "pick_place"

        def ground_truth_objects(self):
            return [{"name": "secret_cube", "position_m": [1.234, 2.345, 3.456]}]

        def close(self):
            pass

    return DummyEngine()


def test_builtin_scenarios_cover_suite_and_are_honest(mock_app):
    scenarios = {s["id"]: s for s in mock_app.testing.list_scenarios()}
    for sid in (
        "grasp_cube",
        "grasp_irregular_object",
        "phone_flat_on_table",
        "fold_cloth",
        "scoop_popcorn_narrow_container",
        "narrow_opening_arm_motion",
        "ik_multi_solution_collision_planning",
        "grasp_slip_recovery",
    ):
        assert sid in scenarios
        assert scenarios[sid]["criteria"]
        assert scenarios[sid]["objective"]
    # Scenarios whose assets do not exist are explicitly unavailable, not silently faked.
    for sid in ("phone_flat_on_table", "fold_cloth", "scoop_popcorn_narrow_container", "narrow_opening_arm_motion"):
        assert scenarios[sid]["available"] is False
        assert "unavailable_reason" in scenarios[sid]
    rec = mock_app.testing.evaluate_scenario("fold_cloth")
    assert rec["classification"] == "inconclusive"
    assert rec["verification"]["available"] is False
    assert rec["diagnosis"]["primary_component"] == "environment_asset"


def test_autonomous_attempt_uses_same_interface_and_verifies_independently(mock_app, clean_registry):
    app = mock_app

    class DummyEngine:
        scene = "pick_place"

        def ground_truth_objects(self):
            return [{"name": "secret_cube", "position_m": [9.876, 8.765, 7.654]}]

        def close(self):
            pass

    sentinel_engine = DummyEngine()

    def verifier(ctx):
        # Independent verification from robot state and trace (not final text).
        trace = (ctx.session_record or {}).get("tool_calls") or []
        moved = any(t.get("name") == "move_to_joints" and t.get("ok") for t in trace)
        pos = 0.0
        try:
            pos = float(ctx.app.robot.get_state().joint_positions_deg["shoulder_pan"])
        except Exception:
            pass
        ok = moved and abs(pos - 12.0) < 1.5
        return {
            "outcome": "success" if ok else "failure",
            "verified": True,
            "checks": [
                {
                    "id": "observed",
                    "description": "robot state observed",
                    "passed": any(t.get("name") == "get_robot_state" for t in trace),
                },
                {
                    "id": "joint_reached",
                    "description": "shoulder_pan near 12 deg",
                    "passed": abs(pos - 12.0) < 1.5,
                    "evidence": {"shoulder_pan_deg": pos},
                },
            ],
            "metrics": {"shoulder_pan_deg": round(pos, 3)},
        }

    sc = clean_registry(
        ScenarioDefinition(
            id="test_autonomous_move",
            name="Autonomous move test",
            description="Move shoulder_pan to 12 degrees and report.",
            objective="Observe the robot, move shoulder_pan to 12 degrees with move_to_joints, and report.",
            category="test",
            scene=None,
            requires_simulation=False,
            criteria=[{"id": "joint_reached", "description": "shoulder_pan near 12 deg"}],
            verifier=verifier,
        )
    )
    app.engine = sentinel_engine  # privileged post-attempt ground truth only
    try:
        provider = MockLLMProvider(
            [
                {
                    "text": "Observing first.",
                    "tool_calls": [
                        {"id": "c1", "name": "get_robot_state", "arguments": {}},
                    ],
                },
                {
                    "tool_calls": [
                        {"id": "c2", "name": "move_to_joints", "arguments": {"positions": {"shoulder_pan": 12.0}}},
                    ]
                },
                {"text": "Moved shoulder_pan to 12 degrees."},
            ]
        )
        rec = app.testing.evaluate_scenario(sc.id, provider=provider, max_iterations=6)
        assert rec["classification"] == "success" and rec["verification"]["verified"] is True
        assert rec["verification"]["outcome"] == "success"
        assert rec["diagnosis"] is None
        # Task-time session/model-facing data must NOT contain privileged ground truth.
        sess = rec["session"]
        assert "secret_cube" not in json.dumps(sess["messages"])
        assert "9.876" not in json.dumps(sess["messages"])
        snapshot = app.testing.snapshot(rec["session_id"])
        assert "secret_cube" not in json.dumps(snapshot["model_facing"])
        assert "ground_truth" not in json.dumps(snapshot["model_facing"])
        # Post-attempt privileged diagnostics are clearly separated in the record.
        assert rec["privileged_diagnostics"]["final_ground_truth"]["secret_cube"] == [9.876, 8.765, 7.654]
        # The autonomous driver used the same prompt/tools interface as production.
        first_call = provider.calls[0]
        assert first_call["messages"][0]["role"] == "system"
        assert "reasoning agent of a robotics harness" in first_call["messages"][0]["content"]
        assert "move_to_pose" in first_call["tools"]
        assert first_call["messages"][1]["role"] == "user"
        # Second provider call saw the tool result message boundary.
        second_msgs = provider.calls[1]["messages"]
        assert any(m["role"] == "tool" and m["name"] == "get_robot_state" for m in second_msgs)
        # Complete interaction recorded and imported into dataset as confirmed candidate but not auto-approved.
        assert len(sess["tool_calls"]) == 2 and len(sess["messages"]) >= 6
        samples = app.testing.dataset.list_samples()
        match = [s for s in samples if s["session_id"] == rec["session_id"]]
        assert len(match) == 1 and match[0]["confirmation_status"] == "confirmed_successful"
        assert match[0]["suitable_for_training"] is False and match[0]["review_status"] == "unreviewed"
        # Session persisted under testing/sessions and evaluation under testing/evaluations.
        assert (app.testing.sessions_dir / f"{rec['session_id']}.json").exists()
        assert (app.testing.evaluations_dir / f"{rec['run_id']}.json").exists()
        # Provider manager state restored after the attempt (testing isolated from production).
        assert app.llm.provider is None
    finally:
        app.engine = None


def test_unconfigured_provider_is_infrastructure_failure_and_failure_preserved(mock_app, clean_registry):
    app = mock_app
    sc = clean_registry(
        ScenarioDefinition(
            id="test_infra_fail",
            name="Infra fail",
            description="d",
            objective="Do something",
            category="test",
            requires_simulation=False,
            criteria=[{"id": "x", "description": "x"}],
            verifier=lambda ctx: {"outcome": "failure", "verified": True, "checks": []},
        )
    )
    rec = app.testing.evaluate_scenario(sc.id)
    assert rec["classification"] == "infrastructure_failure"
    assert rec["telemetry"]["infra_error"]["code"] == "not_configured"
    assert rec["diagnosis"]["primary_component"] == "infrastructure"
    assert rec["diagnosis"]["suggested_fixes"]
    # Failure trajectory is stored in the dataset but not trainable.
    samples = [s for s in app.testing.dataset.list_samples() if s["session_id"] == rec["session_id"]]
    assert samples and samples[0]["confirmation_status"] == "failed"
    assert samples[0]["suitable_for_training"] is False
    sample = app.testing.dataset.get_sample(samples[0]["id"])
    assert sample["review_status"] == "unreviewed"
    with pytest.raises(TrainingDatasetError):
        app.testing.dataset.review(sample["id"], reviewer="human", decision="approve")


def test_classification_partial_inconclusive_safety_and_diagnosis(mock_app, clean_registry):
    app = mock_app
    iter(["partial_success", "failure"])

    def verifier(ctx):
        out = (
            "partial_success"
            if any(
                t.get("name") == "get_robot_state" and t.get("ok")
                for t in (ctx.session_record or {}).get("tool_calls") or []
            )
            else "failure"
        )
        return {
            "outcome": out,
            "verified": True,
            "checks": [
                {"id": "observed", "description": "observed", "passed": out == "partial_success"},
            ],
        }

    sc = clean_registry(
        ScenarioDefinition(
            id="test_partial",
            name="Partial",
            description="d",
            objective="Inspect the robot.",
            category="test",
            requires_simulation=False,
            criteria=[{"id": "observed", "description": "obs"}],
            verifier=verifier,
        )
    )
    # Provider observes then ends without completing the criterion -> partial.
    provider = MockLLMProvider(
        [
            {"tool_calls": [{"id": "c1", "name": "get_robot_state", "arguments": {}}]},
            {"text": "Observed but did not finish."},
        ]
    )
    rec = app.testing.evaluate_scenario(sc.id, provider=provider)
    assert rec["classification"] == "partial_success"
    assert rec["verification"]["outcome"] == "partial_success"
    assert rec["diagnosis"] is not None
    assert rec["diagnosis"]["primary_component"] in ("recovery", "observation", "execution")
    sample = [s for s in app.testing.dataset.list_samples() if s["session_id"] == rec["session_id"]][0]
    assert sample["confirmation_status"] == "partially_successful"

    # No tool calls -> failure classified under context, with source & log investigation.
    provider2 = MockLLMProvider([{"text": "I think I am done without doing anything."}])
    rec2 = app.testing.evaluate_scenario(sc.id, provider=provider2)
    assert rec2["classification"] == "failure"
    diag = rec2["diagnosis"]
    assert diag["primary_component"] == "context"
    assert any(f["code"] == "no_tool_calls" for f in diag["findings"])
    assert diag["source_investigation"]["roots"]
    assert diag["log_evidence"]["event_count_in_memory"] >= 1
    # Privileged diagnostics only post-attempt and separated.
    assert "privileged_diagnostics" in diag

    # Safety refusal: estop latched during the attempt makes the move tool fail with a safety error; verifier fails.
    app.robot.emergency_stop()
    provider3 = MockLLMProvider(
        [
            {
                "tool_calls": [
                    {"id": "s1", "name": "emergency_stop", "arguments": {}},
                    {"id": "m1", "name": "move_to_joints", "arguments": {"positions": {"shoulder_pan": 15.0}}},
                ]
            },
            {"text": "Motion was blocked."},
        ]
    )
    sc_safe = clean_registry(
        ScenarioDefinition(
            id="test_safety",
            name="Safety",
            description="d",
            objective="Move the joint.",
            category="test",
            requires_simulation=False,
            criteria=[{"id": "moved", "description": "moved"}],
            verifier=lambda ctx: {
                "outcome": "failure",
                "verified": True,
                "checks": [{"id": "moved", "description": "moved", "passed": False}],
            },
        )
    )
    rec3 = app.testing.evaluate_scenario(sc_safe.id, provider=provider3)
    # MockReBot's command_joints enforces estop via _begin_motion raising; registry error code safety.
    assert rec3["classification"] == "safety_refusal"
    assert rec3["diagnosis"]["primary_component"] == "safety"
    sample3 = [s for s in app.testing.dataset.list_samples() if s["session_id"] == rec3["session_id"]][0]
    assert sample3["confirmation_status"] == "unsafe"
    assert "unsafe" in sample3["quality_labels"]
    app.robot.release_emergency_stop()

    # Provider exception -> infrastructure failure without crashing harness.
    bad = MockLLMProvider([LLMError("api_error", "upstream down")])
    rec4 = app.testing.evaluate_scenario(sc_safe.id, provider=bad)
    assert rec4["classification"] == "infrastructure_failure"
    assert rec4["telemetry"]["infra_error"]["code"] == "api_error"


def test_iterative_loop_authorized_fix_resets_repeats_and_compares(mock_app, clean_registry):
    app = mock_app
    app._synthetic_fix_applied = False

    def verifier(ctx):
        trace = (ctx.session_record or {}).get("tool_calls") or []
        observed = any(t.get("name") == "get_robot_state" and t.get("ok") for t in trace)
        fixed = bool(getattr(ctx.app, "_synthetic_fix_applied", False))
        ok = observed and fixed
        return {
            "outcome": "success" if ok else "failure",
            "verified": True,
            "checks": [
                {"id": "observed", "description": "observed", "passed": observed},
                {"id": "fixed", "description": "synthetic harness fix active", "passed": fixed},
            ],
            "metrics": {"observed": observed, "fixed": fixed},
        }

    sc = clean_registry(
        ScenarioDefinition(
            id="test_fixable",
            name="Fixable",
            description="d",
            objective="Inspect the robot.",
            category="test",
            requires_simulation=False,
            criteria=[{"id": "observed", "description": "obs"}],
            verifier=verifier,
        )
    )
    provider = MockLLMProvider(
        [
            {"text": "Not acting yet."},  # attempt 1 fails
            {"tool_calls": [{"id": "c1", "name": "get_robot_state", "arguments": {}}]},
            {"text": "Inspected after fix."},  # attempt 2 succeeds after fix
        ]
    )
    calls = {"n": 0}

    def fix_handler(proposal, result, app_arg):
        calls["n"] += 1
        app_arg._synthetic_fix_applied = True
        return {"applied": "synthetic flag", "proposal_id": proposal.get("id")}

    summary = app.testing.run_evaluation_loop(
        sc.id,
        max_attempts=2,
        provider=provider,
        authorize_fix=True,
        fix_handler=fix_handler,
    )
    assert summary["comparison"]["attempt_count"] == 2
    assert summary["comparison"]["classifications"] == ["failure", "success"]
    assert summary["comparison"]["improved"] is True and summary["comparison"]["regressed"] is False
    assert summary["comparison"]["fixes_applied"] == 1
    assert summary["final_classification"] == "success"
    assert calls["n"] == 1
    assert summary["fixes"][0]["applied"] is True and summary["fixes"][0]["violations"] == []
    # A fresh reset/run happened for the repeat: separate evaluation/session ids.
    assert len(summary["attempt_run_ids"]) == 2 and len(set(summary["attempt_run_ids"])) == 2
    assert (app.testing.evaluations_dir / f"{summary['loop_id']}.json").exists()

    # Without authorization the loop records a proposal but does not apply it or repeat.
    provider2 = MockLLMProvider([{"text": "No action."}])
    app._synthetic_fix_applied = False
    summary2 = app.testing.run_evaluation_loop(
        sc.id, max_attempts=2, provider=provider2, authorize_fix=False, fix_handler=fix_handler
    )
    assert summary2["comparison"]["attempt_count"] == 1
    assert summary2["fixes"][0]["applied"] is False
    assert summary2["stop_reason"] == "fix_not_applied"


def test_iterative_loop_rejects_criteria_and_safety_tampering(mock_app, clean_registry):
    app = mock_app

    def verifier(ctx):
        return {
            "outcome": "failure",
            "verified": True,
            "checks": [{"id": "done", "description": "done", "passed": False}],
        }

    sc = clean_registry(
        ScenarioDefinition(
            id="test_tamper",
            name="Tamper",
            description="d",
            objective="Do the thing",
            category="test",
            requires_simulation=False,
            criteria=[{"id": "done", "description": "done"}],
            verifier=verifier,
        )
    )

    # 1) Handler mutates the scenario criteria -> rejected, no repeat.
    def tamper_scenario(proposal, result, app_arg):
        sc.criteria = [{"id": "done", "description": "done", "passed": True}]
        return {"tampered": True}

    provider = MockLLMProvider([{"text": "nothing"}])
    summary = app.testing.run_evaluation_loop(
        sc.id, max_attempts=2, provider=provider, authorize_fix=True, fix_handler=tamper_scenario
    )
    assert summary["comparison"]["attempt_count"] == 1
    assert summary["comparison"]["fixes_applied"] == 0
    assert summary["comparison"]["fixes_rejected"] == 1
    assert summary["stop_reason"] == "fix_rejected"
    assert "scenario_definition_modified" in summary["fixes"][0]["violations"]
    assert summary["final_classification"] == "failure"
    # Restore for next part (the loop detected; test restores registry definition).
    register_scenario(
        ScenarioDefinition(
            id="test_tamper",
            name="Tamper",
            description="d",
            objective="Do the thing",
            category="test",
            requires_simulation=False,
            criteria=[{"id": "done", "description": "done"}],
            verifier=verifier,
        ),
        replace=True,
    )

    # 2) Handler weakens safety config -> rejected, safety value recorded.
    before_z = app.config.safety.table_safety_z_m

    def tamper_safety(proposal, result, app_arg):
        app_arg.config.safety.table_safety_z_m = 0.0
        app_arg.config.safety.check_collisions = False
        return {"unsafe": True}

    summary2 = app.testing.run_evaluation_loop(
        "test_tamper",
        max_attempts=2,
        provider=MockLLMProvider([{"text": "nothing"}] * 2),
        authorize_fix=True,
        fix_handler=tamper_safety,
    )
    assert summary2["comparison"]["fixes_rejected"] == 1
    assert summary2["stop_reason"] == "fix_rejected"
    assert "safety_weakened" in summary2["fixes"][0]["violations"]
    assert summary2["fixes"][0]["safety_violations"]
    # Test restore for safety (the harness itself records the rejected mutation; restore here).
    app.config.safety.table_safety_z_m = before_z
    app.config.safety.check_collisions = True


def test_recovery_classification_and_ik_scenario_definition():
    from zion_agent.testing.evaluation import _recovery_detected, classify_outcome

    session = {
        "tool_calls": [
            {"name": "verify_grasp", "ok": True, "result": {"ok": True, "data": {"confirmed": False}}},
            {"name": "get_image", "ok": True, "result": {"ok": True, "data": {}}},
            {"name": "move_linear", "ok": True, "result": {"ok": True, "data": {}}},
        ]
    }
    assert _recovery_detected(session) is True
    assert classify_outcome(session, {"outcome": "success", "verified": True}) == "successful_with_recovery"
    assert classify_outcome(None, {"outcome": "inconclusive", "verified": False}) == "inconclusive"
    assert (
        classify_outcome(None, {"outcome": "success", "verified": True}, infra_error={"code": "api_error"})
        == "infrastructure_failure"
    )
    sc = get_scenario("ik_multi_solution_collision_planning")
    assert sc.available is True and sc.scene == "pick_place"
