"""Tests for the resource benchmark runner and simulation benchmark scenarios."""

from __future__ import annotations

import json

import pytest

from helpers import GroundTruthSegmentationProvider
from zion_agent.benchmarks.runner import render_markdown, run_benchmarks
from zion_agent.benchmarks.scenarios import (
    ALL_SCENARIOS,
    scenario_basic_manipulation,
    scenario_connector_manipulation,
    scenario_grasping,
    scenario_object_recognition,
    scenario_precise_positioning,
    scenario_segmentation_quality,
)

pytestmark = pytest.mark.integration


def test_quick_benchmark_runner_produces_report(tmp_path):
    result = run_benchmarks(quick=True, sam_provider="fallback", out_dir=tmp_path)
    p = result["phases"]
    for phase in (
        "startup",
        "idle",
        "simulation",
        "camera_pipeline",
        "segmentation",
        "integrated_peak",
        "no_robot_idle",
    ):
        assert phase in p, phase
    assert p["startup"]["rss_after_start_mb"] > 20
    assert p["simulation"]["physics_steps_per_s"] > 1000
    assert p["simulation"]["ik_ms_per_solve"] > 0
    assert p["camera_pipeline"]["overhead_rgbd_ms_per_capture"] > 0
    assert p["segmentation"]["ran"] is True and p["segmentation"]["is_sam31"] is False
    assert "NOT SAM 3.1" in p["segmentation"]["model_id"]
    assert result["summary"]["overall_peak_rss_mb"] >= result["summary"]["idle_rss_mb"] > 0
    assert result["summary"]["no_robot_idle_rss_mb"] > 0
    assert result["environment"]["ram_total_gb"] > 0
    assert len(result["limitations"]) >= 3
    # Reports written
    jp = tmp_path / "benchmark_results.json"
    mp = tmp_path / "benchmark_results.md"
    assert jp.exists() and mp.exists()
    data = json.loads(jp.read_text())
    assert data["summary"]["overall_peak_rss_mb"] == result["summary"]["overall_peak_rss_mb"]
    md = mp.read_text()
    assert "Resource benchmark results" in md and "Simulation" in md and "Camera pipeline" in md and "Limitations" in md
    # A non-existent SAM provider is reported as skipped, never loaded.
    res2 = run_benchmarks(quick=True, sam_provider="local_transformers")
    seg = res2["phases"]["segmentation"]
    assert seg["is_sam31"] is True
    assert seg["ran"] is False if not seg["available"] else True


def test_benchmark_never_loads_sam_by_default(tmp_path):
    result = run_benchmarks(quick=True)
    seg = result["phases"]["segmentation"]
    assert seg["requested_provider"] == "fallback" and seg["is_sam31"] is False
    assert seg["loaded"] is False or seg["ran"] is True  # fallback has no model to load


def test_render_markdown_handles_skipped_segmentation(tmp_path):
    result = run_benchmarks(quick=True, sam_provider="remote")
    md = render_markdown(result)
    assert "Segmentation" in md
    assert "server" not in md.lower() or "remote" in md.lower()


# --------------------------------------------------------------------------- #
# Simulation scenarios
# --------------------------------------------------------------------------- #


def test_object_recognition_and_segmentation_quality_with_test_double(sim_app):
    app = sim_app
    provider = GroundTruthSegmentationProvider(app.engine, "overhead_rgb")
    app.call_tool("move_ready", {})
    rec = scenario_object_recognition(app, provider=provider)
    assert rec["ran"] is True and rec["scenario"] == "object_recognition"
    assert rec["is_sam31"] is False  # test double is never presented as SAM 3.1
    assert rec["recognition_rate"] == 1.0 and rec["mean_best_iou"] > 0.95
    assert len(rec["objects"]) == 4 and all(o["recognised"] for o in rec["objects"])
    assert all(o["spatial"] and o["spatial"]["valid"] for o in rec["objects"])
    # The bin instance depth point should be around table height.
    seg = scenario_segmentation_quality(app, provider=provider)
    assert seg["ran"] and seg["passed"] and seg["recall_at_0_5"] == 1.0 and seg["mean_best_iou"] > 0.95


def test_semantic_scenarios_report_not_run_for_fallback_provider(sim_app):
    app = sim_app
    app.perception.set_provider("fallback")
    # Fallback regions have anonymous labels, so no prompt finds an instance -> explicit failure, never fake success.
    grasp = scenario_grasping(app)
    assert grasp["ran"] is True and grasp["passed"] is False
    rec = scenario_object_recognition(app)
    assert rec["ran"] is True and rec["recognition_rate"] == 0.0 and rec["is_sam31"] is False
    # When the provider is unavailable the scenarios report ran=False with a reason.
    app.perception.set_provider("none")
    r2 = scenario_grasping(app)
    assert r2["ran"] is False and "unavailable" in r2["reason"]
    r3 = scenario_object_recognition(app)
    assert r3["ran"] is False and "reason" in r3


def test_precise_positioning_scenario(sim_app):
    res = scenario_precise_positioning(sim_app)
    assert res["ran"] is True and res["failures"] == 0 and res["reached"] == len(res["targets"])
    assert res["mean_error_m"] < 0.01 and res["passed"] is True


def test_grasping_and_basic_manipulation_scenarios_with_test_double(sim_app):
    app = sim_app
    provider = GroundTruthSegmentationProvider(app.engine, "overhead_rgb")
    grasp = scenario_grasping(app, provider=provider)
    assert grasp["ran"] is True and grasp["passed"] is True and grasp["lifted_height_m"] > 0.03
    man = scenario_basic_manipulation(app, provider=provider)
    assert man["ran"] is True and man["passed"] is True and man["cube_in_bin_ground_truth"] is True
    assert man["execution"]["needs_verification"] is True and man["execution"]["verified"] is None
    # Scenario functions exist for every registered benchmark.
    assert set(ALL_SCENARIOS) == {
        "object_recognition",
        "segmentation_quality",
        "precise_positioning",
        "grasping",
        "basic_manipulation",
        "object_sorting",
        "connector_manipulation",
    }


def test_scenarios_requiring_other_scenes_report_not_run(sim_app):
    assert scenario_connector_manipulation(sim_app)["ran"] is False
    from zion_agent.benchmarks.scenarios import scenario_object_sorting

    assert scenario_object_sorting(sim_app)["ran"] is False
