"""Tests for the expanded task/taxonomy/scene library and future data schemas.

Lightweight only: metadata checks, JSON-schema validation, deterministic
rebuilds and MuJoCo compile of a small sample (no physics stepping, rendering
or model inference).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from zion_agent.assetlib import (
    catalog,
    procedural_assets,
    task_schemas,
)
from zion_agent.assetlib import task_library as TL
from zion_agent.assetlib import task_scenes as TS

LIB = catalog.LIBRARY_ROOT


def _load(p: Path) -> dict:
    return json.loads(p.read_text())


def test_procedural_assets_manifest_and_compile_sample():
    specs = procedural_assets.build_object_specs()
    assert len(specs) >= 120
    objects_m = catalog.load_objects_manifest()
    ids = {o["id"] for o in objects_m["objects"]}
    for aid in specs:
        assert aid in ids
        e = catalog.get_object(aid)
        assert e.xml_path.is_file()
        assert e.data["source"] == "procedural_primitive"
    tables_m = catalog.load_tables_manifest()
    table_ids = {t["id"] for t in tables_m["tables"]}
    for tid in procedural_assets.build_table_specs():
        assert tid in table_ids
        assert catalog.get_table(tid).xml_path.is_file()
    import mujoco

    for aid in (
        "server_rack_1u",
        "ethernet_cable_1m",
        "power_plug_us",
        "ram_stick_ddr",
        "screwdriver_phillips",
        "folded_towl_cloth",
        "block_cube_blue",
        "flange_plate",
    ):
        m = mujoco.MjModel.from_xml_path(str(catalog.get_object(aid).xml_path))
        assert m.ngeom > 0
    for tid in ("proc_esd_electronics_bench", "proc_server_build_bench"):
        mujoco.MjModel.from_xml_path(str(catalog.get_table(tid).xml_path))


def test_task_sources_and_manifests_valid():
    tasks_doc = _load(LIB / "manifests" / "tasks.json")
    scenes_doc = _load(LIB / "manifests" / "task_scenes.json")
    tasks = tasks_doc["tasks"]
    assert len(tasks) >= 100
    assert scenes_doc["count"] == len(scenes_doc["scenes"])
    assert len(scenes_doc["scenes"]) >= 2 * len(tasks)
    assert tasks_doc.get("source_errors") == []
    known = {e.id for e in catalog.list_objects()} | {e.id for e in catalog.list_tables()}
    seen = set()
    by_task = {}
    for s in scenes_doc["scenes"]:
        by_task.setdefault(s["task_id"], []).append(s)
    for t in tasks:
        assert t["task_id"] not in seen
        seen.add(t["task_id"])
        assert task_schemas.validate_schema(t, task_schemas.TASK_SPEC_SCHEMA) == []
        assert t["environment_template"] in TL.ENV_TEMPLATES
        assert set(t["required_assets"]) <= known
        assert set(t["fixtures"]) <= known
        assert set(t["skills"]) <= set(TL.SKILL_TAXONOMY)
        assert len(by_task.get(t["task_id"], [])) >= 2
        assert t["scene_ids"] == sorted(s["scene_id"] for s in by_task[t["task_id"]])


def test_skill_coverage_matrix_complete():
    cov = _load(LIB / "manifests" / "skill_coverage.json")
    assert cov["missing_skills"] == []
    for sid in TL.TOP_LEVEL_SKILLS:
        assert cov["skills"][sid]["task_count"] > 0, sid
    tasks = _load(LIB / "manifests" / "tasks.json")["tasks"]
    assert cov["generated_from_task_count"] == len(tasks)
    assert len(cov["by_domain"]) >= 8
    assert len(cov["by_template"]) >= 8


def test_task_scene_files_perception_and_reproducibility_sample():
    import mujoco

    scenes = _load(LIB / "manifests" / "task_scenes.json")["scenes"]
    sample = scenes[:: max(1, len(scenes) // 8)][:8]
    for s in sample:
        d = LIB / "task_scenes" / s["scene_id"]
        for fn in ("scene.xml", "params.json", "ground_truth.json", "scene.json", "perception.json"):
            assert (d / fn).is_file(), (s["scene_id"], fn)
        params = _load(d / "params.json")
        gt = _load(d / "ground_truth.json")
        perception = _load(d / "perception.json")
        assert gt["evaluation_only"] is True
        assert gt["task_id"] == s["task_id"]
        assert task_schemas.validate_schema(perception, task_schemas.PERCEPTION_CONFIG_SCHEMA) == []
        assert perception["provider"] == "auto"
        assert perception["execution"]["executed_on_notebook"] is False
        assert any(c["name"] == "cam_robot_pov" for c in params["cameras"])
        xml2, _, _ = TS.build_task_scene(params)
        assert xml2 == (d / "scene.xml").read_text()
        m = mujoco.MjModel.from_xml_path(str(d / "scene.xml"))
        assert m.ncam >= 4 and m.nlight >= 1 and m.ntex >= 1
        for o in gt["objects"]:
            assert o["body_name"].startswith("scene_object_")


def test_task_validation_report_is_compile_only_and_ok():
    p = LIB / "manifests" / "validation_report_tasks.json"
    if not p.exists():
        pytest.skip("task validation report not generated yet")
    report = _load(p)
    assert report["ok"] is True
    assert report["physics_stepped"] is False
    assert report["rendering_checked"] is False
    assert report["ai_models_executed"] is False
    st = report["summary"]
    assert st["tasks_ok"] == st["tasks_total"] >= 100
    assert st["task_scenes_ok"] == st["task_scenes_total"] >= 200


def test_future_evaluation_and_training_schemas():
    schemas = task_schemas.SCHEMAS
    assert "model_interaction_trajectory.schema.json" in schemas
    assert "robot_action_trajectory.schema.json" in schemas
    assert "qwen_sft_sample.schema.json" in schemas
    assert "grpo_group.schema.json" in schemas
    for name in schemas:
        assert (LIB / "schemas" / name).is_file()
    task = _load(LIB / "manifests" / "tasks.json")["tasks"][0]
    mit = task_schemas.empty_model_interaction_trajectory(task, "scene_x")
    rat = task_schemas.empty_robot_action_trajectory(task, "scene_x")
    ev = task_schemas.empty_evaluation_record(task, "scene_x", mit["trajectory_id"], rat["trajectory_id"])
    sft = task_schemas.empty_qwen_sft_sample(task, "scene_x", mit["trajectory_id"])
    grp = task_schemas.empty_grpo_group(task, "scene_x")
    assert task_schemas.validate_schema(mit, schemas["model_interaction_trajectory.schema.json"]) == []
    assert task_schemas.validate_schema(rat, schemas["robot_action_trajectory.schema.json"]) == []
    assert task_schemas.validate_schema(ev, schemas["evaluation_record.schema.json"]) == []
    assert task_schemas.validate_schema(sft, schemas["qwen_sft_sample.schema.json"]) == []
    assert task_schemas.validate_schema(grp, schemas["grpo_group.schema.json"]) == []
    # Trajectories are separate; training eligibility is never granted by default.
    assert "actions" not in mit
    assert "messages" not in rat
    assert sft["metadata"]["suitable_for_training"] is False
    assert mit["metadata"]["executed"] is False and rat["metadata"]["executed"] is False
