"""Tests for the v2 clean shortest-path exporter, masking, and sanitization audit."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from zion_agent.training.exporter_v2 import (
    DatasetV2Error,
    audit_row_v2,
    export_dataset_v2,
    hygiene_dataset_v2,
)
from zion_agent.training.audit_v2 import audit_dataset_v2

ROOT = Path(__file__).resolve().parents[1]


def _rgb_image(path: Path, color=(30, 140, 220)) -> Path:
    Image.new("RGB", (16, 16), color).save(path, format="JPEG")
    return path


def _session(img: Path, *, extra_text: str = "") -> dict:
    messages = [
        {"role": "user", "content": "Objective: inspect the robot and move safely."},
        {"role": "assistant", "content": "Plan: inspect reported capabilities and state.",
         "tool_calls": [{"id": "c1", "name": "get_robot_capabilities", "arguments": {}},
                        {"id": "c2", "name": "get_robot_state", "arguments": {}}]},
        {"role": "tool", "tool_call_id": "c1", "name": "get_robot_capabilities",
         "content": json.dumps({"ok": True, "tool": "get_robot_capabilities",
                                "data": {"arm_dof": 6, "joint_names": ["j1", "j2"]},
                                "error": None})},
        {"role": "tool", "tool_call_id": "c2", "name": "get_robot_state",
         "content": json.dumps({"ok": True, "tool": "get_robot_state",
                                "data": {"gripper_open_percent": 0.0}, "error": None})},
        {"role": "user", "content": "Images returned by the tool call(s) above: camera view." + extra_text,
         "images": [{"path": str(img), "kind": "camera_image", "media_type": "image/jpeg",
                     "caption": "camera frame"}]},
    ]
    return {
        "session_id": "pov_test_v2",
        "objective": "Inspect the robot and move safely.",
        "messages": messages,
        "system_prompts": ["You are a robot reasoning agent. Inspect get_robot_capabilities first."],
        "system_prompt": "You are a robot reasoning agent. Inspect get_robot_capabilities first.",
        "tools": [],
    }


def _episode(tmp: Path, *, label: str = "one_shot", extra_text: str = "",
             masked_history: list | None = None) -> dict:
    img = _rgb_image(tmp / f"img_{label}.jpg")
    ep = {
        "sample_id": f"demo__{label}",
        "task_id": "demo",
        "label": label,
        "objective": "Inspect the robot and move safely.",
        "final_session_record": _session(img, extra_text=extra_text),
        "masked_history_messages": masked_history or [],
        "seeds": {"random_seed": 1, "numpy_seed": 2, "task_variant_seed": 3, "exploration_seed": 4},
        "shortest_path": {"calls_before": 2, "calls_after": 2},
        "replay_check": {"success": True, "canonical_signature_match": True,
                         "image_sha256_match": True},
        "verification_clean": {"outcome": "success", "verified": True, "independent": True,
                               "checks": [{"id": "ok", "passed": True}]},
    }
    return ep


def test_export_clean_one_shot_v2_copies_media_and_masks_only_tool_calls(tmp_path):
    ep = _episode(tmp_path)
    out = tmp_path / "dataset_v2"
    manifest = export_dataset_v2([ep], out)
    assert manifest["counts"]["total"] == 1
    assert manifest["counts"]["labels"] == {"one_shot": 1, "recovery": 0}
    assert hygiene_dataset_v2(out)["ok"] is True
    row = json.loads((out / "sft.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert audit_row_v2(row) == []
    assert row["messages"][0]["role"] == "system"
    assert row["loss_masks"][0]["train"] is False
    assert row["loss_masks"][2]["train"] is True
    assert row["loss_masks"][2]["train_tool_call_ids"] == ["c1", "c2"]
    assert any(img["path"].startswith("media/") for img in row["images"])
    assert all((out / mf["path"]).is_file() for mf in row["media_files"])
    # Audit script passes with zero banned matches and seed coverage complete.
    audit = audit_dataset_v2(out)
    assert audit["ok"] is True and audit["banned_matches_found"] == 0
    assert all(audit["seed_coverage"].values())
    assert audit["deterministic_replay_all_pass"] is True


def test_export_v2_rejects_banned_simulation_terms_and_robot_brand_in_model_context(tmp_path):
    ep = _episode(tmp_path, extra_text=" simulation mock fallback ReBot B601")
    with pytest.raises(DatasetV2Error) as exc:
        export_dataset_v2([ep], tmp_path / "bad")
    assert "model_facing_audit_failed" == exc.value.code
    assert not (tmp_path / "bad").exists()


def test_export_v2_recovery_masks_failed_history_turns_and_keeps_media_clean(tmp_path):
    failed = [
        {"role": "assistant", "content": "Plan: try the stale target.",
         "tool_calls": [{"id": "c9", "name": "solve_ik",
                         "arguments": {"x": 1.0, "y": 2.0, "z": 3.0}}]},
        {"role": "tool", "tool_call_id": "c9", "name": "solve_ik",
         "content": json.dumps({"ok": False, "tool": "solve_ik", "data": {},
                                "error": {"code": "ik_unreachable", "message": "no solution"}})},
    ]
    ep = _episode(tmp_path, label="recovery", masked_history=failed)
    out = tmp_path / "recovery_ds"
    export_dataset_v2([ep], out)
    row = json.loads((out / "sft.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert row["label"] == "recovery"
    masked = row["metadata"]["masked_tool_call_ids"]
    assert len(masked) == 1
    failed_ann = next(a for a in row["loss_masks"]
                      if masked[0] in (a.get("masked_tool_call_ids") or []))
    assert failed_ann["train"] is False
    assert failed_ann["train_content"] is False
    assert all(seg["mask"] == 0 for seg in failed_ann["loss_segments"])
    # Valid final-path tool calls remain trainable.
    assert any(a["train_tool_call_ids"] for a in row["loss_masks"])
    assert audit_dataset_v2(out)["ok"] is True
    # Recovery history attachments must not leak into clean media.
    assert all("fail" not in mf["path"] for mf in row["media_files"])


def test_audit_detects_banned_terms_in_tool_result_and_absolute_paths(tmp_path):
    ep = _episode(tmp_path)
    out = tmp_path / "injected"
    export_dataset_v2([ep], out)
    row = json.loads((out / "sft.jsonl").read_text(encoding="utf-8").splitlines()[0])
    row["messages"][3]["content"] = row["messages"][3]["content"].replace(
        '"data": {', '"data": {"note": "simulation mock fallback ReBot", ')
    (out / "sft.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    report = audit_dataset_v2(out)
    assert report["ok"] is False
    assert report["banned_matches_found"] > 0


@pytest.mark.skipif(not (ROOT / "datasets" / "grpo_dataset_v2" / "sft.jsonl").is_file(),
                    reason="clean v2 dataset not generated in this checkout")
def test_actual_clean_dataset_v2_passes_sanitization_and_hygiene_audit():
    report = audit_dataset_v2(ROOT / "datasets" / "grpo_dataset_v2")
    assert report["ok"] is True, report["findings"][:10]
    assert report["banned_matches_found"] == 0
    assert report["hygiene_ok"] is True
    assert report["deterministic_replay_all_pass"] is True
    assert all(report["seed_coverage"].values())
    assert set(report["counts"]["labels"]) <= {"one_shot", "recovery"}
    assert "autocorrected" not in report["counts"]["labels"]


def test_dataset_build_checkpoint_roundtrip_and_task_change_invalidates(tmp_path):
    import importlib.util

    script = ROOT / "scripts" / "build_dataset_v2.py"
    spec = importlib.util.spec_from_file_location("build_dataset_v2_checkpoint_test", script)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    task = {"objective": "do something", "cameras": ["cam_a"],
            "pitch_candidates": [135], "yaw_candidates": [0],
            "target_body": "body_a", "action": "grasp_lift"}
    ckpt = mod._checkpoint_path(tmp_path, "demo_task")
    episode = {"sample_id": "demo_task__one_shot", "task_id": "demo_task", "label": "one_shot"}
    diag = {"task_id": "demo_task", "status": "success", "attempts": []}
    mod._write_checkpoint(ckpt, "demo_task", task, episode, diag)
    loaded_ep, loaded_diag = mod._read_checkpoint(ckpt, task)
    assert loaded_ep == episode and loaded_diag == diag
    changed = {**task, "objective": "different objective"}
    assert mod._read_checkpoint(ckpt, changed) == (None, None)


def test_pour_verifier_tilt_evidence_is_reconstructed_from_recorded_messages():
    import math
    from types import SimpleNamespace
    from zion_agent.training.goals_v2 import _recorded_tcp_tilt_after_grasp_deg

    def _tool(name: str, data: dict) -> dict:
        return {"role": "tool", "name": name, "content": json.dumps({"ok": True, "data": data})}

    half = math.radians(40.0) / 2.0
    q_tilt = [math.cos(half), math.sin(half), 0.0, 0.0]
    rec = SimpleNamespace(session_record={"messages": [
        _tool("get_tcp_pose", {"position_m": [0, 0, 0.5], "quaternion_wxyz": [1, 0, 0, 0]}),
        _tool("grasp_object", {"state": "force_reached"}),
        _tool("get_tcp_pose", {"position_m": [0, 0, 0.5], "quaternion_wxyz": [1, 0, 0, 0]}),
        _tool("move_to_pose", {"ok": True}),
        _tool("get_tcp_pose", {"position_m": [0, 0, 0.5], "quaternion_wxyz": q_tilt}),
        _tool("get_tcp_pose", {"position_m": [0, 0, 0.5], "quaternion_wxyz": [1, 0, 0, 0]}),
    ]})
    assert abs(_recorded_tcp_tilt_after_grasp_deg(rec) - 40.0) < 0.1
