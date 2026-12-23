"""Training dataset pipeline tests: preservation, review labels, export formats, media linking."""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

from zion_agent.testing.training_data import TrainingDataset, TrainingDatasetError


def _make_session(tmp_path, *, success=True, recovered=False, code_policy=True):
    data_dir = tmp_path / "data"
    obs = data_dir / "observations"
    obs.mkdir(parents=True, exist_ok=True)
    rgb = np.zeros((20, 30, 3), dtype=np.uint8)
    rgb[:, :, 2] = 200
    img_path = obs / "img.jpg"
    Image.fromarray(rgb, mode="RGB").save(img_path, format="JPEG")
    depth_path = obs / "depth.npy"
    np.save(depth_path, np.full((20, 30), 0.7, dtype=np.float32))
    tool_calls = []
    if recovered:
        tool_calls.append(
            {
                "id": "v0",
                "name": "verify_grasp",
                "arguments": {"object_prompt": "red cube"},
                "ok": True,
                "duration_ms": 5.0,
                "result": {"ok": True, "data": {"confirmed": False, "verification": {"confirmed": False}}},
                "turn_index": 0,
            }
        )
    if code_policy:
        policy_result = {
            "ok": True,
            "result": {"done": True},
            "result_repr": "{'done': True}",
            "stdout": "hi\n",
            "error": None,
            "duration_ms": 12.0,
            "timed_out": False,
            "tool_calls": ["get_robot_state"],
            "model_queries": [],
            "tool_exchanges": [
                {
                    "name": "get_robot_state",
                    "arguments": {},
                    "result": {"ok": True, "data": {"joint_positions_deg": {"shoulder_pan": 0.0}}},
                    "script_config": {"is_default": True},
                }
            ],
            "script_config_history": [
                {"phase": "initial", "config": {"is_default": True}},
                {"phase": "final", "config": {"is_default": True}},
            ],
            "robot_state_before": {"joint_positions_deg": {"shoulder_pan": 0.0}},
            "robot_state_after": {"joint_positions_deg": {"shoulder_pan": 2.0}},
            "execution_environment": {
                "sandbox": "restricted_child_process",
                "allowed_imports": ["math"],
                "exposed_tools": ["get_robot_state"],
            },
            "code": "s = get_robot_state()\n{'done': True}",
        }
        tool_calls.append(
            {
                "id": "p1",
                "name": "execute_python",
                "arguments": {"code": "s = get_robot_state()\n{'done': True}"},
                "ok": True,
                "duration_ms": 15.0,
                "result": {"ok": True, "data": policy_result},
                "turn_index": 0,
            }
        )
    if recovered or success:
        tool_calls.append(
            {
                "id": "m1",
                "name": "get_image",
                "arguments": {"camera": "overhead"},
                "ok": True,
                "duration_ms": 3.0,
                "result": {
                    "ok": True,
                    "data": {
                        "camera": "overhead",
                        "saved_path": str(img_path),
                        "llm_images": [{"path": str(img_path), "kind": "camera_image", "caption": "overhead image"}],
                    },
                },
                "turn_index": 0,
            }
        )
        tool_calls.append(
            {
                "id": "d1",
                "name": "get_depth_map",
                "arguments": {"camera": "overhead"},
                "ok": True,
                "duration_ms": 2.0,
                "result": {"ok": True, "data": {"camera": "overhead", "npy_path": str(depth_path), "units": "metres"}},
                "turn_index": 0,
            }
        )
    messages = [
        {"role": "user", "content": "Objective: grasp the red cube and verify."},
        {
            "role": "assistant",
            "content": "I'll execute a policy.",
            "tool_calls": [
                {
                    "id": t["id"],
                    "name": t["name"],
                    "arguments": t["arguments"],
                    "raw_arguments": None,
                    "parse_error": "",
                }
                for t in tool_calls
            ],
        },
    ]
    for t in tool_calls:
        messages.append(
            {"role": "tool", "tool_call_id": t["id"], "name": t["name"], "content": json.dumps(t["result"])}
        )
    messages.append(
        {
            "role": "user",
            "content": "Images returned by the tool call(s) above",
            "images": [
                {
                    "media_type": "image/jpeg",
                    "data": "AAAA" * 50,
                    "path": str(img_path),
                    "kind": "camera_image",
                    "caption": "overhead",
                }
            ],
        }
    )
    messages.append({"role": "assistant", "content": "Task complete." if success else "Could not complete."})
    record = {
        "format": "zion_agent.pov_session.v1",
        "session_id": "pov_test_123",
        "kind": "manual",
        "objective": "grasp the red cube and verify.",
        "status": "ended",
        "stop_reason": "final_answer",
        "final_text": "Task complete." if success else "Could not complete.",
        "created_at": 100.0,
        "started_at": 101.0,
        "updated_at": 110.0,
        "ended_at": 111.0,
        "messages": messages,
        "system_prompts": ["SYSTEM PROMPT COPY"],
        "system_prompt": "SYSTEM PROMPT COPY",
        "tools": [
            {
                "name": "get_image",
                "description": "Get image",
                "input_schema": {"type": "object", "properties": {}},
                "category": "observation",
                "side_effects": "",
                "returns": "",
            }
        ],
        "tool_schema_version": {"harness_version": "0.1.0", "prompt_sha256": "abc", "tools_sha256": "def"},
        "tool_calls": tool_calls,
        "usage": {"available": False},
        "usage_records": [],
        "environment_initial": {"mode": "lightweight"},
        "context_payload": {"objective": "grasp the red cube"},
        "metadata": {"manual": True},
    }
    return record, data_dir


def test_confirmed_success_requires_human_review_and_exports_qwen_sft(tmp_path):
    record, data_dir = _make_session(tmp_path, success=True)
    ds = TrainingDataset(data_dir / "training_dataset.db", data_dir)
    sample = ds.add_sample(
        record,
        verification={"outcome": "success", "verified": True, "checks": []},
        classification="success",
        scenario={"id": "grasp_cube", "name": "Grasp cube"},
        run_id="run_1",
        episode_id="ep_1",
    )
    assert sample["confirmation_status"] == "confirmed_successful"
    assert sample["review_status"] == "unreviewed"
    assert sample["suitable_for_training"] is False
    assert sample["excluded_from_training"] is False
    assert "verified_success" in sample["quality_labels"]
    assert "contains_code_policy" in sample["quality_labels"] and "multimodal" in sample["quality_labels"]
    # Media is linked by reference, never duplicated into the DB; exact result data preserved.
    media_paths = {m["path"] for m in sample["media_manifest"]}
    assert str(data_dir / "observations" / "img.jpg") in media_paths
    assert str(data_dir / "observations" / "depth.npy") in media_paths
    assert all(m["reference_only"] and not m["duplicated_in_dataset"] for m in sample["media_manifest"])
    # Image base64 is omitted from dataset payload with an explicit marker + linked path.
    img_msg = [m for m in sample["messages"] if m.get("images")][0]
    assert img_msg["images"][0]["data_omitted_for_dataset"] is True
    assert img_msg["images"][0]["linked_path"].endswith("img.jpg")
    assert "data" not in img_msg["images"][0]
    # Code-as-policy source, intermediate calls, config history and robot state preserved.
    pol = sample["code_policies"][0]
    assert pol["source_code"].startswith("s = get_robot_state()")
    assert pol["tool_exchanges"][0]["name"] == "get_robot_state"
    assert len(pol["script_config_history"]) == 2
    assert pol["robot_state_before"]["joint_positions_deg"]["shoulder_pan"] == 0.0
    assert pol["execution_environment"]["allowed_imports"] == ["math"]
    # Duplicate ingestion is idempotent by source key.
    dup = ds.add_sample(
        record, verification={"outcome": "success", "verified": True}, classification="success", run_id="run_1"
    )
    assert dup["id"] == sample["id"] and len(ds.list_samples()) == 1

    # Not exported before human approval.
    pre = ds.export_qwen_sft(tmp_path / "pre_export")
    assert pre["rows"] == 0 and pre["excluded_rows"] == 1
    # Approve as human reviewer; label/history recorded.
    reviewed = ds.review(sample["id"], reviewer="alice", decision="approve", notes="checked trajectory")
    assert reviewed["review_status"] == "approved" and reviewed["suitable_for_training"] is True
    assert "human_reviewed" in reviewed["quality_labels"] and "suitable_for_training" in reviewed["quality_labels"]
    assert reviewed["review_history"][-1]["reviewer"] == "alice"
    out = ds.export_qwen_sft(tmp_path / "qwen_export")
    assert out["rows"] == 1 and out["excluded_rows"] == 0 and out["media_duplicated"] is False
    rows = [json.loads(line) for line in (tmp_path / "qwen_export" / "qwen_sft.jsonl").read_text().splitlines()]
    row = rows[0]
    assert row["id"] == sample["id"]
    assert row["messages"][0] == {"role": "system", "content": "SYSTEM PROMPT COPY"}
    assert row["messages"][1] == {"role": "user", "content": "Objective: grasp the red cube and verify."}
    assert row["messages"][2]["tool_calls"][0]["type"] == "function"
    assert row["messages"][2]["tool_calls"][0]["function"]["name"] == "execute_python"
    assert json.loads(row["messages"][2]["tool_calls"][0]["function"]["arguments"])["code"].startswith(
        "s = get_robot_state"
    )
    assert any(m["role"] == "tool" and m["tool_call_id"] == "p1" for m in row["messages"])
    assert row["tools"][0]["type"] == "function" and row["tools"][0]["function"]["name"] == "get_image"
    assert row["images"][0]["path"].endswith("img.jpg")
    assert "data" not in row["images"][0]
    assert row["metadata"]["confirmation_status"] == "confirmed_successful"
    assert row["metadata"]["versions"]["prompt_sha256"] == "abc"
    assert row["metadata"]["episode_id"] == "ep_1"
    # No media files are copied into export directory.
    exported_files = [p.suffix.lower() for p in (tmp_path / "qwen_export").rglob("*") if p.is_file()]
    assert ".jpg" not in exported_files and ".npy" not in exported_files


def test_failures_and_unverified_claims_are_preserved_but_excluded_from_training(tmp_path):
    record, data_dir = _make_session(tmp_path, success=False)
    ds = TrainingDataset(data_dir / "training_dataset.db", data_dir)
    failed = ds.add_sample(
        record, verification={"outcome": "failure", "verified": True, "checks": []}, classification="failure"
    )
    assert failed["confirmation_status"] == "failed"
    assert "failure_preserved" in failed["quality_labels"]
    assert failed["suitable_for_training"] is False
    with pytest.raises(TrainingDatasetError) as exc:
        ds.review(failed["id"], reviewer="bob", decision="approve")
    assert exc.value.code == "invalid_review"
    rej = ds.review(failed["id"], reviewer="bob", decision="reject", notes="bad trajectory")
    assert rej["review_status"] == "rejected" and rej["excluded_from_training"] is True
    assert rej["suitable_for_training"] is False
    # A model claim without verified evidence is inconclusive, never confirmed.
    unverified = ds.add_sample(
        {**record, "session_id": "pov_unverified"},
        verification={"outcome": "success", "verified": False, "checks": []},
        classification="success",
        run_id="run_u",
    )
    assert unverified["confirmation_status"] == "inconclusive"
    assert unverified["suitable_for_training"] is False
    with pytest.raises(TrainingDatasetError):
        ds.review(unverified["id"], reviewer="bob", decision="approve")
    out = ds.export_qwen_sft(tmp_path / "export_none")
    assert out["rows"] == 0 and out["excluded_rows"] == 2
    # Failures remain inspectable and are not deleted.
    assert ds.get_sample(failed["id"])["diagnosis"] is None
    assert len(ds.get_reviews(failed["id"])) == 1
    excluded = [json.loads(l) for l in (tmp_path / "export_none" / "excluded.jsonl").read_text().splitlines()]
    assert {e["id"] for e in excluded} == {failed["id"], unverified["id"]}
    # Invalid review arguments rejected cleanly.
    with pytest.raises(TrainingDatasetError):
        ds.review(failed["id"], reviewer="", decision="reject")
    with pytest.raises(TrainingDatasetError):
        ds.review(failed["id"], reviewer="bob", decision="approve_now")


def test_recovery_label_and_review_correction_history(tmp_path):
    record, data_dir = _make_session(tmp_path, success=True, recovered=True)
    ds = TrainingDataset(data_dir / "training_dataset.db", data_dir)
    recovered = ds.add_sample(
        record,
        verification={"outcome": "success", "verified": True, "checks": []},
        classification="successful_with_recovery",
        run_id="run_rec",
    )
    assert recovered["confirmation_status"] == "successful_with_recovery"
    assert "recovered" in recovered["quality_labels"]
    assert ds.review(recovered["id"], reviewer="carol", decision="approve")["suitable_for_training"] is True
    # Human correction can change labels and revoke training suitability with full history.
    corr = ds.review(
        recovered["id"],
        reviewer="carol",
        decision="correct",
        corrections={
            "confirmation_status": "failed",
            "quality_labels": ["human_reviewed", "excluded"],
            "notes": "recovered path was not reproducible",
        },
        notes="manual correction",
    )
    assert corr["confirmation_status"] == "failed"
    assert corr["suitable_for_training"] is False and corr["excluded_from_training"] is True
    assert corr["review_history"][-1]["decision"] == "correct"
    assert corr["review_history"][-1]["prev_state"]["confirmation_status"] == "successful_with_recovery"
    with pytest.raises(TrainingDatasetError):
        ds.review(
            recovered["id"],
            reviewer="carol",
            decision="correct",
            corrections={"confirmation_status": "definitely_not_valid"},
        )


def test_export_all_and_lerobot_compatible_links(tmp_path):
    record, data_dir = _make_session(tmp_path, success=True)
    ds = TrainingDataset(data_dir / "training_dataset.db", data_dir)
    s = ds.add_sample(
        record,
        verification={"outcome": "success", "verified": True, "checks": []},
        classification="success",
        episode_id="ep_linked",
        run_id="r_export",
    )
    ds.review(s["id"], reviewer="dave", decision="approve")

    class FakeRecorder:
        def __init__(self):
            self.calls = []

        def export_lerobot(self, out_dir, episode_ids=None):
            self.calls.append({"out_dir": str(out_dir), "episode_ids": list(episode_ids or [])})
            return {"format": "jsonl", "episodes": len(list(episode_ids or [])), "validated_with_lerobot_loader": False}

    rec = FakeRecorder()
    manifest = ds.export_all(tmp_path / "all_export", recorder=rec)
    assert manifest["format"] == "zion_agent.training_export.v1"
    assert manifest["counts"]["total"] == 1 and manifest["counts"]["suitable_for_training"] == 1
    assert manifest["qwen_sft"]["rows"] == 1
    assert rec.calls and rec.calls[0]["episode_ids"] == ["ep_linked"]
    assert manifest["lerobot"]["lerobot_export"]["conversation_dataset_separate"] is True
    files = {p.name for p in (tmp_path / "all_export").rglob("*") if p.is_file()}
    assert {"manifest.json", "qwen_sft.jsonl", "qwen_sft_info.json", "lerobot_compat.json"} <= files
    # Conversation export is kept separate from the LeRobot action dataset.
    compat = json.loads((tmp_path / "all_export" / "lerobot_compat.json").read_text())
    assert compat["links"][0]["episode_id"] == "ep_linked"
    assert "not capture LLM conversation" in compat["conversation_export"]["note"]
    # Without a recorder, compatible manifest still documents the link honestly.
    m2 = ds.export_lerobot_compatible(tmp_path / "no_recorder")
    assert m2["lerobot_export"]["exported"] is False
    assert "No linked recorded episodes" in m2["lerobot_export"]["reason"]
