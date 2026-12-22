"""Tiny synthetic smoke-test shard (no MuJoCo/AI required) for Colab smoke cells."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .contracts import build_sft_sample
from .exporter import export_clean_dataset


def _fake_session(session_id: str, objective: str, calls: list[dict[str, Any]]) -> dict[str, Any]:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "You are a robotics reasoning agent."},
        {"role": "user", "content": f"Objective: {objective}"},
    ]
    for turn in calls:
        messages.append({
            "role": "assistant", "content": turn.get("text", ""),
            "tool_calls": [{"id": t["id"], "name": t["name"], "arguments": t["arguments"],
                            "parse_error": t.get("parse_error", "")} for t in turn["tools"]],
        })
        for t in turn["tools"]:
            messages.append({
                "role": "tool", "tool_call_id": t["id"], "name": t["name"],
                "content": json.dumps({"ok": t.get("ok", True), "tool": t["name"],
                                       "data": t.get("data", {}), "error": t.get("error")}),
            })
    messages.append({"role": "assistant", "content": "Task complete with verified evidence."})
    return {
        "format": "zion_agent.pov_session.v1",
        "session_id": session_id,
        "objective": objective,
        "status": "ended",
        "stop_reason": "final_answer",
        "system_prompt": "You are a robotics reasoning agent.",
        "system_prompts": ["You are a robotics reasoning agent."],
        "messages": messages,
        "tool_calls": [
            {"id": t["id"], "name": t["name"], "arguments": t["arguments"], "ok": t.get("ok", True),
             "error": t.get("error"), "result": {"ok": t.get("ok", True), "data": t.get("data", {})}}
            for turn in calls for t in turn["tools"]
        ],
        "tools": [{"name": "get_robot_state", "description": "State", "input_schema": {"type": "object"}}],
        "metadata": {"smoke": True},
    }


def make_smoke_episodes() -> list[dict[str, Any]]:
    """Three verified smoke episodes (one per label) with no external media."""
    base = [
        {"id": "c1", "name": "get_robot_state", "arguments": {}, "ok": True,
         "data": {"force_source": "sim_contact", "joint_positions_deg": {"shoulder_pan": 0.0}}},
        {"id": "c2", "name": "get_image", "arguments": {"camera": "overview"}, "ok": True,
         "data": {"format": "jpeg", "llm_images": []}},
    ]
    one = {"id": "one_shot", "name": "get_robot_state", "arguments": {}, "ok": True,
           "data": {"force_source": "sim_contact"}}
    rec = _fake_session("smoke_one", "Observe and verify safely", [{"text": "Plan: check state.", "tools": [one]}])
    auto = _fake_session("smoke_auto", "Adapt to a small slip safely", [{"text": "Plan: inspect grip.", "tools": base}])
    rec_bad = {"id": "bad1", "name": "move_to_pose", "arguments": {"x": 9.0, "y": 9.0, "z": 9.0},
               "ok": False, "error": {"code": "ik_unreachable", "message": "unreachable"}}
    bad = {"id": "bad", "name": "get_robot_state", "arguments": {}, "ok": True, "data": {"force_source": "sim_contact"}}
    rec_recovery = _fake_session(
        "smoke_recovery", "Recover from an unreachable target",
        [{"text": "Plan: try target.", "tools": [rec_bad]},
         {"text": "Plan: re-observe and fix.", "tools": [bad]}],
    )
    ver = {"outcome": "success", "verified": True, "independent": True,
           "checks": [{"id": "verified_success", "passed": True, "evidence": {"smoke": True}}]}
    return [
        {"episode_id": "smoke_one_shot", "label": "one_shot", "scene_id": "smoke_pick_place",
         "task_id": "smoke_pick_place", "skills": ["grasping", "reobservation_verification"],
         "session_record": rec, "verification": ver, "diagnosis": "none",
         "suitable_for_training": True, "review_status": "approved", "reviewer": "smoke_test",
         "approval_source": "smoke_test", "multiview_verified": True,
         "thinking_text": "Plan: check state."},
        {"episode_id": "smoke_autocorrected", "label": "autocorrected", "scene_id": "smoke_pick_place",
         "task_id": "smoke_pick_place", "skills": ["grasping", "failure_recovery"],
         "session_record": auto, "verification": ver, "diagnosis": "slip corrected",
         "cause": "environment_perturbation", "suitable_for_training": True,
         "review_status": "approved", "reviewer": "smoke_test", "approval_source": "smoke_test"},
        {"episode_id": "smoke_recovery", "label": "recovery", "scene_id": "smoke_pick_place",
         "task_id": "smoke_pick_place", "skills": ["grasping", "failure_recovery"],
         "session_record": rec_recovery, "verification": ver, "diagnosis": "bad initial call",
         "masked_tool_call_ids": ["bad1"], "suitable_for_training": True,
         "review_status": "approved", "reviewer": "smoke_test", "approval_source": "smoke_test"},
    ]


def write_smoke_dataset(out_dir: str | Path) -> dict[str, Any]:
    """Export the tiny 3-row smoke dataset with the real clean-room exporter."""
    out = Path(out_dir)
    return export_clean_dataset(
        make_smoke_episodes(), out, allow_short_think=False, require_balanced=True,
        approve_reviewer="smoke_test", approval_source="smoke_test",
        extra_manifest={"smoke_test": True},
    )


def write_smoke_sft_jsonl(path: str | Path) -> int:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    from .exporter import _build_episode_sample
    import shutil
    import tempfile
    tmp = Path(tempfile.mkdtemp(prefix="smoke_sft_"))
    rows = []
    try:
        for ep in make_smoke_episodes():
            sample, _, _ = _build_episode_sample(ep, tmp, allow_short_think=False)
            rows.append(sample)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    with out.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)
