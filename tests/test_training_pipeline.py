"""Tests for VisionPsy2 training contracts, LoRA targets, rewards, exporter and GRPO env."""

from __future__ import annotations

import json
import re
import zlib

import pytest

from zion_agent.training.contracts import (
    TrainingContractError,
    build_sft_sample,
    compute_message_loss_masks,
    normalize_label,
    tokenize_with_loss_mask,
    validate_annotations,
    validate_sft_row,
)
from zion_agent.training.lora import (
    LANGUAGE_TARGET_MODULES,
    T4_LORA_CONFIG,
    build_peft_kwargs,
    resolve_lora_targets,
)
from zion_agent.training.rewards import (
    DEFAULT_REWARD_WEIGHTS,
    compute_grpo_group_advantages,
    compute_grpo_rewards,
)


class FakeTokenizer:
    """Deterministic whitespace-offset tokenizer with a Qwen-like chat template."""

    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False):
        lines = []
        for m in messages:
            lines.append(f"<|im_start|>{m['role']}\n{m.get('content', '')}")
            for c in m.get("tool_calls") or []:
                lines.append("<tool_call>\n" + json.dumps(
                    {"name": c.get("name"), "arguments": c.get("arguments")},
                    ensure_ascii=False, separators=(",", ":")) + "\n</tool_call>")
            lines.append("<|im_end|>")
        return "\n".join(lines)

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        ids, offsets = [], []
        for m in re.finditer(r"\S+", text):
            word = m.group(0)
            ids.append((zlib.crc32(word.encode()) % 1000003) + 1)
            offsets.append((m.start(), m.end()))
        out = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out


def _messages(calls_a, calls_b=None, content_a="Plan: observe then act."):
    msgs = [
        {"role": "system", "content": "SYSTEM_PROMPT_SECRET"},
        {"role": "user", "content": "Objective: grasp the red cube safely."},
        {"role": "assistant", "content": content_a, "tool_calls": calls_a},
    ]
    for c in calls_a:
        msgs.append({"role": "tool", "tool_call_id": c["id"], "name": c["name"],
                     "content": json.dumps({"ok": c.get("ok", True), "tool": c["name"],
                                            "data": c.get("data", {}), "error": c.get("error")})})
    if calls_b is not None:
        msgs.append({"role": "assistant", "content": "Plan: recover.", "tool_calls": calls_b})
        for c in calls_b:
            msgs.append({"role": "tool", "tool_call_id": c["id"], "name": c["name"],
                         "content": json.dumps({"ok": c.get("ok", True), "data": c.get("data", {})})})
    msgs.append({"role": "assistant", "content": "Done with verified evidence."})
    return msgs


def test_loss_mask_contract_only_tool_call_tokens_and_recovery_masking():
    good = {"id": "c1", "name": "get_robot_state", "arguments": {}}
    msgs = _messages([good])
    ann = compute_message_loss_masks(msgs, label="one_shot")
    assert validate_annotations(msgs, ann, label="one_shot") == []
    assert ann[0]["train"] is False and ann[1]["train"] is False
    assert ann[2]["train"] is True and ann[2]["train_tool_call_ids"] == ["c1"]
    assert ann[2]["train_content"] is False  # assistant prose is masked by default
    assert ann[3]["train"] is False  # tool response never trains
    assert ann[-1]["train"] is False  # final text masked

    # Token-level with a tokenizer: only the c1 tool-call argument tokens get mask 1.
    arr = tokenize_with_loss_mask(msgs, FakeTokenizer(), label="one_shot")
    assert arr["unlocated_train_calls"] == []
    assert sum(arr["loss_mask"]) > 0
    assert len(arr["loss_mask"]) == len(arr["input_ids"])
    # Decode tokens that are masked 1: all must belong to the tool call JSON, not prompt/tool text.
    text = arr["text"]
    toks = [m for m in re.finditer(r"\S+", text)]
    for i, bit in enumerate(arr["loss_mask"]):
        if bit:
            tok = toks[i].group(0)
            assert tok not in ("SYSTEM_PROMPT_SECRET", "Objective:", "Done", "verified")
            assert "<tool_call>" not in tok
    # Recovery: the bad call is masked, corrected call trained.
    bad = {"id": "bad1", "name": "move_to_pose", "arguments": {"x": 9.0}}
    fixed = {"id": "ok1", "name": "get_robot_state", "arguments": {}}
    rec_msgs = _messages([bad], [fixed])
    ann_r = compute_message_loss_masks(rec_msgs, label="recovery", masked_tool_call_ids=["bad1"])
    assert validate_annotations(rec_msgs, ann_r, label="recovery") == []
    first = ann_r[2]
    assert first["train_tool_call_ids"] == [] and first["masked_tool_call_ids"] == ["bad1"]
    second = next(a for a in ann_r if a["train_tool_call_ids"] == ["ok1"])
    assert second["train"] is True
    tok_r = tokenize_with_loss_mask(rec_msgs, FakeTokenizer(), label="recovery",
                                    masked_tool_call_ids=["bad1"])
    assert tok_r["unlocated_train_calls"] == []
    # Tokens containing the bad coordinate must not be trainable; good call args are.
    toks_r = [m.group(0) for m in re.finditer(r"\S+", tok_r["text"])]
    trained_words = [toks_r[i] for i, b in enumerate(tok_r["loss_mask"]) if b]
    assert not any("9.0" in w for w in trained_words)
    assert any("get_robot_state" in w or "{}" in w for w in trained_words)
    # Missing mask / wrong label fail closed.
    with pytest.raises(TrainingContractError):
        compute_message_loss_masks(rec_msgs, label="recovery")
    with pytest.raises(TrainingContractError):
        compute_message_loss_masks(msgs, label="one_shot", masked_tool_call_ids=["c1"])
    with pytest.raises(TrainingContractError):
        normalize_label("unknown")
    # Optional guarded short think is length-bounded and coupled to tool calls.
    ann_t = compute_message_loss_masks(msgs, label="one_shot", allow_short_think=True)
    assert ann_t[2]["train_content"] is True
    long_msg = _messages([good], content_a="Plan: " + "x" * 500)
    ann_long = compute_message_loss_masks(long_msg, label="one_shot", allow_short_think=True)
    assert ann_long[2]["train_content"] is False


def test_build_sft_sample_refuses_unverified_and_strips_privileged_fields():
    good = {"id": "c1", "name": "get_robot_state", "arguments": {}}
    session = {
        "session_id": "pov_test", "objective": "grasp cube",
        "messages": _messages([good]), "tools": [], "system_prompt": "SYS",
    }
    ver = {"outcome": "success", "verified": True, "checks": []}
    with pytest.raises(TrainingContractError):
        build_sft_sample(session, label="one_shot",
                         verification={"outcome": "failure", "verified": True})
    with pytest.raises(TrainingContractError):
        build_sft_sample(session, label="one_shot",
                         verification={"outcome": "success", "verified": False})
    row = build_sft_sample(session, label="one_shot", verification=ver,
                           scenario={"task_id": "t1", "scene_id": "pick_place"})
    assert row["schema"] == "zion_agent.tool_sft_sample.v1"
    assert row["metadata"]["suitable_for_training"] is False  # default requires explicit approval
    assert validate_sft_row(row) == []
    # Standalone mask media reference rejected.
    row2 = json.loads(json.dumps(row))
    row2["messages"][1]["images"] = [{"path": "/x/perception/masks/m.png", "kind": "mask"}]
    with pytest.raises(TrainingContractError):
        build_sft_sample({**session, "messages": row2["messages"]}, label="one_shot", verification=ver)


def test_build_sft_sample_prepends_system_prompt_when_session_messages_omit_it():
    good = {"id": "c1", "name": "get_robot_state", "arguments": {}}
    session = {
        "session_id": "pov_real_shape", "objective": "grasp cube",
        "system_prompt": "SYSTEM_PROMPT_MUST_BE_MASKED",
        "messages": [
            {"role": "user", "content": "Objective: grasp cube"},
            {"role": "assistant", "content": "Thinking: check state.",
             "tool_calls": [good]},
            {"role": "tool", "tool_call_id": "c1", "name": "get_robot_state",
             "content": json.dumps({"ok": True, "data": {}})},
            {"role": "assistant", "content": "done"},
        ],
        "tools": [],
    }
    row = build_sft_sample(session, label="one_shot", verification={
        "outcome": "success", "verified": True, "checks": []},
        allow_short_think=True)
    assert row["messages"][0] == {"role": "system", "content": "SYSTEM_PROMPT_MUST_BE_MASKED"}
    assert row["loss_masks"][0]["role"] == "system" and row["loss_masks"][0]["train"] is False
    # message indices in images/annotations are aligned after prepending
    assert row["loss_masks"][2]["role"] == "assistant"
    assert row["loss_masks"][2]["train_tool_call_ids"] == ["c1"]
    assert row["loss_masks"][2]["train_content"] is True
    assert validate_sft_row(row) == []


def test_lora_target_module_resolution_and_t4_config():
    names = [
        "model.layers.0.self_attn.q_proj", "model.layers.0.self_attn.k_proj",
        "model.layers.0.self_attn.v_proj", "model.layers.0.self_attn.o_proj",
        "model.layers.0.mlp.gate_proj", "model.layers.0.mlp.up_proj",
        "model.layers.0.mlp.down_proj",
        "model.layers.1.linear_attn.in_proj_qkv", "model.layers.1.linear_attn.in_proj_z",
        "model.layers.1.linear_attn.in_proj_b", "model.layers.1.linear_attn.in_proj_a",
        "model.layers.1.linear_attn.out_proj", "model.layers.1.linear_attn.conv1d",
        "visual.blocks.0.attn.qkv", "visual.blocks.0.attn.proj",
        "visual.blocks.0.mlp.fc1", "visual.blocks.0.mlp.fc2",
        "visual.merger.mlp.0", "visual.merger.mlp.2",
        "model.layers.0.input_layernorm", "visual.blocks.0.norm1",
    ]
    res = resolve_lora_targets(names, include_vision=True)
    assert set(res["language"]) >= {
        "model.layers.0.self_attn.q_proj", "model.layers.0.mlp.down_proj"}
    assert "model.layers.1.linear_attn.in_proj_qkv" in res["linear_attention"]
    assert "model.layers.1.linear_attn.out_proj" in res["linear_attention"]
    assert "visual.blocks.0.attn.qkv" in res["vision"]
    assert "visual.merger.mlp.0" in res["vision"]
    assert "model.layers.0.input_layernorm" not in res["target_modules"]
    assert res["counts"]["total"] == len(res["target_modules"])
    no_vis = resolve_lora_targets(names, include_vision=False)
    assert no_vis["vision"] == [] and no_vis["vision_adapters_enabled"] is False
    assert T4_LORA_CONFIG["r"] == 16 and T4_LORA_CONFIG["lora_alpha"] == 16
    assert T4_LORA_CONFIG["lora_dropout"] == 0.0
    assert T4_LORA_CONFIG["use_gradient_checkpointing"] == "unsloth"
    kwargs = build_peft_kwargs(names, include_vision=True)
    assert kwargs["rank"] == 16 and kwargs["alpha"] == 16
    assert kwargs["peft_kwargs"]["target_modules"] == res["target_modules"]
    assert kwargs["vision_adapters_enabled"] is True
    with pytest.raises(ValueError):
        build_peft_kwargs(["visual.blocks.0.attn.qkv"], include_vision=True)


def test_grpo_rewards_and_advantages_are_verification_backed():
    trace = [
        {"name": "get_image", "arguments": {"camera": "cam_robot_pov"}, "ok": True},
        {"name": "inspect_multiview", "arguments": {"cameras": ["cam_robot_pov", "cam_oblique"]}, "ok": True},
        {"name": "verify_grasp", "arguments": {}, "ok": True, "result": {"data": {"confirmed": True}}},
    ]
    good = compute_grpo_rewards(
        tool_trace=trace, verification={"outcome": "success", "verified": True},
        telemetry={"contact_force_n": 2.0, "damage": {"damaged": False}, "overload": False},
        thinking_text="Plan: observe POV, verify external view, then grasp.", label="one_shot")
    assert good["rewards"]["task_success"] == 1.0
    assert good["rewards"]["independent_verification"] == 1.0
    assert good["rewards"]["safety"] == 1.0
    assert good["rewards"]["multiview_verification"] > 0
    assert good["total"] > 0
    # Unverified success claim gets no task/verification reward.
    self_claim = compute_grpo_rewards(
        tool_trace=trace, verification={"outcome": "failure", "verified": False},
        telemetry={"damage": {"damaged": False}})
    assert self_claim["rewards"]["task_success"] == 0.0
    assert self_claim["rewards"]["independent_verification"] == 0.0
    assert self_claim["total"] < good["total"]
    # Damage/overload penalised.
    damaged = compute_grpo_rewards(
        tool_trace=trace, verification={"outcome": "success", "verified": True},
        telemetry={"contact_force_n": 60.0, "damage": {"damaged": True}, "overload": True})
    assert damaged["rewards"]["safety"] == -1.0
    assert damaged["total"] < good["total"]
    # Invalid schema call lowers schema validity.
    invalid = compute_grpo_rewards(
        tool_trace=[{"name": "move_to_pose", "arguments": {}, "ok": False,
                     "error": {"code": "invalid_arguments"}}],
        verification={"outcome": "failure", "verified": False})
    assert invalid["rewards"]["tool_schema_validity"] == 0.0
    rec = compute_grpo_rewards(
        tool_trace=[{"name": "move_to_pose", "arguments": {}, "ok": False},
                    {"name": "get_image", "arguments": {"camera": "cam_oblique"}, "ok": True},
                    {"name": "verify_grasp", "arguments": {}, "ok": True,
                     "result": {"data": {"confirmed": True}}}],
        verification={"outcome": "success", "verified": True}, label="recovery")
    assert rec["rewards"]["recovery_adaptation"] == 1.0
    adv = compute_grpo_group_advantages([{"total": 1.0}, {"total": 0.0}, {"total": -1.0}])
    assert round(sum(r["advantage"] for r in adv), 6) == 0.0
    assert adv[0]["advantage"] > adv[1]["advantage"] > adv[2]["advantage"]
    assert set(DEFAULT_REWARD_WEIGHTS) >= {"task_success", "safety", "tool_schema_validity"}


def test_task_scene_robot_excludes_allow_shoulder_pan_motion(tmp_path):
    """Regression: generated task scenes must include adjacent-link excludes."""
    pytest.importorskip("mujoco")
    from zion_agent.app import HarnessApp
    from zion_agent.config import AppConfig
    cfg = AppConfig()
    cfg.robot = "sim://rebot_b601_rs/pcb_snap_case"
    cfg.storage.data_dir = str(tmp_path / "data")
    cfg.storage.config_file = str(tmp_path / "data" / "config.yaml")
    cfg.sim.render_width = 160
    cfg.sim.render_height = 120
    cfg.perception.provider = "fallback"
    cfg.vla.backend = "none"
    app = HarnessApp(cfg)
    app.start()
    try:
        app.call_tool("move_ready", {}, origin="test")
        res = app.call_tool("move_to_joints", {"positions": {"shoulder_pan": 20.0}, "duration_s": 0.4}, origin="test")
        assert res.ok and (res.data or {}).get("reached") is True
        assert abs(app.robot.get_state().joint_positions_deg["shoulder_pan"] - 20.0) < 1.0
    finally:
        app.shutdown()


