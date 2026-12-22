"""Tests for VisionPsy2 training contracts, LoRA targets, rewards, exporter and GRPO env."""

from __future__ import annotations

import json
import re
import zlib
from pathlib import Path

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
from zion_agent.training.dry_run import run_numeric_sft_dry_run
from zion_agent.training.exporter import (
    DatasetHygieneError,
    export_clean_dataset,
    hygiene_check_dataset,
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
from zion_agent.training.smoke import make_smoke_episodes, write_smoke_dataset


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
    assert row["schema"] == "zion_agent.visionpsy2_sft_sample.v1"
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


def test_grpo_prompt_images_only_from_initial_user_message(tmp_path):
    """GRPO prompt images must not leak later/final images from other rollouts."""
    from copy import deepcopy
    from PIL import Image
    episodes = deepcopy(make_smoke_episodes())
    for i, ep in enumerate(episodes):
        img = tmp_path / f"prompt_{i}.jpg"
        Image.new("RGB", (8, 8), (10 + i * 20, 20, 30)).save(img, format="JPEG")
        ep["session_record"]["messages"][1]["images"] = [
            {"path": str(img), "kind": "camera_image", "caption": f"initial {i}"}
        ]
    out = tmp_path / "grpo_prompt_images"
    export_clean_dataset(episodes, out, approve_reviewer="unit_test", approval_source="unit_test")
    groups = [json.loads(line) for line in (out / "grpo.jsonl").read_text().splitlines()]
    assert len(groups) == 1
    prompt_images = groups[0]["prompt"]["images"]
    # Only the first episode's initial user-message image, not all 3 rollouts.
    assert len(prompt_images) == 1
    assert prompt_images[0].startswith("media/smoke_one_shot_")
    sft_rows = [json.loads(line) for line in (out / "sft.jsonl").read_text().splitlines()]
    all_media = {img["path"] for row in sft_rows for img in row["images"]}
    assert set(prompt_images) <= all_media
    assert len(all_media) == 3  # each episode still keeps its own media for SFT


def test_cleanroom_exporter_balance_hygiene_and_trash_rejection(tmp_path):
    episodes = make_smoke_episodes()
    # Unapproved by default -> suitable_for_training stays False.
    manifest = export_clean_dataset(episodes, tmp_path / "unapproved", allow_short_think=False)
    assert manifest["approval"]["all_suitable_for_training"] is False
    assert manifest["approval"]["human_review_required"] is True
    # Explicit approval identity marks rows approved.
    out = tmp_path / "approved"
    manifest = export_clean_dataset(
        episodes, out, allow_short_think=False, approve_reviewer="unit_test",
        approval_source="unit_test", extra_manifest={"source": "test"})
    assert manifest["counts"]["total"] == 3
    assert manifest["counts"]["labels"] == {"one_shot": 1, "autocorrected": 1, "recovery": 1}
    assert manifest["approval"]["all_suitable_for_training"] is True
    report = hygiene_check_dataset(out, require_balanced=True, require_approved=True)
    assert report["ok"] is True and report["balanced"] is True
    # Exact 1/3 balance enforced.
    with pytest.raises(Exception) as exc:
        export_clean_dataset(episodes[:2] + [episodes[0]], tmp_path / "bad_balance")
    assert "Label counts" in str(exc.value) or "unbalanced_labels" in str(exc.value)
    # Failed episode excluded.
    failed = dict(episodes[0], episode_id="failed_ep", verification={"outcome": "failure", "verified": True})
    with pytest.raises(Exception) as exc2:
        export_clean_dataset(episodes[:2] + [failed], tmp_path / "bad_fail")
    assert "failed" in str(exc2.value).lower()
    # Hygiene rejects trash files and standalone masks in the final tree.
    trash = out / "scratch.tmp"
    trash.write_text("debug", encoding="utf-8")
    with pytest.raises(DatasetHygieneError) as exc3:
        hygiene_check_dataset(out, require_balanced=True, require_approved=True)
    assert any("scratch.tmp" in v for v in exc3.value.violations)
    trash.unlink()
    from PIL import Image
    mask = Image.fromarray(((__import__("numpy").zeros((8, 8)) > 0) * 255).astype("uint8"), mode="L")
    mask.save(out / "media" / "standalone_mask.png")
    with pytest.raises(DatasetHygieneError) as exc4:
        hygiene_check_dataset(out, require_balanced=True, require_approved=True)
    assert any("mask" in v.lower() for v in exc4.value.violations)
    (out / "media" / "standalone_mask.png").unlink()
    # Recovery row without masked id rejected.
    bad_rec = dict(episodes[2], masked_tool_call_ids=[])
    with pytest.raises(Exception):
        export_clean_dataset(episodes[:2] + [bad_rec], tmp_path / "bad_rec")
    # Failed episode text in SFT row fails validation.
    row = json.loads((out / "sft.jsonl").read_text().splitlines()[0])
    assert validate_sft_row(row) == []
    rows = [json.loads(line) for line in (out / "sft.jsonl").read_text().splitlines()]
    assert run_numeric_sft_dry_run(rows)["ok"] is True


def test_torch_dry_run_if_torch_available(tmp_path):
    torch = pytest.importorskip("torch")
    from zion_agent.training.dry_run import run_torch_dry_run
    episodes = make_smoke_episodes()
    out = tmp_path / "torch_ds"
    export_clean_dataset(episodes, out, approve_reviewer="dry", approval_source="test")
    rows = [json.loads(line) for line in (out / "sft.jsonl").read_text().splitlines()]
    res = run_torch_dry_run(rows, steps=2)
    assert res["ok"] is True and res["losses"][-1] <= res["losses"][0]


def test_smoke_dataset_writer_helper(tmp_path):
    from zion_agent.training.smoke import write_smoke_sft_jsonl
    p = tmp_path / "smoke.jsonl"
    n = write_smoke_sft_jsonl(p)
    assert n == 3
    rows = [json.loads(line) for line in p.read_text().splitlines()]
    assert [r["metadata"]["label"] for r in rows] == ["one_shot", "autocorrected", "recovery"]
    assert all(validate_sft_row(r) == [] for r in rows)
    dry = run_numeric_sft_dry_run(rows)
    assert dry["ok"] and dry["trainable_tokens"] > 0 and dry["loss_after"] <= dry["loss_before"]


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


def test_scene_recipes_cover_all_registered_scenes():
    from zion_agent.sim.scenes import list_scenes
    from zion_agent.training.scene_recipes import SCENE_RECIPES
    scenes = {s.name for s in list_scenes()}
    assert set(SCENE_RECIPES) == scenes
    allowed = {"grasp_lift", "contact_press", "safe_approach", "button_press",
               "push_contact", "dual_coordinated"}
    for name, rec in SCENE_RECIPES.items():
        assert rec.get("action") in allowed, name
        assert str(rec.get("objective") or "").strip(), name
        for key in ("body", "arm"):
            assert rec.get(key), (name, key)
        assert "scene_object_" not in json.dumps(rec.get("objective", "")).lower()


def test_colab_notebook_placeholders_and_syntax():
    import ast
    from zion_agent.training import lora
    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "train_qwen35_robotics_three_stage_colab.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code) >= 8
    first = "".join(code[0]["source"])
    assert "MODEL_ID" in first and "Qwen/Qwen3.5-0.8B" in first
    assert "CONFIG" in first and "SECRETS" in first
    assert "gabrielbosse1/zion-agent-qwen35-training" in first
    blob = "\n".join("".join(c["source"]) for c in code)
    assert "run_pipeline" in blob and "prepare_data" in blob
    assert "build_qwen35_loss_mask" in blob and "GIT_ASKPASS" in blob
    for cell in code:
        lines = []
        for line in "".join(cell["source"]).splitlines():
            lines.append("pass" if line.lstrip().startswith(("%", "!")) else line)
        ast.parse("\n".join(lines))
    assert lora.T4_LORA_CONFIG["r"] == 16 and lora.T4_LORA_CONFIG["lora_alpha"] == 16

def test_mujoco_grpo_env_reset_step_verify_smoke(tmp_path):
    pytest.importorskip("mujoco")
    from zion_agent.training.grpo_env import MuJoCoGRPOEnv
    env = MuJoCoGRPOEnv(scene="pick_place", scenario_id="grasp_cube",
                        data_dir=tmp_path / "grpo_env", render_width=160, render_height=120)
    try:
        prompt = env.reset()
        assert prompt["scene"] == "pick_place"
        assert "reasoning agent of a robotics harness" in prompt["system_prompt"]
        assert any(t["name"] == "get_robot_state" for t in prompt["tools"])
        assert all("tools" in str(v.get("path", "")) for v in prompt["audit_violations"])
        from zion_agent.sim2real import audit_payload
        assert audit_payload(prompt["messages"]) == []
        out = env.step([
            {"id": "c1", "name": "get_robot_state", "arguments": {}},
            {"id": "c2", "name": "get_image", "arguments": {"camera": "overhead_rgb", "width": 160, "height": 120}},
        ])
        assert out["status"] == "active" and all(r["ok"] for r in out["results"])
        ver = env.verify()
        assert ver["classification"] in ("failure", "inconclusive", "partial_success")
        assert "ground_truth" not in json.dumps(prompt["messages"]).lower()
        # A reset gives a fresh session with no privileged leakage.
        prompt2 = env.reset(objective="Fresh smoke objective")
        assert prompt2["session_id"] != prompt["session_id"]
        assert "Fresh smoke objective" in json.dumps(prompt2["messages"])
    finally:
        env.close()
