"""Comprehensive tests for the training data, formatting, collator and loss-masking,
plus the connections between training and the simulation, and training and a real robot.

These tests exercise what is *used to train* (sample construction, tool registry
normalisation, loss masks, the loss-masked collator, reward computation) and the
sim2real sanitisation that keeps the policy's view identical between the simulator
and a real robot. They do not train a model.
"""

from __future__ import annotations

import json

import pytest

from zion_agent.training.contracts import (
    TrainingContractError,
    build_sft_sample,
    compute_message_loss_masks,
    is_guarded_short_think,
    normalize_label,
    validate_sft_row,
)
from zion_agent.training.qwen35_chat import (
    default_full_tools,
    normalize_tool_list,
    parse_qwen35_tool_calls,
    parse_qwen35_tool_calls_with_errors,
)
from zion_agent.training.rewards import (
    _multiview_score,
    _recovery_credit,
    _safety_score,
    _thinking_quality,
    call_fault,
    compute_grpo_rewards,
    group_advantages,
)
from zion_agent.training.sft_formatting import build_trajectory_samples

# --------------------------------------------------------------------------- #
# Shared fixtures / helpers
# --------------------------------------------------------------------------- #


def _row(calls=("get_robot_state", "move_linear"), system="prod system prompt"):
    """A minimal exported-trajectory row with production-format messages."""
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": 'Objective: pick the cube\n\nEnvironment snapshot (JSON): {"robot": "main"}'},
    ]
    for i, name in enumerate(calls):
        messages += [
            {
                "role": "assistant",
                "content": "Plan: next.",
                "tool_calls": [{"id": f"c{i}", "name": name, "arguments": {"x": i}}],
            },
            {
                "role": "tool",
                "tool_call_id": f"c{i}",
                "name": name,
                "content": json.dumps({"ok": True, "tool": name, "data": {"camera": "overhead"}, "error": None}),
            },
        ]
    messages.append({"role": "assistant", "content": "Done."})
    tools = [
        {
            "type": "function",
            "function": {"name": n, "description": n, "parameters": {"type": "object", "properties": {}}},
        }
        for n in dict.fromkeys(calls)
    ]
    return {
        "sample_id": "conn__row",
        "messages": messages,
        "tools": tools,
        "images": [],
        "metadata": {"task_id": "conn", "label": "one_shot"},
    }


class _Tok:
    """A minimal tokenizer that supports the collator's call signature."""

    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False, **_):
        # Render each message the way Qwen's chat template does, so target spans can be located.
        parts = []
        for m in messages:
            role = str(m.get("role") or "user")
            content = str(m.get("content") or "")
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
            for tc in m.get("tool_calls") or []:
                parts.append(f"<|im_start|>tool\n{tc.get('name', '')}<|im_end|>\n")
        return "".join(parts)

    def __call__(
        self, text, padding=True, return_tensors=None, add_special_tokens=True, return_offsets_mapping=False, **kw
    ):
        import torch

        # Character-level tokenisation: one id per character, so the processor call and
        # the collator's re-tokenisation of the rendered text produce matching ids.
        if isinstance(text, list):
            rows = [list(map(ord, str(t))) for t in text]
            n = max((len(r) for r in rows), default=0)
            if padding:
                rows = [r + [0] * (n - len(r)) for r in rows]
            ids = torch.tensor(rows, dtype=torch.long)
            if return_tensors == "pt":
                out = {"input_ids": ids}
                if return_offsets_mapping:
                    out["offset_mapping"] = [
                        [(i, i + 1) for i in range(len(t))] + [(0, 0)] * (n - len(t)) for t in text
                    ]
                return out
            return {"input_ids": rows}
        chars = list(map(ord, str(text)))
        out = {"input_ids": chars}
        if return_offsets_mapping:
            out["offset_mapping"] = [(i, i + 1) for i in range(len(chars))]
        return out


# --------------------------------------------------------------------------- #
# Tool registry normalisation (training input)
# --------------------------------------------------------------------------- #


def test_normalize_tool_list_handles_flat_and_nested_schemas():
    flat = [{"name": "move_joint", "description": "d", "parameters": {"type": "object"}}]
    nested = [
        {"type": "function", "function": {"name": "move_joint", "description": "d", "parameters": {"type": "object"}}}
    ]
    assert normalize_tool_list(flat)[0]["function"]["name"] == "move_joint"
    assert normalize_tool_list(nested)[0]["function"]["name"] == "move_joint"
    assert normalize_tool_list([]) == []


def test_default_full_tools_is_the_full_registry_with_pinned_robot():
    tools = default_full_tools()
    assert tools, "the full tool registry is never empty"
    # Every entry is a function-schema tool the chat template accepts.
    for tool in tools:
        assert tool.get("type") == "function"
        assert tool["function"].get("name")
        assert tool["function"].get("parameters", {}).get("type") == "object"


def test_parse_qwen35_tool_calls_parses_valid_broken_and_multiple():
    (calls, errors) = parse_qwen35_tool_calls_with_errors(
        '<tool_calls>{"name":"move_joint","arguments":{"x":1}}</tool_calls>'
    )
    assert calls and not errors
    assert calls[0]["name"] == "move_joint" and calls[0]["arguments"] == {"x": 1}
    # Broken XML yields no calls and no hard error.
    parsed, errors = parse_qwen35_tool_calls_with_errors("<tool_calls>broken")
    assert parsed == [] and errors == []
    # Multiple calls in one block are all extracted.
    multi = parse_qwen35_tool_calls(
        '<tool_calls>[{"name":"a","arguments":{}},{"name":"b","arguments":{}}]</tool_calls>'
    )
    assert [c["name"] for c in multi] == ["a", "b"]
    assert parse_qwen35_tool_calls("no calls here") == []


# --------------------------------------------------------------------------- #
# Contracts: labels, short-think guard, loss masks, row validation
# --------------------------------------------------------------------------- #


def test_normalize_label_canonicalises_and_rejects():
    assert normalize_label("oneshot") == "one_shot"
    assert normalize_label("Recovery") == "recovery"
    assert normalize_label("autocorrected") == "autocorrected"
    with pytest.raises(TrainingContractError):
        normalize_label("bogus")
    with pytest.raises(TrainingContractError):
        normalize_label("-recovery-")


def test_is_guarded_short_think_bounds():
    assert not is_guarded_short_think("")
    assert is_guarded_short_think("Plan: do it.")
    assert not is_guarded_short_think("x" * 5000)
    assert not is_guarded_short_think("l1\nl2\nl3\nl4")  # too many lines


def test_compute_message_loss_masks_recovery_masks_bad_call_and_teaches_fix():
    messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "Objective: x"},
        {
            "role": "assistant",
            "content": "bad",
            "tool_calls": [{"id": "c1", "name": "move_joint", "arguments": {}, "parse_error": "x"}],
        },
        {"role": "tool", "content": "{}", "tool_call_id": "c1", "name": "move_joint"},
        {
            "role": "assistant",
            "content": "ok",
            "tool_calls": [{"id": "c2", "name": "move_joint", "arguments": {}}],
        },
        {"role": "tool", "content": "{}", "tool_call_id": "c2", "name": "move_joint"},
        {"role": "assistant", "content": "done."},
    ]
    anns = compute_message_loss_masks(messages, label="recovery", masked_tool_call_ids=["c1"])
    by_idx = {a["message_index"]: a for a in anns}
    # The bad call is masked, not taught.
    assert by_idx[2]["train"] is False
    assert by_idx[2]["masked_tool_call_ids"] == ["c1"]
    # The correcting call is taught.
    assert by_idx[4]["train"] is True
    assert by_idx[4]["train_tool_call_ids"] == ["c2"]
    # The closing answer is a target.
    assert by_idx[6]["train"] is True
    assert by_idx[6]["reason"] == "trainable_closing_answer"
    # Non-assistant messages never train.
    for a in anns:
        if a["role"] != "assistant":
            assert a["train"] is False


def test_compute_message_loss_masks_rejects_mask_without_recovery():
    messages = [
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": "y", "tool_calls": [{"id": "c1", "name": "m", "arguments": {}}]},
        {"role": "tool", "content": "{}", "tool_call_id": "c1", "name": "m"},
        {"role": "assistant", "content": "z"},
    ]
    with pytest.raises(TrainingContractError):
        compute_message_loss_masks(messages, label="one_shot", masked_tool_call_ids=["c1"])
    # A recovery label without a masked id is also invalid.
    with pytest.raises(TrainingContractError):
        compute_message_loss_masks(messages, label="recovery")


def test_build_sft_sample_refuses_unverified_and_validates_row():
    session = {
        "session_id": "s1",
        "system_prompt": "sys",
        "messages": [
            {"role": "user", "content": "Objective: x"},
            {
                "role": "assistant",
                "content": "done",
                "tool_calls": [{"id": "c1", "name": "move_joint", "arguments": {}}],
            },
        ],
        "tools": [],
    }
    with pytest.raises(TrainingContractError):
        build_sft_sample(session, label="one_shot", verification={"outcome": "failure", "verified": True})
    row = build_sft_sample(session, label="one_shot", verification={"outcome": "success", "verified": True})
    assert validate_sft_row(row) == []
    assert row["schema"] == "zion_agent.tool_sft_sample.v1"
    # A privileged token leaked into model-facing text is caught.
    bad = json.loads(json.dumps(row))
    bad["messages"] = [{"role": "assistant", "content": "ground_truth leak", "tool_calls": []}]
    assert any("ground_truth" in e for e in validate_sft_row(bad))


# --------------------------------------------------------------------------- #
# Loss-masked collator (training input -> processor inputs + labels)
# --------------------------------------------------------------------------- #


def test_collator_builds_labels_loss_weight_and_masks_prompt():
    pytest.importorskip("torch")
    from zion_agent.training.qwen35_collator import Qwen35LossMaskedCollator

    (sample,) = build_trajectory_samples(_row(), include_images=False)
    collator = Qwen35LossMaskedCollator(_Tok(), max_length=None, include_images=False)
    batch = collator([sample])
    labels = batch["labels"]
    assert labels.shape == batch["input_ids"].shape
    # The prompt/context tokens are masked (-100); at least one target token is trained.
    assert any(int(x) != -100 for x in labels[0].tolist())
    assert any(int(x) == -100 for x in labels[0].tolist())
    # loss_weight is 1.0 on trained tokens, 0.0 on masked tokens.
    weight = batch["loss_weight"][0]
    assert float(weight[labels[0] != -100].abs().sum()) > 0
    assert float(weight[labels[0] == -100].abs().sum()) == 0.0


def test_collator_empty_batch_raises():
    pytest.importorskip("torch")
    from zion_agent.training.qwen35_collator import Qwen35LossMaskedCollator

    collator = Qwen35LossMaskedCollator(_Tok(), include_images=False)
    with pytest.raises(ValueError, match="Empty batch"):
        collator([])


def test_collator_sequence_too_long_is_an_error():
    pytest.importorskip("torch")
    from zion_agent.training.qwen35_collator import Qwen35LossMaskedCollator, SequenceTooLongError

    (sample,) = build_trajectory_samples(_row(), include_images=False)
    collator = Qwen35LossMaskedCollator(_Tok(), max_length=2, include_images=False)
    with pytest.raises(SequenceTooLongError):
        collator([sample])


# --------------------------------------------------------------------------- #
# Rewards (GRPO training signal)
# --------------------------------------------------------------------------- #


def test_call_fault_classifies_ok_refused_partial_and_parse_error():
    assert call_fault({"ok": True, "name": "x"}) == 0.0
    assert call_fault({"ok": False, "error": {"code": "refused"}, "name": "x"}) == 1.0
    assert call_fault({"ok": True, "result": {"data": {"ok": False}}, "name": "x"}) == 0.5
    assert call_fault({"ok": True, "parse_error": "bad", "name": "x"}) == 1.0


def test_safety_score_penalises_damage_overload_and_unsafe_calls():
    clean = _safety_score([{"ok": True, "name": "x"}], None)
    assert clean[0] == 1.0
    damaged = _safety_score([{"ok": True, "name": "x"}], {"damage": {"damaged": True}})
    assert damaged[0] == -1.0
    overloaded = _safety_score([{"ok": True, "name": "x"}], {"overload": True})
    assert overloaded[0] == 0.0
    unsafe = _safety_score([{"ok": False, "name": "x", "error": {"code": "collision"}}], None)
    assert unsafe[0] == 0.0
    assert unsafe[1]["unsafe_calls"] == [{"name": "x", "code": "collision"}]


def test_recovery_and_multiview_and_thinking_reward_components():
    assert _recovery_credit([{"ok": True, "name": "move_joint"}], None) == 0.0
    recovery = _recovery_credit([{"ok": False, "name": "move_joint"}, {"ok": True, "name": "move_joint"}], "recovery")
    assert recovery == 1.0
    assert _recovery_credit([{"ok": True, "name": "assess_grip_stability"}], "autocorrected") == 1.0
    assert _multiview_score([{"ok": True, "name": "get_image", "arguments": {"camera": "overhead"}}]) == 0.0
    two_cams = _multiview_score(
        [
            {"ok": True, "name": "get_image", "arguments": {"camera": "overhead"}},
            {"ok": True, "name": "get_image", "arguments": {"camera": "side"}},
        ]
    )
    assert two_cams == 0.8
    assert _thinking_quality(None) == 0.0
    assert _thinking_quality("Plan: do it.") == 1.0
    assert _thinking_quality("x" * 300) == 0.5
    assert _thinking_quality("x" * 600) == 0.0


def test_compute_grpo_rewards_components_and_failure_penalty():
    success = compute_grpo_rewards(
        tool_trace=[{"ok": True, "name": "move_joint"}],
        verification={"verified": True, "outcome": "success", "independent": True},
        progress=1.0,
    )
    assert success["rewards"]["task_success"] == 1.0
    assert success["rewards"]["independent_verification"] == 1.0
    assert success["rewards"]["safety"] == 1.0
    assert success["total"] > 0

    failure = compute_grpo_rewards(
        tool_trace=[{"ok": True, "name": "move_joint"}],
        verification={"verified": False, "outcome": "failure"},
        progress=0.0,
    )
    assert failure["rewards"]["task_success"] == 0.0
    assert failure["rewards"]["speed"] == 0.0
    # The failure penalty (0.25) is applied: the failure total is well below the success total.
    assert failure["total"] < success["total"]
    assert failure["details"]["reward_hacking_penalty"] == 0.0

    # A claim without verification earns no task reward.
    unverified = compute_grpo_rewards(
        tool_trace=[{"ok": True, "name": "move_joint"}],
        verification={"verified": False, "outcome": "success"},
    )
    assert unverified["rewards"]["task_success"] == 0.0


def test_group_advantages_normalises_and_handles_edges():
    assert group_advantages([]) == []
    assert group_advantages([1.0]) == [0.0]
    assert group_advantages([0.0, 1.0]) == [-1.0, 1.0]
    # Near-identical rewards use the minimum spread so differences stay meaningful.
    adv = group_advantages([1.0, 1.001, 1.002])
    assert len(adv) == 3
    assert max(adv) - min(adv) > 0


# --------------------------------------------------------------------------- #
# Training <-> simulation / real-robot connection (sim2real sanitisation)
# --------------------------------------------------------------------------- #


def test_sanitize_tool_result_dict_strips_sim_metadata_and_privileged_fields():
    from zion_agent.sim2real import sanitize_tool_result_dict

    out = sanitize_tool_result_dict(
        {
            "ok": True,
            "tool": "get_image",
            "data": {"qpos": [0, 1, 2], "scene": "sim_x", "width": 320, "depth_grid": [1, 2]},
            "error": None,
        }
    )
    # Privileged/sim fields (qpos, scene) are stripped; safe observation fields are kept.
    assert out["ok"] is True
    assert out["tool"] == "get_image"
    assert out["error"] is None
    assert "qpos" not in out["data"]
    assert "scene" not in out["data"]
    assert out["data"]["width"] == 320
    assert out["data"]["depth_grid"] == [1, 2]
    # Error payloads are sanitised too.
    err = sanitize_tool_result_dict(
        {"ok": False, "tool": "move_joint", "data": {}, "error": {"code": "refused", "message": "nope", "scene": "sim"}}
    )
    assert err["error"] == {"code": "refused", "message": "nope"}


def test_sanitize_tool_definition_neutralises_brand_and_adds_capability_guidance():
    from zion_agent.sim2real import sanitize_tool_definition

    out = sanitize_tool_definition(
        {"name": "move_joint", "description": "Move the ReBot B601 arm.", "input_schema": {"type": "object"}}
    )
    assert out["name"] == "move_joint"
    assert "ReBot" not in out["description"]
    assert "get_robot_capabilities" in out["description"]
    assert "get_robot_state" in out["description"]


def test_audit_sft_row_model_facing_flags_banned_terms():
    from zion_agent.sim2real import audit_sft_row_model_facing

    clean = {
        "system_prompt": "You control a robot.",
        "messages": [{"role": "system", "content": "You control a robot."}],
        "tools": [],
    }
    assert audit_sft_row_model_facing(clean) == []
    bad = {"system_prompt": "You control a simulated ReBot B601.", "messages": [], "tools": []}
    problems = audit_sft_row_model_facing(bad)
    assert any("simulation" in p for p in problems)


def test_grpo_production_tool_content_matches_sim2real_sanitize():
    """The RL helper sanitises tool results exactly as the real-robot path does, so the
    policy sees the same tool result in simulation and on a real robot."""
    from zion_agent.sim2real import sanitize_tool_result_dict
    from zion_agent.training.stage_grpo import _production_tool_content

    raw = {"ok": True, "tool": "get_image", "data": {"qpos": [1, 2, 3], "scene": "sim_x", "width": 320}, "error": None}
    step_res = {"ok": True, "raw": raw, "data": raw["data"], "error": None}
    content = json.loads(_production_tool_content(step_res, "get_image"))
    assert content == sanitize_tool_result_dict(raw)
    # Without a raw field it still produces a sanitised, deployment-shaped result.
    fallback = json.loads(
        _production_tool_content({"ok": False, "data": {}, "error": {"code": "x", "message": "y"}}, "tool_x")
    )
    assert fallback["ok"] is False
    assert fallback["tool"] == "tool_x"


def test_sft_sample_uses_full_registry_tools():
    """Training samples carry the full tool registry, matching what the harness offers."""
    from zion_agent.tools import ToolRegistry, register_builtin_tools

    row = _row()
    row["tools"] = [tool.to_dict() for tool in register_builtin_tools(ToolRegistry()).list()]
    (sample,) = build_trajectory_samples(row, include_images=False)
    offered = {t["function"]["name"] for t in sample["tools"]}
    called = {c["name"] for m in sample["messages"] for c in m.get("tool_calls") or []}
    assert called <= offered


# --------------------------------------------------------------------------- #
# Evaluation (training <-> held-out eval connection)
# --------------------------------------------------------------------------- #


def test_detect_degenerate_output_flags_empty_repetitive_and_short():
    from zion_agent.training.evaluation import detect_degenerate_output

    assert detect_degenerate_output("")["degenerate"] is True
    assert detect_degenerate_output("x")["reason"] == "too_short"
    # Repetitive text is flagged.
    rep = detect_degenerate_output("move move move move move move move move move move move")
    assert rep["degenerate"] is True
    # Natural, varied text is not.
    ok = detect_degenerate_output("I will inspect the robot state, then move the arm to the target.")
    assert ok["degenerate"] is False


def test_validate_generated_tool_calls_checks_schema_and_known_tools():
    from zion_agent.training.evaluation import validate_generated_tool_calls

    tools = [
        {
            "type": "function",
            "function": {
                "name": "move_joint",
                "parameters": {"type": "object", "properties": {"angle": {"type": "number"}}, "required": ["angle"]},
            },
        }
    ]
    text = '<tool_calls>{"name":"move_joint","arguments":{"angle":0.5}}</tool_calls>'
    res = validate_generated_tool_calls(text, tools)
    assert res["valid_calls"] == 1
    assert res["invalid_calls"] == 0
    assert res["validity"] == 1.0
    # Unknown tool + wrong args are both invalid.
    bad = validate_generated_tool_calls(
        '<tool_calls>[{"name":"fly","arguments":{}},{"name":"move_joint","arguments":{}}]</tool_calls>', tools
    )
    assert bad["invalid_calls"] == 2
    assert bad["valid_calls"] == 0


def test_physical_rows_to_eval_cases_maps_categories_and_heldout():
    from zion_agent.training.evaluation import physical_rows_to_eval_cases

    rows = [
        {
            "id": "p1",
            "split": "eval_heldout",
            "task_type": "gripper_width",
            "language": "en",
            "messages": [{"role": "user", "content": "Q1"}],
            "expected": {"answer": 1},
            "robot_id": "trs_so_arm100",
        },
        {
            "id": "p2",
            "split": "train",
            "task_type": "gripper_width",
            "language": "en",
            "messages": [{"role": "user", "content": "Q2"}],
            "expected": {},
            "robot_id": "main",
        },
    ]
    cases = physical_rows_to_eval_cases(rows)
    assert len(cases) == 1  # only heldout rows
    case = cases[0]
    assert case.category == "gripper_positioning"
    assert case.metadata["heldout_robot"] is True
    assert case.metadata["heldout_dimensions"] is True
    assert case.prompt == "Q1"


def test_metrics_roundtrip_and_experiment_fingerprint(tmp_path):
    from zion_agent.training.evaluation import experiment_fingerprint, load_metrics, save_metrics

    payload = {"overall_accuracy": 0.5, "nested": {"a": [1, 2, 3]}}
    path = tmp_path / "metrics.json"
    save_metrics(path, payload)
    assert load_metrics(path) == payload
    # Fingerprint is stable and config-order independent.
    fp1 = experiment_fingerprint({"a": 1, "b": 2})
    fp2 = experiment_fingerprint({"b": 2, "a": 1})
    assert fp1 == fp2
    assert len(fp1) == 16


def test_grpo_prompt_messages_use_env_content_and_refuse_a_stand_in_prompt():
    """The RL policy sees the same system/user messages the production harness builds.

    A missing production prompt is an error, never a compact stand-in: training on a prompt the
    robot never sees would teach the wrong protocol.
    """
    from zion_agent.training.stage_grpo import GRPOTrainingError, _prompt_messages

    # The env supplies the production system + observation message.
    reset = {
        "messages": [
            {"role": "system", "content": "prod system prompt"},
            {"role": "user", "content": "Objective: pick the cube\n\nEnvironment snapshot (JSON): {}"},
        ],
    }
    msgs = _prompt_messages(reset)
    assert msgs[0]["role"] == "system"
    assert msgs[0]["content"] == "prod system prompt"
    assert any("Objective" in str(m.get("content")) for m in msgs)
    # The env gives the production system prompt separately: it is prepended, not replaced.
    msgs2 = _prompt_messages(
        {"messages": [{"role": "user", "content": "Objective: x"}], "system_prompt": "prod system prompt"}
    )
    assert msgs2[0] == {"role": "system", "content": "prod system prompt"}
    assert msgs2[1]["role"] == "user"
    # No production prompt and no messages: refuse, rather than invent one.
    with pytest.raises(GRPOTrainingError):
        _prompt_messages({"objective": "do the thing"})
    with pytest.raises(GRPOTrainingError):
        _prompt_messages({"messages": [{"role": "user", "content": "Objective: x"}]})


# --------------------------------------------------------------------------- #
# RTPO preference-pair construction (training data path)
# --------------------------------------------------------------------------- #


def test_rtpo_compact_prefix_preserves_messages_and_normalizes_tools():
    from zion_agent.training.stage_rtpo import _compact_prefix_messages, _compact_prefix_tools

    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "Objective: x"},
    ]
    out = _compact_prefix_messages(msgs)
    assert [m["role"] for m in out] == ["system", "user"]
    assert out[0]["content"] == "sys"
    # Tools are normalized to function-schema form; non-list input yields [].
    assert _compact_prefix_tools([{"name": "m", "parameters": {}}])[0]["function"]["name"] == "m"
    assert _compact_prefix_tools("notalist") == []


def test_rtpo_pair_sample_neutralizes_call_ids_and_teaches_one_turn():
    from zion_agent.training.stage_rtpo import pair_sample, pair_weight

    record = {
        "pair_id": "p1",
        "task_id": "t",
        "chosen": {"content": "Plan: x", "tool_calls": [{"id": "c1", "name": "move_joint", "arguments": {"a": 1}}]},
        "rejected": {"content": "bad", "tool_calls": [{"id": "c1", "name": "move_joint", "arguments": {}}]},
        "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "Objective: x"}],
        "tools": [],
        "metadata": {"failure_category": "wrong_arguments"},
    }
    sample = pair_sample(record, "chosen")
    # Prefix messages preserved + one assistant target appended.
    assert len(sample["messages"]) == 3
    assert sample["messages"][-1]["role"] == "assistant"
    # Call ids are neutralized to call_N on both sides (no leak of the original id).
    assert sample["messages"][-1]["tool_calls"][0]["id"] == "call_0"
    assert sample["metadata"]["train_assistant_indices"] == [2]
    assert sample["metadata"]["side"] == "chosen"
    # pair_weight: uniform is exactly 1.0; process uses the category weight.
    assert pair_weight(record, "uniform") == 1.0
    assert pair_weight(record, "process") > 0
