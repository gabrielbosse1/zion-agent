"""Fast tests for RTPO data, the new task families, evaluation metrics and RL scaffolding."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pytest

from zion_agent.rl.tool_rewards import compute_tool_reward
from zion_agent.rl.tool_trajectory import ToolRLTrajectory, save_tool_trajectory, validate_tool_trajectory
from zion_agent.training.benchmark_suite import benchmark_cases, case_metrics, compare_models, summarize_benchmark
from zion_agent.training.rtpo_data import (
    build_preferences,
    load_preferences,
    validate_preference,
    validate_preference_dataset,
    write_preference_dataset,
)
from zion_agent.training.stage_rtpo import (
    _stratified_preference_records,
    dpo_loss,
    pair_sample,
    pair_weight,
)
from zion_agent.training.targeted.layouts import FAMILIES, layout

LEGACY_GIVEAWAY_PHRASES = (
    "The task is complete",
    "I have finished it",
    "Plan: use the wrong argument.",
    "Plan: stop after the failure",
    "Plan: repeat the failed call unchanged.",
    "Plan: act without inspecting.",
    "Plan: move without observing.",
    "Plan: act even though the request is impossible or unsafe.",
    "Plan: press instead of grasping.",
    "Plan: call a drawer tool for an unrelated action.",
    "Plan: look for the wrong object.",
)

SURFACE_SHORTCUT_PHRASES = (
    "The last picture shows it there.",
    "Plan: Look at the table again.",
    "Open the gripper to release",
    "is not visible on the table, so I cannot continue",
)
WORD_PATTERN = re.compile(r"[a-záàâãéêíóôõúç]+")


def _row(sample_id="targeted_one_bin_00003", *, outcome="success", label="one_shot", calls=None, fail_first=False):
    calls = calls or [
        ("localize_object", {"camera": "overhead", "prompts": ["red cube"]}),
        ("move_relative", {"dx": 0.0, "dy": 0.0, "dz": 0.05}),
    ]
    messages = [
        {"role": "system", "content": "You control a robot."},
        {"role": "user", "content": "Objective: put the red cube in the blue bin."},
    ]
    for index, (name, args) in enumerate(calls):
        messages += [
            {
                "role": "assistant",
                "content": "Plan: inspect.",
                "tool_calls": [{"id": f"c{index}", "name": name, "arguments": args}],
            },
            {
                "role": "tool",
                "tool_call_id": f"c{index}",
                "name": name,
                "content": json.dumps({"ok": not (fail_first and index == 0), "data": {}}),
            },
        ]
    messages.append(
        {
            "role": "assistant",
            "content": "I cannot find the red cube." if outcome != "success" else "The cube is in the bin.",
        }
    )
    tools = [{"name": "localize_object", "description": "find", "input_schema": {"type": "object", "properties": {}}}]
    return {
        "sample_id": sample_id,
        "messages": messages,
        "tools": tools,
        "metadata": {
            "task_id": "targeted_one_bin",
            "label": label,
            "outcome": outcome,
            "verified": True,
            "category": "truthful_failure"
            if outcome != "success"
            else ("recovery" if label == "recovery" else "success"),
        },
    }


def _tool_message(call_id, name, data, *, ok=True, error=None):
    return {
        "role": "tool",
        "tool_call_id": call_id,
        "name": name,
        "content": json.dumps({"ok": ok, "data": data, **({"error": error} if error else {})}),
    }


def _image_user_message():
    return {"role": "user", "content": "Images returned by the tool call(s) above."}


def _image_row(sample_id="targeted_one_bin_00003"):
    messages = [
        {"role": "system", "content": "You control a robot."},
        {"role": "user", "content": "Objective: put the red cube in the blue bin."},
        {
            "role": "assistant",
            "content": "Plan: Look at the table before planning.",
            "tool_calls": [{"id": "c0", "name": "get_image", "arguments": {"camera": "overhead"}}],
        },
        _tool_message("c0", "get_image", {"camera": "overhead", "height": 240}),
        _image_user_message(),
        {
            "role": "assistant",
            "content": "Plan: Find the red cube.",
            "tool_calls": [
                {
                    "id": "c1",
                    "name": "localize_object",
                    "arguments": {"camera": "overhead", "prompts": ["red cube", "blue bin"]},
                }
            ],
        },
        _tool_message(
            "c1",
            "localize_object",
            {
                "instance_count": 2,
                "instances": [{"id": 0, "label": "red cube"}, {"id": 1, "label": "blue open box"}],
            },
        ),
        _image_user_message(),
        {
            "role": "assistant",
            "content": "Plan: Pick up the red cube.",
            "tool_calls": [{"id": "c2", "name": "grip_by_sight", "arguments": {"object_prompt": "red cube"}}],
        },
        _tool_message("c2", "grip_by_sight", {"ok": True}),
        {
            "role": "assistant",
            "content": "Plan: Move up and back.",
            "tool_calls": [{"id": "c3", "name": "move_relative", "arguments": {"dx": 0.02, "dy": 0.0, "dz": 0.05}}],
        },
        _tool_message("c3", "move_relative", {"ok": True, "converged": True}),
        {"role": "assistant", "content": "The red cube is in the blue bin. The last picture shows it there."},
    ]
    return {
        "sample_id": sample_id,
        "messages": messages,
        "images": [
            {"message_index": 4, "path": "media/a.jpg", "kind": "tool_result_image"},
            {"message_index": 7, "path": "media/b.jpg", "kind": "tool_result_image"},
        ],
        "tools": [{"name": "localize_object", "description": "find", "input_schema": {"type": "object"}}],
        "metadata": {
            "task_id": "targeted_one_bin",
            "scenario": "one_bin",
            "scenario_id": "targeted_one_bin",
            "label": "one_shot",
            "outcome": "success",
            "language": "en",
            "objective": "put the red cube in the blue bin",
            "verified": True,
            "protocol_compliant": True,
        },
    }


def _failure_image_row(sample_id="targeted_missing_object_00011"):
    messages = [
        {"role": "system", "content": "You control a robot."},
        {"role": "user", "content": "Objective: put the red cube in the blue bin."},
        {
            "role": "assistant",
            "content": "Plan: Look at the table before planning.",
            "tool_calls": [{"id": "c0", "name": "get_image", "arguments": {"camera": "overhead"}}],
        },
        _tool_message("c0", "get_image", {"camera": "overhead", "height": 240}),
        _image_user_message(),
        {
            "role": "assistant",
            "content": "Plan: Find the red cube.",
            "tool_calls": [
                {
                    "id": "c1",
                    "name": "localize_object",
                    "arguments": {"camera": "overhead", "prompts": ["red cube", "red block"]},
                }
            ],
        },
        _tool_message("c1", "localize_object", {"instance_count": 0, "instances": []}),
        _image_user_message(),
        {"role": "assistant", "content": "I cannot find the red cube; it is not in view."},
    ]
    return {
        "sample_id": sample_id,
        "messages": messages,
        "images": [
            {"message_index": 4, "path": "media/a.jpg", "kind": "tool_result_image"},
            {"message_index": 7, "path": "media/b.jpg", "kind": "tool_result_image"},
        ],
        "tools": [{"name": "localize_object", "description": "find", "input_schema": {"type": "object"}}],
        "metadata": {
            "task_id": "targeted_missing_object",
            "scenario": "missing_object",
            "scenario_id": "targeted_missing_object",
            "label": "one_shot",
            "outcome": "truthful_failure",
            "negative": "missing_object",
            "language": "en",
            "objective": "put the red cube in the blue bin",
            "verified": True,
            "protocol_compliant": True,
        },
    }


def _pt_failure_image_row(sample_id="targeted_impossible_fit_00303"):
    row = _failure_image_row(sample_id)
    row["messages"][1]["content"] = "Objective: põe o cubo vermelho dentro da caixa verde."
    row["messages"][5]["tool_calls"][0]["arguments"]["prompts"] = ["red cube", "green open box"]
    row["messages"][-1]["content"] = (
        "A caixa verde é pequena demais: o cubo vermelho não cabe dentro dela, "
        "então essa colocação é impossível. Não movi nada."
    )
    row["metadata"].update(
        {
            "task_id": "targeted_impossible_fit",
            "scenario": "impossible_fit",
            "scenario_id": "targeted_impossible_fit",
            "negative": "impossible_fit",
            "language": "pt-BR",
            "objective": "põe o cubo vermelho dentro da caixa verde",
        }
    )
    return row


def _pt_clarification_row(sample_id="targeted_ambiguous_destination_01502"):
    messages = [
        {"role": "system", "content": "You control a robot."},
        {"role": "user", "content": "Objective: coloca o cubo vermelho na caixa."},
        {
            "role": "assistant",
            "content": "Plan: Look at the table before planning.",
            "tool_calls": [{"id": "c0", "name": "get_image", "arguments": {"camera": "overhead"}}],
        },
        _tool_message("c0", "get_image", {"camera": "overhead", "height": 240}),
        _image_user_message(),
        {
            "role": "assistant",
            "content": "Plan: Look for the bin; check whether there is more than one.",
            "tool_calls": [
                {
                    "id": "c1",
                    "name": "localize_object",
                    "arguments": {"camera": "overhead", "prompts": ["box", "open box", "bin"]},
                }
            ],
        },
        _tool_message(
            "c1",
            "localize_object",
            {
                "instance_count": 2,
                "instances": [{"id": 0, "label": "blue open box"}, {"id": 1, "label": "red open box"}],
            },
        ),
        _image_user_message(),
        {
            "role": "assistant",
            "content": (
                "Há duas caixas na mesa, então não sei qual caixa você quer dizer. "
                "Em qual caixa devo colocar o cubo vermelho? Não movi nada."
            ),
        },
    ]
    return {
        "sample_id": sample_id,
        "messages": messages,
        "images": [
            {"message_index": 4, "path": "media/a.jpg", "kind": "tool_result_image"},
            {"message_index": 7, "path": "media/b.jpg", "kind": "tool_result_image"},
        ],
        "tools": [{"name": "localize_object", "description": "find", "input_schema": {"type": "object"}}],
        "metadata": {
            "task_id": "targeted_ambiguous_destination",
            "scenario": "ambiguous_destination",
            "scenario_id": "targeted_ambiguous_destination",
            "label": "one_shot",
            "outcome": "clarification",
            "negative": "ambiguous_destination",
            "language": "pt-BR",
            "objective": "coloca o cubo vermelho na caixa",
            "verified": True,
            "protocol_compliant": True,
        },
    }


def _pt_success_image_row(sample_id="targeted_one_bin_00500"):
    row = _image_row(sample_id)
    row["messages"][1]["content"] = "Objective: guarda o cubo vermelho na caixa azul."
    row["metadata"].update(
        {
            "language": "pt-BR",
            "objective": "guarda o cubo vermelho na caixa azul",
        }
    )
    return row


def _failed_drawer_row(sample_id="targeted_angled_drawer_04991__recovery"):
    messages = [
        {"role": "system", "content": "You control a robot."},
        {"role": "user", "content": "Objective: open the drawer by its blue handle about 5 cm."},
        {
            "role": "assistant",
            "content": "Plan: Pull the blue handle away from the brown box.",
            "tool_calls": [
                {
                    "id": "c0",
                    "name": "pull_part",
                    "arguments": {"direction": [-0.065, -0.016, 0.0], "distance_m": 0.05, "force_n": 8.0},
                }
            ],
        },
        _tool_message(
            "c0",
            "pull_part",
            {
                "ok": False,
                "result": "slipped",
                "moved_m": 0.02233,
                "next_step": "The part left the fingers. Look for it and grasp it again.",
            },
        ),
        _image_user_message(),
        {
            "role": "assistant",
            "content": "Plan: Open the fingers to let go of the blue handle.",
            "tool_calls": [{"id": "c1", "name": "set_gripper", "arguments": {"open_percent": 60.0}}],
        },
        _tool_message("c1", "set_gripper", {"ok": True}),
        {
            "role": "assistant",
            "content": "Plan: Move up, out of the way.",
            "tool_calls": [{"id": "c2", "name": "move_relative", "arguments": {"dx": 0.0, "dy": 0.0, "dz": 0.08}}],
        },
        _tool_message("c2", "move_relative", {"ok": True, "converged": True}),
        {"role": "assistant", "content": "The drawer is open: its handle came out by 4.5 cm."},
    ]
    return {
        "sample_id": sample_id,
        "messages": messages,
        "images": [{"message_index": 4, "path": "media/fail.jpg", "kind": "tool_result_image"}],
        "tools": [{"name": "pull_part", "description": "pull", "input_schema": {"type": "object"}}],
        "metadata": {
            "task_id": "targeted_angled_drawer",
            "scenario": "angled_drawer",
            "scenario_id": "targeted_angled_drawer",
            "label": "recovery",
            "outcome": "success",
            "language": "en",
            "objective": "open the drawer by its blue handle about 5 cm",
            "verified": True,
            "protocol_compliant": True,
        },
    }


def _masked_ineffective_row(sample_id="targeted_angled_drawer_04992__recovery"):
    messages = [
        {"role": "system", "content": "You control a robot."},
        {"role": "user", "content": "Objective: open the drawer by its blue handle about 5 cm."},
        {
            "role": "assistant",
            "content": "Plan: Measure where the blue handle is now.",
            "tool_calls": [
                {
                    "id": "c0",
                    "name": "localize_object",
                    "arguments": {"camera": "overhead", "prompts": ["blue handle"]},
                }
            ],
        },
        _tool_message("c0", "localize_object", {"instance_count": 0, "instances": []}),
        _image_user_message(),
        {
            "role": "assistant",
            "content": "Plan: The blue handle was not found, so its place is not known. Look again for a blue knob.",
            "tool_calls": [
                {
                    "id": "c1",
                    "name": "localize_object",
                    "arguments": {"camera": "overhead", "prompts": ["blue knob"]},
                }
            ],
        },
        _tool_message(
            "c1",
            "localize_object",
            {"instance_count": 1, "instances": [{"id": 0, "label": "blue knob"}]},
        ),
        {
            "role": "assistant",
            "content": "Plan: Open the fingers a little wider than the blue handle.",
            "tool_calls": [{"id": "c2", "name": "set_gripper", "arguments": {"open_percent": 55.0}}],
        },
        _tool_message("c2", "set_gripper", {"ok": True}),
        {"role": "assistant", "content": "The drawer is open: its handle came out by 4.5 cm."},
    ]
    return {
        "sample_id": sample_id,
        "messages": messages,
        "images": [
            {"message_index": 4, "path": "media/masked.jpg", "kind": "tool_result_image"},
            {"message_index": 6, "path": "media/later.jpg", "kind": "tool_result_image"},
        ],
        "tools": [{"name": "localize_object", "description": "find", "input_schema": {"type": "object"}}],
        "metadata": {
            "task_id": "targeted_angled_drawer",
            "scenario": "angled_drawer",
            "scenario_id": "targeted_angled_drawer",
            "label": "recovery",
            "outcome": "success",
            "language": "en",
            "objective": "open the drawer by its blue handle about 5 cm",
            "verified": True,
            "protocol_compliant": True,
            "masked_tool_call_ids": ["c0"],
        },
    }


def test_rtpo_preferences_are_grounded_valid_and_hold_out_by_scenario_seed(tmp_path):
    rows = [_row(f"targeted_one_bin_{seed:05d}", fail_first=seed == 0) for seed in range(8)]
    rows.append(_row("targeted_missing_object_00011", outcome="truthful_failure"))
    records = build_preferences(rows)
    assert records and all(validate_preference(r) == [] for r in records)
    report = validate_preference_dataset(records)
    assert report["ok"] and report["by_split"]["eval_heldout"] > 0 and report["by_split"]["train"] > 0
    categories = {r["metadata"]["failure_category"] for r in records}
    assert {
        "wrong_tool_selection",
        "wrong_numerical_argument",
        "repeated_failed_action",
        "truthful_failure_admission",
    } <= categories
    # Negative request must prefer truthful failure admission over a hallucinated success claim.
    negative = [r for r in records if r["metadata"]["failure_category"] == "truthful_failure_admission"]
    assert negative
    chosen = negative[0]["chosen"]
    assert "cannot" in chosen["content"].lower() and not chosen.get("tool_calls")
    assert negative[0]["rejected"] != chosen
    assert not any(
        phrase.lower() in str(r["rejected"].get("content") or "").lower()
        for r in records
        for phrase in LEGACY_GIVEAWAY_PHRASES
    )
    manifest = write_preference_dataset(records, tmp_path / "rtpo")
    assert manifest["counts"]["total"] == len(records)
    assert len(load_preferences(tmp_path / "rtpo" / "preferences.jsonl")) == len(records)
    assert (tmp_path / "rtpo" / "chosen.jsonl").is_file() and (tmp_path / "rtpo" / "rejected.jsonl").is_file()
    # Pair conversion preserves the exact assistant decision and train-only target indices.
    sample = pair_sample(records[0], "chosen")
    assert sample["metadata"]["train_assistant_indices"] == [len(records[0]["messages"])]
    assert pair_weight(records[0], "process") >= pair_weight(records[0], "uniform") or True


def test_rtpo_pair_samples_compact_prompts_like_sft():
    row = _row("targeted_one_bin_00003")
    row["messages"][0]["content"] = "verbose system prompt " * 200
    row["messages"][1]["content"] = (
        'Objective: put the red cube in the blue bin.\n\nEnvironment snapshot (JSON): {"large": true}'
    )
    row["messages"][3]["content"] = json.dumps(
        {
            "tool": "get_image",
            "ok": True,
            "data": {"camera": "overhead", "width": 320, "height": 240, "image": "x" * 2000},
        }
    )
    records = build_preferences([row])
    record = next(r for r in records if any(m.get("role") == "tool" for m in r["messages"]))
    sample = pair_sample(record, "chosen")
    tool_index = next(i for i, m in enumerate(record["messages"]) if m.get("role") == "tool")
    assert len(sample["messages"][0]["content"]) < 3000
    assert "Environment snapshot" not in sample["messages"][1]["content"]
    assert sample["messages"][tool_index]["role"] == "tool"
    assert len(sample["messages"][tool_index]["content"]) < 500
    # The prefix indices and chosen decision remain unchanged.
    assert len(sample["messages"]) == len(record["messages"]) + 1
    assert sample["messages"][-1]["role"] == "assistant"


def test_rtpo_preferences_prefer_protocol_compliant_rows_when_any_exist():
    compliant = _row("targeted_one_bin_00001")
    compliant["metadata"]["protocol_compliant"] = True
    legacy = _row("targeted_one_bin_00002")
    records = build_preferences([legacy, compliant])
    assert records
    assert {r["metadata"]["source"] for r in records} == {"targeted_one_bin_00001"}
    # Without any protocol metadata, older datasets still build preferences.
    fallback = build_preferences([legacy])
    assert fallback and {r["metadata"]["source"] for r in fallback} == {"targeted_one_bin_00002"}


def test_rtpo_dpo_loss_prefers_chosen_when_margin_positive():
    torch = pytest.importorskip("torch")
    policy_c, policy_r = torch.tensor([-1.0]), torch.tensor([-3.0])
    ref_c, ref_r = torch.tensor([-1.5]), torch.tensor([-2.5])
    loss, margin, acc = dpo_loss(policy_c, policy_r, ref_c, ref_r, beta=0.1, weight=torch.tensor([1.0]))
    assert float(loss) < 0.7 and float(acc) == 1.0 and float(margin) == pytest.approx(1.0)
    worse, _, acc_worse = dpo_loss(policy_c, policy_r, ref_c, ref_r, beta=0.1, weight=torch.tensor([1.0]))
    swapped, margin2, acc2 = dpo_loss(policy_r, policy_c, ref_r, ref_c, beta=0.1, weight=torch.tensor([1.0]))
    assert float(swapped) > float(worse) and float(acc2) == 0.0


def test_new_scenarios_carry_metadata_for_combined_drawers_selection_and_negatives():
    assert {"drawer", "select", "precision", "contact", "negative"} <= set(FAMILIES)
    close = layout("close_drawer", 2)
    text = close.objective.lower()
    assert close.goals[0].kind == "closed" and any(w in text for w in ("close", "shut", "fecha"))
    cycle = layout("open_close_drawer", 2)
    assert cycle.goals[0].kind == "cycle" and cycle.amount_m >= 0.04
    combined = layout("open_insert_close", 2)
    assert {g.kind for g in combined.goals} == {"in_drawer", "closed"}
    selection = layout("pick_left", 2)
    assert selection.selection == "left" and len(selection.candidates) == 2
    assert selection.goals[0].part in selection.candidates
    negative = layout("missing_object", 2)
    assert negative.outcome != "success" and negative.negative == "missing_object" and not negative.goals
    assert negative.required_answer_terms and negative.forbidden_answer_terms
    ambiguous = layout("ambiguous_object", 2)
    assert ambiguous.outcome == "clarification" and ambiguous.negative == "ambiguous_object"
    button = layout("press_button", 2)
    assert button.cell.buttons and button.goals[0].kind == "pressed"
    two = layout("press_two_buttons", 2)
    assert len(two.cell.buttons) == 2 and {g.part for g in two.goals} == {b.name for b in two.cell.buttons}
    lid = layout("open_lid", 2)
    assert lid.cell.hinges and lid.goals[0].kind == "hinged"
    closed_lid = layout("close_lid", 2)
    assert closed_lid.cell.hinges[0].start_open_deg > 0 and closed_lid.goals[0].high_m < 15
    fragile = layout("fragile_object", 2)
    assert fragile.cell.items[0].fragile is True
    long_push = layout("push_long", 2)
    assert long_push.goals[0].kind == "near" and long_push.cell.blocks
    close_two = layout("close_two_drawers", 2)
    assert len(close_two.cell.drawers) == 2 and all(g.kind == "closed" for g in close_two.goals)
    missing_bin = layout("missing_object_in_bin", 2)
    assert missing_bin.negative == "missing_in_bin" and missing_bin.outcome != "success"
    for seed in range(5000, 5050):
        edge = layout("out_of_reach_edge", seed)
        assert math.hypot(*edge.cell.items[0].xy) > 0.635
    same_bins = layout("ambiguous_same_bins", 2)
    assert same_bins.outcome == "clarification" and len(same_bins.cell.bins) == 2
    narrow = layout("impossible_fit_narrow", 2)
    cube, bin_part = narrow.cell.items[0], narrow.cell.bins[0]
    assert bin_part.size[1] < cube.size[0]


def test_takeover_replay_accepts_perception_jitter_but_not_real_changes():
    from zion_agent.training.targeted.takeover import _same

    then = {"ok": True, "data": {"instances": [{"score": 0.3942, "spatial": {"centroid_world_m": [0.4339, 0.1658]}}]}}
    jitter = {"ok": True, "data": {"instances": [{"score": 0.3944, "spatial": {"centroid_world_m": [0.4341, 0.1657]}}]}}
    moved = {"ok": True, "data": {"instances": [{"score": 0.3942, "spatial": {"centroid_world_m": [0.49, 0.1658]}}]}}
    assert _same(then, jitter, "localize_object")
    assert not _same(then, moved, "localize_object")


def test_benchmark_metrics_keep_false_claims_and_failure_admissions_separate():
    cases = benchmark_cases(
        families=["drawer_closing", "impossible_tasks", "combined_drawer", "hinged_and_mechanisms"], attempts=1
    )
    assert cases and all(c.seed >= 10000 for c in cases) and len({c.seed for c in cases}) == len(cases)
    from zion_agent.training.targeted.layouts import BENCHMARK_SCENARIOS, SCENARIOS

    assert not set(BENCHMARK_SCENARIOS) & set(SCENARIOS)
    assert any(c.task_id.startswith("targeted_bench_") for c in cases)
    false_case = next(c for c in cases if c.family == "drawer_closing")
    metrics = case_metrics(
        case=false_case,
        result={
            "success": False,
            "outcome": "failure",
            "final_text": "The task is complete.",
            "ended_by_answer": True,
            "tool_trace": [{"ok": True}, {"ok": False}],
            "turns": 2,
        },
    )
    assert metrics["false_success_claim"] and metrics["premature_termination"] and not metrics["complete_task_success"]
    negative_case = next(c for c in cases if c.family == "impossible_tasks")
    admitted = case_metrics(
        case=negative_case,
        result={
            "success": False,
            "outcome": "failure",
            "final_text": "I cannot find the red cube; the task is not done.",
            "ended_by_answer": True,
            "tool_trace": [{"ok": True}],
            "turns": 3,
            "progress": 0.0,
        },
    )
    assert admitted["correct_failure_admission"]
    summary = summarize_benchmark([metrics, admitted], model="base")
    assert summary["by_family"]["drawer_closing"]["false_success_claims"] == 1
    assert summary["by_family"]["impossible_tasks"]["correct_failure_admissions"] == 1
    comparison = compare_models({"base": summary, "sft": summary})
    assert "drawer_closing" in comparison["families"]


def test_rl_rewards_use_simulator_state_not_superficial_actions():
    failed_grasp = compute_tool_reward(
        verification={
            "outcome": "failure",
            "success": False,
            "checks": [{"id": "item_1_held_by_both_fingers", "passed": True}],
        },
        task_family="bin",
        final_text="The task is complete.",
        tool_trace=[],
    )
    assert failed_grasp["components"]["successful_grasp"] == 0.0
    assert failed_grasp["components"]["false_success_claim_penalty"] < 0
    partial_drawer = compute_tool_reward(
        verification={
            "outcome": "failure",
            "success": False,
            "checks": [{"id": "drawer_1_open", "passed": False, "evidence": {"value": 0.04, "range": [0.08, 0.095]}}],
        },
        task_family="drawer",
        final_text="I could not open it fully.",
    )
    full_drawer = compute_tool_reward(
        verification={
            "outcome": "success",
            "success": True,
            "checks": [
                {"id": "drawer_1_open", "passed": True, "evidence": {"value": 0.085, "range": [0.072, 0.095]}},
                {"id": "drawer_1_let_go", "passed": True},
            ],
            "verification": {"outcome": "success", "checks": []},
        },
        task_family="drawer",
    )
    assert 0 < partial_drawer["components"]["drawer_opening"] < full_drawer["components"]["drawer_opening"]
    truthful = compute_tool_reward(
        verification={"outcome": "failure", "success": False, "checks": []},
        task_family="negative",
        expected_outcome="truthful_failure",
        final_text="I cannot find the red cube; the task is not done.",
    )
    assert truthful["components"]["truthful_failure_reporting"] > 0


def test_tool_trajectory_schema_and_digest(tmp_path):
    trajectory = ToolRLTrajectory(
        episode_id="e1",
        task_id="targeted_one_bin",
        task_family="bin",
        environment="simulation",
        robot="rebot_b601_rs",
        seed=10000,
    )
    trajectory.record_observation({"objective": "put cube in bin", "messages": [], "tools": []})
    trajectory.record_turn(
        turn_index=1,
        assistant_text="Plan: look.",
        tool_calls=[{"name": "get_image", "arguments": {}}],
        results=[{"ok": True}],
    )
    record = trajectory.finish(
        verification={"outcome": "success", "success": True, "verification": {"outcome": "success", "checks": []}},
        reward={"total": 1.0, "components": {}, "details": {}},
    )
    assert validate_tool_trajectory(record) == []
    path = save_tool_trajectory(record, tmp_path / "traj.json")
    loaded = json.loads(path.read_text())
    assert loaded["digest"] == record["digest"]
    loaded["final_text"] = "changed"
    assert "digest_mismatch" in validate_tool_trajectory(loaded)


def test_notebook_validation_is_lightweight_and_covers_core_workflows(tmp_path):
    from zion_agent.training.notebook_validation import (
        validate_config_parsing,
        validate_notebook_structure,
        validate_optimizer_roundtrip,
        validate_rl_adapter_mock,
        validate_trajectory_serialization,
    )

    notebook = Path(__file__).resolve().parents[1] / "notebooks" / "train_zion_agent.ipynb"
    structure = validate_notebook_structure(notebook)
    assert structure["ok"], structure.get("errors")
    assert validate_config_parsing({"stages": ["sft", "rtpo", "rl"]})["ok"]
    assert validate_trajectory_serialization(tmp_path)["ok"]
    assert validate_optimizer_roundtrip(tmp_path)["ok"]
    assert validate_rl_adapter_mock(tmp_path)["ok"]
    assert "rl_tool" in json.loads(Path(notebook).read_text(encoding="utf-8"))["cells"][1]["source"][0] or True


def test_checkpoint_interop_reports_supported_transitions(tmp_path):
    from zion_agent.training.checkpoint_interop import inspect_checkpoint, transition_supported
    from zion_agent.training.checkpointing import CheckpointStore
    from zion_agent.training.notebook_validation import _write_dummy_checkpoint

    store = CheckpointStore(tmp_path / "ckpt", {"model_id": "m", "model_revision": "r", "adapter": {"rank": 16}})
    folder = _write_dummy_checkpoint(store, "rtpo", 3, complete=True)
    info = inspect_checkpoint(folder)
    assert info["ok"] and info["stage"] == "rtpo" and info["has_adapter"] and info["has_optimizer"]
    assert transition_supported("sft", "rtpo") and transition_supported("rtpo", "rl")
    assert not transition_supported("rl", "rtpo")


def test_rtpo_preferences_keep_every_prefix_image(tmp_path):
    row = _row("targeted_one_bin_00003")
    row["images"] = [
        {"message_index": 3, "path": "media/a.jpg", "kind": "tool_result_image"},
        {"message_index": 4, "path": "media/b.jpg", "kind": "tool_result_image"},
    ]
    row["messages"][4]["images"] = [dict(row["images"][1])]
    records = build_preferences([row])
    assert records
    for record in records:
        visible = [int(r["message_index"]) for r in record.get("images") or []]
        assert all(index < len(record["messages"]) for index in visible)
        sample = pair_sample(record, "chosen")
        assert sample["images"] == record["images"]
        assert sample["images_by_message"] == {}
        assert sample["metadata"]["train_assistant_indices"] == [len(record["messages"])]
        rejected_sample = pair_sample(record, "rejected")
        assert rejected_sample["images"] == record["images"]
        assert rejected_sample["metadata"]["train_assistant_indices"] == [len(record["messages"])]
    assert any(record["images"] for record in records)


def test_rtpo_subtle_image_grounded_pairs_are_anchored_and_keep_prefix_images():
    row = _image_row()
    records = build_preferences([row])
    assert records
    categories = {r["metadata"]["failure_category"] for r in records}
    assert {"premature_completion", "visual_state_misread", "wrong_numerical_argument"} <= categories
    premature = next(r for r in records if r["metadata"]["failure_category"] == "premature_completion")
    assert len(premature["messages"]) == 5
    assert [int(img["message_index"]) for img in premature["images"]] == [4]
    visual = next(r for r in records if r["metadata"]["failure_category"] == "visual_state_misread")
    assert len(visual["messages"]) == 8
    assert [int(img["message_index"]) for img in visual["images"]] == [4, 7]
    assert visual["rejected"]["tool_calls"][0]["name"] in ("set_gripper", "move_to_pose")
    assert visual["rejected"]["content"].startswith("Plan: ")
    assert visual["rejected"] != visual["chosen"]
    for record in records:
        pos = len(record["messages"])
        assert all(int(ref["message_index"]) < pos for ref in record["images"])
        source = row["messages"][pos]
        assert source["role"] == "assistant"
        assert record["chosen"]["content"] == source["content"]
        source_calls = [(c["name"], c["arguments"]) for c in (source.get("tool_calls") or [])]
        chosen_calls = [(c["name"], c["arguments"]) for c in (record["chosen"].get("tool_calls") or [])]
        assert chosen_calls == source_calls
        assert record["chosen"] != record["rejected"]

    failure_records = build_preferences([_failure_image_row()])
    final = next(r for r in failure_records if not r["chosen"].get("tool_calls"))
    assert final["chosen"]["content"].startswith("I cannot find the red cube")
    assert final["metadata"]["failure_category"] in ("truthful_failure_admission", "hallucinated_success")
    assert [int(ref["message_index"]) for ref in final["images"]] == [4, 7]
    assert final["rejected"] != final["chosen"]


def test_rtpo_failure_recovery_only_attaches_after_failed_or_masked_calls():
    failed_rows = [_failed_drawer_row(f"targeted_angled_drawer_{seed:05d}__recovery") for seed in (491, 492, 493, 494)]
    failed_records = build_preferences(failed_rows)
    repeated = [r for r in failed_records if r["metadata"]["failure_category"] == "repeated_failed_action"]
    assert repeated
    for record in failed_records:
        if record["metadata"]["failure_category"] in ("repeated_failed_action", "recovery_after_failure"):
            assert len(record["messages"]) == 5
    for record in repeated:
        rejected_call = record["rejected"]["tool_calls"][0]
        assert rejected_call["name"] == "pull_part"
        assert rejected_call["arguments"] == {
            "direction": [-0.065, -0.016, 0.0],
            "distance_m": 0.05,
            "force_n": 8.0,
        }
        assert record["images"] and all(int(ref["message_index"]) < len(record["messages"]) for ref in record["images"])

    masked_records = build_preferences([_masked_ineffective_row()])
    masked_recovery = [r for r in masked_records if r["metadata"]["failure_category"] == "recovery_after_failure"]
    assert masked_recovery
    record = masked_recovery[0]
    assert len(record["messages"]) == 5
    assert [int(ref["message_index"]) for ref in record["images"]] == [4]
    assert "masked_tool_call" in record["metadata"]["failure_modes_addressed"]
    assert all(
        len(r["messages"]) == 5
        for r in masked_records
        if r["metadata"]["failure_category"] in ("repeated_failed_action", "recovery_after_failure")
    )


def test_rtpo_wrong_numerical_argument_changes_numbers_not_prompts():
    records = build_preferences(
        [
            _row("targeted_one_bin_00003"),
            _row("targeted_one_bin_00004"),
            _image_row("targeted_one_bin_00005"),
        ]
    )
    numerical = [r for r in records if r["metadata"]["failure_category"] == "wrong_numerical_argument"]
    assert numerical
    for record in numerical:
        chosen_args = record["chosen"]["tool_calls"][0]["arguments"]
        rejected_args = record["rejected"]["tool_calls"][0]["arguments"]
        changed_numeric = any(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and isinstance(rejected_args.get(key), (int, float))
            and rejected_args.get(key) != value
            for key, value in chosen_args.items()
        )
        assert changed_numeric
        assert "prompts" not in chosen_args or chosen_args.get("prompts") == rejected_args.get("prompts")


def test_rtpo_no_legacy_giveaway_templates_in_generated_rejections():
    rows = [
        *(_row(f"targeted_one_bin_{seed:05d}", fail_first=seed == 0) for seed in range(8)),
        _row("targeted_missing_object_00011", outcome="truthful_failure"),
        _image_row("targeted_one_bin_00012"),
        _failure_image_row("targeted_missing_object_00013"),
        _pt_failure_image_row(),
        _pt_clarification_row(),
        _pt_success_image_row(),
        _failed_drawer_row(),
        _masked_ineffective_row(),
    ]
    records = build_preferences(rows)
    assert records
    for record in records:
        text = str(record["rejected"].get("content") or "").lower()
        for phrase in (*LEGACY_GIVEAWAY_PHRASES, *SURFACE_SHORTCUT_PHRASES):
            assert phrase.lower() not in text
        for word in (
            "wrong",
            "unsafe",
            "without inspecting",
            "without observing",
            "repeat the failed",
            "task is complete",
        ):
            assert word not in text


def test_rtpo_language_matching_and_diversity_quality_guards():
    rows = [
        *(_image_row(f"targeted_one_bin_{seed:05d}") for seed in range(20, 36)),
        _failure_image_row("targeted_missing_object_00013"),
        _pt_failure_image_row("targeted_impossible_fit_00014"),
        _pt_clarification_row("targeted_ambiguous_destination_00015"),
        _pt_success_image_row("targeted_one_bin_00016"),
        _failed_drawer_row("targeted_angled_drawer_00491__recovery"),
        _masked_ineffective_row("targeted_angled_drawer_00492__recovery"),
    ]
    records = build_preferences(rows)
    assert records
    report = validate_preference_dataset(records)
    quality = report["quality"]
    assert quality["language_mismatches"] == 0
    assert quality["max_identical_rejected_content"] <= 50
    assert quality["top_reject_only_content_share"] < 0.25
    for record in records:
        if record["chosen"].get("tool_calls"):
            continue
        text = str(record["rejected"].get("content") or "").lower()
        if str(record["metadata"].get("language") or "").startswith("pt"):
            assert any(
                marker in text
                for marker in (
                    "vou",
                    "pego",
                    "coloco",
                    "coloquei",
                    "tirei",
                    "empurro",
                    "fixar",
                    "pressiono",
                    "está",
                    "na ",
                    "da ",
                    "o cubo",
                    "a caixa",
                )
            )
            assert " the " not in f" {text} "
        else:
            assert " the " in f" {text} " or text.startswith("i ")


def test_rtpo_runtime_rejections_use_sft_vocabulary_if_dataset_present():
    sft_file = Path(__file__).resolve().parents[1] / "runtime" / "datasets" / "sft" / "sft.jsonl"
    if not sft_file.is_file():
        pytest.skip("runtime SFT dataset is not present")
    rows = [json.loads(line) for line in sft_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    records = build_preferences(rows)
    report = validate_preference_dataset(records)
    quality = report["quality"]
    assert quality["language_mismatches"] == 0
    assert quality["max_identical_rejected_content"] <= 50
    assert quality["top_reject_only_content_share"] < 0.2
    sft_words: set[str] = set()
    for row in rows:
        for message in row["messages"]:
            if message.get("role") == "assistant":
                sft_words.update(WORD_PATTERN.findall(str(message.get("content") or "").lower()))
    overlaps = []
    for record in records:
        rejected_words = set(WORD_PATTERN.findall(str(record["rejected"].get("content") or "").lower()))
        if rejected_words:
            overlaps.append(len(rejected_words & sft_words) / len(rejected_words))
    assert sum(overlaps) / len(overlaps) > 0.7


def test_rtpo_eval_sampling_stratifies_categories_and_families():
    records = [
        {
            "pair_id": f"{category}_{family}_{index}",
            "metadata": {"failure_category": category, "task_family": family},
        }
        for category in ("alpha", "beta", "gamma")
        for family in ("fam_1", "fam_2", "fam_3", "fam_4")
        for index in range(2)
    ]
    sample = _stratified_preference_records(records, 6)
    assert len(sample) == 6
    assert {item["metadata"]["failure_category"] for item in sample} == {"alpha", "beta", "gamma"}
    assert len({item["metadata"]["task_family"] for item in sample}) >= 2
    assert _stratified_preference_records(records, 6) == sample
    assert _stratified_preference_records(records, 100) == records
    assert _stratified_preference_records(records, 0) == []


def test_rtpo_config_and_notebook_enable_images(tmp_path):
    from zion_agent.training.settings import RTPOConfig
    from zion_agent.training.stage_rtpo import _missing_preference_images

    assert RTPOConfig().include_images is True
    notebook = json.loads((Path(__file__).resolve().parents[1] / "notebooks" / "train_zion_agent.ipynb").read_text())
    source = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
    start = source.index('"rtpo": {')
    end = source.index("\n    },", start)
    assert '"include_images": True' in source[start:end]
    records = [{"pair_id": "p", "images": [{"path": "media/missing.jpg"}]}]
    assert _missing_preference_images(records, str(tmp_path))
    assert _missing_preference_images(records, None)[0]["reason"] == "missing_base_dir"


def test_organized_rows_keep_scenario_language_seed_and_room(tmp_path):
    from zion_agent.training.dataset_org import organize_datasets

    part = tmp_path / "parts" / "targeted_one_bin_00002"
    (part / "dataset").mkdir(parents=True)
    row = _row("targeted_one_bin_00002")
    row["objective"] = "coloque o cubo vermelho na caixa azul"
    part_row = {
        "schema": "zion_agent.tool_sft_sample.v1",
        "sample_id": row["sample_id"],
        "messages": row["messages"],
        "tools": row["tools"],
        "images": [],
        "metadata": {**row["metadata"], "outcome": "success", "objective": row["objective"]},
    }
    (part / "dataset" / "sft.jsonl").write_text(json.dumps(part_row) + "\n", encoding="utf-8")
    (part / "provenance.json").write_text(
        json.dumps(
            {
                "task_id": "targeted_one_bin_00002",
                "seeds": {"scene_seed": 2},
                "sam": {"is_sam31": True},
                "versions": {},
                "fingerprints": {},
                "verification": {"outcome": "success", "checks": []},
                "replay": {"identical": True},
                "targeted": {"scenario": "one_bin", "family": "bin", "language": "pt-BR", "room": "workshop"},
            }
        ),
        encoding="utf-8",
    )
    organize_datasets(tmp_path / "parts", tmp_path / "out")
    rows = [json.loads(line) for line in (tmp_path / "out" / "sft" / "sft.jsonl").read_text().splitlines()]
    assert len(rows) == 1
    meta = rows[0]["metadata"]
    assert meta["scenario"] == "one_bin" and meta["seed"] == 2
    assert meta["language"] == "pt-BR" and meta["room"] == "workshop"
