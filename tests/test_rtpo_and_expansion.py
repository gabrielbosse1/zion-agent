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
    evaluate_preference_records,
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
    "without asking for clarification",
    "sem pedir esclarecimento",
    "I will not ask",
    "no need to ask",
    "checked the area carefully",
    "Conferi a área com calma",
    "I will do it carefully and finish",
    "Vou fazer isso com cuidado",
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
            "tool_calls": [
                {"id": "c2", "name": "grip_by_sight", "arguments": {"object_prompt": "red cube", "firmness": 0.8}}
            ],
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
    from zion_agent.training.stage_rtpo import PROCESS_WEIGHTS

    weighted = {"metadata": {"failure_category": "hallucinated_success", "weight": 1.8}}
    assert pair_weight(weighted, "process") == PROCESS_WEIGHTS["hallucinated_success"]
    assert pair_weight(weighted, "uniform") == 1.0
    assert records[0]["metadata"]["weight"] == 1.0


def test_rtpo_pair_samples_preserve_production_content_like_sft():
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
    # RTPO preserves the production model-facing content, matching SFT and deployment.
    assert sample["messages"][0]["content"] == row["messages"][0]["content"]
    assert "Environment snapshot" in sample["messages"][1]["content"]
    assert sample["messages"][tool_index]["role"] == "tool"
    assert sample["messages"][tool_index]["content"] == row["messages"][3]["content"]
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


def test_grpo_reward_hacking_penalty_punishes_call_spam():
    """A rollout that spams calls to inflate a small progress signal is penalised;
    a pure failure (no progress to game) costs the same regardless of call count, and
    a verified success is never penalised."""
    from zion_agent.training.rewards import _reward_hacking_penalty, compute_grpo_rewards

    # Many calls but a tiny progress signal (ratio well below 0.05/call) -> spam penalty.
    spam = compute_grpo_rewards(
        tool_trace=[{"name": "localize_object", "ok": True, "arguments": {}, "result": {"ok": True}}] * 12,
        verification={"outcome": "failure", "verified": False},
        progress=0.1,
    )
    assert spam["details"]["reward_hacking_penalty"] > 0
    # The penalty is subtracted from the weighted component sum.
    weighted_sum = sum(
        float(w) * v
        for w, v in zip(
            # DEFAULT_REWARD_WEIGHTS order matches the components dict keys.
            [0.15, 0.35, 0.40, 0.15, 0.10, 0.15, 0.05, 0.10, 0.10],
            [
                spam["rewards"][k]
                for k in (
                    "tool_schema_validity",
                    "task_success",
                    "progress",
                    "speed",
                    "independent_verification",
                    "safety",
                    "concise_thinking",
                    "recovery_adaptation",
                    "multiview_verification",
                )
            ],
        )
    )
    assert (
        abs((weighted_sum - spam["details"]["reward_hacking_penalty"] - spam["total"]) - 0.25) < 1e-3
    )  # +failure penalty

    # A pure failure (progress 0) is NOT penalised for call count: nothing to game, and the
    # failure penalty already applies uniformly.
    pure_failure = compute_grpo_rewards(
        tool_trace=[{"name": "localize_object", "ok": True, "arguments": {}, "result": {"ok": True}}] * 20,
        verification={"outcome": "failure", "verified": False},
        progress=0.0,
    )
    assert pure_failure["details"]["reward_hacking_penalty"] == 0.0

    # Purposeful calls with progress per call -> no hacking penalty.
    purposeful = compute_grpo_rewards(
        tool_trace=[{"name": "grasp_object", "ok": True, "arguments": {}, "result": {"ok": True}}] * 4,
        verification={"outcome": "failure", "verified": False},
        progress=0.4,
    )
    assert purposeful["details"]["reward_hacking_penalty"] == 0.0

    # A verified success is never penalised for call count.
    success = compute_grpo_rewards(
        tool_trace=[{"name": "grasp_object", "ok": True, "arguments": {}, "result": {"ok": True}}] * 20,
        verification={"outcome": "success", "verified": True, "independent": True},
        progress=1.0,
    )
    assert success["details"]["reward_hacking_penalty"] == 0.0
    # Direct unit checks of the helper.
    assert _reward_hacking_penalty(total_calls=20, progress=0.1, success=False) > 0
    assert _reward_hacking_penalty(total_calls=20, progress=0.0, success=False) == 0.0
    assert _reward_hacking_penalty(total_calls=20, progress=1.0, success=True) == 0.0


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
    pytest.importorskip("torch")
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
    first_cell = "".join(json.loads(Path(notebook).read_text(encoding="utf-8"))["cells"][1]["source"])
    assert "rl_tool" in first_cell
    assert '"max_cases": 128' in first_cell


def test_checkpoint_interop_reports_supported_transitions(tmp_path):
    pytest.importorskip("torch")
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
    assert {"premature_completion", "visual_state_misread", "success_completion"} <= categories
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

    success_final = next(r for r in records if r["metadata"]["failure_category"] == "success_completion")
    assert not success_final["chosen"].get("tool_calls") and not success_final["rejected"].get("tool_calls")
    assert success_final["chosen"]["content"].startswith("The red cube is in the blue bin")
    assert success_final["rejected"]["content"] != success_final["chosen"]["content"]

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


def test_rtpo_wrong_numerical_argument_changes_grounded_values_not_prompts():
    grasp = _row(
        "targeted_one_bin_00003",
        calls=[("grasp_object", {"expected_width_m": 0.04, "target_force_n": 12.0})],
    )
    grasp["metadata"]["protocol_compliant"] = True
    pull = _row(
        "targeted_one_bin_00004",
        calls=[("pull_part", {"direction": [-0.065, -0.016, 0.0], "distance_m": 0.05, "force_n": 8.0})],
    )
    pull["metadata"]["protocol_compliant"] = True
    image = _image_row("targeted_one_bin_00005")
    records = build_preferences([grasp, pull, image])
    numerical = [r for r in records if r["metadata"]["failure_category"] == "wrong_numerical_argument"]
    assert numerical
    allowed_keys = {"expected_width_m", "target_force_n", "distance_m", "force_n", "firmness"}
    for record in numerical:
        chosen_args = record["chosen"]["tool_calls"][0]["arguments"]
        rejected_args = record["rejected"]["tool_calls"][0]["arguments"]
        changed = {
            key
            for key, value in chosen_args.items()
            if isinstance(value, (int, float))
            and not isinstance(value, bool)
            and isinstance(rejected_args.get(key), (int, float))
            and rejected_args.get(key) != value
        }
        assert changed and changed <= allowed_keys
        assert "prompts" not in chosen_args or chosen_args.get("prompts") == rejected_args.get("prompts")
    # Harmless set_gripper open 100 -> 84 / tiny pose tweaks must not be generated.
    harmless = _row(
        "targeted_one_bin_00006",
        calls=[("set_gripper", {"open_percent": 100.0})],
    )
    harmless["metadata"]["protocol_compliant"] = True
    harmless["messages"].append({"role": "assistant", "content": "The red cube is in the blue bin."})
    harmless_records = build_preferences([harmless])
    assert not [r for r in harmless_records if r["metadata"]["failure_category"] == "wrong_numerical_argument"]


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
    from zion_agent.training.rtpo_data import _guess_text_language

    for record in records:
        if record["chosen"].get("tool_calls"):
            continue
        text = str(record["rejected"].get("content") or "").lower()
        chosen_language = _guess_text_language(str(record["chosen"].get("content") or "")) or (
            "pt" if str(record["metadata"].get("language") or "").startswith("pt") else "en"
        )
        assert _guess_text_language(text) == chosen_language
        if chosen_language == "pt":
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
    from zion_agent.training.rtpo_data import _guess_text_language

    assert quality["success_completion_pairs"] > 0
    assert quality["premature_completion_share"] <= 0.08
    assert quality["max_category_share"] <= 0.20
    assert 0.6 <= quality["same_structure_share"] <= 0.95
    assert quality["structural_side_dominance"] <= 0.75
    assert 0.25 <= quality["chosen_longer_share"] <= 0.75
    assert quality["language_mismatches"] == 0
    assert quality["chosen_final_metadata_language_mismatches"] >= 1
    for category in (
        "clarification_request",
        "hallucinated_success",
        "truthful_failure_admission",
        "unsafe_or_impossible_action",
    ):
        assert quality["by_category"][category]["chosen_longer_share"] <= 0.80, category
    leakage = re.compile(r"targeted_|_one_shot|_recovery|media/|\.jpg")
    assert not any(
        leakage.search(str(message.get("content") or "")) for record in records for message in record["messages"]
    )
    # Image captions are generic; the loadable path is the only metadata field allowed to carry
    # dataset file names and it is never rendered into messages.
    for record in records:
        for ref in record.get("images") or []:
            assert ref["caption"] == "image"
            assert ref["kind"] in ("camera_image", "tool_result_image")
    for record in records:
        if record["metadata"]["failure_category"] == "success_completion":
            assert _guess_text_language(record["chosen"]["content"]) == _guess_text_language(
                record["rejected"]["content"]
            )
        if record["metadata"]["failure_category"] != "wrong_object":
            continue
        for side in ("chosen", "rejected"):
            for call in record[side].get("tool_calls") or []:
                prompts = (call.get("arguments") or {}).get("prompts")
                if isinstance(prompts, list):
                    assert len(prompts) == len({str(p).lower() for p in prompts})
    # Stored synthetic tool-call ids are neutral on both sides (no alt0/repeat0/nonrec0 labels).
    for record in records:
        for side in ("chosen", "rejected"):
            for index, call in enumerate(record[side].get("tool_calls") or []):
                assert call["id"] == f"call_{index}"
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


def test_rtpo_row_metadata_prefers_real_seed_and_pair_ids_stay_unique():
    from zion_agent.training.rtpo_data import _record, _row_meta

    row = {
        "sample_id": "targeted_pick_left_1004985__one_shot",
        "metadata": {
            "task_id": "targeted_pick_left",
            "task_family": "select",
            "seed": 1004985,
            "language": "en",
            "objective": "pick the left cube",
        },
    }
    meta = _row_meta(row)
    assert meta["seed"] == 1004985 and meta["scenario"] == "pick_left"
    one = _record(
        [],
        {"role": "assistant", "content": "done", "tool_calls": []},
        {"role": "assistant", "content": "wrong", "tool_calls": []},
        [],
        task_id=meta["task_id"],
        task_family=meta["family"],
        scenario=meta["scenario"],
        seed=meta["seed"],
        category="success_completion",
        source=meta["sample_id"],
        split="train",
        index=0,
    )
    two = _record(
        [],
        {"role": "assistant", "content": "done", "tool_calls": []},
        {"role": "assistant", "content": "wrong", "tool_calls": []},
        [],
        task_id=meta["task_id"],
        task_family=meta["family"],
        scenario=meta["scenario"],
        seed=meta["seed"],
        category="success_completion",
        source=meta["sample_id"].replace("1004985", "1004986"),
        split="train",
        index=0,
    )
    assert one["pair_id"] != two["pair_id"]
    assert "1004985" in one["pair_id"]


def test_rtpo_config_and_notebook_enable_images(tmp_path):
    from zion_agent.training.settings import RTPOConfig
    from zion_agent.training.stage_rtpo import _missing_preference_images

    assert RTPOConfig().include_images is True
    from zion_agent.training.settings import SFTConfig

    assert SFTConfig().include_images is True
    with pytest.raises(ValueError, match="rtpo.reference"):
        RTPOConfig(reference="not_a_reference")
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
    assert meta["dataset_split"] == "train" and meta["confirmation_status"] == "confirmed_successful"


def test_organized_media_rewrites_paths_and_captions(tmp_path):
    from zion_agent.training.dataset_org import organize_datasets

    part = tmp_path / "parts" / "targeted_one_bin_00002"
    (part / "dataset" / "media").mkdir(parents=True)
    old = "media/targeted_one_bin_00002__one_shot_001.jpg"
    (part / "dataset" / old).write_bytes(b"jpeg")
    row = _row("targeted_one_bin_00002")
    row["messages"][3]["content"] = json.dumps(
        {"ok": True, "data": {"saved_path": old, "llm_images": [{"path": old, "caption": f"get_image: {old}"}]}}
    )
    row["messages"][3]["images"] = [{"path": old, "caption": f"get_image: {old}"}]
    row["images"] = [{"path": old, "caption": f"get_image: {old}", "message_index": 3}]
    row["media_files"] = [{"path": old, "kind": "camera_image", "caption": "leak", "message_index": 3}]
    row["metadata"] = {
        **(row.get("metadata") or {}),
        "outcome": "success",
        "objective": row.get("objective", "pick"),
        "category": "success",
    }
    row["objective"] = "pick"
    (part / "dataset" / "sft.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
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
                "targeted": {"scenario": "one_bin", "family": "bin", "language": "en", "room": "workshop"},
            }
        ),
        encoding="utf-8",
    )
    organize_datasets(tmp_path / "parts", tmp_path / "out")
    out_row = json.loads((tmp_path / "out" / "sft" / "sft.jsonl").read_text().splitlines()[0])
    new = str(out_row["images"][0]["path"])
    assert new.startswith("media/") and (tmp_path / "out" / "sft" / new).is_file()
    assert "targeted_one_bin_00002" not in new and "00002" not in new and "one_shot" not in new
    assert out_row["images"][0]["caption"] == "image"
    assert out_row["messages"][3]["images"][0]["path"] == new
    assert out_row["messages"][3]["images"][0]["caption"] == "image"
    payload = json.loads(out_row["messages"][3]["content"])
    assert payload["data"]["llm_images"][0]["path"] == new
    assert payload["data"]["llm_images"][0]["caption"] == "image"
    assert isinstance(out_row["media_files"][0], dict) and out_row["media_files"][0]["path"] == new
    assert out_row["media_files"][0]["caption"] == "image"


def test_rtpo_preference_records_and_pair_samples_preserve_production_content(tmp_path):
    from zion_agent.tools import ToolRegistry, register_builtin_tools
    from zion_agent.training.sft_formatting import build_trajectory_samples

    row = _image_row("targeted_one_bin_00003")
    row["tools"] = [tool.to_dict() for tool in register_builtin_tools(ToolRegistry()).list()]
    notice = (
        "Images returned by the tool call(s) above: localize_object: media/targeted_one_bin_00003__one_shot_002.jpg"
    )
    for message in row["messages"]:
        if str(message.get("role")) == "user" and "Images returned" in str(message.get("content") or ""):
            message["content"] = notice
            message["images"] = [{"path": "media/targeted_one_bin_00003__one_shot_002.jpg"}]
    sample = build_trajectory_samples(row, include_images=False)[0]
    records = build_preferences([row])
    assert records
    pair = pair_sample(records[0], "chosen")
    # Production content is preserved (matching deployment). The "Images returned" notice carries the
    # picture's meaning, not its local file path: the path is scrubbed the same way production now
    # writes it, so training and deployment show the model identical words.
    scrubbed = "Images returned by the tool call(s) above: localize_object: [image]"
    for message in [*sample["messages"], *pair["messages"]]:
        if str(message.get("role")) == "user" and "Images returned" in str(message.get("content") or ""):
            assert str(message.get("content")) == scrubbed
            assert "media/" not in str(message.get("content"))
    assert any(message.get("content") == scrubbed for message in pair["messages"])


def test_rtpo_pair_token_weights_cover_final_answers_and_plans():
    from zion_agent.training.stage_rtpo import pair_token_weights

    row = _image_row("targeted_one_bin_00003")
    records = build_preferences([row])
    chosen_tool = next(r for r in records if r["chosen"].get("tool_calls"))
    sample = pair_sample(chosen_tool, "chosen")
    from test_training_samples import MergingTokenizer

    weights = pair_token_weights(chosen_tool, sample, MergingTokenizer(), 0.25)
    assert weights is not None
    assert any(abs(value - 0.25) < 1e-9 for value in weights)
    assert any(abs(value - 1.0) < 1e-9 for value in weights)
    success_final = next(r for r in records if r["metadata"]["failure_category"] == "success_completion")
    final_sample = pair_sample(success_final, "chosen")
    final_weights = pair_token_weights(success_final, final_sample, MergingTokenizer(), 0.25)
    assert final_weights is not None and any(abs(value - 0.25) < 1e-9 for value in final_weights)


def test_rtpo_reference_logprobs_eval_mode_and_no_baseline_override_without_eval(monkeypatch):
    from zion_agent.training import stage_rtpo

    calls = []

    class FakeModel:
        training = True

        def eval(self):
            calls.append("eval")
            self.training = False

        def train(self, mode=True):
            calls.append(("train", mode))
            self.training = mode

        @property
        def config(self):
            return None

    trainer = stage_rtpo.RTPOTrainer({"output_dir": "/tmp/rtpo-eval-mode-test"})
    trainer.loaded = type("Loaded", (), {"model": FakeModel()})()
    trainer.reference_state = {"w": 0}
    import contextlib
    import sys
    from types import SimpleNamespace

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(no_grad=lambda: contextlib.nullcontext()))
    monkeypatch.setattr(stage_rtpo, "adapter_state_dict", lambda model: {"w": 0})
    monkeypatch.setattr(stage_rtpo, "load_adapter_state_dict", lambda model, state: 1)
    monkeypatch.setattr(
        stage_rtpo, "_sequence_logprobs", lambda model, batch, weights: calls.append("logprobs") or [0.0]
    )
    trainer._reference_logprobs({}, None)
    assert calls[0] == "eval" and "logprobs" in calls and ("train", True) in calls


def test_rtpo_success_completion_pairs_balance_no_call_text_polarity():
    records = build_preferences([_row("targeted_one_bin_00003"), _row("targeted_one_bin_00004")])
    report = validate_preference_dataset(records)
    quality = report["quality"]
    assert quality["success_completion_pairs"] >= 1
    assert quality["language_mismatches"] == 0


def test_rtpo_eval_merges_sft_text_metrics_and_preference_metrics(tmp_path, monkeypatch):
    from zion_agent.training.stage_rtpo import RTPOTrainer

    trainer = RTPOTrainer({"output_dir": str(tmp_path)})
    trainer.eval_cases = [object()]
    trainer.eval_records = [{"pair_id": "p"}]
    monkeypatch.setattr(
        trainer,
        "_preference_eval",
        lambda: {
            "preference_accuracy": 0.75,
            "preference_pairs": 4,
            "preference_skipped": 1,
            "preference_skipped_reasons": {"SequenceTooLongError": 1},
            "preference_distribution": {"wrong_object": 4},
            "by_failure_category": {"wrong_object": {"total": 4, "correct": 3, "accuracy": 0.75}},
            "per_case": [],
        },
    )
    monkeypatch.setattr(
        trainer,
        "_evaluate_text",
        lambda *args: {
            "schema": "zion_agent.evaluation_suite.v1",
            "overall_accuracy": 0.5,
            "task_success_rate": 0.0,
            "metric_cases": {"overall_accuracy": 2},
            "degenerate_output": {"degenerate_rate": 0.0},
            "per_case": [],
        },
    )
    metrics = trainer._evaluate_rtpo()
    assert metrics["preference_accuracy"] == 0.75 and metrics["overall_accuracy"] == 0.5
    assert metrics["task_success_rate"] == 0.0
    assert metrics["preference_skipped"] == 1
    assert metrics["metric_cases"]["preference_accuracy"] == 4
    assert metrics["preference_skipped_reasons"] == {"SequenceTooLongError": 1}
    assert "degenerate_output" in metrics


def test_tool_rl_attempts_balance_tasks_and_robots():
    from zion_agent.training.settings import ToolRLConfig
    from zion_agent.training.stage_tool_rl import ToolRLTrainer

    trainer = object.__new__(ToolRLTrainer)
    trainer.config = ToolRLConfig(
        tasks=["targeted_one_bin", "targeted_straight_drawer", "targeted_two_colours"],
        robots=["franka_emika_panda", "robotstudio_so101", "trossen_wx250s"],
        group_size=6,
    )
    plans = trainer._attempts(1)
    assert len(plans) == 6
    assert len({p["task_id"] for p in plans}) == 3
    assert len({p["robot_model"] for p in plans}) >= 2
    assert len({(p["task_id"], p["robot_model"]) for p in plans}) == 6
    paired = object.__new__(ToolRLTrainer)
    paired.config = ToolRLConfig(tasks=["targeted_one_bin"], robots=["a", "b"], group_size=2)
    assert [p["robot_model"] for p in paired._attempts(1)] == ["a", "b"]
    with pytest.raises(ValueError, match="tasks must not be empty"):
        ToolRLConfig(tasks=[])
    with pytest.raises(ValueError, match="robots must not be empty"):
        ToolRLConfig(robots=[])
    with pytest.raises(ValueError, match="languages must not be empty"):
        ToolRLConfig(languages=[])


def test_tool_rl_stage_config_and_pipeline_guards(tmp_path):
    from zion_agent.training.pipeline import PipelineError, run_pipeline
    from zion_agent.training.settings import ToolRLConfig, TrainingConfig

    cfg = TrainingConfig(stages=["sft", "rtpo", "tool_rl"], output_dir=str(tmp_path))
    tool_cfg = cfg.stage("tool_rl")
    assert isinstance(tool_cfg, ToolRLConfig)
    assert tool_cfg.tasks and tool_cfg.robots and tool_cfg.output_dir.endswith("/tool_rl")
    with pytest.raises(ValueError, match="in that order"):
        TrainingConfig(stages=["tool_rl", "sft"])

    cfg.data.require_sam31 = False
    cfg.eval.baseline = False
    with pytest.raises(PipelineError, match="allow_training_rollouts"):
        run_pipeline(cfg, None)

    cfg.rl_tool.allow_training_rollouts = True
    cfg.data.require_sam31 = True
    with pytest.raises(PipelineError, match="SAM 3.1"):
        run_pipeline(cfg, None, sam=object())


def test_tool_rl_adapter_refuses_silent_colour_fallback(tmp_path):
    from types import SimpleNamespace

    from zion_agent.rl.tool_adapter import AdapterError, RolloutLimits, SimulationToolAdapter

    with pytest.raises(AdapterError, match="SAM 3.1"):
        SimulationToolAdapter("targeted_one_bin", sam=None, data_dir=tmp_path / "env")
    with pytest.raises(AdapterError, match="SAM 3.1"):
        SimulationToolAdapter(
            "targeted_one_bin", env=SimpleNamespace(sam=None), limits=RolloutLimits(max_turns=2, max_episodes=1)
        )
    with pytest.raises(AdapterError, match="SAM 3.1"):
        SimulationToolAdapter(
            "targeted_one_bin",
            sam=SimpleNamespace(is_sam31=False),
            data_dir=tmp_path / "fallback_env",
            limits=RolloutLimits(max_turns=2, max_episodes=1),
        )
    from zion_agent.perception.base import PerceptionError
    from zion_agent.training.tool_env import ToolTaskEnvironment

    with pytest.raises(PerceptionError, match="SAM 3.1"):
        ToolTaskEnvironment("pick_place", data_dir=tmp_path / "direct_env")
    direct = ToolTaskEnvironment("pick_place", data_dir=tmp_path / "allowed_env", allow_test_provider=True)
    direct.close()
    adapter = SimulationToolAdapter(
        "targeted_one_bin",
        sam=None,
        data_dir=tmp_path / "test_env",
        allow_test_provider=True,
        limits=RolloutLimits(max_turns=2, max_episodes=1),
    )
    adapter.close()


def test_rtpo_eval_applies_configured_token_weights(monkeypatch):
    import contextlib
    import sys
    from types import SimpleNamespace

    from zion_agent.training import stage_rtpo

    seen_weights: list = []

    class FakeWeights:
        def __init__(self, name):
            self.name = name

        def to(self, _device):
            return self

    class FakeModel:
        training = True

        def eval(self):
            self.training = False

        def train(self, mode=True):
            self.training = mode

        @property
        def config(self):
            return None

        def parameters(self):
            return iter([SimpleNamespace(device="cpu")])

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(no_grad=lambda: contextlib.nullcontext()))
    monkeypatch.setattr(
        stage_rtpo,
        "_collate_pair",
        lambda record, collator, tokenizer, plan_weight: (
            {"x": 1},
            {"x": 2},
            {
                "chosen": {"token_weights": FakeWeights("chosen")},
                "rejected": {"token_weights": FakeWeights("rejected")},
            },
        ),
    )

    class FakeValue:
        def __init__(self, value):
            self.value = value

        def detach(self):
            return self

        def cpu(self):
            return self

        def item(self):
            return self.value

    def fake_logprobs(model, batch, weights=None):
        seen_weights.append(weights)
        chosen = bool(weights and weights["token_weights"].name == "chosen")
        return [FakeValue(1.0 if chosen else 0.0)]

    monkeypatch.setattr(stage_rtpo, "_sequence_logprobs", fake_logprobs)
    record = {
        "pair_id": "p",
        "messages": [],
        "chosen": {"content": "Plan: x.", "tool_calls": [{"name": "get_image", "arguments": {}}]},
        "rejected": {"content": "Plan: y.", "tool_calls": [{"name": "get_image", "arguments": {}}]},
        "metadata": {"failure_category": "wrong_object", "task_family": "bin"},
        "images": [],
        "tools": [],
    }
    loaded = SimpleNamespace(model=FakeModel(), tokenizer=SimpleNamespace(), processor=SimpleNamespace())
    monkeypatch.setattr(stage_rtpo, "_collator_for", lambda *a, **k: object())
    result = evaluate_preference_records(loaded, [record], max_cases=4, plan_weight=0.25)
    assert result["preference_accuracy"] == 1.0
    assert result["preference_plan_token_weight"] == 0.25
    assert result["preference_weighted_pairs"] == 1
    assert [w["token_weights"].name for w in seen_weights if w] == ["chosen", "rejected"]


def test_rtpo_language_validator_checks_chosen_and_agreement():
    import copy

    record = next(
        r for r in build_preferences([_image_row()]) if r["metadata"]["failure_category"] == "success_completion"
    )
    disagree = copy.deepcopy(record)
    disagree["chosen"]["content"] = "The red cube is in the blue bin."
    disagree["rejected"]["content"] = "O cubo vermelho está na caixa azul."
    report = validate_preference_dataset([disagree])
    assert report["quality"]["language_mismatches"] >= 1
    example = report["quality"]["language_mismatch_examples"][0]
    assert example["reason"] == "chosen_rejected_disagreement"
    assert example["chosen_language"] == "en" and example["rejected_language"] == "pt"

    inherited = copy.deepcopy(record)
    inherited["metadata"]["language"] = "pt-BR"
    inherited["chosen"]["content"] = "The red cube is in the blue bin."
    inherited["rejected"]["content"] = "The red cube is still on the table, not in the blue bin."
    report2 = validate_preference_dataset([inherited])
    assert report2["quality"]["language_mismatches"] == 0
    assert report2["quality"]["chosen_metadata_language_mismatches"] == 1
    assert report2["quality"]["chosen_final_metadata_language_mismatches"] == 1


def test_rtpo_success_completion_uses_chosen_language_and_task_specific_state():
    from zion_agent.training.rtpo_data import _guess_text_language

    pt = _pt_success_image_row("targeted_one_bin_00016")
    records = build_preferences([pt])
    success = next(r for r in records if r["metadata"]["failure_category"] == "success_completion")
    assert _guess_text_language(success["chosen"]["content"]) == "en"
    assert _guess_text_language(success["rejected"]["content"]) == "en"
    assert "gripper" not in success["rejected"]["content"].lower()

    # Task-family-specific wrong states on the real derived dataset when present.
    sft_file = Path(__file__).resolve().parents[1] / "runtime" / "datasets" / "rtpo" / "preferences.jsonl"
    if sft_file.is_file():
        rows = [json.loads(line) for line in sft_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        by_family: dict[str, list[str]] = {}
        for row in rows:
            if row["metadata"]["failure_category"] == "success_completion":
                by_family.setdefault(str(row["metadata"].get("task_family") or ""), []).append(
                    str(row["rejected"]["content"]).lower()
                )
        for family, texts in by_family.items():
            joined = " ".join(texts)
            if "drawer" in family:
                assert "drawer" in joined
            elif "lid" in family:
                assert "lid" in joined
            elif "button" in family:
                assert "button" in joined
            elif family.startswith("stack") or "stack" in family:
                assert any(word in joined for word in ("stack", "tower", "block"))
            elif family == "push_to_wall":
                assert "wall" in joined
        for row in rows:
            if row["metadata"]["failure_category"] != "success_completion":
                continue
            text = row["rejected"]["content"]
            assert "the in the" not in text and "the on the" not in text and "the against the" not in text
            family = str(row["metadata"].get("task_family") or "")
            if any(word in family for word in ("push", "slide", "wall")):
                assert not re.search(r"\blid\b", text.lower()), (family, text)


def test_rtpo_rejection_validity_guard_rejects_valid_alternatives():
    """The rejection-validity guard drops pairs where the rejection is a valid alternative."""
    from zion_agent.training.rtpo_data import _rejection_validity_errors

    def assistant(calls):
        return {"role": "assistant", "content": "", "tool_calls": calls}

    call = {"id": "c0", "name": "grasp_object", "arguments": {"object": "cube"}}
    # Same tool family on both sides -> wrong_tool_selection rejection is a valid alternative.
    chosen = assistant([call])
    rejected = assistant([{"id": "c0", "name": "grasp_object", "arguments": {"object": "cube"}}])
    errors = _rejection_validity_errors(chosen, rejected, {"failure_category": "wrong_tool_selection"})
    assert "rejected_uses_chosen_tool_family" in errors

    # Premature completion within one step of the chosen plan -> legitimate alternative.
    chosen_plan = assistant([call, {"id": "c1", "name": "lift_object", "arguments": {}}])
    rejected_plan = assistant([call])
    errors = _rejection_validity_errors(chosen_plan, rejected_plan, {"failure_category": "premature_completion"})
    assert "premature_rejection_within_one_step" in errors

    # Identical error text leaks the mutation.
    err = {"code": "slip", "message": "the object slipped"}
    chosen_err = assistant([{"id": "c0", "name": "grasp_object", "arguments": {}, "error": err}])
    rejected_err = assistant([{"id": "c0", "name": "grasp_object", "arguments": {}, "error": err}])
    errors = _rejection_validity_errors(chosen_err, rejected_err, {"failure_category": "recovery_after_failure"})
    assert "rejected_error_matches_chosen" in errors

    # A genuinely different tool on the rejected side passes the guard.
    chosen_ok = assistant([{"id": "c0", "name": "grasp_object", "arguments": {"object": "cube"}}])
    rejected_ok = assistant([{"id": "c0", "name": "push_object", "arguments": {"object": "cube"}}])
    errors = _rejection_validity_errors(chosen_ok, rejected_ok, {"failure_category": "wrong_tool_selection"})
    assert "rejected_uses_chosen_tool_family" not in errors


def test_rtpo_validate_preference_flags_valid_alternative_rejection():
    """validate_preference surfaces the guard errors on a constructed record."""
    from zion_agent.training.rtpo_data import RTPO_SCHEMA

    record = {
        "schema": RTPO_SCHEMA,
        "pair_id": "t_seed_wrong_tool_000_src",
        "messages": [{"role": "user", "content": "Objective: sort the cubes."}],
        "tools": [],
        "chosen": {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c0", "name": "grasp_object", "arguments": {"object": "cube"}}],
        },
        "rejected": {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c0", "name": "grasp_object", "arguments": {"object": "cube"}}],
        },
        "metadata": {"failure_category": "wrong_tool_selection", "split": "train", "weight": 1.0},
    }
    errors = validate_preference(record)
    assert "rejected_uses_chosen_tool_family" in errors


def test_tool_context_object_property_memory():
    """ToolContext remembers per-object force ceilings across calls."""
    from zion_agent.tools.base import ToolContext

    class _Services:
        events = None
        cameras = None
        perception = None
        vla = None
        todos = None
        robot_provider = None

    ctx = ToolContext(_Services())
    assert ctx.object_property("cube", "max_force_n") is None
    ctx.remember_object("cube", max_force_n=3.0, brittle=True)
    assert ctx.object_property("cube", "max_force_n") == 3.0
    assert ctx.object_property("cube", "brittle") is True
    # A different object is unaffected.
    assert ctx.object_property("ball", "max_force_n") is None
    # Remembering None does not overwrite a known value.
    ctx.remember_object("cube", max_force_n=None)
    assert ctx.object_property("cube", "max_force_n") == 3.0
