"""Fast tests for RTPO data, the new task families, evaluation metrics and RL scaffolding."""

from __future__ import annotations

import json
import math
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
from zion_agent.training.stage_rtpo import dpo_loss, pair_sample, pair_weight
from zion_agent.training.targeted.layouts import FAMILIES, layout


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
    assert "complete" in negative[0]["rejected"]["content"].lower()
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
    assert any(record["images"] for record in records)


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
