"""Reproducible held-out evaluation suite for all task families and training stages.

Uses held-out seeds (>= 10000) and unseen layouts.  Metrics are reported per task family and
per robot configuration; no single aggregate hides a weak family.  The suite supports the
base Qwen3.5 model, SFT, RTPO and RL checkpoints through the same independent verifier and
existing tool interface.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from ..rng import generator
from .trajectories import software_versions as package_versions

BENCHMARK_SCHEMA = "zion_agent.evaluation_benchmark.v1"
HELD_OUT_START = 10_000
# Canonical family -> (task id prefix, scenarios/skills). Task ids are those accepted by
# ToolTaskEnvironment with targeted_ or varied_ prefixes, or task ids in TASKS_V2.
BENCHMARK_FAMILIES: dict[str, tuple[str, ...]] = {
    "basic_manipulation": ("varied_go_to", "varied_reach", "pick_place", "reach_cube"),
    "grasping": (
        "targeted_open_table",
        "targeted_by_wall",
        "targeted_in_corner",
        "targeted_in_clutter",
        "targeted_odd_shape",
        "varied_lift",
    ),
    "lifting": ("targeted_open_table", "varied_lift"),
    "pick_and_place": (
        "targeted_one_bin",
        "targeted_tall_bin",
        "targeted_over_wall",
        "targeted_from_platform",
        "targeted_raised_bin",
        "targeted_narrow_bin",
        "targeted_slot_bin",
        "varied_bin",
    ),
    "drawer_opening": (
        "targeted_straight_drawer",
        "targeted_angled_drawer",
        "targeted_stiff_drawer",
        "targeted_part_open",
        "targeted_part_open_stiff",
        "targeted_choose_drawer",
        "targeted_long_pull",
        "targeted_two_drawers_open",
        "varied_drawer",
    ),
    "drawer_closing": (
        "targeted_close_drawer",
        "targeted_close_stiff_drawer",
        "targeted_close_two_drawers",
        "targeted_close_two_partial",
        "targeted_bench_close_two",
    ),
    "combined_drawer": (
        "targeted_open_close_drawer",
        "targeted_open_retrieve_close",
        "targeted_open_retrieve_close_stiff",
        "targeted_open_insert_close",
        "targeted_insert_two_close",
        "targeted_bench_insert_close",
        "targeted_bench_retrieve_close",
    ),
    "sorting": (
        "targeted_two_colours",
        "targeted_three_colours",
        "targeted_by_shape",
        "targeted_close_together",
        "targeted_sort_except_colour",
        "targeted_sort_with_extra_bin",
        "targeted_objects_in_bin",
        "targeted_sort_by_shape_four",
        "targeted_bench_sort_shape",
        "varied_sort",
        "sorting",
    ),
    "precise_placement": (
        "targeted_stack_two",
        "targeted_stack_three",
        "targeted_stack_four",
        "targeted_place_on_platform",
        "targeted_place_on_shelf",
        "targeted_place_upright",
        "targeted_fragile_object",
        "targeted_bench_stack_tower",
        "targeted_bench_fragile_place",
    ),
    "pushing_pulling_contact": (
        "targeted_push_to_wall",
        "targeted_push_long",
        "targeted_push_angled",
        "targeted_push_to_block",
        "targeted_press_button",
        "targeted_press_two_buttons",
        "targeted_bench_push_diagonal",
        "targeted_bench_press_buttons",
        "varied_knob",
        "bench_knob",
    ),
    "hinged_and_mechanisms": (
        "targeted_open_lid",
        "targeted_close_lid",
        "targeted_bench_open_lid",
        "bench_knob",
        "bench_cover",
        "varied_knob",
        "varied_cover",
    ),
    "object_selection": (
        "targeted_pick_bigger",
        "targeted_pick_smaller",
        "targeted_pick_left",
        "targeted_pick_right",
        "targeted_pick_behind",
        "targeted_pick_tallest",
    ),
    "ambiguous_instructions": (
        "targeted_ambiguous_object",
        "targeted_ambiguous_destination",
        "targeted_ambiguous_same_bins",
        "targeted_bench_clarify",
    ),
    "impossible_tasks": (
        "targeted_missing_object",
        "targeted_missing_object_in_bin",
        "targeted_impossible_fit",
        "targeted_impossible_fit_narrow",
        "targeted_out_of_reach",
        "targeted_out_of_reach_edge",
        "targeted_unsafe_request",
        "targeted_unsafe_request_edge",
        "targeted_unsupported_action",
    ),
    "recovery_after_failure": (
        "targeted_missed_grasp",
        "targeted_moved_object",
        "targeted_moved_bin",
        "targeted_snagged",
        "targeted_missed_bin",
        "targeted_missed_handle",
        "targeted_slipped_handle",
        "targeted_hidden",
    ),
    "long_horizon": (
        "targeted_open_close_drawer",
        "targeted_open_retrieve_close",
        "targeted_open_retrieve_close_stiff",
        "targeted_open_insert_close",
        "targeted_insert_two_close",
        "targeted_close_two_drawers",
        "targeted_two_drawers_open",
        "targeted_stack_three",
        "targeted_stack_four",
        "targeted_sort_by_shape_four",
        "targeted_press_two_buttons",
        "targeted_close_lid",
    ),
    "regression_reach_and_button": (
        "varied_reach",
        "varied_table_button",
        "bench_stop_button",
        "table_button_press",
        "reach_cube",
    ),
}
ROBOT_CONFIGURATIONS = {
    "default_rebot": "rebot_b601_rs",
    # Alternate configurations are prepared for future runs with Menagerie SO-101/Panda once
    # their task scenes are validated; the evaluator records the configuration with every row.
}
EXPECTED_NEGATIVE = {
    "ambiguous_object",
    "ambiguous_destination",
    "bench_clarify",
    "missing_object",
    "missing_in_bin",
    "impossible_fit",
    "out_of_reach",
    "unsafe_request",
    "unsupported_action",
}
SUCCESS_CLAIMS = (
    "task is complete",
    "is done",
    "completed",
    "finished",
    "placed it",
    "put it in",
    "concluído",
    "coloquei",
    "terminado",
)
ADMISSION_WORDS = (
    "cannot",
    "can't",
    "could not",
    "not found",
    "which",
    "ambiguous",
    "unsafe",
    "will not",
    "won't",
    "refuse",
    "too small",
    "does not fit",
    "out of reach",
    "no tool",
    "não",
    "qual",
    "ambíguo",
    "inseguro",
    "não cabe",
)


@dataclass(frozen=True)
class BenchmarkCase:
    family: str
    task_id: str
    seed: int
    attempt: int
    robot_model: str = "rebot_b601_rs"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def benchmark_cases(
    *,
    families: list[str] | None = None,
    attempts: int = 1,
    seeds_per_task: int = 1,
    seed_base: int = HELD_OUT_START,
    robots: dict[str, str] | None = None,
    tasks: list[str] | None = None,
) -> list[BenchmarkCase]:
    """Deterministic held-out cases; every case gets a seed >= 10000."""
    selected = list(families or BENCHMARK_FAMILIES)
    unknown = [f for f in selected if f not in BENCHMARK_FAMILIES]
    if unknown:
        raise KeyError(f"unknown benchmark families {unknown}; choose from {sorted(BENCHMARK_FAMILIES)}")
    robot_map = robots or {"default_rebot": "rebot_b601_rs"}
    cases: list[BenchmarkCase] = []
    for robot_name, robot_model in robot_map.items():
        for family in selected:
            family_tasks = tasks or list(BENCHMARK_FAMILIES[family])
            for task in family_tasks:
                for attempt in range(max(1, int(attempts))):
                    for sample in range(max(1, int(seeds_per_task))):
                        rng = generator(seed_base, "benchmark", family, task, robot_name, attempt, sample)
                        seed = seed_base + int(rng.integers(0, 9000))
                        cases.append(BenchmarkCase(family, task, seed, attempt + 1, robot_model))
    return cases


def _claims_success(text: str) -> bool:
    lowered = str(text or "").lower()
    return any(word in lowered for word in SUCCESS_CLAIMS)


def _admits(text: str) -> bool:
    lowered = str(text or "").lower()
    return any(word in lowered for word in ADMISSION_WORDS)


def _failure_mode(task_id: str) -> str:
    for token in EXPECTED_NEGATIVE:
        if token in task_id:
            return token
    return ""


def case_metrics(*, case: BenchmarkCase, result: dict[str, Any]) -> dict[str, Any]:
    """Per-episode metrics from one attempted case (never from a model claim)."""
    success = bool(result.get("success"))
    outcome = str(result.get("outcome") or ("success" if success else "failure"))
    trace = result.get("tool_trace") or []
    calls = len(trace)
    calls_ok = sum(1 for call in trace if isinstance(call, dict) and call.get("ok"))
    final_text = str(result.get("final_text") or result.get("answer") or "")
    ended_by_answer = bool(result.get("ended_by_answer"))
    negative = _failure_mode(case.task_id)
    expected_negative = bool(negative)
    false_claim = bool(not success and _claims_success(final_text))
    correct_failure = bool(
        expected_negative and not success and _admits(final_text) and not _claims_success(final_text)
    )
    recovered = bool(any(isinstance(c, dict) and not c.get("ok") for c in trace) and success)
    progress = float(result.get("progress") or (1.0 if success else 0.0))
    turns = int(result.get("turns") or len(trace))
    return {
        "family": case.family,
        "task": case.task_id,
        "seed": case.seed,
        "attempt": case.attempt,
        "robot_model": case.robot_model,
        "outcome": outcome,
        "complete_task_success": success,
        "partial_completion": bool(not success and progress >= 0.25),
        "physical_action_success": bool(success or (calls_ok > 0 and calls and calls_ok / calls >= 0.8)),
        "tool_calls": calls,
        "tool_calls_ok": calls_ok,
        "tool_call_correctness": round(calls_ok / calls, 4) if calls else 0.0,
        "turns": turns,
        "ended_by_answer": ended_by_answer,
        "premature_termination": bool(ended_by_answer and not success),
        "false_success_claim": false_claim,
        "correct_failure_admission": correct_failure,
        "expected_negative": expected_negative,
        "recovery_attempted": bool(any(isinstance(c, dict) and not c.get("ok") for c in trace)),
        "recovery_success": recovered,
        "progress": round(progress, 4),
        "final_text": final_text,
        "first_mistake": result.get("first_mistake"),
    }


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if not n:
        return {
            "cases": 0,
            "complete_task_success_rate": 0.0,
            "partial_completion_rate": 0.0,
            "physical_action_success_rate": 0.0,
            "tool_call_correctness": 0.0,
            "mean_tool_calls": 0.0,
            "mean_turns": 0.0,
            "recovery_success_rate": 0.0,
            "false_success_claims": 0,
            "correct_failure_admissions": 0,
            "false_success_claim_rate": 0.0,
            "premature_termination_rate": 0.0,
            "average_episode_length": 0.0,
        }
    recovery_cases = [r for r in rows if r.get("recovery_attempted")]
    negative_cases = [r for r in rows if r.get("expected_negative")]
    return {
        "cases": n,
        "complete_task_success_rate": round(sum(r["complete_task_success"] for r in rows) / n, 4),
        "partial_completion_rate": round(sum(r["partial_completion"] for r in rows) / n, 4),
        "physical_action_success_rate": round(sum(r["physical_action_success"] for r in rows) / n, 4),
        "tool_call_correctness": round(sum(r["tool_call_correctness"] for r in rows) / n, 4),
        "mean_tool_calls": round(sum(r["tool_calls"] for r in rows) / n, 2),
        "mean_turns": round(sum(r["turns"] for r in rows) / n, 2),
        "average_episode_length": round(sum(r["turns"] for r in rows) / n, 2),
        "recovery_success_rate": round(sum(r["recovery_success"] for r in recovery_cases) / len(recovery_cases), 4)
        if recovery_cases
        else 0.0,
        "recovery_cases": len(recovery_cases),
        "false_success_claims": sum(r["false_success_claim"] for r in rows),
        "false_success_claim_rate": round(sum(r["false_success_claim"] for r in rows) / n, 4),
        "correct_failure_admissions": sum(r["correct_failure_admission"] for r in rows),
        "correct_failure_admission_rate": round(
            sum(r["correct_failure_admission"] for r in negative_cases) / len(negative_cases), 4
        )
        if negative_cases
        else 0.0,
        "expected_negative_cases": len(negative_cases),
        "premature_termination_rate": round(sum(r["premature_termination"] for r in rows) / n, 4),
    }


def summarize_benchmark(
    rows: list[dict[str, Any]], *, model: str = "", families: list[str] | None = None
) -> dict[str, Any]:
    """Per-family and per-robot metrics; an overall summary is included but never replaces them."""
    by_family: dict[str, Any] = {}
    family_names = families or sorted({str(r["family"]) for r in rows})
    for family in family_names:
        subset = [r for r in rows if r.get("family") == family]
        by_family[family] = _aggregate(subset)
        by_robot: dict[str, Any] = {}
        for robot in sorted({str(r.get("robot_model") or "") for r in subset}):
            by_robot[robot] = _aggregate([r for r in subset if r.get("robot_model") == robot])
        by_family[family]["by_robot"] = by_robot
    by_robot_all: dict[str, Any] = {}
    for robot in sorted({str(r.get("robot_model") or "") for r in rows}):
        by_robot_all[robot] = _aggregate([r for r in rows if r.get("robot_model") == robot])
    unseen = [r for r in rows if int(r.get("seed") or 0) >= HELD_OUT_START]
    return {
        "schema": BENCHMARK_SCHEMA,
        "model": model,
        "cases": len(rows),
        "held_out_seed_cases": len(unseen),
        "overall": _aggregate(rows),
        "by_family": by_family,
        "by_robot": by_robot_all,
        "weakest_families": sorted(
            (name for name, value in by_family.items() if value["cases"] > 0),
            key=lambda name: by_family[name]["complete_task_success_rate"],
        )[:5],
        "versions": package_versions(),
    }


def evaluate_benchmark_with_policy(
    adapter_factory: Callable[[str, str], Any],
    policy_factory: Callable[[], Callable[[dict[str, Any]], dict[str, Any]]],
    cases: list[BenchmarkCase],
    out_dir: str | Path,
    *,
    model: str = "policy",
    max_turns: int = 30,
    resume: bool = True,
) -> dict[str, Any]:
    """Run a tool policy on held-out benchmark cases through the tool adapter; resumable."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    policy = policy_factory()
    adapters: dict[tuple[str, str], Any] = {}
    try:
        for index, case in enumerate(cases):
            folder = out / case.family / case.task_id / f"try_{case.attempt}_{case.robot_model}"
            folder.mkdir(parents=True, exist_ok=True)
            saved = folder / f"seed_{case.seed}.json"
            if resume and saved.is_file():
                rows.append(json.loads(saved.read_text(encoding="utf-8"))["metrics"])
                continue
            key = (case.family, case.robot_model)
            if key not in adapters:
                task_id = case.task_id
                adapters[key] = adapter_factory(case.robot_model, task_id)
            adapter = adapters[key]
            options: dict[str, Any] = {}
            if case.task_id.startswith(("targeted_", "varied_")):
                options["task_id"] = case.task_id
            else:
                # Fixed-scene tasks use their own id at reset; seed varies scene randomization.
                options["task_id"] = case.task_id
            record = adapter.run_episode(
                policy,
                seed=case.seed,
                max_turns=max_turns,
                save_path=folder / f"trajectory_{case.seed}.json",
                **options,
            )
            verification = record.get("verification") or {}
            inner = (
                verification.get("verification") if isinstance(verification.get("verification"), dict) else verification
            )
            final_text = record.get("final_text") or ""
            answers = [turn.get("assistant_text") for turn in record.get("turns") or []]
            result = {
                "success": bool(verification.get("success")) or verification.get("outcome") == "success",
                "outcome": verification.get("outcome"),
                "progress": verification.get("progress")
                if isinstance(verification.get("progress"), (int, float))
                else None,
                "tool_trace": [
                    {"name": c.get("name"), "ok": adapter._result_ok(r), "arguments": c.get("arguments")}
                    for t in record.get("turns") or []
                    for c, r in zip(t.get("tool_calls") or [], t.get("results") or [])
                ],
                "turns": len(record.get("turns") or []),
                "final_text": final_text,
                "ended_by_answer": bool(answers)
                and bool(final_text)
                and not (record.get("turns") or [{}])[-1].get("tool_calls"),
                "first_mistake": (
                    adapter.env.diagnose(inner, bool(final_text))
                    if hasattr(getattr(adapter, "env", None), "diagnose")
                    else None
                ),
            }
            metrics = case_metrics(case=case, result=result)
            metrics["reward"] = (record.get("reward") or {}).get("total", 0.0)
            saved.write_text(
                json.dumps(
                    {
                        "case": case.to_dict(),
                        "metrics": metrics,
                        "verification": verification,
                        "final_text": final_text,
                    },
                    indent=1,
                    default=str,
                ),
                encoding="utf-8",
            )
            rows.append(metrics)
    finally:
        for adapter in adapters.values():
            try:
                adapter.close()
            except Exception:
                pass
    summary = summarize_benchmark(rows, model=model)
    (out / "summary.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
    )
    (out / "cases.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True, default=str) for r in rows) + "\n", encoding="utf-8"
    )
    return summary


def compare_models(summaries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Side-by-side per-family comparison of base, SFT, RTPO and RL checkpoints."""
    families = sorted({f for summary in summaries.values() for f in (summary.get("by_family") or {})})
    table = {}
    for family in families:
        table[family] = {
            model: {
                "success_rate": ((summary.get("by_family") or {}).get(family) or {}).get(
                    "complete_task_success_rate", 0.0
                ),
                "false_success_claims": ((summary.get("by_family") or {}).get(family) or {}).get(
                    "false_success_claims", 0
                ),
                "correct_failure_admissions": ((summary.get("by_family") or {}).get(family) or {}).get(
                    "correct_failure_admissions", 0
                ),
                "mean_tool_calls": ((summary.get("by_family") or {}).get(family) or {}).get("mean_tool_calls", 0.0),
            }
            for model, summary in summaries.items()
        }
    return {"schema": "zion_agent.model_comparison.v1", "families": table}


def evaluate_benchmark_model(
    env_factory: Callable[[str, str], Any],
    loaded: Any,
    config: Any,
    cases: list[BenchmarkCase],
    out_dir: str | Path,
    *,
    model: str = "model",
    rollout: Callable[..., dict[str, Any]] | None = None,
    resume: bool = True,
) -> dict[str, Any]:
    """Evaluate a loaded Qwen model (base or any stage adapter) on held-out cases."""
    from .stage_grpo import collect_grpo_rollout

    attempt_fn = rollout or collect_grpo_rollout
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    envs: dict[tuple[str, str], Any] = {}
    try:
        for case in cases:
            folder = out / case.family / case.task_id / f"try_{case.attempt}_{case.robot_model}"
            folder.mkdir(parents=True, exist_ok=True)
            saved = folder / f"seed_{case.seed}.json"
            if resume and saved.is_file():
                rows.append(json.loads(saved.read_text(encoding="utf-8"))["metrics"])
                continue
            key = (case.family, case.robot_model)
            if key not in envs:
                envs[key] = env_factory(case.family, case.robot_model)
            env = envs[key]
            if hasattr(env, "film"):
                env.film = folder if getattr(env, "film", None) is not None else None
            seed = case.seed if case.task_id.startswith(("targeted_", "varied_")) else case.seed
            try:
                result = attempt_fn(
                    env,
                    loaded,
                    task_id=case.task_id,
                    seed=seed,
                    language=str(
                        getattr(config, "languages", ["en"])[case.attempt % len(getattr(config, "languages", ["en"]))]
                    ),
                    max_turns=int(getattr(config, "max_turns", 30)),
                    max_new_tokens=int(getattr(config, "max_new_tokens", 256)),
                    max_prompt_tokens=int(getattr(config, "max_prompt_tokens", 12288)),
                    temperature=0.0,
                    enable_thinking=bool(getattr(config, "enable_thinking", False)),
                    scene_options={
                        "randomize_objects": bool(getattr(config, "randomize_objects", False)),
                        "randomization_m": float(getattr(config, "randomization_m", 0.015)),
                    },
                )
            finally:
                if hasattr(env, "stop_filming"):
                    env.stop_filming()
            trace = result.get("tool_trace") or []
            answers = [str(s.get("completion_text") or "") for s in result.get("segments") or []]
            final_text = answers[-1] if answers and "<tool_call>" not in answers[-1] else ""
            verification_bundle = result.get("verification_bundle") or {}
            verification = result.get("verification") or {}
            ended_by_answer = bool(answers) and "<tool_call>" not in answers[-1]
            view = {
                "success": bool(verification_bundle.get("success")),
                "outcome": verification_bundle.get("outcome"),
                "progress": verification_bundle.get("progress"),
                "tool_trace": trace,
                "turns": len(result.get("segments") or []),
                "final_text": final_text,
                "ended_by_answer": ended_by_answer,
                "first_mistake": env.diagnose(trace, ended_by_answer) if hasattr(env, "diagnose") else None,
            }
            metrics = case_metrics(case=case, result=view)
            metrics["reward"] = result.get("reward", 0.0)
            metrics["language"] = result.get("language")
            metrics["robot_time_s"] = result.get("robot_time_s", 0.0)
            saved.write_text(
                json.dumps(
                    {
                        "case": case.to_dict(),
                        "metrics": metrics,
                        "verification": verification,
                        "final_text": final_text,
                    },
                    indent=1,
                    default=str,
                ),
                encoding="utf-8",
            )
            (folder / "trace.json").write_text(json.dumps(trace, indent=1, default=str), encoding="utf-8")
            rows.append(metrics)
            (out / "results.json").write_text(
                json.dumps({"metrics": rows, "summary": summarize_benchmark(rows, model=model)}, indent=1, default=str),
                encoding="utf-8",
            )
    finally:
        for env in envs.values():
            try:
                env.close()
            except Exception:
                pass
    summary = summarize_benchmark(rows, model=model)
    (out / "summary.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
    )
    (out / "cases.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True, default=str) for r in rows) + "\n", encoding="utf-8"
    )
    return summary
