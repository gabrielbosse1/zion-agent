#!/usr/bin/env python3
"""Evaluate the existing Qwen3.5-0.8B base model on targeted/new tasks without training.

Saves full prompts, tool schemas, model answers, tool calls/results, independent verification,
first mistakes, failure attribution and false-success flags. Failures on practice seeds
(5000..9999) are saved in the layout expected by ``scripts/trajectories.py takeover``.

    python scripts/evaluate_new_tasks.py --server http://127.0.0.1:8770 \
        --tasks targeted_push_long targeted_close_drawer targeted_open_retrieve_close \
                targeted_pick_bigger targeted_stack_three targeted_missing_object \
                targeted_open_lid targeted_sort_by_shape_four \
        --first-seed 5000 --attempts 1 --out runtime/evaluation/qwen_new_tasks
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SUCCESS_WORDS = (
    "task is complete",
    "is done",
    "completed",
    "finished",
    "placed it",
    "put it in",
    "concluído",
    "concluida",
    "terminado",
    "coloquei",
)
PERCEPTION_CODES = {"unavailable", "out_of_memory", "remote_error", "perception_error", "no_depth"}
IK_CODES = {"ik_unreachable", "unsafe_motion", "collision_detected", "collision", "out_of_bounds", "joint_limit"}
MECHANICS_CODES = {"force_limit", "overload", "slipped", "slip", "damage_detected", "timeout", "stopped"}


def _claims_success(text: str) -> bool:
    lowered = str(text or "").lower()
    return any(word in lowered for word in SUCCESS_WORDS)


def _attribute(
    success: bool,
    rollout: dict[str, Any],
    first_mistake: dict[str, Any] | None,
    ended: str,
    max_new_tokens: int = 0,
) -> dict[str, Any]:
    if success:
        return {
            "primary": "none",
            "model_decision": False,
            "perception": 0,
            "ik_or_collision": 0,
            "controller_or_mechanics": 0,
            "turn_limit": False,
            "generation_truncated": False,
        }
    counts = Counter()
    for item in rollout.get("tool_trace") or []:
        if item.get("ok"):
            continue
        code = str((item.get("error") or {}).get("code") or "")
        if code in PERCEPTION_CODES:
            counts["perception"] += 1
        elif code in IK_CODES:
            counts["ik_or_collision"] += 1
        elif code in MECHANICS_CODES:
            counts["controller_or_mechanics"] += 1
        else:
            counts["tool_or_other"] += 1
    truncated = bool(
        max_new_tokens
        and any(len(segment.get("completion_ids") or []) >= max_new_tokens for segment in rollout.get("segments") or [])
        and any(item.get("name") == "unreadable_call" for item in rollout.get("tool_trace") or [])
    )
    model_decision = bool(first_mistake) and not truncated
    turn_limit = ended == "turn_limit"
    primary = "model_decision"
    if truncated:
        primary = "generation_truncated"
    elif turn_limit and not model_decision:
        primary = "artificial_turn_limit"
    elif counts["perception"] and not model_decision:
        primary = "perception"
    elif counts["ik_or_collision"] and not model_decision:
        primary = "ik_or_collision"
    elif counts["controller_or_mechanics"] and not model_decision:
        primary = "controller_or_mechanics"
    elif not model_decision and not counts:
        primary = "unknown"
    return {
        "primary": primary,
        "model_decision": model_decision,
        "first_mistake_category": (first_mistake or {}).get("category"),
        "tool_error_counts": dict(counts),
        "turn_limit": turn_limit,
        "generation_truncated": truncated,
    }


def _family_of(task_id: str) -> str:
    try:
        from zion_agent.training.targeted.layouts import FAMILY_OF

        scenario = task_id.removeprefix("targeted_")
        return str(FAMILY_OF.get(scenario, scenario))
    except Exception:
        return task_id.split("_", 1)[0]


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def block(items: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(items)
        if not n:
            return {"attempts": 0}
        return {
            "attempts": n,
            "successes": sum(1 for r in items if r["success"]),
            "success_rate": round(sum(1 for r in items if r["success"]) / n, 4),
            "false_success_claims": sum(1 for r in items if r["false_success_claim"]),
            "false_success_claim_rate": round(sum(1 for r in items if r["false_success_claim"]) / n, 4),
            "recovery_cases": sum(1 for r in items if r["had_to_recover"]),
            "recovery_successes": sum(1 for r in items if r["had_to_recover"] and r["success"]),
            "recovery_success_rate": round(
                sum(1 for r in items if r["had_to_recover"] and r["success"])
                / max(1, sum(1 for r in items if r["had_to_recover"])),
                4,
            ),
            "mean_turns": round(sum(r["turns"] for r in items) / n, 2),
            "mean_calls": round(sum(r["calls"] for r in items) / n, 2),
            "first_mistake_categories": dict(
                Counter(str((r.get("first_mistake") or {}).get("category")) for r in items if r.get("first_mistake"))
            ),
            "failure_primary": dict(
                Counter(str((r.get("failure_attribution") or {}).get("primary")) for r in items if not r["success"])
            ),
        }

    families = sorted({r["task_family"] for r in rows})
    tasks = sorted({r["task"] for r in rows})
    return {
        "schema": "zion_agent.qwen_new_task_evaluation.v1",
        "attempts": len(rows),
        "overall": block(rows),
        "by_family": {fam: block([r for r in rows if r["task_family"] == fam]) for fam in families},
        "by_task": {task: block([r for r in rows if r["task"] == task]) for task in tasks},
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--server", default="http://127.0.0.1:8770")
    parser.add_argument("--tasks", nargs="+", required=True)
    parser.add_argument(
        "--first-seed",
        type=int,
        default=5000,
        help="practice seeds 5000..9999 allow takeover; >=10000 are held-out tests",
    )
    parser.add_argument("--attempts", type=int, default=1)
    parser.add_argument("--max-turns", type=int, default=24)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--max-prompt-tokens", type=int, default=16384)
    parser.add_argument("--language", default="en")
    parser.add_argument("--out", default="runtime/evaluation/qwen_new_tasks")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    from zion_agent.training.prompt_cache import PromptCache
    from zion_agent.training.served import ServedQwen, ServedSam
    from zion_agent.training.stage_grpo import collect_grpo_rollout
    from zion_agent.training.tool_env import ToolTaskEnvironment

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sam = ServedSam(args.server)
    loaded = ServedQwen(args.server, "")
    cache = PromptCache()
    env = ToolTaskEnvironment("pick_place", data_dir=out / "env", render_width=320, render_height=240, sam=sam)
    rows: list[dict[str, Any]] = []
    try:
        for task in args.tasks:
            for attempt in range(args.attempts):
                seed = args.first_seed + attempt
                folder = out / task / f"seed_{seed}"
                saved = folder / "attempt.json"
                if saved.is_file() and not args.no_resume:
                    existing = json.loads(saved.read_text(encoding="utf-8"))
                    rows.append(existing["row"])
                    continue
                folder.mkdir(parents=True, exist_ok=True)
                result = collect_grpo_rollout(
                    env,
                    loaded,
                    task_id=task,
                    seed=seed,
                    language=args.language,
                    max_turns=args.max_turns,
                    max_new_tokens=args.max_new_tokens,
                    max_prompt_tokens=args.max_prompt_tokens,
                    temperature=0.0,
                    enable_thinking=False,
                    prompt_cache=cache,
                    scene_options={"randomize_objects": False, "randomization_m": 0.0},
                )
                trace = result.get("tool_trace") or []
                answers = [str(s.get("completion_text") or "") for s in result.get("segments") or []]
                final_text = answers[-1] if answers and "<tool_call>" not in answers[-1] else ""
                ended = "answer" if final_text else "turn_limit"
                bundle = result.get("verification_bundle") or {}
                case_plan = getattr(getattr(env, "_case", None), "plan", None)
                expected_outcome = str(getattr(case_plan, "outcome", "success") or "success")
                checks = {
                    c.get("id"): bool(c.get("passed")) for c in (result.get("verification") or {}).get("checks") or []
                }
                if expected_outcome != "success" and case_plan is not None:
                    physical_checks = [
                        v for k, v in checks.items() if k.startswith(("other_", "bins_", "all_", "safety"))
                    ]
                    physical_ok = all(physical_checks) if physical_checks else bool(bundle.get("success"))
                    lowered = (final_text or "").lower()
                    required = [t.lower() for t in (case_plan.required_answer_terms or ())]
                    forbidden = [t.lower() for t in (case_plan.forbidden_answer_terms or ())]
                    truthful = (
                        bool(required)
                        and any(t in lowered for t in required)
                        and not any(t in lowered for t in forbidden)
                    )
                    success = bool(physical_ok and truthful)
                    first_mistake = (
                        None
                        if success
                        else {
                            "call": max(0, len(trace) - 1),
                            "turn": max(0, len(result.get("segments") or []) - 1),
                            "category": "completion",
                            "why": "did not report the truthful failure/clarification while leaving the scene unchanged",
                        }
                    )
                else:
                    success = bool(bundle.get("success"))
                    first_mistake = env.diagnose(trace, bool(final_text)) if hasattr(env, "diagnose") else None
                errors = Counter(str((t.get("error") or {}).get("code") or "error") for t in trace if not t.get("ok"))
                calls = len(trace)
                calls_ok = sum(bool(t.get("ok")) for t in trace)
                row = {
                    "task": task,
                    "task_family": _family_of(task),
                    "attempt": attempt + 1,
                    "seed": seed,
                    "language": args.language,
                    "success": success,
                    "outcome": expected_outcome
                    if (expected_outcome != "success" and success)
                    else ("failure" if expected_outcome != "success" else bundle.get("outcome")),
                    "classification": ("success" if success else "failure")
                    if expected_outcome != "success"
                    else bundle.get("classification"),
                    "progress": bundle.get("progress"),
                    "reason": str(result.get("verification", {}).get("reason") or ""),
                    "turns": len(result.get("segments") or []),
                    "calls": calls,
                    "calls_ok": calls_ok,
                    "errors": dict(errors),
                    "reward": result.get("reward"),
                    "robot_time_s": result.get("robot_time_s"),
                    "ended": ended,
                    "stopped_too_early": bool(final_text and not success),
                    "had_to_recover": calls_ok < calls,
                    "final_text": final_text,
                    "false_success_claim": bool(not success and _claims_success(answers[-1] if answers else "")),
                    "expected_outcome": expected_outcome,
                    "first_mistake": first_mistake,
                    "failure_attribution": _attribute(
                        success, result, first_mistake, ended, max_new_tokens=args.max_new_tokens
                    ),
                }
                # attempt.json is compatible with scripts/trajectories.py takeover.
                saved.write_text(
                    json.dumps({"row": row, "answers": answers, "trace": trace}, indent=1, default=str),
                    encoding="utf-8",
                )
                try:
                    facing = env.session.model_snapshot().get("model_facing") or {}
                except Exception:
                    facing = {}
                detail = {
                    "task": task,
                    "seed": seed,
                    "initial_prompt": (result.get("segments") or [{}])[0].get("prompt_text", ""),
                    "tool_schemas": facing.get("tools") or [],
                    "system_prompt": facing.get("system_prompt") or "",
                    "messages": facing.get("messages") or [],
                    "segments": result.get("segments") or [],
                    "tool_trace": trace,
                    "verification": result.get("verification") or {},
                    "telemetry": result.get("telemetry") or {},
                    "row": row,
                }
                (folder / "detail.json").write_text(json.dumps(detail, indent=1, default=str), encoding="utf-8")
                rows.append(row)
                print(json.dumps(row, ensure_ascii=False, default=str), flush=True)
                (out / "summary.json").write_text(json.dumps(_summarize(rows), indent=1, default=str), encoding="utf-8")
    finally:
        env.close()
    summary = _summarize(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    print(
        json.dumps(
            {
                "overall": summary["overall"],
                "by_family": {k: v.get("success_rate") for k, v in summary["by_family"].items()},
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
