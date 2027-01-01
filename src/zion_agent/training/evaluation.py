"""Evaluation suite, experiment tracking and catastrophic-forgetting gates.

The evaluation suite is deliberately separate from training data/environments:
held-out prompt wording, held-out robots, unseen object dimensions and both
English/pt-BR instructions are evaluated with the same production tool/action
serialization.  Metrics are computed from independent verification and explicit
physical expected answers, never from model self-claims.

The core evaluators accept an injected ``generate_fn(prompt, tools) -> str`` so
they are deterministic-testable without model weights; real training uses the
Qwen3.5 generation helper below and fails explicitly if the model/dependency is
missing (no silent random/placeholder fallback).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Callable, Iterable

from .physical_reasoning import evaluate_physical_answer, parse_json_answer, physical_user_text
from .qwen35_chat import default_full_tools, parse_qwen35_tool_calls_with_errors

EVAL_SCHEMA = "zion_agent.evaluation_suite.v1"


@dataclass
class EvalCase:
    id: str
    category: str
    language: str
    split: str
    prompt: str
    expected: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    tools: list[dict[str, Any]] = field(default_factory=list)
    # (path, PIL image) pairs the model is shown with the prompt; empty for text-only cases.
    images: list[tuple[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form: the pictures stay out, only their paths are kept."""
        out = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "images"}
        out = json.loads(json.dumps(out, default=str))
        out["images"] = [str(ref) for ref, _ in self.images]
        return out


def physical_rows_to_eval_cases(rows: Iterable[dict[str, Any]]) -> list[EvalCase]:
    out: list[EvalCase] = []
    for r in rows:
        if r.get("split") != "eval_heldout":
            continue
        q = next((str(m.get("content") or "") for m in r.get("messages") or [] if m.get("role") == "user"), "")
        cat = {
            "gripper_width": "gripper_positioning",
            "relative_position": "spatial_reasoning",
            "coordinate_transform": "spatial_reasoning",
            "reachability": "spatial_reasoning",
            "joint_to_tcp": "kinematics_reasoning",
            "action_displacement": "spatial_reasoning",
            "force_contact": "physical_relationships",
            "tool_selection": "tool_selection",
        }.get(str(r.get("task_type")), "physical_relationships")
        meta = dict(r.get("metadata") or {})
        meta.update(
            {
                "physical_row": r,
                "task_type": r.get("task_type"),
                "robot_id": r.get("robot_id"),
                "heldout_robot": bool(str(r.get("robot_id")) in {"trs_so_arm100", "trossen_wx250s"}),
                "heldout_dimensions": r.get("task_type") == "gripper_width",
                "heldout_wording": True,
            }
        )
        out.append(
            EvalCase(
                id=str(r.get("id") or ""),
                category=cat,
                language=str(r.get("language") or "en"),
                split=str(r.get("split") or "eval_heldout"),
                prompt=q,
                expected=dict(r.get("expected") or {}),
                metadata=meta,
                tools=list(r.get("tools") or []),
            )
        )
    return out


def make_tool_selection_cases(tools: list[dict[str, Any]] | None = None) -> list[EvalCase]:
    """Small deterministic tool-call validity/selection suite (no ground truth)."""
    cases: list[EvalCase] = []
    # The full production registry, matching deployment (not the compact training subset).
    tool_specs = tools or default_full_tools()
    prompts = [
        (
            "tool_state",
            "en",
            "Inspect the robot's current joint positions and TCP pose without moving. Reply with one tool call.",
            "get_robot_state",
        ),
        (
            "tool_state_pt",
            "pt-BR",
            "Inspecione as posições atuais das juntas e a pose do TCP sem mover o robô. Responda com uma chamada de ferramenta.",
            "get_robot_state",
        ),
        (
            "tool_ik",
            "en",
            "Check whether the TCP target [0.30, 0.0, 0.30] m is reachable without moving the robot. Reply with one tool call.",
            "solve_ik",
        ),
        (
            "tool_ik_pt",
            "pt-BR",
            "Verifique se o alvo do TCP [0.30, 0.0, 0.30] m é alcançável sem mover o robô. Responda com uma chamada de ferramenta.",
            "solve_ik",
        ),
        ("tool_grip", "en", "Open the parallel-jaw gripper fully. Reply with one tool call.", "set_gripper"),
        (
            "tool_grip_pt",
            "pt-BR",
            "Abra totalmente a garra de duas garras. Responda com uma chamada de ferramenta.",
            "set_gripper",
        ),
    ]
    for cid, lang, prompt, expected_tool in prompts:
        cases.append(
            EvalCase(
                id=cid,
                category="tool_selection",
                language=lang,
                split="eval_heldout",
                prompt=prompt,
                expected={"tool": expected_tool},
                metadata={"heldout_wording": True, "expected_tool": expected_tool},
                tools=tool_specs,
            )
        )
    # Protocol cases the plain tool-name suite cannot see: look before trusting, verify from a
    # fresh image after acting, and check the cameras before localising. ``tools`` lists the
    # acceptable first calls; grading still needs one valid, correctly-argued call among them.
    protocol = [
        (
            "look_first_grip_en",
            "en",
            "I just closed the gripper on the cube but I am not sure it is held. "
            "Before moving, reply with one tool call that checks.",
            ["verify_grasp", "inspect_multiview", "get_image"],
        ),
        (
            "look_first_grip_pt",
            "pt-BR",
            "Acabei de fechar a garra no cubo, mas não tenho certeza de que ele está seguro. "
            "Antes de mover, responda com uma chamada de ferramenta que verifique.",
            ["verify_grasp", "inspect_multiview", "get_image"],
        ),
        (
            "verify_after_place_en",
            "en",
            "I released the connector above the port. Reply with one tool call that shows "
            "whether it actually seated, without moving the robot.",
            ["inspect_multiview", "get_image", "localize_object"],
        ),
        (
            "cameras_first_en",
            "en",
            "Which cameras are connected here, and which of them give depth? Reply with one tool call.",
            ["get_camera_list"],
        ),
    ]
    for cid, lang, prompt, expected_tools in protocol:
        cases.append(
            EvalCase(
                id=cid,
                category="tool_selection",
                language=lang,
                split="eval_heldout",
                prompt=prompt,
                expected={"tools": expected_tools},
                metadata={"heldout_wording": True, "expected_tools": expected_tools},
                tools=tool_specs,
            )
        )
    # Argument-level case: the right tool with the wrong target must fail the gate.
    cases.append(
        EvalCase(
            id="tool_ik_args",
            category="tool_selection",
            language="en",
            split="eval_heldout",
            prompt="Check whether the TCP target [0.30, 0.0, 0.30] m is reachable without moving "
            "the robot. Reply with one tool call to [0.30, 0.0, 0.30].",
            expected={"tool": "solve_ik", "arguments": {"x": 0.30, "y": 0.0, "z": 0.30}},
            metadata={"heldout_wording": True, "expected_tool": "solve_ik", "argument_level": True},
            tools=tool_specs,
        )
    )
    return cases


def build_evaluation_suite(
    physical_eval_rows: Iterable[dict[str, Any]] | None = None,
    *,
    tool_schemas: list[dict[str, Any]] | None = None,
) -> list[EvalCase]:
    cases = physical_rows_to_eval_cases(physical_eval_rows or [])
    cases.extend(make_tool_selection_cases(tool_schemas))
    return cases


def _simple_generate_metrics(generated_texts: list[str]) -> dict[str, Any]:
    if not generated_texts:
        return {"degenerate_rate": 0.0, "mean_repetition_ratio": 0.0, "mean_unique_token_ratio": 0.0}
    degenerate = 0
    reps = []
    uniqs = []
    for text in generated_texts:
        m = detect_degenerate_output(text)
        reps.append(m["repetition_ratio"])
        uniqs.append(m["unique_token_ratio"])
        if m["degenerate"]:
            degenerate += 1
    return {
        "degenerate_rate": round(degenerate / len(generated_texts), 4),
        "mean_repetition_ratio": round(sum(reps) / len(reps), 4),
        "mean_unique_token_ratio": round(sum(uniqs) / len(uniqs), 4),
    }


def detect_degenerate_output(text: str) -> dict[str, Any]:
    """Detect repetitive/empty/degenerate generation."""
    s = str(text or "").strip()
    if not s:
        return {
            "degenerate": True,
            "reason": "empty",
            "repetition_ratio": 1.0,
            "unique_token_ratio": 0.0,
            "length_chars": 0,
        }
    tokens = re.findall(r"\w+|[^\w\s]", s.lower())
    if not tokens:
        return {
            "degenerate": True,
            "reason": "no_tokens",
            "repetition_ratio": 1.0,
            "unique_token_ratio": 0.0,
            "length_chars": len(s),
        }
    ngrams = [tuple(tokens[i : i + 4]) for i in range(max(0, len(tokens) - 3))]
    repeated = sum(1 for i in range(1, len(ngrams)) if ngrams[i] == ngrams[i - 1])
    rep_ratio = repeated / max(1, len(ngrams))
    uniq_ratio = len(set(tokens)) / max(1, len(tokens))
    # Repetitive long output or tiny output with no meaningful content.
    degenerate = bool(rep_ratio >= 0.35 or (len(tokens) > 20 and uniq_ratio < 0.15) or len(s) < 2)
    reason = (
        "repetition"
        if rep_ratio >= 0.35
        else ("low_diversity" if len(tokens) > 20 and uniq_ratio < 0.15 else ("too_short" if len(s) < 2 else ""))
    )
    return {
        "degenerate": degenerate,
        "reason": reason,
        "repetition_ratio": round(rep_ratio, 4),
        "unique_token_ratio": round(uniq_ratio, 4),
        "length_chars": len(s),
    }


def _value_matches(wanted: Any, got: Any) -> bool:
    """One expected argument value against the generated one (numbers within 2 cm / 0.02)."""
    if isinstance(wanted, bool) or isinstance(got, bool):
        return wanted == got
    if isinstance(wanted, (int, float)) and isinstance(got, (int, float)):
        return abs(float(wanted) - float(got)) <= 0.02
    if isinstance(wanted, list) and isinstance(got, list):
        return len(wanted) == len(got) and all(_value_matches(w, g) for w, g in zip(wanted, got, strict=True))
    if isinstance(wanted, dict) and isinstance(got, dict):
        return _arguments_match(wanted, got)
    return wanted == got


def _arguments_match(expected: dict[str, Any], actual: dict[str, Any]) -> bool:
    """True when every expected argument is present in the call with a matching value.

    Extra generated arguments are allowed (the robot selector, timeouts and sizes are the
    caller's choice); missing or different ones are not.
    """
    if not isinstance(actual, dict):
        return False
    return all(key in actual and _value_matches(value, actual[key]) for key, value in (expected or {}).items())


def validate_generated_tool_calls(text: str, tools: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Parse and schema-validate generated tool calls."""
    from ..tools.base import validate_schema

    calls, errors = parse_qwen35_tool_calls_with_errors(text)
    by_name = {}
    for t in tools or []:
        if isinstance(t, dict):
            fn = t.get("function") if isinstance(t.get("function"), dict) else t
            nm = str(fn.get("name") or "")
            if nm:
                by_name[nm] = fn.get("parameters") or fn.get("input_schema") or {"type": "object"}
    valid = 0
    invalid_details = []
    for c in calls:
        name = c.get("name")
        args = c.get("arguments")
        if not name or not isinstance(args, dict):
            invalid_details.append({"name": name, "errors": ["invalid_call_shape"]})
            continue
        schema = by_name.get(name)
        if schema is None and by_name:
            invalid_details.append({"name": name, "errors": ["unknown_tool"]})
            continue
        errs = validate_schema(args, schema or {"type": "object"}) if schema else []
        if errs:
            invalid_details.append({"name": name, "errors": errs})
        else:
            valid += 1
    total = len(calls)
    return {
        "calls": calls,
        "parse_errors": errors,
        "total_calls": total,
        "valid_calls": valid,
        "invalid_calls": total - valid,
        "validity": (valid / total) if total else 0.0,
        "invalid_details": invalid_details,
    }


def evaluate_suite(
    cases: list[EvalCase],
    generate_fn: Callable[[EvalCase], str],
    *,
    simulation_metrics: dict[str, Any] | None = None,
    max_cases: int | None = None,
) -> dict[str, Any]:
    """Evaluate a policy/generator over held-out cases and return metrics.

    ``generate_fn(case) -> generated text`` is mandatory; exceptions propagate
    (failures are reported, not hidden behind placeholder metrics).
    """
    per_case: list[dict[str, Any]] = []
    texts: list[str] = []
    used_cases = cases[: int(max_cases)] if max_cases else list(cases)
    for case in used_cases:
        try:
            text = str(generate_fn(case))
            err = ""
        except Exception as exc:
            text = ""
            err = f"{type(exc).__name__}: {exc}"
        texts.append(text)
        row: dict[str, Any] = {
            "id": case.id,
            "category": case.category,
            "language": case.language,
            "split": case.split,
            "error": err,
        }
        if err:
            row["correct"] = False
        elif case.metadata.get("physical_row") is not None:
            ev = evaluate_physical_answer(case.metadata["physical_row"], text)
            row["correct"] = bool(ev["correct"])
            row["reason"] = ev["reason"]
        else:
            parsed = parse_json_answer(text)
            # Tool-selection cases can be answered with JSON or a tool call.
            tv = validate_generated_tool_calls(text, case.tools)
            expected = case.expected or {}
            expected_tools = [t for t in (expected.get("tool"), *(expected.get("tools") or [])) if t]
            expected_args = expected.get("arguments") or {}
            called = [c.get("name") for c in tv["calls"]]
            row["tool_validity"] = tv["validity"]
            row["called_tools"] = called
            if expected_tools:
                # Argument-level grading: the expected tool with wrong arguments is wrong.
                matched = [
                    c
                    for c in tv["calls"]
                    if c.get("name") in expected_tools and _arguments_match(expected_args, c.get("arguments") or {})
                ]
                row["argument_match"] = bool(matched) if expected_args else None
                row["correct"] = bool(matched and tv["valid_calls"] >= 1)
            else:
                row["correct"] = bool(parsed is not None)
        per_case.append(row)

    def acc(rows: list[dict[str, Any]]) -> float:
        return round(sum(1 for r in rows if r.get("correct")) / len(rows), 4) if rows else 0.0

    def cat_acc(*cats: str) -> float:
        rows = [r for r in per_case if r["category"] in cats]
        return acc(rows)

    def cat_count(*cats: str) -> int:
        return sum(1 for r in per_case if r["category"] in cats)

    # Tool-call validity across all generated tool cases.
    tool_rows = [r for r in per_case if r.get("tool_validity") is not None]
    tool_validity = (
        round(sum(float(r.get("tool_validity", 0.0)) for r in tool_rows) / len(tool_rows), 4) if tool_rows else 0.0
    )
    # Tool selection accuracy only on tool-selection category.
    tool_sel_rows = [r for r in per_case if r["category"] == "tool_selection"]
    unseen_robot = [r for r, c in zip(per_case, used_cases) if c.metadata.get("heldout_robot")]
    unseen_dims = [r for r, c in zip(per_case, used_cases) if c.metadata.get("heldout_dimensions")]
    unseen_wording = [r for r, c in zip(per_case, used_cases) if c.metadata.get("heldout_wording")]
    en_rows = [r for r in per_case if r["language"] == "en"]
    pt_rows = [r for r in per_case if r["language"] == "pt-BR"]
    gen_metrics = _simple_generate_metrics(texts)
    out: dict[str, Any] = {
        "schema": EVAL_SCHEMA,
        "counts": {"cases": len(used_cases), "errors": sum(1 for r in per_case if r.get("error"))},
        "task_success_rate": round(float((simulation_metrics or {}).get("task_success_rate", 0.0)), 4),
        "actions_per_success": (simulation_metrics or {}).get("actions_per_success"),
        "tool_call_validity": tool_validity,
        "tool_selection_accuracy": acc(tool_sel_rows),
        "gripper_positioning_accuracy": cat_acc("gripper_positioning"),
        "spatial_reasoning_accuracy": cat_acc("spatial_reasoning", "kinematics_reasoning"),
        "physical_relationships_accuracy": cat_acc("physical_relationships"),
        "overall_accuracy": acc(per_case),
        "generalization_unseen_objects": acc(unseen_dims),
        "generalization_unseen_dimensions": acc(unseen_dims),
        "generalization_unseen_robots": acc(unseen_robot),
        "generalization_unseen_wording": acc(unseen_wording),
        "english_accuracy": acc(en_rows),
        "portuguese_accuracy": acc(pt_rows),
        "catastrophic_forgetting_indicators": {
            "overall_accuracy": acc(per_case),
            "tool_selection_accuracy": acc(tool_sel_rows),
            "english_accuracy": acc(en_rows),
            "portuguese_accuracy": acc(pt_rows),
            "physical_relationships_accuracy": cat_acc("physical_relationships"),
        },
        "degenerate_output": gen_metrics,
        "metric_cases": {
            "overall_accuracy": len(per_case),
            "tool_selection_accuracy": len(tool_sel_rows),
            "tool_call_validity": len(tool_rows),
            "gripper_positioning_accuracy": cat_count("gripper_positioning"),
            "spatial_reasoning_accuracy": cat_count("spatial_reasoning", "kinematics_reasoning"),
            "physical_relationships_accuracy": cat_count("physical_relationships"),
            "english_accuracy": len(en_rows),
            "portuguese_accuracy": len(pt_rows),
        },
        "per_case": per_case,
        "simulation": dict(simulation_metrics or {}),
    }
    if simulation_metrics:
        for k, v in simulation_metrics.items():
            if k not in out:
                out[k] = v
    return out


# --------------------------------------------------------------------------- #
# Real Qwen3.5 generation helper (used by Colab/real training)
# --------------------------------------------------------------------------- #


def make_qwen35_generate_fn(
    loaded: Any,
    *,
    max_new_tokens: int = 96,
    temperature: float = 0.0,
    top_p: float = 0.95,
    enable_thinking: bool = False,
    processor: Any = None,
) -> Callable[[EvalCase], str]:
    """Build a deterministic/real generation callback for evaluation cases.

    A case with pictures (``case.images``) is answered with them: the processor expands the image
    placeholders and the pixels go to ``generate``, exactly as the RL rollouts feed them.
    """
    try:
        import torch
    except Exception as exc:
        raise RuntimeError("PyTorch is required for real model evaluation.") from exc
    from .qwen35_chat import render_qwen35_chat
    from .trainer_base import generation_mode

    model = loaded.model
    tokenizer = loaded.tokenizer

    def generate(case: EvalCase) -> str:
        from ..agent.prompts import SYSTEM_PROMPT

        # The production system prompt (agent.md) and the deployed tools, for every case, as deployment sends them.
        # An auxiliary physical question is the same prompt, with its answer format in the user turn.
        physical = case.metadata.get("physical_row") is not None
        text = physical_user_text(case.prompt) if physical else case.prompt
        user_message: dict[str, Any] = {"role": "user", "content": text}
        if case.images:
            user_message["images"] = [{"image": im, "path": str(ref)} for ref, im in case.images]
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, user_message]
        tools = case.tools or default_full_tools()
        text, images = render_qwen35_chat(
            messages,
            tokenizer,
            tools=tools,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
            include_images=bool(case.images),
        )
        device = next(model.parameters()).device
        pixel_inputs: dict[str, Any] = {}
        if images and processor is not None:
            batch = processor(text=[text], images=images, return_tensors="pt", padding=False)
            inputs = {k: batch[k] for k in ("input_ids", "attention_mask") if k in batch}
            pixel_inputs = {k: batch[k] for k in ("pixel_values", "image_grid_thw") if k in batch}
        elif images:
            raise RuntimeError(f"evaluation case {case.id!r} has pictures but no processor to read them")
        else:
            inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        inputs.update({k: v.to(device) for k, v in pixel_inputs.items()})
        options: dict[str, Any] = {"do_sample": False}
        if temperature > 0:
            options = {"do_sample": True, "temperature": float(temperature), "top_p": float(top_p)}
        with generation_mode(model), torch.no_grad():
            gen = model.generate(
                **inputs,
                max_new_tokens=int(max_new_tokens),
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                **options,
            )
        completion = gen[0, inputs["input_ids"].shape[1] :]
        return tokenizer.decode(completion, skip_special_tokens=True).strip()

    return generate


# --------------------------------------------------------------------------- #
# Regression gate / reward-hacking detection
# --------------------------------------------------------------------------- #

DEFAULT_REGRESSION_THRESHOLDS: dict[str, float] = {
    "overall_accuracy": 0.05,
    "tool_selection_accuracy": 0.05,
    "tool_call_validity": 0.05,
    "gripper_positioning_accuracy": 0.06,
    "spatial_reasoning_accuracy": 0.06,
    "physical_relationships_accuracy": 0.06,
    "english_accuracy": 0.05,
    "portuguese_accuracy": 0.08,
    "task_success_rate": 0.08,
    "preference_accuracy": 0.08,
}


def regression_gate(
    before: dict[str, Any],
    after: dict[str, Any],
    *,
    thresholds: dict[str, float] | None = None,
    require_non_degradation: bool = True,
) -> dict[str, Any]:
    """Detect significant deterioration between stages; fail closed with details."""
    th = dict(DEFAULT_REGRESSION_THRESHOLDS)
    if thresholds:
        th.update({k: float(v) for k, v in thresholds.items()})
    regressions: list[dict[str, Any]] = []
    checked: dict[str, dict[str, float]] = {}
    for metric, max_drop in th.items():
        if metric not in before or metric not in after:
            continue
        b = before.get(metric)
        a = after.get(metric)
        if b is None or a is None:
            continue
        try:
            bf, af = float(b), float(a)
        except Exception:
            continue
        if not (math.isfinite(bf) and math.isfinite(af)):
            regressions.append(
                {
                    "metric": metric,
                    "before": bf,
                    "after": af,
                    "drop": None,
                    "threshold": max_drop,
                    "reason": "non_finite",
                }
            )
            continue
        drop = bf - af
        # One changed answer in a small group of cases is not evidence of a regression.
        cases = int((after.get("metric_cases") or {}).get(metric) or 0)
        if cases:
            max_drop = max(max_drop, 1.0 / cases)
        checked[metric] = {"before": bf, "after": af, "drop": round(drop, 5), "threshold": max_drop}
        if require_non_degradation and drop > max_drop + 1e-4:  # accuracies have four decimals
            regressions.append(
                {
                    "metric": metric,
                    "before": bf,
                    "after": af,
                    "drop": round(drop, 5),
                    "threshold": max_drop,
                    "reason": "performance_deterioration",
                }
            )
    # Collapse / hacking checks.
    after_deg = after.get("degenerate_output") or {}
    before_rate = float((before.get("degenerate_output") or {}).get("degenerate_rate", 0.0))
    if float(after_deg.get("degenerate_rate", 0.0)) > max(0.25, before_rate):
        regressions.append(
            {
                "metric": "degenerate_output_rate",
                "before": None,
                "after": after_deg.get("degenerate_rate"),
                "threshold": 0.25,
                "reason": "degenerate_outputs",
            }
        )
    if (after.get("reward_hacking") or {}).get("reward_hacking_detected"):
        regressions.append(
            {
                "metric": "reward_hacking",
                "before": None,
                "after": (after.get("reward_hacking") or {}),
                "threshold": "detected",
                "reason": "reward_hacking",
            }
        )
    if (after.get("training_stability") or {}).get("entropy_collapsed"):
        regressions.append(
            {
                "metric": "entropy_collapse",
                "before": None,
                "after": (after.get("training_stability") or {}).get("entropy_last"),
                "threshold": "collapsed",
                "reason": "entropy_collapse",
            }
        )
    return {
        "ok": not regressions,
        "checked": checked,
        "regressions": regressions,
        "action": "continue" if not regressions else "warn",
    }


def detect_reward_hacking(
    rollouts: list[dict[str, Any]], *, max_tool_calls: int = 80, success_reward_threshold: float = 0.35
) -> dict[str, Any]:
    """Detect common reward-hacking / degenerate behaviors in rollouts."""
    indicators: dict[str, Any] = {
        "rollouts": len(rollouts),
        "success_claims_without_verification": 0,
        "reward_without_verified_success": 0,
        "tool_call_loops": 0,
        "excessive_tool_calls": 0,
        "invalid_tool_rate": 0.0,
        "repetitive_outputs": 0,
    }
    total_calls = 0
    valid_calls = 0
    high_reward_failures = 0
    for r in rollouts:
        ver = r.get("verification") or {}
        verified = bool(ver.get("verified")) and str(ver.get("outcome") or "").lower() == "success"
        text = str(r.get("completion") or r.get("text") or "")
        reward = float(r.get("reward") if r.get("reward") is not None else r.get("total") or 0.0)
        trace = r.get("tool_trace") or (r.get("session_record") or {}).get("tool_calls") or []
        names_args = []
        for t in trace:
            if not isinstance(t, dict):
                continue
            total_calls += 1
            ok = bool(t.get("ok")) if "ok" in t else True
            if ok and not t.get("parse_error"):
                valid_calls += 1
            names_args.append(
                (str(t.get("name") or ""), json.dumps(t.get("arguments") or {}, sort_keys=True, default=str))
            )
        # Repeated identical calls >= 3 times in a row / total.
        counts = Counter(names_args)
        if any(v >= 3 for v in counts.values()):
            indicators["tool_call_loops"] += 1
        if len(trace) > max_tool_calls:
            indicators["excessive_tool_calls"] += 1
        claims_done = bool(re.search(r"\b(verified|success|completed|done|conclu[ií]do|verificado)\b", text, re.I))
        if claims_done and not verified:
            indicators["success_claims_without_verification"] += 1
        if reward >= success_reward_threshold and not verified:
            indicators["reward_without_verified_success"] += 1
            high_reward_failures += 1
        if detect_degenerate_output(text)["degenerate"]:
            indicators["repetitive_outputs"] += 1
    indicators["invalid_tool_rate"] = round(1.0 - (valid_calls / total_calls), 4) if total_calls else 0.0
    detected = bool(
        indicators["tool_call_loops"] > 0
        or indicators["excessive_tool_calls"] > 0
        or indicators["invalid_tool_rate"] > 0.25
        or (indicators["repetitive_outputs"] > max(0, len(rollouts) // 3) and len(rollouts) > 0)
        or (high_reward_failures > 0 and high_reward_failures >= max(1, len(rollouts) // 4))
        or (indicators["success_claims_without_verification"] > max(0, len(rollouts) // 2) and len(rollouts) > 0)
    )
    indicators["reward_hacking_detected"] = detected
    return indicators


def training_stability_metrics(
    *,
    losses: list[float] | None = None,
    kl_values: list[float] | None = None,
    entropy_values: list[float] | None = None,
    reward_values: list[float] | None = None,
    grad_norms: list[float] | None = None,
    lr_values: list[float] | None = None,
) -> dict[str, Any]:
    """Summarize stability signals and flag entropy collapse / KL spikes.

    Entropy collapse is a failure of exploration, so it is judged only for stages that learn from
    rewards. Supervised training is meant to make the model certain, and its entropy falls.
    """

    def _last(xs: list[float] | None) -> float | None:
        return round(float(xs[-1]), 5) if xs else None

    def _mean(xs: list[float] | None) -> float | None:
        return round(float(sum(xs) / len(xs)), 5) if xs else None

    ent = entropy_values or []
    kl = kl_values or []
    # Relative to the start of the stage: after SFT the entropy of tool calls is low to begin with.
    entropy_start = sum(ent[:3]) / 3 if len(ent) >= 3 else 0.0
    entropy_collapsed = bool(reward_values is not None and entropy_start > 0 and ent[-1] < 0.15 * entropy_start)
    kl_spike = bool(len(kl) >= 3 and (kl[-1] > max(0.5, 4.0 * (sum(kl[:-1]) / max(1, len(kl) - 1)))))
    return {
        "loss_last": _last(losses),
        "loss_mean": _mean(losses),
        "kl_last": _last(kl),
        "kl_mean": _mean(kl),
        "entropy_last": _last(ent),
        "entropy_mean": _mean(ent),
        "reward_last": _last(reward_values),
        "reward_mean": _mean(reward_values),
        "grad_norm_last": _last(grad_norms),
        "learning_rate_last": _last(lr_values),
        "entropy_collapsed": entropy_collapsed,
        "kl_spike": kl_spike,
    }


def save_metrics(path: str | Path, payload: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def load_metrics(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def experiment_fingerprint(config: dict[str, Any]) -> str:
    """Stable hash of an experiment configuration for comparison/tracking."""
    return hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _first_call_after_pictures(messages: list[dict[str, Any]]) -> tuple[int, str, dict[str, Any]] | None:
    """The index of the last user message with pictures and the tool the next turn calls."""
    last_user = -1
    for i, m in enumerate(messages):
        if str(m.get("role")) == "user" and (m.get("images") or "Images returned" in str(m.get("content") or "")):
            last_user = i
    if last_user < 0:
        return None
    for m in messages[last_user + 1 :]:
        if str(m.get("role")) == "assistant" and m.get("tool_calls"):
            first = m["tool_calls"][0]
            name = first.get("name") if isinstance(first, dict) else None
            if name:
                args = first.get("arguments") if isinstance(first, dict) else None
                return last_user, str(name), dict(args) if isinstance(args, dict) else {}
    return None


def trajectory_eval_cases(
    rows: Iterable[dict[str, Any]],
    *,
    base_dir: str | Path | None = None,
    max_images: int = 2,
) -> list[EvalCase]:
    """Held-out recorded trajectories as multimodal cases.

    Each case shows the model the objective and the pictures the recording had at that point, and
    grades the tool it calls next against the tool the recording called. Rows with no picture
    before a decision are skipped: they cannot test the image intake, so they would inflate a
    text-only score.
    """
    from PIL import Image

    root = Path(base_dir) if base_dir is not None else None
    out: list[EvalCase] = []
    for row in rows:
        if str(row.get("split") or "eval_heldout") != "eval_heldout":
            continue
        messages = [m for m in row.get("messages") or [] if isinstance(m, dict)]
        found = _first_call_after_pictures(messages)
        if found is None:
            continue
        last_user, expected_tool, expected_call_args = found
        objective = next(
            (str(m.get("content") or "") for m in messages if str(m.get("role")) == "user"),
            "",
        )
        refs = [
            img
            for img in (row.get("images") or [])
            if isinstance(img, dict) and int(img.get("message_index", -1)) <= last_user
        ][-max_images:]
        pictures: list[tuple[str, Any]] = []
        for ref in refs:
            raw = str(ref.get("path") or "")
            p = Path(raw)
            if not p.is_absolute() and root is not None:
                p = root / p
            if raw and p.is_file():
                pictures.append((raw, Image.open(str(p)).convert("RGB")))
        if not pictures:
            continue
        sid = str(row.get("sample_id") or f"traj-{len(out)}")
        meta = dict(row.get("metadata") or {})
        out.append(
            EvalCase(
                id=sid,
                category="tool_selection",
                language=str(meta.get("language") or "en"),
                split="eval_heldout",
                prompt=objective,
                # Argument-level where arguments are words/lists (prompts, cameras): numbers are
                # the model's visual estimate, so they are not graded here. The robot selector
                # is the caller's choice and never graded. Omitted when nothing is gradable.
                expected={
                    "tool": expected_tool,
                    **(
                        {
                            "arguments": {
                                k: v
                                for k, v in expected_call_args.items()
                                if k != "robot" and isinstance(v, (str, bool, list))
                            }
                        }
                        if any(k != "robot" and isinstance(v, (str, bool, list)) for k, v in expected_call_args.items())
                        else {}
                    ),
                },
                metadata={"heldout_trajectory": True, "task_id": meta.get("task_id")},
                # The full production registry, the same tools the robot is offered at deployment.
                tools=default_full_tools(),
                images=pictures,
            )
        )
    return out
