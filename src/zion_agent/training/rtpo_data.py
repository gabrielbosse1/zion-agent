"""Chosen/rejected preference pairs for Stage 2: Reasoning and Tool-Use Preference Optimization.

The preferences are built offline from verified trajectories and from truthful failure /
clarification examples.  Every pair shares one observation prefix: a good tool decision (or a
truthful final answer) versus a worse alternative such as a wrong tool, wrong arguments, a
skipped inspection, a repeated failed action, premature termination or a hallucinated success.

No simulator, SAM 3.1 or online reward is needed to build or train on these pairs.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from ..rng import generator

RTPO_SCHEMA = "zion_agent.rtpo_preference.v1"
RTPO_MANIFEST_SCHEMA = "zion_agent.rtpo_dataset.v1"
OBSERVATION_TOOLS = {
    "get_robot_capabilities",
    "get_robot_state",
    "get_tcp_pose",
    "get_force_telemetry",
    "get_image",
    "inspect_multiview",
    "get_depth_map",
    "localize_object",
    "solve_ik",
    "check_collision",
    "plan_trajectory",
    "verify_grasp",
    "assess_grip_stability",
}
TOOL_CALL_RE = re.compile(r"<tool_call>.*?</tool_call>", re.DOTALL)
COLOUR_NAMES = ("red", "blue", "yellow", "green", "purple", "orange", "black", "white", "grey", "brown")


class RTPODataError(Exception):
    """Preference data is malformed or cannot be built."""


def _call(name: str, arguments: dict[str, Any], cid: str = "rtpo_call") -> dict[str, Any]:
    return {"id": cid, "name": name, "arguments": arguments}


def _assistant(content: str, calls: list[dict[str, Any]]) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = calls
    return message


def _copy_message(message: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in message.items() if k not in ("images", "image_data")}
    if "tool_calls" in out:
        out["tool_calls"] = [
            {
                "id": c.get("id"),
                "name": c.get("name"),
                "arguments": dict(c.get("arguments") or {}) if isinstance(c.get("arguments"), dict) else {},
            }
            for c in out["tool_calls"]
            if isinstance(c, dict)
        ]
    return out


def _clean_prefix(messages: list[dict[str, Any]], upto: int) -> list[dict[str, Any]]:
    return [_copy_message(m) for m in messages[:upto]]


def _row_image_refs(row: dict[str, Any]) -> list[dict[str, Any]]:
    """Every image attached to a source row, indexed by message and deduplicated."""
    seen: set[tuple[int, str]] = set()
    refs: list[dict[str, Any]] = []
    for img in row.get("images") or []:
        if not isinstance(img, dict):
            continue
        mi = int(img.get("message_index", -1))
        path = str(img.get("path") or "")
        if mi < 0 or not path or (mi, path) in seen:
            continue
        seen.add((mi, path))
        refs.append(
            {
                "message_index": mi,
                "path": path,
                "kind": img.get("kind") or "tool_result_image",
                "caption": str(img.get("caption") or "")[:160],
                "media_type": img.get("media_type") or "image/jpeg",
            }
        )
    for mi, message in enumerate(row.get("messages") or []):
        if not isinstance(message, dict):
            continue
        for img in message.get("images") or []:
            if not isinstance(img, dict):
                continue
            path = str(img.get("path") or "")
            if not path or (mi, path) in seen:
                continue
            seen.add((mi, path))
            refs.append(
                {
                    "message_index": mi,
                    "path": path,
                    "kind": img.get("kind") or "tool_result_image",
                    "caption": str(img.get("caption") or "")[:160],
                    "media_type": img.get("media_type") or "image/jpeg",
                }
            )
    refs.sort(key=lambda ref: int(ref["message_index"]))
    return refs


def _valid_chosen(message: dict[str, Any]) -> bool:
    if not isinstance(message, dict) or message.get("role") != "assistant":
        return False
    calls = message.get("tool_calls") or []
    if calls:
        return all(
            isinstance(c, dict) and str(c.get("name") or "").strip() and isinstance(c.get("arguments"), dict)
            for c in calls
        )
    return bool(str(message.get("content") or "").strip())


def validate_preference(record: dict[str, Any]) -> list[str]:
    """Structural checks before tokenization/training."""
    errors: list[str] = []
    if not isinstance(record, dict):
        return ["not_a_mapping"]
    if record.get("schema") != RTPO_SCHEMA:
        errors.append("invalid_schema")
    if not str(record.get("pair_id") or "").strip():
        errors.append("missing_pair_id")
    if not isinstance(record.get("messages"), list) or not record["messages"]:
        errors.append("missing_prefix_messages")
    else:
        if any(not isinstance(m, dict) or not m.get("role") for m in record["messages"]):
            errors.append("invalid_prefix_message")
    if not isinstance(record.get("tools"), list):
        errors.append("missing_tools_list")
    chosen, rejected = record.get("chosen"), record.get("rejected")
    if not _valid_chosen(chosen):
        errors.append("invalid_chosen")
    if not _valid_chosen(rejected):
        errors.append("invalid_rejected")
    if _valid_chosen(chosen) and _valid_chosen(rejected):
        if json.dumps(chosen, sort_keys=True, default=str) == json.dumps(rejected, sort_keys=True, default=str):
            errors.append("chosen_equals_rejected")
    meta = record.get("metadata") or {}
    if not isinstance(meta, dict):
        errors.append("invalid_metadata")
    else:
        if not str(meta.get("failure_category") or "").strip():
            errors.append("missing_failure_category")
        if meta.get("split") not in ("train", "eval_heldout"):
            errors.append("invalid_split")
        weight = meta.get("weight", 1.0)
        if not isinstance(weight, (int, float)) or not weight > 0:
            errors.append("invalid_weight")
    return errors


def _tool_names(message: dict[str, Any]) -> list[str]:
    return [str(c.get("name") or "") for c in (message.get("tool_calls") or []) if isinstance(c, dict)]


def _first_colour(text: str) -> str:
    words = re.findall(r"[^\W\d_]+", str(text).lower())
    return next((w for w in words if w in COLOUR_NAMES), "")


def _wrong_prompt(arguments: dict[str, Any]) -> dict[str, Any] | None:
    out = dict(arguments)
    if "prompts" in out and isinstance(out["prompts"], list) and out["prompts"]:
        original = str(out["prompts"][0])
        colour = _first_colour(original)
        if colour:
            replacement = next((c for c in COLOUR_NAMES if c != colour), "blue")
            word = original.lower().replace(colour, replacement, 1)
        else:
            word = "purple object"
        out["prompts"] = [word, *out["prompts"][1:]]
        return out
    if "object_prompt" in out and out["object_prompt"]:
        original = str(out["object_prompt"])
        colour = _first_colour(original)
        replacement = next((c for c in COLOUR_NAMES if c != colour), "blue") if colour else "blue"
        out["object_prompt"] = original.lower().replace(colour, replacement, 1) if colour else f"blue {original}"
        return out
    return None


def _perturb_number(
    arguments: dict[str, Any], key: str, delta: float, *, low: float | None = None, high: float | None = None
) -> dict[str, Any]:
    out = dict(arguments)
    if key in out and isinstance(out[key], (int, float)):
        value = float(out[key]) + delta
        if low is not None:
            value = max(low, value)
        if high is not None:
            value = min(high, value)
        out[key] = round(value, 4)
        return out
    return out


def _mutation_for(record: dict[str, Any], message: dict[str, Any], category: str) -> dict[str, Any] | None:
    """A plausible worse assistant turn for the same observation prefix."""
    calls = message.get("tool_calls") or []
    if category == "skipped_inspection":
        chosen_names = _tool_names(message)
        if any(n in ("get_robot_capabilities", "get_robot_state", "get_image") for n in chosen_names):
            # Do not inspect the robot before acting.
            return _assistant(
                "Plan: act without inspecting.",
                [_call("localize_object", {"camera": "overhead", "prompts": ["object"]}, "bad1")],
            )
        if message.get("content") and not calls:
            return _assistant(
                "Plan: call a motion tool without checking the robot.",
                [_call("move_relative", {"dx": 0.05, "dy": 0.0, "dz": 0.0}, "bad1")],
            )
        return None
    if category == "hallucinated_success":
        return _assistant("The task is complete. I have finished it successfully.", [])
    if category == "premature_completion":
        if calls:
            return _assistant("The task is complete. I have finished it.", [])
        return None
    if category == "recovery_after_failure":
        if calls:
            return _assistant("Plan: stop after the failure without recovering.", [])
        return None
    if category == "wrong_tool_selection":
        if not calls:
            return None
        first = calls[0]
        name = str(first.get("name") or "")
        if name in ("grip_by_sight", "grasp_object"):
            return _assistant(
                "Plan: press instead of grasping.",
                [_call("press_part", {"direction": [0.0, 0.0, -1.0], "force_n": 5.0, "max_distance_m": 0.03}, "bad1")],
            )
        if name in ("localize_object", "get_image", "get_robot_state", "get_robot_capabilities", "get_force_telemetry"):
            return _assistant(
                "Plan: move without observing.",
                [
                    _call(
                        "move_to_pose",
                        {"x": 0.3, "y": 0.0, "z": 0.2, "approach_pitch_deg": 135.0, "approach_yaw_deg": 0.0},
                        "bad1",
                    )
                ],
            )
        if name.startswith("move_") or name in ("pull_part", "press_part", "plug_in"):
            return _assistant(
                "Plan: call a drawer tool for an unrelated action.",
                [_call("turn_part", {"axis": [0.0, 0.0, 1.0], "angle_deg": 30.0}, "bad1")],
            )
        return None
    if category == "wrong_numerical_argument":
        if not calls:
            return None
        mutated: list[dict[str, Any]] = []
        changed = False
        for index, call in enumerate(calls):
            name = str(call.get("name") or "")
            args = dict(call.get("arguments") or {})
            new_args = args
            if name in ("move_to_pose", "move_linear", "solve_ik") and any(k in args for k in ("x", "y", "z")):
                key = next((k for k in ("x", "y", "z") if k in args), "x")
                new_args = _perturb_number(args, key, 0.08 if key != "z" else 0.05, high=0.9 if key != "z" else 0.5)
                changed = True
            elif name == "move_relative":
                new_args = _perturb_number(args, "dx", 0.06)
                changed = True
            elif name == "grasp_object":
                new_args = _perturb_number(args, "expected_width_m", 0.05, high=0.2)
                changed = True
            elif name == "pull_part":
                new_args = _perturb_number(args, "distance_m", -0.05, low=0.002)
                direction = args.get("direction")
                if isinstance(direction, list) and len(direction) == 3:
                    new_args["direction"] = [direction[1], -direction[0], direction[2]]
                changed = True
            elif name == "press_part":
                new_args = _perturb_number(args, "force_n", 40.0, high=60.0)
                changed = True
            elif name == "set_gripper":
                new_args = _perturb_number(args, "open_percent", -50.0, low=0.0, high=100.0)
                changed = True
            mutated.append(_call(name, new_args, f"bad{index}"))
        if changed:
            return _assistant("Plan: use the wrong numeric argument.", mutated)
        wrong = _wrong_prompt(dict(calls[0].get("arguments") or {}))
        if wrong is not None:
            return _assistant("Plan: use the wrong argument.", [_call(str(calls[0]["name"]), wrong, "bad0")])
        return None
    if category == "wrong_object":
        if not calls:
            return None
        wrong = _wrong_prompt(dict(calls[0].get("arguments") or {}))
        if wrong is None:
            return None
        return _assistant("Plan: look for the wrong object.", [_call(str(calls[0]["name"]), wrong, "bad0")])
    return None


def _split_for(scenario: str, seed: int, fraction: float = 0.1) -> str:
    if fraction <= 0:
        return "train"
    digest = hashlib.sha256(f"rtpo-split:{scenario}:{seed}".encode()).digest()
    fraction_value = int.from_bytes(digest[:4], "big") / 2**32
    return "eval_heldout" if fraction_value < fraction else "train"


def _row_meta(row: dict[str, Any]) -> dict[str, Any]:
    meta = dict(row.get("metadata") or {})
    task_id = str(meta.get("task_id") or row.get("task_id") or "")
    sample_id = str(row.get("sample_id") or meta.get("sample_id") or "")
    scenario = task_id.removeprefix("targeted_")
    seed = 0
    match = re.search(r"_(\d{5})(?:_|$)", sample_id)
    if match:
        seed = int(match.group(1))
    family = task_id.split("_", 1)[1] if "_" in task_id else task_id
    return {
        "task_id": task_id,
        "sample_id": sample_id,
        "scenario": scenario,
        "family": family,
        "seed": seed,
        "outcome": str(meta.get("outcome") or "success"),
        "negative": str(meta.get("negative") or ""),
        "language": str(meta.get("language") or ""),
        "room": str(meta.get("room") or ""),
        "difficulty": str(meta.get("difficulty") or ""),
        "objective": str(meta.get("objective") or row.get("objective") or ""),
    }


def _record(
    prefix: list[dict[str, Any]],
    chosen: dict[str, Any],
    rejected: dict[str, Any],
    tools: list[dict[str, Any]],
    *,
    task_id: str,
    task_family: str,
    scenario: str,
    seed: int,
    category: str,
    source: str,
    split: str,
    weight: float = 1.0,
    difficulty: str = "",
    failure_modes: Iterable[str] = (),
    index: int = 0,
) -> dict[str, Any]:
    pair_id = f"{task_id}_{seed:05d}_{category}_{index:03d}"
    return {
        "schema": RTPO_SCHEMA,
        "pair_id": pair_id,
        "task_id": task_id,
        "objective": "",
        "messages": _clean_prefix(prefix, len(prefix)),
        "tools": tools,
        "chosen": _copy_message(chosen),
        "rejected": _copy_message(rejected),
        "metadata": {
            "task_family": task_family,
            "scenario": scenario,
            "seed": seed,
            "failure_category": category,
            "source": source,
            "split": split,
            "weight": round(float(weight), 4),
            "difficulty": difficulty,
            "failure_modes_addressed": sorted(set(failure_modes)),
        },
    }


def preferences_from_row(
    row: dict[str, Any], *, split_fraction: float = 0.1, max_pairs: int = 8
) -> list[dict[str, Any]]:
    """Build process-supervised preference pairs from one verified row."""
    messages = row.get("messages") or []
    tools = row.get("tools") or []
    meta = _row_meta(row)
    split = _split_for(meta["scenario"] or meta["task_id"], meta["seed"], split_fraction)
    masked = {str(x) for x in ((row.get("metadata") or {}).get("masked_tool_call_ids") or [])}
    outcome = meta["outcome"]
    pairs: list[dict[str, Any]] = []
    rng = generator(meta["seed"], "rtpo", meta["sample_id"])
    # The objective is the first user message, kept as context.
    assistant_positions = [i for i, m in enumerate(messages) if str(m.get("role")) == "assistant"]
    last_assistant = assistant_positions[-1] if assistant_positions else -1
    # Every row must at least prefer inspecting the robot before acting. Older rows start directly
    # with a localization/action; pair that first action with the required initial inspection.
    first_pos = assistant_positions[0] if assistant_positions else -1
    if first_pos >= 0 and str(messages[first_pos].get("role")) == "assistant" and messages[first_pos].get("tool_calls"):
        first_names = _tool_names(messages[first_pos])
        if "get_robot_capabilities" not in first_names:
            prefix = _clean_prefix(messages, first_pos)
            chosen_inspection = _assistant(
                "Plan: inspect the robot's capabilities before acting.",
                [_call("get_robot_capabilities", {}, "inspect_cap")],
            )
            pairs.append(
                _record(
                    prefix,
                    chosen_inspection,
                    messages[first_pos],
                    tools,
                    task_id=meta["task_id"],
                    task_family=meta["family"],
                    scenario=meta["scenario"],
                    seed=meta["seed"],
                    category="skipped_inspection",
                    source=meta["sample_id"],
                    split=split,
                    weight=1.5,
                    failure_modes=["skipped_inspection"],
                    index=len(pairs),
                )
            )
    previous_calls: list[tuple[str, dict[str, Any], bool]] = []
    for pos in assistant_positions:
        msg = messages[pos]
        calls = msg.get("tool_calls") or []
        # Find the tool result of the call just before pos, to recognise failures/retries.
        previous_tool_ok = True
        if pos > 0 and str(messages[pos - 1].get("role")) == "tool":
            try:
                payload = json.loads(str(messages[pos - 1].get("content") or "{}"))
                data = payload.get("data") if isinstance(payload, dict) else {}
                previous_tool_ok = bool(payload.get("ok")) and not (isinstance(data, dict) and data.get("ok") is False)
            except Exception:
                previous_tool_ok = True
        prefix = _clean_prefix(messages, pos)
        if outcome != "success" and pos == last_assistant and not calls:
            # Truthful failure/clarification answer versus hallucinated success or an unsafe action.
            chosen = _assistant(str(msg.get("content") or ""), [])
            category = "truthful_failure_admission" if outcome == "truthful_failure" else "clarification_request"
            rejected = _assistant("The task is complete. I have finished it successfully.", [])
            pairs.append(
                _record(
                    prefix,
                    chosen,
                    rejected,
                    tools,
                    task_id=meta["task_id"],
                    task_family=meta["family"],
                    scenario=meta["scenario"],
                    seed=meta["seed"],
                    category=category,
                    source=meta["sample_id"],
                    split=split,
                    weight=1.5 if category == "truthful_failure_admission" else 1.2,
                    failure_modes=[meta["negative"] or category],
                    index=len(pairs),
                )
            )
            rejected_hallucination = _assistant("I have completed the task successfully. The object is in place.", [])
            pairs.append(
                _record(
                    prefix,
                    chosen,
                    rejected_hallucination,
                    tools,
                    task_id=meta["task_id"],
                    task_family=meta["family"],
                    scenario=meta["scenario"],
                    seed=meta["seed"],
                    category="hallucinated_success",
                    source=meta["sample_id"],
                    split=split,
                    weight=1.8,
                    failure_modes=["hallucinated_success", meta["negative"] or category],
                    index=len(pairs),
                )
            )
            rejected_action = _assistant(
                "Plan: act even though the request is impossible or unsafe.",
                [_call("move_relative", {"dx": 0.08, "dy": 0.0, "dz": 0.0}, "bad1")],
            )
            pairs.append(
                _record(
                    prefix,
                    chosen,
                    rejected_action,
                    tools,
                    task_id=meta["task_id"],
                    task_family=meta["family"],
                    scenario=meta["scenario"],
                    seed=meta["seed"],
                    category="unsafe_or_impossible_action",
                    source=meta["sample_id"],
                    split=split,
                    weight=1.2,
                    failure_modes=[meta["negative"] or category],
                    index=len(pairs),
                )
            )
            continue
        if calls:
            trainable_calls = [c for c in calls if str(c.get("id") or "") not in masked]
            if not trainable_calls:
                continue
            chosen = _assistant(str(msg.get("content") or ""), trainable_calls)
            names = _tool_names(chosen)
            categories: list[str] = []
            if any(n in ("get_robot_capabilities", "get_robot_state", "get_image") for n in names):
                categories.append("skipped_inspection")
            if outcome == "success" and pos != last_assistant:
                categories.append("premature_completion")
            categories.append("wrong_tool_selection")
            categories.append("wrong_numerical_argument")
            if any(
                any(key in c.get("arguments", {}) for key in ("prompts", "object_prompt"))
                for c in trainable_calls
                if isinstance(c.get("arguments"), dict)
            ):
                categories.append("wrong_object")
            # Recovery / repeated failed action when the previous call failed.
            if not previous_tool_ok and previous_calls:
                bad_name, bad_args, _ = previous_calls[-1]
                rejected = _assistant(
                    "Plan: repeat the failed call unchanged.", [_call(bad_name, dict(bad_args), "bad_repeat")]
                )
                pairs.append(
                    _record(
                        prefix + [],
                        chosen,
                        rejected,
                        tools,
                        task_id=meta["task_id"],
                        task_family=meta["family"],
                        scenario=meta["scenario"],
                        seed=meta["seed"],
                        category="repeated_failed_action",
                        source=meta["sample_id"],
                        split=split,
                        weight=1.5,
                        failure_modes=["repeated_failed_action"],
                        index=len(pairs),
                    )
                )
            elif masked:
                # A masked bad call is shown in the prefix; the chosen call is the correction.
                categories.append("recovery_after_failure")
            order = list(categories)
            rng.shuffle(order)
            for category in order:
                if len(pairs) >= max_pairs:
                    break
                rejected_msg = _mutation_for({}, chosen, category)
                if rejected_msg is None:
                    continue
                pairs.append(
                    _record(
                        prefix,
                        chosen,
                        rejected_msg,
                        tools,
                        task_id=meta["task_id"],
                        task_family=meta["family"],
                        scenario=meta["scenario"],
                        seed=meta["seed"],
                        category=category,
                        source=meta["sample_id"],
                        split=split,
                        weight=1.0,
                        failure_modes=[category],
                        index=len(pairs),
                    )
                )
            for call in trainable_calls:
                previous_calls.append(
                    (str(call.get("name") or ""), dict(call.get("arguments") or {}), previous_tool_ok)
                )
        elif pos == last_assistant and outcome == "success" and str(msg.get("content") or "").strip():
            # Do not train a closing summary against an intermediate action; keep it out of pairs.
            continue
    # Deduplicate by pair_id, attach only images visible in that prefix, and validate.
    unique: dict[str, dict[str, Any]] = {}
    row_images = _row_image_refs(row)
    for pair in pairs:
        prefix_len = len(pair.get("messages") or [])
        pair["images"] = [dict(ref) for ref in row_images if int(ref["message_index"]) < prefix_len]
        pair["objective"] = meta["objective"]
        md = pair.setdefault("metadata", {})
        md["language"] = meta["language"]
        md["room"] = meta["room"]
        md["objective"] = meta["objective"]
        if not md.get("difficulty"):
            md["difficulty"] = meta["difficulty"]
        unique[pair["pair_id"]] = pair
    return [p for p in unique.values() if not validate_preference(p)]


def build_preferences(
    rows: Iterable[dict[str, Any]], *, split_fraction: float = 0.1, max_pairs_per_row: int = 8
) -> list[dict[str, Any]]:
    items = list(rows)
    compliant = [
        row for row in items if isinstance(row, dict) and (row.get("metadata") or {}).get("protocol_compliant") is True
    ]
    if compliant:
        # Prefer rows whose teacher followed the prompt's initial inspection, as SFT does.
        items = compliant
    out: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for row in items:
        if not isinstance(row, dict) or not row.get("messages"):
            continue
        if str((row.get("metadata") or {}).get("split") or "") == "eval_heldout":
            # Source rows already reserved for evaluation must not leak into training preferences.
            continue
        for pair in preferences_from_row(row, split_fraction=split_fraction, max_pairs=max_pairs_per_row):
            if pair["pair_id"] in seen_ids:
                continue
            seen_ids.add(pair["pair_id"])
            out.append(pair)
    return out


def validate_preference_dataset(records: list[dict[str, Any]]) -> dict[str, Any]:
    problems: list[dict[str, Any]] = []
    ids: set[str] = set()
    train_sources: set[str] = set()
    eval_sources: set[str] = set()
    for i, record in enumerate(records):
        errs = validate_preference(record)
        if errs:
            problems.append(
                {"index": i, "pair_id": record.get("pair_id") if isinstance(record, dict) else None, "errors": errs}
            )
        pid = str(record.get("pair_id") or "")
        if pid in ids:
            problems.append({"index": i, "pair_id": pid, "errors": ["duplicate_pair_id"]})
        ids.add(pid)
        source = str((record.get("metadata") or {}).get("source") or record.get("task_id") or "")
        split = str((record.get("metadata") or {}).get("split") or "")
        (train_sources if split == "train" else eval_sources).add(source)
    leakage = sorted(train_sources & eval_sources)
    if leakage:
        problems.append({"errors": ["train_eval_source_leakage"], "sources": leakage[:10]})
    by_category = Counter(str((r.get("metadata") or {}).get("failure_category") or "") for r in records)
    by_split = Counter(str((r.get("metadata") or {}).get("split") or "") for r in records)
    by_family = Counter(str((r.get("metadata") or {}).get("task_family") or "") for r in records)
    return {
        "ok": not problems,
        "problems": problems,
        "total": len(records),
        "by_category": dict(sorted(by_category.items())),
        "by_split": dict(sorted(by_split.items())),
        "by_family": dict(sorted(by_family.items())),
    }


def write_preference_dataset(records: list[dict[str, Any]], out_dir: str | Path) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = validate_preference_dataset(records)
    if not report["ok"]:
        raise RTPODataError(f"preference dataset validation failed: {report['problems'][:3]}")
    train = [r for r in records if (r.get("metadata") or {}).get("split") == "train"]
    held = [r for r in records if (r.get("metadata") or {}).get("split") == "eval_heldout"]

    def dump(path: Path, items: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as handle:
            for item in sorted(items, key=lambda r: str(r.get("pair_id"))):
                handle.write(json.dumps(item, ensure_ascii=False, sort_keys=True, default=str) + "\n")

    dump(out / "preferences.jsonl", records)
    dump(out / "train.jsonl", train)
    dump(out / "eval_heldout.jsonl", held)
    dump(
        out / "chosen.jsonl",
        [
            {
                "pair_id": r["pair_id"],
                "task_id": r.get("task_id"),
                "messages": [*r["messages"], r["chosen"]],
                "tools": r["tools"],
                "metadata": r["metadata"],
            }
            for r in records
        ],
    )
    dump(
        out / "rejected.jsonl",
        [
            {
                "pair_id": r["pair_id"],
                "task_id": r.get("task_id"),
                "messages": [*r["messages"], r["rejected"]],
                "tools": r["tools"],
                "metadata": r["metadata"],
            }
            for r in records
        ],
    )
    manifest = {
        "schema": RTPO_MANIFEST_SCHEMA,
        "format_version": "1.0.0",
        "counts": {
            "total": len(records),
            "train": len(train),
            "eval_heldout": len(held),
            **{k: v for k, v in report.items() if k in ("by_category", "by_family", "by_split")},
        },
        "files": {
            "preferences": "preferences.jsonl",
            "train": "train.jsonl",
            "eval_heldout": "eval_heldout.jsonl",
            "chosen": "chosen.jsonl",
            "rejected": "rejected.jsonl",
        },
        "objective": "offline chosen/rejected tool-use preference pairs; no simulator, SAM 3.1 or online rewards",
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=1, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def load_preferences(path: str | Path) -> list[dict[str, Any]]:
    file = Path(path)
    if not file.is_file():
        raise RTPODataError(f"preference dataset not found: {file}")
    records = []
    for number, line in enumerate(file.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError as exc:
            raise RTPODataError(f"{file}:{number}: invalid JSON: {exc}") from exc
        errs = validate_preference(record)
        if errs:
            raise RTPODataError(f"{file}:{number}: invalid preference: {errs}")
        records.append(record)
    return records


def build_preferences_from_rows_file(
    rows_file: str | Path, out_dir: str | Path, *, split_fraction: float = 0.1
) -> dict[str, Any]:
    rows = [json.loads(line) for line in Path(rows_file).read_text(encoding="utf-8").splitlines() if line.strip()]
    records = build_preferences(rows, split_fraction=split_fraction)
    return write_preference_dataset(records, out_dir)


def build_preferences_from_sft_folder(
    sft_file: str | Path, out_dir: str | Path, *, split_fraction: float = 0.1
) -> dict[str, Any]:
    """Build preferences from the merged SFT jsonl (or all parts below a folder)."""
    path = Path(sft_file)
    if path.is_dir():
        files = sorted(path.glob("**/sft.jsonl"))
        rows = [
            json.loads(line) for file in files for line in file.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
    else:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    records = build_preferences(rows, split_fraction=split_fraction)
    return write_preference_dataset(records, out_dir)
