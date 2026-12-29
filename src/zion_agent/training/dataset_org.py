"""Dataset organization, answer sheets and versioned splits for all training stages.

Scans verified dataset parts, writes one complete answer sheet per scenario, separates
verified successes, recovery demonstrations, truthful failure/clarification examples and
failed/unverified attempts, and records reproducible scenario configurations.  Verified
files are never overwritten in place.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from .targeted.layouts import FAMILY_OF, layout

ANSWER_SHEET_SCHEMA = "zion_agent.sft_answer_sheet.v1"
CATEGORIES = ("success", "recovery", "truthful_failure", "unverified", "failed")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _row_of_part(part: Path) -> dict[str, Any]:
    for candidate in (part / "dataset" / "sft.jsonl", part / "sft.jsonl"):
        if candidate.is_file():
            lines = [line for line in candidate.read_text(encoding="utf-8").splitlines() if line.strip()]
            if lines:
                return json.loads(lines[0])
    raise FileNotFoundError(f"no sft.jsonl in {part}")


def _message_calls(
    row: dict[str, Any], objective: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str, list[dict[str, Any]]]:
    messages = row.get("messages") or []
    results_by_id: dict[str, dict[str, Any]] = {}
    for message in messages:
        if str(message.get("role")) != "tool":
            continue
        try:
            payload = json.loads(str(message.get("content") or "{}"))
        except ValueError:
            payload = {"ok": False, "error": {"code": "unparseable"}}
        if message.get("tool_call_id") is not None:
            results_by_id[str(message["tool_call_id"])] = payload
    calls: list[dict[str, Any]] = []
    expected_results: list[dict[str, Any]] = []
    final_text = ""
    refused = {str(x) for x in ((row.get("metadata") or {}).get("masked_tool_call_ids") or [])}
    recovery_steps: list[dict[str, Any]] = []
    for message in messages:
        if str(message.get("role")) != "assistant":
            continue
        message_calls = message.get("tool_calls") or []
        if not message_calls:
            if str(message.get("content") or "").strip():
                final_text = str(message.get("content") or "").strip()
            continue
        for call in message_calls:
            cid = str(call.get("id") or "")
            entry = {"id": cid, "name": str(call.get("name") or ""), "arguments": call.get("arguments") or {}}
            calls.append(entry)
            payload = results_by_id.get(cid, {})
            expected_results.append({"tool_call_id": cid, "name": entry["name"], "result": payload})
            if cid in refused:
                recovery_steps.append({"kind": "masked_unrewarded_call", "call": entry, "result": payload})
    return calls, expected_results, final_text, recovery_steps


def _answer_sheet(part: Path, provenance: dict[str, Any], row: dict[str, Any], category: str) -> dict[str, Any]:
    scenario_id = str(provenance.get("task_id") or part.name)
    targeted = dict(provenance.get("targeted") or {})
    meta = row.get("metadata") or {}
    scenario = str(targeted.get("scenario") or meta.get("task_id") or "").removeprefix("targeted_")
    seed = int((provenance.get("seeds") or {}).get("scene_seed") or meta.get("seed") or 0)
    objective = str(meta.get("objective") or row.get("objective") or "")
    calls, expected_results, final_text, recovery_steps = _message_calls(row, objective)
    messages = row.get("messages") or []
    public_observations = [
        {"role": m.get("role"), "content": m.get("content")}
        for m in messages
        if str(m.get("role")) in ("system", "user", "tool")
    ]
    inspection = [
        c["name"]
        for c in calls
        if c["name"]
        in (
            "get_robot_capabilities",
            "get_robot_state",
            "get_image",
            "inspect_multiview",
            "get_depth_map",
            "localize_object",
        )
    ]
    first_names = [c["name"] for c in calls[:3]]
    protocol_compliant = {"get_robot_capabilities", "get_robot_state", "get_image"} <= set(first_names)
    outcome = str(targeted.get("outcome") or meta.get("outcome") or "success")
    label = str(row.get("label") or meta.get("label") or "one_shot")
    if category == "truthful_failure":
        expected_inspection = inspection
    else:
        expected_inspection = inspection
    layout_info: dict[str, Any] = {
        "room": targeted.get("room") or "",
        "language": targeted.get("language") or meta.get("language") or "",
        "robot": "rebot_b601_rs",
        "camera": "overhead",
    }
    goals: list[dict[str, Any]] = []
    required_terms: list[str] = []
    forbidden_terms: list[str] = []
    try:
        if scenario and scenario in FAMILY_OF:
            plan = layout(scenario, seed)
            layout_info.update(
                {
                    "room": plan.room,
                    "language": plan.language,
                    "objective": plan.objective,
                    "outcome": plan.outcome,
                    "negative": plan.negative,
                    "selection": plan.selection,
                    "drawer": plan.drawer,
                    "amount_m": plan.amount_m,
                    "drawer_jobs": list(plan.drawer_jobs),
                    "selection_candidates": list(plan.candidates),
                    "layout": {
                        "items": [
                            {
                                "name": i.name,
                                "kind": i.kind,
                                "colour": i.colour,
                                "size_m": list(i.size),
                                "xy_m": list(i.xy),
                                "yaw_deg": i.yaw_deg,
                                "z_m": i.z,
                                "mass_kg": i.mass_kg,
                                "friction": i.friction,
                                "fragile": i.fragile,
                            }
                            for i in plan.cell.items
                        ],
                        "bins": [
                            {
                                "name": b.name,
                                "colour": b.colour,
                                "size_m": list(b.size),
                                "xy_m": list(b.xy),
                                "yaw_deg": b.yaw_deg,
                                "z_m": b.z,
                            }
                            for b in plan.cell.bins
                        ],
                        "drawers": [
                            {
                                "name": d.name,
                                "colour": d.colour,
                                "handle": d.handle,
                                "size_m": list(d.size),
                                "xy_m": list(d.xy),
                                "yaw_deg": d.yaw_deg,
                                "start_m": d.start_m,
                                "travel_m": d.travel_m,
                                "friction_n": d.friction_n,
                            }
                            for d in plan.cell.drawers
                        ],
                        "blocks": [
                            {"name": b.name, "size_m": list(b.size), "xy_m": list(b.xy), "yaw_deg": b.yaw_deg}
                            for b in plan.cell.blocks
                        ],
                        "buttons": [
                            {
                                "name": b.name,
                                "colour": b.colour,
                                "radius_m": b.radius,
                                "height_m": b.height,
                                "xy_m": list(b.xy),
                                "travel_m": b.travel_m,
                                "friction_n": b.friction_n,
                            }
                            for b in plan.cell.buttons
                        ],
                        "hinges": [
                            {
                                "name": h.name,
                                "colour": h.colour,
                                "handle_colour": h.handle_colour,
                                "size_m": list(h.size),
                                "xy_m": list(h.xy),
                                "yaw_deg": h.yaw_deg,
                                "z_m": h.z,
                                "start_open_deg": h.start_open_deg,
                                "max_open_deg": h.max_open_deg,
                                "friction_n": h.friction_n,
                            }
                            for h in plan.cell.hinges
                        ],
                        "look": {
                            "eye": list(plan.cell.look.eye),
                            "at": list(plan.cell.look.at),
                            "fovy_deg": plan.cell.look.fovy_deg,
                            "roll_deg": plan.cell.look.roll_deg,
                        },
                    },
                }
            )
            goals = [
                {"kind": g.kind, "part": g.part, "place": g.place, "low_m": g.low_m, "high_m": g.high_m}
                for g in plan.goals
            ]
            required_terms = list(plan.required_answer_terms)
            forbidden_terms = list(plan.forbidden_answer_terms)
    except Exception as exc:
        layout_info["layout_error"] = str(exc)[:200]
    physical = {
        "verification_outcome": (provenance.get("verification") or {}).get("outcome"),
        "checks": (provenance.get("verification") or {}).get("checks") or [],
        "metrics": (provenance.get("verification") or {}).get("metrics") or {},
        "goals": goals,
        "negative_contract": {
            "outcome": outcome,
            "required_answer_terms": list(meta.get("required_answer_terms") or required_terms),
            "forbidden_answer_terms": list(meta.get("forbidden_answer_terms") or forbidden_terms),
        }
        if outcome != "success"
        else {},
    }
    difficulty = "long" if len(calls) >= 20 else ("medium" if len(calls) >= 10 else "short")
    failure_modes = list(targeted.get("failure_modes_addressed") or [])
    if not failure_modes:
        failure_modes = sorted(
            {x for x in [targeted.get("negative"), targeted.get("selection"), targeted.get("slip")] if x}
        ) or [targeted.get("family") or "general"]
    return {
        "schema": ANSWER_SHEET_SCHEMA,
        "scenario_id": scenario_id,
        "task_family": targeted.get("family") or meta.get("task_family") or "",
        "environment_config": {
            **layout_info,
            "seeds": provenance.get("seeds") or {},
            "robot": "rebot_b601_rs",
            "sam": provenance.get("sam") or {},
            "versions": provenance.get("versions") or {},
            "fingerprints": provenance.get("fingerprints") or {},
        },
        "initial_public_observations": public_observations,
        "user_instruction": objective,
        "expected_inspection_steps": expected_inspection,
        "tool_calls": calls,
        "tool_arguments": [
            {"step": i + 1, "name": c["name"], "arguments": c["arguments"]} for i, c in enumerate(calls)
        ],
        "expected_tool_results": expected_results,
        "recovery_steps": recovery_steps,
        "final_verification": {
            "outcome": outcome,
            "label": label,
            "verification": provenance.get("verification") or {},
            "replay": provenance.get("replay") or {},
            "grounding": provenance.get("perception", {}).get("grounding") or {},
        },
        "correct_final_response": final_text,
        "physical_success_criteria": physical,
        "replay_verification_result": provenance.get("replay") or {},
        "difficulty": difficulty,
        "failure_modes_addressed": failure_modes,
        "metadata": {
            "category": category,
            "label": label,
            "scenario": targeted.get("scenario") or scenario,
            "seed": seed,
            "language": targeted.get("language") or meta.get("language") or "",
            "room": targeted.get("room") or "",
            "calls": len(calls),
            "masked_calls": len(
                [
                    c
                    for c in calls
                    if c.get("id") in {str(x) for x in ((row.get("metadata") or {}).get("masked_tool_call_ids") or [])}
                ]
            ),
            "outcome": outcome,
            "protocol_compliant": protocol_compliant,
            "dataset_split": "eval_heldout" if seed >= 10_000 else "train",
        },
    }


def _category(outcome: str, label: str) -> str:
    if outcome in ("truthful_failure", "clarification"):
        return "truthful_failure"
    if label == "recovery":
        return "recovery"
    return "success"


_IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


def _looks_like_media_path(value: str) -> bool:
    text = value.strip()
    return text.startswith("media/") and text.lower().endswith(_IMAGE_SUFFIXES)


def _media_paths(value: Any, found: set[str] | None = None) -> set[str]:
    """Collect relative media paths anywhere in a row (refs, captions and tool payloads)."""
    found = found if found is not None else set()
    if isinstance(value, dict):
        for item in value.values():
            _media_paths(item, found)
    elif isinstance(value, list):
        for item in value:
            _media_paths(item, found)
    elif isinstance(value, str):
        if _looks_like_media_path(value):
            found.add(value)
        else:
            # Tool payloads are JSON strings; parse them when possible so nested paths are found.
            stripped = value.lstrip()
            if stripped[:1] in "{[":
                try:
                    parsed = json.loads(value)
                except ValueError:
                    parsed = None
                if isinstance(parsed, (dict, list)):
                    _media_paths(parsed, found)
            for match in re.finditer(r"media/[^\s\"'<>\\]+?\.(?:jpg|jpeg|png)", value, flags=re.IGNORECASE):
                found.add(match.group(0))
    return found


def _rewrite_media(value: Any, old_to_new: dict[str, str]) -> Any:
    """Rewrite media paths and replace leaking captions with generic ``image`` captions."""
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if key == "caption" and isinstance(item, str):
                out[key] = "image"
            elif key == "path" and isinstance(item, str) and item in old_to_new:
                out[key] = old_to_new[item]
            else:
                out[key] = _rewrite_media(item, old_to_new)
        return out
    if isinstance(value, list):
        return [_rewrite_media(item, old_to_new) for item in value]
    if isinstance(value, str):
        text = value
        for old, new in sorted(old_to_new.items(), key=lambda pair: -len(pair[0])):
            text = text.replace(old, new)
        stripped = text.lstrip()
        if stripped[:1] in "{[":
            try:
                parsed = json.loads(text)
            except ValueError:
                parsed = None
            if isinstance(parsed, (dict, list)):
                return json.dumps(_rewrite_media(parsed, old_to_new), ensure_ascii=False, sort_keys=True, default=str)
        return text
    return value


def _copy_media(part: Path, out_media: Path, row: dict[str, Any], prefix: str) -> dict[str, Any]:
    """Copy media refs into the flat dataset, rewrite every reference and keep media metadata consistent."""
    updated = json.loads(json.dumps(row, default=str))
    old_to_new: dict[str, str] = {}
    copied: dict[str, dict[str, Any]] = {}
    for old in sorted(_media_paths(updated)):
        source = part / "dataset" / old
        if not source.is_file():
            source = part / old
        if not source.is_file():
            continue
        target_name = Path(old).name
        target = out_media / target_name
        if target.exists() and target.read_bytes() != source.read_bytes():
            target_name = f"{prefix}__{Path(old).name}"
            target = out_media / target_name
        out_media.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copy2(source, target)
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        old_to_new[old] = f"media/{target_name}"
        copied[old] = {"path": old_to_new[old], "sha256": digest}
    updated = _rewrite_media(updated, old_to_new)
    # Keep media_files in the exported chat_trajectory.v2 shape (objects, not bare strings).
    by_path = {
        str(ref.get("path")): ref for ref in (updated.get("images") or []) if isinstance(ref, dict) and ref.get("path")
    }
    new_media_files: list[dict[str, Any]] = []
    raw_media = row.get("media_files") or []
    seen_media: set[str] = set()
    for entry in raw_media:
        if isinstance(entry, dict):
            old = str(entry.get("path") or "")
            new_path = old_to_new.get(old, old)
            info = copied.get(old, {})
            item = {
                **entry,
                "path": new_path,
                "caption": "image",
                "sha256": info.get("sha256") or entry.get("sha256") or "",
            }
        else:
            old = str(entry)
            new_path = old_to_new.get(old, old)
            info = copied.get(old, {})
            ref = by_path.get(new_path, {})
            item = {
                "path": new_path,
                "kind": str(ref.get("kind") or "camera_image"),
                "caption": "image",
                "sha256": info.get("sha256", ""),
                "message_index": ref.get("message_index"),
            }
        if item["path"] and item["path"] not in seen_media:
            seen_media.add(item["path"])
            new_media_files.append(item)
    if new_media_files:
        updated["media_files"] = new_media_files
    for ref in updated.get("images") or []:
        if isinstance(ref, dict) and ref.get("path") in seen_media:
            ref["caption"] = "image"
    return updated


def organize_datasets(
    parts_dir: str | Path,
    out_dir: str | Path,
    *,
    failure_logs: Iterable[str | Path] = (),
    include_unverified: bool = True,
) -> dict[str, Any]:
    """Build the versioned datasets, answer sheets and manifests from generated parts."""
    parts = Path(parts_dir)
    out = Path(out_dir)
    for sub in (
        "answer_sheets/success",
        "answer_sheets/recovery",
        "answer_sheets/truthful_failure",
        "answer_sheets/unverified",
        "answer_sheets/failed",
        "sft",
        "scenario_configs",
        "rtpo",
    ):
        (out / sub).mkdir(parents=True, exist_ok=True)
    media_dir = out / "sft" / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    rows_by_category: dict[str, list[dict[str, Any]]] = {key: [] for key in ("success", "recovery", "truthful_failure")}
    sheet_counts: Counter = Counter()
    task_counts: Counter = Counter()
    family_counts: Counter = Counter()
    answered_ids: list[str] = []
    protocol_compliant_count = 0
    eval_rows: list[dict[str, Any]] = []
    all_sam31 = True
    part_dirs = sorted(p for p in parts.iterdir() if p.is_dir()) if parts.is_dir() else []
    dataset_digest_items: list[str] = []
    for part in part_dirs:
        provenance_file = part / "provenance.json"
        if not provenance_file.is_file():
            if include_unverified:
                sheet = {
                    "schema": ANSWER_SHEET_SCHEMA,
                    "scenario_id": part.name,
                    "metadata": {"category": "unverified"},
                    "physical_success_criteria": {"verified": False, "reason": "no provenance.json"},
                }
                target = out / "answer_sheets" / "unverified" / f"{part.name}.json"
                if not target.exists():
                    target.write_text(json.dumps(sheet, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
                sheet_counts["unverified"] += 1
            continue
        try:
            provenance = _read_json(provenance_file)
            row = _row_of_part(part)
            row_language = str(
                (provenance.get("targeted") or {}).get("language") or (row.get("metadata") or {}).get("language") or ""
            )
            from .targeted.language import localize_assistant

            for message in row.get("messages") or []:
                if str(message.get("role") or "") != "assistant" or not str(message.get("content") or "").strip():
                    continue
                if row_language == "pt-BR":
                    message["content"] = localize_assistant(
                        str(message.get("content") or ""), has_calls=bool(message.get("tool_calls"))
                    )
                if not message.get("tool_calls"):
                    content = str(message.get("content") or "").rstrip()
                    for suffix in ("The last picture shows it there.", "A última imagem mostra isso."):
                        if content.endswith(suffix):
                            content = content[: -len(suffix)].rstrip()
                            message["content"] = content
                            break
        except Exception as exc:
            sheet = {
                "schema": ANSWER_SHEET_SCHEMA,
                "scenario_id": part.name,
                "metadata": {"category": "unverified"},
                "physical_success_criteria": {"verified": False, "reason": f"unreadable part: {exc}"},
            }
            target = out / "answer_sheets" / "unverified" / f"{part.name}.json"
            if not target.exists():
                target.write_text(json.dumps(sheet, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
            sheet_counts["unverified"] += 1
            continue
        if not bool((provenance.get("sam") or {}).get("is_sam31")):
            all_sam31 = False
        outcome = str(
            (provenance.get("targeted") or {}).get("outcome") or (row.get("metadata") or {}).get("outcome") or "success"
        )
        label = str(row.get("label") or (row.get("metadata") or {}).get("label") or "one_shot")
        category = _category(outcome, label)
        sheet = _answer_sheet(part, provenance, row, category)
        sheet_path = out / "answer_sheets" / category / f"{part.name}.json"
        if not sheet_path.exists():  # never overwrite an already verified answer sheet
            sheet_path.write_text(json.dumps(sheet, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
        else:
            # Add newly derived metadata without replacing the verified demonstration itself.
            try:
                existing = json.loads(sheet_path.read_text(encoding="utf-8"))
                meta_existing = existing.setdefault("metadata", {})
                if "protocol_compliant" not in meta_existing:
                    meta_existing["protocol_compliant"] = sheet["metadata"]["protocol_compliant"]
                    sheet_path.write_text(
                        json.dumps(existing, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
                    )
            except ValueError:
                pass
        sheet_counts[category] += 1
        if sheet.get("metadata", {}).get("protocol_compliant"):
            protocol_compliant_count += 1
        answered_ids.append(str(sheet["scenario_id"]))
        config_path = out / "scenario_configs" / f"{part.name}.json"
        if not config_path.exists():
            config_path.write_text(
                json.dumps(
                    {
                        "scenario_id": sheet["scenario_id"],
                        "scenario": sheet["metadata"].get("scenario"),
                        "seed": sheet["metadata"].get("seed"),
                        "room": sheet["metadata"].get("room"),
                        "objective": sheet.get("user_instruction"),
                        "environment_config": sheet.get("environment_config"),
                        "physical_success_criteria": sheet.get("physical_success_criteria"),
                    },
                    indent=1,
                    ensure_ascii=False,
                    default=str,
                )
                + "\n",
                encoding="utf-8",
            )
        updated = _copy_media(part, media_dir, row, part.name)
        updated.setdefault("metadata", {})
        seed_value = sheet.get("metadata", {}).get("seed")
        targeted_seed_policy = str(part.name).startswith(("targeted_", "varied_")) or bool(provenance.get("targeted"))
        split = "eval_heldout" if targeted_seed_policy and int(seed_value or 0) >= 10_000 else "train"
        confirmation = (
            "truthful_failure"
            if outcome == "truthful_failure"
            else (
                "clarification"
                if outcome == "clarification"
                else ("successful_with_recovery" if label == "recovery" else "confirmed_successful")
            )
        )
        updated["metadata"].update(
            {
                "category": category,
                "protocol_compliant": bool(sheet.get("metadata", {}).get("protocol_compliant")),
                "outcome": outcome,
                "confirmation_status": confirmation,
                "scenario_id": part.name,
                "scenario": sheet.get("metadata", {}).get("scenario") or "",
                "seed": seed_value,
                "language": sheet.get("metadata", {}).get("language") or "",
                "room": sheet.get("metadata", {}).get("room") or "",
                "dataset_split": split,
                "difficulty": sheet["difficulty"],
                "failure_modes_addressed": sheet["failure_modes_addressed"],
                "verified": True,
                "replayed": bool((provenance.get("replay") or {}).get("identical")),
            }
        )
        from .contracts import LOSS_MASK_VERSION, compute_message_loss_masks, validate_annotations

        row_label = str(updated.get("label") or label)
        masked_ids = [str(x) for x in ((updated.get("metadata") or {}).get("masked_tool_call_ids") or []) if str(x)]
        annotations = compute_message_loss_masks(
            updated.get("messages") or [],
            label=row_label,
            masked_tool_call_ids=masked_ids or None,
            allow_short_think=True,
        )
        annotation_errors = validate_annotations(updated.get("messages") or [], annotations, label=row_label)
        if annotation_errors:
            raise ValueError(f"{part.name}: invalid loss masks: {'; '.join(annotation_errors)}")
        updated["loss_masks"] = annotations
        updated["metadata"]["loss_mask_version"] = LOSS_MASK_VERSION
        updated["metadata"]["allow_short_think"] = True
        if split != "train":
            eval_rows.append(updated)
            continue
        rows_by_category[category].append(updated)
        task_counts[str(updated["metadata"].get("task_id") or "")] += 1
        family_counts[str(sheet.get("task_family") or "")] += 1
        dataset_digest_items.append(f"{part.name}:{provenance.get('replay', {}).get('canonical_signature', '')}")
    # Failed attempts from generation logs stay in a separate non-training category.
    for log_path in failure_logs:
        file = Path(log_path)
        if not file.is_file():
            continue
        for number, line in enumerate(file.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if str(entry.get("status")) != "failed":
                continue
            case = str(entry.get("case") or f"failed_{file.stem}_{number}")
            sheet = {
                "schema": ANSWER_SHEET_SCHEMA,
                "scenario_id": case,
                "task_family": str(entry.get("family") or ""),
                "physical_success_criteria": {"verified": False, "reason": str(entry.get("reason") or "")},
                "metadata": {"category": "failed", "status": "failed"},
            }
            target = out / "answer_sheets" / "failed" / f"{case}.json"
            if not target.exists():
                target.write_text(json.dumps(sheet, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
            sheet_counts["failed"] += 1
    # Write separated JSONL files (sorted, deterministic).
    for category, rows in rows_by_category.items():
        rows.sort(key=lambda r: (str((r.get("metadata") or {}).get("task_id")), str(r.get("sample_id"))))
        path = out / "sft" / f"{category}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, default=str) + "\n")
    all_rows = sorted(
        [*rows_by_category["success"], *rows_by_category["recovery"], *rows_by_category["truthful_failure"]],
        key=lambda r: (str((r.get("metadata") or {}).get("task_id")), str(r.get("sample_id"))),
    )
    with (out / "sft" / "sft.jsonl").open("w", encoding="utf-8") as handle:
        for row in all_rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, default=str) + "\n")
    if eval_rows:
        eval_rows.sort(key=lambda r: (str((r.get("metadata") or {}).get("task_id")), str(r.get("sample_id"))))
        with (out / "sft" / "eval_heldout.jsonl").open("w", encoding="utf-8") as handle:
            for row in eval_rows:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, default=str) + "\n")
    # Combined training file used by pipeline.prepare_data (same path layout as reconstruct parts).
    combined = out / "sft"
    revision = _sha("\n".join(sorted(dataset_digest_items)) or "empty")
    provenance = {
        "schema": "zion_agent.dataset_manifest.v1",
        "dataset_revision": f"organized-{revision[:16]}",
        "all_sam31": all_sam31,
        "total": len(all_rows),
        "counts": {
            "success": len(rows_by_category["success"]),
            "recovery": len(rows_by_category["recovery"]),
            "truthful_failure": len(rows_by_category["truthful_failure"]),
            "total": len(all_rows),
        },
        "categories": dict(sheet_counts),
        "families": dict(sorted(family_counts.items())),
        "tasks": dict(sorted(task_counts.items())),
        "protocol_compliant_rows": protocol_compliant_count,
        "protocol_compliance": {
            "require_initial_calls": ["get_robot_capabilities", "get_robot_state", "get_image"],
            "compliant_rows": protocol_compliant_count,
            "note": "new teacher rows follow the prompt's initial inspection; older rows may be non-compliant and can be filtered with data.prefer_protocol_compliant",
        },
        "scenario_ids": sorted(answered_ids + [p.name for p in (out / "answer_sheets" / "failed").glob("*.json")]),
        "files": {
            "sft": "sft/sft.jsonl",
            "success": "sft/success.jsonl",
            "recovery": "sft/recovery.jsonl",
            "truthful_failure": "sft/truthful_failure.jsonl",
            **({"eval_heldout": "sft/eval_heldout.jsonl"} if eval_rows else {}),
            "answer_sheets": "answer_sheets/{category}/<scenario_id>.json",
            "scenario_configs": "scenario_configs/<scenario_id>.json",
            "rtpo": "rtpo/",
        },
        "eval_heldout_rows": len(eval_rows),
        "split_policy": "examples use seeds 0..4999; held-out evaluation uses seeds >= 10000; practice seeds 5000..9999 enter verified datasets only as explicit takeover rows",
        "answer_sheet_fields": [
            "scenario_id",
            "task_family",
            "environment_config",
            "initial_public_observations",
            "user_instruction",
            "expected_inspection_steps",
            "tool_calls",
            "tool_arguments",
            "expected_tool_results",
            "recovery_steps",
            "final_verification",
            "correct_final_response",
            "physical_success_criteria",
            "replay_verification_result",
            "difficulty",
            "failure_modes_addressed",
        ],
    }
    (combined / "provenance.json").write_text(
        json.dumps(provenance, indent=1, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
    )
    manifest = {
        "schema": "zion_agent.organized_dataset.v1",
        "dataset_revision": provenance["dataset_revision"],
        "counts": provenance["counts"],
        "answer_sheets": dict(sheet_counts),
        "families": provenance["families"],
        "tasks": provenance["tasks"],
        "verified_answer_sheets": sum(sheet_counts[k] for k in ("success", "recovery", "truthful_failure")),
        "not_verified": sheet_counts["unverified"] + sheet_counts["failed"],
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=1, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest
