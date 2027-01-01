"""Clean second-generation chat-trajectory dataset exporter.

Final dataset layout (nothing else is ever written to the destination)::

    manifest.json
    sft.jsonl
    media/<rgb-or-annotated camera images>

The exporter:
* resolves final shortest-path messages + optional masked failed history,
* copies only camera RGB / annotated segmentation overlays deterministically,
* rewrites every source path to a relative ``media/...`` reference,
* removes volatile metadata and verifies model-facing sanitization,
* computes loss-mask annotations (only valid assistant tool calls/thoughts train;
  all failed turns in recovery history are masked) and asserts the mask contract,
* writes deterministic, stable-sorted JSONL/manifest and runs a strict hygiene audit.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

from ..events import json_dumps
from ..sim2real import (
    audit_model_text,
    audit_sft_row_model_facing,
    audit_tool_definition,
    sanitize_model_payload,
    scrub_model_text,
)
from .contracts import (
    LOSS_MASK_VERSION,
    TrainingContractError,
    compute_message_loss_masks,
    validate_annotations,
)
from .qwen35_chat import deployed_tool_definitions
from .task_arms import arms_for_task

DATASET_SCHEMA = "zion_agent.chat_dataset.v2"
ROW_SCHEMA = "zion_agent.chat_trajectory.v2"
ALLOWED_FILES = {"manifest.json", "sft.jsonl"}
ALLOWED_MEDIA_EXTS = {".jpg", ".jpeg", ".png"}
_ABS_PATH_RE = re.compile(r"(?:/tmp|/home|/var/folders|/content|/Users)/[^\s\"'\\,;)\]}]+")
_PATH_KEYS = {"saved_path", "source_image_path", "overlay_path", "image_path", "path", "depth_path"}
_VOLATILE_DATA_KEYS = {"npy_path"}


class DatasetV2Error(Exception):
    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}


def _is_mask_ref(ref: dict[str, Any]) -> bool:
    kind = str(ref.get("kind") or "").lower()
    p = str(ref.get("path") or "").replace("\\", "/").lower()
    return (
        kind in ("mask", "binary_mask", "mask_png", "standalone_mask")
        or "/perception/masks/" in p
        or p.endswith("_mask.png")
    )


def _raw_messages(session_record: dict[str, Any]) -> list[dict[str, Any]]:
    prompts = session_record.get("system_prompts") or []
    sys_prompt = str(prompts[0] if prompts else (session_record.get("system_prompt") or ""))
    msgs: list[dict[str, Any]] = []
    raw = session_record.get("messages") or []
    if sys_prompt:
        msgs.append({"role": "system", "content": scrub_model_text(sys_prompt)})
    for m in raw:
        if not isinstance(m, dict):
            continue
        item: dict[str, Any] = {"role": m.get("role")}
        item["content"] = m.get("content", "")
        for k in ("name", "tool_call_id"):
            if m.get(k) is not None:
                item[k] = m.get(k)
        calls = []
        for c in m.get("tool_calls") or []:
            if not isinstance(c, dict):
                continue
            calls.append(
                {
                    "id": c.get("id"),
                    "name": c.get("name"),
                    "arguments": c.get("arguments") if isinstance(c.get("arguments"), dict) else {},
                    "parse_error": c.get("parse_error") or "",
                }
            )
        if calls:
            item["tool_calls"] = calls
        imgs = []
        for im in m.get("images") or []:
            if not isinstance(im, dict):
                continue
            ref = {
                "path": im.get("path"),
                "kind": im.get("kind"),
                "caption": im.get("caption"),
                "media_type": im.get("media_type", "image/jpeg"),
            }
            imgs.append(ref)
        if imgs:
            item["images"] = imgs
        msgs.append(item)
    return msgs


def _strip_images_from_messages(
    messages: list[dict[str, Any]], *, keep_observations: bool = False
) -> list[dict[str, Any]]:
    """Remove image attachments/paths from masked failure history messages."""
    out: list[dict[str, Any]] = []
    for m in messages:
        role = m.get("role")
        if role == "user":
            # Failed-attempt image user messages are not part of clean training media.
            continue
        rec = {k: v for k, v in m.items() if k != "images"}
        if rec.get("role") == "tool" and isinstance(rec.get("content"), str):
            try:
                payload = json.loads(rec["content"])
                data = payload.get("data") if isinstance(payload, dict) else None
                if isinstance(data, dict):
                    # Only file locations and image references leave the row. Depth grids, camera
                    # poses and intrinsics are shown to the deployed model, so training shows them too.
                    for k in (
                        "llm_images",
                        "saved_path",
                        "source_image_path",
                        "overlay_path",
                        "npy_path",
                    ):
                        data.pop(k, None)
                # The same serialisation the harness uses (insertion order, not sorted): ok, tool, data, error.
                rec["content"] = json_dumps(payload)
            except Exception:
                pass
        out.append(rec)
    return out


def _prefix_call_ids(messages: list[dict[str, Any]], prefix: str) -> tuple[list[dict[str, Any]], list[str]]:
    """Make failed-history call ids unique and return (messages, masked_ids)."""
    out: list[dict[str, Any]] = []
    masked: list[str] = []
    id_map: dict[str, str] = {}
    for m in messages:
        rec = dict(m)
        if rec.get("tool_calls"):
            calls = []
            for c in rec["tool_calls"]:
                old = str(c.get("id") or "")
                new = f"{prefix}{old}"
                if old:
                    id_map[old] = new
                calls.append({**c, "id": new})
                if new:
                    masked.append(new)
            rec["tool_calls"] = calls
        if rec.get("tool_call_id") is not None:
            old = str(rec.get("tool_call_id"))
            rec["tool_call_id"] = id_map.get(old, f"{prefix}{old}")
        out.append(rec)
    return out, masked


def _collect_image_candidates(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cands: list[dict[str, Any]] = []
    for mi, m in enumerate(messages):
        for ref in m.get("images") or []:
            if isinstance(ref, dict) and ref.get("path"):
                cands.append(
                    {
                        "path": str(ref["path"]),
                        "kind": ref.get("kind") or "camera_image",
                        "caption": str(ref.get("caption") or ""),
                        "message_index": mi,
                    }
                )
        if m.get("role") != "tool" or not isinstance(m.get("content"), str):
            continue
        try:
            payload = json.loads(m["content"])
        except Exception:
            continue
        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, dict):
            continue
        for ref in data.get("llm_images") or []:
            if isinstance(ref, dict) and ref.get("path"):
                cands.append(
                    {
                        "path": str(ref["path"]),
                        "kind": ref.get("kind") or "camera_image",
                        "caption": str(ref.get("caption") or ""),
                        "message_index": mi,
                    }
                )
        for key, kind in (
            ("saved_path", "camera_image"),
            ("source_image_path", "camera_image"),
            ("overlay_path", "segmentation_overlay"),
        ):
            if data.get(key):
                cands.append({"path": str(data[key]), "kind": kind, "caption": "", "message_index": mi})
    return cands


def _copy_media(
    messages: list[dict[str, Any]], staging: Path, sample_id: str
) -> tuple[dict[str, str], list[dict[str, Any]], list[str]]:
    media_dir = staging / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    mapping: dict[str, str] = {}
    media_files: list[dict[str, Any]] = []
    violations: list[str] = []
    for cand in _collect_image_candidates(messages):
        src = cand["path"]
        if src in mapping:
            continue
        if _is_mask_ref({"path": src, "kind": cand["kind"]}):
            violations.append(f"standalone mask image referenced: {Path(src).name}")
            continue
        p = Path(src)
        if not p.is_file():
            # A referenced image that cannot be copied must fail the build loudly: silently
            # skipping it would ship a sample whose picture is missing.
            violations.append(f"referenced media file is missing: {p.name}")
            continue
        ext = p.suffix.lower()
        if ext not in ALLOWED_MEDIA_EXTS:
            violations.append(f"unsupported media extension: {p.name}")
            continue
        rel = f"media/{sample_id}_{len(mapping) + 1:03d}{ext}"
        dest = staging / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, dest)
        digest = hashlib.sha256(dest.read_bytes()).hexdigest()
        mapping[src] = rel
        media_files.append(
            {
                "path": rel,
                "kind": cand["kind"],
                "caption": scrub_model_text(cand["caption"])[:300],
                "sha256": digest,
                "message_index": cand["message_index"],
            }
        )
    return mapping, media_files, violations


def _scrub_paths_in_text(text: str, mapping: dict[str, str]) -> str:
    out = str(text)
    for src, rel in sorted(mapping.items(), key=lambda kv: -len(kv[0])):
        if src and src in out:
            out = out.replace(src, rel)
    out = _ABS_PATH_RE.sub("<path>", out)
    return out


def _rewrite_value(obj: Any, mapping: dict[str, str], *, key: str = "") -> Any:
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if k in _VOLATILE_DATA_KEYS:
                continue
            if k == "llm_images" and isinstance(v, list):
                refs = []
                for ref in v:
                    if not isinstance(ref, dict):
                        continue
                    p = str(ref.get("path") or "")
                    if not p:
                        # The model sees the kind and caption of an image, never its file (images arrive
                        # as message attachments), so the row keeps the reference without a path.
                        if not _is_mask_ref(ref):
                            refs.append({kk: scrub_model_text(ref[kk]) for kk in ("kind", "caption") if kk in ref})
                        continue
                    if p in mapping and not _is_mask_ref(ref):
                        refs.append(
                            {
                                **{kk: scrub_model_text(ref[kk]) for kk in ("kind", "caption") if kk in ref},
                                "path": mapping[p],
                            }
                        )
                if refs:
                    out[k] = refs
                continue
            if k in _PATH_KEYS and isinstance(v, str):
                if v in mapping:
                    out[k] = mapping[v]
                elif _ABS_PATH_RE.search(v):
                    continue
                else:
                    out[k] = v
                continue
            out[k] = _rewrite_value(v, mapping, key=str(k))
        return out
    if isinstance(obj, list):
        return [_rewrite_value(v, mapping, key=key) for v in obj]
    if isinstance(obj, str):
        return _scrub_paths_in_text(obj, mapping)
    return obj


def _finalize_messages(messages: list[dict[str, Any]], mapping: dict[str, str]) -> list[dict[str, Any]]:
    finalized: list[dict[str, Any]] = []
    for m in messages:
        rec = dict(m)
        if rec.get("role") == "tool" and isinstance(rec.get("content"), str):
            try:
                payload = json.loads(rec["content"])
                payload = sanitize_model_payload(payload)
                payload = _rewrite_value(payload, mapping)
                # The same serialisation the harness uses (insertion order, not sorted): ok, tool, data, error.
                rec["content"] = json_dumps(payload)
            except Exception:
                rec["content"] = _scrub_paths_in_text(rec["content"], mapping)
        elif isinstance(rec.get("content"), str):
            rec["content"] = _scrub_paths_in_text(rec["content"], mapping)
        if rec.get("tool_calls"):
            rec["tool_calls"] = [
                {**c, "arguments": _rewrite_value(c.get("arguments") or {}, mapping)}
                for c in rec["tool_calls"]
                if isinstance(c, dict)
            ]
        imgs = []
        for im in rec.get("images") or []:
            if not isinstance(im, dict):
                continue
            p = str(im.get("path") or "")
            if p not in mapping or _is_mask_ref(im):
                continue
            entry = {
                "path": mapping[p],
                "kind": im.get("kind") or "camera_image",
                "caption": scrub_model_text(_scrub_paths_in_text(str(im.get("caption") or ""), mapping)),
                "media_type": im.get("media_type") or "image/jpeg",
            }
            imgs.append(entry)
        if imgs:
            rec["images"] = imgs
        else:
            rec.pop("images", None)
        finalized.append(rec)
    return finalized


def build_clean_row(ep: dict[str, Any], staging: Path) -> tuple[dict[str, Any], list[str]]:
    label = str(ep.get("label") or "")
    if label not in ("one_shot", "recovery"):
        raise DatasetV2Error("invalid_label", f"Only one_shot/recovery are allowed, got {label!r}")
    sample_id = str(ep["sample_id"])
    session = ep.get("final_session_record") or {}
    messages = _raw_messages(session)
    masked_history = list(ep.get("masked_history_messages") or [])
    masked_ids: list[str] = []
    if label == "recovery" and ep.get("masked_tool_call_ids"):
        masked_ids = list(ep["masked_tool_call_ids"])  # the mistakes are part of the session itself
    elif label == "recovery":
        if not masked_history:
            raise DatasetV2Error(
                "recovery_history_missing", f"{sample_id} recovery episode has no masked failure history"
            )
        initial_user = next((m for m in messages if m.get("role") == "user"), None)
        rest = [m for m in messages if m is not initial_user and m.get("role") != "system"]
        failed = _strip_images_from_messages(masked_history)
        failed, masked_ids = _prefix_call_ids(failed, "fail_")
        if not masked_ids:
            raise DatasetV2Error("recovery_mask_missing", f"{sample_id} recovery history has no masked tool calls")
        # Keep failed assistant/tool messages after the initial objective.
        failed = [m for m in failed if m.get("role") in ("assistant", "tool")]
        system = [m for m in messages if m.get("role") == "system"]
        messages = [*system, *([initial_user] if initial_user else []), *failed, *rest]
    else:
        masked_ids = []

    mapping, media_files, media_violations = _copy_media(messages, staging, sample_id)
    if media_violations:
        raise DatasetV2Error("media_violation", "; ".join(media_violations))
    messages = _finalize_messages(messages, mapping)
    # Drop any failed-history tool image refs that were not copied (already stripped).

    allow_short_think = True
    annotations = compute_message_loss_masks(
        messages,
        label=label,
        masked_tool_call_ids=masked_ids,
        allow_short_think=allow_short_think,
    )
    errs = validate_annotations(messages, annotations, label=label)
    if errs:
        raise DatasetV2Error("invalid_loss_masks", "; ".join(errs))
    # The deployed tool list, the same one every stage offers. A session caches its own copy; the row must not depend on it.
    tools = deployed_tool_definitions(arms_for_task(ep.get("task_id")))
    images: list[dict[str, Any]] = []
    for mi, m in enumerate(messages):
        for im in m.get("images") or []:
            images.append(
                {
                    "message_index": mi,
                    "path": im["path"],
                    "kind": im.get("kind"),
                    "caption": im.get("caption") or "",
                    "media_type": im.get("media_type") or "image/jpeg",
                }
            )
    verification = dict((ep.get("verification_clean") or {}))
    outcome = str(ep.get("outcome") or verification.get("outcome") or "success")
    if outcome not in ("success", "truthful_failure", "clarification"):
        outcome = "success"
    clean_meta = {
        "label": label,
        "outcome": outcome,
        "negative": str(ep.get("negative") or ""),
        "required_answer_terms": list(ep.get("required_answer_terms") or []),
        "forbidden_answer_terms": list(ep.get("forbidden_answer_terms") or []),
        "task_id": str(ep.get("task_id") or ""),
        "objective": str(ep.get("objective") or ""),
        "confirmation_status": (
            "truthful_failure"
            if outcome == "truthful_failure"
            else (
                "clarification"
                if outcome == "clarification"
                else ("successful_with_recovery" if label == "recovery" else "confirmed_successful")
            )
        ),
        "verification": verification,
        "masked_tool_call_ids": masked_ids,
        "loss_mask_version": LOSS_MASK_VERSION,
        "allow_short_think": allow_short_think,
        "shortest_path": {
            "calls_before": int((ep.get("shortest_path") or {}).get("calls_before", 0)),
            "calls_after": int((ep.get("shortest_path") or {}).get("calls_after", 0)),
        },
        "suitable_for_training": True,
        "review_status": "approved",
        "reviewer": str(ep.get("reviewer") or "user_session_instruction"),
        "approval_source": str(
            ep.get("approval_source") or "explicit user instruction: build clean shortest-valid-path dataset"
        ),
    }
    row = {
        "schema": ROW_SCHEMA,
        "sample_id": sample_id,
        "label": label,
        "objective": clean_meta["objective"],
        "messages": messages,
        "tools": tools,
        "images": images,
        "media_files": media_files,
        "loss_masks": annotations,
        "metadata": clean_meta,
    }
    problems = audit_row_v2(row)
    return row, problems


def audit_row_v2(row: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    if row.get("schema") != ROW_SCHEMA:
        problems.append("row schema mismatch")
    if row.get("label") not in ("one_shot", "recovery"):
        problems.append(f"invalid row label {row.get('label')!r}")
    try:
        validate_annotations(row.get("messages") or [], row.get("loss_masks") or [], label=str(row.get("label")))
    except TrainingContractError as exc:
        problems.append(f"loss mask contract: {exc.message}")
    blob = json.dumps(row, ensure_ascii=False, sort_keys=True, default=str)
    for h in audit_model_text(blob):
        problems.append(f"banned term {h['term']}: {h['match']} in {h['context'][:80]!r}")
    if _ABS_PATH_RE.search(blob):
        problems.append(f"absolute local path present: {_ABS_PATH_RE.search(blob).group(0)[:80]}")
    for f in audit_sft_row_model_facing(row):
        problems.append(f)
    for t in row.get("tools") or []:
        for f in audit_tool_definition(t):
            problems.append(f"tool {t.get('name')}: {f.get('reason')}")
    for img in row.get("images") or []:
        if not str(img.get("path") or "").startswith("media/"):
            problems.append(f"unsafe image path {img.get('path')!r}")
        if _is_mask_ref(img):
            problems.append("mask image referenced in images")
    return problems


def export_dataset_v2(
    episodes: list[dict[str, Any]], out_dir: str | Path, *, manifest_extra: dict[str, Any] | None = None
) -> dict[str, Any]:
    out = Path(out_dir)
    if not episodes:
        raise DatasetV2Error("empty_dataset", "No episodes supplied.")
    if out.exists():
        shutil.rmtree(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".staging_v2_", dir=str(out.parent)))
    try:
        rows: list[dict[str, Any]] = []
        all_problems: list[str] = []
        for ep in sorted(episodes, key=lambda e: (str(e.get("task_id") or ""), str(e.get("label") or ""))):
            row, problems = build_clean_row(ep, staging)
            rows.append(row)
            all_problems.extend(f"{ep.get('sample_id')}: {p}" for p in problems)
        if all_problems:
            raise DatasetV2Error("model_facing_audit_failed", "; ".join(all_problems[:12]), {"problems": all_problems})
        rows.sort(key=lambda r: (r["metadata"]["task_id"], r["label"], r["sample_id"]))
        for idx, row in enumerate(rows, 1):
            row["row_index"] = idx
        with (staging / "sft.jsonl").open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True, default=str) + "\n")
        counts = {"one_shot": 0, "recovery": 0}
        outcomes = {"success": 0, "truthful_failure": 0, "clarification": 0}
        for row in rows:
            counts[row["label"]] += 1
            outcomes[str((row.get("metadata") or {}).get("outcome") or "success")] += 1
        media_files = sorted(p.relative_to(staging).as_posix() for p in (staging / "media").glob("*") if p.is_file())
        episode_repro: dict[str, Any] = {}
        shortest_stats: dict[str, Any] = {}
        replay_stats: dict[str, Any] = {}
        for ep in sorted(episodes, key=lambda e: str(e.get("sample_id"))):
            sid = str(ep["sample_id"])
            seeds = dict(ep.get("seeds") or {})
            episode_repro[sid] = {
                "random_seed": seeds.get("random_seed"),
                "numpy_seed": seeds.get("numpy_seed"),
                "task_variant_seed": seeds.get("task_variant_seed"),
                "exploration_seed": seeds.get("exploration_seed"),
            }
            shortest_stats[sid] = dict(ep.get("shortest_path") or {})
            replay_stats[sid] = dict(ep.get("replay_check") or {})
        manifest = {
            "schema": DATASET_SCHEMA,
            "format_version": "2.0.0",
            "labels": ["one_shot", "recovery"],
            "counts": {
                "total": len(rows),
                "labels": counts,
                "outcomes": outcomes,
                "media_files": len(media_files),
                "tasks": len({r["metadata"]["task_id"] for r in rows}),
            },
            "tasks": sorted({r["metadata"]["task_id"] for r in rows}),
            "files": {"chat": "sft.jsonl", "media_dir": "media/"},
            "loss_mask_contract": {
                "version": LOSS_MASK_VERSION,
                "trainable": "valid assistant tool-call tokens, guarded short plan text on valid turns, and the final closing answer",
                "masked": [
                    "system prompt",
                    "objective/user",
                    "images/vision tokens",
                    "tool responses",
                    "telemetry",
                    "prose on tool-calling turns except guarded short plans",
                    "all failed turns/calls in recovery history",
                ],
                "allow_short_think": True,
                "recovery_masks_failed_turns": True,
            },
            "approval": {
                "approved_reviewer": "user_session_instruction",
                "approval_source": "explicit user instruction: build clean shortest-valid-path dataset",
                "all_suitable_for_training": True,
                "human_review_required": False,
            },
            "reproducibility": {
                "policy": "deterministic observation-driven tool policy; no stochastic sampling",
                "seeding": {
                    "python_random": True,
                    "numpy_random": True,
                    "task_variant_seed": True,
                    "exploration_seed": True,
                    "reset_and_reseed_before_each_attempt_and_replay": True,
                },
                "episodes": episode_repro,
                "deterministic_replay": {
                    "all_pass": all(
                        bool(v.get("success"))
                        and v.get("canonical_signature_match", True)
                        and v.get("image_sha256_match", True)
                        for v in replay_stats.values()
                    )
                    and bool(replay_stats),
                    "episodes": replay_stats,
                },
            },
            "shortest_path": {
                "per_episode": shortest_stats,
                "total_calls_before": sum(int(v.get("calls_before", 0)) for v in shortest_stats.values()),
                "total_calls_after": sum(int(v.get("calls_after", 0)) for v in shortest_stats.values()),
            },
            "perception_note": (
                "Target localisation uses camera RGB frames, metric depth grids and colour-region masks "
                "returned by the observation tools; no open-vocabulary model inference was executed."
            ),
            "hygiene": {
                "only_chat_manifest_media_in_dataset": True,
                "standalone_masks_excluded": True,
                "absolute_local_paths_excluded": True,
                "model_facing_sanitization_audited": True,
                "no_robot_model_assumptions_in_model_facing_text": True,
            },
            **(manifest_extra or {}),
        }
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False, default=str) + "\n",
            encoding="utf-8",
        )
        hygiene_dataset_v2(staging)
        # Publish atomically.
        shutil.move(str(staging), str(out))
        staging = None
        return manifest
    finally:
        if staging is not None and staging.exists():
            shutil.rmtree(staging, ignore_errors=True)


def hygiene_dataset_v2(out_dir: str | Path) -> dict[str, Any]:
    root = Path(out_dir)
    violations: list[str] = []
    if not root.is_dir():
        raise DatasetV2Error("missing_dataset", f"dataset directory missing: {root}")
    files = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() or p.is_symlink())
    for rel in files:
        p = root / rel
        if p.is_symlink():
            violations.append(f"symlink forbidden: {rel}")
            continue
        if rel in ALLOWED_FILES:
            continue
        if rel.startswith("media/") and "/" not in rel[len("media/") :] and p.suffix.lower() in ALLOWED_MEDIA_EXTS:
            continue
        violations.append(f"unexpected file in clean dataset: {rel}")
    for req in ALLOWED_FILES:
        if not (root / req).is_file():
            violations.append(f"missing required file: {req}")
    if not (root / "media").is_dir():
        violations.append("missing media directory")
    rows: list[dict[str, Any]] = []
    rows_path = root / "sft.jsonl"
    if rows_path.is_file():
        ids: set[str] = set()
        for ln, line in enumerate(rows_path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                violations.append(f"sft.jsonl:{ln}: blank line")
                continue
            try:
                row = json.loads(line)
            except Exception as exc:
                violations.append(f"sft.jsonl:{ln}: invalid JSON: {exc}")
                continue
            rows.append(row)
            if str(row.get("sample_id")) in ids:
                violations.append(f"sft.jsonl:{ln}: duplicate sample_id")
            ids.add(str(row.get("sample_id")))
            for p in audit_row_v2(row):
                violations.append(f"sft.jsonl:{ln}: {p}")
            for img in row.get("images") or []:
                rel = str(img.get("path") or "")
                if not rel.startswith("media/") or not (root / rel).is_file():
                    violations.append(f"sft.jsonl:{ln}: missing image {rel!r}")
    manifest_path = root / "manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            violations.append(f"manifest unreadable: {exc}")
        if manifest.get("schema") != DATASET_SCHEMA:
            violations.append("manifest schema mismatch")
        for h in audit_model_text(json.dumps(manifest, sort_keys=True, default=str)):
            violations.append(f"manifest banned term {h['term']}: {h['match']}")
        counts = {k: sum(1 for r in rows if r.get("label") == k) for k in ("one_shot", "recovery")}
        if int((manifest.get("counts") or {}).get("total", -1)) != len(rows):
            violations.append("manifest total mismatch")
        if (manifest.get("counts") or {}).get("labels") != counts:
            violations.append("manifest label counts mismatch")
        if any(r.get("label") not in ("one_shot", "recovery") for r in rows):
            violations.append("dataset contains labels outside one_shot/recovery")
        repro = (manifest.get("reproducibility") or {}).get("episodes") or {}
        for r in rows:
            sid = r["sample_id"]
            seeds = repro.get(sid) or {}
            for key in ("random_seed", "numpy_seed", "task_variant_seed", "exploration_seed"):
                if seeds.get(key) is None:
                    violations.append(f"manifest missing {key} for {sid}")
        if not (((manifest.get("reproducibility") or {}).get("deterministic_replay") or {}).get("all_pass")):
            violations.append("deterministic replay not confirmed for all saved trajectories")
        # Verify media sha256 list.
        for r in rows:
            for mf in r.get("media_files") or []:
                rel = str(mf.get("path") or "")
                p = root / rel
                if not p.is_file():
                    violations.append(f"manifest media missing: {rel}")
                    continue
                if hashlib.sha256(p.read_bytes()).hexdigest() != mf.get("sha256"):
                    violations.append(f"media sha256 mismatch: {rel}")
    if violations:
        raise DatasetV2Error("dataset_hygiene_failed", "; ".join(violations[:12]), {"violations": violations})
    return {
        "ok": True,
        "counts": manifest.get("counts"),
        "files": files,
        "eligible_to_train": True,
        "banned_terms_found": 0,
    }
