"""Isolated clean-room dataset exporter with hygiene checks and 1/3 label balance.

Final output contains only:

    manifest.json
    qa_report.json
    sft.jsonl
    grpo.jsonl
    media/<rgb-or-overlay images>

No temp files, debug dumps, depth ``.npy`` arrays, standalone binary masks,
failed/unrecovered episodes or unmasked prompt/tool-response tokens are allowed.
The exporter stages in a temporary directory outside the destination, validates
the staged tree, and only then atomically replaces the dedicated destination.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

from .contracts import (
    LABELS,
    LOSS_MASK_VERSION,
    VALID_LABELS,
    TrainingContractError,
    build_sft_sample,
    normalize_label,
    validate_sft_row,
)
from .rewards import compute_grpo_group_advantages, compute_grpo_rewards

DATASET_FORMAT = "zion_agent.visionpsy2_dataset.v1"
ALLOWED_ROOT_FILES = {"manifest.json", "qa_report.json", "sft.jsonl", "grpo.jsonl"}
ALLOWED_MEDIA_EXTS = {".jpg", ".jpeg", ".png"}
DISALLOWED_NAME_PARTS = (
    ".tmp", "debug", "scratch", "cache", ".log", ".bak", ".npy", ".npz",
    ".db", ".sqlite", "_mask", "mask.", "masks/", "failed",
)
_PATH_KEYS = {
    "saved_path", "overlay_path", "source_image_path", "image_path", "path",
    "linked_path", "depth_path",
}


class DatasetHygieneError(Exception):
    """Raised when a dataset violates the clean-room/loss-mask hygiene rules."""

    def __init__(self, violations: list[str]):
        super().__init__("; ".join(violations[:8]))
        self.violations = list(violations)


class DatasetExportError(Exception):
    """Raised when episodes cannot be exported (unverified/failed/unbalanced)."""

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}


def _is_mask_ref(ref: dict[str, Any]) -> bool:
    kind = str(ref.get("kind") or "").lower()
    path = str(ref.get("path") or "").replace("\\", "/").lower()
    return kind in ("mask", "binary_mask", "mask_png", "standalone_mask") or "/perception/masks/" in path or path.endswith("_mask.png")


def _copy_media(session_messages: list[dict[str, Any]], staging: Path,
                prefix: str, explicit_images: list[dict[str, Any]] | None = None) -> tuple[list[dict[str, Any]], dict[str, str], list[str]]:
    """Copy only RGB camera frames / composited overlays into staging/media."""
    media_dir = staging / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    mapping: dict[str, str] = {}
    copied: list[dict[str, Any]] = []
    violations: list[str] = []
    candidates: list[tuple[str, str, str]] = []
    for img in explicit_images or []:
        candidates.append((str(img.get("path") or ""), str(img.get("kind") or "image"),
                           str(img.get("caption") or "")))
    for msg in session_messages:
        for ref in msg.get("images") or []:
            if isinstance(ref, dict):
                candidates.append((str(ref.get("path") or ""), str(ref.get("kind") or "image"),
                                   str(ref.get("caption") or "")))
    # Also collect llm_images referenced inside JSON tool responses.
    for msg in session_messages:
        if msg.get("role") != "tool":
            continue
        try:
            payload = json.loads(str(msg.get("content") or "{}"))
        except Exception:
            continue
        data = payload.get("data") if isinstance(payload, dict) else None
        if isinstance(data, dict):
            for ref in data.get("llm_images") or []:
                if isinstance(ref, dict):
                    candidates.append((str(ref.get("path") or ""), str(ref.get("kind") or "image"),
                                       str(ref.get("caption") or "")))
            for key, kind in (("saved_path", "camera_image"), ("source_image_path", "camera_image"),
                              ("overlay_path", "segmentation_overlay")):
                if data.get(key):
                    candidates.append((str(data[key]), kind, ""))
    seen: set[str] = set()
    for src, kind, caption in candidates:
        if not src or src in seen:
            continue
        if _is_mask_ref({"path": src, "kind": kind}):
            violations.append(f"standalone mask image referenced: {src}")
            continue
        p = Path(src)
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        if ext not in ALLOWED_MEDIA_EXTS:
            violations.append(f"unsupported media extension for {p.name}")
            continue
        seen.add(src)
        idx = len(mapping) + 1
        dest_name = f"{prefix}_{idx:03d}{ext}"
        dest = media_dir / dest_name
        shutil.copy2(p, dest)
        rel = f"media/{dest_name}"
        mapping[src] = rel
        digest = hashlib.sha256(dest.read_bytes()).hexdigest()
        copied.append({"path": rel, "kind": kind, "caption": caption[:300],
                       "sha256": digest, "source_menu": "copied_isolated"})
    return copied, mapping, violations


def _rewrite_payload(obj: Any, mapping: dict[str, str]) -> Any:
    """Rewrite media paths to relative dataset paths and drop raw debug/npy paths."""
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for key, val in obj.items():
            if key == "npy_path":
                continue
            if key in ("image_base64", "data") and isinstance(val, str) and len(val) > 512:
                continue
            if key == "llm_images" and isinstance(val, list):
                refs = []
                for ref in val:
                    if not isinstance(ref, dict):
                        continue
                    p = str(ref.get("path") or "")
                    if _is_mask_ref(ref) or p not in mapping:
                        continue
                    refs.append({**{k: ref[k] for k in ("kind", "caption") if k in ref},
                                 "path": mapping[p]})
                if refs:
                    out[key] = refs
                continue
            if key in _PATH_KEYS and isinstance(val, str):
                if val in mapping:
                    out[key] = mapping[val]
                elif val.startswith(("/", "\\")) or "\\" in val or val.startswith("~"):
                    continue
                else:
                    out[key] = val
                continue
            out[key] = _rewrite_payload(val, mapping)
        return out
    if isinstance(obj, list):
        return [_rewrite_payload(v, mapping) for v in obj]
    return obj


_ABS_PATH_RE = re.compile(r"(?:/tmp|/home|/content|/var/folders)/[^\s\"'\\,;)\]]+")


def scrub_text_paths(text: str, mapping: dict[str, str] | None = None) -> str:
    """Replace isolated-source absolute paths with relative media refs / redacted paths."""
    out = str(text)
    for src, rel in sorted((mapping or {}).items(), key=lambda kv: -len(kv[0])):
        if src and src in out:
            out = out.replace(src, rel)
    out = _ABS_PATH_RE.sub("<redacted_path>", out)
    return out


def scrub_obj_paths(obj: Any, mapping: dict[str, str] | None = None) -> Any:
    if isinstance(obj, str):
        return scrub_text_paths(obj, mapping)
    if isinstance(obj, list):
        return [scrub_obj_paths(v, mapping) for v in obj]
    if isinstance(obj, dict):
        return {k: scrub_obj_paths(v, mapping) for k, v in obj.items()}
    return obj


def _sanitize_messages(messages: list[dict[str, Any]], mapping: dict[str, str]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in messages:
        msg = dict(m)
        if isinstance(msg.get("content"), str):
            msg["content"] = scrub_text_paths(msg["content"], mapping)
        if msg.get("role") == "tool" and isinstance(msg.get("content"), str):
            try:
                payload = json.loads(msg["content"])
                msg["content"] = json.dumps(_rewrite_payload(payload, mapping), ensure_ascii=False, default=str)
                msg["content"] = scrub_text_paths(msg["content"], mapping)
            except Exception:
                msg["content"] = scrub_text_paths(msg["content"], mapping)
        if msg.get("tool_calls"):
            msg["tool_calls"] = [
                {**c, "arguments": scrub_obj_paths(c.get("arguments") or {}, mapping)}
                for c in msg["tool_calls"] if isinstance(c, dict)
            ]
        imgs = []
        for ref in msg.get("images") or []:
            if not isinstance(ref, dict):
                continue
            p = str(ref.get("path") or "")
            if _is_mask_ref(ref) or p not in mapping:
                continue
            entry = {k: ref[k] for k in ("kind", "caption", "media_type") if k in ref} | {"path": mapping[p]}
            if "caption" in entry:
                entry["caption"] = scrub_text_paths(str(entry["caption"]), mapping)
            imgs.append(entry)
        if imgs:
            msg["images"] = imgs
        else:
            msg.pop("images", None)
        out.append(msg)
    return out


def _build_episode_sample(ep: dict[str, Any], staging: Path, *, allow_short_think: bool) -> tuple[dict[str, Any], list[str], list[dict[str, Any]]]:
    label = normalize_label(ep.get("label"))
    verification = dict(ep.get("verification") or {})
    if not (verification.get("verified") and str(verification.get("outcome")).lower() == "success"):
        raise DatasetExportError(
            "unverified_or_failed_episode",
            f"Episode {ep.get('episode_id')} is not an independently verified success; failed episodes are excluded.",
            {"episode_id": ep.get("episode_id"), "verification": verification},
        )
    session = dict(ep.get("session_record") or {})
    session["messages"] = session.get("messages") or []
    session["session_id"] = session.get("session_id") or ep.get("episode_id")
    masked = list(ep.get("masked_tool_call_ids") or [])
    if label == "recovery" and not masked:
        raise DatasetExportError(
            "recovery_mask_missing",
            f"Recovery episode {ep.get('episode_id')} must identify masked bad tool call ids.",
        )
    if label != "recovery" and masked:
        raise DatasetExportError(
            "unexpected_mask", f"Non-recovery episode {ep.get('episode_id')} has masked tool calls.")
    scenario = dict(ep.get("scenario") or {})
    scenario.setdefault("task_id", ep.get("task_id") or ep.get("scene_id") or ep.get("episode_id"))
    scenario.setdefault("scene_id", ep.get("scene_id") or "")
    scenario.setdefault("skills", list(ep.get("skills") or []))
    sample = build_sft_sample(
        session, label=label, verification=verification, scenario=scenario,
        skills=list(ep.get("skills") or scenario.get("skills") or []),
        masked_tool_call_ids=masked, allow_short_think=allow_short_think,
        diagnosis=str(ep.get("diagnosis") or ""),
        extra_metadata={
            "episode_id": ep.get("episode_id"),
            "scene": ep.get("scene_id") or "",
            "registered_scene": ep.get("scene_id") or "",
            "cause": ep.get("cause") or ("environment_perturbation" if label == "autocorrected" else
                                         ("bad_initial_tool_call" if label == "recovery" else "none")),
            "multiview_verified": bool(ep.get("multiview_verified", False)),
            "grip_force_policy": ep.get("grip_force_policy") or {},
            "thinking_guard": ep.get("thinking_guard") or {},
            "target_fields_used_for_generation_only": bool(ep.get("oracle_scripted_generation", True)),
            "source_record_free_of_ground_truth": True,
        },
    )
    # Note: build_sft_sample sets suitable_for_training False by default; explicit
    # approval is passed by the generator/exporter caller in metadata below.
    sample["sample_id"] = str(ep.get("episode_id") or sample["sample_id"])
    images, mapping, media_violations = _copy_media(session["messages"], staging,
                                                    prefix=sample["sample_id"],
                                                    explicit_images=ep.get("images") or [])
    sample["messages"] = _sanitize_messages(sample["messages"], mapping)
    sample["images"] = [
        {**img, "path": mapping.get(img["path"], img["path"]),
         "caption": scrub_text_paths(str(img.get("caption") or ""), mapping)}
        for img in sample["images"] if img["path"] in mapping
    ]
    if mapping:
        sample["media_files"] = images
    else:
        sample["media_files"] = []
    # Finalize approval metadata from episode.
    meta = sample["metadata"]
    meta["suitable_for_training"] = bool(ep.get("suitable_for_training", False))
    meta["review_status"] = str(ep.get("review_status", "unreviewed"))
    meta["reviewer"] = str(ep.get("reviewer", ""))
    meta["approval_source"] = str(ep.get("approval_source", ""))
    meta["quality_labels"] = sorted(set(meta.get("quality_labels", []) + list(ep.get("extra_labels") or [])))
    return sample, media_violations, images


def _build_grpo_groups(episodes: list[dict[str, Any]], samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_id = {str(s.get("sample_id")): s for s in samples}
    groups: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    for ep in episodes:
        sid = str(ep.get("episode_id") or "")
        sample = by_id.get(sid)
        if sample is None:
            raise DatasetExportError("sample_missing", f"No built sample for episode {sid!r}.")
        key = str(ep.get("scene_id") or sample["metadata"].get("scene_id") or "scene")
        groups.setdefault(key, []).append((ep, sample))
    out: list[dict[str, Any]] = []
    for scene_id, items in sorted(groups.items()):
        first_sample = items[0][1]
        first_ep = items[0][0]
        session = first_ep.get("session_record") or {}
        # Use the sanitized sample messages (paths already scrubbed) for the prompt.
        system_prompt = next((str(m.get("content") or "") for m in first_sample.get("messages") or []
                              if m.get("role") == "system"), "") or (
            session.get("system_prompt") or (session.get("system_prompts") or [""])[-1])
        first_user_msg = next((m for m in first_sample.get("messages") or []
                               if m.get("role") == "user"), None)
        user_msg = str((first_user_msg or {}).get("content") or f"Objective: {session.get('objective', '')}")
        system_prompt = scrub_text_paths(system_prompt)
        user_msg = scrub_text_paths(user_msg)
        # The GRPO prompt must match the exact initial production prompt for the
        # group: only images actually attached to that initial user message. Do
        # NOT leak later tool-result/final/correction images from the episodes.
        prompt_images: list[str] = []
        for img in (first_user_msg or {}).get("images") or []:
            if isinstance(img, dict):
                p = str(img.get("path") or "")
                if p and p not in prompt_images:
                    prompt_images.append(p)
        rollouts = []
        for ep, sample in items:
            session = ep.get("session_record") or {}
            ver = ep.get("verification") or {}
            telemetry = ep.get("force_telemetry") or {}
            thinking = ep.get("thinking_text") or " ".join(
                str(m.get("content") or "") for m in sample["messages"] if m.get("role") == "assistant"
                and not m.get("tool_calls")).strip()
            reward = compute_grpo_rewards(
                tool_trace=session.get("tool_calls") or [],
                verification=ver, telemetry=telemetry, thinking_text=thinking,
                label=sample["metadata"].get("label"),
            )
            rollouts.append({
                "rollout_id": sample["sample_id"],
                "interaction_trajectory_id": sample["source_session_id"] or sample["sample_id"],
                "robot_action_trajectory_id": ep.get("robot_action_trajectory_id"),
                "classification": "successful_with_recovery" if sample["metadata"].get("label") == "recovery" else "success",
                "label": sample["metadata"].get("label"),
                "rewards": {**reward["rewards"], "total": reward["total"]},
                "reward_details": reward["details"],
                "verification_evidence": {
                    "verified": bool(ver.get("verified")),
                    "outcome": ver.get("outcome"),
                    "checks": ver.get("checks") or [],
                },
            })
        rollouts = compute_grpo_group_advantages(rollouts)
        # Re-attach total inside rewards for schema compatibility.
        for r in rollouts:
            r["rewards"]["total"] = round(float(r.get("total") if "total" in r else r["rewards"]["total"]), 4)
        out.append({
            "schema": "zion_agent.visionpsy2_grpo_group.v1",
            "group_id": f"grpo_{scene_id}",
            "task_id": first_sample["metadata"].get("task_id") or scene_id,
            "scene_id": scene_id,
            "prompt": {
                "system_prompt": system_prompt,
                "user_message": user_msg,
                "images": prompt_images,
                "tools": first_sample.get("tools") or [],
            },
            "rollouts": rollouts,
            "reward_config": {
                "schema": "zion_agent.grpo_rewards.v1",
                "components": ["tool_schema_validity", "task_success", "independent_verification",
                               "safety", "concise_thinking", "recovery_adaptation",
                               "multiview_verification"],
                "note": "Independent MuJoCo verification + safety/telemetry; never model self-claims. Prompts/goals/tool responses are never targets.",
            },
            "metadata": {"label_counts": _label_counts(items, sample_key=True)},
        })
    return out


def _label_counts(items: list[Any], *, sample_key: bool = False) -> dict[str, int]:
    counts = {k: 0 for k in LABELS}
    for item in items:
        if sample_key:
            _, sample = item
            lab = sample["metadata"]["label"]
        elif isinstance(item, dict) and "label" in item:
            lab = normalize_label(item["label"])
        elif isinstance(item, dict) and "metadata" in item:
            lab = sample_label(item)
        else:
            lab = normalize_label(str(item))
        counts[lab] = counts.get(lab, 0) + 1
    return counts


def sample_label(sample: dict[str, Any]) -> str:
    return normalize_label((sample.get("metadata") or {}).get("label"))


def _validate_media_image(path: Path) -> list[str]:
    errs: list[str] = []
    try:
        from PIL import Image
        import numpy as np
    except Exception:
        return errs
    try:
        im = Image.open(path)
        if im.mode in ("1", "L", "LA"):
            # A grayscale image that is essentially binary (mask-like) is forbidden.
            arr = np.asarray(im.convert("L"))
            uniq = np.unique(arr)
            if im.mode in ("1",) or (len(uniq) <= 4 and set(uniq.tolist()) <= {0, 255, 0, 1}):
                errs.append(f"standalone binary/grayscale mask image: {path.name}")
            return errs
        rgb = np.asarray(im.convert("RGB"))
        if rgb.size:
            # Perfect grayscale with only two levels is mask-like.
            gray = (np.abs(rgb[..., 0].astype(int) - rgb[..., 1].astype(int)).max() == 0
                    and np.abs(rgb[..., 1].astype(int) - rgb[..., 2].astype(int)).max() == 0)
            if gray:
                uniq = np.unique(rgb[..., 0])
                if len(uniq) <= 3 and set(uniq.tolist()) <= {0, 1, 255}:
                    errs.append(f"standalone binary mask image (RGB gray): {path.name}")
    except Exception as exc:
        errs.append(f"unreadable image {path.name}: {exc}")
    return errs


def hygiene_check_dataset(out_dir: str | Path, *, require_balanced: bool = True,
                          require_approved: bool = False) -> dict[str, Any]:
    """Validate every strict clean-room, schema, mask and label-balance invariant.

    Raises:
        DatasetHygieneError: on any violation (file, format, mask, failed
            episode, unmasked prompt/tool-response token, imbalance, missing media).
    """
    root = Path(out_dir)
    violations: list[str] = []
    if not root.is_dir():
        raise DatasetHygieneError([f"output directory does not exist: {root}"])
    files = sorted(p for p in root.rglob("*") if p.is_file() or p.is_symlink())
    for p in files:
        rel = p.relative_to(root).as_posix()
        low = rel.lower()
        name = p.name.lower()
        if p.is_symlink():
            violations.append(f"symlink forbidden: {rel}")
            continue
        if any(part in low for part in DISALLOWED_NAME_PARTS):
            violations.append(f"disallowed/trash file present: {rel}")
        if rel in ALLOWED_ROOT_FILES:
            continue
        if rel.startswith("media/") and p.suffix.lower() in ALLOWED_MEDIA_EXTS and "/" not in rel[len("media/"):]:
            violations.extend(_validate_media_image(p))
            continue
        violations.append(f"unexpected file outside allowed dataset layout: {rel}")
    for required in ALLOWED_ROOT_FILES:
        if not (root / required).is_file():
            violations.append(f"missing required file: {required}")
    sft_rows: list[dict[str, Any]] = []
    if (root / "sft.jsonl").is_file():
        for ln, line in enumerate((root / "sft.jsonl").read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                violations.append(f"sft.jsonl:{ln}: empty line")
                continue
            try:
                row = json.loads(line)
            except Exception as exc:
                violations.append(f"sft.jsonl:{ln}: invalid JSON ({exc})")
                continue
            sft_rows.append(row)
            for err in validate_sft_row(row):
                violations.append(f"sft.jsonl:{ln}: {err}")
            meta = row.get("metadata") or {}
            if require_approved and not meta.get("suitable_for_training"):
                violations.append(f"sft.jsonl:{ln}: sample not approved for training")
            for img in row.get("images") or []:
                rel = str(img.get("path") or "")
                if not rel.startswith("media/") or not (root / rel).is_file():
                    violations.append(f"sft.jsonl:{ln}: missing/unsafe media ref {rel!r}")
                if _is_mask_ref(img):
                    violations.append(f"sft.jsonl:{ln}: mask image ref forbidden")
            # Fail if raw session/debug dumps or failures are embedded in metadata.
            if str(meta.get("confirmation_status")) not in ("confirmed_successful", "successful_with_recovery"):
                violations.append(f"sft.jsonl:{ln}: failed/inconclusive episode in final set")
            # No isolated-source absolute temp paths or privileged tokens in model-facing text.
            msg_blob = json.dumps(row.get("messages") or [], default=str)
            for forbidden in ("/tmp/", "/home/", "/content/", "/var/folders/", "ground_truth",
                              "privileged_diagnostics", "qpos", "qvel"):
                if forbidden in msg_blob:
                    violations.append(f"sft.jsonl:{ln}: forbidden token/path in messages: {forbidden}")
            for img in row.get("images") or []:
                cap = str(img.get("caption") or "")
                if any(tok in cap for tok in ("/tmp/", "/home/", "/content/", "/var/folders/")):
                    violations.append(f"sft.jsonl:{ln}: absolute source path in image caption")
            # Strict: no assistant text trained unless guarded short think allowed.
            for ann in row.get("loss_masks") or []:
                if ann.get("role") != "assistant" and ann.get("train"):
                    violations.append(f"sft.jsonl:{ln}: non-assistant message marked trainable")
                for seg in ann.get("loss_segments") or []:
                    if int(seg.get("mask", 0)) == 1 and seg.get("kind") not in ("tool_call", "short_think"):
                        violations.append(f"sft.jsonl:{ln}: non-tool-call segment mask=1")
    counts = {k: 0 for k in LABELS}
    ids: set[str] = set()
    for row in sft_rows:
        try:
            lab = normalize_label((row.get("metadata") or {}).get("label"))
        except TrainingContractError:
            continue
        counts[lab] = counts.get(lab, 0) + 1
        sid = str(row.get("sample_id"))
        if sid in ids:
            violations.append(f"duplicate sample_id: {sid}")
        ids.add(sid)
    total = len(sft_rows)
    if total == 0:
        violations.append("SFT dataset is empty")
    if require_balanced and total > 0:
        if len({counts[k] for k in LABELS}) != 1:
            violations.append(f"labels are not exactly balanced 1/3 each: {counts}")
        if total % 3 != 0:
            violations.append(f"total rows {total} not divisible by 3")
    # GRPO groups validation.
    grpo_groups = 0
    if (root / "grpo.jsonl").is_file():
        for ln, line in enumerate((root / "grpo.jsonl").read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                violations.append(f"grpo.jsonl:{ln}: empty line")
                continue
            try:
                grp = json.loads(line)
            except Exception as exc:
                violations.append(f"grpo.jsonl:{ln}: invalid JSON ({exc})")
                continue
            grpo_groups += 1
            if grp.get("schema") != "zion_agent.visionpsy2_grpo_group.v1":
                violations.append(f"grpo.jsonl:{ln}: wrong schema")
            if not grp.get("rollouts"):
                violations.append(f"grpo.jsonl:{ln}: empty rollout group")
            for ro in grp.get("rollouts") or []:
                ver = (ro.get("verification_evidence") or {})
                if not (ver.get("verified") and str(ver.get("outcome")).lower() == "success"):
                    violations.append(f"grpo.jsonl:{ln}: rollout not independently verified success")
                rw = ro.get("rewards") or {}
                for k, v in rw.items():
                    if not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                        violations.append(f"grpo.jsonl:{ln}: non-finite reward {k}")
    manifest: dict[str, Any] = {}
    if (root / "manifest.json").is_file():
        try:
            manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
            if manifest.get("schema") != DATASET_FORMAT:
                violations.append("manifest wrong schema")
            if int((manifest.get("counts") or {}).get("total", -1)) != total:
                violations.append("manifest total does not match sft.jsonl")
            if (manifest.get("counts") or {}).get("labels") != counts:
                violations.append("manifest label counts do not match sft.jsonl")
        except Exception as exc:
            violations.append(f"manifest unreadable: {exc}")
    if violations:
        raise DatasetHygieneError(violations)
    report = {
        "ok": True,
        "checked_at": time.time(),
        "counts": {"total": total, "labels": counts, "grpo_groups": grpo_groups,
                   "media_files": len(list((root / "media").glob('*'))) if (root / "media").is_dir() else 0},
        "balanced": len({counts[k] for k in LABELS}) == 1,
        "files": sorted(p.relative_to(root).as_posix() for p in files),
        "strict_checks": [
            "only allowed dataset files/media present",
            "no .tmp/debug/cache/npy/db files",
            "no standalone binary/grayscale masks",
            "all episodes independently verified success",
            "loss_mask=1 only on assistant tool calls (or guarded short think)",
            "recovery bad calls masked out of loss",
            "no absolute temp/source paths in messages/captions",
            "labels balanced 1/3 each",
            "rewards finite and verification-backed",
        ],
    }
    return report


def export_clean_dataset(episodes: list[dict[str, Any]], out_dir: str | Path, *,
                         allow_short_think: bool = False,
                         require_balanced: bool = True,
                         approve_reviewer: str | None = None,
                         approval_source: str = "",
                         extra_manifest: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build, validate and atomically publish the isolated dataset.

    Args:
        episodes: List of episode dicts (session_record, label, verification,
            scene_id, task_id, skills, masked_tool_call_ids, ...).
        out_dir: Dedicated isolated output directory (replaced atomically).
        allow_short_think: Optional guarded short ``Thinking:`` training.
        require_balanced: Enforce exact equal label counts (1/3 each).
        approve_reviewer: Explicit approval identity; when given, verified rows
            are marked suitable_for_training=True / review_status=approved.
        extra_manifest: Optional extra manifest fields (scene coverage etc.).

    Returns:
        Manifest dict (also written to ``manifest.json``).
    """
    out = Path(out_dir)
    if out.resolve() == Path("/") or out.resolve() == Path.cwd().resolve():
        raise DatasetExportError("unsafe_out_dir", f"Refusing to replace unsafe output directory {out}.")
    if not episodes:
        raise DatasetExportError("empty_dataset", "No episodes supplied.")
    normalized_eps: list[dict[str, Any]] = []
    for ep in episodes:
        item = dict(ep)
        item["label"] = normalize_label(item.get("label"))
        ver = dict(item.get("verification") or {})
        if not (ver.get("verified") and str(ver.get("outcome")).lower() == "success"):
            raise DatasetExportError(
                "failed_episode_excluded",
                f"Episode {item.get('episode_id')} is failed/unverified and cannot enter the final set.",
            )
        if approve_reviewer:
            item["suitable_for_training"] = True
            item["review_status"] = "approved"
            item["reviewer"] = str(approve_reviewer)
            item["approval_source"] = approval_source or "explicit_reviewer"
        else:
            # AGENTS rule 24: training eligibility requires explicit reviewer approval;
            # episode-level flags cannot self-approve export.
            item["suitable_for_training"] = False
            item["review_status"] = "unreviewed"
            item["reviewer"] = ""
            item["approval_source"] = ""
        normalized_eps.append(item)
    label_counts = {k: 0 for k in LABELS}
    for ep in normalized_eps:
        label_counts[ep["label"]] += 1
    if require_balanced and len(set(label_counts.values())) != 1:
        raise DatasetExportError(
            "unbalanced_labels",
            f"Label counts must be exactly balanced 1/3 each; got {label_counts}.",
            {"labels": label_counts},
        )
    parent = out.parent
    parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix="zion_agent_export_", dir=str(parent)))
    try:
        samples: list[dict[str, Any]] = []
        media_violations: list[str] = []
        for i, ep in enumerate(normalized_eps):
            sample, mv, _ = _build_episode_sample(ep, staging, allow_short_think=allow_short_think)
            samples.append(sample)
            media_violations.extend(mv)
        if media_violations:
            raise DatasetHygieneError(media_violations)
        # Assign stable ids and sort by label/scene for reproducibility.
        samples.sort(key=lambda s: (s["metadata"]["label"], s["metadata"].get("scene_id", ""), s["sample_id"]))
        for idx, s in enumerate(samples, 1):
            s["row_index"] = idx
        sft_path = staging / "sft.jsonl"
        with sft_path.open("w", encoding="utf-8") as fh:
            for s in samples:
                fh.write(json.dumps(s, ensure_ascii=False, default=str) + "\n")
        groups = _build_grpo_groups(normalized_eps, samples)
        with (staging / "grpo.jsonl").open("w", encoding="utf-8") as fh:
            for g in groups:
                fh.write(json.dumps(g, ensure_ascii=False, default=str) + "\n")
        scenes = sorted({str(ep.get("scene_id") or "") for ep in normalized_eps if ep.get("scene_id")})
        manifest = {
            "schema": DATASET_FORMAT,
            "format_version": "1.0.0",
            "generated_at": time.time(),
            "loss_mask_version": LOSS_MASK_VERSION,
            "target_model": "qvac/VisionPsy2-850M",
            "counts": {
                "total": len(samples),
                "labels": {k: sum(1 for s in samples if s["metadata"]["label"] == k) for k in LABELS},
                "grpo_groups": len(groups),
                "media_files": len(list((staging / "media").glob("*"))) if (staging / "media").is_dir() else 0,
                "scenes": len(scenes),
            },
            "scenes": scenes,
            "label_policy": {
                "labels": list(LABELS),
                "balance_target": "exact 1/3 each",
                "balance_achieved": len({sum(1 for s in samples if s["metadata"]["label"] == k) for k in LABELS}) == 1,
                "priority": "one_shot coverage first, autocorrected matched, recovery backfilled",
                "failed_episodes_excluded": True,
            },
            "loss_mask_contract": {
                "version": LOSS_MASK_VERSION,
                "trainable": "valid assistant tool-call tokens only (+ optional guarded short think when configured)",
                "masked": ["system prompt", "goal/user", "images/vision tokens", "tool responses",
                           "telemetry", "bad initial tool calls in recovery episodes"],
                "allow_short_think": bool(allow_short_think),
                "recovery_masks_bad_calls": True,
            },
            "cleanroom": {
                "isolated_output_dir": str(out),
                "no_tmp": True, "no_failed_unrecovered": True, "no_standalone_masks": True,
                "no_raw_debug_dumps": True, "no_depth_npy": True,
                "media": "copied RGB camera frames / composited overlays only",
            },
            "approval": {
                "approved_reviewer": approve_reviewer,
                "approval_source": approval_source,
                "all_suitable_for_training": all(bool(s["metadata"].get("suitable_for_training")) for s in samples),
                "human_review_required": not bool(approve_reviewer),
            },
            "grpo": {
                "reward_components": ["tool_schema_validity", "task_success", "independent_verification",
                                      "safety", "concise_thinking", "recovery_adaptation",
                                      "multiview_verification"],
                "verification": "independent MuJoCo verifier after attempt; ground truth never in model context",
            },
            "files": {"sft": "sft.jsonl", "grpo": "grpo.jsonl", "media_dir": "media/"},
            **(extra_manifest or {}),
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
        # Placeholder qa_report to satisfy required-file check before full check; overwritten after.
        (staging / "qa_report.json").write_text(json.dumps({"ok": False, "pending": True}), encoding="utf-8")
        report = hygiene_check_dataset(staging, require_balanced=require_balanced,
                                       require_approved=bool(approve_reviewer))
        report["approval"] = manifest["approval"]
        report["counts"] = manifest["counts"]
        (staging / "qa_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        # Validate again with final QA report in place.
        hygiene_check_dataset(staging, require_balanced=require_balanced,
                              require_approved=bool(approve_reviewer))
        # Publish atomically: replace dedicated destination only after success.
        if out.exists():
            shutil.rmtree(out)
        shutil.move(str(staging), str(out))
        staging = None
        return manifest
    finally:
        if staging is not None and staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
