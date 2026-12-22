"""SFT data formatting for Qwen 3.5: compact prompts, tool outputs, decision points.

Instead of training on 100k-token full demonstrations with all 76 tool schemas,
this module produces compact, reusable *decision-point* samples:

* the system prompt and tool schemas are compacted to the relevant tools;
* verbose tool responses (depth grids, image paths, RLE masks) are reduced to
  structured summaries while preserving scalar observations and errors;
* each assistant tool-calling turn becomes a separate context -> plan/tool-call
  training example (learning reusable tool-use decisions, not long action
  memorization);
* prompt variations (EN/pt-BR, structures) replace only the objective wording;
* synthetic physical-reasoning rows become auxiliary answer-target samples.

All samples keep the strict contract: only the assistant target (tool-call XML
blocks + guarded short plan text, or explicit auxiliary answer content) is
trainable; system/user/observations/tool responses/final prose are masked.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from .contracts import ALLOWED_THINK_MAX_CHARS, is_guarded_short_think
from .physical_reasoning import PHYSICAL_SYSTEM_PROMPT, PHYSICAL_SCHEMA
from .prompt_variation import PromptVariant, PromptVariationStore, apply_prompt_variation
from .qwen35_chat import select_relevant_tools

SFT_SAMPLE_SCHEMA = "zion_agent.qwen35_sft_sample.v1"

COMPACT_ROBOTICS_SYSTEM_PROMPT = (
    "You are the reasoning agent of a robotics harness. You control the selected robot ONLY "
    "through the provided tools; never invent object positions, sizes, forces or success. "
    "Inspect get_robot_capabilities and get_robot_state first and adapt to the reported joints, "
    "limits, gripper curve, TCP frame/axes, workspace and force source. Observe with cameras, "
    "depth, perception and telemetry; localize and measure the target; plan geometry and check "
    "IK/collision before moving; use bounded force feedback when grasping; verify from fresh "
    "evidence before finishing and recover/replan after failures. Keep a short Plan: note on "
    "tool-calling turns. Reply with tool calls in the provided XML format only when acting; "
    "do not claim verification without fresh evidence."
)

_DROP_KEYS = {
    "llm_images", "saved_path", "source_image_path", "overlay_path", "npy_path",
    "image_base64", "mask_rle", "mask", "binary_mask", "raw", "debug",
    "media_files", "source_menu", "base64_length", "data_omitted",
}


def _compact_value(value: Any, *, max_str: int = 180, max_list: int = 8, depth: int = 0) -> Any:
    if depth > 6:
        return "<depth>"
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if str(k) in _DROP_KEYS:
                if k == "depth_grid" and isinstance(v, dict):
                    out[k] = {"rows": v.get("rows"), "cols": v.get("cols"), "values": "<omitted>"}
                continue
            if k == "depth_grid" and isinstance(v, dict):
                out[k] = {"rows": v.get("rows"), "cols": v.get("cols"), "values": "<omitted>"}
                continue
            if k in ("intrinsics", "camera_pose") and isinstance(v, dict):
                # Keep compact camera geometry (needed for spatial reasoning) but bound it.
                out[k] = _compact_value(v, max_str=max_str, max_list=max_list, depth=depth + 1)
                continue
            out[k] = _compact_value(v, max_str=max_str, max_list=max_list, depth=depth + 1)
        return out
    if isinstance(value, list):
        if len(value) > max_list:
            return [_compact_value(v, max_str=max_str, max_list=max_list, depth=depth + 1)
                    for v in value[: max_list // 2]] + [
                f"<{len(value) - max_list} more items omitted>"] + [
                _compact_value(v, max_str=max_str, max_list=max_list, depth=depth + 1)
                for v in value[-(max_list // 2):]]
        return [_compact_value(v, max_str=max_str, max_list=max_list, depth=depth + 1) for v in value]
    if isinstance(value, str):
        if len(value) > max_str:
            return value[: max(0, max_str - 3)].rstrip() + "..."
        return value
    return value


def compact_tool_result(content: Any, *, max_chars: int = 450) -> str:
    """Compress a tool response JSON while preserving key observations/errors."""
    if not isinstance(content, str):
        content = str(content)
    try:
        parsed = json.loads(content)
    except Exception:
        return content if len(content) <= max_chars else content[: max_chars - 3].rstrip() + "..."
    compact = _compact_value(parsed)
    text = json.dumps(compact, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    if len(text) <= max_chars:
        return text
    # Progressive truncation: keep ok/error/tool and scalar data keys first.
    if isinstance(compact, dict):
        small: dict[str, Any] = {}
        for k in ("ok", "tool", "error", "message", "state"):
            if k in compact:
                small[k] = compact[k]
        data = compact.get("data")
        if isinstance(data, dict):
            keep: dict[str, Any] = {}
            for k, v in data.items():
                if isinstance(v, (int, float, bool, type(None))) or (isinstance(v, str) and len(v) <= 120):
                    keep[k] = v
            small["data"] = keep
        text = json.dumps(small, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return text if len(text) <= max_chars else text[: max_chars - 3].rstrip() + "..."


def compact_user_message(content: str, *, max_chars: int = 1200) -> str:
    """Keep the objective and a compact environment snapshot, dropping verbosity."""
    text = str(content)
    marker = "Environment snapshot (JSON):"
    if marker in text:
        head, tail = text.split(marker, 1)
        try:
            env = json.loads(tail.strip())
            compact_env = _compact_value(env, max_str=160, max_list=10)
            # Keep robot/capability/workspace/end-effector/force info; drop bulky camera lists.
            if isinstance(compact_env, dict):
                compact_env.pop("cameras", None)
            tail_text = json.dumps(compact_env, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
            out = f"{head.strip()}\n\n{marker}\n{tail_text}"
        except Exception:
            out = f"{head.strip()}\n\n{marker}\n{tail.strip()[:1200]}"
    else:
        out = text
    if len(out) > max_chars:
        out = out[: max_chars - 3].rstrip() + "..."
    return out


def _collect_image_refs(row: dict[str, Any], message_indices: set[int],
                        base_dir: str | Path | None = None, max_images: int = 2) -> tuple[dict[int, list[Any]], list[dict[str, Any]]]:
    """Load optional PIL images for selected messages and keep compact refs."""
    from PIL import Image

    by_msg: dict[int, list[Any]] = {}
    refs: list[dict[str, Any]] = []
    root = Path(base_dir) if base_dir is not None else None
    candidates: list[tuple[int, dict[str, Any]]] = []
    for img in row.get("images") or []:
        if isinstance(img, dict):
            mi = int(img.get("message_index", -1))
            if mi in message_indices:
                candidates.append((mi, img))
    # Also collect images attached directly to messages.
    for mi, m in enumerate(row.get("messages") or []):
        if mi not in message_indices:
            continue
        for img in m.get("images") or []:
            if isinstance(img, dict):
                candidates.append((mi, img))
    # Prefer the most recent images.
    candidates = candidates[-max(1, int(max_images)):]
    for mi, ref in candidates:
        raw_path = str(ref.get("path") or "")
        if not raw_path:
            continue
        p = Path(raw_path)
        if not p.is_absolute() and root is not None:
            p = root / p
        if not p.is_file():
            continue
        try:
            im = Image.open(str(p)).convert("RGB")
        except Exception:
            continue
        by_msg.setdefault(mi, []).append(im)
        refs.append({
            "message_index": mi, "path": str(ref.get("path") or p.name),
            "kind": ref.get("kind") or "camera_image",
            "caption": str(ref.get("caption") or "")[:160],
        })
    return by_msg, refs


def _used_tools(messages: Iterable[dict[str, Any]]) -> list[str]:
    out: list[str] = []
    for m in messages:
        for c in m.get("tool_calls") or []:
            if isinstance(c, dict) and c.get("name") and str(c["name"]) not in out:
                out.append(str(c["name"]))
    return out


def build_decision_point_samples(
    row: dict[str, Any],
    *,
    variations: list[PromptVariant] | None = None,
    base_dir: str | Path | None = None,
    include_images: bool = False,
    max_tools: int = 4,
    max_tool_chars: int = 250,
    max_plan_chars: int = ALLOWED_THINK_MAX_CHARS,
    max_context_messages: int = 4,
    train_tool_call_tags: bool = True,
) -> list[dict[str, Any]]:
    """Convert one full trajectory row into compact decision-point SFT samples."""
    messages = list(row.get("messages") or [])
    if not messages:
        return []
    row_id = str(row.get("sample_id") or row.get("metadata", {}).get("sample_id")
                 or hashlib.sha1(json.dumps(messages, sort_keys=True, default=str).encode()).hexdigest()[:10])
    label = str((row.get("metadata") or {}).get("label") or row.get("label") or "one_shot")
    masked_ids = list((row.get("metadata") or {}).get("masked_tool_call_ids") or [])
    variations = list(variations or [])
    samples: list[dict[str, Any]] = []
    assistant_indices = [i for i, m in enumerate(messages)
                         if str(m.get("role")) == "assistant" and (m.get("tool_calls") or [])]
    for order, idx in enumerate(assistant_indices):
        target = messages[idx]
        calls = [c for c in (target.get("tool_calls") or []) if isinstance(c, dict)]
        if not calls:
            continue
        # Skip turns whose calls are all masked/invalid for this contract.
        valid_calls = [c for c in calls if not c.get("parse_error") and c.get("name")]
        if not valid_calls:
            continue
        # Build compact context: system + user objective + selected prior messages.
        context: list[dict[str, Any]] = []
        for mi in range(0, idx + 1):
            m = messages[mi]
            role = str(m.get("role") or "")
            rec = copy.deepcopy(m)
            if role == "system":
                rec["content"] = COMPACT_ROBOTICS_SYSTEM_PROMPT
            elif role == "user":
                rec["content"] = compact_user_message(str(m.get("content") or ""))
                rec.pop("images", None)
            elif role == "tool":
                rec["content"] = compact_tool_result(m.get("content"), max_chars=max_tool_chars)
                rec.pop("images", None)
            elif role == "assistant":
                content = str(m.get("content") or "")
                if len(content) > max_plan_chars:
                    rec["content"] = ""
                if mi < idx:
                    # Prior assistant calls are context, not targets (masked by builder).
                    pass
            context.append(rec)
        # Limit context length while preserving system + user + the target assistant turn.
        if len(context) > max_context_messages:
            target_msg = context[-1]
            head = context[:2] if len(context) >= 2 else context[:1]
            middle = context[len(head):-1]
            keep_mid = max(0, int(max_context_messages) - len(head) - 1)
            tail = middle[-keep_mid:] if keep_mid > 0 else []
            context = head + tail + [target_msg]
        # Apply prompt variation to user objective only.
        sample_meta: dict[str, Any] = {
            "source_sample_id": row_id,
            "task_id": str((row.get("metadata") or {}).get("task_id") or row.get("objective") or row_id),
            "scene_id": str((row.get("metadata") or {}).get("scene_id") or ""),
            "label": label,
            "masked_tool_call_ids": masked_ids,
            "allow_short_think": True,
            "auxiliary_target": False,
            "train_tool_call_tags": bool(train_tool_call_tags),
            "decision_index": int(idx),
            "target_tool_names": [str(c.get("name")) for c in valid_calls],
            "source_kind": "trajectory_decision_point",
            "train_assistant_indices": [len(context) - 1],
        }
        variant = None
        if variations:
            variant = variations[order % len(variations)]
            sample_row = {
                "messages": context,
                "tools": row.get("tools") or [],
                "metadata": sample_meta,
            }
            try:
                sample_row = apply_prompt_variation(sample_row, variant)
                context = sample_row["messages"]
                sample_meta = sample_row["metadata"]
            except Exception:
                variant = None
        # Compact tool list: always include the target tools first, then used/core tools.
        target_names = [str(c.get("name")) for c in valid_calls]
        used = _used_tools(context)
        ordered_used = target_names + [n for n in used if n not in target_names]
        compact_tools = select_relevant_tools(row.get("tools") or [], ordered_used, max_tools=max_tools,
                                              max_description_chars=100, strip_param_descriptions=True)
        images_by_msg: dict[int, list[Any]] = {}
        image_refs: list[dict[str, Any]] = []
        if include_images and len(context) == len(messages[: idx + 1]):
            image_msgs = {i for i, m in enumerate(context) if str(m.get("role")) in ("user", "tool")}
            images_by_msg, image_refs = _collect_image_refs(row, image_msgs, base_dir=base_dir, max_images=1)
        sample = {
            "schema": SFT_SAMPLE_SCHEMA,
            "sample_id": f"{row_id}__dp{idx}",
            "messages": context,
            "tools": compact_tools,
            "images": image_refs,
            "images_by_message": images_by_msg,
            "metadata": sample_meta,
        }
        samples.append(sample)
    return samples


def build_auxiliary_sft_samples(
    physical_rows: Iterable[dict[str, Any]],
    *,
    max_samples: int | None = None,
) -> list[dict[str, Any]]:
    """Convert physical-reasoning rows into auxiliary answer-target SFT samples."""
    out: list[dict[str, Any]] = []
    for i, row in enumerate(physical_rows):
        if max_samples is not None and len(out) >= int(max_samples):
            break
        if row.get("schema") != PHYSICAL_SCHEMA:
            continue
        answer = str(row.get("answer") or "")
        question = ""
        for m in row.get("messages") or []:
            if m.get("role") == "user":
                question = str(m.get("content") or "")
                break
        out.append({
            "schema": SFT_SAMPLE_SCHEMA,
            "sample_id": str(row.get("id") or f"physical_{i}"),
            "messages": [
                {"role": "system", "content": PHYSICAL_SYSTEM_PROMPT},
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer},
            ],
            "tools": [],
            "images": [],
            "images_by_message": {},
            "metadata": {
                "auxiliary_target": True,
                "allow_short_think": False,
                "label": "one_shot",
                "task_id": str(row.get("task_type") or "physical_reasoning"),
                "task_type": row.get("task_type"),
                "language": row.get("language"),
                "split": row.get("split"),
                "robot_id": row.get("robot_id"),
                "difficulty": row.get("difficulty"),
                "source_kind": "physical_reasoning_auxiliary",
                "synthetic_relational_supervision": True,
            },
        })
    return out


def build_sft_sample_set(
    rows: list[dict[str, Any]],
    *,
    variation_store: PromptVariationStore | None = None,
    physical_rows: list[dict[str, Any]] | None = None,
    include_images: bool = False,
    base_dir: str | Path | None = None,
    languages: tuple[str, ...] = ("en", "pt-BR"),
    variants_per_task: int = 2,
    auxiliary_ratio: float = 0.15,
    max_auxiliary: int = 400,
    seed: int = 3407,
    max_tools: int = 4,
    max_tool_chars: int = 250,
) -> dict[str, Any]:
    """Build the complete compact SFT sample set (decision points + variations + auxiliary)."""
    decision_samples: list[dict[str, Any]] = []
    for r in rows:
        row_variants: list[PromptVariant] = []
        if variation_store is not None:
            task_id = str((r.get("metadata") or {}).get("task_id") or r.get("objective") or "")
            # Match task id against prompt store; fall back to sample_id prefix.
            candidates = []
            for key in (task_id, str(r.get("sample_id") or "").split("__")[0]):
                if key:
                    candidates = variation_store.variants_for(key, split="train")
                    if candidates:
                        break
            candidates = [v for v in candidates if v.language in languages]
            if candidates:
                # Select deterministic subset of variants (train wording).
                rng = hashlib.sha256(f"{seed}:{task_id}".encode()).digest()
                off = rng[0] % len(candidates)
                row_variants = [candidates[(off + k) % len(candidates)]
                                for k in range(min(max(1, int(variants_per_task)), len(candidates)))]
        decision_samples.extend(build_decision_point_samples(
            r, variations=row_variants, base_dir=base_dir, include_images=include_images,
            max_tools=max_tools, max_tool_chars=max_tool_chars,
        ))
    aux: list[dict[str, Any]] = []
    if physical_rows:
        train_phys = [p for p in physical_rows if p.get("split") == "train"]
        aux = build_auxiliary_sft_samples(train_phys, max_samples=max_auxiliary)
    # Mix auxiliary examples proportionally (deterministic interleave).
    n_main = len(decision_samples)
    n_aux_target = int(round(n_main * max(0.0, float(auxiliary_ratio)) / max(1e-6, 1.0 - float(auxiliary_ratio)))) if n_main else 0
    aux_mix: list[dict[str, Any]] = []
    if aux and n_aux_target > 0:
        for i in range(n_aux_target):
            aux_mix.append(copy.deepcopy(aux[i % len(aux)]))
            aux_mix[-1]["sample_id"] = f"{aux_mix[-1]['sample_id']}__mix{i}"
    combined = decision_samples + aux_mix
    # Deterministic shuffle for trainer batching.
    combined.sort(key=lambda s: hashlib.sha256(f"{seed}:{s['sample_id']}".encode()).hexdigest())
    return {
        "schema": "zion_agent.qwen35_sft_dataset.v1",
        "counts": {
            "decision_points": len(decision_samples),
            "auxiliary": len(aux_mix),
            "total": len(combined),
        },
        "samples": combined,
    }


def validate_sft_sample_basic(sample: dict[str, Any]) -> list[str]:
    """Lightweight structural validation before tokenization."""
    errors: list[str] = []
    if sample.get("schema") != SFT_SAMPLE_SCHEMA:
        errors.append("invalid_schema")
    msgs = sample.get("messages") or []
    if not msgs:
        errors.append("empty_messages")
        return errors
    if not any(str(m.get("role")) == "assistant" for m in msgs):
        errors.append("missing_assistant")
    meta = sample.get("metadata") or {}
    if meta.get("auxiliary_target"):
        assistant = [m for m in msgs if str(m.get("role")) == "assistant"]
        if not assistant or not str(assistant[-1].get("content") or "").strip():
            errors.append("missing_auxiliary_answer")
    else:
        target = msgs[-1]
        if str(target.get("role")) != "assistant" or not target.get("tool_calls"):
            errors.append("last_message_not_tool_call_target")
    return errors
