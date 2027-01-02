"""Strict loss-masking contract and SFT sample construction.

Contract (SFT):

* ``loss_mask = 1`` on valid assistant **tool-call tokens**.
* Optional guarded short ``think`` content may be trained only when
  ``allow_short_think=True``; it must be concise (bounded characters) and attached
  to a tool-calling assistant turn.
* The final assistant closing answer (a message with no tool calls) is a trained
  target so the policy learns when to stop and answer truthfully with evidence.
* System prompt, goal/user text, images/vision tokens, tool responses, telemetry
  and prose on tool-calling turns without ``allow_short_think`` are ``loss_mask = 0``.
* ``recovery`` episodes MUST mask the bad initial tool call(s) that caused the
  failure (``loss_mask = 0`` for those calls) while training the corrective calls
  and the final closing answer.

The module provides both message-level annotations (stored in the JSONL export)
and a tokenizer-backed implementation used by the training collator/tests.
Anything ambiguous fails closed (mask 0) so a prompt or tool response can never
leak into the loss.
"""

from __future__ import annotations

import json
import re
from typing import Any

LOSS_MASK_VERSION = "zion_agent.loss_mask.v1"
LABELS = ("one_shot", "autocorrected", "recovery")
VALID_LABELS = frozenset(LABELS)
ALLOWED_THINK_MAX_CHARS = 240

_THINK_PREFIX = re.compile(r"^\s*(?:thinking|thought|plan)\s*:\s*", re.IGNORECASE)


class TrainingContractError(Exception):
    """Structured error for loss-mask/sample contract violations."""

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}


def normalize_label(label: str) -> str:
    """Validate/canonicalise an episode label (``one_shot``, ``autocorrected``, ``recovery``)."""
    value = str(label or "").strip().lower().replace("-", "_")
    if value == "oneshot":
        value = "one_shot"
    if value not in VALID_LABELS:
        raise TrainingContractError(
            "invalid_label",
            f"Unknown episode label {label!r}; expected one of {sorted(VALID_LABELS)}.",
        )
    return value


def is_guarded_short_think(text: Any, *, max_chars: int = ALLOWED_THINK_MAX_CHARS) -> bool:
    """True when ``text`` is a short explicit thinking/plan note (never a long CoT)."""
    s = str(text or "").strip()
    if not s or len(s) > int(max_chars):
        return False
    if "\n" in s.strip() and len(s.splitlines()) > 3:
        return False
    return bool(_THINK_PREFIX.match(s)) or len(s) <= max_chars


def call_is_valid(call: dict[str, Any]) -> bool:
    if not isinstance(call, dict):
        return False
    if str(call.get("parse_error") or "").strip():
        return False
    name = str(call.get("name") or "").strip()
    args = call.get("arguments")
    return bool(name) and isinstance(args, dict)


# Backwards-compatible alias; ``call_is_valid`` is the canonical name.
_call_is_valid = call_is_valid


def compute_message_loss_masks(
    messages: list[dict[str, Any]],
    *,
    label: str,
    masked_tool_call_ids: list[str] | None = None,
    allow_short_think: bool = False,
    max_short_think_chars: int = ALLOWED_THINK_MAX_CHARS,
) -> list[dict[str, Any]]:
    """Compute per-message loss-mask annotations for ``messages``.

    Args:
        messages: OpenAI/Qwen-style message dicts (``role``, ``content``,
            optional ``tool_calls``).  Tool responses are role ``tool``.
        label: Episode label (``one_shot`` / ``autocorrected`` / ``recovery``).
        masked_tool_call_ids: Tool-call ids that must never contribute to the
            loss (bad calls in a recovery episode).  Always masked even if the
            call happens to be schema-valid.
        allow_short_think: Enable training a guarded short thinking note on
            assistant tool-call turns.  Default False (only tool-call tokens train).
        max_short_think_chars: Bound for guarded thinking text.

    Returns:
        One annotation dict per message with ``train_tool_call_ids``,
        ``masked_tool_call_ids``, ``train_content`` and ``loss_segments``.
        Non-assistant messages always have nothing trainable.
    """
    norm_label = normalize_label(label)
    masked = {str(x) for x in (masked_tool_call_ids or []) if str(x)}
    if norm_label == "recovery" and not masked:
        raise TrainingContractError(
            "recovery_mask_required",
            "A recovery episode must provide masked_tool_call_ids for the bad initial tool call(s).",
        )
    if norm_label != "recovery" and masked:
        raise TrainingContractError(
            "unexpected_mask",
            f"masked_tool_call_ids is only valid for recovery episodes, not {norm_label!r}.",
        )
    annotations: list[dict[str, Any]] = []
    last_assistant = max((i for i, msg in enumerate(messages) if str(msg.get("role") or "") == "assistant"), default=-1)
    for i, msg in enumerate(messages):
        role = str(msg.get("role") or "")
        ann: dict[str, Any] = {
            "message_index": i,
            "role": role,
            "train": False,
            "train_content": False,
            "train_tool_call_ids": [],
            "masked_tool_call_ids": [],
            "loss_segments": [],
            "reason": "not_assistant" if role != "assistant" else "",
        }
        if role == "assistant":
            calls = msg.get("tool_calls") if isinstance(msg.get("tool_calls"), list) else []
            train_ids: list[str] = []
            masked_ids: list[str] = []
            segments: list[dict[str, Any]] = []
            for c in calls:
                if not isinstance(c, dict):
                    continue
                cid = str(c.get("id") or "")
                if cid in masked or not _call_is_valid(c):
                    if cid:
                        masked_ids.append(cid)
                    segments.append(
                        {
                            "kind": "tool_call",
                            "id": cid,
                            "mask": 0,
                            "reason": "masked_recovery_call" if cid in masked else "invalid_tool_call",
                        }
                    )
                else:
                    if cid:
                        train_ids.append(cid)
                    segments.append({"kind": "tool_call", "id": cid, "mask": 1})
            content = str(msg.get("content") or "")
            # Thinking is always on: a tool turn's plan may already live in reasoning_content.
            think_text = str(msg.get("reasoning_content") or "").strip() or content.strip()
            train_content = False
            # A turn whose calls are all masked/invalid is a failed turn: its
            # text/thought is masked too (never a training target).
            trainable_turn = bool(train_ids)
            is_closing = not calls and i == last_assistant and bool(content.strip())
            if is_closing:
                train_content = True
                segments.append({"kind": "closing", "mask": 1, "chars": len(content.strip())})
            elif (
                allow_short_think
                and calls
                and trainable_turn
                and is_guarded_short_think(think_text, max_chars=max_short_think_chars)
            ):
                train_content = True
                segments.append({"kind": "short_think", "mask": 1, "chars": len(think_text)})
            elif content.strip():
                segments.append(
                    {
                        "kind": "assistant_text",
                        "mask": 0,
                        "reason": "masked_turn" if calls and not trainable_turn else "assistant_text",
                    }
                )
            ann.update(
                {
                    "train": bool(train_ids or train_content),
                    "train_content": train_content,
                    "train_tool_call_ids": train_ids,
                    "masked_tool_call_ids": masked_ids,
                    "loss_segments": segments,
                    "reason": "trainable_closing_answer"
                    if is_closing
                    else (
                        "trainable_valid_tool_calls"
                        if (train_ids or train_content)
                        else ("only_masked_or_invalid_calls" if calls else "assistant_text_masked")
                    ),
                }
            )
        annotations.append(ann)
    if norm_label == "recovery":
        found = {cid for ann in annotations for cid in ann["masked_tool_call_ids"]}
        missing = sorted(masked - found)
        if missing:
            raise TrainingContractError(
                "masked_call_not_found",
                f"masked_tool_call_ids not present in assistant messages: {missing}",
            )
    elif masked:
        raise TrainingContractError("unexpected_mask", "masked_tool_call_ids requires a recovery episode.")
    return annotations


def validate_annotations(messages: list[dict[str, Any]], annotations: list[dict[str, Any]], *, label: str) -> list[str]:
    """Validate loss-mask invariants; returns list of violation strings."""
    errors: list[str] = []
    norm_label = normalize_label(label)
    if len(messages) != len(annotations):
        errors.append("annotation count does not match message count")
        return errors
    any_train = False
    masked_any = False
    for i, (m, ann) in enumerate(zip(messages, annotations)):
        role = str(m.get("role") or "")
        if role != "assistant":
            if ann.get("train") or ann.get("train_content") or ann.get("train_tool_call_ids"):
                errors.append(f"message {i} role={role} is marked trainable")
            for seg in ann.get("loss_segments") or []:
                if int(seg.get("mask", 0)) != 0:
                    errors.append(f"message {i} non-assistant segment has mask=1")
            continue
        calls = {str(c.get("id")): c for c in (m.get("tool_calls") or []) if isinstance(c, dict)}
        for cid in ann.get("train_tool_call_ids") or []:
            any_train = True
            call = calls.get(str(cid))
            if call is None:
                errors.append(f"message {i} train id {cid} not found")
            elif not _call_is_valid(call):
                errors.append(f"message {i} invalid tool call {cid} marked trainable")
            if str(cid) in {str(x) for x in ann.get("masked_tool_call_ids") or []}:
                errors.append(f"message {i} call {cid} both trained and masked")
        for cid in ann.get("masked_tool_call_ids") or []:
            masked_any = True
        segments = ann.get("loss_segments") or []
        closing_trainable = any(seg.get("kind") == "closing" and int(seg.get("mask", 0)) == 1 for seg in segments)
        if ann.get("train_content") and not ann.get("train_tool_call_ids") and not closing_trainable:
            errors.append(f"message {i} content trainable without tool-call coupling")
        if closing_trainable and (calls or not ann.get("train_content")):
            errors.append(f"message {i} closing segment must be the final answer without tool calls")
        for seg in segments:
            if seg.get("kind") in ("assistant_text", "tool_call") and int(seg.get("mask", 0)) == 1:
                if seg.get("kind") == "tool_call" and str(seg.get("id")) not in (ann.get("train_tool_call_ids") or []):
                    errors.append(f"message {i} segment id mismatch")
            if seg.get("kind") == "short_think" and not ann.get("train_content"):
                errors.append(f"message {i} short think segment trainable when content is not")
    if not any_train:
        errors.append("sample has no trainable assistant tool-call tokens")
    if norm_label == "recovery" and not masked_any:
        errors.append("recovery sample has no masked bad tool calls")
    if norm_label != "recovery" and masked_any:
        errors.append("non-recovery sample has masked tool calls")
    return errors


def _render_chat(
    messages: list[dict[str, Any]], tokenizer: Any = None, tools: list[dict[str, Any]] | None = None
) -> str:
    """Render conversation text for tokenization tests/trainers."""
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        clean_msgs = []
        for m in messages:
            item: dict[str, Any] = {"role": m.get("role", "user"), "content": m.get("content", "")}
            if m.get("reasoning_content"):
                item["reasoning_content"] = m["reasoning_content"]
            if m.get("tool_calls"):
                item["tool_calls"] = m["tool_calls"]
            if m.get("tool_call_id"):
                item["tool_call_id"] = m["tool_call_id"]
            if m.get("name"):
                item["name"] = m["name"]
            clean_msgs.append(item)
        try:
            return tokenizer.apply_chat_template(
                clean_msgs, tools=tools or None, tokenize=False, add_generation_prompt=False, enable_thinking=True
            )
        except TypeError:
            return tokenizer.apply_chat_template(clean_msgs, tokenize=False, add_generation_prompt=False)
    lines = []
    for m in messages:
        think = f"<think>\n{m['reasoning_content']}\n</think>\n\n" if m.get("reasoning_content") else ""
        lines.append(f"<|im_start|>{m.get('role', 'user')}\n{think}{m.get('content', '')}")
        for c in m.get("tool_calls") or []:
            lines.append(
                "<tool_call>\n"
                + json.dumps({"name": c.get("name"), "arguments": c.get("arguments")}, ensure_ascii=False, default=str)
                + "\n</tool_call>"
            )
        lines.append("<|im_end|>")
    return "\n".join(lines)


def _json_variants(obj: Any) -> list[str]:
    variants: list[str] = []
    for kwargs in (
        {"ensure_ascii": False},
        {"ensure_ascii": False, "separators": (",", ":")},
        {"ensure_ascii": True},
        {"ensure_ascii": True, "separators": (",", ":")},
    ):
        try:
            s = json.dumps(obj, default=str, **kwargs)
        except Exception:
            continue
        if s and s not in variants:
            variants.append(s)
    return variants


def _find_balanced_json(text: str, start_obj: int) -> int:
    """Return the exclusive end index of the JSON object starting at ``start_obj``."""
    depth = 0
    in_str = False
    esc = False
    for i in range(start_obj, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i + 1
    return -1


def _locate_tool_call_spans(segment: str, calls: list[dict[str, Any]]) -> list[tuple[int, int] | None]:
    """Locate each tool call's rendered JSON argument object in a message segment."""
    spans: list[tuple[int, int] | None] = []
    cursor = 0
    for call in calls:
        name = str(call.get("name") or "")
        args = call.get("arguments")
        found: tuple[int, int] | None = None
        for variant in _json_variants(args):
            pos = segment.find(variant, cursor)
            if pos < 0:
                pos = segment.find(variant)
            if pos >= 0:
                found = (pos, pos + len(variant))
                break
        if found is None:
            # Fall back to a brace-balanced object immediately following the tool name.
            npos = segment.find(name, cursor) if name else -1
            if npos < 0 and name:
                npos = segment.find(name)
            if npos >= 0:
                brace = segment.find("{", npos + len(name))
                if brace >= 0:
                    end = _find_balanced_json(segment, brace)
                    if end > brace:
                        found = (brace, end)
        if found is not None:
            cursor = max(cursor, found[1])
        spans.append(found)
    return spans


def tokenize_with_loss_mask(
    messages: list[dict[str, Any]],
    tokenizer: Any,
    *,
    label: str,
    masked_tool_call_ids: list[str] | None = None,
    allow_short_think: bool = False,
    max_short_think_chars: int = ALLOWED_THINK_MAX_CHARS,
    tools: list[dict[str, Any]] | None = None,
    max_length: int | None = None,
    add_generation_prompt: bool = False,
) -> dict[str, Any]:
    """Tokenize ``messages`` and produce an exact token-level ``loss_mask``.

    Uses the tokenizer chat template when available and offset mappings to map
    character spans to tokens.  Only valid assistant tool-call argument spans
    (and optional guarded short-think content) receive mask 1.  If a span cannot
    be located or offsets are unavailable, that segment fails closed (mask 0).

    Returns:
        ``{"input_ids": [...], "attention_mask": [...], "loss_mask": [...],
        "annotations": [...], "unlocated_train_calls": [...]}``.
    """
    annotations = compute_message_loss_masks(
        messages,
        label=label,
        masked_tool_call_ids=masked_tool_call_ids,
        allow_short_think=allow_short_think,
        max_short_think_chars=max_short_think_chars,
    )
    errs = validate_annotations(messages, annotations, label=label)
    if errs:
        raise TrainingContractError("invalid_annotations", "; ".join(errs), {"errors": errs})

    # Render message-boundary char offsets incrementally with the chat template.
    rendered_parts: list[str] = []
    for m in messages:
        rendered_parts.append(_render_chat([m], tokenizer=tokenizer, tools=None))
    # Use full conversation rendering for tokenization, and locate each message
    #'s rendered segment inside the full text.  If incremental rendering differs
    # from the full template, fall back to searching unique message content.
    full_text = _render_chat(messages, tokenizer=tokenizer, tools=tools)
    if add_generation_prompt and isinstance(full_text, str):
        full_text = full_text + ""

    offsets: list[tuple[int, int]] | None = None
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            enc = tokenizer(full_text, add_special_tokens=False, return_offsets_mapping=True)
            input_ids = list(enc["input_ids"])
            offsets = [(int(a), int(b)) for a, b in enc["offset_mapping"]]
        except Exception:
            enc = tokenizer(full_text, add_special_tokens=False)
            input_ids = list(enc["input_ids"])
            offsets = None
    else:
        enc = tokenizer(full_text, add_special_tokens=False, return_offsets_mapping=True)
        input_ids = list(enc["input_ids"])
        offsets = [(int(a), int(b)) for a, b in enc.get("offset_mapping") or []]
        if not offsets:
            offsets = None

    loss_mask = [0] * len(input_ids)
    unlocated: list[str] = []

    if offsets and len(offsets) == len(input_ids):
        # Locate each assistant tool-call region sequentially in full_text.
        search_cursor = 0
        for i, (msg, ann) in enumerate(zip(messages, annotations)):
            if ann["role"] != "assistant":
                continue
            content = str(msg.get("content") or "")
            think_text = str(msg.get("reasoning_content") or "").strip() or content.strip()
            calls = [c for c in (msg.get("tool_calls") or []) if isinstance(c, dict)]
            if not calls and not (ann.get("train_content") and think_text):
                continue
            anchor_candidates: list[str] = []
            for c in calls:
                for variant in _json_variants(c.get("arguments") or {}):
                    anchor_candidates.append(variant)
                if c.get("name"):
                    anchor_candidates.append(str(c["name"]))
            if ann.get("train_content") and think_text:
                anchor_candidates.append(think_text[:120])
            region_start = -1
            for cand in anchor_candidates:
                if not cand:
                    continue
                p = full_text.find(cand, search_cursor)
                if p >= 0:
                    region_start = p
                    break
            if region_start < 0:
                region_start = search_cursor
            # Include a preceding <tool_call> wrapper when present.
            wrapper = full_text.rfind("<tool_call>", max(0, region_start - 80), region_start)
            if wrapper >= 0:
                region_start = wrapper
            region_end = len(full_text)
            for marker in ("</tool_call>", "<|im_end|>", "<end_of_turn>", "<|endoftext|>"):
                p = full_text.find(marker, region_start)
                if p >= 0:
                    region_end = p + len(marker) if marker == "</tool_call>" else p
                    break
            if region_end <= region_start:
                region_end = len(full_text)
            segment = full_text[region_start:region_end]

            # Tool-call spans, in call order.
            spans = _locate_tool_call_spans(segment, calls)
            train_ids = set(ann.get("train_tool_call_ids") or [])
            for call, span in zip(calls, spans):
                cid = str(call.get("id") or "")
                if cid not in train_ids:
                    continue
                if span is None:
                    unlocated.append(cid)
                    continue
                a, b = region_start + span[0], region_start + span[1]
                for ti, (ta, tb) in enumerate(offsets):
                    if tb > a and ta < b:
                        loss_mask[ti] = 1
            if ann.get("train_content") and think_text:
                cpos = segment.find(think_text)
                if cpos >= 0:
                    a = region_start + cpos
                    b = a + len(think_text)
                    for ti, (ta, tb) in enumerate(offsets):
                        if tb > a and ta < b:
                            loss_mask[ti] = 1
                else:
                    unlocated.append("short_think")
            search_cursor = max(search_cursor, region_end)

    if max_length is not None and len(input_ids) > int(max_length):
        input_ids = input_ids[: int(max_length)]
        loss_mask = loss_mask[: int(max_length)]

    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "loss_mask": loss_mask,
        "annotations": annotations,
        "unlocated_train_calls": unlocated,
        "text": full_text,
    }


def _scrub_message_for_export(msg: dict[str, Any]) -> dict[str, Any]:
    """Copy a recorded message without base64 image data; paths become linked refs."""
    out: dict[str, Any] = {"role": msg.get("role"), "content": msg.get("content", "")}
    if msg.get("name") is not None:
        out["name"] = msg.get("name")
    if msg.get("tool_call_id") is not None:
        out["tool_call_id"] = msg.get("tool_call_id")
    calls = []
    for c in msg.get("tool_calls") or []:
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
        out["tool_calls"] = calls
    images = []
    for im in msg.get("images") or []:
        if not isinstance(im, dict):
            continue
        ref = {k: im[k] for k in ("path", "kind", "caption", "media_type") if k in im and im[k] is not None}
        if ref.get("path"):
            images.append(ref)
    if images:
        out["images"] = images
    return out


def build_sft_sample(
    session_record: dict[str, Any],
    *,
    label: str,
    verification: dict[str, Any],
    scenario: dict[str, Any] | None = None,
    skills: list[str] | None = None,
    masked_tool_call_ids: list[str] | None = None,
    allow_short_think: bool = False,
    diagnosis: str = "",
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build one SFT training row from a recorded POV session (before media copy).

    The row keeps the full model-facing chat (system/user/assistant/tool) but
    strips base64 image bytes and raw debug paths; media is later copied into the
    isolated dataset directory by the exporter.  ``loss_masks`` stores per-message
    annotations and ``metadata`` carries labels/verification/task context.
    """
    norm_label = normalize_label(label)
    outcome = str((verification or {}).get("outcome") or "").lower()
    verified = bool((verification or {}).get("verified"))
    if not (verified and outcome == "success"):
        raise TrainingContractError(
            "episode_not_verified_success",
            f"Refusing to export an unverified/failed episode (verified={verified}, outcome={outcome!r}).",
        )
    messages = [_scrub_message_for_export(m) for m in (session_record.get("messages") or [])]
    if not messages:
        raise TrainingContractError("empty_messages", "Session record has no messages.")
    # Production requests always prepend the system prompt; the POVSession stores
    # it separately from live turn messages, so materialise it as message[0] for
    # SFT/GRPO training (masked: loss_mask=0, never a target).
    sys_prompt = session_record.get("system_prompt") or (
        (session_record.get("system_prompts") or [""])[-1] if session_record.get("system_prompts") else ""
    )
    if sys_prompt and str(messages[0].get("role")) != "system":
        messages = [{"role": "system", "content": str(sys_prompt)}, *messages]
    annotations = compute_message_loss_masks(
        messages,
        label=norm_label,
        masked_tool_call_ids=masked_tool_call_ids,
        allow_short_think=allow_short_think,
    )
    errs = validate_annotations(messages, annotations, label=norm_label)
    if errs:
        raise TrainingContractError("invalid_annotations", "; ".join(errs), {"errors": errs})
    images: list[dict[str, Any]] = []
    for mi, m in enumerate(messages):
        for ref in m.get("images") or []:
            if ref.get("kind") in ("mask", "binary_mask", "mask_png", "standalone_mask"):
                raise TrainingContractError(
                    "standalone_mask_forbidden", f"Message {mi} references a standalone mask image ({ref.get('path')})."
                )
            p = str(ref.get("path") or "")
            if "/perception/masks/" in p.replace("\\", "/") or p.endswith("_mask.png"):
                raise TrainingContractError(
                    "standalone_mask_forbidden", f"Message {mi} references a standalone mask path ({p})."
                )
            images.append(
                {
                    "message_index": mi,
                    "path": p,
                    "kind": ref.get("kind") or "image",
                    "caption": ref.get("caption") or "",
                    "media_type": ref.get("media_type") or "image/jpeg",
                }
            )
    meta = {
        "task_id": str(
            (scenario or {}).get("task_id") or (scenario or {}).get("id") or session_record.get("objective", "")
        ),
        "scene_id": str((scenario or {}).get("scene_id") or (scenario or {}).get("scene") or ""),
        "objective": str(session_record.get("objective") or ""),
        "skills": list(skills or (scenario or {}).get("skills") or []),
        "label": norm_label,
        "quality_labels": [norm_label, "verified_success"],
        "confirmation_status": (
            "successful_with_recovery" if norm_label in ("recovery", "autocorrected") else "confirmed_successful"
        ),
        "suitable_for_training": False,  # exporter/reviewer may set explicitly after clean-room checks
        "review_status": "unreviewed",
        "verification": verification,
        "diagnosis": diagnosis,
        "masked_tool_call_ids": list(masked_tool_call_ids or []),
        "allow_short_think": bool(allow_short_think),
        "loss_mask_version": LOSS_MASK_VERSION,
        "evaluation_only_fields_stripped": True,
        **(extra_metadata or {}),
    }
    return {
        "schema": "zion_agent.tool_sft_sample.v1",
        "sample_id": f"sft_{session_record.get('session_id', 'session')}_{norm_label}",
        "source_session_id": session_record.get("session_id"),
        "messages": messages,
        "tools": session_record.get("tools") or [],
        "images": images,
        "loss_masks": annotations,
        "metadata": meta,
    }


def validate_sft_row(row: dict[str, Any]) -> list[str]:
    """Validate a dataset SFT row (schema, loss masks, forbidden content)."""
    errors: list[str] = []
    if not isinstance(row, dict) or row.get("schema") != "zion_agent.tool_sft_sample.v1":
        errors.append("invalid schema marker")
        return errors
    meta = row.get("metadata") or {}
    label = meta.get("label")
    try:
        norm = normalize_label(label)
    except TrainingContractError as exc:
        errors.append(exc.message)
        return errors
    if str(meta.get("confirmation_status")) not in ("confirmed_successful", "successful_with_recovery"):
        errors.append("confirmation_status is not verified success")
    ver = meta.get("verification") or {}
    if not (ver.get("verified") and str(ver.get("outcome")).lower() == "success"):
        errors.append("metadata.verification is not a verified success")
    if meta.get("label") not in VALID_LABELS:
        errors.append("metadata.label is not canonical")
    if norm == "recovery" and not (meta.get("masked_tool_call_ids") or []):
        errors.append("recovery sample metadata lacks masked_tool_call_ids")
    if norm != "recovery" and (meta.get("masked_tool_call_ids") or []):
        errors.append("non-recovery sample has masked_tool_call_ids")
    messages = row.get("messages") or []
    annotations = row.get("loss_masks") or []
    try:
        errors.extend(validate_annotations(messages, annotations, label=norm))
    except TrainingContractError as exc:
        errors.append(exc.message)
    # Ensure no token-level mask leaks onto non-assistant messages if present.
    if "token_loss_mask" in row and isinstance(row.get("token_role_ids"), list):
        for role, bit in zip(row["token_role_ids"], row["token_loss_mask"]):
            if bit and role != "assistant_tool_call":
                errors.append("token_loss_mask has 1 on a non tool-call token")
                break
    # Forbidden privileged fields in model-facing messages.
    blob = json.dumps(messages, default=str).lower()
    for forbidden in ("ground_truth", "privileged_diagnostics", "qpos", "qvel"):
        if forbidden in blob:
            errors.append(f"forbidden field/token in model-facing messages: {forbidden}")
    # No standalone masks.
    for img in row.get("images") or []:
        p = str(img.get("path") or "").replace("\\", "/").lower()
        if (
            img.get("kind") in ("mask", "binary_mask", "standalone_mask")
            or "/perception/masks/" in p
            or p.endswith("_mask.png")
        ):
            errors.append(f"standalone mask image in sample: {p}")
    return errors
