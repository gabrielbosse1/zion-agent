"""Vision-safe collator and token-label builder that enforces the loss-mask contract.

The collator builds labels from the *recorded* ``loss_masks`` annotations using
token-subsequence matching against the final input ids, so multimodal image
tokens or template expansions never shift the mask.  Anything that cannot be
located fails closed (label ``-100``).  Heavy deps (torch/PIL) are imported
lazily so the base package imports cleanly.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .contracts import ALLOWED_THINK_MAX_CHARS, compute_message_loss_masks, validate_annotations


def _tokenize_snippet(tokenizer: Any, text: str) -> list[int]:
    if not text:
        return []
    try:
        out = tokenizer(text, add_special_tokens=False)
    except TypeError:
        out = tokenizer(text)
    return [int(x) for x in out.get("input_ids", [])]


def _find_subsequence(haystack: list[int], needle: list[int], start: int = 0) -> int:
    if not needle or len(needle) > len(haystack):
        return -1
    first = needle[0]
    last = len(haystack) - len(needle)
    for i in range(max(0, start), last + 1):
        if haystack[i] == first and haystack[i:i + len(needle)] == needle:
            return i
    return -1


def _candidate_snippets(call: dict[str, Any]) -> list[str]:
    name = str(call.get("name") or "")
    args = call.get("arguments") if isinstance(call.get("arguments"), dict) else {}
    out: list[str] = []
    for args_text in (
        json.dumps(args, ensure_ascii=False, separators=(",", ":")),
        json.dumps(args, ensure_ascii=False),
        json.dumps(args, ensure_ascii=True, separators=(",", ":")),
        json.dumps(args, ensure_ascii=True),
    ):
        if args_text and args_text != "{}":
            out.append(args_text)
        if name:
            out.append(json.dumps({"name": name, "arguments": args}, ensure_ascii=False,
                                  separators=(",", ":")))
            out.append(json.dumps({"name": name, "arguments": args}, ensure_ascii=False))
            out.append(json.dumps({"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
                                  ensure_ascii=False))
    # Deduplicate while preserving order.
    seen: set[str] = set()
    uniq = []
    for s in out:
        if s and s not in seen:
            seen.add(s)
            uniq.append(s)
    return uniq


def labels_from_annotations(input_ids: list[int], messages: list[dict[str, Any]],
                            annotations: list[dict[str, Any]], tokenizer: Any) -> dict[str, Any]:
    """Build token labels (token id where loss_mask=1, else -100) for one sequence.

    Only assistant tool-call argument/JSON snippets (and configured guarded short
    think content) are searched; if a snippet is not found the span stays masked
    (fail-closed) and is reported in ``unlocated``.
    """
    labels = [-100] * len(input_ids)
    unlocated: list[str] = []
    cursor = 0
    for msg, ann in zip(messages, annotations):
        if ann.get("role") != "assistant":
            continue
        calls = [c for c in (msg.get("tool_calls") or []) if isinstance(c, dict)]
        train_ids = [str(x) for x in (ann.get("train_tool_call_ids") or [])]
        for call in calls:
            cid = str(call.get("id") or "")
            if cid not in train_ids:
                continue
            located = False
            for snippet in _candidate_snippets(call):
                for text in (snippet, json.dumps(call.get("arguments") if isinstance(call.get("arguments"), dict) else {})):
                    ids = _tokenize_snippet(tokenizer, text)
                    pos = _find_subsequence(input_ids, ids, cursor)
                    if pos < 0:
                        pos = _find_subsequence(input_ids, ids, 0)
                    if pos >= 0:
                        for k in range(pos, pos + len(ids)):
                            labels[k] = int(input_ids[k])
                        cursor = pos + len(ids)
                        located = True
                        break
                if located:
                    break
            if not located:
                unlocated.append(cid)
        if ann.get("train_content"):
            content = str(msg.get("content") or "").strip()
            ids = _tokenize_snippet(tokenizer, content)
            pos = _find_subsequence(input_ids, ids, cursor) if ids else -1
            if pos < 0 and ids:
                pos = _find_subsequence(input_ids, ids, 0)
            if pos >= 0:
                for k in range(pos, pos + len(ids)):
                    labels[k] = int(input_ids[k])
                cursor = pos + len(ids)
            elif content:
                unlocated.append("short_think")
    return {"labels": labels, "unlocated": unlocated,
            "loss_mask": [1 if x != -100 else 0 for x in labels]}


def _hf_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    out = []
    for t in tools or []:
        if not isinstance(t, dict):
            continue
        if t.get("type") == "function" and isinstance(t.get("function"), dict):
            out.append(t)
            continue
        if t.get("name"):
            out.append({
                "type": "function",
                "function": {
                    "name": t.get("name"),
                    "description": t.get("description", ""),
                    "parameters": t.get("input_schema") or t.get("parameters") or {"type": "object"},
                },
            })
    return out or None


def build_hf_messages(sample: dict[str, Any], *, load_images: bool = True,
                      base_dir: str | Path | None = None) -> tuple[list[dict[str, Any]], list[Any]]:
    """Convert a training sample into processor chat messages + PIL images."""
    hf_messages: list[dict[str, Any]] = []
    images: list[Any] = []
    root = Path(base_dir) if base_dir is not None else None
    msg_images = {int(x.get("message_index", -1)): [] for x in sample.get("images") or []}
    for img in sample.get("images") or []:
        msg_images.setdefault(int(img.get("message_index", -1)), []).append(img)
    for i, msg in enumerate(sample.get("messages") or []):
        role = str(msg.get("role") or "user")
        content = msg.get("content", "")
        imgs = msg_images.get(i, [])
        if imgs and load_images:
            try:
                from PIL import Image
            except Exception:
                Image = None  # type: ignore[assignment]
            parts: list[dict[str, Any]] = []
            for ref in imgs:
                raw_path = ref.get("path")
                if not raw_path:
                    continue
                p = Path(str(raw_path))
                if not p.is_absolute() and root is not None:
                    p = root / p
                if Image is None or not p.is_file():
                    continue
                try:
                    im = Image.open(str(p)).convert("RGB")
                    images.append(im)
                    parts.append({"type": "image", "image": im})
                except Exception:
                    continue
            if parts:
                parts.append({"type": "text", "text": str(content)})
                content_out: Any = parts
            else:
                content_out = content
        else:
            content_out = content
        entry: dict[str, Any] = {"role": role, "content": content_out}
        if msg.get("tool_calls"):
            entry["tool_calls"] = [
                {"type": "function", "function": {
                    "name": c.get("name", ""),
                    "arguments": json.dumps(c.get("arguments") or {}, ensure_ascii=False),
                }}
                for c in msg["tool_calls"] if isinstance(c, dict)
            ]
        if msg.get("tool_call_id"):
            entry["tool_call_id"] = msg["tool_call_id"]
        if msg.get("name"):
            entry["name"] = msg["name"]
        hf_messages.append(entry)
    return hf_messages, images


class LossMaskedVisionCollator:
    """Vision-safe collator: processor tokenization + strict masked labels.

    Args:
        processor: HF/Unsloth processor (tokenizer + image processor) with
            ``apply_chat_template`` and ``__call__(text=..., images=...)``.
        tokenizer: Optional tokenizer override (defaults to ``processor.tokenizer``).
        max_length: Optional sequence truncation length.
        pad_to_multiple_of: Optional padding multiple.
    """

    def __init__(self, processor: Any, *, tokenizer: Any = None,
                 max_length: int | None = None, pad_to_multiple_of: int | None = 8,
                 base_dir: str | Path | None = None):
        self.processor = processor
        self.tokenizer = tokenizer or getattr(processor, "tokenizer", processor)
        self.max_length = int(max_length) if max_length else None
        self.pad_to_multiple_of = pad_to_multiple_of
        self.base_dir = Path(base_dir) if base_dir is not None else None

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        try:
            import torch
        except Exception as exc:  # pragma: no cover - requires torch on Colab/GPU
            raise RuntimeError("LossMaskedVisionCollator requires torch.") from exc

        texts: list[str] = []
        all_images: list[Any] = []
        per_sample: list[dict[str, Any]] = []
        for sample in features:
            hf_messages, imgs = build_hf_messages(sample, base_dir=self.base_dir)
            tools = _hf_tools(sample.get("tools"))
            try:
                text = self.processor.apply_chat_template(
                    hf_messages, tools=tools, tokenize=False, add_generation_prompt=False)
            except Exception:
                text = self.processor.apply_chat_template(hf_messages, tokenize=False, add_generation_prompt=False)
            texts.append(text)
            all_images.extend(imgs)
            per_sample.append({"sample": sample, "image_count": len(imgs)})

        kwargs: dict[str, Any] = {"text": texts, "padding": True, "return_tensors": "pt"}
        if all_images:
            kwargs["images"] = all_images
        if self.pad_to_multiple_of:
            kwargs["pad_to_multiple_of"] = int(self.pad_to_multiple_of)
        try:
            batch = self.processor(**kwargs)
        except TypeError:
            kwargs.pop("pad_to_multiple_of", None)
            batch = self.processor(**kwargs)
        if self.max_length and "input_ids" in batch:
            for key in list(batch.keys()):
                val = batch[key]
                if hasattr(val, "dtype") and getattr(val, "ndim", 0) >= 2 and val.shape[-1] > self.max_length:
                    batch[key] = val[..., : self.max_length]

        input_ids = batch["input_ids"]
        labels = input_ids.clone()
        labels[:] = -100
        for row, item in enumerate(per_sample):
            sample = item["sample"]
            ids = [int(x) for x in input_ids[row].tolist()]
            annotations = sample.get("loss_masks")
            if not isinstance(annotations, list):
                annotations = compute_message_loss_masks(
                    sample.get("messages") or [],
                    label=(sample.get("metadata") or {}).get("label", "one_shot"),
                    masked_tool_call_ids=(sample.get("metadata") or {}).get("masked_tool_call_ids"),
                    allow_short_think=bool((sample.get("metadata") or {}).get("allow_short_think", False)),
                )
            out = labels_from_annotations(ids, sample.get("messages") or [], annotations, self.tokenizer)
            labels[row] = torch.tensor(out["labels"], dtype=input_ids.dtype)
        batch["labels"] = labels
        return batch
