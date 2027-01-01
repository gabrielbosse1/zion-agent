"""Exact loss-masked collator for Qwen3.5 SFT (text + optional images)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .qwen35_chat import (
    build_qwen35_labels_for_processor_ids,
    build_qwen35_loss_mask,
    normalize_tool_list,
    render_qwen35_chat,
)


def _load_images_for_sample(sample: dict[str, Any], base_dir: str | Path | None) -> dict[int, list[Any]]:
    """Every picture of a sample, at the message it belongs to.

    Nothing is dropped: an earlier picture can be the only evidence of a slip, so a sample
    with an unusable picture fails loudly instead of being trained without it.
    """
    by_msg = sample.get("images_by_message")
    if isinstance(by_msg, dict) and by_msg:
        return {int(k): list(v) for k, v in by_msg.items() if v}
    from PIL import Image

    out: dict[int, list[Any]] = {}
    root = Path(base_dir) if base_dir is not None else None
    refs = [r for r in (sample.get("images") or []) if isinstance(r, dict)]
    sample_id = str(sample.get("sample_id") or "<sample>")
    for ref in refs:
        raw = str(ref.get("path") or "")
        if not raw:
            continue
        p = Path(raw)
        if not p.is_absolute() and root is not None:
            p = root / p
        if not p.is_file():
            raise FileNotFoundError(f"{sample_id}: image {raw!r} was not found at {p}")
        try:
            im = Image.open(str(p)).convert("RGB")
        except Exception as exc:
            raise ValueError(f"{sample_id}: image {raw!r} could not be read: {exc}") from exc
        mi = int(ref.get("message_index", -1))
        if mi < 0:
            raise ValueError(f"{sample_id}: image {raw!r} has no message_index")
        out.setdefault(mi, []).append(im)
    return out


class SequenceTooLongError(ValueError):
    """A sample does not fit the configured context."""


class Qwen35LossMaskedCollator:
    """Build processor inputs and token labels from Qwen3.5 SFT samples.

    Args:
        processor: HF tokenizer/processor with ``apply_chat_template`` and
            ``__call__``.  A tokenizer-only object works for text samples.
        tokenizer: Optional tokenizer override.
        max_length: Longest accepted sequence; longer samples raise an error.
        pad_to_multiple_of: Optional padding multiple.
        base_dir: Root for relative image paths in samples.
        include_images: Include image attachments when present.
        enable_thinking: Qwen3.5 template thinking flag for rendering.
        train_tool_call_tags: Train full XML tool-call blocks (default True).
    """

    def __init__(
        self,
        processor: Any,
        *,
        tokenizer: Any = None,
        max_length: int | None = None,
        pad_to_multiple_of: int | None = 8,
        base_dir: str | Path | None = None,
        include_images: bool = True,
        enable_thinking: bool = False,
        train_tool_call_tags: bool = True,
    ):
        self.processor = processor
        self.tokenizer = tokenizer or getattr(processor, "tokenizer", processor)
        self.max_length = int(max_length) if max_length else None
        self.pad_to_multiple_of = pad_to_multiple_of
        self.base_dir = Path(base_dir) if base_dir is not None else None
        self.include_images = bool(include_images)
        self.enable_thinking = bool(enable_thinking)
        self.train_tool_call_tags = bool(train_tool_call_tags)

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        try:
            import torch
        except Exception as exc:  # pragma: no cover
            raise RuntimeError("Qwen35LossMaskedCollator requires torch.") from exc
        if not features:
            raise ValueError("Empty batch passed to Qwen35LossMaskedCollator.")

        texts: list[str] = []
        all_images: list[Any] = []
        per_sample: list[dict[str, Any]] = []
        any_images = False
        for sample in features:
            msgs = sample.get("messages") or []
            tools = normalize_tool_list(sample.get("tools") or [])
            images_by_msg: dict[int, list[Any]] = {}
            if self.include_images:
                images_by_msg = _load_images_for_sample(sample, self.base_dir)
            text, images = render_qwen35_chat(
                msgs,
                self.tokenizer,
                tools=tools,
                add_generation_prompt=False,
                enable_thinking=self.enable_thinking,
                include_images=bool(images_by_msg),
                images_by_message=images_by_msg,
            )
            texts.append(text)
            all_images.extend(images)
            if images:
                any_images = True
            per_sample.append({"sample": sample, "has_images": bool(images)})

        kwargs: dict[str, Any] = {"text": texts, "padding": True, "return_tensors": "pt"}
        if any_images and all_images:
            kwargs["images"] = all_images
        if self.pad_to_multiple_of:
            kwargs["pad_to_multiple_of"] = int(self.pad_to_multiple_of)

        def tokenizer_fallback(exc: Exception) -> Any:
            if any_images:
                raise RuntimeError(
                    "The multimodal processor failed while images were loaded; refusing to drop pictures."
                ) from exc
            if self.processor is self.tokenizer:
                raise exc
            kwargs.pop("images", None)
            return self.tokenizer(**kwargs)

        try:
            batch = self.processor(**kwargs)
        except TypeError as exc:
            if "pad_to_multiple_of" not in kwargs:
                batch = tokenizer_fallback(exc)
            else:
                kwargs.pop("pad_to_multiple_of", None)
                try:
                    batch = self.processor(**kwargs)
                except Exception as inner:
                    batch = tokenizer_fallback(inner)
        except Exception as exc:
            batch = tokenizer_fallback(exc)

        input_ids = batch["input_ids"]
        labels = torch.full_like(input_ids, -100)
        all_unlocated: list[dict[str, Any]] = []
        for row, item in enumerate(per_sample):
            sample = item["sample"]
            ids = [int(x) for x in input_ids[row].tolist()]
            msgs = sample.get("messages") or []
            tools = normalize_tool_list(sample.get("tools") or [])
            meta = sample.get("metadata") or {}
            label = str(meta.get("label") or "one_shot")
            masked = meta.get("masked_tool_call_ids") or []
            auxiliary = bool(meta.get("auxiliary_target", False))
            allow_think = bool(meta.get("allow_short_think", True))
            train_idx = meta.get("train_assistant_indices")
            if not item["has_images"]:
                res = build_qwen35_loss_mask(
                    msgs,
                    self.tokenizer,
                    tools=tools,
                    label=label,
                    masked_tool_call_ids=masked,
                    allow_short_think=allow_think,
                    auxiliary_target=auxiliary,
                    train_tool_call_tags=self.train_tool_call_tags,
                    enable_thinking=self.enable_thinking,
                    max_length=None,
                    train_assistant_indices=train_idx,
                )
                if len(res.input_ids) == len(ids) and res.input_ids == ids:
                    labels[row] = torch.tensor(res.labels, dtype=input_ids.dtype)
                    if res.unlocated:
                        all_unlocated.append({"row": row, "unlocated": res.unlocated})
                    continue
            res2 = build_qwen35_labels_for_processor_ids(
                ids,
                msgs,
                self.tokenizer,
                tools=tools,
                label=label,
                masked_tool_call_ids=masked,
                allow_short_think=allow_think,
                auxiliary_target=auxiliary,
                train_tool_call_tags=self.train_tool_call_tags,
                enable_thinking=self.enable_thinking,
                max_length=None,
                train_assistant_indices=train_idx,
            )
            labels[row] = torch.tensor(res2["labels"], dtype=input_ids.dtype)
            if res2["unlocated"]:
                all_unlocated.append({"row": row, "unlocated": res2["unlocated"]})
        batch["labels"] = labels
        weights = torch.zeros_like(labels, dtype=torch.float32)
        for row, item in enumerate(per_sample):
            meta = item["sample"].get("metadata") or {}
            weight = float(meta.get("outcome_weight", 1.0) or 1.0)
            weights[row][labels[row].ne(-100)] = weight
        batch["loss_weight"] = weights
        if self.max_length and batch["input_ids"].shape[-1] > self.max_length:
            # Cutting would remove the system prompt and tool list, or the evidence for the target.
            raise SequenceTooLongError(
                f"A sample has {batch['input_ids'].shape[-1]} tokens but max_length is {self.max_length}; "
                "raise max_length or shorten the tool results."
            )
        batch["_unlocated"] = all_unlocated
        return batch
