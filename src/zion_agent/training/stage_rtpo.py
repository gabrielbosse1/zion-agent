"""Stage 2 — Reasoning and Tool-Use Preference Optimization (RTPO).

RTPO is an offline preference-optimization stage between SFT and real RL.  It trains a
LoRA adapter on chosen/rejected tool-use decisions at observation prefixes, using a frozen
reference adapter (the SFT adapter, or the base model when explicitly configured to start
from base).  It is not GRPO and it runs no simulator, SAM 3.1, online rewards or rollouts.

The objective is a token-masked DPO-style pairwise logistic loss over the supervised
assistant tokens of the decision turn (short plan + tool-call XML/arguments), with optional
down-weighting of free-form plan tokens so the actual tool selection and arguments remain
the primary target.  Process-supervised preference categories are weighted so rare failure
modes (truthful failure admission, recovery, skipped inspection) are not drowned out.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

from ..rng import derive_seed, python_random, seed_torch
from .checkpointing import CheckpointError, verify
from .evaluation import experiment_fingerprint, save_metrics, training_stability_metrics
from .lora_adapter import adapter_state_dict, load_adapter_state_dict, trainable_parameters
from .qwen35_chat import build_qwen35_loss_mask, normalize_tool_list
from .qwen35_collator import Qwen35LossMaskedCollator, SequenceTooLongError
from .qwen35_model import LoadedQwen35, load_qwen35_model
from .rtpo_data import validate_preference
from .settings import RTPOConfig
from .sft_formatting import (
    SFT_SAMPLE_SCHEMA,
    model_message_for_training,
    validate_sft_sample_basic,
)
from .stage_sft import LOSS_CHUNK
from .trainer_base import StageTrainer, generation_mode, is_oom_error


class RTPOTrainingError(Exception):
    """Structured Stage-2 RTPO training error."""

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}


PROCESS_WEIGHTS: dict[str, float] = {
    "skipped_inspection": 1.5,
    "wrong_tool_selection": 1.2,
    "wrong_numerical_argument": 1.0,
    "wrong_object": 1.2,
    "premature_completion": 1.5,
    "hallucinated_success": 1.8,
    "truthful_failure_admission": 1.6,
    "clarification_request": 1.4,
    "repeated_failed_action": 1.5,
    "recovery_after_failure": 1.5,
    "unsafe_or_impossible_action": 1.6,
    "visual_state_misread": 1.6,
    "success_completion": 1.4,
}


def pair_weight(record: dict[str, Any], weighting: str = "process") -> float:
    """One weighting source: process applies PROCESS_WEIGHTS once; uniform is exactly 1.0."""
    if weighting == "uniform":
        return 1.0
    meta = record.get("metadata") or {}
    category = str(meta.get("failure_category") or "")
    return max(1e-3, float(PROCESS_WEIGHTS.get(category, 1.0)))


def _compact_prefix_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Apply the same model-facing preservation SFT uses, keeping message indices and roles intact."""
    return [model_message_for_training(message) for message in messages]


def _compact_prefix_tools(tools: Any) -> list[dict[str, Any]]:
    """Keep the full production tool registry (normalized), matching deployment."""
    if not isinstance(tools, list):
        return []
    return normalize_tool_list(tools) or tools


def pair_sample(record: dict[str, Any], side: str) -> dict[str, Any]:
    """Turn one chosen/rejected side of a preference pair into a one-turn SFT-compatible sample."""
    if side not in ("chosen", "rejected"):
        raise ValueError("side must be chosen or rejected")
    message = record[side]
    calls = []
    for index, call in enumerate(message.get("tool_calls") or []):
        if not isinstance(call, dict):
            continue
        # Neutral call ids, identical on both sides, so synthetic alt/repeat labels never leak.
        calls.append(
            {
                "id": f"call_{index}",
                "name": str(call.get("name") or ""),
                "arguments": dict(call.get("arguments") or {}),
            }
        )
    # Thinking is always on: the plan is reasoning_content (inside <think>), not visible content.
    plan = str(message.get("reasoning_content") or message.get("content") or "")
    assistant: dict[str, Any] = {"role": "assistant", "content": ""}
    if calls:
        assistant["tool_calls"] = calls
        if plan:
            assistant["reasoning_content"] = plan
    else:
        assistant["content"] = plan
    messages = [*_compact_prefix_messages(record["messages"]), assistant]
    metadata = {
        "label": "one_shot",
        "masked_tool_call_ids": [],
        "allow_short_think": True,
        "auxiliary_target": False,
        "train_assistant_indices": [len(record["messages"])],
        "pair_id": record.get("pair_id"),
        "side": side,
        "task_id": record.get("task_id"),
        "failure_category": (record.get("metadata") or {}).get("failure_category"),
    }
    return {
        "schema": SFT_SAMPLE_SCHEMA,
        "sample_id": f"{record.get('pair_id', 'pair')}__{side}",
        "messages": messages,
        "tools": _compact_prefix_tools(record.get("tools")),
        "images": [dict(ref) for ref in (record.get("images") or []) if isinstance(ref, dict)],
        "images_by_message": {},
        "metadata": metadata,
    }


def pair_token_weights(
    record: dict[str, Any],
    sample: dict[str, Any],
    tokenizer: Any,
    plan_weight: float,
    target_ids: list[int] | None = None,
) -> list[float] | None:
    """Per-token weights for one side: 1 for tool-call tokens, ``plan_weight`` for short plan tokens."""
    if abs(float(plan_weight) - 1.0) < 1e-6:
        return None
    try:
        messages = sample["messages"]
        tools = normalize_tool_list(sample.get("tools") or [])
        res = build_qwen35_loss_mask(
            messages,
            tokenizer,
            tools=tools,
            label="one_shot",
            allow_short_think=True,
            train_assistant_indices=sample["metadata"].get("train_assistant_indices"),
        )
        if res.unlocated:
            return None
        text_spans = [span for span in res.spans if span.kind in ("short_plan", "closing", "auxiliary_answer")]
        enc = tokenizer(res.text, add_special_tokens=False, return_offsets_mapping=True)
        offsets = [(int(a), int(b)) for a, b in enc.get("offset_mapping") or []]
        if len(offsets) != len(res.input_ids):
            return None
        weights: list[float] = []
        for index, (start, end) in enumerate(offsets):
            if not res.loss_mask[index]:
                weights.append(0.0)
            elif any(span.start < end and span.end > start for span in text_spans):
                weights.append(float(plan_weight))
            else:
                weights.append(1.0)
        if target_ids is None or len(target_ids) == len(res.input_ids):
            return weights
        from .qwen35_chat import _positions_without_insertions

        positions = _positions_without_insertions(res.input_ids, [int(x) for x in target_ids])
        if positions is None:
            return None
        expanded = [0.0] * len(target_ids)
        for position, weight in zip(positions, weights, strict=True):
            expanded[position] = weight
        return expanded
    except Exception:
        return None


def _sequence_logprobs(model: Any, batch: dict[str, Any], weights: dict[str, Any] | None = None) -> Any:
    """Sum masked target-token log-probabilities for each row of a collator batch."""
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    kwargs: dict[str, Any] = {}
    for key in (
        "input_ids",
        "attention_mask",
        "pixel_values",
        "image_grid_thw",
        "mm_token_type_ids",
        "token_type_ids",
        "pixel_attention_mask",
    ):
        if key in batch:
            kwargs[key] = batch[key]
    labels = batch.get("labels")
    if labels is None:
        raise RTPOTrainingError("missing_labels", "RTPO batch has no labels tensor.")
    if labels.shape[1] < 2:
        raise RTPOTrainingError("short_sequence", "RTPO batch has fewer than two tokens.")
    hidden = model.model(**kwargs).last_hidden_state[:, :-1]
    shift_labels = labels[:, 1:].contiguous()
    mask = shift_labels.ne(-100)
    if not bool(mask.any()):
        raise RTPOTrainingError("no_target_tokens", "RTPO batch contains no trainable target tokens.")
    row_index, _ = mask.nonzero(as_tuple=True)
    flat_hidden = hidden[mask]
    targets = shift_labels[mask]
    sums = hidden.new_zeros(hidden.shape[0], dtype=torch.float32)
    token_weights = None
    if weights is not None:
        w = weights.get("token_weights")
        if w is not None:
            token_weights = w[:, 1:].contiguous()[mask].float()
    step = LOSS_CHUNK
    for start in range(0, targets.numel(), step):
        part = flat_hidden[start : start + step]
        wanted = targets[start : start + step]
        rows = row_index[start : start + step]
        w_chunk = token_weights[start : start + step] if token_weights is not None else None

        def chunk(part_in: Any, wanted_in: Any, weight_in: Any) -> Any:
            logp = -F.cross_entropy(model.lm_head(part_in).float(), wanted_in, reduction="none")
            if weight_in is not None:
                logp = logp * weight_in
            return logp

        if torch.is_grad_enabled():
            values = checkpoint(chunk, part, wanted, w_chunk, use_reentrant=False)
        else:
            values = chunk(part, wanted, w_chunk)
        sums = sums.index_add(0, rows, values)
    return sums


def dpo_loss(
    policy_chosen: Any,
    policy_rejected: Any,
    reference_chosen: Any,
    reference_rejected: Any,
    *,
    beta: float,
    weight: Any,
    label_smoothing: float = 0.0,
    loss_type: str = "sigmoid",
) -> tuple[Any, Any, Any]:
    """DPO-style pairwise loss with optional smoothing and per-pair weights."""
    import torch
    import torch.nn.functional as F

    chosen_logratio = policy_chosen - reference_chosen
    rejected_logratio = policy_rejected - reference_rejected
    logits = (chosen_logratio - rejected_logratio) * float(beta)
    if loss_type == "hinge":
        loss = torch.relu(1.0 - logits)
    else:
        loss = -(1.0 - float(label_smoothing)) * F.logsigmoid(logits) - float(label_smoothing) * F.logsigmoid(-logits)
    loss = loss * weight
    margin = chosen_logratio - rejected_logratio
    accuracy = (chosen_logratio > rejected_logratio).float()
    return loss, margin, accuracy


def _missing_preference_images(records: list[dict[str, Any]], base_dir: str | None) -> list[dict[str, Any]]:
    """Image refs that cannot be resolved against the dataset folder."""
    root = Path(base_dir) if base_dir else None
    missing: list[dict[str, Any]] = []
    for record in records:
        pair_id = record.get("pair_id")
        for ref in record.get("images") or []:
            if not isinstance(ref, dict):
                continue
            raw = str(ref.get("path") or "")
            if not raw:
                continue
            path = Path(raw)
            if not path.is_absolute():
                if root is None:
                    missing.append({"pair_id": pair_id, "path": raw, "reason": "missing_base_dir"})
                    continue
                path = root / path
            if not path.is_file():
                missing.append({"pair_id": pair_id, "path": raw, "reason": "missing_file"})
    return missing


def _collator_for(
    processor: Any, tokenizer: Any, max_length: int, base_dir: str | None, *, include_images: bool = True
) -> Qwen35LossMaskedCollator:
    return Qwen35LossMaskedCollator(
        processor,
        tokenizer=tokenizer,
        max_length=max_length,
        include_images=include_images,
        pad_to_multiple_of=8,
        base_dir=base_dir,
        enable_thinking=True,  # always: the plan trains as the model's <think> text
    )


def _collate_pair(
    record: dict[str, Any],
    collator: Qwen35LossMaskedCollator,
    tokenizer: Any,
    plan_weight: float,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
    chosen_sample = pair_sample(record, "chosen")
    rejected_sample = pair_sample(record, "rejected")
    for sample in (chosen_sample, rejected_sample):
        errs = validate_sft_sample_basic(sample)
        if errs:
            raise RTPOTrainingError("invalid_pair_sample", f"{sample['sample_id']}: {errs}")
    chosen = collator([chosen_sample])
    rejected = collator([rejected_sample])
    unlocated = [*chosen.pop("_unlocated", []), *rejected.pop("_unlocated", [])]
    if unlocated:
        raise RTPOTrainingError("unlocated_targets", f"{record.get('pair_id')}: {unlocated[:2]}")

    def side_weights(sample: dict[str, Any], batch: dict[str, Any]) -> dict[str, Any] | None:
        values = pair_token_weights(
            record, sample, tokenizer, plan_weight, target_ids=[int(x) for x in batch["input_ids"][0].tolist()]
        )
        if values is None:
            return None
        import torch

        padded = values + [0.0] * max(0, int(batch["input_ids"].shape[1]) - len(values))
        tensor = torch.tensor([padded[: int(batch["input_ids"].shape[1])]], dtype=torch.float32)
        return {"token_weights": tensor}

    # Each side keeps its own weights; one side without free-form spans must not disable the other.
    weights: dict[str, Any] | None = {
        "chosen": side_weights(chosen_sample, chosen),
        "rejected": side_weights(rejected_sample, rejected),
    }
    if weights["chosen"] is None and weights["rejected"] is None:
        weights = None
    return chosen, rejected, weights


def _stratified_preference_records(records: list[dict[str, Any]], max_cases: int) -> list[dict[str, Any]]:
    """Deterministically cover every failure category and spread across task families."""
    limit = max(0, int(max_cases))
    if limit == 0:
        return []
    if len(records) <= limit:
        return list(records)
    by_category: dict[str, dict[str, list[tuple[int, dict[str, Any]]]]] = {}
    for index, record in enumerate(records):
        meta = record.get("metadata") or {}
        category = str(meta.get("failure_category") or "unknown")
        family = str(meta.get("task_family") or "unknown")
        by_category.setdefault(category, {}).setdefault(family, []).append((index, record))
    categories = sorted(by_category)
    families = {category: sorted(groups) for category, groups in by_category.items()}
    family_positions = {category: {family: 0 for family in families[category]} for category in categories}
    family_cursor = {category: 0 for category in categories}
    selected: list[tuple[int, dict[str, Any]]] = []
    while len(selected) < limit:
        progressed = False
        for category in categories:
            category_families = families[category]
            if not category_families:
                continue
            for _ in range(len(category_families)):
                family = category_families[family_cursor[category] % len(category_families)]
                family_cursor[category] += 1
                position = family_positions[category][family]
                items = by_category[category][family]
                if position >= len(items):
                    continue
                index, record = items[position]
                family_positions[category][family] = position + 1
                selected.append((index, record))
                progressed = True
                break
            if len(selected) >= limit:
                break
        if not progressed:
            break
    selected.sort(key=lambda item: item[0])
    return [record for _, record in selected]


def evaluate_preference_records(
    loaded: Any,
    records: list[dict[str, Any]],
    *,
    max_cases: int = 64,
    max_length: int = 40960,
    plan_weight: float = 1.0,
    base_dir: str | None = None,
    include_images: bool = True,
) -> dict[str, Any]:
    """Tool-selection preference accuracy of a loaded policy on held-out pairs."""
    import torch

    tokenizer = loaded.tokenizer
    processor = loaded.processor
    collator = _collator_for(processor, tokenizer, max_length, base_dir, include_images=include_images)
    scored: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    weighted_pairs = 0
    sampled = _stratified_preference_records(records, max_cases)
    with torch.no_grad(), generation_mode(loaded.model):
        for record in sampled:
            try:
                chosen, rejected, weights = _collate_pair(record, collator, tokenizer, plan_weight)
            except (SequenceTooLongError, RTPOTrainingError) as exc:
                skipped.append({"pair_id": record.get("pair_id"), "error": f"{type(exc).__name__}: {exc}"})
                continue
            device = next(loaded.model.parameters()).device
            batch_chosen = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in chosen.items()}
            batch_rejected = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in rejected.items()}
            weight_chosen = (
                {"token_weights": weights["chosen"]["token_weights"].to(device)}
                if weights and weights.get("chosen")
                else None
            )
            weight_rejected = (
                {"token_weights": weights["rejected"]["token_weights"].to(device)}
                if weights and weights.get("rejected")
                else None
            )
            if weight_chosen is not None or weight_rejected is not None:
                weighted_pairs += 1
            try:
                lc = float(_sequence_logprobs(loaded.model, batch_chosen, weight_chosen)[0].detach().cpu().item())
                lr = float(_sequence_logprobs(loaded.model, batch_rejected, weight_rejected)[0].detach().cpu().item())
            except RTPOTrainingError as exc:
                skipped.append({"pair_id": record.get("pair_id"), "error": f"{type(exc).__name__}: {exc}"})
                continue
            scored.append(
                {
                    "pair_id": record.get("pair_id"),
                    "category": (record.get("metadata") or {}).get("failure_category"),
                    "task_family": (record.get("metadata") or {}).get("task_family"),
                    "chosen_logprob": round(lc, 5),
                    "rejected_logprob": round(lr, 5),
                    "margin": round(lc - lr, 5),
                    "correct": lc > lr,
                }
            )
    total = len(scored)
    correct = sum(1 for item in scored if item["correct"])
    by_category: dict[str, dict[str, Any]] = {}
    for item in scored:
        key = str(item.get("category") or "unknown")
        entry = by_category.setdefault(key, {"total": 0, "correct": 0})
        entry["total"] += 1
        entry["correct"] += int(bool(item["correct"]))
    for entry in by_category.values():
        entry["accuracy"] = round(entry["correct"] / max(1, entry["total"]), 4)
    accuracy = round(correct / max(1, total), 4)
    margin = round(sum(item["margin"] for item in scored) / max(1, total), 5)
    skipped_reasons: dict[str, int] = {}
    for item in skipped:
        reason = str(item.get("error") or "").split(":", 1)[0] or "skipped"
        skipped_reasons[reason] = skipped_reasons.get(reason, 0) + 1
    return {
        "preference_accuracy": accuracy,
        "preference_pairs": total,
        "preference_requested": len(sampled),
        "preference_skipped": len(skipped),
        "preference_skipped_reasons": skipped_reasons,
        "preference_skipped_details": skipped,
        "preference_stratified": bool(max_cases and len(records) > int(max_cases)),
        "preference_plan_token_weight": float(plan_weight),
        "preference_weighted_pairs": weighted_pairs,
        "preference_distribution": {key: int(entry["total"]) for key, entry in sorted(by_category.items())},
        "mean_margin": margin,
        "by_failure_category": by_category,
        "per_case": scored,
    }


class RTPOTrainer(StageTrainer):
    """Resumable offline preference-optimization trainer for Stage 2 (RTPO)."""

    stage = "rtpo"

    def __init__(
        self,
        config: RTPOConfig | dict[str, Any],
        *,
        model_loader: Callable[..., LoadedQwen35] | None = None,
        **shared: Any,
    ):
        super().__init__(config if isinstance(config, RTPOConfig) else RTPOConfig(**config), **shared)
        self.model_loader = model_loader or load_qwen35_model
        self._order: list[int] = []
        self._cursor = 0
        self.reference_state: dict[str, Any] = {}
        self.left_out: dict[str, str] = {}
        self.preference_records: list[dict[str, Any]] = []
        self.eval_records: list[dict[str, Any]] = []
        self.starting_baseline: dict[str, Any] = {}
        self.started_from_base = False
        self.starting_baseline_source = "none"

    def _extra_state(self) -> dict[str, Any]:
        return {
            "order": self._order,
            "cursor": self._cursor,
            "reference_adapter": {k: v.detach().cpu().clone() for k, v in self.reference_state.items()},
            "starting_baseline": dict(self.starting_baseline),
        }

    def _load_extra_state(self, state: dict[str, Any]) -> None:
        if len(state.get("order", [])) != len(self._order):
            raise CheckpointError(
                f"checkpoint was trained on {len(state.get('order', []))} pairs, this run has {len(self._order)}"
            )
        self._order, self._cursor = list(state["order"]), int(state["cursor"])
        if state.get("reference_adapter"):
            self.reference_state = dict(state["reference_adapter"])
        if state.get("starting_baseline"):
            self.starting_baseline = dict(state["starting_baseline"])

    def _next_indices(self, count: int) -> list[int]:
        out: list[int] = []
        while len(out) < count:
            if self._cursor >= len(self._order):
                self.rng_streams["order"].shuffle(self._order)
                self._cursor = 0
            out.append(self._order[self._cursor])
            self._cursor += 1
        return out

    def _set_lr(self, step: int, total_steps: int, warmup_steps: int) -> float:
        from .stage_sft import cosine_lr

        lr = cosine_lr(step, total_steps=total_steps, base_lr=self.config.learning_rate, warmup_steps=warmup_steps)
        for group in self._optimizer.param_groups:
            group["lr"] = lr
        return lr

    def _reference_logprobs(self, batch: dict[str, Any], weights: dict[str, Any] | None) -> Any:
        import torch

        live = adapter_state_dict(self.loaded.model)
        try:
            with torch.no_grad(), generation_mode(self.loaded.model):
                load_adapter_state_dict(self.loaded.model, self.reference_state)
                return _sequence_logprobs(self.loaded.model, batch, weights)
        finally:
            load_adapter_state_dict(self.loaded.model, live)

    def _preference_eval(self) -> dict[str, Any]:
        return evaluate_preference_records(
            self.loaded,
            self.eval_records,
            max_cases=int(self.config.max_eval_cases),
            max_length=int(self.config.max_length),
            plan_weight=float(self.config.plan_token_weight),
            base_dir=self.config.image_base_dir or None,
            include_images=bool(self.config.include_images),
        )

    def _evaluate_rtpo(self) -> dict[str, Any]:
        metrics = self._preference_eval()
        if self.eval_cases:
            text = self._evaluate_text(self.config.max_eval_cases, self.config.eval_max_new_tokens)
            text_summary = {k: v for k, v in text.items() if k not in ("per_case", "simulation")}
            cases = dict(text_summary.get("metric_cases") or {})
            cases["preference_accuracy"] = int(metrics.get("preference_pairs") or 0)
            text_summary["metric_cases"] = cases
            # Keep both SFT behaviour metrics and preference metrics; preference keys never collide.
            metrics = {**metrics, **text_summary}
        return metrics

    def fit(
        self,
        preferences: list[dict[str, Any]],
        *,
        model_id: str = "Qwen/Qwen3.5-0.8B",
        revision: str | None = None,
        local_files_only: bool = False,
        existing_adapter_state: dict[str, Any] | None = None,
        eval_preferences: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Run Stage 2 RTPO; returns metrics, checkpoints and history."""
        try:
            import torch
        except Exception as exc:
            raise RTPOTrainingError("torch_missing", "PyTorch is required for RTPO training.") from exc
        if not preferences:
            raise RTPOTrainingError("empty_dataset", "No RTPO preference pairs supplied.")
        invalid = []
        for i, record in enumerate(preferences):
            errs = validate_preference(record)
            if errs:
                invalid.append(
                    {"index": i, "pair_id": record.get("pair_id") if isinstance(record, dict) else None, "errors": errs}
                )
        if invalid:
            raise RTPOTrainingError(
                "invalid_preferences",
                "RTPO preference pairs failed structural validation.",
                {"count": len(invalid), "first": invalid[:5]},
            )
        train_records = [r for r in preferences if (r.get("metadata") or {}).get("split", "train") == "train"]
        held_records = list(
            eval_preferences or [r for r in preferences if (r.get("metadata") or {}).get("split") == "eval_heldout"]
        )
        if not train_records:
            raise RTPOTrainingError("no_train_preferences", "Preference file has no train-split pairs.")
        if bool(self.config.include_images):
            missing = _missing_preference_images([*train_records, *held_records], self.config.image_base_dir or None)
            if missing:
                raise RTPOTrainingError(
                    "missing_images",
                    "RTPO prefix images are missing; check image_base_dir against the SFT dataset folder.",
                    {"count": len(missing), "first": missing[:5]},
                )
        self.preference_records, self.eval_records = train_records, held_records
        seed = int(self.config.seed)
        self.rng_streams = {"order": python_random(seed, "rtpo", "order")}
        self._order = list(range(len(train_records)))
        self._cursor = len(train_records)
        loader_kwargs: dict[str, Any] = {
            "adapter_mode": self.config.adapter_mode,
            "quantization": self.config.quantization,
            "lora_rank": self.config.lora_rank,
            "lora_alpha": self.config.lora_alpha,
            "lora_dropout": self.config.lora_dropout,
            "include_vision": self.config.include_vision,
            "train_linear_attention": self.config.train_linear_attention,
            "dtype": self.config.dtype,
            "local_files_only": bool(local_files_only),
            "gradient_checkpointing": bool(self.config.gradient_checkpointing),
            "lora_seed": derive_seed(seed, "adapter_init"),
        }
        if existing_adapter_state is not None:
            loader_kwargs["existing_adapter_state"] = existing_adapter_state
        self.loaded = self.model_loader(model_id, revision, **loader_kwargs)
        seed_torch(seed, "rtpo")
        model = self.loaded.model
        tokenizer, processor = self.loaded.tokenizer, self.loaded.processor
        model.train()
        params = trainable_parameters(model)
        if not params:
            raise RTPOTrainingError("no_trainable_parameters", "Loaded model has no trainable parameters.")
        self._optimizer = torch.optim.AdamW(
            params,
            lr=float(self.config.learning_rate),
            weight_decay=float(self.config.weight_decay),
            betas=(0.9, 0.95),
        )
        self._start_loss_scaling()
        if self.config.resume_from:
            self._load_checkpoint(self.config.resume_from)
            if self.starting_baseline:
                self.baseline_metrics = dict(self.starting_baseline)
                self.starting_baseline_source = "checkpoint"
            elif self.baseline_metrics:
                self.starting_baseline_source = "pipeline_fallback"
                print(
                    "[rtpo] WARNING: resumed checkpoint has no saved starting_baseline; using the "
                    "pipeline baseline for the gate (it may come from the base model, not the SFT adapter)."
                )
            else:
                self.starting_baseline_source = "none"
                print(
                    "[rtpo] WARNING: resumed checkpoint has no saved starting_baseline and no pipeline "
                    "baseline; the regression gate has no reference metrics."
                )
        else:
            self.started_from_base = not self.config.start_weights and existing_adapter_state is None
            if self.started_from_base:
                print(
                    "[rtpo] WARNING: no SFT/RTPO adapter was supplied; RTPO is starting from base Qwen with a "
                    "fresh adapter. SFT behaviour preservation is not guaranteed and the gate baseline is "
                    "this fresh model, not an SFT checkpoint."
                )
            if self.config.start_weights:
                start = Path(self.config.start_weights)
                verify(start)
                self._load_weights(start)
                print(f"[rtpo] a new run that starts from the adapter in {start}")
            if existing_adapter_state is not None:
                restored = load_adapter_state_dict(model, existing_adapter_state)
                if restored <= 0:
                    raise RTPOTrainingError("adapter_mismatch", "The previous stage's adapter has no matching layers.")
                self.started_from_base = False
            live_state = adapter_state_dict(model)
            if self.config.reference == "base":
                self.reference_state = {k: torch.zeros_like(v.detach().cpu()) for k, v in live_state.items()}
            else:
                self.reference_state = {k: v.detach().cpu().clone() for k, v in live_state.items()}
            if self.config.regression_gate and (self.eval_cases or self.eval_records):
                # The gate compares against the starting adapter, not the base model baseline.
                baseline: dict[str, Any] = {}
                if self.eval_cases:
                    text_baseline = self._evaluate_text(self.config.max_eval_cases, self.config.eval_max_new_tokens)
                    baseline.update({k: v for k, v in text_baseline.items() if k not in ("per_case",)})
                if self.eval_records:
                    preference_baseline = self._preference_eval()
                    baseline["preference_accuracy"] = preference_baseline["preference_accuracy"]
                    cases = dict(baseline.get("metric_cases") or {})
                    cases["preference_accuracy"] = int(preference_baseline.get("preference_pairs") or 0)
                    baseline["metric_cases"] = cases
                self.starting_baseline = baseline
                self.baseline_metrics = baseline
                self.starting_baseline_source = "computed"
                save_metrics(self.output_dir / "rtpo_starting_baseline.json", baseline)
                print(
                    "[rtpo] starting baseline: "
                    f"sft_accuracy={baseline.get('overall_accuracy')} "
                    f"preference_accuracy={baseline.get('preference_accuracy')}"
                )
        collator = _collator_for(
            processor,
            tokenizer,
            int(self.config.max_length),
            self.config.image_base_dir or None,
            include_images=bool(self.config.include_images),
        )
        total_steps = int(self.config.max_steps)
        warmup_steps = int(round(total_steps * float(self.config.warmup_ratio)))
        accum = max(1, int(self.config.gradient_accumulation_steps))
        device = next(model.parameters()).device
        started = time.time()
        losses: list[float] = []
        margins: list[float] = []
        lrs: list[float] = []
        grad_norms: list[float] = []
        entropy_values: list[float] = []
        micro = 0
        self._optimizer.zero_grad(set_to_none=True)
        skipped = 0
        weighted_pairs = 0
        weighted_sides = 0
        while self.global_step < total_steps and not self.stopped_early:
            index = self._next_indices(1)[0]
            record = train_records[index]
            try:
                chosen, rejected, weights = _collate_pair(
                    record, collator, tokenizer, float(self.config.plan_token_weight)
                )
            except (SequenceTooLongError, RTPOTrainingError) as exc:
                name = str(record.get("pair_id"))
                if name not in self.left_out:
                    self.left_out[name] = str(exc)
                    print(f"[rtpo] WARNING: {name} left out: {exc}")
                skipped += 1
                if skipped >= len(train_records):
                    raise RTPOTrainingError(
                        "no_usable_pairs", "No preference pair can be trained on.", {"left_out": self.left_out}
                    )
                continue
            skipped = 0
            batch_chosen = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in chosen.items()}
            batch_rejected = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in rejected.items()}
            weight_chosen = (
                {"token_weights": weights["chosen"]["token_weights"].to(device)}
                if weights and weights.get("chosen")
                else None
            )
            weight_rejected = (
                {"token_weights": weights["rejected"]["token_weights"].to(device)}
                if weights and weights.get("rejected")
                else None
            )
            if weights:
                weighted_pairs += 1
                weighted_sides += int(weight_chosen is not None) + int(weight_rejected is not None)
            out_of_memory = False
            loss: Any = None
            usable = False
            try:
                ref_chosen = self._reference_logprobs(batch_chosen, weight_chosen)
                ref_rejected = self._reference_logprobs(batch_rejected, weight_rejected)
                policy_chosen = _sequence_logprobs(model, batch_chosen, weight_chosen)
                policy_rejected = _sequence_logprobs(model, batch_rejected, weight_rejected)
                weight = torch.tensor([pair_weight(record, self.config.weighting)], dtype=torch.float32, device=device)
                loss, margin, acc = dpo_loss(
                    policy_chosen,
                    policy_rejected,
                    ref_chosen,
                    ref_rejected,
                    beta=float(self.config.beta),
                    weight=weight,
                    label_smoothing=float(self.config.label_smoothing),
                    loss_type=self.config.loss_type,
                )
                mean_loss = loss.mean()
                value = float(mean_loss.detach().cpu().item())
                usable = self._usable("loss", value)
                if usable:
                    self._scaler.scale(mean_loss / accum).backward()
                    losses.append(value)
                    margins.append(float(margin.mean().detach().cpu().item()))
            except Exception as exc:
                if not is_oom_error(exc):
                    raise
                usable, out_of_memory = False, True
            if out_of_memory:
                self._out_of_memory("a preference pair")
            if usable:
                micro += 1
                if micro % accum != 0:
                    continue
                norm = self._clip_gradients(params)
                usable = norm is not None
            else:
                micro = 0
                norm = None
            self.global_step += 1
            lr = self._set_lr(self.global_step, total_steps, warmup_steps)
            if usable and norm is not None:
                self._apply_gradients()
                grad_norms.append(norm)
            self._optimizer.zero_grad(set_to_none=True)
            lrs.append(lr)
            entry = {
                "step": self.global_step,
                "loss": round(sum(losses[-accum:]) / max(1, min(accum, len(losses))), 5) if usable else None,
                "margin": round(sum(margins[-accum:]) / max(1, min(accum, len(margins))), 5)
                if usable and margins
                else None,
                "lr": lr,
                "grad_norm": grad_norms[-1] if usable and norm is not None else None,
                "pair_id": record.get("pair_id"),
                "category": (record.get("metadata") or {}).get("failure_category"),
                "elapsed_s": round(time.time() - started, 2),
            }
            self.history.append(entry)
            if self.global_step % max(1, int(self.config.log_every)) == 0:
                print(
                    f"[rtpo] step {self.global_step}/{total_steps} loss={entry['loss']} margin={entry['margin']} lr={lr:.2e}"
                )
            if (self.eval_records or self.eval_cases) and self.global_step % max(1, int(self.config.eval_every)) == 0:
                metrics = self._evaluate_rtpo()
                metrics["step"] = self.global_step
                metrics["training_stability"] = training_stability_metrics(
                    losses=losses, entropy_values=entropy_values, grad_norms=grad_norms, lr_values=lrs
                )
                if "overall_accuracy" in metrics and "preference_accuracy" in metrics:
                    score = 0.5 * float(metrics["overall_accuracy"]) + 0.5 * float(metrics["preference_accuracy"])
                elif "overall_accuracy" in metrics:
                    score = float(metrics["overall_accuracy"])
                else:
                    score = float(metrics.get("preference_accuracy", 0.0))
                self._apply_gate(entry, metrics, score)
            if self.global_step % max(1, int(self.config.save_every)) == 0 and self.global_step < total_steps:
                self._save_on_the_way()
        final_ckpt = self._finish()
        metrics_out = {
            "schema": "zion_agent.stage2_rtpo_result.v1",
            "method": "RTPO",
            "objective": "offline process-supervised tool-use preference optimization (DPO-style)",
            "config": self.config.to_dict(),
            "experiment_fingerprint": experiment_fingerprint(self.config.to_dict()),
            "model": self.loaded.summary(),
            "global_step": self.global_step,
            "train_pairs": len(train_records),
            "eval_pairs": len(self.eval_records),
            "left_out": self.left_out,
            "starting_baseline": dict(self.starting_baseline),
            "starting_baseline_source": self.starting_baseline_source,
            "started_from_base": bool(self.started_from_base),
            "token_weighting": {
                "plan_token_weight": float(self.config.plan_token_weight),
                "pairs_with_weights": weighted_pairs,
                "weighted_sides": weighted_sides,
            },
            "stopped_early": self.stopped_early,
            "stop_reason": self.stop_reason,
            "best_checkpoint": self.best_checkpoint,
            "best_metric": self.best_metric,
            "final_checkpoint": str(final_ckpt),
            "stability": training_stability_metrics(
                losses=losses, entropy_values=entropy_values, grad_norms=grad_norms, lr_values=lrs
            ),
            "history": self.history,
            "elapsed_s": round(time.time() - started, 2),
        }
        save_metrics(self.output_dir / "stage2_metrics.json", metrics_out)
        save_metrics(self.output_dir / "rtpo_metrics.json", metrics_out)
        return metrics_out
