"""Checkpoint inspection, merging and cross-stage interoperability helpers.

Every stage writes adapter weights plus tokenizer, chat template metadata, adapter config,
optimizer/scaler/RNG state and stage provenance.  This module documents and implements the
supported transitions between stages and can merge a LoRA checkpoint into a base model folder.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from .checkpointing import TOOL_STAGES, CheckpointError, verify, verify_tool_user

SUPPORTED_TRANSITIONS = {
    "base->sft": True,
    "base->rtpo": True,
    "base->rl": True,
    "sft->sft": True,
    "sft->rtpo": True,
    "sft->rl": True,
    "rtpo->rtpo": True,
    "rtpo->tool_rl": True,
    "rtpo->rl": True,
    "tool_rl->tool_rl": True,
    "tool_rl->rl": True,
    "rl->rl": True,
    "sft->merged_model": True,
    "rtpo->merged_model": True,
    "tool_rl->merged_model": True,
    "merged_model->new_adapter": True,
    "rl->tool_stage": False,  # RL moves the arm with action heads; point INITIAL_CHECKPOINT at sft/rtpo instead
}


def inspect_checkpoint(path: str | Path) -> dict[str, Any]:
    """Read verified checkpoint metadata without loading model weights."""
    folder = Path(path)
    manifest = verify(folder)
    metadata_files = (
        "adapter_config.json",
        "stage_metadata.json",
        "tokenizer_state.json",
        "trainer_state.json",
        "checkpoint_metadata.json",
    )
    metadata: dict[str, Any] = {}
    for name in metadata_files:
        file = folder / name
        if file.is_file():
            try:
                metadata[name.removesuffix(".json")] = json.loads(file.read_text(encoding="utf-8"))
            except ValueError:
                metadata[name.removesuffix(".json")] = {"_error": "invalid_json"}
    stage = str(manifest.get("stage"))
    return {
        "ok": True,
        "path": str(folder),
        "stage": stage,
        "step": int(manifest.get("step", 0)),
        "complete": bool(manifest.get("complete")),
        "tool_user": stage in TOOL_STAGES,
        "has_adapter": (folder / "adapter_state.pt").is_file(),
        "has_model_folder": (folder / "model").is_dir(),
        "has_optimizer": (folder / "optimizer.pt").is_file(),
        "has_rng": (folder / "rng.pt").is_file(),
        "has_tokenizer": (folder / "tokenizer").is_dir() or (folder / "tokenizer_state.json").is_file(),
        "has_chat_template": (folder / "chat_template.jinja").is_file()
        or bool((metadata.get("tokenizer_state") or {}).get("chat_template_sha256")),
        "base_model_id": (metadata.get("stage_metadata") or {}).get("base_model_id")
        or (metadata.get("adapter_config") or {}).get("base_model_id"),
        "base_model_revision": (metadata.get("stage_metadata") or {}).get("base_model_revision")
        or (metadata.get("adapter_config") or {}).get("base_model_revision"),
        "previous_stage": (metadata.get("stage_metadata") or {}).get("previous_stage", ""),
        "dataset_revision": (metadata.get("stage_metadata") or {}).get("dataset_revision", ""),
        "limitations": (metadata.get("stage_metadata") or {}).get("limitations") or [],
        "metadata": metadata,
    }


def transition_supported(source_stage: str, target_stage: str) -> bool:
    if source_stage == "rl" and target_stage in TOOL_STAGES:
        return False
    key = f"{source_stage or 'base'}->{target_stage or 'base'}"
    if key in SUPPORTED_TRANSITIONS:
        return bool(SUPPORTED_TRANSITIONS[key])
    return True


def check_transition(source: str | Path | None, target_stage: str) -> dict[str, Any]:
    """Check that a checkpoint can start ``target_stage`` (adapter compatibility is checked later)."""
    if not source:
        return {"ok": True, "source": "base", "target": target_stage, "reason": "fresh adapter from base Qwen"}
    info = inspect_checkpoint(source)
    source_stage = info["stage"]
    ok = transition_supported(source_stage, target_stage)
    if target_stage in TOOL_STAGES and source_stage != "base":
        try:
            verify_tool_user(source)
        except CheckpointError as exc:
            ok = False
            return {"ok": False, "source": source_stage, "target": target_stage, "reason": str(exc)}
    return {
        "ok": ok,
        "source": source_stage,
        "target": target_stage,
        "reason": "" if ok else f"{source_stage} checkpoints cannot be used as a tool-use adapter for {target_stage}",
    }


def merge_checkpoint_to_model(
    checkpoint: str | Path,
    out_dir: str | Path,
    *,
    base_model_id: str,
    base_revision: str,
    model_loader: Callable[..., Any] | None = None,
    local_files_only: bool = False,
) -> dict[str, Any]:
    """Merge a LoRA tool-use checkpoint into the base Qwen model and save a standalone model folder.

    This is useful for endpoint deployment or to continue with a completely new adapter. It does
    not train anything. The merged folder can be used as ``MODEL_ID``/``model_id`` for a new run
    with a fresh adapter; ``load_qwen35_model`` still verifies the Qwen3.5 architecture.
    """
    import torch

    from .checkpointing import verify_tool_user
    from .lora_adapter import load_adapter_state_dict, merge_lora

    folder = Path(checkpoint)
    verify_tool_user(folder)
    info = inspect_checkpoint(folder)
    if not info["has_adapter"]:
        raise CheckpointError(f"{folder} has no adapter_state.pt to merge")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if model_loader is None:
        from .qwen35_model import load_qwen35_model

        model_loader = load_qwen35_model
    adapter_config = (info.get("metadata") or {}).get("adapter_config") or {}
    loaded = model_loader(
        base_model_id,
        base_revision,
        adapter_mode="lora",
        lora_rank=int(adapter_config.get("rank") or 16),
        lora_alpha=float(adapter_config.get("alpha") or 32.0),
        lora_dropout=0.0,
        include_vision=bool(adapter_config.get("include_vision", True)),
        train_linear_attention=bool(adapter_config.get("train_linear_attention", True)),
        dtype="auto",
        local_files_only=bool(local_files_only),
        gradient_checkpointing=False,
    )
    state = torch.load(folder / "adapter_state.pt", map_location="cpu", weights_only=True)
    load_adapter_state_dict(loaded.model, state)
    merge_lora(loaded.model)
    loaded.model.save_pretrained(str(out))
    tokenizer = getattr(loaded, "tokenizer", None)
    if tokenizer is not None:
        tokenizer.save_pretrained(str(out))
    (out / "merged_from_checkpoint.json").write_text(
        json.dumps(
            {
                "schema": "zion_agent.merged_model.v1",
                "source_checkpoint": str(folder),
                "source_stage": info["stage"],
                "source_step": info["step"],
                "base_model_id": base_model_id,
                "base_model_revision": base_revision,
                "note": "Merged LoRA weights. Continue training by loading this folder as MODEL_ID with a fresh adapter.",
            },
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    return {"ok": True, "output_dir": str(out), "source_stage": info["stage"], "source_step": info["step"]}
