"""Run the training stages in order, continuing from the newest valid checkpoint.

SFT teaches tool use from reconstructed trajectories, GRPO improves it in the MuJoCo tool
environment with rewards from the independent verifier, tool_rl goes on with PPO over tool turns,
and rl trains discrete action heads across the robot-agnostic RL environments. Each stage starts
from the adapter of the one before.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..perception.base import SegmentationProvider
from ..resources import release_memory
from .checkpointing import STAGES, Checkpoint, CheckpointStore, Hub, HuggingFaceHub
from .evaluation import EvalCase, build_evaluation_suite, evaluate_suite, make_qwen35_generate_fn, save_metrics
from .physical_reasoning import generate_physical_reasoning_rows
from .prompt_variation import PromptVariationStore, build_prompt_variation_set
from .qwen35_model import load_qwen35_model
from .settings import TrainingConfig
from .sft_formatting import build_sft_sample_set
from .trajectories import digest, software_versions


class PipelineError(Exception):
    """The run cannot start or continue with this configuration."""


@dataclass
class TrainingData:
    """Everything the stages read."""

    sft_samples: list[dict[str, Any]]
    eval_cases: list[EvalCase]
    variations: PromptVariationStore
    dataset_dir: Path
    dataset_revision: str
    counts: dict[str, int]


def prepare_data(cfg: TrainingConfig, root: str | Path = ".") -> TrainingData:
    """Turn reconstructed trajectories into SFT samples and held-out evaluation cases.

    Raises:
        PipelineError: the dataset is missing or was not segmented by SAM 3.1.
    """
    dataset = Path(root) / cfg.data.dataset_dir
    if not (dataset / "sft.jsonl").is_file() or not (dataset / "provenance.json").is_file():
        raise PipelineError(f"No reconstructed dataset in {dataset}. Run: python scripts/trajectories.py rebuild")
    provenance = json.loads((dataset / "provenance.json").read_text(encoding="utf-8"))
    if cfg.data.require_sam31 and not provenance["all_sam31"]:
        raise PipelineError("The dataset contains detections that do not come from SAM 3.1.")
    rows = [json.loads(line) for line in (dataset / "sft.jsonl").read_text(encoding="utf-8").splitlines()]
    if cfg.data.max_train_rows:
        rows = rows[: cfg.data.max_train_rows]
    variations = PromptVariationStore(build_prompt_variation_set())
    physical = generate_physical_reasoning_rows(seed=cfg.seed, n_per_type=cfg.data.physical_rows_per_type)
    held_out = [r for r in physical if r["split"] == "eval_heldout"]
    if not held_out:
        raise PipelineError("data.physical_rows_per_type is too small to hold out evaluation rows")
    samples = build_sft_sample_set(
        rows,
        variation_store=variations,
        physical_rows=physical,
        include_images=cfg.data.include_images,
        base_dir=dataset,
        languages=tuple(cfg.data.languages),
        variants_per_task=cfg.data.variants_per_task,
        auxiliary_ratio=cfg.data.auxiliary_ratio,
        max_auxiliary=cfg.data.max_auxiliary,
        seed=cfg.seed,
    )
    cases = build_evaluation_suite(held_out)
    return TrainingData(
        samples["samples"],
        cases,
        variations,
        dataset,
        provenance["dataset_revision"],
        {"trajectories": len(rows), "eval_cases": len(cases), **samples["counts"]},
    )


def run_identity(cfg: TrainingConfig, dataset_revision: str) -> dict[str, Any]:
    """Values stored in every checkpoint to decide whether it fits this run."""
    from ..agent.prompt_files import load_prompt

    model = cfg.model
    return {
        "model_id": model.model_id,
        "model_revision": model.revision,
        "adapter": {
            "mode": cfg.sft.adapter_mode,
            "rank": model.lora_rank,
            "alpha": model.lora_alpha,
            "vision": model.include_vision,
            "linear_attention": model.train_linear_attention,
        },
        "dataset_revision": dataset_revision,
        "prompt": load_prompt("qwen35").revision,
        "config": digest({k: v for k, v in cfg.to_dict().items() if k not in ("checkpoint", "output_dir")}),
        "versions": software_versions(),
    }


def read_secret(name: str) -> str:
    """Read a credential from the environment or from Colab Secrets; never from a file."""
    value = os.environ.get(name, "").strip()
    if value:
        return value
    try:
        from google.colab import userdata
    except ImportError:
        return ""
    return str(userdata.get(name) or "").strip()


def open_checkpoints(cfg: TrainingConfig, dataset_revision: str, hub: Hub | None = None) -> CheckpointStore:
    """Create the run's checkpoint store, connected to the Hub when a repository is configured."""
    settings = cfg.checkpoint
    if hub is None and settings.hf_repo_id:
        hub = HuggingFaceHub(
            settings.hf_repo_id,
            read_secret(settings.token_env),
            prefix=f"{cfg.run_name}/checkpoints",
            private=settings.private,
        )
    return CheckpointStore(
        Path(cfg.output_dir) / "checkpoints", run_identity(cfg, dataset_revision), hub=hub, keep_last=settings.keep_last
    )


def _baseline(cfg: TrainingConfig, data: TrainingData, loader: Callable[..., Any]) -> dict[str, Any]:
    path = Path(cfg.output_dir) / "baseline_eval.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    # A freshly initialised adapter leaves the base model's output unchanged.
    loaded = loader(
        cfg.model.model_id,
        cfg.model.revision,
        adapter_mode="lora",
        lora_dropout=0.0,
        dtype=cfg.model.dtype,
        local_files_only=cfg.model.local_files_only,
        gradient_checkpointing=False,
    )
    generate = make_qwen35_generate_fn(loaded, max_new_tokens=cfg.eval.max_new_tokens)
    metrics = evaluate_suite(data.eval_cases, generate, max_cases=cfg.eval.max_cases)
    del loaded, generate
    release_memory()
    save_metrics(path, metrics)
    return metrics


def _adapter_of(checkpoint: Path) -> dict[str, Any]:
    import torch

    return torch.load(checkpoint / "adapter_state.pt", map_location="cpu", weights_only=True)


def _previous_stop(checkpoint: Checkpoint) -> str:
    state = json.loads((checkpoint.path / "trainer_state.json").read_text(encoding="utf-8"))
    return str(state.get("stop_reason") or "")


def run_pipeline(
    cfg: TrainingConfig,
    data: TrainingData,
    *,
    sam: SegmentationProvider | None = None,
    model_loader: Callable[..., Any] = load_qwen35_model,
    hub: Hub | None = None,
    trainer_options: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run or resume the configured stages and return their results.

    Args:
        sam: Segmentation used by GRPO's ``localize_object``; required for a real run.
        model_loader, hub, trainer_options: Replacements used by tests.
    """
    from .stage_grpo import GRPOTrainer
    from .stage_rl import GeneralRLTrainer
    from .stage_sft import SFTTrainer
    from .stage_tool_rl import ToolRLTrainer

    if cfg.sft.adapter_mode == "full" and len(cfg.stages) > 1:
        raise PipelineError("Full fine-tuning supports the sft stage only; the others need an adapter.")
    if {"grpo", "tool_rl"} & set(cfg.stages) and cfg.data.require_sam31 and sam is None:
        raise PipelineError("GRPO and tool_rl need a SAM 3.1 provider for localize_object.")
    store = open_checkpoints(cfg, data.dataset_revision, hub)
    start = store.resolve(cfg.checkpoint.resume)
    result: dict[str, Any] = {
        "config": cfg.to_dict(),
        "identity": store.identity,
        "data": data.counts,
        "resumed_from": start.ref if start else "",
        "stages": {},
        "stopped": "",
    }
    if start and cfg.checkpoint.resume == "auto" and _previous_stop(start):
        result["stopped"] = f"{start.stage}: {_previous_stop(start)}"
        print(
            f"The run already stopped at {start.ref} ({_previous_stop(start)}). Set checkpoint.resume to a "
            "specific checkpoint, or change run_name, to continue anyway."
        )
        return result
    baseline = _baseline(cfg, data, model_loader) if cfg.eval.baseline else {}
    adapter: dict[str, Any] | None = None
    final = start.path if start else None
    for name in cfg.stages:
        if start and (STAGES.index(start.stage) > STAGES.index(name) or (start.stage == name and start.complete)):
            adapter = _adapter_of(start.path)
            continue
        resume = str(start.path) if start and start.stage == name else ""
        stage_cfg = cfg.stage(name, resume_from=resume, image_base_dir=str(data.dataset_dir))
        shared: dict[str, Any] = {
            "checkpoints": store,
            "eval_cases": data.eval_cases,
            "baseline_metrics": baseline,
            "model_loader": model_loader,
            **(trainer_options or {}).get(name, {}),
        }
        source: dict[str, Any] = {
            "model_id": cfg.model.model_id,
            "revision": cfg.model.revision,
            "local_files_only": cfg.model.local_files_only,
        }
        if name == "sft":
            outcome = SFTTrainer(stage_cfg, **shared).fit(data.sft_samples, **source)
        elif name == "rl":
            outcome = GeneralRLTrainer(stage_cfg, replay_samples=data.sft_samples, **shared).fit(
                existing_adapter_state=adapter, **source
            )
        else:
            trainer = {"grpo": GRPOTrainer, "tool_rl": ToolRLTrainer}[name]
            outcome = trainer(stage_cfg, sam=sam, **shared).fit(
                variation_store=data.variations,
                replay_samples=data.sft_samples,
                existing_adapter_state=adapter,
                **source,
            )
        release_memory()
        final = Path(outcome["final_checkpoint"])
        result["stages"][name] = {k: v for k, v in outcome.items() if k != "history"}
        if outcome["stopped_early"]:
            result["stopped"] = f"{name}: {outcome['stop_reason']}"
            break
        if cfg.sft.adapter_mode != "full":
            adapter = _adapter_of(final)
    result["final_checkpoint"] = str(final or "")
    # Before the upload, which can fail: hours of results must not depend on the network.
    save_metrics(Path(cfg.output_dir) / "pipeline_result.json", result)
    store.flush()
    return result


def export_final(cfg: TrainingConfig, result: dict[str, Any], hub: Hub | None = None) -> Path:
    """Collect the final weights and metrics in one folder and publish it when configured."""
    source = Path(result["final_checkpoint"])
    if not source.is_dir():
        raise PipelineError("There is no final checkpoint to export.")
    out = Path(cfg.output_dir) / "final"
    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(source, out, ignore=shutil.ignore_patterns("optimizer.pt", "rng.pt"))
    for name in ("pipeline_result.json", "baseline_eval.json"):
        if (Path(cfg.output_dir) / name).is_file():
            shutil.copy2(Path(cfg.output_dir) / name, out / name)
    if hub is None and cfg.checkpoint.hf_repo_id:
        hub = HuggingFaceHub(
            cfg.checkpoint.hf_repo_id,
            read_secret(cfg.checkpoint.token_env),
            prefix=cfg.run_name,
            private=cfg.checkpoint.private,
        )
    if hub is not None:
        hub.upload(out, "final")
    return out
