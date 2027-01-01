"""Run the training stages in order, continuing from the newest valid checkpoint.

SFT teaches tool use from reconstructed trajectories, GRPO improves it in the MuJoCo tool
environment with rewards from the independent verifier, and rl trains discrete action heads
across the robot-agnostic Menagerie environments. Each stage starts from the adapter of the one
before.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..perception.base import SegmentationProvider
from ..resources import release_memory
from .checkpointing import STAGE_ORDER, Checkpoint, CheckpointStore, Hub, HuggingFaceHub, verify_tool_user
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
    rtpo_preferences: list[dict[str, Any]] = field(default_factory=list)
    rtpo_eval_preferences: list[dict[str, Any]] = field(default_factory=list)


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
    compliant = [r for r in rows if (r.get("metadata") or {}).get("protocol_compliant") is True]
    if cfg.data.prefer_protocol_compliant and compliant:
        rows = compliant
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
    # Held-out recorded trajectories (never trained on) are the multimodal evidence the suite was missing.
    heldout_file = dataset / "sft" / "eval_heldout.jsonl"
    if heldout_file.is_file():
        from .evaluation import trajectory_eval_cases

        heldout_rows = [json.loads(line) for line in heldout_file.read_text(encoding="utf-8").splitlines() if line]
        cases = [*cases, *trajectory_eval_cases(heldout_rows, base_dir=dataset)]
    prefs: list[dict[str, Any]] = []
    eval_prefs: list[dict[str, Any]] = []
    prefs_file = Path(root) / cfg.rtpo.preferences_file
    if prefs_file.is_file():
        from .rtpo_data import load_preferences

        records = load_preferences(prefs_file)
        prefs = [r for r in records if (r.get("metadata") or {}).get("split", "train") == "train"]
        eval_prefs = [r for r in records if (r.get("metadata") or {}).get("split") == "eval_heldout"]
    return TrainingData(
        samples["samples"],
        cases,
        variations,
        dataset,
        provenance["dataset_revision"],
        {
            "trajectories": len(rows),
            "protocol_compliant_available": len(compliant),
            "eval_cases": len(cases),
            "rtpo_pair_count": len(prefs) + len(eval_prefs),
            **samples["counts"],
        },
        rtpo_preferences=prefs,
        rtpo_eval_preferences=eval_prefs,
    )


def prepare_rtpo_data(cfg: TrainingConfig, root: str | Path = ".") -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load RTPO train/eval preference pairs from the configured dataset."""
    from .rtpo_data import RTPODataError, load_preferences

    path = Path(root) / cfg.rtpo.preferences_file
    if not path.is_file():
        raise PipelineError(
            f"No RTPO preference dataset in {path}. Build it with: python scripts/datasets.py rtpo --rows <sft.jsonl> --out runtime/datasets/rtpo"
        )
    try:
        records = load_preferences(path)
    except RTPODataError as exc:
        raise PipelineError(str(exc)) from exc
    train = [r for r in records if (r.get("metadata") or {}).get("split", "train") == "train"]
    held = [r for r in records if (r.get("metadata") or {}).get("split") == "eval_heldout"]
    if not train:
        raise PipelineError("The RTPO dataset has no train-split preference pairs.")
    return train, held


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
        "prompt": load_prompt("agent").revision,
        # ``stages`` only selects which stage this invocation runs; running Stage 2 and then
        # Stage 3 separately must not warn that the same run changed its training config.
        "config": digest({k: v for k, v in cfg.to_dict().items() if k not in ("checkpoint", "output_dir", "stages")}),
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
    generate = make_qwen35_generate_fn(loaded, max_new_tokens=cfg.eval.max_new_tokens, processor=loaded.processor)
    metrics = evaluate_suite(data.eval_cases, generate, max_cases=cfg.eval.max_cases)
    del loaded, generate
    release_memory()
    save_metrics(path, metrics)
    return metrics


def _adapter_of(checkpoint: Path) -> dict[str, Any]:
    import torch

    return torch.load(checkpoint / "adapter_state.pt", map_location="cpu", weights_only=True)


def _checkpoint_adapter(source: str, store: CheckpointStore) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Load an adapter state and metadata from a checkpoint folder or checkpoint reference."""
    import torch

    text = str(source or "").strip()
    if not text:
        return None, {}
    candidates = [Path(text), store.root / text, Path(store.root) / text]
    folder = next(
        (candidate for candidate in candidates if candidate.is_dir() and (candidate / "manifest.json").is_file()), None
    )
    if folder is None:
        # Try the checkpoint store (also consults the Hub when configured).
        try:
            checkpoint = store.load(text)
            folder = checkpoint.path
        except Exception as exc:
            raise PipelineError(f"initial_checkpoint {text!r} is not a readable checkpoint folder: {exc}") from exc
    verify_tool_user(folder)
    state_path = folder / "adapter_state.pt"
    if not state_path.is_file():
        raise PipelineError(
            f"{folder} has no adapter_state.pt; merged/full models need explicit conversion to an adapter."
        )
    state = torch.load(state_path, map_location="cpu", weights_only=True)
    metadata: dict[str, Any] = {}
    for name in ("stage_metadata.json", "trainer_state.json", "adapter_config.json"):
        file = folder / name
        if file.is_file():
            try:
                metadata[name.removesuffix(".json")] = json.loads(file.read_text(encoding="utf-8"))
            except ValueError:
                pass
    stage = str((metadata.get("stage_metadata") or {}).get("stage") or folder.parent.name)
    return dict(state), {"previous_stage": stage, "previous_checkpoint": str(folder), "source": text}


def _previous_stop(checkpoint: Checkpoint) -> str:
    state = json.loads((checkpoint.path / "trainer_state.json").read_text(encoding="utf-8"))
    return str(state.get("stop_reason") or "")


def _stage_total_steps(cfg: TrainingConfig, name: str) -> int:
    """Configured final step of one stage, used to decide whether a completed checkpoint continues."""
    if name == "sft":
        return int(cfg.sft.max_steps)
    if name == "rtpo":
        return int(cfg.rtpo.max_steps)
    if name == "grpo":
        return int(cfg.grpo.max_steps)
    if name == "tool_rl":
        return int(cfg.rl_tool.max_steps)
    if name == "rl":
        return int(cfg.rl.total_steps)
    return 0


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
    from .stage_rtpo import RTPOTrainer
    from .stage_sft import SFTTrainer
    from .stage_tool_rl import ToolRLTrainer

    if cfg.sft.adapter_mode == "full" and len(cfg.stages) > 1:
        raise PipelineError("Full fine-tuning supports the sft stage only; the others need an adapter.")
    if {"grpo", "tool_rl"} & set(cfg.stages) and cfg.data.require_sam31:
        from ..perception.base import is_sam31_provider

        if not is_sam31_provider(sam):
            raise PipelineError(
                "GRPO and tool-calling RL need a SAM 3.1 provider for localize_object (fallback/mock is test-only)."
            )
    if "tool_rl" in cfg.stages and not cfg.rl_tool.allow_training_rollouts:
        raise PipelineError("tool_rl needs rl_tool.allow_training_rollouts=True (explicit training opt-in).")
    if "rtpo" in cfg.stages and not data.rtpo_preferences:
        data.rtpo_preferences, data.rtpo_eval_preferences = prepare_rtpo_data(cfg)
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
    previous_meta: dict[str, Any] = {}
    if start is None and cfg.checkpoint.initial_checkpoint:
        adapter, previous_meta = _checkpoint_adapter(cfg.checkpoint.initial_checkpoint, store)
    if start is not None and cfg.stages and STAGE_ORDER.get(start.stage, 1) < STAGE_ORDER.get(cfg.stages[0], 1):
        # Selecting a later stage alone resumes from the adapter of an earlier completed stage
        # (for example SFT adapter -> RTPO, or RTPO adapter -> RL) in the same run directory.
        adapter = _adapter_of(start.path)
        previous_meta = {"previous_stage": start.stage, "previous_checkpoint": str(start.path), "source": start.ref}
    final = start.path if start else None
    for name in cfg.stages:
        # A completed stage starts again only when the configuration asks for more steps than the
        # checkpoint reached (for example continuing SFT from 120 to a full 220-step epoch).
        continuing = bool(
            start and start.stage == name and start.complete and _stage_total_steps(cfg, name) > start.step
        )
        if (
            start
            and not continuing
            and (STAGE_ORDER.get(start.stage, 1) > STAGE_ORDER.get(name, 1) or (start.stage == name and start.complete))
        ):
            adapter = _adapter_of(start.path)
            previous_meta = {"previous_stage": start.stage, "previous_checkpoint": str(start.path), "source": start.ref}
            continue
        resume = str(start.path) if start and start.stage == name else ""
        stage_cfg = cfg.stage(name, resume_from=resume, image_base_dir=str(data.dataset_dir))
        shared: dict[str, Any] = {
            "checkpoints": store,
            "eval_cases": data.eval_cases,
            "baseline_metrics": baseline,
            "model_loader": model_loader,
            "previous_stage_metadata": {
                **previous_meta,
                "dataset_config": cfg.data.to_dict(),
                "dataset_revision": data.dataset_revision,
            },
            **(trainer_options or {}).get(name, {}),
        }
        source: dict[str, Any] = {
            "model_id": cfg.model.model_id,
            "revision": cfg.model.revision,
            "local_files_only": cfg.model.local_files_only,
        }
        if name == "sft":
            outcome = SFTTrainer(stage_cfg, **shared).fit(data.sft_samples, existing_adapter_state=adapter, **source)
        elif name == "rtpo":
            if not resume and adapter is None and not getattr(stage_cfg, "start_weights", ""):
                print("[pipeline] WARNING: RTPO has no SFT/RTPO adapter; starting from base Qwen with a fresh adapter.")
            outcome = RTPOTrainer(stage_cfg, **shared).fit(
                data.rtpo_preferences,
                existing_adapter_state=adapter,
                eval_preferences=data.rtpo_eval_preferences,
                **source,
            )
        elif name == "grpo":
            outcome = GRPOTrainer(stage_cfg, sam=sam, **shared).fit(
                variation_store=data.variations,
                replay_samples=data.sft_samples,
                existing_adapter_state=adapter,
                **source,
            )
        elif name == "tool_rl":
            outcome = ToolRLTrainer(stage_cfg, sam=sam, **shared).fit(
                variation_store=data.variations,
                replay_samples=data.sft_samples,
                existing_adapter_state=adapter,
                **source,
            )
        else:
            outcome = GeneralRLTrainer(stage_cfg, replay_samples=data.sft_samples, **shared).fit(
                existing_adapter_state=adapter, **source
            )
        release_memory()
        final = Path(outcome["final_checkpoint"])
        result["stages"][name] = {k: v for k, v in outcome.items() if k != "history"}
        if outcome["stopped_early"]:
            result["stopped"] = f"{name}: {outcome['stop_reason']}"
            break
        if cfg.sft.adapter_mode != "full":
            adapter = _adapter_of(final)
            previous_meta = {"previous_stage": name, "previous_checkpoint": str(final), "source": "pipeline"}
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
