"""Three-stage Qwen3.5 robotics training pipeline orchestrator.

Runs Stage 1 (optimized tool-use SFT), Stage 2 (GRPO with verifier-backed
rewards), and Stage 3 (general PPO over robot-agnostic MuJoCo/Menagerie
environments) with explicit stage toggles, checkpoint/resume, held-out
evaluation, regression gates and optional Hugging Face upload.

All user-configurable values are supplied as a plain dict (the notebook's first
cell builds it); credentials are passed separately or read from environment
variables/Colab Secrets and are never written to configs, logs or checkpoints.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Callable

from .evaluation import (
    build_evaluation_suite,
    experiment_fingerprint,
    load_metrics,
    make_qwen35_generate_fn,
    evaluate_suite,
    save_metrics,
)
from .physical_reasoning import (
    evaluate_physical_answer,
    generate_physical_reasoning_rows,
    write_physical_reasoning_dataset,
)
from .prompt_variation import PromptVariationStore, build_prompt_variation_set, write_prompt_variation_set
from .qwen35_model import MODEL_CANDIDATES, QWEN35_08B, load_qwen35_model
from .sft_formatting import build_sft_sample_set


class PipelineError(Exception):
    """Structured pipeline error."""

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}


DEFAULT_PIPELINE_CONFIG: dict[str, Any] = {
    "run_name": "qwen35_robotics_three_stage",
    "seed": 3407,
    "model_id": QWEN35_08B,
    "model_revision": None,
    "output_root": "outputs/qwen35_three_stage",
    "stages": {"sft": True, "grpo": True, "rl": True},
    "smoke": False,
    "sft": {
        "max_steps": 100, "per_device_batch_size": 1, "gradient_accumulation_steps": 4,
        "learning_rate": 2e-4, "weight_decay": 0.01, "grad_clip": 1.0, "warmup_ratio": 0.05,
        "max_length": 2048, "adapter_mode": "lora", "adapter_backend": "internal",
        "lora_rank": 16, "lora_alpha": 32.0, "lora_dropout": 0.05, "include_vision": True,
        "train_linear_attention": True, "quantization": "none", "dtype": "auto",
        "save_every": 25, "eval_every": 25, "log_every": 5, "auxiliary_ratio": 0.15,
        "variants_per_task": 2, "include_images": False, "regression_gate": True,
    },
    "grpo": {
        "max_steps": 20, "group_size": 4, "max_turns": 8, "max_new_tokens": 192,
        "max_prompt_tokens": 4096, "max_tools": 16, "learning_rate": 2e-5,
        "weight_decay": 0.01, "grad_clip": 1.0, "clip_eps": 0.2, "kl_coef": 0.02,
        "entropy_coef": 0.005, "replay_weight": 0.1, "epochs_per_group": 2,
        "temperature": 0.8, "top_p": 0.95, "save_every": 5, "eval_every": 5,
        "log_every": 1, "enable_thinking": False, "randomize_objects": True,
        "regression_gate": True,
    },
    "rl": {
        "total_steps": 128, "rollout_steps": 32, "epochs": 3, "minibatch_size": 16,
        "learning_rate": 1e-4, "weight_decay": 0.01, "grad_clip": 1.0, "clip_eps": 0.2,
        "entropy_coef": 0.01, "value_coef": 0.5, "kl_coef": 0.02, "replay_weight": 0.05,
        "n_bins": 5, "action_mode": "joint_delta", "control_dt": 0.02,
        "max_episode_steps": 40, "max_prompt_tokens": 1024, "save_every": 16,
        "eval_every": 32, "log_every": 8, "regression_gate": True,
        "train_envs": [
            {"task": "reach", "robot_model": "rebot_b601_rs"},
            {"task": "reach_sorting", "robot_model": "rebot_b601_rs"},
        ],
        "eval_envs": [
            {"task": "reach", "robot_model": "rebot_b601_rs"},
            {"task": "reach_sorting", "robot_model": "rebot_b601_rs"},
        ],
    },
    "data": {
        "sft_jsonl": "datasets/grpo_dataset_v2/sft.jsonl",
        "prompts_json": "datasets/grpo_dataset_v2_prompts.json",
        "physical_seed": 3407,
        "physical_n_per_type": 12,
        "physical_robots": None,
        "max_train_rows": None,
        "max_auxiliary": 400,
        "variants_per_task": 2,
        "auxiliary_ratio": 0.15,
    },
    "eval": {
        "max_cases": 64,
        "max_new_tokens": 64,
        "baseline_before_stage1": True,
        "regression_thresholds": {},
    },
    "upload": {
        "hf_repo_id": "",
        "hf_private": True,
        "push_dataset_repo_id": "",
        "push_adapter": True,
    },
    "secrets": {
        "hf_token_env": "HF_TOKEN",
        "github_public_token_env": "GITHUB_TOKEN",
        "github_private_token_env": "GITHUB_PRIVATE_TOKEN",
    },
}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def normalize_pipeline_config(config: dict[str, Any] | None) -> dict[str, Any]:
    cfg = deep_merge(DEFAULT_PIPELINE_CONFIG, dict(config or {}))
    if cfg["model_id"] not in MODEL_CANDIDATES:
        # Custom model ids are allowed but must still pass Qwen3.5 architecture checks.
        pass
    if not isinstance(cfg.get("stages"), dict):
        raise PipelineError("invalid_stages", "config.stages must be a dict of stage toggles.")
    return cfg


def _read_secret(env_name: str) -> str:
    value = os.environ.get(str(env_name), "").strip()
    if value:
        return value
    try:
        from google.colab import userdata  # type: ignore
        v = userdata.get(str(env_name))
        return str(v or "").strip()
    except Exception:
        return ""


def _resolve_path(path: str | Path, root: str | Path | None = None) -> Path:
    p = Path(str(path))
    if p.is_absolute():
        return p
    if root is not None:
        cand = Path(str(root)) / p
        if cand.exists():
            return cand
    return p


def prepare_data(config: dict[str, Any], *, repo_root: str | Path | None = None,
                 output_dir: str | Path | None = None) -> dict[str, Any]:
    """Build prompt variations, physical-reasoning data, SFT samples and eval cases."""
    cfg = normalize_pipeline_config(config)
    data_cfg = dict(cfg["data"])
    out_dir = Path(output_dir or Path(cfg["output_root"]) / "data")
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts_path = _resolve_path(data_cfg["prompts_json"], repo_root)
    sft_path = _resolve_path(data_cfg["sft_jsonl"], repo_root)
    if not prompts_path.is_file():
        raise PipelineError("missing_prompts", f"Prompt variation source not found: {prompts_path}")
    if not sft_path.is_file():
        raise PipelineError("missing_sft", f"SFT dataset not found: {sft_path}")

    variations = write_prompt_variation_set(prompts_path, out_dir / "prompt_variations.json")
    variation_store = PromptVariationStore(variations)

    physical_rows = generate_physical_reasoning_rows(
        seed=int(data_cfg.get("physical_seed", cfg["seed"])),
        n_per_type=int(data_cfg.get("physical_n_per_type", 12)),
        robots=data_cfg.get("physical_robots"),
    )
    physical_manifest = write_physical_reasoning_dataset(
        out_dir / "physical_reasoning", seed=int(data_cfg.get("physical_seed", cfg["seed"])),
        n_per_type=int(data_cfg.get("physical_n_per_type", 12)),
        robots=data_cfg.get("physical_robots"),
    )

    rows = [json.loads(line) for line in sft_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    max_rows = data_cfg.get("max_train_rows")
    if max_rows:
        rows = rows[: int(max_rows)]
    sft_set = build_sft_sample_set(
        rows, variation_store=variation_store, physical_rows=physical_rows,
        include_images=bool(cfg["sft"].get("include_images", False)),
        base_dir=sft_path.parent, languages=("en", "pt-BR"),
        variants_per_task=int(cfg["sft"].get("variants_per_task", data_cfg.get("variants_per_task", 2))),
        auxiliary_ratio=float(cfg["sft"].get("auxiliary_ratio", data_cfg.get("auxiliary_ratio", 0.15))),
        max_auxiliary=int(data_cfg.get("max_auxiliary", 400)),
        seed=int(cfg["seed"]),
    )
    (out_dir / "sft_samples.jsonl").write_text(
        "\n".join(json.dumps(s, ensure_ascii=False, default=str) for s in sft_set["samples"]) + "\n",
        encoding="utf-8",
    )
    # Convert image objects are not JSON-serialisable; keep in-memory samples for training.
    eval_rows = [r for r in physical_rows if r.get("split") == "eval_heldout"]
    if not eval_rows:
        # Tiny n_per_type may produce no held-out split; deterministically include every 4th.
        eval_rows = [r for i, r in enumerate(physical_rows) if i % 4 == 3]
    eval_cases = build_evaluation_suite(eval_rows)
    manifest = {
        "schema": "zion_agent.three_stage_data_manifest.v1",
        "prompts_source": str(prompts_path),
        "sft_source": str(sft_path),
        "rows_loaded": len(rows),
        "decision_point_samples": sft_set["counts"]["decision_points"],
        "auxiliary_samples": sft_set["counts"]["auxiliary"],
        "total_sft_samples": sft_set["counts"]["total"],
        "prompt_variants": variations["count"],
        "physical_rows": len(physical_rows),
        "physical_manifest": physical_manifest["counts"],
        "eval_cases": len(eval_cases),
        "note": ("Prompt variations change only objective wording; physical rows are synthetic "
                 "relational supervision; eval cases use held-out wording/robots/dimensions."),
    }
    save_metrics(out_dir / "data_manifest.json", manifest)
    return {
        "config": cfg, "output_dir": out_dir, "variation_store": variation_store,
        "physical_rows": physical_rows, "sft_rows": rows, "sft_samples": sft_set["samples"],
        "eval_rows": eval_rows, "eval_cases": eval_cases, "manifest": manifest,
        "image_base_dir": str(sft_path.parent),
    }


def _adapter_state_from_checkpoint(ckpt: str | Path) -> dict[str, Any] | None:
    p = Path(ckpt)
    if p.is_file():
        p = p.parent
    adapter = p / "adapter_state.pt"
    if adapter.is_file():
        import torch
        return torch.load(adapter, map_location="cpu", weights_only=False)
    return None


def _model_source_from_checkpoint(ckpt: str | Path) -> str | None:
    p = Path(ckpt)
    if p.is_file():
        p = p.parent
    model_dir = p / "model"
    if (model_dir / "config.json").is_file():
        return str(model_dir)
    return None


def _release_stage_memory(trainer: Any = None) -> None:
    """Drop trainer references and return cached GPU memory between stages."""
    try:
        del trainer
    except Exception:
        pass
    try:
        import gc
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def run_pipeline(
    config: dict[str, Any],
    *,
    repo_root: str | Path | None = None,
    data_bundle: dict[str, Any] | None = None,
    model_loader: Callable[..., Any] | None = None,
    stage_hooks: dict[str, Callable[..., Any]] | None = None,
) -> dict[str, Any]:
    """Run enabled stages end-to-end with checkpoint chaining and evaluation gates.

    Args:
        config: Full pipeline config (see ``DEFAULT_PIPELINE_CONFIG``).
        repo_root: Optional root for resolving relative data paths.
        data_bundle: Optional prebuilt result of :func:`prepare_data` (tests/smoke).
        model_loader: Optional model loader injection (tests).
        stage_hooks: Optional ``{"sft": fn, "grpo": fn, "rl": fn}`` overrides for
            unit tests; real stages are used otherwise.

    Returns:
        Dict with per-stage results, checkpoints, final evaluation and manifest.
    """
    cfg = normalize_pipeline_config(config)
    run_dir = Path(cfg["output_root"])
    run_dir.mkdir(parents=True, exist_ok=True)
    bundle = data_bundle or prepare_data(cfg, repo_root=repo_root, output_dir=run_dir / "data")
    eval_cases = bundle["eval_cases"]
    eval_cfg = dict(cfg["eval"])
    thresholds = dict(eval_cfg.get("regression_thresholds") or {})
    model_id = str(cfg["model_id"])
    revision = cfg.get("model_revision")
    local_files_only = bool(cfg.get("local_files_only", False))
    result: dict[str, Any] = {
        "schema": "zion_agent.three_stage_pipeline_result.v1",
        "config": cfg,
        "experiment_fingerprint": experiment_fingerprint(cfg),
        "data_manifest": bundle["manifest"],
        "stages": {},
        "checkpoints": {},
        "started_at": time.time(),
    }
    save_metrics(run_dir / "resolved_config.json", cfg)

    # Baseline evaluation before Stage 1 (optional; explicit failure if model unavailable).
    baseline_metrics: dict[str, Any] = {}
    if eval_cfg.get("baseline_before_stage1", True) and any(cfg["stages"].values()):
        from .evaluation import EvalCase
        loader = model_loader or load_qwen35_model
        loaded = loader(
            model_id, revision, adapter_mode="lora", quantization="none",
            adapter_backend="internal", lora_rank=16, lora_alpha=32.0, lora_dropout=0.0,
            include_vision=True, train_linear_attention=True, dtype="auto",
            local_files_only=local_files_only, gradient_checkpointing=False, lora_seed=int(cfg["seed"]),
        )
        try:
            gen = make_qwen35_generate_fn(loaded, max_new_tokens=int(eval_cfg.get("max_new_tokens", 64)),
                                          temperature=0.0)
            baseline_metrics = evaluate_suite(eval_cases, gen, max_cases=int(eval_cfg.get("max_cases", 64)))
        finally:
            del loaded
            try:
                import gc
                gc.collect()
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
        save_metrics(run_dir / "baseline_eval.json", baseline_metrics)
        result["baseline_eval"] = {k: v for k, v in baseline_metrics.items() if k != "per_case"}

    stage_adapter_state: dict[str, Any] | None = None
    stage_model_source: str | None = None
    hooks = dict(stage_hooks or {})
    data_dir = bundle["output_dir"]

    if cfg["stages"].get("sft", False):
        sft_cfg = dict(cfg["sft"])
        sft_cfg.update({"output_dir": str(run_dir / "stage1_sft"), "seed": int(cfg["seed"]),
                        "regression_thresholds": thresholds,
                        "max_eval_cases": int(eval_cfg.get("max_cases", sft_cfg.get("max_eval_cases", 64))),
                        "eval_max_new_tokens": int(eval_cfg.get("max_new_tokens", sft_cfg.get("eval_max_new_tokens", 64))),
                        "image_base_dir": sft_cfg.get("image_base_dir") or bundle.get("image_base_dir", "")})
        if hooks.get("sft"):
            sft_res = hooks["sft"](sft_cfg, bundle)
        else:
            from .stage_sft import SFTTrainer
            trainer = SFTTrainer(
                sft_cfg, model_loader=model_loader, eval_cases=eval_cases,
                baseline_metrics=baseline_metrics,
            )
            sft_res = trainer.fit(
                bundle["sft_samples"], model_id=model_id, revision=revision,
                local_files_only=local_files_only,
            )
        _release_stage_memory(locals().get("trainer"))
        result["stages"]["sft"] = {k: v for k, v in sft_res.items() if k != "history"}
        result["checkpoints"]["sft"] = sft_res.get("final_checkpoint")
        stage_adapter_state = _adapter_state_from_checkpoint(sft_res.get("final_checkpoint", "")) if sft_res.get(
            "final_checkpoint") else None
        stage_model_source = _model_source_from_checkpoint(sft_res.get("final_checkpoint", "")) if sft_res.get(
            "final_checkpoint") else None
        if sft_res.get("stopped_early"):
            result["stopped_after"] = "sft"
            result["stop_reason"] = sft_res.get("stop_reason")

    if cfg["stages"].get("grpo", False) and not result.get("stopped_after"):
        grpo_cfg = dict(cfg["grpo"])
        grpo_baseline = baseline_metrics or result["stages"].get("sft", {})
        grpo_cfg.update({"output_dir": str(run_dir / "stage2_grpo"), "seed": int(cfg["seed"]),
                         "regression_thresholds": thresholds,
                         "max_eval_cases": int(eval_cfg.get("max_cases", grpo_cfg.get("max_eval_cases", 48))),
                         "eval_max_new_tokens": int(eval_cfg.get("max_new_tokens", grpo_cfg.get("eval_max_new_tokens", 64)))})
        if hooks.get("grpo"):
            grpo_res = hooks["grpo"](grpo_cfg, bundle)
        else:
            from .stage_grpo import GRPOTrainer
            trainer = GRPOTrainer(
                grpo_cfg, model_loader=model_loader, eval_cases=eval_cases,
                baseline_metrics=grpo_baseline or {},
            )
            grpo_model_id = stage_model_source or model_id
            grpo_res = trainer.fit(
                model_id=grpo_model_id, revision=(None if stage_model_source else revision),
                variation_store=bundle["variation_store"],
                replay_samples=bundle["sft_samples"],
                existing_adapter_state=stage_adapter_state,
                local_files_only=local_files_only,
            )
        _release_stage_memory(locals().get("trainer"))
        result["stages"]["grpo"] = {k: v for k, v in grpo_res.items() if k != "history"}
        result["checkpoints"]["grpo"] = grpo_res.get("final_checkpoint")
        if grpo_res.get("final_checkpoint"):
            stage_adapter_state = _adapter_state_from_checkpoint(grpo_res["final_checkpoint"]) or stage_adapter_state
            stage_model_source = _model_source_from_checkpoint(grpo_res["final_checkpoint"]) or stage_model_source
        if grpo_res.get("stopped_early"):
            result["stopped_after"] = "grpo"
            result["stop_reason"] = grpo_res.get("stop_reason")

    if cfg["stages"].get("rl", False) and not result.get("stopped_after"):
        rl_cfg = dict(cfg["rl"])
        rl_baseline = baseline_metrics or result["stages"].get("sft", {})
        rl_cfg.update({"output_dir": str(run_dir / "stage3_rl"), "seed": int(cfg["seed"]),
                       "regression_thresholds": thresholds})
        if hooks.get("rl"):
            rl_res = hooks["rl"](rl_cfg, bundle)
        else:
            from .stage_rl import GeneralRLTrainer
            trainer = GeneralRLTrainer(
                rl_cfg, model_loader=model_loader, replay_samples=bundle["sft_samples"],
                eval_cases=eval_cases,
                baseline_metrics=rl_baseline or {},
            )
            rl_model_id = stage_model_source or model_id
            rl_res = trainer.fit(
                model_id=rl_model_id, revision=(None if stage_model_source else revision),
                existing_adapter_state=stage_adapter_state,
                local_files_only=local_files_only,
            )
        _release_stage_memory(locals().get("trainer"))
        result["stages"]["rl"] = {k: v for k, v in rl_res.items() if k != "history"}
        result["checkpoints"]["rl"] = rl_res.get("final_checkpoint")
        if rl_res.get("stopped_early"):
            result["stopped_after"] = "rl"
            result["stop_reason"] = rl_res.get("stop_reason")

    result["finished_at"] = time.time()
    result["elapsed_s"] = round(result["finished_at"] - result["started_at"], 2)
    save_metrics(run_dir / "pipeline_result.json", result)
    return result


def export_final_artifacts(run_dir: str | Path, *, hf_repo_id: str = "",
                           hf_token: str = "", private: bool = True) -> dict[str, Any]:
    """Collect final checkpoints/config/metrics and optionally push adapter to HF.

    The token is only passed to huggingface_hub login; it is never logged or
    persisted in the exported config.
    """
    root = Path(run_dir)
    final_dir = root / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    pipeline_result_path = root / "pipeline_result.json"
    result = load_metrics(pipeline_result_path) if pipeline_result_path.is_file() else {}
    ckpts = result.get("checkpoints") or {}
    chosen = ""
    for stage in ("rl", "grpo", "sft"):
        if ckpts.get(stage):
            chosen = str(ckpts[stage])
            break
    if chosen and Path(chosen).is_dir():
        src = Path(chosen)
        for name in ("adapter_state.pt", "heads.pt", "processor", "model", "trainer_state.json"):
            sp = src / name
            if sp.is_dir():
                dst = final_dir / name
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(sp, dst)
            elif sp.is_file():
                shutil.copy2(sp, final_dir / name)
    for name in ("pipeline_result.json", "resolved_config.json", "baseline_eval.json", "data/data_manifest.json"):
        sp = root / name
        if sp.is_file():
            dst = final_dir / Path(name).name
            shutil.copy2(sp, dst)
    exported = {"final_dir": str(final_dir), "checkpoint_source": chosen, "hf_repo_id": hf_repo_id,
                "pushed": False}
    if hf_repo_id:
        token = hf_token or _read_secret("HF_TOKEN")
        if not token:
            raise PipelineError("hf_token_missing",
                                "Upload requested but HF token is not set in the environment/Colab Secrets.")
        try:
            from huggingface_hub import HfApi, login
        except Exception as exc:
            raise PipelineError("huggingface_hub_missing",
                                "huggingface_hub is required for upload.") from exc
        login(token=token, add_to_git_credential=False)
        api = HfApi(token=token)
        api.create_repo(repo_id=hf_repo_id, private=bool(private), exist_ok=True, repo_type="model")
        api.upload_folder(repo_id=hf_repo_id, folder_path=str(final_dir), repo_type="model",
                          commit_message="Upload Qwen3.5 robotics three-stage training artifacts")
        exported["pushed"] = True
    (final_dir / "export_manifest.json").write_text(
        json.dumps(exported, indent=2, default=str), encoding="utf-8")
    return exported
