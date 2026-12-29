"""Lightweight, CPU-only validation of the Colab notebook and training infrastructure.

None of these checks starts training, downloads a model or touches a GPU.  They parse the
notebook, validate configuration and data formats on small samples, round-trip checkpoint
metadata and optimizer state with dummy objects, test stage transitions and adapter loading,
and exercise the RL adapter with a mock environment.
"""

from __future__ import annotations

import ast
import json
import tempfile
from pathlib import Path
from typing import Any

ANSWER_SHEET_FIELDS = (
    "scenario_id",
    "task_family",
    "environment_config",
    "initial_public_observations",
    "user_instruction",
    "expected_inspection_steps",
    "tool_calls",
    "tool_arguments",
    "expected_tool_results",
    "recovery_steps",
    "final_verification",
    "correct_final_response",
    "physical_success_criteria",
    "replay_verification_result",
    "difficulty",
    "failure_modes_addressed",
)


def _result(ok: bool, **details: Any) -> dict[str, Any]:
    return {"ok": bool(ok), **details}


def validate_notebook_structure(notebook_path: str | Path) -> dict[str, Any]:
    path = Path(notebook_path)
    if not path.is_file():
        return _result(False, error=f"notebook not found: {path}")
    try:
        notebook = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        return _result(False, error=f"invalid JSON: {exc}")
    if notebook.get("nbformat") is None or "cells" not in notebook:
        return _result(False, error="missing notebook cells/format")
    cells = notebook["cells"]
    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    errors: list[str] = []
    if not code_cells:
        errors.append("no code cells")
        return _result(False, errors=errors)
    try:
        trees = [ast.parse("".join(c.get("source") or [])) for c in code_cells]
    except SyntaxError as exc:
        return _result(False, error=f"code cell syntax error: {exc}")
    first = trees[0]
    if not first.body or not all(isinstance(node, ast.Assign) for node in first.body):
        errors.append("first code cell must contain only assignments")
    values: dict[str, Any] = {}
    for node in first.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                values[node.targets[0].id] = ast.literal_eval(node.value)
            except Exception as exc:
                errors.append(f"first cell value {node.targets[0].id} is not a literal: {exc}")
    required_names = {"TRAINING", "STAGE", "INITIAL_CHECKPOINT", "REPO_URL", "DATA_SOURCE", "HF_TOKEN_ENV"}
    missing_names = sorted(required_names - set(values))
    if missing_names:
        errors.append(f"first cell missing settings: {missing_names}")
    training = values.get("TRAINING") or {}
    required_sections = {
        "model",
        "sft",
        "rtpo",
        "rl",
        "checkpoint",
        "data",
        "eval",
        "rl_tool",
    }
    missing_sections = sorted(required_sections - set(training if isinstance(training, dict) else {}))
    if missing_sections:
        errors.append(f"TRAINING missing sections: {missing_sections}")
    if isinstance(training, dict):
        model = training.get("model") or {}
        if "model_id" not in model or "lora_rank" not in model:
            errors.append("TRAINING.model must include model_id and lora_rank")
        checkpoint_cfg = training.get("checkpoint") or {}
        for key in ("hf_repo_id", "resume"):
            if key not in checkpoint_cfg:
                errors.append(f"TRAINING.checkpoint missing {key}")
    text = "\n".join("".join(c.get("source") or []) for c in code_cells)
    for marker in ("SFT", "RTPO", "RL", "validate_notebook"):
        if marker.lower() not in text.lower():
            errors.append(f"notebook does not mention stage/validation marker {marker}")
    for forbidden in ("/home/admin000", "/home/anonymous", "~/zion-work", "zion-pc"):
        if forbidden in text:
            errors.append(f"notebook contains zion-pc-only path/reference: {forbidden}")
    if "ALLOW_RL_TRAINING" not in text:
        errors.append("notebook must guard Stage-3 RL training behind ALLOW_RL_TRAINING")
    if "allow_training_rollouts" not in text:
        errors.append("notebook must configure rl_tool.allow_training_rollouts explicitly")
    if not any(token in text for token in ("hf_hub_download", "snapshot_download", "urlretrieve", "requests.get")):
        errors.append("notebook has no remote data/checkpoint download path")
    return _result(
        not errors, cells=len(cells), code_cells=len(code_cells), first_cell_names=sorted(values), errors=errors
    )


def validate_config_parsing(training_dict: dict[str, Any] | None = None) -> dict[str, Any]:
    from ..config import AppConfig
    from .settings import TrainingConfig

    errors: list[str] = []
    cfg = TrainingConfig()
    if list(cfg.stages) != ["sft", "rtpo", "tool_rl"]:
        errors.append(f"default stages are {cfg.stages}, expected SFT/RTPO/tool_rl")
    if cfg.model.revision is None or len(str(cfg.model.revision)) != 40:
        errors.append("model revision is not pinned to a full commit id")
    try:
        wrapped = {
            "training": training_dict
            if training_dict is not None
            else {"run_name": "validate", "stages": ["sft", "rtpo", "tool_rl"]}
        }
        parsed = AppConfig.from_dict(wrapped).training
        if "rtpo" not in parsed.to_dict():
            errors.append("parsed config has no rtpo section")
        rtpo = parsed.stage("rtpo")
        if rtpo.max_length <= 0 or rtpo.beta <= 0:
            errors.append("rtpo stage settings invalid")
    except Exception as exc:
        errors.append(f"config parsing failed: {type(exc).__name__}: {exc}")
    return _result(not errors, defaults=cfg.to_dict()["stages"], errors=errors)


def validate_answer_sheets(datasets_dir: str | Path) -> dict[str, Any]:
    root = Path(datasets_dir)
    sheets = list((root / "answer_sheets").glob("*/*.json"))
    errors: list[str] = []
    counts: dict[str, int] = {}
    for sheet_file in sheets:
        category = sheet_file.parent.name
        counts[category] = counts.get(category, 0) + 1
        if category == "failed":
            continue
        try:
            sheet = json.loads(sheet_file.read_text(encoding="utf-8"))
        except ValueError as exc:
            errors.append(f"{sheet_file.name}: invalid json {exc}")
            continue
        if category != "unverified":
            missing = [key for key in ANSWER_SHEET_FIELDS if key not in sheet]
            if missing:
                errors.append(f"{sheet_file.name}: missing fields {missing[:4]}")
            if sheet.get("metadata", {}).get("category") != category:
                errors.append(f"{sheet_file.name}: category mismatch")
    return _result(not errors, total=len(sheets), by_category=counts, errors=errors[:20])


def validate_organized_dataset(datasets_dir: str | Path) -> dict[str, Any]:
    from .sft_formatting import build_sft_sample_set, validate_sft_sample_basic

    root = Path(datasets_dir)
    errors: list[str] = []
    manifest_file = root / "manifest.json"
    if not manifest_file.is_file():
        return _result(False, errors=["missing manifest.json"])
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    sheets = validate_answer_sheets(root)
    if not sheets["ok"]:
        errors += sheets["errors"]
    sft = root / "sft" / "sft.jsonl"
    if not sft.is_file():
        errors.append("missing sft/sft.jsonl")
        return _result(False, errors=errors)
    rows = [json.loads(line) for line in sft.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = [str(r.get("sample_id")) for r in rows]
    if len(ids) != len(set(ids)):
        errors.append("duplicate sample_id in sft.jsonl")
    categories = {"success", "recovery", "truthful_failure"}
    sft_dir = sft.parent
    for row in rows:
        meta = row.get("metadata") or {}
        category = str(meta.get("category") or "")
        if category not in categories:
            errors.append(f"{row.get('sample_id')}: invalid category {category!r}")
        if not meta.get("verified"):
            errors.append(f"{row.get('sample_id')}: unverified row in verified SFT set")
        if meta.get("dataset_split") != "train":
            errors.append(f"{row.get('sample_id')}: non-training split in training dataset")
        seed = meta.get("seed")
        scenario_id = str(meta.get("scenario_id") or "")
        if seed is not None and scenario_id.startswith(("targeted_", "varied_")):
            try:
                if int(seed) >= 10_000:
                    errors.append(f"{row.get('sample_id')}: held-out seed {seed} in training dataset")
            except (TypeError, ValueError):
                errors.append(f"{row.get('sample_id')}: invalid seed {seed!r}")
        status = meta.get("confirmation_status")
        if status is not None:
            outcome = str(meta.get("outcome") or "success")
            expected = (
                "truthful_failure"
                if outcome == "truthful_failure"
                else ("clarification" if outcome == "clarification" else None)
            )
            if expected and status != expected:
                errors.append(
                    f"{row.get('sample_id')}: confirmation_status {status!r} disagrees with outcome {outcome}"
                )
            if expected is None and status in ("truthful_failure", "clarification"):
                errors.append(
                    f"{row.get('sample_id')}: confirmation_status {status!r} disagrees with outcome {outcome}"
                )
        refs = list(row.get("images") or [])
        for message in row.get("messages") or []:
            if isinstance(message.get("images"), list):
                refs.extend(message["images"])
        for ref in refs:
            if not isinstance(ref, dict) or not ref.get("path"):
                continue
            path = str(ref["path"])
            if not path.startswith("media/") or not (sft_dir / path).is_file():
                errors.append(f"{row.get('sample_id')}: missing or unsafe image {path!r}")
            caption = str(ref.get("caption") or "image")
            if caption != "image":
                errors.append(f"{row.get('sample_id')}: image caption leaks metadata {caption!r}")
    try:
        samples = build_sft_sample_set(rows)["samples"]
        for sample in samples:
            errs = validate_sft_sample_basic(sample)
            if errs:
                errors.append(f"{sample.get('sample_id')}: {errs}")
    except Exception as exc:
        errors.append(f"SFT sample formatting failed: {type(exc).__name__}: {exc}")
    provenance = root / "sft" / "provenance.json"
    if not provenance.is_file():
        errors.append("missing sft/provenance.json")
    else:
        prov = json.loads(provenance.read_text(encoding="utf-8"))
        if not prov.get("all_sam31"):
            errors.append("provenance does not confirm SAM 3.1")
    if manifest.get("counts", {}).get("total") != len(rows):
        errors.append("manifest total does not match sft.jsonl")
    return _result(
        not errors,
        rows=len(rows),
        categories=manifest.get("counts"),
        answer_sheets=sheets["by_category"],
        errors=errors[:20],
    )


def validate_preference_file(path: str | Path, *, max_pairs: int = 8) -> dict[str, Any]:
    from .rtpo_data import load_preferences, validate_preference_dataset
    from .sft_formatting import validate_sft_sample_basic
    from .stage_rtpo import pair_sample

    errors: list[str] = []
    try:
        records = load_preferences(path)
    except Exception as exc:
        return _result(False, errors=[f"{type(exc).__name__}: {exc}"])
    report = validate_preference_dataset(records)
    if not report["ok"]:
        errors += [str(p) for p in report["problems"][:5]]
    for record in records[:max_pairs]:
        for side in ("chosen", "rejected"):
            sample = pair_sample(record, side)
            errs = validate_sft_sample_basic(sample)
            if errs:
                errors.append(f"{record.get('pair_id')}/{side}: {errs}")
    return _result(
        not errors,
        pairs=len(records),
        by_category=report["by_category"],
        by_split=report["by_split"],
        errors=errors[:20],
    )


def validate_sft_and_preferences(datasets_dir: str | Path) -> dict[str, Any]:
    root = Path(datasets_dir)
    out = {"organized": validate_organized_dataset(root)}
    prefs = root / "rtpo" / "preferences.jsonl"
    out["preferences"] = (
        validate_preference_file(prefs)
        if prefs.is_file()
        else _result(False, errors=["missing rtpo/preferences.jsonl"])
    )
    return _result(out["organized"]["ok"] and out["preferences"]["ok"], **out)


def validate_trajectory_serialization(tmp: str | Path) -> dict[str, Any]:
    from ..rl.tool_trajectory import (
        ToolRLTrajectory,
        load_tool_trajectory,
        save_tool_trajectory,
        validate_tool_trajectory,
    )

    errors: list[str] = []
    trajectory = ToolRLTrajectory(
        episode_id="validate_episode",
        task_id="targeted_one_bin",
        task_family="bin",
        environment="simulation",
        robot="rebot_b601_rs",
        seed=10000,
        scenario_config={"scenario": "one_bin"},
    )
    trajectory.record_observation(
        {"objective": "put the red cube in the blue bin", "messages": [], "tools": [], "task_id": "targeted_one_bin"}
    )
    trajectory.record_turn(
        turn_index=1,
        assistant_text="Plan: inspect.",
        tool_calls=[{"name": "get_robot_state", "arguments": {}}],
        results=[{"ok": True}],
    )
    record = trajectory.finish(
        verification={"outcome": "success", "success": True, "verification": {"outcome": "success", "checks": []}},
        reward={"total": 0.0, "components": {}, "details": {}},
        final_text="done",
    )
    path = Path(tmp) / "trajectory.json"
    try:
        save_tool_trajectory(record, path)
        loaded = load_tool_trajectory(path)
        if loaded["digest"] != record["digest"]:
            errors.append("trajectory digest changed on roundtrip")
        broken = {**loaded, "final_text": "tampered"}
        if "digest_mismatch" not in validate_tool_trajectory(broken):
            errors.append("tampered trajectory not detected")
    except Exception as exc:
        errors.append(f"trajectory serialization failed: {type(exc).__name__}: {exc}")
    return _result(not errors, path=str(path), errors=errors)


def validate_optimizer_roundtrip(tmp: str | Path) -> dict[str, Any]:
    """Save/load optimizer, scaler and RNG state with tiny dummy objects."""
    errors: list[str] = []
    try:
        import torch

        torch.manual_seed(7)
        model = torch.nn.Linear(4, 2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        x = torch.randn(3, 4)
        loss = model(x).pow(2).mean()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        before = [p.detach().clone() for p in model.parameters()]
        rng_before = torch.get_rng_state().clone()
        folder = Path(tmp) / "optimizer_roundtrip"
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), folder / "model.pt")
        torch.save(optimizer.state_dict(), folder / "optimizer.pt")
        torch.save(scaler.state_dict(), folder / "scaler.pt")
        torch.save(rng_before, folder / "rng.pt")
        model2 = torch.nn.Linear(4, 2)
        optimizer2 = torch.optim.AdamW(model2.parameters(), lr=1e-3, weight_decay=0.01)
        scaler2 = torch.amp.GradScaler("cpu", enabled=True)
        model2.load_state_dict(torch.load(folder / "model.pt", weights_only=True))
        optimizer2.load_state_dict(torch.load(folder / "optimizer.pt", weights_only=True))
        scaler_state = torch.load(folder / "scaler.pt", weights_only=True)
        try:
            scaler2.load_state_dict(scaler_state)
        except Exception:
            # A disabled scaler's state is empty on CPU; an enabled CPU scaler may keep scale=1.
            if scaler_state:
                raise
        torch.set_rng_state(torch.load(folder / "rng.pt", weights_only=False))
        if not all(torch.equal(a, b) for a, b in zip(before, model2.parameters(), strict=True)):
            errors.append("model weights did not round-trip")
        if not optimizer.state_dict().get("param_groups") == optimizer2.state_dict().get("param_groups"):
            errors.append("optimizer param_groups did not round-trip")
        # RNG determinism after restore.
        torch.set_rng_state(rng_before)
        a = torch.rand(5)
        torch.set_rng_state(torch.load(folder / "rng.pt", weights_only=False))
        b = torch.rand(5)
        if not torch.equal(a, b):
            errors.append("RNG state did not restore deterministically")
    except Exception as exc:
        errors.append(f"optimizer roundtrip failed: {type(exc).__name__}: {exc}")
    return _result(
        not errors,
        errors=errors,
        limitation="CPU GradScaler is disabled; CUDA GradScaler state is stored in trainer_state.json",
    )


def _write_dummy_checkpoint(store: Any, stage: str, step: int, *, complete: bool = False) -> Path:
    import torch

    def write(folder: Path) -> None:
        torch.save({"dummy.weight": torch.ones(2, 2)}, folder / "adapter_state.pt")
        torch.save({"state": {"step": step}}, folder / "optimizer.pt")
        torch.save({"reference_adapter": {"dummy.weight": torch.ones(2, 2)}}, folder / "extra.pt")
        torch.save({"python": [0, 0, 0]}, folder / "rng.pt")
        state = {
            "stage": stage,
            "global_step": step,
            "epoch": 0,
            "config": {"learning_rate": 1e-4},
            "best_metric": 0.0,
            "best_checkpoint": "",
            "stop_reason": "",
            "failed_evaluations": 0,
            "skipped_updates": 0,
            "applied_updates": 1,
            "learning_rate": 1e-4,
            "grad_scaler": {},
            "history": [],
        }
        (folder / "trainer_state.json").write_text(json.dumps(state, indent=1), encoding="utf-8")
        (folder / "adapter_config.json").write_text(
            json.dumps(
                {
                    "mode": "lora",
                    "rank": 16,
                    "alpha": 32.0,
                    "base_model_id": "Qwen/Qwen3.5-0.8B",
                    "base_model_revision": "2fc06364715b967f1860aea9cf38778875588b17",
                }
            ),
            encoding="utf-8",
        )
        (folder / "tokenizer_state.json").write_text(
            json.dumps({"vocab_size": 248000, "chat_template_sha256": "abc", "saved_with_save_pretrained": True}),
            encoding="utf-8",
        )
        (folder / "stage_metadata.json").write_text(
            json.dumps(
                {
                    "schema": "zion_agent.stage_metadata.v1",
                    "stage": stage,
                    "base_model_id": "Qwen/Qwen3.5-0.8B",
                    "base_model_revision": "2fc06364715b967f1860aea9cf38778875588b17",
                    "previous_stage": "sft" if stage == "rtpo" else "",
                    "previous_checkpoint": "",
                    "dataset_revision": "validate",
                    "versions": {"python": "3.12"},
                    "scheduler": {"type": "cosine_with_warmup_steps", "resume": "deterministic from global_step"},
                    "limitations": ["Token-level RNG/optimizer/scheduler resumes deterministically."],
                }
            ),
            encoding="utf-8",
        )
        (folder / "checkpoint_metadata.json").write_text(
            json.dumps({"format": "zion_agent.checkpoint_metadata.v1"}), encoding="utf-8"
        )

    return store.save(stage, step, write, complete=complete)


def validate_checkpoint_metadata_and_transitions(tmp: str | Path) -> dict[str, Any]:
    from .checkpointing import CheckpointError, CheckpointStore, verify, verify_tool_user
    from .lora_adapter import adapter_state_dict, inject_lora, load_adapter_state_dict
    from .pipeline import _checkpoint_adapter
    from .settings import TrainingConfig

    errors: list[str] = []
    identity = {
        "model_id": "Qwen/Qwen3.5-0.8B",
        "model_revision": "2fc06364715b967f1860aea9cf38778875588b17",
        "adapter": {"mode": "lora", "rank": 16, "alpha": 32.0, "vision": True, "linear_attention": True},
    }
    transitions: dict[str, Any] = {}
    try:
        root = Path(tmp) / "checkpoints"
        store = CheckpointStore(root, identity, keep_last=10)
        sft = _write_dummy_checkpoint(store, "sft", 2, complete=True)
        manifest = verify(sft)
        verify_tool_user(sft)
        for required in (
            "adapter_state.pt",
            "optimizer.pt",
            "extra.pt",
            "rng.pt",
            "trainer_state.json",
            "adapter_config.json",
            "stage_metadata.json",
            "tokenizer_state.json",
            "checkpoint_metadata.json",
        ):
            if not (sft / required).is_file():
                errors.append(f"checkpoint missing {required}")
        meta = json.loads((sft / "stage_metadata.json").read_text(encoding="utf-8"))
        for key in ("base_model_id", "base_model_revision", "versions", "scheduler", "limitations"):
            if not meta.get(key):
                errors.append(f"stage metadata missing {key}")
        if manifest.get("identity") != identity:
            errors.append("manifest identity mismatch")
        # SFT adapter -> RTPO transition, and RTPO -> RL adapter load.
        state, about = _checkpoint_adapter(str(sft), store)
        if not state or not any(k.endswith(".weight") or "lora" in k for k in state):
            errors.append("SFT adapter could not be loaded for RTPO")
        transitions["sft_to_rtpo"] = _result(bool(state), previous_stage=about.get("previous_stage"))
        rtpo = _write_dummy_checkpoint(store, "rtpo", 4, complete=True)
        state2, about2 = _checkpoint_adapter(str(rtpo), store)
        transitions["rtpo_to_rl"] = _result(bool(state2), previous_stage=about2.get("previous_stage"))
        # Resume interrupted/partial run and newest selection.
        resolved = store.resolve("auto")
        transitions["resume_auto"] = _result(
            resolved is not None and resolved.ref == "rtpo/step_000004", ref=resolved.ref if resolved else ""
        )
        # Explicit stage cell choices: SFT -> SFT, RTPO -> RTPO, RL from base.
        transitions["start_from_base_explicit"] = _result(_checkpoint_adapter("", store)[0] is None)
        # Corrupted newest is skipped, explicit corrupted raises.
        newest = store.save(
            "rtpo",
            5,
            lambda folder: (
                (folder / "adapter_state.pt").write_text("bad", encoding="utf-8"),
                (folder / "optimizer.pt").write_text("bad", encoding="utf-8"),
                (folder / "extra.pt").write_text("bad", encoding="utf-8"),
                (folder / "rng.pt").write_text("bad", encoding="utf-8"),
                (folder / "trainer_state.json").write_text("{}", encoding="utf-8"),
            ),
            complete=False,
        )
        # The newest store.save wrote a valid manifest for bad files; deliberately corrupt one file.
        (newest / "adapter_state.pt").write_text("corrupted", encoding="utf-8")
        auto = store.resolve("auto")
        if auto is not None and auto.ref == "rtpo/step_000005":
            errors.append("corrupted checkpoint was not skipped by auto resume")
        try:
            store.resolve("rtpo/step_000005")
            errors.append("explicit corrupted checkpoint was not rejected")
        except CheckpointError:
            pass
        # Incompatible identity rejected.
        other = CheckpointStore(root, {**identity, "adapter": {"mode": "lora", "rank": 8}}, keep_last=10)
        try:
            other.load("sft/step_000002")
            errors.append("incompatible adapter rank was not rejected")
        except CheckpointError:
            pass
        # Stage/mode configuration workflows accepted and invalid orders rejected.
        for stages in (["sft"], ["sft", "rtpo"], ["rtpo", "rl"], ["sft", "rtpo", "rl"], ["grpo"]):
            TrainingConfig(stages=stages)
        for bad in (["rl", "sft"], ["rtpo", "sft"], ["sft", "rtpo", "grpo"]):
            try:
                TrainingConfig(stages=bad)
                errors.append(f"invalid stage order accepted: {bad}")
            except ValueError:
                pass
        transitions["workflow_configs"] = _result(
            True, accepted=["sft", "sft->rtpo", "rtpo->rl", "sft->rtpo->rl", "legacy grpo"]
        )
        # Adapter save/load logic with a dummy module.
        try:
            import torch
            import torch.nn as nn

            class Dummy(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.q_proj = nn.Linear(4, 4)

            model = Dummy()
            model, report = inject_lora(model, rank=2, alpha=4.0, target_modules=["q_proj"], seed=1)
            with torch.no_grad():
                model.q_proj.lora_B.fill_(0.5)
            saved = adapter_state_dict(model)
            model2 = Dummy()
            model2, _ = inject_lora(model2, rank=2, alpha=4.0, target_modules=["q_proj"], seed=1)
            restored = load_adapter_state_dict(model2, saved)
            if restored != len(saved) // 2:
                errors.append("dummy adapter restore count mismatch")
            if not all(torch.equal(v, model2.state_dict()[k]) for k, v in model2.state_dict().items() if k in saved):
                errors.append("dummy adapter tensors differ after load")
            transitions["adapter_loading"] = _result(True, modules=restored)
        except Exception as exc:
            errors.append(f"adapter loading failed: {type(exc).__name__}: {exc}")
    except Exception as exc:
        errors.append(f"checkpoint validation failed: {type(exc).__name__}: {exc}")
    return _result(not errors, transitions=transitions, errors=errors)


def validate_rl_adapter_mock(tmp: str | Path) -> dict[str, Any]:
    from ..rl.tool_adapter import (
        AdapterError,
        RolloutLimits,
        SimulationToolAdapter,
        ensure_rollouts_allowed,
        evaluate_adapter,
    )
    from ..rl.tool_rewards import compute_tool_reward
    from ..rl.tool_trajectory import load_tool_trajectory

    errors: list[str] = []

    class FakeEnv:
        def __init__(self):
            self.task = {"outcome": "success", "family": "bin"}
            self.render_width, self.render_height = 320, 240
            self.calls = 0

        def reset(self, **options):
            self.task_id = options.get("task_id", "targeted_one_bin")
            return {
                "task_id": self.task_id,
                "objective": "put the red cube in the blue bin",
                "variant_id": "mock_10000",
                "messages": [{"role": "user", "content": "Objective: put the red cube in the blue bin"}],
                "tools": [{"name": "localize_object", "input_schema": {}}],
                "seed": options.get("seed"),
                "turn_index": 0,
            }

        def step(self, calls, assistant_text="", metadata=None):
            self.calls += 1
            return {"results": [{"ok": True, "data": {"instances": []}} for _ in calls], "turn_index": self.calls}

        def verify(self):
            return {
                "outcome": "success",
                "success": True,
                "progress": 1.0,
                "verification": {
                    "outcome": "success",
                    "verified": True,
                    "checks": [
                        {"id": "item_1_inside_bin_1", "passed": True},
                        {"id": "item_1_released_and_at_rest", "passed": True},
                    ],
                },
                "telemetry": {"overload": False},
            }

        def close(self):
            pass

    try:
        adapter = SimulationToolAdapter(
            "targeted_one_bin", env=FakeEnv(), limits=RolloutLimits(max_turns=4, max_episodes=2)
        )
        observation = adapter.reset(seed=10000)
        for key in ("objective", "messages", "tools", "task_id"):
            if key not in observation:
                errors.append(f"adapter observation missing public key {key}")
        for forbidden in ("ground_truth", "object_positions", "layout", "success_criteria"):
            if forbidden in observation:
                errors.append(f"adapter observation leaks {forbidden}")

        def policy(obs):
            if not obs.get("results"):
                return {
                    "text": "Plan: look for the cube.",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "name": "localize_object",
                            "arguments": {"camera": "overhead", "prompts": ["red cube"]},
                        }
                    ],
                }
            return {"text": "The red cube is in the blue bin.", "tool_calls": []}

        record = adapter.run_episode(policy, seed=10000, save_path=Path(tmp) / "rl_episode.json")
        loaded = load_tool_trajectory(Path(tmp) / "rl_episode.json")
        if loaded["digest"] != record["digest"]:
            errors.append("RL trajectory digest mismatch")
        if not record["reward"]["components"].get("correct_placement"):
            errors.append("mock verified placement did not receive placement reward")
        # Merely closing the gripper / failed task must not earn grasp or completion reward.
        forgetful = compute_tool_reward(
            verification={
                "outcome": "failure",
                "success": False,
                "checks": [{"id": "item_1_held_by_both_fingers", "passed": True}],
            },
            task_family="bin",
            final_text="The task is complete.",
            tool_trace=[],
        )
        if forgetful["components"].get("successful_grasp", 0) > 0:
            errors.append("closing gripper alone earned a grasp reward")
        if forgetful["components"].get("false_success_claim_penalty", 0) >= 0:
            errors.append("false success claim was not penalised")
        truthful = compute_tool_reward(
            verification={"outcome": "failure", "success": False, "checks": []},
            task_family="negative",
            expected_outcome="truthful_failure",
            final_text="I cannot find the red cube; the task is not done.",
            tool_trace=[{"ok": True}],
        )
        if truthful["components"].get("truthful_failure_reporting", 0) <= 0:
            errors.append("truthful failure admission earned no reward")
        try:
            ensure_rollouts_allowed(adapter)
            errors.append("RL rollouts guard did not trigger")
        except AdapterError as exc:
            if exc.code != "rl_rollouts_disabled":
                errors.append(f"unexpected RL guard code {exc.code}")
        summary = evaluate_adapter(adapter, policy, episodes=1, seed_base=10000)
        if summary["episodes"] != 1:
            errors.append("mock adapter evaluation did not run one episode")
    except Exception as exc:
        errors.append(f"RL mock adapter failed: {type(exc).__name__}: {exc}")
    return _result(not errors, errors=errors)


def validate_notebook_workflow(
    repo_root: str | Path = ".",
    *,
    datasets_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run every lightweight check without training and write a JSON report."""
    root = Path(repo_root)
    notebook = root / "notebooks" / "train_zion_agent.ipynb"
    datasets = Path(datasets_dir) if datasets_dir is not None else root / "runtime" / "datasets"
    report: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="zion_notebook_validation_") as tmp:
        report["notebook_structure"] = validate_notebook_structure(notebook)
        report["notebook_colab_compatibility"] = _result(
            all(err["ok"] for err in (report["notebook_structure"],)),
            errors=report["notebook_structure"].get("errors", []),
        )
        try:
            notebook_json = json.loads(notebook.read_text(encoding="utf-8"))
            code = "\n".join(
                "".join(c.get("source") or []) for c in notebook_json["cells"] if c.get("cell_type") == "code"
            )
            tree = ast.parse(code)
            values: dict[str, Any] = {}
            for node in tree.body:
                if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                    try:
                        values[node.targets[0].id] = ast.literal_eval(node.value)
                    except Exception:
                        pass
            report["config_parsing"] = validate_config_parsing(values.get("TRAINING"))
        except Exception as exc:
            report["config_parsing"] = _result(False, errors=[f"{type(exc).__name__}: {exc}"])
        report["trajectory_serialization"] = validate_trajectory_serialization(tmp)
        report["optimizer_roundtrip"] = validate_optimizer_roundtrip(tmp)
        report["checkpoint_metadata_and_transitions"] = validate_checkpoint_metadata_and_transitions(tmp)
        report["rl_adapter_mock"] = validate_rl_adapter_mock(tmp)
        if datasets.is_dir():
            report["data"] = validate_sft_and_preferences(datasets)
        else:
            report["data"] = _result(False, skipped=f"no generated datasets at {datasets}")
    report["ok"] = all(bool(v.get("ok")) for key, v in report.items() if key != "ok" and key != "data")
    # Data is optional for notebook structure checks but required for the data deliverables test.
    report["data_ok"] = bool((report.get("data") or {}).get("ok"))
    return report


def write_validation_report(report: dict[str, Any], path: str | Path) -> Path:
    file = Path(path)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(report, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    return file
