"""Stage 2 GRPO trainer for Qwen3.5 on real MuJoCo tool-use tasks.

Each rollout runs through the production ``ToolTaskEnvironment`` (which wraps
``HarnessApp -> POVSession -> ToolRegistry``), so the policy only interacts via
the same model-facing tools as production.  Rewards come from the independent
verifier and explicit process/safety/measurement components (never model
self-claims).  Updates use group-normalised advantages, clipped PPO/GRPO ratios,
KL control against the frozen reference adapter, entropy monitoring, gradient
clipping, optional Stage-1 replay SFT and periodic evaluation/regression gates.
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from .evaluation import (
    EvalCase,
    detect_reward_hacking,
    experiment_fingerprint,
    regression_gate,
    save_metrics,
    training_stability_metrics,
)
from .lora_adapter import ReferenceAdapter, adapter_state_dict, load_adapter_state_dict, trainable_parameters
from .prompt_variation import PromptVariationStore
from .qwen35_chat import parse_qwen35_tool_calls_with_errors, render_qwen35_chat, select_relevant_tools
from .qwen35_collator import Qwen35LossMaskedCollator
from .qwen35_model import LoadedQwen35, load_qwen35_model
from .rewards import compute_grpo_group_advantages, compute_grpo_rewards
from .sft_formatting import COMPACT_ROBOTICS_SYSTEM_PROMPT, compact_tool_result, compact_user_message
from .tool_env import DEFAULT_GRPO_TASKS, ToolTaskEnvironment


class GRPOTrainingError(Exception):
    """Structured Stage-2 training error."""

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}


@dataclass
class GRPOConfig:
    """Stage 2 GRPO hyperparameters."""

    output_dir: str = "outputs/stage2_grpo"
    max_steps: int = 20
    group_size: int = 4
    tasks: list[str] = field(default_factory=lambda: list(DEFAULT_GRPO_TASKS[:6]))
    robots: list[str] = field(default_factory=lambda: ["rebot_b601_rs"])
    languages: list[str] = field(default_factory=lambda: ["en", "pt-BR"])
    max_turns: int = 8
    max_new_tokens: int = 192
    max_prompt_tokens: int = 4096
    max_tools: int = 18
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    clip_eps: float = 0.2
    kl_coef: float = 0.02
    entropy_coef: float = 0.005
    replay_weight: float = 0.1
    replay_every: int = 1
    epochs_per_group: int = 2
    temperature: float = 0.8
    top_p: float = 0.95
    seed: int = 3407
    save_every: int = 5
    eval_every: int = 5
    log_every: int = 1
    max_eval_cases: int = 48
    eval_max_new_tokens: int = 64
    enable_thinking: bool = False
    randomize_objects: bool = True
    randomization_m: float = 0.015
    render_width: int = 160
    render_height: int = 120
    resume_from: str = ""
    regression_gate: bool = True
    regression_thresholds: dict[str, float] = field(default_factory=dict)
    stop_on_kl_spike: bool = True
    max_kl_spike: float = 0.5
    reward_weights: dict[str, float] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------- #
# Reward construction (pure/testable)
# --------------------------------------------------------------------------- #

def _process_reward_components(rollout: dict[str, Any]) -> dict[str, float]:
    """Small, non-gameable physical/process reward components."""
    trace = rollout.get("tool_trace") or []
    names = [str(t.get("name") or "") for t in trace]
    obs_tools = {"get_image", "get_depth_map", "get_camera_intrinsics", "localize_object",
                 "inspect_multiview", "get_robot_state", "get_robot_capabilities", "get_tcp_pose",
                 "get_joint_positions", "probe_geometry", "get_force_telemetry", "get_effort"}
    measured = sum(1 for n in names if n in obs_tools)
    motion = sum(1 for n in names if n in {"move_to_pose", "move_linear", "move_relative",
                                           "move_joints", "move_to_joints", "move_joint",
                                           "plan_trajectory", "solve_ik", "check_collision",
                                           "grasp_object", "set_gripper", "open_gripper", "close_gripper"})
    # Reward useful measurement/planning coverage only when paired with bounded action count.
    measurement = min(1.0, measured / 3.0) if names else 0.0
    efficiency = 1.0 if 1 <= len(trace) <= 24 else (0.5 if 25 <= len(trace) <= 40 else 0.0)
    valid = 0
    for t in trace:
        if bool(t.get("ok")) and not t.get("parse_error"):
            valid += 1
    validity = valid / max(1, len(trace)) if trace else 0.0
    # Verification must happen after the last motion/grasp call.
    last_motion = max([i for i, n in enumerate(names) if n in {
        "move_to_pose", "move_linear", "move_relative", "move_joints", "move_to_joints",
        "grasp_object", "set_gripper", "open_gripper", "close_gripper"}], default=-1)
    post_verify = 0.0
    if last_motion >= 0:
        after = names[last_motion + 1:]
        if any(n in {"get_image", "inspect_multiview", "verify_grasp", "get_robot_state",
                     "get_force_telemetry", "assess_grip_stability", "get_tcp_pose"} for n in after):
            post_verify = 1.0
    elif names:
        post_verify = 1.0 if any(n in obs_tools for n in names) else 0.0
    return {
        "physical_observation_coverage": round(measurement, 4),
        "action_efficiency": round(efficiency, 4),
        "tool_validity_ratio": round(validity, 4),
        "post_action_verification": round(post_verify, 4),
        "motion_attempted": 1.0 if motion > 0 else 0.0,
    }


def compute_stage2_reward(
    *,
    verification: dict[str, Any],
    telemetry: dict[str, Any] | None = None,
    tool_trace: list[dict[str, Any]] | None = None,
    session_record: dict[str, Any] | None = None,
    thinking_text: str = "",
    label: str | None = "one_shot",
    weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Combine verifier-backed rewards with bounded process rewards."""
    base = compute_grpo_rewards(
        tool_trace=tool_trace, session_record=session_record,
        verification=verification, telemetry=telemetry,
        thinking_text=thinking_text, label=label, weights=weights,
    )
    rollout_proxy = {"tool_trace": tool_trace or []}
    proc = _process_reward_components(rollout_proxy)
    components = dict(base.get("rewards") or {})
    components.update(proc)
    # Bounded shaping: process terms cannot outweigh independent success/safety.
    shaping = (
        0.05 * proc["physical_observation_coverage"]
        + 0.03 * proc["action_efficiency"]
        + 0.04 * proc["post_action_verification"]
        + 0.02 * proc["tool_validity_ratio"]
    )
    total = float(base.get("total", 0.0)) + shaping
    if not math.isfinite(total):
        total = -1.0
    return {
        "rewards": {k: round(float(v), 4) for k, v in components.items()},
        "total": round(total, 4),
        "shaping": round(shaping, 4),
        "details": dict(base.get("details") or {}),
    }


# --------------------------------------------------------------------------- #
# Rollout collection
# --------------------------------------------------------------------------- #

def _prompt_messages(reset_info: dict[str, Any]) -> list[dict[str, Any]]:
    user_text = ""
    for m in reset_info.get("messages") or []:
        if str(m.get("role")) == "user":
            user_text = str(m.get("content") or "")
            break
    if not user_text:
        user_text = f"Objective: {reset_info.get('objective') or ''}"
    return [
        {"role": "system", "content": COMPACT_ROBOTICS_SYSTEM_PROMPT},
        {"role": "user", "content": compact_user_message(user_text)},
    ]


def _generate_text(loaded: LoadedQwen35, prompt_text: str, *, max_new_tokens: int,
                   temperature: float, top_p: float, seed: int | None = None) -> tuple[str, list[int], list[int]]:
    import torch

    tok = loaded.tokenizer
    model = loaded.model
    enc = tok(prompt_text, add_special_tokens=False, return_tensors="pt")
    input_ids = enc["input_ids"]
    if input_ids.shape[1] == 0:
        raise GRPOTrainingError("empty_prompt", "Rendered prompt tokenized to zero tokens.")
    device = next(model.parameters()).device
    input_ids = input_ids.to(device)
    attention = enc.get("attention_mask")
    if attention is not None:
        attention = attention.to(device)
    kwargs: dict[str, Any] = {
        "max_new_tokens": int(max_new_tokens),
        "pad_token_id": tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
        "eos_token_id": tok.eos_token_id,
    }
    if temperature and temperature > 0:
        kwargs.update(do_sample=True, temperature=float(temperature), top_p=float(top_p))
        if seed is not None:
            torch.manual_seed(int(seed))
    else:
        kwargs.update(do_sample=False)
    was_training = model.training
    gc_was = bool(getattr(model, "is_gradient_checkpointing", False))
    old_use_cache = getattr(getattr(model, "config", None), "use_cache", None)
    model.eval()
    try:
        if gc_was:
            try:
                model.gradient_checkpointing_disable()
            except Exception:
                pass
        if getattr(model, "config", None) is not None:
            model.config.use_cache = True
        with torch.no_grad():
            gen = model.generate(input_ids=input_ids, attention_mask=attention, **kwargs)
    finally:
        if getattr(model, "config", None) is not None and old_use_cache is not None:
            model.config.use_cache = old_use_cache
        if gc_was:
            try:
                model.gradient_checkpointing_enable()
            except Exception:
                pass
        if was_training:
            model.train()
    new_ids = gen[0, input_ids.shape[1]:].tolist()
    text = tok.decode(new_ids, skip_special_tokens=True).strip()
    return text, input_ids[0].tolist(), new_ids


def _render_with_budget(
    messages: list[dict[str, Any]], tok: Any, tools: list[dict[str, Any]], *,
    max_prompt_tokens: int, enable_thinking: bool,
) -> tuple[str, list[int], list[dict[str, Any]]]:
    """Render a GRPO prompt, trimming oldest completed turns to fit the budget."""
    def render(msgs: list[dict[str, Any]]) -> tuple[str, list[int]]:
        text, _ = render_qwen35_chat(
            msgs, tok, tools=tools, add_generation_prompt=True,
            enable_thinking=bool(enable_thinking), include_images=False,
        )
        return text, tok(text, add_special_tokens=False)["input_ids"]

    prompt_text, ids = render(messages)
    if len(ids) <= int(max_prompt_tokens):
        return prompt_text, ids, messages
    if len(messages) <= 2:
        raise GRPOTrainingError(
            "prompt_too_long",
            f"Base prompt length {len(ids)} exceeds max_prompt_tokens={max_prompt_tokens}; "
            "reduce max_tools or raise max_prompt_tokens explicitly.",
        )
    head = messages[:2]
    tail = messages[2:]
    turns: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for m in tail:
        if str(m.get("role")) == "assistant" and current:
            turns.append(current)
            current = [m]
        else:
            current.append(m)
    if current:
        turns.append(current)
    while turns:
        turns.pop(0)
        trimmed = head + [m for turn in turns for m in turn]
        prompt_text, ids = render(trimmed)
        if len(ids) <= int(max_prompt_tokens):
            return prompt_text, ids, trimmed
    raise GRPOTrainingError(
        "prompt_too_long",
        f"Prompt still exceeds max_prompt_tokens={max_prompt_tokens} after trimming turns; "
        "reduce max_tools or raise max_prompt_tokens explicitly.",
    )


def collect_grpo_rollout(
    env: ToolTaskEnvironment,
    loaded: LoadedQwen35,
    *,
    task_id: str,
    robot_model: str = "rebot_b601_rs",
    seed: int = 1000,
    language: str = "en",
    variation_index: int = 0,
    max_turns: int = 8,
    max_new_tokens: int = 192,
    max_prompt_tokens: int = 4096,
    max_tools: int = 16,
    temperature: float = 0.8,
    top_p: float = 0.95,
    enable_thinking: bool = False,
    randomize_objects: bool = True,
    randomization_m: float = 0.015,
    reward_weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Run one policy rollout in the production tool environment."""
    reset = env.reset(
        task_id=task_id, robot_model=robot_model, seed=int(seed),
        language=language, variation_index=variation_index,
        randomize_objects=randomize_objects, randomization_m=randomization_m,
    )
    messages = _prompt_messages(reset)
    tools = select_relevant_tools(reset.get("tools") or [], [], max_tools=max_tools,
                                  max_description_chars=60, strip_param_descriptions=True,
                                  ultra_compact=True)
    tool_trace: list[dict[str, Any]] = []
    segments: list[dict[str, Any]] = []
    generated_texts: list[str] = []
    total_calls = 0
    tok = loaded.tokenizer
    for turn in range(max(1, int(max_turns))):
        prompt_text, prompt_ids, messages = _render_with_budget(
            messages, tok, tools, max_prompt_tokens=max_prompt_tokens,
            enable_thinking=bool(enable_thinking),
        )
        text, prompt_ids2, completion_ids = _generate_text(
            loaded, prompt_text, max_new_tokens=max_new_tokens,
            temperature=temperature, top_p=top_p, seed=int(seed) + turn * 7919,
        )
        generated_texts.append(text)
        segments.append({
            "turn": turn, "prompt_text": prompt_text, "completion_text": text,
            "prompt_ids": prompt_ids2, "completion_ids": completion_ids,
        })
        calls, parse_errors = parse_qwen35_tool_calls_with_errors(text)
        if not calls:
            break
        normalized_calls = []
        for i, c in enumerate(calls):
            normalized_calls.append({
                "id": f"g{turn}_{i}", "name": c["name"], "arguments": c["arguments"],
            })
        assistant_text = text
        step_out = env.step(normalized_calls, assistant_text=assistant_text)
        results = step_out.get("results") or []
        messages.append({
            "role": "assistant", "content": assistant_text,
            "tool_calls": normalized_calls,
        })
        for i, c in enumerate(normalized_calls):
            res = results[i] if i < len(results) else {"ok": False, "error": {"code": "missing_result"}}
            ok = bool(res.get("ok")) if "ok" in res else bool((res.get("error") or {}).get("code") in (None, ""))
            err = res.get("error")
            tool_trace.append({
                "name": c["name"], "arguments": c["arguments"], "ok": ok, "error": err,
                "result": res, "parse_error": "",
            })
            content = compact_tool_result(json.dumps(res, ensure_ascii=False, default=str), max_chars=450)
            messages.append({
                "role": "tool", "tool_call_id": c["id"], "name": c["name"], "content": content,
            })
            total_calls += 1
        # A tool error from the environment is useful context; stop if too many calls.
        if total_calls >= 32:
            break
    verification_bundle = env.verify()
    verification = verification_bundle.get("verification") or {}
    telemetry = verification_bundle.get("telemetry") or {}
    reward = compute_stage2_reward(
        verification=verification, telemetry=telemetry, tool_trace=tool_trace,
        thinking_text=" ".join(generated_texts), label="one_shot", weights=reward_weights,
    )
    return {
        "task_id": task_id, "robot_model": robot_model, "language": language,
        "variant_id": reset.get("variant_id"), "seed": int(seed),
        "segments": segments, "tool_trace": tool_trace,
        "verification": verification, "verification_bundle": {
            "outcome": verification_bundle.get("outcome"),
            "verified": verification_bundle.get("verified"),
            "success": verification_bundle.get("success"),
            "classification": verification_bundle.get("classification"),
        },
        "telemetry": telemetry, "reward": reward["total"], "reward_components": reward["rewards"],
        "reward_details": reward["details"], "completion": "\n".join(generated_texts),
        "tool_call_count": total_calls,
    }


# --------------------------------------------------------------------------- #
# Token log-probability / KL helpers
# --------------------------------------------------------------------------- #

def _forward_logprobs(model: Any, input_ids: Any, completion_len: int, *,
                      requires_grad: bool = False) -> tuple[Any, Any]:
    """Return per-token completion logprobs and entropy using logits slicing."""
    import torch

    if completion_len <= 0:
        raise GRPOTrainingError("empty_completion", "Cannot compute log-probs for an empty completion.")
    keep = int(completion_len) + 1
    if keep >= input_ids.shape[1]:
        keep = input_ids.shape[1]
    with torch.set_grad_enabled(bool(requires_grad)):
        out = model(input_ids=input_ids, logits_to_keep=keep, use_cache=False)
        logits = out.logits
        # logits slice covers positions total-keep .. total-1. We need predictions
        # for completion tokens starting at position p = total - completion_len;
        # predictions come from positions p-1 .. total-2, i.e. first
        # completion_len rows of the slice.
        pred_logits = logits[:, :completion_len, :].float()
        targets = input_ids[:, -completion_len:]
        log_probs = torch.log_softmax(pred_logits, dim=-1)
        token_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        probs = log_probs.exp()
        entropy = -(probs * log_probs).sum(dim=-1)
    return token_lp, entropy


def _segment_tensors(loaded: LoadedQwen35, segment: dict[str, Any], device: Any) -> tuple[Any, int]:
    import torch

    tok = loaded.tokenizer
    prompt_ids = segment.get("prompt_ids")
    completion_ids = segment.get("completion_ids")
    if not prompt_ids:
        prompt_ids = tok(str(segment["prompt_text"]), add_special_tokens=False)["input_ids"]
    if not completion_ids:
        completion_ids = tok(str(segment["completion_text"]), add_special_tokens=False)["input_ids"]
    if not completion_ids:
        raise GRPOTrainingError("empty_generation", "Model generated zero completion tokens.")
    ids = list(prompt_ids) + list(completion_ids)
    return torch.tensor([ids], dtype=torch.long, device=device), len(completion_ids)


def _recompute_logprobs(loaded: LoadedQwen35, segments: list[dict[str, Any]],
                        *, requires_grad: bool = False) -> list[dict[str, Any]]:
    device = next(loaded.model.parameters()).device
    out = []
    for seg in segments:
        ids, clen = _segment_tensors(loaded, seg, device)
        token_lp, entropy = _forward_logprobs(loaded.model, ids, clen, requires_grad=requires_grad)
        out.append({"ids": ids, "clen": clen, "logp": token_lp, "entropy": entropy})
    return out


class GRPOTrainer:
    """Online GRPO trainer with reference KL, replay SFT and regression gates."""

    def __init__(self, config: GRPOConfig | dict[str, Any], *,
                 model_loader: Callable[..., LoadedQwen35] | None = None,
                 eval_cases: list[EvalCase] | None = None,
                 baseline_metrics: dict[str, Any] | None = None,
                 eval_fn: Callable[[LoadedQwen35, list[EvalCase], int | None], dict[str, Any]] | None = None,
                 env_factory: Callable[..., ToolTaskEnvironment] | None = None):
        self.config = config if isinstance(config, GRPOConfig) else GRPOConfig(**dict(config))
        self.model_loader = model_loader or load_qwen35_model
        self.eval_cases = list(eval_cases or [])
        self.baseline_metrics = dict(baseline_metrics or {})
        self.eval_fn = eval_fn
        self.env_factory = env_factory
        self.output_dir = Path(self.config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.history: list[dict[str, Any]] = []
        self.loaded: LoadedQwen35 | None = None
        self.reference: ReferenceAdapter | None = None
        self.global_step = 0
        self.best_metric = -1.0
        self.stopped_early = False
        self.stop_reason = ""
        self._optimizer: Any = None

    def _save_checkpoint(self, name: str) -> Path:
        import torch

        ckpt = self.output_dir / "checkpoints" / name
        ckpt.mkdir(parents=True, exist_ok=True)
        if self.loaded is not None:
            ad = adapter_state_dict(self.loaded.model)
            if ad:
                torch.save(ad, ckpt / "adapter_state.pt")
            else:
                self.loaded.model.save_pretrained(str(ckpt / "model"))
            try:
                self.loaded.processor.save_pretrained(str(ckpt / "processor"))
            except Exception:
                pass
        if self._optimizer is not None:
            torch.save(self._optimizer.state_dict(), ckpt / "optimizer.pt")
        state = {"global_step": self.global_step, "config": self.config.to_dict(),
                 "best_metric": self.best_metric, "history": self.history[-30:]}
        (ckpt / "trainer_state.json").write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")
        return ckpt

    def _load_checkpoint(self, path: str | Path) -> None:
        import torch

        ckpt = Path(path)
        state = json.loads((ckpt / "trainer_state.json").read_text(encoding="utf-8"))
        self.global_step = int(state.get("global_step", 0))
        self.best_metric = float(state.get("best_metric", -1.0))
        self.history = list(state.get("history") or [])
        if self.loaded is not None and (ckpt / "adapter_state.pt").is_file():
            load_adapter_state_dict(self.loaded.model,
                                    torch.load(ckpt / "adapter_state.pt", map_location="cpu", weights_only=False))
        if self._optimizer is not None and (ckpt / "optimizer.pt").is_file():
            self._optimizer.load_state_dict(
                torch.load(ckpt / "optimizer.pt", map_location="cpu", weights_only=False))

    def _make_env(self, variation_store: PromptVariationStore | None) -> ToolTaskEnvironment:
        if self.env_factory is not None:
            return self.env_factory(variation_store=variation_store)
        return ToolTaskEnvironment(
            self.config.tasks[0], robot_model=self.config.robots[0],
            variation_store=variation_store, data_dir=self.output_dir / "env",
            render_width=self.config.render_width, render_height=self.config.render_height,
        )

    def _grpo_update(self, rollouts: list[dict[str, Any]], collator: Qwen35LossMaskedCollator,
                     replay_samples: list[dict[str, Any]], step_idx: int) -> dict[str, Any]:
        import torch

        model = self.loaded.model
        device = next(model.parameters()).device
        all_segments: list[dict[str, Any]] = []
        for r in rollouts:
            adv = float(r.get("advantage", 0.0))
            for seg in r.get("segments") or []:
                if seg.get("completion_ids"):
                    all_segments.append({"rollout": r, "segment": seg, "advantage": adv})
        if not all_segments:
            return {"skipped": True, "reason": "no_generated_tokens", "loss": 0.0, "kl": 0.0, "entropy": 0.0}
        # Old policy log-probs (collection policy).
        old = _recompute_logprobs(self.loaded, [x["segment"] for x in all_segments], requires_grad=False)
        ref_logp: list[Any] | None = None
        if self.reference is not None and self.config.kl_coef > 0:
            live = self.reference.swap_in()
            try:
                with torch.no_grad():
                    ref_vals = _recompute_logprobs(self.loaded, [x["segment"] for x in all_segments],
                                                   requires_grad=False)
                    ref_logp = [v["logp"].detach().clone() for v in ref_vals]
            finally:
                self.reference.swap_out(live)
        optim = self._optimizer
        optim.zero_grad(set_to_none=True)
        n = len(all_segments)
        total_loss = 0.0
        total_kl = 0.0
        total_ent = 0.0
        total_ratio = 0.0
        grad_norm = 0.0
        for epoch in range(max(1, int(self.config.epochs_per_group))):
            for i, item in enumerate(all_segments):
                seg = item["segment"]
                adv = float(item["advantage"])
                ids, clen = _segment_tensors(self.loaded, seg, device)
                token_lp, entropy = _forward_logprobs(model, ids, clen, requires_grad=True)
                old_lp = old[i]["logp"].detach().to(device)
                log_ratio = (token_lp - old_lp).clamp(-20.0, 20.0)
                ratio = log_ratio.exp()
                clipped = ratio.clamp(1.0 - self.config.clip_eps, 1.0 + self.config.clip_eps)
                surr1 = ratio * adv
                surr2 = clipped * adv
                pg_loss = -torch.min(surr1, surr2).mean()
                kl_val = torch.tensor(0.0, device=device)
                if ref_logp is not None:
                    ref_lp = ref_logp[i].to(device)
                    # k3 unbiased KL estimator (non-negative, low variance)
                    delta = ref_lp - token_lp
                    kl_tokens = (delta.exp() - delta - 1.0).clamp(-10.0, 10.0)
                    kl_val = kl_tokens.mean()
                ent_val = entropy.mean()
                loss = pg_loss + self.config.kl_coef * kl_val - self.config.entropy_coef * ent_val
                loss = loss / float(n * max(1, self.config.epochs_per_group))
                loss.backward()
                total_loss += float(loss.detach().cpu().item()) * n * max(1, self.config.epochs_per_group)
                total_kl += float(kl_val.detach().cpu().item())
                total_ent += float(ent_val.detach().cpu().item())
                total_ratio += float(ratio.mean().detach().cpu().item())
        # Optional Stage-1 replay SFT to prevent forgetting.
        replay_loss_val = 0.0
        if replay_samples and self.config.replay_weight > 0 and step_idx % max(1, self.config.replay_every) == 0:
            idx = int(step_idx) % len(replay_samples)
            batch = collator([replay_samples[idx]])
            batch = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in batch.items() if k != "_unlocated"}
            try:
                from .stage_sft import _forward_loss
                rl, _, _ = _forward_loss(model, batch)
                if rl is not None and torch.isfinite(rl):
                    (self.config.replay_weight * rl).backward()
                    replay_loss_val = float(rl.detach().cpu().item())
            except Exception as exc:
                raise GRPOTrainingError("replay_failed", f"Stage-1 replay loss failed: {exc}") from exc
        params = trainable_parameters(model)
        gn = torch.nn.utils.clip_grad_norm_(params, float(self.config.grad_clip))
        grad_norm = float(gn.detach().cpu().item() if hasattr(gn, "detach") else gn)
        optim.step()
        optim.zero_grad(set_to_none=True)
        return {
            "loss": round(total_loss / max(1, n), 5),
            "kl": round(total_kl / max(1, n), 5),
            "entropy": round(total_ent / max(1, n), 5),
            "ratio_mean": round(total_ratio / max(1, n), 5),
            "replay_loss": round(replay_loss_val, 5),
            "grad_norm": grad_norm,
            "segments": n,
        }

    def fit(self, *, model_id: str = "Qwen/Qwen3.5-0.8B", revision: str | None = None,
            variation_store: PromptVariationStore | None = None,
            replay_samples: list[dict[str, Any]] | None = None,
            existing_adapter_state: dict[str, Any] | None = None,
            local_files_only: bool = False) -> dict[str, Any]:
        import torch

        if not self.config.tasks:
            raise GRPOTrainingError("no_tasks", "GRPO config has no tasks.")
        if self.config.group_size < 2:
            raise GRPOTrainingError("invalid_group_size", "GRPO group_size must be >= 2 for group advantages.")
        torch.manual_seed(int(self.config.seed))
        random.seed(int(self.config.seed))
        self.loaded = self.model_loader(
            model_id, revision,
            adapter_mode="lora", quantization="none", adapter_backend="internal",
            lora_rank=16, lora_alpha=32.0, lora_dropout=0.05, include_vision=True,
            train_linear_attention=True, dtype="auto", local_files_only=bool(local_files_only),
            gradient_checkpointing=True, lora_seed=int(self.config.seed),
            existing_adapter_state=existing_adapter_state,
        )
        model = self.loaded.model
        model.train()
        params = trainable_parameters(model)
        if not params:
            raise GRPOTrainingError("no_trainable_parameters", "Loaded model has no trainable LoRA parameters.")
        self._optimizer = torch.optim.AdamW(params, lr=float(self.config.learning_rate),
                                           weight_decay=float(self.config.weight_decay), betas=(0.9, 0.95))
        if self.config.kl_coef > 0:
            self.reference = ReferenceAdapter(model)
        if self.config.resume_from:
            self._load_checkpoint(self.config.resume_from)
        collator = Qwen35LossMaskedCollator(self.loaded.processor, tokenizer=self.loaded.tokenizer,
                                            max_length=2048, include_images=False)
        env = self._make_env(variation_store)
        replay = list(replay_samples or [])
        rng = random.Random(int(self.config.seed))
        rewards_hist: list[float] = []
        losses_hist: list[float] = []
        kl_hist: list[float] = []
        entropy_hist: list[float] = []
        grad_hist: list[float] = []
        lr_hist: list[float] = []
        started = time.time()
        try:
            while self.global_step < int(self.config.max_steps) and not self.stopped_early:
                step_idx = self.global_step + 1
                task_id = self.config.tasks[(step_idx - 1) % len(self.config.tasks)]
                robot = self.config.robots[(step_idx - 1) % len(self.config.robots)]
                language = self.config.languages[(step_idx - 1) % len(self.config.languages)]
                base_seed = int(self.config.seed) + step_idx * 1009
                rollouts: list[dict[str, Any]] = []
                for g in range(int(self.config.group_size)):
                    rollout = collect_grpo_rollout(
                        env, self.loaded, task_id=task_id, robot_model=robot,
                        seed=base_seed + g * 17, language=language,
                        variation_index=(step_idx + g) % 3,
                        max_turns=self.config.max_turns, max_new_tokens=self.config.max_new_tokens,
                        max_prompt_tokens=self.config.max_prompt_tokens, max_tools=self.config.max_tools,
                        temperature=self.config.temperature, top_p=self.config.top_p,
                        enable_thinking=self.config.enable_thinking,
                        randomize_objects=self.config.randomize_objects,
                        randomization_m=self.config.randomization_m,
                        reward_weights=self.config.reward_weights,
                    )
                    rollouts.append(rollout)
                # Normalise rewards/advantages within the group.
                vals = [float(r["reward"]) for r in rollouts]
                mean_r = sum(vals) / len(vals)
                std_r = math.sqrt(sum((v - mean_r) ** 2 for v in vals) / len(vals))
                for r, v in zip(rollouts, vals):
                    r["advantage"] = round((v - mean_r) / (std_r + 1e-6), 6) if std_r > 1e-12 else 0.0
                    r["advantage_unclipped"] = r["advantage"]
                    r["advantage"] = max(-5.0, min(5.0, r["advantage"]))
                update = self._grpo_update(rollouts, collator, replay, step_idx)
                self.global_step = step_idx
                rewards_hist.append(mean_r)
                losses_hist.append(float(update.get("loss", 0.0)))
                kl_hist.append(float(update.get("kl", 0.0)))
                entropy_hist.append(float(update.get("entropy", 0.0)))
                grad_hist.append(float(update.get("grad_norm", 0.0)))
                lr_hist.append(float(self.config.learning_rate))
                entry = {
                    "step": step_idx, "task": task_id, "robot": robot, "language": language,
                    "mean_reward": round(mean_r, 4), "max_reward": round(max(vals), 4),
                    "min_reward": round(min(vals), 4), "reward_std": round(std_r, 4),
                    "success_rate": round(sum(1 for r in rollouts if (r.get("verification_bundle") or {}).get("success")) / len(rollouts), 4),
                    "update": update,
                    "elapsed_s": round(time.time() - started, 2),
                }
                self.history.append(entry)
                if step_idx % max(1, int(self.config.log_every)) == 0:
                    print(f"[GRPO] step {step_idx}/{self.config.max_steps} task={task_id} "
                          f"reward={mean_r:.3f} kl={update.get('kl', 0):.4f} ent={update.get('entropy', 0):.3f}")
                hacking = detect_reward_hacking(rollouts)
                if hacking.get("reward_hacking_detected"):
                    entry["reward_hacking"] = hacking
                if step_idx % max(1, int(self.config.save_every)) == 0:
                    self._save_checkpoint(f"step_{step_idx:06d}")
                if self.eval_cases and step_idx % max(1, int(self.config.eval_every)) == 0:
                    gc_was = bool(getattr(model, "is_gradient_checkpointing", False))
                    if gc_was:
                        try:
                            model.gradient_checkpointing_disable()
                            if hasattr(model, "config"):
                                model.config.use_cache = True
                        except Exception:
                            pass
                    try:
                        if self.eval_fn is None:
                            from .evaluation import make_qwen35_generate_fn
                            from .evaluation import evaluate_suite
                            gen = make_qwen35_generate_fn(self.loaded, max_new_tokens=self.config.eval_max_new_tokens, temperature=0.0)
                            model.eval()
                            metrics = evaluate_suite(self.eval_cases, gen, max_cases=self.config.max_eval_cases)
                            model.train()
                        else:
                            model.eval()
                            metrics = self.eval_fn(self.loaded, self.eval_cases, self.config.max_eval_cases)
                            model.train()
                    finally:
                        if gc_was:
                            try:
                                model.gradient_checkpointing_enable()
                                if hasattr(model, "config"):
                                    model.config.use_cache = False
                            except Exception:
                                pass
                    metrics["training_stability"] = training_stability_metrics(
                        losses=losses_hist, kl_values=kl_hist, entropy_values=entropy_hist,
                        reward_values=rewards_hist, grad_norms=grad_hist, lr_values=lr_hist)
                    metrics["reward_hacking"] = hacking
                    score = float(metrics.get("overall_accuracy", 0.0))
                    if score > self.best_metric:
                        self.best_metric = score
                        self._save_checkpoint(f"best_step_{step_idx:06d}")
                    gate = regression_gate(self.baseline_metrics, metrics,
                                           thresholds=self.config.regression_thresholds) if (
                        self.config.regression_gate and self.baseline_metrics) else {"ok": True, "regressions": []}
                    if self.config.stop_on_kl_spike and (
                        update.get("kl", 0.0) > self.config.max_kl_spike
                        or (metrics.get("training_stability") or {}).get("kl_spike")):
                        gate["ok"] = False
                        gate.setdefault("regressions", []).append(
                            {"metric": "kl", "value": update.get("kl"), "threshold": self.config.max_kl_spike,
                             "reason": "kl_spike"})
                    entry["eval"] = {k: v for k, v in metrics.items() if k not in ("per_case", "simulation")}
                    entry["regression_gate"] = gate
                    if not gate.get("ok"):
                        self.stopped_early = True
                        self.stop_reason = "regression_or_kl_gate"
                        best = self.output_dir / "checkpoints" / f"best_step_{step_idx:06d}"
                        if best.is_dir():
                            try:
                                self._load_checkpoint(best)
                            except Exception:
                                pass
                        print(f"[GRPO] stopping at step {step_idx}: {gate.get('regressions')}")
        finally:
            env.close()
        final_ckpt = self._save_checkpoint(f"step_{self.global_step:06d}")
        out = {
            "schema": "zion_agent.stage2_grpo_result.v1",
            "config": self.config.to_dict(),
            "experiment_fingerprint": experiment_fingerprint(self.config.to_dict()),
            "model": self.loaded.summary(),
            "global_step": self.global_step,
            "stopped_early": self.stopped_early,
            "stop_reason": self.stop_reason,
            "best_metric": self.best_metric,
            "final_checkpoint": str(final_ckpt),
            "stability": training_stability_metrics(
                losses=losses_hist, kl_values=kl_hist, entropy_values=entropy_hist,
                reward_values=rewards_hist, grad_norms=grad_hist, lr_values=lr_hist),
            "history": self.history,
            "elapsed_s": round(time.time() - started, 2),
        }
        save_metrics(self.output_dir / "stage2_metrics.json", out)
        return out
