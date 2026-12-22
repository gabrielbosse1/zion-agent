"""Stage 3 general RL (PPO) over robot-agnostic MuJoCo simulations.

The policy is the Qwen3.5 backbone (optionally carrying Stage-1/2 LoRA weights)
with a lightweight discrete actor/critic head.  Continuous joint/gripper actions
are represented by a **tokenized discrete action codec**: each action dimension
is quantised into ``n_bins`` discrete tokens; the policy head outputs categorical
distributions over those token ids and the codec decodes them back to normalized
actions in ``[-1, 1]``.  No scripted policy or demonstration is used as a
learning substitute: every transition comes from real environment interaction
through :class:`~zion_agent.rl.env.RobotAgnosticRLEnv` (including Menagerie
robots when available).

Stage-3 updates use PPO clipping, GAE, a value critic, entropy bonus, KL
regularisation to the frozen reference model (the Stage-2 checkpoint), gradient
clipping, replay of Stage-1/2 SFT samples, held-out robot/task evaluation and a
regression gate.
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .evaluation import (
    EvalCase,
    experiment_fingerprint,
    regression_gate,
    save_metrics,
    training_stability_metrics,
)
from .lora_adapter import ReferenceAdapter, adapter_state_dict, load_adapter_state_dict, trainable_parameters
from .qwen35_collator import Qwen35LossMaskedCollator
from .qwen35_model import LoadedQwen35, load_qwen35_model


class RLTrainingError(Exception):
    """Structured Stage-3 error."""

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}


@dataclass
class ActionCodecConfig:
    n_bins: int = 5
    low: float = -1.0
    high: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TokenizedActionCodec:
    """Quantise continuous actions into per-dimension discrete tokens."""

    def __init__(self, action_dim: int, *, n_bins: int = 5, low: float = -1.0, high: float = 1.0):
        if int(action_dim) <= 0:
            raise RLTrainingError("invalid_action_dim", "action_dim must be positive.")
        if int(n_bins) < 2:
            raise RLTrainingError("invalid_bins", "n_bins must be >= 2.")
        self.action_dim = int(action_dim)
        self.n_bins = int(n_bins)
        self.low = float(low)
        self.high = float(high)
        self.centers = np.linspace(self.low, self.high, self.n_bins, dtype=np.float32)
        self.bin_tokens = [f"<act_bin_{i}>" for i in range(self.n_bins)]

    def encode_bins(self, action: Any) -> list[int]:
        arr = np.asarray(action, dtype=float).reshape(-1)
        if arr.shape != (self.action_dim,):
            raise RLTrainingError("action_shape", f"Expected action dim {self.action_dim}, got {arr.shape}.")
        clipped = np.clip(arr, self.low, self.high)
        scaled = (clipped - self.low) / max(1e-9, self.high - self.low) * (self.n_bins - 1)
        return [int(x) for x in np.rint(scaled).astype(int)]

    def decode_bins(self, bins: list[int], *, action_dim: int | None = None) -> np.ndarray:
        dim = self.action_dim if action_dim is None else int(action_dim)
        if dim <= 0 or dim > self.action_dim:
            raise RLTrainingError("bin_shape", f"Requested action_dim {dim} outside codec range 1..{self.action_dim}.")
        if len(bins) < dim:
            raise RLTrainingError("bin_shape", f"Expected at least {dim} bins, got {len(bins)}.")
        out = np.asarray([self.centers[int(np.clip(int(bins[i]), 0, self.n_bins - 1))] for i in range(dim)],
                         dtype=np.float32)
        return out

    def token_strings(self, bins: list[int]) -> list[str]:
        return [self.bin_tokens[int(np.clip(b, 0, self.n_bins - 1))] for b in bins]


@dataclass
class GeneralRLConfig:
    """Stage 3 PPO configuration."""

    output_dir: str = "outputs/stage3_rl"
    total_steps: int = 128
    rollout_steps: int = 32
    epochs: int = 3
    minibatch_size: int = 16
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    kl_coef: float = 0.02
    replay_weight: float = 0.05
    replay_every: int = 2
    n_bins: int = 5
    action_mode: str = "joint_delta"
    control_dt: float = 0.02
    max_episode_steps: int = 40
    max_prompt_tokens: int = 1024
    train_envs: list[dict[str, Any]] = field(default_factory=lambda: [
        {"task": "reach", "robot_model": "rebot_b601_rs"},
        {"task": "reach_sorting", "robot_model": "rebot_b601_rs"},
    ])
    eval_envs: list[dict[str, Any]] = field(default_factory=list)
    seed: int = 3407
    save_every: int = 16
    eval_every: int = 32
    log_every: int = 8
    resume_from: str = ""
    regression_gate: bool = True
    regression_thresholds: dict[str, float] = field(default_factory=dict)
    max_kl_spike: float = 0.5
    stop_on_kl_spike: bool = True
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def serialize_observation(obs: dict[str, Any], *, max_chars: int = 1400) -> str:
    """Serialize a model-facing observation dict compactly and deterministically."""
    parts: dict[str, Any] = {}
    for key in sorted(obs):
        val = obs[key]
        arr = np.asarray(val)
        if arr.dtype == np.uint8 and arr.ndim >= 2:
            # Camera images are represented by shape/statistics in the text prompt;
            # Stage-3 PPO uses the lightweight discrete actor/critic head.
            parts[key] = {"image_shape": list(arr.shape), "mean": round(float(arr.mean()), 2)}
        elif arr.ndim == 0:
            parts[key] = round(float(arr), 5)
        else:
            flat = arr.reshape(-1)
            if flat.size <= 32:
                parts[key] = [round(float(x), 5) for x in flat]
            else:
                parts[key] = {"shape": list(arr.shape), "mean": round(float(flat.mean()), 5),
                              "std": round(float(flat.std()), 5)}
    text = json.dumps(parts, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    if len(text) > max_chars:
        text = text[: max_chars - 3] + "..."
    return text


def build_stage3_prompt(*, task: str, robot_model: str, obs_text: str,
                        action_dim: int, n_bins: int) -> str:
    """Deterministic text prompt describing the robot-agnostic control step."""
    return (
        "You are a general robot-control policy. Select one discrete action bin per action "
        f"dimension to maximize task reward across robots and tasks.\n"
        f"Robot: {robot_model}\nTask: {task}\nAction dimensions: {action_dim}; bins per dimension: "
        f"{n_bins} spanning normalized joint deltas/gripper command in [-1, 1].\n"
        f"Observation: {obs_text}\n"
        "Choose the action bins."
    )


def _torch():
    try:
        import torch
        import torch.nn as nn
    except Exception as exc:  # pragma: no cover
        raise RLTrainingError("torch_missing", "PyTorch is required for Stage-3 RL.") from exc
    return torch, nn


def _config_key(cfg: dict[str, Any]) -> str:
    return json.dumps(cfg, sort_keys=True, default=str)


class QwenDiscreteActorCritic:
    """Qwen3.5 hidden-state policy head over discrete action bins + value head.

    The base model is shared with the loaded Qwen3.5 backbone.  Heads are
    ``nn.Linear(hidden_size, action_dim * n_bins)`` and ``nn.Linear(hidden_size, 1)``.
    Only heads + LoRA adapter parameters are trainable.
    """

    def __init__(self, loaded: LoadedQwen35, action_dim: int, *, n_bins: int = 5):
        torch, nn = _torch()
        self.loaded = loaded
        self.model = loaded.model
        self.tokenizer = loaded.tokenizer
        self.action_dim = int(action_dim)
        self.n_bins = int(n_bins)
        hidden = int(getattr(self.model.config, "hidden_size", 0) or 0)
        if hidden <= 0:
            text_cfg = getattr(self.model.config, "text_config", None)
            hidden = int(getattr(text_cfg, "hidden_size", 0) or 0)
        if hidden <= 0:
            raise RLTrainingError("hidden_size_unknown", "Could not determine Qwen3.5 hidden size.")
        self.hidden_size = hidden
        self.policy_head = nn.Linear(hidden, self.action_dim * self.n_bins)
        self.value_head = nn.Linear(hidden, 1)
        device = next(self.model.parameters()).device
        self.policy_head.to(device)
        self.value_head.to(device)

    def parameters(self) -> list[Any]:
        return [*self.policy_head.parameters(), *self.value_head.parameters(),
                *trainable_parameters(self.model)]

    def to(self, device: Any) -> "QwenDiscreteActorCritic":
        self.policy_head.to(device)
        self.value_head.to(device)
        return self

    def encode(self, prompt_ids: Any, attention_mask: Any | None = None) -> Any:
        """Return last-token hidden state from the Qwen3.5 backbone."""
        torch, _ = _torch()
        kwargs: dict[str, Any] = {"input_ids": prompt_ids, "output_hidden_states": True,
                                  "use_cache": False}
        if attention_mask is not None:
            kwargs["attention_mask"] = attention_mask
        out = self.model(**kwargs)
        hidden = getattr(out, "hidden_states", None)
        if hidden is None or len(hidden) == 0:
            # Some wrappers expose last_hidden_state on .model.
            base = getattr(self.model, "model", None)
            if base is None:
                raise RLTrainingError("hidden_states_unavailable", "Model forward returned no hidden_states.")
            hout = base(input_ids=prompt_ids, attention_mask=attention_mask, use_cache=False)
            last = hout.last_hidden_state
        else:
            last = hidden[-1]
        if attention_mask is not None:
            lengths = attention_mask.sum(dim=1) - 1
            gather_idx = lengths.clamp(min=0)
            return last[torch.arange(last.shape[0], device=last.device), gather_idx]
        return last[:, -1, :]

    def forward_heads(self, hidden: Any) -> tuple[Any, Any]:
        hidden = hidden.float()
        logits = self.policy_head(hidden).view(-1, self.action_dim, self.n_bins)
        value = self.value_head(hidden).squeeze(-1)
        return logits, value


def _policy_step(model_wrapper: QwenDiscreteActorCritic, prompt_ids: Any, attention: Any | None,
                 *, deterministic: bool = False, seed: int | None = None) -> dict[str, Any]:
    torch, _ = _torch()
    hidden = model_wrapper.encode(prompt_ids, attention)
    logits, value = model_wrapper.forward_heads(hidden)
    dist = torch.distributions.Categorical(logits=logits)
    if deterministic:
        bins = logits.argmax(dim=-1)
    else:
        if seed is not None:
            torch.manual_seed(int(seed))
        bins = dist.sample()
    logp = dist.log_prob(bins).sum(dim=-1)
    entropy = dist.entropy().sum(dim=-1)
    return {
        "bins": bins[0].detach().cpu().tolist(),
        "logp": logp[0],
        "value": value[0],
        "entropy": entropy[0],
        "logits": logits,
        "dist": dist,
    }


class GeneralRLTrainer:
    """PPO trainer for the tokenized-action Qwen3.5 actor/critic."""

    def __init__(self, config: GeneralRLConfig | dict[str, Any], *,
                 model_loader: Callable[..., LoadedQwen35] | None = None,
                 replay_samples: list[dict[str, Any]] | None = None,
                 eval_fn: Callable[[LoadedQwen35, list[EvalCase], int | None], dict[str, Any]] | None = None,
                 eval_cases: list[EvalCase] | None = None,
                 baseline_metrics: dict[str, Any] | None = None,
                 env_factory: Callable[..., Any] | None = None):
        self.config = config if isinstance(config, GeneralRLConfig) else GeneralRLConfig(**dict(config))
        self.model_loader = model_loader or load_qwen35_model
        self.replay_samples = list(replay_samples or [])
        self.eval_fn = eval_fn
        self.eval_cases = list(eval_cases or [])
        self.baseline_metrics = dict(baseline_metrics or {})
        self.env_factory = env_factory
        self.output_dir = Path(self.config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.loaded: LoadedQwen35 | None = None
        self.actor_critic: QwenDiscreteActorCritic | None = None
        self.codec: TokenizedActionCodec | None = None
        self._action_dims: dict[str, int] = {}
        self.reference: ReferenceAdapter | None = None
        self.reference_heads: dict[str, Any] | None = None
        self._optimizer: Any = None
        self.global_step = 0
        self.history: list[dict[str, Any]] = []
        self.best_metric = -1.0
        self.stopped_early = False
        self.stop_reason = ""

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
        if self.actor_critic is not None:
            torch.save({"policy_head": self.actor_critic.policy_head.state_dict(),
                        "value_head": self.actor_critic.value_head.state_dict()},
                       ckpt / "heads.pt")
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
        if self.actor_critic is not None and (ckpt / "heads.pt").is_file():
            heads = torch.load(ckpt / "heads.pt", map_location="cpu", weights_only=False)
            self.actor_critic.policy_head.load_state_dict(heads["policy_head"])
            self.actor_critic.value_head.load_state_dict(heads["value_head"])
        if self._optimizer is not None and (ckpt / "optimizer.pt").is_file():
            self._optimizer.load_state_dict(
                torch.load(ckpt / "optimizer.pt", map_location="cpu", weights_only=False))

    def _make_env(self, cfg: dict[str, Any], *, seed: int) -> Any:
        if self.env_factory is not None:
            return self.env_factory(cfg, seed=seed)
        from ..rl.env import make_env
        from ..sim.menagerie import is_model_available

        c = dict(cfg)
        task = str(c.pop("task", "reach"))
        robot_model = str(c.pop("robot_model", "rebot_b601_rs"))
        if robot_model != "rebot_b601_rs":
            ok, reason = is_model_available(robot_model)
            if not ok:
                raise RLTrainingError("robot_unavailable",
                                      f"Robot model {robot_model!r} is unavailable: {reason}")
        c.setdefault("action_mode", self.config.action_mode)
        c.setdefault("control_dt", self.config.control_dt)
        c.setdefault("max_episode_steps", self.config.max_episode_steps)
        c.setdefault("include_camera", False)
        return make_env(task, robot_model, seed=seed, **c)

    def _active_env_configs(self) -> tuple[list[dict[str, Any]], list[str]]:
        """Filter configured train envs to those actually available (with reasons)."""
        from ..sim.menagerie import is_model_available

        usable: list[dict[str, Any]] = []
        skipped: list[str] = []
        for cfg in self.config.train_envs:
            robot = str(cfg.get("robot_model", "rebot_b601_rs"))
            if robot != "rebot_b601_rs":
                ok, reason = is_model_available(robot)
                if not ok:
                    skipped.append(f"{robot}:{reason}")
                    continue
            usable.append(dict(cfg))
        if not usable:
            raise RLTrainingError("no_available_train_envs",
                                  "No configured Stage-3 train environments are available.",
                                  {"skipped": skipped})
        return usable, skipped

    def _obs_prompt_ids(self, prompt: str, device: Any) -> tuple[Any, Any]:
        import torch

        enc = self.loaded.tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
        ids = enc["input_ids"]
        if ids.shape[1] > int(self.config.max_prompt_tokens):
            ids = ids[:, -int(self.config.max_prompt_tokens):]
        attn = torch.ones_like(ids)
        return ids.to(device), attn.to(device)

    def _evaluate_envs(self, env_configs: list[dict[str, Any]], *, episodes: int = 1,
                       max_steps: int = 60, seed: int = 9000) -> dict[str, Any]:
        import torch

        assert self.actor_critic is not None and self.codec is not None
        model = self.actor_critic
        was_training = self.loaded.model.training
        self.loaded.model.eval()
        results = []
        try:
            for ci, cfg in enumerate(env_configs):
                try:
                    env = self._make_env(cfg, seed=seed + ci)
                except Exception as exc:
                    results.append({"config": dict(cfg), "available": False, "error": str(exc)})
                    continue
                try:
                    task = str(cfg.get("task", "reach"))
                    robot = str(cfg.get("robot_model", "rebot_b601_rs"))
                    rewards, successes, lengths = [], [], []
                    for ep in range(int(episodes)):
                        obs, _ = env.reset(seed=seed + ci * 100 + ep)
                        total = 0.0
                        done = False
                        steps = 0
                        for _ in range(int(max_steps)):
                            prompt = build_stage3_prompt(
                                task=task, robot_model=robot,
                                obs_text=serialize_observation(obs),
                                action_dim=self.codec.action_dim, n_bins=self.codec.n_bins,
                            )
                            ids, attn = self._obs_prompt_ids(prompt, next(self.loaded.model.parameters()).device)
                            with torch.no_grad():
                                step_out = _policy_step(model, ids, attn, deterministic=True)
                            env_dim = int(np.prod(env.action_space.shape))
                            if env_dim > self.codec.action_dim:
                                raise RLTrainingError(
                                    "action_dim_exceeds_policy",
                                    f"Env action dim {env_dim} exceeds policy action dim {self.codec.action_dim}.",
                                )
                            action = self.codec.decode_bins(step_out["bins"], action_dim=env_dim)
                            obs, reward, term, trunc, info = env.step(action)
                            total += float(reward)
                            steps += 1
                            if term or trunc:
                                done = True
                                successes.append(bool(info.get("success")))
                                break
                        rewards.append(total)
                        lengths.append(steps)
                        if not done:
                            successes.append(False)
                    results.append({
                        "config": dict(cfg), "available": True,
                        "mean_reward": round(float(np.mean(rewards)), 4) if rewards else 0.0,
                        "success_rate": round(sum(successes) / max(1, len(successes)), 4),
                        "mean_length": round(float(np.mean(lengths)), 2) if lengths else 0.0,
                        "episodes": int(episodes),
                    })
                finally:
                    try:
                        env.close()
                    except Exception:
                        pass
        finally:
            if was_training:
                self.loaded.model.train()
        usable = [r for r in results if r.get("available")]
        success_rate = round(float(np.mean([r["success_rate"] for r in usable])), 4) if usable else 0.0
        return {
            "environments": results,
            "mean_reward": round(float(np.mean([r["mean_reward"] for r in usable])), 4) if usable else 0.0,
            "success_rate": success_rate,
            "task_success_rate": success_rate,
            "available_envs": len(usable),
            "requested_envs": len(env_configs),
        }

    def fit(self, *, model_id: str = "Qwen/Qwen3.5-0.8B", revision: str | None = None,
            existing_adapter_state: dict[str, Any] | None = None,
            local_files_only: bool = False) -> dict[str, Any]:
        import torch

        torch.manual_seed(int(self.config.seed))
        random.seed(int(self.config.seed))
        np.random.seed(int(self.config.seed))
        train_configs, skipped = self._active_env_configs()
        # Determine the maximum action dimension across train + available eval robots
        # so one policy/codec can evaluate heterogeneous robots (e.g. 7-DoF B601 vs
        # 8-DoF Franka Panda) by using the first env_dim bins.
        action_dims: dict[str, int] = {}
        for i, c in enumerate(list(train_configs) + list(self.config.eval_envs)):
            key = _config_key(c)
            if key in action_dims:
                continue
            try:
                probe = self._make_env(c, seed=int(self.config.seed) + i)
                try:
                    action_dims[key] = int(np.prod(probe.action_space.shape))
                finally:
                    probe.close()
            except Exception:
                # Train envs are required; unavailable eval robots are reported later.
                if c in train_configs:
                    raise
        train_dims = [action_dims[_config_key(c)] for c in train_configs if _config_key(c) in action_dims]
        if not train_dims:
            raise RLTrainingError("no_action_dims", "Could not determine action dimensions for any train env.")
        action_dim = int(max(action_dims.values()))
        self._action_dims = action_dims
        self.codec = TokenizedActionCodec(action_dim, n_bins=int(self.config.n_bins))
        self.loaded = self.model_loader(
            model_id, revision, adapter_mode="lora", quantization="none",
            adapter_backend="internal", lora_rank=16, lora_alpha=32.0, lora_dropout=0.05,
            include_vision=True, train_linear_attention=True, dtype="auto",
            local_files_only=bool(local_files_only), gradient_checkpointing=True,
            lora_seed=int(self.config.seed), existing_adapter_state=existing_adapter_state,
        )
        self.loaded.model.train()
        self.actor_critic = QwenDiscreteActorCritic(self.loaded, action_dim, n_bins=int(self.config.n_bins))
        device = next(self.loaded.model.parameters()).device
        self.actor_critic.to(device)
        params = self.actor_critic.parameters()
        self._optimizer = torch.optim.AdamW(params, lr=float(self.config.learning_rate),
                                           weight_decay=float(self.config.weight_decay))
        if self.config.kl_coef > 0:
            self.reference = ReferenceAdapter(self.loaded.model)
            self.reference_heads = {
                "policy_head": {k: v.detach().cpu().clone() for k, v in self.actor_critic.policy_head.state_dict().items()},
                "value_head": {k: v.detach().cpu().clone() for k, v in self.actor_critic.value_head.state_dict().items()},
            }
        if self.config.resume_from:
            self._load_checkpoint(self.config.resume_from)
        collator = Qwen35LossMaskedCollator(self.loaded.processor, tokenizer=self.loaded.tokenizer,
                                            max_length=2048, include_images=False) if self.replay_samples else None
        envs = [self._make_env(c, seed=int(self.config.seed) + i * 101) for i, c in enumerate(train_configs)]
        env_cfg_for = train_configs
        env_idx = 0
        env = envs[0]
        obs, _ = env.reset(seed=int(self.config.seed) + 7)
        ep_reward = 0.0
        ep_success = False
        ep_len = 0
        total_steps = int(self.config.total_steps)
        rollout_steps = max(1, int(self.config.rollout_steps))
        rewards_hist, losses_hist, kl_hist, ent_hist, grad_hist, lr_hist = [], [], [], [], [], []
        started = time.time()
        try:
            while self.global_step < total_steps and not self.stopped_early:
                n_steps = min(rollout_steps, total_steps - self.global_step)
                obs_list, act_list, old_logp_list, val_list, rew_list, done_list = [], [], [], [], [], []
                for _ in range(n_steps):
                    cfg = env_cfg_for[env_idx]
                    task = str(cfg.get("task", "reach"))
                    robot = str(cfg.get("robot_model", "rebot_b601_rs"))
                    prompt = build_stage3_prompt(
                        task=task, robot_model=robot, obs_text=serialize_observation(obs),
                        action_dim=self.codec.action_dim, n_bins=self.codec.n_bins,
                    )
                    ids, attn = self._obs_prompt_ids(prompt, device)
                    step_out = _policy_step(self.actor_critic, ids, attn, deterministic=False,
                                            seed=int(self.config.seed) + self.global_step * 131 + len(obs_list))
                    bins = step_out["bins"]
                    env_dim = int(np.prod(env.action_space.shape))
                    if env_dim > self.codec.action_dim:
                        raise RLTrainingError(
                            "action_dim_exceeds_policy",
                            f"Env action dim {env_dim} exceeds policy action dim {self.codec.action_dim}.",
                        )
                    action = self.codec.decode_bins(bins, action_dim=env_dim)
                    next_obs, reward, term, trunc, info = env.step(action)
                    done = bool(term or trunc)
                    ep_reward += float(reward)
                    ep_len += 1
                    ep_success = ep_success or bool(info.get("success"))
                    obs_list.append((ids.detach().cpu(), attn.detach().cpu()))
                    act_list.append(list(bins))
                    old_logp_list.append(float(step_out["logp"].detach().cpu().item()))
                    val_list.append(float(step_out["value"].detach().cpu().item()))
                    rew_list.append(float(reward))
                    done_list.append(done)
                    obs = next_obs
                    if done:
                        rewards_hist.append(ep_reward)
                        ep_reward, ep_len, ep_success = 0.0, 0, False
                        env_idx = (env_idx + 1) % len(envs)
                        env = envs[env_idx]
                        obs, _ = env.reset(seed=int(self.config.seed) + self.global_step * 97 + env_idx)
                # Bootstrap value.
                cfg = env_cfg_for[env_idx]
                prompt = build_stage3_prompt(
                    task=str(cfg.get("task", "reach")), robot_model=str(cfg.get("robot_model", "rebot_b601_rs")),
                    obs_text=serialize_observation(obs), action_dim=self.codec.action_dim,
                    n_bins=self.codec.n_bins,
                )
                ids, attn = self._obs_prompt_ids(prompt, device)
                with torch.no_grad():
                    last_out = _policy_step(self.actor_critic, ids, attn, deterministic=True)
                last_val = float(last_out["value"].detach().cpu().item())
                # GAE
                adv = np.zeros(n_steps, dtype=np.float32)
                last_gae = 0.0
                for t in reversed(range(n_steps)):
                    next_val = last_val if t == n_steps - 1 else val_list[t + 1]
                    nonterminal = 0.0 if done_list[t] else 1.0
                    delta = rew_list[t] + self.config.gamma * next_val * nonterminal - val_list[t]
                    last_gae = delta + self.config.gamma * self.config.gae_lambda * nonterminal * last_gae
                    adv[t] = last_gae
                ret = adv + np.asarray(val_list, dtype=np.float32)
                adv_t = torch.as_tensor(adv, dtype=torch.float32, device=device)
                if n_steps > 1 and float(adv_t.std().item()) > 1e-8:
                    adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
                else:
                    adv_t = adv_t - adv_t.mean()
                # Reference action distributions (frozen Stage-2 model + initial heads).
                ref_logits_all: list[Any] = []
                if self.reference is not None and self.config.kl_coef > 0:
                    live = self.reference.swap_in()
                    live_p = {k: v.detach().clone() for k, v in self.actor_critic.policy_head.state_dict().items()}
                    live_v = {k: v.detach().clone() for k, v in self.actor_critic.value_head.state_dict().items()}
                    try:
                        with torch.no_grad():
                            self.actor_critic.policy_head.load_state_dict(self.reference_heads["policy_head"])
                            self.actor_critic.value_head.load_state_dict(self.reference_heads["value_head"])
                            for ids_cpu, attn_cpu in obs_list:
                                ids_d = ids_cpu.to(device)
                                attn_d = attn_cpu.to(device)
                                out = _policy_step(self.actor_critic, ids_d, attn_d, deterministic=True)
                                ref_logits_all.append(out["logits"][0].detach().cpu().clone())
                    finally:
                        self.reference.swap_out(live)
                        self.actor_critic.policy_head.load_state_dict(live_p)
                        self.actor_critic.value_head.load_state_dict(live_v)
                # PPO epochs
                self._optimizer.zero_grad(set_to_none=True)
                total_loss = 0.0
                total_kl = 0.0
                total_ent = 0.0
                grad_norm = 0.0
                n_batches = 0
                for epoch in range(max(1, int(self.config.epochs))):
                    perm = torch.randperm(n_steps, device=device)
                    for start in range(0, n_steps, max(1, int(self.config.minibatch_size))):
                        idxs = perm[start:start + max(1, int(self.config.minibatch_size))].tolist()
                        batch_loss = torch.tensor(0.0, device=device)
                        for idx in idxs:
                            ids_cpu, attn_cpu = obs_list[idx]
                            ids_d = ids_cpu.to(device)
                            attn_d = attn_cpu.to(device)
                            hidden = self.actor_critic.encode(ids_d, attn_d)
                            logits, value = self.actor_critic.forward_heads(hidden)
                            dist = torch.distributions.Categorical(logits=logits)
                            bins_t = torch.tensor([act_list[idx]], dtype=torch.long, device=device)
                            new_logp = dist.log_prob(bins_t).sum(dim=-1)[0]
                            old_lp = torch.tensor(old_logp_list[idx], dtype=torch.float32, device=device)
                            ratio = torch.exp((new_logp - old_lp).clamp(-20.0, 20.0))
                            clipped = ratio.clamp(1.0 - self.config.clip_eps, 1.0 + self.config.clip_eps)
                            pg_loss = -torch.min(ratio * adv_t[idx], clipped * adv_t[idx])
                            value_loss = (value[0] - torch.tensor(ret[idx], dtype=torch.float32, device=device)) ** 2
                            ent = dist.entropy().sum(dim=-1).mean()
                            kl_val = torch.tensor(0.0, device=device)
                            if ref_logits_all:
                                ref_logits = ref_logits_all[idx].to(device)
                                ref_dist = torch.distributions.Categorical(logits=ref_logits)
                                kl_val = torch.distributions.kl_divergence(dist, ref_dist).sum()
                            loss_i = (pg_loss + self.config.value_coef * value_loss
                                      + self.config.kl_coef * kl_val
                                      - self.config.entropy_coef * ent)
                            loss_i = loss_i / float(n_steps * max(1, self.config.epochs))
                            loss_i.backward()
                            total_loss += float(loss_i.detach().cpu().item()) * n_steps * max(1, self.config.epochs)
                            total_kl += float(kl_val.detach().cpu().item())
                            total_ent += float(ent.detach().cpu().item())
                        n_batches += len(idxs)
                replay_loss_val = 0.0
                if collator is not None and self.replay_samples and self.config.replay_weight > 0 and (
                        (self.global_step // n_steps) % max(1, self.config.replay_every) == 0):
                    sample = self.replay_samples[(self.global_step // n_steps) % len(self.replay_samples)]
                    batch = collator([sample])
                    batch = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in batch.items() if k != "_unlocated"}
                    from .stage_sft import _forward_loss
                    rl_loss, _, _ = _forward_loss(self.loaded.model, batch)
                    if rl_loss is not None and torch.isfinite(rl_loss):
                        (self.config.replay_weight * rl_loss).backward()
                        replay_loss_val = float(rl_loss.detach().cpu().item())
                gn = torch.nn.utils.clip_grad_norm_(params, float(self.config.grad_clip))
                grad_norm = float(gn.detach().cpu().item() if hasattr(gn, "detach") else gn)
                self._optimizer.step()
                self._optimizer.zero_grad(set_to_none=True)
                self.global_step += n_steps
                mean_reward = float(np.mean(rew_list))
                mean_kl = total_kl / max(1, n_batches)
                mean_ent = total_ent / max(1, n_batches)
                losses_hist.append(total_loss / max(1, n_batches))
                kl_hist.append(mean_kl)
                ent_hist.append(mean_ent)
                grad_hist.append(grad_norm)
                lr_hist.append(float(self.config.learning_rate))
                entry = {
                    "step": self.global_step, "mean_reward": round(mean_reward, 4),
                    "mean_kl": round(mean_kl, 5), "mean_entropy": round(mean_ent, 5),
                    "loss": round(total_loss / max(1, n_batches), 5),
                    "replay_loss": round(replay_loss_val, 5), "grad_norm": grad_norm,
                    "episodes_completed": len(rewards_hist),
                    "elapsed_s": round(time.time() - started, 2),
                }
                self.history.append(entry)
                if self.global_step % max(1, int(self.config.log_every)) == 0:
                    print(f"[RL] step {self.global_step}/{total_steps} reward={mean_reward:.3f} "
                          f"kl={mean_kl:.4f} ent={mean_ent:.3f}")
                if self.global_step % max(1, int(self.config.save_every)) == 0:
                    self._save_checkpoint(f"step_{self.global_step:06d}")
                if self.global_step % max(1, int(self.config.eval_every)) == 0:
                    eval_envs = list(self.config.eval_envs or train_configs)
                    metrics = self._evaluate_envs(eval_envs, episodes=1, max_steps=self.config.max_episode_steps)
                    metrics["training_stability"] = training_stability_metrics(
                        losses=losses_hist, kl_values=kl_hist, entropy_values=ent_hist,
                        reward_values=rewards_hist, grad_norms=grad_hist, lr_values=lr_hist)
                    score = float(metrics.get("success_rate", 0.0))
                    if score > self.best_metric:
                        self.best_metric = score
                        self._save_checkpoint(f"best_step_{self.global_step:06d}")
                    if self.eval_fn is not None and self.eval_cases:
                        model_was = self.loaded.model.training
                        self.loaded.model.eval()
                        text_metrics = self.eval_fn(self.loaded, self.eval_cases, 48)
                        if model_was:
                            self.loaded.model.train()
                        metrics["text_eval"] = {k: v for k, v in text_metrics.items()
                                                if k not in ("per_case", "simulation")}
                    gate = regression_gate(self.baseline_metrics, metrics,
                                           thresholds=self.config.regression_thresholds) if (
                        self.config.regression_gate and self.baseline_metrics) else {"ok": True, "regressions": []}
                    if self.config.stop_on_kl_spike and mean_kl > self.config.max_kl_spike:
                        gate["ok"] = False
                        gate.setdefault("regressions", []).append(
                            {"metric": "kl", "value": mean_kl, "threshold": self.config.max_kl_spike,
                             "reason": "kl_spike"})
                    entry["eval"] = metrics
                    entry["regression_gate"] = gate
                    if not gate.get("ok"):
                        self.stopped_early = True
                        self.stop_reason = "regression_or_kl_gate"
                        best = self.output_dir / "checkpoints" / f"best_step_{self.global_step:06d}"
                        if best.is_dir():
                            try:
                                self._load_checkpoint(best)
                            except Exception:
                                pass
                        print(f"[RL] stopping at step {self.global_step}: {gate.get('regressions')}")
        finally:
            for e in envs:
                try:
                    e.close()
                except Exception:
                    pass
        final_ckpt = self._save_checkpoint(f"step_{self.global_step:06d}")
        out = {
            "schema": "zion_agent.stage3_rl_result.v1",
            "config": self.config.to_dict(),
            "experiment_fingerprint": experiment_fingerprint(self.config.to_dict()),
            "model": self.loaded.summary(),
            "action_codec": {"action_dim": self.codec.action_dim, "n_bins": self.codec.n_bins,
                             "bin_tokens": self.codec.bin_tokens,
                             "centers": [float(x) for x in self.codec.centers]},
            "skipped_train_envs": skipped,
            "global_step": self.global_step,
            "stopped_early": self.stopped_early,
            "stop_reason": self.stop_reason,
            "best_metric": self.best_metric,
            "final_checkpoint": str(final_ckpt),
            "stability": training_stability_metrics(
                losses=losses_hist, kl_values=kl_hist, entropy_values=ent_hist,
                reward_values=rewards_hist, grad_norms=grad_hist, lr_values=lr_hist),
            "history": self.history,
            "elapsed_s": round(time.time() - started, 2),
        }
        save_metrics(self.output_dir / "stage3_metrics.json", out)
        return out
