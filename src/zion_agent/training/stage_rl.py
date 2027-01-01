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

import hashlib
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..rl.vector import VectorEnvs
from ..rng import derive_seed, seed_torch
from .checkpointing import CheckpointError
from .evaluation import (
    experiment_fingerprint,
    save_metrics,
    training_stability_metrics,
)
from .lora_adapter import ReferenceAdapter, trainable_parameters
from .qwen35_collator import Qwen35LossMaskedCollator
from .qwen35_model import LoadedQwen35, load_qwen35_model
from .settings import GeneralRLConfig
from .trainer_base import StageTrainer, is_oom_error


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
        out = np.asarray(
            [self.centers[int(np.clip(int(bins[i]), 0, self.n_bins - 1))] for i in range(dim)], dtype=np.float32
        )
        return out

    def token_strings(self, bins: list[int]) -> list[str]:
        return [self.bin_tokens[int(np.clip(b, 0, self.n_bins - 1))] for b in bins]


Prompt = tuple[list[int], np.ndarray]


def state_values(obs: dict[str, Any], *, semantics: str = "") -> tuple[str, np.ndarray]:
    """The observation as one row of numbers, and a name for how they are arranged."""
    names, values = [], []
    for key in sorted(obs):
        arr = np.asarray(obs[key], dtype=np.float32).reshape(-1)
        if arr.size > 32:
            arr = np.array([arr.mean(), arr.std()], dtype=np.float32)  # camera images: statistics only
        names.append(f"{key}:{arr.size}")
        values.append(arr)
    name = ",".join(names)
    return (f"{semantics}|{name}" if semantics else name), np.concatenate(values)


def state_normalization(states: Any) -> tuple[np.ndarray, np.ndarray]:
    """Mean/std per state column, ignoring NaN slots a robot does not have; safe fallback 1e-3."""
    arr = np.asarray(states, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return np.zeros(0, dtype=np.float32), np.ones(0, dtype=np.float32)
    finite = np.isfinite(arr)
    counts = finite.sum(axis=0)
    safe_counts = np.maximum(counts, 1)
    mean = np.where(counts > 0, np.where(finite, arr, 0.0).sum(axis=0) / safe_counts, 0.0)
    centered = np.where(finite, arr - mean, 0.0)
    variance = np.where(counts > 0, (centered**2).sum(axis=0) / safe_counts, 0.0)
    std = np.sqrt(variance)
    std = np.where(std < 1e-3, 1e-3, std)
    return mean.astype(np.float32), std.astype(np.float32)


def layout_semantics(cfg: dict[str, Any]) -> str:
    """Robot/arm semantics of a configuration: model, task, DOF and whether a gripper is present.

    Uses a materialized model spec when already available, otherwise the corrected Menagerie
    catalog tags (which match the introspected model). This keeps the layout key identical before
    and after asset materialization and across spawned/local workers.
    """
    task = str(cfg.get("task", "reach"))
    robot = _robot_name(cfg)
    dof, has_gripper = 0, False
    try:
        from ..sim.menagerie import MENAGERIE_ROBOTS
        from ..sim.models import ROBOT_MODELS

        spec = ROBOT_MODELS.get(robot)
        if spec is not None and spec.arm_joints:
            dof = len(spec.arm_joints)
            has_gripper = bool(spec.gripper_name and spec.gripper_type not in ("none", "unknown"))
        else:
            info = MENAGERIE_ROBOTS.get(robot)
            tags = tuple(getattr(info, "tags", ()) or ()) if info is not None else ()
            dof = next((int(tag[:-3]) for tag in tags if tag.endswith("dof") and tag[:-3].isdigit()), 0)
            has_gripper = "no_gripper" not in tags and any("gripper" in tag or tag == "parallel_jaw" for tag in tags)
    except Exception:
        pass
    return f"{robot}:{task}:dof={dof}:gripper={int(has_gripper)}"


CALIBRATION_MAX_STEPS = 64


def select_training_environments(configs: list[dict[str, Any]], num_envs: int, seed: int = 0) -> list[dict[str, Any]]:
    """Deterministically choose ``num_envs`` practice configurations covering every task type.

    When there are more configured combinations than environments, the choice is seeded and
    interleaves task groups (so a single run does not silently take only a sorted prefix), and
    reports what was not run in the stage metrics.
    """
    target = max(1, int(num_envs))
    if not configs:
        return []
    if len(configs) <= target:
        return [dict(configs[i % len(configs)]) for i in range(target)]
    groups: dict[str, list[dict[str, Any]]] = {}
    for cfg in configs:
        groups.setdefault(str(cfg.get("task", "reach")), []).append(dict(cfg))
    tasks = sorted(groups)
    tasks.sort(key=lambda task: hashlib.sha256(f"{seed}:{task}".encode()).hexdigest())
    for task in tasks:
        groups[task].sort(
            key=lambda cfg: hashlib.sha256(f"{seed}:{task}:{cfg.get('robot_model', '')}".encode()).hexdigest()
        )
    selected: list[dict[str, Any]] = []
    cursor = {task: 0 for task in tasks}
    while len(selected) < target:
        progressed = False
        for task in tasks:
            if len(selected) >= target:
                break
            items = groups[task]
            position = cursor[task]
            if position < len(items):
                selected.append(items[position])
                cursor[task] = position + 1
                progressed = True
        if not progressed:
            break
    return selected


def build_stage3_prompt(*, task: str, robot_model: str, action_dim: int, n_bins: int) -> str:
    """The text in front of the state: which robot, which task, which kind of answer."""
    return f"{robot_model} {task}\nChoose {action_dim} of {n_bins} levels. State:"


def _torch():
    try:
        import torch
        import torch.nn as nn
    except Exception as exc:  # pragma: no cover
        raise RLTrainingError("torch_missing", "PyTorch is required for Stage-3 RL.") from exc
    return torch, nn


def _robot_name(cfg: dict[str, Any]) -> str:
    """Robot shown to the model; Control Suite tasks bring their own."""
    task = str(cfg.get("task", ""))
    if task.startswith("dm_control/"):
        return task.removeprefix("dm_control/").split("-")[0]
    if task.startswith("metaworld/"):
        return "sawyer"
    return str(cfg.get("robot_model", "rebot_b601_rs"))


STATE_WIDTH = 256
# Weights that are not part of the language model; the first holds measured scales, the rest learn.
HEADS = ("features", "state_encoder", "state_token", "policy_head", "value_head")


class QwenDiscreteActorCritic:
    """Qwen3.5 hidden-state policy head over discrete action bins + value head.

    The base model is shared with the loaded Qwen3.5 backbone. Only the LoRA adapters, the two
    heads and the encoder of the state are trainable.

    The encoder turns the robot's state into one more token behind the text. Written out as
    digits, the same numbers were too hard to use: most tasks did not improve in 33,000 steps.
    The heads are small networks that read the model's hidden state and the encoded state, as in
    vision-language-action models, so exact positions need not survive the language layers.

    With ``policy_layers`` the heads read the hidden state after that many layers, and only the
    adapters of the last ``train_layers`` of them learn; the layers above stay as they are.
    """

    def __init__(
        self,
        loaded: LoadedQwen35,
        action_dim: int,
        *,
        state_dim: int,
        n_bins: int = 5,
        policy_layers: int = 0,
        train_layers: int = 0,
    ):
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
        self.text = self.model.model.language_model
        count = len(self.text.layers)
        self.policy_layers = min(policy_layers or count, count)
        if policy_layers:
            learning = {
                id(p)
                for layer in self.text.layers[max(0, self.policy_layers - train_layers) : self.policy_layers]
                for p in trainable_parameters(layer)
            }
            for p in trainable_parameters(self.model):
                p.requires_grad = id(p) in learning
        width = hidden + STATE_WIDTH
        # Every value of the hidden state has its own offset and scale, most of them the same for all
        # observations. ``calibrate`` measures both; without it one step of the optimizer moves the
        # action probabilities completely.
        self.features = nn.Module()
        self.features.register_buffer("mean", torch.zeros(width))
        self.features.register_buffer("std", torch.ones(width))
        self.features.register_buffer("state_mean", torch.zeros(state_dim))
        self.features.register_buffer("state_std", torch.ones(state_dim))
        self.state_encoder = nn.Sequential(nn.Linear(state_dim, STATE_WIDTH), nn.Tanh())
        self.state_token = nn.Linear(STATE_WIDTH, hidden)
        # The new token should be about as large as the word tokens beside it.
        self.token_size = float(self.text.embed_tokens.weight.float().std())
        self.policy_head, self.value_head = (
            nn.Sequential(nn.Linear(width, STATE_WIDTH), nn.Tanh(), nn.Linear(STATE_WIDTH, out))
            for out in (self.action_dim * self.n_bins, 1)
        )
        with torch.no_grad():  # start with nearly equal chances for every bin, so all are tried
            self.policy_head[-1].weight.mul_(0.01)
            self.policy_head[-1].bias.zero_()
        self.to(next(self.model.parameters()).device)

    def parameters(self) -> list[Any]:
        return [*self.new_parameters(), *trainable_parameters(self.model)]

    def new_parameters(self) -> list[Any]:
        """Weights that are not part of the language model."""
        return [p for name in HEADS[1:] for p in getattr(self, name).parameters()]

    def to(self, device: Any) -> "QwenDiscreteActorCritic":
        for name in HEADS:
            getattr(self, name).to(device)
        return self

    def calibrate_state(self, states: Any) -> None:
        """Measure offset and scale of every state value; NaN marks values that a robot does not have."""
        torch, _ = _torch()
        array = states.detach().cpu().numpy() if hasattr(states, "detach") else np.asarray(states)
        mean, spread = state_normalization(array)
        device = self.features.state_mean.device
        self.features.state_mean.copy_(torch.as_tensor(mean, device=device))
        self.features.state_std.copy_(torch.as_tensor(spread, device=device))

    def calibrate(self, hidden: Any) -> None:
        """Measure offset and scale of the hidden state on a sample of observations."""
        hidden = hidden.float()
        self.features.mean.copy_(hidden.mean(dim=0))
        spread = hidden.std(dim=0)
        self.features.std.copy_(spread.clamp_min(1e-3 * float(spread.max()) + 1e-6))

    def encode(self, prompt_ids: Any, attention_mask: Any, states: Any) -> Any:
        """Return what the heads read: the hidden state of the state token, and the encoded state.

        The state token stands at each prompt's last position.

        Only the text layers run, up to the one that the heads read: the language head would
        compute the whole vocabulary for every token.
        """
        torch, _ = _torch()
        rows = torch.arange(prompt_ids.shape[0], device=prompt_ids.device)
        last = attention_mask.sum(dim=1) - 1
        known = (states - self.features.state_mean) / self.features.state_std
        encoded = self.state_encoder(torch.nan_to_num(known).clamp(-5.0, 5.0))
        token = self.state_token(encoded) * 3.0 * self.token_size
        embeds = self.text.embed_tokens(prompt_ids)
        embeds = embeds.index_put((rows, last), token.to(embeds.dtype))
        layers = self.text.layers
        self.text.layers = layers[: self.policy_layers]
        try:
            out = self.text(inputs_embeds=embeds, attention_mask=attention_mask, use_cache=False)
        finally:
            self.text.layers = layers
        return torch.cat([out.last_hidden_state[rows, last].float(), encoded], dim=-1)

    def forward_heads(self, hidden: Any) -> tuple[Any, Any]:
        hidden = ((hidden.float() - self.features.mean) / self.features.std).clamp(-5.0, 5.0)
        logits = self.policy_head(hidden).view(-1, self.action_dim, self.n_bins)
        value = self.value_head(hidden).squeeze(-1)
        return logits, value


def _brings_own_robot(cfg: dict[str, Any]) -> bool:
    """Whether the task comes from another package, with its robot and its way of control."""
    return str(cfg.get("task", "")).startswith(("dm_control/", "metaworld/"))


def env_name(cfg: dict[str, Any]) -> str:
    """The name of an environment in results."""
    task = str(cfg.get("task", "reach"))
    return task if _brings_own_robot(cfg) else f"{task}/{_robot_name(cfg)}"


def _finite(values: Any) -> Any:
    """Zero in place of NaN and infinity, which a float16 overflow gives now and then.

    While acting, one odd action costs little, but an error would end the run.
    """
    torch, _ = _torch()
    return torch.nan_to_num(values.float(), nan=0.0, posinf=0.0, neginf=0.0)


def _choose(logits: Any, generator: Any) -> Any:
    """Draw one bin per action dimension by its probability."""
    torch, _ = _torch()
    # Sampled on the CPU so the action stream does not depend on the GPU model.
    probs = torch.softmax(_finite(logits), dim=-1).reshape(-1, logits.shape[-1]).cpu()
    return torch.multinomial(probs, 1, generator=generator).view(logits.shape[:-1])


def _log_prob_and_entropy(logits: Any, bins: Any, used: Any) -> tuple[Any, Any]:
    """Sums over the action dimensions the robot has; ``used`` is 1 for those and 0 for the rest."""
    torch, _ = _torch()
    dist = torch.distributions.Categorical(logits=logits)
    return (dist.log_prob(bins) * used).sum(dim=-1), (dist.entropy() * used).sum(dim=-1)


def build_env(config: dict[str, Any], seed: int) -> Any:
    """Create one environment from a complete configuration, also in another process."""
    from ..rl.env import make_env

    options = dict(config)
    task = str(options.pop("task", "reach"))
    if _brings_own_robot(config):
        options.pop("robot_model", None)
        return make_env(task, seed=seed, **options)
    return make_env(task, str(options.pop("robot_model", "rebot_b601_rs")), seed=seed, **options)


class ReturnScale:
    """Divides a task's rewards by the spread of its returns, so no task dominates the updates."""

    def __init__(self) -> None:
        self.count, self.mean, self.square = 0, 0.0, 0.0

    def add(self, value: float) -> float:
        """Take in one discounted return and give the factor for its reward."""
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        self.square += delta * (value - self.mean)
        spread = (self.square / self.count) ** 0.5
        return 1.0 / max(spread, 0.1)


class GeneralRLTrainer(StageTrainer):
    """PPO trainer for the tokenized-action Qwen3.5 actor/critic.

    A resumed run restores weights, heads, optimizer and random streams but starts a new
    episode, because a MuJoCo episode is not stored half way.
    """

    stage = "rl"

    def __init__(
        self,
        config: GeneralRLConfig | dict[str, Any],
        *,
        model_loader: Callable[..., LoadedQwen35] | None = None,
        replay_samples: list[dict[str, Any]] | None = None,
        env_factory: Callable[..., Any] | None = None,
        **shared: Any,
    ):
        super().__init__(config if isinstance(config, GeneralRLConfig) else GeneralRLConfig(**config), **shared)
        self.model_loader = model_loader or load_qwen35_model
        self.replay_samples = list(replay_samples or [])
        # Replay cycles through this list by update number, so give it a seeded shuffle order.
        if self.replay_samples:
            from ..rng import python_random

            python_random(int(self.config.seed), "rl", "replay_order").shuffle(self.replay_samples)
        self.env_factory = env_factory
        self.actor_critic: QwenDiscreteActorCritic = None  # type: ignore[assignment]  # built in fit()
        self.codec: TokenizedActionCodec = None  # type: ignore[assignment]  # built in fit()
        self.reference: ReferenceAdapter | None = None
        self.reference_heads: dict[str, Any] = {}
        self._layouts: dict[str, tuple[int, int]] = {}  # where each kind of state stands in the input
        self._episode = 0  # number of the next episode
        self._live: list[int] = []  # the episode that each environment is in
        self._scales: dict[str, ReturnScale] = {}
        self._update = 0
        self._texts: dict[str, list[int]] = {}

    def _heads(self) -> dict[str, Any]:
        return {
            name: {k: v.detach().cpu().clone() for k, v in getattr(self.actor_critic, name).state_dict().items()}
            for name in HEADS
        }

    def _load_heads(self, heads: dict[str, Any]) -> None:
        for name, state in heads.items():
            getattr(self.actor_critic, name).load_state_dict(state)

    def _validated_layouts(
        self, layouts: Any, *, expected: dict[str, tuple[int, int]] | None = None
    ) -> dict[str, tuple[int, int]]:
        """Validate saved layout order/width and optionally require equality with current layouts."""
        if not isinstance(layouts, dict) or not layouts:
            raise CheckpointError("RL checkpoint has no saved state layout.")
        parsed: dict[str, tuple[int, int]] = {}
        try:
            for key, value in layouts.items():
                start, size = int(value[0]), int(value[1])
                if start < 0 or size <= 0:
                    raise ValueError("negative start or non-positive size")
                parsed[str(key)] = (start, size)
        except Exception as exc:
            raise CheckpointError(f"RL checkpoint has an invalid state layout: {exc}") from exc
        ordered = sorted(parsed.items(), key=lambda item: item[1][0])
        position = 0
        for key, (start, size) in ordered:
            if start != position:
                raise CheckpointError(
                    f"RL checkpoint state layout order/width is incompatible at {key!r}: "
                    f"expected start {position}, got {start}."
                )
            position += size
        ordered_keys = [key for key, _ in ordered]
        if expected is not None:
            expected_order = [key for key, _ in sorted(expected.items(), key=lambda item: item[1][0])]
            if ordered_keys != expected_order:
                raise CheckpointError(
                    "RL checkpoint state layout keys/order do not match this configuration: "
                    f"saved={ordered_keys}, current={expected_order}"
                )
            for key in ordered_keys:
                if parsed[key] != expected[key]:
                    raise CheckpointError(
                        f"RL checkpoint state layout width mismatch for {key!r}: "
                        f"saved={parsed[key]}, current={expected[key]}"
                    )
        return {key: parsed[key] for key in ordered_keys}

    def _text_eval_summary(self, entry: dict[str, Any], *, initial: bool) -> dict[str, Any] | None:
        """Evaluate held-out text/tool cases, catching later GPU/OOM failures like play_tests()."""
        try:
            text = self._evaluate_text(self.config.max_eval_cases, self.config.eval_max_new_tokens)
        except Exception as exc:
            is_runtime = isinstance(exc, RuntimeError)
            if not is_runtime and not is_oom_error(exc):
                raise
            if initial:
                raise
            entry["eval_error"] = f"text_eval: {type(exc).__name__}: {exc}"
            print(f"[RL] WARNING at step {self.global_step}: text evaluation left out: {exc}", flush=True)
            return None
        return {k: v for k, v in text.items() if k not in ("per_case", "simulation")}

    def _extra_state(self) -> dict[str, Any]:
        return {
            "heads": self._heads(),
            "layouts": self._layouts,
            "episode": self._episode,
            "live_episodes": list(self._live),
            "return_scales": {k: vars(v).copy() for k, v in self._scales.items()},
            "update": self._update,
            "reference": self.reference.state if self.reference else None,
            "reference_heads": self.reference_heads,
        }

    def _load_extra_state(self, state: dict[str, Any]) -> None:
        if state.get("layouts"):
            self._layouts = self._validated_layouts(state["layouts"], expected=self._layouts or None)
        self._load_heads(state["heads"])
        self._episode, self._update = int(state["episode"]), int(state["update"])
        self._live = list(state["live_episodes"])
        for name, values in state["return_scales"].items():
            self._scales[name] = ReturnScale()
            vars(self._scales[name]).update(values)
        if self.reference is not None:
            if state["reference"] is None:
                raise CheckpointError("checkpoint has no reference policy but kl_coef > 0")
            self.reference.state, self.reference_heads = state["reference"], state["reference_heads"]

    def _load_weights(self, path: Path) -> None:
        import torch

        extra = torch.load(path / "extra.pt", map_location="cpu", weights_only=False)
        if extra.get("layouts"):
            self._layouts = self._validated_layouts(extra["layouts"], expected=self._layouts or None)
        super()._load_weights(path)
        self._load_heads(extra["heads"])

    def _available(self, configs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
        """Keep the environments that can run here; the rest come back with the reason."""
        from ..rl import dm_control_env, metaworld_env
        from ..sim.menagerie import is_model_available

        usable: list[dict[str, Any]] = []
        skipped: list[str] = []
        for cfg in configs:
            task, robot = str(cfg.get("task", "reach")), _robot_name(cfg)
            if self.env_factory or robot == "rebot_b601_rs":
                ok, reason = True, ""
            elif task.startswith("dm_control/"):
                ok, reason = dm_control_env.is_available()
            elif task.startswith("metaworld/"):
                ok, reason = metaworld_env.is_available()
            else:
                ok, reason = is_model_available(robot)
            if ok:
                usable.append(dict(cfg))
            else:
                skipped.append(f"{task}/{robot}: {reason}")
        return usable, skipped

    def _horizon(self, cfg: dict[str, Any]) -> int:
        """Episode horizon for one configuration: per-config override, global override, or task default."""
        per_config = cfg.get("max_episode_steps")
        if per_config is not None and int(per_config) > 0:
            return int(per_config)
        if int(self.config.max_episode_steps) > 0:
            return int(self.config.max_episode_steps)
        task = str(cfg.get("task", "reach"))
        if task.startswith("dm_control/"):
            return 200
        if task.startswith("metaworld/"):
            return 40
        try:
            from ..rl.tasks import get_task

            return int(get_task(task).max_episode_steps)
        except Exception:
            return 200

    def _complete(self, cfg: dict[str, Any]) -> dict[str, Any]:
        """One environment's configuration with this stage's settings filled in."""
        own = {
            "action_mode": self.config.action_mode,
            "action_scale_deg": self.config.action_scale_deg,
            "action_scale_m": self.config.action_scale_m,
            "control_dt": self.config.control_dt,
            "include_camera": False,
        }
        horizon = (
            {"max_episode_steps": int(self.config.max_episode_steps)} if int(self.config.max_episode_steps) > 0 else {}
        )
        return {**horizon, **({} if _brings_own_robot(cfg) else own), **cfg}

    def _varied(self, cfg: dict[str, Any]) -> dict[str, Any]:
        """A practice environment that measures and starts a little differently every time."""
        if self.env_factory is not None or str(cfg.get("task", "")).startswith("dm_control/"):
            return cfg
        extra: dict[str, Any] = {"position_error_m": self.config.position_error_m}
        if not _brings_own_robot(cfg):
            extra["start_noise_deg"] = self.config.start_noise_deg
        return {**extra, **cfg}

    def _prefetch_models(self, configs: list[dict[str, Any]]) -> None:
        """Fetch Menagerie robots once in the parent before spawning worker processes.

        Workers on several cores otherwise race to materialize the same cache directory.
        """
        from ..sim.menagerie import MENAGERIE_ROBOTS, MenagerieError, ensure_model_assets

        seen: set[str] = set()
        for cfg in configs:
            if _brings_own_robot(cfg):
                continue
            robot = _robot_name(cfg)
            if robot not in MENAGERIE_ROBOTS or robot in seen:
                continue
            seen.add(robot)
            try:
                ensure_model_assets(robot)
            except MenagerieError as exc:
                raise RLTrainingError(
                    "model_assets_unavailable",
                    f"Robot model {robot!r} is not available and could not be fetched: {exc}",
                    {"robot_model": robot, **exc.details},
                ) from exc

    def _open(self, configs: list[dict[str, Any]], purpose: str) -> VectorEnvs:
        """Start the given environments, each complete with this stage's settings."""
        seeds = [derive_seed(int(self.config.seed), "rl", purpose, i) for i in range(len(configs))]
        if self.env_factory is not None:
            factory = self.env_factory
            return VectorEnvs(lambda c, s: factory(c, seed=s), configs, seeds, processes=0)
        full = [self._complete(cfg) for cfg in configs]
        self._prefetch_models(full)
        return VectorEnvs(build_env, full, seeds, processes=None if self.config.env_processes else 0)

    def _lay_out(self, configs: list[dict[str, Any]], observations: list[dict[str, Any]]) -> None:
        """Give every kind of state, with its robot/arm semantics, its own place in the input."""
        pairs = sorted(
            ((state_values(o, semantics=layout_semantics(c)) for c, o in zip(configs, observations, strict=True))),
            key=lambda item: item[0],
        )
        for name, values in pairs:
            if name not in self._layouts:
                self._layouts[name] = (sum(size for _, size in self._layouts.values()), len(values))

    def _prompts(self, configs: list[dict[str, Any]], observations: list[dict[str, Any]]) -> list[Prompt]:
        """What the model reads in each environment: the text as token ids, and the state."""
        width = sum(size for _, size in self._layouts.values())
        out = []
        for cfg, obs in zip(configs, observations, strict=True):
            text = build_stage3_prompt(
                task=str(cfg.get("task", "reach")),
                robot_model=_robot_name(cfg),
                action_dim=self.codec.action_dim,
                n_bins=self.codec.n_bins,
            )
            if text not in self._texts:
                self._texts[text] = self.loaded.tokenizer(text, add_special_tokens=False)["input_ids"]
            name, values = state_values(obs, semantics=layout_semantics(cfg))
            if name not in self._layouts:
                raise RLTrainingError(
                    "unknown_state",
                    f"The policy has not practised with a state of {name}; "
                    "restart with this environment in train_envs or remove it from eval_envs.",
                )
            start, size = self._layouts[name]
            state = np.full(width, np.nan, dtype=np.float32)
            state[start : start + size] = values
            out.append((self._texts[text], state))
        return out

    def _forward(self, prompts: list[Prompt]) -> tuple[Any, Any]:
        """Action logits and values of a batch of prompts, filled up on the right."""
        return self.actor_critic.forward_heads(self._encode(prompts))

    def _encode(self, prompts: list[Prompt]) -> Any:
        import torch

        device = next(self.loaded.model.parameters()).device
        longest = max(len(ids) for ids, _ in prompts) + 1
        ids = torch.zeros((len(prompts), longest), dtype=torch.long)
        mask = torch.zeros_like(ids)
        for row, (text, _) in enumerate(prompts):
            ids[row, : len(text)] = torch.tensor(text)
            mask[row, : len(text) + 1] = 1  # one more for the state
        states = torch.tensor(np.stack([state for _, state in prompts]))
        return self.actor_critic.encode(ids.to(device), mask.to(device), states.to(device))

    def _calibration_prompts(
        self,
        envs: VectorEnvs,
        configs: list[dict[str, Any]],
        extra_observations: list[tuple[dict[str, Any], dict[str, Any]]] | None = None,
    ) -> list[Prompt]:
        """Collect states from short random rollouts plus held-out evaluation observations."""
        seed = derive_seed(int(self.config.seed), "rl", "calibrate")
        rng = np.random.default_rng(seed)
        observations = envs.reset({i: derive_seed(seed, "episode", i) for i in range(len(envs))})
        seen: list[Prompt] = []
        if extra_observations:
            seen += self._prompts([cfg for cfg, _ in extra_observations], [obs for _, obs in extra_observations])
        horizons = [self._horizon(cfg) for cfg in configs]
        horizon = min(max(horizons, default=120), CALIBRATION_MAX_STEPS)
        for number in range(max(1, int(horizon))):
            seen += self._prompts(configs, [observations[i] for i in range(len(envs))])
            bins = rng.integers(self.codec.n_bins, size=(len(envs), self.codec.action_dim)).tolist()
            done = {}
            for i, (obs, _, term, trunc, _) in envs.step(
                {i: self.codec.decode_bins(b, action_dim=envs.action_dims[i]) for i, b in enumerate(bins)}
            ).items():
                observations[i] = obs
                if term or trunc:
                    done[i] = derive_seed(seed, "episode", i, number)
            if done:
                observations.update(envs.reset(done))
        return seen

    def _calibrate(
        self,
        envs: VectorEnvs,
        configs: list[dict[str, Any]],
        extra_observations: list[tuple[dict[str, Any], dict[str, Any]]] | None = None,
    ) -> None:
        """Take random actions and measure states/hidden states, including held-out layouts."""
        import torch

        seen = self._calibration_prompts(envs, configs, extra_observations)
        device = next(self.loaded.model.parameters()).device
        self.actor_critic.calibrate_state(torch.as_tensor(np.stack([state for _, state in seen])).to(device))
        with torch.no_grad():
            self.actor_critic.calibrate(torch.cat([self._encode(seen[k : k + 32]) for k in range(0, len(seen), 32)]))

    def _add_replay_gradient(self, collator: Any, sample: dict[str, Any]) -> float:
        """See the base class. These samples are long, unlike the control prompts, so memory matters more than speed."""
        self.loaded.model.gradient_checkpointing_enable()
        try:
            return super()._add_replay_gradient(collator, sample)
        finally:
            self.loaded.model.gradient_checkpointing_disable()

    def _policy(self, action_dim: int) -> QwenDiscreteActorCritic:
        cfg = self.config
        return QwenDiscreteActorCritic(
            self.loaded,
            action_dim,
            state_dim=sum(size for _, size in self._layouts.values()),
            n_bins=int(cfg.n_bins),
            policy_layers=int(cfg.policy_layers),
            train_layers=int(cfg.train_layers),
        )

    def open_policy(self, model_source: dict[str, Any], checkpoint: Path) -> None:
        """Load the model with a checkpoint's action heads to let it act, without training it."""
        import torch

        cfg = self.config
        extra = torch.load(checkpoint / "extra.pt", map_location="cpu", weights_only=False)
        heads = extra["heads"]
        self._layouts = self._validated_layouts(extra.get("layouts"))
        action_dim = heads["policy_head"]["2.weight"].shape[0] // cfg.n_bins
        self.codec = TokenizedActionCodec(action_dim, n_bins=cfg.n_bins)
        self.loaded = self.model_loader(
            model_source["model_id"],
            model_source.get("revision"),
            adapter_mode="lora",
            lora_rank=cfg.lora_rank,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=0.0,
            include_vision=cfg.include_vision,
            train_linear_attention=cfg.train_linear_attention,
            dtype=self.config.dtype,
            gradient_checkpointing=False,
        )
        self.loaded.model.eval()
        self.actor_critic = self._policy(action_dim)
        self._load_weights(checkpoint)

    def evaluate_policy(
        self,
        envs: VectorEnvs,
        configs: list[dict[str, Any]],
        names: list[str],
        *,
        seed_of: Callable[[str, int], int] | None = None,
    ) -> dict[str, Any]:
        """Play the same held-out episodes and report every task.

        Actions are drawn as in practice, but always from the same random numbers. Taking the
        likeliest action instead tests a policy that never practised, and it can get stuck.

        ``names`` gives the task that each environment of ``envs`` belongs to. An episode is a
        success when it ends in the goal state. ``seed_of`` maps a task and an episode number to
        a start state; by default these are the stage's own held-out ones.
        """
        import torch

        if seed_of is None:
            seed_of = lambda name, number: derive_seed(int(self.config.seed), "rl", "eval", name, number)  # noqa: E731
        episodes = int(self.config.eval_episodes)
        waiting = {name: list(range(episodes)) for name in dict.fromkeys(names)}
        results: dict[str, list[tuple[float, bool, int]]] = {name: [] for name in waiting}
        observations: dict[int, dict[str, Any]] = {}
        progress: dict[int, list[float]] = {}
        playing: dict[int, int] = {}
        chance = torch.Generator().manual_seed(derive_seed(int(self.config.seed), "rl", "eval"))

        def start(indices: list[int]) -> None:
            seeds = {}
            for i in indices:
                observations.pop(i, None)
                if waiting[names[i]]:
                    number = playing[i] = waiting[names[i]].pop(0)
                    seeds[i] = seed_of(names[i], number)
                    progress[i] = [0.0, 0]
            observations.update(envs.reset(seeds))

        was_training = self.loaded.model.training
        self.loaded.model.eval()
        try:
            start(list(range(len(envs))))
            while observations:
                active = sorted(observations)
                prompts = self._prompts([configs[i] for i in active], [observations[i] for i in active])
                with torch.no_grad():
                    bins = _choose(self._forward(prompts)[0], chance).tolist()
                moves = {
                    i: self.codec.decode_bins(b, action_dim=envs.action_dims[i])
                    for i, b in zip(active, bins, strict=True)
                }
                finished = []
                for i, (obs, reward, term, trunc, info) in envs.step(moves).items():
                    if info.get("lost"):  # the simulation broke, not the policy: play this episode again
                        waiting[names[i]].append(playing[i])
                        finished.append(i)
                        continue
                    observations[i] = obs
                    progress[i][0] += float(reward)
                    progress[i][1] += 1
                    if term or trunc:
                        results[names[i]].append((progress[i][0], bool(info.get("success")), int(progress[i][1])))
                        finished.append(i)
                start(finished)
        finally:
            self.loaded.model.train(was_training)
        tasks = [
            {
                "environment": name,
                "mean_reward": round(float(np.mean([r for r, _, _ in rows])), 4),
                "success_rate": round(float(np.mean([s for _, s, _ in rows])), 4),
                "mean_length": round(float(np.mean([n for _, _, n in rows])), 2),
                "episodes": len(rows),
            }
            for name, rows in results.items()
        ]
        success = round(float(np.mean([t["success_rate"] for t in tasks])), 4)
        return {
            "environments": tasks,
            "mean_reward": round(float(np.mean([t["mean_reward"] for t in tasks])), 4),
            "success_rate": success,
            "task_success_rate": success,
        }

    def fit(
        self,
        *,
        model_id: str = "Qwen/Qwen3.5-0.8B",
        revision: str | None = None,
        existing_adapter_state: dict[str, Any] | None = None,
        local_files_only: bool = False,
    ) -> dict[str, Any]:
        cfg = self.config
        train_tasks, skipped = self._available(cfg.train_envs)
        if not train_tasks:
            raise RLTrainingError(
                "no_available_train_envs",
                "No configured Stage-3 train environments are available.",
                {"skipped": skipped},
            )
        eval_tasks, eval_skipped = self._available(cfg.eval_envs or cfg.train_envs)
        # Prefer a seeded, task-balanced subset; report configurations that are not run.
        train_configs = select_training_environments(train_tasks, cfg.num_envs, seed=int(cfg.seed))
        selected_pairs = {(str(c.get("task", "reach")), _robot_name(c)) for c in train_configs}
        unused = [c for c in train_tasks if (str(c.get("task", "reach")), _robot_name(c)) not in selected_pairs]
        eval_configs = [t for t in eval_tasks for _ in range(min(2, cfg.eval_episodes))]
        # Test environments exist only during a test, to leave the memory to practice.
        tests = self._open(eval_configs, "eval_env")
        eval_dims = tests.action_dims
        eval_reset = tests.reset({i: 0 for i in range(len(tests))})
        examples = [(eval_configs[i], eval_reset[i]) for i in range(len(tests))]
        eval_calibration = list(examples)
        try:
            for trial in range(1, 4):
                more = tests.reset(
                    {i: derive_seed(int(cfg.seed), "rl", "eval_calibrate", trial, i) for i in range(len(tests))}
                )
                eval_calibration.extend((eval_configs[i], more[i]) for i in range(len(tests)))
        finally:
            tests.close()
        envs = self._open([self._varied(c) for c in train_configs], "env")
        try:
            train_reset = envs.reset({i: 0 for i in range(len(envs))})
            examples += [(train_configs[i], train_reset[i]) for i in range(len(envs))]
            self._lay_out([c for c, _ in examples], [o for _, o in examples])
            return self._fit(
                envs,
                train_configs,
                eval_configs,
                eval_dims,
                {"train": skipped, "eval": eval_skipped},
                unused,
                eval_calibration,
                model_id=model_id,
                revision=revision,
                existing_adapter_state=existing_adapter_state,
                local_files_only=local_files_only,
            )
        finally:
            envs.close()

    def _fit(
        self,
        envs: VectorEnvs,
        train_configs: list[dict[str, Any]],
        eval_configs: list[dict[str, Any]],
        eval_dims: list[int],
        skipped: dict[str, list[str]],
        unused_configs: list[dict[str, Any]],
        eval_calibration: list[tuple[dict[str, Any], dict[str, Any]]],
        *,
        model_id: str,
        revision: str | None,
        existing_adapter_state: dict[str, Any] | None,
        local_files_only: bool,
    ) -> dict[str, Any]:
        import torch

        cfg = self.config
        seed = int(cfg.seed)
        # One policy serves robots with different numbers of joints: each uses the first dimensions.
        action_dim = max(envs.action_dims + eval_dims)
        self.codec = TokenizedActionCodec(action_dim, n_bins=int(cfg.n_bins))
        if cfg.resume_from:
            # Restore and validate layouts before building state_encoder/policy buffers.
            extra_file = Path(cfg.resume_from) / "extra.pt"
            if extra_file.is_file():
                saved_extra = torch.load(extra_file, map_location="cpu", weights_only=False)
                if saved_extra.get("layouts"):
                    self._layouts = self._validated_layouts(saved_extra["layouts"], expected=self._layouts)
        self.loaded = self.model_loader(
            model_id,
            revision,
            adapter_mode="lora",
            quantization="none",
            # No dropout: it would change the probability ratios between identical weights.
            lora_rank=cfg.lora_rank,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=0.0,
            include_vision=cfg.include_vision,
            train_linear_attention=cfg.train_linear_attention,
            dtype=self.config.dtype,
            local_files_only=bool(local_files_only),
            gradient_checkpointing=False,
            lora_seed=derive_seed(seed, "adapter_init"),
            existing_adapter_state=existing_adapter_state,
        )
        seed_torch(seed, "rl")
        self.loaded.model.train()
        self.actor_critic = self._policy(action_dim)
        device = next(self.loaded.model.parameters()).device
        self.actor_critic.to(device)
        heads = self.actor_critic.new_parameters()
        params = self.actor_critic.parameters()
        self._optimizer = torch.optim.AdamW(
            [
                {"params": heads, "lr": float(cfg.head_learning_rate)},
                {"params": trainable_parameters(self.loaded.model), "lr": float(cfg.learning_rate)},
            ],
            weight_decay=float(cfg.weight_decay),
        )
        self._start_loss_scaling()
        if cfg.kl_coef > 0:
            self.reference = ReferenceAdapter(self.loaded.model)
        self._live = list(range(len(envs)))
        self._episode = len(envs)
        if cfg.resume_from:
            self._load_checkpoint(cfg.resume_from)
            if len(self._live) != len(envs):
                raise CheckpointError("rl.num_envs must stay the same when a run continues")
        collator = (
            Qwen35LossMaskedCollator(
                self.loaded.processor,
                tokenizer=self.loaded.tokenizer,
                max_length=cfg.replay_max_length,
                include_images=False,
            )
            if self.replay_samples
            else None
        )

        names = [env_name(c) for c in train_configs]
        eval_names = [env_name(c) for c in eval_configs]
        for name in names:
            self._scales.setdefault(name, ReturnScale())
        used = torch.tensor([[float(d < n) for d in range(action_dim)] for n in envs.action_dims], device=device)
        count, horizon = len(envs), cfg.rollout_steps // len(envs)
        episode_seed = lambda number: derive_seed(seed, "rl", "episode", number)  # noqa: E731
        if self.global_step == 0:
            self._calibrate(envs, train_configs, eval_calibration)
            if self.reference is not None:
                self.reference_heads = self._heads()
        obs = envs.reset({i: episode_seed(n) for i, n in enumerate(self._live)})
        ep_reward, ep_return = np.zeros(count), np.zeros(count)
        ended: dict[str, list[bool]] = {name: [] for name in dict.fromkeys(names)}
        rewards_hist: list[float] = []
        losses_hist: list[float] = []
        kl_hist: list[float] = []
        ent_hist: list[float] = []
        grad_hist: list[float] = []
        started = time.time()

        def play_tests() -> dict[str, Any]:
            tests = self._open(eval_configs, "eval_env")
            try:
                return self.evaluate_policy(tests, eval_configs, eval_names)
            finally:
                tests.close()

        def evaluate(entry: dict[str, Any], kl: float | None) -> None:
            try:
                metrics = play_tests()
            except RuntimeError as exc:  # also when the GPU memory is full
                if self.global_step == 0:
                    raise  # a mistake in the configuration shows itself before the training
                entry["eval_error"] = f"{type(exc).__name__}: {exc}"
                print(f"[RL] WARNING at step {self.global_step}: evaluation left out: {exc}", flush=True)
                return
            rl_success = float(metrics["success_rate"])
            # Keep RL success separate from the text-eval task_success_rate key.
            metrics["rl_success_rate"] = rl_success
            metrics["rl_task_success_rate"] = float(metrics.pop("task_success_rate", rl_success))
            if losses_hist:
                metrics["training_stability"] = training_stability_metrics(
                    losses=losses_hist,
                    kl_values=kl_hist,
                    entropy_values=ent_hist,
                    reward_values=rewards_hist,
                    grad_norms=grad_hist,
                    lr_values=[float(cfg.learning_rate)] * len(losses_hist),
                )
            if self.eval_cases:
                # Same cases and length as the baseline; every eval, not only the final one.
                text_summary = self._text_eval_summary(entry, initial=self.global_step == 0)
                if text_summary is None:
                    return
                metrics = {**metrics, **text_summary}
            self._apply_gate(entry, metrics, rl_success, kl=kl)
            print(
                f"[RL] evaluation at step {self.global_step}: "
                + ", ".join(f"{t['environment']} {t['success_rate']:.2f}" for t in metrics["environments"]),
                flush=True,
            )

        if self.global_step == 0:
            # Without the score of the untrained policy, nobody can tell what was learned.
            self.history.append({"step": 0})
            evaluate(self.history[-1], None)
        while self.global_step < cfg.total_steps and not self.stopped_early:
            self._update += 1
            sampler = torch.Generator().manual_seed(derive_seed(seed, "rl", "actions", self._update))
            shuffler = torch.Generator().manual_seed(derive_seed(seed, "rl", "minibatches", self._update))
            prompts: list[Prompt] = []
            all_bins, all_logp, all_values, all_rewards, all_done, raw_rewards = [], [], [], [], [], []
            for _ in range(horizon):
                batch = self._prompts(train_configs, [obs[i] for i in range(count)])
                with torch.no_grad():
                    logits, value = map(_finite, self._forward(batch))
                    bins = _choose(logits, sampler)
                    logp, _ = _log_prob_and_entropy(logits, bins.to(device), used)
                chosen = bins.tolist()
                steps = envs.step(
                    {i: self.codec.decode_bins(chosen[i], action_dim=envs.action_dims[i]) for i in range(count)}
                )
                rewards, done, cut = np.zeros(count, np.float32), np.zeros(count, bool), []
                for i, (next_obs, reward, term, trunc, info) in steps.items():
                    if info.get("lost"):
                        done[i] = True  # ends here; its result does not count as a failure of the policy
                        rewards[i] = float(value[i])  # exactly what the critic expected, so nothing is learned
                        obs[i] = next_obs
                        continue
                    raw_rewards.append(float(reward))
                    ep_reward[i] += float(reward)
                    ep_return[i] = ep_return[i] * cfg.gamma + float(reward)
                    rewards[i] = float(reward) * self._scales[names[i]].add(float(ep_return[i]))
                    done[i] = term or trunc
                    if trunc and not term and not info.get("failed"):
                        cut.append(i)
                    if done[i]:
                        ended[names[i]].append(bool(info.get("success")))
                    obs[i] = next_obs
                if cut:
                    # The time limit is not a terminal state: credit the value of what follows.
                    # Where running out of time is a failure, its penalty is final instead.
                    with torch.no_grad():
                        after = self._forward(self._prompts([train_configs[i] for i in cut], [obs[i] for i in cut]))[1]
                    rewards[cut] += cfg.gamma * _finite(after).cpu().numpy()
                prompts += batch
                all_bins.append(bins)
                all_logp.append(logp.cpu())
                all_values.append(value.float().cpu().numpy())
                all_rewards.append(rewards)
                all_done.append(done)
                fresh = {}
                for i in np.flatnonzero(done).tolist():
                    rewards_hist.append(float(ep_reward[i]))
                    ep_reward[i] = ep_return[i] = 0.0
                    self._live[i], self._episode = self._episode, self._episode + 1
                    fresh[i] = episode_seed(self._live[i])
                if fresh:
                    obs.update(envs.reset(fresh))
            with torch.no_grad():
                following = self._forward(self._prompts(train_configs, [obs[i] for i in range(count)]))[1]
            next_value, last_gae = _finite(following).cpu().numpy(), np.zeros(count, np.float32)
            advantages: list[Any] = [None] * horizon
            for t in reversed(range(horizon)):
                going = 1.0 - all_done[t].astype(np.float32)
                delta = all_rewards[t] + cfg.gamma * next_value * going - all_values[t]
                last_gae = delta + cfg.gamma * cfg.gae_lambda * going * last_gae
                advantages[t], next_value = last_gae, all_values[t]
            adv = torch.as_tensor(np.concatenate(advantages), dtype=torch.float32, device=device)
            ret = adv + torch.as_tensor(np.concatenate(all_values), dtype=torch.float32, device=device)
            adv = (adv - adv.mean()) / (adv.std() + 1e-8) if len(adv) > 1 else adv - adv.mean()
            bins_t, old_logp = torch.cat(all_bins).to(device), torch.cat(all_logp).to(device)
            used_t = used.repeat(horizon, 1)
            size, n_steps = int(cfg.minibatch_size), count * horizon

            ref_logits = None
            if self.reference is not None:
                live, live_heads = self.reference.swap_in(), self._heads()
                try:
                    self._load_heads(self.reference_heads)
                    with torch.no_grad():
                        ref_logits = torch.cat(
                            [self._forward(prompts[k : k + size])[0] for k in range(0, n_steps, size)]
                        )
                finally:
                    self.reference.swap_out(live)
                    self._load_heads(live_heads)

            sums = {"loss": 0.0, "kl": 0.0, "entropy": 0.0, "value_loss": 0.0}
            n_batches, grad_norm, replay_loss = 0, 0.0, 0.0
            replay_due = bool(
                collator is not None and cfg.replay_weight > 0 and self._update % max(1, cfg.replay_every) == 0
            )
            too_far = no_memory = False
            for _ in range(max(1, int(cfg.epochs))):
                if too_far or no_memory:
                    break
                for idx in torch.randperm(n_steps, generator=shuffler).split(size):
                    self._optimizer.zero_grad(set_to_none=True)
                    try:
                        logits, value = self._forward([prompts[k] for k in idx.tolist()])
                    except Exception as exc:
                        if not is_oom_error(exc):
                            raise
                        no_memory = True
                        break
                    if not self._usable("policy output", float(logits.detach().abs().sum())):
                        continue
                    at = idx.to(device)
                    logp, entropy = _log_prob_and_entropy(logits, bins_t[at], used_t[at])
                    change = (logp - old_logp[at]).clamp(-20.0, 20.0)
                    ratio = change.exp()
                    # How far this update has moved from the policy that collected the data.
                    moved = float((ratio - 1.0 - change).mean().detach())
                    if moved > cfg.target_kl:
                        too_far = True  # what was collected says too little about the policy by now
                        break
                    clipped = ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps)
                    value_loss = ((value - ret[at]) ** 2).mean()
                    loss = (
                        -torch.min(ratio * adv[at], clipped * adv[at]).mean()
                        + cfg.value_coef * value_loss
                        - cfg.entropy_coef * entropy.mean()
                    )
                    if ref_logits is not None:
                        now = torch.distributions.Categorical(logits=logits)
                        then = torch.distributions.Categorical(logits=ref_logits[at])
                        drift = (torch.distributions.kl_divergence(now, then) * used_t[at]).sum(dim=-1).mean()
                        loss = loss + cfg.kl_coef * drift
                    if not self._usable("loss", float(loss.detach())):
                        continue
                    try:
                        self._scaler.scale(loss).backward()
                    except Exception as exc:
                        if not is_oom_error(exc):
                            raise
                        no_memory = True
                        break
                    n_batches += 1
                    sums["loss"] += float(loss.detach())
                    sums["kl"] += moved
                    sums["entropy"] += float(entropy.mean().detach())
                    sums["value_loss"] += float(value_loss.detach())
                    if replay_due:
                        replay_due = False
                        sample = self.replay_samples[self._update % len(self.replay_samples)]
                        replay_loss = self._add_replay_gradient(collator, sample)
                    norm = self._clip_gradients(params)
                    if norm is not None:
                        grad_norm = max(grad_norm, norm)
                        self._apply_gradients()
            self._optimizer.zero_grad(set_to_none=True)
            if no_memory:
                logits = value = loss = value_loss = logp = entropy = ratio = clipped = change = None
                self._out_of_memory("the update")
            self.global_step += n_steps
            mean = {k: v / max(1, n_batches) for k, v in sums.items()}
            losses_hist.append(mean["loss"])
            kl_hist.append(mean["kl"])
            ent_hist.append(mean["entropy"])
            grad_hist.append(grad_norm)
            recent = {name: round(float(np.mean(rows[-50:])), 3) for name, rows in ended.items() if rows}
            entry = {
                "step": self.global_step,
                "mean_reward": round(float(np.mean(raw_rewards or [0.0])), 4),
                "recent_success": recent,
                "mean_kl": round(mean["kl"], 5),
                "mean_entropy": round(mean["entropy"], 5),
                "loss": round(mean["loss"], 5),
                "value_loss": round(mean["value_loss"], 5),
                "replay_loss": round(replay_loss, 5),
                "grad_norm": grad_norm,
                "minibatches": n_batches,
                "overflows": self.overflows,
                "restarted_simulations": envs.restarts,
                "episodes_completed": len(rewards_hist),
                "elapsed_s": round(time.time() - started, 2),
            }
            self.history.append(entry)
            if self.global_step % max(1, int(cfg.log_every)) == 0:
                print(
                    f"[RL] step {self.global_step}/{cfg.total_steps} reward={entry['mean_reward']:.3f} "
                    f"kl={mean['kl']:.4f} in {n_batches} batches ent={mean['entropy']:.3f} success={recent} {entry['elapsed_s']:.0f}s",
                    flush=True,
                )
            last = self.global_step >= cfg.total_steps
            if last or self.global_step % max(1, int(cfg.eval_every)) == 0:
                evaluate(entry, mean["kl"])
            if self.global_step % max(1, int(cfg.save_every)) == 0 and not last:
                self._save_on_the_way()
        final_ckpt = self._finish()
        out = {
            "schema": "zion_agent.stage3_rl_result.v2",
            "config": cfg.to_dict(),
            "experiment_fingerprint": experiment_fingerprint(cfg.to_dict()),
            "model": self.loaded.summary(),
            "action_codec": {
                "action_dim": self.codec.action_dim,
                "n_bins": self.codec.n_bins,
                "bin_tokens": self.codec.bin_tokens,
                "centers": [float(x) for x in self.codec.centers],
            },
            "skipped_envs": skipped,
            "unused_train_envs": [
                {"task": str(c.get("task", "reach")), "robot_model": _robot_name(c)} for c in unused_configs
            ],
            "configured_train_envs": len(cfg.train_envs),
            "global_step": self.global_step,
            "stopped_early": self.stopped_early,
            "stop_reason": self.stop_reason,
            "best_metric": self.best_metric,
            "final_checkpoint": str(final_ckpt),
            "history": self.history,
            "elapsed_s": round(time.time() - started, 2),
        }
        save_metrics(self.output_dir / "stage3_metrics.json", out)
        return out
