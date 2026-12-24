"""Stage 3: reinforcement learning (PPO) on tool calls, with a reward for every turn.

The model plays the same tasks in the same tool environment as in GRPO and acts only by calling tools. No
action here is a joint angle, a motor command or any other raw value that the model puts out by itself.

GRPO compares whole attempts, so every call of a good attempt is praised. Here a small critic learns what an
attempt will still earn from where it stands, and a turn is praised when things went better than expected.

* The rewards of all turns add up to the reward that GRPO gives the whole attempt (:func:`turn_rewards`).
* The critic reads the language model's state before it answers, and how far the task is, which only the
  simulation knows. It exists only in training. Its gradient does not reach the language model.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from ..rng import derive_seed
from .rewards import DEFAULT_REWARD_WEIGHTS, group_advantages
from .settings import ToolRLConfig
from .stage_grpo import GRPOTrainer, _recompute_logprobs

EXTRA_FEATURES = 3  # turns used, progress of the task, share of failed calls


def turn_rewards(rollout: dict[str, Any], weights: dict[str, float] | None = None) -> list[float]:
    """Split the reward of an attempt among its turns. The sum stays the same.

    A turn gets what it changed in the progress of the task, so undoing something costs what doing it
    earned, and pays for its failed calls. The rest, such as success, speed and safety, is known only
    at the end and belongs to the last turn. The critic spreads it over the turns that led there.
    """
    w = {**DEFAULT_REWARD_WEIGHTS, **(weights or {})}
    segments, trace = rollout["segments"], rollout["tool_trace"]
    rewards, before = [], 0.0
    for segment in segments:
        failed = sum(1 for call in trace if call["turn"] == segment["turn"] and not call["ok"])
        cost = w["tool_schema_validity"] * failed / len(trace) if trace else 0.0
        rewards.append(w["progress"] * (segment["progress"] - before) - cost)
        before = segment["progress"]
    if rewards:
        rewards[-1] += float(rollout["reward"]) - sum(rewards)
    return rewards


def returns_and_advantages(
    rewards: list[float], values: list[float], gamma: float, gae_lambda: float
) -> tuple[list[float], list[float]]:
    """What each turn still earned, and how much better that was than the critic expected (GAE)."""
    returns, advantages = [0.0] * len(rewards), [0.0] * len(rewards)
    earned = advantage = next_value = 0.0  # nothing comes after the last turn
    for i in reversed(range(len(rewards))):
        earned = rewards[i] + gamma * earned
        advantage = rewards[i] + gamma * next_value - values[i] + gamma * gae_lambda * advantage
        returns[i], advantages[i], next_value = earned, advantage, values[i]
    return returns, advantages


@contextmanager
def last_prompt_states(model: Any) -> Iterator[list[Any]]:
    """Collect the model's state right before its answer from every forward pass inside.

    ``_forward_logprobs`` asks for the logits from the last token of the prompt on, so the output layer
    receives that state first.
    """
    states: list[Any] = []

    def keep(_module: Any, inputs: tuple[Any, ...]) -> None:
        states.append(inputs[0][0, 0].detach().float())

    hook = model.get_output_embeddings().register_forward_pre_hook(keep)
    try:
        yield states
    finally:
        hook.remove()


class Critic:
    """A small network that estimates what an attempt will still earn, with the turns it learns from."""

    def __init__(self, hidden_size: int, config: ToolRLConfig, device: Any):
        import torch
        from torch import nn

        self.config, self.device = config, device
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(derive_seed(int(config.seed), "critic"))
            self.net = nn.Sequential(
                nn.LayerNorm(hidden_size, elementwise_affine=False),
                nn.Linear(hidden_size, 64),
                nn.Tanh(),
            )
            self.head = nn.Linear(64 + EXTRA_FEATURES, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.net.to(device).float()
        self.head.to(device).float()
        self.params = [*self.net.parameters(), *self.head.parameters()]
        self.optimizer = torch.optim.AdamW(self.params, lr=float(config.critic_learning_rate), weight_decay=0.01)
        self.features = torch.zeros(0, hidden_size + EXTRA_FEATURES)
        self.returns = torch.zeros(0)

    def _forward(self, features: Any) -> Any:
        import torch

        states, extra = features[:, :-EXTRA_FEATURES], features[:, -EXTRA_FEATURES:]
        return self.head(torch.cat([self.net(states), extra], dim=1)).squeeze(1)

    def values(self, features: Any) -> list[float]:
        """The expected rest of the reward for each row."""
        import torch

        with torch.no_grad():
            return self._forward(features.to(self.device).float()).tolist()

    def learn(self, features: Any, returns: list[float]) -> float:
        """Add turns to the memory and fit it. Returns the error left, relative to always saying the mean."""
        import torch

        keep = int(self.config.critic_memory_turns)
        self.features = torch.cat([self.features, features.cpu().float()])[-keep:]
        self.returns = torch.cat([self.returns, torch.tensor(returns)])[-keep:]
        x, y = self.features.to(self.device), self.returns.to(self.device)
        for _ in range(int(self.config.critic_epochs)):
            loss = torch.nn.functional.mse_loss(self._forward(x), y)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.params, 1.0)
            self.optimizer.step()
        with torch.no_grad():
            error = torch.nn.functional.mse_loss(self._forward(x), y)
        return round(float(error / y.var(unbiased=False).clamp_min(1e-4)), 4)

    def state(self) -> dict[str, Any]:
        """Everything a checkpoint needs."""
        return {
            "net": self.net.state_dict(),
            "head": self.head.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "features": self.features.half(),
            "returns": self.returns,
        }

    def load_state(self, state: dict[str, Any]) -> None:
        """Inverse of :meth:`state`."""
        self.net.load_state_dict(state["net"])
        self.head.load_state_dict(state["head"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.features, self.returns = state["features"].float(), state["returns"]


class ToolRLTrainer(GRPOTrainer):
    """PPO on whole tool calls. Attempts, limits, replay, evaluation and saving are those of GRPO."""

    stage = "tool_rl"
    min_rollouts = 1

    def __init__(self, config: ToolRLConfig | dict[str, Any], **options: Any):
        super().__init__(config if isinstance(config, ToolRLConfig) else ToolRLConfig(**config), **options)
        self.critic: Critic | None = None

    def _prepare(self) -> None:
        super()._prepare()
        model = self.loaded.model
        size = int(model.config.get_text_config().hidden_size)
        self.critic = Critic(size, self.config, next(model.parameters()).device)

    def _extra_state(self) -> dict[str, Any]:
        assert self.critic is not None
        return {**super()._extra_state(), "critic": self.critic.state()}

    def _load_extra_state(self, state: dict[str, Any]) -> None:
        assert self.critic is not None
        super()._load_extra_state(state)
        self.critic.load_state(state["critic"])

    def _attempts(self, step_idx: int) -> list[dict[str, Any]]:
        """Different tasks in every step: the critic, not a comparison within a group, tells good from bad."""
        c, size = self.config, int(self.config.group_size)
        seed, plans = int(c.seed), []
        for number in range((step_idx - 1) * size, step_idx * size):
            turn, place = divmod(number, len(c.tasks))
            plans.append(
                {
                    "task_id": c.tasks[place],
                    "robot_model": c.robots[number % len(c.robots)],
                    "language": c.languages[(turn + place) % len(c.languages)],
                    "variation_index": number,
                    "seed": derive_seed(seed, self.stage, number, "scene"),
                    "judge_turns": True,
                    "sampling_seed": derive_seed(seed, self.stage, number, "sample"),
                }
            )
        return plans

    def _weigh(self, rollouts: list[dict[str, Any]]) -> list[Any]:
        """Judge every turn with the critic as it was before it saw these attempts, then let it learn."""
        import torch

        assert self.critic is not None
        segments = [s for r in rollouts for s in r["segments"] if s["completion_ids"]]
        if not segments:
            return []
        with last_prompt_states(self.loaded.model) as states:
            old = _recompute_logprobs(self.loaded, segments, temperature=self.config.temperature)
        extra = []
        for rollout in rollouts:
            progress, failed, calls = 0.0, 0, 0
            for segment in rollout["segments"]:
                if segment["completion_ids"]:
                    extra.append([segment["turn"] / self.config.max_turns, progress, failed / max(1, calls)])
                mine = [call["ok"] for call in rollout["tool_trace"] if call["turn"] == segment["turn"]]
                progress, failed, calls = segment["progress"], failed + mine.count(False), calls + len(mine)
        features = torch.cat([torch.stack(states).cpu(), torch.tensor(extra)], dim=1)
        values = iter(self.critic.values(features))
        returns: list[float] = []
        advantages: list[float] = []
        for rollout in rollouts:
            rewards = turn_rewards(rollout, self.config.reward_weights)
            mine = [next(values) if s["completion_ids"] else 0.0 for s in rollout["segments"]]
            earned, better = returns_and_advantages(rewards, mine, self.config.gamma, self.config.gae_lambda)
            for i, segment in enumerate(rollout["segments"]):
                segment["reward"], segment["value"] = round(rewards[i], 4), round(mine[i], 4)
                if segment["completion_ids"]:
                    returns.append(earned[i])
                    advantages.append(better[i])
        for segment, advantage in zip(segments, group_advantages(advantages)):
            segment["advantage"] = advantage
        self.critic_error = self.critic.learn(features, returns)
        return [o["logp"] for o in old]

    def _update(self, rollouts: list[dict[str, Any]], collator: Any, replay: Any, step_idx: int) -> dict[str, Any]:
        self.critic_error = 0.0
        if step_idx <= int(self.config.critic_warmup_steps):
            self._weigh(rollouts)  # an untrained critic would praise and blame at random
            return {
                "skipped": True,
                "loss": 0.0,
                "kl": 0.0,
                "reason": "critic_warmup",
                "critic_error": self.critic_error,
            }
        return {**super()._update(rollouts, collator, replay, step_idx), "critic_error": self.critic_error}
