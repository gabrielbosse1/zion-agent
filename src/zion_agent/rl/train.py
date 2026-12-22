"""Training utilities for robot-agnostic RL environments.

The core harness stays dependency-light: ``RandomPolicy``/rollout collection
work with NumPy only.  When PyTorch is available (e.g. Google Colab), a compact
PPO trainer trains an MLP policy on flattened observations; the notebook uses
it to train across multiple simulation scenes and robot configurations.  No
task-solving agent, scripted actions or demonstrations are implemented here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

import numpy as np

from .spaces import Box, DictSpace


class RandomPolicy:
    """Uniform random policy over a Box action space (useful for smoke rollouts)."""

    def __init__(self, action_space: Box, seed: int = 0):
        self.action_space = action_space
        self.rng = np.random.RandomState(seed)

    def act(self, obs: dict[str, Any], *, deterministic: bool = False) -> np.ndarray:
        if deterministic:
            return np.zeros(self.action_space.shape, dtype=np.float32)
        return self.action_space.sample(seed=int(self.rng.randint(0, 2**31 - 1)))


class ZeroPolicy:
    """Zero-action policy (holds home pose / neutral gripper)."""

    def __init__(self, action_space: Box):
        self.action_space = action_space

    def act(self, obs: dict[str, Any], *, deterministic: bool = False) -> np.ndarray:
        return np.zeros(self.action_space.shape, dtype=np.float32)


def flatten_observation(
    obs: dict[str, Any], obs_space: DictSpace | None = None, *, skip_keys: Iterable[str] = ()
) -> np.ndarray:
    """Flatten a dict observation into a float32 vector (sorted keys)."""
    skip = set(skip_keys)
    keys = sorted(k for k in obs.keys() if k not in skip)
    parts = []
    for k in keys:
        arr = np.asarray(obs[k], dtype=np.float32).reshape(-1)
        parts.append(arr)
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


def collect_rollout(
    env: Any,
    policy: Any,
    steps: int,
    *,
    seed: int | None = None,
    reset_options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Collect up to ``steps`` environment interactions with any policy.

    Returns a dictionary with observations/actions/rewards/terminations/
    truncations/infos and episode summaries.  Works for any robot/task.
    """
    obs, info = env.reset(seed=seed, options=reset_options)
    observations, actions, rewards, terminateds, truncateds, infos = [], [], [], [], [], []
    episodes: list[dict[str, Any]] = []
    ep_reward = 0.0
    ep_len = 0
    ep_success = False
    for _ in range(int(steps)):
        action = policy.act(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        observations.append(obs)
        actions.append(np.asarray(action, dtype=np.float32))
        rewards.append(float(reward))
        terminateds.append(bool(terminated))
        truncateds.append(bool(truncated))
        infos.append(info)
        ep_reward += float(reward)
        ep_len += 1
        ep_success = ep_success or bool(info.get("success"))
        if terminated or truncated:
            episodes.append({"reward": ep_reward, "length": ep_len, "success": ep_success})
            ep_reward, ep_len, ep_success = 0.0, 0, False
            obs, info = env.reset()
    return {
        "observations": observations,
        "actions": actions,
        "rewards": rewards,
        "terminateds": terminateds,
        "truncateds": truncateds,
        "infos": infos,
        "episodes": episodes,
    }


def evaluate_policy(
    env: Any,
    policy: Any,
    *,
    episodes: int = 3,
    seed: int | None = None,
    reset_options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate a policy for a number of episodes and return aggregate metrics."""
    results = []
    for ep in range(int(episodes)):
        obs, _ = env.reset(seed=(None if seed is None else int(seed) + ep), options=reset_options)
        total_reward = 0.0
        steps = 0
        success = False
        while True:
            action = policy.act(obs, deterministic=True) if _supports_deterministic(policy) else policy.act(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)
            steps += 1
            success = success or bool(info.get("success"))
            if terminated or truncated:
                break
            if steps > 10000:  # safety guard
                break
        results.append({"reward": total_reward, "length": steps, "success": bool(success)})
    return {
        "episodes": results,
        "mean_reward": float(np.mean([r["reward"] for r in results])) if results else 0.0,
        "mean_length": float(np.mean([r["length"] for r in results])) if results else 0.0,
        "success_rate": float(np.mean([1.0 if r["success"] else 0.0 for r in results])) if results else 0.0,
    }


def _supports_deterministic(policy: Any) -> bool:
    try:
        import inspect

        return "deterministic" in inspect.signature(policy.act).parameters
    except Exception:
        return False


@dataclass
class PPOConfig:
    """Hyperparameters for the compact PyTorch PPO trainer."""

    total_steps: int = 4096
    rollout_steps: int = 256
    epochs: int = 4
    minibatch_size: int = 64
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    lr: float = 3e-4
    hidden_sizes: tuple[int, ...] = (64, 64)
    entropy_coef: float = 0.0
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    seed: int = 0
    device: str = "cpu"
    extra: dict[str, Any] = field(default_factory=dict)


def _torch_available() -> bool:
    try:
        import torch  # noqa: F401

        return True
    except Exception:
        return False


def train_ppo(
    env: Any,
    *,
    config: PPOConfig | None = None,
    seed: int | None = None,
    reset_options: dict[str, Any] | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Train a small PPO MLP policy on a (flattenable) RL environment.

    Requires PyTorch (available in Google Colab).  Raises ``ImportError`` when
    torch is unavailable so callers can fall back to rollout-only smoke tests.
    Returns training statistics and the policy object.
    """
    try:
        import torch
        import torch.nn as nn
    except Exception as exc:  # pragma: no cover - optional dependency
        raise ImportError("train_ppo requires PyTorch (pip install torch)") from exc
    cfg = config or PPOConfig()
    torch.manual_seed(int(seed if seed is not None else cfg.seed))
    np.random.seed(int(seed if seed is not None else cfg.seed))
    device = torch.device(cfg.device)

    obs0, _ = env.reset(seed=seed, options=reset_options)
    obs_dim = int(flatten_observation(obs0).size)
    act_dim = int(np.prod(env.action_space.shape))
    torch.as_tensor(np.broadcast_to(env.action_space.low, (act_dim,)).astype(np.float32), device=device)
    torch.as_tensor(np.broadcast_to(env.action_space.high, (act_dim,)).astype(np.float32), device=device)

    class ActorCritic(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            layers: list[nn.Module] = []
            prev = obs_dim
            for h in cfg.hidden_sizes:
                layers += [nn.Linear(prev, int(h)), nn.Tanh()]
                prev = int(h)
            self.body = nn.Sequential(*layers)
            self.actor = nn.Linear(prev, act_dim)
            self.critic = nn.Linear(prev, act_dim * 0 + 1)
            self.log_std = nn.Parameter(torch.zeros(act_dim))

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            h = self.body(x)
            return self.actor(h), self.critic(h).squeeze(-1)

    model = ActorCritic().to(device)
    optim = torch.optim.Adam(model.parameters(), lr=float(cfg.lr))
    history: list[dict[str, Any]] = []
    episodes: list[dict[str, Any]] = []
    ep_reward = 0.0
    ep_len = 0
    ep_success = False
    # Clean implementation with explicit pre-step observations.
    obs, _ = env.reset(seed=seed, options=reset_options)
    total_steps_done = 0
    while total_steps_done < int(cfg.total_steps):
        n_steps = min(int(cfg.rollout_steps), int(cfg.total_steps) - total_steps_done)
        obs_list, act_list, logp_list, rew_list, done_list, val_list = [], [], [], [], [], []
        for _ in range(n_steps):
            pre_obs = obs
            obs_vec = torch.as_tensor(flatten_observation(pre_obs), dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                mean, value = model(obs_vec)
                std = model.log_std.exp().expand_as(mean)
                dist = torch.distributions.Normal(mean, std)
                raw_action = dist.sample()
                logp = dist.log_prob(raw_action).sum(dim=-1)
            action = torch.tanh(raw_action).clamp(-1.0, 1.0)
            act_np = action.squeeze(0).cpu().numpy().astype(np.float32)
            obs, reward, terminated, truncated, info = env.step(act_np)
            total_steps_done += 1
            ep_reward += float(reward)
            ep_len += 1
            ep_success = ep_success or bool(info.get("success"))
            obs_list.append(flatten_observation(pre_obs))
            act_list.append(act_np)
            logp_list.append(float(logp.item()))
            rew_list.append(float(reward))
            done_list.append(bool(terminated or truncated))
            val_list.append(float(value.item()))
            if terminated or truncated:
                episodes.append({"reward": ep_reward, "length": ep_len, "success": ep_success})
                ep_reward, ep_len, ep_success = 0.0, 0, False
                obs, _ = env.reset()
        # Bootstrap value of final observation.
        with torch.no_grad():
            last_vec = torch.as_tensor(flatten_observation(obs), dtype=torch.float32, device=device).unsqueeze(0)
            _, last_val = model(last_vec)
            last_val = float(last_val.item())
        # GAE advantages.
        adv = np.zeros(n_steps, dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(n_steps)):
            next_val = last_val if t == n_steps - 1 else val_list[t + 1]
            nonterminal = 0.0 if done_list[t] else 1.0
            delta = rew_list[t] + cfg.gamma * next_val * nonterminal - val_list[t]
            last_gae = delta + cfg.gamma * cfg.gae_lambda * nonterminal * last_gae
            adv[t] = last_gae
        ret = adv + np.asarray(val_list, dtype=np.float32)
        obs_t = torch.as_tensor(np.asarray(obs_list, dtype=np.float32), device=device)
        act_t = torch.as_tensor(np.asarray(act_list, dtype=np.float32), device=device)
        old_logp_t = torch.as_tensor(np.asarray(logp_list, dtype=np.float32), device=device)
        adv_t = torch.as_tensor(adv, dtype=torch.float32, device=device)
        ret_t = torch.as_tensor(ret, dtype=torch.float32, device=device)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
        n = n_steps
        for _ in range(int(cfg.epochs)):
            perm = torch.randperm(n, device=device)
            for start in range(0, n, max(1, int(cfg.minibatch_size))):
                idx = perm[start : start + max(1, int(cfg.minibatch_size))]
                mean, value = model(obs_t[idx])
                std = model.log_std.exp().expand_as(mean)
                dist = torch.distributions.Normal(mean, std)
                # Invert tanh approximately via atanh for log-prob consistency.
                raw_act = torch.atanh(act_t[idx].clamp(-0.999999, 0.999999))
                new_logp = dist.log_prob(raw_act).sum(dim=-1)
                ratio = torch.exp(new_logp - old_logp_t[idx])
                surr1 = ratio * adv_t[idx]
                surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_t[idx]
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = ((value - ret_t[idx]) ** 2).mean()
                entropy = dist.entropy().sum(dim=-1).mean()
                loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy
                optim.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                optim.step()
        stats = {
            "steps": total_steps_done,
            "mean_reward_last_rollout": float(np.mean(rew_list)),
            "mean_value": float(np.mean(val_list)),
            "episodes_completed": len(episodes),
            "last_episode_success": bool(episodes[-1]["success"]) if episodes else False,
        }
        history.append(stats)
        if progress_callback is not None:
            progress_callback(stats)

    class TorchPPOPolicy:
        def __init__(self) -> None:
            self.action_space = env.action_space

        def act(self, obs_dict: dict[str, Any], *, deterministic: bool = False) -> np.ndarray:
            vec = torch.as_tensor(flatten_observation(obs_dict), dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                mean, _ = model(vec)
                if deterministic:
                    raw = mean
                else:
                    std = model.log_std.exp().expand_as(mean)
                    raw = torch.distributions.Normal(mean, std).sample()
                act = torch.tanh(raw).clamp(-1.0, 1.0)
            return act.squeeze(0).cpu().numpy().astype(np.float32)

    policy = TorchPPOPolicy()
    return {
        "policy": policy,
        "config": cfg,
        "history": history,
        "episodes": episodes,
        "total_steps": total_steps_done,
        "final_stats": history[-1] if history else {},
    }


def train_across_configs(
    configs: list[dict[str, Any]],
    *,
    total_steps: int = 512,
    eval_episodes: int = 2,
    ppo: PPOConfig | None = None,
    seed: int = 0,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """Train/evaluate one policy per environment configuration (task + robot).

    Each config is a dict of kwargs for :func:`zion_agent.rl.env.make_env`
    (``task``, ``robot_model``, ``scene``, ...).  Training uses PPO when
    PyTorch is available; otherwise it runs a random-policy rollout smoke test
    and reports that training was skipped (never fabricates results).
    """
    from .env import make_env

    results: list[dict[str, Any]] = []
    for idx, cfg_raw in enumerate(configs):
        cfg = dict(cfg_raw)
        task = str(cfg.pop("task", "reach"))
        robot_model = str(cfg.pop("robot_model", "rebot_b601_rs"))
        env = make_env(task, robot_model, **cfg)
        try:
            entry: dict[str, Any] = {
                "task": task,
                "robot_model": robot_model,
                "scene": env.scene,
                "observation_space": repr(env.observation_space),
                "action_space": repr(env.action_space),
                "action_dim": env.action_dim,
            }
            if _torch_available():
                ppo_cfg = ppo or PPOConfig(total_steps=total_steps, seed=seed + idx)
                if ppo is not None:
                    ppo_cfg = PPOConfig(**{**ppo.__dict__, "total_steps": total_steps, "seed": seed + idx})
                train = train_ppo(env, config=ppo_cfg, seed=seed + idx, progress_callback=progress_callback)
                ev = evaluate_policy(env, train["policy"], episodes=eval_episodes, seed=seed + 1000 + idx)
                entry.update(
                    {
                        "trained": True,
                        "trainer": "ppo",
                        "train": {k: v for k, v in train.items() if k != "policy"},
                        "eval": ev,
                        "policy": train["policy"],
                    }
                )
            else:
                pol = RandomPolicy(env.action_space, seed=seed + idx)
                roll = collect_rollout(env, pol, steps=min(64, max(16, total_steps)), seed=seed + idx)
                ev = evaluate_policy(env, pol, episodes=eval_episodes, seed=seed + 1000 + idx)
                entry.update(
                    {
                        "trained": False,
                        "trainer": "random_rollout_only",
                        "reason": "PyTorch is not installed; ran a random-policy rollout smoke test instead.",
                        "rollout_reward_mean": float(np.mean(roll["rewards"])) if roll["rewards"] else 0.0,
                        "eval": ev,
                    }
                )
            results.append(entry)
        finally:
            env.close()
    return results
