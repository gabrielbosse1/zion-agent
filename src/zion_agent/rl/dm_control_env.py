"""DeepMind Control Suite tasks behind this project's RL environment interface.

Physics, rewards, resets and termination are the upstream ones from the ``dm_control``
package (Apache-2.0); nothing is copied. Only what differs from
:class:`~zion_agent.rl.env.RobotAgnosticRLEnv` is adapted here: dictionary observations as
``float32``, actions in [-1, 1], an action repeat, and a success flag.

Environment names are ``dm_control/<domain>-<task>``, for example ``dm_control/reacher-easy``.
"""

from __future__ import annotations

import importlib.util
from typing import Any

import numpy as np

from .spaces import Box, DictSpace

PREFIX = "dm_control/"
# Contact and reaching tasks; the locomotion domains do not teach arm control.
SUITE_TASKS = (
    "reacher-easy",
    "reacher-hard",
    "finger-turn_easy",
    "finger-turn_hard",
    "manipulator-bring_ball",
    "manipulator-insert_peg",
    "stacker-stack_2",
)
# Suite rewards are 1.0 exactly at the goal and fall off smoothly around it.
SUCCESS_REWARD = 0.9


def is_available() -> tuple[bool, str]:
    """Whether the optional ``dm_control`` package is installed."""
    if importlib.util.find_spec("dm_control") is None:
        return False, "Install the `rl` extra: uv sync --extra rl"
    return True, ""


class DMControlEnv:
    """One Control Suite task with the Gymnasium-style ``reset``/``step`` contract.

    ``reset(seed=n)`` restarts the task's own random stream, so an episode is a function of
    the seed and the actions alone.
    """

    def __init__(self, name: str, *, seed: int = 0, action_repeat: int = 4, max_episode_steps: int = 200):
        ok, reason = is_available()
        if not ok:
            raise ImportError(reason)
        self.name = name.removeprefix(PREFIX)
        if self.name not in SUITE_TASKS:
            raise ValueError(f"Unknown Control Suite task {name!r}; choose one of {SUITE_TASKS}")
        if action_repeat < 1 or max_episode_steps < 1:
            raise ValueError("action_repeat and max_episode_steps must be positive")
        self.task, self.robot_model = PREFIX + self.name, self.name.split("-")[0]
        self.action_repeat, self.max_episode_steps = action_repeat, max_episode_steps
        self._load(seed)
        spec = self._env.action_spec()
        self._low, self._high = spec.minimum.astype(float), spec.maximum.astype(float)
        self.action_dim = int(spec.shape[0])
        self.action_space = Box(-1.0, 1.0, shape=(self.action_dim,))
        self.observation_space = DictSpace(
            {key: Box(-np.inf, np.inf, shape=tuple(value.shape)) for key, value in self._env.observation_spec().items()}
        )

    def _load(self, seed: int) -> None:
        from dm_control import suite

        domain, task = self.name.split("-")
        self._env = suite.load(domain, task, task_kwargs={"random": int(seed) % 2**32})
        self._steps = 0

    def _observation(self, timestep: Any) -> dict[str, np.ndarray]:
        return {k: np.asarray(v, dtype=np.float32) for k, v in timestep.observation.items()}

    def _info(self, reward: float, reason: str) -> dict[str, Any]:
        success = reward >= SUCCESS_REWARD
        return {
            "task": self.task,
            "robot_model": self.robot_model,
            "step": self._steps,
            "success": success,
            "is_success": success,
            "terminated_reason": reason,
            "reward_terms": {"suite": reward},
        }

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[dict, dict]:
        """Start an episode; with a seed the initial state is reproducible."""
        if seed is not None:
            self._load(seed)
        self._steps = 0
        return self._observation(self._env.reset()), self._info(0.0, "")

    def step(self, action: Any) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        """Apply one normalised action for ``action_repeat`` control steps; reward is their mean."""
        a = np.asarray(action, dtype=float).reshape(-1)
        if a.shape != (self.action_dim,) or not np.isfinite(a).all():
            raise ValueError(f"Expected {self.action_dim} finite action values, got {action!r}")
        control = self._low + (np.clip(a, -1.0, 1.0) + 1.0) / 2.0 * (self._high - self._low)
        rewards = []
        for _ in range(self.action_repeat):
            timestep = self._env.step(control)
            rewards.append(float(timestep.reward or 0.0))
            if timestep.last():
                break
        self._steps += 1
        # A suite episode ends with discount 0 only when the task itself is over.
        terminated = bool(timestep.last() and timestep.discount == 0.0)
        truncated = not terminated and (bool(timestep.last()) or self._steps >= self.max_episode_steps)
        reason = "task_end" if terminated else "time_limit" if truncated else ""
        info = self._info(rewards[-1], reason)
        return self._observation(timestep), float(np.mean(rewards)), terminated, truncated, info

    def close(self) -> None:
        """Release the simulation."""
        self._env.close()
