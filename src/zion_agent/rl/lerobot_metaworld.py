"""LeRobot's Meta-World benchmark for policies that read state instead of pictures.

Tasks, difficulty groups, start states by seed, the 500-step limit and the success test are
LeRobot's own (``lerobot.sim.integrations.metaworld``). Only the observation differs: LeRobot gives
pictures and has no state mode, and the action heads cannot see. They get the same state as in
practice. A score is therefore not comparable with the scores of policies that see pictures.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .metaworld_env import PREFIX, MetaWorldEnv
from .spaces import Box

GROUPS = ("easy", "medium", "hard", "very_hard")
MAX_STEPS = 500
FIRST_SEED = 1000  # the default of LeRobot's evaluation


def benchmark_tasks() -> dict[str, list[str]]:
    """LeRobot's 50 tasks by difficulty."""
    from lerobot.sim.integrations.metaworld import DIFFICULTY_TO_TASKS

    return {group: list(DIFFICULTY_TO_TASKS[group]) for group in GROUPS}


class LeRobotMetaWorldEnv:
    """One benchmark task with this project's ``reset``/``step`` contract and state observations."""

    robot_model = "sawyer"

    def __init__(self, name: str, *, action_repeat: int = 5):
        from lerobot.sim.integrations.metaworld import MetaworldEnv

        class StateEnv(MetaworldEnv):
            def _ensure_env(self) -> None:
                super()._ensure_env()
                self._env._partially_observable = False  # the goal is part of the state

            def _format_raw_obs(self, raw_obs: np.ndarray) -> Any:
                return MetaWorldEnv._observation(raw_obs)

        self.task = PREFIX + name.removeprefix(PREFIX)
        self.action_repeat = action_repeat
        self.action_space = Box(-1.0, 1.0, shape=(4,))
        self._env = StateEnv(self.task.removeprefix(PREFIX))
        self._steps = 0

    def reset(self, *, seed: int | None = None) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Start the episode that LeRobot gives this seed."""
        self._steps = 0
        return self._env.reset(seed=seed)

    def step(self, action: Any) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        """Hold one action for ``action_repeat`` of the benchmark's steps."""
        a = np.clip(np.asarray(action, dtype=np.float32).reshape(-1), -1.0, 1.0)
        total = 0.0
        for _ in range(self.action_repeat):
            obs, reward, done, _, info = self._env.step(a)
            total += float(reward)
            self._steps += 1
            if done or self._steps >= MAX_STEPS:
                break
        success = bool(info["is_success"])
        return obs, total, success, not success and self._steps >= MAX_STEPS, {"success": success, "step": self._steps}

    def close(self) -> None:
        """Release the simulation."""
        self._env.close()


def build_benchmark_env(config: dict[str, Any], seed: int) -> LeRobotMetaWorldEnv:
    """Environment factory for :class:`~zion_agent.rl.vector.VectorEnvs`; seeds come with ``reset``."""
    return LeRobotMetaWorldEnv(str(config["task"]))
