"""Meta-World's manipulation tasks behind this project's RL environment interface.

Scenes, resets, goals and success criteria come unchanged from the ``metaworld`` package (MIT).
The policy moves the gripper in space and gets Meta-World's own state observation: positions of
hand, object and goal, not pictures. Results are therefore comparable with other state-based
policies, and not with policies that only see images.

Environment names are ``metaworld/<task>``, for example ``metaworld/reach-v3``.
"""

from __future__ import annotations

import importlib.util
from typing import Any

import numpy as np

from .spaces import Box, DictSpace

PREFIX = "metaworld/"


def is_available() -> tuple[bool, str]:
    """Whether the optional ``metaworld`` package is installed."""
    if importlib.util.find_spec("metaworld") is None:
        return False, "Install the `rl` extra: uv sync --extra rl"
    return True, ""


class MetaWorldEnv:
    """One Meta-World task with the Gymnasium-style ``reset``/``step`` contract.

    An action is held for ``action_repeat`` of Meta-World's own steps. The episode ends at the
    first success, and what the remaining steps could have earned is paid at once; otherwise a
    policy would earn more by waiting next to the goal than by reaching it.

    ``goal_set`` chooses which 50 start states and goals are used, so that a policy can be tested
    on others than it practised on.

    ``position_error_m`` makes the observed places of object and goal wrong, as if a camera had
    measured them: a constant error per episode and a third of it again at every step. Tests leave
    it at zero, because the benchmark's own observation is exact.
    """

    robot_model = "sawyer"

    def __init__(
        self,
        name: str,
        *,
        seed: int = 0,
        action_repeat: int = 5,
        max_episode_steps: int = 40,
        goal_set: int = 0,
        position_error_m: float = 0.0,
    ):
        ok, reason = is_available()
        if not ok:
            raise ImportError(reason)
        import metaworld

        self.name = name.removeprefix(PREFIX)
        if self.name not in metaworld.ALL_V3_ENVIRONMENTS:
            raise ValueError(f"Unknown Meta-World task {name!r}")
        if action_repeat < 1 or max_episode_steps < 1:
            raise ValueError("action_repeat and max_episode_steps must be positive")
        self.task = PREFIX + self.name
        self.action_repeat, self.max_episode_steps = action_repeat, max_episode_steps
        benchmark = metaworld.MT1(self.name, seed=goal_set)
        self._goals = benchmark.train_tasks
        self._env = benchmark.train_classes[self.name]()
        self._rng = np.random.RandomState(int(seed) % 2**32)
        self.position_error_m, self._error = float(position_error_m), np.zeros((2, 3))
        self._steps = 0
        self._renderer: Any = None
        self.step_dt = float(self._env.dt) * action_repeat
        self.action_dim = 4
        self.action_space = Box(-1.0, 1.0, shape=(4,))
        self.observation_space = DictSpace(
            {k: Box(-np.inf, np.inf, shape=v.shape) for k, v in self._observation(np.zeros(39)).items()}
        )

    def _observation(self, raw: np.ndarray) -> dict[str, np.ndarray]:
        hand, item, goal = raw[:3], raw[4:7], raw[36:39]
        if self.position_error_m > 0:
            item, goal = (item, goal) + self._error + self._rng.normal(0.0, self.position_error_m / 3, (2, 3))
        values = {
            "hand": hand,
            "gripper": raw[3:4],
            # In decimetres: the distances decide what to do and need more precision.
            "hand_to_object": (item - hand) * 10,
            "object_to_goal": (goal - item) * 10,
        }
        return {k: np.asarray(v, dtype=np.float32) for k, v in values.items()}

    def _info(self, success: bool, reason: str) -> dict[str, Any]:
        return {
            "task": self.task,
            "robot_model": self.robot_model,
            "step": self._steps,
            "success": success,
            "is_success": success,
            "terminated_reason": reason,
        }

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[dict, dict]:
        """Start an episode; the seed chooses one of the goal set's start states."""
        if seed is not None:
            self._rng = np.random.RandomState(int(seed) % 2**32)
        self._env.set_task(self._goals[self._rng.randint(len(self._goals))])
        self._env._partially_observable = False  # as in Meta-World's multi-task benchmark
        self._steps = 0
        if self.position_error_m > 0:
            self._error = self._rng.normal(0.0, self.position_error_m, (2, 3))
        return self._observation(self._env.reset()[0]), self._info(False, "")

    def step(self, action: Any) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        """Hold one normalised action; the reward is Meta-World's own, scaled to at most 1."""
        a = np.asarray(action, dtype=np.float32).reshape(-1)
        if a.shape != (4,) or not np.isfinite(a).all():
            raise ValueError(f"Expected 4 finite action values, got {action!r}")
        reward, success = 0.0, False
        for _ in range(self.action_repeat):
            raw, value, _, _, info = self._env.step(np.clip(a, -1.0, 1.0))
            reward += float(value) / (10.0 * self.action_repeat)
            success = info["success"] > 0
            if success:
                break
        self._steps += 1
        if success:
            reward += 1.0 + self.max_episode_steps - self._steps
        truncated = not success and self._steps >= self.max_episode_steps
        reason = "success" if success else "time_limit" if truncated else ""
        return self._observation(raw), reward, success, truncated, self._info(success, reason)

    def render(self, camera: str = "corner", *, width: int = 640, height: int = 480) -> np.ndarray:
        """A picture for people; the policy never gets one."""
        import mujoco

        if self._renderer is None or (self._renderer.width, self._renderer.height) != (width, height):
            if self._renderer is not None:
                self._renderer.close()
            screen = getattr(self._env.model.vis, "global_")
            screen.offwidth, screen.offheight = max(screen.offwidth, width), max(screen.offheight, height)
            self._renderer = mujoco.Renderer(self._env.model, height=height, width=width)
        self._renderer.update_scene(self._env.data, camera=camera)
        # The package mounts its corner cameras upside down.
        return self._renderer.render()[::-1, ::-1].copy()

    def close(self) -> None:
        """Release the simulation."""
        if self._renderer is not None:
            self._renderer.close()
        self._env.close()
