"""RL adapter: numeric gym-style environments behind the harness contract.

Wraps the project's own ``rl.env.RobotAgnosticRLEnv`` (native MuJoCo), the
LeRobot Meta-World state env (``rl.lerobot_metaworld``) and any other
``reset(seed=)`` / ``step(action)`` environment. Observations are translated
dynamically: every ``*image*`` key becomes a camera view (RGB and/or depth by
name), every other array key becomes robot/env state — no camera, key or
index is assumed. A policy here is optional and may be a plain callable
returning one action per turn (``run_episode(policy, mode="actions")``).
"""

from __future__ import annotations

import inspect
from typing import Any

from ..contracts import CameraView, HarnessContractError, Observation, Verification, _jsonable
from ..episode import BaseEpisodeAdapter


def _unpack_reset(out: Any) -> tuple[Any, dict[str, Any]]:
    if isinstance(out, tuple) and len(out) == 2 and isinstance(out[1], dict):
        return out[0], out[1]
    return out, {}


def _unpack_step(out: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
    if isinstance(out, tuple) and len(out) == 5:
        obs, reward, terminated, truncated, info = out
        return obs, float(reward), bool(terminated), bool(truncated), dict(info or {})
    if isinstance(out, tuple) and len(out) == 4:  # older gym API: obs, reward, done, info
        obs, reward, done, info = out
        return obs, float(reward), bool(done), False, dict(info or {})
    raise HarnessContractError("invalid_step", f"Environment step() returned an unexpected shape: {out!r}")


def observation_from_env_dict(obs: Any, *, task_id: str = "", objective: str = "", step_index: int = 0) -> Observation:
    """Translate a gym dict observation to a harness Observation (dynamic keys)."""
    if not isinstance(obs, dict):
        return Observation(
            task_id=task_id,
            objective=objective,
            step_index=step_index,
            robot_state={"value": _jsonable(obs)},
        )
    cameras: dict[str, CameraView] = {}
    state: dict[str, Any] = {}
    for key, value in obs.items():
        lowered = str(key).lower()
        if "image" in lowered or "depth" in lowered:
            cameras[str(key)] = CameraView(
                name=str(key),
                has_rgb="image" in lowered,
                has_depth="depth" in lowered,
            )
        else:
            state[str(key)] = _jsonable(value)
    return Observation(
        task_id=task_id,
        objective=objective,
        robot_state=state or None,
        cameras=cameras,
        step_index=step_index,
    )


class RLEpisodeAdapter(BaseEpisodeAdapter):
    """Harness framing over one numeric (gym-style) RL environment."""

    environment = "rl"

    def __init__(
        self,
        env: Any = None,
        *,
        task_id: str = "",
        objective: str = "",
        environment: str | None = None,
        max_turns: int = 200,
    ):
        if env is None:
            raise HarnessContractError(
                "env_required",
                "RLEpisodeAdapter needs an environment; build one with RLEpisodeAdapter.from_lerobot_metaworld(...).",
            )
        super().__init__(
            environment=environment or "rl",
            task_id=task_id or str(getattr(env, "task", "") or ""),
            objective=objective,
            robot_id=str(getattr(env, "robot_model", "") or ""),
            max_turns=max_turns,
        )
        self.env = env
        self._done = False
        self._last_reward = 0.0

    @classmethod
    def from_lerobot_metaworld(cls, task: str, *, action_repeat: int = 5, **kwargs: Any) -> "RLEpisodeAdapter":
        """LeRobot's Meta-World benchmark in state mode (its own worker/env)."""
        from ...rl.lerobot_metaworld import LeRobotMetaWorldEnv

        return cls(LeRobotMetaWorldEnv(task, action_repeat=action_repeat), **kwargs)

    @classmethod
    def from_native_env(cls, task: str, robot_model: str = "rebot_b601_rs", **kwargs: Any) -> "RLEpisodeAdapter":
        """The project's native MuJoCo ``RobotAgnosticRLEnv``."""
        from ...rl.env import make_env

        return cls(make_env(task, robot_model), task_id=task, **kwargs)

    def _reset_env(self, seed: int | None) -> Any:
        reset = self.env.reset
        try:
            params = dict(inspect.signature(reset).parameters)
        except (TypeError, ValueError):  # pragma: no cover
            params = {}
        if "seed" in params:
            return reset(seed=seed)
        try:
            return reset(seed)
        except TypeError:
            return reset()

    def _reset(self, seed: int | None, **options: Any) -> Observation:
        obs, info = _unpack_reset(self._reset_env(seed))
        self._done = False
        self._last_info = dict(info)
        return observation_from_env_dict(obs, task_id=self.task_id, objective=self.objective)

    def _execute_action(self, action: Any) -> dict[str, Any]:
        obs, reward, terminated, truncated, info = _unpack_step(self.env.step(action))
        self._done = terminated or truncated
        self._last_reward = reward
        self._last_info = dict(info)
        self._pending_observation = observation_from_env_dict(
            obs, task_id=self.task_id, objective=self.objective, step_index=self._turn_index + 1
        )
        result = {
            "reward": reward,
            "terminated": terminated,
            "truncated": truncated,
            "done": self._done,
            "info": _jsonable(info),
        }
        return result

    def _refresh_observation(self) -> Observation | None:
        return getattr(self, "_pending_observation", None)

    def _verify(self) -> Verification:
        info = self._last_info or {}
        # run_episode stores the step result (which nests the env info) here.
        if isinstance(info.get("info"), dict) and "success" not in info and "is_success" not in info:
            info = {**info["info"], **{k: v for k, v in info.items() if k != "info"}}
        # LeRobot Meta-World reports success in info; native envs do the same.
        if "success" in info or "is_success" in info:
            won = bool(info.get("success", info.get("is_success")))
            return Verification(
                outcome="success" if won else "failure",
                success=won,
                evidence={"info": _jsonable(info), "reward": self._last_reward},
            )
        return Verification(
            outcome="unknown",
            success=False,
            evidence={"reason": "environment reported no success flag", "info": _jsonable(info)},
        )

    def _close(self) -> None:
        close = getattr(self.env, "close", None)
        if callable(close):
            close()
