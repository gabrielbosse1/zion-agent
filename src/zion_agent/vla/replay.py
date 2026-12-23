"""Replay a recorded episode of a LeRobot dataset on the connected robot or simulation.

The recorded actions take the same way as a policy's: matched with joints by name, limited in range and
speed, and stopped by the same commands. The scene is not restored, so objects are not where they were.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np

from ..config import PolicyProfile, VLAConfig
from ..lerobot_bridge.client import WorkerError
from ..lerobot_bridge.datasets import DatasetBrowser
from ..robots.base import RobotError
from .base import VLAError, VLAExecution, VLAHooks, VLARequest, VLAStatus
from .policy import PolicyBackend


class ReplayBackend(PolicyBackend):
    """One recorded episode as an execution.

    Args:
        profile: How the recording fits the robot. ``path`` is the dataset; ``control_fps`` 0 is its own rate.
    """

    name = "replay"
    kind = "dataset_replay"

    def __init__(
        self, config: VLAConfig, datasets: DatasetBrowser, profile: PolicyProfile, episode: int, context_provider: Any
    ):
        super().__init__(dataclasses.replace(config, chunk_size=0, control_fps=0.0), context_provider)
        self.datasets = datasets
        self.episode = episode
        self._profile = profile
        self._actions = np.zeros((0, 0), dtype=np.float32)

    @property
    def profile(self) -> PolicyProfile:
        return self._profile

    def _load(self, profile: PolicyProfile) -> dict[str, Any]:
        try:
            info = self.datasets.describe(profile.path, profile.revision, limit=1)
            self._actions = self.datasets.episode(profile.path, self.episode, profile.revision).get(
                "actions", self._actions
            )
        except WorkerError as exc:
            raise VLAError("unavailable", exc.message, {"code": exc.code}) from exc
        if not len(self._actions):
            raise VLAError("unsupported", "This episode has no recorded actions.")
        return {**info, "type": "replay", "images": {}, "state_dim": 0, "action_dim": self._actions.shape[1]}

    def run(self, execution: VLAExecution, request: VLARequest, hooks: VLAHooks) -> dict[str, Any]:
        self.load()
        hooks.check()
        binding = self.bind()
        hooks.progress(0.0, "Moving to the first position")
        for arm, targets in binding.targets(self._actions[0]).items():
            try:
                result = binding.robots[arm].command_joints(targets)
            except RobotError as exc:
                raise VLAError("execution_failed", f"{arm}: {exc.message}", {"code": exc.code}) from exc
            if not result.ok:
                raise VLAError("execution_failed", f"{arm}: {result.message}", dict(result.error or {}))
        request.max_steps = min(int(request.max_steps or len(self._actions)), len(self._actions))
        out = super().run(execution, request, hooks)
        out["message"] = f"Replayed {out['result']['steps_executed']} of {len(self._actions)} recorded steps."
        return out

    def _predict(self, images: Any, state: Any, task: str, limit_s: float) -> np.ndarray:
        return self._actions

    def _reset(self) -> None:
        pass

    def status(self) -> VLAStatus:
        return VLAStatus(
            self.name, self.kind, False, True, self.is_loaded, "Ready.", self._profile.path, self._details()
        )
