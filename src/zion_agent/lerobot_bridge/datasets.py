"""LeRobot datasets for the interface: find, inspect and watch them.

Reading happens in a LeRobot process of its own that ends when it is idle, so a large dataset cannot slow
a robot down.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .client import LeRobotWorker, shared_worker

DOWNLOAD_TIMEOUT_S = 1800.0
FRAMES_PER_CALL = 16


class DatasetBrowser:
    """Read access to datasets on the Hub and on this computer. Methods block; call them off the UI thread.

    Args:
        config: ``AppConfig``.
        worker: Replaces the shared LeRobot process in tests.

    All methods raise :class:`~zion_agent.lerobot_bridge.client.WorkerError`.
    """

    def __init__(self, config: Any, worker: LeRobotWorker | None = None):
        self.config = config
        self.worker = worker

    def _call(self, op: str, timeout_s: float = DOWNLOAD_TIMEOUT_S, **args: Any) -> Any:
        worker = self.worker or shared_worker(self.config, role="data")
        return worker.call(op, timeout_s=timeout_s, **args)

    def search(self, query: str = "", limit: int = 30) -> list[dict[str, Any]]:
        """Datasets on the Hub: ``path`` and ``downloads``."""
        found: list[dict[str, Any]] = self._call("dataset_search", 60.0, query=query, limit=limit)
        return found

    def on_this_computer(self) -> list[str]:
        """Folders of the datasets LeRobot keeps here."""
        folders: list[str] = self._call("dataset_local", 60.0)
        return folders

    def describe(self, path: str, revision: str = "", offset: int = 0, limit: int = 1000) -> dict[str, Any]:
        """Cameras, joints, rate and one page of episodes (``index``, ``length``, ``tasks``)."""
        info: dict[str, Any] = self._call("dataset_describe", path=path, revision=revision, offset=offset, limit=limit)
        return info

    def episode(self, path: str, episode: int, revision: str = "") -> dict[str, np.ndarray]:
        """``timestamps`` and, when recorded, ``actions`` and ``states``, one row per frame."""
        data: dict[str, np.ndarray] = self._call("dataset_episode", path=path, episode=episode, revision=revision)
        return data

    def frames(
        self,
        path: str,
        episode: int,
        start: int,
        cameras: list[str],
        revision: str = "",
        *,
        count: int = 8,
        width: int = 480,
    ) -> dict[str, np.ndarray]:
        """Up to ``FRAMES_PER_CALL`` consecutive pictures of each camera, not wider than ``width``."""
        pictures: dict[str, np.ndarray] = self._call(
            "dataset_frames",
            path=path,
            episode=episode,
            first=start,  # `start` is a parameter of the call itself
            count=min(count, FRAMES_PER_CALL),
            cameras=cameras,
            revision=revision,
            width=width,
        )
        return pictures
