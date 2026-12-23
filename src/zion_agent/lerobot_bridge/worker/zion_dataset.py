"""Read LeRobot datasets episode by episode, in LeRobot's environment.

Only the files that hold the requested episode are downloaded, and only a few pictures are decoded at a time.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np

_lock = threading.Lock()
_metadata: dict[tuple[str, str], Any] = {}
_episode: tuple[Any, ...] = ()  # the last (key, dataset, rows)
_failed_decoders: set[str] = set()


class DatasetError(Exception):
    """A dataset problem with a code the application understands."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _source(path: str, revision: str) -> dict[str, Any]:
    folder = Path(path).expanduser()
    if (folder / "meta" / "info.json").is_file():
        return {"repo_id": f"local/{folder.name}", "root": folder}
    if folder.is_absolute():
        raise DatasetError("not_found", f"{path} is not a LeRobot dataset: it has no meta/info.json.")
    return {"repo_id": path, "revision": revision or None}


def _meta(path: str, revision: str) -> Any:
    key = (path, revision)
    if key not in _metadata:
        from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata

        try:
            _metadata[key] = LeRobotDatasetMetadata(**_source(path, revision))
        except DatasetError:
            raise
        except Exception as exc:
            raise DatasetError("not_available", f"{path} could not be opened: {type(exc).__name__}: {exc}") from exc
    return _metadata[key]


def _names(names: Any) -> list[str]:
    if isinstance(names, dict):
        names = [n for group in names.values() for n in (group if isinstance(group, (list, tuple)) else [group])]
    return [str(n) for n in names or []]


def search(query: str, limit: int = 30) -> list[dict[str, Any]]:
    """LeRobot datasets on the Hub that match a text, most downloaded first."""
    from huggingface_hub import HfApi

    found = HfApi().list_datasets(filter="LeRobot", search=query or None, sort="downloads", limit=limit)
    return [{"path": d.id, "downloads": int(d.downloads or 0)} for d in found]


def on_this_computer() -> list[str]:
    """Datasets that LeRobot recorded or downloaded here."""
    from lerobot.utils.constants import HF_LEROBOT_HOME

    return sorted(str(info.parents[1]) for info in Path(HF_LEROBOT_HOME).glob("*/*/meta/info.json"))


def describe(path: str, revision: str = "", offset: int = 0, limit: int = 1000) -> dict[str, Any]:
    """What a dataset contains, with a page of its episodes."""
    with _lock:
        meta = _meta(path, revision)
        total = int(meta.total_episodes)
        chosen = range(max(0, offset), min(total, offset + limit))
        rows = meta.episodes.select(chosen).select_columns(["episode_index", "length", "tasks"]).to_dict()
        action = meta.features.get("action") or {}
        state = meta.features.get("observation.state") or {}
        return {
            "path": path,
            "robot_type": str(meta.robot_type or ""),
            "fps": float(meta.fps),
            "total_episodes": total,
            "total_frames": int(meta.total_frames),
            "cameras": [k for k in meta.camera_keys if k not in getattr(meta, "depth_keys", [])],
            "action_names": _names(action.get("names")),
            "action_dim": int((action.get("shape") or [0])[0]),
            "state_names": _names(state.get("names")),
            "episodes": [
                {"index": int(i), "length": int(n), "tasks": [str(t) for t in tasks]}
                for i, n, tasks in zip(rows["episode_index"], rows["length"], rows["tasks"])
            ],
        }


def _load(path: str, revision: str, episode: int) -> tuple[Any, Any]:
    """The dataset limited to one episode, and its rows. The last one stays open."""
    global _episode
    key = (path, revision, episode)
    if not _episode or _episode[0] != key:
        if not 0 <= episode < int(_meta(path, revision).total_episodes):
            raise DatasetError("not_found", f"{path} has no episode {episode}.")
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        try:
            dataset = LeRobotDataset(**_source(path, revision), episodes=[episode])
        except Exception as exc:
            raise DatasetError("not_available", f"Episode {episode} could not be loaded: {exc}") from exc
        rows = dataset.hf_dataset.with_format(None)
        found = np.flatnonzero(np.asarray(rows["episode_index"]) == episode)
        _episode = (key, dataset, rows.select(range(int(found[0]), int(found[-1]) + 1)))
    return _episode[1], _episode[2]


def episode_data(path: str, episode: int, revision: str = "") -> dict[str, Any]:
    """Joint positions and actions of one episode, one row per frame."""
    with _lock:
        _, rows = _load(path, revision, episode)
        out: dict[str, Any] = {"timestamps": np.asarray(rows["timestamp"], dtype=np.float64).reshape(-1)}
        for name, key in (("actions", "action"), ("states", "observation.state")):
            if key in rows.column_names:
                out[name] = np.asarray(rows[key], dtype=np.float32).reshape(len(rows), -1)
        return out


def _decode(video: Path, timestamps: list[float], tolerance: float) -> np.ndarray:
    from lerobot.datasets.video_utils import decode_video_frames

    problem: Exception | None = None
    for backend in ("torchcodec", "pyav"):
        if backend in _failed_decoders:
            continue
        try:
            frames = decode_video_frames(video, timestamps, tolerance, backend)
            return (frames.numpy() * 255.0).round().clip(0, 255).astype(np.uint8).transpose(0, 2, 3, 1)
        except (ImportError, RuntimeError, OSError) as exc:  # torchcodec needs an FFmpeg that is often missing
            problem = exc
            if backend == "torchcodec":
                _failed_decoders.add(backend)
    raise DatasetError("video_error", f"{video.name} could not be read: {problem}")


def frames(path: str, episode: int, start: int, count: int, cameras: list[str], revision: str = "") -> dict[str, Any]:
    """Pictures of consecutive frames for each camera, as (frame, height, width, 3)."""
    with _lock:
        dataset, rows = _load(path, revision, episode)
        meta = dataset.meta
        part = rows.select(range(max(0, start), min(len(rows), start + count)))
        times = np.asarray(part["timestamp"], dtype=np.float64).reshape(-1)
        out: dict[str, Any] = {}
        for camera in cameras:
            if not len(part):
                continue
            if camera in meta.video_keys:
                begin = float(meta.episodes[episode][f"videos/{camera}/from_timestamp"])
                video = Path(dataset.root) / meta.get_video_file_path(episode, camera)
                out[camera] = _decode(video, [begin + float(t) for t in times], 0.5 / float(meta.fps))
            elif camera in meta.image_keys:
                out[camera] = np.stack([np.asarray(image.convert("RGB")) for image in part[camera]])
            else:
                raise DatasetError("not_found", f"{path} has no camera {camera}.")
        return out
