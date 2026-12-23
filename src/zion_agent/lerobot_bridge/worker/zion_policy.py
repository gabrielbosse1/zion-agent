"""Load and run any LeRobot policy. Used by the worker and by ``scripts/vla_server.py``.

Runs in LeRobot's environment. A policy is called the way LeRobot's own control loop calls it, one
``select_action`` at a time, so observation history, action chunks and ensembling behave as in training.
Code inside a model repository is never executed.
"""

from __future__ import annotations

import contextlib
import gc
import json
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

STATE = "observation.state"
IMAGES = "observation.image"


class PolicyError(Exception):
    """A policy problem with a code the application understands."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _memory(file: str, name: str) -> float:
    """A value in bytes from Linux's memory statistics; 0 on other systems."""
    try:
        lines = Path(file).read_text().splitlines()
        return next(float(line.split()[1]) * 1024 for line in lines if line.startswith(name + ":"))
    except (OSError, StopIteration):
        return 0.0


def _repo_files(path: str, revision: str | None) -> tuple[str, int]:
    """The exact revision of a policy and the size of its weights in bytes."""
    folder = Path(path)
    if folder.is_dir():
        return "local", sum(f.stat().st_size for f in folder.glob("*.safetensors"))
    from huggingface_hub import HfApi

    try:
        info = HfApi().model_info(path, revision=revision, files_metadata=True)
    except Exception as exc:
        raise PolicyError("not_found", f"No policy {path!r} on this computer or on the Hub: {exc}") from exc
    # LeRobot reads the weights in the top folder; repositories also hold training checkpoints below it.
    size = sum(
        f.size or 0 for f in info.siblings or [] if f.rfilename.endswith(".safetensors") and "/" not in f.rfilename
    )
    return str(info.sha), size


def _read_json(repo: str, name: str, revision: str | None = None, repo_type: str | None = None) -> dict[str, Any]:
    """A JSON file of a repository or folder; empty when it does not exist."""
    try:
        if Path(repo).is_dir():
            file = Path(repo) / name
        else:
            from huggingface_hub import hf_hub_download

            file = Path(hf_hub_download(repo, name, revision=revision, repo_type=repo_type))
        data = json.loads(file.read_text())
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _flat_names(names: Any) -> list[str]:
    """Dimension names of a dataset feature, which may be a list or grouped in a dictionary."""
    if isinstance(names, dict):
        groups = list(names.values())
        if all(isinstance(g, (list, tuple)) for g in groups):
            return [str(n) for g in groups for n in g]
        return [str(n) for n in names]
    return [str(n) for n in names or []]


def _queued(policy: Any) -> int:
    """Actions the policy has already computed and will return without looking at the observation."""
    count = getattr(policy, "count_queued_actions", None)
    if callable(count):
        return int(count())
    total = 0
    for name in ("_action_queue", "_queues"):
        queue = getattr(policy, name, None)
        queue = queue.get("action") if isinstance(queue, dict) else queue
        total += len(queue) if queue is not None else 0
    return total


class PolicyRuntime:
    """One loaded policy."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.path = ""
        self.policy: Any = None
        self._pre: Any = None
        self._post: Any = None
        self._spec: dict[str, Any] = {}

    @property
    def loaded(self) -> bool:
        return self.policy is not None

    def load(
        self, path: str, revision: str = "", device: str = "auto", allow_low_memory: bool = False
    ) -> dict[str, Any]:
        """Load a policy from a folder or the Hub and describe it. Loading the same one again is free."""
        with self.lock:
            wanted = [path, revision, device]
            if self.loaded and self._spec.get("requested") == wanted:
                return self._spec
            self._unload()
            started = time.monotonic()
            commit, size = _repo_files(path, revision or None)
            self._check_memory(size, device, allow_low_memory)
            pinned = None if commit == "local" else commit
            import torch
            from lerobot.configs.policies import PreTrainedConfig
            from lerobot.policies.factory import get_policy_class, make_pre_post_processors

            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            try:
                config = PreTrainedConfig.from_pretrained(path, revision=pinned)
                config.device = device
                config.trust_remote_code = False  # a repository may ask for it; its code is never run
                if getattr(config, "use_peft", False):
                    policy = self._load_adapter(path, pinned, config, get_policy_class(config.type))
                else:
                    policy = get_policy_class(config.type).from_pretrained(path, config=config, revision=pinned)
                policy.to(device)
                policy.eval()
                local = path if pinned is None else self._snapshot(path, pinned)
                self._pre, self._post = make_pre_post_processors(
                    config,
                    pretrained_path=local,
                    preprocessor_overrides={"device_processor": {"device": device}},
                )
            except Exception as exc:
                self._unload()
                raise PolicyError("load_failed", f"{path} could not be loaded: {type(exc).__name__}: {exc}") from exc
            self.policy, self.path = policy, path
            self._spec = self._describe(config, path, pinned) | {
                "requested": wanted,
                "revision": commit,
                "device": device,
                "weights_mb": round(size / 1e6),
                "load_seconds": round(time.monotonic() - started, 1),
            }
            return self._spec

    @staticmethod
    def _snapshot(path: str, revision: str) -> str:
        """Fetch the small processor files, so that they come from the same revision as the weights."""
        from huggingface_hub import snapshot_download

        return snapshot_download(path, revision=revision, allow_patterns=["policy_*processor*", "config.json"])

    @staticmethod
    def _load_adapter(path: str, revision: str | None, config: Any, policy_class: Any) -> Any:
        from peft import PeftConfig, PeftModel

        adapter = PeftConfig.from_pretrained(path, revision=revision)
        base = policy_class.from_pretrained(
            adapter.base_model_name_or_path, config=config, revision=adapter.revision or None
        )
        return PeftModel.from_pretrained(base, path, config=adapter, revision=revision)

    @staticmethod
    def _check_memory(size: int, device: str, allow: bool) -> None:
        if allow or device not in ("cpu", "auto"):
            return
        free = _memory("/proc/meminfo", "MemAvailable")
        needed = size * 1.2 + 500e6
        if free and needed > free:
            raise PolicyError(
                "low_memory",
                f"This policy needs about {needed / 1e9:.1f} GB of memory and {free / 1e9:.1f} GB is free. "
                "Close other programs, or run it on another computer with scripts/vla_server.py.",
            )

    def _describe(self, config: Any, path: str, revision: str | None) -> dict[str, Any]:
        """What the policy needs and returns, with names from the dataset it was trained on."""
        inputs = config.input_features or {}
        images = {k: [int(v) for v in f.shape] for k, f in inputs.items() if k.startswith(IMAGES)}
        action = (config.output_features or {}).get("action")
        train = _read_json(path, "train_config.json", revision)
        dataset = str((train.get("dataset") or {}).get("repo_id") or "")
        info = _read_json(dataset, "meta/info.json", repo_type="dataset") if dataset else {}
        features = info.get("features") or {}
        # Features may have been renamed for the policy, so camera names are only a hint.
        return {
            "type": str(config.type),
            "path": path,
            "images": images,
            "state_dim": int(inputs[STATE].shape[0]) if STATE in inputs else 0,
            "action_dim": int(action.shape[0]) if action is not None else 0,
            "state_names": _flat_names((features.get(STATE) or {}).get("names")),
            "action_names": _flat_names(
                getattr(config, "action_feature_names", None) or (features.get("action") or {}).get("names")
            ),
            "other_inputs": sorted(k for k in inputs if k != STATE and k not in images),
            "history": int(getattr(config, "n_obs_steps", 1) or 1),
            "dataset": dataset,
            "robot_type": str(info.get("robot_type") or ""),
            "fps": float(info.get("fps") or 0.0),
        }

    def reset(self) -> None:
        """Forget the previous observations and queued actions, before a new task."""
        with self.lock:
            if self.loaded:
                for part in (self.policy, self._pre, self._post):
                    if hasattr(part, "reset"):
                        part.reset()

    def predict(self, images: dict[str, np.ndarray], state: np.ndarray | None, task: str) -> np.ndarray:
        """The next actions, one row each, in the units of the training data.

        A policy that looks at every observation returns one row; one that plans ahead returns its plan.
        """
        with self.lock:
            if not self.loaded:
                raise PolicyError("not_loaded", "No policy is loaded.")
            import torch
            from lerobot.policies.utils import prepare_observation_for_inference

            observation: dict[str, Any] = {k: np.ascontiguousarray(v) for k, v in images.items()}
            if state is not None:
                observation[STATE] = np.asarray(state, dtype=np.float32)
            device = torch.device(self._spec["device"])
            with torch.inference_mode():
                batch = self._pre(
                    prepare_observation_for_inference(observation, device, task, self._spec["robot_type"])
                )
                rows = []
                while True:
                    action = self.policy.select_action(batch)
                    if isinstance(action, dict):
                        action = action["action"]
                    rows.append(self._post(action).detach().to("cpu").float().numpy().reshape(-1))
                    # With history every step needs its own observation, even while actions are queued.
                    if self._spec["history"] > 1 or not _queued(self.policy):
                        break
            actions = np.stack(rows)
            if not np.isfinite(actions).all():
                raise PolicyError("invalid_action", "The policy returned a value that is not a number.")
            return actions

    def _unload(self) -> None:
        self.policy = self._pre = self._post = None
        self._spec = {}
        gc.collect()
        with contextlib.suppress(Exception):
            import torch

            torch.cuda.empty_cache()

    def unload(self) -> None:
        with self.lock:
            self._unload()


def policy_types() -> list[str]:
    """Every policy type of this LeRobot."""
    import lerobot.policies  # noqa: F401 - registers the types
    from lerobot.configs.policies import PreTrainedConfig

    return sorted(PreTrainedConfig.get_known_choices())


def search(query: str, limit: int = 30) -> list[dict[str, Any]]:
    """LeRobot policies on the Hub that match a text, most downloaded first."""
    from huggingface_hub import HfApi

    found = HfApi().list_models(filter="lerobot", search=query or None, sort="downloads", limit=limit)
    return [{"path": m.id, "downloads": int(m.downloads or 0), "tags": list(m.tags or [])[:12]} for m in found]


def memory_mb() -> float:
    """Memory of this process."""
    return round(_memory("/proc/self/status", "VmRSS") / 1e6, 1)
