"""LeRobot benchmark adapter: LeRobot sims played through the same tools.

``BenchmarkToolEnvironment`` subclasses (Meta-World, RoboCasa) already expose
``reset(task_id=, seed=)`` / ``step(tool_calls)`` / ``verify()`` / ``close()``
over a real ``HarnessApp``; this adapter frames them identically to the
simulation and real-robot adapters, so one policy loop and one raw-episode
format serve every target. LeRobot itself is only ever imported inside its
own worker process/environment (see :mod:`zion_agent.lerobot_bridge`); this
module never imports it in the harness process — :func:`probe_lerobot`
reports availability without loading it.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import inspect
import sys
from typing import Any

from ..contracts import HarnessContractError, Observation, ToolCall, Verification
from ..episode import BaseEpisodeAdapter

# The LeRobot version the existing worker, docs and benchmarks were validated
# against (docs/lerobot.md). Adapter code must feature-detect the rest.
LEROBOT_VALIDATED_VERSION = "0.7.1"


def probe_lerobot() -> dict[str, Any]:
    """Report (never load) LeRobot availability in *this* environment.

    The harness process normally has no LeRobot at all: real robots and most
    benchmarks run in the separate ``.venv-lerobot`` worker. This probe exists
    so adapters can fail with an actionable message instead of an ImportError
    deep inside an episode.
    """
    info: dict[str, Any] = {
        "installed": importlib.util.find_spec("lerobot") is not None,
        "version": None,
        "validated_version": LEROBOT_VALIDATED_VERSION,
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "python_ok_for_lerobot": sys.version_info >= (3, 12),
        "features": {},
    }
    if info["installed"]:
        try:
            info["version"] = importlib.metadata.version("lerobot")
        except importlib.metadata.PackageNotFoundError:  # pragma: no cover
            info["version"] = None
    for feature, module in (
        ("metaworld_sim", "lerobot.sim.integrations.metaworld"),
        ("robocasa_sim", "lerobot.sim.integrations.robocasa"),
        ("envs_make_env", "lerobot.envs"),
        ("datasets", "lerobot.datasets.lerobot_dataset"),
        ("policies", "lerobot.policies.factory"),
    ):
        try:
            info["features"][feature] = importlib.util.find_spec(module) is not None
        except (ImportError, ModuleNotFoundError, ValueError):
            info["features"][feature] = False
    return info


class LeRobotBenchmarkEpisodeAdapter(BaseEpisodeAdapter):
    """Thin harness adapter over a LeRobot benchmark tool environment."""

    environment = "lerobot_benchmark"

    def __init__(
        self,
        env: Any = None,
        *,
        task_id: str = "",
        benchmark: str = "",
        environment: str | None = None,
        max_turns: int = 60,
    ):
        if env is None:
            raise HarnessContractError(
                "env_required",
                "LeRobotBenchmarkEpisodeAdapter needs a benchmark tool environment "
                "(benchmarks.tool_play.BenchmarkToolEnvironment subclass).",
            )
        super().__init__(
            environment=environment or "lerobot_benchmark",
            task_id=task_id,
            robot_id="",
            max_turns=max_turns,
        )
        self.env = env
        self.benchmark = benchmark or str(getattr(env, "name", "") or "")

    def _reset(self, seed: int | None, **options: Any) -> Observation:
        reset = self.env.reset
        try:
            params = dict(inspect.signature(reset).parameters)
        except (TypeError, ValueError):  # pragma: no cover
            params = {}
        kwargs: dict[str, Any] = {}
        if "task_id" in params and self.task_id:
            kwargs["task_id"] = self.task_id
        if "seed" in params:
            kwargs["seed"] = seed
        raw = reset(**kwargs, **options) if kwargs or options else reset()
        if isinstance(raw, Observation):
            return raw
        if not isinstance(raw, dict):  # pragma: no cover - defensive
            raise HarnessContractError("invalid_observation", "Benchmark reset() must return a dict observation.")
        return Observation(
            task_id=str(raw.get("task_id") or self.task_id),
            objective=str(raw.get("objective") or self.objective),
            extra={"benchmark": self.benchmark} if self.benchmark else {},
        )

    def _execute_tool_calls(self, calls: list[ToolCall], *, assistant_text: str = "") -> list[dict[str, Any]]:
        return self.call_step(self.env, [c.to_dict() for c in calls], assistant_text=assistant_text)

    def _verify(self) -> Verification:
        return Verification.from_dict(self.env.verify())

    def _close(self) -> None:
        close = getattr(self.env, "close", None)
        if callable(close):
            close()
