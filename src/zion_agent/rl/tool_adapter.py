"""Modular environment adapters for future tool-policy reinforcement learning (Stage 3).

Adapters bridge simulation environments to the same ``ToolRegistry`` / model-facing tools used by
SFT and RTPO.  They expose observations in the existing agent format, execute authorized tool
calls only, verify task completion from simulator state and compute objective rewards.  They do
not optimize model weights.  The actual rollout collection for RL is deliberately guarded: the
project prepares the architecture and datasets now, but does not start RL training.

Supported adapters:
* ``simulation`` / ``targeted`` / ``varied`` / ``custom``: our MuJoCo workcell tasks through
  :class:`~zion_agent.training.tool_env.ToolTaskEnvironment` (also Usable with Menagerie robot
  models supported by the engine).
* ``metaworld`` and ``robocasa``: LeRobot benchmarks behind their own tool environments.
* Additional benchmarks can be integrated by implementing :class:`ToolEnvironmentAdapter`.
"""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from ..perception.base import is_sam31_provider
from .tool_rewards import RewardWeights, compute_tool_reward
from .tool_trajectory import ToolRLTrajectory, episode_seed, save_tool_trajectory


class AdapterError(Exception):
    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code, self.message, self.details = code, message, details or {}

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}


@dataclass(frozen=True)
class RolloutLimits:
    max_turns: int = 30
    max_tool_calls_per_turn: int = 4
    max_episodes: int = 20
    max_concurrent_envs: int = 1
    render_width: int = 320
    render_height: int = 240
    max_memory_mb: int = 4096
    allow_training_rollouts: bool = False  # must be explicitly enabled for future Stage 3

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ToolEnvironmentAdapter(ABC):
    """Common interface for interactive tool-use RL environments."""

    environment = "base"

    def __init__(
        self, *, limits: RolloutLimits | None = None, reward_weights: RewardWeights | dict[str, float] | None = None
    ):
        self.limits = limits or RolloutLimits()
        self.reward_weights = reward_weights
        self.trajectory: ToolRLTrajectory | None = None
        self._last_observation: dict[str, Any] = {}
        self._turn_index = 0

    @property
    def metadata(self) -> dict[str, Any]:
        return {"environment": self.environment, "limits": self.limits.to_dict()}

    @abstractmethod
    def reset(self, seed: int, **options: Any) -> dict[str, Any]:
        """Reset the environment and return a public observation for the agent."""

    @abstractmethod
    def step(
        self, tool_calls: list[dict[str, Any]], assistant_text: str = "", metadata: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Execute authorized tool calls through the production registry."""

    @abstractmethod
    def verify(self) -> dict[str, Any]:
        """Return the independent verifier outcome and evidence."""

    @abstractmethod
    def close(self) -> None:
        """Release simulator resources."""

    def observe(self) -> dict[str, Any]:
        return dict(self._last_observation)

    def expected_outcome(self) -> str:
        return "success"

    def _new_trajectory(
        self, *, task_id: str, task_family: str, robot: str, seed: int, scenario_config: dict[str, Any], objective: str
    ) -> ToolRLTrajectory:
        identifier = hashlib.sha256(f"{self.environment}:{task_id}:{seed}:{self._turn_index}".encode()).hexdigest()[:12]
        self.trajectory = ToolRLTrajectory(
            episode_id=f"{self.environment}_{task_id}_{seed}_{identifier}",
            task_id=task_id,
            task_family=task_family,
            environment=self.environment,
            robot=robot,
            seed=int(seed),
            scenario_config=scenario_config,
            resource_limits=self.limits.to_dict(),
            metadata={"objective": objective},
        )
        return self.trajectory

    def _result_ok(self, result: dict[str, Any]) -> bool:
        if not isinstance(result, dict) or not result.get("ok"):
            return False
        data = result.get("data") if isinstance(result.get("data"), dict) else {}
        for key in ("ok", "reached", "held", "converged"):
            if data.get(key) is False:
                return False
        return True

    def _trace_so_far(self) -> list[dict[str, Any]]:
        trace: list[dict[str, Any]] = []
        if not self.trajectory:
            return trace
        for turn in self.trajectory.turns:
            calls = turn.get("tool_calls") or []
            results = turn.get("results") or []
            for index, call in enumerate(calls):
                result = results[index] if index < len(results) else {}
                trace.append(
                    {
                        "turn": turn.get("turn_index"),
                        "name": call.get("name"),
                        "arguments": call.get("arguments") or {},
                        "ok": self._result_ok(result),
                        "result": result,
                    }
                )
        return trace

    def compute_reward(self, verification: dict[str, Any] | None = None, final_text: str = "") -> dict[str, Any]:
        ver = verification if verification is not None else self.verify()
        inner = ver.get("verification") if isinstance(ver.get("verification"), dict) else ver
        outcome = str(ver.get("outcome") or inner.get("outcome") or "failure")
        verification_view = {
            "outcome": outcome,
            "success": bool(ver.get("success")) or outcome == "success",
            "checks": inner.get("checks") or [],
            "verification": inner,
        }
        return compute_tool_reward(
            verification=verification_view,
            task_family=self.trajectory.task_family if self.trajectory else "",
            expected_outcome=self.expected_outcome(),
            telemetry=ver.get("telemetry") if isinstance(ver.get("telemetry"), dict) else None,
            tool_trace=self._trace_so_far(),
            final_text=final_text,
            progress=float(ver.get("progress") or 0.0),
            weights=self.reward_weights,
        )

    def finalize(
        self, *, final_text: str = "", save_path: str | Path | None = None, metadata: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        if self.trajectory is None:
            raise AdapterError("not_reset", "Call reset() before finalize().")
        verification = self.verify()
        reward = self.compute_reward(verification, final_text)
        record = self.trajectory.finish(
            verification=verification,
            reward=reward,
            final_text=final_text,
            metadata={**self.metadata, **(metadata or {})},
        )
        if save_path is not None:
            save_tool_trajectory(record, save_path)
        return record

    def run_episode(
        self,
        policy: Callable[[dict[str, Any]], dict[str, Any]],
        *,
        seed: int,
        max_turns: int | None = None,
        save_path: str | Path | None = None,
        **reset_options: Any,
    ) -> dict[str, Any]:
        """Play one episode with a policy function (used by evaluation and future RL rollouts)."""
        observation = self.reset(seed=seed, **reset_options)
        limit = int(max_turns if max_turns is not None else self.limits.max_turns)
        final_text = ""
        for _ in range(max(1, limit)):
            decision = policy(observation) or {}
            text = str(decision.get("text") or decision.get("assistant_text") or "")
            calls = list(decision.get("tool_calls") or [])
            if calls and len(calls) > self.limits.max_tool_calls_per_turn:
                calls = calls[: self.limits.max_tool_calls_per_turn]
            if not calls:
                final_text = text
                break
            answer = self.step(calls, assistant_text=text)
            results = answer.get("results") or []
            final_text = text
            observation = {
                "task_id": observation.get("task_id"),
                "objective": observation.get("objective"),
                "tools": observation.get("tools"),
                "messages": [
                    *observation.get("messages", []),
                    {"role": "assistant", "content": text, "tool_calls": calls},
                ],
                "results": results,
                "turn_index": answer.get("turn_index", 0),
            }
        return self.finalize(final_text=final_text, save_path=save_path)


class SimulationToolAdapter(ToolEnvironmentAdapter):
    """Adapter for our simulation tasks (targeted, varied, custom and Menagerie robot scenes)."""

    environment = "simulation"

    def __init__(
        self,
        task_id: str,
        *,
        robot_model: str = "rebot_b601_rs",
        data_dir: str | Path | None = None,
        render_width: int = 320,
        render_height: int = 240,
        sam: Any = None,
        limits: RolloutLimits | None = None,
        reward_weights: RewardWeights | dict[str, float] | None = None,
        env: Any = None,
        variation_store: Any = None,
        allow_test_provider: bool = False,
    ):
        super().__init__(limits=limits, reward_weights=reward_weights)
        self.task_id = str(task_id)
        self.allow_test_provider = bool(allow_test_provider)
        env_provider = getattr(env, "sam", None) if env is not None and hasattr(env, "sam") else None
        bad_env_provider = env is not None and hasattr(env, "sam") and not is_sam31_provider(env_provider)
        bad_sam = env is None and not is_sam31_provider(sam)
        if (bad_sam or bad_env_provider) and not self.allow_test_provider:
            raise AdapterError(
                "perception_requires_sam31",
                "Training/evaluation tool adapters require an actual SAM 3.1 provider; the colour "
                "fallback or a non-SAM provider is test-only. Pass a SAM 3.1 provider, or "
                "allow_test_provider=True explicitly for tests.",
            )
        if env is None:
            from ..training.tool_env import ToolTaskEnvironment

            env = ToolTaskEnvironment(
                task_id,
                robot_model,
                data_dir=data_dir,
                render_width=render_width if limits is None else limits.render_width,
                render_height=render_height if limits is None else limits.render_height,
                sam=sam,
                variation_store=variation_store,
                allow_test_provider=self.allow_test_provider,
            )
        self.env = env
        self.robot_model = str(robot_model)

    @property
    def metadata(self) -> dict[str, Any]:
        return {**super().metadata, "task_id": self.task_id, "robot_model": self.robot_model}

    def expected_outcome(self) -> str:
        return str((getattr(self.env, "task", {}) or {}).get("outcome") or "success")

    def reset(self, seed: int, **options: Any) -> dict[str, Any]:
        task_id = str(options.pop("task_id", self.task_id))
        reset_info = self.env.reset(task_id=task_id, seed=int(seed), **options)
        self._turn_index = int(reset_info.get("turn_index", 0))
        family = str((getattr(self.env, "task", {}) or {}).get("family") or task_id.split("_", 1)[0])
        objective = str(reset_info.get("objective") or "")
        observation = {
            "task_id": task_id,
            "task_family": family,
            "robot_model": self.robot_model,
            "objective": objective,
            "language": reset_info.get("language"),
            "variant_id": reset_info.get("variant_id"),
            "messages": reset_info.get("messages") or [],
            "tools": reset_info.get("tools") or [],
            "turn_index": self._turn_index,
        }
        self._last_observation = observation
        self._new_trajectory(
            task_id=task_id,
            task_family=family,
            robot=self.robot_model,
            seed=int(seed),
            scenario_config={
                "variant_id": reset_info.get("variant_id"),
                "language": reset_info.get("language"),
                "objective": objective,
                "render_width": getattr(self.env, "render_width", self.limits.render_width),
                "render_height": getattr(self.env, "render_height", self.limits.render_height),
            },
            objective=objective,
        )
        self.trajectory.record_observation(observation)
        return observation

    def step(
        self, tool_calls: list[dict[str, Any]], assistant_text: str = "", metadata: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        out = self.env.step(tool_calls, assistant_text=assistant_text, metadata=metadata or {})
        self._turn_index = int(out.get("turn_index", self._turn_index + 1))
        results = out.get("results") or []
        if self.trajectory is not None:
            self.trajectory.record_turn(
                turn_index=self._turn_index,
                assistant_text=assistant_text,
                tool_calls=[
                    {"name": c.get("name"), "arguments": c.get("arguments") or {}, "id": c.get("id")}
                    for c in tool_calls
                ],
                results=results,
            )
        self._last_observation = {**self._last_observation, "turn_index": self._turn_index, "results": results}
        return {"results": results, "turn_index": self._turn_index, "status": out.get("status")}

    def verify(self) -> dict[str, Any]:
        return self.env.verify()

    def close(self) -> None:
        try:
            self.env.close()
        except Exception:
            pass


class BenchmarkToolAdapter(ToolEnvironmentAdapter):
    """Adapter for LeRobot benchmarks (Meta-World, RoboCasa) exposing the same tools."""

    environment = "benchmark"

    def __init__(
        self,
        benchmark: str,
        *,
        data_dir: str | Path | None = None,
        sam: Any = None,
        env: Any = None,
        env_factory: Callable[[], Any] | None = None,
        limits: RolloutLimits | None = None,
        reward_weights: RewardWeights | dict[str, float] | None = None,
        benchmark_python: str = "",
        second_camera: bool = False,
    ):
        super().__init__(limits=limits, reward_weights=reward_weights)
        self.benchmark = str(benchmark)
        self.environment = str(benchmark)
        self._env_factory = env_factory
        self.env = env
        self.data_dir = data_dir
        self.sam = sam
        self.benchmark_python = benchmark_python
        self.second_camera = second_camera
        self.current_task = ""

    def _make_env(self) -> Any:
        if self.env is not None:
            return self.env
        if self._env_factory is not None:
            self.env = self._env_factory()
            return self.env
        if self.benchmark == "metaworld":
            from ..benchmarks.metaworld_tools import MetaWorldToolEnvironment

            self.env = MetaWorldToolEnvironment(
                self.data_dir or "runtime/rl/benchmark_env", sam=self.sam, second_camera=self.second_camera
            )
        elif self.benchmark == "robocasa":
            from ..benchmarks.robocasa_tools import RoboCasaToolEnvironment

            self.env = RoboCasaToolEnvironment(
                self.data_dir or "runtime/rl/benchmark_env", sam=self.sam, python=self.benchmark_python
            )
        else:
            raise AdapterError("unknown_benchmark", f"Unknown benchmark {self.benchmark!r}")
        return self.env

    def reset(self, seed: int, **options: Any) -> dict[str, Any]:
        task_id = str(options.pop("task_id", options.pop("task", "")))
        if not task_id:
            raise AdapterError("missing_task", "Benchmark reset needs a task/task_id.")
        env = self._make_env()
        info = env.reset(task_id=task_id, seed=int(seed), **options)
        self.current_task = task_id
        self._turn_index = 0
        observation = {
            "task_id": task_id,
            "task_family": self.benchmark,
            "objective": info.get("objective")
            or (getattr(env, "episode", None).instruction if getattr(env, "episode", None) else ""),
            "messages": info.get("messages") or [],
            "tools": info.get("tools") or [],
            "turn_index": 0,
        }
        self._last_observation = observation
        self._new_trajectory(
            task_id=task_id,
            task_family=self.benchmark,
            robot="benchmark_arm",
            seed=int(seed),
            scenario_config={"benchmark": self.benchmark, "task": task_id},
            objective=observation["objective"],
        )
        self.trajectory.record_observation(observation)
        return observation

    def step(
        self, tool_calls: list[dict[str, Any]], assistant_text: str = "", metadata: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        out = self.env.step(tool_calls, assistant_text=assistant_text, metadata=metadata or {})
        self._turn_index += 1
        results = out.get("results") or []
        if self.trajectory is not None:
            self.trajectory.record_turn(
                turn_index=self._turn_index,
                assistant_text=assistant_text,
                tool_calls=[{"name": c.get("name"), "arguments": c.get("arguments") or {}} for c in tool_calls],
                results=results,
            )
        self._last_observation = {**self._last_observation, "turn_index": self._turn_index, "results": results}
        return {"results": results, "turn_index": self._turn_index}

    def verify(self) -> dict[str, Any]:
        out = self.env.verify()
        # Benchmark verification returns success/outcome; normalise to the tool adapter shape.
        if isinstance(out, dict) and "verification" not in out:
            success = bool(out.get("success") or out.get("outcome") == "success")
            return {
                "outcome": "success" if success else "failure",
                "success": success,
                "verification": {"outcome": "success" if success else "failure", "checks": out.get("checks") or []},
                **out,
            }
        return out

    def close(self) -> None:
        if self.env is not None:
            try:
                self.env.close()
            except Exception:
                pass


def make_tool_adapter(
    spec: dict[str, Any], *, sam: Any = None, env: Any = None, **kwargs: Any
) -> ToolEnvironmentAdapter:
    """Build an adapter from configuration. ``spec`` carries environment, tasks and robot."""
    environment = str(spec.get("environment") or spec.get("kind") or "targeted")
    limits_values = spec.get("limits") or {}
    limits = RolloutLimits(
        max_turns=int(spec.get("max_turns", limits_values.get("max_turns", 30))),
        max_tool_calls_per_turn=int(
            spec.get("max_tool_calls_per_turn", limits_values.get("max_tool_calls_per_turn", 4))
        ),
        max_episodes=int(spec.get("max_episodes", limits_values.get("max_episodes", 20))),
        max_concurrent_envs=int(spec.get("max_concurrent_envs", limits_values.get("max_concurrent_envs", 1))),
        render_width=int(spec.get("render_width", limits_values.get("render_width", 320))),
        render_height=int(spec.get("render_height", limits_values.get("render_height", 240))),
        max_memory_mb=int(spec.get("max_memory_mb", limits_values.get("max_memory_mb", 4096))),
        allow_training_rollouts=bool(
            spec.get("allow_training_rollouts", limits_values.get("allow_training_rollouts", False))
        ),
    )
    weights = spec.get("reward_weights") or None
    if environment in ("metaworld", "robocasa"):
        return BenchmarkToolAdapter(
            environment,
            data_dir=spec.get("data_dir"),
            sam=sam,
            env=env,
            env_factory=spec.get("env_factory"),
            limits=limits,
            reward_weights=weights,
            benchmark_python=str(spec.get("benchmark_python") or ""),
            second_camera=bool(spec.get("second_camera", False)),
        )
    if environment in ("simulation", "targeted", "varied", "custom", "menagerie"):
        task_id = str(spec.get("task_id") or spec.get("task") or (spec.get("tasks") or ["pick_place"])[0])
        return SimulationToolAdapter(
            task_id,
            robot_model=str(spec.get("robot_model") or "rebot_b601_rs"),
            data_dir=spec.get("data_dir"),
            render_width=limits.render_width,
            render_height=limits.render_height,
            sam=sam,
            limits=limits,
            reward_weights=weights,
            env=env,
            variation_store=spec.get("variation_store"),
            allow_test_provider=bool(spec.get("allow_test_provider", False)),
        )
    raise AdapterError("unknown_environment", f"Unknown tool RL environment {environment!r}")


def ensure_rollouts_allowed(adapter: ToolEnvironmentAdapter) -> None:
    """Guard for future Stage-3 rollout collection; RL remains disabled until explicitly enabled."""
    if not adapter.limits.allow_training_rollouts:
        raise AdapterError(
            "rl_rollouts_disabled",
            "RL rollout collection is prepared but disabled. Set limits.allow_training_rollouts=True in a future Stage-3 run.",
        )


def evaluate_adapter(
    adapter: ToolEnvironmentAdapter,
    policy: Callable[[dict[str, Any]], dict[str, Any]],
    *,
    episodes: int,
    seed_base: int = 10_000,
    task_id: str | None = None,
) -> dict[str, Any]:
    """Play a small deterministic evaluation set with a policy, without training."""
    results = []
    for index in range(max(1, min(int(episodes), adapter.limits.max_episodes))):
        options = {"task_id": task_id} if task_id else {}
        record = adapter.run_episode(policy, seed=episode_seed(seed_base, index), **options)
        results.append(
            {
                "episode_id": record["episode_id"],
                "seed": record["seed"],
                "success": bool((record.get("verification") or {}).get("success")),
                "reward": (record.get("reward") or {}).get("total", 0.0),
                "turns": len(record.get("turns") or []),
            }
        )
    total = len(results)
    return {
        "episodes": total,
        "success_rate": round(sum(1 for r in results if r["success"]) / max(1, total), 4),
        "mean_reward": round(sum(float(r["reward"]) for r in results) / max(1, total), 4),
        "mean_turns": round(sum(int(r["turns"]) for r in results) / max(1, total), 2),
        "per_episode": results,
    }
