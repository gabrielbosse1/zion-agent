"""Simulation adapter: the native MuJoCo workcell behind the harness contract.

Wraps the existing production environments — :class:`zion_agent.training.tool_env.ToolTaskEnvironment`
(TASKS_V2 / varied / targeted scenes through the real ``HarnessApp``) and, by the
same duck-typed protocol, ``rl.tool_adapter.SimulationToolAdapter`` — without
changing how either executes: every turn still goes through the production
``POVSession -> ToolRegistry`` path owned by those classes. This adapter only
translates their dict observations/verifications into harness contracts and
records the raw episode.
"""

from __future__ import annotations

from typing import Any

from ..contracts import HarnessContractError, Observation, ToolCall, Verification, require_execution_ik
from ..episode import BaseEpisodeAdapter


class SimulationEpisodeAdapter(BaseEpisodeAdapter):
    """Thin harness adapter over a native-simulation tool environment."""

    environment = "simulation"

    def __init__(
        self,
        env: Any = None,
        *,
        task_id: str = "",
        robot: Any = None,
        environment: str | None = None,
        max_turns: int = 30,
    ):
        if env is None:
            raise HarnessContractError(
                "env_required",
                "SimulationEpisodeAdapter needs an existing tool environment; "
                "build one with SimulationEpisodeAdapter.from_tool_task(...).",
            )
        super().__init__(
            environment=environment or "simulation",
            task_id=task_id or str(getattr(env, "task_id", "") or ""),
            robot_id=str(getattr(robot, "robot_id", "") or getattr(env, "robot_model", "") or ""),
            max_turns=max_turns,
        )
        self.env = env
        self.robot = robot
        if robot is not None:
            # IK is required of robot execution adapters (the sim robot has it).
            require_execution_ik(robot)

    @classmethod
    def from_tool_task(
        cls,
        task_id: str,
        *,
        robot_model: str = "rebot_b601_rs",
        sam: Any = None,
        allow_test_provider: bool = False,
        **kwargs: Any,
    ) -> "SimulationEpisodeAdapter":
        """Build the production ``ToolTaskEnvironment`` for a TASKS_V2 task."""
        from ...training.tool_env import ToolTaskEnvironment

        env = ToolTaskEnvironment(
            task_id,
            robot_model,
            sam=sam,
            allow_test_provider=allow_test_provider,
        )
        return cls(env, task_id=task_id, **kwargs)

    def _reset(self, seed: int | None, **options: Any) -> Observation:
        raw = self.env.reset(seed=seed, **options)
        if not isinstance(raw, dict):  # pragma: no cover - defensive
            raise HarnessContractError("invalid_observation", "Simulation env reset() must return a dict.")
        extra = {k: raw[k] for k in ("session_id", "seeds", "variant_id") if k in raw}
        return Observation(
            task_id=str(raw.get("task_id") or self.task_id),
            objective=str(raw.get("objective") or self.objective),
            extra=extra,
        )

    def _execute_tool_calls(self, calls: list[ToolCall], *, assistant_text: str = "") -> list[dict[str, Any]]:
        return self.call_step(self.env, [c.to_dict() for c in calls], assistant_text=assistant_text)

    def _verify(self) -> Verification:
        return Verification.from_dict(self.env.verify())

    def _close(self) -> None:
        close = getattr(self.env, "close", None)
        if callable(close):
            close()
