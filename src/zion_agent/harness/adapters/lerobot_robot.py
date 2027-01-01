"""Real-robot adapter: LeRobot-driven arms behind the harness contract.

Real arms already reach the tools through ``robots.lerobot_adapter.LeRobotAdapter``
(worker process, :mod:`zion_agent.lerobot_bridge`) and ``robots.rebot_b601`` —
both ``RobotInterface`` adapters with IK. This thin adapter adds only episode
framing: reset captures robot state + whatever cameras exist, turns execute
through the app's one ``call_tool``/registry path, and verification is supplied
by the caller (an independent verifier is mandatory in spirit: without one the
outcome is honestly reported as ``unverified``, never as success).
"""

from __future__ import annotations

from typing import Any

from ..contracts import (
    HarnessContractError,
    Observation,
    ToolCall,
    Verification,
    cameras_from_manager,
    require_execution_ik,
)
from ..episode import BaseEpisodeAdapter


def _robot_state_dict(robot: Any) -> dict[str, Any] | None:
    get_state = getattr(robot, "get_state", None)
    if not callable(get_state):
        return None
    try:
        state = get_state()
    except Exception:  # an episode must still be framable when state reads fail
        return None
    to_dict = getattr(state, "to_dict", None)
    return to_dict() if callable(to_dict) else None


class LeRobotRobotEpisodeAdapter(BaseEpisodeAdapter):
    """Harness episode framing over a real (LeRobot/B601) robot via the app."""

    environment = "lerobot_robot"

    def __init__(
        self,
        *,
        app: Any = None,
        robot: Any = None,
        verifier: Any = None,
        registry: Any = None,
        ctx: Any = None,
        task_id: str = "",
        objective: str = "",
        environment: str | None = None,
        max_turns: int = 30,
    ):
        if app is None and registry is None:
            raise HarnessContractError(
                "app_required",
                "LeRobotRobotEpisodeAdapter needs an app (call_tool path) or a ToolRegistry.",
            )
        resolved_robot = robot
        if resolved_robot is None and app is not None:
            get_robot = getattr(app, "get_robot", None)
            if callable(get_robot):
                try:
                    resolved_robot = get_robot()
                except Exception:
                    resolved_robot = getattr(app, "robot", None)
        if resolved_robot is not None:
            # Real-robot execution requires IK (LeRobot/B601 adapters provide it
            # via ChainCartesianMixin); fail fast instead of mid-episode.
            require_execution_ik(resolved_robot)
        super().__init__(
            environment=environment or "lerobot_robot",
            task_id=task_id,
            objective=objective,
            robot_id=str(getattr(resolved_robot, "robot_id", "") or ""),
            max_turns=max_turns,
        )
        self.app = app
        self.robot = resolved_robot
        self.verifier = verifier
        self.registry = registry
        self.ctx = ctx

    @classmethod
    def from_app(cls, app: Any, *, verifier: Any = None, **kwargs: Any) -> "LeRobotRobotEpisodeAdapter":
        return cls(app=app, verifier=verifier, **kwargs)

    def _cameras(self) -> dict[str, Any]:
        manager = getattr(self.app, "cameras", None) if self.app is not None else None
        return {view.name: view for view in cameras_from_manager(manager)}

    def _reset(self, seed: int | None, **options: Any) -> Observation:
        return Observation(
            task_id=self.task_id,
            objective=self.objective,
            robot_state=_robot_state_dict(self.robot),
            cameras=self._cameras(),
            extra={"seed": seed, **options} if seed is not None or options else {},
        )

    def _refresh_observation(self) -> Observation:
        return Observation(
            task_id=self.task_id,
            objective=self.objective,
            robot_state=_robot_state_dict(self.robot),
            cameras=self._cameras(),
        )

    def _execute_tool_calls(self, calls: list[ToolCall], *, assistant_text: str = "") -> list[dict[str, Any]]:
        if self.app is not None and callable(getattr(self.app, "call_tool", None)):
            return [self.app.call_tool(call.name, dict(call.arguments)).to_dict() for call in calls]
        if self.registry is not None:
            return self.execute_via_registry(self.registry, self.ctx, calls)
        raise HarnessContractError("no_execution_path", "Neither an app call_tool nor a registry was supplied.")

    def _verify(self) -> Verification:
        verifier = self.verifier
        if verifier is None:
            return Verification(
                outcome="unverified",
                success=False,
                evidence={"reason": "no independent verifier supplied to LeRobotRobotEpisodeAdapter"},
            )
        verify = getattr(verifier, "verify", None)
        outcome = verify() if callable(verify) else verifier(self.observe())
        return outcome if isinstance(outcome, Verification) else Verification.from_dict(outcome)

    def _close(self) -> None:
        # The app owns the robot/camera lifecycles; an episode never disconnects them.
        return None
