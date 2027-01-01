"""Invariant episode framing shared by every adapter target.

Subclasses supply only what is genuinely different — how to reset their
world, how to execute one turn, how to verify, how to close. Everything else
(episode identity, raw recording, turn limits, an optional policy loop,
independent verification and finalisation to a :class:`RawEpisode`) is the
same for simulations, LeRobot benchmarks, real robots and RL environments,
so a recording made through one target replays through any other.
"""

from __future__ import annotations

import abc
import inspect
from pathlib import Path
from typing import Any

from .contracts import (
    HarnessContractError,
    Observation,
    RawAction,
    RawEpisode,
    ToolCall,
    Verification,
    as_policy,
    new_episode_id,
)


def _accepts_assistant_text(fn: Any) -> bool:
    try:
        return "assistant_text" in inspect.signature(fn).parameters
    except (TypeError, ValueError):  # pragma: no cover - exotic callables
        return False


class BaseEpisodeAdapter(abc.ABC):
    """Template for thin adapters over the invariant harness episode contract."""

    environment: str = "base"

    def __init__(
        self,
        *,
        environment: str | None = None,
        task_id: str = "",
        objective: str = "",
        robot_id: str = "",
        max_turns: int = 30,
    ):
        if environment:
            self.environment = environment
        self.task_id = str(task_id)
        self.objective = str(objective)
        self.robot_id = str(robot_id)
        self.max_turns = max(1, int(max_turns))
        self._episode: RawEpisode | None = None
        self._observation: Observation | None = None
        self._turn_index = 0
        self._last_info: dict[str, Any] = {}

    # -- adapter-supplied pieces ------------------------------------------- #

    @abc.abstractmethod
    def _reset(self, seed: int | None, **options: Any) -> Observation:
        """Reset the underlying world and return the first observation."""

    def _execute_tool_calls(self, calls: list[ToolCall], *, assistant_text: str = "") -> list[dict[str, Any]]:
        """Execute tool calls through the production registry (tool flavour)."""
        raise HarnessContractError(
            "tool_calls_unsupported",
            f"{type(self).__name__} does not execute tool calls; use step_action() (mode='actions').",
        )

    def _execute_action(self, action: Any) -> dict[str, Any]:
        """Execute one numeric environment action (RL flavour)."""
        raise HarnessContractError(
            "unsupported_action_mode",
            f"{type(self).__name__} does not execute numeric actions; use step_tool_calls().",
        )

    @abc.abstractmethod
    def _verify(self) -> Verification | dict[str, Any]:
        """Independent verification from the final physical/env state."""

    def _close(self) -> None:
        """Release underlying resources (default: nothing to release)."""

    def _refresh_observation(self) -> Observation | None:
        """Re-observe after a turn; ``None`` keeps the previous observation."""
        return None

    # -- invariant episode framing ------------------------------------------ #

    @property
    def episode(self) -> RawEpisode | None:
        return self._episode

    def reset(self, seed: int | None = None, **options: Any) -> Observation:
        """Start a new raw episode and reset the underlying world."""
        self._last_info = {}
        self._turn_index = 0
        observation = self._reset(seed, **options)
        if not isinstance(observation, Observation):
            raise HarnessContractError("invalid_observation", "_reset() must return an Observation.", {})
        if observation.task_id:
            self.task_id = self.task_id or observation.task_id
        if observation.objective:
            self.objective = self.objective or observation.objective
        self._observation = observation
        self._episode = RawEpisode(
            episode_id=new_episode_id(self.environment, self.task_id, seed),
            task_id=self.task_id,
            objective=self.objective,
            robot_id=self.robot_id,
            environment=self.environment,
            seed=seed,
            metadata={"adapter": type(self).__name__},
        )
        return observation

    def observe(self) -> Observation:
        if self._observation is None:
            raise HarnessContractError("not_reset", "Call reset() before observe().")
        return self._observation

    def _require_episode(self) -> RawEpisode:
        if self._episode is None:
            raise HarnessContractError("not_reset", "Call reset() before stepping.")
        return self._episode

    def _after_turn(self) -> Observation:
        fresh = self._refresh_observation()
        if fresh is not None:
            self._observation = fresh
        assert self._observation is not None
        self._observation.step_index = self._turn_index
        return self._observation

    def step_tool_calls(self, calls: list[ToolCall | dict[str, Any]], *, assistant_text: str = "") -> dict[str, Any]:
        """Execute one turn of tool calls, recording each call raw."""
        episode = self._require_episode()
        normalised = [c if isinstance(c, ToolCall) else ToolCall.from_dict(c) for c in calls]
        before = self.observe()
        results = self._execute_tool_calls(normalised, assistant_text=assistant_text)
        for call, result in zip(normalised, results, strict=False):
            episode.add_step(
                RawAction.from_tool_call(call),
                result=result if isinstance(result, dict) else {"result": result},
                observation=before,
                turn_index=self._turn_index,
                text=assistant_text,
            )
        self._turn_index += 1
        observation = self._after_turn()
        return {"results": results, "turn_index": self._turn_index, "observation": observation.to_dict()}

    def step_action(self, action: Any) -> dict[str, Any]:
        """Execute one numeric action, recording it raw (RL flavour)."""
        episode = self._require_episode()
        before = self.observe()
        result = self._execute_action(action)
        episode.add_step(
            RawAction.from_value(action),
            result=result if isinstance(result, dict) else {"result": result},
            observation=before,
            turn_index=self._turn_index,
        )
        self._turn_index += 1
        observation = self._after_turn()
        return {"result": result, "turn_index": self._turn_index, "observation": observation.to_dict()}

    def execute_via_registry(self, registry: Any, ctx: Any, calls: list[ToolCall]) -> list[dict[str, Any]]:
        """Run calls through the one production ``ToolRegistry.execute`` path."""
        return [registry.execute(call.name, dict(call.arguments), ctx).to_dict() for call in calls]

    def verify(self) -> Verification:
        """Run the independent verifier and attach it to the raw episode."""
        outcome = self._verify()
        verification = outcome if isinstance(outcome, Verification) else Verification.from_dict(outcome)
        if self._episode is not None:
            self._episode.verification = verification
        return verification

    def finalize(self, *, final_text: str = "", save_path: str | Path | None = None) -> RawEpisode:
        """Verify (if not already finalised) and return the raw episode."""
        episode = self._require_episode()
        if episode.verification is None:
            self.verify()
        if final_text:
            episode.final_text = final_text
        if save_path is not None:
            episode.to_json_file(save_path)
        return episode

    def run_episode(
        self,
        policy: Any = None,
        *,
        seed: int | None = None,
        max_turns: int | None = None,
        mode: str = "tools",
        save_path: str | Path | None = None,
        **reset_options: Any,
    ) -> RawEpisode:
        """Play one episode end to end and return its raw recording.

        ``policy`` is optional: ``None`` records a reset + verification only
        (human/UI-driven episodes are recorded by calling :meth:`step_tool_calls`
        directly). ``mode='actions'`` drives numeric environments where the
        policy returns one action per turn instead of tool calls.
        """
        if mode not in ("tools", "actions"):
            raise HarnessContractError("invalid_mode", f"mode must be 'tools' or 'actions', got {mode!r}.")
        observation = self.reset(seed=seed, **reset_options)
        act = as_policy(policy)
        limit = int(max_turns if max_turns is not None else self.max_turns)
        final_text = ""
        if act is not None:
            for _ in range(max(1, limit)):
                decision = act(observation)
                if decision is None or decision == [] or decision == "":
                    break
                if mode == "actions":
                    answer = self.step_action(decision)
                    self._last_info = dict(answer.get("result") or {})
                    if self._last_info.get("done") or self._last_info.get("terminated"):
                        break
                else:
                    calls = decision if isinstance(decision, list) else [decision]
                    answer = self.step_tool_calls(calls)  # type: ignore[arg-type]
                observation = self.observe()
        return self.finalize(final_text=final_text, save_path=save_path)

    def close(self) -> None:
        self._close()

    # -- helpers for thin adapters wrapping existing envs -------------------- #

    @staticmethod
    def call_step(
        env: Any, calls: list[dict[str, Any]], *, assistant_text: str = "", metadata: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        """Call an existing env's ``step`` with only the arguments it accepts."""
        step = getattr(env, "step")
        kwargs: dict[str, Any] = {}
        if _accepts_assistant_text(step):
            kwargs["assistant_text"] = assistant_text
        try:
            params = dict(inspect.signature(step).parameters)
        except (TypeError, ValueError):  # pragma: no cover
            params = {}
        if "metadata" in params:
            kwargs["metadata"] = metadata or {}
        out = step(calls, **kwargs)
        if isinstance(out, dict):
            return list(out.get("results") or [])
        if isinstance(out, list):
            return out
        return [out] if out is not None else []  # pragma: no cover
