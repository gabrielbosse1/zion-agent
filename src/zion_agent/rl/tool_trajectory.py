"""Serializable episode trajectories for future tool-policy RL.

A trajectory records the public observation/tool exchanges, authorized tool calls, results,
independent verification, objective reward components and metadata needed to reproduce the
episode (environment, robot, task, seed, configuration).  Privileged simulator state is kept
only in the verification/reward block, never in the model-facing observation block.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..rng import generator

TRAJECTORY_SCHEMA = "zion_agent.rl_tool_trajectory.v1"
TRAJECTORY_SPEC_VERSION = "1.0.0"


def episode_seed(base_seed: int, index: int, stream: str = "rl_episode") -> int:
    """Deterministic seed derived through :mod:`zion_agent.rng` (never np.random.seed)."""
    return int(generator(int(base_seed), stream, int(index)).integers(0, 2**31 - 1))


@dataclass
class ToolRLTrajectory:
    episode_id: str
    task_id: str
    task_family: str = ""
    environment: str = ""
    robot: str = ""
    seed: int = 0
    scenario_config: dict[str, Any] = field(default_factory=dict)
    resource_limits: dict[str, Any] = field(default_factory=dict)
    observations: list[dict[str, Any]] = field(default_factory=list)
    turns: list[dict[str, Any]] = field(default_factory=list)
    verification: dict[str, Any] = field(default_factory=dict)
    reward: dict[str, Any] = field(default_factory=dict)
    final_text: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    created: float = field(default_factory=time.time)

    def record_observation(self, observation: dict[str, Any]) -> None:
        self.observations.append(json.loads(json.dumps(observation, default=str)))

    def record_turn(
        self,
        *,
        turn_index: int,
        assistant_text: str,
        tool_calls: list[dict[str, Any]],
        results: list[dict[str, Any]],
    ) -> None:
        self.turns.append(
            {
                "turn_index": int(turn_index),
                "assistant_text": str(assistant_text or ""),
                "tool_calls": json.loads(json.dumps(tool_calls, default=str)),
                "results": json.loads(json.dumps(results, default=str)),
            }
        )

    def finish(
        self,
        *,
        verification: dict[str, Any],
        reward: dict[str, Any],
        final_text: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self.verification = json.loads(json.dumps(verification or {}, default=str))
        self.reward = json.loads(json.dumps(reward or {}, default=str))
        self.final_text = str(final_text or "")
        if metadata:
            self.metadata.update(json.loads(json.dumps(metadata, default=str)))
        return self.to_dict()

    def to_dict(self) -> dict[str, Any]:
        record = {
            "schema": TRAJECTORY_SCHEMA,
            "spec_version": TRAJECTORY_SPEC_VERSION,
            "episode_id": self.episode_id,
            "task_id": self.task_id,
            "task_family": self.task_family,
            "environment": self.environment,
            "robot": self.robot,
            "seed": int(self.seed),
            "scenario_config": self.scenario_config,
            "resource_limits": self.resource_limits,
            "observations": self.observations,
            "turns": self.turns,
            "verification": self.verification,
            "reward": self.reward,
            "final_text": self.final_text,
            "metadata": self.metadata,
            "created": self.created,
        }
        record["digest"] = trajectory_digest(record)
        return record


def trajectory_digest(record: dict[str, Any]) -> str:
    payload = {k: v for k, v in record.items() if k != "digest"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def validate_tool_trajectory(record: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if not isinstance(record, dict):
        return ["not_a_mapping"]
    if record.get("schema") != TRAJECTORY_SCHEMA:
        errors.append("invalid_schema")
    for key in ("episode_id", "task_id", "environment", "robot"):
        if not str(record.get(key) or "").strip():
            errors.append(f"missing_{key}")
    if not isinstance(record.get("seed"), int):
        errors.append("invalid_seed")
    if not isinstance(record.get("observations"), list) or not record.get("observations"):
        errors.append("missing_observations")
    if not isinstance(record.get("turns"), list):
        errors.append("invalid_turns")
    if not isinstance(record.get("verification"), dict):
        errors.append("invalid_verification")
    if not isinstance(record.get("reward"), dict) or "total" not in (record.get("reward") or {}):
        errors.append("invalid_reward")
    if record.get("digest") and record["digest"] != trajectory_digest(record):
        errors.append("digest_mismatch")
    return errors


def save_tool_trajectory(record: dict[str, Any], path: str | Path) -> Path:
    errors = validate_tool_trajectory(record)
    if errors:
        raise ValueError(f"invalid RL trajectory: {errors}")
    file = Path(path)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(
        json.dumps(record, indent=1, ensure_ascii=False, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    return file


def load_tool_trajectory(path: str | Path) -> dict[str, Any]:
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    errors = validate_tool_trajectory(record)
    if errors:
        raise ValueError(f"invalid RL trajectory {path}: {errors}")
    return record
