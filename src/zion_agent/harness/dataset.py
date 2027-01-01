"""Dataset decoupling: raw recordings in, versioned tool-call views out.

Raw recordings (this module's :class:`~zion_agent.harness.contracts.RawEpisode`)
store observations' metadata, the actions/IK targets taken, robot/task
identifiers and seeds — never the current tool names as an authority. The
versioned :class:`~zion_agent.harness.contracts.ToolView` projection is applied
at replay/training time, so renaming a tool or an argument rewrites no dataset
and re-records no episode.

Converters here read the two recording shapes the repository already has:

* ``trajectories/<task>.json`` (``zion_agent.tool_trajectory.v1``): exact turns of
  tool calls, seeds and provenance; images/results are rebuilt by replay.
* ``zion_agent.rl_tool_trajectory.v1`` records from
  :mod:`zion_agent.rl.tool_trajectory`: turns of tool calls + results, reward
  and verification.

Both convert losslessly (every recorded call, including refused ones, becomes a
raw step); :func:`trajectory_dict_from_raw_episode` projects back to the
trajectory shape for the existing replay pipeline.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .contracts import HarnessContractError, RawAction, RawEpisode, ToolCall, ToolView, Verification

TRAJECTORY_SCHEMA = "zion_agent.tool_trajectory.v1"
TOOL_RL_TRAJECTORY_SCHEMA = "zion_agent.rl_tool_trajectory.v1"


def raw_episode_from_trajectory_dict(record: dict[str, Any]) -> RawEpisode:
    """Convert one ``trajectories/*.json`` record to a raw episode (lossless)."""
    if not isinstance(record, dict):
        raise HarnessContractError("invalid_record", "Trajectory record must be a JSON object.")
    provenance: dict[str, Any] = dict(record["provenance"]) if isinstance(record.get("provenance"), dict) else {}
    seeds: dict[str, Any] = dict(record["seeds"]) if isinstance(record.get("seeds"), dict) else {}
    episode = RawEpisode(
        episode_id=str(record.get("trajectory_id") or record.get("task_id") or ""),
        task_id=str(record.get("task_id") or ""),
        objective=str(record.get("objective") or ""),
        robot_id=str(provenance.get("robot") or ""),
        environment="simulation",
        seed=int(seeds["scene_seed"]) if isinstance(seeds.get("scene_seed"), int) else None,
        final_text=str(record.get("final_text") or ""),
        metadata={
            "source_schema": str(record.get("schema") or TRAJECTORY_SCHEMA),
            "source": str(record.get("source") or ""),
            "label": str(record.get("label") or ""),
            "seeds": dict(seeds),
            "provenance": provenance,
        },
    )
    for turn_index, turn in enumerate(record.get("turns") or []):
        text = str(turn.get("text") or "") if isinstance(turn, dict) else ""
        for call in (turn.get("calls") or []) if isinstance(turn, dict) else []:
            result = {"refused": str(call["refused"])} if call.get("refused") else None
            episode.add_step(
                RawAction.from_tool_call(ToolCall.from_dict(call)),
                result=result,
                turn_index=turn_index,
                text=text,
            )
    if isinstance(record.get("verification"), dict):
        episode.verification = Verification.from_dict(record["verification"])
    elif isinstance((record.get("verification") or {}).get("checks"), dict):  # pragma: no cover
        episode.verification = Verification.from_dict(record["verification"])
    return episode


def raw_episode_from_tool_rl_dict(record: dict[str, Any]) -> RawEpisode:
    """Convert one ``zion_agent.rl_tool_trajectory.v1`` record to a raw episode."""
    if not isinstance(record, dict):
        raise HarnessContractError("invalid_record", "Tool-RL record must be a JSON object.")
    episode = RawEpisode(
        episode_id=str(record.get("episode_id") or ""),
        task_id=str(record.get("task_id") or ""),
        robot_id=str(record.get("robot") or ""),
        environment=str(record.get("environment") or ""),
        seed=int(record["seed"]) if isinstance(record.get("seed"), int) else None,
        final_text=str(record.get("final_text") or ""),
        metadata={
            "source_schema": str(record.get("schema") or TOOL_RL_TRAJECTORY_SCHEMA),
            "task_family": str(record.get("task_family") or ""),
            "scenario_config": record.get("scenario_config") or {},
            "reward": record.get("reward") or {},
        },
    )
    for turn_index, turn in enumerate(record.get("turns") or []):
        calls = turn.get("tool_calls") or []
        results = turn.get("results") or []
        for i, call in enumerate(calls):
            episode.add_step(
                RawAction.from_tool_call(ToolCall.from_dict(call)),
                result=results[i] if i < len(results) else None,
                turn_index=turn_index,
                text=str(turn.get("assistant_text") or ""),
            )
    if isinstance(record.get("verification"), dict) and record["verification"]:
        episode.verification = Verification.from_dict(record["verification"])
    return episode


def raw_episode_from_dict(record: dict[str, Any]) -> RawEpisode:
    """Convert either existing recording shape (auto-detected by ``schema``)."""
    schema = str(record.get("schema") or "")
    if schema == TOOL_RL_TRAJECTORY_SCHEMA:
        return raw_episode_from_tool_rl_dict(record)
    return raw_episode_from_trajectory_dict(record)


def raw_episode_from_file(path: str | Path) -> RawEpisode:
    return raw_episode_from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def trajectory_dict_from_raw_episode(episode: RawEpisode, view: ToolView | None = None) -> dict[str, Any]:
    """Project a raw episode back to the ``trajectories/*.json`` shape.

    With no view (or an identity view) the recorded calls come back verbatim;
    with a renaming view the same recording replays under the new tool surface
    without the raw episode being touched.
    """
    turns: list[dict[str, Any]] = []
    current_turn: int | None = None
    for step in episode.steps:
        call = step.action.to_tool_call(view)
        if call is None:
            continue
        if current_turn is None or step.turn_index != current_turn:
            turns.append({"calls": [], "text": step.text})
            current_turn = step.turn_index
        entry: dict[str, Any] = call.to_dict()
        entry.pop("id", None)
        refused = (step.result or {}).get("refused") if isinstance(step.result, dict) else None
        if refused:
            entry["refused"] = refused
        turns[-1]["calls"].append(entry)
    seeds: dict[str, Any] = dict(episode.metadata["seeds"]) if isinstance(episode.metadata.get("seeds"), dict) else {}
    if episode.seed is not None and "scene_seed" not in seeds:
        seeds = {**seeds, "scene_seed": episode.seed}
    provenance: dict[str, Any] = (
        dict(episode.metadata["provenance"]) if isinstance(episode.metadata.get("provenance"), dict) else {}
    )
    if episode.robot_id and not provenance.get("robot"):
        provenance = {**provenance, "robot": episode.robot_id}
    return {
        "schema": TRAJECTORY_SCHEMA,
        "task_id": episode.task_id,
        "trajectory_id": episode.episode_id,
        "objective": episode.objective,
        "source": str(episode.metadata.get("source") or "scripted_expert"),
        "label": str(episode.metadata.get("label") or ""),
        "seeds": dict(seeds),
        "turns": turns,
        "final_text": episode.final_text,
        "verification": episode.verification.to_dict() if episode.verification else {},
        "provenance": dict(provenance),
    }


def migrate_trajectory_file(source: str | Path, target: str | Path, view: ToolView) -> Path:
    """Rewrite one trajectory file through a tool view (raw file untouched)."""
    episode = raw_episode_from_file(source)
    out = Path(target)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(trajectory_dict_from_raw_episode(episode, view), indent=1, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    return out


def flattened_calls(record: dict[str, Any]) -> list[tuple[str, Any]]:
    """``[(name, arguments), ...]`` of a trajectory-shaped dict, in order."""
    flat: list[tuple[str, Any]] = []
    for turn in record.get("turns") or []:
        for call in turn.get("calls") or []:
            flat.append((str(call.get("name")), call.get("arguments") or {}))
    return flat
