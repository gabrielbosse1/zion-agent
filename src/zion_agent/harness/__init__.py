"""Invariant base harness: contracts, episode framing, dataset views, adapters.

The tool registry itself stays canonical in :mod:`zion_agent.tools.base`;
this package adds the episode-level contract every target shares, so
simulations, LeRobot benchmarks, real robots and RL training all record the
same raw episodes and replay through the same registry. See
``docs/harness_architecture.md`` for the Gate 1 audit and the LeRobot
unification decision.
"""

from __future__ import annotations

from .contracts import (
    RAW_EPISODE_SCHEMA,
    CameraView,
    HarnessContractError,
    Observation,
    Policy,
    RawAction,
    RawEpisode,
    RawStep,
    ToolCall,
    ToolView,
    Verification,
    as_policy,
    cameras_from_manager,
    new_episode_id,
    require_execution_ik,
    select_cameras,
)
from .dataset import (
    flattened_calls,
    migrate_trajectory_file,
    raw_episode_from_dict,
    raw_episode_from_file,
    raw_episode_from_tool_rl_dict,
    raw_episode_from_trajectory_dict,
    trajectory_dict_from_raw_episode,
)
from .episode import BaseEpisodeAdapter

__all__ = [
    "RAW_EPISODE_SCHEMA",
    "BaseEpisodeAdapter",
    "CameraView",
    "HarnessContractError",
    "Observation",
    "Policy",
    "RawAction",
    "RawEpisode",
    "RawStep",
    "ToolCall",
    "ToolView",
    "Verification",
    "as_policy",
    "cameras_from_manager",
    "flattened_calls",
    "migrate_trajectory_file",
    "new_episode_id",
    "raw_episode_from_dict",
    "raw_episode_from_file",
    "raw_episode_from_tool_rl_dict",
    "raw_episode_from_trajectory_dict",
    "require_execution_ik",
    "select_cameras",
    "trajectory_dict_from_raw_episode",
]
