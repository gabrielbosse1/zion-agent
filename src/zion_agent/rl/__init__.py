"""Robot-agnostic RL simulation environments and training utilities."""

from .env import RobotAgnosticRLEnv, available_environments, make_env
from .spaces import Box, DictSpace, Space, flatten_box
from .tasks import TASKS, RewardConfig, TaskSpec, check_success, compute_reward, get_task, task_progress
from .train import (
    PPOConfig,
    RandomPolicy,
    ZeroPolicy,
    collect_rollout,
    evaluate_policy,
    flatten_observation,
    train_across_configs,
    train_ppo,
)

__all__ = [
    "RobotAgnosticRLEnv",
    "make_env",
    "available_environments",
    "Box",
    "DictSpace",
    "Space",
    "flatten_box",
    "TASKS",
    "TaskSpec",
    "RewardConfig",
    "get_task",
    "compute_reward",
    "task_progress",
    "check_success",
    "PPOConfig",
    "RandomPolicy",
    "ZeroPolicy",
    "collect_rollout",
    "evaluate_policy",
    "flatten_observation",
    "train_ppo",
    "train_across_configs",
]
