"""Parallel RL environments, tool-point actions and the Meta-World tasks."""

import importlib.util

import numpy as np
import pytest

from zion_agent.rl.env import make_env
from zion_agent.rl.vector import VectorEnvs
from zion_agent.training.settings import GeneralRLConfig, TrainingConfig


class Counter:
    """An environment that adds up its actions."""

    class action_space:
        shape = (2,)

    def __init__(self, config, seed):
        self.limit, self.total = config["limit"], 0.0

    def reset(self, seed=None):
        self.total = float(seed)
        return {"total": self.total}, {}

    def step(self, action):
        if self.total > self.limit:
            raise ValueError("over the limit")
        self.total += float(np.sum(action))
        return {"total": self.total}, 1.0, False, False, {}

    def close(self):
        pass


@pytest.mark.parametrize("processes", [0, 1, 2, None])
def test_environments_are_independent(processes):
    envs = VectorEnvs(Counter, [{"limit": 99}] * 3, [0, 1, 2], processes=processes)
    try:
        assert len(envs) == 3 and envs.action_dims == [2, 2, 2]
        assert envs.reset({0: 10, 2: 20}) == {0: {"total": 10.0}, 2: {"total": 20.0}}
        out = envs.step({2: np.ones(2), 0: np.zeros(2)})
        assert out[2][0]["total"] == 22.0 and out[0][0]["total"] == 10.0
    finally:
        envs.close()


def test_an_error_that_does_not_go_away_is_reported():
    envs = VectorEnvs(Counter, [{"limit": -1}], [0], processes=1)
    try:
        envs.reset({0: 9})
        with pytest.raises(RuntimeError, match="over the limit"):
            for _ in range(10):
                envs.step({0: np.ones(2)})
    finally:
        envs.close()


def test_default_rl_stage_uses_all_supported_arms():
    from zion_agent.sim.menagerie import MENAGERIE_ROBOTS

    cfg = TrainingConfig()
    assert cfg.stages == ["sft", "rtpo", "rl"]
    allowed = set(MENAGERIE_ROBOTS) | {"rebot_b601_rs"}
    assert len(cfg.rl.train_envs) == 11 * 3 + 23
    for entry in [*cfg.rl.train_envs, *cfg.rl.eval_envs]:
        assert entry["robot_model"] in allowed, entry
        assert not entry["task"].startswith(("metaworld/", "dm_control/")), entry
    assert {e["task"] for e in cfg.rl.train_envs} >= {"reach", "pick_place", "sorting", "connector_insert"}
    reach_arms = {e["robot_model"] for e in cfg.rl.train_envs if e["task"] == "reach"}
    assert set(MENAGERIE_ROBOTS) - {"trs_so_arm100", "dynamixel_2r"} <= reach_arms
    practice = {(e["task"], e["robot_model"]) for e in cfg.rl.train_envs}
    assert all((e["task"], e["robot_model"]) not in practice for e in cfg.rl.eval_envs)


def test_rollout_must_divide_evenly_over_the_environments():
    with pytest.raises(ValueError, match="num_envs"):
        GeneralRLConfig(rollout_steps=512, num_envs=10)


def test_rl_stage_prefetches_each_menagerie_model_once(monkeypatch):
    from zion_agent.sim import menagerie
    from zion_agent.training import stage_rl

    calls: list[str] = []
    monkeypatch.setattr(menagerie, "ensure_model_assets", lambda mid: calls.append(mid))
    stage_rl.GeneralRLTrainer._prefetch_models(
        None,
        [
            {"task": "reach", "robot_model": "ufactory_xarm7"},
            {"task": "pick_place", "robot_model": "ufactory_xarm7"},
            {"task": "reach", "robot_model": "rebot_b601_rs"},
            {"task": "dm_control/cartpole-swingup"},
        ],
    )
    assert calls == ["ufactory_xarm7"]


def test_tool_point_actions_solve_reach_within_the_default_time():
    """The default settings must leave time to arrive; the old ones did not for most targets."""
    cfg = GeneralRLConfig()
    env = make_env(
        "reach",
        action_mode=cfg.action_mode,
        action_scale_m=cfg.action_scale_m,
        action_scale_deg=cfg.action_scale_deg,
        control_dt=cfg.control_dt,
        max_episode_steps=cfg.max_episode_steps,
    )
    try:
        reach = max(float(env.engine.robot_model.reach_m), 0.2)
        reached = 0
        for seed in range(5):
            obs, _ = env.reset(seed=seed)
            done = False
            while not done:
                move = np.clip(obs["goal"] * reach / cfg.action_scale_m, -1, 1)
                obs, _, success, cut, _ = env.step([*move, 0.0])
                done = success or cut
            reached += success
        assert reached >= 4
    finally:
        env.close()


@pytest.mark.skipif(importlib.util.find_spec("metaworld") is None, reason="needs the rl extra")
def test_metaworld_episode_is_reproducible_and_solvable():
    env = make_env("metaworld/reach-v3", max_episode_steps=60)
    try:
        first = env.reset(seed=3)[0]
        assert all(np.array_equal(v, env.reset(seed=3)[0][k]) for k, v in first.items())
        obs, success, cut = first, False, False
        while not (success or cut):
            to_goal = obs["hand_to_object"] + obs["object_to_goal"]
            obs, reward, success, cut, info = env.step([*np.clip(to_goal, -1, 1), 0.0])
        assert success and info["success"] and reward > 1.0
        other = make_env("metaworld/reach-v3", goal_set=1)
        assert not np.allclose(other.reset(seed=3)[0]["object_to_goal"], first["object_to_goal"])
        other.close()
    finally:
        env.close()
