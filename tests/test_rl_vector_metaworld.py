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


def test_default_rl_stage_uses_solvable_task_arm_combinations():
    from zion_agent.sim.menagerie import MENAGERIE_ROBOTS

    cfg = TrainingConfig()
    assert cfg.stages == ["sft", "rtpo", "tool_rl"]
    allowed = set(MENAGERIE_ROBOTS) | {"rebot_b601_rs"}
    assert len(cfg.rl.train_envs) == 9 * 2 + 8 + 23
    for entry in [*cfg.rl.train_envs, *cfg.rl.eval_envs]:
        assert entry["robot_model"] in allowed, entry
        assert not entry["task"].startswith(("metaworld/", "dm_control/")), entry
    assert {e["task"] for e in cfg.rl.train_envs} >= {"reach", "pick_place", "sorting", "connector_insert"}
    tabletop_bad = {"low_cost_robot_arm", "google_robot"}
    assert not [
        e
        for e in cfg.rl.train_envs
        if e["task"] in ("pick_place", "sorting", "connector_insert") and e["robot_model"] in tabletop_bad
    ]
    reach_arms = {e["robot_model"] for e in cfg.rl.train_envs if e["task"] == "reach"}
    assert set(MENAGERIE_ROBOTS) - {"trs_so_arm100", "dynamixel_2r"} <= reach_arms
    practice = {(e["task"], e["robot_model"]) for e in cfg.rl.train_envs}
    assert all((e["task"], e["robot_model"]) not in practice for e in cfg.rl.eval_envs)
    # Held-out arms are evaluated on reach tasks that are reachable for them.
    assert all(e["task"] in ("reach", "reach_sorting") for e in cfg.rl.eval_envs)
    assert {e["robot_model"] for e in cfg.rl.eval_envs} == {"trs_so_arm100", "dynamixel_2r"}


def test_rl_environment_selection_is_seeded_and_covers_every_task():
    from zion_agent.training.stage_rl import select_training_environments

    configs = TrainingConfig().rl.train_envs
    first = select_training_environments(configs, 16, seed=3407)
    second = select_training_environments(configs, 16, seed=3408)
    assert len(first) == 16 and len(second) == 16
    assert {c["task"] for c in first} == {"reach", "pick_place", "sorting", "connector_insert"}
    assert first != second, "a different seed should explore a different arm subset"
    assert len({(c["task"], c["robot_model"]) for c in first}) == len(first)


def test_state_layout_keys_include_robot_semantics_and_resume_restores_layouts(tmp_path):
    from types import SimpleNamespace

    from zion_agent.training.stage_rl import HEADS, GeneralRLTrainer, layout_semantics, state_values

    obs = {
        "joint_positions": np.zeros(7, dtype=np.float32),
        "joint_velocities": np.zeros(7, dtype=np.float32),
        "tcp_pose": np.zeros(7, dtype=np.float32),
        "tcp_velocity": np.zeros(3, dtype=np.float32),
    }
    one = layout_semantics({"task": "pick_place", "robot_model": "rebot_b601_rs"})
    other = layout_semantics({"task": "pick_place", "robot_model": "low_cost_robot_arm"})
    assert one != other and "dof=6" in one and "gripper=1" in one
    assert state_values(obs, semantics=one)[0] != state_values(obs, semantics=other)[0]
    trainer = GeneralRLTrainer(GeneralRLConfig(output_dir=str(tmp_path)))

    class FakeHead:
        def load_state_dict(self, _state):
            return None

    trainer.actor_critic = SimpleNamespace(**{name: FakeHead() for name in HEADS})
    saved = {"one": [0, 7], "two": [7, 3]}
    trainer._load_extra_state(
        {
            "heads": {},
            "layouts": saved,
            "episode": 2,
            "update": 3,
            "live_episodes": [0, 1],
            "return_scales": {},
            "reference": None,
            "reference_heads": {},
        }
    )
    assert trainer._layouts == {"one": (0, 7), "two": (7, 3)}


def test_rollout_must_divide_evenly_over_the_environments():
    with pytest.raises(ValueError, match="num_envs"):
        GeneralRLConfig(rollout_steps=512, num_envs=10)


def test_manipulation_success_requires_lift_and_tight_tolerance():
    from zion_agent.rl.tasks import check_success, get_task, task_progress

    task = get_task("pick_place")
    target = np.array([0.47, 0.22, 0.135])
    initial = np.array([0.27, -0.22, 0.1225])
    # Slid to the bin without ever lifting: not a pick-and-place success.
    slid = target.copy()
    assert not check_success(
        task,
        tcp_position=target,
        object_positions_now={"red_cube": slid},
        targets={"red_cube": target},
        lifted=set(),
    )
    assert check_success(
        task,
        tcp_position=target,
        object_positions_now={"red_cube": target},
        targets={"red_cube": target},
        lifted={"red_cube"},
    )
    # Beside the bin, still within the old 7.5 cm tolerance but outside the tighter 5.5 cm one.
    beside = target + np.array([0.065, 0.0, 0.0])
    assert not check_success(
        task,
        tcp_position=target,
        object_positions_now={"red_cube": beside},
        targets={"red_cube": target},
        lifted={"red_cube"},
    )
    no_transport = task_progress(
        task,
        tcp_position=target,
        object_positions_now={"red_cube": target},
        initial_object_positions={"red_cube": initial},
        targets={"red_cube": target},
        lifted=set(),
    )
    assert no_transport["transport"] == 0.0
    with_transport = task_progress(
        task,
        tcp_position=target,
        object_positions_now={"red_cube": target},
        initial_object_positions={"red_cube": initial},
        targets={"red_cube": target},
        lifted={"red_cube"},
    )
    assert with_transport["transport"] > 0.0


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


def test_layout_semantics_uses_materialized_facts_for_google_and_seeed():
    from zion_agent.training.stage_rl import layout_semantics

    google = layout_semantics({"task": "reach", "robot_model": "google_robot"})
    seeed = layout_semantics({"task": "reach", "robot_model": "seeed_rebot_devarm"})
    assert "dof=6" in google and "gripper=1" in google
    assert "dof=6" in seeed and "gripper=1" in seeed
    # The key must be stable before/after local asset materialization and independent of tags drift.
    from zion_agent.sim.models import get_robot_model

    get_robot_model("google_robot")
    get_robot_model("seeed_rebot_devarm")
    assert layout_semantics({"task": "reach", "robot_model": "google_robot"}) == google
    assert layout_semantics({"task": "reach", "robot_model": "seeed_rebot_devarm"}) == seeed


def test_state_normalization_handles_eval_only_columns_and_calibration_includes_eval_obs(tmp_path):
    from types import SimpleNamespace

    from zion_agent.training.stage_rl import (
        GeneralRLTrainer,
        TokenizedActionCodec,
        layout_semantics,
        state_normalization,
        state_values,
    )

    states = np.array(
        [[1.0, 2.0, np.nan], [3.0, 4.0, np.nan], [np.nan, np.nan, 5.0], [np.nan, np.nan, 7.0]],
        dtype=np.float32,
    )
    mean, std = state_normalization(states)
    assert np.all(np.isfinite(mean)) and np.all(np.isfinite(std))
    assert mean[0] == pytest.approx(2.0) and mean[2] == pytest.approx(6.0)
    assert std[2] >= 1e-3

    trainer = GeneralRLTrainer(GeneralRLConfig(output_dir=str(tmp_path), max_episode_steps=2))
    trainer.codec = TokenizedActionCodec(2, n_bins=5)
    trainer.loaded = SimpleNamespace(tokenizer=lambda text, add_special_tokens=False: {"input_ids": [1]})
    train_cfg = {"task": "reach", "robot_model": "rebot_b601_rs"}
    eval_cfg = {"task": "reach", "robot_model": "held_out_robot"}
    train_obs = {
        "joint_positions": np.zeros(7, dtype=np.float32),
        "joint_velocities": np.zeros(7, dtype=np.float32),
        "tcp_pose": np.zeros(7, dtype=np.float32),
        "tcp_velocity": np.zeros(3, dtype=np.float32),
    }
    eval_obs = {**train_obs, "goal": np.asarray([0.2, 0.1, 0.3], dtype=np.float32)}
    trainer._layouts = {}
    trainer._lay_out([train_cfg, eval_cfg], [train_obs, eval_obs])
    eval_key = state_values(eval_obs, semantics=layout_semantics(eval_cfg))[0]
    eval_start, eval_size = trainer._layouts[eval_key]

    class FakeEnvs:
        action_dims = [2]

        def __len__(self):
            return 1

        def reset(self, seeds):
            return {0: train_obs}

        def step(self, moves):
            return {0: (train_obs, 0.0, False, True, {})}

    seen = trainer._calibration_prompts(FakeEnvs(), [train_cfg], [(eval_cfg, eval_obs)])
    matrix = np.stack([state for _, state in seen])
    assert np.isfinite(matrix[:, eval_start : eval_start + eval_size]).any()
    normalized_mean, normalized_std = state_normalization(matrix)
    assert np.isfinite(normalized_mean).all() and np.isfinite(normalized_std).all()
    assert np.all(normalized_std[eval_start : eval_start + eval_size] >= 1e-3)


def test_saved_layout_validation_rejects_incompatible_order_and_width(tmp_path):
    from types import SimpleNamespace

    from zion_agent.training.checkpointing import CheckpointError
    from zion_agent.training.stage_rl import HEADS, GeneralRLTrainer

    trainer = GeneralRLTrainer(GeneralRLConfig(output_dir=str(tmp_path)))

    class FakeHead:
        def load_state_dict(self, _state):
            return None

    trainer.actor_critic = SimpleNamespace(**{name: FakeHead() for name in HEADS})
    expected = {"a": (0, 4), "b": (4, 2)}
    with pytest.raises(CheckpointError, match="layout"):
        trainer._validated_layouts({"a": [0, 4], "b": [5, 2]}, expected=expected)
    with pytest.raises(CheckpointError, match="width"):
        trainer._validated_layouts({"a": [0, 4], "b": [4, 3]}, expected=expected)
    with pytest.raises(CheckpointError, match="keys/order"):
        trainer._validated_layouts({"b": [0, 2], "a": [2, 4]}, expected=expected)
    assert trainer._validated_layouts({"b": [4, 2], "a": [0, 4]}, expected=expected) == expected


def test_rl_horizons_respect_config_overrides_and_task_defaults(tmp_path):
    from zion_agent.training.stage_rl import GeneralRLTrainer

    trainer = GeneralRLTrainer(GeneralRLConfig(output_dir=str(tmp_path)))
    assert trainer._horizon({"task": "reach"}) == 120
    assert trainer._horizon({"task": "pick_place"}) == 250
    assert trainer._horizon({"task": "sorting"}) == 300
    assert trainer._horizon({"task": "reach", "max_episode_steps": 7}) == 7
    capped = GeneralRLTrainer(GeneralRLConfig(output_dir=str(tmp_path), max_episode_steps=33))
    assert capped._horizon({"task": "reach"}) == 33
    assert capped._horizon({"task": "reach", "max_episode_steps": 5}) == 5
    with pytest.raises(ValueError, match="max_episode_steps"):
        GeneralRLConfig(max_episode_steps=-1)


def test_text_eval_failure_is_recorded_without_crashing_training(tmp_path, monkeypatch):
    from zion_agent.training.stage_rl import GeneralRLTrainer

    trainer = GeneralRLTrainer(GeneralRLConfig(output_dir=str(tmp_path)))

    def broken(*_args):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(trainer, "_evaluate_text", broken)
    entry: dict = {}
    assert trainer._text_eval_summary(entry, initial=False) is None
    assert "text_eval: RuntimeError" in entry["eval_error"]
    with pytest.raises(RuntimeError):
        trainer._text_eval_summary({}, initial=True)

    monkeypatch.setattr(
        trainer,
        "_evaluate_text",
        lambda *_: {
            "overall_accuracy": 0.5,
            "metric_cases": {"overall_accuracy": 2},
            "per_case": [],
            "simulation": {},
        },
    )
    summary = trainer._text_eval_summary({}, initial=False)
    assert summary == {
        "overall_accuracy": 0.5,
        "metric_cases": {"overall_accuracy": 2},
    }
