"""What must not end a training run half way, and how episodes differ."""

import os
from types import SimpleNamespace

import numpy as np
import pytest

from zion_agent.rl import vector
from zion_agent.rl.vector import VectorEnvs
from zion_agent.training.checkpointing import CheckpointStore
from zion_agent.training.settings import GRPOConfig
from zion_agent.training.variation import SceneVariation, VariationSettings, draw

# -- simulations that break -------------------------------------------------- #


class Fragile:
    """Counts steps. An action above 1 crashes the process, 1 raises, and -1 gives a NaN."""

    class action_space:
        shape = (1,)

    def __init__(self, config, seed):
        self.steps = 0

    def reset(self, seed=None):
        self.steps = 0
        return {"steps": 0.0}, {}

    def step(self, action):
        value = float(action[0])
        if value > 1:
            os._exit(1)
        if value == 1:
            raise ValueError("the simulation broke")
        self.steps += 1
        return {"steps": float("nan") if value < 0 else float(self.steps)}, 1.0, False, False, {}

    def close(self):
        pass


def act(**values):
    return {int(k[1:]): np.array([v], dtype=float) for k, v in values.items()}


@pytest.mark.parametrize("bad", [2.0, 1.0, -1.0])
def test_a_broken_simulation_costs_its_episode_and_not_the_run(bad):
    envs = VectorEnvs(Fragile, [{}] * 4, [0, 1, 2, 3], processes=2)
    try:
        envs.reset({i: i for i in range(4)})
        out = envs.step(act(e0=bad, e1=0, e2=0, e3=0))
        # A lost process takes its neighbour 2 along; a NaN only concerns its own simulation.
        lost = {i for i, t in out.items() if t[4].get("lost")}
        assert lost == ({0} if bad < 0 else {0, 2}) and envs.restarts == 1
        for i, (obs, reward, terminated, truncated, info) in out.items():
            assert np.isfinite(obs["steps"])
            assert (reward, terminated, truncated) == ((0.0, False, True) if i in lost else (1.0, False, False))
        again = envs.step(act(e0=0, e1=0, e2=0, e3=0))
        assert [again[i][0]["steps"] for i in range(4)] == [1.0 if i in lost else 2.0 for i in range(4)]
    finally:
        envs.close()


def test_a_simulation_that_hangs_is_replaced(monkeypatch):
    envs = VectorEnvs(Fragile, [{}], [0], processes=1)
    try:
        envs.reset({0: 0})
        real, calls = envs._pipes[0], []

        class Silent:
            def __getattr__(self, name):
                return getattr(real, name)

            def poll(self, limit):
                calls.append(limit)
                return False

        envs._pipes[0] = Silent()
        assert envs.step(act(e0=0))[0][4]["lost"] and calls == [vector.ANSWER_LIMIT_S]
        assert not envs.step(act(e0=0))[0][4]
    finally:
        envs.close()


def test_simulations_that_always_break_end_the_run_with_the_reason():
    envs = VectorEnvs(Fragile, [{}], [0], processes=0)
    envs.reset({0: 0})
    with pytest.raises(RuntimeError, match="not finite"):
        for _ in range(20):
            envs.step(act(e0=-1))
            envs.step(act(e0=0))


# -- storage ----------------------------------------------------------------- #


def test_a_local_checkpoint_does_not_need_the_hub(tmp_path):
    store = CheckpointStore(tmp_path, {}, sleep=lambda s: None)
    store.save("sft", 5, lambda folder: (folder / "x.txt").write_text("x"))

    class Down:
        def files(self):
            raise ConnectionError("no network")

    store.hub = Down()
    assert store.load("sft/step_000005").step == 5
    with pytest.raises(Exception, match="does not answer"):
        store.load("sft/step_000010")


# -- variation --------------------------------------------------------------- #

FULL = VariationSettings(
    move_m=0.015,
    cable_bend_deg=6.0,
    start_noise_deg=3.0,
    camera_shift_m=0.02,
    camera_turn_deg=1.5,
    no_depth_episodes=0.3,
    some_depth_episodes=0.3,
)


def test_variation_is_repeatable_bounded_and_covers_every_kind_of_camera():
    cameras = ["overhead", "wrist", "side"]
    episodes = [draw(seed, cameras, FULL) for seed in range(300)]
    assert episodes == [draw(seed, cameras[::-1], FULL) for seed in range(300)]
    blind = [sum(not c.depth for c in e.cameras.values()) for e in episodes]
    assert set(blind) == {0, 1, 2, 3}
    assert 0.2 < np.mean([b == 3 for b in blind]) < 0.4 and 0.2 < np.mean([b in (1, 2) for b in blind]) < 0.4
    shifts = np.array([c.shift_m for e in episodes for c in e.cameras.values()])
    assert (np.abs(shifts) <= [0.02, 0.01, 0.01]).all() and np.abs(shifts[:, 0]).max() > 0.015
    assert {np.sign(v) for v in shifts[:, 0]} == {-1.0, 1.0}
    assert all(np.abs(e.shift_m).max() <= 0.015 for e in episodes)


def test_clean_episodes_stay_as_recorded():
    share = np.mean([draw(s, ["a"], VariationSettings(clean_episodes=0.25, move_m=0.01)).clean for s in range(400)])
    assert 0.18 < share < 0.32
    clean = draw(0, ["a"], VariationSettings(clean_episodes=1.0, move_m=0.01, no_depth_episodes=1.0))
    assert clean.shift_m == (0.0, 0.0) and clean.cameras["a"].depth


def test_shares_are_checked():
    with pytest.raises(ValueError, match="shares"):
        GRPOConfig(no_depth_episodes=0.7, some_depth_episodes=0.7)


@pytest.mark.parametrize(
    "scene,body", [("cable_slip_oily", "oily_plug"), ("bench_plug", "plug"), ("pick_place", "red_cube")]
)
def test_cables_mounted_parts_and_objects_move_and_come_back(scene, body):
    from zion_agent.sim.engine import MuJoCoEngine

    engine = MuJoCoEngine(scene)
    try:
        change = SceneVariation(engine)
        places = []
        for seed in range(3):
            change.restore()
            engine.reset()
            home = np.array(engine.body_position(body))
            variation = draw(seed, [], FULL)
            assert change.move(body, variation)
            places.append(np.array(engine.body_position(body)) - home)
        assert all(0.001 < np.linalg.norm(p[:2]) <= 0.061 for p in places)
        assert np.linalg.norm(places[0] - places[1]) > 0.001
        change.restore()
        engine.reset()
        assert np.allclose(engine.body_position(body), home, atol=1e-9)
    finally:
        engine.close()


def test_a_part_that_belongs_in_its_slot_is_not_moved():
    from zion_agent.sim.engine import MuJoCoEngine

    engine = MuJoCoEngine("nvme_awkward_insert")
    try:
        home = engine.body_position("scene_object_01")
        assert SceneVariation(engine).move("scene_object_01", draw(1, [], FULL))
        assert engine.body_position("scene_object_01") == home
    finally:
        engine.close()


def test_measured_positions_are_a_little_wrong_and_the_reward_is_not():
    from zion_agent.rl.env import make_env

    exact, wrong = make_env("reach"), make_env("reach", position_error_m=0.005)
    try:
        a, b = exact.reset(seed=4)[0], wrong.reset(seed=4)[0]
        assert np.allclose(exact._reach_target, wrong._reach_target)
        error = np.abs(a["goal"] - b["goal"]).max() * max(float(exact.engine.robot_model.reach_m), 0.2)
        assert 0 < error < 0.03
    finally:
        exact.close()
        wrong.close()


# -- the tool environment ---------------------------------------------------- #


def test_the_tool_environment_varies_scenes_and_forgets_old_attempts(tmp_path):
    from zion_agent.training.tool_env import ToolTaskEnvironment

    env = ToolTaskEnvironment("cable_slip_oily", data_dir=tmp_path, render_width=64, render_height=48)
    look = [{"id": "a", "name": "get_depth_map", "arguments": {"camera": "overhead"}}]
    try:
        env.reset(seed=1)
        home = env.init_pose["position_m"]
        assert env.step(look)["results"][0]["ok"]
        first = env.session.session_id
        options = {"randomize_objects": True, "start_noise_deg": 3.0, "cable_bend_deg": 6.0, "no_depth_episodes": 1.0}
        env.reset(seed=2, **options)
        assert np.linalg.norm(np.subtract(env.init_pose["position_m"], home)) > 0.001
        assert first not in env.app.testing._sessions and not list((tmp_path / "observations").glob("*"))
        # No camera has 3D now, so the simulation must not give it away either.
        refused = env.step(look)["results"][0]
        assert not refused["ok"] and refused["error"]["code"] == "unsupported"
        checks = {c["id"]: c["passed"] for c in env.verify()["verification"]["checks"]}
        assert checks["all_calls_valid"], "asking a camera for depth that it lacks is not a mistake"
        env.reset(seed=1)
        assert np.allclose(env.init_pose["position_m"], home, atol=1e-6)
        assert env.step(look)["results"][0]["ok"]
    finally:
        env.close()


# -- GRPO rollouts ------------------------------------------------------------ #


def grpo_trainer(tmp_path, monkeypatch, outcomes):
    from zion_agent.training import stage_grpo

    built = []

    def environment(variation_store):
        built.append(SimpleNamespace(close=lambda: None))
        return built[-1]

    def rollout(env, loaded, **options):
        result = outcomes.pop(0)
        if isinstance(result, Exception):
            raise result
        return {"tool_trace": result}

    monkeypatch.setattr(stage_grpo, "collect_grpo_rollout", rollout)
    trainer = stage_grpo.GRPOTrainer(GRPOConfig(output_dir=str(tmp_path)), env_factory=environment)
    trainer.env = environment(None)
    return trainer, built


def test_a_rollout_that_breaks_is_repeated_in_a_new_environment(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    sam_down = [{"name": "localize_object", "error": {"code": "unavailable"}}]
    not_found = [{"name": "localize_object", "error": {"code": "not_found"}}]
    outcomes = [[], RuntimeError("unstable"), not_found, sam_down, [], RuntimeError("a"), RuntimeError("b")]
    trainer, built = grpo_trainer(tmp_path, monkeypatch, outcomes)
    assert trainer._rollout(None, task_id="x")["tool_trace"] == []
    assert trainer._rollout(None, task_id="x")["tool_trace"] == not_found, "a mistake of the policy counts"
    assert trainer._rollout(None, task_id="x")["tool_trace"] == []
    assert trainer._rollout(None, task_id="x") is None
    assert len(built) == 5 and trainer.env is built[-1]


def test_a_failure_before_the_first_rollout_is_a_mistake_in_the_configuration(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    trainer, _ = grpo_trainer(tmp_path, monkeypatch, [KeyError("unknown task")])
    with pytest.raises(KeyError):
        trainer._rollout(None, task_id="x")
