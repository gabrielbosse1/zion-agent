"""What must not end a training run half way, and how episodes differ."""

from types import SimpleNamespace

import numpy as np
import pytest

from zion_agent.training.checkpointing import CheckpointStore
from zion_agent.training.settings import GRPOConfig
from zion_agent.training.variation import SceneVariation, VariationSettings, draw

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


# -- the tool environment ---------------------------------------------------- #


def test_the_tool_environment_varies_scenes_and_forgets_old_attempts(tmp_path):
    from zion_agent.training.tool_env import ToolTaskEnvironment

    env = ToolTaskEnvironment(
        "cable_slip_oily", data_dir=tmp_path, render_width=64, render_height=48, allow_test_provider=True
    )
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


def test_a_finished_task_counts_although_a_call_failed_on_the_way(tmp_path):
    from zion_agent.training.tool_env import ToolTaskEnvironment

    def call(name, **arguments):
        return env.step([{"id": name, "name": name, "arguments": arguments}])["results"][0]

    def go(x, y, z):
        found = call("solve_ik", x=x, y=y, z=z, approach_pitch_deg=135.0, approach_yaw_deg=0.0)
        return call("move_to_joints", positions=found["data"]["joint_positions_deg"])["ok"]

    env = ToolTaskEnvironment(
        "reach_cube", data_dir=tmp_path, render_width=64, render_height=48, allow_test_provider=True
    )
    try:
        env.reset(seed=1)
        x, y, z = env.init_pose["position_m"]
        nothing = env.verify()
        assert nothing["progress"] == 0.0 and not nothing["success"]
        assert not call("move_to_joints", positions={"no_such_joint": 5.0})["ok"]
        assert go(x, y + 0.05, z + 0.08)
        near = env.verify()
        assert not near["success"] and 0.0 < near["progress"] < 1.0
        assert go(x, y, z + 0.08)
        done = env.verify()
        assert done["success"] and done["progress"] == 1.0
        failed = [c["id"] for c in done["verification"]["checks"] if not c["passed"]]
        assert failed == ["all_calls_valid"], "the failed call stays on record"
    finally:
        env.close()


def test_attempts_that_solve_nothing_are_ranked_by_what_they_did(tmp_path):
    from zion_agent.training.stage_grpo import compute_stage2_reward
    from zion_agent.training.tool_env import ToolTaskEnvironment

    env = ToolTaskEnvironment(
        "bench_stop_button", data_dir=tmp_path, render_width=160, render_height=120, allow_test_provider=True
    )

    def play(*calls):
        env.reset(seed=1)
        trace, progress = [], []
        for name, arguments in calls:
            if name == "go":
                pose = {"approach_pitch_deg": 135.0, "approach_yaw_deg": 0.0}
                found = env.step([{"id": "s", "name": "solve_ik", "arguments": {**arguments, **pose}}])["results"][0]
                name, arguments = "move_to_joints", {"positions": found["data"]["joint_positions_deg"]}
            result = env.step([{"id": "c", "name": name, "arguments": arguments}])["results"][0]
            trace.append(
                {"name": name, "arguments": arguments, "result": result, **{k: result[k] for k in ("ok", "error")}}
            )
            progress.append(env.progress())
        end = env.verify()
        kept = {k: end[k] for k in ("verification", "telemetry", "progress")}
        return compute_stage2_reward(tool_trace=trace, **kept)["total"], progress

    above = ("go", {"x": 0.29, "y": -0.26, "z": 0.222})
    down = ("move_linear", {"x": 0.29, "y": -0.26, "z": 0.162, "keep_orientation": True})
    closed = ("set_gripper", {"open_percent": 0.0})
    weak, strong = (
        ("press_part", {"direction": [0.0, 0.0, -1.0], "force_n": f, "max_distance_m": 0.03}) for f in (2.0, 8.0)
    )
    away = ("move_to_pose", {"x": 2.0, "y": 2.0, "z": 2.0})
    pictures = [("get_image", {"camera": "overhead"}), ("inspect_multiview", {})]
    try:
        attempts = [[away] * 3, [closed] * 3, pictures, [above], [above, closed, down]]
        rewards = [play(*attempt)[0] for attempt in attempts]
        assert rewards == sorted(rewards) and len(set(rewards)) == len(rewards), rewards
        solved, progress = play(above, closed, down, strong)
        assert solved > rewards[-1] + 0.5 and progress == sorted(progress)
        # This arm feels no hand force, so a press is bounded by position, not by the force
        # asked for: the "weak" press presses the button through exactly like the strong one.
        weak_solved, _ = play(above, closed, down, weak)
        assert weak_solved == pytest.approx(solved)
        drawer = ("go", {"x": 0.387, "y": 0.0195, "z": 0.2})
        assert play(drawer)[1][0] < play(above)[1][0]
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
