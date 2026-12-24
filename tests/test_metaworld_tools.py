"""LeRobot's Meta-World played with the normal tools. Needs LeRobot, which the tests do not install."""

import numpy as np
import pytest

pytest.importorskip("metaworld")
pytest.importorskip("lerobot.sim.integrations.metaworld")

from zion_agent.benchmarks.metaworld_tools import (
    TO_WORLD,
    MetaWorldToolEnvironment,
    benchmark_seed,
)
from zion_agent.training.settings import GRPOConfig
from zion_agent.training.task_eval import evaluate_tasks


@pytest.fixture
def env(tmp_path):
    env = MetaWorldToolEnvironment(tmp_path, second_camera=True)
    yield env
    env.close()


def call(env, name, **arguments):
    return env.step([{"id": "c", "name": name, "arguments": arguments}])["results"][0]


def where(env):
    """The object, which the model is never told."""
    return TO_WORLD @ env.episode._env._env._get_pos_objects()[:3]


def test_tool_calls_press_the_coffee_button(env):
    package = env.reset(task_id="coffee-button-v3", seed=benchmark_seed("", 0))
    assert "coffee" in package["objective"].lower()
    x, y, z = map(float, where(env))
    assert call(env, "move_relative", dx=0.0, dy=0.0, dz=0.05)["ok"]
    call(env, "move_linear", x=x - 0.15, y=y, z=z)
    assert not env.verify()["success"]
    call(env, "move_linear", x=x + 0.1, y=y, z=z)
    assert env.verify()["success"]
    late = call(env, "move_relative", dx=-0.1, dy=0.0, dz=0.0)
    assert "attempt_over" in str(late)


def test_the_gripper_picks_up_the_puck(env):
    env.reset(task_id="pick-place-v3", seed=benchmark_seed("", 1))
    x, y, z = map(float, where(env))
    call(env, "set_gripper", open_percent=100)
    call(env, "move_linear", x=x, y=y, z=0.12)
    assert call(env, "move_relative", dx=0.0, dy=0.0, dz=z - 0.12)["ok"]
    call(env, "set_gripper", open_percent=0)
    call(env, "move_linear", x=x, y=y, z=0.15)
    assert where(env)[2] > 0.08


def test_the_hand_stays_where_it_arrived(env):
    """It follows its target with a delay, and once ran 4 cm past the goal after the movement had ended."""
    env.reset(task_id="coffee-button-v3", seed=2000)
    for goal in ([0.5, 0.2, 0.2], [0.48, 0.2, 0.2], [0.45, -0.2, 0.05], [0.45, -0.2, 0.3]):
        assert call(env, "move_linear", **dict(zip("xyz", goal, strict=True)))["ok"]
        for _ in range(12):
            env.app.robot._hold()
        assert np.linalg.norm(env.episode.tcp - goal) < 0.012


def test_the_button_is_pressed_without_feeling_it(env):
    env.reset(task_id="button-press-topdown-v3", seed=2000)
    x, y, z = map(float, where(env))
    call(env, "set_gripper", open_percent=0)
    call(env, "move_linear", x=x, y=y, z=z + 0.01)
    pressed = call(env, "press_part", direction=[0, 0, -1], max_distance_m=0.1)
    assert pressed["ok"] and env.verify()["success"]


def test_only_the_goal_dot_that_the_task_names_is_shown(env):
    package = env.reset(task_id="pick-place-v3", seed=benchmark_seed("", 0))
    assert "blue ball" in package["objective"]
    red, _, blue = np.moveaxis(env.episode.picture("corner2", 480, 480).astype(int), -1, 0)
    assert (blue - red > 90).sum() > 40
    package = env.reset(task_id="coffee-button-v3", seed=benchmark_seed("", 0))
    assert "ball" not in package["objective"]
    red, green, blue = np.moveaxis(env.episode.picture("corner2", 480, 480).astype(int), -1, 0)
    assert ((green - red > 60) & (green - blue > 60)).sum() == 0


@pytest.mark.parametrize("camera", ["overhead", "side"])
def test_the_cameras_know_their_place(env, camera):
    env.reset(task_id="coffee-button-v3", seed=benchmark_seed("", 0))
    frame = env.app.cameras.capture(camera, depth=True)
    assert frame.depth is None and frame.rgb.shape == (480, 480, 3)
    from zion_agent.mathutil import quat_to_mat

    pose, lens = frame.camera_pose, frame.intrinsics

    def pixel(point):
        seen = quat_to_mat(pose["quaternion_wxyz"]).T @ (np.asarray(point) - pose["position_m"])
        return np.array([lens["cx"] - lens["fx"] * seen[0] / seen[2], lens["cy"] + lens["fy"] * seen[1] / seen[2]])

    before, at = frame.rgb.astype(int), pixel(env.episode.tcp)
    call(env, "move_relative", dx=0.0, dy=0.0, dz=0.1)
    changed = np.abs(env.app.cameras.capture(camera).rgb - before).sum(axis=2) > 60
    column, row = np.round(at).astype(int)
    assert changed[row - 30 : row + 30, column - 30 : column + 30].mean() > 0.1


def test_what_the_benchmark_cannot_do_is_refused(env):
    env.reset(task_id="coffee-button-v3", seed=benchmark_seed("", 0))
    assert not call(env, "move_home")["ok"]
    sideways = call(env, "move_to_pose", x=0.6, y=0.0, z=0.2, approach_pitch_deg=90, approach_yaw_deg=0)
    assert "always points down" in str(sideways)
    assert "move_to_pose" in str(call(env, "grip_by_sight", object_prompt="red puck"))
    assert env.episode.steps == 0


def test_a_pose_is_reached_by_a_hand_that_cannot_turn(env):
    env.reset(task_id="coffee-button-v3", seed=benchmark_seed("", 0))
    x, y, z = env.episode.tcp
    goal = {"x": float(x), "y": float(y) + 0.05, "z": float(z) + 0.03}
    went = call(env, "move_to_pose", **goal, approach_pitch_deg=180, approach_yaw_deg=0)
    assert went["ok"] and "cannot turn" in str(went)
    assert np.linalg.norm(env.episode.tcp - list(goal.values())) < 0.012


def test_the_whole_task_test_plays_it(env, tmp_path):
    played = []

    def rollout(env, _loaded, *, task_id, seed, **_):
        env.reset(task_id=task_id, seed=seed)
        played.append(where(env))
        bundle = env.verify()
        return {
            "language": "en",
            "segments": [],
            "tool_trace": [],
            "verification": bundle["verification"],
            "verification_bundle": bundle,
            "reward": 0.0,
            "robot_time_s": bundle["robot_time_s"],
        }

    summary = evaluate_tasks(
        env, None, GRPOConfig(), tmp_path / "out", tasks=["pick-place-v3"], attempts=2, film=True,
        rollout=rollout, seeds=benchmark_seed,
    )  # fmt: skip
    assert summary["attempts"] == 2 and summary["successes"] == 0
    assert not np.allclose(played[0], played[1])
    assert (tmp_path / "out/pick-place-v3/try_1/attempt.mp4").stat().st_size > 1000
