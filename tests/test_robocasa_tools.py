"""LeRobot's RoboCasa played with the normal tools.

RoboCasa has its own environment, so a stand-in for its process moves an ideal hand here. With
``ZION_ROBOCASA_PYTHON`` set to that environment's Python, real kitchens are played too.
"""

import json
import math
import os
import shutil

import numpy as np
import pytest

from zion_agent.benchmarks import robocasa_tools
from zion_agent.benchmarks.robocasa_tools import RoboCasaToolEnvironment, rotation_vector
from zion_agent.benchmarks.tool_play import benchmark_seed
from zion_agent.mathutil import mat_to_quat, quat_to_mat
from zion_agent.training.settings import GRPOConfig
from zion_agent.training.task_eval import evaluate_tasks

REAL = os.environ.get("ZION_ROBOCASA_PYTHON", "")
DOWN = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
WALL_X = 0.7
SECRET = "obj_main at 0.123456"


def turned(vector):
    angle = float(np.linalg.norm(vector))
    if angle < 1e-12:
        return np.eye(3)
    return quat_to_mat([math.cos(angle / 2), *(np.asarray(vector) / angle * math.sin(angle / 2))])


class Kitchen:
    """Answers like RoboCasa's process. Its hand covers a fifth of an action's way in each step."""

    def __init__(self, *_, **__):
        self.actions, self.calls = [], []

    def close(self):
        self.calls.append("closed")

    def call(self, op, *, timeout_s=None, start=True, **args):
        self.calls.append(op)
        return getattr(self, op.removeprefix("robocasa_"))(**args)

    def state(self):
        return {"position": self.at.copy(), "rotation": self.turn.copy(), "gap_m": self.gap, "joints_deg": np.zeros(7)}

    def reset(self, task, seed):
        self.at, self.turn, self.gap = np.array([0.25, 0.001 * (seed - 1000), 0.6]), DOWN.copy(), 0.04
        limits = [[-160.0, 160.0]] * 7
        return {"instruction": "Press the lever.", "max_steps": 60, "step_s": 0.05, "limits_deg": limits, "state": self.state()}  # fmt: skip

    def step(self, action):
        assert action.shape == (12,) and np.abs(action).max() <= 1.0
        self.actions.append(action)
        self.at = self.at + 0.2 * 0.05 * action[5:8]
        self.at[0] = min(self.at[0], WALL_X)
        self.turn = turned(0.2 * 0.5 * action[8:11]) @ self.turn
        self.gap = float(np.clip(self.gap + (-0.008 if action[11] > 0.5 else 0.008), 0.0, 0.08))
        return {"success": bool(self.at[2] < 0.3), "over": False, "state": self.state(), "extra": SECRET}

    def solve(self, position, rotation, start_deg, tolerance, iterations):
        near = bool(np.linalg.norm(position) < 0.85)
        return {
            "converged": near,
            "joints_deg": np.zeros(7),
            "position_error_m": 0.0 if near else 0.5,
            "rotation_error_rad": 0.0,
            "iterations": 1,
        }

    def camera(self, name):
        return {"fovy_deg": 60.0, "position": np.array([-0.5, 0.3, 0.4]), "rotation": np.eye(3)}

    def picture(self, name, width, height):
        return np.full((height, width, 3), 90, np.uint8)


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(robocasa_tools, "LeRobotWorker", Kitchen)
    env = RoboCasaToolEnvironment(tmp_path)
    env.reset(task_id="TurnOnElectricKettle", seed=benchmark_seed("", 0))
    yield env
    env.close()


def call(env, name, **arguments):
    return env.step([{"id": "c", "name": name, "arguments": arguments}])["results"][0]


def test_the_hand_goes_where_the_tools_say_and_turns(env):
    assert call(env, "move_to_pose", x=0.5, y=0.1, z=0.5, approach_pitch_deg=90, approach_yaw_deg=30)["ok"]
    assert np.allclose(env.episode.tcp, [0.5, 0.1, 0.5], atol=0.005)
    ahead = [math.cos(math.radians(30)), math.sin(math.radians(30)), 0.0]
    assert np.allclose(env.episode.rotation[:, 0], ahead, atol=0.05)
    for action in env.worker.actions:
        assert not action[:4].any() and action[4] == -1.0  # the base is never driven


def test_the_attempt_ends_with_the_benchmarks_own_test(env):
    assert not env.verify()["success"]
    call(env, "move_relative", dx=0.0, dy=0.0, dz=-0.4)
    assert env.verify()["success"]
    steps = env.episode.steps
    assert "attempt_over" in str(call(env, "move_relative", dx=0.0, dy=0.0, dz=0.1))
    assert env.episode.steps == steps


def test_the_step_limit_is_kept(env):
    call(env, "wait", seconds=10)
    assert env.episode.steps == env.episode.max_steps == 60
    assert env.verify()["verification"]["reason"] == "out of steps"


def test_a_blocked_hand_stops_pushing_and_says_so(env):
    result = call(env, "move_linear", x=0.9, y=0.0, z=0.6)
    assert "blocks" in str(result) and not result["data"]["reached"]
    env.worker.actions.clear()
    call(env, "wait", seconds=0.1)
    assert np.abs(env.worker.actions[-1][5:8]).max() < 0.05


def test_the_gripper_opens_closes_and_holds_in_between(env):
    assert env.episode.opening == 0.5
    call(env, "open_gripper")
    assert env.episode.opening == 1.0
    call(env, "set_gripper", open_percent=30)
    call(env, "wait", seconds=0.5)
    assert abs(env.episode.opening - 0.3) < 0.11
    call(env, "close_gripper")
    assert env.episode.opening == 0.0


def test_what_the_benchmark_cannot_do_is_refused(env):
    assert not call(env, "move_home")["ok"]
    assert "move_linear" in str(call(env, "move_joint", joint="joint2", position=10.0))
    assert not call(env, "solve_ik", x=2.0, y=0.0, z=0.3)["data"]["converged"]
    assert env.episode.steps == 0


def test_the_tools_see_three_colour_cameras_and_nothing_hidden(env):
    seen = json.dumps(env.reset(task_id="TurnOnElectricKettle", seed=1001)["messages"])
    call(env, "wait", seconds=0.1)
    for tool in ("get_environment_state", "get_robot_state", "get_robot_status", "get_tracked_objects"):
        seen += json.dumps(call(env, tool))
    assert SECRET not in seen
    names = [c["alias"] for c in env.app.cameras.list_cameras()]
    assert sorted(names) == ["overhead", "side", "wrist"]
    frame = env.app.cameras.capture("wrist", depth=True)
    assert frame.depth is None and frame.rgb.shape == (512, 512, 3)


def test_rotation_vector_takes_the_short_way():
    for vector in ([0.0, 0.0, 0.0], [0.3, -0.2, 0.1], [0.0, 0.0, 3.0], [1e-5, 0.0, 0.0]):
        assert np.allclose(rotation_vector(turned(vector)), vector, atol=1e-6)
    assert np.allclose(rotation_vector(turned([0.0, 0.0, 4.0])), [0.0, 0.0, 4.0 - 2 * math.pi])
    assert mat_to_quat(turned([0.0, 0.0, 4.0])) is not None


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
def test_the_whole_task_test_plays_and_films_it(env, tmp_path):
    starts = []

    def rollout(env, _loaded, *, task_id, seed, **_):
        env.reset(task_id=task_id, seed=seed)
        starts.append(env.episode.tcp[1])
        call(env, "move_relative", dx=0.0, dy=0.0, dz=0.05)
        bundle = env.verify()
        return {
            "language": "en", "segments": [], "tool_trace": [], "verification": bundle["verification"],
            "verification_bundle": bundle, "reward": 0.0, "robot_time_s": bundle["robot_time_s"],
        }  # fmt: skip

    summary = evaluate_tasks(
        env, None, GRPOConfig(), tmp_path / "out", tasks=["TurnOnToaster"], attempts=2, film=True,
        rollout=rollout, seeds=benchmark_seed,
    )  # fmt: skip
    assert summary["attempts"] == 2 and starts == pytest.approx([0.0, 0.001])
    assert (tmp_path / "out/TurnOnToaster/try_1/attempt.mp4").stat().st_size > 1000


@pytest.mark.skipif(not REAL, reason="ZION_ROBOCASA_PYTHON is not set")
def test_tool_calls_push_the_lever_of_a_real_toaster(tmp_path):
    env = RoboCasaToolEnvironment(tmp_path, python=REAL)
    try:
        env.reset(task_id="TurnOnToaster", seed=benchmark_seed("", 0))
        start = env.episode.tcp
        call(env, "close_gripper")
        there = {"x": 0.395, "y": -0.206, "approach_pitch_deg": 180, "approach_yaw_deg": 0}  # the model is never told
        call(env, "move_to_pose", z=0.46, **there)
        assert not env.verify()["success"]
        call(env, "move_linear", z=0.3, **there)
        assert env.verify()["success"]
        env.reset(task_id="TurnOnToaster", seed=benchmark_seed("", 0))
        assert np.allclose(env.episode.tcp, start, atol=1e-6) and env.episode.steps == 0
    finally:
        env.close()
