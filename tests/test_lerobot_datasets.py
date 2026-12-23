"""Replaying recorded episodes and running benchmarks. The dataset and the simulation are stand-ins here;
``test_lerobot_real.py`` reads a real LeRobot dataset."""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import pytest

from test_policies import SO101, Arm, Cameras
from zion_agent.config import AppConfig
from zion_agent.lerobot_bridge.benchmarks import BenchmarkRunner, _progress
from zion_agent.lerobot_bridge.client import WorkerError
from zion_agent.robots.base import CommandResult
from zion_agent.vla.base import VLAError
from zion_agent.vla.manager import VLAManager


class RecordedArm(Arm):
    def command_joints(self, targets, **_):
        if self.error:
            return CommandResult(ok=False, message=self.error, error={"code": self.error})
        self.start = dict(targets)
        return CommandResult(ok=True)


class Worker:
    """Answers like the process that reads datasets."""

    names = [f"{j}.pos" for j in SO101]
    actions = np.arange(24, dtype=np.float32).reshape(4, 6)

    def call(self, op, *, timeout_s=None, **args):
        if args["path"] == "a/missing":
            raise WorkerError("not_available", "a/missing could not be opened")
        if op == "dataset_describe":
            return {"path": args["path"], "fps": 50.0, "action_names": self.names, "robot_type": "so101_follower"}
        assert op == "dataset_episode" and args["episode"] == 2
        return {"timestamps": np.arange(4) / 50.0, "actions": self.actions}


@pytest.fixture
def replay():
    arm = RecordedArm()
    m = VLAManager(AppConfig(), context_provider=lambda: {"robots": {"main": arm}, "cameras": Cameras()})
    m.lerobot_worker = Worker()
    return m, arm


def test_recorded_episode_moves_the_robot_in_order(replay):
    m, arm = replay
    m.cfg.chunk_size = 1  # a policy setting, which must not cut a recording
    record = m.wait(m.start_replay("a/pick", 2)["execution_id"], timeout_s=10)
    assert record["state"] == "succeeded" and record["needs_verification"], record
    assert record["message"] == "Replayed 4 of 4 recorded steps."
    assert arm.start["shoulder_pan"] == 0  # reached at normal speed before the recording starts
    assert [s["shoulder_pan"] for s in arm.sent] == [0, 6, 12, 18]


def test_replay_can_be_slower_but_not_faster(replay):
    m, _ = replay
    started = time.monotonic()
    m.wait(m.start_replay("a/pick", 2, speed=0.25)["execution_id"], timeout_s=10)
    assert time.monotonic() - started >= 4 / 50 / 0.25
    with pytest.raises(VLAError, match="speed"):
        m.start_replay("a/pick", 2, speed=2.0)


def test_replay_problems_are_explained(replay):
    m, arm = replay
    with pytest.raises(VLAError, match="could not be opened") as err:
        m.start_replay("a/missing", 2)
    assert err.value.code == "unavailable"
    arm.error = "estop_latched"
    record = m.wait(m.start_replay("a/pick", 2)["execution_id"], timeout_s=10)
    assert record["error"]["details"]["code"] == "estop_latched" and arm.sent == []
    m.lerobot_worker.names = ["x", "y", "z", "a", "b", "c"]
    arm.error = None
    record = m.wait(m.start_replay("a/pick", 2)["execution_id"], timeout_s=10)
    assert record["error"]["code"] == "invalid_binding" and arm.sent == []


EVAL = """
import json, pathlib, sys, time
args = dict(a[2:].split("=", 1) for a in sys.argv[1:])
print("Stepping through eval batches:  33%|███       | 1/3 [00:09<00:18,  9.0s/it]", end="\\r", flush=True)
print("Running rollout with at most 300 steps:  15%|█▌        | 45/300 [00:02<00:11]", end="\\r", flush=True)
if args["env.type"] == "slow":
    time.sleep(60)
if args["env.type"] == "broken":
    sys.exit("No module named gym_broken")
out = pathlib.Path(args["output_dir"])
(out / "videos" / "pusht_0").mkdir(parents=True)
(out / "videos" / "pusht_0" / "eval_episode_0.mp4").write_bytes(b"")
overall = {"pc_success": 66.7, "pc_success_ci95": [20.8, 93.9], "n_episodes": 3, "args": args}
(out / "eval_info.json").write_text(json.dumps({"overall": overall}))
"""


@pytest.fixture
def runner(tmp_path):
    config = AppConfig()
    config.storage.data_dir = str(tmp_path)
    config.vla.required_free_ram_mb = 0
    r = BenchmarkRunner(config, command=[sys.executable, "-c", EVAL])
    yield r
    r.close()


def wait(runner, run):
    deadline = time.monotonic() + 10
    while (record := runner.get(run["id"]))["state"] == "running" and time.monotonic() < deadline:
        time.sleep(0.02)
    return record


def test_benchmark_reports_the_simulations_result(runner):
    run = runner.start("a/policy", "pusht", revision="abc", episodes=3, options={"task": "PushT-v0", "fps": 10})
    record = wait(runner, run)
    assert record["state"] == "finished" and record["success_percent"] == 66.7 and record["episodes_run"] == 3
    assert record["success_interval"] == [20.8, 93.9] and record["videos"][0].endswith("eval_episode_0.mp4")
    info = json.loads((runner.folder / run["id"] / "output" / "eval_info.json").read_text())
    args = info["overall"]["args"]
    assert args["policy.path"] == "a/policy" and args["policy.pretrained_revision"] == "abc"
    assert args["env.task"] == "PushT-v0" and args["eval.n_episodes"] == "3" and args["eval.use_async_envs"] == "false"
    assert [r["id"] for r in BenchmarkRunner(runner.config).list()] == [run["id"]]  # kept after a restart


def test_a_simulation_server_and_camera_names_reach_lerobot(runner):
    def arguments(*run, **settings):
        record = wait(runner, runner.start(*run, **settings))
        return record, json.loads((runner.folder / record["id"] / "output" / "eval_info.json").read_text())["overall"][
            "args"
        ]

    names = {"observation.image": "observation.images.top"}
    server = {"server.endpoint": "tcp/127.0.0.1:7448"}
    record, args = arguments("a/policy", "metaworld", options=server, cameras=names, max_steps=5)
    assert args["env.server.endpoint"] == "tcp/127.0.0.1:7448" and args["eval.max_episode_steps"] == "5"
    assert json.loads(args["rename_map"]) == record["cameras"] == names
    _, args = arguments("lerobot/smolvla_metaworld", "metaworld")  # LeRobot's own policy needs no typing
    assert json.loads(args["rename_map"]) == {"observation.image": "observation.images.camera1"}
    _, args = arguments("a/policy", "metaworld")
    assert "rename_map" not in args and "eval.max_episode_steps" not in args


def test_progress_counts_episodes_and_tasks_but_not_steps(tmp_path):
    bar = "Stepping through eval batches:  50%|█████     | {}/2 [00:33<00:33, 33.58s/it, running_success_rate=0.0%]\r"
    steps = "Running rollout with at most 520 steps:  40%|████      | 208/520 [00:03<00:05]\r"
    log = tmp_path / "log.txt"
    assert _progress(log) == {"progress": None, "task_number": 1}
    log.write_text(bar.format(0) + steps, encoding="utf-8")
    assert _progress(log) == {"progress": [0, 2], "task_number": 1}
    log.write_text("".join(bar.format(n) + steps for n in (0, 1, 2, 2, 0, 1)), encoding="utf-8")
    assert _progress(log) == {"progress": [1, 2], "task_number": 2}


class PlainLibero:
    """LeRobot's environment with a real robot among the simulations, and the original LIBERO."""

    def call(self, op, *, timeout_s=None):
        types = {name: {"options": []} for name in ("gym_manipulator", "pusht", "unitree_g1_mujoco")}
        return {"env_types": {"types": types, "unavailable": {}}, "libero_plus_installed": False}[op]


def test_what_is_not_the_named_simulation_is_refused(runner):
    runner.worker = PlainLibero()
    assert list(runner.environments()["types"]) == ["pusht"]
    for name, why in (("gym_manipulator", "real robot"), ("unitree_g1_mujoco", "without a task")):
        with pytest.raises(WorkerError, match=why):
            runner.start("a/policy", name)
    with pytest.raises(WorkerError) as err:  # LeRobot would run the original and call it LIBERO-plus
        runner.start("a/policy", "libero_plus")
    assert err.value.code == "wrong_simulation" and runner.list() == []
    run = runner.start("a/policy", "libero_plus", options={"server.endpoint": "tcp/127.0.0.1:7448"})
    assert wait(runner, run)["state"] == "finished"


def test_failed_benchmark_says_why(runner):
    record = wait(runner, runner.start("a/policy", "broken"))
    assert record["state"] == "failed" and "gym_broken" in record["message"]


def test_one_benchmark_at_a_time_and_it_can_be_stopped(runner):
    run = runner.start("a/policy", "slow")
    with pytest.raises(WorkerError) as err:
        runner.start("a/policy", "pusht")
    assert err.value.code == "busy"
    deadline = time.monotonic() + 5
    while not runner.get(run["id"])["progress"] and time.monotonic() < deadline:
        time.sleep(0.02)
    assert runner.get(run["id"])["progress"] == [1, 3]
    runner.stop()
    time.sleep(0.1)
    assert runner.get(run["id"])["state"] == "stopped"


def test_benchmark_refuses_what_is_unsafe_or_cannot_fit(runner):
    with pytest.raises(WorkerError) as err:
        runner.start("a/policy", "envhub", options={"hub_path": "a/b", "trust_remote_code": True})
    assert err.value.code == "untrusted_code"
    with pytest.raises(WorkerError, match="not a valid name"):
        runner.start("a/policy", "pusht", options={"task=x --policy.path": 1})
    runner.config.vla.required_free_ram_mb = 10**9
    with pytest.raises(WorkerError) as err:
        runner.start("a/policy", "pusht")
    assert err.value.code == "low_memory" and runner.list() == []
