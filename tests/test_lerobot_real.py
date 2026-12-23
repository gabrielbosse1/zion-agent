"""The bridge against a real LeRobot installation. No robot is needed or opened.

Set ``ZION_LEROBOT_PYTHON`` to the Python of an environment that has LeRobot.
"""

from __future__ import annotations

import os
import subprocess
import time

import numpy as np
import pytest

from zion_agent.config import AppConfig
from zion_agent.lerobot_bridge.benchmarks import BenchmarkRunner
from zion_agent.lerobot_bridge.client import LeRobotWorker, WorkerError
from zion_agent.lerobot_bridge.datasets import DatasetBrowser
from zion_agent.robots.lerobot_adapter import LEROBOT_ROBOTS, needs_port
from zion_agent.robots.urdf_catalog import ARM_MODELS

PYTHON = os.environ.get("ZION_LEROBOT_PYTHON", "")
WRITE_RED_VIDEO = """
import sys, cv2, numpy as np
writer = cv2.VideoWriter(sys.argv[1], cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 240))
for _ in range(3000):  # LeRobot reads a file as fast as it can, and stops at its end
    writer.write(np.full((240, 320, 3), (0, 0, 200), np.uint8))  # OpenCV writes blue first
writer.release()
"""
# Policies too small to be useful, whose training data makes every action end up near 10.
MAKE_POLICIES = """
import sys, torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.factory import get_policy_class, make_policy_config, make_pre_post_processors
features = dict(
    input_features={
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(6,)),
        "observation.images.top": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 64, 64)),
    },
    output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(6,))},
    pretrained_backbone_weights=None, device="cpu",
)
small = dict(
    act=dict(dim_model=32, n_heads=2, dim_feedforward=32, n_encoder_layers=1, n_vae_encoder_layers=1,
             latent_dim=4, chunk_size=8, n_action_steps=5),
    diffusion=dict(down_dims=(16, 32), horizon=8, n_action_steps=4, num_train_timesteps=5, use_group_norm=True),
)
near = lambda low, high, mean, std, n: dict(
    min=torch.full((n,), low), max=torch.full((n,), high), mean=torch.full((n,), mean), std=torch.full((n,), std))
stats = {"action": near(9.9, 10.1, 10.0, 0.001, 6), "observation.state": near(-100.0, 100.0, 0.0, 50.0, 6)}
for name, options in small.items():
    config = make_policy_config(name, **features, **options)
    folder = f"{sys.argv[1]}/{name}"
    get_policy_class(name)(config).save_pretrained(folder)
    for processor in make_pre_post_processors(config, dataset_stats=stats):
        processor.save_pretrained(folder)
"""
MAKE_PUSHT_POLICY = """
import sys
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.factory import get_policy_class, make_policy_config, make_pre_post_processors
config = make_policy_config("act", device="cpu", pretrained_backbone_weights=None, dim_model=32, n_heads=2,
    dim_feedforward=32, n_encoder_layers=1, n_vae_encoder_layers=1, latent_dim=4, chunk_size=8, n_action_steps=8,
    input_features={"observation.state": PolicyFeature(type=FeatureType.STATE, shape=(2,)),
                    "observation.image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 96, 96))},
    output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(2,))})
get_policy_class("act")(config).save_pretrained(sys.argv[1])
for processor in make_pre_post_processors(config):
    processor.save_pretrained(sys.argv[1])
"""
# Two episodes of different length and colour, recorded the way LeRobot records.
MAKE_DATASET = """
import sys, numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
names = [f"{j}.pos" for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")]
joints = dict(dtype="float32", shape=(6,), names=names)
picture = dict(dtype="video", shape=(96, 128, 3), names=["height", "width", "channels"])
features = {"action": joints, "observation.state": joints, "observation.images.top": picture}
dataset = LeRobotDataset.create("local/test", fps=10, features=features, root=sys.argv[1], robot_type="so101_follower")
for length, colour, task in ((12, (200, 0, 0), "pick"), (20, (0, 0, 200), "place")):
    for i in range(length):
        dataset.add_frame({"action": np.full(6, i, np.float32), "observation.state": np.full(6, i + 0.5, np.float32),
                           "observation.images.top": np.full((96, 128, 3), colour, np.uint8), "task": task})
    dataset.save_episode()
dataset.finalize()
"""
# In LeRobot's repository, but not in the 0.7.1 package.
NOT_RELEASED = {"metal_follower"}
pytestmark = pytest.mark.skipif(not PYTHON, reason="ZION_LEROBOT_PYTHON is not set")


@pytest.fixture(scope="module")
def worker(tmp_path_factory):
    w = LeRobotWorker(PYTHON, log_path=tmp_path_factory.mktemp("w") / "lerobot.log", start_timeout_s=180)
    yield w
    w.close()


@pytest.fixture(scope="module")
def types(worker):
    return worker.call("robot_types", timeout_s=180)


def test_known_robot_types_exist_in_lerobot(types):
    offered = set(types["types"]) | set(types["unavailable"])
    known = {t for t, spec in LEROBOT_ROBOTS.items() if spec.supported}
    assert known - offered <= NOT_RELEASED, types["unavailable"]


@pytest.mark.parametrize("name", sorted(n for n in ARM_MODELS if not n.startswith("bi_")))
def test_catalogue_joints_are_lerobots_joints(worker, types, name):
    robot_type, _, side = name.partition("/")
    if robot_type in NOT_RELEASED and robot_type not in types["types"]:
        pytest.skip(f"{robot_type} is not in this LeRobot release")
    options = {"port": "/dev/null", **({"side": side} if side else {})}
    joints = worker.call("robot_describe", timeout_s=60, robot_type=robot_type, options=options)["joints"]
    assert [j.robot for j in ARM_MODELS[name].joints] == [j for j in joints if j != "gripper"]


def test_every_supported_robot_can_be_described(worker, types):
    """With only its address, or its port when the interface asks for one. LeKiwi must not claim a webcam."""
    for name, spec in LEROBOT_ROBOTS.items():
        if not spec.supported or name not in types["types"]:
            continue
        declared = {o["name"] for o in types["types"][name]["options"]}
        assert needs_port(name) == ("port" in declared), name
        options = {"port": "/dev/null"} if needs_port(name) else {"remote_ip": "192.0.2.1"}
        options |= {"side": "left"} if name == "openarm_follower" else {}
        assert worker.call("robot_describe", timeout_s=60, robot_type=name, options=options)["joints"], name


@pytest.mark.parametrize("robot_type", ["so101_follower", "koch_follower", "omx_follower", "yam_follower"])
def test_uncalibrated_robot_is_refused_without_opening_its_port(worker, types, tmp_path, robot_type):
    with pytest.raises(WorkerError) as err:
        worker.call(
            "robot_connect",
            timeout_s=60,
            key="arm",
            robot_type=robot_type,
            robot_id="arm",
            calibration_dir=str(tmp_path),
            options={"port": "/dev/no-such-port"},
        )
    assert err.value.code == "calibration_required"


def test_camera_types_and_search(worker):
    types = worker.call("camera_types", timeout_s=60)["types"]
    assert {"opencv", "intelrealsense", "zmq"} <= set(types)
    assert isinstance(worker.call("camera_find", timeout_s=60)["cameras"], list)


def test_video_file_is_read_through_the_opencv_camera(worker, tmp_path):
    path = str(tmp_path / "video.avi")
    subprocess.run([PYTHON, "-c", WRITE_RED_VIDEO, path], check=True, timeout=60)
    options = {"index_or_path": path, "warmup_s": 0}
    reply = worker.call("camera_read", timeout_s=60, key="v", camera_type="opencv", options=options, width=160)
    worker.call("camera_close", key="v")
    assert reply["rgb"].shape == (120, 160, 3) and reply["device_size"] == [320, 240]
    red, green, blue = reply["rgb"][60, 80]
    assert red > 150 and green < 60 and blue < 60


@pytest.fixture(scope="module")
def policies(tmp_path_factory):
    folder = tmp_path_factory.mktemp("policies")
    subprocess.run([PYTHON, "-c", MAKE_POLICIES, str(folder)], check=True, timeout=240)
    return folder


def test_every_policy_type_is_offered(worker):
    known = set(worker.call("policy_types", timeout_s=120))
    assert {"act", "diffusion", "smolvla", "pi0", "pi05", "groot", "vqbet"} <= known


@pytest.mark.parametrize("name,rows", [("act", 5), ("diffusion", 1)])
def test_policy_is_loaded_and_predicts(worker, policies, name, rows):
    spec = worker.call("policy_load", timeout_s=240, path=str(policies / name), device="cpu")
    assert (spec["type"], spec["state_dim"], spec["action_dim"]) == (name, 6, 6)
    assert spec["images"] == {"observation.images.top": [3, 64, 64]} and spec["other_inputs"] == []
    worker.call("policy_reset")
    for _ in range(3):
        images = {"observation.images.top": np.zeros((64, 64, 3), np.uint8)}
        actions = worker.call("policy_predict", timeout_s=60, images=images, state=np.zeros(6, np.float32), task="x")
        assert actions.shape == (rows, 6) and np.allclose(actions, 10.0, atol=0.2)


def test_missing_policy_is_explained(worker, tmp_path):
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(WorkerError) as err:
        worker.call("policy_load", timeout_s=60, path=str(tmp_path), device="cpu")
    assert err.value.code == "load_failed"


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    folder = tmp_path_factory.mktemp("datasets") / "test"
    subprocess.run([PYTHON, "-c", MAKE_DATASET, str(folder)], check=True, timeout=240)
    return str(folder)


def test_dataset_is_described_and_read_by_episode(worker, dataset):
    browser = DatasetBrowser(AppConfig(), worker)
    info = browser.describe(dataset)
    assert (info["fps"], info["total_episodes"], info["total_frames"]) == (10.0, 2, 32)
    assert info["cameras"] == ["observation.images.top"] and info["action_names"][0] == "shoulder_pan.pos"
    assert info["episodes"][1] == {"index": 1, "length": 20, "tasks": ["place"]}
    assert browser.describe(dataset, offset=1)["episodes"] == info["episodes"][1:]
    data = browser.episode(dataset, 1)
    assert data["actions"].shape == (20, 6) and data["actions"][3, 0] == 3.0 and data["states"][3, 0] == 3.5
    with pytest.raises(WorkerError, match="no episode 7"):
        browser.episode(dataset, 7)


def test_dataset_pictures_belong_to_the_episode(worker, dataset):
    browser = DatasetBrowser(AppConfig(), worker)
    for episode, channel in ((1, 2), (0, 0)):
        pictures = browser.frames(dataset, episode, 9, ["observation.images.top"], count=8, width=64)
        top = pictures["observation.images.top"]
        assert top.shape == (3 if episode == 0 else 8, 48, 64, 3)
        assert top[..., channel].min() > 150 and np.delete(top, channel, axis=3).max() < 60


def test_simulations_are_listed_and_a_benchmark_runs(worker, tmp_path):
    config = AppConfig()
    config.storage.data_dir = str(tmp_path)
    config.lerobot.python = PYTHON
    runner = BenchmarkRunner(config, worker)
    types = runner.environments()["types"]
    assert {"pusht", "aloha", "libero", "metaworld"} <= set(types)
    policy = tmp_path / "policy"
    subprocess.run([PYTHON, "-c", MAKE_PUSHT_POLICY, str(policy)], check=True, timeout=240)
    run = runner.start(str(policy), "pusht", device="cpu", episodes=1, options={"episode_length": 10})
    deadline = time.monotonic() + 240
    while (record := runner.get(run["id"]))["state"] == "running" and time.monotonic() < deadline:
        time.sleep(1.0)
    runner.close()
    assert record["state"] == "finished", (runner.folder / run["id"] / "log.txt").read_text()[-3000:]
    assert record["success_percent"] == 0.0 and record["videos"]
