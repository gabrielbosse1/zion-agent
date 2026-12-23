"""The bridge against a real LeRobot installation. No robot is needed or opened.

Set ``ZION_LEROBOT_PYTHON`` to the Python of an environment that has LeRobot.
"""

from __future__ import annotations

import os
import subprocess

import pytest

from zion_agent.lerobot_bridge.client import LeRobotWorker, WorkerError
from zion_agent.robots.lerobot_adapter import LEROBOT_ROBOTS
from zion_agent.robots.urdf_catalog import ARM_MODELS

PYTHON = os.environ.get("ZION_LEROBOT_PYTHON", "")
WRITE_RED_VIDEO = """
import sys, cv2, numpy as np
writer = cv2.VideoWriter(sys.argv[1], cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 240))
for _ in range(3000):  # LeRobot reads a file as fast as it can, and stops at its end
    writer.write(np.full((240, 320, 3), (0, 0, 200), np.uint8))  # OpenCV writes blue first
writer.release()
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
