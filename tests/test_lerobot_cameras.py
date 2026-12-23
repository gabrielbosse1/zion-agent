"""Cameras read through the LeRobot worker. The webcams are files; no physical camera is used."""

from __future__ import annotations

import json
import sys
import time

import pytest

from test_lerobot_bridge import FAKE
from zion_agent.cameras.base import CameraError
from zion_agent.cameras.manager import CameraManager
from zion_agent.config import AppConfig, CameraSetupEntry
from zion_agent.lerobot_bridge.client import LeRobotWorker


@pytest.fixture(scope="module")
def worker(tmp_path_factory):
    w = LeRobotWorker(
        sys.executable,
        log_path=tmp_path_factory.mktemp("w") / "lerobot.log",
        min_free_memory_mb=0,
        idle_stop_s=0,
        env={"PYTHONPATH": str(FAKE)},
    )
    yield w
    w.close()


@pytest.fixture
def manager(worker):
    m = CameraManager(AppConfig())
    m.lerobot_worker = worker
    yield m
    m.close_all()


def webcam(tmp_path, name, color=(10, 20, 30), **fields):
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps({"color": color, "log": []}))
    return CameraSetupEntry(name=name, camera_id=name, type="opencv", options={"index_or_path": str(path)}, **fields)


def log(tmp_path, name):
    return json.loads((tmp_path / f"{name}.json").read_text())["log"]


def test_many_cameras_each_return_their_own_picture(manager, tmp_path):
    rows = [webcam(tmp_path, f"cam{i}", (i, 100 + i, 200), robot_id="arm") for i in range(12)]
    result = manager.configure_usb_cameras(rows)
    assert result["ok"] and len(result["cameras"]) == 12
    for i in range(12):
        frame = manager.capture(f"cam{i}")
        assert frame.rgb[0, 0].tolist() == [i, 100 + i, 200]  # red first
        assert frame.intrinsics is None and frame.depth is None
    assert manager.get_meta("cam3")["robot_id"] == "arm" and manager.get_meta("cam3")["connected"]


def test_picture_is_scaled_down_without_distortion_and_never_up(manager, tmp_path):
    manager.configure_usb_cameras([webcam(tmp_path, "cam")])
    small = manager.capture("cam", width=200, height=200)
    assert small.rgb.shape == (150, 200, 3) and small.extra["device_size"] == [640, 480]
    assert manager.capture("cam", width=1920, height=1080).rgb.shape == (480, 640, 3)


def test_unread_camera_closes_and_opens_again(manager, tmp_path):
    manager.config.cameras.idle_close_s = 0.3
    manager.configure_usb_cameras([webcam(tmp_path, "cam")])
    end = time.monotonic() + 5
    while log(tmp_path, "cam") != ["open", "close"] and time.monotonic() < end:
        time.sleep(0.05)
    assert log(tmp_path, "cam") == ["open", "close"]
    assert manager.capture("cam").has_rgb
    assert log(tmp_path, "cam")[:3] == ["open", "close", "open"]


def test_unplugged_camera_is_reported_and_comes_back(manager, tmp_path):
    good, bad = webcam(tmp_path, "good"), webcam(tmp_path, "bad")
    (tmp_path / "bad.json").unlink()
    result = manager.configure_usb_cameras([good, bad])
    assert not result["ok"] and len(result["errors"]) == 1 and "bad" in result["errors"][0]
    meta = manager.get_meta("bad")
    assert meta["connected"] is False and "could not be opened" in meta["last_error"]
    assert manager.capture("good").has_rgb
    webcam(tmp_path, "bad")
    assert manager.capture("bad").has_rgb and manager.get_meta("bad")["connected"]
    (tmp_path / "bad.json").unlink()
    with pytest.raises(CameraError) as err:
        manager.capture("bad")
    assert err.value.code == "disconnected" and not manager.get_meta("bad")["connected"]


def test_new_setup_releases_the_cameras_it_drops(manager, tmp_path):
    manager.configure_usb_cameras([webcam(tmp_path, "old")])
    manager.configure_usb_cameras([webcam(tmp_path, "new")])
    assert log(tmp_path, "old") == ["open", "close"]
    assert [c["camera_id"] for c in manager.list_cameras()] == ["new"]


def test_discovery_returns_rows_ready_to_configure(manager):
    found = manager.discover()
    row = next(c for c in found["cameras"] if c["type"] == "opencv")
    assert row["camera_id"] == "opencv:video77" and row["options"] == {"index_or_path": "/dev/video77"}
    assert row["name"] == "Webcam" and row["detail"] == "640"


def test_discovery_without_lerobot_says_why(manager, tmp_path):
    manager.lerobot_worker = LeRobotWorker("/no/such/python", log_path=tmp_path / "x.log")
    assert any("LeRobot" in p for p in manager.discover()["problems"])


def test_unknown_type_and_option_are_explained(manager, tmp_path):
    row = webcam(tmp_path, "cam")
    row.options["zoom"] = 2
    other = CameraSetupEntry(name="x", camera_id="x", type="thermal")
    errors = manager.configure_usb_cameras([row, other])["errors"]
    assert "no option zoom" in errors[0] and "no camera type 'thermal'" in errors[1]


def test_camera_type_and_options_survive_saving(tmp_path):
    config = AppConfig()
    config.source_setup.usb_cameras = [webcam(tmp_path, "cam")]
    loaded = AppConfig.from_dict(config.to_dict()).source_setup.usb_cameras[0]
    assert loaded == config.source_setup.usb_cameras[0]
