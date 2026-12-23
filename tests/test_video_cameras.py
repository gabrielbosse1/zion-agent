"""Webcams and network cameras without LeRobot. The webcam is a stand-in; the network stream is real, on this computer."""

from __future__ import annotations

import io
import json
import threading
import time
from base64 import b64encode
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import numpy as np
import pytest

from zion_agent.cameras import video
from zion_agent.cameras.base import CameraError
from zion_agent.cameras.manager import CameraManager
from zion_agent.cameras.video import stream_address
from zion_agent.config import AppConfig, CameraSetupEntry
from zion_agent.lerobot_bridge.client import LeRobotWorker


class Devices:
    """The part of OpenCV the driver uses. Pictures are blue, green, red, as in OpenCV."""

    CAP_PROP_OPEN_TIMEOUT_MSEC, CAP_PROP_READ_TIMEOUT_MSEC, CAP_FFMPEG, CAP_V4L2 = 53, 54, 1900, 200
    CAP_PROP_FRAME_WIDTH, CAP_PROP_FRAME_HEIGHT, CAP_PROP_FPS, CAP_PROP_FOURCC = 3, 4, 5, 6

    def __init__(self):
        self.plugged = {0: (200, 100, 10), 1: (200, 100, 11)}
        self.log: list[tuple] = []

    @staticmethod
    def VideoWriter_fourcc(*letters):
        return "".join(letters)

    def VideoCapture(self, device, *_args):
        devices = self

        class Capture:
            def isOpened(self):
                return device in devices.plugged

            def read(self):
                time.sleep(0.005)
                if device not in devices.plugged:
                    return False, None
                image = np.zeros((480, 640, 3), np.uint8)
                image[:] = devices.plugged[device]
                image[0, 0] = 255  # marks the top left corner
                return True, image

            def set(self, prop, value):
                devices.log.append(("set", prop, value))

            def release(self):
                devices.log.append(("close", device))

        self.log.append(("open", device))
        return Capture()


@pytest.fixture
def manager(tmp_path):
    m = CameraManager(AppConfig())
    m.cv2_module = Devices()
    m.lerobot_worker = LeRobotWorker(log_path=tmp_path / "x.log")
    m.config.cameras.open_timeout_s = 3.0
    yield m
    m.close_all()


def webcam(name="cam", device=0, **fields):
    options = {"device": device, **fields.pop("options", {})}
    return CameraSetupEntry(name=name, camera_id=name, type="usb", options=options, **fields)


def closed(manager):
    return [entry for entry in manager.cv2_module.log if entry[0] == "close"]


def test_a_webcam_works_without_lerobot(manager):
    result = manager.configure_usb_cameras([webcam(device="0", robot_id="arm"), webcam("side", 1)])
    assert result["ok"], result
    frame = manager.capture("cam", width=640, height=480)
    assert frame.rgb.shape == (480, 640, 3) and frame.rgb[5, 5].tolist() == [10, 100, 200]  # red first
    assert manager.capture("side").rgb[5, 5].tolist() == [11, 100, 200]
    meta = manager.get_meta("cam")
    assert meta["connected"] and meta["robot_id"] == "arm" and not meta["supports_depth"]
    small = manager.capture("cam", width=200, height=200)
    assert small.rgb.shape == (150, 200, 3) and small.extra["device_size"] == [640, 480]
    assert manager.capture("cam", width=1920, height=1080).rgb.shape == (480, 640, 3)


def test_every_picture_is_taken_after_it_was_asked_for(manager):
    manager.configure_usb_cameras([webcam()])
    for _ in range(3):
        asked = time.time()
        assert manager.capture("cam").ts >= asked - 0.01


def test_size_format_and_rotation_reach_the_camera(manager):
    options = {"pixel_format": "mjpg", "rotation": 90}
    assert manager.configure_usb_cameras([webcam(width=1280, height=720, fps=30, options=options)])["ok"]
    assert [entry[1:] for entry in manager.cv2_module.log if entry[0] == "set"] == [
        (Devices.CAP_PROP_FOURCC, "MJPG"),
        (Devices.CAP_PROP_FRAME_WIDTH, 1280),
        (Devices.CAP_PROP_FRAME_HEIGHT, 720),
        (Devices.CAP_PROP_FPS, 30.0),
    ]
    turned = manager.capture("cam").rgb
    assert turned.shape == (640, 480, 3) and turned[0, -1].tolist() == [255, 255, 255]  # clockwise


def test_an_unread_camera_closes_and_opens_again(manager):
    manager.config.cameras.idle_close_s = 0.2
    manager.configure_usb_cameras([webcam()])
    end = time.monotonic() + 5
    while not closed(manager) and time.monotonic() < end:
        time.sleep(0.02)
    assert closed(manager) and manager.get_meta("cam")["connected"]
    assert manager.capture("cam").has_rgb


def test_an_unplugged_camera_is_reported_and_comes_back(manager):
    result = manager.configure_usb_cameras([webcam(), webcam("gone", 7)])
    assert len(result["errors"]) == 1 and "gone: 7 did not open" in result["errors"][0]
    colour = manager.cv2_module.plugged.pop(0)
    with pytest.raises(CameraError) as lost:
        for _ in range(50):
            manager.capture("cam")
    assert lost.value.code in ("disconnected", "not_connected")
    assert not manager.get_meta("cam")["connected"] and manager.get_meta("cam")["last_error"]
    manager.cv2_module.plugged[0] = colour
    assert manager.capture("cam").has_rgb and manager.get_meta("cam")["connected"]


def test_a_removed_camera_is_released(manager):
    manager.configure_usb_cameras([webcam()])
    manager.configure_usb_cameras([webcam("other", 1)])
    assert ("close", 0) in manager.cv2_module.log
    assert not [t for t in threading.enumerate() if t.name == "camera-cam"]


def test_wrong_options_are_explained(manager):
    rows = [
        webcam("a", options={"zoom": 2}),
        webcam("b", options={"rotation": 45}),
        webcam("c", options={"pixel_format": "JPEG2"}),
        webcam("d", device=None),
    ]
    errors = manager.configure_usb_cameras(rows)["errors"]
    for error, words in zip(errors, ("no option zoom", "0, 90, 180 or 270", "four letters", "Choose the device")):
        assert words in error


def test_search_finds_webcams_without_opening_them(manager, tmp_path, monkeypatch):
    names = [("video0", "Webcam", 0), ("video1", "Webcam", 1), ("video2", "Intel(R) RealSense(TM)", 0)]
    for device, name, index in names:
        (tmp_path / "class" / device).mkdir(parents=True)
        (tmp_path / "class" / device / "name").write_text(f"{name}\n")
        (tmp_path / "class" / device / "index").write_text(f"{index}\n")
    monkeypatch.setattr(video, "VIDEO_CLASS", tmp_path / "class")
    monkeypatch.setattr(video, "STABLE_NAMES", ())
    monkeypatch.setattr(video.sys, "platform", "linux")
    monkeypatch.chdir(tmp_path)  # no .venv-lerobot here
    found = manager.discover(rs_module=SimpleNamespace())
    (row,) = [c for c in found["cameras"] if c["type"] == "usb"]
    assert row["camera_id"] == "usb:video0" and row["options"] == {"device": "/dev/video0"} and row["name"] == "Webcam"
    assert not manager.cv2_module.log
    assert not [p for p in found["problems"] if "LeRobot" in p]  # a webcam does not need it

    monkeypatch.setattr(video.sys, "platform", "darwin")
    found = manager.discover(rs_module=SimpleNamespace())["cameras"]
    assert [c["options"] for c in found if c["type"] == "usb"] == [{"device": 0}, {"device": 1}]


def test_a_login_comes_from_the_environment_and_is_never_saved(monkeypatch):
    monkeypatch.setenv("BENCH_CAMERA", "me:p@ss/word")
    options = {"address": "rtsp://192.0.2.10:554/live?x=1", "login_variable": "BENCH_CAMERA"}
    assert stream_address(options) == "rtsp://me:p%40ss%2Fword@192.0.2.10:554/live?x=1"
    for wrong, words in (
        ({"address": "rtsp://me:secret@192.0.2.10/live"}, "Remove the login"),
        ({"address": "/etc/passwd"}, "must look like"),
        ({"address": "file:///etc/passwd"}, "must look like"),
        ({"address": "rtsp://192.0.2.10", "login_variable": "NOT_SET"}, "NOT_SET must hold"),
    ):
        with pytest.raises(CameraError, match=words) as refused:
            stream_address(wrong)
        assert "secret" not in refused.value.message


def test_a_network_camera_is_read_with_opencv(manager, monkeypatch):
    pytest.importorskip("cv2")
    from PIL import Image

    picture = io.BytesIO()
    Image.new("RGB", (320, 240), (200, 30, 30)).save(picture, format="JPEG", quality=95)
    asked: list[str | None] = []

    class Stream(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            asked.append(self.headers.get("Authorization"))
            if asked[-1] != "Basic " + b64encode(b"me:secret").decode():
                self.send_response(401)
                self.send_header("WWW-Authenticate", 'Basic realm="camera"')
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            data = picture.getvalue()
            try:
                while True:
                    head = f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(data)}\r\n\r\n"
                    self.wfile.write(head.encode() + data + b"\r\n")
                    time.sleep(0.02)
            except OSError:
                pass  # the camera closed

    server = ThreadingHTTPServer(("127.0.0.1", 0), Stream)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    manager.cv2_module = None
    manager.config.cameras.open_timeout_s = 20.0
    monkeypatch.setenv("BENCH_CAMERA", "me:secret")
    address = f"http://127.0.0.1:{server.server_address[1]}/video.mjpg"
    try:
        options = {"address": address, "login_variable": "BENCH_CAMERA"}
        row = CameraSetupEntry(name="bench", camera_id="bench", type="stream", options=options)
        result = manager.configure_usb_cameras([row])
        assert result["ok"], result
        frame = manager.capture("bench")
        assert frame.rgb.shape == (240, 320, 3)
        red, green, blue = frame.rgb[120, 160].tolist()
        assert red > 170 and green < 60 and blue < 60
        shown = json.dumps([manager.get_meta("bench"), manager.config.to_dict()], default=str)
        assert "secret" not in shown
        manager.configure_usb_cameras([])
        monkeypatch.setenv("BENCH_CAMERA", "me:wrong")
        refused = manager.configure_usb_cameras([row])["errors"][0]
        assert "did not open" in refused and "wrong" not in refused
    finally:
        manager.configure_usb_cameras([])
        server.shutdown()
        server.server_close()


def test_one_picture_of_a_stereo_camera_is_used(manager):
    manager.configure_usb_cameras(
        [webcam("left", options={"view": "left"}), webcam("right", options={"view": "right"})]
    )
    left, right = (manager.capture(c, width=640, height=480).rgb for c in ("left", "right"))
    assert left.shape == right.shape == (480, 320, 3)
    assert left[0, 0].tolist() == [255, 255, 255] and right[0, 0].tolist() == [10, 100, 200]  # the marked corner
    assert "left, right" in manager.configure_usb_cameras([webcam(options={"view": "top"})])["errors"][0]


def test_grey_and_transparent_pictures_become_colour():
    grey = np.full((2, 4), 7, np.uint8)
    for picture in (grey, grey[..., None]):
        assert video._as_rgb(picture).shape == (2, 4, 3) and (video._as_rgb(picture) == 7).all()
    assert video._as_rgb(np.full((2, 4, 4), (1, 2, 3, 255), np.uint8))[0, 0].tolist() == [3, 2, 1]
