"""The RealSense source with Intel's own library and its software device. No camera is needed."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from zion_agent.cameras.base import CameraError
from zion_agent.cameras.realsense import RealSenseCameraSource

rs = pytest.importorskip("pyrealsense2")

WIDTH, HEIGHT = 640, 480
DEPTH_UNIT_M = 0.0001  # not the usual millimetre, as on some models
NEAR_M, FAR_M = 0.5, 2.0
DEPTH_FOCAL, COLOR_FOCAL = 400.0, 600.0


def _stream(kind, pixel_format, size, focal, uid):
    lens = rs.intrinsics()
    lens.width, lens.height, lens.ppx, lens.ppy = WIDTH, HEIGHT, WIDTH / 2, HEIGHT / 2
    lens.fx = lens.fy = focal
    lens.model = rs.distortion.none
    stream = rs.video_stream()
    stream.type, stream.index, stream.uid, stream.fmt, stream.bpp = kind, 0, uid, pixel_format, size
    stream.width, stream.height, stream.fps, stream.intrinsics = WIDTH, HEIGHT, 30, lens
    return stream


class SoftCamera:
    """A device whose depth lens is wider than its colour lens. The left half of the depth is far, the right near.

    The library's pipeline does not take software devices everywhere, so a small one stands in for it.
    """

    def __init__(self):
        self.plugged = True
        self.device = rs.software_device()
        for name, value in (("name", "Soft"), ("serial_number", "777"), ("usb_type_descriptor", "3.2")):
            self.device.register_info(getattr(rs.camera_info, name), value)
        self.device.register_info(rs.camera_info.firmware_version, "1")
        self.sensors = [self.device.add_sensor("Stereo Module"), self.device.add_sensor("RGB Camera")]
        self.profiles = [
            self.sensors[0].add_video_stream(_stream(rs.stream.depth, rs.format.z16, 2, DEPTH_FOCAL, 1)),
            self.sensors[1].add_video_stream(_stream(rs.stream.color, rs.format.rgb8, 3, COLOR_FOCAL, 2)),
        ]
        self.sensors[0].add_read_only_option(rs.option.depth_units, DEPTH_UNIT_M)
        same_place = rs.extrinsics()
        same_place.rotation, same_place.translation = [1, 0, 0, 0, 1, 0, 0, 0, 1], [0, 0, 0]
        self.profiles[0].register_extrinsics_to(self.profiles[1], same_place)
        depth = np.full((HEIGHT, WIDTH), round(NEAR_M / DEPTH_UNIT_M), np.uint16)
        depth[:, : WIDTH // 4] = round(FAR_M / DEPTH_UNIT_M)
        self.pictures = [depth, np.full((HEIGHT, WIDTH, 3), (200, 20, 10), np.uint8)]

    def module(self):
        names = {k: getattr(rs, k) for k in dir(rs) if not k.startswith("__")}
        found = SimpleNamespace(query_devices=lambda: [self.device] if self.plugged else [])
        return SimpleNamespace(**{**names, "context": lambda: found, "pipeline": lambda context: Pipeline(self)})


class Pipeline:
    def __init__(self, camera):
        self.camera, self.number, self.syncer = camera, 0, rs.syncer()

    def start(self, config):
        assert isinstance(config, rs.config)
        for sensor, profile in zip(self.camera.sensors, self.camera.profiles):
            sensor.open(profile)
            sensor.start(self.syncer)
        return SimpleNamespace(
            get_device=lambda: SimpleNamespace(
                first_depth_sensor=lambda: SimpleNamespace(get_depth_scale=lambda: DEPTH_UNIT_M)
            ),
            get_streams=lambda: self.camera.profiles,
        )

    def wait_for_frames(self, timeout_ms):
        if not self.camera.plugged:
            raise RuntimeError("Frame didn't arrive within 1000")
        self.number += 1
        time.sleep(0.01)
        for sensor, profile, picture in zip(self.camera.sensors, self.camera.profiles, self.camera.pictures):
            frame = rs.software_video_frame()
            frame.pixels, frame.bpp = picture, picture.nbytes // (WIDTH * HEIGHT)
            frame.stride, frame.timestamp, frame.frame_number = WIDTH * frame.bpp, self.number * 33.0, self.number
            frame.domain, frame.profile = rs.timestamp_domain.system_time, profile.as_video_stream_profile()
            if frame.bpp == 2:
                frame.depth_units = DEPTH_UNIT_M
            sensor.on_video_frame(frame)
        return self.syncer.wait_for_frames(timeout_ms)

    def stop(self):
        for sensor in self.camera.sensors:
            sensor.stop()
            sensor.close()


@pytest.fixture
def camera():
    return SoftCamera()


@pytest.fixture
def source(camera):
    made = RealSenseCameraSource("realsense:777", serial="777", fps=30, rs_module=camera.module())
    yield made
    made.disconnect()


def test_depth_is_metres_and_lies_on_the_colour_picture(source):
    source.connect()
    frame = source.capture(depth=True, timeout_s=5.0)
    assert frame.rgb[0, 0].tolist() == [200, 20, 10] and frame.depth.shape == frame.rgb.shape[:2]
    assert frame.intrinsics["fx"] == pytest.approx(COLOR_FOCAL)
    # The edge is at pixel 160 of the depth picture. The colour lens is 1.5 times longer, so there it is at
    # 320 - 160 * 1.5 = 80.
    row = frame.depth[HEIGHT // 2]
    assert row[70] == pytest.approx(FAR_M, abs=0.01) and row[90] == pytest.approx(NEAR_M, abs=0.01)
    assert source.info()["supports_depth"] and source.info()["negotiated_streams"]["depth"]["width"] == WIDTH


def test_the_lens_is_unknown_until_the_device_is_open(source):
    assert source.info()["intrinsics"] is None


def test_an_unplugged_camera_comes_back(source, camera):
    source.connect()
    camera.plugged = False
    until = time.monotonic() + 5
    while source.connected and time.monotonic() < until:
        time.sleep(0.02)
    with pytest.raises(CameraError) as err:
        source.capture()
    assert err.value.code == "not_connected"
    camera.plugged = True
    assert source.capture(depth=True).has_depth and source.connected


def test_a_capture_never_returns_a_picture_from_before_it(source):
    source.connect()
    first = source.capture(timeout_s=5.0)
    time.sleep(0.2)
    before = source._frame_id
    assert source.capture().frame_id > before > first.frame_id


def test_many_readers_at_once_get_whole_pictures(source):
    source.connect()
    missing = []

    def read():
        for _ in range(10):
            frame = source.capture(depth=True, timeout_s=5.0)
            if not (frame.has_rgb and frame.has_depth):
                missing.append(frame.frame_id)

    readers = [threading.Thread(target=read) for _ in range(4)]
    for r in readers:
        r.start()
    for r in readers:
        r.join(20)
    assert missing == []


def test_depth_switched_off_is_not_offered(camera):
    source = RealSenseCameraSource("realsense:777", serial="777", fps=30, depth=False, rs_module=camera.module())
    source.connect()
    try:
        assert not source.supports_depth and source.capture(depth=True, timeout_s=5.0).depth is None
    finally:
        source.disconnect()
