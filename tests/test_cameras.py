"""Camera subsystem tests: frame buffers, simulation cameras, RealSense (fake driver), manager."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from zion_agent.cameras.base import CameraError, CameraFrame, FrameBuffer
from zion_agent.cameras.manager import CameraManager
from zion_agent.cameras.realsense import (
    RealSenseCameraSource,
    discover_realsense,
    select_stream_profile,
)
from zion_agent.cameras.sim import SimCameraSource, default_sim_alias

# --------------------------------------------------------------------------- #
# Frame buffer & frame object
# --------------------------------------------------------------------------- #


def make_frame(fid=1, rgb=None, depth=None):
    return CameraFrame(camera="cam", frame_id=fid, rgb=rgb, depth=depth, width=4, height=3, source_kind="test")


def test_frame_buffer_is_bounded_drops_oldest_and_counts():
    buf = FrameBuffer(maxlen=2)
    dropped = [buf.push(make_frame(i, rgb=np.zeros((3, 4, 3), dtype=np.uint8))) for i in range(5)]
    assert dropped == [False, False, True, True, True]
    assert len(buf) == 2 and buf.latest().frame_id == 4
    assert buf.pushed == 5 and buf.dropped == 3
    buf.clear()
    assert len(buf) == 0 and buf.latest() is None
    with pytest.raises(ValueError):
        FrameBuffer(0)


def test_frame_buffer_wait_for_frame_wakes_on_push():
    buf = FrameBuffer(maxlen=2)
    result = {}

    def waiter():
        result["frame"] = buf.wait_for_frame(0, timeout_s=1.0)

    t = threading.Thread(target=waiter)
    t.start()
    time.sleep(0.05)
    buf.push(make_frame(1))
    t.join(timeout=1.0)
    assert result["frame"].frame_id == 1
    assert buf.wait_for_frame(1, timeout_s=0.05) is None


def test_camera_frame_helpers():
    depth = np.array([[0.5, 1.0], [2.0, np.nan]], dtype=np.float32)
    rgb = np.zeros((2, 2, 3), dtype=np.uint8) + 100
    f = CameraFrame(
        camera="sim:x:overhead_rgb",
        frame_id=3,
        rgb=rgb,
        depth=depth,
        width=2,
        height=2,
        intrinsics={"width": 2, "height": 2, "fx": 1.0, "fy": 1.0, "cx": 1.0, "cy": 1.0},
        camera_pose={"position_m": [0, 0, 1], "quaternion_wxyz": [1, 0, 0, 0]},
        source_kind="simulation",
    )
    st = f.depth_stats()
    assert st["valid_fraction"] == 0.75 and st["min_m"] == 0.5 and st["max_m"] == 2.0 and st["median_m"] == 1.0
    meta = f.metadata()
    assert meta["has_rgb"] and meta["has_depth"] and meta["depth_resolution"] == [2, 2]
    assert "rgb" not in meta and "depth" not in meta
    jpg = f.jpeg_bytes(quality=70)
    assert jpg[:2] == b"\xff\xd8" and len(jpg) > 20
    f.release()
    assert f.rgb is None and f.depth is None and f.depth_stats() is None
    with pytest.raises(CameraError):
        f.jpeg_bytes()
    empty = CameraFrame(camera="c", depth=np.zeros((2, 2), dtype=np.float32))
    assert empty.depth_stats()["valid_fraction"] == 0.0


# --------------------------------------------------------------------------- #
# Fake pyrealsense2 stack
# --------------------------------------------------------------------------- #


class FakeEnum:
    def __init__(self, name):
        self._name = name

    def __str__(self):
        return self._name


class FakeIntrinsics:
    def __init__(self, w, h, fx=None, fy=None):
        self.width, self.height = w, h
        self.fx = fx or float(w) * 0.9
        self.fy = fy or float(h) * 1.2
        self.ppx, self.ppy = w / 2.0, h / 2.0


class FakeVideoProfile:
    def __init__(self, w, h, intrinsics=None):
        self._w, self._h = w, h
        self.intrinsics = intrinsics or FakeIntrinsics(w, h)

    def width(self):
        return self._w

    def height(self):
        return self._h


class FakeProfile:
    def __init__(self, stream, fmt, w, h, fps):
        self._stream, self._fmt, self._w, self._h, self._fps = stream, fmt, w, h, fps
        self._vp = FakeVideoProfile(w, h)

    def stream_type(self):
        return FakeEnum(f"RS2_STREAM_{self._stream}")

    def format(self):
        return FakeEnum(f"RS2_FORMAT_{self._fmt}")

    def fps(self):
        return float(self._fps)

    def stream_index(self):
        return 0

    def as_video_stream_profile(self):
        return self._vp


def usb2_profiles():
    """Profiles advertised by a D435-style device on a USB 2.0 link."""
    return [
        FakeProfile("DEPTH", "Z16", 640, 480, 15),
        FakeProfile("DEPTH", "Z16", 640, 480, 30),
        FakeProfile("DEPTH", "Z16", 480, 270, 15),
        FakeProfile("DEPTH", "Z16", 848, 480, 6),
        FakeProfile("COLOR", "RGB8", 640, 480, 15),
        FakeProfile("COLOR", "RGB8", 640, 480, 30),
        FakeProfile("COLOR", "RGB8", 424, 240, 15),
        FakeProfile("COLOR", "BGR8", 640, 480, 15),
        FakeProfile("ACCEL", "MOTION_XYZ32F", 0, 0, 200),
    ]


def make_fake_rs(profiles=None, usb_type="2.0", device_present=True, frame_size=(480, 640)):
    profiles = profiles if profiles is not None else usb2_profiles()

    class FakeSensor:
        def __init__(self, name, profs):
            self._name, self._profs = name, profs

        def get_info(self, key):
            return self._name

        def get_stream_profiles(self):
            return list(self._profs)

        def get_depth_scale(self):
            return 0.001

        def set_option(self, *a, **k):
            pass

    class FakeDevice:
        def __init__(self):
            self._sensors = [
                FakeSensor("Stereo Module", [p for p in profiles if str(p.stream_type()).endswith("DEPTH")]),
                FakeSensor("RGB Camera", [p for p in profiles if str(p.stream_type()).endswith("COLOR")]),
            ]

        def get_info(self, key):
            name = str(key).split(".")[-1]
            return {
                "name": "Intel RealSense D435I",
                "serial_number": "123456",
                "usb_type_descriptor": usb_type,
                "firmware_version": "5.13.0.50",
                "physical_port": "/sys/0",
                "product_line": "D400",
            }.get(name, "")

        def query_sensors(self):
            return self._sensors

    class FakeFrame:
        def __init__(self, arr):
            self._arr = arr

        def get_data(self):
            return self._arr

        def __bool__(self):
            return True

    class FakeFrames:
        def __init__(self, active):
            h, w = frame_size
            self._color = FakeFrame(np.full((h, w, 3), 180, dtype=np.uint8))
            self._depth = FakeFrame(np.full((h, w), 1500, dtype=np.uint16))

        def get_color_frame(self):
            return self._color

        def get_depth_frame(self):
            return self._depth

    class FakeActiveProfile:
        def __init__(self, device, selected):
            self._device, self._selected = device, selected

        def get_device(self):
            return self._device

        def get_streams(self):
            return list(self._selected)

    class FakeConfig:
        def __init__(self):
            self.selected = []

        def enable_device(self, serial):
            self.serial = serial

        def enable_stream(self, stream, index, width, height, pixel_format, fps):
            # The library takes the numbers of a mode, never the profile itself.
            wanted = (str(stream), index, width, height, str(pixel_format), fps)
            self.selected.append(
                next(
                    p
                    for p in profiles
                    if wanted == (str(p.stream_type()), p.stream_index(), p._w, p._h, str(p.format()), p.fps())
                )
            )

    class FakePipeline:
        def __init__(self, ctx):
            self._ctx = ctx
            self._active = None
            self.started = False

        def start(self, config):
            self.started = True
            dev = self._ctx.query_devices().__iter__().__next__()
            self._active = FakeActiveProfile(dev, config.selected)
            return self._active

        def get_active_profile(self):
            return self._active

        def wait_for_frames(self, timeout_ms=1000):
            time.sleep(0.01)
            return FakeFrames(self._active)

        def stop(self):
            self.started = False

    class FakeContext:
        def query_devices(self):
            return [FakeDevice()] if device_present else []

        def __iter__(self):
            return iter(self.query_devices())

    class FakeInfo:
        name = "name"
        serial_number = "serial_number"
        usb_type_descriptor = "usb_type_descriptor"
        firmware_version = "firmware_version"
        physical_port = "physical_port"
        product_line = "product_line"

    class FakeRS:
        camera_info = FakeInfo

        class option:
            global_time_enabled = "global_time_enabled"

        class stream:
            depth = "depth"
            color = "color"

        class format:
            z16 = "z16"
            rgb8 = "rgb8"
            bgr8 = "bgr8"

        class align:
            def __init__(self, to):
                assert to == "color"

            def process(self, frames):
                return frames

        def __init__(self):
            self._ctx = FakeContext()

        def context(self):
            return self._ctx

        def config(self):
            return FakeConfig()

        def pipeline(self, ctx):
            return FakePipeline(ctx)

    return FakeRS()


# --------------------------------------------------------------------------- #
# RealSense profile selection & source (fake driver)
# --------------------------------------------------------------------------- #


def test_select_stream_profile_respects_usb2_advertised_modes():
    profiles = usb2_profiles()
    color = select_stream_profile(profiles, "color", 1280, 720, 30, ("RGB8", "BGR8"))
    vp = color.as_video_stream_profile()
    assert (vp.width(), vp.height(), color.fps()) == (640, 480, 30)
    assert str(color.format()).endswith("RGB8")  # preferred over BGR8
    depth = select_stream_profile(profiles, "depth", 640, 480, 15, ("Z16",))
    assert (depth.as_video_stream_profile().width(), depth.as_video_stream_profile().height(), depth.fps()) == (
        640,
        480,
        15,
    )
    assert select_stream_profile(profiles, "infrared", 640, 480, 30, ("Y8",)) is None
    # Small request chooses the closest smaller advertised mode, preferring <= requested fps and resolution.
    small = select_stream_profile(profiles, "color", 320, 240, 10, ("RGB8", "BGR8"))
    assert small.as_video_stream_profile().width() == 424 and small.fps() == 15


def test_discover_realsense_with_fake_driver_and_errors():
    rs = make_fake_rs()
    devices, err = discover_realsense(rs)
    assert err == "" and len(devices) == 1
    d = devices[0]
    assert d["name"] == "Intel RealSense D435I" and d["serial"] == "123456" and d["usb_type"] == "2.0"
    assert d["camera_id"] == "realsense:123456" and len(d["sensors"]) == 2
    none_rs = make_fake_rs(device_present=False)
    devices2, err2 = discover_realsense(none_rs)
    assert devices2 == [] and "No Intel RealSense" in err2
    # Real discovery without hardware/driver returns empty + reason, never raises.
    devices3, err3 = discover_realsense()
    assert isinstance(devices3, list) and isinstance(err3, str)


def test_realsense_source_streams_rgbd_and_respects_usb2_profiles():
    rs = make_fake_rs()
    # Request 1920x1080@60 on a USB 2.0 link: only advertised modes may be negotiated.
    src = RealSenseCameraSource(
        "realsense:123456", serial="123456", width=1920, height=1080, fps=60, depth=True, queue_size=2, rs_module=rs
    )
    info0 = src.info()
    assert info0["connected"] is False and info0["width"] == 1920
    src.connect()
    assert src.connected
    info = src.info()
    assert info["negotiated_streams"]["color"]["width"] == 640 and info["negotiated_streams"]["color"]["fps"] == 30
    # Depth picks the advertised mode closest to the request (848x480@6 vs 640x480@30 -> 848 is closer to 1920x1080).
    assert info["negotiated_streams"]["depth"]["width"] in (640, 848)
    assert info["negotiated_streams"]["depth"]["width"] < 1920
    assert info["usb_type"] == "2.0" and "USB 2.0" in info["bandwidth_note"]
    assert info["intrinsics"]["width"] == 640
    frame = src.capture(rgb=True, depth=True, timeout_s=2.0)
    assert frame.rgb.shape == (480, 640, 3) and frame.rgb.dtype == np.uint8
    assert frame.depth.shape == (480, 640) and frame.depth.dtype == np.float32
    assert 1.4 < float(np.median(frame.depth)) < 1.6  # 1500 * 0.001 m
    assert frame.source_kind == "realsense" and frame.camera == "realsense:123456"
    assert frame.intrinsics["fx"] > 0
    src.disconnect()
    assert not src.connected
    with pytest.raises(CameraError) as exc:
        src.capture()
    assert exc.value.code == "disconnected"


def test_realsense_scaled_depth_resolution_and_buffer_drop_accounting():
    rs = make_fake_rs()
    src = RealSenseCameraSource(
        "realsense:123456",
        width=640,
        height=480,
        fps=15,
        depth=True,
        depth_width=480,
        depth_height=270,
        queue_size=2,
        rs_module=rs,
    )
    src.connect()
    info = src.info()
    assert info["negotiated_streams"]["depth"]["width"] <= 640
    src._buffer.push(make_frame(-2))
    src._buffer.push(make_frame(-1))
    src._buffer.push(make_frame(0))
    assert info["buffer_dropped"] == 0
    f = src.capture(timeout_s=1.0)
    assert f.width == 640
    assert src.info()["buffer_dropped"] >= 1
    src.disconnect()


def test_realsense_connect_without_device_raises():
    src = RealSenseCameraSource("realsense:none", rs_module=make_fake_rs(device_present=False))
    with pytest.raises(CameraError) as exc:
        src.connect()
    assert exc.value.code == "not_connected"


# --------------------------------------------------------------------------- #
# Simulation camera source + manager
# --------------------------------------------------------------------------- #


@pytest.fixture
def engine():
    from zion_agent.sim.engine import MuJoCoEngine

    e = MuJoCoEngine("pick_place", width=160, height=120)
    yield e
    e.close()


def test_sim_camera_source_capture_and_info(engine):
    src = SimCameraSource(
        engine,
        "overhead_rgb",
        scene="pick_place",
        robot_id="sim://rebot_b601_rs/pick_place",
        width=160,
        height=120,
        fps=5,
    )
    assert default_sim_alias("overhead_rgb") == "overhead" and default_sim_alias("wrist_rgb") == "wrist"
    with pytest.raises(CameraError) as exc:
        src.capture()
    assert exc.value.code == "not_connected"
    src.connect()
    info = src.info()
    assert info["camera_id"] == "sim:pick_place:overhead_rgb" and info["alias"] == "overhead"
    assert (
        info["supports_depth"]
        and info["intrinsics"]["fx"] > 0
        and info["camera_pose"]["position_m"] == [0.34, 0.0, 0.82]
    )
    f1 = src.capture(rgb=True, depth=False)
    assert f1.rgb.shape == (120, 160, 3) and f1.depth is None and f1.frame_id == 1
    f2 = src.capture(rgb=False, depth=True)
    assert f2.rgb is None and f2.depth.shape == (120, 160) and f2.frame_id == 2
    f3 = src.capture(rgb=True, depth=True, width=80, height=60)
    assert f3.rgb.shape == (60, 80, 3) and f3.depth.shape == (60, 80)
    assert "render_ms" in f3.extra
    src.disconnect()
    assert not src.connected


def test_camera_manager_attach_resolve_capture_and_overrides(make_config, engine):
    from zion_agent.events import EventBus

    cfg = make_config()
    bus = EventBus()
    mgr = CameraManager(cfg, bus)
    mgr.attach_robot(None, None)
    assert mgr.list_cameras() == []
    with pytest.raises(CameraError) as exc:
        mgr.capture("overhead")
    assert exc.value.code == "unknown_camera"
    mgr.attach_robot(None, engine)  # robot object not needed for sim cameras, only engine
    cams = mgr.list_cameras()
    ids = [c["camera_id"] for c in cams]
    assert ids == ["sim:pick_place:overhead_rgb", "sim:pick_place:wrist_rgb"]
    assert mgr.resolve("overhead") == "sim:pick_place:overhead_rgb"
    assert mgr.resolve("OVERHEAD_RGB") == "sim:pick_place:overhead_rgb"
    assert mgr.resolve("sim:pick_place:wrist_rgb") == "sim:pick_place:wrist_rgb"
    assert mgr.resolve("wrist") == "sim:pick_place:wrist_rgb"
    assert mgr.resolve("cam_overhead") == "sim:pick_place:overhead_rgb"
    with pytest.raises(CameraError) as exc:
        mgr.resolve("ceiling")
    assert "overhead" in exc.value.message
    f = mgr.capture("overhead", rgb=True, depth=True)
    assert f.camera == "sim:pick_place:overhead_rgb" and f.depth is not None and f.camera_pose is not None
    assert [e.kind for e in bus.history()] == ["camera.captured"]
    assert bus.history()[0].data["camera"] == "sim:pick_place:overhead_rgb"
    # preview capture with emit_event=False produces no event
    mgr.capture("overhead", width=80, height=60, depth=False, emit_event=False)
    assert len(bus.history()) == 1
    # Overrides
    meta = mgr.set_override(
        "overhead",
        alias="top",
        robot_id="hardware://rebot_b601_rs",
        width=96,
        height=72,
        fps=3.0,
        depth=False,
        enabled=True,
    )
    assert meta["alias"] == "top" and meta["display_name"] == "top" and meta["robot_id"] == "hardware://rebot_b601_rs"
    assert meta["configured"]["width"] == 96 and meta["configured"]["depth"] is False
    assert mgr.resolve("top") == "sim:pick_place:overhead_rgb"
    f2 = mgr.capture("top", depth=True, emit_event=False)
    assert f2.width == 96 and f2.height == 72 and f2.depth is None  # depth disabled by override
    assert cfg.cameras.overrides["sim:pick_place:overhead_rgb"].alias == "top"
    mgr.set_override("top", enabled=False)
    with pytest.raises(CameraError) as exc:
        mgr.capture("top")
    assert exc.value.code == "disabled"
    with pytest.raises(ValueError):
        mgr.set_override("top", bogus=1)
    with pytest.raises(ValueError):
        mgr.set_override("top", width=-5)
    mgr.set_override("top", enabled=True, depth=True)
    assert (
        mgr.associate_robot("wrist", "sim://rebot_b601_rs/pick_place")["robot_id"] == "sim://rebot_b601_rs/pick_place"
    )
    # Re-attaching a different engine removes old sim sources.
    from zion_agent.sim.engine import MuJoCoEngine

    eng2 = MuJoCoEngine("sorting", width=96, height=72)
    try:
        mgr.attach_robot(None, eng2)
        assert sorted(c["camera_id"] for c in mgr.list_cameras()) == [
            "sim:sorting:overhead_rgb",
            "sim:sorting:wrist_rgb",
        ]
    finally:
        engine.close()
    mgr.close_all()
    assert mgr.list_cameras() == []


def test_camera_manager_realsense_discovery_with_fake_module(make_config, engine):
    mgr = CameraManager(make_config())
    mgr.attach_robot(None, engine)
    res = mgr.discover_realsense(add=True, rs_module=make_fake_rs())
    assert res["error"] == "" and len(res["devices"]) == 1 and res["added"] == ["realsense:123456"]
    ids = [c["camera_id"] for c in mgr.list_cameras()]
    assert "realsense:123456" in ids
    rs_meta = mgr.get_meta("realsense:123456")
    assert rs_meta["kind"] == "realsense" and rs_meta["connected"] is True
    f = mgr.capture("realsense:123456", rgb=True, depth=True)
    assert f.rgb is not None and f.depth is not None
    mgr.close_all()
    # Disabled RealSense support never touches the driver.
    cfg = make_config()
    cfg.cameras.realsense_enabled = False
    mgr2 = CameraManager(cfg)
    res2 = mgr2.discover_realsense(add=True, rs_module=make_fake_rs())
    assert res2["devices"] == [] and "disabled" in res2["error"]
    mgr2.close_all()
