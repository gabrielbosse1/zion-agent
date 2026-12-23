"""The cameras screen with stand-in cameras: no simulator, no SAM 3.1 and no LeRobot."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pytestqt")

from PyQt6.QtCore import Qt

from zion_agent.app import HarnessApp
from zion_agent.config import AppConfig, CameraOverride, CameraSetupEntry, RobotSlotConfig
from zion_agent.ui.cameras_view import CamerasView
from zion_agent.ui.widgets import TaskRunner

pytestmark = [pytest.mark.ui]

FOUND = {"type": "opencv", "camera_id": "opencv:usb-7", "name": "Webcam", "serial": "usb-7", "depth": False}


class Cameras:
    def __init__(self, app):
        self.app, self.config = app, app.config
        self.broken: set[str] = set()

    def list_cameras(self):
        simulated = {"camera_id": "sim:overhead", "kind": "simulation", "alias": "overhead", "supports_depth": True}
        return [
            simulated,
            *(
                {"camera_id": e.camera_id, "kind": "lerobot", "type": e.type, "alias": e.name, "enabled": e.enabled}
                for e in self.config.source_setup.usb_cameras
            ),
        ]

    def resolve(self, camera):
        return camera

    def capture(self, camera, *, width, height, **_):
        if camera in self.broken:
            raise RuntimeError("The cable is unplugged.")
        return SimpleNamespace(rgb=np.full((height, width, 3), 90, np.uint8), depth=None, release=lambda: None)

    def discover(self, rs_module=None):
        return {"cameras": [FOUND | {"options": {"index_or_path": "/dev/video7"}}], "problems": ["zmq: no driver"]}


class App:
    def __init__(self):
        self.config = AppConfig()
        self.config.hardware.usb_robots = [RobotSlotConfig(arm_id="left"), RobotSlotConfig(arm_id="right", port="can1")]
        self.cameras = Cameras(self)
        self.recorder = SimpleNamespace(is_recording=False)
        self.looked: list[tuple[str, list[str]]] = []
        self.arms: list[str] = []

    def lerobot_camera_types(self):
        path = {"name": "index_or_path", "type": "int | Path", "required": True, "default": None}
        return {"opencv": {"options": [path]}, "zmq": {"options": [path | {"name": "server_address", "type": "str"}]}}

    def save_cameras(self, rows):
        try:
            entries = HarnessApp._camera_entries(rows, self.config.hardware.usb_robots)
        except ValueError as exc:
            return {"ok": False, "error": str(exc), "warnings": []}
        self.config.source_setup.usb_cameras = entries
        return {"ok": True, "error": "", "warnings": []}

    def call_tool(self, name, arguments, origin):
        assert name == "get_tcp_pose" and origin == "ui"
        self.arms.append(arguments.get("robot"))
        position = [0.3, 0.01 * len(self.arms), 0.15]
        hand = {"position_m": position, "quaternion_wxyz": [0.0, 0.0, 0.0, 1.0]}  # half a turn around z
        return SimpleNamespace(ok=True, data={**hand, "default_tcp_pose": hand}, error=None)

    def place_camera(self, camera, points, size, *, on_arm=False):
        self.placed = (camera, points, size)
        placement = {"error_m": 0.006, "mount": "arm" if on_arm else ""} if points else {}
        self.config.cameras.overrides[camera] = CameraOverride(placement=placement)
        return placement

    def segment(self, camera, phrases, **_):
        self.looked.append((camera, phrases))
        cube = {
            "label": "red cube",
            "score": 0.91,
            "spatial": {"median_depth_m": 0.52, "centroid_world_m": [0.3, 0, 0.1]},
        }
        return {"instances": [cube, {"label": "bin", "score": 0.8}], "model_id": "test-model", "latency_ms": 1500}


@pytest.fixture
def view(qtbot):
    app = App()
    view = CamerasView(app, TaskRunner())
    qtbot.addWidget(view)
    view.resize(1040, 700)
    view.show()
    yield view
    view.timer.stop()


def test_a_found_camera_is_named_assigned_and_saved(view, qtbot):
    view.search()
    qtbot.waitUntil(lambda: view.list.count() == 2, timeout=3000)
    assert "1 new" in view.message.text() and "no driver" in view.message.text()
    view.list.setCurrentRow(1)
    assert view.title.text() == "New camera" and not view.tabs.isTabVisible(0) and not view.kind.isEnabled()
    qtbot.waitUntil(lambda: "opencv" in view._types, timeout=3000)
    view.save()
    assert "name" in view.problem.text()
    view.name.setText("right wrist")
    view.robot.setCurrentIndex(1)
    view.save()
    qtbot.waitUntil(lambda: view.camera == "opencv:usb-7" and view._adding is None, timeout=3000)
    (entry,) = view.app.config.source_setup.usb_cameras
    assert entry.robot_id.startswith("hardware://rebot_b601_rs?arm=right")
    assert entry.options == {"index_or_path": "/dev/video7"} and entry.serial == "usb-7"
    assert view.title.text() == "right wrist"
    qtbot.waitUntil(lambda: view.picture.image is not None, timeout=3000)

    # A second camera keeps the robot of the first, and a name can be used once.
    view.add({"type": "zmq"})
    view.name.setText("right wrist")
    view.options._rows["server_address"][1].setText("192.0.2.10")
    view.save()
    qtbot.waitUntil(lambda: "Duplicate camera name" in view.problem.text(), timeout=3000)
    view.name.setText("bench")
    view.robot.setCurrentIndex(0)
    view.save()
    qtbot.waitUntil(lambda: view.title.text() == "bench", timeout=3000)
    assert [s.camera_ids for s in view.app.config.hardware.usb_robots] == [["zmq:bench"], ["opencv:usb-7"]]
    view.remove()
    qtbot.waitUntil(lambda: len(view.app.config.source_setup.usb_cameras) == 1, timeout=3000)
    assert view.app.config.hardware.usb_robots[1].camera_ids == ["opencv:usb-7"]


def test_the_place_of_a_camera_is_set_by_marking_the_fingertips(view, qtbot):
    assert not view.tabs.isTabVisible(2)  # a simulated camera knows its place
    view.app.save_cameras([{"camera_id": "usb:1", "name": "bench", "type": "usb", "robot_id": "right"}])
    view.refresh()
    view.list.setCurrentRow(1)
    view.tabs.setCurrentIndex(2)
    qtbot.waitUntil(lambda: view.place_picture.image is not None, timeout=3000)
    assert "not known" in view.place_text.text() and not view.place_button.isEnabled()
    view.add_point()
    assert "Click where" in view.place_text.text()
    area = view.place_picture.image_rect()
    for n in range(1, 7):
        qtbot.mouseClick(view.place_picture, Qt.MouseButton.LeftButton, pos=area.center())
        assert view.point[0].value() == pytest.approx(50, abs=1)
        view.point_button.click()
        qtbot.waitUntil(lambda n=n: f"{n} point" in view.place_text.text(), timeout=3000)
    assert set(view.app.arms) == {"right"}
    view.place_button.click()
    qtbot.waitUntil(lambda: "about 6 mm" in view.place_text.text(), timeout=3000)
    camera, points, (width, height) = view.app.placed
    assert camera == "usb:1" and len(points) == 6
    assert points[0]["pixel"] == pytest.approx([width / 2, height / 2], rel=0.03)
    view.forget_button.click()
    qtbot.waitUntil(lambda: "not known" in view.place_text.text(), timeout=3000)


def test_a_camera_on_the_arm_looks_at_a_mark_that_the_fingertips_touched(view, qtbot):
    view.app.save_cameras([{"camera_id": "usb:1", "name": "wrist", "type": "usb", "robot_id": "right"}])
    view.refresh()
    view.list.setCurrentRow(1)
    view.tabs.setCurrentIndex(2)
    qtbot.waitUntil(lambda: view.place_picture.image is not None, timeout=3000)
    assert not view.touch_button.isVisible() and "Close the gripper" in view.place_help.text()
    view.on_arm.click()
    assert view.touch_button.isVisible() and "touch it" in view.place_help.text()
    assert not view.point_button.isEnabled()  # nobody touched the mark yet
    view.touch_button.click()
    qtbot.waitUntil(lambda: "knows where the mark is" in view.place_text.text(), timeout=3000)
    for n in range(1, 7):
        view._point_at(0.5, 0.5)
        view.point_button.click()
        qtbot.waitUntil(lambda n=n: f"{n} point" in view.place_text.text(), timeout=3000)
    view.place_button.click()
    qtbot.waitUntil(lambda: "about 6 mm" in view.place_text.text(), timeout=3000)
    _camera, points, _size = view.app.placed
    assert set(view.app.arms) == {"right"}
    # The mark was at y = 0.01 and the hand at 0.02, then 0.03. The hand is turned, so the mark is ahead of it.
    assert [p["position_m"][1] for p in points[:2]] == pytest.approx([0.01, 0.02])
    view.list.setCurrentRow(0)
    view.list.setCurrentRow(1)
    assert view.on_arm.isChecked()  # saved with the place


def test_one_switch_decides_about_depth(view, qtbot):
    option = {"type": "bool", "required": False, "default": False}
    serial = {"name": "serial_number_or_name", "type": "str", "required": True, "default": None}
    depth = [serial, {**option, "name": "use_depth"}, {**option, "name": "use_rgb", "default": True}]
    view._types = {"intelrealsense": {"options": depth}, "zmq": {"options": []}}
    view.add({"type": "intelrealsense"})
    view.name.setText("bench")
    assert "RealSense" in view.kind.currentText() and view.use_depth.isVisibleTo(view)
    assert list(view.options._rows) == ["serial_number_or_name"]
    view.options._rows["serial_number_or_name"][1].setText("777")
    for wanted in (True, False):
        view.use_depth.setChecked(wanted)
        values = view.values()
        assert values["depth"] is wanted and values["options"]["use_depth"] is wanted
    view.add({"type": "zmq", "depth": True})
    view.name.setText("net")
    assert not view.use_depth.isVisibleTo(view) and view.values()["depth"] is False


def test_objects_are_listed_and_an_unknown_position_stays_empty(view, qtbot):
    assert not view.tabs.isTabVisible(1)  # a simulated camera has no setup
    view.find()
    assert "Name what to look for" in view.find_text.text() and not view.app.looked
    view.phrases.setText("red cube, , bin")
    view.find_button.click()
    qtbot.waitUntil(lambda: view.table.rowCount() == 2, timeout=3000)
    assert view.app.looked == [("sim:overhead", ["red cube", "bin"])]
    assert [view.table.item(0, c).text() for c in range(4)] == ["red cube", "91%", "0.520 m", "0.300, 0.000, 0.100"]
    assert view.table.item(1, 3).text() == "" and "1.5 s" in view.find_text.text()


def test_a_camera_that_fails_says_why_and_is_asked_less_often(view, qtbot):
    view.app.cameras.broken.add("sim:overhead")
    view.show_live()
    qtbot.waitUntil(lambda: "unplugged" in view.picture.message, timeout=3000)
    assert view._wait > 0


def test_camera_rows_are_checked():
    slots = [RobotSlotConfig(arm_id="left"), RobotSlotConfig(arm_id="right", port="can1")]
    rows = [{"camera_id": "a", "name": "A"}, CameraSetupEntry(camera_id="b", name="B", robot_id="right")]
    entries = HarnessApp._camera_entries(rows, slots)
    assert [s.camera_ids for s in slots] == [["a"], ["b"]] and entries[0].robot_id.endswith("arm=left&port=can0")
    assert HarnessApp._camera_entries([{"camera_id": "a"}], [])[0].robot_id == ""
    for bad, message in (
        ([{"name": "x"}], "missing an ID"),
        ([{"camera_id": "a", "name": "x"}, {"camera_id": "b", "name": "X"}], "Duplicate camera name"),
        ([{"camera_id": "a", "robot_id": "third"}], "unknown robot"),
    ):
        with pytest.raises(ValueError, match=message):
            HarnessApp._camera_entries(bad, slots)


def test_a_network_camera_needs_no_lerobot(view, qtbot):
    view.app.lerobot_camera_types = lambda: pytest.fail("LeRobot was asked")
    view.add_button.click()
    assert view.kind.currentText() == "Network camera" and "rtsp://" in view.options_hint.text()
    view.name.setText("door")
    view.save()
    assert view.problem.text()  # the address is missing
    view.options._rows["address"][1].setText("rtsp://192.0.2.10/live")
    view.save()
    qtbot.waitUntil(lambda: view.title.text() == "door", timeout=3000)
    (entry,) = view.app.config.source_setup.usb_cameras
    assert (entry.type, entry.options) == ("stream", {"address": "rtsp://192.0.2.10/live"})
