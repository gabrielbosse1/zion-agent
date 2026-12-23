"""A camera on the arm: where it sits on the hand, and where that puts it for each picture."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from zion_agent.app import HarnessApp
from zion_agent.cameras.base import CameraError, CameraFrame
from zion_agent.cameras.manager import CameraManager
from zion_agent.cameras.placement import from_hand, place_camera, pose_on_hand
from zion_agent.config import AppConfig, CameraSetupEntry, RobotSlotConfig
from zion_agent.mathutil import mat_to_quat, quat_angle_between, quat_to_mat
from zion_agent.perception.colour_only import pixel_on_surface
from zion_agent.robots.base import Pose, RobotState

W, H = 640, 480
LENS = {"width": W, "height": H, "fx": 520.0, "fy": 520.0, "cx": 320.0, "cy": 240.0}
MARK = np.array([0.35, 0.05, 0.0])


def looking(eye, target, up=(0.0, 1.0, 0.0)):
    """OpenGL camera-to-world pose of a camera that looks at a point."""
    back = np.subtract(eye, target) / np.linalg.norm(np.subtract(eye, target))
    right = np.cross(up, back)
    right /= np.linalg.norm(right)
    turn = np.stack([right, np.cross(back, right), back], axis=1)
    return {"position_m": [float(v) for v in eye], "quaternion_wxyz": [float(v) for v in mat_to_quat(turn)]}


# On the hand: 6 cm behind the fingertips and 5 cm to the side, looking past them.
ON_HAND = {**looking((-0.06, 0.0, 0.05), (0.10, 0.0, 0.0), up=(0.0, 0.0, 1.0)), "frame_convention": "opengl"}


def hands(count=12, seed=1):
    """Poses of the hand from which the camera sees the mark."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < count:
        eye = MARK + rng.uniform((-0.12, -0.12, 0.15), (0.12, 0.12, 0.32))
        camera = looking(eye, MARK + rng.uniform(-0.03, 0.03, 3) * (1, 1, 0), up=(rng.uniform(-0.4, 0.4), 1.0, 0.0))
        turn = quat_to_mat(camera["quaternion_wxyz"]) @ quat_to_mat(ON_HAND["quaternion_wxyz"]).T
        position = np.array(camera["position_m"]) - turn @ np.array(ON_HAND["position_m"])
        out.append({"position_m": position.tolist(), "quaternion_wxyz": [float(v) for v in mat_to_quat(turn)]})
    return out


def pixel(point, camera, lens=LENS):
    x, y, z = quat_to_mat(camera["quaternion_wxyz"]).T @ np.subtract(point, camera["position_m"])
    return [lens["cx"] + lens["fx"] * x / -z, lens["cy"] - lens["fy"] * y / -z]


def marks(poses, noise=1.0):
    rng = np.random.default_rng(2)
    return [
        {
            "pixel": list(np.add(pixel(MARK, pose_on_hand(ON_HAND, hand)), rng.normal(0, noise, 2))),
            "position_m": from_hand(MARK, hand),
        }
        for hand in poses
    ]


@pytest.mark.parametrize("lens", [None, LENS])
def test_the_camera_is_found_on_the_hand(lens):
    result = place_camera(marks(hands()), W, H, intrinsics=lens, on_arm=True)
    assert result["mount"] == "arm" and result["error_m"] < 0.01
    assert result["camera_pose"]["position_m"] == pytest.approx(ON_HAND["position_m"], abs=0.01)
    assert quat_angle_between(result["camera_pose"]["quaternion_wxyz"], ON_HAND["quaternion_wxyz"]) < 0.05
    # From a pose that was not used, a spot on the table is found again.
    hand = hands(seed=9)[0]
    view = {"intrinsics": result["intrinsics"], "camera_pose": pose_on_hand(result["camera_pose"], hand), "error_m": 0}
    spot = MARK + (0.03, -0.02, 0.0)
    found = pixel_on_surface(view, *pixel(spot, pose_on_hand(ON_HAND, hand)), 0.0)
    assert np.linalg.norm(np.subtract(found["pixel_world_m"], spot)) < 0.008


def test_looking_from_one_height_and_angle_is_refused():
    level = [{"position_m": [0.3 + 0.02 * i, 0.03 * (i % 3), 0.2], "quaternion_wxyz": [1, 0, 0, 0]} for i in range(9)]
    points = [{"pixel": [300.0 + i, 200.0], "position_m": from_hand(MARK, hand)} for i, hand in enumerate(level)]
    with pytest.raises(CameraError, match="more heights"):
        place_camera(points, W, H, on_arm=True)


class Source:
    kind, camera_id, supports_depth, connected, alias, robot_id = "video", "usb:wrist", False, True, "wrist", ""

    def info(self, width=None, height=None):
        return {"camera_id": self.camera_id, "connected": True, "width": W, "height": H, "intrinsics": None}

    def capture(self, **_):
        return CameraFrame(camera=self.camera_id, rgb=np.zeros((H, W, 3), np.uint8), width=W, height=H)


@pytest.fixture
def manager():
    made = CameraManager(AppConfig())
    made._sources["usb:wrist"] = Source()
    made.set_placement("wrist", marks(hands()), (W, H), on_arm=True)
    return made


def test_each_picture_has_the_place_the_camera_had(manager):
    for hand in hands(3, seed=4):
        manager.hand_pose = lambda camera, now=hand: now
        expected = pose_on_hand(ON_HAND, hand)
        frame = manager.capture("wrist")
        assert frame.camera_pose["position_m"] == pytest.approx(expected["position_m"], abs=0.01)
        assert frame.intrinsics["fx"] == pytest.approx(520, rel=0.05) and frame.extra["placement_error_m"] > 0
    meta = manager.get_meta("wrist")
    assert meta["mount"] == "arm" and not meta.get("camera_pose")  # it moves, so the list cannot say


def test_no_place_is_given_when_the_hand_moved_or_nobody_knows_where_it_is(manager):
    still, moved = hands(2)
    manager.hand_pose = lambda camera: None
    assert manager.capture("wrist").camera_pose is None
    answers = iter([still, moved])
    manager.hand_pose = lambda camera: next(answers)
    assert manager.capture("wrist").camera_pose is None
    manager.hand_pose = lambda camera: pytest.fail("a live view does not need the robot")
    assert manager.capture("wrist", include_pose=False).camera_pose is None


def robot(kind="hardware", connected=True, pose=True, **extra):
    state = RobotState(tcp_pose=Pose([0.3, 0.0, 0.2], [1.0, 0.0, 0.0, 0.0]) if pose else None, extra=extra)
    return SimpleNamespace(kind=kind, is_connected=connected, get_state=lambda: state)


def test_the_hand_is_that_of_the_robot_with_the_camera():
    config = AppConfig()
    config.hardware.usb_robots = [RobotSlotConfig(arm_id="left"), RobotSlotConfig(arm_id="right", camera_ids=["c"])]
    app = SimpleNamespace(config=config, robots={"left": robot(), "right": robot(pose=False)}, robot=None)
    ask = HarnessApp._hand_pose
    assert ask(app, "c") is None  # the arm of this camera has no model
    app.robots["right"] = robot()
    assert ask(app, "c")["position_m"] == [0.3, 0.0, 0.2] and ask(app, "other") is None
    for useless in (robot(kind="simulation"), robot(connected=False), robot(unmeasured_joints=["elbow"])):
        app.robots["right"] = useless
        assert ask(app, "c") is None


def test_a_camera_that_is_turned_off_is_not_opened(monkeypatch):
    opened = []
    manager = CameraManager(AppConfig())
    monkeypatch.setattr(CameraManager, "_open", lambda self, source: opened.append(source.camera_id) or "")
    rows = [
        CameraSetupEntry(name=n, camera_id=n, type="usb", options={"device": "/dev/video0"}, enabled=n == "on")
        for n in ("on", "off")
    ]
    assert manager.configure_usb_cameras(rows)["ok"] and opened == ["on"]
    manager.set_override("off", enabled=True)
    assert opened == ["on", "off"]
