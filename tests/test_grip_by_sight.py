"""Gripping with one colour camera: steering by pictures, stopping the fingers, and the whole tool."""

from __future__ import annotations

import time

import numpy as np
import pytest

from zion_agent.llm.providers import MockLLMProvider
from zion_agent.perception.grip_watch import GripWatch, VisionModel, close_up
from zion_agent.perception.hand_eye import HandEye, changed_by_fingers, jaw_middle, narrow_side
from zion_agent.robots.base import RobotError
from zion_agent.robots.closing import FIRMNESS, close_until_held
from zion_agent.robots.mock import MockReBot

# -- stopping the fingers ------------------------------------------------------------------------------ #


class Fingers(MockReBot):
    """A gripper around something ``width`` percent wide that gives way a little under the motor's pull."""

    def __init__(self, width: float = 0.0, *, friction_n: float | None = None, measured: bool = True):
        super().__init__()
        self.width, self.friction_n, self.measured = width, friction_n, measured
        self.command = 100.0
        self.connect()

    @property
    def blocked_by(self) -> float:
        return max(0.0, self.width - self.command) if self.width else 0.0

    def stream_gripper(self, open_percent, duration_s):
        self._begin_motion()
        self.command = open_percent
        return self._streamed()

    def get_state(self):
        state = super().get_state()
        state.gripper_open_percent = self.command + 0.9 * self.blocked_by + (0.7 if self.command > 0 else 0.0)
        state.extra = {} if self.measured else {"unmeasured_joints": ["gripper"]}
        return state

    def get_effort(self):
        effort = {"opening_percent": self.get_state().gripper_open_percent, "contact_force_n": None}
        if self.friction_n is not None:
            effort["contact_force_n"] = self.friction_n + 1.2 * self.blocked_by
        return effort


@pytest.mark.parametrize("width", [8.0, 45.0, 80.0])
def test_the_motor_stops_the_fingers_without_a_force_sensor(width):
    found = close_until_held(Fingers(width), FIRMNESS["normal"])
    assert (found["state"], found["stopped_by"], found["grip_force_n"]) == ("held", "motor", None)
    assert found["contact_opening_percent"] == pytest.approx(width, abs=2.5)


def test_friction_in_the_motor_is_not_a_grip():
    held = close_until_held(Fingers(45.0, friction_n=50.0), FIRMNESS["normal"])
    assert held["state"] == "held" and 6.0 <= held["grip_force_n"] <= 8.0
    assert held["contact_opening_percent"] == pytest.approx(45.0, abs=2.5)
    assert close_until_held(Fingers(friction_n=50.0), FIRMNESS["normal"])["state"] == "empty"


def test_firmness_changes_how_hard_it_holds():
    pressed = {}
    for name, firmness in FIRMNESS.items():
        robot = Fingers(45.0)
        close_until_held(robot, firmness)
        pressed[name] = robot.blocked_by
    assert pressed["soft"] < pressed["normal"] < pressed["firm"] < 15


def test_the_picture_slows_down_but_does_not_stop_a_gripper_that_feels():
    slow = close_until_held(Fingers(45.0), FIRMNESS["normal"], lambda: "touching")
    fast = close_until_held(Fingers(45.0), FIRMNESS["normal"])
    assert slow["state"] == "held" and slow["stopped_by"] == "motor" and slow["picture_saw_touch"]
    assert slow["duration_s"] > 2 * fast["duration_s"]


def test_the_picture_stops_a_gripper_that_feels_nothing():
    robot = Fingers(45.0, measured=False)
    found = close_until_held(robot, FIRMNESS["normal"], lambda: "touching" if robot.command < 47 else None)
    assert (found["state"], found["stopped_by"]) == ("held", "picture")
    assert 38 < robot.command < 45
    assert close_until_held(Fingers(45.0, measured=False), FIRMNESS["normal"])["state"] == "empty"


def test_a_miss_in_the_picture_ends_the_attempt():
    robot = Fingers(20.0)
    assert close_until_held(robot, FIRMNESS["normal"], lambda: "missed")["state"] == "missed"
    assert robot.command == 100.0


def test_a_stop_between_two_steps_is_not_lost():
    robot = Fingers()

    def watch():
        if robot.command < 60:
            robot.stop_motion()

    with pytest.raises(RobotError) as error:
        close_until_held(robot, FIRMNESS["normal"], watch)
    assert error.value.code == "stopped" and robot.command > 55


# -- steering by pictures ------------------------------------------------------------------------------ #

SEEN = np.array([[150.0, -400.0, 60.0], [380.0, 170.0, -90.0]])  # a turned camera


def test_a_few_moves_show_how_the_hand_moves_in_the_picture():
    places = np.array([[0.3, 0, 0.2], [0.335, 0, 0.2], [0.3, 0.035, 0.2], [0.3, 0, 0.235]])
    eye = HandEye(places, places @ SEEN.T + (300, 200))
    assert np.allclose(eye.jacobian, SEEN)
    assert SEEN[:, :2] @ eye.level_move([10, 20]) == pytest.approx([10, 20])
    # Nearer to the camera the same move is larger. One look is enough to correct that direction.
    move = np.array([0.05, 0, 0])
    eye.learn(move, 1.3 * SEEN @ move)
    assert eye.pixels(move) == pytest.approx(1.3 * SEEN @ move)
    assert eye.pixels([0, 0.05, 0]) == pytest.approx(SEEN @ [0, 0.05, 0])
    with pytest.raises(ValueError, match="hardly moves"):
        HandEye(places, np.zeros((4, 2)))


def picture(opening: int) -> np.ndarray:
    """Two dark fingers that point right, with a soft shadow, and their middle at row 120."""
    rgb = np.full((240, 320, 3), 230, np.uint8)
    for row in (120 - opening, 120 + opening):
        rgb[row + 6 : row + 12, 100:165] = 190
        rgb[row - 4 : row + 4, 100:160] = 20
    return rgb


def test_moving_the_fingers_shows_where_they_are():
    noise = np.random.default_rng(0)
    before, after = (np.clip(picture(o) + noise.normal(0, 4, (240, 320, 3)), 0, 255).astype(np.uint8) for o in (50, 35))
    points = changed_by_fingers(before, after)
    middle = jaw_middle(points, np.array([1.0, 0.1]), np.array([0.0, -2.0]))
    assert middle == pytest.approx([159, 120], abs=5)
    assert changed_by_fingers(before, before) is None


def test_the_narrow_side_of_an_outline():
    eye = HandEye.__new__(HandEye)
    eye.jacobian = np.array([[0.0, -500.0, 0.0], [-500.0, 0.0, 0.0]])  # forward is up in the picture
    mask = np.zeros((200, 200), bool)
    mask[80:100, 50:100] = True  # wide to the left and right, so narrow along forward
    width, length, direction = narrow_side(mask, eye)
    assert (width, length) == pytest.approx((0.038, 0.098), abs=0.003)
    assert direction == pytest.approx(0, abs=3) or abs(direction) == pytest.approx(180, abs=3)


# -- the vision model ---------------------------------------------------------------------------------- #


class Asked:
    """The part of the language model manager that is needed here."""

    def __init__(self, *answers):
        self.provider = MockLLMProvider(list(answers))

    def complete(self, messages, **options):
        return self.provider.complete(messages, **options)


def test_only_a_clear_answer_counts():
    rgb = np.zeros((20, 20, 3), np.uint8)
    words = ("OPEN", "TOUCHING", "MISSED")
    for answer, expected in (
        ("Touching.", "TOUCHING"),
        ("OPEN or TOUCHING", None),
        ("I cannot see it", None),
        (RuntimeError("no connection"), None),
    ):
        assert VisionModel(Asked(answer)).pick("closing", "cube", rgb, words) == expected
    assert not VisionModel(None).available and VisionModel(None).ask("held", "cube", rgb) == ""


def test_the_watch_never_holds_up_the_motion():
    class Slow(Asked):
        def complete(self, messages, **options):
            time.sleep(0.2)
            return super().complete(messages, **options)

    def watch(answers):
        rgb = np.zeros((60, 80, 3), np.uint8)
        return GripWatch(VisionModel(Slow(*answers)), "cube", lambda: rgb, lambda _: None, (40, 30), 40)

    began = time.monotonic()
    with watch(["touching"]) as early:
        assert early.verdict() is None
    assert time.monotonic() - began < 0.15

    with watch(["missed", "missed", "touching"]) as seen:
        verdicts = []
        while len(seen.answers) < 3:
            verdicts.append((len(seen.answers), seen.verdict()))
            time.sleep(0.02)
        assert (1, None) in verdicts and (2, "missed") in verdicts and seen.verdict() == "touching"
    assert seen.summary()["answer_delay_s"] >= 0.2


def test_a_close_up_at_the_edge_of_the_picture():
    outline = np.zeros((100, 100), bool)
    outline[0:10, 0:10] = True
    assert close_up(np.zeros((100, 100, 3), np.uint8), (0, 0), 60, outline).shape == (448, 448, 3)


# -- the tool, in the simulation without depth --------------------------------------------------------- #


@pytest.fixture
def blind_app(sim_app, monkeypatch):
    """A camera that gives colour pictures only, and reports neither its lens nor its place."""
    from helpers import GroundTruthSegmentationProvider

    sim_app.perception._provider = GroundTruthSegmentationProvider(sim_app.engine, "overhead_rgb")
    source = sim_app.cameras.get_source("overhead")
    capture = source.capture
    sim_app.cameras.set_override(source.camera_id, depth=False, width=640, height=480)

    def colour_only(**arguments):
        assert not arguments.get("depth")
        frame = capture(**arguments)
        frame.camera_pose = frame.intrinsics = None
        return frame

    monkeypatch.setattr(source, "capture", colour_only)
    return sim_app


def height(app, body):
    return float(app.engine.data.body(body).xpos[2])


@pytest.mark.integration
def test_an_object_is_picked_up_with_colour_pictures_only(blind_app):
    app = blind_app
    app.llm.set_provider(MockLLMProvider(["open"] * 200))
    before = height(app, "yellow_cylinder")
    result = app.call_tool("grip_by_sight", {"object_prompt": "yellow cylinder"}, origin="llm")
    assert result.ok, result.error
    data = result.data
    assert data["held"] and data["stopped_by"] == "motor" and data["sam_followed"] > 0.5
    assert height(app, "yellow_cylinder") > before + 0.04
    assert data["width_m"] == pytest.approx(0.040, abs=0.008) and data["vision_model"]["watching"]

    unknown = app.call_tool("grip_by_sight", {"object_prompt": "purple whale"}, origin="llm")
    assert not unknown.ok and unknown.error["code"] == "object_not_seen"


@pytest.mark.integration
def test_an_object_that_is_gone_is_not_held(blind_app, monkeypatch):
    app = blind_app
    from zion_agent.tools import visual_grasp

    def taken_away(robot, firmness, watch):
        with app.engine.lock:
            address = app.engine.model.joint("yellow_cylinder_freejoint").qposadr[0]
            app.engine.data.qpos[address : address + 2] = (0.5, -0.3)
        return close_until_held(robot, firmness, watch)

    monkeypatch.setattr(visual_grasp, "close_until_held", taken_away)
    result = app.call_tool("grip_by_sight", {"object_prompt": "yellow cylinder", "attempts": 1}, origin="llm")
    assert result.ok and result.data["held"] is False and result.data["ok"] is False
    assert result.data["attempts"] == ["empty"]
