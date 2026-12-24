"""Gripping with one colour camera: steering by pictures, stopping the fingers, and the whole tool."""

from __future__ import annotations

import dataclasses
import time
import types

import numpy as np
import pytest

from zion_agent.llm.providers import MockLLMProvider
from zion_agent.mathutil import approach_quat, quat_to_mat
from zion_agent.perception.base import rle_encode
from zion_agent.perception.grip_watch import GripWatch, VisionModel, close_up
from zion_agent.perception.hand_eye import (
    HandEye,
    changed_by_fingers,
    edges_kept,
    jaw_middle,
    moves_with_the_hand,
    narrow_side,
    stays_in_picture,
)
from zion_agent.perception.wrist_eye import Look, WristEye
from zion_agent.robots.base import RobotError
from zion_agent.robots.closing import FIRMNESS, close_until_held
from zion_agent.robots.mock import MockReBot
from zion_agent.tools.visual_grasp import Grip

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


def test_a_camera_on_the_hand_sees_the_whole_picture_move():
    scene = np.random.default_rng(0).integers(0, 2, (12, 16)).repeat(40, 0).repeat(40, 1).astype(np.uint8) * 200
    scene = np.stack([scene] * 3, axis=2)
    arm = scene.copy()
    arm[:, 200:300] = 30  # only the arm moved
    assert not moves_with_the_hand(edges_kept(scene, arm), None)
    assert moves_with_the_hand(edges_kept(scene, np.roll(scene, 25, axis=1)), None)
    empty = np.full_like(scene, 220)
    nothing = edges_kept(empty, empty)
    assert moves_with_the_hand(nothing, True) and not moves_with_the_hand(nothing, False)


# -- a camera that moves with the hand ------------------------------------------------------------------- #


class Mounted:
    """A camera mounted on the hand in some way, with an unknown lens, that looks at one object."""

    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)
        roll, tilt = self.rng.uniform(-3, 3), self.rng.uniform(-0.4, 0.4)
        c, s = np.cos(roll), np.sin(roll)
        facing = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])  # along the gripper
        lean = np.array([[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)], [0, np.sin(tilt), np.cos(tilt)]])
        self.mount = lean @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ facing
        self.grip = np.array([*self.rng.uniform(-0.05, 0.05, 2), self.rng.uniform(0.08, 0.16)])
        self.focal = self.rng.uniform(380, 750)
        self.object = np.array([0.32, 0.05, 0.02])

    def look(self, position, yaw: float = 0.0, *, depth: bool = False) -> Look:
        rotation = quat_to_mat(approach_quat(135, yaw))
        seen = self.mount @ rotation.T @ (self.object - position) + self.grip
        pixel = np.array([320, 240]) + self.focal * seen[:2] / seen[2] + self.rng.normal(0, 1.5, 2)
        return Look(np.asarray(position, float), rotation, pixel, False, float(seen[2]) if depth else None)


AROUND = [((0.30, 0.03, 0.16), 0), ((0.35, 0.03, 0.16), 0), ((0.30, 0.08, 0.16), 30), ((0.32, 0.05, 0.21), -30)]


@pytest.mark.parametrize("seed", range(4))
def test_four_looks_show_how_the_wrist_camera_is_mounted_and_where_the_object_is(seed):
    camera = Mounted(seed)
    eye = WristEye((640, 480), (1, 0, 0))
    looks = [camera.look(*a) for a in AROUND] + [camera.look((0.32, 0.05, 0.08))]
    place, error = eye.find(looks, 0.02)
    assert np.linalg.norm(place[:2] - camera.object[:2]) < 0.008 and error < 0.01
    # The next object needs one look, because the camera is still mounted in the same way.
    eye.keep()
    camera.object = np.array([0.36, -0.02, 0.02])
    place, _ = eye.find([camera.look((0.35, 0.0, 0.16))], 0.02)
    assert np.linalg.norm(place[:2] - camera.object[:2]) < 0.012


def test_depth_shows_the_height_of_what_the_wrist_camera_sees():
    camera = Mounted(1)
    camera.object[2] = 0.09  # on a box that nobody mentioned
    lens = {"fx": camera.focal, "fy": camera.focal, "cx": 320, "cy": 240}
    eye = WristEye((640, 480), (1, 0, 0), intrinsics=lens)
    place, _ = eye.find([camera.look(*a, depth=True) for a in AROUND], 0.02, height_error_m=0.1)
    assert place == pytest.approx(camera.object, abs=0.01)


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


# -- the tool, in the simulation ------------------------------------------------------------------------ #


@pytest.fixture
def cameras(sim_app, monkeypatch):
    """Choose the cameras. Without depth they report neither their lens nor their place."""
    from helpers import GroundTruthSegmentationProvider
    from zion_agent.cameras.base import CameraError

    provider = GroundTruthSegmentationProvider(sim_app.engine)
    sim_app.perception._provider = provider

    def choose(*names: str, depth: bool = False, broken_depth: bool = False):
        for name in ("overhead", "wrist"):
            source = sim_app.cameras.get_source(name)
            sim_app.cameras.set_override(source.camera_id, enabled=name in names, depth=depth, width=640, height=480)

            def capture(source=source, take=source.capture, name=name, **arguments):
                assert depth or not arguments.get("depth")
                if broken_depth and arguments.get("depth"):
                    raise CameraError("capture_failed", "The depth stream stopped.")
                frame = take(**arguments)
                provider.camera = source.camera_name
                if name == "wrist" or not depth:
                    frame.camera_pose = None
                if not depth:
                    frame.intrinsics = None
                return frame

            monkeypatch.setattr(source, "capture", capture)
        return sim_app

    return choose


def height(app, body):
    return float(app.engine.data.body(body).xpos[2])


def grip(app, name="yellow cylinder", **options):
    return app.call_tool("grip_by_sight", {"object_prompt": name, **options}, origin="llm")


@pytest.mark.integration
@pytest.mark.parametrize(
    "names, depth, mounts",
    [
        (["overhead"], False, ["fixed"]),
        (["wrist"], False, ["wrist"]),
        (["overhead", "wrist"], False, ["fixed", "wrist"]),
        (["overhead", "wrist"], True, ["fixed", "wrist"]),
    ],
)
def test_an_object_is_picked_up_with_any_cameras(cameras, names, depth, mounts):
    app = cameras(*names, depth=depth)
    app.llm.set_provider(MockLLMProvider(["open"] * 400))
    before = height(app, "yellow_cylinder")
    result = grip(app)
    assert result.ok, result.error
    data = result.data
    assert data["held"] and data["stopped_by"] == "motor" and data["sam_followed"] > 0.5
    assert height(app, "yellow_cylinder") > before + 0.04
    assert data["width_m"] == pytest.approx(0.040, abs=0.005) and data["vision_model"]["watching"]
    assert sorted(c["mount"] for c in data["cameras"]) == mounts
    assert all(c["depth"] is depth for c in data["cameras"])


@pytest.mark.integration
def test_depth_shows_that_the_object_stands_on_something(cameras):
    app = cameras("overhead", depth=True)
    model, data = app.engine.model, app.engine.data
    with app.engine.lock:
        below, cube = (model.joint(f"{n}_freejoint").qposadr[0] for n in ("blue_block", "red_cube"))
        data.qpos[cube : cube + 7] = data.qpos[below : below + 7]
        data.qpos[cube + 2] += 0.045
    result = grip(app, "red cube")
    assert result.ok and result.data["held"], result.error
    assert "from the table to the top" in " ".join(result.data["notes"])
    assert height(app, "red_cube") > height(app, "blue_block") + 0.07


@pytest.mark.integration
def test_the_grip_goes_on_when_the_depth_fails(cameras):
    app = cameras("overhead", depth=True, broken_depth=True)
    result = grip(app)
    assert result.ok and result.data["held"], result.error
    assert result.data["cameras"][0]["depth"] is False and "no depth" in result.data["notes"][0]


@pytest.mark.integration
def test_what_no_camera_sees_is_reported(cameras):
    app = cameras("wrist")
    result = grip(app, "purple whale")
    assert not result.ok and result.error["code"] == "object_not_seen"


@pytest.mark.integration
def test_an_object_that_is_gone_is_not_held(cameras, monkeypatch):
    app = cameras("overhead")
    from zion_agent.tools import visual_grasp

    def taken_away(robot, firmness, watch):
        with app.engine.lock:
            address = app.engine.model.joint("yellow_cylinder_freejoint").qposadr[0]
            app.engine.data.qpos[address : address + 2] = (0.5, -0.3)
        return close_until_held(robot, firmness, watch)

    monkeypatch.setattr(visual_grasp, "close_until_held", taken_away)
    result = grip(app, attempts=1)
    assert result.ok and result.data["held"] is False and result.data["ok"] is False
    assert result.data["attempts"] == ["empty"]


@pytest.mark.integration
def test_a_turned_box_is_held_by_its_sides(cameras):
    app = cameras("overhead", depth=True)
    model, data = app.engine.model, app.engine.data
    with app.engine.lock:
        cube = model.joint("red_cube_freejoint").qposadr[0]
        data.qpos[cube : cube + 2], data.qpos[cube + 3 : cube + 7] = (0.35, 0.10), (0.924, 0, 0, -0.383)
    result = grip(app, "red cube", attempts=1)
    assert result.ok and result.data["held"], result.error
    assert result.data["width_m"] == pytest.approx(0.045, abs=0.004)  # and not 0.064 across the corners


@pytest.mark.integration
def test_a_robot_without_a_gripper_is_refused_before_it_moves(cameras, monkeypatch):
    app = cameras("overhead")
    can = dataclasses.replace(app.robot.get_capabilities(), gripper_joint=None)
    monkeypatch.setattr(app.robot, "get_capabilities", lambda: can)
    result = grip(app, "red cube")
    assert not result.ok and result.error["code"] == "unsupported"


# -- words that SAM doubts ----------------------------------------------------------------------------- #


YELLOW, SHADE, WHITE, BLACK = (250, 240, 20), (190, 140, 10), (250, 250, 250), (15, 15, 15)


class Words:
    """The tool in front of squares 10 pixels wide. ``answers`` has (score, left edge) pairs for each phrase."""

    def __init__(self, prompt, squares):
        self.rgb = np.full((40, 80, 3), 128, np.uint8)
        for left, colour in squares.items():
            self.rgb[10:20, left : left + 10] = colour
        self.asked, self.answers = [], {}
        self.tool = object.__new__(Grip)
        self.tool.prompt, self.tool.colour, self.tool.notes, self.tool.known = prompt, None, [], {}
        config = types.SimpleNamespace(box_threshold=0.5)
        self.tool.perception = types.SimpleNamespace(cfg=config, segment_rgb=self.segment_rgb)

    def segment_rgb(self, rgb, words, box_threshold=0.5):
        self.asked.append(words)
        found = []
        for score, left in self.answers.get(words, []):
            mask = np.zeros((40, 80), bool)
            mask[10:20, left : left + 10] = True
            if score >= box_threshold:
                found.append(types.SimpleNamespace(score=score, mask_rle=rle_encode(mask)))
        return types.SimpleNamespace(instances=found)

    def scores(self, **answers):
        self.asked, self.answers = [], {k.replace("_", " "): v for k, v in answers.items()}
        return [i.score for i in self.tool.outlines("camera", self.rgb)]


def test_words_that_sam_knows_are_asked_once():
    see = Words("yellow cylinder", {5: YELLOW})
    assert see.scores(yellow_cylinder=[(0.9, 5), (0.2, 40)]) == [0.9] and see.asked == ["yellow cylinder"]


def test_a_doubted_object_counts_when_more_general_words_show_the_same_thing():
    see = Words("yellow cylinder", {5: WHITE, 41: YELLOW, 60: WHITE})
    assert see.scores(yellow_cylinder=[(0.2, 5), (0.15, 40)], yellow_object=[(0.95, 60), (0.9, 41)]) == [0.15]


def test_general_words_alone_do_not_make_an_object():
    see = Words("yellow banana", {5: YELLOW, 60: YELLOW})
    assert see.scores(yellow_object=[(0.9, 5)]) == [] and see.asked == ["yellow banana"]
    assert see.scores(yellow_banana=[(0.2, 60)], yellow_object=[(0.9, 5)]) == []
    assert Words("cup", {5: WHITE}).scores(cup=[(0.2, 5)]) == []


def test_an_object_seen_before_is_known_by_its_colour():
    see = Words("yellow cylinder", {5: YELLOW, 25: SHADE, 45: WHITE, 65: BLACK})
    assert see.scores(yellow_cylinder=[(0.9, 5)]) == [0.9]
    assert see.scores(yellow_object=[(0.95, 45), (0.93, 25), (0.9, 65)]) == [0.93]
    assert see.scores(yellow_object=[(0.95, 45), (0.9, 65)]) == []


def test_a_part_of_the_hand_stays_in_the_picture_and_an_object_does_not():
    before, after = np.full((2, 60, 100, 3), 250, np.uint8)
    before[:20, :15] = after[:20, :15] = YELLOW  # a motor at the edge
    before[30:50, 40:60] = after[36:56, 46:66] = YELLOW  # a small move of the hand
    motor, thing = np.zeros((2, 60, 100), bool)
    motor[:20, :15] = thing[36:56, 46:66] = True
    assert stays_in_picture(motor, after, before) and not stays_in_picture(thing, after, before)


def test_the_tool_finds_where_the_arm_stands_and_faces():
    """An arm on a pedestal at (0.15, -0.48) that faces +Y at zero."""

    def forward_kinematics(positions):
        angle = np.radians(90.0 + positions["pan"])
        place = np.array([0.15, -0.48]) + 0.3 * np.array([np.cos(angle), np.sin(angle)])
        return {"position_m": [*place, 0.9], "quaternion_wxyz": approach_quat(135.0, np.degrees(angle))}

    tool = object.__new__(Grip)
    can = types.SimpleNamespace(arm_joint_names=["pan", "lift"])
    tool.robot = types.SimpleNamespace(get_capabilities=lambda: can, forward_kinematics=forward_kinematics)
    base, facing = tool._stands()
    assert base == pytest.approx([0.15, -0.48], abs=1e-6) and facing == pytest.approx(90.0)
    tool.robot.forward_kinematics = lambda positions: {"supported": False}
    assert tool._stands()[1] == 0.0  # an arm without a model is taken to stand at the origin
