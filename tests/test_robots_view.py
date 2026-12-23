"""The robots screen with stand-in robots: no simulator, no LeRobot and nothing that moves."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pytestqt")

from zion_agent.config import AppConfig, RobotSlotConfig
from zion_agent.robots.calibration import CalibrationManager
from zion_agent.ui import robots_view
from zion_agent.ui.option_form import OptionForm, read_value
from zion_agent.ui.widgets import TaskRunner

pytestmark = [pytest.mark.ui]

JOINTS = ("shoulder_pan", "elbow_flex", "wrist_roll")
TYPES = {
    "so101_follower": {
        "options": [
            {"name": "port", "type": "str", "required": True, "default": None},
            {"name": "use_degrees", "type": "bool", "required": False, "default": True},
            {
                "name": "max_relative_target",
                "type": "float | dict[str, float] | None",
                "required": False,
                "default": None,
            },
        ]
    },
    "bi_so_follower": {"options": []},
    "lekiwi_client": {"options": [{"name": "remote_ip", "type": "str", "required": True, "default": None}]},
    "unitree_g1": {"options": []},
    "new_arm": {"options": [{"name": "side", "type": "str", "required": True, "default": None}]},
}


class Worker:
    """LeRobot's calibration of one arm: hold it, record the ranges, done."""

    start_timeout_s = 1.0

    def __init__(self):
        self.step, self.retained, self.calls = 0, set(), []
        self.retain, self.release = self.retained.add, self.retained.discard

    def call(self, op, **args):
        self.calls.append(op)
        if op == "calibration_start":
            self.step = 1
            return {}
        if op == "calibration_answer":
            assert args["prompt_id"] == self.step
            self.step += 1
        if op == "calibration_cancel":
            self.step = 9
        prompt = "Move the arm to the middle of its range of motion and press ENTER...." if self.step == 1 else ""
        return {
            "status": {3: "done", 9: "cancelled"}.get(self.step, "running"),
            "error": "",
            "procedure": "lerobot",
            "prompt": prompt,
            "prompt_id": self.step,
            "recording": self.step == 2,
            "messages": [],
            "table": {"elbow_flex": [100.0, 2000.0, 3000.0]} if self.step == 2 else {},
        }


class Robot:
    def __init__(self, arm, kind="hardware", cartesian=False):
        self.name, self.kind, self.arm_id, self.is_connected = f"Arm {arm}", kind, arm, True
        self.cartesian = cartesian
        self.answers = True
        self.poses: dict[str, dict[str, float]] = {}

    def get_capabilities(self):
        return SimpleNamespace(arm_joint_names=list(JOINTS), gripper_joint="gripper", supports_cartesian=self.cartesian)

    def get_joint_limits(self):
        return {"shoulder_pan": (-90.0, 90.0), "elbow_flex": (0.0, 120.0), "wrist_roll": (-150.0, 150.0)}

    def get_info(self):
        return {"cartesian_reason": "No URDF is known for it.", **self.poses}

    def get_state(self):
        if not self.answers:
            raise RuntimeError("Nobody there.")
        return SimpleNamespace(
            joint_positions_deg={"shoulder_pan": 10.0, "elbow_flex": 45.0, "wrist_roll": -20.0},
            gripper_open_percent=30.0,
            tcp_pose=None,
        )


class App:
    def __init__(self, folder, slots=()):
        self.config = AppConfig()
        self.config.storage.data_dir = str(folder)
        self.config.hardware.usb_robots = list(slots)
        self.config.robot = "hardware://rebot_b601_rs" if slots else "sim://arm/table"
        self.robots: dict[str, Robot] = {}
        self.robot, self.robot_error = None, ""
        self.worker = Worker()
        self.calibrations = CalibrationManager(self.config, lambda: self.robots, worker=self.worker)
        self.tools: list[tuple[str, dict]] = []
        self.saved: list[dict] = []

    def list_robots(self):
        return [
            {"kind": "simulation", "robot_id": "sim://arm/table", "label": "Arm — Simulation: Table [single-robot]"},
            {"kind": "simulation", "robot_id": "sim://arm/table?robots=2", "label": "Arm — Dual-arm Simulation: Table"},
            {"kind": "simulation", "robot_id": "sim://old/table", "label": "Old", "available": False},
            {"kind": "hardware", "robot_id": "hardware://rebot_b601_rs", "label": "Real"},
        ]

    def lerobot_robot_types(self):
        return TYPES

    def apply_source_setup(self, source, **args):
        self.saved.append({"source": source, **args})
        if source == "usb":
            self.config.hardware.usb_robots = [RobotSlotConfig(**s) for s in args["usb_robots"]]
            self.robots = {}
        return {"ok": True}

    def select_robots(self, robot_id):
        self.robots = {s.arm_id: Robot(s.arm_id) for s in self.config.hardware.usb_robots}
        self.robot = next(iter(self.robots.values()))
        return {"ok": True}

    def disconnect_robots(self):
        for robot in self.robots.values():
            robot.is_connected = False

    def call_tool(self, name, args, origin="ui"):
        self.tools.append((name, args))
        return SimpleNamespace(ok=True, data={"reached": True}, error=None)


@pytest.fixture
def screen(qtbot):
    def make(app):
        view = robots_view.RobotsView(app, TaskRunner())
        qtbot.addWidget(view)
        view.resize(1040, 700)
        view.show()
        return view

    return make


def slot(arm, port="/dev/ttyACM0", **more):
    return RobotSlotConfig(arm_id=arm, kind="lerobot/so101_follower", port=port, **more)


def test_a_new_robot_is_saved_without_power_and_calibrated_before_it_connects(screen, qtbot, tmp_path):
    app = App(tmp_path)
    view = screen(app)
    view.use_real.setChecked(True)
    assert view.empty.isVisible() and not view.connect_button.isVisible()
    view.add_robot()
    qtbot.waitUntil(lambda: view.setup._types == TYPES, timeout=3000)
    kinds = [view.setup.kind.itemData(i) for i in range(view.setup.kind.count())]
    assert "lerobot/new_arm" in kinds and "lerobot/bi_so_follower" not in kinds
    view.setup.arm_edit.setText("left")
    view.setup.port.setCurrentText("")
    view.setup.save()
    assert "port" in view.setup.problem.text() and not app.saved
    view.setup.port.setCurrentText("/dev/ttyACM7")
    view.setup.save()
    qtbot.waitUntil(lambda: bool(app.saved) and not view.busy, timeout=3000)
    assert app.saved[0]["connect"] is False and not app.robots

    # The calibration opens by itself, and connecting is refused until it is done.
    assert view.tabs.currentIndex() == 1 and view.arm == "left"
    view.connect_robots()
    assert not app.robots and "not been calibrated" in view.problem.text()
    panel = view.calibration
    assert "falls" in panel.text.text()
    panel.main_button.click()
    qtbot.waitUntil(lambda: "middle" in panel.text.text(), timeout=3000)
    assert "press Continue" in panel.text.text() and "ENTER" not in panel.text.text()
    panel.main_button.click()
    qtbot.waitUntil(lambda: panel.main_button.text() == "Done" and panel.main_button.isEnabled(), timeout=3000)
    assert panel.table.item(0, 3).text() == "3000"
    panel.main_button.click()
    qtbot.waitUntil(lambda: "is calibrated" in panel.title.text(), timeout=3000)
    assert app.calibrations.status()["left"]["state"] == "ok" and not app.worker.retained

    view.connect_robots()
    qtbot.waitUntil(lambda: bool(app.robots) and not view.busy, timeout=3000)
    assert view.tabs.currentIndex() == 0 and view.disconnect_button.isVisible()


def test_a_cancelled_calibration_saves_nothing(screen, qtbot, tmp_path):
    app = App(tmp_path, [slot("left")])
    view = screen(app)
    panel = view.calibration
    view.open_tab("Calibration")
    panel.main_button.click()
    qtbot.waitUntil(lambda: panel.cancel_button.isVisible() and panel.running, timeout=3000)
    panel.cancel_button.click()
    qtbot.waitUntil(lambda: panel.title.text() == "Cancelled", timeout=3000)
    assert app.calibrations.status()["left"]["state"] == "missing"


def test_joints_come_from_the_robot_and_stay_locked_until_it_answers(screen, qtbot, tmp_path):
    app = App(tmp_path, [slot("left"), slot("right", "/dev/ttyACM1")])
    app.select_robots("")
    app.robots["right"].answers = False
    view = screen(app)
    control = view.control
    assert list(control.sliders) == [*JOINTS, "gripper"]
    qtbot.waitUntil(control.move_joints_button.isEnabled, timeout=3000)
    assert control.sliders["elbow_flex"].value() == 450  # targets start where the arm is
    assert not control.tool_box.isVisible() and "No URDF is known" in control.no_tool.text()
    control.sliders["elbow_flex"].setValue(500)
    control.move_joints()
    qtbot.waitUntil(lambda: control.result.text() == "Move joints: done", timeout=3000)
    (name, args), (gripper, percent) = app.tools
    assert name == "move_to_joints" and args["robot"] == "left" and args["positions"]["elbow_flex"] == 50.0
    assert "gripper" not in args["positions"] and gripper == "set_gripper" and percent["open_percent"] == 30.0

    view.real_arms.setCurrentRow(1)
    qtbot.waitUntil(lambda: "does not answer" in control.result.text(), timeout=3000)
    assert not control.move_joints_button.isEnabled()
    assert not view.setup.fields.isEnabled()  # a connected robot cannot be changed


def test_losing_power_is_confirmed(screen, qtbot, tmp_path, monkeypatch):
    app = App(tmp_path, [slot("left")])
    app.select_robots("")
    view = screen(app)
    answers = []
    monkeypatch.setattr(view, "_confirm_power_off", lambda what: answers.append(what) or len(answers) > 1)
    view.disconnect_button.click()
    assert app.robots["left"].is_connected and not view.busy
    view.disconnect_button.click()
    qtbot.waitUntil(lambda: not app.robots["left"].is_connected and not view.busy, timeout=3000)
    view.use_simulation.setChecked(True)
    assert view.scene.count() == 2 and view.model.count() == 1
    view.scene.setCurrentIndex(1)
    view.start_simulation()
    qtbot.waitUntil(lambda: bool(app.saved), timeout=3000)
    assert app.saved[0]["simulation_id"] == "sim://arm/table?robots=2" and len(answers) == 3


def test_changing_the_model_takes_back_the_confirmation(screen, tmp_path):
    app = App(tmp_path, [slot("left", urdf_path="/a.urdf", urdf_tip="tool", model_confirmed=True)])
    view = screen(app)
    assert view.setup.confirmed.isChecked()
    assert view.setup.values()["model_confirmed"] is True
    view.setup.urdf.setText("/b.urdf")
    assert view.setup.values()["model_confirmed"] is False


def test_option_values_follow_the_declared_type(qtbot):
    assert read_value("5", "int | None") == 5 and read_value("0.5", "float | dict[str, float] | None") == 0.5
    assert read_value("0", "int | str") == 0 and read_value("/dev/video0", "int | Path") == "/dev/video0"
    assert read_value(" ", "str") is None and read_value("[1, 2]", "list[int]") == [1, 2]
    with pytest.raises(ValueError):
        read_value("2.5", "int")
    form = OptionForm()
    qtbot.addWidget(form)
    form.set_options(TYPES["new_arm"]["options"], {})
    with pytest.raises(ValueError, match="Side is required"):
        form.values()
    form.set_options(TYPES["so101_follower"]["options"], {"max_relative_target": 5.0}, skip=("port",))
    assert form.values() == {"max_relative_target": 5.0}


@pytest.mark.parametrize(
    ("kind", "hint"),
    [("rebot_b601_rs", False), ("lerobot/rebot_b601", False), ("lerobot/so101", False), ("lerobot/new_arm", True)],
)
def test_a_urdf_is_only_mentioned_when_there_is_no_model(screen, tmp_path, kind, hint):
    view = screen(App(tmp_path, [replace(slot("left"), kind=kind)]))
    view.show()
    assert not view.setup.urdf.isVisible() and not view.setup.tip.isVisible()
    assert view.setup.model_hint.isHidden() is not hint and view.setup.confirmed.isHidden()
    view.setup.advanced_button.click()
    assert not view.setup.advanced.isHidden()


def test_start_pose_is_read_back_and_mistakes_are_explained(screen, tmp_path):
    view = screen(App(tmp_path, [slot("left", start_pose_deg={"elbow_flex": 90.0})]))
    assert view.setup.advanced_button.isChecked()
    assert view.setup.values()["start_pose_deg"] == {"elbow_flex": 90.0}
    view.setup.start_pose.setText("shoulder_pan 0, elbow_flex=-20.5")
    assert view.setup.values()["start_pose_deg"] == {"shoulder_pan": 0.0, "elbow_flex": -20.5}
    for wrong in ("elbow_flex", "90", "elbow_flex up", "elbow_flex nan"):
        view.setup.start_pose.setText(wrong)
        with pytest.raises(ValueError, match="start pose"):
            view.setup.values()


def test_a_network_robot_has_an_address_instead_of_a_port(screen, qtbot, tmp_path):
    view = screen(App(tmp_path, [slot("left")]))
    view.add_robot()
    setup = view.setup
    qtbot.waitUntil(lambda: setup.kind.findData("lerobot/lekiwi_client") >= 0, timeout=3000)
    offered = [setup.kind.itemData(i) for i in range(setup.kind.count())]
    assert "lerobot/unitree_g1" not in offered  # it would only fail when it connects
    assert setup.port.isVisibleTo(setup)
    setup.kind.setCurrentIndex(setup.kind.findData("lerobot/lekiwi_client"))
    assert not setup.port.isVisibleTo(setup) and "host" in setup.options_hint.text()
    setup.arm_edit.setText("cart")
    setup.port.setCurrentText("/dev/ttyACM7")  # typed before the type was chosen
    with pytest.raises(ValueError, match="required"):
        setup.values()
    setup.options._rows["remote_ip"][1].setText("192.0.2.20")
    values = setup.values()
    assert values["port"] == "" and values["options"] == {"remote_ip": "192.0.2.20"}


def test_home_and_ready_are_shown_for_robots_that_have_them(screen, tmp_path):
    app = App(tmp_path, [slot("left")])
    app.select_robots("")
    view = screen(app)
    control = view.control
    control.show_robot("left")
    assert [b.isVisibleTo(control) for b in control.preset_buttons] == [False, False, True, True]
    app.robots["left"].poses = {"home_pose_deg": {"elbow_flex": 0.0}, "ready_pose_deg": {"elbow_flex": 60.0}}
    control.show_robot("left")
    assert all(b.isVisibleTo(control) for b in control.preset_buttons)
