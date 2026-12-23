"""The LeRobot worker process, first-connection calibration and the arm adapter.

These start the real worker against ``fakes/lerobot_env``, a stand-in for LeRobot whose motors are a
file. Nothing here has run on a physical robot.
"""

from __future__ import annotations

import fcntl
import importlib
import json
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from zion_agent.config import AppConfig, RobotSlotConfig
from zion_agent.lerobot_bridge import client as bridge
from zion_agent.lerobot_bridge.client import LeRobotWorker, WorkerError
from zion_agent.robots import lerobot_adapter
from zion_agent.robots.base import RobotError
from zion_agent.robots.calibration import CalibrationManager, CalibrationStore, resolve_port
from zion_agent.robots.registry import RobotRegistry
from zion_agent.robots.urdf import UrdfError

FAKE = Path(__file__).parent / "fakes" / "lerobot_env"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


@pytest.fixture(scope="module")
def worker(tmp_path_factory):
    w = LeRobotWorker(
        sys.executable,
        log_path=tmp_path_factory.mktemp("worker") / "lerobot.log",
        min_free_memory_mb=0,
        idle_stop_s=0,
        env={"PYTHONPATH": str(FAKE)},
    )
    yield w
    w.close()


@pytest.fixture(autouse=True)
def no_downloads(monkeypatch):
    def offline(*args, **kwargs):
        raise UrdfError("download_failed", "offline in this test")

    monkeypatch.setattr(lerobot_adapter, "load_arm", offline)


class Setup:
    """Robots whose devices are files, with their configuration and calibrations."""

    def __init__(self, root, worker, *arms):
        self.root, self.worker = root, worker
        self.config = AppConfig()
        self.config.storage.data_dir = str(root / "data")
        self.config.hardware.lerobot_max_velocity_deg_s = 2000.0
        self.config.hardware.lerobot_max_gripper_velocity_percent_s = 2000.0
        self.config.hardware.usb_robots = [
            RobotSlotConfig(arm_id=arm, kind="lerobot/so101", port=str(root / f"{arm}.json")) for arm in arms
        ]
        for arm in arms:
            self.write(arm, raw=dict.fromkeys(JOINTS, 2048), calibration={}, log=[], sent=0)
        self.manager = CalibrationManager(self.config, dict, worker=worker)

    def write(self, arm, **values):
        path = self.root / f"{arm}.json"
        with open(f"{path}.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            old = json.loads(path.read_text()) if path.exists() else {}
            new = path.with_suffix(".new")
            new.write_text(json.dumps({**old, **values}))
            os.replace(new, path)

    def device(self, arm):
        return json.loads((self.root / f"{arm}.json").read_text())

    def wait(self, arm, ready, timeout=15.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            state = self.manager.state(arm)
            if ready(state):
                return state
            time.sleep(0.02)
        raise AssertionError(f"timed out in {state}")

    def calibrate(self, arm, half_range=1024):
        self.manager.start(arm)
        state = self.wait(arm, lambda s: s["prompt"])
        assert "middle" in state["prompt"]
        self.manager.answer(arm, state["prompt_id"])
        self.wait(arm, lambda s: s["recording"])
        for raw in (2048 - half_range, 2048 + half_range):
            self.write(arm, raw=dict.fromkeys(JOINTS, raw))
            self.wait(arm, lambda s, r=raw: s["table"].get("gripper", [0, 0, 0])[1] == r)
        self.write(arm, raw=dict.fromkeys(JOINTS, 2048))
        self.manager.answer(arm, self.manager.state(arm)["prompt_id"])
        return self.wait(arm, lambda s: s["status"] != "running")

    def system(self):
        return RobotRegistry.create_system("hardware://rebot_b601_rs", self.config, lerobot_worker=self.worker)[0]


@pytest.fixture
def setup(tmp_path, worker):
    made = []

    def make(*arms):
        s = Setup(tmp_path, worker, *arms)
        made.append(s)
        return s

    yield make
    for s in made:
        s.manager.close()
        for slot in s.config.hardware.usb_robots:
            worker.call("robot_disconnect", key=slot.arm_id)


def test_worker_lists_robot_types_and_survives_a_missing_driver(worker):
    found = worker.call("robot_types", timeout_s=30)
    options = {o["name"]: o for o in found["types"]["so101_follower"]["options"]}
    assert options["port"]["required"] and options["use_degrees"]["default"] is False
    assert "cameras" not in options
    assert "a_driver_that_is_not_installed" in found["unavailable"]["needs_driver"]


def test_a_new_robot_is_refused_before_any_motor_gets_torque(setup):
    s = setup("left")
    with pytest.raises(RobotError) as err:
        s.system().connect_all()
    assert err.value.code == "calibration_required"
    assert s.device("left")["log"] == []


def test_the_worker_itself_refuses_an_uncalibrated_robot(setup, worker, tmp_path):
    s = setup("left")
    with pytest.raises(WorkerError) as err:
        worker.call(
            "robot_connect",
            key="left",
            robot_type="so101_follower",
            robot_id="left",
            calibration_dir=str(tmp_path / "none"),
            options={"port": s.config.hardware.usb_robots[0].port},
        )
    assert err.value.code == "calibration_required"
    assert "torque_on" not in s.device("left")["log"]


def test_first_calibration_then_connect_and_move(setup):
    s = setup("left")
    assert s.calibrate("left")["status"] == "done"
    assert "torque_on" not in s.device("left")["log"]
    system = s.system()
    system.connect_all()
    arm = system.primary
    # 1024 encoder steps to each side of the middle are 90 degrees.
    assert arm.get_joint_limits()["shoulder_pan"] == pytest.approx((-90.02, 90.02), abs=0.01)
    assert arm.get_joint_limits()["gripper"] == (0.0, 100.0)
    assert arm.get_state().gripper_open_percent == pytest.approx(50.0)
    moved = arm.command_joints({"shoulder_pan": 30.0, "elbow_flex": 200.0})
    assert moved.ok and moved.reached and moved.clipped == {"elbow_flex": 200.0}
    state = arm.get_state()
    assert state.joint_positions_deg["shoulder_pan"] == pytest.approx(30.0, abs=0.1)
    assert state.joint_positions_deg["elbow_flex"] == pytest.approx(90.02, abs=0.1)
    assert arm.set_gripper(100).ok and arm.get_state().gripper_open_percent == pytest.approx(100.0)
    system.disconnect_all()
    assert s.device("left")["log"][-2:] == ["torque_off", "close"]


def test_two_robots_keep_their_own_calibration(setup):
    s = setup("left", "right")
    s.calibrate("left", half_range=1024)
    with pytest.raises(RobotError):  # the calibrated arm must not be energised and then dropped
        s.system().connect_all()
    assert "torque_on" not in s.device("left")["log"]
    s.calibrate("right", half_range=512)
    system = s.system()
    system.connect_all()
    assert system.arm_names == ("left", "right")
    assert system.resolve("left").get_joint_limits()["elbow_flex"][1] == pytest.approx(90.02, abs=0.01)
    assert system.resolve("right").get_joint_limits()["elbow_flex"][1] == pytest.approx(45.01, abs=0.01)
    system.resolve("right").command_joints({"elbow_flex": 20.0})
    assert system.resolve("left").get_state().joint_positions_deg["elbow_flex"] == pytest.approx(0.0, abs=0.1)


def test_cancelling_keeps_the_saved_calibration(setup):
    s = setup("left")
    s.calibrate("left")
    store = CalibrationStore(s.config.data_path("calibration"))
    saved = store.folder(s.config.hardware.usb_robots[0]) / "left.json"
    before = saved.read_text()
    s.manager.start("left")
    s.wait("left", lambda st: st["prompt"])
    assert s.manager.cancel("left")["status"] == "cancelled"
    assert saved.read_text() == before


def test_an_answer_to_an_earlier_step_is_refused(setup):
    s = setup("left")
    s.manager.start("left")
    state = s.wait("left", lambda st: st["prompt"])
    s.manager.answer("left", state["prompt_id"])
    s.wait("left", lambda st: st["recording"])
    with pytest.raises(WorkerError) as err:
        s.manager.answer("left", state["prompt_id"])
    assert err.value.code == "stale_answer"


def test_joints_that_were_not_moved_fail_the_calibration(setup):
    s = setup("left")
    s.manager.start("left")
    s.manager.answer("left", s.wait("left", lambda st: st["prompt"])["prompt_id"])
    s.manager.answer("left", s.wait("left", lambda st: st["recording"])["prompt_id"])
    state = s.wait("left", lambda st: st["status"] != "running")
    assert state["status"] == "failed" and "same min and max" in state["error"]
    assert s.manager.status()["left"]["state"] == "missing"


def test_swapped_robot_is_noticed_and_the_saved_calibration_can_be_restored(setup):
    s = setup("left")
    s.calibrate("left")
    s.write("left", calibration={"other": 1}, log=[])
    with pytest.raises(RobotError) as err:
        s.system().connect_all()
    assert err.value.code == "calibration_mismatch"
    assert s.device("left")["log"] == ["open", "close"]
    s.manager.start("left", restore=True)
    assert s.wait("left", lambda st: st["status"] != "running")["status"] == "done"
    s.system().connect_all()


def test_robot_without_a_calibration_procedure_is_recorded_once(setup):
    s = setup("left")
    s.config.hardware.usb_robots[0].kind = "lerobot/metal"
    s.manager.start("left")
    state = s.wait("left", lambda st: st["status"] != "running")
    assert state["status"] == "done" and state["procedure"] == "none"
    assert s.manager.status()["left"]["state"] == "ok"


def test_emergency_stop_interrupts_a_motion_and_removes_torque(setup):
    s = setup("left")
    s.calibrate("left")
    s.config.hardware.lerobot_max_velocity_deg_s = 10.0
    arm = s.system().primary
    arm.connect()
    result = []
    motion = threading.Thread(target=lambda: result.append(arm.command_joints({"elbow_flex": 80.0}, timeout_s=30)))
    motion.start()
    time.sleep(0.4)
    arm.emergency_stop()
    motion.join(5)
    assert not result[0].ok and result[0].error["code"] == "estop_latched"
    sent = s.device("left")["sent"]
    assert s.device("left")["log"][-1] == "torque_off"
    with pytest.raises(RobotError) as err:
        arm.command_joints({"elbow_flex": 0.0})
    assert err.value.code == "estop_latched"
    assert s.device("left")["sent"] == sent
    arm.release_emergency_stop()
    assert arm.get_state().estop_latched is False


def test_a_stop_reports_motors_it_could_not_reach(setup, worker):
    s = setup("left")
    arm = pwm_arm(s, shoulder_pan=0, elbow_flex=0, gripper=50)
    arm.connect()
    s.write("left", deaf=True)
    with pytest.raises(RobotError) as err:
        arm.emergency_stop()
    assert err.value.code == "estop_incomplete" and "Cut the power" in err.value.message
    assert arm.estop_latched
    s.write("left", deaf=False)
    arm.emergency_stop()  # pressing again tries again
    assert s.device("left")["log"][-1] == "torque_off"


def test_a_stop_after_the_connection_was_lost_does_not_claim_success(setup):
    s = setup("left")
    arm = pwm_arm(s, shoulder_pan=0, elbow_flex=0, gripper=50)
    arm.connect()
    real, arm._worker = arm._worker, LostWorker()
    try:
        with pytest.raises(RobotError):
            arm.get_state()
        assert not arm.is_connected
        with pytest.raises(RobotError) as err:
            arm.emergency_stop()
        assert err.value.code == "estop_incomplete"
    finally:
        arm._worker = real


def test_a_stop_pressed_while_connecting_leaves_the_motors_off(setup, monkeypatch):
    s = setup("left")
    arm = pwm_arm(s, shoulder_pan=0, elbow_flex=0, gripper=50)
    load = arm._load_model
    monkeypatch.setattr(arm, "_load_model", lambda: (load(), arm._estop.set()))
    with pytest.raises(RobotError) as err:
        arm.connect()
    assert err.value.code == "estop_latched" and not arm.is_connected
    assert s.device("left")["log"][-1] == "torque_off"


class LostWorker:
    def call(self, op, **_):
        raise WorkerError("worker_lost", "LeRobot stopped unexpectedly.")

    def release(self, _user):
        pass


def pwm_arm(s, **start_pose):
    slot = s.config.hardware.usb_robots[0]
    slot.kind, slot.start_pose_deg = "lerobot/pwm_arm", start_pose
    s.manager.start("left")
    s.wait("left", lambda st: st["status"] != "running")
    return s.system().primary


def test_a_robot_without_feedback_asks_for_its_start_pose(setup):
    s = setup("left")
    arm = pwm_arm(s)
    with pytest.raises(RobotError) as err:
        arm.connect()
    assert err.value.code == "start_pose_required" and "elbow_flex" in err.value.message
    assert s.device("left")["sent"] == 0 and s.device("left")["log"][-1] == "torque_off"


def test_a_robot_without_feedback_moves_from_its_start_pose_and_says_nothing_was_measured(setup):
    s = setup("left")
    arm = pwm_arm(s, shoulder_pan=10, elbow_flex=-20, gripper=50)
    arm.connect()
    assert arm.get_state().joint_positions_deg == {"shoulder_pan": 10, "elbow_flex": -20, "gripper": 50}
    moved = arm.command_joints({"elbow_flex": 5.0})
    assert moved.ok and moved.details["arrival_measured"] is False and "not measured" in moved.message
    assert s.device("left")["goal"] == {"shoulder_pan.pos": 10, "elbow_flex.pos": 5.0, "gripper.pos": 50}
    assert arm.get_state().joint_positions_deg["elbow_flex"] == 5.0
    caps = arm.get_capabilities()
    assert caps.position_feedback == "none" and caps.force_source == "none"
    assert "position_feedback=none" in caps.summary() and "last command" in caps.summary()


def test_a_fallen_robot_without_feedback_is_not_released_by_a_command(setup):
    s = setup("left")
    arm = pwm_arm(s, shoulder_pan=0, elbow_flex=0, gripper=50)
    arm.connect()
    arm.emergency_stop()
    with pytest.raises(RobotError) as err:
        arm.release_emergency_stop()
    assert err.value.code == "position_unknown" and arm.estop_latched
    arm.disconnect()
    arm.release_emergency_stop()
    arm.connect()
    assert arm.command_joints({"elbow_flex": 5.0}).ok


def test_speed_limit_holds_even_for_a_short_requested_duration(setup):
    s = setup("left")
    s.calibrate("left")
    s.config.hardware.lerobot_max_velocity_deg_s = 60.0
    arm = s.system().primary
    arm.connect()
    start = time.monotonic()
    assert arm.command_joints({"elbow_flex": 20.0}, duration_s=0.01, max_velocity_deg_s=5000).reached
    assert time.monotonic() - start >= 20.0 / 60.0 * 1.57 - 0.05


def test_streamed_steps_join_and_obey_the_speed_limit(setup):
    s = setup("left")
    s.calibrate("left")
    s.config.hardware.lerobot_max_velocity_deg_s = 100.0
    arm = s.system().primary
    arm.connect()
    for i in range(1, 6):
        assert arm.stream_joints({"elbow_flex": 2.0 * i}, 0.05).reached
    assert arm.get_state().joint_positions_deg["elbow_flex"] == pytest.approx(10.0, abs=0.1)
    fast = arm.stream_joints({"elbow_flex": 80.0}, 0.05)
    assert fast.ok and not fast.reached
    assert arm.get_state().joint_positions_deg["elbow_flex"] == pytest.approx(15.0, abs=0.1)
    arm.emergency_stop()
    with pytest.raises(RobotError):
        arm.stream_joints({"elbow_flex": 0.0}, 0.05)


def net_arm(s, tmp_path):
    """An arm with an address and no port, beside the arms on a port."""
    s.config.hardware.usb_robots.append(
        RobotSlotConfig(
            arm_id="cart", kind="lerobot/lekiwi_client", port="", options={"remote_ip": str(tmp_path / "ip")}
        )
    )
    s.manager.start("cart")
    assert s.wait("cart", lambda state: state["status"] != "running")["status"] == "done"
    return s.system()


def test_a_robot_on_the_network_has_no_port_and_leaves_the_webcams_alone(setup, tmp_path):
    s = setup()
    robot = net_arm(s, tmp_path).robots["cart"]
    robot.connect()  # fails when LeRobot opens the webcams that LeKiwi has by default
    assert robot.arm_joints == ("arm_shoulder_pan", "arm_elbow_flex")
    assert robot.set_gripper(50).ok
    assert json.loads((tmp_path / "ip").read_text())["x.vel"] == 0.0  # the wheels stay still
    robot.disconnect()


def test_a_slow_robot_arrives_although_the_caller_allowed_less_time(setup, tmp_path):
    robot = net_arm(setup(), tmp_path).robots["cart"]
    robot.connect()
    assert robot.get_info()["safety"]["max_velocity_deg_s"] == 30.0  # its own limit, below the configured one
    result = robot.command_joints({"arm_elbow_flex": 30.0}, timeout_s=0.5)
    assert result.ok and result.reached, result.message
    robot.disconnect()


def test_a_robot_on_a_port_still_needs_one(setup):
    s = setup("left")
    s.config.hardware.usb_robots[0].port = ""
    with pytest.raises(ValueError, match="port"):
        s.system()


def test_home_and_ready_are_only_for_robots_that_define_them(setup, tmp_path):
    from zion_agent.robots.mock import MockReBot
    from zion_agent.tools.base import ToolError
    from zion_agent.tools.control import _pose_from_robot

    robot = net_arm(setup(), tmp_path).robots["cart"]
    for key in ("home_pose_deg", "ready_pose_deg"):
        assert "elbow_flex" in _pose_from_robot(MockReBot(), key)
        with pytest.raises(ToolError, match="has no") as err:
            _pose_from_robot(robot, key)
        assert err.value.code == "unsupported"


def test_a_scale_without_degrees_has_its_own_limits(monkeypatch):
    folder = Path(bridge.__file__).parent / "worker"
    monkeypatch.syspath_prepend(str(folder))
    module = importlib.import_module("zion_worker")
    motor = SimpleNamespace(norm_mode="range_m100_100", model="sm8512bl")
    monkeypatch.setattr(module, "_serial_bus", lambda robot: SimpleNamespace(motors={"elbow": motor}))
    robot = SimpleNamespace(config=SimpleNamespace(), calibration={"elbow": object()})
    assert module._limits(robot, ["elbow"]) == {"elbow": [-100.0, 100.0]}


def test_without_a_model_joints_work_and_cartesian_says_why(setup):
    s = setup("left")
    s.calibrate("left")
    arm = s.system().primary
    arm.connect()
    assert arm.supports_cartesian is False and arm.get_state().tcp_pose is None
    with pytest.raises(RobotError) as err:
        arm.move_cartesian([0.2, 0.0, 0.1])
    assert err.value.code == "unsupported" and "offline" in err.value.message
    with pytest.raises(RobotError, match="width"):
        arm.gripper_gap_m(50)


def test_custom_model_needs_confirmation_then_moves_the_tool(setup, tmp_path):
    from test_urdf_kinematics import FIVE, joint, write

    body = "".join(
        joint(name, "base" if i == 0 else f"l{i}", f"l{i + 1}", xyz, axis, limit)
        for i, ((_, xyz, axis, limit), name) in enumerate(zip(FIVE, JOINTS))
    )
    s = setup("left")
    s.calibrate("left")
    slot = s.config.hardware.usb_robots[0]
    slot.urdf_path = str(write(tmp_path, body + joint("t", "l5", "tcp", "0.1 0 0", kind="fixed")))
    slot.urdf_tip = "tcp"
    arm = s.system().primary
    arm.connect()
    assert not arm.supports_cartesian and "confirm" in arm.get_info()["cartesian_reason"]
    arm.disconnect()
    slot.model_confirmed = True
    arm = s.system().primary
    arm.connect()
    moved = arm.move_cartesian([0.25, 0.05, 0.2])
    assert moved.ok and moved.reached, moved
    assert arm.get_state().tcp_pose.position == pytest.approx([0.25, 0.05, 0.2], abs=0.006)
    sent = s.device("left")["sent"]
    assert arm.move_cartesian([3.0, 0.0, 0.2]).error["code"] == "ik_unreachable"
    assert s.device("left")["sent"] == sent


def test_unknown_options_and_types_are_explained(setup, worker):
    s = setup("left")
    s.calibrate("left")
    s.config.hardware.usb_robots[0].options = {"speed": 3}
    with pytest.raises(RobotError, match="no option speed"):
        s.system().connect_all()
    with pytest.raises(RobotError, match="Add two"):
        s.config.hardware.usb_robots[0].kind = "lerobot/bi_so_follower"
        s.system().primary.connect()


def test_missing_lerobot_and_low_memory_are_explained(tmp_path, monkeypatch):
    with pytest.raises(WorkerError) as err:
        LeRobotWorker("/no/such/python", log_path=tmp_path / "a.log").call("info")
    assert err.value.code == "lerobot_missing"
    monkeypatch.setattr(bridge, "find_python", lambda configured: sys.executable)
    with pytest.raises(WorkerError) as err:
        LeRobotWorker(log_path=tmp_path / "a.log", min_free_memory_mb=10**9).call("info")
    assert err.value.code == "low_memory"


def test_the_first_robot_starts_lerobot(tmp_path):
    """Connecting and calibrating keep the process alive before their first call, which has to start it."""
    w = LeRobotWorker(
        sys.executable, log_path=tmp_path / "w.log", min_free_memory_mb=0, idle_stop_s=0, env={"PYTHONPATH": str(FAKE)}
    )
    try:
        w.retain("left")
        assert not w.running and w.call("robot_types")["types"]
        os.kill(w.pid, 9)
        w._process.wait(5)
        with pytest.raises(WorkerError, match="unexpectedly"):
            w.call("robot_types")
        w.retain("left")  # the person connects again
        assert w.call("robot_types")["types"]
    finally:
        w.close()


def test_worker_stops_when_idle_and_reports_a_crash(tmp_path):
    w = LeRobotWorker(
        sys.executable,
        log_path=tmp_path / "w.log",
        min_free_memory_mb=0,
        idle_stop_s=0.3,
        env={"PYTHONPATH": str(FAKE)},
    )
    assert w.call("info")["lerobot"] == "0.0.0"
    end = time.monotonic() + 10
    while w.running and time.monotonic() < end:
        time.sleep(0.05)
    assert not w.running
    w.retain("arm")
    w._users.clear()
    w.call("info")
    w.retain("arm")
    w._process.kill()
    w._process.wait()
    with pytest.raises(WorkerError) as err:
        w.call("info")
    assert err.value.code == "worker_lost"
    w.close()


def test_usb_id_wins_over_a_port_number_and_marks_another_device(tmp_path, monkeypatch):
    from zion_agent.robots import calibration

    by_id = tmp_path / "by-id"
    by_id.mkdir()
    for n in ("arm-A", "arm-B"):
        (tmp_path / f"tty{n}").touch()
        (by_id / n).symlink_to(tmp_path / f"tty{n}")
    monkeypatch.setattr(calibration, "SERIAL_BY_ID", by_id)
    slot = RobotSlotConfig(arm_id="left", kind="lerobot/so101", port=str(tmp_path / "ttyarm-B"), device_id="arm-A")
    assert resolve_port(slot) == str(by_id / "arm-A")
    store = CalibrationStore(tmp_path / "cal")
    store.save(slot, "lerobot")
    assert store.status(slot)["state"] == "ok"
    slot.device_id = ""
    assert store.status(slot)["state"] == "other_device"


def test_direct_rebot_is_calibrated_in_its_zero_pose(tmp_path):
    from test_rebot_adapter import FakeController, FakeMode

    config = AppConfig()
    config.storage.data_dir = str(tmp_path)
    config.hardware.usb_robots = [RobotSlotConfig(arm_id="main", port="can0")]
    build = lambda: RobotRegistry.create_system(  # noqa: E731
        "hardware://rebot_b601_rs", config, controller_factory=FakeController, mode_enum=FakeMode
    )[0]
    FakeController.instances.clear()
    with pytest.raises(RobotError) as err:
        build().connect_all()
    assert err.value.code == "calibration_required" and not FakeController.instances
    manager = CalibrationManager(config, dict, controller_factory=FakeController, mode_enum=FakeMode)
    state = manager.start("main")
    assert "Support" in state["prompt"] and not FakeController.instances
    state = manager.answer("main", state["prompt_id"])
    assert "zero pose" in state["prompt"]
    assert manager.answer("main", state["prompt_id"])["status"] == "done"
    assert FakeController.instances[-1].closed and FakeController.instances[-1].enable_calls == 0
    system = build()
    system.connect_all()
    assert all(abs(v) < 1e-3 for v in system.primary.get_state().joint_positions_deg.values())
    system.disconnect_all()
