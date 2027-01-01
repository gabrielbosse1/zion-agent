"""Raw movement commands reach every kind of robot: joints, tool position and gripper.

The same commands go to the simulation, to the reBot's own adapter and to a LeRobot arm, once from the
agent's tools and once from a learned policy that gives joint positions many times per second. The motors
of the two real adapters are stand-ins: nothing here has run on a physical arm.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from test_lerobot_bridge import JOINTS, setup, worker  # noqa: F401
from test_policies import Cameras, Worker, finish, manager, spec
from test_rebot_adapter import adapter  # noqa: F401
from test_urdf_kinematics import FIVE, joint, write
from zion_agent.robots.registry import RobotRegistry
from zion_agent.robots.system import RobotSystem


def lerobot_arm(setup, tmp_path):  # noqa: F811
    s = setup("main")
    s.calibrate("main")
    body = "".join(
        joint(name, "base" if i == 0 else f"l{i}", f"l{i + 1}", xyz, axis, limit)
        for i, ((_, xyz, axis, limit), name) in enumerate(zip(FIVE, JOINTS))
    )
    slot = s.config.hardware.usb_robots[0]
    slot.urdf_path = str(write(tmp_path, body + joint("t", "l5", "tcp", "0.1 0 0", kind="fixed")))
    slot.urdf_tip, slot.model_confirmed = "tcp", True
    s.config.hardware.lerobot_max_velocity_deg_s = 100.0
    return s.system().primary


@pytest.fixture(params=["simulation", "rebot", "lerobot"])
def app(request, make_config, monkeypatch, tmp_path):
    """The whole agent, with the arm under test connected to it."""
    from zion_agent.app import HarnessApp

    cfg = make_config()
    cfg.vla.backend = "none"
    if request.param != "simulation":
        if request.param == "rebot":
            arm = request.getfixturevalue("adapter")
            arm.config.max_velocity_deg_s = 100.0
        else:
            arm = lerobot_arm(request.getfixturevalue("setup"), tmp_path)
        cfg.robot = "hardware://rebot_b601_rs"
        system = RobotSystem([("main", arm)], robot_id=cfg.robot)
        monkeypatch.setattr(RobotRegistry, "create_system", lambda *a, **k: (system, None))
    app = HarnessApp(cfg)
    app.start()
    if not app.robot.is_connected:
        app.connect_robots()
    assert app.robot.is_connected
    yield app
    app.shutdown()


def pose(app):
    return np.array(app.robot.get_state().tcp_pose.position)


def test_tools_move_joints_tool_and_gripper(app):
    robot = app.robot
    done = app.call_tool("move_to_joints", {"positions": {"shoulder_pan": 8.0}, "duration_s": 0.5})
    assert done.ok, done
    assert robot.get_state().joint_positions_deg["shoulder_pan"] == pytest.approx(8.0, abs=1.5)

    start = pose(app)
    if app.robot.get_capabilities().kind == "hardware":
        # With the gate on, Cartesian moves refuse on a robot without a collision model; it is off
        # by default now, so hardware moves run unchecked (small steps, look after each one).
        app.config.safety.require_collision_model_for_cartesian = True
        refused = app.call_tool("move_to_pose", {"x": start[0], "y": start[1] + 0.03, "z": start[2]})
        assert refused.error["code"] == "collision_model_unavailable"
        assert pose(app) == pytest.approx(start, abs=0.002)
        app.config.safety.require_collision_model_for_cartesian = False
    done = app.call_tool("move_to_pose", {"x": start[0], "y": start[1] + 0.03, "z": start[2]})
    assert done.ok, done
    assert pose(app) == pytest.approx(start + [0.0, 0.03, 0.0], abs=0.01)

    done = app.call_tool("set_gripper", {"open_percent": 60.0})
    assert done.ok, done
    assert robot.get_state().gripper_open_percent == pytest.approx(60.0, abs=5.0)


def policy_for(app, change):
    """A policy that answers with the joints it was shown plus ``change``."""
    joints = list(app.robot.get_joint_limits())

    class Policy(Worker):
        def call(self, op, *, timeout_s=None, **args):
            out = super().call(op, timeout_s=timeout_s, **args)
            return out if op != "policy_predict" else out - 1 + change

    size = len(joints)
    description = spec(size, size, action_names=joints, state_names=joints, fps=20.0)
    return manager(Policy(description), app.robots, Cameras("top"))


def test_a_policy_moves_the_arm_and_keeps_to_limits_and_speed(app):
    robot = app.robot
    limits = robot.get_joint_limits()
    pan = list(limits).index("shoulder_pan")
    before = robot.get_state().joint_positions_deg["shoulder_pan"]
    gentle = np.zeros(len(limits))
    gentle[pan] = 2.0
    record = finish(policy_for(app, gentle), max_steps=4)
    assert record["state"] == "succeeded", record
    after = robot.get_state().joint_positions_deg["shoulder_pan"]
    assert 1.0 < after - before < 9.0

    wild = np.zeros(len(limits))
    wild[pan] = 100_000.0
    record = finish(policy_for(app, wild), max_steps=4)
    assert record["state"] == "succeeded", record
    now = robot.get_state().joint_positions_deg
    # Four steps of 0.05 s at no more than 100 degrees per second.
    assert 0.0 < now["shoulder_pan"] - after <= 21.0, "faster than the arm may move"
    assert all(lo - 1.0 <= now[j] <= hi + 1.0 for j, (lo, hi) in limits.items())


def test_the_emergency_stop_ends_tools_and_policies(app):
    robot = app.robot
    app.config.safety.require_collision_model_for_cartesian = False
    step = np.zeros(len(robot.get_joint_limits()))
    step[0] = 1.0
    policies = policy_for(app, step)
    running = policies.start_task("move", max_steps=5000)
    end = time.monotonic() + 5
    while not policies.get_execution(running["execution_id"])["progress"] and time.monotonic() < end:
        time.sleep(0.02)
    app.call_tool("emergency_stop")
    record = policies.wait(running["execution_id"], timeout_s=5)
    assert record["state"] in ("failed", "cancelled"), record
    held = robot.get_state().joint_positions_deg
    for name, arguments in (
        ("move_to_joints", {"positions": {"shoulder_pan": 20.0}}),
        ("move_to_pose", {"x": 0.25, "y": 0.0, "z": 0.2}),
        ("set_gripper", {"open_percent": 10.0}),
    ):
        refused = app.call_tool(name, arguments)
        assert not refused.ok and refused.error["code"] == "estop_latched", (name, refused)
    assert finish(policies)["state"] == "failed"
    assert robot.get_state().joint_positions_deg == pytest.approx(held, abs=1.0)
