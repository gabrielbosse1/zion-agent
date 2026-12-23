"""Emergency stop of a whole setup, and grasping with a gripper that reports nothing.

The arms are stand-ins. No motor was switched off by these tests.
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

from zion_agent.robots.base import CommandResult, RobotError, RobotState
from zion_agent.robots.system import RobotSystem, stop_arms
from zion_agent.tools import control, manipulation
from zion_agent.tools.base import Services, ToolContext, ToolError


class Arm:
    kind = "hardware"

    def __init__(self, arm_id, fail=None, wait=0.0):
        self.arm_id = self.robot_id = self.name = arm_id
        self.fail, self.wait = fail, wait
        self.stopped = self.estop_latched = self.is_connected = False

    def check_ready(self):
        pass

    def connect(self):
        self.is_connected = True

    def disconnect(self):
        self.is_connected = False

    def emergency_stop(self):
        time.sleep(self.wait)
        if self.fail:
            raise self.fail
        self.stopped = self.estop_latched = True

    def release_emergency_stop(self):
        if self.fail:
            raise self.fail
        self.estop_latched = False


def setup(*arms, vla=None):
    system = RobotSystem([(a.arm_id, a) for a in arms], robot_id="arms", label="arms")
    services = Services()
    services.app = SimpleNamespace(robot_system=system)
    services.robot_provider = system.resolve
    services.vla = vla
    return system, ToolContext(services, origin="llm")


def test_one_failing_arm_never_keeps_the_others_running():
    lost = Arm("left", fail=RobotError("estop_incomplete", "The motors did not answer."))
    crash = Arm("middle", fail=ZeroDivisionError("bug"))
    good = Arm("right")
    _, ctx = setup(lost, crash, good)
    with pytest.raises(ToolError) as err:
        control._emergency_stop(ctx)
    assert good.stopped
    assert err.value.code == "estop_incomplete" and "Cut the power" in err.value.message
    assert "left: The motors did not answer." in err.value.message and "middle" in err.value.message
    assert "right:" not in err.value.message


def test_arms_stop_together_and_a_stuck_one_is_reported():
    arms = {f"a{i}": Arm(f"a{i}", wait=0.2) for i in range(8)}
    begin = time.monotonic()
    assert stop_arms(arms) == {}
    assert time.monotonic() - begin < 1.0 and all(a.stopped for a in arms.values())
    assert "did not answer" in stop_arms({"stuck": Arm("stuck", wait=1.0)}, wait_s=0.05)["stuck"]


def test_choosing_one_robot_still_stops_every_robot():
    left, right = Arm("left"), Arm("right")
    _, ctx = setup(left, right)
    ctx.robot_selector = "left"
    assert control._emergency_stop(ctx)["ok"]
    assert left.stopped and right.stopped


def test_robots_stop_before_and_without_the_policy():
    arm = Arm("left")
    seen = []

    def cancel():
        seen.append(arm.stopped)
        raise RuntimeError("the policy hangs")

    _, ctx = setup(arm, vla=SimpleNamespace(cancel_active=cancel))
    assert control._emergency_stop(ctx)["ok"]
    assert seen == [True]


def test_a_stop_while_connecting_disconnects_everything():
    left, right = Arm("left"), Arm("right")
    system, _ = setup(left, right)
    left.connect = lambda: (setattr(left, "is_connected", True), system.emergency_stop())
    with pytest.raises(RobotError) as err:
        system.connect_all()
    assert err.value.code == "estop_latched"
    assert not left.is_connected and not right.is_connected


def test_release_tries_every_arm_and_reports_the_one_that_stays_stopped():
    left, right = Arm("left"), Arm("right")
    _, ctx = setup(left, right)
    control._emergency_stop(ctx)
    left.fail = RobotError("position_unknown", "Put it back in its start pose.")
    with pytest.raises(ToolError) as err:
        control._release_emergency_stop(ctx)
    assert err.value.code == "position_unknown"
    assert left.estop_latched and not right.estop_latched


@pytest.mark.parametrize(("first", "released"), [("ui", False), ("llm", True)])
def test_a_model_releases_only_its_own_stop(first, released):
    arm = Arm("left")
    _, model = setup(arm)
    person = ToolContext(model.services, origin="ui")
    control._emergency_stop(person if first == "ui" else model)
    control._emergency_stop(model)
    if released:
        control._release_emergency_stop(model)
    else:
        with pytest.raises(ToolError) as err:
            control._release_emergency_stop(model)
        assert err.value.code == "release_needs_person"
        control._release_emergency_stop(person)
    assert not arm.estop_latched


def test_a_model_does_not_release_a_motor_fault():
    arm = Arm("left")
    _, model = setup(arm)
    arm.estop_latched = True
    with pytest.raises(ToolError):
        control._release_emergency_stop(model)


class Gripper(Arm):
    """Moves its gripper and measures nothing."""

    def __init__(self):
        super().__init__("left")
        self.sent, self.lock = [], threading.Lock()

    def clock_s(self):
        return time.monotonic()

    def get_effort(self):
        return {"force_source": "none", "contact_force_n": None, "opening_percent": self.sent[-1] if self.sent else 0}

    def gripper_percent_for_gap_m(self, gap):
        return gap / 0.1 * 100

    def gripper_gap_m(self, percent):
        return percent / 100 * 0.1

    def set_gripper(self, percent, **_):
        self.sent.append(percent)
        return CommandResult(ok=True, reached=True)

    def get_capabilities(self):
        return SimpleNamespace(gripper_joint="gripper")

    def get_state(self):
        return RobotState(
            gripper_open_percent=self.sent[-1] if self.sent else 0.0,
            tcp_pose=SimpleNamespace(position=[0.3, 0, 0.2], quaternion=[1, 0, 0, 0]),
            extra={"unmeasured_joints": ["gripper"]},
        )


def test_a_gripper_without_feedback_closes_by_width_and_claims_nothing():
    arm = Gripper()
    _, ctx = setup(arm)
    with pytest.raises(ToolError) as err:
        manipulation._grasp_object(ctx)
    assert err.value.code == "force_unavailable" and "expected_width_m" in err.value.message
    result = manipulation._grasp_object(ctx, expected_width_m=0.04)
    assert arm.sent == [100.0, pytest.approx(36.0)]
    assert result["ok"] and result["force_reached"] is False and result["confirmed"] is False
    assert result["contact_force_n"] is None
    checked = manipulation._verify_grasp(ctx)
    assert checked["confirmed"] is False and checked["basis"] == "none" and checked["fingers_holding"] is None
