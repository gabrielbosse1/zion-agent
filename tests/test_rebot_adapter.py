"""Unit tests for the physical reBot B601-RS adapter using a fake MotorBridge controller.

These tests mirror the real ``motorbridge`` API (verified against motorbridge 0.6.1)
but do NOT touch CAN hardware.  Physical hardware remains untested here.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import pytest

from zion_agent.robots.base import JOINT_NAMES, RobotError
from zion_agent.robots.rebot_b601 import (
    REBOT_RS_MIT_KD,
    REBOT_RS_MIT_KP,
    REBOT_RS_MOTORS,
    ReBotB601Config,
    ReBotB601RSAdapter,
)


class FakeMode:
    MIT = 1
    POS_VEL = 2
    VEL = 3
    FORCE_POS = 4


@dataclass
class FakeState:
    pos: float
    vel: float = 0.0
    torq: float = 0.0
    t_mos: float = 35.0
    t_rotor: float = 38.0
    fault_code: int = 0


class FakeMotor:
    def __init__(self, can_id, feedback_id, model, bus):
        self.can_id = can_id
        self.feedback_id = feedback_id
        self.model = model
        self.bus = bus
        self.enabled = False
        self.mode = None
        self.closed = False
        self.commands = []  # (pos, vel, kp, kd, tau)
        self._state = FakeState(pos=0.0)
        self._target = 0.0
        self.temperature = 35.0
        self.fault_code = 0

    def ensure_mode(self, mode, timeout_ms=1000):
        assert self.enabled is False  # adapter must configure before enabling
        self.mode = mode

    def enable(self):
        self.enabled = True

    def disable(self):
        self.enabled = False

    def clear_error(self):
        pass

    def close(self):
        self.closed = True

    def set_zero_position(self):
        self._target = self._state.pos = 0.0

    def send_mit(self, pos, vel, kp, kd, tau):
        if not self.enabled:
            raise RuntimeError("motor disabled")
        self.commands.append((pos, vel, kp, kd, tau))
        self._target = pos  # instant servo response for tests

    def request_feedback(self):
        pass

    def get_state(self):
        # Move quickly toward target when enabled.
        if self.enabled:
            self._state.pos = self._target
            self._state.t_mos = self.temperature
            self._state.fault_code = self.fault_code
        return self._state


class FakeController:
    instances: list["FakeController"] = []

    def __init__(self, channel="can0"):
        self.channel = channel
        self.motors: dict[int, FakeMotor] = {}
        self.closed = False
        self.enabled = False
        self.disable_calls = 0
        self.enable_calls = 0
        FakeController.instances.append(self)

    def add_robstride_motor(self, motor_id, feedback_id, model):
        m = FakeMotor(motor_id, feedback_id, model, self)
        self.motors[motor_id] = m
        return m

    def enable_all(self):
        self.enable_calls += 1
        self.enabled = True
        for m in self.motors.values():
            m.enable()

    def disable_all(self):
        self.disable_calls += 1
        self.enabled = False
        for m in self.motors.values():
            m.disable()

    def poll_feedback_once(self):
        pass

    def close(self):
        self.closed = True


@pytest.fixture
def adapter():
    FakeController.instances.clear()
    cfg = ReBotB601Config(port="can0", command_rate_hz=200.0, max_velocity_deg_s=1000.0, position_tolerance_deg=1.0)
    a = ReBotB601RSAdapter(cfg, controller_factory=FakeController, mode_enum=FakeMode)
    yield a
    if a.is_connected:
        a.disconnect()


def test_connect_configures_all_seven_robstride_motors(adapter):
    adapter.connect()
    ctrl = FakeController.instances[-1]
    assert adapter.is_connected and ctrl.channel == "can0"
    assert sorted(ctrl.motors) == [1, 2, 3, 4, 5, 6, 7]
    assert sorted(ctrl.motors) == [1, 2, 3, 4, 5, 6, 7]
    assert ctrl.motors[1].model == "rs-06" and ctrl.motors[3].model == "rs-06"
    assert ctrl.motors[4].model == "rs-00" and ctrl.motors[7].model == "rs-00"
    assert all(m.feedback_id == 0xFD for m in ctrl.motors.values())
    assert all(m.mode == FakeMode.MIT for m in ctrl.motors.values())
    assert all(m.enabled for m in ctrl.motors.values())
    assert ctrl.enable_calls == 1 and ctrl.disable_calls == 1  # disabled before configuring


def test_connect_without_driver_raises_driver_missing():
    # No injected factory and motorbridge may exist; simulate failure by pointing at a missing channel
    # through a factory that raises, which must surface as hardware_error.
    def broken(_port):
        raise RuntimeError("no such device can9")

    a = ReBotB601RSAdapter(ReBotB601Config(port="can9"), controller_factory=broken, mode_enum=FakeMode)
    with pytest.raises(RobotError) as exc:
        a.connect()
    assert exc.value.code == "hardware_error" and "can9" in exc.value.message
    assert not a.is_connected


def test_state_conversion_frame_and_gripper_percent(adapter):
    adapter.connect()
    ctrl = FakeController.instances[-1]
    # Simulate raw motor angles: raw degrees -> motor radians; canonical = -raw.
    ctrl.motors[1]._target = math.radians(-30.0)  # canonical shoulder_pan = +30
    ctrl.motors[2]._target = math.radians(-45.0)  # canonical shoulder_lift = +45
    ctrl.motors[7]._target = math.radians(-135.0)  # canonical gripper raw = 135 deg -> 50 %
    st = adapter.get_state()
    assert abs(st.joint_positions_deg["shoulder_pan"] - 30.0) < 1e-6
    assert abs(st.joint_positions_deg["shoulder_lift"] - 45.0) < 1e-6
    assert abs(st.gripper_open_percent - 50.0) < 1e-6
    assert abs(st.joint_positions_deg["gripper"] - 135.0) < 1e-6
    assert st.temperatures_c["shoulder_pan"] == 35.0
    # TCP pose is computed from the pure-NumPy kinematics of the vendored B601 chain.
    from zion_agent.robots.b601_kinematics import B601Kinematics

    exp_pos, _exp_quat = B601Kinematics().forward(st.joint_positions_deg)
    assert st.tcp_pose is not None and len(st.tcp_pose.position) == 3
    for a, b in zip(st.tcp_pose.position, exp_pos):
        assert abs(a - float(b)) < 1e-6
    assert abs(float(np.linalg.norm(st.tcp_pose.quaternion)) - 1.0) < 1e-6
    assert st.extra["can_port"] == "can0"


def test_command_joints_converts_sign_gains_clips_and_reaches(adapter):
    adapter.connect()
    ctrl = FakeController.instances[-1]
    res = adapter.command_joints(
        {"shoulder_lift": 30.0, "wrist_roll": -20.0, "shoulder_pan": 999.0}, duration_s=0.04, timeout_s=2.0
    )
    assert res.ok and res.reached
    assert res.clipped == {"shoulder_pan": 999.0}
    assert abs(res.final_state.joint_positions_deg["shoulder_lift"] - 30.0) < 1.0
    assert abs(res.final_state.joint_positions_deg["wrist_roll"] + 20.0) < 1.0
    # shoulder_pan clipped to its canonical upper limit 145
    assert abs(res.final_state.joint_positions_deg["shoulder_pan"] - 145.0) < 1.0
    # sent MIT commands use negated motor radians and LeRobot RS gains
    last = ctrl.motors[2].commands[-1]
    assert abs(last[0] - math.radians(-30.0)) < 0.05
    assert last[2] == REBOT_RS_MIT_KP["shoulder_lift"] and last[3] == REBOT_RS_MIT_KD["shoulder_lift"]
    assert last[1] == 0.0 and last[4] == 0.0
    assert adapter.health_check().ok


def test_set_gripper(adapter):
    adapter.connect()
    res = adapter.set_gripper(100.0, duration_s=0.03, timeout_s=2.0)
    assert res.ok and res.reached
    assert abs(res.final_state.gripper_open_percent - 100.0) < 1.0
    res2 = adapter.set_gripper(-20.0, duration_s=0.03, timeout_s=2.0)  # clamped to 0
    assert res2.ok and abs(FakeController.instances[-1].motors[7].commands[-1][0]) < 0.02


def test_end_effector_ik_and_cartesian_moves_use_kinematics(adapter):
    """The hardware adapter now supports full IK end-effector control from the vendored chain."""
    adapter.connect()
    info = adapter.get_info()
    assert info["supports_cartesian"] is True and adapter.supports_cartesian
    from zion_agent.mathutil import approach_quat, quat_angle_between

    # 1. solve_ik does not move the motors.
    ctrl = FakeController.instances[-1]
    before_cmds = sum(len(m.commands) for m in ctrl.motors.values())
    q = approach_quat(135.0, 0.0, 0.0).tolist()  # 45 degrees below horizontal toward +X
    ik = adapter.solve_ik([0.30, -0.08, 0.20], q, position_tolerance_m=0.002, rotation_tolerance_rad=0.02)
    assert ik.converged and ik.position_error_m < 0.002 and ik.rotation_error_rad < 0.02
    assert sum(len(m.commands) for m in ctrl.motors.values()) == before_cmds, "solve_ik must not command motors"
    # The IK solution respects the adapter's conservative soft limits.
    limits = adapter.get_joint_limits()
    for j, v in ik.joint_positions_deg.items():
        assert limits[j][0] - 1e-6 <= v <= limits[j][1] + 1e-6
    # FK of the solution matches the target.
    from zion_agent.robots.b601_kinematics import B601Kinematics

    pos, quat = B601Kinematics().forward(ik.joint_positions_deg)
    assert np.linalg.norm(pos - np.array([0.30, -0.08, 0.20])) < 0.002
    assert quat_angle_between(quat, q) < 0.02

    # 2. move_cartesian solves IK and streams joint commands; the fake motors converge.
    res = adapter.move_cartesian(
        [0.30, -0.08, 0.20],
        q,
        duration_s=0.05,
        timeout_s=3.0,
        ik_options={"position_tolerance_m": 0.002, "rotation_tolerance_rad": 0.02},
    )
    assert res.ok and res.reached, (res.message, res.error)
    st = adapter.get_state()
    assert np.linalg.norm(np.array(st.tcp_pose.position) - np.array([0.30, -0.08, 0.20])) < 0.01
    assert quat_angle_between(st.tcp_pose.quaternion, q) < 0.05
    assert "ik" in res.details and res.details["ik"]["converged"] is True

    # 3. Unreachable pose: ik_unreachable, no new motor commands.
    cmds_before = sum(len(m.commands) for m in ctrl.motors.values())
    bad = adapter.move_cartesian([1.5, 0.0, 0.5], q, duration_s=0.05, timeout_s=2.0)
    assert not bad.ok and bad.error["code"] == "ik_unreachable"
    assert sum(len(m.commands) for m in ctrl.motors.values()) == cmds_before

    # 4. Linear Cartesian move: straight-line path planned with IK waypoints, then streamed.
    target = [0.31, -0.05, 0.24]
    lin = adapter.move_linear_cartesian(target, q, duration_s=0.2, timeout_s=5.0, ik_options={"max_step_m": 0.01})
    assert lin.ok and lin.reached, (lin.message, lin.error, lin.details)
    assert lin.details["waypoints"] >= 2 and lin.details["waypoints_sent"] == lin.details["waypoints"]
    st2 = adapter.get_state()
    assert np.linalg.norm(np.array(st2.tcp_pose.position) - np.array(target)) < 0.01
    # A linear target that is unreachable is rejected before any motion.
    cmds_before = sum(len(m.commands) for m in ctrl.motors.values())
    bad_lin = adapter.move_linear_cartesian([1.6, 0.0, 0.6], q, duration_s=0.2, timeout_s=3.0)
    assert not bad_lin.ok and bad_lin.error["code"] == "ik_unreachable"
    assert sum(len(m.commands) for m in ctrl.motors.values()) == cmds_before

    # 5. Euler/quaternion orientation helpers still work through the shared orientation resolver is tool-level;
    #    here we check position-only IK.
    ik_free = adapter.solve_ik([0.33, 0.02, 0.30], None)
    assert ik_free.converged and ik_free.position_error_m < 0.004 and ik_free.rotation_error_rad == 0.0


def test_emergency_stop_disables_torque_and_blocks_commands(adapter):
    adapter.connect()
    ctrl = FakeController.instances[-1]
    adapter.emergency_stop()
    assert adapter.estop_latched and not ctrl.enabled
    for m in ctrl.motors.values():
        assert not m.enabled
    with pytest.raises(RobotError) as exc:
        adapter.command_joints({"shoulder_lift": 10})
    assert exc.value.code == "estop_latched"
    adapter.release_emergency_stop()
    assert not adapter.estop_latched and ctrl.enabled
    assert adapter.command_joints({"shoulder_lift": 5}, duration_s=0.03, timeout_s=1.0).ok


def test_overtemperature_and_motor_fault_disable_torque(adapter):
    adapter.connect()
    ctrl = FakeController.instances[-1]
    ctrl.motors[3].temperature = 99.0
    res = adapter.command_joints({"elbow_flex": 10}, duration_s=0.02, timeout_s=1.0)
    assert not res.ok and res.error["code"] == "estop_latched"
    assert adapter.estop_latched and not ctrl.enabled
    adapter.release_emergency_stop()
    ctrl.motors[3].temperature = 35.0
    ctrl.motors[4].fault_code = 4
    res2 = adapter.command_joints({"wrist_flex": 10}, duration_s=0.02, timeout_s=1.0)
    assert not res2.ok
    assert "motor_fault" in adapter._last_move_error
    assert adapter.estop_latched and not ctrl.enabled


def test_stop_motion_and_emergency_stop_during_motion(adapter):
    adapter.connect()
    res_holder = {}

    import threading

    def run():
        res_holder["res"] = adapter.command_joints({"shoulder_pan": 100.0}, duration_s=0.5, timeout_s=5.0)

    t = threading.Thread(target=run)
    t.start()
    time.sleep(0.08)
    adapter.stop_motion()
    t.join(timeout=3.0)
    res = res_holder["res"]
    assert res.ok and not res.reached and "stopped" in res.message.lower()

    def run2():
        res_holder["res2"] = adapter.command_joints({"shoulder_pan": -100.0}, duration_s=0.5, timeout_s=5.0)

    t2 = threading.Thread(target=run2)
    t2.start()
    time.sleep(0.08)
    adapter.emergency_stop()
    t2.join(timeout=3.0)
    res2 = res_holder["res2"]
    assert not res2.ok and res2.error["code"] == "estop_latched"


def test_health_reports_temperature_and_latency(adapter):
    adapter.connect()
    h = adapter.health_check()
    assert h.ok and h.connected and h.latency_ms is not None
    assert h.details["max_temperature_c"] == 35.0
    assert h.details["estop_latched"] is False
    info = adapter.get_info()
    assert info["kind"] == "hardware" and "FALLS" in info["notes"]
    assert info["motor_can_ids"]["gripper"] == 7


def test_disconnect_disables_and_closes(adapter):
    adapter.connect()
    ctrl = FakeController.instances[-1]
    adapter.disconnect()
    assert not adapter.is_connected and ctrl.closed
    assert all(m.closed and not m.enabled for m in ctrl.motors.values())
    adapter.disconnect()  # idempotent
    with pytest.raises(RobotError):
        adapter.get_state()


def test_all_motor_sign_conversions_roundtrip_and_commands_never_exceed_limits():
    FakeController.instances.clear()
    cfg = ReBotB601Config(
        port="can0",
        command_rate_hz=200.0,
        max_velocity_deg_s=20.0,
        max_gripper_velocity_deg_s=180.0,
        position_tolerance_deg=1.0,
    )
    a = ReBotB601RSAdapter(cfg, controller_factory=FakeController, mode_enum=FakeMode)
    a.connect()
    ctrl = FakeController.instances[-1]
    limits = a.get_joint_limits()
    # Set raw motor angles for every arm joint to canonical +31 deg (motor rad = -31 deg).
    for j in JOINT_NAMES[:-1]:
        ctrl.motors[REBOT_RS_MOTORS[j][0]]._target = math.radians(-31.0)
    st = a.get_state()
    for j in JOINT_NAMES[:-1]:
        assert abs(st.joint_positions_deg[j] - 31.0) < 1e-6, j
    # Gripper raw 135 deg -> 50 %.
    ctrl.motors[7]._target = math.radians(-135.0)
    assert abs(a.get_state().gripper_open_percent - 50.0) < 1e-6
    # Extreme command clips before sending; every sent motor position is within the
    # physical soft-limit range with the expected negative sign for all 7 motors.
    a.config.max_velocity_deg_s = 1000.0
    res = a.command_joints({j: 9999.0 for j in JOINT_NAMES}, duration_s=0.01, timeout_s=2.0)
    assert res.ok and res.clipped
    for j in JOINT_NAMES:
        lo, hi = limits[j]
        motor = ctrl.motors[REBOT_RS_MOTORS[j][0]]
        pos_rad, vel, kp, kd, tau = motor.commands[-1]
        canonical = -math.degrees(pos_rad)
        assert lo - 1e-6 <= canonical <= hi + 1e-6, (j, canonical, limits[j])
        assert abs(vel) < 1e-12 and abs(tau) < 1e-12
    # A short explicit duration is extended to respect max_velocity_deg_s=20
    # (10 deg at <=20 deg/s needs >=0.5 s) and requested higher velocity cannot loosen it.
    a.config.max_velocity_deg_s = 20.0
    for j in JOINT_NAMES[:-1]:
        ctrl.motors[REBOT_RS_MOTORS[j][0]]._target = math.radians(-10.0)  # canonical +10
    ctrl.motors[7]._target = 0.0
    a.get_state()
    t0 = time.perf_counter()
    r2 = a.command_joints({"shoulder_pan": 20.0}, duration_s=0.01, timeout_s=2.0, max_velocity_deg_s=10000.0)
    elapsed = time.perf_counter() - t0
    assert r2.ok and elapsed >= 0.45, elapsed
    a.disconnect()


def test_emergency_stop_falls_back_to_each_motor_and_reports_the_ones_left_on(adapter, monkeypatch):
    adapter.connect()
    ctrl = FakeController.instances[-1]

    def broken():
        raise OSError("bus off")

    monkeypatch.setattr(ctrl, "disable_all", broken)
    adapter.emergency_stop()
    assert not any(m.enabled for m in ctrl.motors.values())

    adapter.release_emergency_stop()
    monkeypatch.setattr(ctrl.motors[3], "disable", broken)
    with pytest.raises(RobotError) as exc:
        adapter.emergency_stop()
    assert exc.value.code == "estop_incomplete" and "elbow_flex" in exc.value.message
    assert adapter.estop_latched
    assert [i for i, m in ctrl.motors.items() if m.enabled] == [3]


def test_no_command_reaches_a_motor_after_the_stop(adapter, monkeypatch):
    adapter.connect()
    ctrl = FakeController.instances[-1]
    first = ctrl.motors[1]
    send = first.send_mit
    monkeypatch.setattr(first, "send_mit", lambda *a: (send(*a), adapter.emergency_stop()))
    result = adapter.command_joints({"shoulder_pan": 5.0}, duration_s=0.05)
    assert not result.ok and result.error["code"] == "estop_latched"
    assert all(not m.commands for i, m in ctrl.motors.items() if i != 1)
    assert not any(m.enabled for m in ctrl.motors.values())


def test_release_holds_the_pose_the_arm_fell_to(adapter):
    adapter.connect()
    ctrl = FakeController.instances[-1]
    adapter.command_joints({"shoulder_lift": 40.0}, duration_s=0.05)
    adapter.emergency_stop()
    ctrl.motors[2]._state.pos = ctrl.motors[2]._target = math.radians(-3.0)
    adapter.release_emergency_stop()
    assert ctrl.motors[2].commands[-1][0] == pytest.approx(math.radians(-3.0))
    assert ctrl.motors[2].commands[-1][2] > 0  # stiff, so it holds


def test_a_latched_robot_does_not_power_its_motors_when_connecting(adapter):
    adapter.emergency_stop()
    with pytest.raises(RobotError) as exc:
        adapter.connect()
    assert exc.value.code == "estop_latched"
    assert FakeController.instances[-1].enable_calls == 0


def test_lost_feedback_during_motion_latches_the_stop(adapter, monkeypatch):
    adapter.connect()
    ctrl = FakeController.instances[-1]
    polls = iter(range(100))

    def poll():
        if next(polls) > 2:
            raise OSError("no frames")

    monkeypatch.setattr(ctrl, "poll_feedback_once", poll)
    result = adapter.command_joints({"shoulder_pan": 20.0}, duration_s=0.3)
    assert not result.ok and result.error["code"] == "feedback_error"
    assert adapter.estop_latched and not ctrl.enabled
