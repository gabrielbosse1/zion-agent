import math

import pytest

from zion_agent.config import AppConfig
from zion_agent.robots.base import (
    GRIPPER_RAW_DEG_MAX,
    HOME_POSE_DEG,
    JOINT_NAMES,
    READY_POSE_DEG,
    Pose,
    RobotError,
    RobotState,
    normalize_joint_name,
    quat_to_euler,
)
from zion_agent.robots.mock import MockReBot
from zion_agent.robots.registry import HARDWARE_ID, MOCK_ID, SIM_PREFIX, RobotRegistry


def test_joint_name_normalisation_and_aliases():
    assert normalize_joint_name("J1") == "shoulder_pan"
    assert normalize_joint_name("joint3") == "elbow_flex"
    assert normalize_joint_name("wrist-pitch") == "wrist_flex"
    assert normalize_joint_name(" J7 ") == "gripper"
    assert normalize_joint_name("shoulder_lift") == "shoulder_lift"
    with pytest.raises(RobotError) as exc:
        normalize_joint_name("tail")
    assert exc.value.code == "invalid_joint"


def test_pose_serialisation_and_euler():
    p = Pose(position=[0.1, 0.2, 0.3], quaternion=[1.0, 0.0, 0.0, 0.0])
    d = p.to_dict()
    assert d["position_m"] == [0.1, 0.2, 0.3]
    assert d["euler_rpy_deg"] == [0.0, 0.0, 0.0]
    # Yaw of +30 degrees about Z: quaternion [cos(15deg), 0, 0, sin(15deg)].
    r, pitch, yaw = quat_to_euler([0.9659258, 0.0, 0.0, 0.2588190])
    assert abs(math.degrees(r)) < 1e-3 and abs(math.degrees(pitch)) < 1e-3 and abs(math.degrees(yaw) - 30.0) < 1e-2
    # Pitch of +90 degrees about Y: [cos(45deg), 0, sin(45deg), 0].
    r, pitch, yaw = quat_to_euler([0.7071068, 0.0, 0.7071068, 0.0])
    assert abs(abs(math.degrees(pitch)) - 90.0) < 1e-2

def test_mock_robot_full_interface():
    r = MockReBot()
    assert not r.is_connected
    with pytest.raises(RobotError) as exc:
        r.get_state()
    assert exc.value.code == "not_connected"
    r.connect()
    st = r.get_state()
    assert set(st.joint_positions_deg) == set(JOINT_NAMES)
    assert st.gripper_open_percent == 0.0 and r.health_check().ok
    res = r.command_joints({"j2": 30, "gripper": 135.0}, duration_s=0.1)  # gripper in raw degrees (135 = 50 %)
    assert res.ok and res.reached
    assert r.get_state().joint_positions_deg["shoulder_lift"] == 30.0
    assert abs(r.get_state().gripper_open_percent - 50.0) < 1e-6
    assert r.set_gripper(25.0).ok and abs(r.get_state().gripper_open_percent - 25.0) < 1e-6
    # clipping to limits
    res2 = r.command_joints({"shoulder_pan": 999})
    assert res2.clipped == {"shoulder_pan": 999.0}
    assert r.get_state().joint_positions_deg["shoulder_pan"] == 145.0 or r.get_state().joint_positions_deg["shoulder_pan"] == r.get_joint_limits()["shoulder_pan"][1]
    with pytest.raises(RobotError) as exc:
        r.command_joints({"shoulder_pan": float("nan")})
    assert exc.value.code == "invalid_argument"
    with pytest.raises(RobotError) as exc:
        r.command_joints({"nope": 1})
    assert exc.value.code == "invalid_joint"
    g = r.set_gripper(100)
    assert g.ok and r.get_state().gripper_open_percent == 100.0
    cart = r.move_cartesian([0.3, 0.0, 0.3])
    assert not cart.ok and cart.error["code"] == "unsupported"
    r.emergency_stop()
    assert r.estop_latched
    with pytest.raises(RobotError) as exc:
        r.command_joints({"elbow_flex": 10})
    assert exc.value.code == "estop_latched"
    r.release_emergency_stop()
    assert r.command_joints({"elbow_flex": 10}).ok
    info = r.get_info()
    assert info["kind"] == "mock" and info["supports_cartesian"] is False
    r.disconnect()
    assert not r.is_connected


def test_registry_discovery_unified_entries():
    entries = RobotRegistry.discover()
    ids = [e.robot_id for e in entries]
    for scene in ("pick_place", "sorting", "connector"):
        assert SIM_PREFIX + scene in ids
    assert HARDWARE_ID in ids and MOCK_ID in ids
    sim = next(e for e in entries if e.robot_id == SIM_PREFIX + "pick_place")
    assert sim.kind == "simulation" and sim.available is True
    mock = next(e for e in entries if e.robot_id == MOCK_ID)
    assert mock.available is False and "removed" in (mock.label + " " + mock.reason).lower()
    removed_sim = next(e for e in entries if e.robot_id == "sim://so101_approx/pick_place")
    assert removed_sim.available is False and "removed" in (removed_sim.label + " " + removed_sim.reason).lower()
    removed_lr = next(e for e in entries if e.robot_id == "hardware://lerobot/so101")
    assert removed_lr.available is False and "removed" in (removed_lr.label + " " + removed_lr.reason).lower()
    hw = next(e for e in entries if e.robot_id == HARDWARE_ID)
    assert hw.kind == "hardware"
    # In this environment there is no CAN interface, so hardware is unavailable with a reason.
    if not hw.available:
        assert "CAN" in hw.reason or "motorbridge" in hw.reason


def test_registry_parse_and_create():
    assert RobotRegistry.parse("sim://rebot_b601_rs/sorting") == {"kind": "simulation", "model": "rebot_b601_rs", "scene": "sorting", "raw": "sim://rebot_b601_rs/sorting"}
    assert RobotRegistry.parse(HARDWARE_ID)["kind"] == "hardware"
    assert RobotRegistry.parse(MOCK_ID)["kind"] == "mock"
    assert RobotRegistry.parse("garbage")["kind"] == "unknown"
    with pytest.raises(RobotError) as mock_exc:
        RobotRegistry.create(MOCK_ID, AppConfig())
    assert mock_exc.value.code == "unsupported_robot"
    with pytest.raises(RobotError) as removed_exc:
        RobotRegistry.create("sim://so101_approx/pick_place", AppConfig())
    assert removed_exc.value.code == "unsupported_robot"
    robot2, engine2 = RobotRegistry.create("sim://rebot_b601_rs/nonexistent_scene", AppConfig())
    assert engine2 is not None and engine2.scene == "pick_place"  # falls back to the default scene
    engine2.close()
    hw, engine3 = RobotRegistry.create(HARDWARE_ID, AppConfig())
    assert hw.kind == "hardware" and engine3 is None and hw.get_joint_limits()["gripper"] == (0.0, 270.0)
