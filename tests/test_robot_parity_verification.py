"""URDF/MJCF/LeRobot joint-sign/order/offset parity tests for 1-arm and 2-arm setups."""

from __future__ import annotations

import pytest

from zion_agent.config import AppConfig, RobotSlotConfig
from zion_agent.robots.base import RobotError
from zion_agent.robots.parity_verification import (
    lerobot_reference_report,
    validate_slot_parity,
    verify_robots_parity,
)
from zion_agent.robots.rebot_b601_config import JOINT_NAMES
from zion_agent.robots.registry import RobotRegistry


@pytest.fixture(scope="module")
def parity():
    return verify_robots_parity(include_simulation=True)


def test_parity_verification_ok_for_1arm_and_2arm(parity):
    assert parity["ok"], parity["problems"]
    assert parity["quarantined"] == []
    assert parity["lerobot_checks"]["ok"], parity["lerobot_checks"]["problems"]
    assert parity["sign_roundtrip"]["ok"]
    single = [a for a in parity["arms"] if a["setup"] == "single_arm"]
    dual = [a for a in parity["arms"] if a["setup"] == "dual_arm"]
    assert len(single) == 1 and single[0]["arm_id"] == "main"
    assert {a["arm_id"] for a in dual} == {"left", "right"}
    for arm in parity["arms"]:
        assert arm["info_joint_order_ok"] is True
        assert arm["quarantined"] == []
        fk = arm["fk_parity"]
        assert fk["ok"], fk["problems"]
        assert fk["max_position_error_m"] < 1e-4
        assert fk["max_rotation_error_rad"] < 5e-3
        assert all(v["same_direction"] for v in fk["joint_sign_probes"].values())
    # 7 joints each with axis/limits/calibration/motor model parity.
    rows = parity["joint_rows"]
    assert [r["joint"] for r in rows] == list(JOINT_NAMES)
    assert all(r["axis_match"] for r in rows)
    assert all(r["zero_offset_deg"] == 0.0 and r["home_deg"] == 0.0 for r in rows)
    assert all(r["direction"] == -1.0 for r in rows)


def test_lerobot_reference_states_rs_profile_and_bimanual_prefixes():
    ref = lerobot_reference_report()
    assert ref["joint_names"] == list(JOINT_NAMES)
    assert ref["joint_directions"] == {j: -1.0 for j in JOINT_NAMES}
    assert ref["motor_models"]["shoulder_pan"] == "rs-06"
    assert ref["motor_models"]["wrist_flex"] == "rs-00"
    if ref.get("source") == "installed_lerobot":
        bi = ref["bimanual"]
        assert bi["left_prefix"] and bi["right_prefix"] and bi["composes_two_rebot_follower_configs"]
        assert bi["joint_order"][:7] == [f"left_{j}" for j in JOINT_NAMES]
        assert bi["joint_order"][7:] == [f"right_{j}" for j in JOINT_NAMES]


def test_quarantine_rejects_unknown_or_out_of_range_joint_configuration():
    good = RobotSlotConfig(arm_id="left", port="can0", calibration={"gripper": 1.0},
                           limits_deg={"shoulder_pan": (-100.0, 100.0)})
    validate_slot_parity(good, "left")
    bad_cases = [
        RobotSlotConfig(arm_id="left", port="can0", calibration={"not_a_joint": 1.0}),
        RobotSlotConfig(arm_id="left", port="can0", calibration={"shoulder_pan": 90.0}),
        RobotSlotConfig(arm_id="left", port="can0", calibration={"shoulder_pan": float("nan")}),
        RobotSlotConfig(arm_id="left", port="can0", limits_deg={"no_such_joint": (0.0, 1.0)}),
        RobotSlotConfig(arm_id="left", port="can0", limits_deg={"shoulder_pan": (10.0, -10.0)}),
    ]
    for slot in bad_cases:
        with pytest.raises(RobotError) as exc:
            validate_slot_parity(slot, "left")
        assert exc.value.code == "parity_quarantine"
        assert exc.value.details.get("arm_quarantined") is True


def test_two_arm_hardware_slots_construct_with_identical_parity_and_quarantine_bad_slot():
    cfg = AppConfig()
    cfg.hardware.usb_robots = [
        RobotSlotConfig(arm_id="left", port="can0"),
        RobotSlotConfig(arm_id="right", port="can1", calibration={"gripper": 1.0}),
    ]
    system, engine = RobotRegistry.create_system("hardware://rebot_b601_rs", cfg)
    try:
        assert engine is None
        assert list(system.arm_names) == ["left", "right"]
        for arm, robot in system.items():
            info = robot.get_info()
            assert info["joints"] == list(JOINT_NAMES)
            assert info["lerobot_config"]["joint_directions"] == {j: -1.0 for j in JOINT_NAMES}
            assert robot.get_joint_limits()["shoulder_pan"] == (-145.0, 145.0)
        assert system.resolve("right").get_info()["calibration"]["joint_offsets_deg"]["gripper"] == 1.0
    finally:
        pass
    # A bad joint/arm pair must quarantine construction instead of silently
    # compensating in the UI or prompt.
    cfg.hardware.usb_robots = [
        RobotSlotConfig(arm_id="left", port="can0"),
        RobotSlotConfig(arm_id="right", port="can1", calibration={"wrist_yaw": 120.0}),
    ]
    with pytest.raises(RobotError) as exc:
        RobotRegistry.create_system("hardware://rebot_b601_rs", cfg)
    assert exc.value.code == "parity_quarantine"
    assert exc.value.details["quarantined"][0]["arm"] == "right"
    assert exc.value.details["quarantined"][0]["joint"] == "wrist_yaw"


def test_registry_parity_report_includes_arms_parity():
    rep = RobotRegistry.parity_report()
    assert rep["ok"] is True
    assert rep["supported"][0]["model"] == "rebot_b601_rs"
