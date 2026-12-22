"""Strict real-model + LeRobot configuration parity tests (simulation == hardware).

Only the repository's real vendored ReBot Arm B601-RS model is supported.  The
former SO-101 primitive placeholder, generic LeRobot adapters and mock registry
robot are removed/unsupported and must be reported explicitly, never selected.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from zion_agent.config import AppConfig, RobotSlotConfig
from zion_agent.robots.base import RobotError
from zion_agent.robots.rebot_b601 import ReBotB601Config, ReBotB601RSAdapter
from zion_agent.robots.rebot_b601_config import (
    DEFAULT_CALIBRATION,
    EFFECTIVE_LIMITS_DEG,
    JOINT_DIRECTIONS,
    JOINT_NAMES,
    LEROBOT_PUBLIC_LIMITS_DEG,
    LEROBOT_RAW_LIMITS_DEG,
    MIT_KD,
    MIT_KP,
    MOTOR_CAN_IDS,
    MOTOR_MODELS,
    parity_report,
)
from zion_agent.robots.registry import RobotRegistry
from zion_agent.sim.models import REMOVED_ROBOT_MODELS, ROBOT_MODELS


def test_only_real_b601_model_is_supported_and_files_are_present():
    assert "rebot_b601_rs" in ROBOT_MODELS
    # Robot-agnostic expansion: MuJoCo Menagerie manipulator arms are registered
    # alongside the vendored B601 model (all with real model files).
    assert {"franka_emika_panda", "universal_robots_ur5e", "robotstudio_so101"} <= set(ROBOT_MODELS)
    assert "so101_approx" in REMOVED_ROBOT_MODELS
    root = Path(__file__).resolve().parents[1]
    assert not (root / "src" / "zion_agent" / "sim" / "assets" / "so101").exists()
    report = parity_report()
    assert report["ok"], report
    assert report["files"]["ok"] and report["files"]["missing"] == []
    assert report["files"]["mesh_refs_checked"] > 20
    assert report["kinematics"]["ok"], report["kinematics"]["problems"]
    assert Path(report["files"]["urdf"]).is_file()
    assert Path(report["files"]["mjcf"]).is_file()
    assert Path(report["files"]["mjcf_full"]).is_file()


def test_lerobot_rs_profile_fields_are_encoded_exactly():
    # Mirrors LeRobot rebot_b601_follower/motor_family.py RS_PROFILE.
    assert JOINT_NAMES == (
        "shoulder_pan",
        "shoulder_lift",
        "elbow_flex",
        "wrist_flex",
        "wrist_yaw",
        "wrist_roll",
        "gripper",
    )
    assert JOINT_DIRECTIONS == {j: -1.0 for j in JOINT_NAMES}
    assert LEROBOT_PUBLIC_LIMITS_DEG == {
        "shoulder_pan": (-145.0, 145.0),
        "shoulder_lift": (-170.0, 0.0),
        "elbow_flex": (-200.0, 0.0),
        "wrist_flex": (-90.0, 80.0),
        "wrist_yaw": (-90.0, 90.0),
        "wrist_roll": (-90.0, 90.0),
        "gripper": (-270.0, 0.0),
    }
    assert LEROBOT_RAW_LIMITS_DEG == {
        "shoulder_pan": (-145.0, 145.0),
        "shoulder_lift": (0.0, 170.0),
        "elbow_flex": (0.0, 200.0),
        "wrist_flex": (-80.0, 90.0),
        "wrist_yaw": (-90.0, 90.0),
        "wrist_roll": (-90.0, 90.0),
        "gripper": (0.0, 270.0),
    }
    assert MIT_KP == {
        "shoulder_pan": 50.0,
        "shoulder_lift": 150.0,
        "elbow_flex": 150.0,
        "wrist_flex": 50.0,
        "wrist_yaw": 50.0,
        "wrist_roll": 50.0,
        "gripper": 12.0,
    }
    assert MIT_KD == {
        "shoulder_pan": 3.0,
        "shoulder_lift": 10.0,
        "elbow_flex": 10.0,
        "wrist_flex": 5.0,
        "wrist_yaw": 4.0,
        "wrist_roll": 4.0,
        "gripper": 0.05,
    }
    assert MOTOR_MODELS == {
        "shoulder_pan": "rs-06",
        "shoulder_lift": "rs-06",
        "elbow_flex": "rs-06",
        "wrist_flex": "rs-00",
        "wrist_yaw": "rs-00",
        "wrist_roll": "rs-00",
        "gripper": "rs-00",
    }
    assert {j: v[0] for j, v in MOTOR_CAN_IDS.items()} == {j: i + 1 for i, j in enumerate(JOINT_NAMES)}
    assert all(v[1] == 0xFD for v in MOTOR_CAN_IDS.values())
    assert DEFAULT_CALIBRATION == {
        "shoulder_pan": {"id": 1, "drive_mode": 0, "homing_offset": 0, "range_min": -145, "range_max": 145},
        "shoulder_lift": {"id": 2, "drive_mode": 0, "homing_offset": 0, "range_min": 0, "range_max": 170},
        "elbow_flex": {"id": 3, "drive_mode": 0, "homing_offset": 0, "range_min": 0, "range_max": 200},
        "wrist_flex": {"id": 4, "drive_mode": 0, "homing_offset": 0, "range_min": -80, "range_max": 90},
        "wrist_yaw": {"id": 5, "drive_mode": 0, "homing_offset": 0, "range_min": -90, "range_max": 90},
        "wrist_roll": {"id": 6, "drive_mode": 0, "homing_offset": 0, "range_min": -90, "range_max": 90},
        "gripper": {"id": 7, "drive_mode": 0, "homing_offset": 0, "range_min": 0, "range_max": 270},
    }
    # Effective runtime limits are the shared LeRobot/mechanical intersection.
    for j in JOINT_NAMES:
        lo, hi = EFFECTIVE_LIMITS_DEG[j]
        assert lo >= LEROBOT_RAW_LIMITS_DEG[j][0] - 1e-9
        assert hi <= LEROBOT_RAW_LIMITS_DEG[j][1] + 1e-9


def _norm(v):
    if isinstance(v, dict):
        return {k: _norm(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_norm(x) for x in v]
    if isinstance(v, float):
        return round(v, 6)
    return v


def test_simulation_and_hardware_b601_parity():
    from zion_agent.robots.simulation import SimRobot
    from zion_agent.sim.engine import MuJoCoEngine

    hw = ReBotB601RSAdapter(ReBotB601Config(port="can0"))
    engine = MuJoCoEngine("pick_place", width=160, height=120)
    try:
        sim = SimRobot(engine, "sim://rebot_b601_rs/pick_place")
        sim_info, hw_info = _norm(sim.get_info()), _norm(hw.get_info())
        for key in (
            "model",
            "model_label",
            "manufacturer",
            "joints",
            "arm_joints",
            "dof",
            "arm_dof",
            "joint_frame",
            "lerobot_config",
            "home_pose_deg",
            "ready_pose_deg",
            "calibration",
            "workspace",
            "approximation",
        ):
            assert sim_info[key] == hw_info[key], key
        assert _norm(sim.get_joint_limits()) == _norm(hw.get_joint_limits()) == _norm(EFFECTIVE_LIMITS_DEG)
        sc, hc = _norm(sim.get_capabilities().to_dict()), _norm(hw.get_capabilities().to_dict())
        for key in (
            "model",
            "manufacturer",
            "arm_dof",
            "dof",
            "joint_names",
            "arm_joint_names",
            "gripper_joint",
            "joints",
            "end_effector",
            "approximation",
        ):
            assert sc[key] == hc[key], key
        # Home/zero offsets and calibration fields are the same defaults in both modes.
        assert hw_info["calibration"]["fields"] == sim_info["calibration"]["fields"]
        assert hw_info["calibration"]["joint_offsets_deg"] == sim_info["calibration"]["joint_offsets_deg"]
        assert all(v == 0.0 for v in hw_info["lerobot_config"]["joint_offsets_deg"].values())
        # Record sanity as JSON.
        json.dumps({"sim": sim_info, "hw": hw_info})
    finally:
        engine.close()


def test_removed_robots_are_marked_and_rejected():
    registry = RobotRegistry.parity_report()
    assert registry["ok"], registry
    supported_models = [s["model"] for s in registry["supported"]]
    assert supported_models[0] == "rebot_b601_rs"
    assert "franka_emika_panda" in supported_models
    removed_ids = {r["id"] for r in registry["removed"]}
    assert {"sim://so101_approx/<scene>", "hardware://lerobot/so101", "mock://rebot_b601_rs"} <= removed_ids
    cfg = AppConfig()
    entries = {d.robot_id: d for d in RobotRegistry.discover(cfg)}
    for rid in (
        "sim://so101_approx/pick_place",
        "sim://so101_approx/sorting",
        "hardware://lerobot/so101",
        "hardware://lerobot/so100",
        "mock://rebot_b601_rs",
    ):
        d = entries[rid]
        assert d.available is False
        assert "removed" in (d.label + " " + d.reason).lower()
    for rid in ("sim://so101_approx/pick_place", "hardware://lerobot/so101", "mock://rebot_b601_rs"):
        with pytest.raises(RobotError) as exc:
            RobotRegistry.create_system(rid, AppConfig())
        assert exc.value.code == "unsupported_robot"
    # Configured USB slots of a removed kind are refused even if present in old config.
    cfg = AppConfig()
    cfg.hardware.usb_robots = [RobotSlotConfig(arm_id="right", kind="lerobot/so101", port="/dev/ttyACM0")]
    with pytest.raises(RobotError) as exc2:
        RobotRegistry.create_system("hardware://rebot_b601_rs", cfg)
    assert exc2.value.code == "unsupported_robot"
    # apply_source_setup rejects removed simulation models and slot kinds.
    from zion_agent.app import HarnessApp

    cfg2 = AppConfig()
    app = HarnessApp(cfg2, connect=False)
    app.start()
    try:
        bad_sim = app.apply_source_setup("simulation", simulation_id="sim://so101_approx/pick_place", save=False)
        assert bad_sim["ok"] is False and "removed" in bad_sim["error"].lower()
        bad_usb = app.apply_source_setup(
            "usb",
            usb_robots=[{"arm_id": "x", "port": "can0", "kind": "lerobot/so101"}],
            usb_cameras=[{"name": "front", "camera_id": "cam_front"}],
            save=False,
        )
        assert bad_usb["ok"] is False and "unsupported/removed" in bad_usb["error"].lower()
    finally:
        app.shutdown()
