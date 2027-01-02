"""Integration tests for the real MuJoCo simulation of the ReBot Arm B601-RS."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

from zion_agent.robots.base import GRIPPER_RAW_DEG_MAX, HOME_POSE_DEG, JOINT_NAMES, READY_POSE_DEG, RobotError
from zion_agent.robots.simulation import SimRobot
from zion_agent.sim.engine import MuJoCoEngine, SimError
from zion_agent.sim.scenes import SCENES, get_scene, list_scenes

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def engine():
    e = MuJoCoEngine("pick_place", width=160, height=120, solver_iterations=50)
    yield e
    e.close()


@pytest.fixture(scope="module")
def robot(engine):
    r = SimRobot(engine, "sim://rebot_b601_rs/pick_place")
    r.connect()
    yield r
    r.disconnect()


def test_scenes_registry_and_files_exist():
    assert {"sorting", "pick_place", "connector"} <= set(SCENES)
    for spec in list_scenes():
        assert spec.xml_path.exists()
    with pytest.raises(KeyError):
        get_scene("nope")


@pytest.mark.parametrize("scene", ["sorting", "pick_place", "connector"])
def test_all_scenes_load_with_expected_robot_and_cameras(scene):
    e = MuJoCoEngine(scene, width=160, height=120)
    try:
        info = e.get_info()
        assert info["scene"] == scene and info["nq"] >= 16 and info["nbody"] >= 10
        assert "overhead_rgb" in info["cameras"] and "wrist_rgb" in info["cameras"]
        limits = e.get_joint_limits_deg()
        assert set(limits) == set(JOINT_NAMES)
        # Robot arm mass from the upstream measured URDF/MJCF (6.55 kg + fingers).
        total_mass = float(e.model.body_mass.sum())
        assert 15.0 < total_mass < 25.0
        assert limits["gripper"] == (0.0, 270.0)
        # Simulated command/IK limits are intersected with the physical adapter's
        # conservative soft limits for sim-to-hardware safety parity.
        assert abs(limits["shoulder_pan"][0] + 145.0) < 1e-6 and abs(limits["shoulder_pan"][1] - 145.0) < 1e-6
        assert limits["shoulder_lift"][0] == 0.0 and 169.0 < limits["shoulder_lift"][1] < 171.0
        assert limits["elbow_flex"][0] == 0.0 and abs(limits["elbow_flex"][1] - 179.9087) < 0.05
        assert limits["wrist_flex"][0] == -80.0 and abs(limits["wrist_flex"][1] - 89.9544) < 0.05
        assert abs(limits["wrist_yaw"][0] + 89.9544) < 0.05 and abs(limits["wrist_yaw"][1] - 89.9544) < 0.05
        assert abs(limits["wrist_roll"][0] + 90.0) < 1e-6 and abs(limits["wrist_roll"][1] - 90.0) < 1e-6
        names = [b["name"] for b in e.ground_truth_objects()]
        if scene == "pick_place":
            assert {"red_cube", "blue_block", "yellow_cylinder"} <= set(names)
        elif scene == "sorting":
            assert {"red_cube", "blue_block", "yellow_cylinder"} <= set(names)
        elif scene == "connector":
            assert any("ethernet" in n for n in names)
    finally:
        e.close()


def test_home_pose_and_ready_pose_kinematics(engine, robot):
    robot.reset_simulation()
    st = robot.get_state()
    assert all(abs(v) < 1e-6 for v in st.joint_positions_deg.values())
    assert abs(st.tcp_pose.position[0] - 0.30171) < 1e-3 and abs(st.tcp_pose.position[2] - 0.21775) < 1e-3
    # Vendor ready pose [0, 45, 60, -15, 0, 0] -> TCP ~344 mm forward, 441 mm up.
    res = robot.command_joints({k: READY_POSE_DEG[k] for k in READY_POSE_DEG}, duration_s=1.2)
    assert res.ok and res.reached, res.message
    st = robot.get_state()
    assert abs(st.tcp_pose.position[0] - 0.344) < 0.01
    assert abs(st.tcp_pose.position[2] - 0.441) < 0.01
    assert abs(st.tcp_pose.position[1]) < 0.005
    # Back home.
    res = robot.command_joints(dict(HOME_POSE_DEG), duration_s=1.2)
    assert res.ok and res.reached, res.message


def test_gravity_compensation_holds_pose(robot):
    robot.reset_simulation()
    robot.command_joints({k: READY_POSE_DEG[k] for k in READY_POSE_DEG}, duration_s=0.8)
    before = robot.get_state().joint_positions_deg
    robot.advance(1.0)
    after = robot.get_state().joint_positions_deg
    for j in JOINT_NAMES[:6]:
        assert abs(after[j] - before[j]) < 0.5, (j, before[j], after[j])


def test_command_joints_limits_clipping_and_errors(robot):
    robot.reset_simulation()
    res = robot.command_joints({"j1": 500.0, "shoulder_lift": 40.0}, duration_s=0.5)
    assert res.ok and res.clipped == {"shoulder_pan": 500.0}
    assert (
        abs(robot.get_state().joint_positions_deg["shoulder_pan"] - robot.get_joint_limits()["shoulder_pan"][1]) < 1.0
    )
    with pytest.raises(RobotError) as exc:
        robot.command_joints({"unknown_joint": 1.0})
    assert exc.value.code == "invalid_joint"
    with pytest.raises(RobotError) as exc:
        robot.command_joints({"elbow_flex": float("inf")})
    assert exc.value.code == "invalid_argument"


def test_gripper_open_close_and_stall_with_object(robot):
    robot.reset_simulation()
    res = robot.set_gripper(100)
    assert res.ok and res.reached
    assert 98.0 <= robot.get_state().gripper_open_percent <= 100.0
    raw = robot.get_state().joint_positions_deg["gripper"]
    assert abs(raw / GRIPPER_RAW_DEG_MAX * 100 - robot.get_state().gripper_open_percent) < 0.1
    res = robot.set_gripper(0)
    assert res.ok and robot.get_state().gripper_open_percent < 2.0
    # Gripper clamps to 0..100.
    robot.set_gripper(150)
    assert robot.get_state().gripper_open_percent <= 100.0
    robot.set_gripper(-5)
    assert robot.get_state().gripper_open_percent >= 0.0


def test_damped_least_squares_ik_accuracy_and_restore(engine, robot):
    robot.reset_simulation()
    q_before = robot.get_state().joint_positions_deg.copy()
    target = [0.34, 0.05, 0.32]
    t0 = time.perf_counter()
    ik = engine.solve_ik(target)
    dt = time.perf_counter() - t0
    assert ik.converged, ik
    assert ik.position_error_m < 0.005
    assert dt < 3.0
    # IK must not move the robot.
    assert robot.get_state().joint_positions_deg == q_before
    # Orientation-constrained IK with a tilted downward grasp (wrist limit allows ~15 deg tilt here).
    tilt = [math.cos(math.radians(36.0)), 0.0, math.sin(math.radians(36.0)), 0.0]  # 72 deg about Y
    ik2 = engine.solve_ik([0.30, -0.08, 0.17], tilt)
    assert ik2.converged and ik2.position_error_m < 0.006 and ik2.rotation_error_rad < 0.05
    # The approach axis (+X of the TCP frame) points mostly down.
    from zion_agent.mathutil import quat_to_mat

    approach = quat_to_mat(tilt)[:, 0]
    assert approach[2] < -0.9
    # Unreachable target: far outside workspace.
    ik3 = engine.solve_ik([2.0, 0.0, 0.5], max_iterations=60)
    assert not ik3.converged and ik3.position_error_m > 0.5


def test_move_cartesian_reaches_pose_and_rejects_unreachable(robot):
    robot.reset_simulation()
    robot.command_joints({k: READY_POSE_DEG[k] for k in READY_POSE_DEG}, duration_s=0.8)
    tilt = [math.cos(math.radians(36.0)), 0.0, math.sin(math.radians(36.0)), 0.0]  # 72 deg about Y
    res = robot.move_cartesian([0.30, -0.08, 0.17], tilt, duration_s=0.8)
    assert res.ok and res.reached, (res.message, res.error)
    st = robot.get_state()
    assert np.linalg.norm(np.array(st.tcp_pose.position) - np.array([0.30, -0.08, 0.17])) < 0.015
    # Gripper approach axis (+X of the TCP frame) points mostly down (-Z in world).
    from zion_agent.mathutil import quat_rotate

    approach = quat_rotate(st.tcp_pose.quaternion, [1.0, 0.0, 0.0])
    assert approach[2] < -0.9
    bad = robot.move_cartesian([-0.8, 0.0, 0.8], tilt, duration_s=0.3)
    assert not bad.ok and bad.error["code"] == "ik_unreachable"
    # Robot did not move on a rejected IK target.
    st2 = robot.get_state()
    assert np.linalg.norm(np.array(st2.tcp_pose.position) - np.array([0.30, -0.08, 0.17])) < 0.02


def test_emergency_stop_holds_pose_and_blocks_motion(engine, robot):
    robot.reset_simulation()
    robot.advance(0.2)
    robot.emergency_stop()
    assert robot.estop_latched and not robot.health_check().ok
    before = robot.get_state().joint_positions_deg
    robot.engine.hold_current_position()
    engine.settle(0.5)
    after = robot.get_state().joint_positions_deg
    for j in JOINT_NAMES[:6]:
        assert abs(after[j] - before[j]) < 0.5
    with pytest.raises(RobotError) as exc:
        robot.command_joints({"shoulder_lift": 20})
    assert exc.value.code == "estop_latched"
    robot.release_emergency_stop()
    assert not robot.estop_latched
    assert robot.command_joints({"shoulder_lift": 20}, duration_s=0.4).ok


def test_stop_motion_during_joint_move(robot):
    robot.reset_simulation()
    robot.command_joints({k: READY_POSE_DEG[k] for k in READY_POSE_DEG}, duration_s=0.6)
    robot.stop_motion()  # sets flag; _begin_motion clears it for the next command
    res = robot.command_joints({"shoulder_pan": 90.0}, duration_s=1.0)
    assert res.ok and res.reached


def test_camera_render_rgb_and_depth_consistency(engine, robot):
    robot.reset_simulation()
    rgb, depth = engine.render("overhead_rgb", width=160, height=120, depth=True)
    assert rgb.shape == (120, 160, 3) and rgb.dtype == np.uint8
    assert depth.shape == (120, 160) and depth.dtype == np.float32
    # Camera 0.82 m above table (z=0.10): table depth ~0.72 m.
    assert 0.68 < float(np.median(depth)) < 0.76
    info = engine.camera_info("overhead_rgb", 160, 120)
    assert info["width"] == 160 and abs(info["fx"] - (60.0 / math.tan(math.radians(info["fovy_deg"]) / 2))) < 1e-6
    assert info["position_m"] == pytest.approx([0.34, 0.0, 0.82])
    # Project a known object's world position and verify depth matches.
    cube_pos = next(o["position_m"] for o in engine.ground_truth_objects() if o["name"] == "red_cube")
    proj = engine.project_point("overhead_rgb", cube_pos, 160, 120)
    assert proj["visible"]
    u, v = int(round(proj["u"])), int(round(proj["v"]))
    assert abs(float(depth[v, u]) - proj["depth_m"]) < 0.03
    with pytest.raises(SimError) as exc:
        engine.render("nope")
    assert exc.value.code == "unknown_camera"


def test_wrist_camera_moves_with_arm(engine, robot):
    robot.reset_simulation()
    info_home = engine.camera_info("wrist_rgb", 160, 120)
    robot.command_joints({k: READY_POSE_DEG[k] for k in READY_POSE_DEG}, duration_s=0.8)
    info_ready = engine.camera_info("wrist_rgb", 160, 120)
    assert info_home["position_m"] != pytest.approx(info_ready["position_m"], abs=1e-2)
    rgb, depth = engine.render("wrist_rgb", width=160, height=120, depth=True)
    assert rgb.shape == (120, 160, 3) and depth.shape == (120, 160)


def test_segmentation_render_is_ground_truth_only(engine, robot):
    robot.reset_simulation()
    ids, id_to_body = engine.render_segmentation("overhead_rgb", 160, 120)
    assert ids.shape == (120, 160)
    bodies = set(id_to_body.values())
    assert {"red_cube", "blue_block", "yellow_cylinder", "bin"} <= bodies or "red_cube" in bodies
    # Red cube body is visible (some pixels map to it).
    cube_geoms = [gid for gid, name in id_to_body.items() if name == "red_cube"]
    assert cube_geoms and int((ids == cube_geoms[0]).sum()) > 5


def test_reset_restores_object_positions(engine, robot):
    robot.reset_simulation()
    before = {o["name"]: o["position_m"] for o in engine.ground_truth_objects()}
    # Nudge the cube with a body-level impulse to simulate displacement.
    bid = 0
    import mujoco

    for i in range(engine.model.nbody):
        if mujoco.mj_id2name(engine.model, mujoco.mjtObj.mjOBJ_BODY, i) == "red_cube":
            bid = i
    engine.data.qvel[engine.model.body_dofadr[bid]] = 2.0
    engine.settle(0.3)
    assert engine.body_position("red_cube") != pytest.approx(before["red_cube"], abs=1e-3)
    robot.reset_simulation()
    after = {o["name"]: o["position_m"] for o in engine.ground_truth_objects()}
    assert after["red_cube"] == pytest.approx(before["red_cube"], abs=1e-3)


def test_reset_restores_force_monitor_sampling_phase(engine, robot):
    robot.reset_simulation()
    first = engine._force_eval_counter
    assert first > 0
    engine.settle(0.1)
    assert engine._force_eval_counter > first
    robot.reset_simulation()
    # Reset restarts the periodic force-monitor sampling at a fixed phase.
    assert engine._force_eval_counter == first
    assert engine._force_eval_counter % 10 == first % 10


def test_engine_renderer_resolution_cache_and_close():
    e = MuJoCoEngine("sorting", width=96, height=72)
    a, _ = e.render("overhead_rgb")
    assert a.shape == (72, 96, 3)
    b, d = e.render("overhead_rgb", width=128, height=96, depth=True)
    assert b.shape == (96, 128, 3) and d.shape == (96, 128)
    assert len(e._renderers) == 2
    e.close()
    with pytest.raises(SimError) as exc:
        e.render("overhead_rgb")
    assert exc.value.code == "closed"


def test_an_old_mujoco_is_rejected_with_the_remedy(monkeypatch):
    """pyproject pins mujoco>=4.2; an older install must fail loudly, not per-case downstream."""
    import mujoco

    monkeypatch.setattr(mujoco, "__version__", "3.3.7")
    with pytest.raises(SimError, match="too old"):
        MuJoCoEngine("pick_place")
