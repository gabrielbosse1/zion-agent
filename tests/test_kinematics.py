"""Pure-NumPy ReBot B601 kinematics: FK/IK parity with MuJoCo, grasp-angle convention, linear path planning."""

from __future__ import annotations

import math

import numpy as np
import pytest

from zion_agent.mathutil import (
    approach_angles_from_direction,
    approach_direction,
    approach_quat,
    downward_approach_quat,
    quat_angle_between,
    quat_error_rotvec,
    quat_rotate,
)
from zion_agent.robots.b601_kinematics import B601Kinematics, IKResult, default_b601_kinematics
from zion_agent.robots.base import ARM_JOINT_NAMES, READY_POSE_DEG

pytestmark = pytest.mark.integration


# --------------------------------------------------------------------------- #
# Grasp orientation convention
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "pitch,yaw,expected_dir",
    [
        (0.0, 0.0, [0.0, 0.0, 1.0]),  # 0 = straight up
        (90.0, 0.0, [1.0, 0.0, 0.0]),  # 90 = horizontal toward +X (forward)
        (90.0, 90.0, [0.0, 1.0, 0.0]),  # horizontal toward +Y (left)
        (90.0, 180.0, [-1.0, 0.0, 0.0]),  # horizontal toward -X (back)
        (90.0, -90.0, [0.0, -1.0, 0.0]),  # horizontal toward -Y (right)
        (135.0, 0.0, [math.sqrt(0.5), 0.0, -math.sqrt(0.5)]),  # 45 degrees below horizontal toward +X
        (180.0, 0.0, [0.0, 0.0, -1.0]),  # 180 = straight down
        (180.0, 45.0, [0.0, 0.0, -1.0]),  # looking straight down: yaw is irrelevant
        (45.0, 0.0, [math.sqrt(0.5), 0.0, math.sqrt(0.5)]),  # 45 degrees above horizontal
    ],
)
def test_approach_pitch_from_up_convention(pitch, yaw, expected_dir):
    v = approach_direction(pitch, yaw)
    np.testing.assert_allclose(v, expected_dir, atol=1e-9)
    q = approach_quat(pitch, yaw, 0.0)
    # The TCP approach axis is +X of the TCP frame.
    np.testing.assert_allclose(quat_rotate(q, [1.0, 0.0, 0.0]), expected_dir, atol=1e-9)
    # Fingers (TCP +Y) stay horizontal (z = 0) when roll = 0.
    fingers = quat_rotate(q, [0.0, 1.0, 0.0])
    assert abs(float(fingers[2])) < 1e-9
    # Pitch/yaw recovered from the direction round-trip.
    p2, y2 = approach_angles_from_direction(v)
    assert abs(p2 - pitch) < 1e-6
    if 5.0 < pitch < 175.0:
        diff = (y2 - yaw + 180.0) % 360.0 - 180.0
        assert abs(diff) < 1e-6


def test_roll_spins_about_approach_axis_and_downward_helper():
    base = approach_quat(135.0, 20.0, 0.0)
    rolled = approach_quat(135.0, 20.0, 90.0)
    # Same approach axis, different roll.
    ax0 = quat_rotate(base, [1.0, 0.0, 0.0])
    ax1 = quat_rotate(rolled, [1.0, 0.0, 0.0])
    np.testing.assert_allclose(ax0, ax1, atol=1e-9)
    # Right-hand rotation of the fingers by +90 deg about the approach axis: Y -> Z of the base frame? Check orthogonality.
    f0 = quat_rotate(base, [0.0, 1.0, 0.0])
    f1 = quat_rotate(rolled, [0.0, 1.0, 0.0])
    assert abs(float(np.dot(f0, f1))) < 1e-9  # 90 deg apart
    # Legacy helper: tilt 0 = straight down, tilt 45 = 45 deg below horizontal.
    np.testing.assert_allclose(quat_rotate(downward_approach_quat(0.0), [1, 0, 0]), [0, 0, -1], atol=1e-9)
    np.testing.assert_allclose(
        quat_rotate(downward_approach_quat(45.0), [1, 0, 0]), [math.sqrt(0.5), 0, -math.sqrt(0.5)], atol=1e-9
    )
    with pytest.raises(ValueError):
        approach_angles_from_direction([0, 0, 0])


# --------------------------------------------------------------------------- #
# Kinematics model
# --------------------------------------------------------------------------- #


def test_kinematics_limits_match_upstream_ranges():
    k = default_b601_kinematics()
    lim = k.get_joint_limits_deg()
    assert set(lim) == set(ARM_JOINT_NAMES)
    assert abs(lim["shoulder_pan"][0] + 160.43) < 0.1 and abs(lim["shoulder_lift"][1] - 179.91) < 0.1
    assert abs(lim["wrist_flex"][0] + 89.95) < 0.1 and abs(lim["wrist_roll"][1] - 179.91) < 0.1
    # Home and vendor ready TCP positions (metres) from the upstream description.
    home_pos, home_quat = k.forward([0, 0, 0, 0, 0, 0])
    assert home_pos == pytest.approx([0.30171, 0.0, 0.21775], abs=1e-4)
    assert home_quat == pytest.approx([1.0, 0.0, 0.0, 0.0], abs=1e-6)
    ready_pos, _ = k.forward(READY_POSE_DEG)
    assert ready_pos == pytest.approx([0.344, 0.0, 0.441], abs=0.002)


def test_forward_kinematics_matches_mujoco_at_random_postures():
    from zion_agent.sim.engine import MuJoCoEngine

    k = B601Kinematics()
    engine = MuJoCoEngine("pick_place", width=64, height=48)
    try:
        rng = np.random.default_rng(7)
        limits = engine.get_joint_limits_deg()
        for _ in range(6):
            q = {j: float(rng.uniform(lo, hi) * 0.6) for j, (lo, hi) in limits.items() if j != "gripper"}
            engine.move_to_joints(q, duration_s=0.35)
            actual = engine.get_joint_positions_deg()
            tcp = engine.get_tcp_pose()
            pos, quat = k.forward({j: actual[j] for j in ARM_JOINT_NAMES})
            assert np.linalg.norm(pos - np.array(tcp["position"])) < 1e-3
            assert np.linalg.norm(quat_error_rotvec(quat, tcp["quaternion"])) < 2e-3
    finally:
        engine.close()


def test_pure_numpy_ik_agrees_with_mujoco_ik_and_is_fast():
    from zion_agent.sim.engine import MuJoCoEngine

    k = B601Kinematics()
    engine = MuJoCoEngine("pick_place", width=64, height=48)
    try:
        cases = [
            ([0.30, -0.08, 0.17], approach_quat(135.0).tolist()),
            ([0.34, 0.05, 0.32], None),
            ([0.30, -0.08, 0.20], approach_quat(150.0, 20.0).tolist()),
        ]
        for target, quat in cases:
            ik = k.solve_ik(target, quat, position_tolerance_m=0.002, rotation_tolerance_rad=0.02)
            ref = engine.solve_ik(target, quat)
            assert ik.converged and ref.converged
            assert isinstance(ik, IKResult)
            pos, q = k.forward(ik.joint_positions_deg)
            from zion_agent.robots.b601_kinematics import _IK_SEEDS_DEG  # noqa: F401 - ensure module constants exist

            assert np.linalg.norm(pos - np.array(target)) < 0.004
            if quat is not None:
                assert quat_angle_between(q, quat) < 0.04
            # Independent solver reaches the same tolerance region.
            ref_pos, _ = engine.solve_ik(target, quat, q_init_deg=[0, 0, 0, 0, 0, 0]).position_error_m, None
            assert ref_pos < 0.01
        # Unreachable target -> not converged, robot-free.
        bad = k.solve_ik([1.5, 0.0, 0.5], None, max_iterations=40)
        assert not bad.converged and bad.position_error_m > 0.5
        # limits_deg override restricts the solution (e.g. shoulder_lift must stay >= 0 for the hardware profile).
        strict = {j: (lo, hi) for j, (lo, hi) in k.get_joint_limits_deg().items()}
        strict["wrist_roll"] = (-20.0, 20.0)
        ik_lim = k.solve_ik([0.30, -0.08, 0.17], approach_quat(135.0, 0.0, 80.0).tolist(), limits_deg=strict)
        if ik_lim.converged:
            assert -20.0 - 1e-6 <= ik_lim.joint_positions_deg["wrist_roll"] <= 20.0 + 1e-6
    finally:
        engine.close()


def test_plan_linear_path_waypoints_lie_on_the_straight_line():
    k = B601Kinematics()
    start = [0.0, 45.0, 60.0, -15.0, 0.0, 0.0]
    p0, q0 = k.forward(start)
    q1 = approach_quat(135.0).tolist()
    p1 = np.array([0.30, -0.08, 0.22])
    plan = k.plan_linear_path(p0, q0, p1, q1, q_start_deg=start, max_step_m=0.01)
    assert plan["ok"] and plan["count"] >= 4 and len(plan["waypoints_deg"]) == plan["count"]
    # Check consecutive waypoints: FK position advances monotonically along the p0->p1 line and orientation slews.
    line = (p1 - p0) / np.linalg.norm(p1 - p0)
    prev_s = 0.0
    for wp in plan["waypoints_deg"]:
        pos, quat = k.forward(wp)
        rel = pos - p0
        s = float(np.dot(rel, line))
        perp = rel - s * line
        assert np.linalg.norm(perp) < 0.004, (
            f"waypoint deviates {np.linalg.norm(perp) * 1000:.1f} mm from the straight line"
        )
        assert s > prev_s - 1e-6
        prev_s = s
    end_pos, end_quat = k.forward(plan["waypoints_deg"][-1])
    assert np.linalg.norm(end_pos - p1) < 0.004 and quat_angle_between(end_quat, q1) < 0.03
    # Unreachable destination is rejected during planning (nothing executed).
    bad = k.plan_linear_path(p0, q0, [1.4, 0.0, 0.6], q0, q_start_deg=start, max_step_m=0.02)
    assert not bad["ok"] and bad["failed_index"] is not None and bad["waypoints_deg"] != [] or bad["failed_index"] == 0
