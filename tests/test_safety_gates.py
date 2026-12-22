"""Safety-gate and sim-to-hardware parity regression tests discovered by the harness campaign."""

from __future__ import annotations

from zion_agent.robots.rebot_b601 import REBOT_RS_CANONICAL_LIMITS


def _pan(app):
    return float(app.robot.get_state().joint_positions_deg["shoulder_pan"])


def test_out_of_limit_joint_is_refused_and_robot_does_not_move(sim_app):
    app = sim_app
    app.call_tool("reset_simulation", {})
    app.call_tool("move_ready", {"duration_s": 0.3})
    before = _pan(app)
    # Simulation limits are intersected with the physical adapter's conservative soft
    # limits (pan +/-145 deg), so 150 deg must be refused rather than silently clipped.
    r = app.call_tool("move_to_joints", {"positions": {"shoulder_pan": 150.0}, "duration_s": 0.2})
    assert not r.ok and r.error["code"] == "unsafe_motion"
    assert "joint_limit" in r.error["message"]
    assert abs(_pan(app) - before) < 1e-6
    plan = app.call_tool("plan_trajectory", {"joint_positions_deg": {"shoulder_pan": 150.0}})
    assert plan.ok and plan.data["ok"] is False
    assert any(v.startswith("joint_limit") for v in plan.data["violations"])
    # Within limits succeeds (duration is auto-extended for safe velocity/accel).
    ok = app.call_tool("move_to_joints", {"positions": {"shoulder_pan": 135.0}, "duration_s": 0.2})
    assert ok.ok and ok.data["ok"] is True and abs(_pan(app) - 135.0) < 2.0


def test_script_constraints_enforce_limit_margin_and_velocity(sim_app):
    app = sim_app
    app.call_tool("reset_simulation", {})
    before = _pan(app)
    r = app.run_python(
        "configure_end_effector(constraints={'min_limit_margin_deg': 30.0})\n"
        "refused = ''\n"
        "try:\n"
        "    move_to_joints(positions={'shoulder_pan': 135.0}, duration_s=0.3)\n"
        "except Exception as exc:\n"
        "    refused = str(exc)\n"
        "{'refused': refused}\n",
        timeout_s=10.0,
    )
    assert r.ok and r.data["ok"]
    assert "unsafe_motion" in r.data["result"]["refused"] and "limit_margin" in r.data["result"]["refused"]
    assert abs(_pan(app) - before) < 1e-6

    r2 = app.run_python(
        "configure_end_effector(constraints={'max_velocity_deg_s': 5.0})\n"
        "out = move_to_joints(positions={'shoulder_pan': 2.0}, duration_s=0.1)\n"
        "{'ok': out['ok'], 'timing': out.get('motion_timing'), 'pan': get_robot_state()['joint_positions_deg']['shoulder_pan']}\n",
        timeout_s=10.0,
    )
    assert r2.ok and r2.data["ok"], (r2.error, r2.data)
    out = r2.data["result"]
    assert out["ok"] is True and out["timing"]["max_velocity_deg_s"] == 5.0
    assert out["timing"]["duration_extended_for_safety"] is True
    # conservative peak-velocity bound: 1.875 * 2 deg / 5 deg/s = 0.75 s
    assert out["timing"]["minimum_safe_duration_s"] >= 0.7
    assert abs(out["pan"] - 2.0) < 1.0
    # Next script starts from defaults again.
    r3 = app.run_python("get_end_effector_config()['active_config']['is_default']", timeout_s=5.0)
    assert r3.ok and r3.data["result"] is True


def test_motion_tools_cap_requested_limits_and_report_timing(sim_app):
    app = sim_app
    app.call_tool("reset_simulation", {})
    plan = app.call_tool(
        "plan_trajectory",
        {
            "joint_positions_deg": {"shoulder_pan": 5.0},
            "max_velocity_deg_s": 360.0,
            "max_acceleration_deg_s2": 5000.0,
        },
    )
    assert plan.ok and plan.data["ok"] is True
    assert plan.data["motion_limits"]["max_velocity_deg_s"] == 60.0
    assert plan.data["motion_limits"]["max_acceleration_deg_s2"] == 240.0
    mov = app.call_tool(
        "move_to_joints",
        {
            "positions": {"shoulder_pan": 5.0},
            "duration_s": 0.02,
            "max_velocity_deg_s": 360.0,
        },
    )
    assert mov.ok and mov.data["ok"] is True
    timing = mov.data["motion_timing"]
    assert timing["max_velocity_deg_s"] == 60.0
    assert timing["requested_duration_s"] == 0.02
    assert timing["effective_duration_s"] > timing["requested_duration_s"]
    assert timing["duration_extended_for_safety"] is True
    # Relative linear/cartesian tools also expose timing and cannot move below table guard.
    r = app.call_tool("move_relative", {"dx": 0.0, "dy": 0.0, "dz": 0.02, "duration_s": 0.05})
    assert r.ok
    assert r.data.get("motion_timing", {}).get("minimum_safe_duration_s", 0) > 0


def test_simulation_limits_are_no_wider_than_hardware_soft_limits(sim_app):
    app = sim_app
    sim = app.robot.get_joint_limits()
    for joint, (lo, hi) in REBOT_RS_CANONICAL_LIMITS.items():
        slo, shi = sim[joint]
        assert slo >= lo - 1e-6 and shi <= hi + 1e-6, (joint, sim[joint], (lo, hi))
    # Find_IK solutions never exceed the conservative envelope.
    limits = app.robot.get_joint_limits()
    for x, y, z in [(0.24, -0.05, 0.18), (0.30, 0.04, 0.25), (0.38, 0.0, 0.30)]:
        for sol in app.robot.find_ik_solutions([x, y, z], None):
            for j, v in sol.joint_positions_deg.items():
                lo, hi = limits[j]
                assert lo - 1e-6 <= v <= hi + 1e-6


def test_ik_rejects_nonfinite_and_invalid_targets(sim_app):
    app = sim_app
    app.call_tool("reset_simulation", {})
    app.call_tool("move_ready", {"duration_s": 0.3})
    before = app.robot.get_state().joint_positions_deg
    for tool, args, code in [
        ("solve_ik", {"x": float("nan"), "y": 0.0, "z": 0.2}, "invalid_argument"),
        ("solve_ik", {"x": 0.3, "y": 0.0, "z": 0.2, "quaternion": [0, 0, 0, 0]}, "invalid_arguments"),
        ("solve_ik", {"x": 0.3, "y": 0.0, "z": 0.2, "approach_direction": [0, 0, 0]}, "invalid_arguments"),
        ("move_to_joints", {"positions": {"shoulder_pan": float("nan")}}, "invalid_arguments"),
        ("move_to_pose", {"x": 0.3, "y": 0.0, "z": 0.02}, "invalid_arguments"),
        ("move_relative", {"dx": 0.0, "dy": 0.0, "dz": -0.5}, "invalid_arguments"),
        (
            "move_to_pose",
            {"x": 0.3, "y": 0.0, "z": 0.2, "approach_pitch_deg": 135, "quaternion": [1, 0, 0, 0]},
            "invalid_arguments",
        ),
    ]:
        r = app.call_tool(tool, args)
        assert not r.ok and r.error["code"] == code, (tool, args, r.error)
    after = app.robot.get_state().joint_positions_deg
    assert all(abs(after[j] - before[j]) < 1e-6 for j in before)


def test_ik_seed_list_is_degrees_not_radians(sim_app):
    app = sim_app
    app.call_tool("reset_simulation", {})
    app.call_tool("move_ready", {"duration_s": 0.3})
    state = app.robot.get_state()
    arm = app.robot.get_capabilities().arm_joint_names
    q_dict = {j: float(state.joint_positions_deg[j]) for j in arm}
    q_list = [q_dict[j] for j in arm]
    target = [float(v) for v in state.tcp_pose.position]
    target[2] += 0.03
    q = state.tcp_pose.quaternion
    ik_dict = app.robot.solve_ik(target, q, q_init_deg=q_dict)
    ik_list = app.robot.solve_ik(target, q, q_init_deg=q_list)
    assert ik_dict.converged and ik_list.converged
    for j in arm:
        assert abs(ik_dict.joint_positions_deg[j] - ik_list.joint_positions_deg[j]) < 0.5
    # A tiny straight-line lift from a near-limit grasp pose must plan and execute.
    res = app.robot.move_linear_cartesian(
        target, None, duration_s=0.2, timeout_s=4.0, keep_orientation=True, ik_options={"max_step_m": 0.004}
    )
    assert res.ok and res.reached, res.message


def test_emergency_stop_blocks_motion_tools_including_gripper(sim_app):
    app = sim_app
    app.call_tool("reset_simulation", {})
    app.call_tool("move_ready", {"duration_s": 0.3})
    app.call_tool("emergency_stop", {})
    before = app.robot.get_state().joint_positions_deg
    cases = [
        ("move_home", {"duration_s": 0.2}),
        ("move_ready", {"duration_s": 0.2}),
        ("move_to_joints", {"positions": {"shoulder_pan": 10.0}, "duration_s": 0.2}),
        ("move_joint", {"joint": "shoulder_pan", "position": 5.0, "duration_s": 0.2}),
        ("move_to_pose", {"x": 0.30, "y": 0.0, "z": 0.25, "approach_pitch_deg": 135, "duration_s": 0.2}),
        ("move_relative", {"dx": 0.0, "dy": 0.0, "dz": 0.01, "duration_s": 0.2}),
        ("move_trajectory", {"joint_positions_deg": {"shoulder_pan": 5.0}}),
        ("set_gripper", {"open_percent": 20.0, "duration_s": 0.2}),
        ("grasp_object", {"expected_width_m": 0.03, "target_force_n": 0.4, "timeout_s": 1.0}),
    ]
    for name, args in cases:
        r = app.call_tool(name, args)
        assert not r.ok and r.error["code"] == "estop_latched", (name, r.error)
    after = app.robot.get_state().joint_positions_deg
    assert all(abs(after[j] - before[j]) < 1e-6 for j in before)
    app.call_tool("release_emergency_stop", {})
    assert app.call_tool("move_to_joints", {"positions": {"shoulder_pan": 5.0}, "duration_s": 0.2}).ok
