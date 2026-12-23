"""End-effector / IK tool tests: grasp orientation conventions, solve_ik, move_to_pose, move_linear, move_relative, sandbox + agent usage."""

from __future__ import annotations

import numpy as np
import pytest

from zion_agent.llm.providers import MockLLMProvider
from zion_agent.mathutil import approach_direction, quat_angle_between, quat_rotate

pytestmark = pytest.mark.integration


def _tcp(app):
    return app.robot.get_state().tcp_pose


def test_orientation_convention_is_documented_in_tool_descriptions(sim_app):
    for name in ("solve_ik", "move_to_pose", "move_linear"):
        tool = sim_app.tool_registry.get(name)
        assert tool is not None
        desc = tool.description.lower()
        assert "0 = pointing up" in desc or "0 = up" in desc
        assert "135 = 45" in desc and "180 = straight down" in desc
        assert "+x forward" in desc and "+y left" in desc
    # move_relative turns by deltas and takes no approach angles, so it only explains its axes.
    relative = sim_app.tool_registry.get("move_relative")
    desc = relative.description
    assert "X points forward, Y left and Z up in the base frame" in desc
    assert all(
        key in desc and key in relative.input_schema["properties"] for key in ("droll_deg", "dpitch_deg", "dyaw_deg")
    )
    assert not any(key.startswith("approach") for key in relative.input_schema["properties"])
    props = sim_app.tool_registry.get("move_to_pose").input_schema["properties"]
    for key in (
        "approach_pitch_deg",
        "approach_yaw_deg",
        "roll_deg",
        "approach_direction",
        "quaternion",
        "euler_rpy_deg",
        "keep_orientation",
    ):
        assert key in props
    assert "45 deg below horizontal" in props["approach_pitch_deg"]["description"]
    assert "0 = +X (forward)" in props["approach_yaw_deg"]["description"]


def test_solve_ik_returns_solution_without_moving_for_all_orientation_specs(sim_app):
    app = sim_app
    app.call_tool("move_ready", {})
    before = _tcp(app).position.copy()
    # (orientation args, expected mode, expected pitch, expected approach direction, optional target override)
    cases = [
        ({"approach_pitch_deg": 135}, "approach_pitch_deg", 135.0, approach_direction(135, 0).tolist(), None),
        (
            {"approach_pitch_deg": 160, "approach_yaw_deg": -30},
            "approach_pitch_deg",
            160.0,
            approach_direction(160, -30).tolist(),
            None,
        ),
        (
            {"approach_pitch_deg": 90, "approach_yaw_deg": 0},
            "approach_pitch_deg",
            90.0,
            [1.0, 0.0, 0.0],
            [0.30, -0.08, 0.30],
        ),
        ({"approach_direction": [0.7, 0.0, -0.714]}, "approach_direction", 135.57, None, None),
        (
            {"quaternion": [0.9238795, 0.0, 0.3826834, 0.0]},
            "quaternion",
            135.0,
            None,
            None,
        ),  # 45 deg tilt below horizontal
        ({"euler_rpy_deg": [0.0, 45.0, 0.0]}, "euler_rpy_deg", 135.0, None, None),
        ({}, "free", None, None, None),
    ]
    for extra, mode, pitch, direction, override in cases:
        target = (
            {"x": override[0], "y": override[1], "z": override[2]} if override else {"x": 0.30, "y": -0.08, "z": 0.20}
        )
        res = app.call_tool("solve_ik", {**target, **extra})
        assert res.ok, (extra, res.error)
        d = res.data
        assert d["robot_moved"] is False, extra
        assert d["orientation"]["mode"] == mode, extra
        if not d["converged"]:
            # pitch 180 / straight down is often infeasible at this height; these cases must converge.
            pytest.fail(f"solve_ik did not converge for {extra}: {d['message']}")
        assert d["position_error_m"] < 0.005 and d["rotation_error_rad"] < 0.05
        assert d["orientation"]["quaternion_wxyz"] is not None or mode == "free"
        if pitch is not None:
            assert abs(d["orientation"]["approach_pitch_deg"] - pitch) < 0.05, extra
        if direction is not None:
            np.testing.assert_allclose(d["orientation"]["approach_direction_world"], direction, atol=2e-3)
    assert _tcp(app).position == pytest.approx(before, abs=1e-9), "solve_ik must never move the robot"


def test_solve_ik_infeasible_vertical_grasp_reports_not_converged(sim_app):
    app = sim_app
    app.call_tool("move_ready", {})
    res = app.call_tool("solve_ik", {"x": 0.30, "y": -0.08, "z": 0.20, "approach_pitch_deg": 180})
    assert res.ok  # the computation ran
    assert res.data["converged"] is False and res.data["position_error_m"] > 0.005
    assert res.data["robot_moved"] is False and "did not reach" in res.data["note"]
    # Same target with a 45-degree tilt is feasible on this arm (wrist limit +/-90 deg).
    ok = app.call_tool("solve_ik", {"x": 0.30, "y": -0.08, "z": 0.20, "approach_pitch_deg": 135})
    assert ok.data["converged"] is True


def test_solve_ik_validation_errors(sim_app):
    app = sim_app
    r1 = app.call_tool(
        "solve_ik", {"x": 0.3, "y": 0.0, "z": 0.2, "approach_pitch_deg": 135, "quaternion": [1, 0, 0, 0]}
    )
    assert not r1.ok and r1.error["code"] == "invalid_arguments"
    r2 = app.call_tool("solve_ik", {"x": 0.3, "y": 0.0, "z": 0.2, "approach_pitch_deg": 250})
    assert not r2.ok and r2.error["code"] == "invalid_arguments"
    r3 = app.call_tool("solve_ik", {"x": 0.3, "y": 0.0, "z": 0.2, "approach_direction": [0, 0, 0]})
    assert not r3.ok and r3.error["code"] == "invalid_arguments"
    r4 = app.call_tool("solve_ik", {"x": 0.3, "y": 0.0, "z": 0.2, "quaternion": [1, 0, 0]})
    assert not r4.ok
    r5 = app.call_tool("solve_ik", {"x": 0.3, "y": 0.0, "z": 0.2, "keep_orientation": True})
    assert not r5.ok and "not applicable" in r5.error["message"]
    r6 = app.call_tool("solve_ik", {"x": 0.3, "y": 0.0, "z": 0.2, "seed_joint_positions": {"nope": 1.0}})
    assert not r6.ok and r6.error["code"] == "invalid_joint"
    # Seed is respected (passing the known solution from a previous solve converges immediately).
    seed = app.call_tool("solve_ik", {"x": 0.30, "y": -0.08, "z": 0.20, "approach_pitch_deg": 135}).data[
        "joint_positions_deg"
    ]
    r7 = app.call_tool(
        "solve_ik", {"x": 0.30, "y": -0.08, "z": 0.20, "approach_pitch_deg": 135, "seed_joint_positions": seed}
    )
    assert r7.ok and r7.data["converged"] and r7.data["iterations"] <= 3


def test_move_to_pose_with_grasp_pitch_yaw_roll_moves_correctly(sim_app):
    app = sim_app
    app.call_tool("move_ready", {})
    res = app.call_tool(
        "move_to_pose",
        {
            "x": 0.30,
            "y": -0.08,
            "z": 0.22,
            "approach_pitch_deg": 140,
            "approach_yaw_deg": 15,
            "roll_deg": 25,
            "duration_s": 0.7,
        },
    )
    assert res.ok and res.data["reached"] is True and res.data["ok"] is True, res.data.get("message")
    d = res.data
    assert d["orientation"]["mode"] == "approach_pitch_deg"
    assert (
        abs(d["orientation"]["approach_pitch_deg"] - 140.0) < 0.3
        and abs(d["orientation"]["approach_yaw_deg"] - 15.0) < 0.3
    )
    assert d["orientation"]["roll_deg"] == 25.0
    tcp = _tcp(app)
    assert np.linalg.norm(np.array(tcp.position) - np.array([0.30, -0.08, 0.22])) < 0.012
    approach = quat_rotate(tcp.quaternion, [1.0, 0.0, 0.0])
    np.testing.assert_allclose(approach, approach_direction(140, 15), atol=0.03)
    assert d["final_tcp_position_error_m"] < 0.012 and d["ik"]["converged"] is True


def test_move_to_pose_orientation_modes_keep_free_euler_quaternion(sim_app):
    app = sim_app
    app.call_tool("move_ready", {})
    # Quaternion mode
    q = [0.9238795, 0.0, 0.3826834, 0.0]
    r1 = app.call_tool("move_to_pose", {"x": 0.31, "y": -0.06, "z": 0.24, "quaternion": q, "duration_s": 0.6})
    assert r1.ok and r1.data["reached"] and r1.data["orientation"]["mode"] == "quaternion"
    assert quat_angle_between(_tcp(app).quaternion, q) < 0.05
    # keep_orientation moves without changing orientation
    q_before = _tcp(app).quaternion
    r2 = app.call_tool("move_to_pose", {"x": 0.32, "y": -0.04, "z": 0.26, "keep_orientation": True, "duration_s": 0.6})
    assert r2.ok and r2.data["reached"] and r2.data["orientation"]["mode"] == "keep_current"
    assert quat_angle_between(_tcp(app).quaternion, q_before) < 0.05
    # euler mode (roll, pitch, yaw)
    r3 = app.call_tool(
        "move_to_pose", {"x": 0.31, "y": -0.05, "z": 0.25, "euler_rpy_deg": [10.0, 40.0, -20.0], "duration_s": 0.6}
    )
    assert r3.ok and r3.data["reached"] and r3.data["orientation"]["mode"] == "euler_rpy_deg"
    # free (position only)
    r4 = app.call_tool("move_to_pose", {"x": 0.33, "y": 0.0, "z": 0.28, "duration_s": 0.6})
    assert r4.ok and r4.data["reached"] and r4.data["orientation"]["mode"] == "free"
    # unreachable orientation -> ik_unreachable, robot did not move
    pos_before = _tcp(app).position.copy()
    r5 = app.call_tool("move_to_pose", {"x": 0.34, "y": 0.0, "z": 0.55, "approach_pitch_deg": 180, "duration_s": 0.4})
    assert r5.ok and r5.data["ok"] is False and r5.data["error"]["code"] == "ik_unreachable"
    assert np.linalg.norm(np.array(_tcp(app).position) - np.array(pos_before)) < 0.005
    # conflicting orientation args are rejected before any motion
    r6 = app.call_tool(
        "move_to_pose", {"x": 0.3, "y": 0.0, "z": 0.3, "approach_pitch_deg": 135, "euler_rpy_deg": [0, 0, 0]}
    )
    assert not r6.ok and r6.error["code"] == "invalid_arguments"


def test_move_linear_keeps_straight_line_and_orientation(sim_app):
    app = sim_app
    app.call_tool("move_ready", {})
    r0 = app.call_tool("move_to_pose", {"x": 0.31, "y": -0.08, "z": 0.26, "approach_pitch_deg": 135, "duration_s": 0.6})
    assert r0.ok and r0.data["reached"]
    start = _tcp(app)
    target = [0.31, -0.04, 0.20]
    q_target = [0.9238795, 0.0, 0.3826834, 0.0]  # 45-degree tilt
    res = app.call_tool(
        "move_linear",
        {
            "x": target[0],
            "y": target[1],
            "z": target[2],
            "quaternion": q_target,
            "duration_s": 1.0,
            "max_step_m": 0.004,
        },
    )
    assert res.ok and res.data["ok"] and res.data["reached"], res.data.get("message")
    d = res.data
    assert d["path"] == "straight_line" and d["waypoints"] >= 8
    assert d["path_length_m"] == pytest.approx(
        np.linalg.norm(np.array(target) - np.array(start.position)),
        abs=1e-6,
    )
    assert d["final_tcp_position_error_m"] < 0.012 and d["final_tcp_orientation_error_rad"] < 0.08
    end = _tcp(app)
    assert np.linalg.norm(np.array(end.position) - np.array(target)) < 0.015
    assert quat_angle_between(end.quaternion, q_target) < 0.08
    assert "straight-line" in d["message"] or "reached" in d["message"]
    # Default (no orientation args) keeps the current orientation during a linear move.
    q_before = end.quaternion
    res2 = app.call_tool("move_linear", {"x": target[0], "y": target[1], "z": target[2] + 0.04, "duration_s": 0.6})
    assert res2.ok and res2.data["reached"] and res2.data["orientation"]["mode"] == "keep_current"
    assert quat_angle_between(_tcp(app).quaternion, q_before) < 0.05
    # Unreachable linear target: rejected up front, robot stays at its pose.
    before = _tcp(app).position.copy()
    bad = app.call_tool("move_linear", {"x": 0.34, "y": 0.0, "z": 0.95, "duration_s": 0.5})
    assert bad.ok and bad.data["ok"] is False and bad.data["error"]["code"] in ("ik_unreachable", "timeout")
    if bad.data["error"]["code"] == "ik_unreachable":
        assert np.linalg.norm(np.array(_tcp(app).position) - np.array(before)) < 0.005


def test_move_relative_keeps_orientation_and_supports_rotation_deltas(sim_app):
    app = sim_app
    app.call_tool("move_ready", {})
    app.call_tool("move_to_pose", {"x": 0.31, "y": -0.06, "z": 0.25, "approach_pitch_deg": 140, "duration_s": 0.6})
    start = _tcp(app)
    r1 = app.call_tool("move_relative", {"dx": 0.0, "dy": 0.02, "dz": 0.02, "duration_s": 0.5})
    assert r1.ok and r1.data["reached"] and r1.data["orientation"]["mode"] == "keep_current"
    end = _tcp(app)
    np.testing.assert_allclose(end.position, np.array(start.position) + [0.0, 0.02, 0.02], atol=0.012)
    assert quat_angle_between(end.quaternion, start.quaternion) < 0.05
    # Rotate by +10 deg about world Y: the approach axis pitches down by 10 deg (140 -> 150).
    # (+20 deg would hit the conservative wrist_flex -80 soft limit shared with hardware.)
    r2 = app.call_tool("move_relative", {"dx": 0.0, "dy": 0.0, "dz": 0.0, "dpitch_deg": 10.0, "duration_s": 0.5})
    assert r2.ok and r2.data["reached"] and r2.data["orientation"]["mode"] == "relative_euler_delta"
    d = r2.data["orientation"]
    assert d["delta_rpy_deg"] == [0.0, 10.0, 0.0]
    # approach direction before/after: pitch increases by 10 degrees (steeper toward the table)
    from zion_agent.mathutil import approach_angles_from_direction

    p_before, y_before = approach_angles_from_direction(quat_rotate(start.quaternion, [1, 0, 0]))
    p_after, y_after = approach_angles_from_direction(quat_rotate(_tcp(app).quaternion, [1, 0, 0]))
    assert abs((p_after - p_before) - 10.0) < 1.5 and abs(y_after - y_before) < 1.5
    # A larger rotation beyond the physical wrist_flex soft limit must be refused as
    # unreachable without moving rather than silently under-rotating.
    before_big = _tcp(app)
    r_big = app.call_tool("move_relative", {"dx": 0.0, "dy": 0.0, "dz": 0.0, "dpitch_deg": 30.0, "duration_s": 0.5})
    assert r_big.data.get("ok") is False and r_big.data.get("error", {}).get("code") == "ik_unreachable"
    after_big = _tcp(app)
    assert quat_angle_between(before_big.quaternion, after_big.quaternion) < 0.02
    # Table safety guard
    r3 = app.call_tool("move_relative", {"dx": 0.0, "dy": 0.0, "dz": -0.5})
    assert not r3.ok and r3.error["code"] == "invalid_arguments"
    # Free orientation when requested
    r4 = app.call_tool(
        "move_relative", {"dx": 0.01, "dy": 0.0, "dz": 0.0, "keep_orientation": False, "duration_s": 0.4}
    )
    assert r4.ok and r4.data["orientation"]["mode"] == "free"


def test_sandbox_python_can_use_ik_tools(sim_app):
    app = sim_app
    app.call_tool("move_ready", {})
    r = app.run_python(
        "ik = solve_ik(x=0.31, y=-0.05, z=0.23, approach_pitch_deg=130, approach_yaw_deg=10)\n"
        "assert ik['converged']\n"
        "move_to_pose(x=0.31, y=-0.05, z=0.23, approach_pitch_deg=130, approach_yaw_deg=10, duration_s=0.5)\n"
        "move_linear(x=0.31, y=-0.05, z=0.20, approach_pitch_deg=130, approach_yaw_deg=10, duration_s=0.5)\n"
        "tcp = get_tcp_pose()\n"
        "{'pitch': ik['orientation']['approach_pitch_deg'], 'dir': ik['orientation']['approach_direction_world'], 'tcp': tcp['position_m']}\n"
    )
    assert r.ok and r.data["ok"], r.data
    out = r.data["result"]
    expected_dir = approach_direction(130.0, 10.0)
    assert out["pitch"] == 130.0
    np.testing.assert_allclose(out["dir"], expected_dir, atol=1e-3)
    assert np.linalg.norm(np.array(out["tcp"]) - np.array([0.31, -0.05, 0.20])) < 0.015
    assert {"solve_ik", "move_to_pose", "move_linear", "get_tcp_pose"} <= set(r.data["tool_calls"])


def test_agent_loop_with_mock_llm_controls_robot_through_end_effector_tools(sim_app):
    app = sim_app
    app.call_tool("move_ready", {})
    provider = MockLLMProvider(
        [
            {
                "text": "Planning an end-effector move.",
                "tool_calls": [
                    {
                        "id": "c1",
                        "name": "solve_ik",
                        "arguments": {"x": 0.30, "y": -0.06, "z": 0.24, "approach_pitch_deg": 135},
                    },
                    {"id": "c2", "name": "Todo_add", "arguments": {"title": "Move TCP to the tilted grasp pose"}},
                ],
            },
            {
                "tool_calls": [
                    {
                        "id": "c3",
                        "name": "move_to_pose",
                        "arguments": {
                            "x": 0.30,
                            "y": -0.06,
                            "z": 0.24,
                            "approach_pitch_deg": 135,
                            "approach_yaw_deg": 0,
                            "duration_s": 0.6,
                        },
                    },
                ]
            },
            {
                "tool_calls": [
                    {
                        "id": "c4",
                        "name": "move_linear",
                        "arguments": {"x": 0.30, "y": -0.06, "z": 0.21, "approach_pitch_deg": 135, "duration_s": 0.5},
                    },
                    {"id": "c5", "name": "get_tcp_pose", "arguments": {}},
                ]
            },
            {
                "text": "TCP moved along a straight line to the tilted grasp pose (130 degrees from up). Verification required."
            },
        ]
    )
    result = app.run_agent("Move the gripper to a 45-degree tilted grasp pose above the table", provider=provider)
    assert result.ok and result.stop_reason == "final_answer" and result.iterations == 4
    assert [t["tool"] for t in result.tool_calls] == [
        "solve_ik",
        "todo_add",
        "move_to_pose",
        "move_linear",
        "get_tcp_pose",
    ]
    assert all(t["ok"] for t in result.tool_calls), result.tool_calls
    tcp = _tcp(app)
    assert np.linalg.norm(np.array(tcp.position) - np.array([0.30, -0.06, 0.21])) < 0.015
    from zion_agent.mathutil import approach_angles_from_direction

    pitch, yaw = approach_angles_from_direction(quat_rotate(tcp.quaternion, [1.0, 0.0, 0.0]))
    assert abs(pitch - 135.0) < 1.0 and abs(yaw) < 1.0
    assert app.todo_manager.counts()["total"] == 1
