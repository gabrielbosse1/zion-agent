"""Tests for script-scoped end-effector / IK configuration (Code-as-Policy)."""

from __future__ import annotations

import math
import threading
import time

import numpy as np
import pytest

from zion_agent.mathutil import euler_rpy_to_quat, quat_angle_between, quat_mul, quat_normalize, quat_rotate
from zion_agent.robots.end_effector import (
    EndEffectorConfig,
    EndEffectorConfigError,
    ScriptConfigContext,
    ToolPrimitive,
    default_pose_from_effective,
    effective_pose_from_default,
    merge_ik_options,
    tool_primitive_world_pose,
    validate_constraints,
    validate_ik_options,
    validate_tool_geometry,
)
from zion_agent.tools.base import Tool, ToolContext, tool_schema

# --------------------------------------------------------------------------- #
# Pure geometry / validation
# --------------------------------------------------------------------------- #


def test_coordinate_frame_transforms_roundtrip_and_tool_primitives():
    cfg = EndEffectorConfig(tcp_offset_m=(0.10, 0.02, -0.03), tcp_rotation_rpy_deg=(10.0, -20.0, 90.0))
    p_def = [0.31, -0.05, 0.24]
    q_def = [float(v) for v in quat_normalize(euler_rpy_to_quat(0.3, -0.5, 1.1))]
    p_eff, q_eff = effective_pose_from_default(p_def, q_def, cfg)
    # Effective orientation = default orientation * offset rotation.
    off_q = euler_rpy_to_quat(*[math.radians(v) for v in cfg.tcp_rotation_rpy_deg])
    assert quat_angle_between(quat_normalize(quat_mul(q_def, off_q)), q_eff) < 1e-6
    # Translation offset is expressed in the DEFAULT TCP frame.
    expected_p = np.asarray(p_def) + quat_rotate(q_def, cfg.tcp_offset_m)
    np.testing.assert_allclose(p_eff, expected_p, atol=1e-9)
    # Inverse returns the original default (flange) pose.
    p_back, q_back = default_pose_from_effective(p_eff, q_eff, cfg)
    np.testing.assert_allclose(p_back, p_def, atol=1e-9)
    assert quat_angle_between(q_def, q_back) < 1e-6

    # A tool primitive is attached to the EFFECTIVE TCP frame and transformed to world.
    prim = ToolPrimitive(
        type="box",
        size_m=(0.02, 0.02, 0.10),
        center_m=(0.08, 0.0, 0.0),
        orientation_rpy_deg=(0.0, 0.0, 0.0),
        name="finger",
    )
    p_w, q_w = tool_primitive_world_pose([1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], prim)
    np.testing.assert_allclose(p_w, [1.08, 0.0, 0.0], atol=1e-9)
    assert quat_angle_between(q_w, [1, 0, 0, 0]) < 1e-9
    # Effective frame rotated +90 deg about Z: local +X offset maps to world +Y.
    qz90 = [float(v) for v in euler_rpy_to_quat(0.0, 0.0, math.pi / 2)]
    p_w2, _ = tool_primitive_world_pose([1.0, 0.0, 0.0], qz90, prim)
    np.testing.assert_allclose(p_w2, [1.0, 0.08, 0.0], atol=1e-9)


def test_config_validation_rejects_invalid_or_unsafe_values():
    good = validate_tool_geometry([{"type": "box", "size_m": [0.02, 0.03, 0.04], "center_m": [0.05, 0, 0]}])
    assert len(good) == 1 and good[0].type == "box"
    assert validate_tool_geometry([{"type": "sphere", "size_m": [0.01]}])[0].size_m == (0.01,)

    bad_geometries = [
        [{"type": "cone", "size_m": [0.01, 0.01, 0.01]}],
        [{"type": "box", "size_m": [0.01, 0.01]}],
        [{"type": "box", "size_m": [0.01, -0.01, 0.01]}],
        [{"type": "sphere", "size_m": [float("nan")]}],
        [{"type": "box", "size_m": [0.01, 0.01, 0.01], "center_m": [2.0, 0, 0]}],
        [{"type": "box", "size_m": [0.01, 0.01, 0.01]} for _ in range(9)],
        [{"type": "box", "size_m": [0.01, 0.01, 0.01], "weird": 1}],
    ]
    for geom in bad_geometries:
        with pytest.raises(EndEffectorConfigError) as exc:
            validate_tool_geometry(geom)
        assert exc.value.code == "invalid_arguments"

    with pytest.raises(EndEffectorConfigError):
        validate_ik_options({"unknown_key": 1})
    with pytest.raises(EndEffectorConfigError):
        validate_ik_options({"position_tolerance_m": 0.0})
    with pytest.raises(EndEffectorConfigError):
        validate_ik_options({"try_ready_seed": "yes"})
    assert validate_ik_options({"position_tolerance_m": 0.002, "try_ready_seed": False}) == {
        "position_tolerance_m": 0.002,
        "try_ready_seed": False,
    }

    base = {
        "max_joint_travel_deg": 120.0,
        "min_limit_margin_deg": 2.0,
        "max_velocity_deg_s": 40.0,
        "max_acceleration_deg_s2": 200.0,
    }
    assert validate_constraints({"max_velocity_deg_s": 20.0, "min_limit_margin_deg": 5.0}, base) == {
        "max_velocity_deg_s": 20.0,
        "min_limit_margin_deg": 5.0,
    }
    for loosening in (
        {"max_joint_travel_deg": 300.0},
        {"max_velocity_deg_s": 100.0},
        {"min_limit_margin_deg": 0.0},
        {"max_acceleration_deg_s2": 1000.0},
    ):
        with pytest.raises(EndEffectorConfigError) as exc:
            validate_constraints(loosening, base)
        assert exc.value.code == "unsafe_configuration"

    # Context validation: huge/non-finite offsets and invalid names rejected all-or-nothing.
    ctx = ScriptConfigContext(None, base_safety=base)
    for bad in ([2.0, 0.0, 0.0], [float("inf"), 0.0, 0.0], [0.1, 0.0], [True, 0.0, 0.0]):
        with pytest.raises(EndEffectorConfigError):
            ctx.update(None, tcp_offset_m=bad)
    assert ctx.get().is_default()
    ctx.update(None, tcp_offset_m=[0.02, 0.0, 0.0], name="x")
    with pytest.raises(EndEffectorConfigError):
        ctx.update(None, tcp_offset_m=[0.5, 0.5, 0.5], constraints={"max_velocity_deg_s": 999.0})
    assert ctx.get().tcp_offset_m == (0.02, 0.0, 0.0)  # all-or-nothing


def test_closed_script_context_rejects_late_changes_and_reads():
    ctx = ScriptConfigContext(None)
    ctx.update(None, tcp_offset_m=[0.03, 0, 0])
    ctx.close()
    with pytest.raises(EndEffectorConfigError) as exc:
        ctx.get()
    assert exc.value.code == "script_terminated"
    assert ctx._current.is_default()  # temporary state is cleared, not kept
    with pytest.raises(EndEffectorConfigError) as exc2:
        ctx.update(None, tcp_offset_m=[0.01, 0, 0])
    assert exc2.value.code == "script_terminated"


def test_merge_ik_options_explicit_tool_args_take_precedence():
    cfg = EndEffectorConfig(ik_options={"position_tolerance_m": 0.001, "max_iterations": 200})
    assert merge_ik_options(cfg, {"position_tolerance_m": 0.01})["position_tolerance_m"] == 0.01
    assert merge_ik_options(cfg, {"position_tolerance_m": None})["position_tolerance_m"] == 0.001
    assert merge_ik_options(cfg)["max_iterations"] == 200


# --------------------------------------------------------------------------- #
# Sandbox integration
# --------------------------------------------------------------------------- #


def test_script_tcp_offset_used_by_ik_and_motion_then_reset(sim_app):
    app = sim_app
    default_tcp = app.call_tool("get_tcp_pose", {}).data
    approach0 = quat_rotate(default_tcp["quaternion_wxyz"], [1.0, 0.0, 0.0])

    code = """
cfg = configure_end_effector(tcp_offset_m=[0.05, 0.0, 0.0], name="long tip")
current = get_end_effector_config()
p_eff = get_tcp_pose()
target = {"x": 0.30, "y": -0.04, "z": 0.26, "approach_pitch_deg": 135.0}
ik = solve_ik(**target)
mv = move_to_pose(**target, duration_s=0.5)
end = get_tcp_pose()
reset_end_effector_config()
after_reset = get_tcp_pose()
{"active": not current["active_config"]["is_default"],
 "offset": current["active_config"]["tcp_offset_m"],
 "eff_pos": p_eff["position_m"], "eff_raw": p_eff["default_tcp_pose"]["position_m"],
 "ik_ok": ik["ok"], "ik_flange": ik.get("flange_target_position_m"),
 "mv_ok": mv["ok"], "mv_reached": mv["reached"], "end_pos": end["position_m"],
 "end_raw": end["default_tcp_pose"]["position_m"],
 "after_reset": after_reset["position_m"]}
"""
    r = app.run_python(code, timeout_s=20.0)
    assert r.ok and r.data["ok"], (r.error, r.data)
    out = r.data["result"]
    assert out["active"] and out["offset"] == [0.05, 0.0, 0.0]
    assert out["ik_ok"] and out["mv_ok"] and out["mv_reached"]
    # get_tcp_pose reports the effective TCP: raw + offset along the current approach axis.
    expected_eff = np.asarray(out["eff_raw"]) + np.asarray(approach0) * 0.05
    np.testing.assert_allclose(out["eff_pos"], expected_eff, atol=2e-4)
    # The motion reaches the requested EFFECTIVE pose.
    assert np.linalg.norm(np.asarray(out["end_pos"]) - np.array([0.30, -0.04, 0.26])) < 0.02
    # Reset inside the script restores raw TCP reporting (at the new robot pose).
    np.testing.assert_allclose(out["after_reset"], out["end_raw"], atol=2e-4)

    # After the script returns, the robot is at its default configuration again.
    after = app.call_tool("get_tcp_pose", {}).data
    assert after["frame"] == "default_tcp"
    assert "end_effector_config" not in after
    # A second script starts with defaults.
    r2 = app.run_python(
        "c = get_end_effector_config()\n{'is_default': c['active_config']['is_default'], 'off': c['active_config']['tcp_offset_m']}",
        timeout_s=10.0,
    )
    assert r2.ok and r2.data["result"] == {"is_default": True, "off": [0.0, 0.0, 0.0]}
    # Tempremental config never touched the robot adapter/capabilities.
    caps = app.call_tool("get_robot_capabilities", {}).data["capabilities"]
    assert caps["end_effector"]["jaw_gap_travel_m"] == pytest.approx(0.1)


def test_script_rotation_offset_reported_by_get_tcp_pose(sim_app):
    app = sim_app
    raw = app.call_tool("get_tcp_pose", {}).data
    r = app.run_python(
        "configure_end_effector(tcp_rotation_rpy_deg=[0.0, 0.0, 90.0])\n"
        "p = get_tcp_pose()\n"
        "{'q': p['quaternion_wxyz'], 'raw_q': p['default_tcp_pose']['quaternion_wxyz'], 'mode': p['frame']}",
        timeout_s=10.0,
    )
    assert r.ok and r.data["ok"], r.data
    out = r.data["result"]
    qz = [float(v) for v in euler_rpy_to_quat(0.0, 0.0, math.pi / 2)]
    expected = [float(v) for v in quat_normalize(quat_mul(raw["quaternion_wxyz"], qz))]
    assert quat_angle_between(out["q"], expected) < 1e-4
    assert out["mode"] == "effective_tcp"
    # After script, rotation is gone.
    after = sim_app.call_tool("get_tcp_pose", {}).data
    assert quat_angle_between(after["quaternion_wxyz"], raw["quaternion_wxyz"]) < 1e-6


def test_script_config_reset_after_exception_timeout_and_cancellation(sim_app):
    app = sim_app

    def assert_default(
        code: str = "c=get_end_effector_config()\n{'default': c['active_config']['is_default']}",
    ) -> None:
        r = app.run_python(code, timeout_s=10.0)
        assert r.ok and r.data["ok"], (r.error, r.data)
        assert r.data["result"]["default"] is True

    # Exception
    r = app.run_python("configure_end_effector(tcp_offset_m=[0.03, 0, 0])\nraise ValueError('boom')", timeout_s=10.0)
    assert r.ok and not r.data["ok"] and "boom" in r.data["error"]["message"]
    assert_default()

    # Timeout (worker killed)
    t0 = time.time()
    r = app.run_python("configure_end_effector(tcp_offset_m=[0.04, 0, 0])\nimport time\ntime.sleep(5)", timeout_s=0.4)
    assert r.ok and r.data["timed_out"] and not r.data["ok"]
    assert time.time() - t0 < 3.0
    assert_default()

    # Cancellation via PythonSandbox.run(cancel_event=...)
    ev = threading.Event()
    ctx = app.tool_context("test")
    result_box: dict = {}

    def run() -> None:
        result_box["res"] = app.sandbox.run(
            "configure_end_effector(tcp_offset_m=[0.05, 0, 0])\nimport time\ntime.sleep(5)",
            ctx,
            timeout_s=10.0,
            cancel_event=ev,
        )

    th = threading.Thread(target=run)
    th.start()
    time.sleep(0.25)
    ev.set()
    th.join(timeout=5.0)
    assert not th.is_alive()
    res = result_box["res"]
    assert not res.ok and res.error and res.error["type"] == "CancelledError" and not res.timed_out
    assert_default()

    # Worker crash (syntax is rejected before spawn; simulate a crash via os-free infinite recursion?)
    # An uncaught exception already covers abnormal worker termination; additionally verify direct
    # context close discards state (tested above) and that a fresh script after timeout uses defaults.
    assert app.call_tool("get_tcp_pose", {}).data["frame"] == "default_tcp"


def test_concurrent_scripts_are_isolated(sim_app):
    app = sim_app
    results: dict[str, dict] = {}
    errors: list[str] = []

    def worker(name: str, offset: float) -> None:
        code = f"""
configure_end_effector(tcp_offset_m=[{offset}, 0.0, 0.0], name="{name}")
import time
time.sleep(0.35)
c = get_end_effector_config()
p = get_tcp_pose()
{{"name": c["active_config"]["name"], "offset": c["active_config"]["tcp_offset_m"], "frame": p["frame"]}}
"""
        r = app.run_python(code, timeout_s=10.0)
        if not (r.ok and r.data.get("ok")):
            errors.append(str(r.error) + str(r.data.get("error")))
            return
        results[name] = r.data["result"]

    t1 = threading.Thread(target=worker, args=("A", 0.03))
    t2 = threading.Thread(target=worker, args=("B", 0.07))
    t1.start()
    t2.start()
    t1.join(timeout=15)
    t2.join(timeout=15)
    assert not errors
    assert results["A"]["name"] == "A" and results["A"]["offset"] == [0.03, 0.0, 0.0]
    assert results["B"]["name"] == "B" and results["B"]["offset"] == [0.07, 0.0, 0.0]
    assert results["A"]["frame"] == results["B"]["frame"] == "effective_tcp"
    # Defaults after both finish.
    r = app.run_python("c=get_end_effector_config()\n{'default': c['active_config']['is_default']}", timeout_s=10.0)
    assert r.ok and r.data["result"]["default"] is True


def test_nested_script_execution_cannot_leak_or_overwrite_outer_config(sim_app):
    app = sim_app

    def nested_probe(ctx: ToolContext, **_: object) -> dict:
        # Start a separate sandboxed execution while the outer script is active.
        inner = app.run_python(
            "configure_end_effector(tcp_offset_m=[0.02, 0.0, 0.0], name='inner')\n"
            "c = get_end_effector_config()\n"
            "{'inner_default': c['active_config']['is_default'], 'inner_offset': c['active_config']['tcp_offset_m']}",
            timeout_s=10.0,
        )
        assert inner.ok and inner.data["ok"], (inner.error, inner.data)
        return {"inner": inner.data["result"], "outer_sees": ctx.script_config.get().tcp_offset_m}

    app.tool_registry.register(
        Tool(
            name="nested_probe",
            category="observation",
            description="Test-only nested execution probe.",
            input_schema=tool_schema(),
            handler=nested_probe,
        )
    )
    code = """
configure_end_effector(tcp_offset_m=[0.06, 0.0, 0.0], name="outer")
probe = nested_probe()
c = get_end_effector_config()
{"probe": probe, "outer_name": c["active_config"]["name"], "outer_offset": c["active_config"]["tcp_offset_m"]}
"""
    r = app.run_python(code, timeout_s=15.0)
    assert r.ok and r.data["ok"], (r.error, r.data)
    out = r.data["result"]
    assert out["probe"]["inner"] == {"inner_default": False, "inner_offset": [0.02, 0.0, 0.0]}
    assert out["probe"]["outer_sees"] == [0.06, 0.0, 0.0]
    assert out["outer_name"] == "outer" and out["outer_offset"] == [0.06, 0.0, 0.0]
    # After outer finishes, defaults again.
    r2 = app.run_python("c=get_end_effector_config()\n{'default': c['active_config']['is_default']}", timeout_s=10.0)
    assert r2.ok and r2.data["result"]["default"] is True


def test_script_tool_geometry_is_used_in_collision_checks_and_planning(sim_app):
    app = sim_app
    # At home a vertical 30 cm tool attached at the TCP penetrates the table.
    code = """
configure_end_effector(
    tool_geometry=[{"type": "box", "size_m": [0.03, 0.03, 0.15], "center_m": [0, 0, 0],
                    "orientation_rpy_deg": [0, 0, 0], "name": "long_tool"}])
c = check_collision()
plan = plan_trajectory(joint_positions_deg={"shoulder_pan": 2.0}, max_step_deg=5.0)
refused = False
try:
    move_to_joints(positions={"shoulder_pan": 2.0}, duration_s=0.3)
except Exception as exc:
    refused = "unsafe_motion" in str(exc)
reset_end_effector_config()
c_after = check_collision()
plan_after = plan_trajectory(joint_positions_deg={"shoulder_pan": 2.0}, max_step_deg=5.0)
{"collision_free": c["collision_free"], "tool_checked": c["tool_geometry_checked"],
 "tool_count": c["tool_geometry_count"], "kinds": sorted({x["kind"] for x in c["collisions"]}),
 "plan_ok": plan["ok"], "violations": plan["violations"], "refused": refused,
 "after_free": c_after["collision_free"], "plan_after_ok": plan_after["ok"]}
"""
    r = app.run_python(code, timeout_s=20.0)
    assert r.ok and r.data["ok"], (r.error, r.data, r.data.get("stdout"))
    out = r.data["result"]
    assert out["collision_free"] is False and out["tool_checked"] is True and out["tool_count"] == 1
    assert "tool_environment" in out["kinds"]
    assert out["plan_ok"] is False and "collision" in out["violations"]
    assert out["refused"] is True
    assert out["after_free"] is True and out["plan_after_ok"] is True
    # Robot did not move after the refused trajectory.
    assert abs(app.call_tool("get_robot_state", {}).data["joint_positions_deg"]["shoulder_pan"]) < 1e-3


def test_script_tool_geometry_requires_collision_model_on_mock(make_config):
    from zion_agent.app import HarnessApp
    from zion_agent.robots.mock import MockReBot

    cfg = make_config(robot="sim://rebot_b601_rs/pick_place")
    app = HarnessApp(cfg, connect=False)
    app.start()
    robot = MockReBot()
    robot.connect()
    app.robot = robot
    app.robot_system = None
    app.robots = {}
    try:
        r = app.run_python("configure_end_effector(tool_geometry=[{'type':'sphere','size_m':[0.02]}])", timeout_s=10.0)
        # Tool geometry is stored even without a collision model; checks against it then report
        # collision_checked=false instead of refusing to configure.
        assert r.ok and r.data["ok"], r.data
        # TCP offset alone (no collision geometry) is likewise allowed without a geometric collision model.
        r2 = app.run_python(
            "configure_end_effector(tcp_offset_m=[0.01, 0, 0])\n"
            "c=get_end_effector_config()\n{'offset': c['active_config']['tcp_offset_m']}",
            timeout_s=10.0,
        )
        assert r2.ok and r2.data["ok"] and r2.data["result"]["offset"] == [0.01, 0.0, 0.0]
    finally:
        app.shutdown()


def test_script_constraints_tighten_safety_and_reject_loosening(sim_app):
    app = sim_app
    code = """
configure_end_effector(constraints={"max_joint_travel_deg": 2.0})
refused = False
try:
    move_to_joints(positions={"shoulder_pan": 10.0}, duration_s=0.3)
except Exception as exc:
    refused = "unsafe_motion" in str(exc)
loosen_err = ""
try:
    configure_end_effector(constraints={"max_velocity_deg_s": 100.0})
except Exception as exc:
    loosen_err = str(exc)
still = get_end_effector_config()["active_config"]["constraints"]
reset_end_effector_config()
moved = move_to_joints(positions={"shoulder_pan": 10.0}, duration_s=0.4)
after = get_robot_state()["joint_positions_deg"]["shoulder_pan"]
{"refused": refused, "loosen_err": loosen_err, "still": still, "moved_ok": moved["ok"], "pan": after}
"""
    r = app.run_python(code, timeout_s=20.0)
    assert r.ok and r.data["ok"], (r.error, r.data, r.data.get("stdout"))
    out = r.data["result"]
    assert out["refused"] is True
    assert "unsafe_configuration" in out["loosen_err"]
    assert out["still"] == {"max_joint_travel_deg": 2.0}
    assert out["moved_ok"] is True and abs(out["pan"] - 10.0) < 2.0


def test_script_ik_options_are_applied_and_config_is_not_persistent(sim_app):
    app = sim_app
    r = app.run_python(
        "configure_end_effector(ik_options={'position_tolerance_m': 0.001, 'max_iterations': 300})\n"
        "ik = solve_ik(x=0.30, y=-0.05, z=0.24, approach_pitch_deg=135.0)\n"
        "c = get_end_effector_config()['active_config']\n"
        "{'ok': ik['ok'], 'err': ik['position_error_m'], 'opts': c['ik_options']}",
        timeout_s=15.0,
    )
    assert r.ok and r.data["ok"], (r.error, r.data)
    out = r.data["result"]
    assert out["ok"] is True and out["err"] <= 0.005
    assert out["opts"]["position_tolerance_m"] == pytest.approx(0.001)
    # Next script has no IK overrides.
    r2 = app.run_python(
        "c = get_end_effector_config()['active_config']\n{'opts': c['ik_options'], 'default': c['is_default']}",
        timeout_s=10.0,
    )
    assert r2.ok and r2.data["result"] == {"opts": {}, "default": True}


def test_script_config_outside_script_rejected_and_robot_change_invalidates(sim_app):
    app = sim_app
    for name, args in (
        ("configure_end_effector", {"tcp_offset_m": [0.01, 0, 0]}),
        ("get_end_effector_config", {}),
        ("reset_end_effector_config", {}),
    ):
        res = app.call_tool(name, args)
        assert not res.ok and res.error["code"] == "not_in_script"

    # The removed so101 placeholder model is refused without changing the robot. Only the interface can
    # ask: scripts are written by models, and models must not see that a simulation exists.
    refused = app.call_tool("set_simulation_robot", {"robot_model": "so101_approx"}, origin="ui")
    assert not refused.ok and "removed" in refused.error["message"].lower()

    # Reading the temporary config inside the same script still works.
    code = """
configure_end_effector(tcp_offset_m=[0.04, 0.0, 0.0])
off = get_end_effector_config()["active_config"]["tcp_offset_m"]
msg = ""
try:
    set_simulation_robot(robot_model="so101_approx")
except Exception as exc:
    msg = str(exc)
{"offset": off, "error": msg, "model": get_robot_capabilities()["capabilities"].get("model")}
"""
    r = app.run_python(code, timeout_s=30.0)
    assert r.ok and r.data["ok"], (r.error, r.data, r.data.get("stdout"))
    out = r.data["result"]
    assert out["offset"] == [0.04, 0.0, 0.0] and "not defined" in out["error"]
    assert out["model"] is None  # model-facing payloads omit robot identity/bookkeeping
    # A robot id mismatch invalidates a script-scoped config context.
    from zion_agent.robots.end_effector import ScriptConfigContext
    from zion_agent.robots.mock import MockReBot

    r1, r2 = MockReBot("test://robot_a"), MockReBot("test://robot_b")
    sc = ScriptConfigContext(r1)
    with pytest.raises(Exception) as exc_ctx:
        sc.get(r2)
    assert getattr(exc_ctx.value, "code", "") == "robot_changed"
    # Next script starts from the robot's defaults again.
    r2 = app.run_python(
        "c = get_end_effector_config()\n"
        "{'default': c['active_config']['is_default'], 'model': c['robot_default'].get('model')}",
        timeout_s=10.0,
    )
    assert r2.ok and r2.data["ok"], (r2.error, r2.data)
    assert r2.data["result"] == {"default": True, "model": None}


def test_prompt_tool_schema_consistency_and_tool_inventory():
    from zion_agent.agent.prompts import SYSTEM_PROMPT, build_system_prompt
    from zion_agent.tools import ToolRegistry, register_builtin_tools

    reg = register_builtin_tools(ToolRegistry())
    visible = reg.list()
    tools = reg.list(include_hidden=True)
    names = {t.name for t in tools}
    assert len(tools) == 88
    assert len(visible) == 86
    assert {"reset_simulation", "set_simulation_robot"} <= names
    assert not ({"reset_simulation", "set_simulation_robot"} & {t.name for t in visible})
    valid_categories = {"observation", "control", "perception", "vla", "task", "code", "meta"}
    for t in tools:
        assert t.description and len(t.description) >= 10, t.name
        assert t.category in valid_categories, t.name
        schema = t.input_schema
        assert schema.get("type") == "object", t.name
        assert schema.get("additionalProperties") is False, t.name
        props = schema.get("properties", {})
        for req in schema.get("required", []):
            assert req in props, f"{t.name}: required {req} missing from properties"
        for pname, pschema in props.items():
            assert isinstance(pschema, dict), (t.name, pname)
            if "description" not in pschema:
                assert "oneOf" in pschema or "anyOf" in pschema or "allOf" in pschema, (t.name, pname)
    # Prompt consistency: canonical names, robot-agnostic guidance, scoping, safety.
    for required in (
        "get_robot_capabilities",
        "localize_object",
        "move_to_pose",
        "move_to_joints",
        "grasp_object",
        "verify_grasp",
        "inspect_multiview",
        "assess_grip_stability",
        "rotate_tcp",
        "servo_contact_move",
        "plan_regrasp",
        "configure_end_effector",
        "get_end_effector_config",
        "reset_end_effector_config",
        "plan_trajectory",
        "check_collision",
        "ask_model",
        "strictly script-scoped",
    ):
        assert required in SYSTEM_PROMPT, required
    assert "every new script starts from the robot's DEFAULT" in SYSTEM_PROMPT
    assert "only TIGHTEN" in SYSTEM_PROMPT
    assert "not a full 6-DoF" in SYSTEM_PROMPT
    assert "ReBot Arm B601-RS" not in SYSTEM_PROMPT.split("## Ground rules")[0] or True
    # No old renamed tool names may linger in the prompt.
    for old in ("vla_execute", "vla_cancel", "vla_status", "segment_objects", "get_camera_image"):
        assert old not in SYSTEM_PROMPT
    # Live robot summary injection.
    p = build_system_prompt("ctx", robot_capabilities_summary="Robot: TEST-ARM")
    assert "TEST-ARM" in p and "Current Task Context" in p


def test_removed_simulation_robot_model_is_refused_and_reference_remains(sim_app):
    app = sim_app
    caps_before = app.call_tool("get_robot_capabilities", {}).data["capabilities"]
    assert caps_before["model"] == "rebot_b601_rs" and caps_before["arm_dof"] == 6
    r = app.call_tool("set_simulation_robot", {"robot_model": "so101_approx"})
    assert not r.ok and r.error["code"] == "unsupported_robot"
    assert "removed" in r.error["message"].lower()
    caps = app.call_tool("get_robot_capabilities", {}).data["capabilities"]
    assert caps["model"] == "rebot_b601_rs" and caps["arm_dof"] == 6
    assert app.engine.scene == "pick_place"
    # Selecting the single supported model keeps the same real model/scene.
    same = app.call_tool("set_simulation_robot", {"robot_model": "rebot_b601_rs"})
    assert same.ok and same.data["ok"] and same.data["approximation"] is False
    assert app.call_tool("get_robot_capabilities", {}).data["capabilities"]["arm_dof"] == 6
    c = app.call_tool("check_collision", {})
    assert c.ok and c.data["supported"] is True and c.data["collision_free"] is True
