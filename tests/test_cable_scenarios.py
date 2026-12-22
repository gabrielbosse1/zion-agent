"""Tests for recovery/contact-hardening tools and hardened cable scenarios."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest


# --------------------------------------------------------------------------- #
# Recovery tools
# --------------------------------------------------------------------------- #

class _FakeRobot:
    robot_id = "test://fake"
    name = "Fake B601"
    kind = "hardware"
    arm_id = "main"
    estop_latched = False
    is_connected = True

    def __init__(self, effort, telemetry, state):
        self._effort, self._telemetry, self._state = effort, telemetry, state

    def get_effort(self):
        return dict(self._effort)

    def get_force_telemetry(self):
        return dict(self._telemetry)

    def get_state(self):
        return self._state


def _tools_with_fake(effort, telemetry, state=None):
    from zion_agent.tools import Services, ToolContext, ToolRegistry, register_builtin_tools

    robot = _FakeRobot(effort, telemetry, state or SimpleNamespace(
        gripper_open_percent=20.0, joint_positions_deg={}))
    reg = register_builtin_tools(ToolRegistry())
    ctx = ToolContext(Services(robot_provider=lambda *a, **k: robot), origin="llm")
    return reg, ctx


def test_assess_grip_stability_slip_hold_backoff_and_no_feedback():
    tele_slip = {
        "force_source": "sim_contact", "slip": True, "slip_bodies": ["plug"],
        "active_slip": True, "active_slip_bodies": ["plug"],
        "bodies": {"plug": {"slip": True}}, "contact_impulses_ns": [{"body": "plug"}],
        "configured_force_limits": {"plug": {"max_force_n": 14.0, "fragile_force_n": 18.0}},
    }
    reg, ctx = _tools_with_fake({"force_source": "sim_contact", "contact_force_n": 2.0,
                                 "opening_percent": 19.0, "width_m": 0.019}, tele_slip)
    r = reg.execute("assess_grip_stability", {}, ctx)
    assert r.ok
    assert r.data["slip_detected"] is True and r.data["safe_max_force_n"] == pytest.approx(11.2)
    assert r.data["recommended_action"] == "increase_grip"
    assert r.data["suggested_target_force_n"] <= r.data["safe_max_force_n"] + 1e-6
    assert r.data["suggested_target_force_n"] > r.data["current_force_n"]

    # Stable hold: historical slip flag but active hold with force -> hold.
    tele_hold = {
        "force_source": "sim_contact", "slip": True, "slip_bodies": ["plug"],
        "active_slip": False, "active_slip_bodies": [], "bodies": {},
        "contact_impulses_ns": [{"body": "plug"}],
        "configured_force_limits": {"plug": {"max_force_n": 14.0, "fragile_force_n": 18.0}},
    }
    reg2, ctx2 = _tools_with_fake({"force_source": "sim_contact", "contact_force_n": 8.7,
                                   "opening_percent": 18.5, "width_m": 0.0185}, tele_hold)
    r2 = reg2.execute("assess_grip_stability", {}, ctx2)
    assert r2.data["slip_detected"] is False
    assert r2.data["recommended_action"] == "hold"
    # Slip persists at the ceiling -> do not squeeze harder; release/regrasp.
    reg3, ctx3 = _tools_with_fake({"force_source": "sim_contact", "contact_force_n": 11.2,
                                   "opening_percent": 18.5, "width_m": 0.0185},
                                  {**tele_slip, "active_slip": True})
    r3 = reg3.execute("assess_grip_stability", {"regrasp": True}, ctx3)
    assert r3.data["recommended_action"] == "release_and_regrasp"
    assert r3.data["suggested_target_force_n"] is None
    # Overload/damage -> back off.
    reg4, ctx4 = _tools_with_fake({"force_source": "sim_contact", "contact_force_n": 14.2,
                                   "opening_percent": 18.5, "width_m": 0.0185},
                                  {**tele_hold, "overload": True,
                                   "damage": {"damaged": True}})
    r4 = reg4.execute("assess_grip_stability", {}, ctx4)
    assert r4.data["recommended_action"] == "back_off"
    # No force feedback -> explicit no_force_feedback.
    reg5, ctx5 = _tools_with_fake({"force_source": "none", "contact_force_n": None,
                                   "opening_percent": 0.0}, {"force_source": "none"})
    r5 = reg5.execute("assess_grip_stability", {}, ctx5)
    assert r5.data["recommended_action"] == "no_force_feedback"


def test_inspect_multiview_and_plan_regrasp_on_sim(sim_app):
    app = sim_app
    ctx = app.tool_context(origin="llm")
    app.tool_registry.execute("reset_simulation", {}, ctx)
    r = app.tool_registry.execute("inspect_multiview",
                                 {"cameras": ["overhead"], "prompts": ["red cube"]}, ctx)
    assert r.ok and r.data["camera_count"] == 1
    assert all(ref["kind"] in ("camera_image", "segmentation_overlay")
               for ref in r.data["llm_images"])
    p = app.tool_registry.execute("plan_regrasp", {"object_prompt": "red cube", "max_candidates": 3}, ctx)
    assert p.ok and p.data["robot_moved"] is False
    assert p.data["candidates"], p.data
    top = p.data["candidates"][0]
    assert top["joint_positions_deg"] and "collision_free" in top and "orientation" in top


def test_rotate_tcp_and_servo_contact_move_free_space(sim_app):
    app = sim_app
    ctx = app.tool_context(origin="llm")
    app.tool_registry.execute("reset_simulation", {}, ctx)
    app.tool_registry.execute("move_ready", {}, ctx)
    before = app.robot.get_state().tcp_pose.quaternion
    r = app.tool_registry.execute("rotate_tcp", {"angle_deg": 15.0, "axis": "approach", "duration_s": 0.3}, ctx)
    assert r.ok and r.data.get("ok"), r.error
    after = app.robot.get_state().tcp_pose.quaternion
    assert np.linalg.norm(np.asarray(before) - np.asarray(after)) > 1e-3
    # Free-space guarded move with unreachable-force target runs to max distance.
    tcp0 = app.robot.get_state().tcp_pose.position
    s = app.tool_registry.execute("servo_contact_move", {
        "direction": [0.0, 0.0, 1.0], "max_distance_m": 0.004, "step_m": 0.002,
        "target_force_n": 20.0, "max_force_n": 30.0, "step_duration_s": 0.08, "timeout_s": 10.0}, ctx)
    assert s.ok and s.data["steps"] == 2 and s.data["backed_off"] is False
    tcp1 = app.robot.get_state().tcp_pose.position
    assert 0.002 < (tcp1[2] - tcp0[2]) < 0.012


# --------------------------------------------------------------------------- #
# Hardened cable scenarios
# --------------------------------------------------------------------------- #

@pytest.fixture(scope="module")
def cable_manifest():
    from zion_agent.sim.cable_scenarios import load_cable_scenarios

    return load_cable_scenarios()


def test_cable_scene_registry_manifest_and_randomized_variants(cable_manifest):
    from zion_agent.sim.scenes import SCENES

    names = set(cable_manifest["scenes"])
    assert names <= set(SCENES)
    assert {"cable_routing_a", "cable_routing_b", "usb_port_matrix_a",
            "usb_port_matrix_b", "rj45_latch_unplug", "cable_slip_oily"} <= names
    assert cable_manifest["evaluation_only"] is True
    a = cable_manifest["scenes"]["cable_routing_a"]
    b = cable_manifest["scenes"]["cable_routing_b"]
    # Randomised spawn positions/rotations/variants and different port labels.
    assert [c["target_port_index"] for c in a["cables"]] != [c["target_port_index"] for c in b["cables"]]
    assert [c["spawn_y"] for c in a["cables"]] != [c["spawn_y"] for c in b["cables"]]
    assert [p["label_color"] for p in a["ports"]] != [p["label_color"] for p in b["ports"]]
    modes = {c["spawn_mode"] for c in a["cables"]} | {c["spawn_mode"] for c in b["cables"]}
    assert modes == {"draped", "suspended", "coiled"}
    for scene in (a, b):
        # Each cable is assigned a port with the matching colour label.
        for c in scene["cables"]:
            assert scene["ports"][c["target_port_index"]]["label_color"] == c["cable_color"]
            assert c["chain"]["segments"] >= 8
            assert c["chain"]["mode"] == "jointed_ball_chain"
        # Distinct assigned ports are a permutation (each cable goes to its own port).
        assigned = [c["target_port_index"] for c in scene["cables"]]
        assert len(set(assigned)) == len(assigned)


def test_cables_are_flexible_chains_and_do_not_collapse_like_bricks(cable_manifest):
    from zion_agent.sim.engine import MuJoCoEngine
    from zion_agent.sim.cable_scenarios import cable_shape_report
    from zion_agent.robots.registry import RobotRegistry
    from zion_agent.config import AppConfig

    cfg = AppConfig()
    for scene in ("cable_routing_a", "cable_routing_b"):
        system, engine = RobotRegistry.create_system(f"sim://rebot_b601_rs/{scene}", cfg)
        try:
            system.connect_all()
            engine.settle(0.4)
            report = cable_shape_report(engine, scene)
            assert len(report["cables"]) == 3
            for c in report["cables"]:
                assert c["has_ball_joints"] and c["segments"] >= 8
                assert c["chain_z_span_m"] > 0.12, c  # anchored high, hangs/drapes/coils
                assert c["chain_z_max_m"] > 0.30, c
                assert c["plug_z_m"] is not None and c["plug_z_m"] < c["chain_z_max_m"] - 0.05
            # No NaN and at least one suspended plug high above the table.
            assert np.all(np.isfinite(engine.data.qpos))
            suspended = [c for c in report["cables"] if c["suspension"] == "hanging_u_loop"]
            assert suspended and suspended[0]["plug_z_m"] > 0.18
            # Flexing the plug upward must move it while the anchor stays fixed
            # and the chain bends (not a rigid brick translation).
            body = report["cables"][0]["plug"]
            before = np.asarray(engine.body_pose(body)["position_m"])
            anchor_before = engine.body_position(report["cables"][0]["anchor_position_m"]
                                                 and f"cable_{cable_manifest['scenes'][scene]['cables'][0]['cable_color']}_anchor"
                                                 or "")
            # Apply a gentle upward external force for 0.2 s (evaluation physics probe).
            import mujoco

            bid = mujoco.mj_name2id(engine.model, mujoco.mjtObj.mjOBJ_BODY, body)
            for _ in range(200):
                engine.data.xfrc_applied[bid][:3] = [0.0, 0.0, 1.5]
                engine.step(1)
            engine.data.xfrc_applied[:] = 0.0
            after = np.asarray(engine.body_pose(body)["position_m"])
            assert float(after[2] - before[2]) > 0.01
            anchor_after = engine.body_position(f"cable_{cable_manifest['scenes'][scene]['cables'][0]['cable_color']}_anchor")
            assert np.linalg.norm(np.asarray(anchor_after) - np.asarray(anchor_before)) < 1e-6
        finally:
            try:
                system.disconnect_all()
            except Exception:
                pass
            engine.close()


def test_usb_port_matrix_type_specific_tunnels_and_assignments(cable_manifest):
    from zion_agent.sim.engine import MuJoCoEngine

    for scene_name in ("usb_port_matrix_a", "usb_port_matrix_b"):
        m = cable_manifest["scenes"][scene_name]
        assert m["port_pitch_m"] <= 0.024
        kinds = [p["kind"] for p in m["ports"]]
        assert kinds == ["usb_a", "usb_a", "usb_c", "usb_c"]
        tunnels = {p["kind"]: (p["tunnel_w_m"], p["tunnel_h_m"]) for p in m["ports"]}
        # USB-A nose (12.4 x 4.8 mm) cannot enter a USB-C tunnel (9.6 x 3.6 mm).
        assert tunnels["usb_a"][0] > tunnels["usb_c"][0] >= 0.008
        assert tunnels["usb_a"][1] > tunnels["usb_c"][1] >= 0.003
        for c in m["cables"]:
            port = m["ports"][c["target_port_index"]]
            assert port["kind"] == c["plug_kind"]
            assert port["label_color"] == c["cable_color"]
        # Scene compiles with the real robot and ports are reachable/renderable.
        engine = MuJoCoEngine(scene_name, width=160, height=120)
        try:
            engine.reset()
            engine.settle(0.25)
            assert np.all(np.isfinite(engine.data.qpos))
            assert len(engine.camera_names()) >= 2
            for c in m["cables"]:
                pose = engine.body_pose(c["plug_body"])
                assert pose and pose["position_m"][2] < 0.25
        finally:
            engine.close()


def test_rj45_latch_blocks_pull_until_depressed_then_extracts(cable_manifest):
    import mujoco
    from zion_agent.sim.engine import MuJoCoEngine
    from zion_agent.sim.cable_scenarios import evaluate_latch_unplug, scene_manifest

    m = scene_manifest("rj45_latch_unplug")
    mounts = [{"name": "left", "pos": [0.22, -0.52, 0.0], "yaw_deg": 90.0},
              {"name": "right", "pos": [0.52, -0.52, 0.0], "yaw_deg": 90.0}]

    def pull(depress_latch: bool, force_n: float = 8.0, steps: int = 250):
        e = MuJoCoEngine("rj45_latch_unplug", robots=mounts, width=100, height=80)
        try:
            e.reset()
            e.settle(0.25)
            bid = mujoco.mj_name2id(e.model, mujoco.mjtObj.mjOBJ_BODY, m["plug_body"])
            j = e.model.joint(m["latch_joint"])
            q0 = np.asarray(e.data.xpos[bid]).copy()
            for _ in range(steps):
                if depress_latch:
                    e.data.qpos[j.qposadr[0]] = -0.40
                    e.data.qvel[j.dofadr[0]:j.dofadr[0] + 3] = 0.0
                e.data.xfrc_applied[bid][:3] = [-abs(force_n), 0.0, 0.0]
                e.step(1)
            e.data.xfrc_applied[:] = 0.0
            eval_out = evaluate_latch_unplug(e)
            return e, q0, eval_out
        except Exception:
            e.close()
            raise

    e1, _, ev1 = pull(False)
    dx_engaged = float(e1.body_pose(m["plug_body"])["position_m"][0])
    e1.close()
    e2, _, ev2 = pull(True)
    e2.close()
    # Without depressing the latch the hook catches: minimal extraction.
    assert ev1["ok"] is False
    assert abs(ev1["plug_position_m"][0] - m["inserted_plug_origin_m"][0]) < 0.006
    # With the latch depressed, the plug extracts cleanly.
    assert ev2["ok"] is True and ev2["extraction_x_m"] >= 0.012


def test_low_friction_slip_detection_and_adaptive_grip_with_force_limit(make_config):
    """End-to-end closed loop: slip at low grip -> bounded force increase -> hold."""
    import math

    from zion_agent.app import HarnessApp
    from zion_agent.mathutil import quat_mul, quat_rotate
    from zion_agent.sim.cable_scenarios import scene_manifest
    from zion_agent.vla.demonstration import ORIENTATION_CANDIDATES

    cfg = make_config(robot="sim://rebot_b601_rs/cable_slip_oily")
    cfg.sim.render_width = 160
    cfg.sim.render_height = 120
    cfg.vla.backend = "none"
    app = HarnessApp(cfg)
    app.start()
    try:
        robot, eng = app.robot, app.engine
        m = scene_manifest("cable_slip_oily")
        limit = float(m["oily_plug"]["force_limit_n"])
        fragile = float(m["oily_plug"]["fragile_force_n"])
        eng.reset()
        eng.settle(0.1)
        app.call_tool("move_ready", {}, origin="test")
        app.call_tool("set_gripper", {"open_percent": 100}, origin="test")
        pose = eng.body_pose("oily_plug")
        x, y, _ = pose["position_m"]
        xw = quat_rotate(pose["quaternion_wxyz"], [1.0, 0.0, 0.0])
        yaw = math.atan2(float(xw[1]), float(xw[0]))
        qy = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
        quat = [float(v) for v in quat_mul(qy, ORIENTATION_CANDIDATES[0])]

        def approach():
            app.call_tool("move_to_pose", {"x": x, "y": y, "z": 0.20, "quaternion": quat,
                                           "duration_s": 0.25}, origin="test")
            app.call_tool("set_gripper", {"open_percent": 100}, origin="test")
            app.call_tool("move_to_pose", {"x": x, "y": y, "z": 0.110, "quaternion": quat,
                                           "duration_s": 0.18}, origin="test")

        approach()
        g1 = app.call_tool("grasp_object", {"target_force_n": 1.5, "step_percent": 3,
                                            "fine_step_percent": 1, "timeout_s": 6}, origin="test")
        assert g1.ok and g1.data["state"] == "force_reached"
        robot.get_force_telemetry()
        app.call_tool("move_relative", {"dx": 0, "dy": 0, "dz": 0.05, "duration_s": 0.25}, origin="test")
        tel1 = robot.get_force_telemetry()
        assert tel1.get("slip") is True  # slip was detected during the lift
        assert eng.body_pose("oily_plug")["position_m"][2] < 0.12  # low grip slipped/dropped
        a1 = app.call_tool("assess_grip_stability", {"regrasp": True}, origin="test")
        assert a1.ok and a1.data["recommended_action"] == "increase_grip"
        target = float(a1.data["suggested_target_force_n"])
        assert a1.data["safe_max_force_n"] <= 0.8 * limit + 1e-6
        assert target <= a1.data["safe_max_force_n"] + 1e-6 < fragile
        # Re-grasp at the bounded suggested force and lift.
        approach()
        g2 = app.call_tool("grasp_object", {"target_force_n": target, "step_percent": 3,
                                            "fine_step_percent": 1, "timeout_s": 8}, origin="test")
        assert g2.ok and g2.data["state"] == "force_reached"
        app.call_tool("move_relative", {"dx": 0, "dy": 0, "dz": 0.05, "duration_s": 0.25}, origin="test")
        tel2 = robot.get_force_telemetry()
        z_after = float(eng.body_pose("oily_plug")["position_m"][2])
        eff2 = robot.get_effort()
        assert z_after > 0.14, z_after  # lifted >3 cm
        assert eff2["contact_force_n"] < fragile
        assert tel2.get("damage", {}).get("damaged") is False
        a2 = app.call_tool("assess_grip_stability", {}, origin="test")
        assert a2.data["recommended_action"] == "hold"
        assert a2.data["slip_detected"] is False
    finally:
        app.shutdown()
