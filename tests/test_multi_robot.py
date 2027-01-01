"""Tests for 1-2 robot systems: dual simulation, dual USB/CAN hardware paths,
force/damage telemetry and reachability metadata."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from zion_agent.app import HarnessApp
from zion_agent.config import AppConfig, RobotSlotConfig
from zion_agent.robots.calibration import CalibrationStore
from zion_agent.robots.registry import RobotRegistry
from zion_agent.sim.force_monitor import ForceMonitor
from zion_agent.training.qwen35_chat import normalize_tool_list


def _dual_config(tmp_path: Path) -> AppConfig:
    cfg = AppConfig()
    cfg.robot = "sim://rebot_b601_rs/dual_hub_usb"
    cfg.storage.data_dir = str(tmp_path / "data")
    cfg.sim.render_width = 160
    cfg.sim.render_height = 120
    return cfg


def test_dual_simulation_app_tools_namespaces_collision_and_force(tmp_path):
    cfg = _dual_config(tmp_path)
    app = HarnessApp(cfg)
    app.start()
    try:
        assert app.robot_error == "" and app.robot_system is not None
        assert app.robot_system.arm_names == ("left", "right")
        assert app.robot_system.is_dual
        listed = {
            t["function"]["name"]: t["function"]
            for t in normalize_tool_list(t.to_dict() for t in app.tool_registry.list())
        }
        for schema in listed.values():  # the selector offers exactly the arm names
            robot = schema["parameters"]["properties"].get("robot")
            assert robot is None or robot.get("enum") == ["left", "right"]
        assert "robot" in listed["get_robot_state"]["parameters"]["properties"]
        assert len(app.robots) == 2
        # Per-arm state resolution through the unified tool registry.
        for arm in ("left", "right"):
            r = app.call_tool("get_robot_state", {"robot": arm})
            assert r.ok, r.error
            assert r.data["arm_id"] == arm
            assert "force_telemetry" in r.data
            assert r.data["force_telemetry"]["arm_id"] == arm
            # The simulated B601 mirrors the real one: motor-torque estimate, no contact sensor.
            assert r.data["force_telemetry"]["force_source"] == "motor_torque"
        bad = app.call_tool("get_robot_state", {"robot": "missing_arm"})
        assert not bad.ok and bad.error["code"] == "unknown_arm"
        # Per-arm telemetry aggregation and force-limit metadata.
        tel = app.call_tool("get_force_telemetry", {"all_arms": True})
        assert tel.ok and set(tel.data["arms"]) == {"left", "right"}
        for arm in ("left", "right"):
            entry = tel.data["arms"][arm]
            assert entry["force_source"] == "motor_torque"
            assert "torque_nm" in entry and "damage" not in entry
            assert entry["arm_id"] == arm
        # Inter-robot collision tool reports supported dual-arm clearance.
        inter = app.call_tool("check_inter_robot_collision", {})
        assert inter.ok and inter.data["supported"] is True
        assert inter.data["checked_arms"] == ["left", "right"]
        assert inter.data["collision_free"] is True
        # Negative test: both arms swept toward each other must be detected.
        colliding = {
            "left": {"shoulder_pan": 40.0, "shoulder_lift": 80.0, "elbow_flex": 60.0},
            "right": {"shoulder_pan": -40.0, "shoulder_lift": 80.0, "elbow_flex": 60.0},
        }
        neg = app.call_tool("check_inter_robot_collision", {"configurations": colliding})
        assert neg.ok and neg.data["supported"] is True
        assert neg.data["collision_free"] is False
        assert neg.data["inter_robot_collisions"]
        # Dual-arm motion tool moves both arms concurrently after validating collisions.
        move = app.call_tool(
            "move_dual_arms",
            {
                "targets": {"left": {"shoulder_pan": 6.0}, "right": {"shoulder_pan": -6.0}},
                "duration_s": 0.6,
                "timeout_s": 6.0,
            },
        )
        assert move.ok, move.error
        assert move.data["synchronized"] is True and move.data["inter_robot_collision_checked"] is True
        assert set(move.data["arms"]) == {"left", "right"}
        assert all(r["ok"] for r in move.data["arms"].values())
        # Legacy primary accessors remain valid for single-robot UI compatibility.
        assert app.robot is app.robots["left"]
        assert app.call_tool("get_robot_capabilities", {}).data["robot_id"].endswith("arm=left")
    finally:
        app.shutdown()


def test_dual_hardware_usb_roster_ports_calibration_safety_and_cameras(tmp_path):
    from test_rebot_adapter import FakeController, FakeMode

    cfg = AppConfig()
    cfg.storage.data_dir = str(tmp_path)
    cfg.hardware.usb_robots = [
        RobotSlotConfig(
            arm_id="left",
            kind="rebot_b601_rs",
            port="can0",
            device_id="usb-can-A",
            camera_ids=["cam_left"],
            calibration={"shoulder_pan": 2.0},
            safety={"max_velocity_deg_s": 25.0, "max_gripper_velocity_deg_s": 90.0},
            limits_deg={"shoulder_pan": [-100.0, 100.0]},
        ),
        RobotSlotConfig(
            arm_id="right",
            kind="rebot_b601_rs",
            port="can1",
            device_id="usb-can-B",
            camera_ids=["cam_right"],
            calibration={"shoulder_pan": -3.0},
            safety={"max_velocity_deg_s": 30.0, "max_gripper_velocity_deg_s": 110.0},
        ),
    ]
    store = CalibrationStore(cfg.data_path("calibration"))
    for slot in cfg.hardware.usb_robots:
        store.save(slot, "zero_pose")
    # Discovery lists both configured USB/CAN robots with distinct namespaces.
    desc = [d for d in RobotRegistry.discover(cfg) if d.robot_id.startswith("hardware://rebot_b601_rs?")]
    assert {d.robot_id for d in desc} == {
        "hardware://rebot_b601_rs?arm=left&port=can0",
        "hardware://rebot_b601_rs?arm=right&port=can1",
    }
    FakeController.instances.clear()
    system, engine = RobotRegistry.create_system(
        "hardware://rebot_b601_rs", cfg, controller_factory=FakeController, mode_enum=FakeMode
    )
    assert engine is None and system.is_dual and system.arm_names == ("left", "right")
    assert [r.config.port for r in system] == ["can0", "can1"]
    assert [r.config.max_velocity_deg_s for r in system] == [25.0, 30.0]
    assert [r.config.max_gripper_velocity_deg_s for r in system] == [90.0, 110.0]
    assert system.primary.get_joint_limits()["shoulder_pan"] == (-100.0, 100.0)
    assert system.resolve("right").get_joint_limits()["shoulder_pan"] == (-145.0, 145.0)
    system.connect_all()
    try:
        assert len(FakeController.instances) == 2
        assert {c.channel for c in FakeController.instances} == {"can0", "can1"}
        states = system.get_states()
        # Calibration applied independently: canonical = raw_canonical - offset.
        assert abs(states["left"]["joint_positions_deg"]["shoulder_pan"] + 2.0) < 1e-6
        assert abs(states["right"]["joint_positions_deg"]["shoulder_pan"] - 3.0) < 1e-6
        assert states["left"]["extra"]["can_port"] == "can0"
        assert states["right"]["extra"]["can_port"] == "can1"
        tel = system.get_force_telemetry()
        assert set(tel) == {"left", "right"}
        assert all(tel[a]["force_source"] == "motor_torque" for a in ("left", "right"))
        bindings = system.camera_bindings()
        by_arm = {b["arm_id"]: b for b in bindings}
        assert by_arm["left"]["camera_ids"] == ["cam_left"]
        assert by_arm["right"]["camera_ids"] == ["cam_right"]
        assert by_arm["left"]["robot_id"] != by_arm["right"]["robot_id"]
        # Independent e-stop: stop only one arm's motion latch via system helper; release all.
        system.stop_motion()
        assert all(not r.estop_latched for r in system)
    finally:
        system.disconnect_all()
        assert all(c.closed for c in FakeController.instances)  # buses closed on disconnect


def test_dual_hardware_config_rejects_duplicate_ports_and_too_many_robots():
    cfg = AppConfig()
    cfg.hardware.usb_robots = [
        RobotSlotConfig(arm_id="left", port="can0"),
        RobotSlotConfig(arm_id="right", port="can0"),
    ]
    with pytest.raises(ValueError, match="distinct"):
        RobotRegistry.create_system("hardware://rebot_b601_rs", cfg)
    cfg.hardware.usb_robots = [RobotSlotConfig(arm_id=f"a{i}", port=f"can{i}") for i in range(6)]
    system, _ = RobotRegistry.create_system("hardware://rebot_b601_rs", cfg)
    assert len(system) == 6 and system.is_multi and not system.is_dual
    cfg.hardware.max_robots = 5
    with pytest.raises(ValueError, match="At most 5"):
        RobotRegistry.create_system("hardware://rebot_b601_rs", cfg)
    # Config dataclass round-trips nested usb_robots slots.
    cfg.hardware.usb_robots = [
        RobotSlotConfig(
            arm_id="right",
            kind="lerobot/so101",
            port="/dev/serial/by-id/usb-arm-2",
            camera_ids=["cam_r"],
            calibration={"gripper": 1.0},
        )
    ]
    d = cfg.to_dict()
    cfg2 = AppConfig.from_dict(d)
    assert len(cfg2.hardware.usb_robots) == 1
    assert cfg2.hardware.usb_robots[0].arm_id == "right"
    assert cfg2.hardware.usb_robots[0].camera_ids == ["cam_r"]


def test_force_monitor_overload_slip_damage_and_reset():
    mon = ForceMonitor({"scene_object_01": {"max_force_n": 20.0, "fragile_force_n": 30.0, "max_torque_nm": 2.0}})
    s0 = mon.evaluate([{"body": "scene_object_01", "force_n": 5.0}], dt=0.01)
    assert s0["overload"] is False and s0["damage"]["damaged"] is False
    s1 = mon.evaluate([{"body": "scene_object_01", "force_n": 18.0, "slip": True}], dt=0.01)
    assert s1["slip"] is True and s1["bodies"]["scene_object_01"]["slip"] is True
    assert s1["damage"]["damaged"] is False
    s2 = mon.evaluate([{"body": "scene_object_01", "force_n": 32.0}], dt=0.01)
    assert s2["overload"] is True and s2["damage"]["damaged"] is True
    assert s2["damage"]["fault_code"] == "overforce_fracture"
    assert s2["bodies"]["scene_object_01"]["friction_scale"] == 0.25
    assert mon.friction_scale_for("scene_object_01") == 0.25
    mon.reset()
    s3 = mon.get_state()
    assert s3["damage"]["damaged"] is False and s3["overload"] is False and s3["slip"] is False
    # Sustained overload (no single spike) also triggers damage.
    mon.evaluate([{"body": "scene_object_01", "force_n": 22.0}], dt=0.05)
    s4 = mon.evaluate([{"body": "scene_object_01", "force_n": 22.0}], dt=0.05)
    assert s4["damage"]["damaged"] is True and s4["damage"]["fault_code"] == "overforce_sustained"


def test_engine_force_telemetry_damage_state_and_scene_reset():
    from zion_agent.sim.engine import MuJoCoEngine

    e = MuJoCoEngine("pick_place", width=160, height=120)
    try:
        tel = e.get_force_telemetry()
        assert tel["arm_id"] == "main" and tel["force_source"] == "sim_contact"
        for key in (
            "applied_force_n",
            "grip_strength_n",
            "torque_nm",
            "contact_impulses_ns",
            "opening_percent",
            "width_m",
            "overload",
            "slip",
            "damage",
            "limits",
        ):
            assert key in tel
        assert e._force_monitor is not None
        # Simulate an over-force event on a scene body, then verify telemetry applies friction damage.
        e._force_monitor.evaluate([{"body": "red_cube", "force_n": 500.0}], dt=0.001)
        tel2 = e.get_force_telemetry()
        assert tel2["damage"]["damaged"] is True
        assert "red_cube" in tel2["damage"]["bodies"]
        assert tel2["damage"]["fault_code"] in (
            "overforce_fracture",
            "overtorque_fracture",
            "overforce_sustained",
            "overforce_energy",
        )
        red_geoms = [g for g in range(e.model.ngeom) if e._geom_body_name(g) == "red_cube"]
        assert red_geoms and float(e.model.geom_friction[red_geoms[0]][0]) < 1.0
        e.reset()
        tel3 = e.get_force_telemetry()
        assert tel3["damage"]["damaged"] is False
        assert float(e.model.geom_friction[red_geoms[0]][0]) >= 1.0
    finally:
        e.close()


def test_task_library_dual_scenes_and_reachability_force_metadata():
    from zion_agent.assetlib import catalog
    from zion_agent.assetlib import reachability as REACH

    lib = catalog.LIBRARY_ROOT
    tasks = json.loads((lib / "manifests" / "tasks.json").read_text())["tasks"]
    dual_tasks = [t for t in tasks if t.get("robot_count") == 2]
    assert len(dual_tasks) >= 8
    for t in dual_tasks:
        assert t["dual_roles"]["left"] and t["dual_roles"]["right"]
        assert t.get("dual_arm_assignments")
        assert t["scene_ids"]
        for sid in t["scene_ids"]:
            p = json.loads((lib / "task_scenes" / sid / "params.json").read_text())
            gt = json.loads((lib / "task_scenes" / sid / "ground_truth.json").read_text())
            assert p["robot_count"] == 2 and p["dual"] is True
            assert len(p["robots"]) == 2
            assert gt["dual_robot"] is True and len(gt["robots"]) == 2
            assert p["reachability"]["ok"] is True
            assert p["reachability"]["workspace_overlap"]["dual"] is True
            assert p["reachability"]["workspace_overlap"]["mount_separation_m"] >= 0.30
            rep = REACH.validate_scene_reachability(p, gt)
            assert rep["ok"], rep["issues"]
    # New single/dual tasks all carry per-body force limits.
    new_ids = {
        "power_insert_us_plug_wall_outlet",
        "usb_plug_cable_into_charger_brick",
        "audio_insert_35mm_headphone_plug",
        "nvme_connect_via_cable_to_hub_awkward_rotation",
        "press_raised_table_button",
        "stack_cups_three_high",
        "grab_flat_phone_off_table",
        "pcb_install_board_into_case",
        "pcb_close_snapfit_case_lid",
        "din_terminal_tighten_screw_with_precision_driver",
        "dual_stabilize_hub_insert_usb_cable",
    }
    by_id = {t["task_id"]: t for t in tasks}
    assert new_ids <= set(by_id)
    for tid in new_ids:
        sid = by_id[tid]["scene_ids"][0]
        gt = json.loads((lib / "task_scenes" / sid / "ground_truth.json").read_text())
        xml = (lib / "task_scenes" / sid / "scene.xml").read_text()
        assert gt["force_limits"] and all(o.get("force_limits") for o in gt["objects"])
        assert 'name="force_limit_N__' in xml
        assert gt["reachability"]["ok"] is True


def test_contact_sheet_artifacts_cover_all_registered_scenes():
    from zion_agent.sim.scenes import list_scenes

    root = Path(__file__).resolve().parents[1]
    ev = root / "runtime" / "evidence" / "sim_realism"
    idx_path = ev / "index.json"
    if not idx_path.is_file():
        pytest.skip("sim realism contact sheet not rendered")
    idx = json.loads(idx_path.read_text())
    specs = {s.name: s for s in list_scenes()}
    rendered = {r["scene"]: r for r in idx["scenes"]}
    assert set(rendered) == set(specs)
    assert len(rendered) >= 25
    for name, r in rendered.items():
        assert r["status"] == "rendered", (name, r.get("error"))
        assert (ev / r["image"]).is_file()
        assert r["dual"] == bool(specs[name].dual)
        assert r["robot_count"] == (2 if specs[name].dual else 1)
        if r["dual"]:
            assert r["arm_names"] == ["left", "right"]
    assert idx["dual_robot_scenes"] and idx["single_robot_scenes"]
    assert (ev / "contact_sheet_all_simulations.png").is_file()
    assert (ev / "contact_sheet_single_robot.png").is_file()
    assert (ev / "contact_sheet_dual_robot.png").is_file()
    assert (ev / "contact_sheet_closeups.png").is_file()
    assert len(idx["closeups"]) >= 12
    for cu in idx["closeups"]:
        assert Path(cu["image_path"]).is_file()


def test_single_explicit_usb_slot_is_single_not_dual(tmp_path, monkeypatch):
    """One explicit hardware.usb_robots slot must stay single-robot (id/label/UI)."""
    from test_cameras import make_fake_rs
    from test_rebot_adapter import FakeController, FakeMode
    from zion_agent.robots.rebot_b601 import ReBotB601RSAdapter

    monkeypatch.setattr(ReBotB601RSAdapter, "_resolve_driver", lambda self: (FakeController, FakeMode))
    cfg = AppConfig()
    cfg.robot = "sim://rebot_b601_rs/pick_place"
    cfg.storage.data_dir = str(tmp_path / "data")
    cfg.perception.provider = "fallback"
    cfg.vla.backend = "none"
    cfg.sim.render_width = 160
    cfg.sim.render_height = 120
    app = HarnessApp(cfg)
    app.start()
    try:
        app._rs_module = make_fake_rs()
        FakeController.instances.clear()
        app.calibrations.store.save(RobotSlotConfig(arm_id="left", port="can0", device_id="usb-can-0"), "zero_pose")
        res = app.apply_source_setup(
            "usb",
            usb_robots=[{"arm_id": "left", "name": "Single bench arm", "port": "can0", "device_id": "usb-can-0"}],
            usb_cameras=[
                {
                    "name": "front camera",
                    "camera_id": "cam_front",
                    "serial": "123456",
                    "depth": True,
                    "robot_id": "left",
                }
            ],
            save=True,
        )
        assert res["ok"], res
        assert len(FakeController.instances) == 1
        assert res["robot"]["dual"] is False
        assert res["robot"]["robot_count"] == 1
        assert res["robot"]["arm_names"] == ["left"]
        assert res["robot"]["robot_id"] == "hardware://rebot_b601_rs"
        assert res["robot"]["kind"] == "hardware"
        assert res["robot"]["name"] == "Single bench arm"
        assert app.robot_system.is_dual is False and len(app.robot_system) == 1
        assert app.robot.robot_id == "hardware://rebot_b601_rs"
        snap = app.simulation_snapshot()
        assert snap["kind"] == "hardware" and snap["source"] == "usb"
        assert snap["robot_id"] == "hardware://rebot_b601_rs"
        assert snap["robot_count"] == 1 and snap["dual"] is False
        assert snap["kind"] != "multi_hardware"
        arms = app.list_arms()
        assert len(arms) == 1 and arms[0]["arm_id"] == "left"
        assert arms[0]["robot_id"] == "hardware://rebot_b601_rs"
        # Single-robot camera association uses the single canonical robot id.
        cams = {c["camera_id"]: c for c in app.cameras.list_cameras()}
        assert cams["cam_front"]["robot_id"] == "hardware://rebot_b601_rs"
        assert len(app.config.hardware.usb_robots) == 1
        assert app.config.hardware.usb_robots[0].arm_id == "left"
        # Tool selector resolves the one arm and reports the single robot id.
        st = app.call_tool("get_robot_state", {"robot": "left"})
        assert st.ok and st.data["robot_id"] == "hardware://rebot_b601_rs"
    finally:
        app.shutdown()


def test_single_explicit_usb_slot_registry_via_configured_roster(monkeypatch, tmp_path):
    from test_rebot_adapter import FakeController, FakeMode
    from zion_agent.robots.rebot_b601 import ReBotB601RSAdapter

    monkeypatch.setattr(ReBotB601RSAdapter, "_resolve_driver", lambda self: (FakeController, FakeMode))
    cfg = AppConfig()
    cfg.storage.data_dir = str(tmp_path)
    cfg.hardware.usb_robots = [RobotSlotConfig(arm_id="left", port="can0", device_id="usb-can-0")]
    CalibrationStore(cfg.data_path("calibration")).save(cfg.hardware.usb_robots[0], "zero_pose")
    FakeController.instances.clear()
    system, engine = RobotRegistry.create_system("hardware://rebot_b601_rs", cfg)
    assert engine is None and system.is_dual is False
    assert system.arm_names == ("left",)
    assert system.robot_id == "hardware://rebot_b601_rs"
    assert system.kind == "hardware"
    assert "Single" in system.label
    assert system.primary.robot_id == "hardware://rebot_b601_rs"
    system.connect_all()
    assert len(FakeController.instances) == 1 and FakeController.instances[0].channel == "can0"
    system.disconnect_all()
