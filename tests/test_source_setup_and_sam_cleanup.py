"""Regression tests: single simulation source, SAM overlay cleanup, Source Setup flow."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("PyQt6")
pytest.importorskip("pytestqt")

pytestmark = [pytest.mark.ui]


def test_single_simulation_instance_generation_and_opencode_view(sim_app):
    from zion_agent.testing.opencode_api import OpenCodeAPIServer  # noqa: F401

    app = sim_app
    snap = app.simulation_snapshot()
    assert snap["kind"] == "simulation" and snap["scene"] == "pick_place"
    assert snap["single_instance"] is True and snap["generation"] >= 1
    assert app.robot.engine is app.engine
    cams = app.cameras.list_cameras()
    assert cams and all(src.engine is app.engine for src in app.cameras._sources.values() if src.kind == "simulation")
    engine_id = id(app.engine)
    gen0 = app.simulation_generation
    # Re-selecting the same simulation from Source Setup keeps the one instance.
    res = app.apply_source_setup("simulation", simulation_id="sim://rebot_b601_rs/pick_place", save=False)
    assert res["ok"] and id(app.engine) == engine_id and app.robot.engine is app.engine
    assert app.simulation_generation == gen0
    # A reset keeps the engine but bumps the state generation and clears stale overlays.
    app.perception._last_result = {"overlay_path": "stale.jpg", "sim_generation": gen0}
    app.perception._last_overlay_path = "stale.jpg"
    out = app.call_tool("reset_simulation", {})
    assert out.ok and id(app.engine) == engine_id
    assert app.simulation_generation > gen0
    assert app.perception.last_result() is None and app.perception.last_overlay_path is None


def test_localize_object_attaches_only_composited_overlay_and_skips_masks(sim_app, tmp_path):
    from zion_agent.agent.model_interface import collect_tool_images

    app = sim_app
    sid = app.testing.create_session("overlay cleanup").session_id
    res = app.testing.execute_tool(sid, "localize_object", {"camera": "overhead", "prompts": ["red cube", "green bin"]})
    assert res["ok"] and res["data"].get("overlay_path") and res["data"].get("source_image_path")
    refs = res["data"]["llm_images"]
    assert len(refs) == 1 and refs[0]["kind"] == "segmentation_overlay"
    assert refs[0]["path"] == res["data"]["overlay_path"]
    assert all("perception/masks" not in r["path"] and not r["path"].endswith("_mask.png") for r in refs)
    # Even if a mask ref is injected, multimodal collection filters it out.
    mask_path = tmp_path / "seg_0_mask.png"
    Image.fromarray(np.zeros((8, 8), dtype=np.uint8), mode="L").save(mask_path)
    imgs = collect_tool_images(
        {
            "llm_images": [
                {"path": str(mask_path), "kind": "mask"},
                {"path": str(mask_path), "kind": "binary_mask"},
                {"path": refs[0]["path"], "kind": "segmentation_overlay"},
            ]
        }
    )
    assert len(imgs) == 1 and imgs[0][1] == refs[0]["path"]
    # The observation inspector "mask" asset is composited on the original, never a B&W mask.
    obs = app.testing.observations.list(sid)
    seg = next(o for o in obs if o["tool"] == "localize_object")
    data, media, meta = app.testing.observations.asset_bytes(seg["observation_id"], "mask", mask_index=0)
    assert media == "image/png" and "no standalone B&W mask" in meta["source"]
    from io import BytesIO

    im = Image.open(BytesIO(data))
    assert im.mode == "RGB" and im.size == (320, 240)


def test_attempt_recorder_writes_no_standalone_mask_images(make_config, tmp_path):
    from zion_agent.app import HarnessApp

    cfg = make_config(robot="sim://rebot_b601_rs/pick_place")
    cfg.perception.provider = "mock"
    cfg.vla.backend = "none"
    app = HarnessApp(cfg)
    app.start()
    try:
        rec = app.testing.start_attempt_recording(
            "mask_cleanup", attempt=1, objective="cleanup", fps=2.0, output_root=tmp_path
        )
        sid = rec.session.session_id
        r = app.testing.execute_tool(sid, "localize_object", {"camera": "overhead", "prompts": ["red cube"]})
        assert r["ok"] and r["data"].get("overlay_path")
        summary = app.testing.stop_attempt_recording(rec)
        bundle = Path(summary["bundle_dir"])
        assert not (bundle / "perception" / "masks").exists()
        assert not list((bundle / "perception").rglob("*.png"))
        calls = json.loads((bundle / "perception" / "calls.json").read_text())
        assert "no standalone B&W mask" in calls["note"]
        assert all("masks_saved" not in c for c in calls["calls"])
    finally:
        app.shutdown()


def test_live_view_gallery_current_generation_only_and_no_masks(sim_app, qtbot):
    from PyQt6.QtWidgets import QApplication

    from zion_agent.ui.live_view import LiveSimView
    from zion_agent.ui.widgets import TaskRunner

    app = sim_app
    QApplication.instance()
    lv = LiveSimView(app, TaskRunner())
    lv._last_generation = app.simulation_generation
    lv._last_scene = app.engine.scene
    sid = app.testing.create_session("gallery cleanup").session_id
    app.testing.execute_tool(sid, "localize_object", {"camera": "overhead", "prompts": ["red cube"]})
    sources = lv._gallery_sources()
    assert sources and all(Path(p).is_file() for p, _ in sources)
    assert all("mask" not in label.lower() for _, label in sources)
    assert any("overlay" in label.lower() for _, label in sources)
    assert not any("_mask" in p or "/perception/masks/" in p.replace("\\", "/") for p, _ in sources)
    old_obs = app.testing.observations.list()
    assert old_obs and all(o.get("sim_generation") == app.simulation_generation for o in old_obs)
    # Switching simulation scene invalidates the gallery from the previous generation.
    switched = app.select_robot("sim://rebot_b601_rs/sorting")
    assert switched["ok"] and app.engine.scene == "sorting"
    lv._on_simulation_changed()
    assert lv._gallery_sources() == []


def test_config_source_setup_roundtrip(tmp_path):
    from zion_agent.config import AppConfig, CameraSetupEntry, load_config, save_config

    cfg = AppConfig()
    cfg.source_setup.configured = True
    cfg.source_setup.source = "usb"
    cfg.source_setup.usb_cameras = [
        CameraSetupEntry(name="front", camera_id="cam_front", serial="123456", depth=True, width=640),
        CameraSetupEntry(name="wrist", camera_id="cam_wrist", serial="", depth=False),
    ]
    path = save_config(cfg, tmp_path / "config.yaml")
    loaded = load_config(path)
    assert loaded.source_setup.configured and loaded.source_setup.source == "usb"
    assert [(c.name, c.camera_id, c.serial, c.depth, c.width) for c in loaded.source_setup.usb_cameras] == [
        ("front", "cam_front", "123456", True, 640),
        ("wrist", "cam_wrist", "", False, 0),
    ]


def test_apply_source_setup_usb_persists_cameras_and_enters_workspace(sim_app):
    from test_cameras import make_fake_rs
    from zion_agent.config import load_config
    from zion_agent.ui.main_window import MainWindow

    app = sim_app
    app._rs_module = make_fake_rs()
    res = app.apply_source_setup(
        "usb",
        usb_cameras=[
            {"name": "overhead front", "camera_id": "cam_front", "serial": "123456", "depth": True},
            {"name": "wrist close", "camera_id": "cam_wrist", "serial": "123456", "depth": False},
        ],
        save=True,
    )
    assert res["ok"], res
    assert res["configured"] is True and res["saved_to"]
    saved = load_config(Path(app.data_dir) / "config.yaml")
    assert saved.source_setup.source == "usb" and saved.source_setup.configured
    assert [(c.name, c.camera_id) for c in saved.source_setup.usb_cameras] == [
        ("overhead front", "cam_front"),
        ("wrist close", "cam_wrist"),
    ]
    cams = {c["camera_id"]: c for c in app.cameras.list_cameras()}
    assert "cam_front" in cams and cams["cam_front"]["alias"] == "overhead front"
    assert "cam_wrist" in cams and cams["cam_wrist"]["alias"] == "wrist close"
    # Invalid duplicate camera ids are rejected without changing persisted setup.
    bad = app.apply_source_setup(
        "usb",
        usb_cameras=[
            {"name": "a", "camera_id": "same"},
            {"name": "b", "camera_id": "same"},
        ],
        save=False,
    )
    assert bad["ok"] is False and "Duplicate camera ID" in bad["error"]
    win = MainWindow(app)
    try:
        assert win.robot_combo.count() >= 3
    finally:
        win.close()


def test_source_setup_ui_binary_paths_reentry_and_save(make_config, qtbot):
    from PyQt6.QtWidgets import QApplication

    from test_cameras import make_fake_rs
    from zion_agent.app import HarnessApp
    from zion_agent.config import load_config
    from zion_agent.ui.main_window import MainWindow
    from zion_agent.ui.theme import STYLESHEET

    cfg = make_config()
    cfg.perception.provider = "mock"
    cfg.vla.backend = "none"
    app = HarnessApp(cfg)
    app.start()
    app._rs_module = make_fake_rs()
    QApplication.instance().setStyleSheet(STYLESHEET)
    win = MainWindow(app, start_in_setup=True)
    win.show()
    try:
        # Non-blocking integrated panel: workspace is always the active page
        # and the setup panel sits alongside it (no modal/wizard gate).
        assert win.shell.currentWidget() is win.workspace
        assert win.setup_panel.isVisible() and win.setup_view.isVisible()
        assert win.setup_view.choice_usb.isChecked() is False
        assert win.setup_view.choice_simulation.isChecked() is True
        engine_id = id(app.engine)
        win.setup_view.open_simulation()
        qtbot.waitUntil(
            lambda: not win.setup_view._busy and "Setup saved" in win.statusBar().currentMessage(), timeout=8000
        )
        # Simulation path skipped camera/arm setup and stayed on the one engine.
        assert id(app.engine) == engine_id and app.robot.engine is app.engine
        assert win.shell.currentWidget() is win.workspace
        assert win.setup_btn.isVisible()
        # Collapse and re-open the panel; workspace remains current and usable.
        win.setup_view.back_btn.click()
        qtbot.wait(100)
        assert not win.setup_panel.isVisible()
        assert win.shell.currentWidget() is win.workspace
        win.setup_btn.click()
        qtbot.wait(100)
        assert win.setup_panel.isVisible()
        assert win.shell.currentWidget() is win.workspace
        # The live workspace page can be switched while setup stays open.
        win.select_page("Live Sim")
        assert win.stack.currentWidget() is win.live_view and win.setup_panel.isVisible()
        # USB path: custom camera names/IDs, Save Setup persists without blocking UI.
        win.show_setup(can_go_back=True)
        win.setup_view.choice_usb.click()
        assert win.setup_view.camera_table.rowCount() >= 1
        win.setup_view.camera_table.item(0, 0).setText("front usb")
        win.setup_view.camera_table.item(0, 1).setText("cam-front-id")
        win.setup_view.camera_table.item(0, 2).setText("123456")
        win.setup_view.save_btn.click()
        qtbot.waitUntil(
            lambda: not win.setup_view._busy and "Setup saved" in win.statusBar().currentMessage(), timeout=10000
        )
        saved = load_config(Path(app.data_dir) / "config.yaml")
        assert saved.source_setup.source == "usb" and saved.source_setup.configured
        assert saved.source_setup.usb_cameras[0].name == "front usb"
        assert saved.source_setup.usb_cameras[0].camera_id == "cam-front-id"
        assert win.shell.currentWidget() is win.workspace
    finally:
        win.close()


def test_pov_multimodal_payload_has_only_composited_images_not_masks(sim_app):
    from zion_agent.llm.providers import MockLLMProvider

    app = sim_app
    app.llm.set_provider(MockLLMProvider([], model="vision-model"))
    sid = app.testing.create_session("vision payload cleanup").session_id
    app.testing.execute_tool(sid, "get_image", {"camera": "overhead", "width": 160, "height": 120})
    loc = app.testing.execute_tool(sid, "localize_object", {"camera": "overhead", "prompts": ["red cube"]})
    assert loc["ok"]
    app.testing.execute_tool(sid, "get_segmentation_overlay", {})
    rec = app.testing.get_session_record(sid)
    attached = [im for m in rec["messages"] for im in (m.get("images") or [])]
    assert attached, "vision-capable provider should receive composited/camera images"
    for im in attached:
        kind = str(im.get("kind") or "").lower()
        path = str(im.get("path") or "").replace("\\", "/").lower()
        assert kind not in ("mask", "binary_mask", "mask_png", "standalone_mask")
        assert "/perception/masks/" not in path and not path.endswith("_mask.png")
    # The localize_object tool message JSON itself must also only reference the overlay.
    loc_trace = next(t for t in rec["tool_calls"] if t["name"] == "localize_object")
    refs = (loc_trace["result"]["data"] or {}).get("llm_images") or []
    assert len(refs) == 1 and refs[0]["kind"] == "segmentation_overlay"


def test_opencode_api_simulation_endpoint_shares_viewer_instance(sim_app):
    import requests

    app = sim_app
    st = app.testing.start_api(host="127.0.0.1", port=0)
    base = st["base_url"]
    try:
        r = requests.get(f"{base}/simulation", timeout=5).json()
        assert r["ok"] and r["simulation"]["single_instance"] is True
        assert r["simulation"]["generation"] == app.simulation_snapshot()["generation"]
        assert r["simulation"]["scene"] == app.engine.scene
        assert r["viewer_sync"]["single_instance"] is True
        # OpenCode can still drive the same simulation through a POV session/tool call.
        sid = requests.post(f"{base}/sessions", json={"objective": "Read simulation"}, timeout=5).json()["session_id"]
        tool = requests.post(
            f"{base}/sessions/{sid}/tools/execute", json={"name": "get_robot_state", "arguments": {}}, timeout=10
        ).json()
        assert tool["ok"] and tool["tool_result"]["ok"]
        assert tool["tool_result"]["data"]["robot_id"] == "arm:main"
        reset = requests.post(f"{base}/environment/reset", timeout=10).json()
        assert reset["ok"] and reset["method"] == "simulation_reset"
        assert app.simulation_generation > r["simulation"]["generation"]
    finally:
        app.testing.stop_api()


def test_apply_source_setup_two_usb_robots_distinct_ids_ports_and_per_robot_cameras(sim_app, monkeypatch):
    from test_cameras import make_fake_rs
    from test_rebot_adapter import FakeController, FakeMode
    from zion_agent.config import RobotSlotConfig, load_config
    from zion_agent.robots.rebot_b601 import ReBotB601RSAdapter

    monkeypatch.setattr(ReBotB601RSAdapter, "_resolve_driver", lambda self: (FakeController, FakeMode))
    app = sim_app
    app._rs_module = make_fake_rs()
    for arm, port, device in (("left", "can0", "usb-can-0"), ("right", "can1", "usb-can-1")):
        app.calibrations.store.save(RobotSlotConfig(arm_id=arm, port=port, device_id=device), "zero_pose")
    FakeController.instances.clear()
    res = app.apply_source_setup(
        "usb",
        usb_robots=[
            {"arm_id": "left", "name": "Left bench arm", "port": "can0", "device_id": "usb-can-0"},
            {"arm_id": "right", "name": "Right bench arm", "port": "can1", "device_id": "usb-can-1"},
        ],
        usb_cameras=[
            {"name": "left overhead", "camera_id": "cam_left", "serial": "123456", "depth": True, "robot_id": "left"},
            {"name": "right wrist", "camera_id": "cam_right", "serial": "123456", "depth": False, "robot_id": "right"},
        ],
        save=True,
    )
    assert res["ok"], res
    assert len(res["robots"]) == 2
    assert res["robot"]["connected"] is True and res["robot"]["dual"] is True
    assert len(FakeController.instances) == 2
    assert sorted(c.channel for c in FakeController.instances) == ["can0", "can1"]
    saved = load_config(Path(app.data_dir) / "config.yaml")
    assert len(saved.hardware.usb_robots) == 2
    slots = {s.arm_id: s for s in saved.hardware.usb_robots}
    assert slots["left"].port == "can0" and slots["right"].port == "can1"
    assert slots["left"].camera_ids == ["cam_left"]
    assert slots["right"].camera_ids == ["cam_right"]
    assert slots["left"].device_id == "usb-can-0" and slots["right"].name == "Right bench arm"
    arms = {a["arm_id"]: a for a in app.list_arms()}
    assert set(arms) == {"left", "right"}
    assert arms["left"]["robot_id"] == "hardware://rebot_b601_rs?arm=left&port=can0"
    assert arms["right"]["robot_id"] == "hardware://rebot_b601_rs?arm=right&port=can1"
    assert app.robot_system is not None and app.robot_system.is_dual is True
    assert app.get_robot("left") is app.robots["left"]
    assert app.get_robot("right") is app.robots["right"]
    snap = app.simulation_snapshot()
    assert snap["robot_count"] == 2 and snap["dual"] is True and snap["connected"] is True
    assert snap["kind"] == "multi_hardware" and snap["source"] == "usb"
    assert {a["arm_id"] for a in snap["arms"]} == {"left", "right"}
    env = app.environment_snapshot()
    assert len(env["robots"]) == 2 and env["robot_system"]["robot_count"] == 2
    cams = {c["camera_id"]: c for c in app.cameras.list_cameras()}
    assert cams["cam_left"]["alias"] == "left overhead"
    assert cams["cam_left"]["robot_id"] == arms["left"]["robot_id"]
    assert cams["cam_right"]["alias"] == "right wrist"
    assert cams["cam_right"]["robot_id"] == arms["right"]["robot_id"]
    assert saved.cameras.overrides["cam_right"].depth is False
    assert [c["camera_id"] for c in app.cameras.cameras_for_robot("left")] == ["cam_left"]
    assert [c["camera_id"] for c in app.cameras.cameras_for_robot("right")] == ["cam_right"]
    # Per-arm tool selector resolves each arm through the production registry.
    st_l = app.call_tool("get_robot_state", {"robot": "left"})
    st_r = app.call_tool("get_robot_state", {"robot": "right"})
    assert st_l.ok and st_r.ok
    assert st_l.data["robot_id"] == arms["left"]["robot_id"]
    assert st_r.data["robot_id"] == arms["right"]["robot_id"]
    # Validation rejects duplicate IDs/ports and unknown camera assignment.
    dup_port = app.apply_source_setup(
        "usb", usb_robots=[{"arm_id": "a", "port": "can0"}, {"arm_id": "b", "port": "can0"}], save=False
    )
    assert dup_port["ok"] is False and "Duplicate robot port" in dup_port["error"]
    dup_id = app.apply_source_setup(
        "usb", usb_robots=[{"arm_id": "same", "port": "can0"}, {"arm_id": "same", "port": "can1"}], save=False
    )
    assert dup_id["ok"] is False and "Duplicate robot ID" in dup_id["error"]
    bad_cam = app.apply_source_setup(
        "usb",
        usb_robots=[{"arm_id": "left", "port": "can0"}],
        usb_cameras=[{"name": "x", "camera_id": "x", "robot_id": "ghost"}],
        save=False,
    )
    assert bad_cam["ok"] is False and "unknown robot" in bad_cam["error"]


def test_source_setup_ui_two_robots_and_main_tabs_states(make_config, qtbot, monkeypatch):
    from PyQt6.QtWidgets import QApplication

    from test_cameras import make_fake_rs
    from test_rebot_adapter import FakeController, FakeMode
    from zion_agent.app import HarnessApp
    from zion_agent.config import RobotSlotConfig, load_config
    from zion_agent.robots.rebot_b601 import ReBotB601RSAdapter
    from zion_agent.ui.main_window import MainWindow
    from zion_agent.ui.theme import STYLESHEET

    monkeypatch.setattr(ReBotB601RSAdapter, "_resolve_driver", lambda self: (FakeController, FakeMode))
    cfg = make_config()
    cfg.perception.provider = "mock"
    cfg.vla.backend = "none"
    app = HarnessApp(cfg)
    app.start()
    app._rs_module = make_fake_rs()
    FakeController.instances.clear()
    for arm, port in (("left", "can0"), ("right", "can1")):
        app.calibrations.store.save(RobotSlotConfig(arm_id=arm, port=port), "zero_pose")
    QApplication.instance().setStyleSheet(STYLESHEET)
    win = MainWindow(app, start_in_setup=True)
    win.show()
    try:
        assert win.shell.currentWidget() is win.workspace and win.setup_panel.isVisible()
        win.setup_view.choice_usb.click()
        win.setup_view.set_robot_count(2)
        robots = win.setup_view.robot_rows()
        assert [r["arm_id"] for r in robots] == ["left", "right"]
        assert [r["port"] for r in robots] == ["can0", "can1"]
        # Edit robot IDs/ports and per-robot camera names/IDs.
        win.setup_view.robot_table.item(0, 0).setText("left")
        win.setup_view.robot_table.item(0, 2).setText("can0")
        win.setup_view.robot_table.item(1, 0).setText("right")
        win.setup_view.robot_table.item(1, 2).setText("can1")
        # Default camera rows exist for both robots; update first camera of each.
        cam_rows = win.setup_view.camera_rows()
        by_arm = {r["arm_id"] for r in cam_rows}
        assert by_arm == {"left", "right"}
        win.setup_view.camera_table.item(0, 0).setText("left overhead")
        win.setup_view.camera_table.item(0, 1).setText("cam_left_overhead")
        # Save Setup persists 2 robots + per-robot cameras; workspace stays visible.
        win.setup_view.save_btn.click()
        qtbot.waitUntil(
            lambda: not win.setup_view._busy and "Setup saved" in win.statusBar().currentMessage(), timeout=12000
        )
        saved = load_config(Path(app.data_dir) / "config.yaml")
        assert win.shell.currentWidget() is win.workspace
        assert [s.arm_id for s in saved.hardware.usb_robots] == ["left", "right"]
        assert [s.port for s in saved.hardware.usb_robots] == ["can0", "can1"]
        assert len(saved.hardware.usb_robots[0].camera_ids) >= 1
        assert len(saved.hardware.usb_robots[1].camera_ids) >= 1
        assert saved.source_setup.source == "usb"
        assert saved.source_setup.usb_cameras[0].name == "left overhead"
        assert "2 robots" in win.connection_pill.text() or "2 robots" in win.connection_pill.toolTip()
        # Environment normal UI exposes both arms and per-robot cameras.
        win.select_page("Environment")
        qtbot.waitUntil(lambda: win.environment_view.arm_combo.count() == 2, timeout=4000)
        assert win.environment_view.arm_combo.isVisible()
        assert not win.environment_view.arm_combo_label.isHidden()
        ev = win.environment_view
        ev.arm_combo.setCurrentIndex(ev.arm_combo.findData("right"))
        qtbot.waitUntil(lambda: "right" in ev.robot_title.text() or "right" in ev.robot_status.text(), timeout=3000)
        cam_labels = [ev.camera_combo.itemText(i) for i in range(ev.camera_combo.count())]
        assert any("left" in t.lower() for t in cam_labels) and any("right" in t.lower() for t in cam_labels)
        # Live Sim state/feeds support two physical robots without an observer engine.
        win.select_page("Live Sim")
        qtbot.waitUntil(lambda: win.live_view.pov_camera_combo.count() >= 2, timeout=4000)
        win.live_view._feed_tick()
        qtbot.waitUntil(lambda: "robot" in win.live_view.sim_status_pill.text().lower(), timeout=3000)
        assert "left" in win.live_view.scene_label.text() or "left" in win.live_view.sim_status_pill.text()
    finally:
        win.close()
