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
        },
        most=4,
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


def test_robots_and_cameras_are_set_up_in_the_window(make_config, qtbot, monkeypatch):
    from test_cameras import make_fake_rs
    from test_rebot_adapter import FakeController, FakeMode
    from zion_agent.app import HarnessApp
    from zion_agent.config import RobotSlotConfig, load_config
    from zion_agent.robots.rebot_b601 import ReBotB601RSAdapter
    from zion_agent.ui.main_window import MainWindow

    monkeypatch.setattr(ReBotB601RSAdapter, "_resolve_driver", lambda self: (FakeController, FakeMode))
    cfg = make_config()
    cfg.perception.provider = "mock"
    cfg.vla.backend = "none"
    app = HarnessApp(cfg)
    app.start()
    app._rs_module = make_fake_rs()
    FakeController.instances.clear()
    win = MainWindow(app, start_in_setup=True)
    win.show()
    try:
        robots, cameras = win.robots_view, win.cameras_view
        assert win.stack.currentWidget() is robots
        arms = [
            RobotSlotConfig(arm_id=a, port=p, kind="rebot_b601_rs").to_dict()
            for a, p in (("left", "can0"), ("right", "can1"))
        ]
        robots.use_real.setChecked(True)
        robots._save(arms, "right")
        qtbot.waitUntil(lambda: robots.arm == "right" and robots.real_arms.count() == 2, timeout=12000)
        assert not FakeController.instances  # saving connects nothing
        assert robots.tabs.tabText(robots.tabs.currentIndex()) == "Calibration"
        for slot in app.config.hardware.usb_robots:
            app.calibrations.store.save(slot, "zero_pose")
        robots.refresh()
        robots.connect_robots()
        qtbot.waitUntil(lambda: win.connection_pill.text() == "2 robots connected", timeout=12000)

        win.select_page("Cameras")
        cameras.search()
        qtbot.waitUntil(lambda: bool(cameras._found), timeout=20000)
        left = next(iter(cameras._found.values()))
        cameras.add(left)
        cameras.name.setText("left overhead")
        cameras.save()
        qtbot.waitUntil(lambda: cameras.title.text() == "left overhead", timeout=12000)
        cameras.add({"type": "realsense", "camera_id": "spare", "serial": "000"})
        cameras.name.setText("right wrist")
        cameras.robot.setCurrentIndex(1)
        cameras.save()
        qtbot.waitUntil(lambda: cameras.title.text() == "right wrist", timeout=12000)
        assert len(app.robots) == 2 and all(r.is_connected for r in app.robots.values())  # still connected
        saved = load_config(Path(app.data_dir) / "config.yaml")
        assert [(s.arm_id, s.port, s.camera_ids) for s in saved.hardware.usb_robots] == [
            ("left", "can0", [left["camera_id"]]),
            ("right", "can1", ["spare"]),
        ]
        assert [c.name for c in saved.source_setup.usb_cameras] == ["left overhead", "right wrist"]
        # Without a simulation the main screen shows a camera of the robots in the middle.
        win.select_page("Operate")
        view = win.operate_view
        qtbot.waitUntil(lambda: len(view.wall.tiles) == 2 and view.shown[0] == "camera", timeout=4000)
        assert view.wall.arm_filter.count() == 3  # all robots, left, right
        assert not view.agent.may_move.isChecked()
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
        assert tool["tool_result"]["data"]["robot_id"] == "rebot_b601_rs"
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
