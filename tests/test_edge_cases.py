"""Regression tests for documented camera, depth, perception and new-robot edge cases."""

from __future__ import annotations

import numpy as np
import pytest

from zion_agent.cameras.base import CameraError
from zion_agent.cameras.manager import CameraManager
from zion_agent.tools import Services, ToolContext, ToolRegistry, register_builtin_tools


def test_camera_missing_disabled_and_depth_edge_cases(sim_app):
    app = sim_app
    # Normal simulation cameras advertise depth support and effective depth.
    listing = app.call_tool("get_camera_list", {}, origin="edge")
    assert listing.ok and listing.data["count"] >= 2
    overhead = next(c for c in listing.data["cameras"] if c["alias"] == "overhead")
    assert overhead["supports_depth"] is True and overhead["depth_enabled"] is True

    # Missing named camera: structured unknown_camera with available names on all camera tools.
    for tool, args in [
        ("get_image", {"camera": "missing_cam"}),
        ("get_depth_map", {"camera": "missing_cam"}),
        ("get_camera_intrinsics", {"camera": "missing_cam"}),
        ("localize_object", {"camera": "missing_cam", "prompts": "red cube"}),
    ]:
        r = app.call_tool(tool, args, origin="edge")
        assert not r.ok and r.error["code"] == "unknown_camera", (tool, r.error)
        assert "available" in r.error.get("details", {})

    # Depth disabled on a camera whose place is known: no depth map, and positions are marked as estimates.
    app.cameras.set_override("overhead", depth=False)
    listing = app.call_tool("get_camera_list", {}, origin="edge")
    overhead = next(c for c in listing.data["cameras"] if c["alias"] == "overhead")
    assert overhead["depth_enabled"] is False and overhead["supports_depth"] is True
    intr = app.call_tool("get_camera_intrinsics", {"camera": "overhead"}, origin="edge")
    assert intr.ok and intr.data["depth_enabled"] is False and intr.data["depth_supported"] is True

    img = app.call_tool("get_image", {"camera": "overhead"}, origin="edge")
    assert img.ok and img.data["width"] > 0
    dep = app.call_tool("get_depth_map", {"camera": "overhead"}, origin="edge")
    assert not dep.ok and dep.error["code"] == "unsupported"
    probe = app.call_tool("probe_geometry", {"camera": "overhead", "u": 80, "v": 60}, origin="edge")
    assert probe.ok and probe.data["estimated"] and "depth_m" not in probe.data

    loc = app.call_tool("localize_object", {"camera": "overhead", "prompts": "red cube"}, origin="edge")
    assert loc.ok and loc.data["instance_count"] >= 1
    assert loc.data["depth_available"] is False
    assert "no depth" in loc.data["spatial_note"]
    spatial = [inst["spatial"] for inst in loc.data["instances"]]
    assert all(not s["valid"] or (s["estimated"] and s["position_error_m"]) for s in spatial)
    assert loc.data["overlay_path"]

    # Disabled camera is a distinct structured error.
    app.cameras.set_override("overhead", enabled=False)
    r = app.call_tool("get_image", {"camera": "overhead"}, origin="edge")
    assert not r.ok and r.error["code"] == "disabled"

    # Partial multi-view failure reports per-view errors without crashing.
    app.cameras.set_override("overhead", enabled=True, depth=True)
    mv = app.call_tool("inspect_multiview", {"cameras": ["overhead", "missing_cam"]}, origin="edge")
    assert mv.ok and mv.data["ok"] is False
    by_cam = {v["camera"]: v for v in mv.data["views"]}
    assert "image" in by_cam["overhead"]
    assert by_cam["missing_cam"]["image_error"]["code"] == "unknown_camera"


def test_no_cameras_manager_and_tools(make_config, tmp_path):
    cfg = make_config()
    cm = CameraManager(cfg)
    assert cm.list_cameras() == []
    with pytest.raises(CameraError) as exc:
        cm.capture("overhead")
    assert exc.value.code == "unknown_camera" and "No cameras are available" in exc.value.message

    reg = register_builtin_tools(ToolRegistry())
    ctx = ToolContext(Services(cameras=cm, config=cfg, data_dir=str(tmp_path)))
    listing = reg.execute("get_camera_list", {}, ctx)
    assert listing.ok and listing.data["count"] == 0
    img = reg.execute("get_image", {"camera": "overhead"}, ctx)
    assert not img.ok and img.error["code"] == "unknown_camera"
    mv = reg.execute("inspect_multiview", {}, ctx)
    assert not mv.ok and mv.error["code"] == "cameras_unavailable"


def test_perception_disabled_is_explicit_no_silent_fallback(sim_app):
    app = sim_app
    app.perception.set_provider("none")
    r = app.call_tool("localize_object", {"camera": "overhead", "prompts": "red cube"}, origin="edge")
    assert not r.ok and r.error["code"] == "unavailable"
    assert "disabled" in r.error["message"].lower()


def test_no_gripper_menagerie_robot_and_new_model_contracts(make_config, tmp_path):
    from zion_agent.app import HarnessApp
    from zion_agent.sim.models import get_robot_model

    # Unknown model fails explicitly instead of silently substituting another robot.
    with pytest.raises(KeyError):
        get_robot_model("not_a_real_robot")

    cfg = make_config(robot="sim://dynamixel_2r/reach")
    cfg.storage.data_dir = str(tmp_path / "dyn")
    cfg.storage.config_file = str(tmp_path / "dyn" / "config.yaml")
    cfg.sim.render_width = 160
    cfg.sim.render_height = 120
    cfg.perception.provider = "fallback"
    app = HarnessApp(cfg)
    app.start()
    try:
        caps = app.call_tool("get_robot_capabilities", {}, origin="edge")
        assert caps.ok
        cap = caps.data["capabilities"]
        assert cap["gripper_type"] == "none" and cap["arm_dof"] == 2
        assert "gripper" not in cap["control_modes"]
        # Robot without a gripper gets a synthesized wrist camera and honest gripper errors.
        cams = app.call_tool("get_camera_list", {}, origin="edge")
        assert {c["alias"] for c in cams.data["cameras"]} >= {"overhead", "wrist"}
        img = app.call_tool("get_image", {"camera": "wrist"}, origin="edge")
        assert img.ok
        for tool, args in [
            ("set_gripper", {"open_percent": 50.0}),
            ("open_gripper", {}),
            ("close_gripper", {}),
            ("grasp_object", {"target_force_n": 1.0}),
        ]:
            r = app.call_tool(tool, args, origin="edge")
            assert not r.ok and r.error["code"] == "unsupported", (tool, r.error)
        bad = app.call_tool("set_simulation_robot", {"robot_model": "not_a_real_robot"}, origin="edge")
        assert not bad.ok and bad.error["code"] == "invalid_arguments"
    finally:
        app.shutdown()


def test_rl_env_camera_and_depth_combinations():
    from zion_agent.rl import make_env

    for include_camera, include_depth, expect_rgb, expect_depth in [
        (False, False, False, False),
        (True, False, True, False),
        (True, True, True, True),
        # include_depth only applies when include_camera is enabled.
        (False, True, False, False),
    ]:
        env = make_env(
            "reach",
            "rebot_b601_rs",
            include_camera=include_camera,
            include_depth=include_depth,
            width=64,
            height=48,
            max_episode_steps=2,
        )
        try:
            obs, _ = env.reset(seed=0)
            has_rgb = any(k.startswith("camera_") for k in obs)
            has_depth = any(k.startswith("depth_") for k in obs)
            assert has_rgb is expect_rgb and has_depth is expect_depth
        finally:
            env.close()


def test_spatial_without_camera_pose_has_only_camera_frame():
    from zion_agent.perception.base import SegmentationInstance, rle_encode
    from zion_agent.perception.spatial import compute_spatial

    mask = np.zeros((16, 16), dtype=bool)
    mask[5:10, 6:10] = True
    inst = SegmentationInstance(
        id=0,
        label="cube",
        score=0.9,
        bbox_xyxy=[6, 5, 10, 10],
        area_px=int(mask.sum()),
        centroid_px=[8.0, 7.5],
        mask_rle=rle_encode(mask),
    )
    depth = np.full((16, 16), 0.5, dtype=np.float32)
    intr = {"width": 16, "height": 16, "fx": 20.0, "fy": 20.0, "cx": 8.0, "cy": 8.0}
    compute_spatial([inst], depth, intr, camera_pose=None)
    assert inst.spatial["valid"] is True
    assert "centroid_camera_m" in inst.spatial
    assert "centroid_world_m" not in inst.spatial
    assert "grasp_point_world_m" not in inst.spatial
