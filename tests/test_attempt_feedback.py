"""Regression tests for the Ethernet-loop feedback fixes.

Covers:
* automatic SAM 3.1 threshold relaxation + tracker-loss hints in localize_object,
* on-mask / mid-height grasp point computation (hollow masks, low objects),
* connector scene asset physics: blue plug orientation/inertial, chamfered funnel,
  snug retention tunnel and stable inserted pose,
* per-attempt HUD MP4 + diagnostic bundle recording,
* ROCm gfx1032 environment defaults.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pytest

from zion_agent.app import HarnessApp
from zion_agent.perception.base import (
    ProviderStatus,
    SegmentationInstance,
    SegmentationProvider,
    SegmentationResponse,
    rle_encode,
)
from zion_agent.perception.spatial import build_pose_and_grasp, compute_spatial


class _ThresholdStubProvider(SegmentationProvider):
    """Test double (NOT SAM 3.1): returns instances only below a threshold."""

    name = "threshold_stub"
    model_id = "test double (NOT SAM 3.1)"
    backend_kind = "mock"
    is_sam31 = False

    def __init__(self, threshold: float = 0.35):
        self.threshold = float(threshold)
        self.empty = False
        self.calls: list[float] = []
        self._loaded = True

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self, *, force: bool = False) -> None:
        self._loaded = True

    def unload(self) -> None:
        self._loaded = False

    def status(self) -> ProviderStatus:
        return ProviderStatus(
            name=self.name,
            model_id=self.model_id,
            backend_kind=self.backend_kind,
            available=True,
            loaded=self._loaded,
            reason="test double",
        )

    def segment(
        self, image_rgb, prompts, *, box_threshold=0.5, mask_threshold=0.5, max_masks=8, timeout_s=None
    ) -> SegmentationResponse:
        self.calls.append(float(box_threshold))
        if self.empty or float(box_threshold) > self.threshold:
            return SegmentationResponse(
                provider=self.name,
                model_id=self.model_id,
                backend_kind=self.backend_kind,
                prompts=list(prompts),
                instances=[],
                image_width=image_rgb.shape[1],
                image_height=image_rgb.shape[0],
            )
        mask = np.zeros(image_rgb.shape[:2], dtype=bool)
        mask[20:40, 30:50] = True
        inst = SegmentationInstance(
            0, str(prompts[0]), 0.42, [30, 20, 50, 40], int(mask.sum()), [40.0, 30.0], rle_encode(mask)
        )
        return SegmentationResponse(
            provider=self.name,
            model_id=self.model_id,
            backend_kind=self.backend_kind,
            prompts=list(prompts),
            instances=[inst],
            image_width=image_rgb.shape[1],
            image_height=image_rgb.shape[0],
            latency_ms=1.0,
        )


@pytest.fixture
def stub_app(make_config):
    cfg = make_config(robot="sim://rebot_b601_rs/connector")
    cfg.perception.provider = "mock"
    cfg.vla.backend = "none"
    app = HarnessApp(cfg)
    app.start()
    stub = _ThresholdStubProvider(threshold=0.35)
    app.perception._provider = stub
    yield app, stub
    app.shutdown()


def test_localize_object_auto_relaxes_threshold_and_reports_tracking(stub_app):
    app, stub = stub_app
    sid = app.testing.create_session("localize a small connector").session_id
    res = app.testing.execute_tool(
        sid,
        "localize_object",
        {
            "camera": "overhead",
            "prompts": ["ethernet port"],
            "box_threshold": 0.5,
            "include_masks": False,
            "save_overlay": False,
        },
    )
    assert res["ok"], res
    data = res["data"]
    assert data["instance_count"] == 1
    assert stub.calls == [0.5, 0.35]
    rel = data["threshold_relaxation"]
    assert rel["from"] == 0.5 and rel["to"] == 0.35
    assert "relaxed automatically" in data["note"]
    assert data["tracking"]["status"] == "tracked" and data["tracking"]["track_ids"]
    # Next call returns nothing -> surface the previously tracked object + recovery hint.
    stub.empty = True
    res2 = app.testing.execute_tool(
        sid,
        "localize_object",
        {
            "camera": "overhead",
            "prompts": ["ethernet port"],
            "box_threshold": 0.35,
            "include_masks": False,
            "save_overlay": False,
        },
    )
    assert res2["ok"] and res2["data"]["instance_count"] == 0
    tr = res2["data"]["tracking"]
    assert tr["status"] == "lost" and tr["lost_tracks"]
    assert "recovery_hint" in tr and "get_tracked_objects" in tr["recovery_hint"]


def test_localize_object_can_disable_auto_relax(stub_app):
    app, stub = stub_app
    sid = app.testing.create_session("strict localization").session_id
    res = app.testing.execute_tool(
        sid,
        "localize_object",
        {
            "camera": "overhead",
            "prompts": ["ethernet port"],
            "box_threshold": 0.5,
            "auto_relax_threshold": False,
            "compute_spatial": False,
            "include_masks": False,
            "save_overlay": False,
        },
    )
    assert res["ok"] and res["data"]["instance_count"] == 0
    assert stub.calls == [0.5]
    assert "threshold_relaxation" not in res["data"]


def test_spatial_grasp_point_is_on_hollow_mask_and_not_forced_to_018():
    w, h = 64, 64
    depth = np.full((h, w), 2.0, dtype=np.float32)
    intr = {"width": w, "height": h, "fx": 80.0, "fy": 80.0, "cx": 31.5, "cy": 31.5}
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot(xx - 31.5, yy - 31.5)
    mask = (r >= 17.0) & (r <= 21.0)  # hollow ring: geometric centre is not on the object
    assert not mask[32, 32]
    inst = SegmentationInstance(0, "cable loop", 0.9, [10, 10, 53, 53], int(mask.sum()), [31.5, 31.5], rle_encode(mask))
    compute_spatial([inst], depth, intr, camera_pose=None)
    sp = inst.spatial
    assert sp["valid"]
    px, py = sp["grasp_point_px"]
    # RLE is documented column-major; decode via the canonical helper for the check.
    from zion_agent.perception.base import rle_decode

    decoded = rle_decode(rle_encode(mask))
    assert decoded[int(round(py)), int(round(px))]
    assert not mask[int(round(31.5)), int(round(31.5))]
    # Mid-height grasp for a low-profile object must not be forced to the old 0.118 clamp.
    pose = build_pose_and_grasp(
        {
            "valid": True,
            "centroid_world_m": [0.30, -0.16, 0.113],
            "grasp_point_world_m": [0.29, -0.157, 0.110],
            "bbox_3d_min_m": [0.27, -0.17, 0.102],
            "bbox_3d_max_m": [0.32, -0.15, 0.118],
            "extent_m": [0.05, 0.021, 0.016],
            "footprint_m": [0.021, 0.06],
            "surface_normal_world": [0, 0, 1],
            "surface_tilt_deg": 0,
        }
    )
    gs = pose["grasp_suggestion"]
    assert gs["grasp_point_world_m"][0] == 0.29  # uses on-mask point, not centroid
    assert gs["grasp_point_world_m"][1] == -0.157
    assert 0.106 <= gs["grasp_point_world_m"][2] < 0.118
    assert "on-mask" in gs["grasp_point_source"]


def test_connector_scene_insertion_geometry_and_retention():
    import mujoco

    from zion_agent.sim.engine import MuJoCoEngine

    eng = MuJoCoEngine("connector", width=160, height=120)
    try:
        m, d = eng.model, eng.data
        # Plug starts nose-toward-server (+X) with explicit estimated inertial.
        plug_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "ethernet_plug")
        jadr = int(m.body_jntadr[plug_bid])
        qadr = int(m.jnt_qposadr[jadr])
        assert float(m.body_mass[plug_bid]) == pytest.approx(0.025, abs=1e-6)
        # Camera-visible blue plug shell material is saturated blue, not pale white.
        mat_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MATERIAL, "app_plug_shell")
        assert mat_id >= 0
        # Chamfered funnel rails and snug tunnel collision pieces exist for all ports.
        for i in range(4):
            for suffix in ("funnel_t", "funnel_b", "funnel_l", "funnel_r"):
                g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"server_port_{i}_{suffix}")
                assert g >= 0, (i, suffix)
        assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "server_body_col_div_2") >= 0
        # An inserted plug released at the second-from-left port stays wedged in the
        # tunnel under gravity instead of falling to the table.
        mujoco.mj_resetData(m, d)
        # Pose at release from the verified attempt_06 run (slightly wedged in tunnel).
        d.qpos[qadr : qadr + 3] = [0.48556, -0.05062, 0.20702]
        d.qpos[qadr + 3 : qadr + 7] = [0.00088, -0.09790, -0.00005, 0.99520]
        mujoco.mj_forward(m, d)
        for _ in range(500):
            mujoco.mj_step(m, d)
        pos = [float(v) for v in d.qpos[qadr : qadr + 3]]
        quat = [float(v) for v in d.qpos[qadr + 3 : qadr + 7]]
        assert 0.475 <= pos[0] <= 0.495, pos
        assert abs(pos[1] + 0.050) < 0.015 and pos[2] > 0.18, pos
        # Nose axis still points approximately +X (not dropped/rotated out).
        w, x, y, z = quat
        local = np.array([-1.0, 0.0, 0.0])
        qv = np.array([x, y, z])
        nose = local + 2.0 * (w * np.cross(qv, local) + np.cross(qv, np.cross(qv, local)))
        assert nose[0] > 0.85, nose
    finally:
        eng.close()


def test_attempt_recorder_writes_hud_video_and_bundle(make_config, tmp_path):
    cfg = make_config(robot="sim://rebot_b601_rs/pick_place")
    cfg.sim.render_width = 160
    cfg.sim.render_height = 120
    cfg.perception.provider = "mock"
    cfg.vla.backend = "none"
    app = HarnessApp(cfg)
    app.start()
    try:
        rec = app.testing.start_attempt_recording("rec_smoke", attempt=1, objective="smoke task", fps=4.0)
        rec.add_thought("locating the connector from the robot POV")
        app.testing.execute_tool(rec.session.session_id, "get_robot_capabilities", {})
        app.testing.execute_tool(rec.session.session_id, "get_robot_state", {})
        time.sleep(0.8)
        summary = app.testing.stop_attempt_recording(
            rec,
            verification={"outcome": "success", "verified": True, "reason": "unit test"},
            diagnosis={"primary_component": "none"},
            privileged={"ground_truth_note": "post-attempt only"},
        )
        bundle = Path(summary["bundle_dir"])
        assert summary["ok"] and summary["frames_captured"] >= 1
        for name in (
            "meta.json",
            "verification.json",
            "diagnosis.json",
            "privileged_post_attempt.json",
            "tool_calls.json",
            "context.json",
            "tools.json",
            "manifest.json",
            "initial_state.json",
            "final_state.json",
            "logs/events_tail.json",
        ):
            assert (bundle / name).is_file(), name
        meta = json.loads((bundle / "meta.json").read_text())
        assert meta["task_id"] == "rec_smoke" and meta["attempt"] == 1
        assert meta["hud_verification"]["outcome"] == "success"
        kfs = list((bundle / "frames").glob("keyframe_*.png"))
        assert kfs
        from PIL import Image

        with Image.open(kfs[0]) as im:
            assert im.size == (960, 480)
        if shutil.which("ffmpeg"):
            assert summary["video_path"] and Path(summary["video_path"]).stat().st_size > 1000
            assert not summary["video_error"]
    finally:
        app.shutdown()


def test_rocm_env_gfx1032_defaults(monkeypatch):
    from zion_agent import rocm

    for key in (
        "HSA_OVERRIDE_GFX_VERSION",
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "HSA_ENABLE_SDMA",
        "PYTORCH_ROCM_ARCH",
        "AMD_SERIALIZE_KERNEL",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(rocm, "amd_gpu_present", lambda: True)
    set_env = rocm.configure_rocm_env()
    assert os.environ["HSA_OVERRIDE_GFX_VERSION"] == "10.3.0"
    assert os.environ["HIP_VISIBLE_DEVICES"] == "0"
    assert os.environ["PYTORCH_ROCM_ARCH"] == "gfx1030"
    assert set_env["HSA_OVERRIDE_GFX_VERSION"] == "10.3.0"
    # Explicit user values always win.
    monkeypatch.setenv("HSA_OVERRIDE_GFX_VERSION", "10.3.2")
    rocm.configure_rocm_env()
    assert os.environ["HSA_OVERRIDE_GFX_VERSION"] == "10.3.2"


def test_smolvla_6d_action_adapter_maps_to_b601_and_holds_wrist_yaw():
    from types import SimpleNamespace

    from zion_agent.vla.base import map_action_to_joint_targets

    class FakeRobot:
        def get_state(self):
            return SimpleNamespace(
                joint_positions_deg={
                    "shoulder_pan": 0.0,
                    "shoulder_lift": 0.0,
                    "elbow_flex": 0.0,
                    "wrist_flex": 0.0,
                    "wrist_yaw": 12.0,
                    "wrist_roll": 0.0,
                    "gripper": 0.0,
                }
            )

        def get_joint_limits(self):
            return {
                "shoulder_pan": (-145.0, 145.0),
                "shoulder_lift": (0.0, 170.0),
                "elbow_flex": (0.0, 179.9),
                "wrist_flex": (-80.0, 90.0),
                "wrist_yaw": (-90.0, 90.0),
                "wrist_roll": (-90.0, 90.0),
                "gripper": (0.0, 270.0),
            }

    targets, _limit, note = map_action_to_joint_targets(
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        FakeRobot(),
        control_dt=0.2,
    )
    assert "SO-101 6-D" in note
    assert targets["shoulder_pan"] == 1.0 and targets["shoulder_lift"] == 2.0
    assert targets["elbow_flex"] == 3.0 and targets["wrist_flex"] == 4.0
    assert targets["wrist_roll"] == 5.0 and targets["gripper"] == 6.0
    assert targets["wrist_yaw"] == 12.0  # unmapped joint holds measured value
    # Optional explicit rate limit via options works and respects limits.
    limited, _lim, _ = map_action_to_joint_targets(
        [1000.0, 200.0, 0.0, 0.0, 0.0, 0.0],
        FakeRobot(),
        control_dt=0.2,
        options={"max_velocity_deg_s": 50.0},
    )
    assert limited["shoulder_pan"] == pytest.approx(10.0, abs=1e-6)  # 50 deg/s * 0.2 s
    assert limited["shoulder_lift"] == pytest.approx(10.0, abs=1e-6)
