"""Unit tests for multimodal observation inspection (actual data, no fabrication)."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from zion_agent.perception.base import rle_encode
from zion_agent.testing.observations import ObservationError, ObservationInspector


def _write_assets(tmp_path):
    rgb = np.zeros((40, 60, 3), dtype=np.uint8)
    rgb[:, :, 0] = 180
    rgb[15:30, 20:45, :] = (0, 220, 0)
    rgb_path = tmp_path / "source.jpg"
    Image.fromarray(rgb, mode="RGB").save(rgb_path, format="JPEG", quality=92)
    overlay = rgb.copy()
    overlay[5:12, 5:20] = (255, 0, 255)
    overlay_path = tmp_path / "overlay.jpg"
    Image.fromarray(overlay, mode="RGB").save(overlay_path, format="JPEG", quality=92)
    depth = np.full((40, 60), np.nan, dtype=np.float32)
    depth[:, :] = 0.5
    depth[15:30, 20:45] = 0.8
    depth[0, 0] = np.nan
    depth_path = tmp_path / "depth.npy"
    np.save(depth_path, depth)
    mask = np.zeros((40, 60), dtype=bool)
    mask[15:30, 20:45] = True
    intrinsics = {"width": 60, "height": 40, "fx": 50.0, "fy": 50.0, "cx": 30.0, "cy": 20.0}
    pose = {
        "position_m": [0.0, 0.0, 1.0],
        "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
        "frame_convention": "opengl_camera_to_world",
    }
    return rgb_path, overlay_path, depth_path, mask, intrinsics, pose


def test_inspector_preserves_exact_data_and_derives_labeled_assets(tmp_path):
    rgb_path, overlay_path, depth_path, mask, intrinsics, pose = _write_assets(tmp_path)
    inspector = ObservationInspector(tmp_path)
    result_data = {
        "camera": "overhead",
        "camera_name": "overhead",
        "provider": "test-double",
        "model_id": "NOT SAM",
        "backend_kind": "mock",
        "request_id": "req1",
        "source_image_path": str(rgb_path),
        "overlay_path": str(overlay_path),
        "spatial_available": True,
        "depth_available": True,
        "instances": [
            {
                "id": 0,
                "label": "green patch",
                "score": 0.93,
                "bbox_xyxy": [20.0, 15.0, 45.0, 30.0],
                "area_px": int(mask.sum()),
                "centroid_px": [32.0, 22.0],
                "mask_rle": rle_encode(mask),
                "spatial": {"valid": True, "median_depth_m": 0.8, "centroid_world_m": [0.03, 0.04, 0.2]},
            }
        ],
        "intrinsics": intrinsics,
        "camera_pose": pose,
        "llm_images": [{"path": str(overlay_path), "kind": "segmentation_overlay", "caption": "overlay"}],
    }
    rec = inspector.register(
        "sess1",
        {
            "observation_id": "obs1",
            "tool": "localize_object",
            "kind": "segmentation_overlay",
            "path": str(overlay_path),
            "caption": "overlay",
            "result_data": result_data,
            "arguments": {"prompts": ["green patch"]},
            "turn_index": 0,
        },
    )
    assert rec["observation_id"] == "obs1"
    got = inspector.get("obs1")
    # Exact tool result is kept untouched; no summary transformation.
    assert got["exact_tool_result_data"] == result_data
    assert got["masks"][0]["label"] == "green patch" and got["masks"][0]["score"] == 0.93
    assert got["masks"][0]["mask_rle"] == rle_encode(mask)
    assert got["original_image_path"] == str(rgb_path) and got["overlay_path"] == str(overlay_path)
    # Original/overlay assets are exact stored bytes.
    orig, media, meta = inspector.asset_bytes("obs1", "original")
    assert orig == rgb_path.read_bytes() and media == "image/jpeg"
    assert "exact" in meta["source"]
    ov, omedia, ometa = inspector.asset_bytes("obs1", "overlay")
    assert ov == overlay_path.read_bytes() and "exact" in ometa["source"]
    # Individual mask and combined composite are rendered from the exact RLE.
    mpng, mmedia, mmeta = inspector.asset_bytes("obs1", "mask", mask_index=0)
    assert mmedia == "image/png" and mpng[:8] == b"\x89PNG\r\n\x1a\n"
    assert mmeta["mask"]["label"] == "green patch" and "derived" in mmeta["source"]
    cpng, cmedia, cmeta = inspector.asset_bytes("obs1", "combined", selected_masks=[0])
    assert cmedia == "image/png" and cmeta["selected_masks"] == [0]
    assert "derived" in cmeta["source"]
    # Segmentation without saved depth map must not fabricate depth.
    assert got["depth"]["available"] is False
    assert "fabricated" in got["depth"]["reason"]
    with pytest.raises(ObservationError) as exc:
        inspector.asset_bytes("obs1", "depth")
    assert exc.value.code == "unavailable"
    pc = inspector.pointcloud("obs1")
    assert pc["available"] is False and "fabricated" in pc["reason"]

    # Register an actual depth map as shallow copy payload (exact saved array).
    rec_d = inspector.register(
        "sess1",
        {
            "observation_id": "obs_depth",
            "tool": "get_depth_map",
            "kind": "depth_map",
            "result_data": {
                "camera": "overhead",
                "npy_path": str(depth_path),
                "units": "metres",
                "stats": {"valid_fraction": 0.99, "min_m": 0.5, "max_m": 0.8, "median_m": 0.5},
                "intrinsics": intrinsics,
                "camera_pose": pose,
                "rgb_aligned": False,
                "frame_convention": "Z along optical axis",
            },
        },
    )
    d = inspector.get(rec_d["observation_id"])
    assert d["depth"]["available"] is True
    assert d["depth"]["units"] == "metres" and d["depth"]["scale"] == "metric_metres"
    assert d["depth"]["stats"]["valid_fraction"] == pytest.approx(2399 / 2400, rel=1e-3)
    assert d["depth"]["rgb_aligned"] is False
    prev, pmed, pmeta = inspector.asset_bytes(rec_d["observation_id"], "depth")
    assert pmed == "image/png" and prev[:8] == b"\x89PNG\r\n\x1a\n" and "derived" in pmeta["source"]
    raw_npy, nmed, nmeta = inspector.asset_bytes(rec_d["observation_id"], "depth_npy")
    assert raw_npy == depth_path.read_bytes() and "exact" in nmeta["source"]
    cloud = inspector.pointcloud(rec_d["observation_id"], max_points=100)
    assert cloud["available"] is True and cloud["derived"] is True and cloud["point_count"] <= 100
    assert "world" in cloud["frame"] and len(cloud["points"][0]) == 3

    # Timeline groups by camera and preserves time ordering.
    tl = inspector.timeline("sess1")
    assert tl["count"] == 2 and tl["cameras"] == ["overhead"]
    assert len(inspector.list(session_id="sess1")) == 2


def test_inspector_missing_assets_report_structured_errors(tmp_path):
    inspector = ObservationInspector(tmp_path)
    inspector.register(
        "s",
        {
            "observation_id": "o",
            "tool": "get_image",
            "kind": "camera_image",
            "result_data": {"camera": "overhead", "saved_path": str(tmp_path / "missing.jpg")},
        },
    )
    with pytest.raises(ObservationError) as exc:
        inspector.asset_bytes("o", "original")
    assert exc.value.code == "unavailable"
    with pytest.raises(ObservationError) as exc2:
        inspector.asset_bytes("o", "mask", mask_index=0)
    assert exc2.value.code == "not_found"
    with pytest.raises(ObservationError) as exc3:
        inspector.get("nope")
    assert exc3.value.code == "not_found"
    assert inspector.pointcloud("o")["available"] is False


def test_inspector_rebuilds_from_exported_session_record(tmp_path):
    rgb_path, overlay_path, depth_path, mask, intrinsics, pose = _write_assets(tmp_path)
    record = {
        "session_id": "recorded",
        "messages": [],
        "tool_calls": [
            {
                "id": "call1",
                "name": "localize_object",
                "turn_index": 0,
                "arguments": {"prompts": ["green patch"]},
                "result": {
                    "ok": True,
                    "data": {
                        "camera": "overhead",
                        "source_image_path": str(rgb_path),
                        "overlay_path": str(overlay_path),
                        "instances": [{"id": 0, "label": "green patch", "score": 0.9, "mask_rle": rle_encode(mask)}],
                        "llm_images": [{"path": str(overlay_path), "kind": "segmentation_overlay", "caption": "ov"}],
                    },
                },
            }
        ],
    }
    inspector = ObservationInspector(tmp_path)
    records = inspector.register_from_session(record)
    assert len(records) == 1
    rec = inspector.get(records[0]["observation_id"])
    assert rec["masks"][0]["label"] == "green patch"
    assert rec["original_image_path"] == str(rgb_path)
