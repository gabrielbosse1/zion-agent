"""Perception tests: RLE, spatial reasoning, providers, remote protocol, manager, server handler."""

from __future__ import annotations

import base64
import importlib.util
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from zion_agent.perception.base import (
    PerceptionError,
    SegmentationInstance,
    SegmentationProvider,
    rle_area,
    rle_decode,
    rle_encode,
)
from zion_agent.perception.fallback import FallbackColorSegmenter
from zion_agent.perception.manager import PerceptionManager
from zion_agent.perception.mock import MockSegmentationProvider, UnavailableSegmentationProvider
from zion_agent.perception.overlay import depth_to_preview, render_overlay, results_table_rows
from zion_agent.perception.remote import RemoteSegmentationProvider
from zion_agent.perception.sam31 import LocalSam31ServerProvider, Sam31LocalProvider, resolve_python_for_ai
from zion_agent.perception.spatial import (
    compute_spatial,
    point_camera_to_world,
    world_to_camera_pixel,
)
from zion_agent.resources import MemoryMonitor

# --------------------------------------------------------------------------- #
# RLE
# --------------------------------------------------------------------------- #


def test_rle_roundtrip_various_masks():
    rng = np.random.default_rng(0)
    for shape in [(1, 1), (5, 7), (20, 13)]:
        for _ in range(5):
            mask = rng.random(shape) > 0.6
            rle = rle_encode(mask)
            dec = rle_decode(rle)
            assert dec.shape == shape and np.array_equal(dec, mask)
            assert rle_area(rle) == int(mask.sum())
    assert rle_encode(np.zeros((2, 3), dtype=bool)) == {"size": [2, 3], "counts": [6]}
    assert rle_decode({"size": [1, 3], "counts": [1, 1, 1]})[0].tolist() == [False, True, False]
    # First pixel foreground: leading zero-length run is prepended.
    assert rle_encode(np.array([[True, True, False]]))["counts"] == [0, 2, 1]
    with pytest.raises(ValueError):
        rle_decode({"size": [2, 2], "counts": [1, 1]})
    with pytest.raises(ValueError):
        rle_encode(np.zeros((2, 2, 3)))


# --------------------------------------------------------------------------- #
# Spatial reasoning
# --------------------------------------------------------------------------- #


def test_spatial_on_synthetic_plane_with_identity_camera_pose():
    w, h = 64, 48
    depth = np.full((h, w), 2.0, dtype=np.float32)
    intr = {"width": w, "height": h, "fx": 50.0, "fy": 50.0, "cx": 32.0, "cy": 24.0}
    mask = np.zeros((h, w), dtype=bool)
    mask[20:28, 36:44] = True  # right of / below image centre
    inst = SegmentationInstance(0, "thing", 0.9, [36, 20, 44, 28], int(mask.sum()), [39.5, 23.5], rle_encode(mask))
    compute_spatial([inst], depth, intr, camera_pose=None)
    sp = inst.spatial
    assert sp["valid"] and sp["median_depth_m"] == pytest.approx(2.0, abs=1e-3)
    # Camera frame: X right, Y down, Z forward.
    assert sp["centroid_camera_m"][0] == pytest.approx((39.5 - 32) * 2.0 / 50.0, abs=0.005)
    assert sp["centroid_camera_m"][1] == pytest.approx((23.5 - 24) * 2.0 / 50.0, abs=0.005)
    assert sp["centroid_camera_m"][2] == pytest.approx(2.0, abs=1e-3)
    assert "centroid_world_m" not in sp
    # Invalid depth inside mask -> not valid
    inst2 = SegmentationInstance(0, "x", 0.9, [0, 0, 2, 2], 4, [1, 1], rle_encode(np.ones((h, w), bool)))
    compute_spatial([inst2], np.zeros((h, w), dtype=np.float32), intr)
    assert inst2.spatial["valid"] is False and inst2.spatial["reason"] == "no_valid_depth_in_mask"


def test_spatial_world_frame_roundtrip_with_camera_pose():
    # Camera 1 m above origin looking straight down: OpenGL camera axes = world axes (X right, Y up, Z back/X up).
    w, h = 64, 48
    depth = np.full((h, w), 1.0, dtype=np.float32)
    intr = {"width": w, "height": h, "fx": 50.0, "fy": 50.0, "cx": 32.0, "cy": 24.0}
    pose = {
        "position_m": [0.0, 0.0, 1.0],
        "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
        "frame_convention": "opengl_camera_to_world",
    }
    mask = np.zeros((h, w), dtype=bool)
    mask[10:14, 40:44] = True  # right (X+) and above centre (v < cy -> world Y+)
    inst = SegmentationInstance(0, "obj", 0.8, [40, 10, 44, 14], int(mask.sum()), [41.5, 11.5], rle_encode(mask))
    compute_spatial([inst], depth, intr, camera_pose=pose)
    sp = inst.spatial
    cx_w, cy_w, cz_w = sp["centroid_world_m"]
    assert cx_w == pytest.approx((41.5 - 32) / 50.0, abs=0.005)
    assert cy_w == pytest.approx(-(11.5 - 24) / 50.0, abs=0.005)  # image up = world +Y
    assert cz_w == pytest.approx(0.0, abs=0.002)
    assert sp["extent_m"][2] < 0.01  # flat plane
    # world -> pixel roundtrip
    proj = world_to_camera_pixel([cx_w, cy_w, cz_w], intr, pose)
    assert proj["visible"] and proj["u"] == pytest.approx(41.5, abs=0.6) and proj["v"] == pytest.approx(11.5, abs=0.6)
    assert proj["depth_m"] == pytest.approx(1.0, abs=0.01)
    assert point_camera_to_world([(41.5 - 32) / 50.0, (11.5 - 24) / 50.0, 1.0], pose) == pytest.approx(
        [cx_w, cy_w, cz_w], abs=1e-6
    )


def test_spatial_handles_depth_resolution_different_from_mask():
    w, h = 160, 120
    mask = np.zeros((h, w), dtype=bool)
    mask[40:80, 60:100] = True
    depth = np.full((60, 80), 1.5, dtype=np.float32)  # half resolution
    intr = {"width": w, "height": h, "fx": 100.0, "fy": 100.0, "cx": 80.0, "cy": 60.0}
    inst = SegmentationInstance(0, "x", 0.9, [60, 40, 100, 80], int(mask.sum()), [80, 60], rle_encode(mask))
    compute_spatial([inst], depth, intr)
    assert inst.spatial["valid"] and inst.spatial["depth_resolution"] == [80, 60]
    assert inst.spatial["centroid_camera_m"][2] == pytest.approx(1.5, abs=1e-3)
    assert abs(inst.spatial["centroid_camera_m"][0]) < 0.03


# --------------------------------------------------------------------------- #
# Mock, fallback, overlay
# --------------------------------------------------------------------------- #


def test_mock_provider_is_deterministic_and_tracks_lifecycle():
    img = np.zeros((120, 160, 3), dtype=np.uint8)
    p = MockSegmentationProvider()
    st = p.status()
    assert st.available and not st.loaded and "NOT SAM 3.1" in st.model_id
    r1 = p.segment(img, ["red cube", "blue bin"], max_masks=2)
    r2 = p.segment(img, ["red cube", "blue bin"], max_masks=2)
    assert r1.instance_count == 2 and r2.instance_count == 2
    assert [i.label for i in r1.instances] == ["red cube", "blue bin"]
    assert r1.instances[0].mask_rle == r2.instances[0].mask_rle
    assert r1.instances[0].bbox_xyxy != r1.instances[1].bbox_xyxy
    assert r1.to_dict(include_rle=False)["instances"][0]["label"] == "red cube"
    p.unload()
    assert not p.is_loaded and p.unload_calls == 1
    p.load()
    assert p.is_loaded and p.load_calls == 1
    p.fail_with = PerceptionError("inference_failed", "kaboom")
    with pytest.raises(PerceptionError):
        p.segment(img, ["x"])
    p.fail_with = None
    with pytest.raises(PerceptionError) as exc:
        p.segment(img, ["   "])
    assert exc.value.code == "invalid_arguments"
    with pytest.raises(PerceptionError):
        p.segment(np.zeros((10, 10)), ["x"])
    assert len(p.calls) == 2


def test_unavailable_provider_always_raises():
    p = UnavailableSegmentationProvider("no backend")
    st = p.status()
    assert not st.available and not p.is_loaded and "no backend" in st.reason
    with pytest.raises(PerceptionError) as exc:
        p.load()
    assert exc.value.code == "unavailable"
    with pytest.raises(PerceptionError):
        p.segment(np.zeros((8, 8, 3), dtype=np.uint8), ["x"])
    p.unload()


def coloured_scene():
    img = np.zeros((120, 160, 3), dtype=np.uint8)
    img[:, :] = (40, 45, 50)  # dark background
    yy, xx = np.mgrid[0:120, 0:160]
    img[(xx - 40) ** 2 + (yy - 40) ** 2 < 18**2] = (220, 30, 30)  # red disc
    img[(xx - 115) ** 2 + (yy - 80) ** 2 < 22**2] = (30, 70, 220)  # blue disc
    img[95:115, 20:60] = (230, 190, 20)  # yellow rectangle
    return img


def test_fallback_colour_segmenter_returns_anonymous_regions_and_is_labelled():
    p = FallbackColorSegmenter(max_regions=6)
    st = p.status()
    assert st.backend_kind == "fallback" and st.available and not st.details["is_sam31"]
    assert "NOT SAM 3.1" in st.model_id and p.is_sam31 is False
    img = coloured_scene()
    resp = p.segment(img, ["red disc", "blue disc"], max_masks=5)
    assert resp.backend_kind == "fallback" and "NOT SAM 3.1" in resp.note and "ignored" in resp.note
    assert 3 <= resp.instance_count <= 5
    labels = [i.label for i in resp.instances]
    assert all(l.startswith("region_") for l in labels)
    assert [i.score for i in resp.instances] == sorted([i.score for i in resp.instances], reverse=True)
    # The three coloured shapes must be found at roughly the right locations (colour-only, no semantics).
    centroids = [i.centroid_px for i in resp.instances[:3]]
    assert any(abs(c[0] - 40) < 6 and abs(c[1] - 40) < 6 for c in centroids)
    assert any(abs(c[0] - 115) < 6 and abs(c[1] - 80) < 6 for c in centroids)
    assert any(abs(c[0] - 40) < 25 and abs(c[1] - 105) < 8 for c in centroids)
    assert all(isinstance(i.area_px, int) and i.area_px > 0 for i in resp.instances)
    for inst in resp.instances:
        assert rle_decode(inst.mask_rle).shape == (120, 160)
    # A plain grey image yields no regions (not an error).
    grey = np.full((60, 80, 3), 128, dtype=np.uint8)
    assert p.segment(grey, ["anything"]).instance_count == 0
    assert p.segment(img, ["anything"], max_masks=1).instance_count == 1


def test_overlay_and_depth_preview():
    insts = MockSegmentationProvider().segment(coloured_scene(), ["a", "b"]).instances
    out = render_overlay(coloured_scene(), insts, alpha=0.5)
    assert out.shape == (120, 160, 3) and out.dtype == np.uint8
    assert not np.array_equal(out, coloured_scene())
    rows = results_table_rows(insts)
    assert len(rows) == 2 and rows[0][1] == "a" and rows[0][4] == "-"
    depth = np.array([[0.5, 0.5], [1.0, np.nan]], dtype=np.float32)
    prev = depth_to_preview(depth, min_m=0.5, max_m=1.0)
    assert prev.shape == (2, 2, 3) and prev[1, 1].tolist() == [0, 0, 0]
    assert prev[0, 0].tolist() != prev[1, 0].tolist()
    assert depth_to_preview(np.zeros((2, 2), dtype=np.float32)).sum() == 0


# --------------------------------------------------------------------------- #
# Remote provider + stub HTTP server + our SAM server handler
# --------------------------------------------------------------------------- #


def _load_script(name: str):
    path = Path(__file__).resolve().parents[1] / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", "_mod"), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class StubSegHandler(BaseHTTPRequestHandler):
    mode = "ok"
    requests_seen: list = []

    def log_message(self, *a):
        pass

    def _send(self, status, obj):
        body = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.mode == "slow":
            time.sleep(0.5)
        if self.path == "/health":
            self._send(
                200, {"status": "ok", "model": "SAM 3.1", "model_id": "stub-sam3.1", "loaded": True, "ram_mb": 123.0}
            )
        else:
            self._send(404, {"error": {"code": "not_found", "message": self.path}})

    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(n) if n else b"{}"
        StubSegHandler.requests_seen.append((self.path, raw[:100]))
        if self.mode == "slow":
            time.sleep(0.6)
        if self.path == "/load":
            return self._send(200, {"ok": True, "loaded": True, "model_id": "stub-sam3.1"})
        if self.path == "/unload":
            return self._send(200, {"ok": True, "loaded": False})
        if self.mode == "http500":
            return self._send(500, {"ok": False, "error": {"code": "inference_failed", "message": "gpu on fire"}})
        if self.mode == "garbage":
            return self._send(200, b"not json at all")
        if self.mode == "bad_instance":
            return self._send(200, {"ok": True, "instances": [{"mask_rle": {"size": [1], "counts": []}}]})
        req = json.loads(raw)
        mask = np.zeros((10, 12), dtype=bool)
        mask[2:5, 3:7] = True
        inst = {
            "id": 0,
            "label": req["prompts"][0],
            "score": 0.81,
            "bbox_xyxy": [3, 2, 7, 5],
            "area_px": 12,
            "centroid_px": [4.5, 3.0],
            "mask_rle": {"size": [10, 12], "counts": rle_encode(mask)["counts"]},
        }
        self._send(
            200,
            {
                "ok": True,
                "model_id": "stub-sam3.1",
                "latency_ms": 5.0,
                "image_width": 12,
                "image_height": 10,
                "instances": [inst],
                "model": "SAM 3.1 stub",
            },
        )


@pytest.fixture
def stub_server():
    StubSegHandler.mode = "ok"
    StubSegHandler.requests_seen = []
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), StubSegHandler)
    t = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def test_remote_provider_roundtrip_and_error_mapping(stub_server):
    img = np.zeros((10, 12, 3), dtype=np.uint8)
    p = RemoteSegmentationProvider(stub_server, timeout_s=2.0)
    st = p.status()
    assert st.available and st.loaded and st.model_id == "stub-sam3.1" and st.backend_kind == "remote"
    resp = p.segment(img, ["red cube"], box_threshold=0.4)
    assert resp.provider == "sam31_remote" and resp.instance_count == 1
    inst = resp.instances[0]
    assert inst.label == "red cube" and inst.score == 0.81 and inst.area_px == 12
    assert bool(rle_decode(inst.mask_rle)[3, 5]) is True and rle_decode(inst.mask_rle).sum() == 12
    assert resp.to_dict()["instances"][0]["mask_rle"]["size"] == [10, 12]
    p.load()
    assert p.is_loaded
    p.unload()
    assert not p.is_loaded
    # HTTP error -> remote_error; inner code preserved in message
    StubSegHandler.mode = "http500"
    with pytest.raises(PerceptionError) as exc:
        p.segment(img, ["x"])
    assert exc.value.code == "remote_error" and "gpu on fire" in exc.value.message
    # Non-JSON -> invalid_response
    StubSegHandler.mode = "garbage"
    with pytest.raises(PerceptionError) as exc:
        p.segment(img, ["x"])
    assert exc.value.code == "invalid_response"
    # Malformed instance -> invalid_response
    StubSegHandler.mode = "bad_instance"
    with pytest.raises(PerceptionError) as exc:
        p.segment(img, ["x"])
    assert exc.value.code == "invalid_response"
    # Timeout
    StubSegHandler.mode = "slow"
    with pytest.raises(PerceptionError) as exc:
        p.segment(img, ["x"], timeout_s=0.15)
    assert exc.value.code == "timeout"
    # Unreachable server -> unavailable (never crashes)
    dead = RemoteSegmentationProvider("http://127.0.0.1:9", timeout_s=0.5, health_timeout_s=0.5)
    dst = dead.status()
    assert not dst.available and "unavailable" in dst.reason.lower()
    with pytest.raises(PerceptionError) as exc:
        dead.segment(img, ["x"], timeout_s=0.5)
    assert exc.value.code == "unavailable"


def test_sam_server_handler_with_stub_engine():
    """Exercise the real scripts/sam_server.py HTTP handler with a stub engine (no weights)."""
    sam = _load_script("sam_server.py")

    class StubEngine:
        loaded = False
        load_error = ""
        load_seconds = None
        inference_count = 0
        last_latency_ms = None
        peak_rss_mb = 1.0
        device = "cpu"
        dtype_name = "bfloat16"
        model_dir = "/stub"
        threads = 1

        def load(self):
            self.loaded = True

        def unload(self):
            self.loaded = False

        def segment(self, image, prompts, **kw):
            self.loaded = True
            w, h = image.size
            mask = np.zeros((h, w), dtype=bool)
            mask[h // 4 : h // 2, w // 4 : w // 2] = True
            self.inference_count += 1
            return [
                {
                    "id": i,
                    "label": p,
                    "score": 0.9 - 0.1 * i,
                    "bbox_xyxy": [0, 0, float(w), float(h)],
                    "area_px": int(mask.sum()),
                    "centroid_px": [w / 4, h / 4],
                    "mask_rle": sam.rle_encode(mask),
                }
                for i, p in enumerate(prompts)
            ]

    engine = StubEngine()
    handler = sam._make_handler(engine, token="secret", max_body_bytes=1024 * 1024)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    t = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t.start()
    url = f"http://127.0.0.1:{httpd.server_address[1]}"
    import requests

    try:
        assert requests.get(f"{url}/health", timeout=2).status_code == 401
        h = requests.get(f"{url}/health", headers={"Authorization": "Bearer secret"}, timeout=2).json()
        assert h["loaded"] is False and h["model"] == "SAM 3.1"
        img = np.zeros((20, 24, 3), dtype=np.uint8) + 120
        buf = __import__("io").BytesIO()
        from PIL import Image

        Image.fromarray(img).save(buf, format="PNG")
        payload = {
            "image_base64": base64.b64encode(buf.getvalue()).decode(),
            "prompts": ["red cube", "bin"],
            "max_masks": 5,
        }
        r = requests.post(f"{url}/segment", headers={"Authorization": "Bearer secret"}, json=payload, timeout=5).json()
        assert r["ok"] and r["model"] == "SAM 3.1" and len(r["instances"]) == 2 and engine.loaded
        assert (
            requests.post(f"{url}/load", headers={"Authorization": "Bearer secret"}, json={}, timeout=5).json()[
                "loaded"
            ]
            is True
        )
        assert (
            requests.post(f"{url}/unload", headers={"Authorization": "Bearer secret"}, json={}, timeout=5).json()[
                "loaded"
            ]
            is False
        )
        bad = requests.post(
            f"{url}/segment",
            headers={"Authorization": "Bearer secret"},
            json={"prompts": [], "image_base64": "x"},
            timeout=5,
        )
        assert bad.status_code == 400 and bad.json()["error"]["code"] == "invalid_arguments"
        # Real client against our real server handler with the stub engine.
        client = RemoteSegmentationProvider(url, timeout_s=5.0, token="secret")
        resp = client.segment(img, ["cube"])
        assert resp.instance_count == 1 and resp.instances[0].label == "cube"
        assert rle_area(resp.instances[0].mask_rle) == int((20 // 2 - 20 // 4) * (24 // 2 - 24 // 4))
    finally:
        httpd.shutdown()
        httpd.server_close()


# --------------------------------------------------------------------------- #
# SAM 3.1 local providers: capability gating and mocked inference
# --------------------------------------------------------------------------- #


def make_fake_model_dir(tmp_path: Path) -> Path:
    d = tmp_path / "sam31"
    d.mkdir()
    for f in ("model.safetensors", "config.json", "processor_config.json", "tokenizer.json"):
        (d / f).write_bytes(b"{}")
    return d


def test_sam31_local_preflight_rejects_missing_files_and_low_resources(tmp_path, monkeypatch):
    mon = MemoryMonitor()
    missing = Sam31LocalProvider(tmp_path / "missing", monitor=mon)
    ok, reason, _ = missing.check_availability()
    assert not ok and "checkpoint files missing" in reason
    with pytest.raises(PerceptionError) as exc:
        missing.load()
    assert exc.value.code == "unavailable"
    st = missing.status()
    assert not st.available and st.backend_kind == "local_cpu"
    assert "Sam3Model" in st.model_id or "SAM 3.1" in st.model_id

    mdir = make_fake_model_dir(tmp_path)
    prov = Sam31LocalProvider(mdir, monitor=mon)
    ok2, reason2, details2 = prov.check_availability()
    # In the base environment the AI packages are absent -> clear package reason.
    assert not ok2 and ("packages missing" in reason2 or "RAM" in reason2 or "module" in reason2.lower())
    # Pretend the AI packages exist; a huge RAM requirement must block loading with "incompatible".
    import zion_agent.perception.sam31 as sam_mod

    monkeypatch.setattr(sam_mod, "_pkg_present", lambda name: True)
    big = Sam31LocalProvider(mdir, monitor=mon, required_free_ram_mb=10_000_000)
    ok3, reason3, _ = big.check_availability()
    assert not ok3 and "RAM available" in reason3
    with pytest.raises(PerceptionError) as exc:
        big.load()
    assert exc.value.code == "incompatible"
    # Explicit override is flagged as a warning.
    over = Sam31LocalProvider(mdir, monitor=mon, required_free_ram_mb=10_000_000, allow_low_memory=True)
    ok4, reason4, _ = over.check_availability()
    assert ok4 and "WARNING" in reason4


class FakeTensor:
    """Minimal tensor double supporting the subset used by the local SAM provider."""

    def __init__(self, arr):
        self.arr = np.asarray(arr)

    def is_floating_point(self):
        return self.arr.dtype.kind == "f"

    @property
    def dtype(self):
        return "long" if self.arr.dtype.kind in "iu" else "float"

    def long(self):
        return FakeTensor(self.arr.astype(np.int64))

    def to(self, dtype=None, device=None):
        return self

    def detach(self):
        return self

    def to_float(self):
        return FakeTensor(self.arr.astype(np.float32))

    def float(self):
        return FakeTensor(self.arr.astype(np.float32))

    def cpu(self):
        return self

    def numpy(self):
        return self.arr

    def __len__(self):
        return len(self.arr)


def test_sam31_local_provider_with_mocked_transformers_stack(tmp_path, monkeypatch):
    """Tests the full local provider code path with a fake torch/transformers stack (mocked inference)."""
    import contextlib
    import sys
    import types

    import zion_agent.perception.sam31 as sam_mod

    mdir = make_fake_model_dir(tmp_path)
    monkeypatch.setattr(sam_mod, "_pkg_present", lambda name: True)
    calls = {"model_init": 0, "pictures": 0, "phrases": 0, "encoded": 0, "threads": None, "dtype": None}

    class FakeTorch(types.ModuleType):
        bfloat16 = "bf16"
        float32 = "fp32"
        int32 = "i32"
        int16 = "i16"
        int8 = "i8"

        class cuda:
            @staticmethod
            def empty_cache():
                pass

        @staticmethod
        def set_num_threads(n):
            calls["threads"] = n

        @staticmethod
        @contextlib.contextmanager
        def inference_mode():
            yield

        @staticmethod
        def tensor(a):
            return FakeTensor(np.asarray(a))

    class FakeInputs(dict):
        def to(self, device=None, dtype=None):
            return self

    class FakeProcessor:
        def __call__(self, images=None, text=None, return_tensors=None):
            calls["pictures" if text is None else "phrases"] += 1
            return FakeInputs(
                {
                    "pixel_values": FakeTensor(np.zeros((1, 3, 4, 4), dtype=np.float32)),
                    "input_ids": FakeTensor(np.ones((1, 4), dtype=np.int64)),
                }
            )

        def post_process_instance_segmentation(self, outputs, threshold=0.3, mask_threshold=0.5, target_sizes=None):
            h, w = target_sizes[0]
            mask = np.zeros((1, h, w), dtype=bool)
            mask[0, h // 4 : h // 2, w // 4 : w // 2] = True
            score = 0.9 if "red" in outputs["prompt"] else 0.2
            if score < threshold:
                return [
                    {
                        "masks": FakeTensor(np.zeros((0, 8, 8), dtype=bool)),
                        "boxes": FakeTensor(np.zeros((0, 4))),
                        "scores": FakeTensor([]),
                    }
                ]
            return [{"masks": FakeTensor(mask), "boxes": FakeTensor([[2, 2, 6, 6]]), "scores": FakeTensor([score])}]

        @classmethod
        def from_pretrained(cls, path):
            return cls()

    class FakeModel:
        def eval(self):
            return self

        @classmethod
        def from_pretrained(cls, path, dtype=None):
            calls["model_init"] += 1
            calls["dtype"] = dtype
            return cls()

        def get_vision_features(self, pixels):
            calls["encoded"] += 1
            return "features"

        def __call__(self, vision_embeds=None, **inputs):
            assert vision_embeds == "features"
            return {"prompt": "red" if calls["phrases"] % 2 == 1 else "other"}

    fake_torch = FakeTorch("torch")
    fake_tf = types.ModuleType("transformers")
    fake_tf.Sam3Model = FakeModel
    fake_tf.Sam3Processor = FakeProcessor
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)

    prov = Sam31LocalProvider(
        mdir, monitor=MemoryMonitor(), required_free_ram_mb=1, reserve_mb=0, num_threads=3, allow_low_memory=True
    )
    st = prov.status()
    assert st.available and not st.loaded and prov.is_sam31 and st.backend_kind == "local_cpu"
    img = np.zeros((16, 16, 3), dtype=np.uint8)
    resp = prov.segment(img, ["red cube", "blue bin"], box_threshold=0.5, max_masks=4)
    assert calls["model_init"] == 1 and calls["dtype"] == "fp32" and calls["threads"] == 3  # float32 is the CPU default
    assert prov.is_loaded and prov.status().loaded
    # Threshold 0.5 filters out the 0.2 score instance; labels carry the prompt text.
    assert resp.instance_count == 1 and resp.instances[0].label == "red cube"
    assert resp.instances[0].area_px == 16 and resp.backend_kind == "local_cpu"
    assert "SAM 3.1" in resp.model_id and "float32" in resp.note
    # A second question about the same picture does not encode it again, another picture does.
    prov.segment(img, ["red cube"])
    assert calls["encoded"] == 1 and calls["phrases"] == 3
    prov.segment(img + 1, ["red cube"])
    assert calls["encoded"] == 2
    # Unload releases the model and a later segment reloads it.
    prov.unload()
    assert not prov.is_loaded
    prov.segment(img, ["red cube"])
    assert calls["model_init"] == 2 and prov.is_loaded

    # Model failure is converted to PerceptionError.
    class Boom(FakeModel):
        def __call__(self, **inputs):
            raise RuntimeError("bad tensor")

    fake_tf.Sam3Model = Boom
    prov.unload()
    with pytest.raises(PerceptionError) as exc:
        prov.segment(img, ["x"])
    assert exc.value.code == "inference_failed" and "bad tensor" in exc.value.message


def test_local_subprocess_provider_preflight_and_status(tmp_path):
    mdir = make_fake_model_dir(tmp_path)
    prov = LocalSam31ServerProvider(mdir, python_exe=str(tmp_path / "no_such_python"))
    ok, reason = prov.preflight()
    assert not ok and "AI environment" in reason
    st = prov.status()
    assert not st.available and st.backend_kind == "local_subprocess" and prov.is_sam31
    with pytest.raises(PerceptionError) as exc:
        prov.segment(np.zeros((8, 8, 3), dtype=np.uint8), ["x"])
    assert exc.value.code == "unavailable"
    # Missing checkpoint files are reported by preflight.
    p2 = LocalSam31ServerProvider(tmp_path / "missing", python_exe=resolve_python_for_ai() or "/usr/bin/python3")
    ok2, reason2 = p2.preflight()
    assert not ok2 and "checkpoint files missing" in reason2
    # Missing interpreter
    p3 = LocalSam31ServerProvider(mdir, python_exe="/nonexistent/python")
    ok3, reason3 = p3.preflight()
    assert not ok3


# --------------------------------------------------------------------------- #
# PerceptionManager (with simulation cameras)
# --------------------------------------------------------------------------- #


def test_manager_provider_switching_and_auto_never_falls_back(make_config, tmp_data):
    cfg = make_config()
    cfg.perception.provider = "auto"
    cfg.perception.remote_url = "http://127.0.0.1:9"
    cfg.perception.local_model_dir = str(tmp_data / "no-such-model-dir")  # isolate from any downloaded weights
    mon = MemoryMonitor()
    mgr = PerceptionManager(cfg, mon, data_dir=tmp_data)
    st = mgr.status()
    assert st["configured_provider"] == "auto" and not st["available"]
    assert st["is_sam31"] is True
    assert "No SAM 3.1 backend available" in st["reason"]
    cands = st["details"]["candidates"]
    assert len(cands) >= 1 and all(c["backend_kind"] in ("remote", "local_subprocess", "local_cpu") for c in cands)
    with pytest.raises(PerceptionError) as exc:
        mgr.segment_rgb(np.zeros((8, 8, 3), dtype=np.uint8), ["x"])
    assert exc.value.code == "unavailable"
    # Explicit providers
    st_fb = mgr.set_provider("fallback")
    assert st_fb["configured_provider"] == "fallback" and st_fb["available"] and "NOT SAM 3.1" in st_fb["model_id"]
    assert st_fb["is_sam31"] is False
    mgr.set_provider("mock")
    assert mgr.provider_name == "mock"
    r = mgr.segment_rgb(np.zeros((32, 32, 3), dtype=np.uint8), ["a"])
    assert r.instance_count == 1
    st_none = mgr.set_provider("none")
    assert not st_none["available"]
    with pytest.raises(PerceptionError):
        mgr.segment_rgb(np.zeros((8, 8, 3), dtype=np.uint8), ["x"])
    with pytest.raises(PerceptionError):
        mgr.set_provider("does-not-exist")
    mgr.close()


def test_manager_end_to_end_segmentation_with_sim_camera(make_config, tmp_data, sim_app):
    """Uses the running sim_app's real sim cameras + depth; switches provider to the deterministic mock."""
    from zion_agent.events import EventBus

    app = sim_app
    app.perception.set_provider("mock")
    bus = EventBus()
    app.perception.events = bus
    res = app.perception.segment(app.cameras, "overhead", ["red cube", "blue bin"], save_overlay=True)
    assert res["instance_count"] == 2 and res["spatial_available"] is True and res["depth_available"] is True
    assert res["camera"] == "sim:pick_place:overhead_rgb"
    assert res["overlay_path"] and Path(res["overlay_path"]).exists() and Path(res["source_image_path"]).exists()
    for inst in res["instances"]:
        sp = inst["spatial"]
        assert sp["valid"] and sp["median_depth_m"] > 0.1
        assert len(sp["centroid_world_m"]) == 3 and len(sp["extent_m"]) == 3
        # Overhead camera looks straight down: world z of the table plane is ~0.10..0.13 m.
        assert -0.05 <= sp["centroid_world_m"][2] <= 0.6
        assert "mask_rle" in inst and inst["mask_rle"]["size"] == [240, 320]
    kinds = [e.kind for e in bus.history()]
    assert kinds == ["perception.request", "perception.result"]
    last = app.perception.last_result()
    assert last["instance_count"] == 2 and "mask_rle" not in last["instances"][0]
    # Without spatial info
    res2 = app.perception.segment(
        app.cameras, "overhead", "red cube", compute_spatial_info=False, save_overlay=False, include_rle=False
    )
    assert (
        res2["spatial_available"] is False and "mask_rle" not in res2["instances"][0] and res2["overlay_path"] is None
    )

    # Errors surface as PerceptionError and emit perception.error
    class Failing(SegmentationProvider):
        name = "failing"
        model_id = "x"
        backend_kind = "mock"
        is_sam31 = False

        @property
        def is_loaded(self):
            return True

        def load(self, *, force=False):
            pass

        def unload(self):
            pass

        def status(self):
            from zion_agent.perception.base import ProviderStatus

            return ProviderStatus(name=self.name, model_id="x", backend_kind="mock", available=True, loaded=True)

        def segment(self, *a, **k):
            raise PerceptionError("inference_failed", "boom")

    app.perception._provider = Failing()
    with pytest.raises(PerceptionError):
        app.perception.segment(app.cameras, "overhead", ["x"])
    assert bus.history()[-1].kind == "perception.error"
    with pytest.raises(PerceptionError):
        app.perception.segment(app.cameras, "overhead", [])
    app.perception.set_provider("fallback")
