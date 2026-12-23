#!/usr/bin/env python3
"""Self-hostable SAM 3.1 segmentation inference server.

Runs the real SAM 3.1 image model (``Sam3Model`` from transformers, using the
``unsloth/sam3.1`` BF16 checkpoint unless another compatible directory is
given) behind a small JSON/HTTP API.  It can run:

* on a second machine with a GPU (recommended for interactive use), or
* locally in the separate ``.venv-ai`` environment as a subprocess launched by
  the harness (``local_subprocess`` perception provider) so the model memory
  is returned to the OS when unloaded.

Requirements (install in the AI environment, NOT the base app venv)::

    torch (CPU or CUDA build), torchvision, transformers>=5.0, safetensors,
    huggingface_hub, pillow, numpy

Start::

    .venv-ai/bin/python scripts/sam_server.py --model-dir models/sam3.1 --port 8765

API
---
``GET  /health``   -> status, model info, RSS, load state
``POST /load``     -> load model weights into memory
``POST /unload``   -> free model weights
``POST /segment``  -> {"image_base64", "prompts": [...], "box_threshold",
                       "mask_threshold", "max_masks"} -> instances with RLE masks

Security: binds to 127.0.0.1 by default.  If you expose it on a network, use
``--token`` (sent as ``Authorization: Bearer <token>``) and put it behind a
VPN / SSH tunnel; the server has no TLS.

This script is intentionally self-contained (no ``zion_agent`` import) so the
AI environment does not need the harness package installed.
"""

from __future__ import annotations

import argparse
import base64
import gc
import hashlib
import io
import json
import os
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np

DEFAULT_MODEL_ID = "facebook/sam3.1 (transformers Sam3Model, BF16 checkpoint unsloth/sam3.1)"
SERVER_VERSION = "1.1"


def _configure_rocm_env() -> None:
    """Apply gfx1032 ROCm defaults before torch/HIP initialises (self-contained)."""
    if sys.platform.startswith("linux") and os.path.exists("/dev/kfd"):
        for key, val in {
            "HSA_OVERRIDE_GFX_VERSION": "10.3.0",
            "HIP_VISIBLE_DEVICES": "0",
            "ROCR_VISIBLE_DEVICES": "0",
            "HSA_ENABLE_SDMA": "0",
            "PYTORCH_ROCM_ARCH": "gfx1030",
            "AMD_SERIALIZE_KERNEL": "1",
        }.items():
            os.environ.setdefault(key, val)


def _rss_mb() -> float:
    try:
        with open("/proc/self/statm", "r", encoding="utf-8") as fh:
            pages = int(fh.read().split()[1])
        return round(pages * os.sysconf("SC_PAGE_SIZE") / (1024 * 1024), 1)
    except Exception:
        try:
            import resource

            return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
        except Exception:
            return 0.0


def rle_encode(mask: np.ndarray) -> dict[str, Any]:
    """COCO-style uncompressed column-major RLE (starts with a zero run)."""
    m = np.asarray(mask).astype(bool)
    h, w = m.shape
    flat = m.ravel(order="F")
    counts: list[int] = []
    if flat.size:
        changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
        boundaries = np.concatenate(([0], changes, [flat.size]))
        lengths = np.diff(boundaries)
        if flat[0]:
            counts.append(0)
        counts.extend(int(x) for x in lengths)
    return {"size": [int(h), int(w)], "counts": counts}


class Sam31Engine:
    """Lazy-loading wrapper around transformers ``Sam3Model`` / ``Sam3Processor``."""

    def __init__(self, model_dir: str, dtype: str = "auto", threads: int = 0, device: str = "auto"):
        self.model_dir = model_dir
        self.dtype_name = dtype
        self.threads = int(threads)
        self.device = device
        self.requested_dtype = dtype
        self.requested_device = device
        self.model: Any = None
        self.processor: Any = None
        self.torch: Any = None
        self.seen: tuple[bytes, Any] | None = None  # the last picture and what the image encoder made of it
        self.lock = threading.Lock()
        self.load_error = ""
        self.load_seconds: float | None = None
        self.inference_count = 0
        self.last_latency_ms: float | None = None
        self.last_loaded_at: float | None = None
        self.peak_rss_mb = 0.0

    @property
    def loaded(self) -> bool:
        return self.model is not None

    def load(self) -> None:
        with self.lock:
            if self.model is not None:
                return
            t0 = time.time()
            try:
                _configure_rocm_env()
                import torch
                from transformers import Sam3Model, Sam3Processor

                if self.threads <= 0:
                    self.threads = max(1, min(os.cpu_count() or 1, 8))
                try:
                    torch.set_num_threads(self.threads)
                except Exception:
                    pass
                if self.device in ("auto", ""):
                    self.device = "cuda" if torch.cuda.is_available() else "cpu"
                if self.dtype_name in ("auto", ""):
                    self.dtype_name = "float16" if self.device == "cuda" else "float32"
                dtype = {
                    "bfloat16": torch.bfloat16,
                    "float32": torch.float32,
                    "float16": torch.float16,
                }[self.dtype_name]
                if not os.path.isdir(self.model_dir):
                    raise FileNotFoundError(f"Model directory not found: {self.model_dir}")
                self.model = Sam3Model.from_pretrained(self.model_dir, dtype=dtype)
                self.model.to(self.device)
                self.model.eval()
                if self.device == "cuda":
                    try:
                        torch.cuda.synchronize()
                    except Exception:
                        pass
                self.processor = Sam3Processor.from_pretrained(self.model_dir)
                self.torch = torch
                self.load_seconds = round(time.time() - t0, 2)
                self.last_loaded_at = time.time()
                self.peak_rss_mb = max(self.peak_rss_mb, _rss_mb())
                self.load_error = ""
            except Exception as exc:
                self.model = None
                self.processor = None
                self.load_error = f"{type(exc).__name__}: {exc}"
                raise

    def unload(self) -> None:
        with self.lock:
            self.model = None
            self.processor = None
            self.seen = None
            gc.collect()
            try:
                if self.torch is not None and self.device == "cuda":
                    self.torch.cuda.empty_cache()
            except Exception:
                pass

    def segment(
        self,
        image: Any,
        prompts: list[str],
        *,
        box_threshold: float = 0.5,
        mask_threshold: float = 0.5,
        max_masks: int = 8,
    ) -> list[dict[str, Any]]:
        """Run SAM 3.1 for each prompt and return instances (without RLE conversion to list)."""
        self.load()
        torch = self.torch
        model = self.model
        processor = self.processor
        t0 = time.perf_counter()
        width, height = image.size
        instances: list[dict[str, Any]] = []
        dtype = {"bfloat16": torch.bfloat16, "float32": torch.float32, "float16": torch.float16}[self.dtype_name]
        with torch.inference_mode():
            # Most of the time goes into the picture, so more phrases about the same one cost little.
            picture = hashlib.sha256(f"{width}x{height}".encode() + image.tobytes()).digest()
            seen = self.seen
            if seen is None or seen[0] != picture:
                pixels = processor(images=image, return_tensors="pt")["pixel_values"]
                self.seen = seen = None  # frees the last one first
                seen = picture, model.get_vision_features(pixels.to(dtype=dtype).to(device=self.device))
                self.seen = seen
            for prompt in prompts:
                words = processor(text=prompt, return_tensors="pt").to(device=self.device)
                outputs = model(vision_embeds=seen[1], **words)
                target_sizes = (
                    [(height, width)] * int(outputs.pred_logits.shape[0])
                    if hasattr(outputs, "pred_logits")
                    else [(height, width)]
                )
                results = processor.post_process_instance_segmentation(
                    outputs,
                    threshold=float(box_threshold),
                    mask_threshold=float(mask_threshold),
                    target_sizes=target_sizes,
                )
                res = results[0] if results else {}
                masks = res.get("masks")
                boxes = res.get("boxes")
                scores = res.get("scores")
                if masks is None or scores is None or len(scores) == 0:
                    continue
                masks_np = (
                    masks.detach().to(torch.float32).cpu().numpy() > 0.5
                    if hasattr(masks, "detach")
                    else np.asarray(masks) > 0.5
                )
                boxes_np = (
                    boxes.detach().to(torch.float32).cpu().numpy()
                    if hasattr(boxes, "detach")
                    else np.asarray(boxes, dtype=float)
                )
                scores_np = (
                    scores.detach().to(torch.float32).cpu().numpy()
                    if hasattr(scores, "detach")
                    else np.asarray(scores, dtype=float)
                )
                for idx in range(len(scores_np)):
                    mask = masks_np[idx].astype(bool)
                    area = int(mask.sum())
                    if area == 0:
                        continue
                    ys, xs = np.nonzero(mask)
                    instances.append(
                        {
                            "label": prompt,
                            "score": float(scores_np[idx]),
                            "bbox_xyxy": [float(v) for v in boxes_np[idx]],
                            "area_px": area,
                            "centroid_px": [float(xs.mean()), float(ys.mean())],
                            "mask_rle": rle_encode(mask),
                        }
                    )
        instances.sort(key=lambda d: -d["score"])
        instances = instances[: max(1, int(max_masks))]
        for i, inst in enumerate(instances):
            inst["id"] = i
        self.inference_count += 1
        self.last_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.peak_rss_mb = max(self.peak_rss_mb, _rss_mb())
        return instances


def _make_handler(engine: Sam31Engine, token: str, max_body_bytes: int):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "Sam31Server/" + SERVER_VERSION

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write("[sam_server] " + (fmt % args) + "\n")

        def _send(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _authorised(self) -> bool:
            if not token:
                return True
            auth = self.headers.get("Authorization", "")
            return auth == f"Bearer {token}"

        def _health(self) -> dict[str, Any]:
            return {
                "status": "ok",
                "model": "SAM 3.1",
                "model_id": DEFAULT_MODEL_ID,
                "loaded": engine.loaded,
                "load_error": engine.load_error,
                "backend": f"transformers Sam3Model ({engine.device}, {engine.dtype_name})",
                "device": engine.device,
                "dtype": engine.dtype_name,
                "model_dir": engine.model_dir,
                "ram_mb": _rss_mb(),
                "peak_rss_mb": engine.peak_rss_mb,
                "load_seconds": engine.load_seconds,
                "inference_count": engine.inference_count,
                "last_latency_ms": engine.last_latency_ms,
                "input_size": 1008,
                "threads": engine.threads,
                "server_version": SERVER_VERSION,
            }

        def do_GET(self) -> None:
            if not self._authorised():
                self._send(401, {"ok": False, "error": {"code": "unauthorized", "message": "Bad or missing token."}})
                return
            if self.path.rstrip("/") in ("/health", ""):
                self._send(200, self._health())
            else:
                self._send(404, {"ok": False, "error": {"code": "not_found", "message": self.path}})

        def do_POST(self) -> None:
            if not self._authorised():
                self._send(401, {"ok": False, "error": {"code": "unauthorized", "message": "Bad or missing token."}})
                return
            path = self.path.rstrip("/")
            try:
                length = int(self.headers.get("Content-Length", "0") or 0)
            except ValueError:
                length = 0
            if length > max_body_bytes:
                self._send(413, {"ok": False, "error": {"code": "too_large", "message": "Request body too large."}})
                return
            raw = self.rfile.read(length) if length > 0 else b"{}"
            if path == "/load":
                try:
                    engine.load()
                    self._send(200, {"ok": True, **self._health()})
                except Exception as exc:
                    self._send(
                        503,
                        {
                            "ok": False,
                            "error": {"code": "load_failed", "message": f"{type(exc).__name__}: {exc}"},
                            "health": self._health(),
                        },
                    )
                return
            if path == "/unload":
                engine.unload()
                self._send(200, {"ok": True, **self._health()})
                return
            if path != "/segment":
                self._send(404, {"ok": False, "error": {"code": "not_found", "message": path}})
                return
            try:
                req = json.loads(raw.decode("utf-8") or "{}")
            except Exception as exc:
                self._send(400, {"ok": False, "error": {"code": "bad_json", "message": str(exc)}})
                return
            prompts = req.get("prompts")
            if isinstance(prompts, str):
                prompts = [prompts]
            if (
                not isinstance(prompts, list)
                or not prompts
                or not all(isinstance(p, str) and p.strip() for p in prompts)
            ):
                self._send(
                    400,
                    {
                        "ok": False,
                        "error": {
                            "code": "invalid_arguments",
                            "message": "prompts must be a non-empty list of strings.",
                        },
                    },
                )
                return
            try:
                from PIL import Image

                img_bytes = base64.b64decode(req.get("image_base64", ""), validate=True)
                image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            except Exception as exc:
                self._send(
                    400, {"ok": False, "error": {"code": "bad_image", "message": f"Could not decode image: {exc}"}}
                )
                return
            t0 = time.perf_counter()
            try:
                instances = engine.segment(
                    image,
                    [p.strip() for p in prompts],
                    box_threshold=float(req.get("box_threshold", 0.5)),
                    mask_threshold=float(req.get("mask_threshold", 0.5)),
                    max_masks=int(req.get("max_masks", 8)),
                )
            except MemoryError as exc:
                gc.collect()
                self._send(
                    503,
                    {"ok": False, "error": {"code": "out_of_memory", "message": f"Inference ran out of memory: {exc}"}},
                )
                return
            except Exception as exc:
                tb = traceback.format_exc(limit=4)
                sys.stderr.write(tb + "\n")
                self._send(
                    500, {"ok": False, "error": {"code": "inference_failed", "message": f"{type(exc).__name__}: {exc}"}}
                )
                return
            w, h = image.size
            self._send(
                200,
                {
                    "ok": True,
                    "model_id": DEFAULT_MODEL_ID,
                    "model": "SAM 3.1",
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "image_width": w,
                    "image_height": h,
                    "prompts": prompts,
                    "instances": instances,
                    "ram_mb": _rss_mb(),
                },
            )

    return Handler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SAM 3.1 segmentation inference server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--model-dir", default="models/sam3.1")
    parser.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float32", "float16"])
    parser.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = auto)")
    parser.add_argument("--device", default="auto", help="auto | cuda | cpu (cuda = ROCm on AMD GPUs)")
    parser.add_argument("--token", default=os.environ.get("ZION_AGENT_SAM_TOKEN", ""))
    parser.add_argument("--max-body-mb", type=int, default=32)
    parser.add_argument("--preload", action="store_true", help="load the model at startup")
    parser.add_argument("--dump-health", action="store_true", help="print health JSON and exit")
    args = parser.parse_args(argv)

    engine = Sam31Engine(args.model_dir, dtype=args.dtype, threads=args.threads, device=args.device)
    if args.dump_health:
        print(
            json.dumps(
                {
                    "status": "ok",
                    "model": "SAM 3.1",
                    "model_id": DEFAULT_MODEL_ID,
                    "loaded": False,
                    "model_dir": args.model_dir,
                    "backend": f"transformers Sam3Model ({args.device}, {args.dtype_name if hasattr(args, 'dtype_name') else args.dtype})",
                }
            )
        )
        return 0
    if args.preload:
        try:
            engine.load()
            sys.stderr.write(f"[sam_server] model loaded in {engine.load_seconds}s, rss={_rss_mb()} MB\n")
        except Exception as exc:
            sys.stderr.write(f"[sam_server] preload failed: {type(exc).__name__}: {exc}\n")
    handler = _make_handler(engine, args.token, args.max_body_mb * 1024 * 1024)
    httpd = ThreadingHTTPServer((args.host, args.port), handler)
    httpd.daemon_threads = True
    sys.stderr.write(
        f"[sam_server] listening on http://{args.host}:{args.port} (SAM 3.1, model_dir={args.model_dir})\n"
    )
    sys.stderr.flush()
    try:
        httpd.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        engine.unload()
    return 0


if __name__ == "__main__":
    sys.exit(main())
