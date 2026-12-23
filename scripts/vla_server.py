#!/usr/bin/env python3
"""Self-hostable SmolVLA action-prediction server (LeRobot).

Runs **SmolVLA** (``lerobot/smolvla_base`` by default) behind a JSON/HTTP API
and returns joint-space action chunks.  Robot execution happens on the harness
side (see ``zion_agent.vla.remote.RemoteSmolVLABackend``); this server only
does inference.

Endpoints
---------
``GET  /health``   -> status, model/checkpoint, device, RSS, loaded
``POST /load``     -> load policy + processors (optional body: {"checkpoint": ...})
``POST /unload``   -> free weights
``POST /predict``  -> {"task", "images": {cam: base64 JPEG}, "state": [7 floats],
                        "state_names": [...], "options": {...}}
                       -> {"ok", "actions": [[7 floats]...], "latency_ms", "model_id"}

Requirements (AI environment, not the base app venv)::

    pip install torch torchvision transformers lerobot pillow numpy

plus a SmolVLA checkpoint (``lerobot/smolvla_base`` or a fine-tune).

Status: implemented against the LeRobot 0.7 policy API
(``SmolVLAPolicy.from_pretrained``, ``make_smolvla_pre_post_processors``,
``predict_action_chunk``).  **Not tested with real SmolVLA weights on the 8 GB
CPU-only target** — LeRobot is not installed in the base environment.  The
HTTP protocol itself is covered by tests using a mock policy server.

Security: binds 127.0.0.1 by default; optional ``--token`` bearer auth; no TLS.
"""

from __future__ import annotations

import argparse
import base64
import gc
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

DEFAULT_CHECKPOINT = "lerobot/smolvla_base"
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


class SmolVLAPolicyRuntime:
    """Lazy-loading SmolVLA policy wrapper for one observation → action chunk."""

    def __init__(self, checkpoint: str, device: str = "auto", threads: int = 0):
        self.checkpoint = checkpoint
        self.device = device
        self.requested_device = device
        self.threads = int(threads)
        self.policy: Any = None
        self.preprocessor: Any = None
        self.postprocessor: Any = None
        self.torch: Any = None
        self.lock = threading.Lock()
        self.load_error = ""
        self.load_seconds: float | None = None
        self.inference_count = 0
        self.last_latency_ms: float | None = None
        self.model_id = checkpoint
        self.chunk_size = 0
        self.state_dim = 0
        self.action_dim = 0
        self.image_keys: list[str] = []
        self.normalization_source = "none"
        self.dataset_stats: dict = {}

    @property
    def loaded(self) -> bool:
        return self.policy is not None

    def _load_checkpoint_stats(self, config: Any) -> dict:
        """Load MEAN_STD normalisation stats bundled with a SmolVLA checkpoint.

        Handles both legacy flattened keys (e.g. ``so100.buffer.action.mean``)
        and newer per-feature flattened keys (e.g. ``observation.state.mean``).
        When only action stats are present, the same joint-space statistics are
        reused for ``observation.state`` (MEAN_STD).
        """
        import torch
        from safetensors import safe_open

        cand = self.checkpoint
        if os.path.isdir(cand):
            pre_path = os.path.join(cand, "policy_preprocessor_step_5_normalizer_processor.safetensors")
            post_path = os.path.join(cand, "policy_postprocessor_step_0_unnormalizer_processor.safetensors")
        else:
            pre_path = post_path = ""
        known_stats = {"count", "max", "mean", "min", "q01", "q10", "q50", "q90", "q99", "std"}
        feature_names: set[str] = {"observation.state", "action"}
        for group in ("input_features", "output_features"):
            vals = getattr(config, group, None)
            if isinstance(vals, dict):
                feature_names.update(str(k) for k in vals.keys())
        grouped: dict[str, dict[str, dict[str, list[torch.Tensor]]]] = {}

        def _collect(path: str) -> dict[str, dict[str, dict[str, list[torch.Tensor]]]]:
            found: dict[str, dict[str, dict[str, list[torch.Tensor]]]] = {}
            if not path or not os.path.isfile(path):
                return found
            try:
                with safe_open(path, framework="pt", device="cpu") as sf:
                    for flat_key in sf.keys():
                        if "." not in flat_key:
                            continue
                        head, stat = flat_key.rsplit(".", 1)
                        if stat not in known_stats:
                            continue
                        feature = None
                        prefix = ""
                        for fname in sorted(feature_names, key=len, reverse=True):
                            if head == fname:
                                feature = fname
                                prefix = ""
                                break
                            if head.endswith("." + fname):
                                feature = fname
                                prefix = head[: -(len(fname) + 1)]
                                break
                        if feature is None:
                            parts = flat_key.rsplit(".", 2)
                            if len(parts) != 3:
                                continue
                            prefix, feature, stat = parts
                        t = sf.get_tensor(flat_key).detach().to(torch.float32)
                        found.setdefault(prefix, {}).setdefault(feature, {}).setdefault(stat, []).append(t)
            except Exception:
                return {}
            return found

        # Prefer the preprocessor stats file (complete feature/stat set), falling
        # back to the postprocessor file only when the preprocessor one is absent/empty.
        grouped = _collect(pre_path)
        if not grouped:
            grouped = _collect(post_path)
        if not grouped:
            return {}
        if any(p.endswith("so100.buffer") for p in grouped):
            prefix = next(p for p in grouped if p.endswith("so100.buffer"))
        elif "" in grouped:
            prefix = ""
        else:
            prefix = sorted(grouped)[0]
        stats: dict = {}
        for feature, stat_map in grouped[prefix].items():
            stats[feature] = {}
            for stat, tensors in stat_map.items():
                if not tensors:
                    continue
                if len(tensors) == 1:
                    stats[feature][stat] = tensors[0]
                else:
                    stats[feature][stat] = torch.stack(tensors, dim=0).mean(dim=0)
        if "action" in stats and "observation.state" not in stats:
            stats["observation.state"] = {k: v.clone() for k, v in stats["action"].items()}
        self.dataset_stats = stats
        self.normalization_source = f"checkpoint:{prefix or 'dataset_stats'}"
        return stats

    def load(self) -> None:
        with self.lock:
            if self.policy is not None:
                return
            t0 = time.time()
            try:
                _configure_rocm_env()
                import torch
                from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
                from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors

                if self.threads > 0:
                    torch.set_num_threads(self.threads)
                if self.device in ("auto", ""):
                    self.device = "cuda" if torch.cuda.is_available() else "cpu"
                self.torch = torch
                # Load the checkpoint config first and override its saved device
                # (community checkpoints may have been trained on e.g. cuda:1).
                try:
                    from lerobot.configs import PreTrainedConfig

                    cfg = PreTrainedConfig.from_pretrained(self.checkpoint)
                except Exception:
                    cfg = None
                if cfg is not None:
                    cfg.device = self.device
                    policy = SmolVLAPolicy.from_pretrained(self.checkpoint, config=cfg)
                else:
                    policy = SmolVLAPolicy.from_pretrained(self.checkpoint)
                policy.to(self.device)
                policy.eval()
                if self.device.startswith("cuda"):
                    try:
                        torch.cuda.synchronize()
                    except Exception:
                        pass
                self.torch = torch
                cfg = policy.config
                cfg.device = self.device
                # Resolve checkpoint feature dimensions / camera keys.
                try:
                    self.state_dim = int(cfg.input_features["observation.state"].shape[0])
                except Exception:
                    self.state_dim = 6
                try:
                    self.action_dim = int(next(iter(cfg.output_features.values())).shape[0])
                except Exception:
                    self.action_dim = self.state_dim
                try:
                    self.image_keys = sorted(k for k in cfg.input_features if k.startswith("observation.images."))
                except Exception:
                    self.image_keys = [
                        "observation.images.camera1",
                        "observation.images.camera2",
                        "observation.images.camera3",
                    ]
                stats = self._load_checkpoint_stats(cfg)
                pre, post = make_smolvla_pre_post_processors(cfg, dataset_stats=stats or None)
                self.policy, self.preprocessor, self.postprocessor = policy, pre, post
                self.chunk_size = int(getattr(cfg, "n_action_steps", 0) or 0)
                self.load_seconds = round(time.time() - t0, 2)
                self.load_error = ""
            except Exception as exc:
                self.policy = None
                self.load_error = f"{type(exc).__name__}: {exc}"
                raise

    def unload(self) -> None:
        with self.lock:
            self.policy = None
            self.preprocessor = None
            self.postprocessor = None
            gc.collect()
            try:
                if self.torch is not None and self.device.startswith("cuda"):
                    self.torch.cuda.empty_cache()
            except Exception:
                pass

    def predict(
        self,
        task: str,
        images: dict[str, Any],
        state: list[float],
        options: dict[str, Any] | None = None,
    ) -> list[list[float]]:
        self.load()
        torch = self.torch
        policy = self.policy
        options = options or {}
        t0 = time.perf_counter()
        # --- State adaptation (any robot DOF -> checkpoint state_dim) --------
        state_arr = np.asarray(state, dtype=np.float32).reshape(-1)
        state_map = options.get("state_map")
        if not isinstance(state_map, list) or len(state_map) != self.state_dim:
            if len(state_arr) == self.state_dim:
                state_map = list(range(self.state_dim))
            elif len(state_arr) == 7 and self.state_dim == 6:
                # SO-101 6-D convention [pan, lift, elbow, wrist_flex, wrist_roll, gripper]
                # mapped onto the B601 7-D order [.., wrist_yaw, wrist_roll, gripper].
                state_map = [0, 1, 2, 3, 5, 6]
            else:
                state_map = list(range(min(len(state_arr), self.state_dim)))
        selected_state = []
        for idx in state_map:
            i = int(idx)
            selected_state.append(float(state_arr[i]) if 0 <= i < len(state_arr) else 0.0)
        while len(selected_state) < self.state_dim:
            selected_state.append(0.0)
        selected_state = torch.tensor(selected_state[: self.state_dim], dtype=torch.float32)
        # --- Camera mapping (request keys -> checkpoint image feature keys) --
        rename = options.get("camera_rename") if isinstance(options.get("camera_rename"), dict) else {}
        mapped_images: dict[str, np.ndarray] = {}
        used_src: set[str] = set()
        for src, rgb in images.items():
            dst = rename.get(src)
            if dst:
                key = dst if dst.startswith("observation.images.") else f"observation.images.{dst}"
            elif f"observation.images.{src}" in self.image_keys:
                key = f"observation.images.{src}"
            else:
                key = None
            if key is None or key not in self.image_keys:
                continue
            mapped_images[key] = np.ascontiguousarray(rgb, dtype=np.uint8)
            used_src.add(src)
        # Positional fallback for unmatched cameras: assign remaining supplied
        # observations (in request order) to the remaining expected slots. This
        # maps e.g. overhead->front when a checkpoint expects front+wrist while
        # keeping an exact wrist match intact.
        missing_keys = [k for k in self.image_keys if k not in mapped_images]
        unmatched = [(src, rgb) for src, rgb in images.items() if src not in used_src]
        for (src, rgb), key in zip(unmatched, missing_keys):
            mapped_images[key] = np.ascontiguousarray(rgb, dtype=np.uint8)
            used_src.add(src)
        # If the checkpoint still expects more cameras than provided, duplicate the
        # first available observation into the missing expected slots.
        for key in self.image_keys:
            if key not in mapped_images and mapped_images:
                mapped_images[key] = next(iter(mapped_images.values()))
        obs: dict[str, Any] = {"task": task, "observation.state": selected_state}
        for key, rgb in mapped_images.items():
            # HWC uint8 -> CHW tensor, matching the processor's expected image layout.
            obs[key] = torch.from_numpy(rgb).permute(2, 0, 1).contiguous()
        batch = self.preprocessor(obs)
        keep = set(self.image_keys) | {
            "observation.state",
            "observation.language.tokens",
            "observation.language.attention_mask",
            "task",
        }
        if isinstance(batch, dict):
            batch = {k: (v.to(self.device) if hasattr(v, "to") else v) for k, v in batch.items() if k in keep}
        with torch.inference_mode():
            actions = policy.predict_action_chunk(batch)
        try:
            actions = self.postprocessor(actions)
        except Exception:
            pass
        if hasattr(actions, "detach"):
            arr = actions.detach().to("cpu").float().numpy()
        else:
            arr = np.asarray(actions, dtype=np.float32)
        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[0]
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        self.inference_count += 1
        self.last_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return [[float(x) for x in row] for row in arr]


def _make_handler(runtime: SmolVLAPolicyRuntime, token: str, max_body_mb: int):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "SmolVLAServer/" + SERVER_VERSION

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write("[vla_server] " + (fmt % args) + "\n")

        def _send(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _authorised(self) -> bool:
            return (not token) or self.headers.get("Authorization", "") == f"Bearer {token}"

        def _health(self) -> dict[str, Any]:
            return {
                "status": "ok",
                "model": "SmolVLA",
                "model_id": runtime.model_id,
                "checkpoint": runtime.checkpoint,
                "loaded": runtime.loaded,
                "load_error": runtime.load_error,
                "device": runtime.device,
                "backend": f"lerobot SmolVLAPolicy ({runtime.device})",
                "ram_mb": _rss_mb(),
                "load_seconds": runtime.load_seconds,
                "inference_count": runtime.inference_count,
                "last_latency_ms": runtime.last_latency_ms,
                "chunk_size": runtime.chunk_size,
                "server_version": SERVER_VERSION,
                "state_dim": getattr(runtime, "state_dim", 0),
                "action_dim": getattr(runtime, "action_dim", 0),
                "image_keys": getattr(runtime, "image_keys", []),
                "normalization_source": getattr(runtime, "normalization_source", "none"),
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
            if length > max_body_mb * 1024 * 1024:
                self._send(413, {"ok": False, "error": {"code": "too_large", "message": "Request body too large."}})
                return
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req = json.loads(raw.decode("utf-8") or "{}")
            except Exception as exc:
                self._send(400, {"ok": False, "error": {"code": "bad_json", "message": str(exc)}})
                return
            if path == "/load":
                if isinstance(req.get("checkpoint"), str) and req["checkpoint"]:
                    runtime.checkpoint = req["checkpoint"]
                    runtime.model_id = req["checkpoint"]
                try:
                    runtime.load()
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
                runtime.unload()
                self._send(200, {"ok": True, **self._health()})
                return
            if path != "/predict":
                self._send(404, {"ok": False, "error": {"code": "not_found", "message": path}})
                return
            task = str(req.get("task", "")).strip()
            state = req.get("state")
            raw_images = req.get("images") or {}
            if not task or not isinstance(raw_images, dict) or not raw_images or not isinstance(state, list):
                self._send(
                    400,
                    {
                        "ok": False,
                        "error": {
                            "code": "invalid_arguments",
                            "message": "Requires task, non-empty images map and state list.",
                        },
                    },
                )
                return
            try:
                from PIL import Image

                images: dict[str, Any] = {}
                for cam, b64 in raw_images.items():
                    data = base64.b64decode(b64, validate=True)
                    images[str(cam)] = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"), dtype=np.uint8)
                state_arr = [float(v) for v in state]
            except Exception as exc:
                self._send(
                    400, {"ok": False, "error": {"code": "invalid_arguments", "message": f"Bad observation: {exc}"}}
                )
                return
            t0 = time.perf_counter()
            try:
                actions = runtime.predict(task, images, state_arr, req.get("options") or {})
            except MemoryError as exc:
                gc.collect()
                self._send(503, {"ok": False, "error": {"code": "out_of_memory", "message": str(exc)}})
                return
            except Exception as exc:
                sys.stderr.write(traceback.format_exc(limit=4) + "\n")
                self._send(
                    500, {"ok": False, "error": {"code": "inference_failed", "message": f"{type(exc).__name__}: {exc}"}}
                )
                return
            self._send(
                200,
                {
                    "ok": True,
                    "actions": actions,
                    "model_id": runtime.model_id,
                    "model": "SmolVLA",
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "ram_mb": _rss_mb(),
                    "done": False,
                    "note": "Action chunk predicted; execution happens on the harness side. Not a success signal.",
                },
            )

    return Handler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SmolVLA action-prediction server (LeRobot)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default="auto", help="auto | cuda | cpu (cuda = ROCm on AMD GPUs)")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--token", default=os.environ.get("ZION_AGENT_VLA_TOKEN", ""))
    parser.add_argument("--max-body-mb", type=int, default=32)
    parser.add_argument("--preload", action="store_true")
    args = parser.parse_args(argv)
    runtime = SmolVLAPolicyRuntime(args.checkpoint, device=args.device, threads=args.threads)
    if args.preload:
        try:
            runtime.load()
            sys.stderr.write(f"[vla_server] model loaded in {runtime.load_seconds}s, rss={_rss_mb()} MB\n")
        except Exception as exc:
            sys.stderr.write(f"[vla_server] preload failed: {type(exc).__name__}: {exc}\n")
    httpd = ThreadingHTTPServer((args.host, args.port), _make_handler(runtime, args.token, args.max_body_mb))
    httpd.daemon_threads = True
    sys.stderr.write(
        f"[vla_server] listening on http://{args.host}:{args.port} (SmolVLA, checkpoint={args.checkpoint})\n"
    )
    sys.stderr.flush()
    try:
        httpd.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        runtime.unload()
    return 0


if __name__ == "__main__":
    sys.exit(main())
