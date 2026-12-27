#!/usr/bin/env python3
"""One Qwen3.5 and one SAM 3.1 on the graphics card, for all tests on this computer.

    python scripts/model_server.py --vram-gb 6.8

Tests then run with ``--server http://127.0.0.1:8770``, several at a time. Requests are answered one after
the other. Each names the training checkpoint it wants, which is swapped into the same model; without one the
untrained model answers. The server ends by itself when nothing has asked for a while.
It listens only on this computer and has no password.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import threading
import time
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def hottest_c() -> float:
    """The hottest place on an AMD card in degrees, or 0 when the computer does not tell."""
    seen = [0.0]
    for label in Path("/sys/class/drm").glob("card*/device/hwmon/hwmon*/temp*_label"):
        try:
            if label.read_text().strip() == "junction":
                seen.append(int(label.with_name(label.name.replace("label", "input")).read_text()) / 1000)
        except (OSError, ValueError):  # a sleeping card cannot be read, and it is not hot
            pass
    return max(seen)


class Models:
    """Both models. Each is loaded at its first request."""

    def __init__(self, model: Any, sam_dir: Path, sam_dtype: str, cool_c: float = 0.0):
        self.model, self.sam_dir, self.sam_dtype = model, sam_dir, sam_dtype
        self.cool_c, self.rested_s = cool_c, 0.0
        self.busy = threading.Lock()
        self.qwen: Any = None
        self.sam: Any = None
        self.adapters: dict[str, Any] = {}
        self.adapter = ""
        self.prompt_cache: Any = None  # what Qwen has read with the present adapter
        self.counts = {"/generate": 0, "/segment": 0}
        self.seconds = {"/generate": 0.0, "/segment": 0.0}
        self.waiting, self.last_used = 0, time.monotonic()

    def health(self) -> dict[str, Any]:
        """What is loaded, how much was done and how full the card is."""
        torch = sys.modules.get("torch")  # comes with the first model
        card = {}
        if torch is not None and torch.cuda.is_available():
            card = {
                "vram_gb": round(torch.cuda.memory_reserved() / 1024**3, 2),
                "peak_vram_gb": round(torch.cuda.max_memory_reserved() / 1024**3, 2),
            }
        return {
            "qwen": self.model.model_id,
            "qwen_revision": self.model.revision,
            "adapter": self.adapter,
            "sam_dir": str(self.sam_dir),
            "sam_dtype": self.sam_dtype,
            "loaded": [n for n, m in (("qwen", self.qwen), ("sam", self.sam)) if m is not None],
            "waiting": self.waiting,
            "answered": self.counts,
            "seconds": {k: round(v, 1) for k, v in self.seconds.items()},
            "rested_seconds": round(self.rested_s, 1),
            **card,
        }

    def _use(self, adapter: str) -> None:
        import torch

        from zion_agent.training.checkpointing import MANIFEST, verify_tool_user
        from zion_agent.training.lora_adapter import adapter_state_dict, load_adapter_state_dict
        from zion_agent.training.qwen35_model import load_qwen35_model

        if self.qwen is None:
            m = self.model
            self.qwen = load_qwen35_model(
                m.model_id,
                m.revision,
                lora_rank=m.lora_rank,
                lora_alpha=m.lora_alpha,
                lora_dropout=0.0,
                include_vision=m.include_vision,
                train_linear_attention=m.train_linear_attention,
                dtype=m.dtype,
                gradient_checkpointing=False,
            )
            self.qwen.model.eval()
            self._rest_between_layers(self.qwen.model)
            state = adapter_state_dict(self.qwen.model)  # a new adapter changes nothing
            self.adapters[""] = {k: v.detach().cpu().clone() for k, v in state.items()}
        if adapter:  # a new run can write other weights to the same folder
            adapter, folder = f"{adapter} {(Path(adapter) / MANIFEST).stat().st_mtime_ns}", adapter
        if adapter not in self.adapters:
            verify_tool_user(Path(folder))
            path = Path(folder) / "adapter_state.pt"
            self.adapters[adapter] = torch.load(path, map_location="cpu", weights_only=True)
        if adapter != self.adapter:
            self.prompt_cache = None
            self.adapter = "?"  # stays if loading breaks off, so that the next request loads again
            load_adapter_state_dict(self.qwen.model, self.adapters[adapter])
            self.adapter = adapter

    def generate(self, prompt: str, adapter: str = "", **options: Any) -> dict[str, Any]:
        """The model's answer to a finished prompt."""
        from zion_agent.training.prompt_cache import PromptCache
        from zion_agent.training.stage_grpo import _generate_text

        self._use(adapter)
        self.prompt_cache = self.prompt_cache or PromptCache()
        text, prompt_ids, completion_ids = _generate_text(self.qwen, prompt, prompt_cache=self.prompt_cache, **options)
        return {"text": text, "prompt_ids": prompt_ids, "completion_ids": completion_ids}

    def segment(self, image_base64: str, prompts: list[str], **options: Any) -> dict[str, Any]:
        """SAM 3.1's answer for one picture."""
        import numpy as np
        from PIL import Image

        from zion_agent.training import chunked_attention
        from zion_agent.training.reconstruct import SharedSam

        if self.sam is None:
            sam = SharedSam(self.sam_dir, dtype=self.sam_dtype)
            sam.load()
            if chunked_attention.needed():
                chunked_attention.install(sam._model)
            self._rest_between_layers(sam._model)
            self.sam = sam
        image = Image.open(io.BytesIO(base64.b64decode(image_base64))).convert("RGB")
        return asdict(self.sam.segment(np.asarray(image), prompts, **options))

    def answer(self, path: str, request: dict[str, Any]) -> dict[str, Any]:
        """Do one request when it is its turn."""
        self.waiting += 1
        try:
            with self.busy:
                self._cool_down()
                started = time.monotonic()
                try:
                    return self.generate(**request) if path == "/generate" else self.segment(**request)
                finally:
                    self._give_back()
                    self.counts[path] += 1
                    self.seconds[path] += time.monotonic() - started
        finally:
            self.waiting -= 1
            self.last_used = time.monotonic()

    def _cool_down(self) -> None:
        """Wait until the card is cool enough to go on."""
        started = time.monotonic()
        while self.cool_c and hottest_c() > self.cool_c:
            time.sleep(0.02)
        self.rested_s += time.monotonic() - started

    def _rest_between_layers(self, network: Any) -> None:
        """Let the card cool between the layers too: one picture at full load can heat it by 40 degrees.

        This only changes when the layers run, not what they calculate.
        """
        import torch

        def wait(*_: Any) -> None:
            torch.cuda.synchronize()  # otherwise the layers wait in a queue and run without a break
            self._cool_down()

        if self.cool_c and torch.cuda.is_available():
            for module in network.modules():
                if isinstance(module, torch.nn.ModuleList) and len(module) >= 4:
                    for layer in module:
                        layer.register_forward_pre_hook(wait)

    @staticmethod
    def _give_back() -> None:
        """Memory that one model no longer uses must be free for the other and for the screen."""
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()


def handler(models: Models) -> type[BaseHTTPRequestHandler]:
    """The HTTP side."""

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            pass

        def do_GET(self) -> None:
            self._send(200, models.health())

        def do_POST(self) -> None:
            if self.path not in models.counts:
                self._send(404, {"error": f"There is no {self.path}."})
                return
            started = time.monotonic()
            try:
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                result = models.answer(self.path, request)
            except Exception as exc:  # one bad request must not end the tests of the others
                print(f"{self.path} failed: {type(exc).__name__}: {exc}", flush=True)
                self._send(500, {"error": f"{type(exc).__name__}: {exc}"})
                return
            tokens = (
                f", {len(result['prompt_ids'])} + {len(result['completion_ids'])} tokens" if "text" in result else ""
            )
            print(f"{self.path} {time.monotonic() - started:.1f} s with waiting{tokens}", flush=True)
            self._send(200, result)

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--config", default=str(ROOT / "configs/training.yaml"), help="for the model's settings")
    parser.add_argument("--dtype", default="", help="of Qwen3.5: bf16 or fp16; default: as in the config")
    parser.add_argument("--sam-dir", default=str(ROOT / "models/sam3.1"))
    parser.add_argument("--sam-dtype", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--vram-gb", type=float, default=0.0, help="use at most this much; 0: no limit")
    parser.add_argument(
        "--cool-c", type=float, default=0.0, help="work only below this temperature of an AMD card; 0: always"
    )
    parser.add_argument("--idle-minutes", type=float, default=30.0, help="end after so long without a request")
    args = parser.parse_args()

    from zion_agent.config import load_config
    from zion_agent.rocm import configure_rocm_env

    configure_rocm_env()
    import torch

    if args.vram_gb and torch.cuda.is_available():
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.vram_gb * 1024**3 / total))
    model = load_config(args.config).training.model
    model.dtype = args.dtype or model.dtype
    models = Models(model, Path(os.path.realpath(args.sam_dir)), args.sam_dtype, args.cool_c)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler(models))
    server.daemon_threads = True

    def end_when_idle() -> None:
        while models.waiting or time.monotonic() - models.last_used < args.idle_minutes * 60:
            time.sleep(5)
        print("nothing to do, ending", flush=True)
        server.shutdown()

    threading.Thread(target=end_when_idle, daemon=True).start()
    print(f"listening on http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
