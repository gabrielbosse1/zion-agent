"""Clients of ``scripts/model_server.py``: many tests share one loaded Qwen3.5 and one SAM 3.1.

A graphics card with 8 GB holds each model once. Tests that run side by side therefore ask a server on the
same computer. Training needs the model in its own process and does not use this.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import io
import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from ..perception.base import PerceptionError, ProviderStatus, SegmentationInstance, SegmentationResponse
from ..perception.sam31 import Sam31LocalProvider


class ModelServerError(RuntimeError):
    """The server refused a request or cannot be reached."""


def ask(url: str, path: str, payload: dict[str, Any] | None = None, timeout_s: float = 1800.0) -> dict[str, Any]:
    """One request. Requests wait for each other, so the timeout covers a queue."""
    body = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(url.rstrip("/") + path, body, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as answer:
            return json.loads(answer.read())
    except urllib.error.HTTPError as exc:
        raise ModelServerError(exc.read().decode(errors="replace")[:2000]) from exc
    except OSError as exc:
        raise ModelServerError(f"No model server at {url}: {exc}") from exc


class ServedSam(Sam31LocalProvider):
    """SAM 3.1 of the server, used like a :class:`~.reconstruct.SharedSam`. It never loads the model itself."""

    def __init__(self, url: str, *, cache_size: int = 512):
        info = ask(url, "/health", timeout_s=600)  # the server can be resting to cool the card
        super().__init__(info["sam_dir"], dtype=info["sam_dtype"])
        self.url = url
        self._loaded = True
        # Replay renders the same pixels again: exact image+prompt caching avoids asking SAM twice.
        self._cache: dict[str, SegmentationResponse] = {}
        self.cache_size = max(0, int(cache_size))

    @property
    def is_loaded(self) -> bool:
        """Always true: the server loads the model when it is first asked."""
        return True

    def load(self, *, force: bool = False) -> None:
        """Nothing to do."""

    def unload(self) -> None:
        """Other tests still use the model."""

    release = unload

    def status(self) -> ProviderStatus:
        """What the provider reports, with the server as the place where the model runs."""
        status = super().status()
        status.available, status.loaded = True, True
        status.reason = f"SAM 3.1 on {self.url}"
        return status

    def segment(self, image_rgb: np.ndarray, prompts: list[str], **options: Any) -> SegmentationResponse:
        """Segment one image; it is sent without loss."""
        from PIL import Image

        image, wanted = self._validate_request(image_rgb, prompts)
        png = io.BytesIO()
        Image.fromarray(image, mode="RGB").save(png, format="PNG", compress_level=1)
        settings = {k: v for k, v in options.items() if k != "timeout_s"}
        key = hashlib.sha256(
            image.tobytes() + repr((image.shape, wanted, sorted(settings.items()))).encode()
        ).hexdigest()
        if self.cache_size and key in self._cache:
            return copy.deepcopy(self._cache[key])
        try:
            found = ask(
                self.url,
                "/segment",
                {"image_base64": base64.b64encode(png.getvalue()).decode(), "prompts": wanted, **settings},
            )
        except ModelServerError as exc:
            raise PerceptionError("inference_failed", str(exc)) from exc
        found["instances"] = [SegmentationInstance(**one) for one in found["instances"]]
        response = SegmentationResponse(**found)
        if self.cache_size:
            if len(self._cache) >= self.cache_size:
                self._cache.pop(next(iter(self._cache)))
            self._cache[key] = copy.deepcopy(response)
        return response


class ServedQwen:
    """Stands in for a loaded model in :func:`~.stage_grpo.collect_grpo_rollout`.

    ``adapter`` is a checkpoint folder on the server's computer, or empty for the untrained model.
    """

    def __init__(self, url: str, adapter: str | Path = ""):
        from transformers import AutoTokenizer

        info = ask(url, "/health", timeout_s=30)
        self.url, self.adapter = url, str(Path(adapter).resolve()) if adapter else ""
        self.tokenizer = AutoTokenizer.from_pretrained(info["qwen"], revision=info["qwen_revision"])

    def generate_text(self, prompt: str, **options: Any) -> tuple[str, list[int], list[int]]:
        """Same as ``_generate_text`` for a local model."""
        answer = ask(self.url, "/generate", {"prompt": prompt, "adapter": self.adapter, **options})
        return answer["text"], answer["prompt_ids"], answer["completion_ids"]
