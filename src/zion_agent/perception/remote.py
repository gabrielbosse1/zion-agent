"""Remote SAM 3.1 segmentation client (HTTP/JSON protocol of ``scripts/sam_server.py``).

The remote backend is optional and never required to launch the harness.
Images are sent as base64 JPEG; masks come back as COCO-style RLE so responses
stay small and JSON-serialisable.  Every failure mode (connection refused,
timeout, HTTP error, malformed JSON) is converted to a
:class:`~zion_agent.perception.base.PerceptionError` with a clear code so a
dead or misconfigured server can never crash the local harness.
"""

from __future__ import annotations

import base64
import io
import time
from typing import Any

import numpy as np

from .base import (
    PerceptionError,
    ProviderStatus,
    SegmentationInstance,
    SegmentationProvider,
    SegmentationResponse,
    rle_area,
)

SAM31_MODEL_ID = "facebook/sam3.1 (SAM 3.1, Object Multiplex)"


class RemoteSegmentationProvider(SegmentationProvider):
    """Segmentation provider backed by an HTTP server (ours or compatible).

    Args:
        base_url: Server root URL, e.g. ``http://192.168.1.20:8765``.
        timeout_s: Default request timeout in seconds (inference can be slow on CPU).
        token: Optional bearer token sent as ``Authorization: Bearer <token>``.
        health_timeout_s: Timeout for the quick ``/health`` probe.
        jpeg_quality: JPEG quality used to encode the observation image.
    """

    name = "sam31_remote"
    model_id = SAM31_MODEL_ID
    backend_kind = "remote"
    is_sam31 = True

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8765",
        *,
        timeout_s: float = 120.0,
        token: str | None = None,
        health_timeout_s: float = 3.0,
        jpeg_quality: int = 92,
    ):
        self.base_url = base_url.rstrip("/")
        self.url = self.base_url
        self.timeout_s = float(timeout_s)
        self.token = token
        self.health_timeout_s = float(health_timeout_s)
        self.jpeg_quality = int(jpeg_quality)
        self._loaded = False
        self._last_error = ""
        self._last_latency_ms: float | None = None
        self._last_health: dict[str, Any] = {}

    # -- HTTP helpers ------------------------------------------------------- #

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def _request(
        self, method: str, path: str, payload: dict[str, Any] | None = None, timeout: float | None = None
    ) -> dict[str, Any]:
        """Perform one HTTP JSON request, mapping all failures to ``PerceptionError``."""
        import requests

        url = f"{self.base_url}{path}"
        try:
            if method == "GET":
                resp = requests.get(url, headers=self._headers(), timeout=timeout or self.timeout_s)
            else:
                resp = requests.post(
                    url, headers=self._headers(), json=payload or {}, timeout=timeout or self.timeout_s
                )
        except requests.exceptions.Timeout as exc:
            raise PerceptionError("timeout", f"Segmentation server timed out at {url} ({exc}).") from exc
        except requests.exceptions.ConnectionError as exc:
            raise PerceptionError(
                "unavailable",
                f"Cannot reach segmentation server at {self.base_url}. Is scripts/sam_server.py running? ({exc})",
            ) from exc
        except Exception as exc:
            raise PerceptionError("remote_error", f"Request to {url} failed: {exc}") from exc
        try:
            body = resp.json()
        except Exception:
            body = None
        if resp.status_code >= 400:
            err = (body or {}).get("error") if isinstance(body, dict) else None
            code = err.get("code", "remote_error") if isinstance(err, dict) else "remote_error"
            msg = (
                err.get("message", f"HTTP {resp.status_code}")
                if isinstance(err, dict)
                else f"HTTP {resp.status_code}: {resp.text[:200]}"
            )
            mapped = {
                "timeout": "timeout",
                "invalid_arguments": "invalid_arguments",
                "bad_image": "invalid_arguments",
            }.get(code, code if code in ("unavailable", "out_of_memory") else "remote_error")
            raise PerceptionError(mapped, f"Segmentation server error [{code}] HTTP {resp.status_code}: {msg}")
        if not isinstance(body, dict):
            raise PerceptionError(
                "invalid_response", f"Segmentation server returned non-JSON response (HTTP {resp.status_code})."
            )
        return body

    # -- provider API ------------------------------------------------------- #

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def health(self, timeout: float | None = None) -> dict[str, Any]:
        """Query ``/health``; updates cached model id and load state."""
        body = self._request("GET", "/health", timeout=timeout or self.health_timeout_s)
        self._last_health = body
        self._loaded = bool(body.get("loaded", False))
        if body.get("model_id"):
            self.model_id = str(body["model_id"])
        return body

    def status(self) -> ProviderStatus:
        details: dict[str, Any] = {"url": self.base_url}
        try:
            h = self.health(timeout=self.health_timeout_s)
        except PerceptionError as exc:
            self._last_error = exc.message
            return ProviderStatus(
                name=self.name,
                model_id=self.model_id,
                backend_kind=self.backend_kind,
                available=False,
                loaded=False,
                reason=f"Remote SAM 3.1 server unavailable at {self.base_url}: {exc.message}",
                last_latency_ms=self._last_latency_ms,
                last_error=self._last_error,
                details=details,
            )
        details.update(
            {
                k: h.get(k)
                for k in ("ram_mb", "load_seconds", "inference_count", "device", "backend", "dtype", "model_dir")
            }
        )
        if h.get("load_error"):
            details["load_error"] = h["load_error"]
        reason = (
            f"Remote server healthy at {self.base_url} ({h.get('model', 'segmentation server')}, "
            f"{'loaded' if self._loaded else 'not loaded yet'}, RAM {h.get('ram_mb', '?')} MB)"
        )
        return ProviderStatus(
            name=self.name,
            model_id=self.model_id,
            backend_kind=self.backend_kind,
            available=True,
            loaded=self._loaded,
            reason=reason,
            last_latency_ms=h.get("last_latency_ms") or self._last_latency_ms,
            last_error=self._last_error,
            details=details,
        )

    def load(self, *, force: bool = False) -> None:
        """Ask the server to load the model now (can take minutes on CPU)."""
        try:
            body = self._request("POST", "/load", {}, timeout=max(self.timeout_s, 300.0))
        except PerceptionError as exc:
            self._last_error = exc.message
            raise
        self._loaded = bool(body.get("loaded", True))
        if body.get("model_id"):
            self.model_id = str(body["model_id"])
        self._last_health = body

    def unload(self) -> None:
        """Ask the server to free model memory (errors are recorded, not raised)."""
        try:
            self._request("POST", "/unload", {}, timeout=10.0)
        except PerceptionError as exc:
            self._last_error = exc.message
        self._loaded = False

    def segment(
        self,
        image_rgb: np.ndarray,
        prompts: list[str],
        *,
        box_threshold: float = 0.5,
        mask_threshold: float = 0.5,
        max_masks: int = 8,
        timeout_s: float | None = None,
    ) -> SegmentationResponse:
        """Encode the image, POST ``/segment`` and decode the RLE instances."""
        img, prompt_list = self._validate_request(image_rgb, prompts)
        from PIL import Image

        h, w = img.shape[:2]
        buf = io.BytesIO()
        Image.fromarray(img, mode="RGB").save(buf, format="JPEG", quality=self.jpeg_quality)
        payload = {
            "image_base64": base64.b64encode(buf.getvalue()).decode("ascii"),
            "prompts": prompt_list,
            "box_threshold": float(box_threshold),
            "mask_threshold": float(mask_threshold),
            "max_masks": int(max_masks),
        }
        t0 = time.perf_counter()
        try:
            body = self._request("POST", "/segment", payload, timeout=timeout_s or self.timeout_s)
        except PerceptionError as exc:
            self._last_error = exc.message
            raise
        if not body.get("ok", False):
            err = body.get("error") or {}
            msg = err.get("message", "server reported failure")
            self._last_error = msg
            raise PerceptionError(str(err.get("code", "remote_error")), f"Segmentation server failure: {msg}")
        instances: list[SegmentationInstance] = []
        for i, item in enumerate(body.get("instances") or []):
            try:
                rle = item["mask_rle"]
                size = rle.get("size") or []
                if len(size) != 2:
                    raise ValueError("mask_rle.size must be [h, w]")
                bbox = [float(v) for v in item.get("bbox_xyxy", [0, 0, 0, 0])]
                inst = SegmentationInstance(
                    id=int(item.get("id", i)),
                    label=str(item.get("label", prompt_list[0])),
                    score=float(item.get("score", 0.0)),
                    bbox_xyxy=bbox,
                    area_px=int(item.get("area_px") or rle_area(rle)),
                    centroid_px=[float(v) for v in item.get("centroid_px", [0.0, 0.0])],
                    mask_rle={"size": [int(size[0]), int(size[1])], "counts": [int(c) for c in rle.get("counts", [])]},
                )
            except Exception as exc:
                raise PerceptionError(
                    "invalid_response", f"Malformed instance from segmentation server: {exc}"
                ) from exc
            instances.append(inst)
        latency = float(body.get("latency_ms") or (time.perf_counter() - t0) * 1000.0)
        self._last_latency_ms = round(latency, 2)
        self._last_error = ""
        if body.get("model_id"):
            self.model_id = str(body["model_id"])
        self._loaded = True
        return SegmentationResponse(
            provider=self.name,
            model_id=self.model_id,
            backend_kind=self.backend_kind,
            prompts=prompt_list,
            instances=instances,
            latency_ms=latency,
            image_width=int(body.get("image_width") or w),
            image_height=int(body.get("image_height") or h),
            note=f"Remote segmentation via {self.base_url} (model: {body.get('model', 'unknown')}).",
        )
