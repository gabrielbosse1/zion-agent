"""Deterministic mock segmentation provider for unit and integration tests.

It is only used when explicitly configured (never selected by ``auto`` and not
offered in the UI).  It derives one synthetic ellipse per prompt from a hash of
the prompt, so tests are reproducible and do not require model weights.
"""

from __future__ import annotations

import hashlib
import time
from typing import Any

import numpy as np

from .base import (
    PerceptionError,
    ProviderStatus,
    SegmentationInstance,
    SegmentationProvider,
    SegmentationResponse,
    rle_encode,
)


class MockSegmentationProvider(SegmentationProvider):
    """Deterministic fake segmenter.

    Args:
        model_id: Label reported in responses (default clearly marks it as mock).
        score: Fixed confidence score for generated instances.
        fail_with: Optional :class:`~zion_agent.perception.base.PerceptionError`
            to raise from :meth:`segment` (used to test error handling).
    """

    name = "mock"
    backend_kind = "mock"
    is_sam31 = False

    def __init__(self, model_id: str = "mock-segmenter (NOT SAM 3.1)", score: float = 0.9):
        self.model_id = model_id
        self.score = float(score)
        self.fail_with: Exception | None = None
        self.calls: list[dict[str, Any]] = []
        self._loaded = False
        self.load_calls = 0
        self.unload_calls = 0

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self, *, force: bool = False) -> None:
        self.load_calls += 1
        self._loaded = True

    def unload(self) -> None:
        self.unload_calls += 1
        self._loaded = False

    def status(self) -> ProviderStatus:
        return ProviderStatus(
            name=self.name,
            model_id=self.model_id,
            backend_kind=self.backend_kind,
            available=True,
            loaded=self._loaded,
            reason="mock provider for tests (NOT SAM 3.1)",
        )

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
        img, prompt_list = self._validate_request(image_rgb, prompts)
        if self.fail_with is not None:
            raise self.fail_with
        t0 = time.perf_counter()
        h, w = img.shape[:2]
        self.calls.append({"prompts": prompt_list, "width": w, "height": h, "box_threshold": box_threshold})
        instances: list[SegmentationInstance] = []
        n = min(len(prompt_list), max(1, int(max_masks)))
        for i in range(n):
            prompt = prompt_list[i]
            digest = hashlib.sha256(prompt.encode("utf-8")).digest()
            # Place an ellipse inside a grid cell; the prompt hash chooses size/offset.
            cell_w = w / max(1, n)
            cx = cell_w * (i + 0.5) + (digest[0] / 255.0 - 0.5) * cell_w * 0.2
            cy = h * (0.45 + (digest[1] / 255.0 - 0.5) * 0.3)
            rx = max(4.0, w * 0.06 + (digest[2] / 255.0) * w * 0.05)
            ry = max(4.0, h * 0.08 + (digest[3] / 255.0) * h * 0.06)
            yy, xx = np.mgrid[0:h, 0:w]
            mask = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0
            if not mask.any():
                continue
            ys, xs = np.nonzero(mask)
            instances.append(
                SegmentationInstance(
                    id=len(instances),
                    label=prompt,
                    score=self.score,
                    bbox_xyxy=[float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)],
                    area_px=int(mask.sum()),
                    centroid_px=[float(xs.mean()), float(ys.mean())],
                    mask_rle=rle_encode(mask),
                )
            )
        latency = (time.perf_counter() - t0) * 1000.0
        return SegmentationResponse(
            provider=self.name,
            model_id=self.model_id,
            backend_kind=self.backend_kind,
            prompts=prompt_list,
            instances=instances,
            latency_ms=latency,
            image_width=w,
            image_height=h,
            note="Mock segmentation for tests (NOT SAM 3.1).",
        )


class UnavailableSegmentationProvider(SegmentationProvider):
    """Placeholder provider used when no backend can be selected."""

    name = "unavailable"
    model_id = "none"
    backend_kind = "unavailable"
    is_sam31 = False

    def __init__(self, reason: str = "No segmentation provider configured."):
        self.reason = reason

    @property
    def is_loaded(self) -> bool:
        return False

    def load(self, *, force: bool = False) -> None:
        raise PerceptionError("unavailable", self.reason)

    def unload(self) -> None:
        return None

    def status(self) -> ProviderStatus:
        return ProviderStatus(
            name=self.name,
            model_id=self.model_id,
            backend_kind=self.backend_kind,
            available=False,
            loaded=False,
            reason=self.reason,
        )

    def segment(self, image_rgb: np.ndarray, prompts: list[str], **kwargs: Any) -> SegmentationResponse:
        raise PerceptionError("unavailable", self.reason)
