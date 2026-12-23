"""Test doubles shared by the test-suite.

``GroundTruthSegmentationProvider`` lives ONLY in tests.  It behaves like an
ideal semantic segmenter by reading MuJoCo's segmentation renderer, which
gives it object *masks* but no coordinates or privileged 3-D data.  It exists
so the demonstration backend, perception pipeline and integration tests can be
exercised end-to-end without downloading SAM 3.1 weights.  It is never
imported by the application code.
"""

from __future__ import annotations

import threading
from typing import Any

import numpy as np

from zion_agent.perception.base import (
    ProviderStatus,
    SegmentationInstance,
    SegmentationProvider,
    SegmentationResponse,
)

# Very small test-only vocabulary mapping prompt words to scene body names.
_KEYWORDS: list[tuple[tuple[str, ...], str]] = [
    (("red",), "red_cube"),
    (("blue",), "blue_block"),
    (("yellow",), "yellow_cylinder"),
    (("bin", "green", "container", "box"), "bin"),
    (("cube", "block"), "red_cube"),
]


def body_for_prompt(prompt: str) -> str | None:
    p = prompt.lower()
    for words, body in _KEYWORDS:
        if any(w in p for w in words):
            return body
    return None


class GroundTruthSegmentationProvider(SegmentationProvider):
    """Ideal semantic segmenter backed by MuJoCo segmentation rendering (tests only)."""

    name = "ground_truth_test_double"
    model_id = "test double (ground-truth masks, NOT SAM 3.1)"
    backend_kind = "mock"
    is_sam31 = False

    def __init__(self, engine: Any, camera: str = "overhead_rgb"):
        self.engine = engine
        self.camera = camera
        self._loaded = True
        self._lock = threading.Lock()
        self.calls: list[dict[str, Any]] = []
        self.fail_next: Exception | None = None

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self, *, force: bool = False) -> None:
        self._loaded = True

    def unload(self) -> None:
        pass

    def status(self) -> ProviderStatus:
        return ProviderStatus(
            name=self.name,
            model_id=self.model_id,
            backend_kind=self.backend_kind,
            available=True,
            loaded=True,
            reason="test double",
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
        if self.fail_next is not None:
            exc, self.fail_next = self.fail_next, None
            raise exc
        h, w = img.shape[:2]
        with self._lock:
            self.calls.append({"prompts": prompt_list, "width": w, "height": h})
            ids, id_to_body = self.engine.render_segmentation(self.camera, w, h)
        instances: list[SegmentationInstance] = []
        for prompt in prompt_list:
            body = body_for_prompt(prompt)
            if body is None:
                continue
            geom_ids = [gid for gid, name in id_to_body.items() if name == body]
            if not geom_ids:
                continue
            mask = np.isin(ids, geom_ids)
            if not mask.any():
                continue
            ys, xs = np.nonzero(mask)
            instances.append(
                SegmentationInstance(
                    id=len(instances),
                    label=prompt,
                    score=0.95,
                    bbox_xyxy=[float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)],
                    area_px=int(mask.sum()),
                    centroid_px=[float(xs.mean()), float(ys.mean())],
                    mask_rle=_rle(mask),
                )
            )
            if len(instances) >= max_masks:
                break
        return SegmentationResponse(
            provider=self.name,
            model_id=self.model_id,
            backend_kind=self.backend_kind,
            prompts=prompt_list,
            instances=instances,
            latency_ms=1.0,
            image_width=w,
            image_height=h,
            note="Test double: ground-truth masks from the simulator renderer (NOT SAM 3.1).",
        )


def _rle(mask: np.ndarray) -> dict[str, Any]:
    from zion_agent.perception.base import rle_encode

    return rle_encode(mask)


class GroundTruthPerceptionManager:
    """Minimal PerceptionManager stand-in exposing ``segment_rgb``/``status`` for tests."""

    def __init__(self, provider: SegmentationProvider):
        self.provider = provider

    def status(self) -> dict[str, Any]:
        st = self.provider.status().to_dict()
        st["is_sam31"] = False
        return st

    def segment_rgb(self, rgb, prompts, **kwargs):
        return self.provider.segment(rgb, [prompts] if isinstance(prompts, str) else list(prompts), **kwargs)
