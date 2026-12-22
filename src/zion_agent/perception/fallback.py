"""Explicit classical colour-region segmenter — **NOT SAM 3.1**.

This backend exists so the perception pipeline, UI overlay and spatial
reasoning can be exercised when no SAM 3.1 weights/server are available.  It
performs no semantic recognition: it finds connected, saturated colour regions
and labels them ``region_0``, ``region_1``, ...  Text prompts are accepted only
for interface compatibility and are reported as ignored in ``note``.  Every
response and UI status clearly identifies it as a fallback, never as SAM 3.1.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from .base import (
    ProviderStatus,
    SegmentationInstance,
    SegmentationProvider,
    SegmentationResponse,
    rle_encode,
)

FALLBACK_MODEL_ID = "classical-colour-regions (NOT SAM 3.1)"
FALLBACK_NOTE = (
    "Fallback colour-region segmenter, NOT SAM 3.1. No semantic recognition: "
    "text prompts are ignored and labels are anonymous region ids."
)


class FallbackColorSegmenter(SegmentationProvider):
    """Connected colour-region segmenter (explicit fallback, not a neural model).

    Args:
        min_area_fraction: Minimum region area as a fraction of the image.
        max_regions: Maximum number of regions returned per request.
        work_max_dim: Images are downscaled to this max dimension for
            connected-component analysis, then masks are upsampled.
        saturation_min: Minimum HSV saturation (0..1) for a pixel to be part
            of a coloured region.
        value_min: Minimum HSV value (brightness).
    """

    name = "fallback_colour"
    model_id = FALLBACK_MODEL_ID
    backend_kind = "fallback"
    is_sam31 = False

    def __init__(
        self,
        *,
        min_area_fraction: float = 0.0012,
        max_regions: int = 8,
        work_max_dim: int = 160,
        saturation_min: float = 0.45,
        value_min: float = 0.22,
    ):
        self.min_area_fraction = float(min_area_fraction)
        self.max_regions = int(max_regions)
        self.work_max_dim = int(work_max_dim)
        self.saturation_min = float(saturation_min)
        self.value_min = float(value_min)
        self._last_latency_ms: float | None = None
        self._loaded = True

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self, *, force: bool = False) -> None:
        self._loaded = True

    def unload(self) -> None:
        # Nothing to free beyond the tiny configuration state.
        self._loaded = True

    def status(self) -> ProviderStatus:
        return ProviderStatus(
            name=self.name,
            model_id=self.model_id,
            backend_kind=self.backend_kind,
            available=True,
            loaded=True,
            reason="Explicitly selected fallback. NOT SAM 3.1: no semantic/text-prompt recognition.",
            memory_mb_estimate=0.0,
            last_latency_ms=self._last_latency_ms,
            details={"note": FALLBACK_NOTE, "is_sam31": False},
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
        t0 = time.perf_counter()
        h, w = img.shape[:2]
        scale = min(1.0, self.work_max_dim / float(max(h, w)))
        sw, sh = max(8, int(round(w * scale))), max(8, int(round(h * scale)))
        from PIL import Image

        small = np.asarray(Image.fromarray(img).resize((sw, sh), Image.BILINEAR), dtype=np.uint8)
        hsv = _rgb_to_hsv(small)
        hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        colored = (sat >= self.saturation_min) & (val >= self.value_min)
        # Quantise hue into 12 bins (30 degrees) and value into 2 levels.
        hue_bin = np.minimum((hue * 12.0).astype(np.int32), 11)
        val_bin = (val > 0.65).astype(np.int32)
        group_id = np.where(colored, hue_bin * 2 + val_bin, -1)
        min_area = max(4, int(self.min_area_fraction * sw * sh))
        regions: list[dict[str, Any]] = []
        for gid in np.unique(group_id):
            if gid < 0:
                continue
            comp_mask = group_id == gid
            for comp in _connected_components(comp_mask):
                area = int(comp.sum())
                if area < min_area:
                    continue
                ys, xs = np.nonzero(comp)
                regions.append({"mask": comp, "area": area, "bbox": (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)})
        regions.sort(key=lambda r: -r["area"])
        limit = max(1, min(int(max_masks), self.max_regions))
        instances: list[SegmentationInstance] = []
        for i, reg in enumerate(regions[:limit]):
            mask_small = reg["mask"]
            mask_full = (
                np.asarray(Image.fromarray(mask_small.astype(np.uint8) * 255).resize((w, h), Image.NEAREST)) > 127
            )
            if not mask_full.any():
                continue
            ys, xs = np.nonzero(mask_full)
            x1, y1, x2, y2 = float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)
            instances.append(
                SegmentationInstance(
                    id=i,
                    label=f"region_{i}",
                    score=float(reg["area"]) / float(sw * sh),
                    bbox_xyxy=[x1, y1, x2, y2],
                    area_px=int(mask_full.sum()),
                    centroid_px=[float(xs.mean()), float(ys.mean())],
                    mask_rle=rle_encode(mask_full),
                )
            )
        latency = (time.perf_counter() - t0) * 1000.0
        self._last_latency_ms = round(latency, 2)
        return SegmentationResponse(
            provider=self.name,
            model_id=self.model_id,
            backend_kind=self.backend_kind,
            prompts=prompt_list,
            instances=instances,
            latency_ms=latency,
            image_width=w,
            image_height=h,
            note=FALLBACK_NOTE + "  Score = region area fraction; prompts ignored.",
        )


def _rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """Vectorised RGB (uint8 HxWx3) -> HSV with H in [0,1), S,V in [0,1]."""
    arr = rgb.astype(np.float32) / 255.0
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    mx = arr.max(axis=-1)
    mn = arr.min(axis=-1)
    diff = mx - mn
    h = np.zeros_like(mx)
    nz = diff > 1e-8
    rmax = nz & (mx == r)
    gmax = nz & (mx == g) & ~rmax
    bmax = nz & ~rmax & ~gmax
    h[rmax] = ((g[rmax] - b[rmax]) / diff[rmax]) % 6.0
    h[gmax] = (b[gmax] - r[gmax]) / diff[gmax] + 2.0
    h[bmax] = (r[bmax] - g[bmax]) / diff[bmax] + 4.0
    h = h / 6.0
    s = np.where(mx > 1e-8, diff / np.maximum(mx, 1e-8), 0.0)
    return np.stack([h, s, mx], axis=-1)


def _connected_components(mask: np.ndarray) -> list[np.ndarray]:
    """4-connected component labelling returning boolean masks (small images only)."""
    h, w = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    out: list[np.ndarray] = []
    ys_all, xs_all = np.nonzero(mask)
    for sy, sx in zip(ys_all.tolist(), xs_all.tolist()):
        if visited[sy, sx]:
            continue
        comp = np.zeros_like(mask, dtype=bool)
        stack = [(sy, sx)]
        visited[sy, sx] = True
        while stack:
            y, x = stack.pop()
            comp[y, x] = True
            if y > 0 and mask[y - 1, x] and not visited[y - 1, x]:
                visited[y - 1, x] = True
                stack.append((y - 1, x))
            if y + 1 < h and mask[y + 1, x] and not visited[y + 1, x]:
                visited[y + 1, x] = True
                stack.append((y + 1, x))
            if x > 0 and mask[y, x - 1] and not visited[y, x - 1]:
                visited[y, x - 1] = True
                stack.append((y, x - 1))
            if x + 1 < w and mask[y, x + 1] and not visited[y, x + 1]:
                visited[y, x + 1] = True
                stack.append((y, x + 1))
        out.append(comp)
    return out
