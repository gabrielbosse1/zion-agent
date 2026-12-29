"""Provider-independent segmentation interface.

SAM 3.1 is the primary supported perception model.  Every backend (local
transformers, local subprocess server, remote/self-hosted server, the explicit
classical fallback, the mock) implements :class:`SegmentationProvider` and
returns the same :class:`SegmentationResponse` structure so tools, the UI and
future LLM providers never depend on a specific backend.

Masks are returned as COCO-style uncompressed RLE (column-major) which is
compact for JSON transport and can be decoded to a boolean image.  The harness
never substitutes another model silently: each response carries ``provider``,
``model_id`` and ``backend_kind``, and the fallback/mock are clearly labelled
"NOT SAM 3.1".
"""

from __future__ import annotations

import abc
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


class PerceptionError(Exception):
    """Structured perception error.

    Codes: ``unavailable``, ``not_loaded``, ``incompatible`` (resource check
    failed), ``inference_failed``, ``timeout``, ``remote_error``,
    ``invalid_response``, ``invalid_arguments``.
    """

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}


# --------------------------------------------------------------------------- #
# RLE mask encoding (COCO-style, column-major, starts with a zero run)
# --------------------------------------------------------------------------- #


def rle_encode(mask: np.ndarray) -> dict[str, Any]:
    """Encode a 2-D boolean mask as COCO-style uncompressed RLE.

    Returns:
        ``{"size": [height, width], "counts": [int, ...]}`` where counts are
        run lengths in column-major (Fortran) order starting with zeros.
    """
    m = np.asarray(mask).astype(bool)
    if m.ndim != 2:
        raise ValueError("rle_encode expects a 2-D mask")
    h, w = m.shape
    flat = m.ravel(order="F")
    counts: list[int] = []
    if flat.size == 0:
        return {"size": [h, w], "counts": []}
    changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    boundaries = np.concatenate(([0], changes, [flat.size]))
    lengths = np.diff(boundaries)
    # RLE always starts with a zero-run; prepend an empty run if the first pixel is foreground.
    if flat[0]:
        counts.append(0)
    counts.extend(int(x) for x in lengths)
    return {"size": [h, w], "counts": counts}


def rle_decode(rle: dict[str, Any]) -> np.ndarray:
    """Decode COCO-style uncompressed RLE into a boolean ``(H, W)`` mask."""
    size = rle.get("size")
    counts = rle.get("counts") or []
    if not size or len(size) != 2:
        raise ValueError("RLE is missing 'size'")
    h, w = int(size[0]), int(size[1])
    flat = np.zeros(h * w, dtype=bool)
    pos = 0
    val = False
    for c in counts:
        c = int(c)
        if c < 0 or pos + c > flat.size:
            raise ValueError("RLE counts do not match mask size")
        if val and c:
            flat[pos : pos + c] = True
        pos += c
        val = not val
    if pos != flat.size:
        raise ValueError(f"RLE counts cover {pos} pixels, expected {flat.size}")
    return flat.reshape((h, w), order="F")


def rle_area(rle: dict[str, Any]) -> int:
    """Number of foreground pixels in an RLE mask (O(len(counts)))."""
    counts = rle.get("counts") or []
    # Foreground runs are indexes 1, 3, 5, ... (index 0 is a zero run).
    return int(sum(int(c) for i, c in enumerate(counts) if i % 2 == 1))


# --------------------------------------------------------------------------- #
# Result data types
# --------------------------------------------------------------------------- #


@dataclass
class SegmentationInstance:
    """One segmented object instance.

    Attributes:
        id: Index within the response.
        label: Prompt text that produced the instance (semantic label).
        score: Model confidence score (for the classical fallback this is the
            region's area fraction, not a detection confidence).
        bbox_xyxy: Bounding box ``[x1, y1, x2, y2]`` in pixels of the input image.
        area_px: Foreground pixel count.
        centroid_px: ``[x, y]`` mask centroid in input-image pixels.
        mask_rle: Compact mask (see :func:`rle_encode`).
        spatial: Optional 3-D spatial information (see
            :func:`zion_agent.perception.spatial.compute_spatial`).
        pose: Optional 2.5-D pose and grasp suggestion (see
            :func:`zion_agent.perception.spatial.build_pose_and_grasp`): yaw, footprint
            size, top height, predicted grasp width, world grasp point and candidate
            approach pitch/yaw pairs.
    """

    id: int
    label: str
    score: float
    bbox_xyxy: list[float]
    area_px: int
    centroid_px: list[float]
    mask_rle: dict[str, Any]
    spatial: dict[str, Any] | None = None
    pose: dict[str, Any] | None = None

    def to_dict(self, include_rle: bool = True, include_spatial: bool = True) -> dict[str, Any]:
        d = {
            "id": self.id,
            "label": self.label,
            "score": round(float(self.score), 4),
            "bbox_xyxy": [round(float(v), 2) for v in self.bbox_xyxy],
            "area_px": int(self.area_px),
            "centroid_px": [round(float(v), 2) for v in self.centroid_px],
        }
        if include_rle:
            d["mask_rle"] = self.mask_rle
        if include_spatial:
            d["spatial"] = self.spatial
            if self.pose is not None:
                d["pose"] = self.pose
                d["grasp_suggestion"] = self.pose.get("grasp_suggestion")
        return d


@dataclass
class SegmentationResponse:
    """Result of one segmentation request."""

    provider: str
    model_id: str
    backend_kind: str
    prompts: list[str]
    instances: list[SegmentationInstance] = field(default_factory=list)
    latency_ms: float = 0.0
    image_width: int = 0
    image_height: int = 0
    note: str = ""
    created_at: float = field(default_factory=time.time)

    @property
    def instance_count(self) -> int:
        return len(self.instances)

    def to_dict(self, include_rle: bool = True, include_spatial: bool = True) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model_id": self.model_id,
            "backend_kind": self.backend_kind,
            "prompts": list(self.prompts),
            "latency_ms": round(float(self.latency_ms), 2),
            "image_width": self.image_width,
            "image_height": self.image_height,
            "instance_count": self.instance_count,
            "instances": [i.to_dict(include_rle=include_rle, include_spatial=include_spatial) for i in self.instances],
            "note": self.note,
            "created_at": self.created_at,
        }


def is_sam31_provider(provider: Any) -> bool:
    """Whether ``provider`` is an actual SAM 3.1 backend (fallback/mock/unknown are rejected)."""
    if provider is None:
        return False
    flag = getattr(provider, "is_sam31", None)
    if flag is not None:
        return bool(flag)
    status = getattr(provider, "status", None)
    if callable(status):
        try:
            state = status()
        except Exception:
            return False
        if hasattr(state, "is_sam31"):
            return bool(getattr(state, "is_sam31"))
        if isinstance(state, dict):
            return bool(state.get("is_sam31") or (state.get("details") or {}).get("is_sam31"))
    return False


@dataclass
class ProviderStatus:
    """Status of a segmentation provider for the UI and tools."""

    name: str
    model_id: str
    backend_kind: str
    available: bool
    loaded: bool
    reason: str = ""
    memory_mb_estimate: float = 0.0
    last_latency_ms: float | None = None
    last_error: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------- #
# Provider interface
# --------------------------------------------------------------------------- #


class SegmentationProvider(abc.ABC):
    """Abstract segmentation backend.

    Lifecycle: ``load()`` may allocate model memory; ``unload()`` must release
    it; ``segment()`` may lazily load.  Implementations must raise
    :class:`PerceptionError` with a clear code instead of crashing or silently
    falling back to another model.
    """

    name: str = "provider"
    model_id: str = "unknown"
    backend_kind: str = "unknown"  # local_cpu | local_subprocess | remote | fallback | mock
    is_sam31: bool = False

    @property
    @abc.abstractmethod
    def is_loaded(self) -> bool:
        """True if model resources are currently allocated."""

    @abc.abstractmethod
    def load(self, *, force: bool = False) -> None:
        """Allocate resources / validate availability (raise PerceptionError)."""

    @abc.abstractmethod
    def unload(self) -> None:
        """Release all model memory (idempotent)."""

    @abc.abstractmethod
    def status(self) -> ProviderStatus:
        """Return current availability/load status without loading the model."""

    @abc.abstractmethod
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
        """Segment ``prompts`` in ``image_rgb`` (HxWx3 uint8)."""

    # -- helpers ------------------------------------------------------------ #

    @staticmethod
    def _validate_request(image_rgb: np.ndarray, prompts: list[str]) -> tuple[np.ndarray, list[str]]:
        img = np.asarray(image_rgb)
        if img.ndim != 3 or img.shape[2] != 3:
            raise PerceptionError("invalid_arguments", "image_rgb must have shape (H, W, 3).")
        if not prompts or not all(isinstance(p, str) and p.strip() for p in prompts):
            raise PerceptionError("invalid_arguments", "prompts must be a non-empty list of non-empty strings.")
        return img.astype(np.uint8, copy=False), [p.strip() for p in prompts]

    @staticmethod
    def _instances_from_arrays(
        masks: Any, boxes: Any, scores: Any, labels: list[str], image_hw: tuple[int, int], max_masks: int
    ) -> list[SegmentationInstance]:
        """Convert arrays returned by a backend into instances with RLE masks."""
        h, w = image_hw
        insts: list[SegmentationInstance] = []
        masks_np = (
            np.asarray(masks, dtype=bool) if masks is not None and len(masks) else np.zeros((0, h, w), dtype=bool)
        )
        boxes_np = (
            np.asarray(boxes, dtype=float).reshape(-1, 4) if boxes is not None and len(boxes) else np.zeros((0, 4))
        )
        scores_np = (
            np.asarray(scores, dtype=float).reshape(-1) if scores is not None and len(scores) else np.zeros((0,))
        )
        n = min(len(scores_np), len(boxes_np), len(masks_np))
        order = np.argsort(-scores_np[:n]) if n else np.array([], dtype=int)
        for idx in order:
            if len(insts) >= max_masks:
                break
            mask = masks_np[int(idx)].astype(bool)
            if mask.shape != (h, w):
                from PIL import Image

                mask = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize((w, h), Image.NEAREST)) > 127
            area = int(mask.sum())
            if area == 0:
                continue
            ys, xs = np.nonzero(mask)
            centroid = [float(xs.mean()), float(ys.mean())]
            insts.append(
                SegmentationInstance(
                    id=len(insts),
                    label=labels[0] if len(labels) == 1 else ",".join(labels),
                    score=float(scores_np[int(idx)]),
                    bbox_xyxy=[float(v) for v in boxes_np[int(idx)]],
                    area_px=area,
                    centroid_px=centroid,
                    mask_rle=rle_encode(mask),
                )
            )
        return insts
