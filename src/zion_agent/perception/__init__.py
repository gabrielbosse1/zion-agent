"""Perception: SAM 3.1 providers, spatial reasoning and overlays."""

from .base import (  # noqa: F401
    PerceptionError,
    ProviderStatus,
    SegmentationInstance,
    SegmentationProvider,
    SegmentationResponse,
    rle_decode,
    rle_encode,
)
from .remote import RemoteSegmentationProvider, SAM31_MODEL_ID  # noqa: F401
