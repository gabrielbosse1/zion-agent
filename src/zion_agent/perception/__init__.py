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
from .remote import SAM31_MODEL_ID, RemoteSegmentationProvider  # noqa: F401
