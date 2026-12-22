"""Seeded depth sensor error for simulated cameras.

Rendered depth is exact; a RealSense is not. GRPO can add this error so a policy does not
learn to trust depth to the millimetre. It is off unless configured, and the verifier
never sees it: it reads the simulator's state.

The model is a reduced version of ``arise/perturb/depth.py`` from ARISE-harness
(https://github.com/YolandaXZhu/ARISE-harness, commit 0ea9d87, MIT License, Copyright (c)
the ARISE authors), part of the Berkeley Agentic Robotics Toolkit. Kept: per-episode scale
bias, noise growing with distance squared, and dropouts. Left out: per-surface and stereo
matching errors, which need simulator segmentation or a specific sensor.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..rng import generator

REFERENCE_DISTANCE_M = 1.0


@dataclass(frozen=True)
class DepthError:
    """Error of one episode; the same seed gives the same errors frame by frame.

    Attributes:
        seed: Episode seed.
        noise_m: Standard deviation at one metre; grows with the square of the distance.
        scale: Largest relative scale error; each camera draws one value per episode.
        dropout: Fraction of pixels that report no depth (0).
    """

    seed: int
    noise_m: float = 0.0
    scale: float = 0.0
    dropout: float = 0.0

    def __post_init__(self) -> None:
        if min(self.noise_m, self.scale, self.dropout) < 0 or self.dropout >= 1 or self.scale >= 1:
            raise ValueError(f"Invalid depth error: {self}")

    def apply(self, depth: np.ndarray, camera: str, frame: int) -> np.ndarray:
        """Return what the sensor would report for an exact depth image in metres."""
        scale = 1.0 + generator(self.seed, "depth_scale", camera).uniform(-self.scale, self.scale)
        rng = generator(self.seed, "depth_noise", camera, frame)
        sigma = self.noise_m * (depth / REFERENCE_DISTANCE_M) ** 2
        out = depth * scale + rng.normal(size=depth.shape) * sigma
        out[rng.random(depth.shape) < self.dropout] = 0.0
        return np.where(depth > 0, np.clip(out, 0.0, None), depth).astype(depth.dtype)
