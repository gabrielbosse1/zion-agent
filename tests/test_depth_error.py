"""The simulated error of a depth camera."""

import numpy as np
import pytest

from zion_agent.cameras.depth_error import DepthError


def test_depth_error_is_seeded_and_optional():
    depth = np.full((40, 40), 2.0, dtype=np.float32)
    depth[0, 0] = 0.0  # already missing
    error = DepthError(seed=1, noise_m=0.002, scale=0.01, dropout=0.1)
    out = error.apply(depth, "overhead", 0)
    assert np.array_equal(out, error.apply(depth, "overhead", 0))
    assert not np.array_equal(out, error.apply(depth, "overhead", 1))
    assert not np.array_equal(out, error.apply(depth, "wrist", 0))
    kept = out[out > 0]
    assert 0.8 < kept.size / depth.size < 0.97 and out[0, 0] == 0
    assert 0.004 < kept.std() < 0.012 and abs(kept.mean() - 2.0) < 0.03
    assert np.array_equal(DepthError(seed=1).apply(depth, "overhead", 0), depth)
    with pytest.raises(ValueError):
        DepthError(seed=1, dropout=1.0)
