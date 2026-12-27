"""The shortcut for the distance to the surroundings gives the same answer as measuring every pair."""

from __future__ import annotations

import numpy as np
import pytest

from zion_agent.sim.engine import MuJoCoEngine


@pytest.mark.parametrize("scene", ["room_kitchen", "bench_drawer"])
def test_the_shortcut_finds_the_smallest_distance(scene):
    import mujoco

    engine = MuJoCoEngine(scene)
    try:
        rng = np.random.default_rng(0)
        moving = [g for g in engine._robot_geoms if not engine._is_base_body(engine._geom_body_name(g))]
        fixed, seen = sorted(engine._static_env_geoms()), set()
        for _ in range(8):
            for joint in engine.arm_joints:
                low, high = engine._limits_deg[joint]
                engine.data.qpos[engine._qpos_adr[joint]] = np.radians(rng.uniform(low, high) * 0.6)
            mujoco.mj_forward(engine.model, engine.data)
            line = np.zeros(6)
            each = [mujoco.mj_geomDistance(engine.model, engine.data, a, b, 0.15, line) for a in moving for b in fixed]
            assert engine._least_distance(moving, fixed, 0.15) == pytest.approx(min(each), abs=1e-6)
            seen.add(round(min(each), 3))
        assert len(seen) > 2  # the poses really differ in how near they are
        assert engine._least_distance([], fixed, 0.15) is None
    finally:
        engine.close()
