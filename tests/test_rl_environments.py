"""Every available RL environment: contract, reproducibility, reward and termination.

Actions are random or zero on purpose. These tests prove that an environment works, not
that a task can be solved, and produce no demonstrations.
"""

import numpy as np
import pytest

from zion_agent.cameras.depth_error import DepthError
from zion_agent.rl import available_environments, make_env

pytestmark = pytest.mark.integration
ENVIRONMENTS = available_environments()
READY = [e for e in ENVIRONMENTS if e["available"]]


def build(entry, **options):
    if entry["scene"] != "dm_control":
        options.update(width=48, height=32, include_camera=False)
    return make_env(entry["task"], entry["robot_model"], max_episode_steps=4, **options)


def episode(env, seed):
    """Observations and rewards of one seeded random episode, run to its end."""
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed)
    trace = [np.concatenate([np.ravel(obs[k]) for k in sorted(obs)])]
    for step in range(1, 5):
        obs, reward, terminated, truncated, info = env.step(rng.uniform(-1, 1, env.action_space.shape))
        assert env.observation_space.contains(obs)
        assert np.isfinite(reward) and info["reward_terms"] and isinstance(info["success"], bool)
        trace.append(np.append(np.concatenate([np.ravel(obs[k]) for k in sorted(obs)]), reward))
        if terminated or truncated:
            break
    assert terminated or (truncated and step == 4)
    return np.concatenate(trace)


@pytest.mark.parametrize("entry", READY, ids=[e["env_id"] for e in READY])
def test_environment_contract_and_reproducibility(entry):
    env = build(entry)
    try:
        assert env.action_space.contains(np.zeros(env.action_space.shape))
        first = episode(env, 3)
        assert np.array_equal(first, episode(env, 3)), "the same seed must give the same episode"
        assert not np.array_equal(first, episode(env, 4)), "another seed must give another episode"
        with pytest.raises(ValueError):
            env.step(np.zeros(env.action_dim + 1))
    finally:
        env.close()


def test_running_out_of_time_is_a_failure_and_reaching_the_goal_early_is_not():
    env = make_env("reach", "rebot_b601_rs", max_episode_steps=4, width=48, height=32, randomize=False)
    still = np.zeros(env.action_dim)
    try:
        env.reset(seed=3, options={"reach_target": [5.0, 0.0, 0.0]})
        steps = [env.step(still) for _ in range(4)]
        assert [s[4]["failed"] for s in steps] == [False, False, False, True] and steps[-1][3]
        assert [s[4]["reward_terms"]["failure"] for s in steps] == [0.0, 0.0, 0.0, -1.0]
        assert all(s[4]["reward_terms"]["speed"] == 0.0 for s in steps)
        tcp = env.get_ground_truth_state()["tcp_pose"]["position"]
        env.reset(seed=3, options={"reach_target": tcp})
        _, reward, terminated, _, info = env.step(still)
        assert terminated and not info["failed"] and info["reward_terms"]["speed"] == pytest.approx(1.5)
        assert reward > 5.0
    finally:
        env.close()


def test_unavailable_environments_say_why():
    assert len(READY) > 100
    assert all(e["reason"] for e in ENVIRONMENTS if not e["available"])


def test_control_suite_is_installed_in_ci():
    """The suite is optional for users but must never be skipped silently here."""
    import os

    if not os.environ.get("CI"):
        pytest.skip("optional dependency")
    assert sum(e["scene"] == "dm_control" for e in READY) == 7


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
