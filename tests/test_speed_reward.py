"""A faster success earns more; speed never changes what a failure costs."""

import pytest

from zion_agent.training.rewards import speed_score
from zion_agent.training.stage_grpo import compute_stage2_reward

SUCCESS = {"verified": True, "independent": True, "outcome": "success"}
FAILURES = [
    {"verified": True, "independent": True, "outcome": "failure"},
    {"verified": True, "independent": True, "outcome": "partial_success"},
    {"verified": False, "outcome": "failure"},
]
WORK = [{"name": name, "ok": True} for name in ("get_robot_state", "localize_object", "move_linear", "get_image")]


def grpo_total(verification, speed, *, repeat=1, text="Plan: move.", telemetry=None):
    return compute_stage2_reward(
        verification=verification,
        tool_trace=WORK * repeat,
        thinking_text=text * repeat,
        speed=speed,
        telemetry=telemetry,
    )["total"]


def test_speed_score_falls_with_decisions_and_robot_time():
    def score(turns, seconds):
        return speed_score(turns=turns, max_turns=24, robot_time_s=seconds, time_scale_s=60.0)

    assert 1.0 > score(4, 10) > score(12, 10) > score(12, 50) > score(24, 500) > 0.0


def test_grpo_prefers_the_faster_success():
    assert grpo_total(SUCCESS, 0.9) > grpo_total(SUCCESS, 0.5) > grpo_total(SUCCESS, 0.0)


@pytest.mark.parametrize("verification", FAILURES)
def test_grpo_failure_costs_the_same_at_any_speed(verification):
    slow = grpo_total(verification, 0.0, repeat=20)
    assert grpo_total(verification, 1.0) == slow, "fewer calls, less text and less time must not help a failure"


def test_slowest_damaging_success_still_beats_the_fastest_clean_failure():
    slowest = grpo_total(SUCCESS, 0.0, repeat=20, telemetry={"damaged": True})
    assert slowest > max(grpo_total(v, 1.0) for v in FAILURES)


@pytest.mark.integration
def test_tool_environment_measures_robot_time_even_across_a_scene_reset(tmp_path):
    from zion_agent.training.tool_env import ToolTaskEnvironment

    def call(name, **arguments):
        return [{"id": name, "name": name, "arguments": arguments}]

    env = ToolTaskEnvironment(
        "pick_place", data_dir=tmp_path, render_width=64, render_height=48, allow_test_provider=True
    )
    try:
        env.reset(seed=1)
        assert env.verify()["robot_time_s"] == 0.0
        assert env.step(call("set_gripper", open_percent=0.0, duration_s=0.5))["results"][0]["ok"]
        moved = env.verify()["robot_time_s"]
        assert moved > 0.0
        env.step(call("reset_simulation"))
        assert env.verify()["robot_time_s"] >= moved, "a reset must not win back time"
        env.reset(seed=1)
        assert env.verify()["robot_time_s"] == 0.0
    finally:
        env.close()
