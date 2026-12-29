"""The RL stage on tool calls: rewards per turn, the critic, and what it praises."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from zion_agent.training.settings import ToolRLConfig, TrainingConfig
from zion_agent.training.stage_tool_rl import Critic, returns_and_advantages, turn_rewards


def attempt(reward, *turns):
    """Turns are (progress after it, results of its calls)."""
    return {
        "reward": reward,
        "segments": [{"turn": i, "progress": progress} for i, (progress, _) in enumerate(turns)],
        "tool_trace": [{"turn": i, "ok": ok} for i, (_, calls) in enumerate(turns) for ok in calls],
    }


def test_the_rewards_of_the_turns_add_up_to_the_reward_of_the_attempt():
    rollout = attempt(1.1, (0.0, [False]), (0.5, [True]), (0.0, [True]), (1.0, [True, True]), (1.0, []))
    failed, touched, undone, solved, last = turn_rewards(rollout)
    assert sum((failed, touched, undone, solved, last)) == pytest.approx(1.1)
    assert failed == pytest.approx(-0.15 / 5)  # one of five calls was refused
    assert touched == pytest.approx(0.2) and undone == pytest.approx(-0.2) and solved == pytest.approx(0.4)
    assert turn_rewards(attempt(-0.1, (0.0, []))) == [pytest.approx(-0.1)]
    assert turn_rewards(attempt(-0.1)) == []


def test_advantages_are_what_the_critic_did_not_expect():
    returns, better = returns_and_advantages([0.0, 0.0, 1.0], [0.5, 0.5, 0.5], gamma=1.0, gae_lambda=0.0)
    assert returns == [1.0, 1.0, 1.0] and better == [0.0, 0.0, 0.5]
    _, better = returns_and_advantages([0.0, 0.0, 1.0], [0.5, 0.5, 0.5], gamma=1.0, gae_lambda=1.0)
    assert better == [0.5, 0.5, 0.5]
    _, better = returns_and_advantages([0.0, 1.0], [1.0, 1.0], gamma=1.0, gae_lambda=0.95)
    assert better == [0.0, 0.0]


def test_the_critic_learns_which_states_are_promising_and_survives_a_checkpoint():
    config = ToolRLConfig(critic_memory_turns=100, critic_epochs=50)
    critic = Critic(16, config, "cpu")
    draw = torch.Generator().manual_seed(0)
    features = torch.randn(60, 19, generator=draw)
    promising = features[:, 0] > 0
    assert critic.values(features) == [0.0] * 60
    for _ in range(3):
        error = critic.learn(features, promising.float().tolist())
    assert error < 0.3 and len(critic.features) == len(critic.returns) == 100
    values = torch.tensor(critic.values(features))
    assert values[promising].mean() > values[~promising].mean() + 0.5
    other = Critic(16, config, "cpu")
    other.load_state(critic.state())
    assert other.values(features) == pytest.approx(critic.values(features))


def test_the_critic_must_not_be_all_that_learns():
    with pytest.raises(ValueError, match="critic_warmup_steps"):
        ToolRLConfig(max_steps=2, critic_warmup_steps=2)
    with pytest.raises(ValueError, match="in that order"):
        TrainingConfig(stages=["grpo", "sft"])


def test_weights_of_the_general_rl_stage_are_refused_as_tool_users(tmp_path):
    from zion_agent.training.checkpointing import CheckpointError, CheckpointStore, verify_tool_user

    def write(folder):
        (folder / "adapter_state.pt").write_bytes(b"x")

    store = CheckpointStore(tmp_path, {})
    assert verify_tool_user(store.save("tool_rl", 1, write))["stage"] == "tool_rl"
    old = store.save("rl", 1, write)
    with pytest.raises(CheckpointError, match="did not teach tool use"):
        verify_tool_user(old)
