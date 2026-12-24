---
name: train-model
description: SFT, GRPO, PPO, RL on tool calls and checkpoint recovery for Qwen3.5-0.8B. Use when changing trainers, losses, rewards or settings, starting or resuming a run, or diagnosing a run that does not learn.
---

# Train the model

Read `docs/training.md`. The stages subclass `StageTrainer` (`training/trainer_base.py`).

## Before a long run

1. Run with `configs/training_smoke.yaml`.
2. Overfit: a few samples must reach a loss near zero. If not, the mask or the learning rate is wrong.
3. Print one decoded sample with its loss mask. Only the next call and its plan may be trained.
4. Set `checkpoint.hf_repo_id` and confirm the first upload before leaving it alone.

## Reading a run

| Sign | Likely cause |
|---|---|
| SFT loss falls, tool calls are invalid | Template or mask mismatch between training and generation |
| Correct format, invented numbers | A needed value is missing from the shortened results |
| GRPO reward is equal in the group | Task too hard or too easy, or temperature too low |
| Reward rises, success does not | The model exploits a partial reward. Read rollouts, fix the reward |
| KL jumps | Learning rate too high; the run warns above `max_kl_spike` |
| General ability drops | Raise `replay_weight` or stop earlier; the regression gate shows it |

A failed run must never earn anything for speed (`tests/test_speed_reward.py`).
Success from the verifier is the measure. Reward and loss are only hints.

## Changing a trainer

- New state (a counter, a queue, a random stream) must be saved and restored. Extend
  `tests/test_training_stages.py`: a stopped and resumed run must give the same weights.
- Take randomness from `zion_agent.rng`, with stage and step in the path.
- New settings go to `training/settings.py` with a level.
- Never replace a missing package, model or reward with a placeholder. Raise.
- Never report a model as trained from a smoke run.
