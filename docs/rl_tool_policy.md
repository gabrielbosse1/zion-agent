# Future Stage 3 — interactive tool-policy RL

This task prepares the architecture and data but **does not collect RL rollouts or optimize
model weights**. Stage 3 is intentionally guarded behind `ALLOW_RL_TRAINING = False` in the
Colab notebook and `allow_training_rollouts: false` in `rl_tool` settings.

## Components

| Module | Purpose |
|---|---|
| `rl/tool_adapter.py` | Modular `ToolEnvironmentAdapter`: reset/observe/step/verify/reward/close, simulation and benchmark adapters, rollout limits, mock-testable |
| `rl/tool_rewards.py` | Objective reward components from independent simulator state; no reward for touching a handle or closing the gripper; penalties for false success claims |
| `rl/tool_trajectory.py` | JSON-serializable episode schema with digest validation, deterministic seeds through `zion_agent.rng` |
| `library/schemas/rl_tool_trajectory.schema.json` | Schema for RL tool trajectories |
| `rl/env.py`, `training/stage_rl.py` | Existing robot-agnostic action-head PPO stage for Menagerie arms; loads the same adapters/checkpoints |

## Environment adapters

- `SimulationToolAdapter`: our MuJoCo workcells via `ToolTaskEnvironment`; accepts any robot
  model supported by the engine (including Menagerie arms already fetched by
  `scripts/fetch_menagerie_models.py`).
- `BenchmarkToolAdapter`: LeRobot's Meta-World and RoboCasa environments through their existing
  tool wrappers (`benchmarks/metaworld_tools.py`, `benchmarks/robocasa_tools.py`). RoboCasa stays
  in its own Python environment behind the LeRobot worker.
- New benchmarks can implement the `ToolEnvironmentAdapter` interface without changing the
  language-model tool policy, IK, LeRobot or controllers.

## Rewards

Reward terms: object identification, successful grasp (requires a measured lift + both-finger
contact), lift, transportation, placement, drawer opening/closing (proportional to measured drawer
displacement), sorting, task completion, recovery after failure, truthful failure/clarification
reporting, false success claim penalty, premature termination penalty and damage penalty. The
truthful-failure term is only active for declared negative/ambiguous tasks. Observation dicts
never include simulator ground truth or verifier success criteria.

## Budgets and reproducibility

`RolloutLimits` / `ToolRLConfig` configure turns, tool calls per turn, episodes, concurrent
environments (default 1), render size, memory budget and trajectory directory. Seeds derive from
`zion_agent.rng.generator`. Episode trajectories are resumable and validated by digest. No
training or rollout collection is started by validation or dataset scripts.
