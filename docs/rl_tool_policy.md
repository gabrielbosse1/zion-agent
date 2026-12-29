# Future Stage 3 — interactive tool-policy RL

This document covers the interactive **tool-policy RL** scaffold. It prepares the architecture and
data but **does not collect RL rollouts or optimize tool-policy model weights**.
`rl_tool.allow_training_rollouts` defaults to `false`; the separate Stage-3 `rl` stage in
`training/stage_rl.py` is action-head PPO over state-only MuJoCo observations and does not call
tools. Tool adapters and `ToolTaskEnvironment` require an actual SAM 3.1 provider (`is_sam31=True`)
by default; missing, fallback/colour or non-SAM providers are refused unless the test-only
`allow_test_provider=True` escape hatch (or an explicit injected fake env) is used.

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
