# Stage 3 — tool-calling RL (PPO) through the production harness

`tool_rl` trains the SFT/RTPO adapter by acting **only through production tools** in simulated
scenes (`ToolTaskEnvironment` / `ToolRegistry`), using the same compact policy prompt and policy
tool schemas as SFT and RTPO. `rl_tool.allow_training_rollouts` is an explicit safety switch and
must be `True` to run the stage; the notebook enables it for its guarded Stage-3 cell. SAM 3.1 is
required for `localize_object`; missing, fallback/colour or non-SAM providers are refused unless
the test-only `allow_test_provider=True` escape hatch (or an injected fake env) is used.

The older state-only action-head PPO stage remains available as the separate `rl` stage. Its
checkpoints are not accepted as tool-use adapters.

## Components

| Module | Purpose |
|---|---|
| `training/stage_tool_rl.py` | PPO over tool-call turns, per-turn progress rewards and a small critic; inherits GRPO rollout/replay/eval/checkpoint machinery |
| `training/stage_grpo.py` | Tool-calling rollouts in `ToolTaskEnvironment`, verifier rewards, token-level GRPO/PPO update |
| `rl/tool_adapter.py` | Modular `ToolEnvironmentAdapter`: reset/observe/step/verify/reward/close, simulation and benchmark adapters, rollout limits |
| `rl/tool_rewards.py` | Objective reward components from independent simulator state; penalties for false success claims |
| `rl/tool_trajectory.py` | JSON-serializable episode schema with digest validation and deterministic seeds |
| `rl/env.py`, `training/stage_rl.py` | Optional robot-agnostic action-head PPO stage for Menagerie arms |

## Configuration

`rl_tool` is a `ToolRLConfig` (extending `GRPOConfig`): it keeps the GRPO tasks, robots, prompt
budget, replay, KL and checkpoint settings and adds `max_episodes`, tool-turn budgets, render
size, SAM/environment options and critic settings (`gamma`, `gae_lambda`, `critic_*`). The
notebook configures multiple held-out Menagerie arms and targeted tasks by default. Each step
plays different tasks/arms; the critic rewards turns that improve task progress while the
verifier decides success. Seeds derive from `zion_agent.rng`.

The policy sees the compact tool/result transcript **and the camera/overlay pixels** returned by
tools. `stage_grpo.py::_render_with_budget` threads the processor-expanded `pixel_values` /
`image_grid_thw` through rollout generation and the PPO forward pass (`_forward_logprobs`), and the
rollout collects each tool result's `llm_images` (masks excluded) exactly as the production agent
does. This is controlled by `grpo.include_images` (default `True`) and `grpo.max_images_per_turn`;
setting `include_images: False` restores the text-only policy. Standalone binary-mask images are
never attached, so the policy learns from real camera pixels and overlays, not masks.
