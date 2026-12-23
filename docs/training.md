# Training

The pipeline trains a LoRA adapter for `Qwen/Qwen3.5-0.8B` in three stages. Each stage starts
from the adapter of the previous one.

| Stage | What it learns | Code |
|---|---|---|
| SFT | The next tool call, from verified trajectories | `training/stage_sft.py` |
| GRPO | Whole tasks in MuJoCo, rewarded by the independent verifier | `training/stage_grpo.py` |
| RL (PPO) | Short control tasks, among them Meta-World, with separate action heads | `training/stage_rl.py` |

All three share `training/trainer_base.py` for the loop, evaluation, saving and resuming.

## Run it

Use `notebooks/train_zion_agent.ipynb`. Only its first cell needs editing. Put a Hugging Face
token with write access in Colab's *Secrets* panel as `HF_TOKEN`; without `hf_repo_id` the
checkpoints stay on the machine and are lost with it. Set `SMOKE_TEST = True` first: it runs a
few steps of each stage to prove the setup.

On your own GPU machine the notebook's steps are:

```bash
bash scripts/setup_training.sh
python scripts/trajectories.py rebuild --out runtime/dataset
python scripts/train.py --config configs/training.yaml
```

Run the last command again to continue after an interruption.

## What SFT sees

One sample is one whole trajectory: the system prompt, the objective, and every call with its
result. Each call and its one-line plan are targets; the rest is only read. As the model never sees what
comes later, every decision is learned from the prompt it gets in a rollout. `data.variants_per_task` sets
in how many wordings each objective appears.

`training/sft_formatting.py` shortens tool results with a fixed list of fields per tool
(`RESULT_FIELDS`), and GRPO shows the model exactly the same text. When you add a tool, add its
fields: the model invents any value it needs but cannot see. A sample longer than
`sft.max_length` stops the run instead of losing its beginning.

The prompt and the tools must stay below half of `grpo.max_prompt_tokens`. `POLICY_TOOLS` in
`training/qwen35_chat.py` lists the tools the model sees, and `POLICY_HIDDEN_ARGUMENTS` the optional
arguments it is not shown. `check_collision` and `plan_trajectory` are shown with joint angles only.

Each target runs up to the end-of-turn mark, so the model learns to hand over after a call. The closing
message after the last check is a target too, which teaches it to stop.

A whole trajectory has 6,500 to 20,000 tokens. In `transformers`, the time of a training step on Qwen3.5's linear
attention grows with the square of the length (110 s per trajectory on a T4), so `training/gated_delta.py`
replaces that function with one that computes the same values in linear time.

## Speed and reward

Among successful runs the faster one earns more. A failed run gets nothing for speed: its penalty
is the same whether it failed early or late.

| | GRPO | PPO, in the environments with a task in `rl/tasks.py` |
|---|---|---|
| "Fast" means | Few model turns and little robot time, half each | Few steps of the episode's limit |
| Bonus for a success | `reward_weights.speed` (0.15) times the speed | `speed_bonus` (2.0) times the unused steps |
| Penalty for a failure | 0.25 | `failure_penalty` (1.0), also when time runs out |

- Computer time never counts, so a run gives the same reward on any machine.
- The safety score still applies, and robot speed limits do not change, so rushing is not a way to win.
- Failed GRPO runs still differ by what they did, for example damage or invalid calls.
- PPO pays for progress once, when it is made. Waiting near the goal earns nothing.
- PPO discounts later rewards (`rl.gamma`), so a late failure weighs a little less than an early one.
- DeepMind Control Suite tasks keep their own rewards, which already pay more for staying at the goal longer.

The weights are estimates; no long training run has tuned them. Only the weight for getting closer in `reach`
was compared, with a small stand-in network. After 17,000 steps it reached 68% of the targets at 12, 35% at 5
and 3% at 1. `grpo.speed_time_scale_s` sets the
robot time at which the time half of the speed score has dropped to 0.5.

## The RL stage

The model reads the task as text and the robot's state as one extra token, which a small network makes from
the numbers. Small heads on top choose one of five levels per action. These
heads are not the tool calls of the first two stages: they show whether the backbone can learn control, and
their weights are stored in `extra.pt`.

- `rl.num_envs` simulations run side by side, spread over the CPU cores, and the model answers all of them in
  one batch. `rl.rollout_steps` counts the steps of all together.
- The heads read the model's state after 4 of its layers, and these 4 learn (`rl.policy_layers`,
  `rl.train_layers`). On a T4, 4 layers did as well as 12 after 12,288 steps, in half the time. This stage
  therefore shows what the first layers and the heads learn, not the whole model.
- The heads also read the encoded state directly, as in vision-language-action models. A part of the skill can
  sit in them and not in the language model.
- The default tasks are reaching with the reBot, which gets three of every eight simulations, and five
  Meta-World tasks. Meta-World gives the policy the
  positions of hand, object and goal, so a score says nothing about seeing. Practice and test use different
  start states (`goal_set`).
- Before practice, random actions show how the model's state varies, and the heads read it standardised. An
  update ends early when the policy has moved further than `rl.target_kl`. Without both, the first update
  on a T4 changed the policy completely (KL 16) and it stopped trying new actions.
- `rl.action_mode: tcp_delta` moves the tool point. `joint_delta` moves joints and needs far more practice.
- Every `rl.eval_every` steps, and once before training, each task is played `rl.eval_episodes` times with
  the same start states. Those scores are the learning curve, in `stage3_metrics.json`. Actions are drawn by
  their probability, as in practice, with fixed random numbers. Always taking the likeliest action often
  scored 0 on tasks that the policy solved in practice.
- `python scripts/record_rl_progress.py --steps 0 16384 81920` films these checkpoints on the same episodes.
  Raise `checkpoint.keep_last` first, or older checkpoints are deleted.

## Variation between episodes

Practice differs a little from episode to episode, so the policy cannot learn one scene by heart. The numbers
come from the episode's seed, so a resumed run sees the same episodes. Tests use the unchanged scenes.

| Stage | What changes | Settings |
|---|---|---|
| GRPO | Objects and mounted parts move, cables bend, and the arm starts elsewhere | `grpo.cable_bend_deg`, `start_noise_deg` |
| GRPO | Cameras sit and look a little to one side, and their measured place is a little wrong | `grpo.camera_shift_m`, `camera_turn_deg`, `camera_place_error_m` |
| GRPO | Some or all cameras have no 3D, and the others have errors and holes | `grpo.some_depth_episodes`, `no_depth_episodes`, `depth_noise_m`, `depth_scale_error`, `depth_dropout` |
| RL | The start position differs, and measured positions are a little wrong | `rl.start_noise_deg`, `position_error_m` |

- `grpo.clean_episodes` is the share of episodes without any change.
- A part that has to sit in its slot is not moved (`starts_in_place` in the task). A move that would press things
  together is halved until it fits, or left out.
- The reward always uses the true positions. The policy gets the measured ones.
- With a small stand-in model, 24,576 RL steps gave about the same success with and without this noise.

## Testing a trained model

- `python scripts/evaluate_tasks.py --models base sft/step_000100 --film` lets the untrained model and
  checkpoints attempt whole tasks with the real tools, on the same scenes. The independent verifier decides.
  `--film` keeps a video of every attempt. Run it again to continue an interrupted test.
- `python scripts/evaluate_tasks.py --models base sft/step_000100 --benchmark metaworld --film` plays LeRobot's 50
  Meta-World tasks the way the agent works everywhere else: the model looks, finds objects and calls movement
  tools, and `benchmarks/metaworld_tools.py` turns the calls into the benchmark's own actions. Tasks, start states,
  the 500-step limit and the success test are LeRobot's. The model gets the benchmark's camera, the position of the
  hand and the opening of the gripper, never the place of an object. One picture without depth does not show how
  high a button is. `--second-camera` adds a camera of the scene to measure that. LeRobot's policies do not
  have it, so say so next to the score.
- `python scripts/evaluate_lerobot.py --steps 0 81920` plays LeRobot's 50 Meta-World tasks with the action heads
  of the RL stage, with LeRobot's start states, step limit and success test. The heads read state, while
  LeRobot's own policies see pictures, so those scores do not compare. LeRobot asks for other library versions:
  install it with `pip install --no-deps lerobot==0.7.1` and add `draccus`.

## Unattended jobs on Colab

`scripts/colab_job.py` runs a command on a Colab runtime and gives the runtime back when the command ends, fails,
leaves the GPU idle, stops writing or exceeds `--max-hours`. It uploads the log and the files named with `--keep`
to a private Hugging Face repository on the way, so nobody has to stay connected. Checkpoints are uploaded by the
training itself.

## Data from GitHub

Each full run of the CI workflow, which is started by hand, rebuilds every trajectory with SAM 3.1 and keeps the result for 14 days as
`dataset-<task>`. To train on it without rebuilding, unpack them into one folder and join them:

```bash
gh run download <run id> --pattern 'dataset-*' --dir runtime/parts
mkdir -p runtime/dataset && cp -r runtime/parts/*/. runtime/dataset/
python scripts/trajectories.py merge --out runtime/dataset
```

## Checkpoints

A checkpoint is a folder `<stage>/step_000025` with the adapter, optimizer, scheduler, step,
random streams, best result, configuration, and the model and dataset revisions. GRPO adds its
task position and PPO adds its value head.

- `manifest.json` is written last and lists the SHA-256 of every file. A folder without a
  matching manifest is not a checkpoint.
- An upload is one commit on the Hub, and the files are compared afterwards. An interrupted
  upload leaves the previous checkpoint in place and is retried at the next save.
- `checkpoint.keep_last` limits how many are kept per stage. The best one always stays.

## Recover

| You want to | Do this |
|---|---|
| Continue after a disconnect | Run the notebook again (`checkpoint.resume: auto`) |
| Go back to an earlier point | `checkpoint.resume: "grpo/step_000010"` |
| Start over | `checkpoint.resume: none` and a new `run_name` |

With `auto`, a damaged checkpoint is skipped with a warning and the next newest is used. A
different base model, model revision or adapter shape is an error, so a run never restarts
from zero by surprise. A different dataset revision or setting only warns.

`tests/test_training_stages.py` stops each stage half way, resumes it, and requires the same
weights as an uninterrupted run. That holds on CPU. On a GPU some operations are not
deterministic, so expect close but not identical values.

## What does not end a run

| Problem | What happens |
|---|---|
| The GPU memory is full | That update is skipped and the memory is released |
| A training sample is too long or has no target | It is left out and listed in the metrics (`left_out`) |
| A simulation crashes, hangs for 10 minutes or gives numbers that are not finite | It is restarted, and its episode does not count |
| A GRPO rollout breaks, or SAM 3.1 does not answer | It is repeated once in a new environment, then left out |
| The disk is full or the Hub does not answer while saving | Warning; the next save tries again |

A run does end when nothing can work: no usable sample, a failure before the first rollout, simulations that keep
breaking, or a last checkpoint that cannot be written.

## Evaluation and stopping

The untrained model is measured first (`eval.baseline`). Each stage then runs the held-out cases
every `eval_every` steps, and `regression_gate` compares them with that baseline.

A failed check only prints a warning and is stored in `trainer_state.json`; training goes on.

| Problem | What happens |
|---|---|
| Accuracy below the baseline, repeated or empty output, reward hacking | Warning |
| KL above `max_kl_spike`, or entropy under 15% of its start (GRPO, PPO) | Warning |
| Loss or gradient is NaN or infinite | Warning, and that update is skipped because it would ruin the weights |

A stage stops only when the problem lasts `stop_after_bad_checks` checks in a row (20 by default,
0 means never). Evaluations and updates are counted separately, and one good check starts the
count again. With `eval_every: 15`, 20 failed evaluations are 300 SFT steps, so a default run of
60 steps is never stopped by its evaluations.

A drop of a single answer never counts, because some groups have only a few cases. Falling
entropy is not a problem in SFT: becoming certain of the right tokens is what it teaches.

If the last evaluation failed, the stage ends with its best checkpoint, when there is one. After
a stop the later stages do not run and automatic resume does not continue. The reason is stored
as `stop_reason`. To go on anyway, set `checkpoint.resume` to a checkpoint or change `run_name`.

## Problems

| Message | Meaning |
|---|---|
| `No reconstructed dataset` | Run `scripts/trajectories.py rebuild` first |
| `SAM 3.1 is required` | The data came from the colour segmenter; rebuild with SAM 3.1 |
| `No sample can be trained on` | Raise `sft.max_length` or shorten the tools' fields |
| Out of memory | Lower `grpo.max_prompt_tokens` and `grpo.group_size`; keep `sft.gradient_checkpointing` on |
