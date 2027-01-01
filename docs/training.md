# Training

The pipeline trains a LoRA adapter for `Qwen/Qwen3.5-0.8B` in three stages. Each stage starts
from the adapter of the previous one.

| Stage | What it learns | Code |
|---|---|---|
| SFT | The next tool call, from verified trajectories made in our own simulations | `training/stage_sft.py` |
| RTPO | Offline Reasoning and Tool-Use Preference Optimization on chosen/rejected decisions; no simulator, SAM 3.1 or online rewards | `training/stage_rtpo.py` |
| RL on tool calls (`tool_rl`) | Production-harness tool-calling PPO through `ToolTaskEnvironment` with per-turn rewards and a critic, across configured targeted tasks and unseen Menagerie arms | `training/stage_tool_rl.py` |
| General RL (`rl`, optional) | Robot-arm control with separate action heads across Menagerie environments | `training/stage_rl.py` |

SFT, RTPO and `tool_rl` act only by calling tools; legacy online GRPO remains available only when
explicitly selected as stage `grpo`. Stage 2 in new runs is RTPO (`training/stage_rtpo.py`,
[rtpo.md](rtpo.md)). The notebook's Stage 3 runs `tool_rl` through the real production tools and
SAM 3.1 in simulated scenes, with replay from SFT and retryable evaluation. The optional `rl`
stage trains separate action heads that move the arm between joints or in tool-point deltas
across supported arms; its checkpoints are not accepted as tool-use adapters. All stages share
`training/trainer_base.py` for the loop, evaluation, saving and resuming.

## RL on tool calls (`tool_rl`)

`tool_rl` is PPO on tool-call turns through the same `ToolTaskEnvironment`/`ToolRegistry` as SFT
and RTPO. Each step plays `rl_tool.group_size` attempts at different configured tasks/arms. Turn
rewards add up to the verifier-based attempt reward; a small critic estimates what the attempt
will still earn and rewards turns that went better than expected. The first
`rl_tool.critic_warmup_steps` steps train only the critic. The critic is saved in the checkpoint
and is not part of the model. Checkpoints from the old action-head `rl` stage remain refused as
tool-use adapters. `rl_tool.allow_training_rollouts` is an explicit opt-in, and SAM 3.1 is
required for tool execution. With `rl_tool.include_images` on (the default) and a processor
configured, camera pixels reach the policy exactly as in deployment; otherwise it consumes the
text/result transcript. Episodes also vary degraded capabilities (`no_force_episodes`,
`no_collision_episodes`, force offset/noise — see `training/variation.py`), and the safety reward
falls continuously as a body's peak force passes its limit, charged per turn in `tool_rl`.

## Run it

Build and update the dataset with the [Colab dataset and training guide](colab_training_guide.md),
then use `notebooks/train_zion_agent.ipynb`. Only its first cell needs editing. The notebook has independent Stage 1 SFT, Stage 2 RTPO and guarded Stage 3 RL cells; `STAGE`, `INITIAL_CHECKPOINT`, `VALIDATE_ONLY` and `ALLOW_RL_TRAINING` select what runs. Validation is CPU-only and starts no training. Put a Hugging Face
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
comes later, every decision is learned from the prompt it gets in a rollout. `data.variants_per_task` and
`data.languages` apply only where the `PromptVariationStore` has wordings (the `TASKS_V2` tasks); targeted
scenario rows have no prompt variants and are emitted as recorded (each built sample records its
`metadata.language`). Auxiliary physical-reasoning samples are capped at the available train rows and
sampled without duplicate copies. Image refs keep a generic caption (`"image"`) and the loadable
dataset-relative path as opaque metadata; that path is never rendered into model messages.
The default held-out evaluation covers all 96 cases (90 physical held-out + 6 tool-selection); the
default `eval.max_cases` is 128.

`training/sft_formatting.py` shortens tool results with a fixed list of fields per tool
(`RESULT_FIELDS`), and GRPO shows the model exactly the same text. When you add a tool, add its
fields: the model invents any value it needs but cannot see. A sample longer than
`sft.max_length` is left out with a warning and recorded in `left_out`; it is never silently cut.

The system prompt (`agent.md`) and the tools (`default_full_tools()` in `training/qwen35_chat.py`, the
deployed registry in full) are the same text at SFT, RL, evaluation and deployment. They are long, about
83k characters of tool schemas alone, so `grpo.max_prompt_tokens` must cover them; RL refuses a prompt
that does not fit and says so.

Each target runs up to the end-of-turn mark, so the model learns to hand over after a call. The closing
message after the last check is a target too, which teaches it to stop.

A whole trajectory has 6,500 to 20,000 tokens. In `transformers`, the time of a training step on Qwen3.5's linear
attention grows with the square of the length (110 s per trajectory on a T4), so `training/gated_delta.py`
replaces that function with one that computes the same values in linear time.

## Speed of GRPO and RL

- The attempts of a step are played at the same time, and the model writes their answers together
  (`play_together`, on by default). An attempt goes as it would alone. If the memory is too small for that, they are
  played one by one.
- The model reads each part of a prompt once: every prompt continues the one before (`training/prompt_cache.py`).
- The learning step reads an attempt in one pass. An attempt starts a new pass only where its history was shortened
  or rewritten, for example after a call that was not readable.
- GRPO skips the learning of a step in which no attempt was better than the others.

## Speed and reward

Among successful runs the faster one earns more. A failed run gets nothing for speed: its penalty
is the same whether it failed early or late.

- "Fast" means few model turns and little robot time, half each.
- The bonus for a success is `reward_weights.speed` (0.15) times the speed.
- A failed run earns part of `reward_weights.progress` (0.40) for what it got done. The simulation judges this, never
  the model: `localize_object` gave the right place (0.10 of it), the gripper came nearer to the target (0.30), touched
  it (0.15), and how far each check of the verifier got, for example half of the way of a button (0.45). For a target
  that must not be touched it is 0.10, 0.40 and 0.50. A success earns all of it.
- What was right at the start and is broken afterwards costs 0.30 of it, for example another part that was moved.
- A call that ran without doing what was asked, such as a movement out of reach, costs half of a refused one.
- Pictures from several sides count only for a success.
- A failed call on the way does not spoil a finished task, because the policy has to learn to recover.
  The call still costs part of the reward. Recorded examples must have no failed calls.
- Attempts of a group with nearly the same reward teach nearly nothing (`MIN_REWARD_SPREAD`).
- A failure costs 0.25.
- Computer time never counts, so a run gives the same reward on any machine.
- The safety score still applies, and robot speed limits do not change, so rushing is not a way to win.
- Failed GRPO runs still differ by what they did, for example damage or invalid calls.

The weights are estimates; no long training run has tuned them. `grpo.speed_time_scale_s` sets the
robot time at which the time half of the speed score has dropped to 0.5.

## The RL stage

The optional general `rl` stage trains separate action heads on top of the backbone, across the
environments in `src/zion_agent/rl/` (robot-agnostic MuJoCo tasks including Menagerie robots,
Meta-World and DeepMind Control Suite). The notebook's Stage 3 uses `tool_rl` instead.

- The model reads the task as text and the robot's state as one extra token, which a small network makes from
  the numbers. Small heads on top choose one of five levels per action.
- `rl.num_envs` simulations run side by side, spread over the CPU cores, and the model answers all of them in
  one batch. `rl.rollout_steps` counts the steps of all together.
- The heads read the model's state after 4 of its layers, and these 4 learn (`rl.policy_layers`,
  `rl.train_layers`). On a T4, 4 layers did as well as 12 after 12,288 steps, in half the time.
- Default environments cover all supported arms for reaching (23 practice arms, excluding the two
  held-out evaluation arms `trs_so_arm100` and `dynamixel_2r`). Pick-and-place and sorting run on
  the 9 tabletop-capable gripper arms, connector insertion on 8 of them; `low_cost_robot_arm` and
  `google_robot` are reach-only because their tabletop workspaces are not solvable for those tasks;
  `robotstudio_so101` is excluded from connector insertion because its port target is outside the
  tightened tolerance. Held-out evaluation uses reach tasks on `trs_so_arm100` and `dynamixel_2r`.
  There are 49 configured practice combinations and `rl.num_envs` defaults to 16, so each run trains a seeded, task-balanced
  subset; the stage records `unused_train_envs` instead of claiming all combinations ran. Meta-World
  and DeepMind Control Suite remain available through `rl.train_envs` and `rl.eval_envs`.
- Episode horizons default to each task's own limit (reach 120, pick_place/connector 250, sorting 300);
  set `rl.max_episode_steps > 0` only to override them explicitly. State layout keys include the robot
  model, task, DOF and gripper presence and are restored on resume.
- `rl.kl_coef` defaults to 0.02 against the frozen starting adapter/heads (SFT/RTPO). Held-out text/tool
  evaluation runs every evaluation alongside RL scores, and RL success is stored under
  `rl_success_rate`/`rl_task_success_rate` so it cannot overwrite text-eval keys. A later
  `RuntimeError`/OOM in text evaluation is recorded as `eval_error` and skips that gate instead of
  ending training. This optional stage learns state-only action heads and does not call tools.
- State layout keys include model, task, DOF and gripper presence from materialized robot specs
  (with corrected catalog fallback) and are restored/validated before constructing the policy, so
  incompatible checkpoint layout order/width fails clearly. Calibration includes held-out eval
  observations (for eval-only state columns) and is capped at 64 steps per run to bound cost;
  `max_episode_steps` in an individual env config overrides both the global `rl.max_episode_steps`
  and task defaults.
- Before practice, random actions show how the model's state varies, and the heads read it standardised. An
  update ends early when the policy has moved further than `rl.target_kl`.
- `rl.action_mode: tcp_delta` moves the tool point. `joint_delta` moves joints and needs far more practice.
- Every `rl.eval_every` steps, and once before training, each task is played `rl.eval_episodes` times with
  the same start states. Those scores are the learning curve, in `stage3_metrics.json`. Actions are drawn by
  their probability, as in practice, with fixed random numbers.
- `python scripts/record_rl_progress.py --steps 0 24576 49152` films these checkpoints on the same episodes.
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
- `python scripts/evaluate_lerobot.py --steps 0 49152` plays LeRobot's 50 Meta-World tasks with the action heads
  of the RL stage, with LeRobot's start states, step limit and success test. The heads read state, while
  LeRobot's own policies see pictures, so those scores do not compare. LeRobot asks for other library versions:
  install it with `pip install --no-deps lerobot==0.7.1` and add `draccus`.
- `python scripts/model_server.py --vram-gb 6.8` loads one Qwen3.5 and one SAM 3.1 for all tests on a computer. With
  `--server http://127.0.0.1:8770` the tests above ask it instead of loading their own, so several can run side by
  side on a small graphics card. It swaps the checkpoint that a request names into the same model, refuses
  checkpoints that did not learn to use tools, and ends by itself after 30 minutes without a request.
- `python scripts/evaluate_tasks.py --models base sft/step_000100 --benchmark metaworld --film` plays LeRobot's 50
  Meta-World tasks the way the agent works everywhere else: the model looks, finds objects and calls movement
  tools, and `benchmarks/metaworld_tools.py` turns the calls into the benchmark's own actions. Tasks, start states,
  the 500-step limit and the success test are LeRobot's. The model gets the benchmark's camera, the position of the
  hand and the opening of the gripper, never the place of an object. One picture without depth does not show how
  high a button is. `--second-camera` adds a camera of the scene to measure that. LeRobot's policies do not
  have it, so say so next to the score. The dots that Meta-World draws on handles and goals are hidden, except in
  seven tasks whose goal is only such a dot. The task text then names its colour. Policies see all dots.
  This needs the `metaworld` extra and LeRobot, which asks for other library versions: install it with
  `pip install --no-deps lerobot==0.7.1` and add `draccus`.
- `--benchmark robocasa --benchmark-python <python>` plays tasks on the worktop of RoboCasa's kitchens in the same way
  (`benchmarks/robocasa_tools.py`). Kitchens, start states, step limits (200 to 400 here) and the success tests are
  LeRobot's. The model gets LeRobot's three cameras, which have no depth, the state of the arm and the height of the
  worktop. The pictures are 512 pixels wide, where LeRobot asks for 256 unless `--env.observation_width` says more, so
  say so next to the score. The arm stands on a mobile base that is not driven. `TASKS` therefore lists tasks within
  reach, and only those that start with the objects of LeRobot's setup. RoboCasa needs MuJoCo 3.3.1, so it has its own
  environment: the `robocasa_native` stage of LeRobot's `docker/Dockerfile.sim` shows what goes into it. One kitchen
  takes about 5 GB of memory, and the first start about half a minute. `ZION_ROBOCASA_PYTHON=<python> pytest
  tests/test_robocasa_tools.py` checks the setup in a real kitchen.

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
task position and the general RL stage adds its action heads.

- `manifest.json` is written last and lists the SHA-256 of every file. A folder without a
  matching manifest is not a checkpoint.
- An upload is one commit on the Hub, and the files are compared afterwards. An interrupted
  upload leaves the previous checkpoint in place and is retried at the next save.
- `checkpoint.keep_last` limits how many are kept per stage. The best one always stays.

A run continues only with the examples it began with. To go on learning with others, give a new run
`sft: {start_weights: outputs/<run>/checkpoints/sft/step_000105}`: it starts from those weights, with its own steps and
learning rate.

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
| KL above `max_kl_spike`, or entropy under 15% of its start (GRPO) | Warning |
| Loss or gradient is NaN or infinite | Warning, and that update is skipped because it would ruin the weights |

A stage stops only when the problem lasts `stop_after_bad_checks` checks in a row (SFT 3, RTPO 2,
RL 2 by default; 0 means never). Evaluations and updates are counted separately, and one good check
starts the count again. The defaults are chosen to be reachable within the default run lengths
(SFT 220 steps with eval every 40; RTPO 120 with eval every 40; RL 49152 with eval every 16384);
the legacy GRPO config keeps 20.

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
| `learned nothing` | Every update was skipped, for example because the graphics card is too small; the warnings above it say why |
| Out of memory | Lower `grpo.max_prompt_tokens` and `grpo.group_size`; keep `sft.gradient_checkpointing` on. On a CPU keep `model.dtype` at `auto` (bfloat16) and set `MALLOC_ARENA_MAX=1` |


## Stage 2 RTPO and dataset organization

RTPO's regression gate evaluates the SFT held-out suite with the same text/tool generation as SFT and
merges it with preference metrics; it compares to the RTPO starting SFT adapter baseline (captured
inside RTPOTrainer) and gates both SFT behaviour and `preference_accuracy`.
RTPO and the organized datasets are documented in [rtpo.md](rtpo.md) and
[dataset_organization.md](dataset_organization.md). Checkpoint folders now also store tokenizer,
chat template, adapter config and stage provenance; see `training/checkpoint_interop.py`.
Cross-stage start is selected with `checkpoint.initial_checkpoint` (a checkpoint folder or ref):
base → SFT → RTPO → RL, SFT → RTPO, RTPO → RL, resume interrupted same-stage runs, or continue
SFT/RTPO from a merged model folder as a new base (documented limitation: merged models need a
new adapter).
