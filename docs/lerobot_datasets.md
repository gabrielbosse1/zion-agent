# LeRobot datasets and benchmarks

Both need LeRobot's environment, see [lerobot.md](lerobot.md), with these extras:
`lerobot[dataset,evaluation]` and the one of each simulation, such as `lerobot[pusht]`.

## Datasets

The **Datasets** screen, or `app.lerobot_datasets`, finds datasets on the Hub and on this computer, lists their episodes, and returns joint
values and pictures. Only the files that hold the chosen episode are downloaded. These files often hold
many episodes, so expect some hundred megabytes. Reading runs in a process of its own that ends when idle.

Datasets in an older LeRobot format are refused with the command that converts them. Depth videos are
not shown.

## Replay

The tool `replay_episode` moves the robot, real or simulated, through the recorded actions. Joints are
matched as for a [policy](policies.md), and the same limits and stops apply. The robot first goes to the
first position at normal speed. Replay can be slower than the recording, never faster.

Objects are not put back where they were. Choose `units` as in the recording: older SO-100 and SO-101
datasets often use `normalized`.

**On a real robot, keep the space clear and have a person watching.** The recording knows nothing about
what is around the arm now.

## Benchmarks

The **Benchmarks** screen, or `app.lerobot_benchmarks`, runs `lerobot-eval`, LeRobot's own evaluation, with a policy in one of its
simulations: PushT, ALOHA, LIBERO, Meta-World, RoboCasa and the others your LeRobot offers. The simulation
decides success. Results, videos and the log stay in `lerobot_eval/` in the data folder.

- One benchmark runs at a time, and it is refused when memory is short.
- **Episodes** counts for each task. `libero_10` with 10 episodes plays 100.
- If the policy was trained with other camera names, LeRobot stops with "check Camera names". Enter them as
  `{"observation.image": "observation.images.camera1"}`, the simulation's name first. For LeRobot's own
  `lerobot/smolvla_<simulation>` policies this is filled in.
- A few episodes give a wide interval. Look at `success_interval` before comparing two policies.
- Simulations that are program code from the Hub (`envhub`, Isaac Lab Arena) are refused until
  you set `lerobot.trust_simulation_code`. Read that code first.

### Setting up each simulation

`python scripts/check_lerobot_benchmarks.py` tries every benchmark for a few steps with a tiny untrained policy
and says which ones run on this computer. Name one or more to check only those.

| Simulation | How it is set up | Graphics card |
|---|---|---|
| `pusht`, `aloha` | `lerobot[pusht,aloha]` | not needed |
| `metaworld` | `lerobot[metaworld]` together with `"mujoco<3.17"` | not needed |
| `libero`, `robocerebra` | `lerobot[libero]`; the first run downloads the scenes from the Hub | not needed |
| `vlabench`, `libero_plus` | a simulation server | not needed, but LeRobot's Docker images expect NVIDIA |
| `robocasa` | a simulation server | any with OpenGL; LeRobot's Docker image expects NVIDIA |
| `robomme` | a simulation server | one with Vulkan; LeRobot's Docker image expects NVIDIA |
| `robotwin` | a simulation server | NVIDIA only (CUDA) |
| `robolab`, `robowild`, `isaaclab_arena` | a simulation server, for Isaac Lab Arena LeRobot's environment | NVIDIA only (Isaac Sim) |
| `envhub` | code from the Hub, see above | depends on the simulation |

- Without the MuJoCo limit, `lerobot[metaworld]` 0.7.1 installs a MuJoCo in which Meta-World 3.0.0 cannot start.
- For `envhub`, write the repository with the commit you read, `<owner>/<repository>@<commit>`. LeRobot's
  `lerobot/so101-tabletop-mujoco`, an SO-101 that puts cubes in a box, needs no graphics card.
- LeRobot's `unitree_g1_mujoco` is not offered. It simulates the G1 for LeRobot's own controllers and has no task,
  so a policy could never succeed in it.
- `robowild` is newer than LeRobot 0.7.1. It appears once your LeRobot has it.
- LIBERO-plus replaces the package of LIBERO. With the original installed, LeRobot would run that and call the
  result LIBERO-plus, so the application refuses it.

A simulation server keeps packages that LeRobot's environment cannot have. Start it from a copy of LeRobot's
repository, then enter its address under **Simulation server**:

```bash
uv pip install --no-config --python .venv-lerobot "lerobot[remote]==0.7.1"  # the connection to the server
lerobot-env-server --config_path=docker/sim/configs/robocasa.yaml --docker=true
python scripts/check_lerobot_benchmarks.py robocasa --server robocasa=tcp/127.0.0.1:7448
```

The server must run the same simulation and task as the form says. It also decides which tasks of a suite run:
**Task ids** in the form has no effect on it, `--sim.kwargs='{gym_kwargs: {task_ids: [0]}}'` on the server has.

Without `--docker=true` the server runs in the environment it was started from, which is the way without an
NVIDIA card. Make that environment as the simulation's part of LeRobot's `docker/Dockerfile.sim` does, and add
`docker/sim/requirements.txt` and `lerobot` with `--no-deps`. LIBERO-plus also needs `torch` there.

These simulations run inside LeRobot. The robot tools and the language model do not act in them.
