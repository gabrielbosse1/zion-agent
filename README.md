# Zion Agent

Zion Agent lets a language model control robot arms through tools: it looks through cameras,
finds objects with SAM 3.1, plans with inverse kinematics, moves, and checks the result. The same
tools drive a MuJoCo simulation, the Seeed ReBot B601-RS arm and the arms that LeRobot supports.
The repository also contains
the pipeline that trains Qwen3.5-0.8B to use them.

## Train the model

Open [`notebooks/train_zion_agent.ipynb`](notebooks/train_zion_agent.ipynb) in Google Colab with
a GPU, fill in the first cell and run everything. If the session ends, run it again: training
continues from the newest valid checkpoint. To build and update the dataset used by Colab, follow
the [Colab dataset and training guide](docs/colab_training_guide.md); see also
[docs/training.md](docs/training.md).

## Run it locally

Linux, Python 3.12:

```bash
scripts/setup.sh
scripts/start.sh
```

`setup.sh` creates `.venv` with the simulator, the desktop application and the test tools. SAM 3.1
is separate because it needs about 4 GB of memory: run `scripts/setup_ai_env.sh`, then
`.venv-ai/bin/python scripts/download_models.py --sam`. `scripts/setup.bat` and
`scripts/start.bat` exist for Windows but have not been tested.

## How it fits together

```
task objective
   -> model, Python policy or UI
   -> ToolRegistry            one validated path for every action
   -> cameras + SAM 3.1, inverse kinematics, robot adapter
   -> MuJoCo, ReBot B601-RS or a LeRobot arm
   -> independent verifier    decides success from the physical state
```

Training data in Git is only tool calls and metadata (`trajectories/`). Images and SAM 3.1
results are rebuilt from them when training starts.

## Documentation

| Topic | Page |
|---|---|
| Using the application | [User guide](docs/USER_GUIDE.md), [desktop UI](docs/ui.md), [troubleshooting](docs/DIAGNOSTICS.md) |
| Design | [Architecture](docs/architecture.md), [configuration](docs/configuration.md), [tools](docs/tools.md), [harness contracts, adapters and dataset freshness](docs/harness_architecture.md) |
| Simulation | [Simulation](docs/simulation.md), [simulated robots](docs/menagerie_robots.md), [robots and RL environments](docs/robot_agnostic_rl.md), [two arms](docs/multi_robot.md), [robot models and IK](docs/robot_models.md), [LeRobot robots and cameras](docs/lerobot.md), [learned policies](docs/policies.md), [LeRobot datasets and benchmarks](docs/lerobot_datasets.md), [asset library](docs/asset_library/README.md), [task library](docs/task_library/README.md), [targeted tasks](docs/targeted_tasks.md), [simulation roadmap](docs/simulation_roadmap.md) |
| Perception | [SAM 3.1 and other models](docs/models.md), [cameras and edge cases](docs/requirements_and_edge_cases.md) |
| Training | [Colab dataset and training guide](docs/colab_training_guide.md), [Training and recovery](docs/training.md), [RTPO](docs/rtpo.md), [dataset organization and answer sheets](docs/dataset_organization.md), [trajectories and datasets](docs/datasets.md), [tool-calling RL](docs/rl_tool_policy.md), [evaluation benchmark and future benchmarks](docs/benchmark_suite.md) |
| Quality | [Tests](docs/testing.md), [CI](docs/ci.md), [known limitations](docs/limitations.md) |
| Hardware | [ReBot B601-RS](docs/hardware_rebot_b601.md) |
| Outside work reused | [External projects](docs/external_projects.md) |

Contributors start with [AGENTS.md](AGENTS.md) and the
[reading order of the code](docs/architecture.md#8-reading-the-code).

## Status

What is untested is listed in [docs/limitations.md](docs/limitations.md). In short: one Qwen3.5-0.8B SFT
model has been trained and scored on tool tasks in our simulations, while no physical arm has been connected;
LeRobot robots, cameras and benchmarks were tested against stand-ins and their own environments.
