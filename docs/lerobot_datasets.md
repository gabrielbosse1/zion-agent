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
- A few episodes give a wide interval. Look at `success_interval` before comparing two policies.
- Simulations that are program code from the Hub (`envhub`, Isaac Lab Arena, Unitree G1) are refused until
  you set `lerobot.trust_simulation_code`. Read that code first.

These simulations run inside LeRobot. The robot tools and the language model do not act in them.
