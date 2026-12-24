# External projects

What was reviewed, what is used, and why the rest is not. Reviewed in December 2026.

## Used

| Project | Version | Licence | Use |
|---|---|---|---|
| [MuJoCo](https://github.com/google-deepmind/mujoco) | `uv.lock` | Apache-2.0 | Physics and rendering |
| [DeepMind Control Suite](https://github.com/google-deepmind/dm_control) | 1.0.54 or newer, `uv.lock` | Apache-2.0 | Seven RL tasks, installed as the optional dependency group `rl` |
| [Meta-World](https://github.com/Farama-Foundation/Metaworld) | 3.1.2 or newer, `uv.lock` | MIT | Manipulation tasks for the RL stage and as a benchmark, installed as the optional dependency groups `rl` and `metaworld` |
| [RoboCasa](https://github.com/robocasa/robocasa) | `56e355c`, installed separately | MIT, assets CC BY 4.0 | Kitchen tasks as a benchmark, in an environment of its own |
| [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) | file hashes in `sim/menagerie.py` | per robot, kept beside each model | Other robot arms |
| [ARISE harness](https://github.com/BerkeleyAutomation/Berkeley-Agentic-Robotics-Toolkit) | commit `0ea9d87` | MIT | Depth sensor error model, reduced and seeded, in `cameras/depth_error.py` |
| [SAM 3.1](https://huggingface.co/unsloth/sam3.1) | revision in `perception/sam31.py` | SAM License | Segmentation |
| [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) | revision in `training/settings.py` | Apache-2.0 | Model that is trained |
| [ReBot B601-RS](https://github.com/Seeed-Projects/reBot-DevArm) | vendored | beside the files | Robot model |
| [LeRobot](https://github.com/huggingface/lerobot) | v0.7.1 | Apache-2.0 | Joint limits, gains and CAN ids that ours are checked against |

## DeepMind Control Suite

`zion_agent.rl.dm_control_env` wraps the suite's own environments; no code was copied. The tasks
are `reacher-easy`, `reacher-hard`, `finger-turn_easy`, `finger-turn_hard`,
`manipulator-bring_ball`, `manipulator-insert_peg` and `stacker-stack_2`, named
`dm_control/<domain>-<task>`. They were chosen because they train reaching, contact and stacking.
Locomotion tasks do not match a fixed arm. Rewards and terminations are the suite's own.

Not used: [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground) needs JAX and a
GPU simulator, and its arm tasks overlap with the Menagerie arms already here.

## Berkeley Agentic Robotics Toolkit

Reviewed at commit `a8d434c8`. It is an index of separate projects, and as a whole needs an NVIDIA
GPU with CUDA 13.

| Part | Decision |
|---|---|
| ARISE harness (MIT) | **Adapted**: the depth error model, used in GRPO practice (`grpo.depth_noise_m`, `depth_scale_error`, `depth_dropout`) |
| Graph as Policy, Open Robot Skills, Agentic Self-Learning, VABAR (Apache-2.0) | Not used: other robots and planners, tied to their own GPU runtime; tools and Python policies already fill this role |
| Agentic Data Curation (MIT) | Not used: it selects from large recorded datasets, and ours is small and verified one by one |

GitHub shows no licence for the index repository itself, so nothing was taken from it directly.

## Agent skills

The skills in `.claude/skills/` were written for this repository. Public collections were read
for ideas, and none was copied. To use one, review it first and install it for yourself.

| Collection | Finding |
|---|---|
| [Impeccable](https://github.com/pbakaus/impeccable) (Apache-2.0, `e5dff61`) | Good interface guidance, but made for web and mobile, and every use starts its own launcher program. Our interface is PyQt6. `desktop-ui` follows the same idea for tools used to work: clear and consistent before decorative. |
| [Superpowers](https://github.com/obra/superpowers) (MIT, `522986d`) | `verification-before-completion` and `systematic-debugging` are sound. Their core, evidence before claims, is in `AGENTS.md`. |
| [Hugging Face skills](https://github.com/huggingface/skills) (Apache-2.0, `a369959`) | `trl-training` describes the TRL library, which this project does not use. |
| [Anthropic skills](https://github.com/anthropics/skills) (`719bc4d`) | Documents and web pages; nothing for robotics. |
| [Trail of Bits skills](https://github.com/trailofbits/skills) (CC-BY-SA-4.0, `c8b8821`) | Security audits. The workflow checks run `zizmor` instead. |
