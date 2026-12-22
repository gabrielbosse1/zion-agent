# Zion Agent — Open-Source Agentic Robotics Harness (Stage 1)

Zion Agent is a modular, provider-independent **agentic robotics harness** inspired by NVIDIA's
*Agentic GR00T 2* showcase. A reasoning LLM will eventually be the central intelligence,
coordinating visual perception (SAM 3.1), executable Python, direct robotics tools and a
Vision-Language-Action policy (SmolVLA). **Stage 1 — delivered here — is the complete,
working, LLM-free foundation**: every tool, robot adapter, simulation, perception/VLA
provider interface, sandbox, task manager, context compactor, dataset pipeline and the desktop
UI works today without any AI provider configured.

Designed for an **8 GB RAM, CPU-only Linux machine** (Windows as far as feasible): nothing AI
is loaded automatically, every model is behind a resource-aware optional backend, and the
measured footprint of the standard configuration is ~1.2 GB (see [docs/benchmark_results.md](docs/benchmark_results.md)).

**New here? Start with [docs/USER_GUIDE.md](docs/USER_GUIDE.md)** for GUI + terminal usage
and [docs/DIAGNOSTICS.md](docs/DIAGNOSTICS.md) for troubleshooting. The clean dataset v2
lives under [`datasets/`](datasets/README.md); local-only toolchains live under the
gitignored `tools/` folder; old/superseded material is archived outside the repo in
`../scraps/` (see [docs/DIAGNOSTICS.md](docs/DIAGNOSTICS.md) §7).

![UI](docs/screenshots/environment.png)

**Simulation-realism & multi-robot upgrade (2026-12-19):** the harness and scene
registry now support **1 or 2 robots** (`RobotSystem`; shared-physics dual-arm
MuJoCo scenes; `hardware.usb_robots` with two distinct USB/CAN slots,
per-robot calibration/safety/cameras); scene lighting/materials were upgraded
with detailed CC0 procedural assets (USB-NVMe/audio/PCB/snap-fit/DIN/buttons/
cups/phone/charging tasks), analytic reachability/base/clearance validation,
and per-body force/torque/impulse + overload/damage telemetry. The registered
simulation suite (25 scenes: 17 single-robot, 8 dual-robot) is rendered with
robots placed and close-up inspection crops in
[`docs/evidence/sim_realism/`](docs/evidence/sim_realism/README.md); the
expanded task library is 371 task specs / 1049 scenes with zero structural,
reachability or compile errors. Only the real vendored ReBot Arm B601-RS model
is supported, with strict LeRobot RS configuration/limit/calibration parity
between simulation and hardware; removed placeholder/generic-LeRobot/mock
entries are marked unsupported. Source setup is an embedded non-blocking panel
beside the live workspace (no setup gate). Architecture and limits:
[`docs/multi_robot.md`](docs/multi_robot.md), [`docs/ui.md`](docs/ui.md),
[`docs/limitations.md`](docs/limitations.md).

**Robot-agnostic simulations + MuJoCo Menagerie + RL environments (2026-12-22):**
the simulation engine now substitutes MuJoCo Menagerie manipulator arms into
existing scenes without rewriting task code. Models are fetched sparsely from
the upstream repository (GitHub tree + raw blobs with SHA-1 verification — no
repository clone) or from the offline vendored subset; joints, actuators,
grippers, standardized TCP frames (+X approach, ±Y fingers), wrist cameras,
IK seeds and state interfaces are introspected automatically from each MJCF.
`zion_agent.rl` adds Gymnasium-style robot-agnostic environments (observation/
action spaces, dense rewards, reset/randomization, termination/truncation,
camera/depth observations) for reach, pick-place, sorting and connector tasks
across robots, plus a compact PPO trainer and
`notebooks/train_robot_agnostic_rl_colab.ipynb` (Colab Secrets auth, no-clone
Menagerie fetch, multi-robot training). See
[`docs/robot_agnostic_rl.md`](docs/robot_agnostic_rl.md).

## Quick start (Linux)

ROCm/AMD (RX 6600M gfx1032) launch and AI server scripts automatically source
`scripts/rocm_env.sh` (sets `HSA_OVERRIDE_GFX_VERSION=10.3.0` etc.); tests and
measured GPU timings are in `docs/evidence/rocm_rx6600m.md`.

```bash
scripts/setup.sh          # one-time: creates .venv (core + MuJoCo + motorbridge + tests)
scripts/start.sh          # launches the desktop application (PyQt6)
scripts/run_tests.sh      # runs the automated test-suite (offscreen Qt)
scripts/benchmark.sh      # resource benchmark -> docs/benchmark_results.{json,md}
```

Windows: `scripts\setup.bat` then `scripts\start.bat` (MuJoCo simulation, UI and tests work;
SocketCAN hardware access is Linux-only).

`scripts/start.sh --help` lists options (`--config`, `--data-dir`, `--no-connect`,
`--smoke-seconds`, `--log-level`). The offline AI environment is optional and separate:
`scripts/setup_ai_env.sh` (only needed for local SAM 3.1 / SmolVLA servers).
For OpenCode/automation, `scripts/testing_api.sh` starts the localhost testing/inspection
HTTP API (see [docs/testing_pov.md](docs/testing_pov.md)).

## What you can do in Stage 1

| Capability | Where |
|---|---|
| **Embedded Source Setup panel** (non-blocking, docked beside the always-visible workspace): **Simulation** (single shared MuJoCo instance) or **Connected Robot (USB)** (configure **1 or 2 real ReBot B601-RS robots** with distinct IDs/ports and per-robot camera names/IDs); **Save Setup** persists; collapse/reopen from the panel button or top-bar **Source setup** toggle while watching the live viewport | Main window setup panel / top bar **Source setup** |
| **Real robot model/LeRobot parity**: only the repository's real vendored ReBot Arm B601-RS URDF/MJCF/meshes is supported in sim and USB/CAN with identical joint order/limits/scaling/zero-home offsets/calibration fields (shared `robots/rebot_b601_config.py`); placeholder SO-101, generic LeRobot and mock registry entries are explicitly removed/unsupported | `scripts/validate_robot_parity.py`, `tests/test_robot_parity.py` |
| **Single simulation state**: one MuJoCo instance/generation shared by robot tools, agent loop, Observer tab, Robot POV/live feeds and the OpenCode viewer API; scene switches/resets invalidate stale frames | `HarnessApp.simulation_snapshot` / Live Sim / Environment |
| Drive the simulated robot: joint sliders, predefined Home/Ready poses, gripper, **end-effector IK control** (grasp pitch/yaw/roll = 0° up · 90° horizontal · 135° = 45° below horizontal · 180° down, IK preview, Move TCP, straight-line Move linear), E-stop, reset | Environment → Robot control |
| Let a configured LLM drive the same tools (optional Stage 2 preview): **Run agent loop on objective** | Agent view |
| View live RGB / metric depth / overlay feeds from the simulated overhead and wrist cameras | Environment → Camera |
| Request segmentation through a provider-independent SAM 3.1 interface (remote, local server, in-process; explicit fallback; never silently substituted) and see overlay + 3-D spatial info | Environment → SAM 3.1 segmentation |
| Execute any of 73 tools with validated JSON schemas from the UI, from Python, or from an LLM | Agent → Tools |
| Run sandboxed Python that calls the *same* tool functions (`get_robot_state()`, `move_to_pose(...)`, `localize_object(...)`, ...) | Agent → Python |
| Save reusable code-as-policy scripts into organized folders (`save_script` / `list_scripts` / `get_script` / `run_script` / `delete_script`) | LLM / Python / Tools |
| Grasp using force feedback (`grasp_object` predicts closing from `expected_width_m`, closes in steps until `target_force_n`, then `verify_grasp` lifts and looks before confirming) | control tools / LLM / Python |
| Ask the reasoning LLM a structured JSON question from inside a policy (`ask_model(question, schema=..., context=...)`) — e.g. confirm a firm grip or ask which port to plug into | Python sandbox |
| Create / order / complete / verify / fail persistent TODOs; resume after restart | Agent → TODO plan |
| Inspect a structured event trace (SQLite + JSONL) and deterministic context compaction | Agent / Data views |
| Delegate pick-and-place to a VLA backend (optional; **disabled by default**, opt in via `vla.backend`) and see the "ready for verification — NOT verified" notice | Environment → VLA delegation |
| Record episodes (frames, depth, robot state, tool calls, failures) and export LeRobot-style + derived datasets | Data view |
| Monitor memory/CPU, token availability ("Unavailable" when no provider reports them) and model status | Usage view |
| Configure mode, LLM, perception/SAM, optional VLA (disabled by default), cameras (incl. RealSense discovery), CAN hardware, voice, limits and budgets | Configuration view |
| **Per-attempt HUD MP4 + diagnostic bundle**: record observer + robot POV + translucent OpenCode-style HUD (thoughts/tool calls/mode/verification), save context/overlay metadata/scripts/logs/verification; Live Sim **Images & overlays** gallery (current simulation only, no standalone B&W masks) | `HarnessApp.testing.start_attempt_recording` / Live Sim / `docs/testing_pov.md` |
| **Operate the harness as its LLM** in a manual POV session: inspect the exact model-facing system prompt, messages, tools/schemas, context and token usage; submit text or single/multiple structured tool calls through the production registry; interrupt/reset/replay | Testing view / `app.testing` / `docs/testing_pov.md` |
| Inspect **actual multimodal observations**: original images, composited SAM 3.1 overlays, mask instance toggles for the combined overlay (no standalone B&W mask images), depth maps with metric metadata/validity/alignment, point clouds, multi-camera/time comparison, Code-as-Policy source + intermediate tool calls + script-scoped config history | Testing → Observations / Code as Policy |
| **Autonomous self-evaluation**: run scenarios through the same POV interface with independent verification, explicit classifications, failure diagnosis, guarded iterative fixes + reset/repeat, and honest unavailable-scenario reporting | Testing → Evaluation / `app.testing.evaluate_scenario` / OpenCode API |
| **OpenCode integration**: localhost HTTP API for the single simulation/viewer state (`GET /simulation`), sessions, context, observations/assets, manual tools, evaluation, logs/source inspection, safe simulation reset | `scripts/testing_api.sh`, `docs/testing_pov.md` |
| **Training dataset pipeline** for fine-tuning (e.g. Qwen 3.5 0.8B): complete trajectories with linked media (no duplication), explicit confirmation/review labels, human approval/correction/rejection, Qwen SFT chat/tool export, LeRobot-compatible links | Testing → Evaluation & Dataset / `app.testing.dataset` |
| **ReBot B601-RS training data + Colab notebook**: Hugging Face datasets/checkpoints survey and SmolVLA fine-tuning notebook based on the official LeRobot Colab notebook | `notebooks/train_smolvla_rebot_b601.ipynb`, `docs/training_rebot_b601.md` |

## How the agent / LLM controls the robot (end-effector + IK)

There is exactly **one** control path: tools. The UI, sandboxed Python and a reasoning LLM
all call the same `ToolRegistry` handlers.

1. **Configure a provider** (optional, Stage 2 preview): Configuration → Reasoning LLM
   (`openai_compatible` for OpenAI/Ollama/vLLM/LM Studio/OpenRouter, `anthropic`, or `mock`
   for a scripted demo). With no provider configured the harness is fully usable and the
   "Run agent loop on objective" button is disabled.
2. **Run the loop**: Agent view → *Run agent loop on objective* (or
   `HarnessApp.run_agent(objective)`). `AgentSession` sends the system prompt + compacted
   context + every tool schema (normalised to the provider's dialect) and executes returned
   tool calls, appending results as tool messages, until a final answer or the iteration
   limit. TODO changes, verification and compaction happen through tools/context.
3. **End-effector control tools available to the model** (and in the UI panel / Python):
   * `solve_ik(x, y, z, orientation…)` – IK solution **without moving**, with residuals and
     iteration count.
   * `move_to_pose(x, y, z, orientation…)` – IK + joint-space motion.
   * `move_linear(x, y, z, orientation…)` – straight-line TCP path with orientation slerp
     and IK at every waypoint (planned fully before moving).
   * `move_relative(dx, dy, dz, droll_deg, dpitch_deg, dyaw_deg)` – relative TCP move that
     keeps the orientation (or applies world-frame rotation deltas).
   * plus `move_to_joints`, `set_gripper`, `grasp_object`, `verify_grasp`, `get_effort`,
     `open/close_gripper`, `move_home/ready`, `stop_motion`, `emergency_stop`, `wait_until`,
     perception, WAM/VLA (`wam_act`, `stop_wam`, `wam_status`, `wam_wait`,
     `wam_list_executions`), script-library and TODO tools.
   * **Tool naming follows the Agentic GR00T 2 showcase**: `move_to_pose`, `move_to_joints`,
     `set_gripper`, `get_image`, `get_robot_state`, `localize_object`, `wam_act`, `stop_wam`
     (full rename in code, tool registry, sandbox globals, UI, prompts, tests and docs —
     there are no alias duplicates).
4. **Choosing the grasp rotation** – the orientation convention (documented in every tool
   description and returned in every result):
   * `approach_pitch_deg`: angle of the gripper's approach axis (wrist → fingertips) from
     **straight up**: `0` = pointing up, `90` = horizontal (parallel to the table),
     **`135` = 45° below horizontal** (points down at the table at 45°), `180` = straight
     down into the table (often collides with table/object and is frequently infeasible
     because `wrist_flex` is limited to ±90°).
   * `approach_yaw_deg`: horizontal lean direction: `0` = +X forward, `90` = +Y left,
     `180` = −X back, `−90` = −Y right.
   * `roll_deg`: spin about the approach axis (0 keeps the fingers opening horizontally).
   * `approach_direction` `[x,y,z]`, `quaternion` `[w,x,y,z]`, `euler_rpy_deg`, or
     `keep_orientation` for full manual control.
   For example the model can try `solve_ik(..., approach_pitch_deg=135)` first, fall back to
   another pitch/yaw if it does not converge, then approach above the object with
   `move_to_pose` and descend along a straight line with `move_linear` before closing the
   gripper.
5. **Same IK on the physical arm**: the hardware adapter uses a pure-NumPy kinematic model
   parsed from the vendored B601 chain (FK, DLS IK, TCP pose, `move_cartesian`,
   `move_linear_cartesian`), so the same end-effector tools work for simulation and hardware.

### Grasping with force feedback, scripted policies and vision

* **Predict → close with force → look → confirm.**
  `localize_object` returns a `grasp_suggestion` including `expected_width_m` (predicted
  clear jaw gap) and candidate grasp orientations. `grasp_object(expected_width_m=...,
  target_force_n=...)` closes in steps, reads contact-force feedback after every step and
  stops when the target force is reached, reporting the measured width and prediction error.
  `verify_grasp(object_prompt=..., lift_m=...)` then lifts slightly, localises the object
  again and confirms only when force/opening and visual evidence agree. Force sources are
  labelled (`sim_contact` in simulation, `motor_torque` estimate on the physical arm, `none`
  otherwise — `grasp_object` refuses without feedback).
* **Code-as-policy scripts.** The LLM can save validated Python policies with `save_script`
  into organized folders (`data/scripts/<folder>/<name>.py`, index in `scripts/index.json`)
  and run them with `run_script` through the same sandbox and tool bridge as
  `execute_python`.
* **Script-scoped end-effector/IK configuration.** Inside `execute_python` / `run_script`
  policies, `configure_end_effector(...)` temporarily adjusts the effective TCP
  (`tcp_offset_m`, `tcp_rotation_rpy_deg`), tool collision primitives (`tool_geometry`),
  IK options and tightening-only motion constraints; `get_end_effector_config()` inspects
  them and `reset_end_effector_config()` restores defaults immediately. Every new script
  starts from the robot defaults, the context is automatically discarded on completion,
  exception, timeout, cancellation or crash, and tool geometry is included in collision
  checks and trajectory planning.
* **`ask_model` inside policies.** `ask_model(question, schema=..., context=...)` lets a
  policy ask the configured reasoning LLM for a JSON-formatted decision (e.g. confirm a firm
  grip from force/visual evidence, or ask where to plug in a connector) with schema
  validation, one retry on invalid JSON and a recorded `python.ask_model` event.
* **Annotated images the model can see.** `localize_object` writes an overlay with tinted
  masks, `#index label score` badges, centroid pixel coordinates and an 8×8 coordinate grid,
  and returns `llm_images`; the agent loop attaches these images (and camera images from
  `get_image`) to the conversation for vision-capable providers (OpenAI-compatible,
  Anthropic, mock).

## Repository layout

```
GOAL.md                  living project charter: objective, progress, deliverables, limitations
AGENTS.md                permanent development rules (for humans and coding agents)
README.md                this file
pyproject.toml           package metadata and optional extras
configs/default.yaml      reference configuration (all defaults)
scripts/                 tracked setup/start/test/build/audit/server entry points + asset generators
src/zion_agent/           application package (HarnessApp facade, tools, robots, sim, perception, VLA, LLM, UI, training)
  app.py                 HarnessApp facade (wires everything; usable headless)
  tools/                 unified tool registry and all built-in tools (same path for UI/Python/LLM)
  ui/                    PyQt6 desktop application (theme, views, main window)
  sim/                   MuJoCo engine, kinematics/IK, scenes, vendored ReBot B601-RS description
  robots/                base interface, simulation adapter, real B601-RS CAN adapter, parity config, registry
  perception/            provider interface, SAM 3.1 local/remote, labelled fallback, spatial, overlay, manager
  vla/ llm/ voice/ agent/ benchmarks/ training/   optional AI, agent loop, evaluation and dataset code
tests/                   automated unit, integration, UI, parity, cable, dataset and audit tests
library/                 reusable asset/room/scene/task library + manifests and schemas (simulation data)
datasets/                good datasets + diagnostics + viewer + HUD videos to keep (see datasets/README.md)
tools/                   GITIGNORED local-only toolchains/helpers (Blender + Blender MCP; see tools/README.md)
models/                  GITIGNORED optional local model weights (never downloaded automatically)
data/                    GITIGNORED runtime state created on use (config, SQLite DBs, observations, attempts)
docs/                    human guides, architecture, hardware, models, simulation, tools, dataset, testing, evidence, limitations
../scraps/               ARCHIVE OUTSIDE REPO of old/legacy/improved-away data (not deleted; see ../scraps/README.md)
```

## 3D asset, room and simulation-scene library

A reusable MuJoCo-ready asset/scene library lives under `library/` with full
documentation in [`docs/asset_library/README.md`](docs/asset_library/README.md)
and a complete generated inventory in
[`docs/asset_library/inventory.md`](docs/asset_library/inventory.md). It
includes 16 tables (5 reconstructed from `refs/table/` + 11 variations), 35
objects (reference reconstructions, generic manipulable objects and 8 Poly
Haven CC0 imports), 24 procedural rooms and 36 reproducible scenes (12
benchmark + 24 randomized) plus 2 ReBot-mounted scenes. Blender 4.5.9 LTS and
a verified Blender MCP bridge are in `tools/third_party/`; generation scripts are in
`scripts/assets/`. Only lightweight validation/previews were run on this
notebook — see `docs/asset_library/dedicated_pc.md` for the heavier work to
run on the dedicated PC.

The library was then expanded with a large procedural task/scene collection
under `library/task_sources`, `library/tasks`, `library/task_scenes` and
`library/schemas` (see [`docs/task_library/README.md`](docs/task_library/README.md),
[`INVENTORY.md`](docs/task_library/INVENTORY.md) and
[`SKILL_COVERAGE.md`](docs/task_library/SKILL_COVERAGE.md)): hundreds of
structured manipulation tasks across networking/server racks, electrical
equipment, computer hardware, mechanical assembly/tools, household,
deformables, packaging/sorting and lab handling, each materialised in multiple
deterministic room/table/lighting/camera/placement variations with prepared
SAM 3.1 perception configs and future evaluation/Qwen-SFT/GRPO schemas. Only
generation and compile-only structural validation were run on this notebook;
physics, rendering, perception and model testing remain dedicated-PC work.

A subsequent **global visual realism overhaul** (`docs/visual_overhaul.md`)
rebuilt all 3 harness scenes as complete indoor labs, added reusable room
dressing (rugs, outlets/conduits, posters/clocks, cabinets, shelving, plants,
ceiling grids, service details) to all 24 rooms / 36 library scenes / 927 task
scenes, retuned lighting rigs, added generated textures and enriched every
procedural object family (recessed RJ45/USB/IEC/SFP ports with contacts and
LEDs, detailed PC hardware, tools and household models). Evidence with
before/after screenshots is in `docs/evidence/visual_overhaul/`.

## VisionPsy2-850M SFT/GRPO pipeline and isolated MuJoCo dataset

`src/zion_agent/training/` adds a strict training pipeline for `qvac/VisionPsy2-850M`:
loss masks train **only valid assistant tool-call tokens** (plus optional guarded short
`Thinking:` notes), masking prompts/goals/images/tool responses/telemetry and bad initial
recovery calls; GRPO rewards use independent MuJoCo verification, tool-schema validity,
grip/force safety, concise thinking, recovery and multi-view checks; LoRA targets are
explicit (`q/k/v/o/gate/up/down_proj` + detected Qwen3.5 linear-attention/SSM projections;
vision/merger projections optionally disabled). The Colab T4 notebook
`notebooks/visionpsy2_mujoco_sft_grpo_t4.ipynb` contains placeholder-guarded repo/dataset
cells, smoke tests, masked SFT training, online MuJoCo GRPO and a save cell. Phase 2
generation (`generate_grpo_dataset.py`, now archived in `../scraps/legacy_training/`)
produced the earlier v1 `one_shot`/`autocorrected`/`recovery` dataset; the v1 output and
pipeline doc are superseded and archived under `../scraps/legacy_training/` and
`../scraps/artifacts_scrap/grpo_dataset_v1/`. Use the v2 dataset and docs linked below.

The superseding **clean shortest-valid-path dataset v2** lives in
`datasets/grpo_dataset_v2/` (production POV path, two labels only, masked failed recovery
calls, deterministic replay, robot-agnostic sanitized model-facing text and automated
zero-banned-term audit). **Final measured build (2026-12-21): 31/31 registered scenarios
verified — 31 `one_shot`, 0 `recovery`, zero failed attempts — in 12 MB with 124 linked
RGB/overlay JPEGs, minimized 1691 → 554 tool calls, deterministic replay all-pass, audit
`ok=true` with 0 banned terms and 0 absolute paths.** All eight dual-arm scenarios now use
genuine cooperative observation-driven policies with independent physical verifiers
(shared workspace staging, offset stabilizer handles/posts, task-specific red/green
fiducials and target frames, left-hold contact/drift, handoff trace, insertion depth/
lateral/axis and safety/force checks; see [docs/multi_robot.md](docs/multi_robot.md) §6).
The builder `scripts/build_dataset_v2.py` supports parallel isolated workers, atomic
per-task checkpoints with persisted media and `--resume`/`--force`; the dataset is
audited by `scripts/audit_dataset_v2.py` and reviewed with exact-instruction HUD MP4s from
`scripts/render_dataset_v2_videos.py`. Diagnostics, viewer and videos live in sibling
folders under `datasets/`; see [datasets/README.md](datasets/README.md) and
[docs/training/clean_dataset_v2.md](docs/training/clean_dataset_v2.md). The old v1
generator/dataset/pipeline docs are archived at `../scraps/legacy_training/` and
`../scraps/artifacts_scrap/grpo_dataset_v1/`, and the previous 29-row v2 build is in
`../scraps/dataset_v2_pre_genuine_policies/` (not deleted).

## Documentation

* [docs/USER_GUIDE.md](docs/USER_GUIDE.md) – human guide: GUI + terminal workflows, capabilities, safety, where things live
* [docs/DIAGNOSTICS.md](docs/DIAGNOSTICS.md) – troubleshooting guide: GUI/sim/robot/perception/VLA/LLM/voice/testing/dataset diagnosis, archive/scraps, commands
* [datasets/README.md](datasets/README.md) – clean dataset v2, diagnostics, viewer and HUD videos
* [GOAL.md](GOAL.md) – objective, stages, progress, remaining work, known limitations, test status
* [AGENTS.md](AGENTS.md) – architecture rules, conventions, safety, testing and self-correction rules
* [docs/architecture.md](docs/architecture.md) – components, data flow, extension points
* [docs/hardware_rebot_b601.md](docs/hardware_rebot_b601.md) – verified ReBot Arm B601-RS facts, adapter mapping, safety
* [docs/models.md](docs/models.md) – SAM 3.1, SmolVLA, per-model memory/latency findings and backend matrix
* [docs/simulation.md](docs/simulation.md) – MuJoCo choice, scenes, robot model, IK, rendering, no-cheating rules
* [docs/visual_overhaul.md](docs/visual_overhaul.md) – global visual realism overhaul, environment/assets, lighting and visual evidence
* [docs/tools.md](docs/tools.md) – every tool, conventions, schemas, sandbox
* [docs/dataset.md](docs/dataset.md) – episode recording, exports, LeRobot compatibility notes
* [docs/testing.md](docs/testing.md) – test strategy, how to run, mocked vs real tests, benchmark scenarios
* [docs/sim2real_hardening_audit.md](docs/sim2real_hardening_audit.md) – anti-cheating/sim-to-real audit, URDF vs LeRobot 1/2-arm parity, recovery toolkit, cable/latch/slip stress results and latency benchmarks
* [docs/limitations.md](docs/limitations.md) – everything that is NOT done, NOT tested or not feasible
* [docs/requirements_and_edge_cases.md](docs/requirements_and_edge_cases.md) – required packages/hardware, camera/depth/3D edge cases, missing cameras/intrinsics/extrinsics, new robot models and training-specific degradation behavior
* [docs/training/clean_dataset_v2.md](docs/training/clean_dataset_v2.md) – clean shortest-valid-path dataset v2 (production POV path, sanitization, replay, minimization)
* `../scraps/README.md` – manifest of archived legacy/v1 data and old runtime state (outside this repository)
* [docs/benchmark_results.md](docs/benchmark_results.md) – measured memory/CPU/throughput on the 8 GB target
* [docs/voice.md](docs/voice.md), [docs/ui.md](docs/ui.md), [docs/development.md](docs/development.md)

## Qwen 3.5 0.8B three-stage training pipeline (SFT → GRPO → general RL)

The training stack now targets **`Qwen/Qwen3.5-0.8B`** (default; `Qwen/Qwen3.5-0.8B-Base`
and `qvac/VisionPsy2-850M` remain explicit alternatives) with three modular stages in
`src/zion_agent/training/`:

* **Stage 1 SFT** (`sft_formatting.py`, `qwen35_chat.py`, `qwen35_collator.py`,
  `stage_sft.py`, `qwen35_model.py`, `lora_adapter.py`): compact decision-point samples,
  exact Qwen3.5 XML tool-call loss masking, bilingual prompt variations, synthetic
  physical-relationship auxiliary data, internal LoRA / optional PEFT / QLoRA / full
  fine-tuning, resumable checkpoints and regression gates.
* **Stage 2 GRPO** (`stage_grpo.py`, `tool_env.py`): online production tool-env rollouts,
  verifier-backed + bounded process rewards, group-normalized advantages, clipping,
  reference-adapter KL, entropy monitoring, Stage-1 replay, reward-hacking detection.
* **Stage 3 general RL** (`stage_rl.py`): PPO over robot-agnostic MuJoCo/Menagerie
  environments with a tokenized discrete action codec and Qwen3.5 actor/critic head,
  reference KL, replay, held-out robot/task evaluation and regression gates.

Public companion repository (configs, notebook, clean dataset, prompt variations,
physical-reasoning datasets, research/reproducibility docs):
**https://github.com/gabrielbosse1/zion-agent-qwen35-training**. The Colab notebook is
`notebooks/train_qwen35_robotics_three_stage_colab.ipynb` (the legacy notebook path is
upgraded to the same content); all user-configurable values are in the first cell,
credentials come from Colab Secrets, and MuJoCo Menagerie is never cloned (sparse fetch
infrastructure only). Research/design notes: `docs/training/three_stage_pipeline_research.md`. The full smoke configuration (baseline eval + SFT + GRPO + RL + eval/regression gates + export) was verified end-to-end with real `Qwen/Qwen3.5-0.8B` weights on the PC's 8 GB AMD Radeon GPU in 218.4 s; smoke mode keeps real evaluation and regression gates (4 eval cases, 16 tokens).

## Status in one paragraph

Stage 1 is functionally complete and tested: **441 collected tests, 440 passed, 1 skipped**
(`scripts/run_tests.sh -q`, exit 0; Python 3.12, MuJoCo 4.2, PyQt6, no GPU, offscreen Qt;
the skip is the optional torch dry-run), including the 2026-12-21 genuine cooperative
dual-arm policies/independent verifiers and complete 31-scenario clean dataset v2
(31/31 one-shot verified episodes, 124 linked media, 31/31 `replay_exact` HUD videos; see
`datasets/README.md`), plus 1-arm/2-arm LeRobot parity, recovery/force tools,
cable/port/latch/slip scenarios, and asset/task-library validation (209/209 objects,
1049/1049 task scenes compile-only). The MuJoCo simulation of the ReBot Arm
B601-RS uses the upstream measured MJCF/URDF from Seeed's reBot-DevArm repository and holds,
moves, grasps and places objects via perception + IK; full 6-DoF end-effector control
(`solve_ik`, `move_to_pose`, `move_linear`, `move_relative`) with a documented grasp-angle
convention works in simulation, in sandboxed Python and from the UI, with the same tool
surface exposed to an LLM.

SAM 3.1 is integrated through `transformers` (`Sam3Model`) and our own self-hostable
`scripts/sam_server.py`. **Real SAM 3.1 weights were downloaded and ran through the local
provider on a rendered simulation frame**: with float32 on CPU it took ~7 s to load, ~124 s
per prompt and ~3.7 GB peak RSS, returning correct masks and 3-D positions for "red cube",
"blue block", "yellow cylinder" and "green bin" (scores 0.50–0.90, docs/models.md §2). Local
CPU inference therefore *works* but is slow; the remote / local-subprocess backends are the
recommended path, and the UI always distinguishes SAM 3.1 from the explicit, non-semantic
fallback segmenter. SmolVLA is integrated via remote/local backends against a self-hostable
action server, but real SmolVLA inference was **not** run on the target (LeRobot/torch not
installed in the base environment, weights not downloaded). The physical ReBot adapter —
now including pure-NumPy FK/IK end-effector control — is implemented against the verified
`motorbridge` API and unit-tested with a faithful fake controller, but has **not** been
tested on real hardware. No LLM is required or called in Stage 1.
