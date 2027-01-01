# Architecture

Zion Agent is one Python process (the harness) plus optional helper processes
(sandboxed Python, SAM 3.1 server, LeRobot, policy server). Everything the operator, the
sandboxed code and a language model can do goes through **one tool registry**.

## 1. Layers

| Layer | Modules | Responsibility |
|---|---|---|
| Facade | `app.py` (`HarnessApp`) | Constructs and wires every subsystem; robot selection, mode switching, recording, export, config replacement, agent loop entry point. |
| Harness contracts | `harness/contracts.py`, `harness/episode.py`, `harness/dataset.py`, `harness/adapters/` | Invariant episode framing (raw episodes, tool-view projections, dynamic camera selection, IK-required execution) with thin adapters for simulation, LeRobot benchmarks/robots and RL — see [harness_architecture.md](harness_architecture.md), including the dataset freshness stamp that forces rebuilds after commits to `main` |
| Tools | `tools/base.py`, `tools/observation.py`, `control.py`, `manipulation.py`, `perception_tools.py`, `vla_tools.py`, `todo_tools.py`, `script_tools.py`, `meta.py` | Tools with strict JSON-schema subset validation, uniform `ToolResult`, events, side-effect docs; canonical GR00T-style names; `grasp_object`/`verify_grasp`/`get_effort` for force-aware grasping; `grip_by_sight` (`visual_grasp.py`, `grip_views.py`) for gripping with fixed or wrist cameras, with or without depth; `save_script`/`list_scripts`/`get_script`/`run_script`/`delete_script` for the script library. |
| Model contract | `sim2real.py` | Removes from everything a model receives what a real robot could not report, such as scene names, simulator fields and ground truth. |
| Execution | `sandbox.py`, `sandbox_worker.py` | Child-process Python runtime; AST + builtin restrictions; POSIX rlimits; hard timeout; tools bridged over stdin/stdout JSON lines. |
| Agent | `agent/loop.py`, `agent/prompts.py`, `llm/` | Provider-independent chat/tool/structured-output normalisation, OpenAI-compatible, Anthropic, opencode and mock providers, loop with TODO/compaction/verification. |
| State | `todo.py`, `context.py`, `events.py`, `dataset.py` | Persistent TODO + KV state, deterministic context compaction, event bus + SQLite + JSONL, episode recording + exports. |
| Robots | `robots/base.py`, `contact_skills.py`, `simulation.py`, `rebot_b601.py`, `rebot_b601_config.py`, `b601_kinematics.py`, `registry.py`, `system.py`, `lerobot_adapter.py`, `calibration.py`, `kinematics.py`, `urdf.py` (plus test-only `mock.py`); LeRobot itself runs in `lerobot_bridge/worker/` | `RobotInterface` (canonical joints/pose/commands, `solve_ik` / `move_cartesian` / `move_linear_cartesian`, `force_telemetry`), `RobotSystem` for any number of arms with arm namespaces and per-arm camera bindings, an emergency stop that reaches all arms in parallel, MuJoCo adapter (shared dual-arm engine), real B601 physical CAN adapter sharing one LeRobot RS configuration/limits/calibration record, registry of ReBot and LeRobot arms, with removed placeholder and mock entries marked unsupported. |
| Simulation | `sim/engine.py`, `contact_arm.py`, `kinematics.py`, `scenes.py`, `force_monitor.py`, `assets/` | MuJoCo model with 1–2 namespaced robot mounts sharing one physics world (inter-robot contacts/clearance), gravity-compensated PD control, DLS IK, force/torque/impulse and overload/damage telemetry, RGB/depth/segmentation rendering on a dedicated render thread; scene registry includes legacy + upgraded/new single/dual showcase scenes backed by library task scenes. |
| Cameras | `cameras/base.py`, `sim.py`, `realsense.py`, `video.py`, `lerobot.py`, `manager.py` | Pull-based simulation cameras, webcams and network cameras, LeRobot cameras, threaded RealSense source with bounded `FrameBuffer`, naming/alias/association/overrides. |
| Perception | `perception/base.py`, `sam31.py`, `remote.py`, `fallback.py`, `mock.py`, `spatial.py`, `overlay.py`, `manager.py` | Provider-independent segmentation, RLE masks, 3-D spatial reasoning from depth + extrinsics, 2.5D pose + `grasp_suggestion`, SAM 3.1 backends, chain/auto selection, overlays annotated for both humans and vision models (`#id label score`, centroid `(x,y)`, pixel grid). |
| Code-as-policy | `script_library.py`, `tools/script_tools.py`, `sandbox.py`, `sandbox_worker.py`, `robots/end_effector.py`, `tools/end_effector_tools.py` | Folder-organized validated script store (`data/scripts/`), child-process sandbox with tool bridge, `ask_model(question, schema, context)` structured-JSON LLM bridge, and isolated per-execution `ScriptConfigContext` for temporary TCP/tool/IK/motion configuration (auto-discarded on script end). |
| VLA | `vla/base.py`, `policy.py`, `binding.py`, `demonstration.py`, `manager.py` | Delegation state machine (queued/running/succeeded/failed/timed_out/cancelled), verification notices, control loop for every LeRobot policy (own process or remote server), matching of policy values with joints and cameras, scripted demonstration. See [policies.md](policies.md). |
| Voice | `voice/vocabulary.py`, `voice/controller.py` | Pronunciation aliases, fuzzy wake-word matching, optional openWakeWord/Porcupine + faster-whisper backends, microphone loop. |
| Resources | `resources.py` | psutil-based memory/CPU monitor, bounded history, admission checks, capability detection, model footprint registry. |
| UI | `ui/main_window.py`, `operate_view.py`, `robots_view.py`, `cameras_view.py`, `policies_view.py`, `datasets_view.py`, `recordings_view.py`, `benchmarks_view.py`, `activity_view.py`, `testing_view.py`, `model_view.py`, `console_view.py`, `system_view.py`, `settings_view.py`, `widgets.py`, `theme.py` | PyQt6 desktop app, one screen per subject; worker threads via `TaskRunner`; events marshalled to the Qt thread. |
| Testing / POV | `testing/manager.py`, `interaction.py`, `observations.py`, `scenarios.py`, `evaluation.py`, `training_data.py`, `opencode_api.py`, `versioning.py`; `agent/model_interface.py`; `ui/testing_view.py` | Manual model-POV sessions with exact production prompt/tools/execution, multimodal observation inspection, Code-as-Policy traces, autonomous evaluation + independent verification + diagnosis + guarded fixes, reviewed training dataset/exports, localhost HTTP API for OpenCode. |
| Training | `training/` | Trajectories, reconstruction with SAM 3.1, verifiers, SFT, GRPO, tool RL, general RL, checkpoints. See [training.md](training.md) and [datasets.md](datasets.md). |
| Reinforcement learning | `rl/` | Gymnasium-style environments for the arm, Menagerie robots, Meta-World and the DeepMind Control Suite. See [robot_agnostic_rl.md](robot_agnostic_rl.md). |
| Benchmarks | `benchmarks/runner.py`, `startup_probe.py`, `scenarios.py` | Resource benchmark and seven simulation scenarios that score against ground truth. |

## 2. Data and control flow

```
operator / LLM / Python ──► ToolRegistry.execute(name, args, ctx)
                                 │ validate schema (defaults applied)
                                 ├─ emits tool.call ──► EventBus ──► EventLogPipeline (SQLite + JSONL)
                                 │                                ├─► DatasetRecorder (active episode)
                                 │                                ├─► ContextManager (structured state)
                                 │                                └─► UI EventBridge (Qt queued signal)
                                 ├─ handler(ctx, **args) ──► subsystem managers ──► robot / cameras / providers
                                 └─ emits tool.result
```

* **Events** (`events.Event`): `kind`, `source`, `data`, `ts`, `session_id`, `id`. In memory a
  bounded `deque` (`recording.max_events_in_memory`); durable history in SQLite (`zion_agent.db`)
  with indexes on kind/timestamp; JSONL mirror at `data/logs/events.jsonl`.
* **Context** (`context.ContextManager`): ingests every event except noisy ones
  (`camera.captured`, `robot.state`, …) into a structured `ContextState` (objective, current
  task, completed, remaining TODOs, observations, environment, tool outputs, failures,
  decisions, history digest, recent events) persisted in `tasks.db` after each event.
  `compact()` folds `recent_events` into `history_digest` (counts + bounded key actions)
  while keeping the latest `keep_recent_events`; output is a deterministic Markdown summary
  plus the JSON payload. No LLM is needed; later an LLM can additionally summarise the same
  structured state.
* **TODO** (`todo.TodoManager`): `tasks` table + `state` KV table. Statuses: pending,
  in_progress, completed, failed, blocked, cancelled. Verification is separate
  (not_required / unverified / verified / failed). Dependencies block start/complete unless
  `force`. Ordering via `order_index` + `reorder(before_id|after_id)`. Subtasks via
  `parent_id` with cycle protection. Failure counts and last error are kept for recovery.
* **Dataset** (`dataset.DatasetRecorder`): subscribes to the bus; episodes in `dataset.db`;
  frames as JPEG + float16 `.npy` on disk under `data/episodes/<id>/frames/`; exports under
  `data/exports/export_*` (see [datasets.md](datasets.md)).
* **Testing / training dataset** (`testing/`): `POVSession` and `AutonomousTester` use the same
  `model_interface` helpers and `ToolRegistry`; `ObservationInspector` records actual tool
  observation data/assets; `TrainingDataset` preserves trajectories with linked media and
  explicit human review labels, exporting Qwen-style chat/tool rows separately from
  LeRobot-style action links. Ground truth is used only in post-attempt verifiers/diagnostics.
  See [testing_pov.md](testing_pov.md).

## 3. Threading model

| Thread | Owns |
|---|---|
| Qt main thread | All widgets, timers, `TaskRunner` callbacks |
| `ui-task-N` (daemon per action) | Tool calls, Python runs, model load/unload, exports, robot switching, preview captures |
| `mujoco-render` (one per `MuJoCoEngine`) | All MuJoCo GL rendering (RGB, depth, segmentation); physics is protected by `engine.lock` |
| `vla-<id>` (daemon per execution) | VLA backend run loop (calls robot tools directly through `RobotInterface`) |
| `realsense-<serial>` (daemon, optional) | Frame grabbing into a bounded `FrameBuffer` |
| `memory-monitor` (daemon) | 1 s psutil sampling into bounded history |
| `voice-input` (daemon, optional) | Microphone → wake word → STT → callback |

Rules: never touch Qt widgets off the UI thread; all GL rendering on the render thread;
robot adapters are internally locked; `HarnessApp.select_robot` swaps the robot under a lock;
only one VLA execution runs at a time.

## 4. Canonical conventions

* Joints: `shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_yaw, wrist_roll, gripper`
  (`J1..J7`, `joint1..joint7` accepted as tool aliases).
* Arm angles: degrees, URDF/MJCF raw frame (the physical adapter negates LeRobot's public
  frame; see [hardware_rebot_b601.md](hardware_rebot_b601.md)).
* Gripper: `gripper_open_percent` ∈ [0, 100]; raw gripper joint = 270° ↔ 0.05 m slide.
* TCP: metres, quaternion `[w, x, y, z]`; base frame X forward, Y left, Z up. TCP = `gripper_end`
  frame; the gripper approach axis is `+X` of the TCP frame, fingers open along `±Y`.
* Grasp orientation convention (all end-effector tools, UI panel, docs): `approach_pitch_deg`
  is the angle of the approach axis from straight **up** — 0 = up, 90 = horizontal,
  135 = 45° below horizontal, 180 = straight down; `approach_yaw_deg` 0 = +X forward,
  90 = +Y left, 180 = −X back, −90 = −Y right; `roll_deg` spins about the approach axis.
  `approach_direction [x,y,z]`, `quaternion`, `euler_rpy_deg` and `keep_orientation` are
  alternatives. `mathutil.approach_quat()` is the single implementation.
* Camera depth: metres along the optical axis; pinhole intrinsics `fx=fy=(h/2)/tan(fovy/2)`.
  Camera pose is OpenGL convention (X right, Y up, Z back), camera-to-world.
* Deprojection: `X=(u-cx)z/fx`, `Y=(v-cy)z/fy`, `Z=z`; world = `pos + R_cam @ (X, -Y, -Z)`.

## 5. Provider independence and extension points

| To add… | Implement | Register/select |
|---|---|---|
| a robot | `RobotInterface` subclass in `robots/` | add a `RobotDescriptor` + `create_system` branch in `robots/registry.py` |
| force/compliance limits | per-body `force_limits` in `assetlib/compliance.py` / scene XML custom numerics | consumed by `sim/force_monitor.py` and surfaced via `get_force_telemetry` |
| a simulation scene | MJCF in `sim/assets/` including `rebot_rs/mjcf/rs_arm_light.xml` | `SceneSpec` in `sim/scenes.py` (appears automatically in the unified selector) |
| a camera | `CameraSource` subclass in `cameras/` | its type in `cameras/manager.py` |
| a segmentation model | `SegmentationProvider` subclass | branch in `PerceptionManager._build_provider` + provider combo |
| a VLA backend | `VLABackend` subclass (`run(execution, request, hooks)`) | branch in `VLAManager._build_backend` + backend combo |
| an LLM provider | `LLMProvider` subclass returning normalised `LLMResponse` | branch in `llm/providers.py:create_provider` |
| a wake-word/STT engine | `WakeWordBackend` / `SpeechToTextBackend` subclass | factories in `voice/controller.py` |
| a tool | `Tool(...)` with schema + handler `(ctx, **args) -> dict` | add to the matching `*_tools()` factory |

## 6. Operating modes

`lightweight` (default): 320×240 @ 8 fps cameras, depth enabled but depth recording off,
queue 2, UI preview 4 fps / 320 px. `normal`: 640×480 @ 15 fps, queue 4, preview 8 fps,
depth recording on. `remote`: 640×480 @ 10 fps, queue 3, and AI backends default to remote.
Modes only change presets (`config.MODE_PRESETS`); tool names, schemas, robot interfaces and
the agent loop are identical.

## 7. Memory strategy (8 GB target)

* Measured baseline: ~1.13 GiB RSS with the MuJoCo simulation connected, ~97 MiB with no
  robot connected (startup-only/no-simulation baseline), ~1.20 GiB peak with cameras +
  fallback segmentation.
* Simulation dominates because of mesh assets; unused wrist-camera variants were removed
  from the scene model (`rs_arm_light.xml`, ~300 MiB saved).
* No AI model is loaded at start-up. Optional models are lazy, gated by
  `resources.check_resources` (free RAM + reserve; optional budgets) and explicitly unloaded.
* Frame memory: pull-based simulation cameras (no cached pixels), bounded `FrameBuffer` for
  threaded sources (oldest frame dropped and counted), smaller UI preview resolution,
  dataset frames streamed to disk, events bounded in RAM, tool payloads/events summarised.
* The benchmark and the System screen show RSS, peak, free RAM and CPU; the benchmark adds per-subsystem
  budgets.

## 8. Reading the code

Each step uses only what the ones before it explain.

| Step | Read | You learn |
|---|---|---|
| 1 | `__main__.py`, `ui/app_qt.py`, `config.py`, `app.py` | How the program starts and which parts it owns |
| 2 | `tools/base.py`, then `tools/observation.py`, `control.py`, `geometry.py`, `manipulation.py` | The one path of every action |
| 3 | `robots/base.py`, `system.py`, `registry.py`, `simulation.py`, `rebot_b601.py`, `lerobot_adapter.py` | How a tool reaches an arm |
| 4 | `sim/scenes.py`, `sim/compose.py`, `sim/engine.py` | Scenes, physics and pictures |
| 5 | `cameras/`, `perception/manager.py`, `sam31.py`, `spatial.py` | From a picture to a position |
| 6 | `configs/prompts/agent.md`, `agent/loop.py`, `llm/`, `sim2real.py`, `context.py`, `todo.py` | How a model decides and what it may see |
| 7 | `sandbox.py`, `sandbox_worker.py`, `script_library.py`, `tools/script_tools.py` | Code as Policy |
| 8 | `vla/`, `lerobot_bridge/` | Learned policies and LeRobot |
| 9 | `ui/main_window.py`, then the screen you need | The window |
| 10 | `trajectories/`, `training/trajectories.py`, `reconstruct.py`, `pipeline.py`, `stage_*.py`, `rewards.py`, `rl/` | Training |
| 11 | `testing/`, `tests/`, `.github/workflows/` | How all of this is checked |

`sim/engine.py`, `tools/control.py` and `assetlib/procedural_assets.py` are long: open them for one function,
not from top to bottom.
