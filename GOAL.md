# GOAL.md — Zion Agent Project Charter (living document)

_Last updated: 2026-12-19 (testing/POV extension, pre-Phase-2 safety campaign, 3D asset/scene library, simulation-realism & multi-robot suite, real robot-model/LeRobot parity restoration and integrated non-blocking setup panel)._

## 1. Objective

Build a fully open-source, modular, extensible **agentic robotics harness** inspired by
NVIDIA's *Agentic GR00T 2* showcase, recreating its architecture with open-source models,
libraries and tools, and making it work with both a physical **ReBot Arm B601-RS** and
arbitrary custom simulations.

The reasoning LLM is the eventual central intelligence, coordinating:

* **visual perception** — SAM 3.1 (Segment Anything with Concepts, Object Multiplex),
* **executable Python code** — a controlled runtime exposing the same tool functions,
* **direct robotics tools** — observation, motion, gripper, stop, task management,
* **a VLA policy** — SmolVLA (LeRobot) for dexterous/contact-rich manipulation, always
  followed by explicit verification.

**Mandatory Stage 1 constraint:** the harness itself is complete and fully operational
**without any LLM**. The LLM integration layer is provider-independent and tested with
mocked providers only. Everything is designed for **8 GB RAM, CPU-only** operation, with
explicit resource checks, lazy loading and memory reporting.

## 2. Target architecture

```
                      ┌──────────────────────────── UI (PyQt6) ────────────────────────────┐
                      │ Agent view · Environment view · Usage · Configuration · Data       │
                      └───────────────▲───────────────────────────────────▲────────────────┘
                                      │ events (bus, SQLite, JSONL)       │ tool calls / python
┌───────────────┐        ┌────────────┴───────────┐           ┌───────────┴───────────────┐
│ LLM provider  │◄──────►│   AgentSession loop    │──────────►│   ToolRegistry (73 tools)  │
│ layer (future)│        │  (objective, TODO,     │           │  observation · control ·   │
│ OpenAI-compat │        │   compaction, verify)  │           │  perception · vla · task · │
│ Anthropic ... │        └────────────┬───────────┘           │  code · meta               │
└───────────────┘                     │                       └───────────▲───────────────┘
                              ┌───────▼────────┐                          │ JSON-RPC over stdio
                              │ ContextManager │                  ┌───────┴────────┐
                              │ + TodoManager  │                  │ PythonSandbox  │
                              │ (SQLite)       │                  │ child process  │
                              └────────────────┘                  └────────────────┘
        ┌───────────────────────┬────────────────────────┬──────────────────────┬──────────────┐
        │ RobotInterface        │ CameraManager          │ PerceptionManager    │ VLAManager   │
        │ SimRobot (MuJoCo)     │ SimCameraSource        │ SAM 3.1 remote       │ demonstration│
        │ ReBotB601RSAdapter    │ RealSenseCameraSource  │ SAM 3.1 local server │ remote SmolVLA│
        │ MockReBot             │ FrameBuffer (bounded)  │ SAM 3.1 in-process   │ local SmolVLA│
        │                       │                        │ fallback (NOT SAM)   │ mock         │
        └───────────────────────┴────────────────────────┴──────────────────────┴──────────────┘
```

Full detail: [docs/architecture.md](docs/architecture.md).

## 3. Major requirements (from the assignment) and how they are met

| Requirement | Status | Evidence |
|---|---|---|
| A. Reasoning LLM integration layer, provider-independent, tool-calling + structured output normalisation, not required to run | **Implemented, tested with mocks** | `llm/`, `agent/loop.py`, `tests/test_llm_agent.py` (OpenAI-compatible & Anthropic adapters against mocked HTTP, normalisation for openai/anthropic/gemini/ollama, structured-output retry, agent loop with scripted providers) |
| B. SAM 3.1 perception via provider-independent interface; structured masks + spatial info; used in simulation and real operation; no simulation shortcuts | **Implemented; real weights tested locally on CPU through `Sam31LocalProvider` (float32: ~7 s load, ~124 s/prompt, ~3.7 GB RSS, correct masks + world positions on the pick_place simulation frame); remote/local-server path supported** | `perception/`, `scripts/sam_server.py`, `tests/test_perception.py`, docs/models.md §2, docs/evidence/sam31_provider_probe.log, overlay `docs/evidence/sam31_real_overlay.png`. Fallback colour segmenter is explicit and never presented as SAM 3.1 |
| C. SmolVLA via structured delegation: status, timeout, cancel, completion notification, verification | **Interface + manager + remote/local backends implemented; real SmolVLA not run** | `vla/`, `scripts/vla_server.py`, `tests/test_vla.py`. Demonstration backend is clearly labelled NOT SmolVLA |
| 3. LeRobot as robotics framework; ReBot B601-RS investigated; adapter isolated; discovery, connect, state, commands, limits, config, cameras, e-stop, health | **Investigated against upstream sources; canonical robot interface + isolated CAN adapter + pure-NumPy FK/IK (TCP pose, solve_ik, move_cartesian, move_linear_cartesian) + simulation + mock; hardware untested** | `robots/` (`rebot_b601.py`, `b601_kinematics.py`), docs/hardware_rebot_b601.md, `tests/test_rebot_adapter.py`, `tests/test_kinematics.py` |
| 3.1 8 GB / CPU-only constraints; memory management; budgets; monitoring in UI; lazy loading; bounded queues | **Implemented & measured** | `resources.py`, `config.py` memory budgets, UI Usage view, docs/benchmark_results.md (~1.13 GiB startup with sim, ~1.20 GiB peak integrated) |
| C. CPU-only AI investigation (not downloading weights just to test) | **Investigated; SAM 3.1 BF16 weights downloaded for a real feasibility test; SmolVLA weights not downloaded** | docs/models.md |
| D. SmolVLA resource-aware backend; CPU/remote; explicit memory/latency reporting; unload; optional separate process | **Backends implemented; remote server protocol tested with stub runtime; local unavailable gracefully without LeRobot** | `vla/remote.py`, `vla/local.py`, `scripts/vla_server.py` |
| E. Lightweight simulation (PyBullet/MuJoCo/...); RGB + depth on CPU; configurable resolution/FPS; accurate ReBot model | **MuJoCo 4.2 chosen; upstream measured ReBot model + 3 scenes; software-GL RGB + metric depth** | `sim/`, docs/simulation.md, `tests/test_sim.py` |
| F. Lightweight native UI; no Electron/Docker/Redis; SQLite for persistence; optional services isolated | **PyQt6 single-process app; SQLite (events, tasks, dataset); optional SAM/VLA servers as subprocess or remote** | `ui/`, `tests/test_ui.py` |
| G. Camera pipeline memory bounds; configurable resolution/FPS/depth; bounded queues; frame dropping; RealSense USB 2.0 investigation | **Implemented; RealSense path unit-tested with a fake driver; no physical camera available** | `cameras/`, docs/hardware_rebot_b601.md §cameras |
| H. Resource benchmark (startup, idle, simulation, camera, SAM if supported, peak, CPU, throughput) | **Implemented & executed** | `benchmarks/runner.py`, `scripts/benchmark.sh`, docs/benchmark_results.md |
| I. Three operating modes (lightweight default, normal, remote) without changing tools/robot interfaces | **Implemented** | `config.MODE_PRESETS`, UI mode selector, `tests/test_integration.py::test_mode_switching...` |
| J. Honest distinction implemented / mocked / remote / local / infeasible | **Maintained throughout docs and UI labels** | docs/limitations.md, docs/models.md, GOAL.md §7 |
| 4. Unified tool system (observation, direct control, VLA) with schemas, validation, consistent results, side effects, errors, timeouts, unit tests; same functions in Python sandbox; sandboxing | **Implemented (70 tools at Stage 1; 73 after multi-robot/force telemetry additions, incl. end-effector `solve_ik` / `move_to_pose` / `move_linear` / `move_relative` with documented grasp-angle convention 0°=up, 90°=horizontal, 135°=45° below horizontal, 180°=down and yaw/roll/direction/quaternion/euler alternatives), tested** | `tools/`, `sandbox.py`, `tests/test_tools.py`, `tests/test_sandbox.py`, `tests/test_end_effector.py`, docs/tools.md |
| 5. Custom graphical harness UI (agent execution view, usage/context view, environment view, configuration view, unified robot/sim selection) | **Implemented (PyQt6, OpenCode-inspired dark theme)** | `ui/`, `tests/test_ui.py`, docs/ui.md |
| 6. Voice input: wake word + STT, English + Brazilian Portuguese, unusual pronunciations, configurable vocabulary/sensitivity, separate wake/STT, optional | **Layer implemented & unit-tested; live audio unavailable (no optional packages / microphone)** | `voice/`, `tests/test_voice.py`, docs/voice.md |
| 7. Long-horizon task management (persistent TODO tool) + context compaction preserving 10 categories, resumable after restart | **Implemented & tested** | `todo.py`, `context.py`, `tests/test_todo.py`, `tests/test_context.py` |
| 8. Physical & simulated environments sharing the harness, tools, perception; accurate ReBot simulation; no simulation cheating | **Implemented; same adapters/tools; ground-truth APIs confined to benchmark evaluation and tests** | `robots/simulation.py`, docs/simulation.md, `tests/test_integration.py` |
| 9. Camera management: discovery, naming, association, settings, feeds, programmatic capture; RealSense incl. USB 2.0 | **Implemented; RealSense fake-driver tested only** | `cameras/` |
| 10. Open-source & provider independence (LLM, VLA, segmentation, STT, wake word) | **Implemented via ABCs + factories** | `llm/`, `vla/`, `perception/`, `voice/` |
| 11. Dataset collection & export (all structured fields; LeRobot-compatible where possible; keep failures) | **Implemented; LeRobot-v2-style export not validated with the LeRobot loader** | `dataset.py`, docs/dataset.md, `tests/test_dataset.py` |
| 12. Extensive automated tests; simulation benchmark scenarios | **291 tests passing; 7 benchmark scenarios** | docs/testing.md |
| 13. Stage 1 deliverables 1–17 (app, adapter, sim, selectors, sim control, SAM integration, cameras, tools, python sandbox, TODO, logging/compaction, dataset, provider layer, tests, .sh, .bat, docs) | **All delivered; see §5** | this repository |
| 14. GOAL.md + AGENTS.md maintained, self-documenting code, version control | **Delivered; multiple git commits** | repository history |
| 15. Agentic GR00T-style tool naming (`move_to_pose`, `move_to_joints`, `set_gripper`, `get_image`, `get_robot_state`, `localize_object`, `wam_act`, `stop_wam`, …) — full rename without aliases | **Implemented across code, tool registry, sandbox globals, UI, prompts, tests and docs** | `tools/`, `sandbox_worker.py`, `agent/prompts.py`, `docs/tools.md`, `tests/test_tools.py` |
| 16. Force-feedback grasping: predict jaw width, close in steps until target contact force, look before confirming (`grasp_object`, `verify_grasp`, `get_effort`) | **Implemented; `sim_contact` path tested end-to-end on the real MuJoCo cube grasp; hardware `motor_torque` estimate unit-level only** | `tools/manipulation.py`, `sim/engine.py`, `robots/rebot_b601.py`, `tests/test_policy_workflow.py` |
| 17. Code-as-policy scripts saved by the LLM in organized folders + `ask_model(question, schema, context)` structured JSON bridge inside policies | **Implemented & tested** | `script_library.py`, `tools/script_tools.py`, `sandbox.py`, `sandbox_worker.py`, `app.py`, `tests/test_policy_workflow.py` |
| 19. Script-scoped end-effector/IK configuration (`configure_end_effector`, `get_end_effector_config`, `reset_end_effector_config`): temporary TCP offset/rotation, tool collision geometry, IK options and tightening-only constraints isolated per Code-as-Policy execution | **Implemented & tested; auto-reset on completion/exception/timeout/cancellation, collision checks include temporary tool geometry, invalid/unsafe changes rejected** | `robots/end_effector.py`, `tools/end_effector_tools.py`, `sandbox.py`, `tools/control.py`, `tools/geometry.py`, `tests/test_script_end_effector.py` |
| 18. Masked/annotated image the model can see (labels, `#id`, centroids `(x,y)`, pixel grid) attached to tool results as `llm_images` for vision-capable providers | **Implemented & tested (mock provider + OpenAI/Anthropic encoders); real SAM 3.1 overlay itself produced earlier with the same renderer** | `perception/overlay.py`, `tools/perception_tools.py`, `agent/loop.py`, `llm/base.py`, `llm/providers.py`, `tests/test_policy_workflow.py` |

## 4. Implementation stages

* **Stage 1 (this delivery)** – LLM-free foundation: simulation, adapters, cameras, perception/VLA
  provider interfaces, unified tools, Python sandbox, persistent TODO, context compaction,
  dataset recording/export, provider-independent LLM layer (tested with mocks), voice layer,
  PyQt6 desktop UI, tests, scripts, documentation.
* **Stage 2 (planned)** – connect a reasoning LLM through `LLMManager` + `AgentSession`:
  system prompt already includes the compacted context; tool schemas are normalised per
  provider; TODO/verification and recovery prompts exist. Needs: real-provider smoke tests,
  token-budget-driven LLM summarisation on top of deterministic compaction, loop hardening.
* **Stage 3 (planned)** – real SmolVLA fine-tuning/inference: LeRobot environment, camera-key
  mapping to the checkpoint, normalisation statistics, remote GPU inference, evaluation with
  the benchmark scenarios; dataset export → LeRobot dataset conversion.
* **Stage 4 (planned)** – physical bring-up: CAN interface on the real arm, zero calibration,
  verification of gravity/PD behaviour, camera extrinsics calibration, RealSense bring-up.

## 5. Stage 1 deliverables checklist

1. Working graphical robotics harness — **done** (`scripts/start.sh`, PyQt6, `tests/test_ui.py`).
2. ReBot Arm B601-RS integration / isolated adapter with verified assumptions — **done; hardware untested**.
3. Custom simulation with accurate ReBot model — **done** (upstream measured MJCF/URDF; lighter camera-variant trim; 3 scenes).
4. Unified robot & simulation selection — **done** (one combo; `sim://rebot_b601_rs/<scene>`, `hardware://rebot_b601_rs`, `mock://rebot_b601_rs`).
5. Simulation control pipeline — **done** (joint sliders, presets, gripper, IK TCP moves, E-stop, reset; gravity-compensated PD).
6. SAM 3.1 integration with actual segmentation in simulation — **done with real weights, locally on CPU**: full interface + real server + local transformers provider implemented and tested with a mocked stack, a stub server and with **real SAM 3.1 weights** (`unsloth/sam3.1` BF16 checkpoint, loaded as float32): load 7.1 s, ~110–124 s per prompt, peak RSS ~3.7 GB; on a rendered `pick_place` overhead frame it returned "red cube" 0.897, "blue block" 0.865, "yellow cylinder" 0.583, "green bin" 0.501 with world centroids matching ground truth (docs/models.md §2, docs/evidence/). BF16 on this AVX2-only CPU was pathologically slow (first forward > 14 min) and is not the default; remote / local-subprocess backends remain the recommended interactive path. The dispatch to a SAM 3.1 backend in `auto` mode requires a healthy server or passing RAM checks; the explicit fallback segmenter is never presented as SAM 3.1.
7. Camera management & RealSense infrastructure — **done; fake-driver only**.
8. Unified robotics tool system — **done** (70 tools at Stage 1, 73 currently, incl. full end-effector IK tools with clear grasp-angle convention).
9. Python execution sandbox — **done** (child process, AST + builtins restrictions, POSIX rlimits, hard timeout, tool bridging).
10. Persistent TODO/task management — **done**.
11. Event logging & context compaction — **done**.
12. Dataset recording & export — **done** (JSONL + optional Parquet; LeRobot-style; not loader-validated).
13. Provider-independent architecture for future LLM — **done** (tested with mock provider through the full agent loop, including mock-LLM end-effector control of the simulated robot; UI "Run agent loop on objective" enabled when a provider is configured).
14. Extensive automated tests — **done: 291 tests** (unit, integration, UI, benchmarks).
15. Linux startup script — **done** (`scripts/start.sh`; also setup/run_tests/benchmark/server scripts).
16. Windows startup script — **done** (`scripts/start.bat`, `scripts/setup.bat`; untested on Windows).
17. Complete technical documentation — **done** (`README.md`, `GOAL.md`, `AGENTS.md`, `docs/*`).

## 6. How to verify (commands actually executed in this session)

```bash
scripts/setup.sh                               # not re-run end-to-end (venv was built incrementally with uv), see docs/development.md
scripts/run_tests.sh -q                        # 291 passed
scripts/benchmark.sh --out docs                # wrote docs/benchmark_results.{json,md}
scripts/start.sh --smoke-seconds 5 --data-dir /tmp/start_smoke   # exit 0 on real display (started, connected sim, shut down cleanly)
```

## 7. Known limitations (summary — full list in docs/limitations.md)

* **SAM 3.1 local CPU inference works but is slow on the target hardware**: float32 runs one prompt in ~110–124 s at ~3.7 GB peak RSS (BF16 did not finish in 14.5 min on this AVX2-only CPU and is not the default). With the UI + simulation running, free RAM (~2.7 GB) is below the admission threshold, so loading requires the explicit `allow_low_memory` override. Real SAM 3.1 was validated on four prompts of the `pick_place` scene only; the sorting zones and connector scene ("ethernet port"/"cable") have not been evaluated with real weights yet, and the official video/tracker (`sam3` package) pipeline is not integrated. Remote/self-hosted and local-subprocess backends are the recommended paths.
* **End-effector control**: `solve_ik` / `move_to_pose` / `move_linear` / `move_relative` are implemented for the simulation and (via pure-NumPy kinematics) the physical adapter; exact vertical top-down grasps (pitch 180°) are infeasible in most of the workspace due to the ±90° wrist limit, which is why the tilted-grasp convention (e.g. 135° = 45° below horizontal) exists. Hardware IK/linear motion is untested on the real arm.
* **Force feedback**: simulation force is true normal contact force (`sim_contact`); the physical B601-RS has no F/T sensor, so `motor_torque` is an estimate from actuator torque with an assumed 30 mm lever arm and is untested on hardware. `verify_grasp` needs a working perception provider + depth for the visual check; otherwise it falls back to force/opening evidence and says so. Expected grasp width comes from the visible footprint (2.5D estimate), so prediction errors of a few millimetres are normal.
* **`ask_model` inside policies** requires a configured reasoning LLM and counts against the sandbox timeout; it returns strictly schema-validated JSON (one retry) and never fabricates an answer. **Vision image attachments** are forwarded by the OpenAI-compatible, Anthropic and mock providers; a text-only model/server may reject image content. **Saved scripts** are statically sandbox-validated and only callable through the sandbox tools; the script library is file-based (`data/scripts/`), with no UI editor yet.
* **Script-scoped end-effector configuration** is isolated per sandbox execution and discarded automatically (including on timeout/cancellation/crash). Changes are temporary by design: outside scripts the configuration tools return `not_in_script`; there is no persistent per-robot tool profile file yet. Tool-collision geometry uses up to 8 primitive shapes (box/sphere/cylinder/capsule) and is only validated on robots with a geometric collision model (simulation); hardware without a collision model rejects tool geometry (`collision_model_unavailable`).
* **Cloth folding / Ethernet insertion skills are not implemented yet**: the expanded task library now includes cloth/deformable and RJ45/server-rack assets, fixtures and structured tasks/scenes, but deformables are compliant rigid slabs (no continuum cloth simulation), connectors/latches are simplified rigid geometry, and no task execution or robot behavior has been validated yet (see docs/limitations.md and docs/task_library/).
* **SmolVLA was not executed with real weights.** Backends, lifecycle, protocol, timeout/cancel and verification notices are tested with a stub server/runtime; LeRobot is not installed in the base environment and SmolVLA weights were not downloaded.
* **Physical ReBot B601-RS is untested on hardware** (no arm/CAN adapter). Kinematics, units, gains, limits and protocol are taken from the upstream LeRobot adapter and vendor sources and verified against a fake MotorBridge controller.
* **RealSense cameras are untested on hardware** (no device); discovery, USB 2.0 profile negotiation, bounded buffering and RGB-D capture are tested with a fake driver.
* **Cartesian control on the physical arm is not implemented** (`move_cartesian` returns unsupported); only joint-space motion.
* **No real microphone/audio**: wake-word and STT engines are optional packages not installed; the pronunciation/wake-word/transcript pipeline is unit-tested, live capture is not.
* **LeRobot dataset loader compatibility not validated**; exports use the v2 layout with JSONL/Parquet rows referencing JPEG/depth files instead of videos. Parquet writing requires optional `pyarrow` (not installed here → JSONL only).
* **UI tests run on Qt's offscreen platform**; the application was also launched on the real display with `--smoke-seconds` but not manually clicked through by a human.
* **Windows scripts are untested**; SocketCAN hardware access is Linux-only.
* **Simulation visual meshes are large** (646k vertices): ~1.1 GiB RSS after loading MuJoCo; rated as the dominant memory consumer.
* The **demonstration VLA backend** only understands "pick up <object> and place it in/on <object>" and was validated for the red cube → bin task; the yellow cylinder slipped with the scripted grasp (SmolVLA/learned policies are the intended solution for such objects).

## 8. Testing status (executed on 2026-12-19)

* `QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest tests -q` → **325 passed**
  (previous Stage 1 count 291; 23 tests for the testing/inspection subsystem + 11
  safety/campaign regression tests after the pre-Phase-2 campaign).
* Real integration tests run against the MuJoCo simulation (no mocks for physics/rendering),
  including the POV multimodal observation/Code-as-Policy integration test and simulated
  manipulation tasks (manual POV grasp, demonstration pick-place, autonomous evaluation).
* Pre-Phase-2 campaign report: `docs/evidence/harness_test_campaign_2026-12-19.md`
  (all 70 tools exercised; 252/252 position IK converged; 5 real safety/parity bugs fixed:
  joint-limit/margin violation prefixes, velocity/acceleration enforcement, sim-vs-hardware
  joint-limit parity, IK seed degrees bug, orientation-infeasible motion refusal).
* Mocked/test-double components: SAM 3.1 local transformers stack, remote servers, SmolVLA
  remote/local, RealSense, MotorBridge, LLM providers (mock/scripted HTTP), audio, and the
  autonomous evaluation providers.
* Not executed: physical robot, physical RealSense, real SmolVLA weights, real SAM 3.1
  end-to-end inference (see above), real external LLM driving POV/evaluation, Windows
  scripts, LeRobot loader validation, unavailable asset scenarios (phone/cloth/popcorn/narrow
  opening honestly report `inconclusive`).

## 9. Stage 1 extension — Interactive LLM POV, inspection, autonomous evaluation, dataset (2026-12-19)

Implemented as a real subsystem integrated into `HarnessApp` (`app.testing`), the desktop UI
(**Testing** page) and a localhost HTTP API for OpenCode (`scripts/testing_api.sh`,
`docs/testing_pov.md`):

| Capability | Status | Evidence |
|---|---|---|
| Manual LLM-POV session: exact production system prompt/tools/context, complete raw + readable message history, manual text/final/EOS, single & multiple structured tool calls through `ToolRegistry`, validation/errors/timeouts, interrupt/reset/take-over | **Implemented & tested** | `testing/interaction.py`, `agent/model_interface.py`, `ui/testing_view.py`, `tests/test_pov_session.py`, `tests/test_testing_ui.py` |
| Multimodal observation inspection: actual original images/overlays/masks/RLE metadata, mask selection/composite, depth maps with units/scale/validity/intrinsics/alignment, derived depth preview labelled, point-cloud deprojection when data exists, honest unavailable reasons, multi-camera/time compare/zoom | **Implemented & tested (synthetic + real sim)** | `testing/observations.py`, `tools/observation.py`, `tests/test_observation_inspector.py`, `tests/test_pov_session.py` |
| Code-as-Policy inspection: full source, sandbox API/limits, intermediate tool calls/results, script-scoped end-effector config history, robot state before/after, stdout/errors/timeouts/ask_model queries | **Implemented & tested** | `sandbox.py` trace fields, `tools/script_tools.py`, `tests/test_pov_session.py` |
| OpenCode HTTP API: sessions/context/tools/messages/observations/assets/pointcloud/logs/source read/search/evaluation/dataset/replay/reset, optional bearer auth, localhost bind, path confinement, safety-preserving tool execution, no ground truth | **Implemented & tested (local HTTP requests)** | `testing/opencode_api.py`, `scripts/testing_api.py`, `tests/test_opencode_api.py` |
| Autonomous harness testing using configured LLM through same model-facing interface; post-attempt independent verification; explicit classifications (success, successful_with_recovery, partial_success, failure, inconclusive, safety_refusal, infrastructure_failure); no task-time privileged ground truth | **Implemented & tested with mock/scripted providers** | `testing/evaluation.py`, `testing/scenarios.py`, `tests/test_autonomous_evaluation.py` |
| Failure diagnosis: trace/log/source investigation + post-attempt privileged diagnostics; suggested fixes; protected evaluator/tests/scenario fingerprints and safety-weakening guard; authorized fix reset/repeat and improved/regressed comparison | **Implemented & tested** | `testing/evaluation.py`, `tests/test_autonomous_evaluation.py` |
| Evaluation scenario suite: grasp_cube, grasp_irregular_object, ik_multi_solution_collision_planning, grasp_slip_recovery available; phone flat / cloth folding / popcorn scoop / narrow opening explicitly reported unavailable/inconclusive; easy registration API | **Implemented; 4 available + 4 honest unavailable** | `testing/scenarios.py`, `docs/testing_pov.md`, `docs/limitations.md` |
| Confirmed-success training dataset: complete trajectories, linked media references (no media duplication), Code-as-Policy, explicit confirmation/quality/review labels, human approve/reject/correct with history (approval requires independently verified success), failure preservation/exclusion, Qwen chat/tool JSONL export + excluded records + manifests, LeRobot-compatible episode links with conversations kept separate | **Implemented & tested** | `testing/training_data.py`, `tests/test_training_dataset.py`, `docs/testing_pov.md` §6 |
| Docs/tests/scripts updated | **Done** (`docs/testing_pov.md`, GOAL/AGENTS/README/docs/testing/dataset/limitations/architecture, `scripts/testing_api.{py,sh}`, 23 new tests) | repository |

Limitations of this extension: the 4 unavailable asset scenarios are not implemented; no real
external LLM/real OpenCode agent session was run; fix application requires an explicitly
authorized backend handler (UI/API only proposes); depth/point-cloud inspection is only
available when the tool result saved actual depth+intrinsics/camera pose; media export links
original paths and Qwen trainer template adaptation + LeRobot loader validation remain
pending; source inspection is read-only allowlisted project paths over localhost HTTP.

## 10. Pre-Phase-2 simulation safety campaign (2026-12-19)

Executed through the testing/POV framework in the real MuJoCo simulation + fake-MotorBridge
adapter tests; full report `docs/evidence/harness_test_campaign_2026-12-19.md`.

| Item | Result |
|---|---|
| Every registered tool | **70/70 exercised** via a manual POV session; 64 expected successes, 6 expected structured refusals (script-only config tools, e-stop refusal, unknown WAM id) |
| IK sweep | Position-only: 252/252 converged, max error 4 mm, no limit/NaN violations. Oriented sweep: 22/168 converged under conservative physical-aligned limits, all accurate. Pure-NumPy vs MuJoCo FK diff 5e-6 m; both-converged IK residual diff 2.2 mm |
| Simulation tasks | Manual POV red-cube grasp + force feedback + verify_grasp confirmed (lifted 4.05 cm); demonstration VLA pick-place cube in bin verified by ground truth; autonomous evaluation scenario success -> dataset confirmed sample -> human approval -> Qwen SFT export |
| Safety bugs found & fixed | (1) joint-limit/limit-margin violation prefix check ignored -> out-of-range/margin moves allowed; (2) velocity/acceleration limits bypassed by short duration/high requested max velocity -> safe duration extension + caps in tools and hardware adapter; (3) sim limits wider than physical conservative limits -> intersected; (4) MuJoCo `solve_ik` list seed treated degrees as radians; (5) `move_to_pose`/`move_relative` could under-rotate to position match -> now refuse `ik_unreachable` on orientation residual |
| Safety checks that passed | All 7 motor sign conversions roundtrip; raw gripper percent mapping; extreme commands clipped before send; e-stop/temperature/fault torque disable; script-scoped tool geometry collision refusal; e-stop blocks all motion tools; invalid/NaN/bounds rejected with no motion |
| Regression tests added | `tests/test_safety_gates.py` (7), `tests/test_campaign_simulation_tasks.py` (3), adapter velocity/sign test (1) → full suite **325 passed** |

Not tested: physical arm/CAN power-on, real motor direction/sign on hardware, real timing/drop
on e-stop (torque disable + fall is inherent), physical collision sensing (no model -> Cartesian
moves refused), real SAM 3.1/SmolVLA weights, unavailable asset scenarios remain inconclusive.

## 11. Remaining work (prioritised)

1. Benchmark real SAM 3.1 on all three scenes (sorting zones, connector "ethernet port"/"ethernet cable") and on a GPU server via `scripts/sam_server.py` + `remote` provider; record `object_recognition` / `segmentation_quality` / `connector_manipulation` results. Local CPU one-prompt timing is already measured (docs/models.md).
2. Install an AI environment with LeRobot, download `lerobot/smolvla_base`, validate `scripts/vla_server.py`, calibrate camera-name mapping and action normalisation for the B601-RS.
3. Physical bring-up of the reBot arm (SocketCAN, zero pose, safe small motions, temperature/fault thresholds, end-effector IK/Cartesian/linear moves with the pure-NumPy kinematics, TCP camera extrinsics calibration) and RealSense (USB 3 preferred).
4. Stage 2: connect a real LLM provider, run the agent loop end-to-end from the UI button (TODO planning, end-effector IK skills, VLA delegation, verification, recovery), add LLM-driven compaction summaries, and validate the grasp-orientation policy (choose pitch/yaw, fall back on `ik_unreachable`) with a real model.
5. Dataset export validation with LeRobot; optional MP4 video encoding and `pyarrow` dependency for Parquet.
6. Windows validation of setup/start scripts and optional hardware support.

## 12. High-fidelity 3D asset, room and simulation-scene library (2026-12-19)

Delivered under `library/` with docs in `docs/asset_library/`, generated by
`scripts/assets/` and `src/zion_agent/assetlib/`; full inventory in
`docs/asset_library/inventory.md`.

| Deliverable | Result | Evidence |
|---|---|---|
| Blender infrastructure + MCP | Blender 4.5.9 LTS in `tools/third_party/blender/`; `mcp-for-blender` add-on/server in `tools/third_party/blender-mcp/`; MCP stdio round-trip and real modeling operation (exported OBJ/blend) verified | `docs/asset_library/blender_setup.md`, `docs/evidence/blender_mcp_roundtrip.log`, `docs/evidence/blender_mcp_demo_asset.log`, `library/evidence/mcp_demo_block.{obj,blend}` |
| MuJoCo visual/physical fidelity | Research + citations, classic-vs-Filament honesty, 4 quality presets (`lightweight_dev`, `balanced`, `high_quality`, `dedicated_pc`), lighting/material/camera XML helpers; 25 tests pass | `src/zion_agent/sim/visual_fidelity.py`, `docs/mujoco_visual_fidelity.md`, `docs/rendering_presets.md`, `tests/test_visual_fidelity.py`, `scripts/assets/verify_visual_preset.py` |
| External CC0 assets | 12 Poly Haven 1k textures + 8 CC0 models downloaded with provenance/hashes (~20.7 MiB), converted via Blender to MuJoCo assets | `docs/external_assets.md`, `library/manifests/external_assets.json`, `library/objects/ext_*/` |
| Table reconstruction | 5 reference-reconstructed tables (white logo table, walnut office table, oak cable-management conference table, light-oak work table, curved white cut-out desk) + 11 parametric variations = 16; all dimensions from photos marked estimated; real collision for legs/aprons/stretchers/shelves/cut-outs | `library/tables/`, `docs/asset_library/reconstruction.md`, `docs/asset_library/inventory.md` |
| Object reconstruction | 27 reconstructed/generic objects (21 reference-linked + 6 generic) + 8 external CC0 models = 35; visual/collision separated, compound colliders for hollow/curved objects, convex hulls for compact, estimated mass/friction clearly labelled; soft-contact sponge approximation | `library/objects/`, `docs/asset_library/reconstruction.md` |
| Procedural rooms | 24 generated rooms across 9 styles, 3 opening/material variants, 6 lighting conditions; standalone room MJCFs | `src/zion_agent/assetlib/rooms.py`, `library/rooms/`, `library/manifests/rooms.json` |
| Procedural scenes + variation | 36 scenes (12 controlled benchmarks + 24 randomized across 12 rooms, deterministic seeds/params), scene params JSON saved, ground truth separate/opaque body names; 2 ReBot-mounted scenes (pedestal at realistic table height) | `src/zion_agent/assetlib/scenes.py`, `library/scenes/`, `library/robot_scenes/`, `docs/asset_library/room_scene_generation.md` |
| Cameras & perception | 3–4 configurable cameras per scene (name, pos/target, fovy, resolution), perception challenge coverage (similar colour, clutter, occlusion, near edge, thin/flat, dark/reflective, dramatic light, multi-view) | `params.json`, `ground_truth.json`, preview stills in `library/previews/` |
| Validation | 16/16 tables, 35/35 objects (drop settle), 24/24 rooms, 36/36 scenes (compile, placement/contact, physics smoke, byte-identical rebuild from saved params), 2/2 robot scenes compile; report generated | `docs/asset_library/validation.md`, `library/manifests/validation_report.json`, `tests/test_asset_library.py` (11 tests) |
| Performance profiles + docs | Separate notebook and dedicated-PC YAML configs + exact dedicated-PC checklist; full docs/inventory; AGENTS preventative rules 26–30 added | `config/library_dev.yaml`, `config/library_dedicated.yaml`, `docs/asset_library/*` |
| Tests | New library/visual tests added; **full suite 361 passed** on this notebook (2026-12-19, pytest, MuJoCo 4.2, offscreen Qt) | `tests/test_asset_library.py` (11), `tests/test_visual_fidelity.py` (25), full `scripts/run_tests.sh -q` log |

Honest limitations: visual review is limited to 8 preview stills + 2 contact
sheets (not exhaustive); all physical values are estimates and only a short
settle smoke test was run; external models use diffuse-only textures and
convex-hull/coarse colliders; no continuum deformable object; robot-ready
scene IK/reach/physics and SAM/SmolVLA/Qwen testing are deferred to the
dedicated PC per instructions. No AI inference or heavy simulation batch was
run on the notebook.

## 13. Expanded robotics task and simulation library (2026-12-19)

Delivered under `library/task_sources/`, `library/tasks/`, `library/task_scenes/`,
`library/schemas/`, `src/zion_agent/assetlib/{procedural_assets,task_library,task_scenes,task_schemas}.py`
and `scripts/assets/{generate_expanded_assets,generate_task_library,validate_task_library}.py`;
docs in `docs/task_library/` (inventory and coverage matrix generated).

| Deliverable | Result | Evidence |
|---|---|---|
| Procedural asset catalog | **+154 objects (189 total)** and **+12 work-surface tables (28 total)** across networking/racks, electrical/connectors, computer hardware, mechanical assembly, tools/workshop, household, deformables, sorting, lab and industrial fixtures; MJCF primitives, estimated physics, compile-validated | `library/objects/`, `library/tables/`, `library/manifests/objects.json`, `tables.json`, `scripts/assets/generate_expanded_assets.py` |
| Task library | **330 structured task specifications** from 5 parallel domain-agent catalogs (65 each: networking/server racks, electrical, computer hardware, mechanical/tools; 70 household/deformable/sorting/packaging/lab) validated against existing asset ids/templates/skill ids, zero source errors | `library/task_sources/*.json`, `library/tasks/specs/`, `library/manifests/tasks.json`, schema `task_spec.schema.json` |
| Task-specific scene variations | **927 deterministic scenes** (2–3 variations/task) across 17 environment templates, varied room style/dimensions/materials/lighting/table/camera/placement/distractors, opaque body names, evaluation-only ground truth, byte-identical rebuild from params | `library/task_scenes/<scene_id>/`, `library/manifests/task_scenes.json`, `src/zion_agent/assetlib/task_scenes.py` |
| Skill taxonomy + coverage matrix | 22 skills (all 16 requested categories + focused sub-skills), 17 templates, all skills covered (`missing_skills: []`), counts per skill/domain/template/difficulty | `src/zion_agent/assetlib/task_library.py`, `library/manifests/skill_coverage.json`, `docs/task_library/SKILL_COVERAGE.md`, `taxonomy.md` |
| Perception/camera preparation | 4–5 cameras per scene incl. prepared `cam_robot_pov`; per-scene `perception.json` with `provider: auto` (SAM 3.1 backends only), task prompts, depth config, pixel intrinsics, `evaluation_only` ground-truth pointer, `executed_on_notebook: false`; SAM 3.1 **not run** | `library/task_scenes/*/perception.json`, `docs/task_library/perception_and_cameras.md` |
| Future evaluation/training schemas | 7 JSON Schemas + validator/builders: task spec, perception config, separate `model_interaction_trajectory.v1` and `robot_action_trajectory.v1`, linked `evaluation_record.v1`, Qwen 3.5 0.8B multimodal `qwen_sft_sample.v1` (`suitable_for_training:false` default), `grpo_group.v1`; no demos/training generated | `library/schemas/*.schema.json`, `src/zion_agent/assetlib/task_schemas.py`, `docs/task_library/evaluation_and_training_data.md` |
| Docs / agent delegation / PC guide | `docs/task_library/{README,INVENTORY,SKILL_COVERAGE,taxonomy,procedural_assets,task_specs,perception_and_cameras,validation_and_inventory,evaluation_and_training_data,dedicated_pc_execution}.md`; 5 parallel subagents authored domain catalogs; AGENTS rules 31–35; limitations 49–53 | `docs/task_library/`, `AGENTS.md`, `docs/limitations.md` |
| Lightweight validation | 330/330 tasks ok, 927/927 scenes structurally validated: schema/placement/bounds/determinism + MuJoCo compile/load only; report explicitly records `physics_stepped:false`, `rendering_checked:false`, `ai_models_executed:false`; no simulations/render/SAM/SmolVLA/Qwen/training run | `scripts/assets/validate_task_library.py`, `library/manifests/validation_report_tasks.json`, `docs/task_library/validation_and_inventory.md` |
| Targeted tests | `tests/test_task_library.py` (6) + updated `tests/test_asset_library.py` (11) → **17 passed** (pytest, offscreen Qt not needed; compile-only, no physics stepping); full harness test suite not re-run to avoid notebook simulation loads | `tests/test_task_library.py`, `tests/test_asset_library.py` |

Honest limitations: new assets are primitive approximations with flat colour materials
and estimated physics; deformables/cables/cabinets/electrical state are rigid
approximations; task success criteria/evaluators/robot skills are declarative future work;
no task scene has been simulated, rendered, visually reviewed or tested with SAM 3.1;
no model-interaction/robot-action trajectories, SFT samples or GRPO rollouts were generated.
See `docs/task_library/validation_and_inventory.md` and `docs/task_library/dedicated_pc_execution.md`.

## 14. Global simulation visual realism overhaul (2026-12-19)

| Item | Result | Evidence |
|---|---|---|
| Full inventory & shared conventions | 3 harness scenes, 36 library scenes, 24 rooms, 28 tables, 189 objects, 330 tasks/927 task scenes audited; metres/Z-up/bottom-centre, visual group1 vs collision group3, deterministic generation, no task/pose/physics changes | `docs/visual_overhaul.md`, `docs/evidence/visual_overhaul/index.json` |
| Indoor environments | New reusable `assetlib/environment.py` adds rugs, recessed wall outlets + conduits/junction boxes/switches, framed posters, wall clocks, pegboards, cabinets with doors/handles/clutter, wall shelves + props, plants, bins, wainscot rails, vents, ceiling grids/troffers to every generated room/scene; app scenes add tool carts, sorting bins, scale, pallet boxes, rack cabinet with servers/switches/patch panel/PDU/patch cables, wall network board/cable hoops/tray, cable reels, bench lamp, hazard markings | `src/zion_agent/assetlib/environment.py`, `scripts/assets/build_app_scenes.py`, rendered evidence |
| Reference-based models | Detailed procedural geometry across electrical/network/PC/mechanical/tool/household/lab catalog: recessed RJ45/USB/IEC/SFP ports with cavities/shields/contacts/latches/LEDs, detailed plugs/cables, outlets/breakers/switches, motherboard/CPU/RAM/GPU/PSU/SSD/HDD/M.2/case/open frame, screws with slots/threads, tools and containers | `src/zion_agent/assetlib/procedural_assets.py` (154 specs, all compile/drop validated) |
| Lighting, materials, textures | 6 retuned 3-light rigs (shadow key + fill(s) + bounce), fixed emissive ceiling panels, drowned-out white laminate fixed, +10 generated textures incl. PCB/ESD/brushed metal/plastic/ceiling/rug/signage; consistent room materials | `src/zion_agent/assetlib/lighting.py`, `scripts/assets/gen_textures.py`, docs/visual_overhaul.md |
| Visual verification | 9 before + 95 after actual MuJoCo renders (app scenes overhead/oblique/room-wide/server close-up, all 36 library scenes, all 24 rooms, 19 task scenes across all domains); paired before/after and contact sheets inspected; defects found and fixed | `docs/evidence/visual_overhaul/{before,after,before_after.png,library_scenes_after.png,rooms_after.png,task_scenes_after.png,index.json}` |
| Validation | 28/28 tables, 189/189 objects, 24/24 rooms, 36/36 library scenes, 2/2 robot-ready scenes pass; 330/330 tasks and 927/927 task scenes structurally validated (compile/schema/placement/determinism only); app scene physics/visual tests and full suite pass | `library/manifests/validation_report.json`, `validation_report_tasks.json`, tests |
| Tests / limitations | **Full harness suite: 370 passed** (`scripts/run_tests.sh -q`, 2026-12-19, Python 3.12, MuJoCo 4.2, offscreen Qt) after camera-list regression fix; classic rasteriser limitations (no ray tracing/IBL/normal maps/continuum deformables) honestly documented; task-scene visual sweep is representative, not all 927 physics-stepped | `docs/limitations.md`, `docs/visual_overhaul.md` §7 |

Honest limitations: rendering remains MuJoCo's classic OpenGL rasteriser on the
8 GB notebook (no ray tracing/IBL/PBR normal maps or heavy GPU batches); task
scene validation is structural/compile-only per project constraints; fine
sub-millimetre contacts are sub-pixel at 320×240 robot resolution; procedural
physical values remain engineering estimates.


## 15. ROCm RX 6600M migration, HUD attempt recorder, Ethernet insertion feedback loop & SmolVLA clip (2026-12-19)

Hardware moved to 16 GB RAM + **AMD Radeon RX 6600M (gfx1032, 8 GB VRAM)**.
All work driven from the robot POV through the production `POVSession`/tools;
external-observer/ground-truth checks ran only post-attempt.

| Deliverable | Result | Evidence |
|---|---|---|
| ROCm gfx1032 enablement | repaired broken Python 3.12 venv symlinks; `.venv-ai` torch/vision replaced with **2.9.1+rocm6.4/0.24.1+rocm6.4**; `scripts/rocm_env.sh` sets `HSA_OVERRIDE_GFX_VERSION=10.3.0`, `HIP_VISIBLE_DEVICES=0`, `HSA_ENABLE_SDMA=0`, `PYTORCH_ROCM_ARCH=gfx1030`; sourced by start/sam/vla/testing scripts and applied defensively in `rocm.py`/servers; without override gfx1032 fails `invalid device function`, with it device reports gfx1030 8.57 GB and computes OK | `scripts/rocm_env.sh`, `src/zion_agent/rocm.py`, `docs/evidence/rocm_rx6600m.md` |
| SAM 3.1 on GPU | `scripts/sam_server.py` device auto→`cuda`, dtype auto→`float16`; load 11–17 s, warm ~1.8–2.3 s/prompt, RSS ~4.3–4.6 GB; detected 4/4 ports (0.79–0.84) + blue plug (0.49–0.70) in connector scene | `scripts/sam_server.py`, `perception/sam31.py`, `docs/models.md` §5 |
| SmolVLA on GPU | installed `lerobot 0.7.1 --no-deps` + missing deps (kept ROCm torch), patched unrelated Praxis import for torch 2.9, downloaded `lerobot/smolvla_base`; server `device=cuda`, preload 20.2 s/reload 10.8 s, 50×6 chunk 0.68–1.16 s, RSS ~4.3–4.7 GB, ~2.2 GB VRAM; explicit 6-D SO-101→7-D B601 action/state adapter (wrist_yaw held), checkpoint stats (`so100.buffer`) and camera mapping; **dedicated HUD MP4 clip** attempt_04: 100 steps (2 chunks, 16.6 s MP4, 83 frames), robot moved (142.7° shoulder_lift/elbow, 47.8° wrist_flex, 49.3 cm TCP), red cube untouched → `partial_success` (honest: base checkpoint controls arm via adapter but is not B601-trained) | `scripts/vla_server.py`, `vla/base.py|remote.py|local.py`, `scripts/tasks/smolvla_clip.py`, `docs/evidence/smolvla_control_clip.mp4`, `docs/evidence/rocm_rx6600m.md` |
| Live viewer images + per-attempt recorder | translucent top-left OpenCode-style HUD MP4 (observer + robot POV tiles + thoughts/tool calls/mode/verdict) and diagnostic bundle (context/tools/trace/observations/SAM masks/scripts/logs/verification/privileged); real-time frame pacing; Live Sim **Images & SAM masks** gallery (thumbnails + enlarge; default tab shows saved images) + **Record attempt** controls; Testing API `/attempts/*` | `testing/attempt_recorder.py`, `testing/manager.py`, `ui/live_view.py`, `docs/testing_pov.md` |
| Ethernet insertion loop | **attempt_02 baseline failure** (default SAM threshold 0.5 missed ports 0.32–0.40; plug prompt 0; cable-loop centroid grasp missed; solid server box no port opening; false-positive port badge) → **03/04/05 failures** (boot grasp point + 0.118 z clamp; rigid-cable COM torque + joint-space carry drop; funnel/tunnel alignment & overhead Z bias) → **attempt_06 SUCCESS** independently verified: correct second-from-left port (`y=-0.0501` vs expected `-0.0500`), grasp confirmed (11.1 N, 18.9 mm width vs 21.2 mm prediction), nose tip `[0.5091,-0.0507,0.2117]`, lateral error **1.8 mm**, insertion depth **14.1 mm**, axis aligned (`dot=0.98`), no safety violation; HUD MP4 272 frames 54.4 s | bundles `data/testing/attempts/ethernet_insertion/attempt_02..06/`, log `docs/evidence/ethernet_insertion_loop.md`, clip `docs/evidence/ethernet_insertion_attempt_06.mp4` |
| General-purpose tool fixes | `localize_object`: one automatic threshold relax 0.5→0.35 with honest `threshold_relaxation` + tracker-lost recovery hints; spatial: on-mask centroid-nearest grasp point + mid-height clamp instead of ≥0.118 m; VLA adopter maps 6-D actions to B601 (holds wrist_yaw) with optional rate limit | `tools/perception_tools.py`, `perception/spatial.py`, `vla/base.py` |
| Sim/3D asset fixes | `scene_connector.xml`: vivid blue plug + black latch/boot + gold contacts, nose→+X, explicit estimated inertial (0.025 kg), cable collision mass 2×2 g, compound server collision with chamfered funnel rails + snug 18.4×13.4 mm retention tunnel (16×11 mm nose) stiff contacts, shallow visual cavity/steel LED rings/no dark labels for SAM center accuracy | `scripts/assets/build_app_scenes.py`, `src/zion_agent/sim/assets/scene_connector.xml` |
| Tests | new `tests/test_attempt_feedback.py` (7): auto-relax/tracking hints, opt-out, hollow-mask/on-mask spatial + mid-height, connector geometry/retention, recorder HUD MP4/bundle, ROCm env defaults, 6-D→7-D adapter. Full suite **377 passed** (`scripts/run_tests.sh -q`, 2026-12-19, Python 3.12.16, MuJoCo 4.2, offscreen Qt) | `tests/test_attempt_feedback.py`, full pytest run |

Honest remaining limits (also `docs/limitations.md` §60–65): retention is a
snug friction/wedge tunnel (~11° settle), not an articulated RJ45 latch; cable
is rigid; SmolVLA base is 6-D SO-101, not fine-tuned for B601 and failed the
pick-place task; SAM/SmolVLA not loaded simultaneously on 8 GB VRAM; no physical
arm/CAN validation; `.venv-ai` needs the Praxis compatibility patch when rebuilt.


## 18. Multi-robot architecture, force/damage telemetry & simulation-realism suite (2026-12-19, isolated worktree `../harness-sim-realism`, branch `feat/sim-realism-tasks`)

_Reconciled with `feat/ui-single-sim-sam31` (commits `0d16099`, `d78fe3a`) in the same worktree: shared `RobotSlotConfig`/`Source Setup` 1–2 robot roster with per-robot camera names/IDs, `select_robots`/`get_robot`/`list_arms`, `cameras.bind_camera_robots`, `robot=` tool selector, unified simulation generation state and normal UI arm selector/feeds are retained together with the multi-robot backend, force telemetry and realism library. A single explicit `hardware.usb_robots` slot is now identified/labelled as single-robot (`hardware://rebot_b601_rs`, `dual=False`, `kind=hardware`), not dual. UI screenshots were regenerated with `scripts/capture_ui_screenshots.py`._

| Deliverable | Result | Evidence |
|---|---|---|
| Multi-robot harness (1–2 robots, sim + USB/CAN) | `RobotSystem` arm namespaces, `app.robots`/`robot_system`, optional `robot` selector on tools, `move_dual_arms`, `check_inter_robot_collision`, system-wide stop/e-stop, per-arm cameras/telemetry; shared-physics dual MuJoCo engine with namespaced mounts, inter-robot contact classification/clearance; `hardware.usb_robots` roster with distinct ports/device IDs, per-robot calibration offsets, tightened safety/joint limits, camera bindings and USB-serial/CAN discovery. Dual-arm hardware path verified with fake MotorBridge only (real USB hardware untested). | `robots/system.py`, `robots/registry.py`, `sim/engine.py`, `tools/*`, `config.py`, `docs/multi_robot.md`, `tests/test_multi_robot.py` |
| Robot envelope & reachability constraints | Analytic conservative ReBot B601-RS envelope (`assetlib/reachability.py`): base/pedestal clearance and room placement, table-above-base parity, per-object reach, fixture footprint reach, AABB approach clearance, dual-mount separation and workspace overlap; generator auto-adjusts placement; all 1049 task scenes pass. | `src/zion_agent/assetlib/reachability.py`, `task_scenes.py`, `docs/task_library/validation_and_inventory.md`, `library/manifests/validation_report_tasks.json` |
| Force/torque/impulse & damage telemetry | `RobotState.force_telemetry`, per-arm applied/contact/grip force, joint torques, contact impulses, opening/width, overload/slip flags, per-body force/torque/fragile limits in scene XML/ground truth and `ForceMonitor` damage/fault states (friction 25 % + reset); `get_force_telemetry` tool. | `sim/force_monitor.py`, `sim/engine.py`, `assetlib/compliance.py`, `tests/test_multi_robot.py` |
| Lighting/materials/asset realism | Retuned 6 lighting rigs (shadow-casting overhead spot + non-shadow fill/bounce + emissive panels, lower headlight fill), albedo texture mappings + PBR scalar metallic/roughness metadata for procedural materials, 16 new detailed procedural assets (USB charger/hub/NVMe enclosure+M.2/3.5 mm plug/audio interface/phone/4 stack cups/2 buttons/PCB/snap-fit base+lid/DIN rail+terminal/DC barrel panel+plug/cable), manifest attribution/license metadata; 8 existing cached Poly Haven CC0 models reused. | `assetlib/lighting.py`, `assetlib/procedural_assets.py`, `assetlib/procedural_extra.py`, `library/manifests/objects.json`, `docs/limitations.md` §73–81 |
| Task upgrade & expansion | 371 task specs / 1049 deterministic scene variations (was 330/927): +41 tasks including 31 single-robot power/USB/audio/NVMe/button/cups/phone/PCB/snap-fit/DIN/barrel/RJ45 and 10 dual-robot stabilize/hold/handoff tasks; existing tasks rebuilt with reachability restrictions, robot pedestals/mounts, force limits and updated lighting/materials. | `library/task_sources/{charging_audio_everyday,dual_robot}.json`, `library/tasks/specs/`, `library/task_scenes/`, `docs/task_library/INVENTORY.md` |
| Verification renders & contact sheets | All 25 registered harness scenes (17 single-robot blue / 8 dual-robot orange) rendered with robots placed + posed ready; 23 close-up inspection views/crops (connectors/cables/snap-fit clips/buttons/fragile objects/gripper clearance); combined + per-category contact sheets and machine-readable index. Full 1049 task variations remain static/compile-only per AGENTS.md §33. | `docs/evidence/sim_realism/{README.md,contact_sheet_*.png,index.json}`, `scripts/assets/render_simulation_suite.py` |
| Automated smoke/validation | Static task library: 371/371 tasks, 1049/1049 scenes ok (reachability, dual overlap, force metadata, compile, determinism); registered simulations: 25/25 ok (per-arm collision, IK reach target, inter-robot collision negative detection, overload damage + reset, telemetry fields); dual USB config unit-tested. Full test suite **397 passed** (`pytest tests`, Python 3.12, MuJoCo 4.2, offscreen Qt) after merging the UI/single-sim branch; UI screenshots regenerated in `docs/screenshots/`. No live agent/training episodes or AI model inference run. | `docs/evidence/sim_realism/validation_report.json`, `scripts/assets/validate_simulation_suite.py`, `tests/test_multi_robot.py`, full pytest log |


## 2026-12-19 Robot model/config parity restoration + integrated non-blocking setup panel

| Deliverable | Result | Evidence |
|---|---|---|
| Real robot models only | Simulation uses the repository's real vendored ReBot Arm B601-RS URDF/MJCF/meshes only; deleted the `sim/assets/so101/so101_approx.xml` placeholder and removed `so101_approx` from `ROBOT_MODELS`. Registry reports removed placeholder/generic-LeRobot/mock robots explicitly as unsupported/removed and construction rejects them (no silent fallback). | `src/zion_agent/sim/models.py`, `src/zion_agent/robots/registry.py`, `src/zion_agent/robots/lerobot_adapter.py`, `tests/test_robot_parity.py` |
| Strict LeRobot parity (sim == hardware) | New single-source `robots/rebot_b601_config.py` mirrors LeRobot `rebot_b601_follower` RS profile exactly: joint order, `joint_directions=-1`, public/raw limits, MIT kp/kd, motor CAN IDs/models, control/gripper modes, torque limits, zero/home poses, default `MotorCalibration` fields. Effective runtime limits are the LeRobot limits intersected with URDF/MJCF mechanics and are **identical** in `MuJoCoEngine`/`SimRobot` and `ReBotB601RSAdapter`; both `get_info()` records include the same `lerobot_config` + `calibration`. Generic LeRobot arms without real repo model files were removed/unsupported. | `src/zion_agent/robots/rebot_b601_config.py`, `rebot_b601.py`, `sim/simulation.py`, `scripts/validate_robot_parity.py`, `docs/evidence/robot_parity.json` |
| Reachability/collision/contact sheets re-run | 25/25 registered scenes (17 single + 8 dual) pass collision, IK reach, inter-robot negative collision and force/damage checks; contact sheets/renders regenerated with the real B601 model; parity checks pass for every supported robot (1 supported: `rebot_b601_rs`; 13 removed entries reported). | `docs/evidence/sim_realism/validation_report.json`, `contact_sheet_*.png`, `index.json`, `docs/evidence/robot_parity.json` |
| Non-blocking integrated setup UI | Removed the full-page/modal setup gate: the workspace is always active and Source Setup is a collapsible right-side panel (Collapse setup / top-bar Source setup toggle) with Simulation vs USB Robot(s) 1–2 arms + per-robot camera name/ID mapping + Save. Live viewport/tabs remain usable while setup is open. Single simulation source, SAM 3.1 overlay-only output and OpenCode viewer API unchanged. | `src/zion_agent/ui/main_window.py`, `source_setup.py`, `app_qt.py`, `tests/test_source_setup_and_sam_cleanup.py`, screenshots `docs/screenshots/main_ui_setup_{open,open_usb_two_robots,open_scrolled,collapsed}.png` |
| Verification | `scripts/validate_robot_parity.py` PASS (sim MuJoCo + CAN adapter fields/limits/calibration identical); full test suite **401 passed** (Python 3.12 base `.venv`, `QT_QPA_PLATFORM=offscreen`, real MuJoCo + fake MotorBridge/RealSense); `validate_simulation_suite.py` 25/25 scenes OK (17 single + 8 dual, collision/IK reach/inter-robot negative test/force/damage) and contact sheets regenerated; `render_simulation_suite.py` 25 scenes + 23 closeups; UI screenshots regenerated at 1480×920 including setup-open/scrolled/collapsed states. No physical hardware, live agent/training episodes or AI inference run. | commands in this change log, `docs/evidence/robot_parity.json`, `docs/evidence/sim_realism/{validation_report.json,index.json,contact_sheet_*.png}`, `docs/screenshots/` |

## 2026-12-19 UI refactor — single simulation source, Source Setup, SAM mask cleanup

> _Historical milestone; the blocking full-page Source Setup screen described below was
> superseded later the same day by the embedded non-blocking collapsible panel (see the
> parity/integrated-setup section above)._

* **One simulation state:** `HarnessApp.simulation_snapshot()` / `simulation_generation`
  is now the single source of truth across robot tools, agent loop, Observer tab, Robot
  POV/live previews and the OpenCode viewer API (`GET /simulation`). Scene switches and
  `reset_simulation` bump the generation and clear cached perception overlays; UI workers
  discard stale-generation frames, and the Live Sim gallery only lists assets from the
  active simulation generation (no old attempt bundles).
* **Source Setup screen:** dedicated binary choice between **Simulation** (skip camera/arm
  setup and reuse the one simulation instance) and **Connected Robot (USB)** (custom camera
  names/IDs persisted on **Save Setup**, then exit editing mode to the workspace), with a
  clear **Source setup** re-entry button; the normal workspace no longer hosts the unified
  robot selector.
* **SAM 3.1 cleanup:** composited overlays remain the only segmentation image in UI and
  multimodal payloads; standalone black-and-white mask images are removed from attempt
  bundles/Live Sim gallery and filtered from `llm_images`; inspector mask assets are
  composited over the original.
* **UI polish + verification:** readable contrast/typography, spacing rhythm, observer
  caption bands (no text over images), fixed clipped robot-control/testing rows, scrollable
  Usage and config forms. Screenshots for Source Setup (both paths), all tabs and scrolled
  states are in `docs/screenshots/`. New regression tests:
  `tests/test_source_setup_and_sam_cleanup.py`.
* **Verification:** full `tests` suite passed (386 tests) with Python 3.12 (base `.venv`),
  `QT_QPA_PLATFORM=offscreen`, real MuJoCo simulation, no hardware/network/model weights.
  Screenshots captured in an isolated worktree data dir; workspace UI verified at 1480×920
  including scrolled states.


## 2026-12-20 Sim-to-real hardening audit, LeRobot 1/2-arm parity, recovery toolkit and cable stress suite

Full report: `docs/sim2real_hardening_audit.md`; evidence:
`docs/evidence/{sim2real_audit,robot_parity,cable_stress_results,lerobot_rs_profile}.json`.

* **Anti-cheating/model contract**: centralized `sim2real.py` sanitizer in
  `ToolRegistry.execute` for model/sandbox origins strips simulator-only/privileged keys and
  standalone mask images; audit of 18 model-origin tool calls shows 0 forbidden fields and
  static scan of tools/agent/perception/VLA has no ground-truth access. Fixed direct
  `SimRobot` Cartesian collision-preflight bypass for VLA/backends, gripper preload loss
  during arm moves in simulation **and** the physical CAN adapter, continuous slip/damage
  monitoring with true relative contact velocity, and small-step IK tolerance swallowing in
  `move_relative`/servo motions.
* **URDF vs LeRobot parity (1-arm + 2-arm)**: `robots/parity_verification.py` verifies the
  installed LeRobot RS profile and bimanual `left_`/`right_` namespacing, per-joint
  sign/axes/order/limits/offsets/motor-model/CAN-IDs and pure-NumPy vs MuJoCo FK for
  `main`/`left`/`right` (max position error 5.82e-6 m, rotation ≤7.7e-7 rad); per-arm/joint
  quarantine (`parity_quarantine`) rejects bad calibration/limit/joint-pair configs.
* **Recovery toolkit (73→78 tools)**: `inspect_multiview`, `assess_grip_stability`,
  `rotate_tcp`, `servo_contact_move`, `plan_regrasp`; prompt updated for adaptive
  object/port frame maths, dual-arm cooperation, closed-loop force/slip discipline and
  concise/cached reasoning; VLA tools are presented neutrally as optional/unreliable and the
  model decides whether to use them.
* **Hardened cable scenarios (+6 scenes → 31 registered)**: `cable_routing_a/b`
  (randomised 3-cable RJ45 routing, draped/suspended/coiled anchored jointed cable chains),
  `usb_port_matrix_a/b` (tight 24 mm USB-A/USB-C type/label matching), `rj45_latch_unplug`
  (dual-arm hinged latch catch), `cable_slip_oily` (low-friction adaptive grip).
  Stress evidence: 8 N engaged latch pull moves −2.8 mm (caught) vs +270 mm when latch
  depressed; suspend plug z≈0.226 with +0.57 m flex displacement at fixed anchor; low-grip
  1.5 N slips/drops, `assess_grip_stability` recommends 8.4 N below 11.2 N safe cap,
  re-grasp lifts +4.5 cm with no damage.
* **Latency/tests**: prompt build 0.0017 ms, env snapshot 19.6 ms, mock 3-turn agent loop
  95 ms, context summary ~1,527 estimated tokens. Full suite **420 passed**
  (`scripts/run_tests.sh -q`); simulation suite 31/31 OK; render suite 31 scenes + 23
  closeups; honest limits updated in `docs/limitations.md` §85–89.

## 2026-12-19 Multi-robot USB setup (1 or 2 robots) + UI compatibility

* **Source Setup USB path now supports 1 or 2 robots:** a robot roster table (distinct
  `arm_id`/robot IDs, display names, distinct CAN/USB ports, optional device IDs) and a
  per-robot camera assignment column (custom camera names/IDs, serial, depth). **Save Setup**
  validates uniqueness/assignments and persists the shared `hardware.usb_robots`
  (`RobotSlotConfig`) schema, `source_setup.usb_cameras` and camera overrides with canonical
  per-robot `robot_id` links.
* **Shared multi-robot runtime/API compatibility:** added `robots/system.py`
  (`RobotSystem`), `RobotRegistry.create_system` / `parse` query params
  (`?arm=...&port=...`, configured `usb_robots` roster), `HarnessApp.select_robots`,
  `get_robot`, `list_arms`, multi-arm `simulation_snapshot`/`environment_snapshot`, and the
  optional `robot=` tool selector for observation/control/perception tools (same names and
  schemas as the simulation-realism worktree).
* **Normal UI with 2 robots:** top-bar source pill shows robot count/online state with
  per-arm tooltip; Environment has a Robot arm selector and per-robot camera labels/feeds;
  Live Sim shows 1-2 USB robots even without a MuJoCo observer (clear placeholder + live
  Robot POV feeds, disabled sim-only controls); Config camera association lists active arms.
* **Verification:** full suite passed (388 tests, Python 3.12 base `.venv`,
  `QT_QPA_PLATFORM=offscreen`, real MuJoCo + fake MotorBridge/RealSense for dual hardware).
  New screenshots: `source_setup_usb_one_robot.png`, `source_setup_usb_two_robots.png`,
  `environment_two_robots.png`, `live_sim_two_robots.png` and `*_two_robots.png` main tabs.


## 2026-12-20 VisionPsy2-850M SFT/GRPO pipeline, Colab T4 notebook & isolated POV -> External View -> Fix dataset

| Deliverable | Result | Evidence |
|---|---|---|
| Strict SFT loss-mask + schema contracts | `loss_mask=1` only on valid assistant tool-call tokens (plus optional guarded ≤240-char `Thinking:` notes, explicitly enabled); masks system prompt, objective/user, images/vision tokens, tool responses, telemetry, final prose and recovery bad calls. Fail-closed tokenizer/collator (`tokenize_with_loss_mask`/`LossMaskedVisionCollator`) never masks prompt/tool-response tokens; `validate_sft_row` + hygiene reject violations; new JSON schemas `visionpsy2_sft_sample.v1` / `visionpsy2_grpo_group.v1`. `POVSession.annotate_turn` is the inspection-only data-recording hook. | `src/zion_agent/training/{contracts,collator,exporter}.py`, `library/schemas/visionpsy2_*.schema.json`, `tests/test_training_pipeline.py` |
| Prompt visual/physical reasoning | Added visual-physical judgment section: grip closure/fragility prediction (width/material/clearance/force limits, no crush/bent pins/thread damage), off-nominal cable/plug/NVMe poses, POV -> External View -> Fix, concise vision-grounded tool calls. | `src/zion_agent/agent/prompts.py` |
| GRPO verifiable rewards + MuJoCo env | Independent-verifier rewards (`tool_schema_validity`, `task_success`, `independent_verification`, grip/force `safety`, `concise_thinking`, `recovery_adaptation`, `multiview_verification`) + group advantages; `MuJoCoGRPOEnv` wraps production `HarnessApp`/`POVSession`/registry with post-attempt verifier (GT never in messages). | `src/zion_agent/training/{rewards,grpo_env}.py`, tests |
| LoRA targets / T4 config | Explicit targets resolved from loaded named_modules: language `q_proj/k_proj/v_proj/o_proj/gate_proj/up_proj/down_proj` + detected Qwen3.5 linear-attention/SSM projections (`in_proj_qkv/z/b/a/ba`, `out_proj`, `dt_proj`, `conv1d`); vision attention/MLP/merger/multi_modal_projector targets optional (`include_vision=False` to disable). T4 default `r=16`, `lora_alpha=16`, `lora_dropout=0`, `use_gradient_checkpointing="unsloth"`; smoke override `max_steps=2` + lower image/seq size. Empty language targets fail closed. | `src/zion_agent/training/lora.py`, tests |
| Colab T4 notebook | `notebooks/visionpsy2_mujoco_sft_grpo_t4.ipynb`: T4/CUDA + `nvidia-smi`, official `pip install unsloth` pattern + import check, placeholder-guarded `REPO_URL="https://invalid.local/REPLACE_WITH_YOUR_REPO.git"`, dataset repo/local/smoke toggle (`DATASET_REPO_ID=""`), smoke tests (loss masks, schema/label balance, LoRA resolution, MuJoCo env reset/step, numeric dry-run), `qvac/VisionPsy2-850M` load, masked vision-safe SFT cell, online MuJoCo GRPO cell (`fast_inference=False`, Qwen3.5 path), save/upload cell. Syntax-checked; heavy T4 training not run locally. | notebook + tests |
| Isolated Phase 2 dataset (clean-room) | `../scraps/artifacts_scrap/grpo_dataset_v1/`: **93 verified SFT rows** (exact **31 `one_shot` / 31 `autocorrected` / 31 `recovery`**), **31 GRPO groups** (3 rollouts each), **465 isolated RGB camera/overlay media files**, ~27 MB; only `manifest.json`, `qa_report.json`, `sft.jsonl`, `grpo.jsonl`, `media/`. All **31 registered MuJoCo harness simulations** executed (single- and dual-arm; cable/USB/Ethernet plug/unplug, latch, NVMe, slip, button, cup, phone, PCB/snap-fit, etc.) through production POVSession/ToolRegistry with scripted POV -> External View -> Fix policies; ground truth only offline/post-attempt; fallback colour perception explicitly NOT SAM 3.1; zero failed/unrecovered episodes, no `.tmp`/debug/cache/npy/db/masks/standalone B&W masks/absolute source paths; 31 recovery bad calls masked; 1,271 guarded short-think segments and 1,743 trainable tool-call tokens. Hygiene check `ok=True`, balanced `True`; 31 GRPO groups rebuilt from verified rows after path scrub. | `../scraps/legacy_training/generate_grpo_dataset.py`, `src/zion_agent/training/{episode_generation,scene_recipes,exporter}.py`, `../scraps/artifacts_scrap/grpo_dataset_v1/{manifest,qa_report}.json` |
| MuJoCo task-scene motion fix | Generated task-library scenes lacked adjacent-link `<contact><exclude>` entries, causing base_link/link1 self-collision that blocked `shoulder_pan`; engine now ensures standard robot adjacent-link/gripper excludes in single- and dual-arm composition. Regression test added. | `src/zion_agent/sim/engine.py`, `tests/test_training_pipeline.py` |
| Tests & verification | Full base `.venv` suite: **432 collected, 431 passed, 1 skipped** (`scripts/run_tests.sh -q`, Python 3.12, MuJoCo 4.2, offscreen Qt; `.venv` has no torch so optional torch dry-run skipped). `tests/test_training_pipeline.py` re-run after exporter path-scrub edits: **11 passed, 1 skipped**. `.venv-ai` tiny torch dry-run: `{"ok": true, "losses": [4.24505, 3.9794]}`. Final dataset `hygiene_check_dataset(require_balanced=True, require_approved=True)` passed; final report docs in `../scraps/legacy_training/visionpsy2_pipeline.md` and `docs/limitations.md` §90–92. | full test logs, `qa_report.json` |

Honest limitations: no T4/Unsloth/`qvac/VisionPsy2-850M` real training or real model
rollouts were executed locally (no T4/CUDA/weights); only numeric/tiny-torch dry-runs,
unit tests and real MuJoCo env reset/step smoke tests ran. Generated data is synthetic
scripted-expert POV/external-view interaction (not a recorded LLM policy); fallback colour
perception (NOT SAM 3.1) is used because SAM 3.1 is not run on this notebook. Expanded
1049 static task-library scenes remain compile-only per AGENTS §33; the 31 registered
harness simulations were executed and recorded in the manifest.

## 2026-12-20 Clean shortest-valid-path dataset v2 (production POV path) — initial 29-scenario build

> **Superseded 2026-12-21:** this section records the previous 29-row build, whose old dataset/diagnostics/viewer/videos are archived at `../scraps/dataset_v2_pre_genuine_policies/`. Current measured results covering all 31 scenarios with genuine policies/verifiers are in the 2026-12-21 section at the end of this file.

| Deliverable | Result | Evidence |
|---|---|---|
| Clean dataset v2 | `datasets/grpo_dataset_v2/` contains only `manifest.json`, `sft.jsonl`, `media/` (116 linked JPEG RGB/overlay images; 9.6 MB). **29 verified rows: 23 `one_shot`, 6 `recovery`**; no `autocorrected`/forced balance; failed-attempt evidence lives outside under `datasets/grpo_dataset_v2_diagnostics/`; viewer under `datasets/grpo_dataset_v2_viewer/`; scrapped `../scraps/artifacts_scrap/grpo_dataset_v1/` untouched (469 files). | `scripts/build_dataset_v2.py`, `datasets/grpo_dataset_v2/manifest.json`, `datasets/grpo_dataset_v2_diagnostics/build_summary.json` |
| Real production-path attempts + independent verification | Each scenario attempted via `HarnessApp` → `POVSession` → `ToolRegistry` using only model-facing camera/depth/segmentation/state/telemetry tools; deterministic observer policy (no simulator GT in model context), post-attempt independent verifier, genuine retries on fresh reset/reseed. All 31 registered scenarios attempted; 2 honestly excluded from clean data (`upgrade_net_patch` target occluded/merged in available views; `cable_slip_oily` intended oily plug not groundable without dishonest re-labelling), with full failed-attempt diagnostics retained. | `src/zion_agent/training/{dataset_v2,tasks_v2}.py`, `datasets/grpo_dataset_v2_diagnostics/{failed_attempts,privileged_evaluation}.json` |
| Shortest valid path + replay determinism | Greedy remove-and-replay minimized **356 → 321 tool calls** (35 removed); every kept call is replay-verified/evidence-required. All **29/29** shortest trajectories replay from reset with recorded `random_seed`/`numpy_seed`/`task_variant_seed`/`exploration_seed`, matching canonical trace signatures and image SHA256 lists (`all_pass=true`; seed coverage complete). All 30 failed-history tool calls in recovery rows masked (`loss_mask=0`); 205/252 assistant turns trainable. | `src/zion_agent/training/dataset_v2.py`, `datasets/grpo_dataset_v2_diagnostics/{replay_report,minimization_log,reproducibility}.json` |
| Model-facing sanitization + robot-agnostic prompt/tools | Centralized sanitizer/auditors in `sim2real.py`; rewritten robot-agnostic system prompt; sanitized tool definitions/results with capability/state-inspection instruction; hidden internal reset/model-switch helpers; optional `depth_grid` on `get_depth_map`; failed-turn thinking masked. Automated audit reports **`ok=true`, banned matches=0**, hygiene clean, no robot-model assumptions or absolute paths. | `src/zion_agent/sim2real.py`, `src/zion_agent/agent/prompts.py`, `src/zion_agent/tools/base.py`, `src/zion_agent/training/{exporter_v2,audit_v2}.py`, `scripts/audit_dataset_v2.py`, `datasets/grpo_dataset_v2_diagnostics/sanitization_audit.json`, `docs/training/clean_dataset_v2.md` |
| Tests & verification | Full base `.venv` suite: **438 collected, 437 passed, 1 skipped** (`scripts/run_tests.sh -q`, Python 3.12, MuJoCo 4.2, offscreen Qt; optional torch dry-run skipped). Targeted sanitization/dataset tests: 35 collected, 34 passed, 1 skipped, including the live clean-dataset audit. | full pytest log, `tests/test_dataset_v2_pipeline.py` |

Honest limitations: deterministic observation-driven policy, not a recorded LLM policy;
colour/depth perception uses the explicit internal fallback provider (not SAM 3.1 inference)
because SAM 3.1 is not run on this notebook; 29/31 scenarios produced clean verified
episodes (2 honest exclusions documented); 1049 expanded task-library scenes remain
compile-only per AGENTS §33.

### Dataset v2 Agent-HUD review videos

Rendered `datasets/grpo_dataset_v2_videos/` (outside the clean dataset; 36 MB):
**29 exact-instruction replay videos** — 23 in `one_shot/`, 6 in `recovery/`, plus
`index.html` and `manifest.json`. Each 960×480 / 12 fps MP4 replays the exact messages,
tool names and arguments from `sft.jsonl` through the production POV/registry path from
clean reset/reseed and composites the Agent/AttemptRecorder HUD (observer + two model-facing
POV tiles, GOAL line, one-shot/recovery note, thinking snippets, tool calls/results,
mode pill, verification verdict). Recovery videos show masked failed history then a clean
reset + successful retry. Total duration 498.5 s; `ffprobe` verified all 29 files;
trainable replay results match recorded dataset outputs for 29/29 episodes
(`replay_exact=true`); `tests/test_attempt_feedback.py` passed.


## 2026-12-21 Genuine cooperative policies, independent verifiers and complete 31-scenario dataset v2

| Deliverable | Result | Evidence |
|---|---|---|
| Genuine policies + independent physical verifiers for all 31 scenarios | 8 dual-arm cooperative tasks (`dual_hub_usb`, `dual_hub_flash`, `dual_strip_plug`, `dual_chassis_nvme`, `dual_pcb_snap_lid`, `dual_audio_headphone`, `dual_handoff_phone`, `dual_handoff_nvme`) and 23 single-arm tasks now execute genuine observation-driven tool policies through `HarnessApp -> POVSession -> ToolRegistry` with independent post-attempt physical verifiers (insertion depth/lateral/axis, seat/rotation/latch, nested-cup poses, pour tilt/return, force/safety, dual left-holder contact/drift, handoff trace sequence). Task-specific staging/affordances: offset stabilizer handles/posts, red/green phone and NVMe fiducials, phone mat and NVMe port target frames, green Ethernet-cable fiducials; shared workspace staging avoids collisions and distractors. `dual_handoff_nvme` physically seats the NVMe-side USB-C end; the opposite USB-A end is not simultaneously mated to the hub (verifier checks port aims toward hub). | `src/zion_agent/training/goals_v2.py`, `src/zion_agent/assetlib/task_{affordances,scenes}.py`, `docs/multi_robot.md` §6, `datasets/grpo_dataset_v2_diagnostics/privileged_evaluation.json` |
| Clean dataset v2 (complete) | `datasets/grpo_dataset_v2/` (12 MB) contains only `manifest.json`, `sft.jsonl`, `media/` (124 linked JPEG RGB/overlay images, 4 per episode; 3 model-facing image attachments per row). **31/31 registered scenarios verified — 31 `one_shot`, 0 `recovery`**, zero failed attempts; no `autocorrected`/forced balance. Remove-and-replay minimized **1691 → 554 tool calls** (1137 removed); all 31 shortest paths were replay-refreshed twice from clean reset with matching canonical signatures/image SHA256s and full seed coverage. Audit `ok=true`, banned terms 0, absolute paths 0, hygiene clean. Previous 29-row build archived at `../scraps/dataset_v2_pre_genuine_policies/`; old v1 untouched at `../scraps/artifacts_scrap/grpo_dataset_v1/`. | `datasets/grpo_dataset_v2/manifest.json`, `datasets/grpo_dataset_v2_diagnostics/{build_summary,audit_report,sanitization_audit,replay_report,privileged_evaluation,failed_attempts}.json`, `docs/training/clean_dataset_v2.md` |
| Dataset builder hardening | Parallel isolated spawn workers, atomic per-task checkpoints with persisted linked JPEG media (`checkpoints/media/<task>/`), `--resume`/`--force`/`--workers`; batch read-only pruning in minimization; pre-action kinematic/collision preflight; reset of force-monitor sampling phase (`MuJoCoEngine._init_state` sets `_force_eval_counter=0`) fixes replay force/slip telemetry nondeterminism; `verify_pour_return` reconstructs pour tilt from recorded `get_tcp_pose` messages so replay does not depend on policy-private evidence. Regression tests added for reset phase and pour-tilt reconstruction. | `scripts/build_dataset_v2.py`, `src/zion_agent/training/{dataset_v2,goals_v2}.py`, `src/zion_agent/sim/engine.py`, `tests/test_sim.py`, `tests/test_dataset_v2_pipeline.py` |
| Task-library validation | Regenerated expanded library and validated 1049/1049 scenes OK (371 task specs, 1049 task scenes; `library/manifests/validation_report_tasks.json`); asset library `validate_library.py` reports **209/209 objects, 28/28 tables, 24/24 rooms, 36/36 scenes, 2/2 robot scenes OK** (`validation_report.json` `ok=true`, including repaired drop-test colliders for `barrel_plug_cable`/`headphone_plug_35mm`); task scenes remain structural/compile-only per AGENTS §33 (no physics/render/AI on the 8 GB notebook). | `library/manifests/{validation_report_tasks,validation_report}.json`, `docs/asset_library/inventory.md` |
| HUD review videos | `datasets/grpo_dataset_v2_videos/`: **31/31 exact-instruction HUD videos** (31 `one_shot`, 0 `recovery`; 960×480, 12 fps, 1456.2 s total, 106.3 MB), `index.html` + `manifest.json`; `ffprobe` verified all 31 files, `replay_exact=true` for 31/31 with zero mismatches and 554 tool calls replayed; rendered with `--workers 3`. | `scripts/render_dataset_v2_videos.py`, `datasets/grpo_dataset_v2_videos/{manifest.json,index.html}`, `docs/training/clean_dataset_v2.md` |
| Tests & verification | Full base `.venv` suite: **441 collected, 440 passed, 1 skipped**, exit 0 (`scripts/run_tests.sh -q`, Python 3.12, MuJoCo 4.2, offscreen Qt; optional torch dry-run skipped). Includes new regression tests for force-monitor reset phase (`tests/test_sim.py::test_reset_restores_force_monitor_sampling_phase`) and recorded-message pour-tilt reconstruction (`tests/test_dataset_v2_pipeline.py::test_pour_verifier_tilt_evidence_is_reconstructed_from_recorded_messages`), plus asset-library `test_validation_report_all_ok` after re-running `validate_library.py` (209/209 objects OK). | full pytest log, `tests/test_sim.py`, `tests/test_dataset_v2_pipeline.py`, `library/manifests/validation_report.json` |

Honest limitations: all policies are deterministic observation-driven experts using the explicit
internal colour/depth perception provider (NOT SAM 3.1, not an LLM policy); they run in simulated
MuJoCo only and hardware/RealSense remain untested. `dual_handoff_nvme` has the hub-side USB-A
cable limitation above; expanded 1049 task-library scenes remain compile-only.


## 2026-12-22 Robot-agnostic MuJoCo Menagerie simulations and RL training

| Deliverable | Result | Evidence |
|---|---|---|
| MuJoCo Menagerie source (no clone) | Sparse GitHub tree + raw blob fetch with pinned ref and per-file Git SHA-1 verification; provenance manifest; 24 Menagerie arm models (+ the vendored B601 = 25 supported models); 9 representative models vendored offline (117 MB); `scripts/fetch_menagerie_models.py` for pre-fetching/vendoring; `ZION_AGENT_MENAGERIE_OFFLINE` supported. | `src/zion_agent/sim/menagerie.py`, `scripts/fetch_menagerie_models.py`, `src/zion_agent/sim/assets/menagerie/`, `tests/test_menagerie_rl.py` |
| Robot-agnostic abstraction | Automatic MJCF introspection (arm chain, position/torque/velocity actuators, grippers/tendons/equalities + closed/open calibration, standardized TCP site +X/±Y, wrist camera standardization/synthesis, home/ready poses, IK seeds, reach); generic scene composition (includes, assetdir/meshdir, integrator propagation, default/asset merging, mount transforms, generic contact excludes, dual namespacing); `sim://<menagerie_model>/<scene>` registry + `set_simulation_robot` substitution; coordinate transforms (`arm_mount_pose`, `world_to_base`, `base_to_world`). | `src/zion_agent/sim/robot_introspection.py`, `src/zion_agent/sim/compose.py`, `src/zion_agent/sim/models.py`, `src/zion_agent/sim/engine.py`, `src/zion_agent/robots/{simulation,registry}.py` |
| RL compatibility (no task solver) | Gymnasium-style `RobotAgnosticRLEnv` with lightweight Box/Dict spaces, DOF/gripper-adaptive normalized action space, proprioceptive/TCP/camera RGB-D/goal observations, dense verifier-backed rewards, success/out-of-bounds termination, truncation, configurable initial states, seeded domain randomization (object pose, friction, mass, joint noise), camera access and state retrieval; tasks `reach`, `reach_sorting`, `pick_place` (red/blue/yellow), `sorting`, `connector_insert`; compact PyTorch PPO trainer + `train_across_configs` (honest random-rollout fallback without torch); no scripted solutions/demonstrations. | `src/zion_agent/rl/{spaces,tasks,env,train}.py`, `tests/test_menagerie_rl.py` |
| Robot compatibility verification | Vendored models (B601 + Panda, UR5e, iiwa14, Kinova Gen3, SO-101, SO-ARM100, WidowX 250S, Dynamixel 2R, Lite 6) tested for load, joint/actuator discovery, finite limits, TCP/gripper detection, gripper open/close, camera init + RGB-D render, IK position/orientation, `SimRobot` state/control/reset, and same-task substitution across 2/5/6/7-DOF robots. Ad-hoc smoke also verified 12 non-vendored catalog models on demand (xArm7, CRX-5iA, Z1, Rizon 4/4s, VX300S, Piper, ARX L5, i2rt YAM, OMY 3M, reBot DevArm, Google Robot fixed-base). | `tests/test_menagerie_rl.py`, smoke logs |
| Google Colab RL notebook | Fresh-runtime install, Colab Secrets private repo auth (no hardcoded tokens), no-clone Menagerie fetch, infrastructure discovery, robot-agnostic env setup (proprio + visual/depth), PPO training across 5 scene/robot configs, reproducible smoke/full toggle; notebook JSON + syntax checked; PPO smoke-tested in `.venv-ai` (torch 2.9.1 CPU). | `notebooks/train_robot_agnostic_rl_colab.ipynb`, `docs/robot_agnostic_rl.md` |
| Documentation | New `docs/robot_agnostic_rl.md`; README + limitations updated. | `docs/robot_agnostic_rl.md`, `docs/limitations.md`, `README.md` |
| Tests & verification | Full base `.venv` suite: **463 collected, 462 passed, 1 skipped**, exit 0 (`PYTHONPATH=src QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest tests -q`, Python 3.12, MuJoCo 4.2; `.venv` has no torch so optional torch dry-run skipped). Includes 22 new tests in `tests/test_menagerie_rl.py`; PPO smoke-tested separately in `.venv-ai` (torch 2.9.1 CPU). | full pytest log, `tests/test_menagerie_rl.py` |

Honest limitations: Menagerie catalog supports fixed-base arms (no quadrupeds/
humanoids/drones/dexterous hands); multi-actuator gripper opening calibration
is approximate for unusual layouts (Google Robot); dual-arm scenes require the
same model on both mounts; RL rewards use evaluation-side ground truth (excluded
from default observations); non-vendored models need network on first use;
Colab/T4 full training and hardware execution were not run locally.

## 2026-12-22 Qwen 3.5 0.8B three-stage training pipeline (SFT → GRPO → general RL)

| Deliverable | Result | Evidence |
|---|---|---|
| Qwen3.5 chat/template + loss mask | Verified real Qwen3.5 config/tokenizer/chat template offline: XML tool calls with dict arguments, `enable_thinking`, multimodal placeholders; `qwen35_chat.py` normalizes messages, parses XML/JSON tool calls, extracts exact char-offset spans and processor-expanded-ID labels; dataset row 22/22 spans located, prompt/tool/final tokens masked. | `src/zion_agent/training/qwen35_chat.py`, `qwen35_collator.py`, `tests/test_three_stage_pipeline.py` |
| Prompt variation + physical reasoning data | 589 EN/pt-BR variants across 31 tasks with semantic contract hashes and train/held-out wording splits; deterministic bilingual relational dataset (gripper width, relative positions, coordinate transforms, reachability, FK, action displacement, force/contact, tool selection) with held-out dimensions/robots; 102 train / 90 eval rows in public repo. | `src/zion_agent/training/{prompt_variation,physical_reasoning}.py`, `datasets/prompt_variations.json`, public repo `datasets/physical_reasoning/` |
| Stage 1 optimized SFT | Compact decision-point samples (~2.7–4.3k tokens vs ~117k raw row; 10–14 compact tools vs 76), exact loss-masked collator, auxiliary physical SFT, internal LoRA + optional PEFT/QLoRA/full loading with explicit dependency errors, AdamW/cosine/grad clip/checkpoint resume/eval+regression gate. | `sft_formatting.py`, `stage_sft.py`, `qwen35_model.py`, `lora_adapter.py`; tiny Qwen3.5 SFT + resume smoke in `.venv-ai` |
| Stage 2 GRPO | Production `ToolTaskEnvironment` rollouts over `TASKS_V2`, verifier-backed rewards + bounded process shaping, group advantages/clipping/reference-adapter KL/entropy/replay/reward-hacking detection/regression+KL gates/checkpointing. | `tool_env.py`, `stage_grpo.py`, `tests/test_three_stage_pipeline.py`; full tiny GRPO fit with real MuJoCo env + replay smoke in `.venv-ai` |
| Stage 3 general RL | PPO over `RobotAgnosticRLEnv` with tokenized discrete action codec, Qwen3.5 hidden-state policy/value heads, GAE/clipping/KL/replay, Menagerie availability filtering (no silent substitution), held-out env eval + regression gates. | `stage_rl.py`; full tiny PPO fit on `reach` smoke in `.venv-ai` |
| Evaluation/tracking | Held-out suite (physical + tool selection, EN/pt-BR), metrics for success/tool validity/selection/gripper/spatial/physical/generalization/forgetting/degenerate outputs, regression gate, reward-hacking detector, stability metrics, experiment fingerprint, JSON artifacts. | `evaluation.py`, `pipeline.py`, `tests/test_three_stage_pipeline.py` |
| Colab notebook + public repo | Upgraded notebook with ALL user config in first cell, Colab Secrets (`GIT_ASKPASS`, no tokens), public source/training repo config, dataset repos/revisions, stage toggles, hardware/precision, resume/upload; public repo created and pushed at `https://github.com/gabrielbosse1/zion-agent-qwen35-training` with configs, notebook, clean dataset (31 rows/124 media), 589 prompt variants, physical datasets, research/reproducibility docs and validation script (`ok=true`). | `notebooks/train_qwen35_robotics_three_stage_colab.ipynb`, `notebooks/visionpsy2_mujoco_sft_grpo_t4.ipynb`, `docs/training/three_stage_pipeline_research.md` |
| Tests & verification | Full base `.venv` suite: **475 collected, 474 passed, 1 skipped**, exit 0 (`PYTHONPATH=src QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -q`; skip is optional torch dry-run since `.venv` has no torch). `.venv-ai` (torch 2.9.1, transformers 5.27.1): real Qwen3.5 tokenizer/chat template, tiny `Qwen3_5ForConditionalGeneration` forward/backward, LoRA injection, real loader from saved tiny model, SFT+resume, GRPO+replay, Stage-3 PPO, baseline eval pipeline smoke. | full pytest run, `tests/test_three_stage_pipeline.py`, `.venv-ai` smoke logs |

Honest limitations: full `Qwen/Qwen3.5-0.8B` T4/A100 training, full Menagerie RL campaigns,
HF upload and live Colab checkout were **not** run while preparing this work; memory
figures for full fine-tuning/QLoRA are estimates (labelled in docs/research.md); synthetic
relational rows are analytic supervision not sensor data; Stage-3 uses a lightweight
discrete actor/critic head and text-summarized observations, not a full continuous VLA.
The public source repository is `https://github.com/gabrielbosse1/zion-agent` (no GitHub
token needed in the notebook; only `HF_TOKEN` is required for Hugging Face access/upload);
public repo artifacts were validated by `scripts/validate_public_artifacts.py` (`ok=true`).

## 2026-12-22 PC end-to-end smoke verification (Qwen3.5-0.8B, AMD RX 6600M 8 GB)

After restoring real baseline/training evaluation and regression gates in smoke mode
(`RUN_BASELINE_EVAL=True`, SFT/GRPO/RL eval at the smoke end steps, 4 eval cases,
`max_new_tokens=16`, heterogeneous RL eval robots), the **full notebook smoke config** was
executed locally on the PC GPU with the real `Qwen/Qwen3.5-0.8B` weights (revision
`2fc06364…`, cached locally):

* Hardware: AMD Radeon Graphics (RX 6600M, gfx1032 via ROCm 6.4), 8 GB VRAM, 15 GB RAM,
  `.venv-ai` torch 2.9.1+rocm, transformers 5.27.1.
* **Result: `PIPELINE OK in 218.4 s`** — baseline eval (4 cases, 0 errors), Stage 1 SFT
  2 steps + eval at step 2 (gate ok), Stage 2 GRPO 1 step (pick_place, production tool env,
  reference KL, Stage-1 replay) + eval (gate ok), Stage 3 PPO 2 steps + eval across
  `rebot_b601_rs` (7-dim) and `franka_emika_panda` (8-dim) (gate ok), and final artifact
  export (`adapter_state.pt`, `heads.pt`, processor, metrics/configs).
* Fixes found/verified by running the real model on the PC:
  * disabled optional hub kernelization by default (`use_kernels=False`) because it requires
    triton on ROCm and caused a load failure;
  * replaced full-sequence float32 LM loss with target-masked `logits_to_keep` cross entropy
    for SFT and Stage-2/3 replay (fits 8 GB VRAM and speeds steps substantially);
  * GRPO generation temporarily disables gradient checkpointing / enables KV cache, and
    tool schemas use ultra-compact schema mode (18 essential tools, prompt 3409 tokens vs
    5529) so 8 GB VRAM generation fits;
  * Stage-3 heterogeneous action dimensions (7 vs 8) are handled by max-dim codec + per-env
    bin slicing;
  * evaluation disables/re-enables gradient checkpointing around generation so `use_cache`
    works without the incompatibility warning;
  * pipeline releases trainer/GPU memory between stages and propagates `eval.max_cases` /
    `eval.max_new_tokens` into stage configs.
* Full base `.venv` tests pass after these changes (2 skips are optional torch-only tests in
  the base env).
