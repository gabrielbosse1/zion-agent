# AGENTS.md — Permanent Development Instructions for Zion Agent

This file is written for both human contributors and AI coding agents. It is normative:
changes must follow it, and the rules in §9 are mandatory preventatives distilled from real
failures encountered while building the project. Anyone (including coding agents) may update
this file when a significant failure reveals a missing rule — document *how to avoid* the
failure, not merely that it happened.

## 1. Project architecture (must be preserved)

* **`HarnessApp` (`src/zion_agent/app.py`) is the single facade.** UI, tests, benchmarks and
  the future agent loop construct one app and use `call_tool`, `run_python`, `segment`,
  `select_robot`, `set_mode`, `replace_config`, `start_recording`, `export_dataset`. Do not
  add side channels that bypass it.
* **One implementation per capability.** UI buttons, Python sandbox code and future LLM tool
  calls must all go through `ToolRegistry.execute` → the same `Tool.handler`. Never write a
  second implementation of a robot action for the UI or for the sandbox.
* **Provider independence.** LLM, VLA, segmentation, STT and wake-word engines live behind the
  abstract interfaces in `llm/base.py`, `vla/base.py`, `perception/base.py`,
  `voice/controller.py`. Adding a provider must not require touching tools, UI or robot code.
* **Robots behind adapters.** Only `robots/` knows about MuJoCo, CAN, MotorBridge or hardware.
  Everything else uses `RobotInterface` (`robots/base.py`). A new robot = a new adapter + a
  registry entry; the harness never branches on robot classes.
* **Canonical conventions** (see `robots/base.py`): joint names `shoulder_pan, shoulder_lift,
  elbow_flex, wrist_flex, wrist_yaw, wrist_roll, gripper`; arm joints in **degrees** in the
  URDF/MJCF frame; gripper exposed as `gripper_open_percent` 0–100 (tools interpret a
  `gripper` entry in `move_to_joints`/`move_joint` as open percent; `RobotInterface.command_joints`
  takes raw gripper degrees); TCP pose in metres, quaternion `[w, x, y, z]`, base frame
  (X forward, Y left, Z up). TCP = `gripper_end` frame; gripper approach axis = `+X` of TCP,
  fingers open along `±Y`.
* **Grasp orientation convention** (one implementation: `mathutil.approach_quat` /
  `approach_direction`; one resolver: `tools/control.py:_resolve_orientation`):
  `approach_pitch_deg` is measured from straight UP (0 = up, 90 = horizontal, 135 = 45° below
  horizontal, 180 = straight down); `approach_yaw_deg` 0 = +X forward, 90 = +Y left,
  180 = −X back, −90 = −Y right; `roll_deg` spins about the approach axis. Alternatives:
  `approach_direction`, `quaternion`, `euler_rpy_deg`, `keep_orientation`. Every end-effector
  tool description must keep stating these directions explicitly, and every result must
  include the resolved `orientation` object. Never introduce a second angle convention.
* **Events are the only cross-cutting communication.** Publish structured events on `EventBus`;
  they are persisted by `EventLogPipeline` (SQLite + JSONL), folded into `ContextManager`, and
  recorded into episodes by `DatasetRecorder` (which subscribes to the bus). Do not write
  directly to the event DB from feature code.
* **Persistence:** SQLite files under `data/` (`zion_agent.db` events, `tasks.db` TODOs +
  context state, `dataset.db` episodes); YAML config at `<data_dir>/config.yaml`. No external
  databases/services unless a demonstrated need exists.
* **Optional heavy AI** runs only in `.venv-ai` (separate environment) or on a remote host:
  `scripts/sam_server.py` and `scripts/vla_server.py`. The base app must start and work when
  they are absent, dead or slow.

## 2. Coding conventions

* Python ≥ 3.11 (3.12 is the supported/tested runtime here); standard library first; core
  dependencies are only `numpy`, `pillow`, `psutil`, `pydantic`, `PyYAML`, `PyQt6`, `requests`,
  plus optional `mujoco`, `motorbridge`, `pyrealsense2`, `pytest`, `pytest-qt`. Do not add a
  dependency without a concrete need and a note in docs.
* Public classes/functions/methods carry docstrings stating **purpose, inputs/outputs,
  assumptions, side effects and failure conditions** (Google-ish style as used throughout).
  Keep them in sync when behaviour changes. Avoid comments that merely restate code.
* Module-level imports must stay light. Never import torch/transformers/lerobot/pyrealsense2 at
  module import time; probe with `importlib.util.find_spec` and import inside functions.
* Structured errors: tools raise `ToolError(code, message, details)`; subsystem interfaces raise
  their domain error (`RobotError`, `CameraError`, `PerceptionError`, `VLAError`, `LLMError`,
  `TodoError`) with a machine-readable `code`. `ToolRegistry.execute` converts everything into
  `ToolResult(ok=False, error=...)` and never raises for tool-level failures.
* Thread-safety: UI callbacks from workers go through `TaskRunner` (signals → Qt main thread).
  Shared state uses `threading.RLock`; never call into Qt widgets from a non-UI thread.
* Tool naming: snake_case verbs; JSON-schema subset (see `tools/base.py:validate_schema`);
  `additionalProperties: false`; every tool declares `category`, `side_effects`, `destructive`
  and `exposed_to_sandbox` where relevant. Register new tools in the matching
  `*_tools()` factory and add a test.
* Events: kind `"<domain>.<verb>"` (e.g. `tool.call`, `perception.result`, `vla.finished`,
  `todo.completed`, `python.executed`). Payloads must be small and JSON-serialisable — never put
  raw RGB/depth arrays or full masks in events (use `_summarize`).
* Formatting: 4-space indent, double quotes, type hints on public functions, no wildcard
  imports.

## 3. Simulation / real-world parity (non-negotiable)

1. The agent/user observes the simulated world **only** through rendered RGB-D cameras,
   `RobotInterface` state and the perception pipeline. Tools must never return object
   coordinates, body names or object lists from the simulator.
2. `MuJoCoEngine.ground_truth_objects()`, `render_segmentation()`, `body_position()`,
   `project_point()` are **evaluation/test-only**. They may be used by `benchmarks/` (for
   scoring) and by test doubles under `tests/` — never by tools, the UI, the agent loop,
   providers or VLA backends.
3. Test doubles that use ground truth (e.g. `tests/helpers.GroundTruthSegmentationProvider`)
   live only in `tests/`, are labelled "NOT SAM 3.1", and are never importable by the app.
4. Every scene object must be observable through the normal cameras; any custom simulation
   object must be validated against the configured perception pipeline (benchmark scenarios).
5. Do not "fix" a failing perception-dependent behaviour by injecting simulator knowledge.
   Fix the perception/depth/geometry instead, or report the failure honestly.
6. Camera extrinsics from MuJoCo (`camera_info`) are legitimate calibration data (equivalent to
   fixed-camera extrinsics on a real robot) and may be used for deprojection.

## 4. Model integration rules (SAM 3.1, SmolVLA, LLM, voice)

* **Never fabricate capability or results.** Each provider reports `backend_kind`
  (`local_cpu`, `local_subprocess`, `remote`, `fallback`, `mock`, `unavailable`), `model_id`,
  `loaded`, `available` and a `reason`. The UI and docs must distinguish: implemented, tested
  with mocked inference, tested with remote inference, tested with local CPU inference, and not
  feasible on the target hardware.
* **No silent substitution.** `auto` only chains SAM 3.1 backends (remote → local subprocess →
  local in-process). It never falls back to the classical colour segmenter. The fallback and
  mock providers are selectable only explicitly and must carry "NOT SAM 3.1" labels.
* **SmolVLA is never assumed to have succeeded.** Any finished execution sets
  `needs_verification=True`; the manager emits `vla.finished` + `vla.verification_required`;
  tools return a verification notice; the UI shows "NOT VERIFIED YET". Never auto-complete a
  TODO from a VLA result.
* **The demonstration VLA backend is not SmolVLA** and must stay labelled "NOT SmolVLA".
* **Reasoning text** is only shown/forwarded when the provider API actually returns it.
  `reasoning_available` stays False otherwise. Never synthesise chain-of-thought.
* **Token/context numbers** are shown only when reported by the provider; otherwise
  "Unavailable". Heuristic estimates (`context.estimate_tokens`) are always labelled estimated.
* **Resource admission:** local model loading must pass `resources.check_resources(...)`
  (free RAM + reserve, optional per-subsystem budget). `allow_low_memory` is an explicit user
  override that still reports a warning. Default is off.
* **Lazy loading:** nothing AI is loaded at startup. Loading/unloading is explicit; `unload`
  must actually release memory (drop references, `gc.collect()`, terminate subprocesses).
* **Optional remote servers** (`scripts/sam_server.py`, `scripts/vla_server.py`) are
  self-contained (no `zion_agent` import), bind `127.0.0.1` by default, support bearer tokens,
  return structured JSON errors, and never take the local harness down when unavailable.
* **Never download model weights automatically** and never run parallel model downloads or
  inference jobs. `scripts/download_models.py` is manual.

## 5. Safety restrictions

* Physical ReBot B601-RS: **the arm falls when motors are disabled or power is lost.** Emergency
  stop disables torque on hardware (simulation holds pose). Never ramp a physical arm to a new
  target without clipping to soft limits; command rate/velocities in `HardwareConfig` are
  safety limits. `move_cartesian` on hardware is unsupported until kinematics + verification
  exist. Keep the workspace under the arm clear; hardware tests require a human spotter.
* Simulation: keep TCP targets above the table safety height in scripted skills
  (`move_relative` enforces z ≥ 0.105 m; demonstration uses a grasp depth heuristic).
* Python sandbox: it is a restricted child process (AST whitelist, restricted builtins,
  whitelisted imports, no dunder attribute access, POSIX `RLIMIT_AS`/`RLIMIT_CPU`, hard
  parent-enforced wall-clock timeout including tool calls, tools bridged over stdio). Do not
  weaken these rules. `execute_python` and other `code`-category tools must never be exposed
  inside the sandbox. Tool calls from code are validated/logged exactly like UI/LLM calls.
* Never log or persist API keys; config stores the *name of the environment variable* only.

## 6. Documentation requirements

* Every new subsystem gets a section in `docs/` (or a new file linked from README) describing
  purpose, interfaces, failure modes and limitations.
* Update `GOAL.md` (progress, deliverables, limitations, testing status) and `README.md` when
  capability or status changes.
* Record resource numbers as *measured* only if you actually measured them, with the hardware
  and method noted. Estimates must be labelled as estimates (see `resources.MODEL_FOOTPRINTS`).
* Keep `docs/limitations.md` current: anything untested or infeasible belongs there.

## 7. Testing requirements

* Every major module has unit tests; every tool has schema/validation tests; integration tests
  run against the real MuJoCo simulation; UI tests run on Qt's `offscreen` platform
  (`tests/test_ui.py`, pytest-qt). `scripts/run_tests.sh` is the canonical entry point.
* Mocks are allowed where hardware/weights/network are unavailable, but must be clearly named
  as test doubles and must mirror the real API (e.g. the fake MotorBridge controller mirrors
  `motorbridge` 0.6.1; the fake pyrealsense2 mirrors the calls the real driver uses). Do not
  hide failures behind mocks when a real lightweight integration test is feasible.
* Never claim a test passed unless you ran it. Record the test count and environment in
  GOAL.md.
* Resource limits while developing/testing: one heavy test process at a time, no parallel
  model downloads/inference, no downloads inside tests, no orphaned background processes.
* New behaviour → new test; bug fix → regression test.

## 8. Build & execution

```bash
scripts/setup.sh            # base env (.venv): core + mujoco + motorbridge + pytest
scripts/setup.bat           # Windows base env
scripts/start.sh            # desktop UI (Linux/macOS); --smoke-seconds N for startup smoke test
scripts/start.bat           # desktop UI (Windows)
scripts/run_tests.sh [-q]   # pytest, QT_QPA_PLATFORM=offscreen
scripts/benchmark.sh --out docs
scripts/setup_ai_env.sh [--with-lerobot]   # optional .venv-ai for local models/servers
scripts/sam_server.sh / scripts/vla_server.sh
.venv-ai/bin/python scripts/download_models.py --sam | --smolvla
```
Direct invocation without scripts: `PYTHONPATH=src .venv/bin/python -m zion_agent` or
`-m pytest tests`. The package is installed editable in `.venv`.

## 9. Preventative rules learned from real failures (self-correction log)

1. **MuJoCo + EGL is thread-affine.** Rendering from a VLA worker thread raised
   `EGL_BAD_ACCESS` and GLFW sometimes segfaulted when many renderers/contexts were created and
   used across threads. *Rule:* all MuJoCo rendering goes through `MuJoCoEngine`'s dedicated
   render thread (`_render_pool`, `_on_render_thread`). Never call `mujoco.Renderer` directly
   from tools, UI, cameras or tests. On Linux the engine defaults `MUJOCO_GL=egl` before
   importing mujoco; keep that ordering.
2. **MuJoCo segmentation readback can return corrupt IDs after other render modes.** *Rule:*
   `render_segmentation` retries once with a fresh renderer and raises `SimError` if it still
   fails; `seg` arrays are `(H, W, 2)` and channel 0 is the geom id.
3. **Explicit PD damping must respect link inertia.** Initial wrist `kd` values (4–5 N·m·s/rad)
   exceeded critical damping for the small wrist inertias and caused oscillation/instability
   with torque saturation (the arm "flipped" when moving to the ready pose). *Rule:* keep
   `_KD_ARM` wrist values small (2.2 / 1.3 / 0.7) or derive `kd ≈ 2·sqrt(kp·I)`; run `test_sim.py`
   after any gain/timestep change.
4. **Controller targets are radians, FK math is degrees.** A unit mix-up (degrees written into
   the radian target array) made the arm dive onto the table. *Rule:* convert explicitly at
   boundaries (`np.radians` of *start* and *goal*), never reuse degree arrays as control targets.
5. **MuJoCo cannot be asked for poses beyond joint limits.** A perfectly vertical top-down
   grasp is infeasible in most of the workspace because `wrist_flex` is limited to ±90°.
   *Rule:* scripted Cartesian skills try the deterministic `ORIENTATION_CANDIDATES` tilt list
   and only retry on `ik_unreachable` (which is guaranteed not to move the robot).
6. **Visual-only meshes cost real RAM.** Inactive wrist-camera variant visuals added ~300 MiB
   to MuJoCo model compilation (881k → 646k vertices). *Rule:* use
   `sim/assets/rebot_rs/mjcf/rs_arm_light.xml` (documented in `README_ZION_AGENT.md`); do not
   re-add unused visual meshes without a benchmark; keep `sim_budget_mb` ≥ 1500.
7. **Benchmarking startup inside a process that already imported numpy/psutil overestimates
   memory.** *Rule:* startup/idle figures come from clean subprocess probes
   (`benchmarks/startup_probe.py`); document which numbers come from which measurement.
8. **The event bus + UI must marshal to the Qt thread.** Emitting worker-thread results directly
   into widgets is unsafe. *Rule:* always use `TaskRunner.submit(...)` and its callbacks
   (executed on the UI thread); ignore exceptions inside trace rendering only after logging.
   (A swallowed `NameError` in the trace formatter once left the trace silently empty.)
9. **Don't trust extracted helper names blindly in config forms.** A generated attribute name
   collided for two "Context …" rows; a combo that lacked a config value silently changed a
   test-only provider to `auto` on save. *Rule:* explicit field attributes; if a combo lacks
   the stored value, add it before selecting; config files are saved inside `data_dir`.
10. **Tool schema validation must handle `additionalProperties: {schema}`**, otherwise invalid
    nested values reach handlers and surface as `internal_error` instead of
    `invalid_arguments`. Keep `tests/test_tools.py` covering it.
11. **A "finished" backend is not a completed task.** Early UI/VLA designs would have let
    execution completion imply success. *Rule:* every finished execution carries
    `needs_verification=True` and a visible notice until fresh evidence is checked.
12. **Sandbox tool time counts against the sandbox timeout.** A blocking tool call could hang
    the child past its deadline. *Rule:* tool calls are executed on a helper thread with the
    remaining deadline; exceeding it kills the child and reports `timed_out`.
13. **Never `pkill -f <script>` in this environment's shells** — the pattern matches the shell
    command itself (it killed the agent's own shell). Kill by PID instead.
14. **Local AI feasibility must be measured, not assumed.** Real SAM 3.1 with BF16 weights
    did not finish a single forward pass in 14.5 minutes on this AVX2-only CPU, while the
    same checkpoint loaded as **float32** ran in ~110–124 s per prompt at ~3.7 GB peak RSS
    and produced correct masks and world positions (docs/models.md §2). *Rule:* default to
    float32 (not bf16) for local CPU SAM 3.1; keep local model loading behind admission
    checks + explicit user action; prefer remote/subprocess providers; record every
    measurement (hardware, dtype, threads, RSS, latency) in docs/models.md + docs/evidence.
15. **End-effector control is IK-first and must never move on a failed plan.** `solve_ik`,
    `move_to_pose`, `move_linear` and the hardware adapter plan/solve before sending any
    motor command; an unreachable pose or waypoint returns `ik_unreachable` and leaves the
    robot untouched. Keep pure-NumPy `robots/b601_kinematics.py` in sync with the vendored
    MJCF chain (`test_kinematics.py` compares FK against MuJoCo). Exact top-down (pitch
    180°) is usually infeasible because `wrist_flex` is limited to ±90° — offer tilted grasps
    (e.g. 135°) and fall back on `ik_unreachable` rather than loosening the solver.
16. **`mj_step` leaves kinematic quantities one step behind qpos.** `mj_step` integrates
    qpos after computing kinematics, so reading `site_xpos` right after a move is 1 ms stale
    (visible as ~0.3° orientation differences vs exact FK). *Rule:* `get_tcp_pose()` calls
    `mj_kinematics` + `mj_comPos` first; any new state read that must match qpos exactly
    should do the same.
17. **A summary refresh must not overwrite a result message.** `run_agent_loop`'s completion
    handler called `refresh()`, which reset the status line via `refresh_llm_status()` and
    hid the "Agent loop finished…" result (automated UI test caught it). *Rule:* in UI
    completion handlers, refresh status widgets *first* and write the outcome text last; keep
    UI tests asserting on the final status string.
18. **Tool names from models may differ in case/namespace.** `normalize_tool_name` strips
    namespaces and lower-cases; `MockLLMProvider` defaults dict responses without tool calls
    to finish reason `stop`. Keep provider normalisation tolerant rather than requiring
    perfect model output.
19. **Tool names are canonical Agentic-GR00T-style names — never add alias duplicates.**
    `move_to_pose`, `move_to_joints`, `set_gripper`, `get_image`, `get_robot_state`,
    `localize_object`, `wam_act`, `stop_wam`, `wam_status`, `wam_wait`,
    `wam_list_executions` are the only names in the registry, sandbox globals, prompts, UI,
    tests and docs. A rename must update every mention in one change.
20. **Force evidence is never invented or conflated.** `get_effort` / `grasp_object` /
    `verify_grasp` must report `force_source` (`sim_contact`, `motor_torque`, `none`).
    `grasp_object` closes until `target_force_n` and returns `confirmed=False`; only
    `verify_grasp` (look after lifting + force/opening agreement) may return
    `confirmed=True`. Clear jaw gap is `0.100 m × opening_fraction` (pad thickness excluded —
    do not reintroduce the 12 mm centre-distance offset).
21. **Code-as-policy scripts are validated before saving.** The script library
    (`data/scripts/<folder>/<name>.py` + `index.json`) accepts only code passing
    `validate_code_ast`; scripts execute through the same sandbox/tool bridge as
    `execute_python`, and code-category tools (including the script tools) are never
    exposed inside the sandbox. `ask_model` calls run on a helper thread bounded by the
    sandbox deadline and must return schema-validated JSON (one retry), never fabricate a
    reply when no LLM is configured.
22. **Vision attachments are explicit (`llm_images`).** Tools that save images for the model
    add `llm_images: [{path, kind, caption}]`; the agent loop attaches those files to a user
    message *after* all tool messages only when the provider declares
    `capabilities.vision`. Keep `LLMMessage.to_dict()` free of raw base64 payloads, and keep
    the annotated overlay renderer’s labels/ids/centroids/grid readable if you change it.
23. **End-effector/IK adjustments are strictly script-scoped — never persistent.**
    Policies may temporarily change the effective TCP offset/rotation, tool collision
    geometry, IK options and (tightening-only) motion constraints through
    `configure_end_effector` / `get_end_effector_config` / `reset_end_effector_config`.
    Each sandbox execution owns a fresh `ScriptConfigContext` attached to its
    `ToolContext`; it is closed and discarded on completion, exception, timeout,
    cancellation or crash, and is never stored on the robot, app, files or globals.
    `tcp_offset_m` is expressed in the robot's default TCP frame; pose tools operate in
    the effective TCP frame and convert to the flange/default frame before IK. Tool
    geometry must be included in collision checking/planning (never just shift the IK
    target), constraints may only tighten safety limits, and configuring tool geometry
    on a robot without a collision model must fail (`collision_model_unavailable`).
    System-prompt, tool descriptions and docs must state the scoping and frame rules.
24. **The testing/POV subsystem must use the production model interface and never leak
    ground truth into task time.** Manual POV (`POVSession`), OpenCode and autonomous
    evaluation build requests with the same helpers (`agent/model_interface.py`), the same
    system prompt/environment snapshot/tool definitions and the same `ToolRegistry.execute`
    path as production; never add a second tool execution implementation for testing/UI.
    `engine.ground_truth_objects()`/privileged diagnostics may run only *after* an attempt
    inside evaluation verifiers/diagnosis and must stay in `inspection_only`/
    `privileged_diagnostics`, never in model-facing messages or `POVSession` context.
    Manual/API tool calls keep origin `"llm"` and all safety restrictions. Observation
    inspection must report actual recorded data/assets; label derived previews/mask
    composites; never fabricate depth, poses or point clouds when data is missing.
    Training dataset samples default to `suitable_for_training=False`; only an explicit
    human review approval of an independently verified success may enable training export,
    and failures/unsafe trajectories must be preserved but excluded by default. Fix
    handlers may not alter scenario criteria/evaluator/tests or weaken safety config;
    `IterativeEvaluationLoop` must reject and record such fixes. The localhost OpenCode API
    is inspection/testing only: no raw motor/CAN commands, no config mutation, path-confined
    read-only source access, optional bearer auth, and simulation-only automatic reset
    (physical reset refusal).
25. **Safety gates must compare violation prefixes, enforce timing, and match simulation to
    hardware limits.** `plan_joint_trajectory` emits prefixed violations
    (`joint_limit:<joint>`, `limit_margin:<joint>`); never test exact equality against
    `"joint_limit"`/`"limit_margin"` or the gate silently passes. Every motion tool must clamp
    caller-supplied velocity/acceleration to `config.safety`, extend/refuse explicit short
    durations to respect them, and hardware adapters must enforce the same bounds on direct
    calls (tests: `tests/test_safety_gates.py`, `tests/test_rebot_adapter.py`). Simulation
    joint-limit envelopes must be no wider than the physical adapter's conservative limits
    (`RobotModelSpec.conservative_limits_deg`); a pose valid only in simulation is unsafe.
    All `q_init_deg` list inputs are degrees (convert with `np.radians`). A tool that cannot
    converge the requested orientation must refuse (`ik_unreachable`) and leave the robot
    unmoved, never report `reached` on position-only error.
26. **The 3D asset/scene library has strict conventions; extend it, don't fork it.**
    Assets live under `library/{tables,objects,rooms,scenes,robot_scenes}` with
    metres, Z-up, bottom-centre origin (`z=0` resting plane) and assets built
    from `scripts/assets/specs.py` via the Blender scripts. Visual geoms are
    `group="1" contype="0" conaffinity="0" density="0"`; collision geoms are
    `group="3"` carrying physics (including undersides/legs/cut-outs). Visual
    meshes must never contribute mass: object bodies use an explicit estimated
    `<inertial>` and the manifest labels mass/friction/inertia as **estimates**.
    Meshes/textures are referenced relative to the `library/` root
    (`meshdir="../../"`, `texturedir="../../"`); never hardcode absolute paths
    in library XML. MJCF textures must be **PNG** in this environment (MuJoCo
    4.2 rejected JPEG with `unsupported content type`); keep JPEG originals
    only alongside PNG companions. Scene XML body names for manipulable
    objects are opaque (`scene_object_01` …); asset ids, labels, roles and
    poses live only in `ground_truth.json` (`evaluation_only: true`) and
    manifests, never in model-facing observations/tool results. Generation
    must stay seeded/deterministic and `validate_library.py` must pass after
    asset changes (`tests/test_asset_library.py`).
27. **Room lighting and shadows are rasterisation approximations — understand
    them before "fixing" dark/bright scenes.** MuJoCo divides spot-light
    intensity by the attenuation polynomial: `attenuation="0.15 0.01 0"` acts
    as a ~4–6× brightness multiplier, so keep the constant term near 1
    (`0.85 0.06 0`). Room shell geoms (floor, ceiling, walls, frames, ceiling
    light panels) must have `castshadow="false"` or enclosed rooms block all
    external directional/spot lights and produce huge fake shadow polygons.
    An explicit `<statistic center extent>` is required for sane shadow-map
    clipping. Classic MuJoCo has no PBR/IBL/normal maps/ray-traced
    reflections; MuJoCo 4.2's optional Filament (`mujoco.mjrf`) is a separate
    photometric PBR path, not a drop-in replacement. Rendering presets in
    `sim/visual_fidelity.py` must be applied **before** constructing/
    recreating `mujoco.Renderer`; mutating `model.vis` under a live renderer
    does nothing.
28. **Collision hulls must be true convex hulls and never blindly decimated.**
    When creating collision hulls in Blender, keep only the newly generated
    hull faces/used vertices from `bmesh.ops.convex_hull`; Blender's quadric
    `DECIMATE` modifier moved vertices up to ~3 cm outside flat scanned hulls
    and caused spurious table penetration. Use the raw hull (or compound
    primitives for concave/hollow shapes) and rely on the object drop-settle
    smoke test (`validate_object_drop`). Never reuse a detailed visual mesh as
    the only collider, and never simplify away table legs, undersides or
    cut-out openings.
29. **Blender/MCP workflow:** Blender 4.5.9 LTS lives in `tools/third_party/blender/`,
    MCP in `tools/third_party/blender-mcp/` with addon `blender_mcp.py` installed in
    Blender's user addons; verify MCP with
    `scripts/assets/verify_blender_mcp.py` and
    `scripts/assets/blender_mcp_demo_asset.py` while a windowed Blender is
    running (background `blender -b` does not auto-start the add-on socket
    server). Use the headless scripts (`scripts/assets/blender/build_*.py`)
    for batch production, one asset directory per owner, and record
    source/license/reference links in `blender_meta.json`/manifests. Kill
    Blender by PID, never with `pkill -f`.
30. **Asset and scene statuses are evidence-based.** Never mark an asset
    “physically validated”, “visually reviewed” or “ready for dedicated-PC
    testing” merely because export/compile succeeded. Regenerate
    `scripts/assets/write_docs_inventory.py`, run `validate_library.py`, and
    update docs honestly after changes. Do not run SAM/SmolVLA/Qwen inference,
    large render/physics batches or external downloads on the 8 GB notebook;
    use `configs/library_dev.yaml` here and `configs/library_dedicated.yaml` /
    `docs/asset_library/dedicated_pc.md` for later execution.
31. **The expanded task library is generated from validated source catalogs; keep
    specifications, scenes and coverage consistent.** Task sources live in
    `library/task_sources/*.json` and must satisfy
    `library/schemas/task_spec.schema.json`: objective, environment template,
    required assets (existing manifest ids only), fixtures, initial state,
    success criteria, variations, perception prompts, verification, canonical
    skill ids, difficulty, estimated steps, safety notes, tags. Environment
    templates, skill taxonomy and coverage live in
    `src/zion_agent/assetlib/task_library.py`. Every task needs ≥2 deterministic
    scene variations under `library/task_scenes/<task_id>__vNN/` with
    `scene.xml`, `params.json`, `ground_truth.json` (`evaluation_only: true`),
    `perception.json` and `scene.json`. Scene body names stay opaque
    (`scene_object_NN`, `fixture_NN`); asset labels/poses/roles/success criteria
    live only in ground truth/manifests. Re-run
    `scripts/assets/generate_task_library.py` after source changes and keep the
    generated skill coverage matrix complete unless gaps are documented
    honestly. Virtual electrical equipment (outlets, plugs, breakers, panels,
    wiring) is explicitly allowed; never connect task specs to real-world
    physical electrical instructions.
32. **Procedural primitive assets are first-class library assets but must honour
    all existing conventions.** `src/zion_agent/assetlib/procedural_assets.py`
    (CLI `scripts/assets/generate_expanded_assets.py`) creates MJCF-only
    objects/tables: metres, Z-up, bottom-centre origin (`z=0`), visual geoms
    group 1 (`contype=0 conaffinity=0 density=0`), collision geoms group 3,
    explicit estimated `<inertial>`, `blender_meta.json`/`asset.json` and
    manifest entries (`source: "procedural_primitive"`). Do not collide ids with Blender/external
    assets; keep at least one solid collider per object; never claim Blender
    visual review for procedural assets. Use primitive assets when they are
    good enough rather than rebuilding detailed meshes; extend the catalog and
    tables via specs rather than forking scene conventions.
33. **Do not execute simulations, rendering, physics settle tests or AI models
    for the expanded task library on the 8 GB notebook.** On the notebook only
    lightweight generation, schema/structural checks, deterministic rebuild
    hashes and MuJoCo compile/load (`MjModel.from_xml_path`, no `mj_step`) are
    allowed: `scripts/assets/validate_task_library.py` records
    `physics_stepped: false`, `rendering_checked: false`,
    `ai_models_executed: false` and status
    `structurally_validated_compile_only`. Never promote statuses to
    physics/visually/robot validated without actual dedicated-PC evidence. SAM
    3.1 / SmolVLA / Qwen 3.5 0.8B, large render/physics batches, autonomous
    evaluation and training/GRPO belong on the dedicated PC
    (`docs/task_library/dedicated_pc_execution.md`,
    `configs/library_dedicated.yaml`).
34. **Perception for task scenes uses rendered cameras through the SAM 3.1
    provider policy; ground truth never enters task-time model context.**
    `perception.json` uses `provider: "auto"` (SAM 3.1 backends only, never a
    silent colour fallback) with per-camera intrinsics, task perception
    prompts, depth settings and `ground_truth.never_pass_to_model: true`. Every
    task scene provides library cameras plus a prepared `cam_robot_pov`
    camera; robot-attached scenes must use the production model interface/POV
    path. Never leak body/asset labels, hidden coordinates, ground-truth masks
    or precomputed solutions into model-facing observations/tools/prompts.
35. **Keep future evaluation and training schemas separated and fail-closed.**
    Schemas live in `src/zion_agent/assetlib/task_schemas.py` and
    `library/schemas/*.schema.json`. Model interaction trajectories
    (system prompt, model-facing context, messages/images, tool definitions/
    calls/results, SAM 3.1 outputs, generated Python policies) are stored
    separately from physical robot action trajectories (commands with units,
    safety checks, robot state/observations, independent verification) and
    linked by `evaluation_record.v1`. Qwen 3.5 0.8B multimodal SFT samples
    default to `suitable_for_training: false` and require human approval of an
    independently verified success; failures are preserved but excluded.
    GRPO groups use the exact same prompt/tools and rewards derived from
    independent verification/safety/verification-honesty, never model
    self-claims. No training demonstrations, trajectories or GRPO rollouts are
    generated by the library generator; validate records with
    `task_schemas.validate_schema` and update tests/docs when schemas change.
36. **Deterministic replay and checkpoint resumes must reset stateful phase counters and persist
    linked media.** Resetting the engine/monitor must clear all sampling-phase state (for example
    `MuJoCoEngine._force_eval_counter = 0` on every reset), otherwise reset/replays sample
    contact/slip telemetry at different step phases and canonical traces diverge. Checkpoint
    episodes may reference temporary observation files, so `scripts/build_dataset_v2.py` copies
    linked JPEGs beside each checkpoint (under `checkpoints/media/<task>/`) and rewrites stored
    paths before worker temp directories are removed; otherwise `--resume`/export silently drops
    media. Independent verifiers during replay may reconstruct evidence only from recorded
    model-facing observations/state (e.g. pour tilt from recorded `get_tcp_pose` quaternions),
    never policy-private evidence; replay-refresh checkpoints twice and require matching canonical
    signatures and image SHA256s before export.
37. **Qwen3.5 training must use its real chat/tool template and compact samples.** The
    Qwen3.5 Jinja template requires tool-call `arguments` as mappings (JSON strings raise
    `TypeError: Can only get item pairs from a mapping`), renders tool calls as XML
    `<tool_call><function=...><parameter=...>`, and supports `enable_thinking` plus image
    placeholders. The legacy JSON-tool-call collator/loss mask cannot locate those spans,
    and raw dataset rows are ~117k tokens with all 76 tool schemas. *Rule:* use
    `training/qwen35_chat.py` + `qwen35_collator.py` + `sft_formatting.py` (dict arguments,
    XML parsing, exact span/processor-ID loss masks, compact decision-point samples and
    compact tool schemas). Missing `torch`/`transformers>=5.27`/`peft`/`bitsandbytes` or an
    incompatible architecture must fail explicitly — never fall back to random rollouts,
    fake rewards or placeholder training. Full model/QLoRA memory numbers are estimates
    until measured; record actual measurements and keep `docs/limitations.md` current.
