# Testing and Reliability

## Testing/inspection subsystem

The interactive LLM-POV, OpenCode API, autonomous evaluation and training dataset subsystem
is documented in [testing_pov.md](testing_pov.md). Its automated tests are:
`tests/test_pov_session.py`, `tests/test_observation_inspector.py`,
`tests/test_opencode_api.py`, `tests/test_autonomous_evaluation.py`,
`tests/test_training_dataset.py`, `tests/test_testing_ui.py` (23 tests, mostly pure/mock
providers plus a real MuJoCo multimodal observation/Code-as-Policy integration test and an
offscreen Qt UI test).

## Running the tests

```bash
scripts/run_tests.sh            # full suite (offscreen Qt, real MuJoCo simulation)
scripts/run_tests.sh -q         # quiet
scripts/run_tests.sh tests/test_sim.py -k ik
```

* Base environment only (`.venv`); no GPU, no hardware, no network, no model weights, no
  downloads. `QT_QPA_PLATFORM=offscreen` is set by `tests/conftest.py` if unset.
* Tests run **serially** in one process (keeps memory bounded; MuJoCo rendering runs on each
  engine's dedicated render thread with EGL). Typical runtime ~2–3 minutes, peak RSS < 1.5 GB.
* Markers: `integration` (real MuJoCo simulation), `ui` (offscreen PyQt6), `slow`.

## Result of the last full run on the development machine (2026-12-19)

```
QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest tests -q   →   325 passed
```

Previous runs: 314 passed after the testing/POV subsystem (23 new tests); 291 passed at the end
of Stage 1. The pre-Phase-2 simulation campaign added 11 safety/campaign regression tests; see
`docs/evidence/harness_test_campaign_2026-12-19.md`.

Environment: Python 3.12.16, MuJoCo 4.2.0, PyQt6, pytest 9.2 + pytest-qt, psutil 7, numpy 2.5,
Pillow, PyYAML, requests; motorbridge 0.6.1 and pyrealsense2 installed but no hardware;
i5-1235U, 7.5 GiB RAM, no CUDA; EGL offscreen rendering on Mesa software GL.

## Test files

| File | Focus | Real vs mocked |
|---|---|---|
| `test_config.py` | defaults, mode presets, YAML roundtrip, validation, camera settings, sim resolution | pure |
| `test_resources.py` | memory monitor, bounded history, sampling thread, admission checks, capability detection, model footprints | pure (psutil) |
| `test_events.py` | event model, bus pub/sub/unsubscribe, fault isolation, thread safety, SQLite store filters/persistence, JSONL pipeline | pure |
| `test_todo.py` | add/update/complete/fail/reopen/verify/delete, subtasks + cycle protection, dependencies + force, ordering/move, persistence across reopen, callbacks | pure (SQLite) |
| `test_context.py` | token estimate, compaction preserving all 10 categories, token reduction, empty/auto compaction, persistence + resume, bounded lists | pure |
| `test_dataset.py` | episode lifecycle, events/frames/depth on disk, frame every N, failures kept, truncation, delete, LeRobot-style + derived exports | pure (files) |
| `test_tools.py` | schema validation (types, bounds, enums, nested objects, additionalProperties), defaults, registry, error mapping, events, 50 built-in tools, tool listing/schema, unavailable-service errors | pure |
| `test_sandbox.py` | AST validator blocks imports/dunders/forbidden builtins; execution, stdout, expression result; tool bridging (kwargs/positional/`call_tool`), origin rewrite; tool failures; unknown/private access; timeout kills infinite loop; timeout includes slow tool time; events; memory limit; output truncation | real child processes |
| `test_kinematics.py` | grasp-angle convention (pitch from up 0/45/90/135/180, yaw, roll, direction conversion), pure-NumPy B601 FK vs MuJoCo at random postures, pure-NumPy IK vs MuJoCo IK, limits override, linear path planning (waypoints on the straight line, orientation, unreachable rejection) | pure-NumPy vs **real MuJoCo** |
| `test_end_effector.py` | tool descriptions document the grasp convention; `solve_ik` for every orientation spec (pitch/yaw/roll, direction, quaternion, euler, free) without motion; infeasible vertical grasp; validation errors + seed reuse; `move_to_pose` with pitch/yaw/roll, keep/free/euler/quaternion, `ik_unreachable` leaves robot still; `move_linear` straight-line path + orientation slerp + default keep; `move_relative` keep orientation + world-frame rotation deltas + table guard; sandbox Python using IK tools; mock-LLM agent loop controlling the robot through end-effector tools | **real MuJoCo** + mocked LLM |
| `test_robots.py` | joint aliases, Pose/Euler, MockReBot full interface, registry discovery/parse/create, fallback scene | pure |
| `test_rebot_adapter.py` | physical adapter against fake MotorBridge controller: connect/config IDs/models/gains, sign conversion, clipping, reach, gripper, e-stop disable, over-temperature, motor fault, stop/cancel during motion, health, disconnect; FK-based TCP pose, `solve_ik` without motor commands, soft-limit respect, `move_cartesian`, `move_linear_cartesian`, `ik_unreachable` rejection | mocked hardware (+ real pure-NumPy kinematics) |
| `test_sim.py` | all 3 scenes load (mass, joints, cameras, limits), home/ready FK, gravity hold, clipping/errors, gripper, DLS IK accuracy/restore/unreachable, Cartesian moves + top-down approach axis, e-stop holds, stop, RGB-D consistency (projection vs depth), wrist camera follows arm, ground-truth segmentation, reset, renderer cache/close | **real MuJoCo** |
| `test_cameras.py` | FrameBuffer bounds/drop/wait, CameraFrame helpers, RealSense profile selection for USB 2.0, discovery, RGB-D streaming/scaling/drop accounting, missing device, sim camera, manager attach/resolve/override/association, fake RealSense via manager | fake driver + real sim camera |
| `test_perception.py` | RLE roundtrip, spatial math with/without pose, half-res depth, mock provider, fallback colour segmenter on synthetic image, overlay/depth preview, remote provider success + all error modes, **real `sam_server.py` handler with stub engine**, SAM 3.1 local preflight/resource gating, local provider with mocked transformers stack (load/segment/threshold/unload/reload/failure), local subprocess preflight, manager auto chain never falls back to fallback, end-to-end manager on real sim camera + depth + overlays + events | mixed: real server handler, simulated camera, mocked model stacks |
| `test_vla.py` | pick-place parsing (pt/en-like variants), manager lifecycle success/failed/timeout/cancel/busy/invalid/unavailable/not-found, verification events & needs_verification, demonstration backend in MuJoCo (red cube really ends in bin; unsupported instruction fails; fallback provider cannot fake verified success; unavailable on mock robot), remote SmolVLA client against stub server executing chunks on the sim robot + failure modes + cancellation, **real `vla_server.py` handler with fake runtime**, local SmolVLA unavailable without LeRobot | real sim + stub servers |
| `test_llm_agent.py` | tool schema dialects, name/argument/finish/usage normalisation across providers, structured JSON extraction/validation, OpenAI-compatible & Anthropic adapters against mocked HTTP (payload + response + errors + reasoning only when present), mock provider, LLMManager usage/context/unavailable tokens, agent loop: multi-step tool calls, TODO update, tool messages, structured-output retry, max iterations, provider errors, malformed tool calls, reasoning passthrough | mocked providers |
| `test_voice.py` | text normalisation, Levenshtein/similarity, pronunciation canonicalisation ("Dummy" → "Dum-E"), wake matching exact/alias/fuzzy/sensitivity, PT language, controller callback + events, status/unavailable backends, factories | pure, no audio |
| `test_integration.py` | full Stage 1 workflow without LLM (objective → TODO plan → recording → tools → fallback segmentation with spatial info → sandboxed Python → demonstration VLA with test-double segmenter → ground-truth verification → TODO verify → failure/recovery → compaction → stop/export → event DB checks → memory), restart persistence, unified selector switching (sim scenes / mock / unavailable hardware / unknown fallback), tool-level details (Python, wait_until, e-stop, move_relative guard, recording), mode switching + config replacement, voice/LLM status in app | **real MuJoCo + app** (GT test double only for the semantic VLA step) |
| `test_benchmarks.py` | quick resource benchmark report, default never loads SAM, skipped-provider reporting, scenarios with test double (recognition 100 %, IoU > 0.95, positioning, grasping, pick-place), fallback/unavailable honesty, other-scene not-run | **real MuJoCo** |
| `test_campaign_simulation_tasks.py` | manual POV grasp+verify lift; demonstration VLA pick-place verified via ground truth; autonomous evaluation success -> dataset review/export | **real MuJoCo + test-only segmenter** |
| `test_robot_parity.py` | real B601 URDF/MJCF/mesh files present; URDF↔MJCF kinematic chain; exact LeRobot RS fields/limits/calibration; sim==hardware parity; removed SO-101/generic-LeRobot/mock marked unsupported and rejected | pure + real MuJoCo + fake/injected config |
| `test_safety_gates.py` | out-of-limit joint refusal; script margin/velocity constraints; safe motion timing + limit caps; sim/hardware limit parity; IK invalid inputs; IK seed degrees; e-stop blocks all motion tools | **real MuJoCo** |
| `test_source_setup_and_sam_cleanup.py` | single simulation instance/generation + OpenCode `/simulation`, Source Setup binary paths + USB camera names/IDs persistence, composited-overlay-only SAM images, no B&W masks in bundles/gallery/model payloads, gallery current-generation filtering | **real app + MuJoCo + offscreen Qt** |
| `test_ui.py` | offscreen MainWindow: views & unified robot combo, tool runner + invalid args + Python runner + trace view, objective/TODO/context panel, environment camera preview + segmentation table + joint sliders/presets/Cartesian/e-stop, end-effector panel (grasp pitch 135 preview IK without motion → Move TCP reaches 45° tilt → linear move keeps orientation → invalid orientation input reported), agent-loop button disabled without LLM then running with an injected mock provider and moving the robot, VLA panel needing verification (cube really moved into bin by UI-triggered run), config save/apply → YAML in data dir + camera alias, mode + robot switch from top bar, usage/data views (unavailable tokens, recording, event browser, export), window close shutdown | **real app + MuJoCo + offscreen Qt** |

## What is mocked / simulated instead of real

| Component | Substitute | Risk |
|---|---|---|
| Physical reBot B601-RS | fake MotorBridge controller in `test_rebot_adapter.py` | wiring, zero offsets, real gains/temperature behaviour unverified |
| Physical RealSense | fake `pyrealsense2` module | actual USB enumeration/profile availability, firmware quirks unverified |
| SAM 3.1 remote | stub HTTP server with fixed RLE mask; our server handler with stub engine | network/perf only; server code path itself is exercised |
| SAM 3.1 local inference | fake torch/transformers stack; a **real-weights probe** ran outside pytest (docs/models.md, docs/evidence) | provider code tested with fakes; real-weight behaviour verified once manually |
| SmolVLA | stub VLA server returning fixed action chunks; fake runtime for the server handler | real policy loading/normalisation untested |
| LLM providers | mocked `requests.post` responses; `MockLLMProvider` | real API quirks may differ |
| Wake word / STT | stub backends | audio capture and real models untested |
| Ground-truth segmenter | `tests/helpers.GroundTruthSegmentationProvider` (test-only) | only used to exercise VLA/benchmark logic without real SAM |

## Real integration tests

`tests/test_sim.py`, the camera parts of `test_cameras.py`/`test_perception.py` that use the
simulation engine, `test_vla.py` (demonstration + remote client on the sim robot),
`test_integration.py`, `test_benchmarks.py` and `test_ui.py` execute against the real MuJoCo
physics and renderer. They are not marked `slow` because they take only a few seconds each.

## Manual / optional real-model tests

* `scripts/benchmark.sh --sam-provider local_transformers` will attempt real local SAM 3.1
  inference only if the checkpoint and RAM check pass.
* Real-weight probe script and logs: `docs/evidence/`.
* Suggested on-hardware tests (not executed here): see docs/hardware_rebot_b601.md bring-up
  checklist.

## Simulation benchmark scenarios (`zion_agent.benchmarks.scenarios`)

| Scenario | Measures | Pass criterion / notes |
|---|---|---|
| `object_recognition` | prompts configured provider for each scene object; checks instance mask IoU against ground-truth masks; reports `recognition_rate`, per-object IoU, spatial info | ≥ 0.5 recognition (informational for non-SAM providers; `is_sam31` reported) |
| `segmentation_quality` | mean best IoU, recall@0.5 of returned masks vs ground truth | mean IoU ≥ 0.5 |
| `precise_positioning` | 5 Cartesian moves with fallback orientations; TCP error | mean error < 1 cm, no IK failures (measured ≈ 7 mm in tests) |
| `grasping` | perceive red cube, top-down approach, close, lift; ground-truth lift height | cube lifted > 3 cm — passes with the ideal test double; fails with the anonymous fallback (expected) |
| `basic_manipulation` | delegate "pick up the red cube and place it in the green bin" to configured VLA backend; verify cube inside bin from ground truth | execution `succeeded` is not enough; ground-truth position required |
| `object_sorting` | three pick-and-place tasks in the sorting scene | requires a semantic provider (SAM 3.1 or test double) |
| `connector_manipulation` | SAM 3.1 recognition of "ethernet port" / "ethernet cable" and precise approach to the detected port | full insertion is a SmolVLA delegation task; recognition of primitive geometry by real SAM 3.1 is not yet evaluated |

Ground truth is used only for scoring here; scenarios never feed coordinates back into the
agent pipeline (see AGENTS.md §3).

## Untested (documented, not claimed)

Physical arm, RealSense, real SmolVLA weights, LeRobot loader on exported datasets, Windows
scripts, live voice capture, GPUs, and real SAM 3.1 recognition quality on the benchmark
scenes beyond the single real-weight probe.

## Asset/scene library tests (2026-12-19)

`tests/test_asset_library.py` (11 tests) covers manifest counts/reference
links, MuJoCo compilation of all tables, objects and rooms, byte-identical
scene rebuild from saved parameters, opaque body names/separate ground truth,
placement overlap/bounds invariants, deterministic random sampling, diversity
of rooms, robot-ready scene structure, lighting/camera XML and external CC0
provenance. `tests/test_visual_fidelity.py` (25 tests) covers rendering
presets and XML helper fragments. The full suite was run with
`scripts/run_tests.sh -q` on 2026-12-19: **361 passed** (existing harness
tests unchanged; library preview renders were not part of pytest).
