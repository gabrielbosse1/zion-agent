# Zion Agent User Guide (GUI + Terminal)

This guide is the human start-to-finish manual for Zion Agent. It covers the desktop
GUI, the command line, what each part of the system can do, and where results live.
For failure diagnosis see [DIAGNOSTICS.md](DIAGNOSTICS.md). For architecture and
invariants see [README.md](../README.md), [docs/architecture.md](architecture.md) and
[AGENTS.md](../AGENTS.md).

## 1. What Zion Agent is

Zion Agent is a single-process robotics harness with one shared **HarnessApp** facade.
The desktop UI, the Python API, the Code-as-Policy sandbox and any configured LLM all
call the **same tools** in the same `ToolRegistry`. The project supports:

- **Simulation** (MuJoCo) with the real vendored ReBot Arm B601-RS model, 31 registered
  harness scenarios (single-arm and dual-arm) plus a large reusable task/asset library.
- **Connected robots** (1 or 2 physical ReBot B601-RS arms over USB/CAN) with safety
  limits, an emergency stop, camera discovery and live POV feeds.
- **Tool-based robot control**: joint and Cartesian end-effector motion, IK preflight,
  straight-line motion, force-guided grasping, guarded contact moves, perception and
  telemetry.
- **Perception**: provider-independent SAM 3.1 interface (remote, local server,
  in-process, or an explicitly labelled fallback provider) returning masks, 3-D
  centroids, extents and annotated overlays. No AI model loads at startup.
- **Optional AI**: reasoning LLM providers, SmolVLA/VLA delegation, wake-word/STT.
  Everything works with no LLM configured; nothing is fabricated when a provider is
  unavailable.
- **Testing/POV and evaluation**: inspect the exact model-facing prompt/messages/tools,
  operate the harness manually as the LLM, record per-attempt HUD videos and bundles,
  run autonomous self-evaluation, and use the localhost OpenCode inspection API.
- **Datasets**: record episodes, export training data, and build/audit the clean
  shortest-valid-path dataset v2 with independent verification, replay determinism and
  sanitization checks.
- **Resource monitoring and configuration**: live memory/CPU/GPU-aware budgets, model
  status, camera/hardware/voice/LLM/VLA settings persisted under `data/config.yaml`.

## 2. First-time setup (terminal)

Linux/macOS:

```bash
scripts/setup.sh            # creates .venv with core + MuJoCo + motorbridge + pytest
scripts/run_tests.sh -q     # offscreen Qt + real MuJoCo integration tests
```

Windows:

```bat
scripts\setup.bat
```

Optional local AI tooling is isolated in a separate environment; the base app never
loads it automatically:

```bash
scripts/setup_ai_env.sh [--with-lerobot]   # optional .venv-ai for local SAM 3.1 / SmolVLA
```

## 3. Launching the GUI

```bash
scripts/start.sh                                  # Linux/macOS desktop UI
scripts/start.sh --smoke-seconds 5                # headless startup smoke test
scripts/start.sh --page "Live Sim"                # open on a specific page
scripts/start.sh --config PATH --data-dir DIR     # custom config/data directory
```

Windows: `scripts\start.bat`. Without a display (or with `QT_QPA_PLATFORM=offscreen`) the
UI still starts headlessly for smoke tests. The direct Python equivalent is
`PYTHONPATH=src .venv/bin/python -m zion_agent`.

### GUI layout

The main window has a top bar with the objective pill, source status pill, **Source
setup** toggle, mode selector, memory pill and recording pill. The **Source Setup** panel
is a collapsible, non-blocking panel; the workspace stays live while you configure it.

| Page | What you do there |
|---|---|
| **Agent** | Set the persisted objective; manage the TODO plan (add/start/complete/verify/fail/reopen/delete); watch the live execution trace; run single tools from the **Tools** tab; run sandboxed Python from **Python**; inspect/compact context in **Context**. If an LLM provider is configured, **Run agent loop on objective** drives the same tools on a worker thread. |
| **Live Sim** | View the external observer and model-facing robot POV tiles, inspect the current **Images & overlays** gallery, start/stop **Record attempt** bundles/HUD videos, and interact with the OpenCode/POV live session. For physical robots without a simulation observer, a clear placeholder replaces the observer while robot POV feeds continue live. |
| **Environment** | Pick cameras and view **RGB / Depth / Segmentation overlay**; run SAM 3.1 **Segment**; use **Robot control** for the active arm (joint sliders, Home/Ready/Open/Close/Reset, E-stop + release) or dual-arm selection; use **End-effector control** for IK preview, Move TCP, straight-line Move linear, orientation presets/custom quaternion/RPY; delegate to a VLA backend and see the **NOT VERIFIED YET** notice. |
| **Usage** | Monitor process/system CPU and memory against budgets; inspect model status (SAM 3.1 vs fallback, VLA, voice); see reasoning-LLM tokens/context only when reported (otherwise *Unavailable*). |
| **Configuration** | Edit operating mode, reasoning LLM, SAM 3.1 provider/model/RAM admission, SmolVLA backend, cameras/RealSense discovery, USB robot/CAN safety, voice, execution limits, recording/context and simulation options. **Save & apply** writes `<data_dir>/config.yaml` and applies live. |
| **Data** | Record dataset episodes, browse/query the SQLite event log, export LeRobot-style and derived datasets. |
| **Testing** | **LLM POV** (system prompt, model-facing messages, tools/schemas, request/usage, inspection-only context); **Manual Tool Calls**; **Observations / Multimodal**; **Code as Policy**; **Evaluation & Dataset**; start the localhost **OpenCode API**. |

### Typical GUI workflow (simulation)

1. Open the **Source Setup** panel → **Simulation** → pick a scene → **Open simulation**.
2. In **Environment**, choose a camera and view RGB/depth/overlay; run **Segment** if you
   want object localization. Use **Robot control** for simple joint moves or
   **End-effector control** with **Preview IK (no motion)** before moving.
3. Use **Agent → Tools** or **Python** to call the same tools programmatically; watch the
   execution trace and telemetry. For force tasks, use `grasp_object` then `verify_grasp`
   (never assume a finished move is a successful task).
4. Record evidence in **Data → Start recording** (or **Live Sim → Record attempt** for a
   HUD bundle), then stop recording and inspect/export from **Data**.
5. For model-in-the-loop testing, open **Testing → LLM POV**, submit tool calls, review
   observations, and optionally start the OpenCode API for external automation.

### Typical GUI workflow (connected USB robot)

1. In **Source Setup**, choose **Connected Robot (USB)**, set **Count** to 1 or 2 robots,
   fill each robot's ID/port/CAN interface and camera assignments, then **Save Setup**.
   Missing drivers/hardware show a warning and never block the workspace.
2. Confirm source status/health pills, keep the physical workspace clear, and use the
   **E-stop** if anything is unexpected. The B601-RS arm falls when motors are disabled or
   power is lost — hardware tests need a human spotter.
3. Motion commands are clipped to `HardwareConfig` soft limits/rates; Cartesian moves on
   hardware are refused until kinematics + verification support them. `move_cartesian`
   is not supported on physical hardware.

## 4. Terminal workflows

### Run the app/API headlessly

```bash
scripts/testing_api.sh --config data/config.yaml --port 8770   # localhost testing/inspection API
scripts/benchmark.sh                                          # resource benchmark -> docs/benchmark_results.*
```

The Python API mirrors the GUI (single facade):

```python
from zion_agent.app import HarnessApp
from zion_agent.config import AppConfig

cfg = AppConfig()
cfg.robot = "sim://rebot_b601_rs/cup_stack"   # single shared simulation source
app = HarnessApp(cfg); app.start()
ctx = app.tool_context(origin="cli")           # production ToolRegistry path
print(app.tool_registry.execute("get_robot_capabilities", {}, ctx).data)
print(app.call_tool("reset_simulation", {}, origin="cli"))
app.shutdown()
```

### Build and verify the clean dataset v2

```bash
# Rebuild dataset + diagnostics + viewer (writes datasets/grpo_dataset_v2*);
# isolated workers + per-task checkpoints: --resume reuses successful tasks
MUJOCO_GL=egl PYTHONPATH=src .venv/bin/python scripts/build_dataset_v2.py --workers 4 --resume

# Independent sanitization + hygiene + deterministic replay audit
PYTHONPATH=src .venv/bin/python scripts/audit_dataset_v2.py --dataset datasets/grpo_dataset_v2

# Render exact-instruction Agent-style HUD review videos (existing MP4s reused)
MUJOCO_GL=egl PYTHONPATH=src .venv/bin/python scripts/render_dataset_v2_videos.py --workers 3

# Re-run selected scenarios only (example)
MUJOCO_GL=egl PYTHONPATH=src .venv/bin/python scripts/build_dataset_v2.py --tasks cup_stack flat_phone_grasp --out /tmp/v2_partial --diagnostics /tmp/v2_partial_diag
```

Dataset outputs live under `datasets/`: `grpo_dataset_v2/` (clean training rows +
linked media), `grpo_dataset_v2_diagnostics/` (failed attempts, privileged verifier
records, replay/minimization/sanitization reports, `checkpoints/` with persisted media),
`grpo_dataset_v2_viewer/` and `grpo_dataset_v2_videos/`. Latest measured build
(2026-12-21): **31/31 one-shot verified episodes**, 124 linked JPEG media, 1691 → 554 tool
calls, deterministic replay all-pass, audit `ok=true` / 0 banned terms; **31/31 HUD videos**
with `replay_exact=true`.

### Simulation/scene and testing utilities

```bash
scripts/assets/validate_task_library.py       # structural/compile validation of task scenes
scripts/cable_stress_suite.py                 # cable/port/latch/slip probes (evidence JSON)
scripts/validate_robot_parity.py              # sim/hardware LeRobot parity checks
scripts/tasks/pov_attempt.py --help           # scripted POV attempt runner
```

### Tests

```bash
scripts/run_tests.sh -q                        # full base suite, offscreen Qt
QT_QPA_PLATFORM=offscreen PYTHONPATH=src .venv/bin/python -m pytest -q tests/test_ui.py
```

All test doubles are labelled and confined to `tests/`; simulation integration tests run
the real MuJoCo model.

## 5. Where things live (cleaned layout)

| Path | Purpose |
|---|---|
| `src/zion_agent/` | Application code (`HarnessApp`, tools, robots, sim, perception, VLA, LLM, UI, training) |
| `library/` | Reusable assets, rooms, scenes, task sources/schemas/task scenes and manifests |
| `tests/` | Unit, integration, UI, parity, cable, dataset and audit tests |
| `datasets/` | **Good datasets/outputs to keep:** clean `grpo_dataset_v2/`, diagnostics, viewer, HUD videos; see `datasets/README.md` |
| `scripts/` | Tracked setup/start/test/build/audit/server entry points and asset generators |
| `tools/` | Gitignored local-only toolchains (Blender + Blender MCP) and helper tools; see `tools/README.md` |
| `models/` | Gitignored optional local model weights (never downloaded automatically) |
| `docs/` | Human guides, architecture, hardware, models, UI, simulation, testing, limits and evidence |
| `data/` | Runtime state created on use (`config.yaml`, SQLite DBs, observations, episodes, exports, attempt bundles) |
| `../scraps/` | External archive of old/legacy/improved-away data (old timestamps, superseded datasets, legacy scripts/docs) — outside the repository |

## 6. Safety and honesty rules

- Physical B601-RS arms fall when motors are disabled/power is lost. Emergency stop
  disables torque on hardware (simulation holds pose). Keep the workspace clear and use a
  spotter for hardware tests.
- Never treat a "finished" VLA or motion call as a completed task: verify from fresh
  observations/telemetry. `verify_grasp` confirms a hold; SAM 3.1 vs fallback provider is
  always labelled; unavailable capabilities are reported honestly.
- Optional heavy AI runs only in `.venv-ai` or on a remote host; the base app starts and
  works without them.
- The Python sandbox is restricted (AST whitelist, restricted builtins, whitelisted
  imports, resource/time limits, stdio tool bridge); code-category tools are not exposed
  inside it.
