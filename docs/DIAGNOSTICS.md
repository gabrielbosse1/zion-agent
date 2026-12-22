# Zion Agent Diagnostics Guide

Use this guide when something in the GUI, terminal, simulation, testing session or
dataset build does not behave as expected. It explains where the evidence is written
and the fastest checks to identify the cause. For normal usage see
[USER_GUIDE.md](USER_GUIDE.md).

## 1. First checks (any problem)

1. **Run the environment smoke test** without a display:
   ```bash
   scripts/start.sh --smoke-seconds 5
   scripts/run_tests.sh -q
   ```
2. **Inspect configuration and runtime state** under `data/` (default; configurable via
   `--data-dir`):
   - `data/config.yaml` — persisted configuration (API keys are stored only as
     environment-variable *names*).
   - `data/zion_agent.db` — structured event log (SQLite).
   - `data/logs/events.jsonl` — JSONL mirror of events.
   - `data/tasks.db` — TODOs + context state.
   - `data/dataset.db`, `data/training_dataset.db` — recorded episodes/training data.
   - `data/observations/`, `data/episodes/`, `data/exports/`, `data/testing/` —
     images/episodes/exports/attempt bundles.
3. If the GUI opens but a page looks stale, check the top-bar **Source status** pill
   (`Simulation · <scene>` or `Connected Robot (USB)`), generation resets and the
   **Usage** page for errors/status. Scene switches/reset invalidate old previews; a
   cleared preview is expected rather than showing a stale frame.

## 2. GUI startup / display problems

| Symptom | Check | Fix |
|---|---|---|
| No window / black display | Did `start.sh` say no display detected and use `QT_QPA_PLATFORM=offscreen`? | Run from a desktop session with `DISPLAY`/`WAYLAND_DISPLAY`, or use headless smoke/API mode. |
| `Zion Agent environment not found at .venv` | `ls .venv/bin/python` | Run `scripts/setup.sh` (or set `ZION_AGENT_VENV`). |
| PyQt import error | `QT_QPA_PLATFORM=offscreen scripts/run_tests.sh -q` | Recreate the base env with `scripts/setup.sh`; check `pyproject.toml` deps. |
| GUI starts, simulation/rendering fails | Check terminal log / run `scripts/start.sh --smoke-seconds 5`; on Linux `MUJOCO_GL=egl` is set automatically (override with `MUJOCO_GL=glfw`/`osmesa` if needed) | Ensure `mujoco` is installed in `.venv`; on multi-threaded errors keep all rendering through `MuJoCoEngine`'s render thread (never create `mujoco.Renderer` in tools/tests). |
| Config form behaves unexpectedly | Verify `<data_dir>/config.yaml` and `docs/ui.md`; check that combo values are supported and saved inside the intended `data_dir` | Fix the YAML or select a supported value; **Save & apply** persists and rebuilds providers. |

## 3. Robot control / simulation issues

| Symptom | Where to look | Likely cause / action |
|---|---|---|
| `ik_unreachable`, `converged=false`, or `reached=false` | Tool result `error.code`, `message`, `orientation` and residual fields in Agent/Testing/Tools or execution trace | Pose outside workspace, orientation near wrist limits (e.g., exact top-down pitch 180° is often infeasible with ±90° `wrist_flex`), or a straight-line intermediate waypoint is unreachable. Preview IK first; try documented orientation candidates. IK-first tools do not move on a failed plan. |
| `collision_free=false` / collision refusal | Result details + **Environment** view + `check_collision` | Path/configuration intersects scene/fixture; use a hover pose and linear approach, a different camera/observation, or a safer clearance. |
| Motion refuses with `unsafe_motion` | Tool error `code` + safety config | Command exceeds workspace/joint/velocity/acceleration limits or would cross guarded bounds; inspect `config.safety` and current pose. Pre-motion refusals do not move the robot. |
| Grasp closes with no force / drops object | `grasp_object` state/force/opening + `verify_grasp` + effort/contact telemetry | Object not between fingers, grasp point/offset wrong, too-slippery surface or torque from off-centre grasp, or force target below needed grip. Re-localize, use a correct height/axis, bounded adaptive force (`assess_grip_stability`), and confirm with `verify_grasp`. |
| Force `damage`/`overload` flags, unexpected stop | `get_force_telemetry`/`get_effort`, peak force, per-body limits | Contact force exceeded object limit/spike; back off, re-observe, lower force target/step size, avoid pressing through rigid geometry. Hardware: press **Release E-stop** then re-check pose; check CAN/power/driver. |
| Emergency stop state | Top bar/status, `get_robot_capabilities`/state, error code `estop_latched` | Release intentionally from UI after clearing workspace; on hardware the arm may fall when torque is disabled. |
| Physical robot missing/not connected | Robot status in **Environment**/**Live Sim**, `docs/hardware_rebot_b601.md` | Check `motorbridge` in `.venv`, CAN interface/port in config, driver open, power; missing hardware is reported as warning/unavailable, never faked. |

## 4. Perception, VLA, LLM, voice issues

- **Perception provider**: Open **Environment** and read the provider status pill/result
  note. Green = SAM 3.1 backend; amber = explicit fallback/non-SAM colour provider; red =
  unavailable. With no weights/server, SAM 3.1 is unavailable by design; the app does not
  download weights or silently substitute SAM. For local SAM see `docs/models.md`
  (CPU float32 ~110–124 s/prompt at ~3.7 GB peak; remote/subprocess recommended) and use
  `scripts/sam_server.sh`.
- **Object not detected/localized**: Check camera visibility/framing first
  (`get_camera_list`/`get_image`, inspect multiple views); depth cells may merge adjacent
  objects or occlusions. Check `localize_object` result `status`/`tracking`/relaxation
  notes and overlay media. In dataset policies, confirm the target is actually visible
  and not merged with the robot arm; use fresh observations and reference-frame markers.
- **VLA delegated move finished but task unverified**: Expected by design. Any finished
  execution sets `needs_verification=True` and shows **NOT VERIFIED YET**; inspect fresh
  images/state and verify independently. The demonstration backend is labelled
  **NOT SmolVLA**; a real SmolVLA server is optional and separate.
- **LLM "not configured"/unavailable**: The base app works LLM-free. Configure a
  provider only if needed; check provider/base URL/API key environment variable name and
  model availability. Prompt/tool schemas are in `docs/tools.md` and Testing → LLM POV.
  Token/context numbers show **Unavailable** unless the provider reports them.
- **Voice/wake-word/STT**: Optional; enable in Configuration and check model paths/input
  device; missing engines report unavailable without breaking the workspace.
- **Memory pressure / slow model loading**: Check **Usage** budgets and
  `docs/benchmark_results.md`; local AI loading requires resource admission (free RAM +
  reserve) and `allow_low_memory` is an explicit override. Never run parallel model loads
  or inference on a small computer; use the separate `.venv-ai` or remote host.

## 5. Testing/POV, attempts and HUD bundles

- **Live/Testing POV**: Each session stores histories and observations under
  `data/testing/sessions/`, `data/testing/observations/` and related folders. Use
  Testing → **LLM POV** to compare system prompt/messages/tools with what the model
  receives; **Observations / Multimodal** shows actual recorded assets/depth/overlay
  previews (missing data is reported, never fabricated).
- **Per-attempt HUD bundle**: Live Sim/Testing **Record attempt** writes
  `data/testing/attempts/<task_id>/attempt_NN/` containing metadata, trace/context,
  decoded observation assets, scripts/logs and post-attempt independent verification
  under `privileged/` or bundle JSON. Check the HUD MP4 + `verification`/`diagnosis`
  fields. `scripts/tasks/pov_attempt.py` / `scripts/tasks/ethernet_insertion_attempt.py`
  are CLI examples.
- **OpenCode localhost API**: Start with `scripts/testing_api.sh` (binds `127.0.0.1` by
  default; bearer token optional via docs/testing_pov.md). It is inspection/testing only:
  no raw motor/CAN commands or config mutation; source access is path-confined/read-only;
  simulation-only automatic reset is refused for physical hardware.
- **Autonomous evaluation**: `app.testing.evaluate_scenario(...)` / Testing →
  Evaluation reports per-attempt verification, failure diagnosis and honest unavailable
  scenarios; fixes cannot alter scenario criteria/evaluators/tests or weaken safety.

## 6. Rebuilding training data

`scripts/trajectories.py rebuild --tasks <task> --out out` prints why a task was refused:

- `replay rejected`: the recorded actions no longer solve the task. Look at what changed in
  physics, tools or the verifier. Fix that first; record again only if the change was intended.
- `no instance found for prompts` or `closest detection is ... from the target`: SAM 3.1 no longer
  finds the object. Measure other phrases with `scripts/trajectories.py phrases`.
- `SAM 3.1 is required`: the weights are missing. Run `scripts/download_models.py --sam`.

See [datasets.md](datasets.md).

## 7. Resetting state

- `data/` holds the configuration, databases and recordings of the application. Stop the
  application, export what you want to keep, then remove it to start clean.
- `runtime/` and `outputs/` hold generated datasets and checkpoints. They can be rebuilt, except
  checkpoints that were not uploaded.
- `tools/` may hold local helpers such as Blender and is not in Git.
- Never delete `trajectories/` or `library/`.

## 8. Useful diagnostic commands

```bash
scripts/run_tests.sh -q                                  # full test suite (offscreen Qt)
scripts/start.sh --smoke-seconds 5                       # headless GUI/engine startup check
PYTHONPATH=src .venv/bin/python scripts/audit_dataset_v2.py --dataset datasets/grpo_dataset_v2
PYTHONPATH=src .venv/bin/python scripts/assets/validate_task_library.py
PYTHONPATH=src .venv/bin/python scripts/validate_robot_parity.py
scripts/cable_stress_suite.py                             # cable/latch/slip physics evidence
```

When reporting a bug, include: the command/page used, task or scene id, seeds/plan from
`failed_attempts.json` or attempt bundle, the tool error code/message, and the relevant
fresh observation/telemetry or HUD bundle path.
