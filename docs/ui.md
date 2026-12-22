# Desktop UI (PyQt6)

Launch with `scripts/start.sh` (Linux) / `scripts/start.bat` (Windows) or
`python -m zion_agent`. The application is a single lightweight PyQt6 process (no Electron, no
browser stack, no background services). It starts in ~2 s and stays usable with the
simulation, cameras and fallback segmentation running (~1.2 GiB RSS measured).

Screenshots: `docs/screenshots/{agent,environment,usage,configuration,data}.png`, plus
integrated main-UI setup states `main_ui_setup_open.png`,
`main_ui_setup_open_usb_two_robots.png`, `main_ui_setup_open_scrolled.png`,
`main_ui_setup_collapsed.png` and the updated `source_setup_*.png` captures.

## Embedded Source Setup panel (non-blocking)

The main workspace is **always visible** — there is no blocking/modal setup gate or full-page
wizard. **Source Setup** is a collapsible panel docked on the right side of the main window
alongside the live workspace, so the live viewport/observer/robot feeds remain visible while
configuring. It offers exactly two paths:

* **Simulation** – no camera/arm setup; **Open simulation** keeps the single shared MuJoCo
  simulation instance (re-using the running engine if the same scene is already active). A
  compact scene selector lists only supported available simulation scenes (real vendored ReBot
  Arm B601-RS model).
* **Connected Robot (USB)** – configure **1 or 2 real ReBot B601-RS robots** with a **Count**
  selector (`1 robot` / `2 robots`). The Robots table holds each robot's distinct **Robot ID
  (arm)**, display name, **port / CAN interface** (e.g. `can0`, `can1`,
  `/dev/serial/by-id/...`) and optional device ID. The Cameras table assigns every camera row
  (custom **Name**, **Camera ID**, optional serial, depth) to one robot via its **Robot**
  column. **Save Setup** validates unique robot IDs/ports, unique camera names/IDs and valid
  robot assignments, persists the roster in the shared `hardware.usb_robots`
  (`RobotSlotConfig`) schema plus `source_setup.usb_cameras` and `cameras.overrides` (with
  per-camera `robot_id`), and applies cameras through the camera manager. Missing
  hardware/driver/CAN is reported as a warning and never blocks the workspace. Removed
  generic LeRobot/placeholder robot kinds are rejected explicitly.

The panel header has a **Collapse setup** button and the top-bar **Source setup** toggle
shows/hides it; the workspace stack stays active either way. The top bar also keeps the
compact source status pill.

## Top bar (workspace)

* **Objective pill** – current persisted objective (set in the Agent view).
* **Source status pill** – `Simulation · <scene>` or `Connected Robot (USB)` with connection
  state; tooltip shows robot, scene, simulation generation and cameras.
* **Source setup** – toggles the embedded non-blocking setup panel open/collapsed.
* **Mode** – `lightweight` / `normal` / `remote`; applies presets and saves the config.
* **Memory pill** – process RSS (full detail in the Usage view).
* **Recording pill** – `● REC <episode id>` while an episode is recording.

## Agent view

* Objective input + **Set objective** (persisted via the TODO manager).
* **Optional agent loop bar** – LLM status pill ("LLM: not configured — Stage 1 requires no
  LLM" or "LLM connected: provider · model"), max-iterations spin box, **Run agent loop on
  objective** (enabled only when a provider reports available), live status line and the
  final answer + tool-call summary. The loop runs on a worker thread; the objective, TODO
  plan, execution trace and context panels update live through the normal events. Nothing is
  fabricated when no provider is configured.
* **TODO plan** – tree of persistent tasks (status, verification, id, failures) with buttons
  Add (optionally as subtask of the selection), Start, Complete (asks whether the outcome was
  *verified with fresh evidence*; otherwise completes as *unverified*), Fail, Reopen, Verify,
  move up/down, Delete (recursive). Changes persist immediately in SQLite and survive restart.
* **Execution trace** – chronological event log (tool calls with arguments, results, errors,
  robot commands, perception results, VLA lifecycle, TODO transitions, Python runs, context
  compactions) with colour coding and a filter (All / Tool calls / Robot / VLA / Perception /
  TODO / Python / Errors). Bounded to the last 600 lines in the widget.
* **Tools tab** – dropdown of all registered tools grouped by category, description, side
  effects, JSON arguments prefilled from the schema, **Run tool**, formatted result. Long
  calls run on worker threads.
* **Python tab** – sandboxed code editor with template, timeout spin box, **Run code**,
  output showing stdout, JSON result, error/traceback, duration and tool calls made.
* **Context tab** – heuristic token estimate, recent/compacted event counts, buttons
  **Compact now** / Refresh, and the deterministic Markdown context summary (objective,
  current/completed/remaining tasks, observations, environment, tool outputs, failures,
  decisions, history digest, recent events).

## Environment view

* **Camera** – camera selector (alias · kind · resolution), view mode (RGB / Depth /
  Segmentation overlay), live preview (workers capture at the UI preview width/fps; bounded
  one in-flight request; results from an older simulation generation or camera are discarded
  and the frame clears on scene switch/reset), Capture, **Capture to dataset** (stores the
  frame in the active episode), camera id/render-time info. The "Segmentation overlay" view
  only uses a composited overlay from the current simulation/camera; otherwise it shows live
  RGB with a prompt to run Segment.
* **SAM 3.1 segmentation** – provider status pill (green only for a SAM 3.1 backend; amber
  with "Fallback / non-SAM provider active" for the colour fallback; red when unavailable),
  comma-separated prompts, box/mask thresholds, max masks, **Segment** (async), result status
  (provider, model id, count, latency, note), results table (label, score, bbox, median depth,
  centroid in camera frame and world frame, id) and the saved overlay shown in the preview
  when "Segmentation overlay" is selected.
* **Robot control** (scrollable) – **Robot arm** selector when 2 robots are active (each
  arm's state/controls target that arm via the production tool `robot` selector; emergency
  stop/release apply to all arms), robot name/system/port/connection/health/transport info,
  e-stop warning on hardware, live TCP position and gripper opening, joint sliders
  (per-joint limits from the active robot, current values synced with **Sync sliders**),
  gripper slider, duration, **Apply joint targets**, preset buttons (Home, Ready, Open
  gripper, Close gripper, Reset sim), large **EMERGENCY STOP** + **Release e-stop**, status
  line with the last motion result.
* **End-effector control** (same panel) – TCP x/y/z and duration; orientation selector:
  *Grasp pitch* (pitch 0–180° measured from straight up: 0° up · 90° horizontal · 135° = 45°
  below horizontal · 180° straight down, yaw −180…180° with 0° = +X forward, 90° = +Y left,
  −90° = −Y right, roll about the approach axis, with an on-screen legend), *Keep current
  orientation*, *Free (position only)*, *Custom quaternion [w,x,y,z]*, *Custom Euler RPY*;
  buttons **Preview IK (no motion)** (shows converged/not converged, residuals, iteration
  count, resolved approach direction and joint solution), **Move TCP (IK)** and **Move
  linear** (straight-line path, orientation slerp). The last result line shows whether the
  motion reached the target, TCP error, waypoint count and grasp pitch/yaw/direction.
* **VLA delegation** – backend status pill ("SmolVLA" vs "demonstration (NOT SmolVLA)" vs
  unavailable), task instruction (default "pick up the red cube and place it in the green
  bin"), timeout, **Execute**, **Cancel**, live state/progress pill, execution record. When
  an execution finishes with `needs_verification`, the notice reads *"NOT VERIFIED YET — …
  verify the objective before completing the task."*

## Usage view

* Live process RSS / peak / baseline, system RAM available/total and used %, process/system
  CPU %, threads/open files, events published/stored, progress bars, mode/robot/session.
* Memory budgets table (simulation, camera pipeline, perception, VLA, UI) with budget vs
  documented model estimate vs live status, warning when a loaded model exceeds its budget.
* Reasoning LLM panel: status pill ("No LLM connected (Stage 1 does not require one)"),
  provider/model/status, input/output/total tokens (or **Unavailable** when not reported),
  context window capacity, context utilisation bar (reported or estimated), heuristic
  context estimate, calls/failures, session duration.
* AI model status for segmentation (provider, model, backend kind, SAM 3.1 or NOT SAM 3.1,
  availability, loaded, last latency, reason), VLA and voice.

## Configuration view

A scrollable form covering: operating mode; LLM provider (none / openai_compatible /
anthropic / mock, model, base URL, API key *environment variable* name, context window,
temperature, max tokens, timeout); SAM 3.1 provider (auto / remote / local_subprocess /
local_transformers / fallback / none), remote URL, timeout, local model dir, dtype,
required free RAM, allow low-memory override, thresholds, max masks, status + Load/Unload;
SmolVLA backend (demonstration / remote / local / none), URL, checkpoint, device, duration,
steps, FPS, RAM check, Load/Unload; cameras (RealSense enable, camera list, alias,
associated robot, enabled, depth, width/height/FPS overrides, Apply, Discover RealSense);
hardware (CAN interface, command rate, velocities, fault temperature, disable torque on
disconnect, safety warning); voice (enable, wake word, variants, sensitivity, engines, model
paths, STT model, language, input device); execution limits, memory budgets, recording and
context compaction settings, simulation solver/gravity options. **Save & apply** writes
`<data_dir>/config.yaml` and applies changes live (rebuilds providers as needed).

## Data view

* Dataset episodes table (id, objective, status, start time, duration, events, frames,
  verified) with objective field, **Start recording**, **Stop recording (completed)**,
  **Stop (failed)**, Refresh, Delete selected, **Export all** (LeRobot-style + derived
  datasets; shows counts and the "not validated against the LeRobot loader" note).
* Structured execution log browser: query SQLite events by kind prefix, payload text and
  limit; table (seq, time, kind, source, summary) + full JSON detail pane.

## Implementation notes

* `TaskRunner` (ui/widgets.py) executes every potentially slow call on a daemon thread and
  delivers results to UI-thread callbacks through queued Qt signals; harness events are
  marshalled the same way (`_EventBridge`).
* * Visual style: dark OpenCode-inspired palette defined in `ui/theme.py` (readable contrast,
  consistent 4/6/8/10/12 spacing rhythm, dedicated caption bands in the Observer canvas so
  text never overlays image pixels, scrollable long forms/tables).
* **Single simulation source of truth:** `HarnessApp.simulation_snapshot()` exposes the one
  active engine/robot/scene/generation plus the active 1–2 arm system (`arms`, `robot_count`,
  `dual`, per-arm ports/cameras). Robot tools, the agent loop, Observer tab (free camera),
  Robot POV feeds, Environment preview, Live Sim gallery and the OpenCode viewer API all read
  that same instance/system. Robot/scene switches and `reset_simulation` bump the generation
  and invalidate cached perception overlays/frames; UI workers discard results from an older
  generation. `select_robots` / `RobotSystem` / `get_robot(selector)` / tool `robot=` selector
  use the same names and `hardware.usb_robots` schema as the simulation-realism branch.
* **SAM 3.1 images:** the annotated overlay is composited on the original image and remains
  the only segmentation image shown/attached to the model. Standalone black-and-white mask
  PNGs are not written into attempt bundles, not shown in the Live Sim gallery and filtered
  from multimodal `llm_images` attachments. Individual mask metadata/RLE stays in JSON for
  inspection; the inspector's `asset/mask` endpoint returns a composited preview, not a B&W
  mask. Live Sim's gallery tab is **Images & overlays** and shows only current-generation RGB
  and composited overlays.
* Live Sim works for 1–2 physical USB robots even without a MuJoCo observer: it shows a
  clear "no simulation observer (physical robots)" placeholder, disables sim-only controls,
  and keeps Robot POV camera feeds (with per-robot camera labels) live.
* Screenshots covering the integrated main UI with setup open, USB 2-robot/scrolled panel,
  setup collapsed, all tabs for simulation and 2-robot USB states, and scrolled states live
  in `docs/screenshots/`.
* UI tests (`tests/test_ui.py`, `tests/test_live_view.py`,
  `tests/test_source_setup_and_sam_cleanup.py`) drive the window on the offscreen platform.
