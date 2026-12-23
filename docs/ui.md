# Desktop UI (PyQt6)

Launch with `scripts/start.sh` (Linux) / `scripts/start.bat` (Windows) or
`python -m zion_agent`. The application is a single lightweight PyQt6 process (no Electron, no
browser stack, no background services). It starts in ~2 s and stays usable with the
simulation, cameras and fallback segmentation running (~1.2 GiB RSS measured).

## The window

* **Top**: which simulation or how many robots are connected, and **Emergency stop**. The stop is on every screen and works with Ctrl+Shift+Space. It stops every robot,
  its policy and the agent. A real arm can fall when it is pressed, because the motors lose power.
  **Release emergency stop** is a separate button, so pressing the stop twice does not undo it.
* **Left**: the screens.
* **Bottom**: the result of the last action, the memory in use and the performance mode.

The interface follows the light or dark theme of the computer. Set `ui.theme` to `light` or `dark` to
choose one.

## Operate

The main screen.

* **Middle**: the simulation. Drag to turn it, drag with Shift or the right button to move it, scroll to
  zoom. With the keyboard: arrow keys, Shift and arrow keys, plus and minus. No model ever sees this
  picture. With real robots the middle shows a camera.
* **Right**: every connected camera. Select one to see it large, with its depth when it has any. With
  several robots the list can show the cameras of one of them. Only cameras on the screen are read, a few
  at a time, and one that fails is tried less often, so many cameras do not slow the computer down. An
  old picture is shown with its age.
* **Bottom left**: the pictures the agent looked at, with the objects SAM 3.1 found marked on them. A reset
  or a new scene removes them.
* **Bottom right**: each step of the agent and how it went. Select a step to see its picture.
* **Ask box**: write a question or a task and press Enter. **Let the agent move the robot** decides what the
  agent may do. Off, it only gets cameras, perception and robot state, and answers. On, it gets every tool.
  It is on for a simulation and off for a real robot until a person switches it on. **Policy** chooses the
  learned policy that the agent can hand a movement to. **Stop agent** also stops the motion.
* **Record video** saves a video of the attempt with what the agent did.

Rates and sizes of the pictures are in the `ui` part of the configuration.

## Robots

Choose **Simulation** or **Real robots**.

* **Simulation**: choose the robot and the scene, then **Start simulation**.
* **Real robots**: the list says for each arm whether it is connected, ready or not calibrated. **Add robot**
  asks for its type, port and limits, and for its model when the built-in one does not fit. Saving a robot
  connects nothing. A new robot opens on **Calibration**, which leads through the steps. **Connect robots**
  turns the motors on, and stops at the first arm that is not calibrated.
* **Move** sets joints, the gripper and the tool point of the chosen arm. The targets start where the arm is.
  **Check without moving** says whether a pose can be reached. Tilt is 0 upwards, 90 horizontal and 180
  downwards. Turn is 0 forwards and 90 to the left.

Adding, removing or changing a robot disconnects the others, and the window asks first, because an arm
without power falls. The name of a robot cannot change later: its calibration belongs to that name.

## Cameras

**Search for cameras** lists what is connected and not added yet. Choose one, give it a name that says what
it sees, and save it. A simulation brings its own cameras. **Picture** shows the camera live, or its depth,
and **Find objects** marks what SAM 3.1 finds, with distance and position when the camera has depth. Saving a
camera does not disconnect the robots.

## Policies

Choose where policies run, then **Add policy** from the Hugging Face Hub or a folder. **What it does** is what
the language model reads to choose one. **Run** starts the policy by hand and shows its steps and warnings.
A finished policy has not necessarily done its task. See [policies.md](policies.md).

## Datasets

LeRobot datasets on this computer, or found on the Hub. Choose an episode to play its cameras side by side
with the recorded and commanded position of a joint. An episode from the Hub is downloaded only after
**Load episode**. Fewer cameras and a smaller `ui.dataset_width` play more smoothly. **Repeat on the robot**
moves the robot through the recorded motion; with a real robot the window asks first. See
[lerobot_datasets.md](lerobot_datasets.md).

## Benchmarks

Runs a policy in one of LeRobot's simulations. The result gives the range in which the true success rate
probably lies, and the videos of the run play in the window.

## Agent view

* Objective input + **Set objective** (persisted via the TODO manager).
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
learned policies (duration, steps, FPS, RAM check); RealSense support; ReBot arms (command rate,
velocities, fault temperature, disable torque on disconnect); voice (enable, wake word, variants, sensitivity, engines, model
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
* Colours and sizes are in `ui/theme.py`. Surfaces are neutral, because a tinted frame changes how a
  camera picture looks. Colour only carries meaning and never stands alone.
* **Single simulation source of truth:** `HarnessApp.simulation_snapshot()` exposes the one
  active engine/robot/scene/generation plus the active 1–2 arm system (`arms`, `robot_count`,
  `dual`, per-arm ports/cameras). Robot tools, the agent loop, the simulation view,
  camera pictures and the OpenCode viewer API all read
  that same instance/system. Robot/scene switches and `reset_simulation` bump the generation
  and invalidate cached perception overlays/frames; UI workers discard results from an older
  generation. `select_robots` / `RobotSystem` / `get_robot(selector)` / tool `robot=` selector
  use the same names and `hardware.usb_robots` schema as the simulation-realism branch.
* **SAM 3.1 images:** the annotated overlay is composited on the original image and remains
  the only segmentation image shown/attached to the model. Standalone black-and-white mask
  PNGs are not written into attempt bundles, not shown on the main screen and filtered
  from multimodal `llm_images` attachments. Individual mask metadata/RLE stays in JSON for
  inspection; the inspector's `asset/mask` endpoint returns a composited preview, not a B&W
  mask.
* UI tests (`tests/test_ui.py`, `tests/test_operate_view.py`, `tests/test_live_view.py`,
  `tests/test_robots_view.py`, `tests/test_cameras_view.py`, `tests/test_policies_view.py`,
  `tests/test_datasets_view.py`,
  `tests/test_source_setup_and_sam_cleanup.py`) drive the window on the offscreen platform.
