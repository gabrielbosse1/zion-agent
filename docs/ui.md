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
* **Bottom**: the result of the last action, and the memory in use.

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
and **Find objects** marks what SAM 3.1 finds, with their position when the place of the camera is known. Saving a
camera does not disconnect the robots.

| Type | For | Setup |
|---|---|---|
| USB camera (`usb`) | Webcams and capture cards | Found by the search. Set a size, a pixel format such as `MJPG` or a rotation only when needed. For a stereo camera that sends two pictures side by side, set the view to `left` or `right`. |
| Network camera (`stream`) | `rtsp://` and `http://` cameras | Type the address. Put a login as `user:password` in an environment variable and name the variable. |
| RealSense (`realsense`) | Colour and depth | Found by the search. |
| Through LeRobot | Its other camera types | Needs LeRobot: see [lerobot.md](lerobot.md#cameras). |

A USB or network camera opens when somebody looks and closes after 30 seconds without use. It gives no depth,
so positions are estimates: the table shows how far off each can be.

### The place of a camera

A real camera does not know where it stands, so it cannot say where an object is until you tell it. This works
with and without depth. For a camera that does not move, open **Place**, then:

1. Close the gripper and move it to a spot that the camera sees.
2. Click where the fingertips meet, or type the numbers, and choose **Add point**.
3. Repeat at 8 or more spots spread over the table, some of them about 10 cm higher.
4. Choose **Work out the place**. It shows how exact the result is, tested on points it did not use.

For a camera on the arm, the robot needs a model, because the camera moves with the hand:

1. Turn on **This camera is mounted on the arm**.
2. Put a small mark on the table, touch it with the closed fingertips and choose **The fingertips touch the mark**.
3. Move the arm so that the camera sees the mark. Click the mark and choose **Add point**.
4. Repeat from 8 or more places: higher, lower, from other sides and at other angles.
5. Choose **Work out the place**.

A picture taken while the arm moves gives no positions.

Set **Height of the table** in the settings too when the table is not 10 cm above the base of the robot. Repeat
the steps when the camera was moved. Marks that do not agree are refused, and the worst one is named.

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

Runs a policy in one of LeRobot's simulations, or in one on a simulation server
([lerobot_datasets.md](lerobot_datasets.md#benchmarks)). **Longest episode in steps** ends each episode early, to see whether a benchmark runs. The result gives the range in which the true success rate
probably lies, and the videos of the run play in the window.

## Recordings

What Zion Agent recorded itself. **Record an episode** saves camera pictures, robot states and tool calls
until **Stop recording**, or **Stop, the task failed**. **Record video** on the Operate screen saves a video
of an attempt, which plays here with its checked result. **Export all episodes** writes them in LeRobot's
layout; the export has not been tested with LeRobot's loader.

## Activity

* **Plan**: the task and its steps, as the agent sees them. A person can add, order, finish or delete steps.
  A finished step says whether somebody checked it.
* **Log**: every event as a sentence, newest first, with a filter and a search. Choose one to see all of it.
  The table does not move while an event is chosen.
* **What the model remembers**: the summary that replaces older events in a long task.

## Testing

* **Test the model**: the language model tries a task in the simulation, and the state of the simulation
  decides whether it is done. The result lists each check and the first problem.
* **Be the model**: read exactly what a model gets and do its next step by hand: call a tool, call several,
  or answer. **Pictures** shows what it saw, with the objects found and the depth.
* **Training samples**: approve or reject what the tests produced. Only tests that were done can be approved.
* **Test program**: lets a program on this computer use the same functions, see [testing_pov.md](testing_pov.md).

## Console

Runs one tool, or a script that uses the tools, by hand. The tools do what they do for the agent, so they can
move the robot. A script runs in the sandbox.

## System

Memory and processor in use, the tokens of the language model, and which models are loaded. A value that the
service does not report is named as unknown.

## Settings

Every setting, grouped by subject, with its unit, an explanation and, once it is changed, its default.
**Find a setting** searches all groups. A value that is not accepted is marked at its field and nothing is
saved. **Save** writes `<data_dir>/config.yaml` and applies the changes; a group says when its settings are
only used later, such as the next time a robot connects. Developer settings are hidden until
**Show developer settings** is ticked. The screen is built from the descriptions in the configuration, see
[configuration.md](configuration.md).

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
  `tests/test_datasets_view.py`, `tests/test_activity_views.py`, `tests/test_testing_ui.py`,
  `tests/test_source_setup_and_sam_cleanup.py`) drive the window on the offscreen platform.
