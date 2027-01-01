# Unified Tool System

All capabilities are exposed as tools registered in `ToolRegistry` (`src/zion_agent/tools/`).
Observation/control/perception tools require a `robot` argument naming the arm
(`main` for a single arm; `left`, `right` for a dual-arm scene; a full robot id is also accepted);
system-wide `stop_motion`/`emergency_stop`/`release_emergency_stop` act on every arm.
The UI tool runner, sandboxed Python, the agent loop and the tests all call the same
`ToolRegistry.execute(name, arguments, context)`.

## Contract

* **Schema**: JSON-Schema subset validated locally (`validate_schema`): `type` (object,
  array, string, integer, number, boolean, null or a list), `properties`, `required`,
  `additionalProperties` (bool or schema), `enum`, `minimum`, `maximum`, `minLength`,
  `maxLength`, `minItems`, `maxItems`, `items`, `oneOf` (used only for documentation in
  `localize_object`). `default` values are applied before validation.
* **Result**: `ToolResult {ok, tool, data, error, duration_ms, started_at, finished_at}`;
  errors are `{code, message, details}`. Unknown tools → `unknown_tool`; bad arguments →
  `invalid_arguments`; unexpected exceptions → `internal_error` (logged, never raised).
* **Events**: `tool.call` (tool, summarised arguments, origin, category) and `tool.result`
  (tool, ok, duration_ms, error, bounded `data_summary`). Raw pixel arrays / masks are never
  placed in events.
* **Categories**: `observation`, `control`, `perception`, `vla`, `task`, `code`, `meta`. The `vla` tools exist
  for a model only while a policy backend is switched on. Otherwise they are missing from its tool list, its
  prompt and its scripts, and a call returns `unknown_tool`. The interface can always use them.
* **Units**: arm joints in degrees (canonical frame); gripper open percent 0..100; metres;
  quaternion `[w, x, y, z]`. In `move_to_joints`/`move_joint` a `gripper` target is an **open
  percent**; `move_to_joints` reports `targets_deg` with raw gripper degrees (percent × 2.7).
* **Motion outcome**: motion tools return `ToolResult.ok=True` when the call was executed;
  the motion itself is reported in `data.ok`, `data.reached`, `data.message`, `data.error`
  (e.g. `ik_unreachable`). Argument/validation errors make `ToolResult.ok=False`.
  This applies to both the simulated robot and the physical B601-RS adapter (which computes
  FK/IK with the pure-NumPy model parsed from the vendored MJCF joint chain).

## Gripper orientation / grasp-angle convention (end-effector tools)

The **approach axis** is the direction the gripper points: from the wrist toward the
fingertips (`+X` of the TCP frame; fingers open along `±Y` of the TCP frame). Every
end-effector tool (`solve_ik`, `move_to_pose`, `move_linear`, `move_relative`) accepts one
of the following orientation specifications (they are mutually exclusive; passing none means
position-only IK for `solve_ik`/`move_to_pose`, and keep-current for `move_linear` /
`move_relative`):

| Argument | Meaning |
|---|---|
| `approach_pitch_deg` | Angle of the approach axis measured from **straight up**: `0` = pointing straight up (+Z), `90` = horizontal (parallel to the table), `135` = **45° below horizontal** (pointing down toward the table at 45°), `180` = straight down into the table (vertical; often collides with table/object and is frequently infeasible because `wrist_flex` is limited to ±90°). |
| `approach_yaw_deg` | Horizontal lean direction used with the pitch: `0` = +X (forward), `90` = +Y (left), `180` = −X (back), `-90` = −Y (right). Vector = `(sin p·cos y, sin p·sin y, cos p)`. |
| `roll_deg` | Spin about the approach axis. `0` keeps the fingers opening horizontally, symmetric to the lean direction. |
| `approach_direction` | Explicit world-frame vector `[x, y, z]` the gripper points along, e.g. `[0, 0, -1]` straight down or `[0.707, 0, -0.707]` 45° down-forward. Converted to pitch/yaw with roll 0. |
| `quaternion` | Full TCP orientation `[w, x, y, z]` (any roll). |
| `euler_rpy_deg` | `[roll, pitch, yaw]` degrees, world frame, `R = Rz(yaw)·Ry(pitch)·Rx(roll)`. |
| `keep_orientation` | Keep the current TCP orientation (for `move_linear`/`move_relative` this is also the default). For `move_relative`, `droll_deg/dpitch_deg/dyaw_deg` rotate the current orientation: `R_target = Rz(dyaw)·Ry(dpitch)·Rx(droll)·R_current` (world-frame deltas applied at the start of the move). |

Every tool result includes an `orientation` object with the resolved `mode`,
`quaternion_wxyz`, world `approach_direction_world`, `approach_pitch_deg`,
`approach_yaw_deg`, `roll_deg` and a short convention reminder, so the model can check what
it actually asked for. `solve_ik` additionally returns `robot_moved: false`.

Typical use by a reasoning agent:

```python
# 1. Can I grasp this at 45 degrees below horizontal from the front? (no motion)
ik = solve_ik(x=0.27, y=-0.22, z=0.12, approach_pitch_deg=135, approach_yaw_deg=0)
# 2. If not converged, try a steeper/shallower pitch or a different yaw, e.g. 150 deg
# 3. Execute: approach above, then straight down along the tilted axis
move_to_pose(x=0.27, y=-0.22, z=0.24, approach_pitch_deg=135)
move_linear(x=0.27, y=-0.22, z=0.12, approach_pitch_deg=135)
close_gripper()
move_linear(x=0.27, y=-0.22, z=0.26, approach_pitch_deg=135)  # lift, keeping orientation
```

## What a tool may tell

A simulation knows more than a robot. Tools return only what a real setup can measure, so that a policy
does not learn from something it will not have:

- Slip, damage and the force limit of an object are not returned. The interface, rewards and verifiers read
  them from the engine (`get_force_telemetry`, `force_record`).
- `RobotInterface.get_measured_telemetry` is what tools show of forces and torques.
- Depth and the place of a camera are there only if that camera has them. `CameraVariation`
  (`cameras/sim.py`) takes them away, moves the camera or makes its reported place wrong, for tests and training.
- `sim2real.py` removes such fields again before a model sees a result.

Tools that take no `camera` use `overhead`, or another enabled camera where there is none with that name.
Time limits count on the clock of the robot (`clock_s`): simulated time in a simulation, real time on an arm.

## Tools (88)

A model gets 86 of them. `reset_simulation` and `set_simulation_robot` belong to the interface and the
tests: a model or script that calls them gets `unknown_tool`.

### Observation (19 tools) — read-only except saving observation files
| Tool | Key inputs | Returns |
|---|---|---|
| `get_robot_status` | – | robot id/name/kind, connected, e-stop, health, info, joint limits |
| `get_robot_state` | required `robot` | joints (deg), velocities, gripper %, TCP pose, e-stop, sim time, `effort` summary, `force_telemetry` |
| `get_effort` | – | gripper force/effort feedback: `force_source` (`sim_contact` / `motor_torque` / `none`), `contact_force_n`, left/right forces, torque, opening %, jaw width `width_m`, TCP pose |
| `inspect_multiview` | `cameras?`, `prompts?`, width/height/quality/max_views?, `auto_relax_threshold?` | capture up to 4 camera views and optional localisations/overlays in one call |
| `assess_grip_stability` | `regrasp?`, `slip_seen?`, `max_force_n?`, `min_force_n?`, `proposed_increment_n?` | slip/force-margin diagnosis and bounded recommended action (`increase_grip`/`hold`/`back_off`/`release_and_regrasp`/`no_force_feedback`) |
| `get_joint_positions` | – | joint positions + gripper % |
| `get_tcp_pose` | – | position, quaternion, Euler RPY |
| `get_camera_list` | – | cameras with aliases, association, resolution, depth support, intrinsics, RealSense discovery |
| `get_camera_intrinsics` | `camera` | intrinsics + camera pose (extrinsics) |
| `get_image` | `camera`, `width`, `height`, `format` (jpeg_file/jpeg_base64/png_base64), `quality` | saved JPEG path, dims, frame id; optional base64; `llm_images` attachment for vision models |
| `get_depth_map` | `camera`, `width`, `height`, `format` (stats/npy_file/png_base64) | stats, depth resolution, `.npy` path, intrinsics, camera pose, alignment metadata; optional colourised PNG (derived preview) |
| `get_environment_state` | – | robot, robots[], robot_system, cameras, perception, VLA, tasks, recording, memory, mode |
| `get_force_telemetry` | `all_arms?` | what the robot measures: grip force, joint torques, opening, `overload` where the torque limit is known |

Additional observation / geometry tools:

| Tool | Key inputs | Returns |
|---|---|---|
| `get_end_effector_config` | – | script-scoped active effective TCP config, frame conventions and robot default end effector (fails `not_in_script` outside a script) |
| `get_robot_capabilities` | – | live robot self-description: joints/limits, arm DOF, end effector + jaw curve, control modes, workspace, safety, force source, collision-model support, approximation notes |
| `get_workspace` | `samples?`, `include_collision_check?` | declared workspace, joint limits, FK-sampled TCP reach envelope, safety limits |
| `check_collision` | optional `joint_positions_deg` or pose (`x`,`y`,`z` + orientation args) | fixed obstacles + self collision, without naming obstacles or loose objects, active tool geometry results; `supported=false` when no collision model exists (never a fake "safe") |
| `get_tracked_objects` | – | persistent `track_id` tracks across `localize_object` calls (position, seen count, velocity, short history) |
| `check_inter_robot_collision` | `configurations?`, `margin_m?` | dual-arm inter-robot contacts, collision_free, minimum link clearance, checked configurations; single-arm returns supported=false |

Robot capabilities are also included in `get_robot_status` and `get_environment_state`.

### Direct control (28 tools)
| Tool | Key inputs | Notes |
|---|---|---|
| `move_to_joints` | `positions` (object deg / gripper %), `duration_s?`, `max_velocity_deg_s?`, `timeout_s?` | smooth joint move, unlisted joints hold, clip to limits |
| `move_joint` | `joint`, `position`, duration/timeout | single joint |
| `solve_ik` | `x`, `y`, `z`, orientation args, `seed_joint_positions?`, `max_iterations?`, `position_tolerance_m?`, `rotation_tolerance_rad?`, `orientation_weight?`, `try_restarts?` | DLS IK **without moving**; returns joint solution, residuals, iteration count, resolved orientation. Sim: MuJoCo Jacobian IK; hardware adapter: pure-NumPy kinematics; test-double mock: `unsupported` |
| `move_to_pose` | `x`, `y`, `z`, orientation args, `keep_orientation?`, `duration_s?`, `timeout_s?`, IK tolerances | IK + joint move in one call; `data.error.code = ik_unreachable` (no motion) when infeasible |
| `move_linear` | `x`, `y`, `z`, orientation args (default keep current), `duration_s?`, `timeout_s?`, `max_step_m?`, IK tolerances | straight-line TCP path: position linear, orientation slerp, IK at every ≤ `max_step_m` waypoint (≤ 80), planned fully before moving; returns `waypoints`, `path_length_m`, final TCP errors |
| `move_relative` | `dx`, `dy`, `dz`, `droll_deg?`, `dpitch_deg?`, `dyaw_deg?`, `keep_orientation?` (default true), duration/timeout | relative TCP offset; keeps orientation unless deltas given; refuses below table safety height; IK tolerance scales down for small guarded steps (min 0.5 mm) |
| `rotate_tcp` | `angle_deg`, `axis?` (`approach`/`tcp_x..z`/`world_x..z`), duration/timeout | in-place wrist/tool reorientation with the same IK/collision/safety preflight |
| `servo_contact_move` | `direction`, `max_distance_m?`, `target_force_n?`, `max_force_n?`, `step_m?`, `step_duration_s?`, `timeout_s?` | guarded incremental linear contact motion towards a surface; stops at target force/max distance. The force is what pushes against the motion (`force_basis`); the squeeze on a held object is `grip_force_n`. It backs off one step on spike/overload; with no force feedback (`none`) it steps by position (`force_basis='none'`) and stops when a step is not reached |
| `plan_regrasp` | `object_prompt`, `camera?`, `second_camera?`, `surface_z_m?`, `max_candidates?`, `slip_detected?`, `current_force_n?`, `max_force_n?` | re-localises and ranks regrasp orientations/points with IK/collision checks + bounded force plan; never moves the robot |
| `plan_trajectory` | `joint_positions_deg?` or Cartesian pose + orientation args, `max_step_deg?`, `max_velocity_deg_s?`, `max_acceleration_deg_s2?`, `check_collisions?` | validates joint limits/margin/travel, timing, collision along waypoints (incl. script tool geometry); no motion |
| `move_trajectory` | `joint_positions_deg?` / `waypoints?` / Cartesian pose, same limits | validates then executes a joint trajectory; refuses `unsafe_motion` before moving |
| `set_simulation_robot` | `robot_model` | interface only, unknown to models and scripts: verify/select the supported real robot model in the current scene (currently only `rebot_b601_rs`; removed `so101_approx` is refused), rebuilds/resets when switching |
| `configure_end_effector` | `tcp_offset_m?`, `tcp_rotation_rpy_deg?`, `tool_geometry?`, `ik_options?`, `constraints?`, `name?`, `replace_all?` | **script-scoped only**: temporarily adjust effective TCP/tool geometry/IK/motion constraints for the running Code-as-Policy script |
| `reset_end_effector_config` | – | **script-scoped only**: restore robot defaults for the running script |
| `set_gripper` | `open_percent` 0..100 | |
| `open_gripper`, `close_gripper` | `duration_s?` | predefined safe actions |
| `move_home`, `move_ready` | `duration_s?` | predefined safe poses (home = zeros; ready = [0,45,60,-15,0,0] deg on the reBot); robots without such poses refuse with `unsupported` |
| `stop_motion` | – | cooperative stop, hold pose |
| `emergency_stop` | – | latches e-stop; simulation holds, hardware disables torque (arm falls) |
| `release_emergency_stop` | – | clears latch, does not move; a model can only release its own stop (`release_needs_person`) |
| `wait_until` | `joint`/metric, `operator`, `value`, `timeout_s`, `poll_s` | metrics: joints, `gripper_open_percent`, `tcp_x_m/y_m/z_m`, `gripper_force_n`, `gripper_width_m` |
| `grasp_object` | `expected_width_m?`, `target_force_n?` (4 N), `open_first?`, `open_percent?`, `step_percent?`, `fine_step_percent?`, `step_duration_s?`, `min_open_percent?`, `timeout_s?` | closes in steps reading force feedback after each step; stops at `target_force_n`; reports `state` (`force_reached`/`closed`/`timeout`), `final_opening_percent`, `final_width_m`, `prediction`, `width_error_m`, `prediction_matches`, `samples`; `confirmed` is always false until `verify_grasp` |
| `verify_grasp` | `object_prompt?`, `camera?` (`overhead`), `lift_m?` (0.02), `min_force_n?`, `min_opening_percent?`, `lift_duration_s?`, `timeout_s?` | looks before confirming: force + opening evidence, and with `object_prompt` localises the object, lifts the TCP, localises again and checks it rose with the gripper; returns `confirmed`, `basis`, `force_ok`, `visual`, `lift` |
| `grip_by_sight` | `object_prompt`, `camera?`, `firmness?` (`soft`/`normal`/`firm`), `lift_m?` (0.06), `attempts?` (2), `surface_z_m?` | picks up an object with the fixed and wrist cameras there are, with or without depth ([below](#gripping-by-sight)); returns `held` (true/false/null), `state`, `stopped_by`, `grip_force_n`, `width_m`, `vision_model` |
| `reset_simulation` | – | interface only, unknown to models and scripts (home pose, objects reset, clears e-stop and force-damage state) |
| `move_dual_arms` | `targets` (`{arm: joint_degrees}`), `duration_s?`, `timeout_s?`, `check_inter_robot_collision?` | concurrent dual-arm move after inter-robot path collision validation; returns per-arm results |

#### Gripping by sight

`grip_by_sight` couples SAM 3.1, the vision model (the configured language model, when it reads images) and the
gripper motor. Each does what it is fast enough for:

| Step | Who | How |
|---|---|---|
| Which object | SAM 3.1, and the vision model when several match | outlines and numbers. The arm steps aside first when it may hide the object |
| How far to move | the pictures | see the cameras below. Each camera is learned once and corrected with every look |
| Which way to turn | SAM 3.1 | the fingers close on the narrow side of the outline |
| When to stop closing | the motor | the fingers fall behind the command by 2 % of their travel. Position readings are enough; a force is used when there is one |
| Watching while it closes | SAM 3.1 and the vision model | asked about the newest close-up, again and again. "Touching" slows the fingers down, "missed" twice in a row ends the attempt |
| Did it work | SAM 3.1, then the vision model | the hand lifts and moves sideways, and the object has to move along in the picture |

The motion never waits for a model. For a gripper that reports no position, "touching" is what stops it, and
without a vision model it closes completely.

The motor decides because it notices contact at once. In simulation, for three objects closed on at 10, 25 and
50 mm/s, it stopped at 2.5 to 4.9 N. Perfect outlines with an answer after 0.1 s gave 1 to 9 N, after 0.3 s 3 to 20 N,
and after 1 s 10 to more than 45 N.

It uses every enabled camera of the robot that helps, or only `camera`. It finds out by itself which ones stand still
and which ones move with the hand:

| Camera | How it steers |
|---|---|
| Fixed, colour only | the fingers move a little, and two pictures show where the hand is. Three short moves show how the picture changes per centimetre |
| Fixed, with depth and a known place | the object, its size and its height are measured. The fingers in the picture correct a small error of the camera's place. Without depth in the picture it falls back to colour |
| On the wrist, colour only | four or more looks from places around the object show how the camera is mounted, its focal length and where the object is, all at once (`perception/wrist_eye.py`). It need not see the fingers |
| On the wrist, with depth | the same with a distance per look, which also shows the height of the object |
| Fixed and wrist | the fixed camera brings the hand over the object, and the wrist camera leads the last centimetres when it is sure to 6 mm. If one loses the object, the other goes on. If they disagree by more than 4.5 cm, the fixed one leads |

With only a wrist camera that does not see the object, the hand looks around first. `cameras` in the result names the
cameras that were used, and `notes` says why one was left out.

Without depth, the height comes from the table (`perception.table_height_m` or `surface_z_m`). With depth, the fingers
go down to 3 cm below the top of the object, so it may stand on something or be tall. On a real arm,
moves of the tool point need `safety.require_collision_model_for_cartesian: false`, as for `move_linear`.

### Force skills (8 tools)
One call covers a whole phase of contact. A loop at 100 Hz regulates the force, gives way sideways and stops by
itself, so the model chooses only what to touch, the direction and how hard. Directions are `[x, y, z]` in the base
frame, forces are newtons. All of them return `ok`, `result` (one word), `next_step` (one sentence), `moved_m`,
`side_moved_m`, `turned_deg`, `push_n`, `side_force_n`, `torque_nm`, `peak_force_n` and `tcp_position_m`.

| Tool | Key inputs | Notes |
|---|---|---|
| `plug_in` | `direction`, `distance_m`, `push_n?`, `search_radius_m?` (0.005) | puts a held part into its opening: straight, then a spiral search when blocked, then a push with a small wiggle; `steps` lists what it did |
| `search_hole` | `direction`, `radius_m?`, `press_n?`, `max_distance_m?` | presses lightly and spirals until the part drops in |
| `insert_part` | `direction`, `distance_m`, `push_n?` | the push alone, for a part that is already in line |
| `press_part` | `direction`, `force_n?` (5), `max_distance_m?`, `hold_s?` | button, latch, clip or lid; ends at the force or at a click |
| `pull_part` | `direction`, `distance_m`, `force_n?` (8) | plug, handle or drawer; follows sideways |
| `pull_test` | `direction`, `force_n?` (3) | tugs on a part that should have locked. A loose part comes out by about 2 mm |
| `turn_part` | `axis`, `angle_deg`, `max_torque_nm?`, `point?`, `press_n?` | knob, valve, key or screwdriver, up to a torque |
| `slide_contact` | `move`, `normal`, `press_n?`, `speed_m_s?` | wipes or feels along a surface with a constant push |

* `push_n` is 0.3 times the grip force when it is left out. More than 0.6 times is refused with `grip_too_weak`,
  because the part would slide in the fingers.
* `safety.max_contact_force_n` is the ceiling for every skill (`force_too_high`).
* They need the force on the hand (`supports_force_skills` in the capabilities). Without it they fail with
  `force_unavailable`. Today only the simulated arm has it.
* `ok` says how the motion ended, not that the task is done. Look afterwards.

The loop is `robots/contact_skills.py`. It knows nothing about MuJoCo: a robot takes part by implementing
`ContactArm`, as `sim/contact_arm.py` does.

### Perception (4 tools)
| Tool | Key inputs | Notes |
|---|---|---|
| `localize_object` | `camera`, `prompts` (string or list), `box_threshold?`, `mask_threshold?`, `max_masks?`, `compute_spatial?`, `save_overlay?`, `include_masks?`, `timeout_s?`, `second_camera?`, `surface_z_m?` | main SAM 3.1 entry point; returns provider/model/backend, instances (label, score, bbox, area, centroid, RLE mask, spatial: median/mean depth, centroid camera + world, 3-D bbox, extent, grasp point, `principal_axis_world_xy`, `yaw_deg`, `footprint_m`; `pose` + `grasp_suggestion` with predicted `expected_width_m`, world grasp point, candidate `approach_pitch_deg`/`approach_yaw_deg`), overlay/source image paths, and `llm_images` (annotated overlay attached to the model conversation) |
| `probe_geometry` | `camera`, `u`, `v`, `radius_px?`, `surface_z_m?` | deprojected world point, local surface normal/tilt/planarity/extent, depth uncertainty for a pixel window; without depth, where the pixel meets a level surface |
| `get_perception_status` | – | provider status + last result metadata |
| `get_segmentation_overlay` | – | path of last overlay/source + `llm_images` attachment |

Positions need the place of the camera: a simulation knows it, and a person sets it for a fixed real
camera ([ui.md](ui.md#the-place-of-a-camera)). With depth they are measured. Without depth they are
estimates, marked `estimated: true`:

| `method` | How | Height of the object |
|---|---|---|
| `one_view_on_surface` | The object stands on a level surface: the table (`perception.table_height_m`) or `surface_z_m` | Not known. The grasp point is low, at most 2 cm above the surface. |
| `two_views` | `second_camera` sees the same object from another side, at least about 35 degrees apart | Measured to 2 cm or better. A coarser measurement counts only when it shows that the object is not on that surface; otherwise the estimate from one view stays |

The same estimates fill in for objects on which a depth map has a hole, such as shiny ones.

`position_error_m` and `width_error_m` say how far off an estimate can be. An estimate from one view is wrong
for an object that is not on that surface, such as one in the gripper. `verify_grasp` therefore compares where
the object is in the picture before and after the lift; when the camera sees too little of the lift, such as
from straight above, `visual_ok` is null and the note asks for another camera or a larger `lift_m`.

With real local SAM 3.1 weights (float32 CPU) the tool returned the expected four
`pick_place` instances with scores 0.50–0.90 and world centroids matching ground truth to a
few millimetres (docs/models.md §2).

**Annotated overlay for the model.** `render_overlay` draws tinted instance masks, boxes,
a `#index label score` badge above each box, a centroid crosshair with its pixel
coordinates `(cx,cy)`, and a faint 8×8 pixel coordinate grid with tick labels. Tool results
that produce images include `llm_images: [{path, kind, caption}]`; the agent loop reads
those files, base64-encodes them and attaches them as an extra user message *after* the tool
messages whenever the configured provider declares `capabilities.vision` (the
OpenAI-compatible, Anthropic and mock providers do). A vision model can therefore see the
masked, labelled, gridded image and write policies that refer to `#id` and `(x, y)` pixels.

### WAM/VLA delegation (6 tools)
The tools follow the Agentic GR00T 2 naming (the module/package remains `zion_agent.vla`).
| Tool | Key inputs | Notes |
|---|---|---|
| `wam_status` | `execution_id?` | without id: backend status + recent executions; with id: that execution record |
| `wam_act` | `task`, `timeout_s?`, `max_steps?`, `wait?`, `cameras?`, `policy?` | starts async; returns execution record with `verification_notice` |
| `wam_wait` | `execution_id`, `timeout_s?` | blocks until finished or wait timeout |
| `stop_wam` | `execution_id?` | cooperative cancellation (current execution when id omitted) |
| `wam_list_executions` | `limit?` | newest first |
| `replay_episode` | `dataset`, `episode`, `arm?`, `units?`, `speed?` | repeats a recorded motion; objects are not put back |

`state == "succeeded"` means *the backend finished*; `needs_verification` is always `true`
until the caller verifies the environment with fresh observations.

### Task / TODO (14 tools)
`todo_set_objective`, `todo_get_objective`, `todo_add`, `todo_update`, `todo_start`,
`todo_complete` (`verified`, `verification_note`, `force`), `todo_verify`, `todo_fail`,
`todo_record_failure`, `todo_reopen`, `todo_delete` (`recursive`), `todo_reorder`
(`before_id` XOR `after_id`), `todo_get`, `todo_list`. Mutations emit `todo.<action>` events.

### Code & meta (9 tools)
| Tool | Notes |
|---|---|
| `execute_python` | `code`, `timeout_s?` — runs in the sandbox (see below); not callable from inside the sandbox |
| `save_script` | `name`, `code`, `folder?` (`general`), `description?`, `tags?`, `overwrite?` — validates and saves a policy script under `data/scripts/<folder>/<name>.py`; overwriting keeps omitted description/tags and bumps `version` |
| `list_scripts`, `get_script` | inspect folders/scripts (metadata) and fetch a script's full source |
| `run_script` | `name`, `folder?`, `timeout_s?` — executes a saved script in the same sandbox with the same tool bridge |
| `delete_script` | `name`, `folder?` |
| `list_tools` | optional `category` |
| `get_tool_schema` | `name` |
| `wait` | `seconds` 0..30 |

### Force-aware grasping workflow (predict → close with force → look → confirm)

1. `localize_object` returns `grasp_suggestion.expected_width_m` (predicted clear jaw gap
   from the visible footprint) and `expected_open_percent`.
2. `grasp_object(expected_width_m=..., target_force_n=...)` closes the gripper in
   `step_percent` steps, reads force feedback after each step, switches to
   `fine_step_percent` after first contact and stops as soon as `contact_force_n >=
   target_force_n`. It reports the measured opening/width, the prediction error
   (`width_error_m`, `prediction_matches` within ±8 mm) and up to 20 samples. It never sets
   `confirmed=true`.
3. `verify_grasp(object_prompt=..., lift_m=...)` lifts the TCP slightly, localises the
   object before and after and combines force, opening and visual evidence into
   `confirmed`. Only a confirmed `verify_grasp` (or fresh equivalent evidence) counts as a
   firm grip.

Force sources are always labelled, and a simulated robot reports the force feedback of its
real counterpart (strict sim==real, per `RobotModelSpec.force_feedback`): B601 simulation and
physical B601-RS → `motor_torque` (estimate from gripper actuator torque, no F/T sensor, no
hand force); LeRobot-class and other force-less robots → `none`; only a model whose real robot
has a force sensor → `sim_contact` (normal contact forces summed over both fingers against
non-robot geoms) with the contact force skills enabled. With `none`, `grasp_object` closes to
4 mm less than `expected_width_m` and reports `closed_to_width`; without that argument it
refuses with `force_unavailable`. With `motor_torque` it closes in steps until the
torque-estimated force (above its free-motion baseline) reaches the target. Clear jaw gap follows `0.100 m × opening_fraction` (0–100 mm; measured from
the simulation finger geometry).

### Code-as-policy scripts and `ask_model`

The reasoning model can persist policies with `save_script` into organized folders
(`grasping/`, `sorting/`, `folding/`, `cables/`, …). Every script is statically validated
with the sandbox AST rules; it lives as plain Python in `data/scripts/<folder>/<name>.py`
with metadata indexed in `data/scripts/index.json`. `run_script` executes it through the
same child-process sandbox and tool bridge as `execute_python`.

Inside any sandboxed policy, `ask_model(question, schema=None, context=None)` sends a
question to the configured reasoning LLM and returns its **JSON** answer. `schema` is a
JSON-Schema subset (plain dict) the answer must satisfy; without a schema the answer must
be a JSON object. The host calls the provider with `response_format` json_schema for that
schema, retries once on invalid JSON, and records a `python.ask_model` event (question,
schema keys, answer, provider/model). Typical uses:
`ask_model("Is this grip firm? Reply JSON.", schema={"type":"object","properties":{"firm":{"type":"boolean"},"reason":{"type":"string"}},"required":["firm","reason"],"additionalProperties":false}, context={"contact_force_n": ..., "opening_percent": ..., "verify": ...})`
or asking which port to plug into with a schema returning `{"port_id": ..., "confidence": ...}`.
The call counts against the sandbox timeout, requires a configured LLM, and raises
`RuntimeError` inside the code on provider failure; no answer is ever fabricated.

### Script-scoped end-effector / IK configuration

Generated policies can temporarily adapt the tool tip, mounting rotation, tool collision
geometry, IK tuning and motion constraints **for one script execution only**:

```python
cfg = configure_end_effector(
    name="scoop",
    tcp_offset_m=[0.09, 0.0, -0.01],  # metres in the DEFAULT TCP frame (+X approach, +/-Y fingers)
    tcp_rotation_rpy_deg=[0.0, 0.0, 90.0],  # Rz(yaw)*Ry(pitch)*Rx(roll) relative to the default TCP
    tool_geometry=[
        {
            "type": "box",
            "size_m": [0.03, 0.018, 0.06],
            "center_m": [0.06, 0.0, 0.0],
            "orientation_rpy_deg": [0, 0, 0],
            "name": "scoop",
        }
    ],
    ik_options={"position_tolerance_m": 0.002, "max_iterations": 250},
    constraints={"max_velocity_deg_s": 30.0, "min_limit_margin_deg": 2.0},
)
current = get_end_effector_config()  # inspect effective config + frames
reset_end_effector_config()  # optional immediate restore
```

While active, pose tools (`get_tcp_pose`, `solve_ik`, `move_to_pose`, `move_linear`,
`move_relative`, `plan_trajectory`, `move_trajectory`, `check_collision`) interpret poses in
the **effective TCP frame** `T_base_eff = T_base_default @ T_offset` and convert them to
the robot's default/flange TCP before IK/motion; results report both frames. Tool
primitives are attached to the effective TCP frame and placed into the simulation's
collision model (spare hidden geoms; requires a robot with a geometric collision model)
so `check_collision`, IK ranking, `plan_trajectory` and all motion tools check the
modified tool geometry too. Primitives: `box` (size_m = half extents `[hx,hy,hz]`),
`sphere` (`[radius]`), `cylinder`/`capsule` (`[radius, half_height]`); max 8; bounds
0.5 m. `constraints` may only tighten robot/global safety limits (loosening is rejected
with `unsafe_configuration`); IK limits, collision checks, workspace/table limits and
e-stop are never bypassed.

**Isolation / lifecycle.** Each `execute_python` / `run_script` execution creates a fresh
`ScriptConfigContext` in the parent process (never stored on the robot, app or globals) and
attaches it to the `ToolContext` of every tool call made by that script. Closing the
sandbox (normal completion, exception, timeout, cancellation via `cancel_event`, or worker
crash) invalidates the context; any late tool call from a timed-out child fails with
`script_terminated`. Every new script starts from the robot's default configuration, and
concurrent or nested executions have independent contexts. Calling the configuration
tools outside a script returns `not_in_script`. Switching the robot mid-script invalidates
the context (`robot_changed`).

## Python execution sandbox

`execute_python` (and the Console screen, and `HarnessApp.run_python`) runs code in
`sandbox_worker.py` as a **separate interpreter process** (`python -I -u`).

1. **Static AST validation** before spawning: no imports except `math, cmath, statistics,
   json, itertools, functools, collections, random, re, time, decimal, fractions`; no names in
   the forbidden set (`eval, exec, compile, open, input, globals, locals, vars, getattr,
   setattr, delattr, type, super, __import__`, …); no attribute starting with `_`; no
   frame/introspection attributes; no `global`/`nonlocal`; string constants that look like
   `__class__` escape attempts are rejected.
2. **Restricted builtins** in the worker (whitelisted builtins, safe `print`, custom
   `__import__` limited to the same whitelist).
3. **OS limits** (POSIX): `RLIMIT_AS` = `python_memory_mb`, `RLIMIT_CPU` = timeout + 2 s.
4. **Hard wall-clock timeout** enforced by the parent; the child is killed when exceeded.
   Time spent inside tool calls counts: each tool call is executed on a helper thread with
   the remaining deadline.
5. **Tool bridge**: every sandbox-exposed tool is injected as a Python function with the same
   name (positional arguments map onto schema property order; `call_tool(name, **kwargs)`
   also works). Calls go to the parent as JSON lines on stdout; the parent executes them via
   `ToolRegistry.execute` with `origin="python"`, logs the same events, and returns the
   `ToolResult` JSON over stdin. Failures raise `RuntimeError` inside the code.
6. **`ask_model` bridge**: code can call `ask_model(question, schema=None, context=None)`
   to ask the configured reasoning LLM for a structured JSON answer (see above). The child
   sends an `ask_model` request over the protocol; the parent runs the handler on a helper
   thread bounded by the remaining sandbox deadline (capped at 120 s), and replies with the
   parsed answer or a structured error; `model_queries` records bounded question/answer
   excerpts in the sandbox result.
7. **Result**: the trailing expression value is returned as `result` (JSON-safe);
   `result_repr` and captured stdout (truncated to `python_max_output_chars`) are returned
   together with error type/message/traceback, duration, `timed_out`, `tool_calls`,
   `model_queries`, and full inspection traces: `execution_environment` (allowed imports,
   exposed tools, limits), `tool_exchanges` (complete name/arguments/raw result/duration/
   config/robot-state per intermediate tool call), `script_config_history`,
   `robot_state_before` / `robot_state_after` (see `docs/testing_pov.md` §3).
8. The parent emits `python.executed` (code excerpt, ok, duration, tool calls, error);
   `run_script` adds the `script` reference and emits `script.saved` / `script.deleted` on
   library mutations.

Security boundary: this is a restricted runtime for generated robotics code, not a defence
against a hostile local user running native code; the child runs with the same OS user but
has no file/network/process APIs exposed and cannot reach the robot except through validated
tools.
