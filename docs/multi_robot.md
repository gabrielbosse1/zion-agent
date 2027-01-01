# Several robots

Zion Agent drives several robots at once (`hardware.max_robots`, 16 by default) through the same
`RobotInterface`, `ToolRegistry` and event/observation pipelines used by the
single-robot harness. This document covers simulation and USB/CAN hardware
paths, state/telemetry contracts and safety rules.

## 1. Canonical model

* `zion_agent.robots.base.RobotInterface` remains the per-arm contract. Each arm
  has an `arm_id` namespace (`main` for single robots; `left`/`right` for dual
  scenes/hardware rosters).
* `zion_agent.robots.system.RobotSystem` coordinates the arms:
  `arm_names`, `resolve(selector)`, `connect_all()`, `disconnect_all()`,
  `get_states()`, `get_force_telemetry()`, `check_inter_robot_collision()`,
  `emergency_stop()`/`release_emergency_stop()` and `camera_bindings()`.
* `HarnessApp` keeps legacy `app.robot` (primary arm) and adds
  `app.robot_system` and `app.robots` (arm_id -> adapter). `select_robot(uri)`
  delegates to `select_robots(...)`. UI/state snapshots expose `robots[]` and
  `robot_system` while preserving the legacy `robot` object.
* Tool calls name an arm with the `robot` argument, which is **required** in the model-facing
  schema of every arm-capable tool. Its enum lists the robot's arms: `main` for a single arm,
  `left`/`right` for a dual-arm scene. A call that leaves it out still runs on the primary arm
  (for internal callers), but recorded demonstrations and the model always state it.
  `ToolRegistry` injects/validates the selector once and
  `ToolContext.require_robot()` resolves it; handlers are unchanged. An unknown
  selector returns structured `unknown_arm` with the available arm names.
* `move_dual_arms` moves two or more arms concurrently after validating target and
  interpolated path configurations for inter-robot collisions; it returns
  per-arm results and never bypasses per-arm safety gates.
* `emergency_stop`, `release_emergency_stop` and `stop_motion` act on every arm
  of the system unless a specific `robot` selector is supplied.

## 2. Simulation (single and dual arm, shared physics)

`MuJoCoEngine` accepts a mount list (`robots=[...]`, 1–2 mounts) plus
`scene_spec`. For dual mounts it composes two namespaced copies of the vendored
robot MJCF (`left__*`, `right__*`) into one MuJoCo world, with shared scene
geometry and one physics step; each arm retains independent joint, actuator,
TCP-site, gripper and contact-geometry mapping. `arm_context(arm_id)` scopes
engine calls; `SimRobot` wraps every engine call for its `arm_id`.

* `engine.arm_names` lists the mounted arms; `engine.get_info()` reports
  `robot_count`, mounts and camera-to-arm map.
* `engine.check_collision()` classifies contacts as environment, self, movable
  objects and **inter-robot** (`inter_robot_collisions`).
* `engine.check_inter_robot_collision(configurations, margin_m)` evaluates
  contacts between different arms and link-to-link clearance; base mounts are
  excluded from clearance distance but included in contact detection.
  Dual simulation scenes require a clearance margin and distinct pedestal
  mounts (validated in task scenes).
* `engine.get_force_telemetry()` returns per-arm applied force, contact force,
  grip strength, joint torques, per-body contact impulses, opening/width,
  overload/slip flags, configured limits and damage state. Contacts against
  the other arm are excluded from object-force accounting.
* `engine.reset()` restores both arms, clears force-monitor damage/friction
  state and resets scene objects.

Simulation URIs:

* Single arm: `sim://rebot_b601_rs/<scene>` (legacy 3 scenes + registered
  single-robot showcase scenes).
* Dual arm: `sim://rebot_b601_rs/<scene>` where the scene spec has `dual=True`
  (default 2 arms), or `sim://rebot_b601_rs/<scene>?robots=2` for a scene that
  declares `max_robots=2`. Query `?robots=1` explicitly requests a single arm.

`SceneSpec` supports `library_scene_id` pointing at generated task scenes;
`MuJoCoEngine` inserts robot(s) at the pedestal mounts stored in the scene's
`params.json`. Registered dual scenes are `dual_hub_usb`, `dual_hub_flash`,
`dual_strip_plug`, `dual_chassis_nvme`, `dual_pcb_snap_lid`, `dual_audio_headphone`,
`dual_handoff_nvme`, `dual_handoff_phone`.

## 3. Real hardware (USB/CAN)

`HardwareConfig.usb_robots` is an explicit roster of `RobotSlotConfig`
records (`arm_id`, `kind`, `port`, `device_id`, `camera_ids`, `calibration`,
`safety`, `limits_deg`, `name`). When the roster is empty the legacy single
`rebot_port` settings are used.

* Selecting `hardware://rebot_b601_rs` builds a `RobotSystem` with all
  configured slots. A roster containing **exactly one explicit slot** is treated
  as a single robot: its canonical id is `hardware://rebot_b601_rs`, the system
  label is the robot's name, `simulation_snapshot()` reports
  `kind="hardware"`, `dual=False`, `robot_count=1`, and cameras bind to the
  single base robot id. A longer roster uses per-arm query ids
  (`hardware://rebot_b601_rs?arm=left&port=can0`, ...) and `multi_hardware`. Query URIs such as
  `hardware://rebot_b601_rs?arm=right&port=can1` selects one slot/port;
  `select_robots([uri_a, uri_b])` composes two independently configured
  adapters. `kind` is `rebot_b601_rs` or
  `lerobot/<type>`, and one roster can mix them: see [lerobot.md](lerobot.md). Every robot must be
  calibrated before its first connection.
* `RobotRegistry.discover(config)` lists configured USB/CAN slots as
  independent descriptors; `discover_usb_devices(extra_paths)` reports
  `/dev/serial/by-id/*`, `/dev/ttyACM*`, `/dev/ttyUSB*` and `/sys/class/net/can*`
  transports without opening drivers.
* **Per-robot calibration/safety:** ReBot configs accept `arm_id`,
  `joint_offsets_deg` (canonical = raw_canonical − offset; send adds offset back;
  default zero matches LeRobot MotorCalibration defaults) and `joint_limits_deg`
  (can only tighten global limits). Simulation and hardware share the exact same
  joint order/limits/scaling/zero-home/calibration fields from
  `robots/rebot_b601_config.py`. Slot
  `safety` can only tighten velocity/gripper velocity/temperature limits
  (clamped to global maxima). Each robot opens its own distinct port/device;
  duplicate or empty ports are rejected.
* **Cameras:** `HardwareConfig.main_camera_ids` and each slot's `camera_ids`
  are bound to the corresponding robot id through
  `CameraManager.bind_camera_robots(...)` and persisted as `CameraOverride`.
  Simulation wrist cameras in dual scenes are named `<arm>_wrist_rgb` (alias
  `<arm>_wrist`) and bound to their arm's robot id.
* **Safety:** each arm's `emergency_stop()` disables torque independently;
  system-level emergency stop applies to every arm. Physical ReBot arms fall
  when torque is removed (unchanged hardware limitation). Hardware has no
  geometric collision model; Cartesian moves stay gated unless explicitly
  disabled by config, and dual hardware has no inter-robot collision model
  (tool reports `supported=False`).

## 4. Force/torque telemetry, compliance and damage

* `RobotState.force_telemetry` is included in state observations; the
  `get_force_telemetry` tool returns per-arm or all-arm telemetry.
* A simulated robot reports the force feedback of its real counterpart (strict
  sim==real, declared per model as `RobotModelSpec.force_feedback`): the B601
  simulation reports `motor_torque` (gripper force estimated from actuator
  torque, no F/T sensor, no hand force) exactly like the hardware adapter, and
  LeRobot-class models report no force (`none`). Only a model whose real robot
  has a force sensor reports the simulated contact sensor (`sim_contact`) and
  runs the contact force skills. True simulated forces stay internal to the
  engine (rewards, verification, damage) and are stripped from observations.
* `zion_agent.sim.force_monitor.ForceMonitor` tracks per-body force/torque
  peaks, overload duration/energy, slip and damage. Limits come from scene XML
  custom numerics (`force_limit_N__<body>`, `force_fragile_N__<body>`,
  `force_torque_limit_Nm__<body>`) generated from
  `zion_agent.assetlib.compliance` (engineering estimates). Task ground truth
  and params include the same limits per body.
* Overload sets `overload=True`; exceeding the break threshold or sustained
  overload sets `damage.damaged=True` with a fault code (`overforce_fracture`,
  `overtorque_fracture`, `overforce_sustained`, `overforce_energy`), records
  an event and reduces that body's simulation friction to 25 % of original
  (via `MuJoCoEngine`), so the policy observes a real physical consequence.
  `reset()` restores friction and clears damage state.

## 5. Failure modes / limits

* Only the same robot model across both arms of one dual simulation world is
  supported (mount model mismatch raises `unsupported_model_mix`).
* Only the real vendored ReBot Arm B601-RS model can be simulated (strict
  sim==real LeRobot configuration parity via `robots/rebot_b601_config.py`);
  removed placeholder and mock entries stay visible as
  unsupported/removed in the selector only. Model/IK limits are the shared
  effective B601-RS limits; dual scenes are built
  with mounts/pedestals validated by analytic reachability (see
  `docs/asset_library/validation.md`), not a
  full IK sweep of every task variation here.
* Physical dual-robot hardware paths (two arms/cameras over USB/CAN, calibration
  offsets, limits) are unit-tested against the documented fake MotorBridge
  controller; no physical dual-arm hardware was available here.

## 6. Genuine cooperative dual-arm policies and verifiers (2026-12-21)

All eight registered dual-arm showcase scenarios now use observation-driven goal
policies and independent post-attempt verifiers instead of touch/hover shortcuts. The
policies operate through the same production tools (`get_image`, `get_depth_map`,
`solve_ik`, `check_collision`, `move_*`, `grasp_object`, `verify_grasp`,
`set_gripper`/`move_ready` and arm selectors) and read only model-facing tool results.

| Scenario | Left arm | Right arm | Independent verifier |
|---|---|---|---|
| `dual_hub_usb` | grasps the hub's offset green stabilizer handle and holds it | picks the marked USB-C cable grip and seats the plug in the observed hub port | seated-plug depth/lateral/axis check + final left-gripper/hub contact + holder drift + safety/valid-call checks |
| `dual_hub_flash` | holds the hub handle | picks the flash drive's rear post, aligns its plug to the observed port and inserts it | seated-plug check + left hold contact/drift + safety/valid calls |
| `dual_strip_plug` | holds the strip's green rear handle | picks the US plug blue grip bead, reorients prongs downward (slot-aligned roll), aligns to the observed outlet frame and inserts vertically | face marker depth/lateral/axis check + left hold contact/drift + safety/valid calls |
| `dual_chassis_nvme` | holds the PCB orange stabilizer post with guarded contact | picks the NVMe cable's inline grip, aligns the plug to the observed NVMe USB-C frame and seats it | cable shell depth/lateral/axis check + left hold contact/drift + safety/valid calls |
| `dual_pcb_snap_lid` | holds the PCB blue post | picks the snap-fit lid, carries it to the observed case frame, aligns the lid and releases it on the case | snap-lid pose/orientation check + left hold contact/drift + safety/valid calls |
| `dual_audio_headphone` | holds the audio interface green rear handle | picks the 3.5 mm plug blue bead, aligns the plug axis to the observed jack frame and inserts | plug collar proximity + plug-axis alignment + left hold contact/drift + safety/valid calls |
| `dual_handoff_phone` | picks the flat phone by its long-axis fiducials, lifts it to a shared handoff pose, then releases and retreats | closes on the opposite long-axis half while left holds, verifies the hold after left releases, rotates the phone to the target roll and places it screen-up on the target mat | handoff trace sequence (left grasp → right grasp → left release → right carry → right release) + phone on target support with screen-up normal and yaw alignment + safety/valid calls |
| `dual_handoff_nvme` | picks the awkwardly rotated NVMe enclosure, rotates it to a clean handoff pose, then releases/retreats | receives the drive, verifies the hold, rotates it label-up with the USB-C port aimed toward the hub, places it on the bench, then picks the marked USB-C cable and seats it in the NVMe port | handoff trace sequence + label-up/upright, port-toward-hub and moved-rotation checks + NVMe port cable seating + safety/valid calls |

Task-specific visual/physical affordances are applied only to these task scenes
(`assetlib/task_affordances.py`): offset stabilizer handles on the hub, strip and PCB;
a rear grasp post on the flash drive; red/green top fiducials on the phone and NVMe;
green fiducials on the Ethernet cable for the single-arm network task; and target
markers on the handoff phone mat and NVMe port. Task staging (`assetlib/task_scenes.py`)
keeps both arms inside the shared workspace and places each object/fixture without
overlap; distractor clutter is disabled for these tightly staged dual/compact tasks.

Shared simulation now drives **all mounted arms and grippers** in every physics step via
the engine's multi-arm PD loop, so an idle partner arm holds its target pose instead of
falling or drifting into the active arm. The handoff phone verifier checks the recorded
tool-call sequence in addition to final physics; the phone mat and NVMe port markers are
perception-visible only, independent of simulator ground truth.

**Honest scope limits:** these policies are deterministic observation-driven experts
(explicit internal depth/colour perception), not an LLM or SAM 3.1 run. The NVMe handoff
task seats the USB-C plug in the NVMe port and verifies that the reoriented drive's port
points toward the hub; the spare rigid-body USB cable's opposite USB-A end is not
physically mated into the hub socket (a rigid single-body cable cannot insert opposite
ends into two facing receptacles with a single gripper). Physical dual-arm hardware,
RealSense cameras and hardware inter-arm collision sensing remain untested.
