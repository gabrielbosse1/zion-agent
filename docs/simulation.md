# Simulation

## 1. Engine choice: MuJoCo 4.2 (why not Isaac Sim / PyBullet)

Isaac Sim is excluded by the 8 GB / CPU-only constraint. Candidates evaluated:

| Candidate | CPython 3.14/3.12 wheel | CPU RGB + depth rendering | Physics for a 7-actuator arm | ReBot model availability | Verdict |
|---|---|---|---|---|---|
| **MuJoCo 4.2** | yes (`py3-none-any` wheel with bundled libs) | yes, offscreen via EGL / GLFW / OSMesa; RGB + metric depth tested here (~30 ms RGB, ~120 ms RGB-D at 320×240 on software GL) | accurate articulated-body dynamics, measured inertias, contacts, equality constraints | upstream Seeed reBot-DevArm MJCF exists and is validated | **chosen** |
| PyBullet 3.2.7 | no wheel for Python 3.14; would need a source build | OpenGL, depth via tiny renderer | adequate | would need URDF conversion/tuning | rejected (build/toolchain risk, older project) |
| Isaac Sim / Gazebo / Webots | – | GPU / heavy / large installs | – | – | rejected on resource grounds |

The harness only depends on `mujoco` inside `sim/engine.py`; the robot interface, cameras and
tools are independent of the engine.

## 2. Robot model

* Source: `Seeed-Projects/reBot-DevArm`, `Rebot_Arm_description/RS/` — URDF + MJCF with
  measured masses/centres of mass/inertias (arm totals 6.5503 kg plus gripper fingers etc.,
  total model mass with gripper ≈ 6.9 kg; scene total ≈ 20 kg with objects).
* Vendored unchanged under `src/zion_agent/sim/assets/rebot_rs/` except
  `mjcf/rs_arm_light.xml`, derived by deleting the visual meshes/materials/geoms of the
  *inactive* wrist-camera variants (D435i, Gemini 2, UVC32). All physics, the arm visuals,
  collision meshes, `wrist_rgb` camera and actuators are identical. Reason: model compile RSS
  dropped from ~1380 MiB to ~1081 MiB (881k → 646k mesh vertices). See
  `rebot_rs/README_ZION_AGENT.md`.
* Joint mapping: canonical joint `i` ↔ MJCF `joint1..joint6` (hinge) and `joint7` (gripper
  slide 0..0.05 m ↔ 0..270 raw degrees ↔ 0..100 %). The real vendor URDF/MJCF/meshes under
  `sim/assets/rebot_rs/` are the only supported simulation model (the previous
  `so101_approx` primitive placeholder was removed). `robots/rebot_b601_config.py` is the
  single source of truth shared with the physical adapter: LeRobot RS joint order, directions
  (`-1`), public/raw limits, MIT gains, CAN IDs/models, zero/home poses and MotorCalibration
  defaults. Effective runtime limits = LeRobot profile limits intersected with the vendored
  URDF/MJCF mechanical envelope (identical for sim and hardware): pan ±145°, lift 0..170°,
  elbow 0..179.91°, wrist_flex −80..89.95°, wrist_yaw ±89.95°, wrist_roll ±90°,
  gripper 0..270°. The engine and physical adapter report the exact same dict, so a pose
  validated in simulation cannot require a joint the hardware rejects (or vice versa).
* Actuators: torque `<motor>`s (ctrlranges ±36 N·m for J1–J3, ±14 N·m J4–J6, ±500 gripper).
  The engine implements a joint-space PD controller with gravity/Coriolis feed-forward from
  `data.qfrc_bias`: `tau = kp·(q*−q) − kd·qd + bias`, clipped to ctrlrange, at every 1 ms
  physics step (mirrors MIT mode on the real motors). Gains: kp = [90, 180, 180, 70, 70, 70],
  kd = [4, 12, 12, 2.2, 1.3, 0.7]; gripper kp 2500, kd 20. Wrist kd values are deliberately
  small because the wrist link inertias are tiny (explicit damping above critical damping
  caused divergence under saturation).
* The arm holds any reached pose against gravity (tested drift < 0.5° over 1 s).
* Gaussian/default poses: **home** = all zeros (folded; TCP 0.302, 0, 0.218 m), **ready** =
  [0, 45, 60, −15, 0, 0]° (TCP 0.344, 0, 0.441 m — matches the vendor figure).

## 3. Scenes (`sim/scenes.py`, `sim/assets/scene_*.xml`)

| Name | URI | Contents |
|---|---|---|
| `pick_place` | `sim://rebot_b601_rs/pick_place` | table, red cube, blue block, yellow cylinder, static open-top green bin |
| `sorting` | `sim://rebot_b601_rs/sorting` | upstream sorting scene: red cube, blue block, yellow cylinder and painted red/blue/yellow zones |
| `connector` | `sim://rebot_b601_rs/connector` | table, server chassis with 4 dark RJ45-style port openings and LED strip, Ethernet-style plug with latch, boot and cable as one free body |

Each scene is now a complete indoor laboratory (walls, ceiling with tile grid and
emissive troffer panels, textured floor/rug, door/window frames, wainscot, wall
outlets + surface conduit/junction boxes, posters/clock/pegboard, shelving,
storage bins/boxes, cabinet, plant and bin) generated consistently from
`scripts/assets/build_app_scenes.py` and the shared
`assetlib/environment.py` / `assetlib/lighting.py` generators.  Task objects
keep their original poses/collision geometry and are dressed as detailed
workbench items; the connector/server scene has genuinely recessed RJ45 jack
geometry (shield frames, cavities, 8 gold contacts, latch notch, LEDs), a
detailed plug/latch/boot/cable and a full network rack lab background.  See
`docs/visual_overhaul.md` and `docs/evidence/visual_overhaul/`.

Objects have distinct colours/materials and reference-motivated geometry so that the same
RGB-D perception pipeline can be evaluated on them. **No object positions, names or labels
are exposed through tools**; scene objects are only defined in the MJCF physics description.

## 4. Rendering

* `mujoco.Renderer` offscreen, CPU/software OpenGL. On Linux the engine sets
  `MUJOCO_GL=egl` before importing mujoco (no window/display needed; override with the env
  var). Two scene cameras: `overhead_rgb` (fixed, top-down at (0.34, 0, 0.82) m, fovy 50°) and
  `wrist_rgb` (mounted on `gripper_end`, fovy 62.82°).
* Scenes use 3-light rigs (shadow-casting key + ceiling fill + bounce), textured albedos
  and readable ambient/headlight values (see `docs/visual_overhaul.md`).
* Render options: geom groups `[1,1,0,0,0,0]` (show default + visual, hide collision proxies,
  hidden camera variants and site markers).
* Depth: `enable_depth_rendering()` → float32 metres along the camera optical axis.
* **All rendering runs on one dedicated engine thread** (`mujoco-render`). EGL/GLFW contexts
  are thread-affine; calling the renderer from a VLA worker thread caused `EGL_BAD_ACCESS`,
  and GLFW occasionally crashed after many context create/use cycles across threads. The
  public `render`/`render_segmentation` methods submit work to that thread; physics remains
  protected by the engine lock. `MUJOCO_GL=egl` eliminated the GLFW segfaults seen on
  XWayland during long test runs.
* Renderer instances are cached per (camera, width, height) and closed in `engine.close()`.
  `render_segmentation` retries once with a fresh renderer if readback returns corrupt IDs
  (observed occasionally on software GL after other render modes) and returns the geom-ID
  channel (H, W) plus an id→body map.
* Resolution/FPS are configurable via the operating-mode presets and camera overrides; the
  default lightweight resolution is 320×240.

## 5. Control and inverse kinematics (`sim/engine.py`, `sim/kinematics.py`)

* `move_to_joints`: minimum-jerk (cosine) interpolation of PD targets over `duration_s` (auto
  duration from max delta / `max_velocity_deg_s`, default 60°/s), simulated faster than real
  time, followed by a 0.15 s settle; returns reached flag and max arm error (gripper stall
  against an object is not an arm failure). Honours cooperative `stop_event`, `estop_event`,
  a wall-clock deadline and `max_steps_per_call`.
* `solve_ik`: damped least-squares (Levenberg-style) IK on the `tcp` site using MuJoCo's
  translational/rotational Jacobians, joint-limit clamping, step clamping, adaptive damping
  and deterministic multi-start seeds (ready, free-orientation and tilted top-down postures).
  Position-only or position + orientation. Does not move the robot and restores simulation
  state. Typical solve 0.4–0.5 ms.
* A perfectly vertical top-down grasp (approach axis along −Z) is only reachable in a small
  region because `wrist_flex` is limited to ±90°; scripted skills therefore try tilted
  orientations (72°, 64°, 80°, 56°, 88°) and fall back to free orientation. `move_to_pose`
  rejects IK failures with `ik_unreachable` (> 1.5 cm residual) without moving the robot.
* `reset_simulation` restores the arm to home, objects to their initial poses and clears the
  e-stop latch/collision state.

## 6. No simulation cheating

* Tools, UI, perception manager and VLA backends only see RGB-D frames, intrinsics, camera
  pose and `RobotInterface` state. They cannot access the engine's body list.
* Ground-truth helpers in `MuJoCoEngine` (`ground_truth_objects`, `render_segmentation`,
  `body_position`, `project_point`, `render` to a lesser extent) are used only by
  `benchmarks/scenarios.py` (for scoring) and by test doubles under `tests/` (for example
  `tests/helpers.GroundTruthSegmentationProvider`, labelled "NOT SAM 3.1"). The application
  package never imports `tests/`.
* The benchmark scenarios were written so that a fallback/non-semantic provider scores 0 %
  recognition and fails manipulation scenarios instead of accidentally "passing".
* Custom objects added to a scene must be visible to the cameras; validate them by running
  `scenario_object_recognition` with the real SAM 3.1 backend.

## 7. Known physics/rendering behaviours

* Wrist joint moves at the folded pose can collide with the table (e.g. `wrist_flex −40°`
  from home is physically blocked) — the controller reports "holding pose near target".
* Overhead RGB-D capture takes ~120 ms at 320×240 on the software rasteriser (RGB only
  ~30 ms); the first render initialises the GL context (~1–2 s).
* MuJoCo emits harmless `GLFWError … EGL` warnings if GLFW was imported before EGL was selected
  (the engine sets EGL before importing mujoco, so normal runs are clean).
