# Simulated robots from MuJoCo Menagerie

This document describes the robot-agnostic simulation layer, the sparse
MuJoCo Menagerie asset source.  It also
records the honest scope/limitations of the implementation.

## 1. MuJoCo Menagerie as a model source (no repository clone)

`src/zion_agent/sim/menagerie.py` treats
[`google-deepmind/mujoco_menagerie`](https://github.com/google-deepmind/mujoco_menagerie)
as a source of robot descriptions without ever running `git clone`:

1. One GitHub API call retrieves the recursive Git tree listing for a pinned
   commit (`DEFAULT_REF` in `menagerie.py`; overridable with `ref=`).
2. Only blobs under the requested robot directory (e.g.
   `franka_emika_panda/`) are downloaded from `raw.githubusercontent.com`.
3. Every blob is verified against its Git SHA-1 from the tree listing.
4. Files are written to a cache keyed by ref (`$ZION_AGENT_MENAGERIE_CACHE`,
   default `~/.cache/zion_agent/menagerie`) with a
   `.zion_agent_menagerie.json` provenance manifest (repo, ref, directory,
   per-file hashes, source URL, retrieval method). Materialization is locked
   per model across worker processes, and a cached directory is accepted only
   when both the manifest files and the MJCF-referenced assets are present;
   Stage-3 RL prefetches Menagerie robots in the parent before spawning
   workers.

A curated catalog of 24 fixed-base Menagerie manipulator arms (+ the vendored B601 = 25 supported models) is registered in
`MENAGERIE_ROBOTS` (Panda, UR5e/UR10e, iiwa 14, Kinova Gen3, xArm7, Lite 6,
SO-101, SO-ARM100, low-cost arm, AgileX Piper, ARX L5, WidowX/ViperX, Z1,
CRX-5iA, Rizon 4/4s, OMY 3M, i2rt YAM, Dynamixel 2R, Google Robot, reBot
DevArm, Sawyer).  Nine representative models are vendored under
`src/zion_agent/sim/assets/menagerie/` for offline use/tests:

`franka_emika_panda`, `universal_robots_ur5e`, `kuka_iiwa_14`,
`kinova_gen3`, `robotstudio_so101`, `trs_so_arm100`, `trossen_wx250s`,
`dynamixel_2r`, `ufactory_lite6`.

Other catalog models are fetched on demand when selected (e.g.
`sim://ufactory_xarm7/pick_place`) or pre-fetched with
`python scripts/fetch_menagerie_models.py --models <id...>` (and
`--vendor-selected` for the offline subset).  Set `ZION_AGENT_MENAGERIE_OFFLINE=1`
to forbid network access; `GITHUB_TOKEN` is optional and only raises API rate
limits (it is never persisted or logged).

## 2. Standardized robot abstraction and introspection

`src/zion_agent/sim/robot_introspection.py` compiles each standalone robot MJCF
with MuJoCo and derives a `RobotModelSpec` automatically — there is no
per-robot Python branch in the engine or the tools:

* **Kinematic chain:** actuated hinge/slide joints on the longest root-to-leaf
  arm chain in kinematic order (works for 2-DOF, 5-DOF, 6-DOF and 7-DOF arms).
* **Actuators:** transmission discovery and control classification:
  position-servo actuators (`ctrl = offset + scale * q_target`), torque motors
  (B601 mass-matrix-aware PD + gravity compensation) or velocity actuators.
  Unnamed actuators (e.g. Lite 6) receive deterministic synthetic names during
  MJCF composition.
* **Joint limits:** from MJCF ranges; continuous/unlimited joints get a safe
  ±180° envelope; the B601 keeps its LeRobot-conservative limits.
* **Gripper/end effector:** detected from joint/actuator names, tendons
  (Panda/xArm7), equality couplings (Piper/Trossen) and finger geometry.
  Closed/open endpoints are calibrated with a short standalone simulation and
  the opening percentage is computed from the driver joint; robots without a
  gripper report `gripper_type="none"` and reject gripper commands honestly.
* **TCP frame standardization:** every robot gets a `tcp` site on its
  end-effector body with **+X = approach** and **+Y = finger opening axis**,
  matching the harness grasp-orientation convention.  Existing sites
  (`attachment_site`, `pinch_site`, `gripperframe`, ...) supply position; the
  orientation/axes are computed from geometry and re-expressed in the body frame.
* **Cameras:** existing wrist cameras are standardized to `wrist_rgb`; if the
  robot has none, a deterministic wrist camera is synthesized on the
  end-effector body looking along the approach axis.  Scene cameras
  (`overhead_rgb`) are preserved; all cameras expose the same
  `camera_info()` intrinsics/extrinsics (OpenGL camera frame) and RGB-D
  `render()` interface.  `arm_mount_pose()`, `world_to_base()` and
  `base_to_world()` provide explicit coordinate transforms.
* **Home/ready poses and IK seeds:** the MJCF `home` keyframe is used when
  present; deterministic multi-start seeds (home/ready/midpoint + seeded random
  samples) feed the existing DLS IK, which uses `mj_jacSite` and the discovered
  arm DOFs.  Unreachable IK targets still refuse without moving the robot.
* **Robot state:** `SimRobot` exposes the model's actual joint names, positions,
  velocities, limits, TCP pose, gripper opening/width, actuator torques and
  contact telemetry through the same `RobotInterface` as the B601.

`src/zion_agent/sim/compose.py` injects any robot MJCF into any existing scene:
nested `<include>` expansion, absolute asset path resolution (`meshdir`,
`texturedir`, `assetdir`), robot `integrator` option propagation, default-class
collision namespacing, asset merging, standardized TCP/camera insertion,
mount composition preserving the robot's root-body transform, generic
parent/child + finger contact excludes, and dual-arm namespacing.  Scene
objects, physics and task definitions are unchanged.

Robot ids use the existing URI scheme with the model id:
`sim://rebot_b601_rs/<scene>` or `sim://<menagerie_model_id>/<scene>`
(e.g. `sim://franka_emika_panda/pick_place`, `?robots=2` for dual mounts).
`RobotRegistry.discover()` lists all models/scenes; `set_simulation_robot`
switches the model inside the current scene.

## 3. Testing status

`tests/test_menagerie_robots.py` covers:

* catalog/manifest provenance and sparse-fetch behavior (mocked network,
  verifying only the requested directory is downloaded, no `.git`),
* registry discovery/construction of Menagerie robots,
* for every vendored model (B601 + 9 Menagerie arms): MJCF load, joint/actuator
  discovery, finite limits, TCP site, gripper capability/commands, camera
  init + RGB-D render, IK position/orientation solve, `SimRobot` state/control
  and reset,
Additional ad-hoc smoke checks fetched non-vendored catalog models
(`ufactory_xarm7`, `fanuc_crx5ia`, `unitree_z1`, `flexiv_rizon4`,
`trossen_vx300s`, `agilex_piper`, `arx_l5`, `i2rt_yam`, `robotis_omy_3m`,
`flexiv_rizon4s`, `seeed_rebot_devarm`, `google_robot`) and verified load, TCP,
IK and gripper control.

## 4. Known limitations

* Supported Menagerie robots are fixed-base **arms** (not quadrupeds,
  humanoids, drones or dexterous hands).  The Google Robot is mounted as a
  fixed-base arm (its tall base makes tabletop tasks impractical without a
  task-specific mount); mobile bases are not simulated.
* Multi-joint/multi-actuator grippers (e.g. Google Robot's separate gripper
  and finger actuators) are controlled with a single scalar opening command;
  calibrated opening may be approximate for unusual multi-actuator layouts.
  Standard parallel-jaw grippers (Panda, xArm7, Piper, Trossen, SO-101,
  SO-ARM100, ARX, i2rt YAM) are calibrated and tested.
* Dual-arm scenes require both mounts to use the same robot model (the
  existing engine constraint); mixed-model dual-arm composition is not
  implemented.
* Non-vendored Menagerie robots require network access to GitHub on first use
  (or pre-fetching); GitHub unauthenticated API rate limits apply to tree
  listing.
* Physical hardware was not used for these checks.
