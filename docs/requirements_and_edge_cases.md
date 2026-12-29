# Requirements and edge cases (cameras, depth, missing hardware, new robots)

This document describes what the current Zion Agent harness and three-stage training
pipeline require, and exactly what happens in degraded/edge configurations. It is based
on code inspection plus executed checks on the PC (base `.venv` + MuJoCo, fallback
perception provider, and a real Menagerie no-gripper arm). The regression tests for these
behaviours live in `tests/test_edge_cases.py`.

## 1. What is required today

### Base desktop/UI harness

| Capability | Required packages / hardware | Notes |
|---|---|---|
| Core app / robot state / tools | Python >= 3.11 (3.12 tested), `numpy`, `pillow`, `psutil`, `pydantic`, `PyYAML`, `requests` | No camera, no depth, no LLM required to start and call robot-state/joint/telemetry tools. |
| Desktop UI | `PyQt6` | Optional for headless/training use. |
| Simulation | `mujoco >= 3.1` | Simulation scenes provide robot model + cameras + metric depth renderer automatically. No RealSense or physical 3D camera is needed. |
| Physical ReBot arm | `motorbridge >= 0.6.1`, SocketCAN (`can0`), Linux | Hardware adapter is implemented/unit-tested with a fake controller; **not tested on real hardware** in this repo. |
| Physical cameras | `pyrealsense2 >= 2.55` + an attached RealSense | Optional. Discovery/start never blocks the app; failures are reported per camera. Driver tested with a fake module, **not on a physical RealSense**. |
| Perception | Explicit provider: `fallback` (classical colour, **NOT SAM 3.1**), `mock`, `remote`, `local_transformers`, `local_subprocess`, or `auto` (SAM 3.1 backends only) | `auto` never silently falls back to the colour segmenter. Missing/unavailable provider produces an explicit `unavailable` error. |
| LLM / VLA / voice | Optional providers behind interfaces; heavy AI in `.venv-ai` | Nothing AI is loaded at startup. |

### Three-stage Qwen 3.5 training

| Stage | Requirements | Cameras / depth |
|---|---|---|
| SFT | Rebuilt dataset, PyTorch, Transformers | Images are optional (`data.include_images`) |
| RTPO | SFT preference jsonl, PyTorch, Transformers | Prefix images needed for subtle pairs (`rtpo.include_images=True` by default) |
| GRPO | The same, plus MuJoCo and SAM 3.1 | Simulation cameras and depth |

See [training.md](training.md).

## 2. Camera / “3D camera” terminology

Three different capabilities are often conflated:

1. **RGB camera** — provides `get_image` pixels, segmentation masks/overlays, 2D bboxes and
   pixel centroids.
2. **Depth / RGB-D camera** — adds metric depth (`get_depth_map`) and enables `localize_object`
   to compute 3D camera-frame coordinates, object extent, surface normal, grasp point and
   grasp orientation suggestion.
3. **Calibrated camera (intrinsics + extrinsics)** — needed to convert pixel + depth to
   **world/robot-base** coordinates. Simulation cameras provide intrinsics and extrinsics
   automatically; for a fixed real camera a person sets them once on the Cameras screen
   ([ui.md](ui.md#the-place-of-a-camera)).

In simulation, “no 3D camera” therefore means **depth disabled/missing** (or no camera at
all); the renderer itself always has a metric depth path when enabled.

## 3. Edge-case behaviour matrix

### 3.1 No camera at all

Observed:

- App starts; `CameraManager.list_cameras()` returns `[]`.
- `get_camera_list` returns `{"count": 0, "cameras": [], ...}`.
- `get_image`, `get_depth_map`, `get_camera_intrinsics`, `localize_object` all return a
  structured tool error:
  - code `unknown_camera`
  - message `No cameras are available.`
  - details `{"available": []}`.
- `inspect_multiview` with no enabled cameras returns code `cameras_unavailable`.
- Robot state, joint/Cartesian motion (with valid targets), force/telemetry and task tools
  continue to work; camera-dependent perception/manipulation tasks cannot succeed.

Status: **handled explicitly** (no crash, no fabricated images or coordinates).

### 3.2 Missing named camera

Example: only `overhead`/`wrist` exist, model requests `missing`.

- `get_image`, `get_depth_map`, `get_camera_intrinsics`, `localize_object` return
  `unknown_camera` with the list of available camera ids/aliases.
- `get_camera_list` lists all cameras with `camera_id`, `alias`, `display_name`, `kind`,
  `connected`, `enabled`, `supports_depth`, `depth_enabled`, configured width/height/fps/
  depth and last error.
- `inspect_multiview(cameras=["overhead", "missing"])` does **not** crash: the valid view is
  returned, the missing view has `image_error.code == "unknown_camera"`, and the tool's
  `data.ok` is `false`.
- Camera aliases (`overhead`, `wrist`), raw names (`overhead_rgb`) and ids
  (`sim:<scene>:overhead_rgb`) resolve case-insensitively.

Status: **handled explicitly**.

### 3.3 Disabled camera

A camera override with `enabled=false`:

- `get_camera_list` reports `enabled: false` and `depth_enabled: false`.
- Capture tools return code `disabled` (`Camera <id> is disabled in configuration.`).
- `inspect_multiview` with no explicit list skips disabled cameras; if all are disabled it
  returns `cameras_unavailable`.

Status: **handled explicitly**.

### 3.4 No depth / RGB-only camera / “no 3D camera”

When a camera has no depth hardware, `depth=false` in its override/config, or a frame
returns no depth:

| Tool | Behaviour |
|---|---|
| `get_image` | Works normally; returns RGB JPEG path + intrinsics; `has_depth` is `false`. |
| `get_camera_list` / `get_camera_intrinsics` | Still report hardware `supports_depth`/`depth_supported`, plus effective `depth_enabled=false` and `enabled` state. |
| `get_depth_map` | Structured error code `unsupported`, message explains depth is disabled/unsupported and suggests RGB-only tools or enabling depth. |
| `probe_geometry` | Where the pixel meets the table or `surface_z_m`, marked as an estimate. `unsupported` when the place of the camera is not known. |
| `localize_object`, place of the camera known | Estimated positions, size and grasp point with `position_error_m` ([tools.md](tools.md)). `depth_available=false`. |
| `localize_object`, place not known | 2D instances only. `spatial_note` says that there are no metres in the picture and to move in small steps. |
| `verify_grasp` | Compares the object in two pictures instead of its height. |
| `plan_regrasp` | Works on the estimates. Without a position it returns `position_unknown`. |
| `localize_object` (`compute_spatial=false`) | Same 2D result without attempting a depth capture; avoids the note. |
| `get_tracked_objects` | Works on 2D/previous tracks as available; lost-track recovery hints still returned. |

What an ordinary camera cannot do: measure the height of an object from one view, surface normals, clearance
inside containers, or anything in metres before its place is set. There is **no silent ground-truth coordinate
injection** to compensate. Tasks that need millimetres, such as inserting a connector, need depth.

Status: **handled explicitly**. Tests: `tests/test_colour_only.py`.

### 3.5 Missing camera intrinsics or extrinsics

- `probe_geometry` returns `unsupported` if intrinsics are absent.
- `localize_object` computes 2D output and sets `spatial_available=false` if intrinsics are
  missing (with a `spatial_note`).
- If depth + intrinsics exist but `camera_pose` (extrinsics) is missing, `compute_spatial`
  still returns camera-frame data (`centroid_camera_m`, `grasp_point_camera_m`,
  `median_depth_m`), sets `spatial_available=true` but `world_spatial_available=false`, and
  adds a note that world/base-frame coordinates, extent, normals and grasp poses are
  unavailable.
- Setting the place of the camera on the Cameras screen supplies what is missing, for RealSense too.

Status: **handled explicitly**.

### 3.6 No RealSense driver / no device

- `CameraManager.discover_realsense()` never raises: returns `devices=[]` and a readable
  `error` (`pyrealsense2 is not installed ...` or `No Intel RealSense device detected.`).
- App start and simulation cameras are unaffected.
- Camera setup UI reports per-camera connection errors; failed cameras remain listed with
  `connected=false` and `last_error`.
- USB 2.0 RealSense mode selection picks advertised profiles only; if no colour profile is
  available it raises `unsupported` explicitly.

Status: **handled with graceful degradation**; hardware RealSense capture is untested on a
physical device in this repository.

### 3.7 Perception unavailable / `auto` has no SAM 3.1 backend

- `provider="none"` or `auto` with no reachable SAM 3.1 backend causes
  `localize_object` to return code `unavailable` (e.g. `Segmentation is disabled
  (provider='none').`) with a clear message.
- There is **no silent substitution** with the classical colour segmenter. To use the
  heuristic fallback, select `provider="fallback"` explicitly (it is labelled
  `fallback_colour` / “NOT SAM 3.1”).
- Threshold relaxation (`auto_relax_threshold`) retries once at 0.35 and reports
  `threshold_relaxation`; an empty result includes tracking/recovery hints, not fabricated
  detections.

Status: **handled explicitly**.

### 3.8 New robot model

#### Adding a fixed-base Menagerie arm (current supported path)

1. Add a `MenagerieRobotInfo` entry to `MENAGERIE_ROBOTS` in
   `src/zion_agent/sim/menagerie.py` (model id, repo directory, entry MJCF, label,
   manufacturer, tags, license). If the robot already exists in the pinned Menagerie
   revision, no clone is needed; assets are sparse-fetched and Git-SHA-1 verified.
2. Optionally vendor its directory under `src/zion_agent/sim/assets/menagerie/<repo_dir>`
   with a `.zion_agent_menagerie.json` manifest for offline use, or pre-fetch with
   `scripts/fetch_menagerie_models.py`.
3. The introspector (`sim/robot_introspection.py`) derives arm joints, actuator types,
   limits, gripper/tendon/equality calibration, TCP frame, cameras, home/ready poses and
   IK seeds automatically. No per-robot branch is needed in engine or tools.
4. If the robot has no wrist camera, a deterministic wrist camera is synthesized on the
   end-effector; scene overhead cameras are preserved. If it has no TCP site, a
   standardized `+X approach / ±Y finger` TCP is inserted.
5. If it has no gripper, `gripper_type="none"`, `control_modes` omits `gripper`, action
   dimensions reduce to arm DOF only, and `set_gripper`/`open_gripper`/`close_gripper`/
   `grasp_object` return code `unsupported` (verified with `dynamixel_2r`). `verify_grasp`
   returns `confirmed=false` rather than claiming a grasp.
6. Validate with `tests/test_menagerie_robots.py` (load, limits, IK, state, cameras) and add a robot-specific test for unusual actuators/grippers.

Requirements/limitations for this path: fixed-base manipulator chain with actuated
joints; dual-arm scenes require the same model on both mounts; non-fixed-base humanoids/
quadrupeds/floating bases are **not supported**; the upstream Menagerie `unitree_g1` is
not in the catalog and would need a separate humanoid environment (balance/legs/action
space), not just an XML entry.

#### Unknown / removed robot model

- `get_robot_model("unknown")` raises `KeyError` with available models.
- `set_simulation_robot` returns `invalid_arguments` with the available list.
- Removed placeholders (`so101_approx`, generic LeRobot/mock entries) remain discoverable
  in the registry only to report `unsupported`/removed status; they are never silently
  substituted.

#### New physical robot

Requires a new `RobotInterface` adapter under `robots/` (state/commands/limits/IK/
telemetry/safety), a registry entry in `robots/registry.py`, capability metadata, and
tests using a fake controller mirroring the vendor API. Hardware execution requires a
human spotter; current real hardware is B601-only and untested on physical hardware.

### 3.9 Stage 2/3 training-specific edge cases

- **Stage 2 missing camera/depth:** tool calls return structured errors as normal tool
  results; the rollout continues, tool-validity/reward drops honestly, and the independent
  verifier decides success. No ground truth is injected into model context.
- **GRPO/RL tool perception:** training uses an actual SAM 3.1 provider (`is_sam31=True`);
  fallback/colour or non-SAM doubles are refused unless the explicit test-only escape hatch
  (`allow_test_provider`/`env_factory`/injected env) is used.
- **Stage 3 tool RL and optional action-head RL:** the default Stage 3 is `tool_rl` (PPO
  through the production tool harness with SAM 3.1 and per-turn verifier rewards); its policy
  currently consumes text/tool transcripts without camera pixels. The optional action-head
  `rl` stage trains state-only `RobotAgnosticRLEnv` policies: default observations are
  proprioception/TCP/goal only. `include_camera=True, include_depth=False` adds RGB keys
  only; `include_camera=True, include_depth=True` adds RGB + depth keys; setting
  `include_depth=True` with `include_camera=False` adds neither (depth is tied to camera
  observations). This was verified across all four combinations.
- **Stage 3 action-head new robot / different action dims:** action space auto-sizes to `n_arm +
  has_gripper`; the optional action-head policy uses a max-dim codec and slices bins per environment
  (tested with 7-dim B601 and 8-dim Franka Panda in one eval pass). Robots without a
  gripper can be used for reach tasks; pick/place tasks requiring a gripper will not
  succeed. Unavailable Menagerie assets are reported/skipped explicitly, never silently
  replaced.
- **Stage 1 missing image files:** with `include_images=True` (default) every visible picture
  is loaded and a missing file raises an explicit error, because training without an expected
  picture would teach the model to act without looking. With `include_images=False` samples are
  text-only and unaffected. Missing dataset JSONL/prompts raise explicit pipeline errors.
- **Stage 2 RTPO images:** preference pairs keep only images visible in their prefix
  (`message_index < len(messages)`) and resolve them relative to the SFT dataset folder.
  `rtpo.include_images` defaults to `True` because the subtle state/completion negatives rely on
  the picture; text-only training is only a smoke setting.
- **G1 humanoid:** not integrated; see §3.8. The default Stage-3 `tool_rl` path uses fixed-base
  simulated arms with production tools. The optional action-head `rl` path covers 25 fixed-base
  manipulator models × 7 task/scene combinations = 175 possible environment combinations; its
  default config selects 49 reachable practice combinations (9 tabletop arms × 2 manipulation
  tasks + 8 connector arms + 23 reach arms; `robotstudio_so101` is excluded from connector
  insertion by reachability), runs a seeded 16-env subset and records `unused_train_envs`;
  held-out evaluation uses reach/reach_sorting on `trs_so_arm100` and `dynamixel_2r`.

## 4. What is handled well vs. remaining limitations

Handled well (tested):

- Fail-closed structured errors for missing/disabled cameras, missing depth, missing
  intrinsics, unavailable perception and unknown/removed robots.
- No silent substitution of ground truth, colour fallback for `auto`, or placeholder robots.
- Explicit metadata flags (`supports_depth` vs effective `depth_enabled`,
  `spatial_available` vs `world_spatial_available`, `depth_available`, `spatial_note`).
- Graceful partial failures in multi-view inspection and camera discovery.
- Robot-agnostic fixed-base arm introspection, synthesized wrist cameras, no-gripper
  handling, and arms with different numbers of joints.

Remaining limitations / not claimed:

- Physical RealSense capture and setting the place of a real camera are untested on real hardware.
- No humanoid/floating-base/quadruped support (including Unitree G1).
- No generic UI path for importing an arbitrary local non-Menagerie MJCF without adding a
  catalog/spec entry; new hardware robots require a `RobotInterface` adapter.
- Simulation depth is ideal renderer depth (no sensor noise/dropout model); physical sensor
  degradation beyond missing streams is not simulated.
- The optional action-head `rl` stage does not sweep all 175 possible arm/task combinations; it
  configures 49 reachable practice combinations and runs `num_envs=16` of them per stage. The
  default `tool_rl` stage currently samples its configured tasks/robots, not all 175 pairs.
- Without depth, positions are estimates and marked as such. Without the place of the camera there are none.
