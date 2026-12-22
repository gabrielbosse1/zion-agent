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
| Stage 1 SFT | `torch`, `transformers >= 5.27,<6`, `accelerate`, `datasets`, `huggingface_hub`, `peft`/`bitsandbytes` only if selected; `Qwen/Qwen3.5-0.8B` (~1.75 GB BF16) or tiny smoke model | Dataset images are optional (`include_images=False` by default). Missing image files are skipped; text-only samples still train. |
| Stage 2 GRPO | Stage-1 requirements + MuJoCo; production tool environment | Uses **simulation** cameras/depth through the production `ToolTaskEnvironment`; no physical camera required. Perception defaults to explicit `fallback` in the smoke/test tool env; `auto` needs a SAM 3.1 backend. Missing camera/depth tool calls become normal failed tool results (no crash, no ground-truth injection). |
| Stage 3 general RL | Stage-1 requirements + MuJoCo + Menagerie assets (vendored or sparse-fetched on demand) | **Default observations are proprioceptive/TCP only** (`include_camera=False`, `include_depth=False`). Cameras/depth are optional RL observation flags; no physical camera is required. |

Hardware measured for the verified PC smoke: AMD Radeon RX 6600M 8 GB VRAM (ROCm 6.4),
15 GB RAM, `torch 2.9.1+rocm`, `transformers 5.27.1`; full notebook smoke config ran in
218.4 s with real `Qwen/Qwen3.5-0.8B` weights. Full production training was not run.

## 2. Camera / “3D camera” terminology

Three different capabilities are often conflated:

1. **RGB camera** — provides `get_image` pixels, segmentation masks/overlays, 2D bboxes and
   pixel centroids.
2. **Depth / RGB-D camera** — adds metric depth (`get_depth_map`) and enables `localize_object`
   to compute 3D camera-frame coordinates, object extent, surface normal, grasp point and
   grasp orientation suggestion (`probe_geometry` also requires depth).
3. **Calibrated camera (intrinsics + extrinsics)** — needed to convert pixel + depth to
   **world/robot-base** coordinates. Simulation cameras provide intrinsics and extrinsics
   automatically; physical RealSense currently provides colour/depth streams but **no
   camera-to-robot extrinsics calibration**, so physical-camera spatial output is
   camera-frame only until extrinsics are added.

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
| `probe_geometry` | Structured error code `unsupported` (requires a depth frame). |
| `localize_object` (`compute_spatial=true`, default) | **Still succeeds with RGB segmentation** if the perception provider works. Returns 2D instances (label, score, bbox, centroid, RLE mask, overlay); `depth_available=false`, `spatial_available=false`, `world_spatial_available=false`, `spatial`/`pose`/`grasp_suggestion` absent, and a `spatial_note` explaining that only 2D output is available. |
| `localize_object` (`compute_spatial=false`) | Same 2D result without attempting a depth capture; avoids the note. |
| `get_tracked_objects` | Works on 2D/previous tracks as available; lost-track recovery hints still returned. |

What still works without depth: RGB viewing, 2D segmentation/overlay, robot state/TCP/
joint control/IK/collision tools, force telemetry, and any task whose target coordinates
come from robot state or external planning.

What is blocked: metric 3D object positions, object extent/surface normal, grasp point/
width prediction from vision, world-frame localization and vision-only pick/insert tasks.
There is **no silent ground-truth coordinate injection** to compensate; the agent must
enable a depth-capable camera or fail/report inability.

Status: **handled explicitly** (structured error + 2D degradation with explicit flags/note).

### 3.5 Missing camera intrinsics or extrinsics

- `probe_geometry` returns `unsupported` if intrinsics are absent.
- `localize_object` computes 2D output and sets `spatial_available=false` if intrinsics are
  missing (with a `spatial_note`).
- If depth + intrinsics exist but `camera_pose` (extrinsics) is missing, `compute_spatial`
  still returns camera-frame data (`centroid_camera_m`, `grasp_point_camera_m`,
  `median_depth_m`), sets `spatial_available=true` but `world_spatial_available=false`, and
  adds a note that world/base-frame coordinates, extent, normals and grasp poses are
  unavailable.
- Physical RealSense currently lacks extrinsic calibration; expect this camera-frame-only
  behaviour on real hardware until extrinsics are provided.

Status: **handled explicitly**; physical extrinsics calibration remains a documented
limitation (`docs/limitations.md`).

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
   IK seeds automatically. No per-robot branch is needed in engine/tools/RL.
4. If the robot has no wrist camera, a deterministic wrist camera is synthesized on the
   end-effector; scene overhead cameras are preserved. If it has no TCP site, a
   standardized `+X approach / ±Y finger` TCP is inserted.
5. If it has no gripper, `gripper_type="none"`, `control_modes` omits `gripper`, action
   dimensions reduce to arm DOF only, and `set_gripper`/`open_gripper`/`close_gripper`/
   `grasp_object` return code `unsupported` (verified with `dynamixel_2r`). `verify_grasp`
   returns `confirmed=false` rather than claiming a grasp.
6. Validate with `tests/test_menagerie_rl.py` (load, limits, IK, state, cameras, RL
   contracts) and add a robot-specific test for unusual actuators/grippers.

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
- **Stage 2 perception:** `ToolTaskEnvironment` defaults to explicit `fallback`; choosing
  `auto` without SAM 3.1 produces explicit tool errors.
- **Stage 3 no cameras/depth:** default `RobotAgnosticRLEnv` observations are
  proprioception/TCP/goal only. `include_camera=True, include_depth=False` adds RGB keys
  only; `include_camera=True, include_depth=True` adds RGB + depth keys; setting
  `include_depth=True` with `include_camera=False` adds neither (depth is tied to camera
  observations). This was verified across all four combinations.
- **Stage 3 new robot / different action dims:** action space auto-sizes to `n_arm +
  has_gripper`; the Stage-3 policy uses a max-dim codec and slices bins per environment
  (tested with 7-dim B601 and 8-dim Franka Panda in one eval pass). Robots without a
  gripper can be used for reach tasks; pick/place tasks requiring a gripper will not
  succeed. Unavailable Menagerie assets are reported/skipped explicitly, never silently
  replaced.
- **Stage 1 missing image files:** image collection skips missing files; with
  `include_images=False` (default) samples are text-only and unaffected. Missing dataset
  JSONL/prompts raise explicit pipeline errors.
- **G1 humanoid:** not integrated; see §3.8. Stage 3 currently covers fixed-base
  manipulator arms only (25 models × 7 tasks = 175 environment combinations), with the
  notebook default intentionally using B601 for training and B601/Franka for evaluation.

## 4. What is handled well vs. remaining limitations

Handled well (tested):

- Fail-closed structured errors for missing/disabled cameras, missing depth, missing
  intrinsics, unavailable perception and unknown/removed robots.
- No silent substitution of ground truth, colour fallback for `auto`, or placeholder robots.
- Explicit metadata flags (`supports_depth` vs effective `depth_enabled`,
  `spatial_available` vs `world_spatial_available`, `depth_available`, `spatial_note`).
- Graceful partial failures in multi-view inspection and camera discovery.
- Robot-agnostic fixed-base arm introspection, synthesized wrist cameras, no-gripper
  handling, heterogeneous action dimensions, and optional camera/depth RL observations.

Remaining limitations / not claimed:

- Physical RealSense capture and RealSense extrinsics calibration are untested/unimplemented
  on real hardware; physical spatial output is camera-frame only.
- No humanoid/floating-base/quadruped support (including Unitree G1).
- No generic UI path for importing an arbitrary local non-Menagerie MJCF without adding a
  catalog/spec entry; new hardware robots require a `RobotInterface` adapter.
- Simulation depth is ideal renderer depth (no sensor noise/dropout model); physical sensor
  degradation beyond missing streams is not simulated.
- Stage 3 default config does not automatically sweep all 175 arm/task combinations.
- No silent recovery from missing depth: 3D/grasp tasks require a depth-capable camera or
  external coordinates; the harness reports the limitation instead of inventing values.
