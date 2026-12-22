# Cameras, Robot POV and SAM 3.1 Perception Preparation

The task scenes are prepared so the future reasoning model sees the world the
same way the production harness does: rendered MuJoCo camera RGB-D frames
through the existing SAM 3.1 provider interface (`perception/manager.py`,
`perception/sam31.py`, `scripts/sam_server.py`).

## Important rules preserved

- **No simulation shortcuts for perception**: never use MuJoCo body names,
  object coordinates, ground-truth masks or precomputed task solutions as
  perception. `ground_truth.json` is `evaluation_only: true` and must only be
  consumed by post-attempt evaluators/diagnosis.
- **SAM 3.1 only via the real provider**: `perception.json` sets `provider:
  "auto"` which chains SAM 3.1 backends only (remote → local subprocess →
  local in-process transformers). It never silently falls back to the colour
  segmenter. If a fallback/mock is ever explicitly selected it must carry its
  "NOT SAM 3.1" label from the existing provider status.
- **No inference was run on the notebook** (`execution.executed_on_notebook:
  false`). Weights are not downloaded automatically.

## Cameras per task scene

Every task scene has 4–5 cameras (names stored in `params.json`,
`scene.json`, `perception.json`, and compiled in `scene.xml`):

- `cam_overhead` — top-down table view;
- `cam_oblique` — 3/4 view;
- `cam_corner_close` — close corner view;
- `cam_room_wide` — optional room overview (when template/camera roles allow);
- `cam_robot_pov` — prepared robot-front POV camera near the table's front
  edge at wrist/hand height, clamped inside room bounds and falling back to
  the oblique position in narrow rooms.

Each `perception.json` entry includes resolution (640×480 default), `fovy_deg`,
pixel intrinsics (`fx`, `fy`, `cx`, `cy`) computed from `fovy` and height,
position and target. The MuJoCo XML camera elements carry exact extrinsics;
the harness can read them via `engine.camera_info` on the dedicated PC.

## Perception config (`perception.json`)

Schema: `library/schemas/perception_config.schema.json`.

- `segmentation.prompts` — natural-language queries from the task spec
  (`perception_prompts`, e.g. "ethernet port", "blue patch cable", "RAM stick");
- `segmentation` flags for masks RLE + world positions + min score;
- `depth` — enabled, metres, source (sim depth buffer / RealSense), range;
- `robot_pov.preferred_camera_order` — robot POV first, then oblique/overhead/
  wrist camera (if a scene is later attached to the ReBot arm);
- `ground_truth` — path + `never_pass_to_model: true`.

## Robot-ready perspective preparation

Task scenes are standalone MJCFs. For robot-mounted evaluation on the
dedicated PC, `zion_agent.assetlib.robot_attach.attach_rebot` attaches the
vendored ReBot B601-RS (with wrist RGB camera) on a pedestal. Existing
robot-ready reference scenes remain under `library/robot_scenes/`. Task-scene
attachment should align the arm base to the worktable front (similar to
`scripts/assets/build_robot_scenes.py`) and be followed by IK/reach/collision
checks — not performed on the notebook. See `dedicated_pc_execution.md`.
