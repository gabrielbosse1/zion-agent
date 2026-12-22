# Dedicated-PC Execution Guide (Expanded Task Library)

Everything in `library/task_sources`, `library/tasks`, `library/task_scenes`,
`library/schemas` and `library/manifests` was generated/structurally validated
on the 8 GB notebook **without executing simulations or AI models**. Run the
following on the high-memory/GPU dedicated PC.

## 0. Environment check

```bash
scripts/setup.sh
# verify GPU/EGL renderer (should not be llvmpipe/software)
MUJOCO_GL=egl .venv/bin/python scripts/assets/verify_visual_preset.py
```

Do not run heavy steps on the notebook; see `configs/library_dedicated.yaml`
for rendering/simulation/validation settings.

## 1. Reproduce the lightweight library

```bash
.venv/bin/python scripts/assets/generate_expanded_assets.py
.venv/bin/python scripts/assets/generate_task_library.py
.venv/bin/python scripts/assets/validate_task_library.py
```

Confirm zero task source errors and for the current library
`tasks_ok == tasks_total == 371`, `task_scenes_ok == task_scenes_total == 1049`
(including 10 dual-robot tasks / 24 dual scenes), with analytic reachability,
dual-arm base/workspace and force-limit metadata checks passing. Run the
registered-scene IK / inter-robot collision / force-monitor smoke suite:

```bash
MUJOCO_GL=egl .venv/bin/python scripts/assets/validate_simulation_suite.py
```

For final visual verification of the registered harness scenes with robots
placed (single-robot blue / dual-robot orange contact sheet + close-ups):

```bash
MUJOCO_GL=egl .venv/bin/python scripts/assets/render_simulation_suite.py
```

On the notebook these render only the 25 registered scenes; use the dedicated
PC profile/render preset for higher resolution and `--preset high_quality`.

## 2. Full physics validation of task scenes (later)

Settle/contact validation must be added on top of the compile-only validator:

- load each `library/task_scenes/<scene_id>/scene.xml`, `mj_forward`, step
  ~2500–5000 steps (5–10 s at 2 ms) and check contacts/penetrations, resting
  poses, no object falling through table/fixture and no exploded dynamics;
- reject/tune primitive assets with unstable polylines/thin colliders; check
  fixture/object contact at the tabletop gap (`+0.0008 m`);
- verify grasp reachability/IK/collision with the ReBot B601-RS controller on
  representative tasks (especially small/thin objects, cables, connectors,
  narrow-partition tasks, fixtures on the back of the bench) and dual-arm
  inter-robot clearance for the 10 dual tasks;
- exercise force-limit/damage telemetry on the real physics contacts
  (`force_limit_N__*` custom numerics; current limits are engineering estimates);
- record results honestly and only then promote statuses from
  `structurally_validated_compile_only` to dedicated-PC statuses.

Batch carefully (one GPU/heavy process at a time, bounded workers, memory
guard from profile).

## 3. Attach robot & evaluate robot POV

For selected task scenes (e.g. simple grasping, connector insertion, sorting,
electrical switch tasks), build robot-mounted variants similar to
`scripts/assets/build_robot_scenes.py`:

- position the arm base/pedestal in front of the table with realistic
  workspace height (table top ≈ 0.10 m above base or reachable configuration),
- attach the vendored ReBot with
  `zion_agent.assetlib.robot_attach.attach_rebot(xml, elevation_m=...)`
  (provides `wrist_rgb`; task scenes already provide `cam_robot_pov` and
  library cameras),
- verify IK/reach/collision to task objects; do not assume reachability from
  the static layout alone.

Then run the harness's production model-facing path (`POVSession` /
`model_interface`) and the testing/POV evaluation subsystem with a real model
and the SAME `ToolRegistry.execute` path.

## 4. Perception (SAM 3.1) testing

Prepared configs: `library/task_scenes/*/perception.json` (`provider: auto`,
SAM 3.1 backends only; prompts from task specs). Start the optional server on
the GPU machine (`scripts/sam_server.sh` or use remote provider), render RGB-D
frames through `MuJoCoEngine` (dedicated render thread), and run
`localize_object` / perception manager; compare masks/world positions with
`ground_truth.json` **only in evaluation code**.

Record per-scene/per-camera recall, IoU, depth/position error, provider
backend_kind/model_id/is_sam31 and latencies in docs/evidence. Never present
the colour fallback as SAM 3.1 or pass ground truth to the model.

## 5. Renders and visual review

Use `scripts/assets/render_previews.py`-style rendering (or dedicated render
script) with `balanced`/`high_quality`/`dedicated_pc` presets on
representative scenes per template/domain (all scenes later). Review geometry
artifacts, port visibility, text/labels, lighting, camera framing, occlusion
and table/fixture overlap. Record honest findings; primitive assets are expected
to look simplified.

## 6. Task evaluators and trajectories

- Implement task-specific independent evaluators using `ground_truth.json` +
  fresh observations/robot state (pre/post-attempt), never task-time model
  context.
- Record model-facing data into `model_interaction_trajectory.v1` and robot/sim
  actions into `robot_action_trajectory.v1`, linked by `evaluation_record.v1`.
- For Qwen 3.5 0.8B: export only human-review-approved, independently verified
  successes into `qwen_sft_sample.v1` (default `suitable_for_training=False`),
  preserve failures separately, and validate the Qwen multimodal chat template.
- For GRPO: group rollouts per task/scene/exact prompt into `grpo_group.v1`;
  rewards must use independent verification + safety + verification honesty,
  not model self-claims. Do not run training until schemas, evaluators and
  verification are validated.

## 7. Validation status promotion

Only promote an asset/scene from `structurally_validated_compile_only` after
actual evidence exists (render review, physics batch, IK/reach, perception
metrics). Update `docs/task_library/validation_and_inventory.md`,
`INVENTORY.md`, `GOAL.md` and `docs/limitations.md` honestly.
