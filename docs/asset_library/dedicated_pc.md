# Dedicated-PC Setup and Execution Instructions

The development notebook only built, configured and lightly validated the
pipeline. The following heavier work must run on the dedicated PC.

## 1. Profiles

| Setting | Development (`configs/library_dev.yaml`) | Dedicated PC (`configs/library_dedicated.yaml`) |
|---|---|---|
| Render preset | `lightweight_dev` (stills: `balanced`) | `dedicated_pc` (stills: `high_quality`) |
| Resolution | 320×240 / 640×480 stills | 1920×1080 |
| MSAA / shadow map | 0 / 512² (off) | 8× / 8192² |
| Backend | classic OpenGL (software/EGL) | classic OpenGL hardware, optional Filament exploration |
| Parallel workers | 1 | 6 (bounded, one heavy process each) |
| Physics smoke | 150 steps + object drops | 2500 steps, contacts, robot IK/reach |
| AI models | none | SAM 3.1 / SmolVLA / Qwen 3.5 0.8B via existing harness |
| Generation scale | 36 scenes / 24 rooms | scale `random_rooms` / seeds in profile |

`config/` contains machine-readable copies of both profiles.

## 2. Setup on the dedicated PC

1. Copy/checkout the repository, then run the existing setup:
   `scripts/setup.sh` (creates `.venv` with MuJoCo 4.2, numpy, Pillow, PyQt6,
   pytest; optional AI env via `scripts/setup_ai_env.sh --with-lerobot`).
2. Install Blender 4.5 LTS if you want to edit assets:
   follow `blender_setup.md` (tarball or system package). The exported
   OBJ/PNG/XML library needs no Blender at runtime.
3. Verify MuJoCo rendering uses the hardware GPU (not llvmpipe/software):
   `MUJOCO_GL=egl .venv/bin/python scripts/assets/verify_visual_preset.py`
   and check the OpenGL renderer string. On a workstation GPU you may also
   experiment with MuJoCo 4.2 Filament (`mujoco.mjrf`) as described in
   `docs/mujoco_visual_fidelity.md`; the library's light rigs are tuned for the
   classic renderer, so a Filament photometric rig would be a separate task.
4. Optionally re-run the lightweight pipeline to confirm reproducibility:
   ```bash
   .venv/bin/python scripts/assets/build_library.py
   .venv/bin/python scripts/assets/generate_library.py
   .venv/bin/python scripts/assets/build_robot_scenes.py
   .venv/bin/python scripts/assets/validate_library.py
   ```
   Expected manifest hashes should match the committed library if no assets
   changed (scene XML rebuild is deterministic).

## 3. What to execute later (checklist)

### A. Heavy rendering / visual review

```bash
# All scenes / all cameras at high quality preset (reduce/parallelise carefully)
.venv/bin/python scripts/assets/render_previews.py --preset high_quality --out-dir renders/
# Or dedicated preset:
.venv/bin/python scripts/assets/render_previews.py --preset dedicated_pc --out-dir renders_1080p/
# Asset contact sheets at higher resolution
.venv/bin/python scripts/assets/render_asset_previews.py
```

Use `visual_fidelity.get_preset()` / `apply_preset()` in the harness with a
GPU EGL context; never mutate a live cached `Renderer` after changing
`model.vis` (recreate it). Review all scene stills for texture/normal issues,
clipping, floating objects, penetration, shadow artifacts and camera framing.
Consider enabling a single shadow-casting key light only.

### B. Full physics validation

* Extend the gentle settle smoke test to 5–10 s (2500–5000 steps, 2 ms) per
  scene; check contacts, penetrations, resting poses and energies.
* Tune friction/mass estimates (currently estimates only) for representative
  objects; verify grasp/contact behavior with the ReBot arm in the harness.
* Test robot-ready scenes (`library/robot_scenes/*`) through the harness
  controller: IK reach from home/ready poses to every object, collision checks
  (arm vs table legs/cut-outs/edges/undersides), pick-and-place trials, gripper
  contact verification.
* Check camera extrinsics/intrinsics and wrist camera against the perception
  pipeline (`scripts/assets/validate_library.py` only checks presence/compile).

### C. Perception & model testing

* Run SAM 3.1 segmentation on the benchmark scenes (especially similar-blue,
  dark-reflective, thin-flat, occlusion, near-edge and multi-camera scenes)
  using rendered RGB-D only; compare against `ground_truth.json` in evaluation
  code, never in model-facing messages.
* Record recall/IoU/depth error and manipulation success; document on which
  backend (remote/local server/local in-process) results were obtained.
* Only after these steps promote manifest status to `ready_for_dedicated_pc_testing`
  / physically validated with actual evidence.

### D. Scale generation

* Increase `random_rooms`/`random_scenes_per_room` in `configs/library_dedicated.yaml`
  (or call `zion_agent.assetlib.scenes.sample_scene_params` with new seeds in
  batches). Keep deterministic seeds in manifests and re-run
  `validate_library.py` after batches.
* Render batches one process at a time per GPU; keep memory guard configured.

## 4. Known issues to watch on the dedicated PC

* **Classic vs Filament:** classic OpenGL ignores PBR roughness/metallic/normal
  maps and has no IBL/global illumination. Only the first reflective plane gets
  a stencil reflection. Filament is a separate path requiring photometric
  lights and PBR material tuning.
* **JPEG textures:** this MuJoCo build rejected JPEG; keep using PNG paths
  (already converted). Check the dedicated PC build's behaviour if upgrading.
* **External model collisions:** convex hulls fill concavities (laptop open
  screen, lamp arm, container interior, pot); if a task needs accurate
  concavity, replace with convex decomposition/compound boxes in Blender.
* **Estimated dimensions/physics:** do not report these as measured values.
* **Room lighting:** directional/spot lights are rasterisation approximations;
  ceiling/walls have `castshadow="false"` to avoid blocking them. If walls
  should cast interior shadows, use interior point/spot lights instead.
