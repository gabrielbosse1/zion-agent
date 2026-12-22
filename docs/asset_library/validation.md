# Validation and Quality Assurance

Implementation: `src/zion_agent/assetlib/validation.py`;
CLI: `scripts/assets/validate_library.py`; report:
`library/manifests/validation_report.json`.

All checks below were run on the development notebook (MuJoCo 4.2.0,
classic EGL/OpenGL, no rendering during validation). The run took ~11 s and
updated each manifest entry's `status`/`validation` fields.

## 1. What is checked

### Assets (tables and objects)

* **File integrity:** manifest XML, `blender_meta.json`, `.blend` (when
  referenced) exist; referenced OBJ/STL meshes and PNG/JPG texture files exist.
* **Mesh validity:** custom OBJ parser checks >0 vertices/faces, finite
  coordinates, valid face indices, degenerate faces counted, file non-empty.
* **Texture validity:** Pillow open/verify, reports resolution/mode; MJCF uses
  PNG (JPEG rejected by this MuJoCo 4.2 build — documented rule).
* **Scale/origin consistency:** table dimensions within 0.5–3.0 × 0.35–1.3 ×
  0.6–1.05 m; objects within 5 mm–1.6 m; generated asset parts have bottom at
  `z≈0` (tables top ≈ declared height); object metadata bbox minimum `z≈0`.
* **MuJoCo load:** every `table.xml`/`object.xml` compiles via
  `mujoco.MjModel.from_xml_path`.
* **Object drop-settle smoke test:** each object XML is wrapped in a temporary
  model with a floor plane and free joint, dropped from 10 mm above the floor,
  stepped 300× at 2 ms (0.6 s). Checks finite state, final height above floor
  and low residual speed (settled). This catches broken colliders/mass/inertia;
  it is not a full physical validation.
* **Mass/inertia sanity:** object XML sets visual geoms `density="0"` and an
  explicit `<inertial>` (estimated mass, bbox-inertia approximation); manifests
  report `physical_properties.status = "estimated"`.

### Rooms

* Dependency/file checks, PNG texture validity and MuJoCo compile of every
  `room.xml` (24/24).

### Scenes

For every `library/scenes/<id>/scene.xml`:

* Dependencies exist (meshes/textures valid), XML compiles.
* All declared cameras exist in the compiled model; scene has lights and
  textures; all ground-truth object/static body names exist.
* Independent placement checks from saved params/ground truth: table footprint
  inside room, table height below ceiling, object z equals table height, no
  object-object overlap (bounding circles), cameras inside room bounds.
* Initial MuJoCo contact check: no object-object contacts and no initial
  penetration >5 mm.
* **Physics smoke test:** 150 steps (0.3 s @ 2 ms) with free objects; checks
  no NaN, horizontal drift <30 mm, vertical displacement <30 mm, objects stay
  at/above tabletop.
* **Reproducibility:** rebuilds the scene from saved `params.json` and compares
  the SHA-256 of the resulting XML to the saved file (byte-identical).
* **No leakage check:** verifies opaque `scene_object_*` bodies are present and
  ground truth lives only in `ground_truth.json` (`evaluation_only: true`).

### Robot-ready scenes

* Compile via MuJoCo, required robot bodies/cameras (`base_link`,
  `gripper_end`, `wrist_rgb`, `overhead_rgb`) present, ≥7 actuators.
* Physics is deliberately not stepped (unactuated arm droops without harness
  controller); IK/reach and harness integration are dedicated-PC tasks.

## 2. Latest results (actual run)

```json
{
  "tables_total": 16, "tables_ok": 16,
  "objects_total": 35, "objects_ok": 35,
  "rooms_total": 24, "rooms_ok": 24,
  "scenes_total": 36, "scenes_ok": 36,
  "robot_scenes_total": 2, "robot_scenes_ok": 2,
  "elapsed_s": 11.33
}
```

Additional observed facts from the development machine:

* 36/36 scene XMLs include 3–4 cameras, 3 scene lights (+ optional lamp),
  textures, opaque object bodies; initial contact/penetration and short settle
  checks pass; all 36 rebuild byte-identically from saved params.
* 35/35 object drop tests settle; 16/16 tables and 24/24 rooms compile.
* Preview renders: 8 scene stills + 2 contact sheets + 51 asset previews were
  rendered with the `balanced` preset at 640×480 / 320×256 in a few seconds
  total on software EGL. These are visual sanity aids, not a benchmark and not
  exhaustive visual review. See `library/previews/index.json` and
  `library/previews/*.png`.

Earlier validation failures found and fixed by this harness (kept as
regression lessons in `AGENTS.md`): decimated convex hulls drifting outside
flat scans (spurious 2–3 cm penetration), visual meshes contributing fictitious
mass/inertia, repeated geom names when instantiating an asset twice, thin
planar visual meshes requiring `inertia="shell"`, and lighting blow-out from
MuJoCo spot-light attenuation semantics.

## 3. Status vocabulary

Each asset/scene manifest entry carries `status` and `validation`:

1. `created` — files generated.
2. `mujoco_load_and_structural_validated` (tables) /
   `mujoco_load_and_drop_smoke_validated` (objects).
3. `mujoco_load_validated` (rooms).
4. `mujoco_load_placement_physics_smoke_validated` (scenes).
5. `visually_reviewed_preview_only` — NOT automatically applied; only a subset
   (preview stills/contact sheets) was inspected by the agent.
6. `ready_for_dedicated_pc_testing` — requires the heavier checks in
   `dedicated_pc.md`; not claimed yet.

No asset is labelled **physically validated** or **GPU/dedicated-PC
validated**, and visual realism is not inferred from successful export.

## 4. What is not validated here

* Full visual review of all 36 scenes, 16 tables, 35 objects, 24 rooms; no
  human sign-off.
* Long-horizon physics stability, contact tuning, friction/mass realism,
  robot-arm collision/IK/reach in generated scenes, grasp success.
* Perception accuracy with SAM 3.1 on these scenes, VLA execution, any AI
  model inference.
* Rendering quality/performance on the dedicated PC or Filament backend.
* External asset license audit beyond Poly Haven's CC0 declaration (recorded
  provenance/metadata).
