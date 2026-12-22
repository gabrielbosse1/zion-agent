# Procedural Rooms, Scenes, Cameras and Perception Conditions

Implementation: `src/zion_agent/assetlib/{rooms,scenes,lighting}.py`;
materialisation CLI: `scripts/assets/generate_library.py`.

## 1. Room generator (`zion_agent.assetlib.rooms`)

`sample_room_params(style, seed, room_id, overrides)` deterministically samples
a room parameter dict; `build_room_shell(params)` turns it into MJCF elements:

* **Shell:** floor slab, ceiling slab and four walls built as box segments with
  real gaps for doors and windows. Interior clear dimensions are exactly
  `width × depth × height`; wall thickness extends outward.
* **Openings:** one door (frame + leaf opened ~95° flush along the interior
  wall, opening left collision-free) and one window (glass pane visual-only
  with transparent material, frame/mullion bars, wall gap lets light/skybox
  through). Offsets/heights are sampled within wall bounds.
* **Detail:** baseboards on solid wall segments, optional whiteboard on an
  opening-free wall interval, emissive ceiling light panel fixtures matching
  the lighting rig.
* **Floor, drawer, trims, ...** materials from `ROOM_MATERIALS` (17 materials
  using CC0 textures for carpet, tile, granite, marble, fine wood, plywood,
  plaster + flat painted/lacquer/glass/trim/emissive materials).
* **Lighting:** six presets `office_daylight`, `office_warm`, `overcast`,
  `lab_bright`, `evening_lamp`, `dramatic_side`. Each is rasterisation-friendly
  (≤4 classic MuJoCo lights, one shadow-casting key light, no ray tracing).
  Spot-light attenuation is set to `(0.85, 0.06, 0)` so the physical falloff is
  near 1 at 1 m (MuJoCo divides by the attenuation polynomial; values <1 act as
  brightness multipliers). Room-shell geoms have `castshadow="false"` so
  ceiling/walls do not block scene lights; tables/objects cast and receive
  shadows normally. This is a rasterisation approximation, not physical
  sunlight through a window.
* **9 styles:** `office_meeting`, `small_office`, `lab_room`, `narrow_room`,
  `wide_open_room`, `classroom`, `storage_room`, `home_dining`,
  `dark_studio`, each with its own dimension ranges, materials, lighting
  candidates, door/window wall preferences and whiteboard probability.
* **Validated materialisation:** 12 controlled benchmark rooms + 12 randomized
  rooms = **24 rooms** (`library/rooms/<id>/room.xml` + `room.json`). All 24
  compile in MuJoCo.

## 2. Scene sampler (`zion_agent.assetlib.scenes`)

`sample_scene_params(seed, scene_id, ...)` returns a fully explicit,
JSON-serialisable parameter dict containing room parameters, table id/pose,
all object placements, chairs/floor props, cameras and lighting. All random
choices come from `random.Random(seed)`.

### Table selection & placement

* Candidate tables must fit the room with wall clearance (tries clearances
  0.55→0.25 m and rotates 90° if needed); style-specific preference lists bias
  selection (e.g. lab bench in labs, round tables in dining, long tables in
  wide rooms).
* Table pose is drawn inside room bounds; reference/benchmark tables are placed
  near centre. The table body is copied from `table.xml` with all visual and
  collision geoms, including legs, aprons, stretchers, shelves and cut-outs.

### Object placement validation

Objects are placed with deterministic rejection sampling in table-local
coordinates:

* Dimensions from asset manifests; rotated footprint half-extents checked
  against the actual table shape:
  * rounded rectangle / rectangle (inset margin),
  * round/elliptical tables (conservative footprint circle inside disc),
  * boat-shaped table (superellipse boundary),
  * curved desk cut-out (forbidden circle around the semicircular notch),
  * raised cable-strip outlet modules/grommet on `ref_oak_conference_table`
    (explicit exclusion rectangles).
* No two objects overlap: footprint circles must be separated by ≥10 mm.
* Placement modes: normal (≥20–25 mm edge margin), `near_edge` (~6 mm margin,
  biased to edge) and `occluder` (placed on the line between a target and the
  oblique camera at `r_target + r_occluder + 3 mm`, scaled up if needed).
* Objects rest upright at `z = table_height + 0.0008 m` (small settle gap) with
  arbitrary yaw; manifest ground truth records `z = table_height`.
* Chairs (`ext_dining_chair_02`) are placed around free table sides facing the
  table, kept clear of walls, table and a 1.15 m doorway zone. Floor props
  (cardboard box, plastic crate) are placed near walls clear of table, chairs
  and door zone.
* Objects that cannot be packed are skipped deterministically (controlled
  scenes were tuned so all/nearly all requested objects fit; the inventory
  stores actual counts).

### Variation dimensions

The 24 randomized scenes vary room style/dimensions/materials/openings, table
model/orientation/pose, 2–10 objects from the 35-asset catalog (duplicates
allowed for blue blocks/sensor pods), orientations, positions, clutter level
(≈0.25–0.85), lighting condition, chairs (0–2), floor prop probability and
camera angles/distances. Random challenges are drawn per seed: similar-colour
groups, thin/flat objects, occlusion pair, near-edge objects and
dark/reflective objects.

## 3. Controlled benchmark scenes (12)

| Scene | Table / room | Purpose |
|---|---|---|
| `bench_white_logo_reference` | `ref_white_logo_table`, white room, daylight | Faithful reference table scene; low clutter, similar white/blue objects, decal perception |
| `bench_curved_desk_reference` | `ref_white_curved_desk`, small office | Reference curved desk cut-out; cup near cut-out, thin foil lid, sensor pods, mug |
| `bench_similar_blue_clutter` | `ref_white_logo_table`, tile floor | 8 blue/purple/white objects, similar-colour segmentation, occlusion pair, clutter |
| `bench_thin_flat_objects` | `ref_light_oak_work_table`, overcast | Frame, two fiducials, pen, foil lid, book, remote, cup — thin/flat/depth challenges |
| `bench_dark_reflective_objects` | `ref_walnut_office_table`, dark studio, dramatic side light | Black 3D prints, foil, mug, cup, remote, laptop; low-contrast/shadows |
| `bench_occlusion_clutter` | `var_grey_lab_bench`, bright lab | Dense clutter with laptop occluder between oblique camera and grey block target |
| `bench_near_edge_objects` | `ref_walnut_office_table`, warm office | 6 objects placed close to table edges |
| `bench_conference_cable_table` | `ref_oak_conference_table`, wide room | Cable-strip table + laptops/notepads/clipboard/box/pen/mug, two chairs, 4 cameras |
| `bench_narrow_room_small_desk` | `var_oak_small_desk`, narrow carpet room | Tight room/camera geometry, overcast light |
| `bench_round_table_manipulation` | `var_oak_round_table`, home dining | Round table, mug handle, cup, gift box, sponge (soft), hook, book, spool; two chairs |
| `bench_multi_camera_angles` | `ref_light_oak_work_table`, classroom | Four simultaneous viewpoints at varied distances/angles, 9 objects |
| `bench_lab_bench_similar_greys` | `var_grey_lab_bench`, storage room | Grey/white/dark low-colour-contrast objects under lab lighting |

## 4. Randomized scenes (24)

`generate_library.py` creates 12 randomized rooms (`room_rnd_01` …
`room_rnd_12`, styles cycling through all 9 styles, seeds 3000…3011) and two
scenes per room (`rnd_NN_a`, `rnd_NN_b`, seeds 4000…4023). Because both scenes
in a room reuse the room parameters but draw new table/object/camera choices,
room reuse is explicit and reproducible.

## 5. Cameras and perception configuration

Each scene has 3–4 cameras (4 when wide camera enabled):
`cam_overhead` (top-down over table, fovy ≈50–58°), `cam_oblique` (3/4 view,
fovy ≈50–60°), `cam_corner_close` (close corner/lower view, fovy ≈44–52°) and
optionally `cam_room_wide` (near a room corner, fovy ≈64–74°). Every camera
spec stores name, role, position, target, fovy and render `width`/`height`
(default 640×480, configurable in `sample_scene_params`). Positions are clamped
inside room bounds and away from the table volume; camera XML uses exact
`xyaxes` from position/target/up.

The perception pipeline is **not** given ground truth: observations must come
from rendering the same MuJoCo model (`render`, depth, segmentation) through
the harness cameras. Scene XML body names are opaque; labels/poses are only in
`ground_truth.json` (`evaluation_only: true`). The scenes deliberately include
similar-colour clusters, shadows/dramatic light, partial occlusion, objects
near edges, thin/flat objects, dark/reflective surfaces, rich textures,
clutter and varied distances/angles for SAM 3.1 and depth-based perception
testing.

## 6. Determinism and regeneration

`build_scene(params)` rebuilds the exact XML hash from saved parameters;
`validate_library.py` checks this for all 36 scenes. To regenerate a scene from
its saved params:

```bash
.venv/bin/python scripts/assets/generate_library.py \
  --from-params library/scenes/bench_white_logo_reference/params.json
```

Sampling from a seed again (e.g. `sample_scene_params(seed, ...)` with the same
arguments) is deterministic because all randomness uses a local seeded
`random.Random`; no global RNG, time or unordered iteration affects placement.

## 7. Robot-ready scenes

`scripts/assets/build_robot_scenes.py` + `zion_agent.assetlib.robot_attach`
produce two scenes (`library/robot_scenes/robot_workspace_white`,
`robot_workspace_walnut`) that attach the vendored ReBot B601-RS MJCF
(CERN-OHL-W-2.0) on a 0.24×0.24 m pedestal (0.65 / 0.80 m high) so the arm's
workspace sits ~0.10 m above the 0.75 / 0.90 m tabletop — matching the relative
workspace height of the existing harness scenes. Robot mesh paths are
rewritten relative to `library/../src/zion_agent/sim/assets/rebot_rs/meshes`.
Objects are placed on the robot-side strip of the table; cameras include the
robot's `wrist_rgb`, a legacy `overhead_rgb` alias, plus the library cameras.
Only compile/structure validation was run (an unactuated arm droops without
the harness controller); full IK/reach/harness tests belong on the dedicated PC.
