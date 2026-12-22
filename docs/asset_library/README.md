# 3D Asset, Room and Simulation Scene Library

This directory documents the reusable asset/scene library added for realistic
robotics environments. Everything lives under `library/` at the repository
root; generation code lives in `scripts/assets/` and
`src/zion_agent/assetlib/`.

## Quick links

| Document | Contents |
|---|---|
| [`inventory.md`](inventory.md) | Full generated inventory: every table, object, room, scene, source/license, status, limitations |
| [`blender_setup.md`](blender_setup.md) | Blender 4.5.9 LTS install, Blender MCP setup/verification, asset authoring workflow |
| [`reconstruction.md`](reconstruction.md) | Reference-photo analysis, reconstructed tables/objects, estimates and fidelity limits |
| [`room_scene_generation.md`](room_scene_generation.md) | Procedural rooms, scene parameters/seeds, variation system, cameras and perception conditions |
| [`validation.md`](validation.md) | Automated checks, current measured results, status vocabulary, what remains for dedicated PC |
| [`dedicated_pc.md`](dedicated_pc.md) | Development vs dedicated-PC profiles and exact commands to run later |
| [`../external_assets.md`](../external_assets.md) | Poly Haven CC0 textures/models: provenance, downloads, caveats |
| [`../mujoco_visual_fidelity.md`](../mujoco_visual_fidelity.md) | MuJoCo rendering research (classic OpenGL vs Filament), honest capability limits |
| [`../rendering_presets.md`](../rendering_presets.md) | Rendering quality presets (`lightweight_dev`, `balanced`, `high_quality`, `dedicated_pc`) |

## Library layout

```
library/
  textures/<name>/albedo.{png,jpg} + meta.json   CC0 Poly Haven + generated textures (PNG used by MJCF)
  external/<id>/                                raw Poly Haven glTF packages + provenance meta.json
  tables/<id>/                                  table.blend, part OBJs, table.xml, blender_meta.json, asset.json
  objects/<id>/                                 object.blend, part OBJs, collision_hull.obj, object.xml, meta
  rooms/<id>/                                   room.xml, room.json, room_meta.json
  scenes/<id>/                                  scene.xml, params.json, ground_truth.json, scene.json
  robot_scenes/<id>/                            ReBot-mounted scene.xml, params.json, ground_truth.json
  previews/                                     preview stills, table/object contact sheets, index.json
  evidence/                                     Blender MCP verification artefacts
  manifests/                                    tables.json, objects.json, rooms.json, scenes.json,
                                                external_assets.json, library.json, validation_report.json,
                                                inventory.json
```

## Conventions

* **Units / axes:** metres, Z-up; X forward/long axis, Y left. Every asset
  origin is at the bottom centre of its footprint (`z = 0` is the resting
  plane).
* **Geometry groups:** visual geoms are `group="1"`, `contype=0`,
  `conaffinity=0`, `density=0`; collision geoms are `group="3"` with physics
  parameters. The standard render option `geomgroup=[1,1,0,0,0,0]` (also used
  by `MuJoCoEngine` and the previews) therefore shows visual/room geometry and
  hides collision proxies.
* **Visual vs physical:** visual meshes prioritise silhouette, bevels and UVs.
  Collision uses analytical primitives for tables/compound objects, raw convex
  hulls for compact objects, and approximate compounds for hollow/concave
  objects. Collision is never replaced by the visual mesh blindly.
* **Texture paths:** asset/scene XML uses `meshdir="../../"` and
  `texturedir="../../"` relative to the asset/scene directory, i.e. the
  `library/` root; references are portable when the repository/library moves.
  PNG is used for MJCF textures because this MuJoCo 4.2 build rejected JPEG
  (`unsupported content type`); JPEG originals are kept alongside PNG copies.
* **Opaque scene bodies / no ground-truth leaks:** generated scene XML names
  dynamic bodies `scene_object_01` …, `table_main`, `chair_01`, etc. Asset
  identities, poses, dimensions and roles are stored separately in
  `ground_truth.json` (marked `evaluation_only: true`) and manifests, never in
  model-facing observations.
* **Deterministic generation:** every scene/room parameter set is saved as
  JSON and rebuilt byte-for-byte by `build_scene(params)`; random seeds are
  recorded.
* **No AI model execution / no heavy inference** was performed on this
  8 GB notebook.

## Reproduce / extend

```bash
# 1. (once) generate procedural textures and fetch CC0 external assets
.venv/bin/python scripts/assets/gen_textures.py
.venv/bin/python scripts/assets/fetch_external_assets.py

# 2. build Blender geometry (headless) and external model conversion
tools/third_party/blender/blender -b --python scripts/assets/blender/build_tables.py
tools/third_party/blender/blender -b --python scripts/assets/blender/build_objects.py
tools/third_party/blender/blender -b --python scripts/assets/blender/convert_external.py

# 3. assemble MuJoCo asset XMLs + manifests, then rooms/scenes
.venv/bin/python scripts/assets/build_library.py
.venv/bin/python scripts/assets/generate_library.py
.venv/bin/python scripts/assets/build_robot_scenes.py

# 4. validate everything (lightweight, ~11 s)
.venv/bin/python scripts/assets/validate_library.py
.venv/bin/python scripts/assets/write_docs_inventory.py

# 5. lightweight previews (development notebook)
.venv/bin/python scripts/assets/render_previews.py --preset balanced
.venv/bin/python scripts/assets/render_asset_previews.py
```

Runtime Python API: `zion_agent.assetlib.catalog` (manifests/queries),
`zion_agent.assetlib.rooms` (room shell), `zion_agent.assetlib.scenes`
(`sample_scene_params`, `build_scene`), `zion_agent.assetlib.validation`,
`zion_agent.assetlib.lighting`, `zion_agent.assetlib.robot_attach`.
`zion_agent.sim.visual_fidelity` provides rendering presets and fragments.

## Current status (honest)

* Built and validated on this notebook: 16 tables, 35 objects, 24 rooms,
  36 scenes, 2 robot-ready scenes (all compile/load + smoke tests pass).
* Visually reviewed only through a small set of preview stills and contact
  sheets; not every scene/asset has been visually inspected, and no claim of
  photorealistic fidelity is made.
* Physics values are estimated; physics validation is a short settle smoke
  test only. No SAM/SmolVLA/Qwen inference, no large render batches and no
  dedicated-GPU validation were run here.
