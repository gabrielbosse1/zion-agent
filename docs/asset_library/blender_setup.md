# Blender Installation, Blender MCP and Asset Pipeline

## 1. Installed environment on this machine

* **Blender 4.5.9 LTS** downloaded from
  `https://download.blender.org/release/Blender4.5/blender-4.5.9-linux-x64.tar.xz`
  and extracted to `tools/third_party/blender/` (not on `PATH`, no sudo required).
  Binary: `tools/third_party/blender/blender`. Bundled Python: 3.11.11.
* **Blender MCP (`mcp-for-blender` 2.6.7, formerly `blender-mcp`)** cloned from
  `https://github.com/ahujasid/blender-mcp` into `tools/third_party/blender-mcp/`
  with an isolated venv at `tools/third_party/blender-mcp/.venv/` (Python 3.12,
  `mcp<2`, `httpx`, etc.).
* Add-on installed from the bundled `addon.py` into Blender's user addons:
  `~/.config/blender/4.5/scripts/addons/blender_mcp.py`, enabled via
  `bpy.ops.preferences.addon_enable(module='blender_mcp')` and saved to
  `~/.config/blender/4.5/config/userpref.blend`.
* No system packages, no GPU driver changes, no root/sudo were needed.

Documented setup commands (for recreating on another machine):

```bash
mkdir -p tools/third_party/blender_download tools/third_party/blender
curl -L -o tools/third_party/blender_download/blender-4.5.9-linux-x64.tar.xz \
  https://download.blender.org/release/Blender4.5/blender-4.5.9-linux-x64.tar.xz
tar -xJf tools/third_party/blender_download/blender-4.5.9-linux-x64.tar.xz \
  -C tools/third_party/blender --strip-components=1

git clone --depth 1 https://github.com/ahujasid/blender-mcp.git tools/third_party/blender-mcp
uv venv tools/third_party/blender-mcp/.venv --python 3.12
uv pip install --python tools/third_party/blender-mcp/.venv/bin/python -e tools/third_party/blender-mcp

mkdir -p ~/.config/blender/4.5/scripts/addons
BLENDERMCP_ADDONS_DIR=$HOME/.config/blender/4.5/scripts/addons \
  tools/third_party/blender-mcp/.venv/bin/mcp-for-blender install-addon
tools/third_party/blender/blender -b --python-expr \
  "import bpy; bpy.ops.preferences.addon_enable(module='blender_mcp'); bpy.ops.wm.save_userpref()"
```

## 2. Blender MCP: how it works and how it was verified

The add-on creates a localhost socket server (default `127.0.0.1:9876`) inside
Blender. The official `mcp-for-blender` stdio server (run with the
`tools/third_party/blender-mcp/.venv/bin/python -m blender_mcp`) exposes MCP tools
such as `execute_blender_code`, `get_scene_info`, `look`, `import_asset`,
`get_addon_status`. The add-on's socket server auto-starts when Blender's UI
event loop runs (a normal windowed Blender session uses the existing display
`:0`; `blender -b` background mode does not start the add-on's timer-based
auto-start, so headless batch builds are run directly with
`blender -b --python <script>` instead).

Start a MCP-capable Blender session:

```bash
tools/third_party/blender/blender > /tmp/blender_gui.log 2>&1 &
# wait ~5 s; confirm the add-on listener:
ss -ltnp | grep 9876
```

Verification (both ran successfully, logs saved in `docs/evidence/`):

1. **Round-trip verification** —
   `tools/third_party/blender-mcp/.venv/bin/python scripts/assets/verify_blender_mcp.py`
   connects via the official MCP stdio client, lists 14 tools, calls
   `execute_blender_code` to create/measure/delete a temporary cube, and
   prints the result. Log: `docs/evidence/blender_mcp_roundtrip.log`
   (`VERIFIED: {"object": "MCP_VERIFY_TEMP_CUBE", ..., "blender_version":
   "4.5.9 LTS"}`).
2. **Real modeling operation through MCP** —
   `tools/third_party/blender-mcp/.venv/bin/python scripts/assets/blender_mcp_demo_asset.py`
   asks Blender through MCP to create a bevelled 50 mm calibration block,
   assign a Principled BSDF material, save
   `library/evidence/mcp_demo_block.blend` and export
   `library/evidence/mcp_demo_block.obj` (96 vertices, 11 487 bytes). Log:
   `docs/evidence/blender_mcp_demo_asset.log`.

Stopping Blender by PID after use avoids orphaned background processes.

### Using MCP from another agent

1. Ensure Blender is running with the add-on enabled and port 9876 listening.
2. Connect with an MCP client stdio command
   `tools/third_party/blender-mcp/.venv/bin/python -m blender_mcp`
   (`BLENDER_HOST=127.0.0.1`, `BLENDER_PORT=9876`).
3. Use `execute_blender_code` to run Blender Python; avoid
   `read_factory_settings()` inside the live GUI session if you want the
   add-on server to stay up. For batch asset production prefer the headless
   scripts below (deterministic and parallel-safe across separate processes).
4. Do not edit libraries/assets owned by another agent; each asset directory
   (`library/tables/<id>/`, `library/objects/<id>/`) and scene directory
   (`library/scenes/<id>/`) is self-contained.

## 3. Reusable headless authoring pipeline

All geometry is generated parametrically in Blender Python (bmesh + modifiers +
OBJ export) from declarative specs in `scripts/assets/specs.py`:

| Script | Role |
|---|---|
| `scripts/assets/specs.py` | Table/object dimensions, materials, references, collider primitives, estimated mass/friction |
| `scripts/assets/blender/common.py` | Shared helpers: primitives, rounded-rect/ellipse prisms, ring prisms, curve tubes, booleans, box/planar/cylindrical UV projection, OBJ export in Z-up axes, metadata |
| `scripts/assets/blender/build_tables.py` | Builds 16 tables (top shapes, edge band, legs/stretchers/aprons/lower shelf, cable strip/outlets, decal, collision boxes + convex top hull) |
| `scripts/assets/blender/build_objects.py` | Builds 27 reconstructed/generic objects with bevels/details, optional convex-hull collider and compound primitive colliders |
| `scripts/assets/blender/convert_external.py` | Imports 8 Poly Haven CC0 glTF models, rescales/recentres, splits by material, exports OBJs, builds convex hulls / automatic chair compound collider |
| `scripts/assets/gen_textures.py` | Deterministic PIL textures (white logo decal approximation, cup label, gift pattern, fiducial marker, subtle white laminate) |
| `scripts/assets/build_library.py` | Assembles per-asset MJCF (`table.xml`, `object.xml`), converts external diffuse textures to PNG, writes tables/objects manifests |
| `scripts/assets/generate_library.py` | Generates rooms/scenes/params/ground truth/manifests (36 scenes, 24 rooms) |
| `scripts/assets/build_robot_scenes.py` | Attaches ReBot B601-RS on a pedestal to two library scenes |
| `scripts/assets/validate_library.py` | Runs validation suite and updates statuses/report |
| `scripts/assets/render_previews.py`, `render_asset_previews.py` | Lightweight balanced-preset preview stills/contact sheets |
| `scripts/assets/write_docs_inventory.py` | Regenerates `docs/asset_library/inventory.md` from manifests |

Every asset script can rebuild one item, e.g.
`tools/third_party/blender/blender -b --python scripts/assets/blender/build_tables.py -- ref_walnut_office_table`.

### Conventions enforced by the pipeline

* **Scale/units:** metres, Z-up, same axes in Blender and MuJoCo (OBJ export
  uses `forward_axis='Y', up_axis='Z'`; verified bounds are preserved).
* **Origin:** bottom-centre of the footprint; table legs start at `z=0`.
* **Naming:** assets are `<category>/<snake_case_id>/`; parts are separate OBJ
  files named by material/role (`top_inlay.obj`, `leg_0.obj`, `body.obj`);
  mesh/material names inside XML are prefixed with the asset id / `mat_` to
  avoid collisions when many assets are embedded in one scene.
* **One visual part per material** so MuJoCo can bind a texture or material
  per part; UVs are box/planar/cylindrical projected and stored in the OBJ.
* **Bevels and smooth shading** are used for silhouette highlights; polygon
  counts are game-ready (roughly 0.6k–3.5k triangles for generated assets;
  external scans up to ~24k).
* **Collision:** generated meshes are never reused blindly as collision. Tables
  use exact box/cylinder colliders per part plus a convex top mesh (or three
  boxes around the curved cut-out); label parts like decals are visual-only;
  objects use compound primitives for concave/hollow shapes or a raw convex
  hull (`collision_hull.obj`).
* **Export targets:** OBJ for MuJoCo (Z-up, triangulated, UVs), `.blend`
  editable source saved per asset.

## 4. Dedicated-PC notes for Blender

The dedicated PC can use the same scripts with a desktop Blender install (or
the bundled tarball) and optionally run the MCP add-on for interactive agent
editing of `.blend` files. For heavier assets (scans, many variants) run
Blender per asset in separate processes, not one giant scene; avoid Cycles
renders on the notebook. Blender is only an authoring tool here — runtime
MuJoCo scenes depend solely on exported OBJ/PNG/XML files.
