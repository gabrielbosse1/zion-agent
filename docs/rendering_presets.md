# Rendering presets and performance guidance

This document describes the presets in `src/zion_agent/sim/visual_fidelity.py`
and how to use them with `MuJoCoEngine`/the harness. All presets target
MuJoCo's **classic OpenGL rasteriser** (`mujoco.Renderer` / `mjr`), which is
the engine's current backend. They are rasterisation-only: no ray tracing, no
PBR shading, no image-based lighting, no screen-space reflections, no ambient
occlusion, no bloom and no tone mapping. See
[`docs/mujoco_visual_fidelity.md`](mujoco_visual_fidelity.md) for the full
findings and citations, including MuJoCo 4.2's optional Filament renderer.

## Preset table

| Preset | Intended use | RGB/depth resolution | Offscreen buffer (`offwidth × offheight`) | MSAA (`offsamples`) | Shadow map | Shadows enabled | Max geoms (`max_geom`) | Tessellation (`numquads/slices/stacks`) | 2D texture guidance | Skybox guidance | Scene flags enabled | Estimated cost (qualitative) |
|---|---|---|---:|---:|---:|:---:|---:|---:|---:|---:|---|---|
| `lightweight_dev` | Tests, CI, CPU-only dev, small computer | 320×240 | 640×480 | 0 (off) | 512² | No | 5,000 | 2 / 16 / 10 | ≤ 256 px | ≤ 512 px | skybox, haze | Lowest: no MSAA, no shadow pass, no reflection pass; minimal tessellation and geometry cap. |
| `balanced` | Default desktop/notebook development and perception tests | 640×480 | 640×480 | 4× | 2048² | Yes (key light only) | 10,000 | 4 / 28 / 16 | ≤ 512 px | ≤ 1024 px | skybox, haze, shadow (per-light flag) | Moderate: 4× MSAA and one shadow-mapping pass per shadow-casting light; no reflection/fog pass. |
| `high_quality` | Stills/recordings on a GPU-equipped machine | 1280×720 | 1280×720 | 4× | 4096² | Yes | 50,000 | 4 / 32 / 20 | ≤ 1024 px | ≤ 2048 px | skybox, haze, fog, shadow, reflection | High: 3.7× pixels of balanced, larger shadow map, plus one stencil reflection pass (only first reflective plane/box top). |
| `dedicated_pc` | Discrete-GPU workstation, maximum classic quality | 1920×1080 | 1920×1080 | 8× | 8192² | Yes | 100,000 | 4 / 48 / 28 | ≤ 2048 px | ≤ 4096 px | skybox, haze, fog, shadow, reflection | Highest classic cost: ~6.8× pixels of balanced, 8× MSAA, large shadow map, reflection pass; not suitable for software/llvmpipe rendering. |

Notes on the columns:

- "Estimated cost" is qualitative. The only pixel counts are arithmetic
  (`1280×720` vs `640×480`); no FPS or memory numbers are claimed for the
  presets without measurement. Shadow cost scales with number of
  shadow-casting lights (`castshadow="true"`), not just map size. Reflection
  adds one pass regardless of preset whenever `mjRND_REFLECTION` is on and a
  reflective plane/box top exists.
- `geomgroup = (1, 1, 0, 0, 0, 0)`: shows default and visual groups, hides
  collision-proxy groups 2/3 and unused wrist-camera visual variants 4/5 (same
  convention as existing scenes). Override via
  `apply_preset(model, preset, geomgroup=...)`.
- MSAA (`vis.quality.offsamples`) is read by the classic `mujoco.Renderer`
  when its GL context/offscreen FBO is created. Changing presets at runtime
  requires recreating the `Renderer`; mutating `model.vis.quality.offsamples`
  on an existing renderer has no effect. Segmentation rendering automatically
  disables MSAA; if segmentation IDs are corrupt on some backend, pass a
  preset with `offsamples=0`.
- `Scene flags enabled` lists only flags set by `apply_render_flags`; `shadow`
  still requires at least one light with `castshadow="true"` (the lighting
  conditions enable only the key light by default). `fog` is off for
  development presets to avoid haze/wash on the workspace and on for
  high-quality presets; fog parameters are still written to `<visual>` by all
  presets.
- `lightweight_dev` still contains a skybox gradient (cheap background, no
  lighting cost) and haze; disable them via `visual_xml`/`scene_flags` if
  needed.

## Verification run (measured, one run only)

Command:

```bash
PYTHONPATH=src .venv/bin/python scripts/assets/verify_visual_preset.py \
    --out /tmp/opencode/verify_visual_preset.png
```

Observed on the development environment (MuJoCo 4.2.0, Linux, Intel Mesa EGL
backend, 160×120 frame from the tiny `demo_room_mjcf` scene with
`office_daylight` + `lightweight_dev`):

- model: `nlight=3 ngeom=4 ncam=1 ntex=2 nmat=3`
- image: `mean_rgb=(143.71, 150.64, 157.82)`, `std=89.48`, `min=17`, `max=255`
- timing: one 160×120 RGB render took 16.5 ms in that run.

This is a single sanity check, not a benchmark; render time depends heavily on
GPU/driver (and will be much slower on software OpenGL/llvmpipe or with MSAA,
1080p, 8× shadow maps, etc.). Treat it only as evidence that the generated
MJCF compiles and renders a non-empty frame in the tested environment.

## How to use in `MuJoCoEngine` / the harness

The engine was intentionally not modified by this task; the intended integration
is:

1. **Choose a preset** (e.g. `preset = get_preset(config.visual_preset)`).
2. **Scene authoring / asset generation**: inject the fragments from
   `room_visual_fragments(condition, preset=preset)` or individual helpers
   (`visual_xml`, `asset`/`material_xml`, `lighting_rig_xml`, `ground_xml`,
   `camera_xml`) into generated MJCF. Use `presets()` to expose selectable
   quality levels in config/UI.
3. **Before constructing a `Renderer`** (and again whenever the preset or
   condition changes, because the classic renderer copies quality/shadow/fog
   state into its context at creation):

   ```python
   from zion_agent.sim import visual_fidelity as vf

   opts = vf.apply_preset(model, "balanced", condition="office_daylight")
   renderer = mujoco.Renderer(
       model,
       height=opts.height,
       width=opts.width,
       max_geom=opts.max_geom,
   )
   scene_opt = vf.make_scene_option(opts)

   renderer.update_scene(data, camera="overhead_rgb", scene_option=scene_opt)
   vf.apply_render_flags(renderer, opts)
   rgb = renderer.render()
   ```

   `apply_preset` mutates only `model.vis` (global offscreen size, quality,
   shadow clip/scale, headlight, fog/haze) — never physics, geometry or
   collision. It returns `RenderOptions` with `width/height`, `offwidth/
   offheight`, `max_geom`, `geomgroup`, `scene_flags`, `offsamples`,
   `shadowsize`, `condition`, and `renderer_rebuild_required=True`.
4. **Multiple cameras / cached renderers**: the engine currently caches
   `(Renderer, MjvOption)` per `(camera, width, height)`. If presets become
   switchable at runtime, clear/close cached renderers and recreate them with
   the new `RenderOptions`; do not just mutate `model.vis` under an existing
   renderer. Depth capture (`enable_depth_rendering`) should use the same
   renderer and options; segmentation should use `offsamples=0` if needed.
5. **No new side channel**: presets/visual settings stay in the façade/config
   path (`HarnessApp.replace_config`/engine render calls); tools and the
   sandbox still see the world only through rendered images/depth and robot
   state (AGENTS §1, §3).

## Dedicated-PC recommendations

- Use `dedicated_pc` with a discrete GPU and hardware EGL/GLX/Vulkan; avoid it
  on software renderers (OSMesa/llvmpipe) or 8 GB CPU-only notebooks.
- Keep one shadow-casting key light (`castshadow="true"`), fill/rim lights
  without shadows, and set `statistic extent` tightly around the workspace so
  `shadowclip` and 8192² shadow maps stay effective.
- Use `reflectance` only on the main floor/table top (classic reflects only
  the first reflective plane/box +Z face); prefer matte materials elsewhere.
- Prefer external albedo textures at the preset's `texture_size` (2048 for
  `dedicated_pc`) and a skybox image at `skybox_size` (up to 4096).
- On Linux in this project, keep `MUJOCO_GL=egl` set before importing MuJoCo
  on the render thread per AGENTS §9.1; never create GL contexts on arbitrary
  worker threads.
- For PBR, image-based lighting, soft shadows, AO, bloom or depth of field on a
  dedicated GPU, MuJoCo 4.2's Filament renderer is available via
  `mujoco.mjrf` / `mujoco.rendering.filament`; it requires a separate render
  path, photometric light intensities (candela) and PBR materials. It is
  still a real-time rasteriser, not ray tracing. If path-traced
  photorealistic ground truth is needed, export to an external renderer
  (Blender Cycles, Mitsuba, Isaac Sim, etc.).

## What still requires external preparation

- **Textures**: external albedo/checker image files (`<texture file="...">`,
  paths via `texturedir` or VFS) — procedural built-ins cover checker/
  gradient/flat only.
- **HDRI/skybox**: external cube-map/grid image or six face images via
  `<texture type="skybox" file=... gridsize/gridlayout ...>`. In the classic
  renderer this is **background only** (no IBL lighting/reflections). For
  actual HDRI lighting, either use Filament image lights (`type="image"`,
  photometric `intensity`) or an external renderer.
- **PBR materials**: normal maps, roughness/metallic/ORM textures, true
  metals and PBR reflectance are not rendered by classic `mjr` (material
  `metallic`/`roughness` parse but are ignored). Use the Filament path or
  bake appearance into albedo/geometry.
- **No caustics, volumetric scattering, ray-traced reflections/refractions,
  global illumination, bloom/DoF in classic**: use Filament for some
  screen-space approximations or an external path tracer for true effects.
- **Scene/asset calibration**: camera intrinsics beyond pinhole `fovy` +
  `xyaxes` (distortion/fisheye), and photometric light rigs, must be prepared
  separately for the chosen backend.
