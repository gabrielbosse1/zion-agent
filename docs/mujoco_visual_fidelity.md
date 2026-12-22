# MuJoCo 4.x visual fidelity: research findings and integration notes

This document records what MuJoCo 4.x actually supports for realistic rendering,
what it does not support, and how `src/zion_agent/sim/visual_fidelity.py` uses
those capabilities. It is based on the official MuJoCo documentation (cited
below) and direct inspection/probes of the **MuJoCo 4.2.0** Python environment
installed in `.venv` (CPU-only notebook, Linux, EGL offscreen rendering).

> **Two renderers exist in MuJoCo 4.2**
>
> 1. **Classic OpenGL renderer (`mjr`)** — used by `mujoco.Renderer`, `GLContext`
>    and the current `MuJoCoEngine`. It is a fixed-function-style Phong
>    rasteriser with shadow maps, textures, skybox background, linear fog/haze
>    and a stencil-buffer planar reflection approximation.
> 2. **Filament renderer (`mjrf`)** — optional PBR renderer exposed in the
>    installed 4.2.0 environment through `mujoco.mjrf` and
>    `mujoco.rendering.filament`. A tiny test render succeeded here using
>    Vulkan (Intel Mesa). It supports metallic/roughness PBR materials,
>    image-based lights, soft shadow options, SSAO, bloom, depth of field,
>    tone mapping and screen-space effects.
>
> The module `visual_fidelity.py` targets the **classic renderer**, because
> that is the backend `MuJoCoEngine` uses and the preset/`model.vis` API
> applies to it. Filament is documented here so future work can opt into PBR
> without mistaking classic-renderer settings for PBR settings. Neither
> renderer is a path tracer.

Official references:

- XML Reference: <https://mujoco.readthedocs.io/en/latest/XMLreference.html>
- Rendering (Filament and classic OpenGL): <https://mujoco.readthedocs.io/en/latest/programming/rendering.html>
- Visualization layer (`mjvOption`, cameras, scene update): <https://mujoco.readthedocs.io/en/latest/programming/visualization.html>
- Python bindings (`GLContext`, `mjrf`, classic vs Filament rendering): <https://mujoco.readthedocs.io/en/latest/python.html>
- API types/enums (`mjtRndFlag`, `mjtLightType`, `mjtTextureRole`, etc.): <https://mujoco.readthedocs.io/en/latest/APIreference/APItypes.html>

---

## 1. Offscreen rendering backends

MuJoCo's classic renderer needs a current OpenGL context. On Linux, the classic
docs list **GLX** (X11 window), **OSMesa** (headless software), and **EGL**
(hardware/headless); on Windows/macOS there is a canonical OS OpenGL library.
In Python, the backend is selected before importing MuJoCo via the
`MUJOCO_GL` environment variable (`egl`, `osmesa`, `glfw`), or managed
explicitly with `mujoco.GLContext(max_width, max_height)` (`make_current()`,
`free()`; a context is current on one thread at a time and rendering calls must
stay on that thread). `MuJoCoEngine` already defaults Linux to
`MUJOCO_GL=egl` before importing MuJoCo and performs all GL work on a dedicated
render thread, which matches AGENTS §9.1.

Findings from probes:

- `mujoco.Renderer(model, height=..., width=...)` creates its own classic GL
  context/`mjrContext` internally (the instance exposes `_gl_context` and
  `_mjr_context`). Requested width/height must not exceed the offscreen
  framebuffer configured in `model.vis.global.offwidth/offheight`.
- Changing `model.vis` fields that are copied into the GL context at creation
  (notably `quality.offsamples`, shadow map size, fog parameters) **after** the
  `Renderer` exists has no effect. Probe: creating a renderer with
  `offsamples=0` then setting `model.vis.quality.offsamples=4` produced an
  identical image; creating a **new** renderer with `offsamples=4` changed 768
  channel values on a 160×120 edge scene (MSAA active). Always apply a preset
  and then create/recreate the `Renderer`.
- `mujoco.Renderer.update_scene(data, camera=..., scene_option=...)` does not
  overwrite `renderer.scene.flags`. Scene flags can be changed after
  `update_scene` and before `render()` (probe: toggling `mjRND_SHADOW` changed
  1,032 channel values; toggling `mjRND_FOG` changed the fogged scene).
- Filament (`mujoco.mjrf.Context`) owns its own graphics backend (OpenGL or
  Vulkan; `ContextConfig.graphics_api`, `software_rendering`, `native_window`).
  In this environment it selected Vulkan on the Intel Mesa driver and rendered
  a small scene headlessly. It is a separate API (`Context`, `ModelScene`,
  `Renderer`, `RenderOpts`) and does not use `model.vis`/`mjrContext` the same
  way.

## 2. Lighting

### Classic renderer (`mjr`)

- Supported light types in the XML are `spot`, `directional`, `point`, `image`
  (`mjtLightType`), but the classic reference explicitly warns that only
  **spot and directional** lights are guaranteed by the native renderer; probe
  renders confirmed directional/spot work as expected, while `point` compiled
  and behaved weakly/unreliably. Built-in rigs therefore use only directional
  and spot lights. `image` compiles with a cube texture and `intensity` in
  4.2, but is a PBR/Filament feature.
- Classic lighting is OpenGL Phong: each light has dimensionless
  `diffuse`, `specular`, `ambient` RGB values; spot lights add `cutoff` (degrees),
  `exponent`, `range` and constant/linear/quadratic `attenuation`. There is no
  inverse-square physical falloff, no area-light integration, no soft-shadow
  radius (`bulbradius`/`softness` are ignored by the classic renderer), no
  caustics, no global illumination, and no automatic light bounce.
- Lights are additive with the headlight. When using explicit scene lights,
  lower/disable the headlight or the scene becomes over-exposed (the sample
  scenes already reduce headlight diffuse to 0.75 and ambient to 0.40).
- Lights are expensive mainly through shadows: each `castshadow="true"` light
  adds one extra rendering pass through all shadow-casting geoms. Use one
  shadow-casting key light; keep fill/rim lights `castshadow="false"`.
- A maximum of 100 lights (`mjMAXLIGHT = 100` in 4.2).

### Filament renderer (`mjrf`)

- Supports directional, spot, point and image-based lights with physical
  intensities; if **any** light has positive `intensity`, all lights are treated
  as photometric (candela) and the headlight is disabled (see Rendering docs,
  "Light intensity switches the lighting model"). With no positive intensity,
  Filament adds a fallback environment light and distributes a fixed default
  total intensity among the model's lights. The classic dimensionless rigs in
  `visual_fidelity.py` do not set `intensity`, so under Filament they fall into
  that fallback mode and will not reproduce the classic per-condition colors
  exactly. Author a separate photometric rig for Filament.
- Image lights (`type="image"`, `texture` = cube texture, `intensity`) provide
  image-based lighting (environment illumination), not just a visible
  background. `bulbradius` and `softness` affect its shadows.
- Exposed Filament render options in `mujoco.mjrf.RenderOpts`: shadows
  (none/hard/soft), antialiasing (`msaa_samples`, `fxaa_enable`, `tsaa_enable`),
  ambient occlusion (quality/SSCT), bloom, depth of field, fog, haze, vignette,
  color grading/tone mapping, reflections and skybox.

## 3. Headlight

- The headlight is a camera-aligned directional light (positioned at the
  current camera, pointing where the camera looks), configured under
  `<visual><headlight active=... ambient=... diffuse=... specular=.../>`.
  It never casts shadows and is always aligned to whichever camera is rendered.
- `active` accepts `false`/`true`/`auto`. In the **classic** renderer `auto`
  is always treated as on for backwards compatibility; our rigs set
  `active="false"` explicitly when explicit lights are present. In Filament,
  photometric positive-intensity lights disable the headlight.
- Because the headlight follows the camera, it hides camera-angle dependence;
  for grounded, multi-camera footage turn it off (or make it weak) and use
  fixed world lights.

## 4. Shadows

- Classic shadows are **shadow maps** (one depth pass per shadow-casting light
  plus the main pass). `light castshadow="true"` enables a light; per-geom
  `castshadow="false"` excludes an object from casting (useful for decorative
  props or transparent objects).
- `visual/quality/shadowsize` sets shadow map resolution (default 4096).
  Larger = smoother edges, more memory/bandwidth.
- `visual/map/shadowclip` (default 1) limits the orthographic shadow box of a
  **directional** light to ±model extent × `shadowclip` in the plane
  perpendicular to the light. Too small clips shadows abruptly; too large
  spreads shadow texels and makes edges blocky.
- `visual/map/shadowscale` (default 0.6) limits the shadow cone of a **spot**
  light to `cutoff × shadowscale`; also limited by the camera near/far clipping
  planes in the light direction.
- `statistic center/extent` defines the model extent used by `shadowclip`, fog
  and clipping distances; set it deliberately for room scenes so shadows are
  tight around the workspace.
- Classic has no percentage-closer soft shadows, contact-hardening, or
  variable penumbra; shadows are hard map lookups with resolution-limited
  edges. Filament offers hard/soft/PCF/VSM/PCSS options plus `bulbradius` for
  soft shadows.

## 5. Materials and textures

### Classic material fields that work

`<material>` supports classic Phong parameters:

- `rgba` — base color/alpha (multiplied with texture RGB if a texture is set).
- `texture` — name of a 2D (or cube) texture asset.
- `texrepeat` — repeat count for 2D textures (interacts with `texuniform`).
- `texuniform` — uniform scaling relative to object size/spatial unit.
- `specular` — [0, 1] specular strength.
- `shininess` — [0, 1], multiplied by 128 for OpenGL shininess.
- `emission` — [0, 1] scalar; RGB emission = material RGB × emission.
- `reflectance` — [0, 1], **planar stencil reflection approximation only**:
  only planes and box +Z faces can reflect, and only the **first** reflective
  geom in the model is rendered as reflective. It costs one extra scene pass.
  It is not ray tracing, not screen-space reflection, and not metal PBR.

### Fields parsed in 4.2 but not used by classic

- `metallic`, `roughness`: [0, 1] PBR coefficients. Classic ignores them;
  Filament uses them (non-negative metallic/roughness switches Filament to its
  PBR shading model).
- Material `<layer texture=... role="normal|roughness|metallic|orm|emissive|...">`
  child elements: PBR texture layers, only used by Filament/external PBR
  renderers. The classic built-in renderer only uses RGB/albedo textures. In
  particular, normal maps are **not** rendered by classic `mjr`; you cannot get
  surface bump detail there except through mesh geometry or baked albedo/shading.

### Textures

- Types: `2d` (planes/heightfields/UV-mapped meshes), `cube` (all geom types
  via cube map), `skybox` (background cube map; first skybox texture is used).
- Sources: procedural `builtin` (`flat`, `checker`, `gradient`, plus newer
  procedural options in latest docs such as `perlin`/`cloth`/`skybox` ramps in
  4.2 docs — stick to `flat`/`checker`/`gradient` for maximum compatibility),
  single `file="..."`, or six side files / grid-packed image with `gridsize` and
  `gridlayout` for cube/skybox. File paths are relative to `texturedir` or the
  model directory.
- Procedural `checker` is useful for floors: `mark`, `rgb1`, `rgb2`,
  `markrgb`, `width`, `height`. Texture resolution guidance per preset is
  in `RenderPreset.texture_size` and `skybox_size`; external textures should be
  power-of-two sizes when practical.

## 6. Skybox, HDRI and image-based lighting

- In the classic renderer a `<texture type="skybox">` only draws the visible
  background cube around the camera. **It does not light the scene.** There is
  no environment map/IBL, no image-based specular reflection, and no automatic
  ambient from skybox colors. If you need sky-colored ambient, fake it with
  light `ambient` values and the headlight or use Filament image lights.
- A photographic HDRI/cube-map can be used as a skybox **background** via
  `<texture type="skybox" file="...">` with `gridsize`/`gridlayout` (or
  `fileleft/.../fileback`). It will not illuminate or reflect in classic.
- Filament supports `<light type="image" intensity="..." texture="cube_tex">`
  for actual image-based lighting; that is a separate photometric setup.
- `haze` blends an infinite ground plane into the skybox horizon and needs a
  skybox to look right; choose `haze` RGBA close to the skybox horizon color
  (default white looks wrong against a blue gradient unless configured).

## 7. Fog and haze

- Classic renderer has **linear fog** only: enabled by scene flag `mjRND_FOG`,
  color `visual/rgba/fog`, start/end distances `visual/map/fogstart` and
  `fogend` measured as multiples of the model extent. There is no exponential
  height fog, volumetric fog, god rays, or fog shadows in classic.
- Haze (`mjRND_HAZE`, `visual/map/haze`, `visual/rgba/haze`) is a horizon blend
  for infinite planes against the skybox, not atmospheric scattering.
- Filament additionally offers exponential height fog options
  (`fog.enabled`, color, distance, density, height, falloff, maximum opacity).

## 8. Render quality, scene flags and anti-aliasing

- `mujoco.Renderer(model, height, width, max_geom=..., font_scale=...)`:
  `max_geom` caps the number of renderable geoms in `mjvScene`; choose a cap
  based on model size to bound memory. The preset carries a recommended value.
- Scene flags live in `renderer.scene.flags`, indexed by `mjtRndFlag`:
  `mjRND_SHADOW`, `mjRND_WIREFRAME`, `mjRND_REFLECTION`, `mjRND_ADDITIVE`,
  `mjRND_SKYBOX`, `mjRND_FOG`, `mjRND_HAZE`, `mjRND_DEPTH`,
  `mjRND_SEGMENT`, `mjRND_IDCOLOR`, `mjRND_CULL_FACE`,
  `mjRND_POST_PROCESSING`. (In classic, `mjRND_POST_PROCESSING` is not a
  general post-processing pipeline; classic has no bloom/SSAO/color grading.
  `mjRND_ADDITIVE` is additive transparency mode, not bloom.)
- Anti-aliasing in classic is **MSAA on the offscreen framebuffer** controlled
  by `visual/quality/offsamples`. `<= 1` disables it. The classic renderer reads
  this when the GL context/offscreen FBO is created, so recreation is required
  after changing it. Window MSAA is OS/context-dependent and not adjustable
  from MJCF. Segmentation rendering automatically disables MSAA; if
  segmentation IDs contain corrupt values with MSAA backends, set
  `offsamples=0`.
- Filament anti-aliasing options include MSAA sample count, FXAA, and temporal
  AA (`AntialiasingOpts`), plus post-processing, SSAO/SSCT, bloom, DoF, tone
  mapping and screen-space reflections (`RenderOpts`).

### What MuJoCo does **not** do

- Classic `mjr`: no ray tracing, path tracing, global illumination, caustics,
  environment/IBL lighting, physically based BRDFs/metals, normal/bump maps,
  PBR roughness textures, screen-space reflections, ambient occlusion, bloom,
  depth of field, motion blur, volumetric fog, soft area shadows, or HDR tone
  mapping. Its "reflection" is a single planar stencil approximation.
- Filament: a real-time PBR rasteriser with screen-space effects and shadow
  maps, not a path tracer. No physically accurate global illumination, caustics,
  or true ray-traced reflections/refractions; some effects are screen-space
  approximations with the usual limitations.
- Neither renderer is a photogrammetric/film renderer. If you need path-traced
  ground truth, export geometry/materials to an external renderer (Blender
  Cycles, Mitsuba, Isaac Sim/Omniverse, etc.). For robot-learning perception,
  domain randomization and procedural textures in MuJoCo are usually preferable
  to chasing photorealism inside the classic rasteriser.

## 9. Cameras, intrinsics, depth and segmentation

- XML cameras (`<camera>`) specify pose via `pos` plus `quat`, `xyaxes`,
  `zaxis`, `axisangle`, or `euler`; `mode` (`fixed`, `track`, `trackcom`,
  `targetbody`, `targetbodycom`) couples pose/target to bodies. Projection can
  be perspective, orthographic, or fisheye (newer 4.2 docs), with `fovy`
  (vertical field of view in degrees, or view height for orthographic), `ipd`,
  `resolution`, and intrinsics fields (`focal`, `focalpixel`, `principal`,
  `principalpixel`, `sensorsize`, `distortion`). The general engine path only
  relies on perspective `fovy` and `xyaxes`; check per-version support before
  using distortion/fisheye in classic (fisheye/distortion are primarily for
  Filament/PBR pipelines).
- Look-at helper: MuJoCo camera local `-Z` is forward, `+X` right, `+Y` up.
  `camera_xml(name, pos, target, up=(0,0,1))` computes
  `forward = normalize(target - pos)`, `right = normalize(cross(forward, up))`,
  `cam_up = cross(right, forward)` and writes `xyaxes = right cam_up`. It
  rejects degenerate (pos == target or up parallel to view) cases.
- Python `Renderer.update_scene(data, camera=name_or_id, scene_option=opt)`
  with an `MjvOption` controls `geomgroup`/flags. Fixed cameras defined in the
  model are selectable by name.
- Depth: `renderer.enable_depth_rendering()` / `render()` returns a float32
  `(H, W)` metric depth image (depth along camera optical axis, in metres);
  `disable_depth_rendering()` restores RGB. The engine's `camera_info` exposes
  matching pinhole intrinsics (square pixels, vertical `fovy`, OpenGL camera
  frame). `znear/zfar` affect depth precision; defaults can cause z-fighting at
  large extents.
- Segmentation: `renderer.enable_segmentation_rendering()` / `render()` returns
  `(H, W, 2)` int32 with geom id in channel 0 (per AGENTS §9.2, retry on corrupt
  IDs). Seg IDs carry no object labels/ground truth into tools; perception
  remains the simulation/real-world observation path. MSAA is disabled
  automatically for segmentation; if bad IDs appear, set `offsamples=0`.
- Camera intrinsics/perspective `fovy` is the vertical FOV; horizontal FOV
  follows from viewport aspect ratio.

## 10. Separation of visual and physics fidelity

Visual fidelity settings never change MuJoCo dynamics: `<visual>`, materials,
textures, lights, skybox, fog and cameras are rendering-only. Physics fidelity
is controlled by geometry/collision primitives, `solref/solimp`, friction,
masses/inertias, timestep/solver settings, actuators and contact parameters.
Keep them separate:

1. **Do not encode physics in visual-only meshes or vice versa.** Use visual
   geom groups (0/1) for detailed appearance and hidden collision groups (2/3)
   for simple colliders, exactly as the existing scenes do. Presets expose
   `geomgroup = (1, 1, 0, 0, 0, 0)` to hide collision proxies and unused
   camera-variant visuals.
2. **Visual tuning must not mask perception failures.** Improving lighting/
   materials to make an object readable through RGB-D is legitimate; injecting
   simulator object coordinates into tools is not (AGENTS §3). If perception
   fails, fix camera/lighting/depth/texture contrast rather than bypassing the
   camera pipeline.
3. **Benchmarks/ground truth stay façade-free.** `ground_truth_objects()`,
   segmentation IDs and body positions remain evaluation-only; visual fidelity
   changes should not alter benchmark physics or success criteria.
4. **Keep evaluation renders deterministic.** Procedural textures use fixed
   seeds; presets are immutable dataclasses; avoid random material/light
   sampling unless explicitly seeded for domain randomization.

## 11. Recommendations

- Use **3 lights max** for classic: one shadow-casting key, one non-shadow fill
  (often cool), one non-shadow rim. Our six conditions
  (`office_daylight`, `office_warm`, `overcast`, `evening_lamp`, `lab_bright`,
  `dramatic_side`) implement this with directional/spot lights aimed at the
  workspace center; `evening_lamp` uses a warm spot practical plus dusk fill.
- Keep `headlight active="false"` with explicit rigs so the camera angle does
  not wash out shading; keep a low ambient component in the key/fill lights.
- Enable one shadow-casting light, size shadows relative to `statistic extent`
  (set tight `shadowclip`, use spot lights for tighter shadow cones), and
  choose `shadowsize` per preset.
- Prefer procedural checker/ground textures for reproducibility; use external
  albedo textures only when needed and aligned with `texture_size` guidance.
- Use skybox gradients for a clean background; use haze color matching the
  skybox horizon; keep fog off indoors unless for distant backdrop.
- Use `lightweight_dev` for tests/CI/headless laptop; `balanced` for normal
  development; `high_quality`/`dedicated_pc` only for recording/stills with a
  real GPU. Recreate `Renderer` whenever changing `offsamples`, `shadowsize`,
  fog settings or preset.
- For PBR/IBL/soft shadows/AO/bloom on a dedicated GPU, consider a separate
  Filament path (`mujoco.mjrf`) with photometric light intensities and PBR
  materials; do not expect classic preset fields to behave identically there.

## 12. Integration notes for the asset library generator

`src/zion_agent/sim/visual_fidelity.py` is pure-Python at import time and is
designed to be consumed by a scene/asset generator:

- Use `room_visual_fragments(condition, preset=..., name_prefix="room_")` to get
  three separate snippets: `visual` (top-level `<visual>`), `asset` (contents
  for `<asset>`), and `lights` (inside `<worldbody>`). Or use
  `room_visual_xml(...)` for the combined annotated string. Use
  `room_visual_fragments` for robust XML composition (avoid duplicate
  `<visual>`/`<asset>` blocks).
- Choose asset names with `name_prefix` to avoid collisions in composed scenes.
  The generated ground material is `<prefix>ground`; pass that name to
  `ground_xml(..., material=f"{prefix}ground")`. With default prefix empty,
  `ground_xml`'s default `material="room_ground"` matches.
- Use `material_xml(...)` for per-object materials, passing `metallic`/
  `roughness` only if the scene will also be rendered through a PBR/Filament
  path; classic ignores them. `reflectance>0` triggers the one-plane stencil
  reflection pass and only works on planes/box +Z faces; enable
  `mjRND_REFLECTION` only for those scenes (high_quality/dedicated_pc presets).
- Use `camera_xml(...)` to derive `xyaxes` from position/target instead of
  hand-written rotation matrices; test that `up` is not parallel to the view
  direction.
- Set `statistic center/extent` around the workspace used by
  `lighting_rig_xml(center=...)`, so `shadowclip`, fog distances and clipping
  planes behave consistently.
- For external skyboxes/textures: provide files via `texturedir`, use
  `<texture type="skybox" ...>` (background only in classic) and replace the
  procedural asset; set `include_skybox=False` in `room_visual_fragments` if the
  generator supplies its own skybox texture.
- Runtime usage in the engine (supervisor to integrate, not changed here):
  call `opts = apply_preset(model, preset_name, condition=...)` **before**
  creating the `Renderer` (or recreate engine renderers after changing preset),
  construct `mujoco.Renderer(model, width=opts.width, height=opts.height,
  max_geom=opts.max_geom)`, build the `MjvOption` with
  `make_scene_option(opts)`, call `renderer.update_scene(...)`, then
  `apply_render_flags(renderer, opts)` and render. `RenderOptions` exposes all
  values needed without importing MuJoCo in this module's pure helpers.
- The standalone smoke script `scripts/assets/verify_visual_preset.py` builds
  the tiny `demo_room_mjcf(...)` scene, applies a preset and renders one
  160×120 frame on EGL (or prints `SKIP` when GL is unavailable).

## 13. Tested environment notes

- MuJoCo 4.2.0 via `.venv` (`mujoco.Renderer` classic offscreen EGL works;
  `mujoco.mjrf`/`mujoco.rendering.filament` importable; a tiny Filament Vulkan
  render succeeded on the Intel Mesa driver).
- `room_visual_fragments`/`demo_room_mjcf` compile for all six conditions in
  unit tests (`tests/test_visual_fidelity.py`), with 3 lights, 1 camera, at
  least 2 textures (skybox + ground checker) and 3 materials.
- The 160×120 `lightweight_dev` `office_daylight` demo render produces a
  visible room (mean RGB ≈ 143.7/150.6/157.8, std ≈ 89.5, min 17, max 255 on
  the tested build) — recorded only as a sanity check, not a benchmark; see
  `docs/rendering_presets.md`.
