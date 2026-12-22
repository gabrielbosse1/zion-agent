# Global Simulation Visual Realism Overhaul (2026-12-19)

This document records the project-wide visual overhaul of **every existing
simulation**: the 3 harness robot scenes (`pick_place`, `sorting`,
`connector`), all 36 library benchmark/random scenes, all 24 room shells, the
expanded procedural asset catalog (189 objects, 28 tables) and the 927
task-scene variations generated from 330 task specs.

Visualisation remains the same MuJoCo classic OpenGL rasteriser
(`mujoco.Renderer`, software EGL on the development notebook) and the same
production `HarnessApp` / `ToolRegistry` path.  No task objectives, robot tool
conventions, ground-truth separation or physics parameters were changed.

## 1. Audit and inventory

| Area | Before | After |
|---|---|---|
| Harness scenes (`src/zion_agent/sim/assets`) | 3 primitive scenes: flat checker floor, primitive table, primitive objects, 1 directional light; connector had 4 painted black rectangles | 3 complete indoor labs with walls/ceiling/floor/trim/openings, detailed workbench/cart, shelving, storage bins/boxes, service outlets + conduits, wall clock/posters/pegboards, rugs, hazard markings, 3-light rigs and detailed task objects |
| Library scenes (`library/scenes`) | 36 scenes with bare room shell (walls/ceiling, door/window, optional whiteboard) and an isolated table | All 36 scenes include procedural room dressing (rug, wall outlets + surface conduit + junction box + switch, wall clock, framed poster, cork/pegboard, cabinet with storage, wall shelf with props, plant, bin, ceiling grid, wainscot rail, vent) plus improved lighting/tables |
| Room shells (`library/rooms`) | 24 empty rooms with architectural shell and ceiling panels | All 24 reuse the same environment dressing generator so room-only MJCFs are complete spaces |
| Tables | 28 tables (5 reconstructed + 11 variations + 12 procedural) with box legs/tops | All tables have edge banding, aprons, stretcher rails, leveling feet, leg caps, shelf lips, and perforated workbench backboards with tool rails |
| Objects | 189 objects, many single/few primitives; 154 from `procedural_assets.py` | All 154 procedural specs enriched with reference-style mechanical geometry; material palette gains textured PCB, ESD mat, brushed metal and plastic grain; connectors, ports, switches, PC hardware, tools and household objects have separate detailed parts |
| Task scenes (`library/task_scenes`) | 927 scenes with mostly flat colors, empty rooms, backboard occlusion and weak lights | All 927 regenerated deterministically with the same environment, lighting, table and asset upgrades; placement now reserves backboard clearance and review cameras stay on the table's front side |
| Textures | 17 textures | +7 generated textures: `pcb_green`, `pcb_blue`, `esd_mat_blue`, `esd_mat_dark`, `brushed_metal`, `plastic_grain`, `ceiling_tiles`, `sign_safety`, `poster_blueprint`, `woven_rug` (plus darkened white laminate and higher-contrast logo decal) |

## 2. Reference research and modelling conventions

Reference photographs already collected under `refs/objects/` (3D-printed
parts, water cup, cylinders, RealSense-style pod, fragile objects) and
`refs/table/` (clean white table, clean walnut table, messy oak work table,
wood conference table) drove proportions and construction details.  For
standard hardware we followed published connector conventions:

- **8P8C/RJ45 Ethernet jack**: rectangular keyed opening, metal shield/bezel,
  real recessed dark cavity with walls and back plane, 8 gold contacts along
  the cavity floor, latch keyway/retention notch and shield grounding tabs,
  link/activity LEDs and port label.  Implemented on server/switch/patch
  panels and the harness server as separate visual geoms (opening built from
  faceplate strips around cavities so it is genuinely recessed, not painted).
- **RJ45 plug**: translucent/blue housing, tip, shielded front lip, 8 contact
  strips and grooves, angled latch arm/hook/hinge, ribbed strain-relief boot
  and banded cable jacket, plus multi-segment cable capsules.
- **USB-A/USB-B/USB-C, LC duplex fiber, SFP, IEC C13/C19, NEMA/Schuko**:
  connector-specific shells, cavities, inner tongue/pins/ferrules, latches,
  strain relief and colour bands (`_connector_prims`).
- **Power strips/wall outlets**: individual socket faceplates, dark recessed
  apertures, brass slot contacts, earth hole, rocker switches + LED, cord
  gland/ribbed boot; wall plates have duplex apertures and screws.
- **Switches/breakers/E-stop**: beveled frames, toggle/rocker, terminal
  screws, DIN clip, rating labels, push-button ring/collar and mushroom E-stop
  cap/guard.
- **PC hardware**: ATX motherboard with socket frame/lever, 4 DIMM slots and
  latches, armoured PCIe x16 + x1 slots, finned chipset/VRM heatsinks,
  chokes/capacitors, rear I/O including recessed Ethernet; CPU with IHS,
  orientation mark and notches; DDR DIMM with chips, gold fingers and notch;
  dual-fan GPU with shroud, backplate, fin stack, display outputs and 8-pin
  power; PSU with fan grille/blades, IEC inlet, switch, modular sockets and
  cable bundle; SSD/HDD/M.2 with connectors, labels, screws, spindle; open PC
  case with rails, motherboard tray/stand-ins, drive cage bays, shroud vents,
  front I/O and feet; screws with pan/hex heads, driver slots and thread rings.
- **Tools/mechanical/household/lab**: wrenches, pliers, screwdrivers, hammer,
  tape measure, knife, tweezers, soldering iron, vise, pegboard holes, flange
  bolt holes, bearing races/balls, gear teeth, pulley flanges, spring coils,
  brackets with holes; bowls/plates with rim/foot/well, bottles/jars with caps
  and labels, boxes with flaps/tape/labels, storage bins with rims/labels,
  cloth folds, vial/liquid/cap ribs, pipette tip/window/hook, etc.

Conventions kept from `AGENTS.md`: metres, Z-up, bottom-centre origin,
visual geoms in `group="1"` (`contype=0 conaffinity=0 density=0`), collision
geoms in `group="3"` with unchanged/estimated physics, deterministic seeds.
Detail geoms are visual-only and do not alter collision envelopes, masses or
inertias.  The only collider change is power plugs using a single bounding-box
collider so they rest stably instead of tipping on disconnected fine parts.

## 3. Indoor environments

New reusable module `src/zion_agent/assetlib/environment.py` is called for
every generated room/scene and app scene:

- area rug sized to the workspace,
- 1–2 wall outlet plates with recessed socket geometry, switch, conduit run,
  clips and junction box,
- framed safety/technical posters, round wall clock with hands, pegboard /
  cork noticeboard with pinned notes,
- low storage cabinet with doors/handles and top clutter (bins, boxes, books,
  binders), optional second cabinet, wall shelf with brackets and props
  (bins/boxes/books/plant),
- floor plant and waste bin in clear wall locations,
- wainscot/chair rail and wall vent grille,
- suspended ceiling T-bar grid and emissive troffer panels,
- large furniture collision boxes on group 3 only where appropriate; all
  small dressing is collision-free so task physics is untouched.

Scene-specific app labs add tool carts, colour-coded sorting bins, pallet
boxes, floor scale, server rack cabinet with rack servers/switch/patch
panel/router/PDU and patch cables, wall patch panel/cable hoops, overhead
cable tray, cable reels, spare equipment boxes and an articulated bench lamp.

## 4. Lighting and rendering

`src/zion_agent/assetlib/lighting.py` lighting rigs were retuned for the
classic Phong rasteriser:

- key directional/window light or warm practical lamp (shadow-casting),
- non-shadow ceiling fill spot(s), cool/warm bounce directional light,
- readable ambient/headlight levels (fixed `emission` bug on light panels),
- larger emissive ceiling fixture layouts; 3 lights per room to control cost,
- reduced over-exposure on bright white laminate surfaces by balancing key
  intensity against fill/ambient and darkening the white laminate albedo,
- brightened `evening_lamp` and `dramatic_side` so objects stay legible.

Materials now include roughness/metallic/specular/reflectance/emission XML
attributes (used by Filament where available, tolerated by classic), textured
PCB/ESD/brushed-metal/plastic-grain surfaces, and consistent environment
materials.  Rendering remains classic MuJoCo rasterisation (shadow maps,
textures, MSAA via presets) — no ray tracing, path tracing, external IBL or
heavy GPU workload; classic limitations remain documented in
`docs/mujoco_visual_fidelity.md`.

## 5. Visual verification (actual MuJoCo renders)

Evidence directory: `docs/evidence/visual_overhaul/`

- `before/` — 9 pre-overhaul MuJoCo renders (3 app scenes + 3 library + 3 task)
- `after/` — 95 post-overhaul renders: 3 app scenes at overhead + oblique +
  room-wide + server close-up, all 36 library scenes, all 24 room shells,
  19 representative task scenes across every domain, and matching samples
- `before_after.png` — paired before/after contact sheet
- `library_scenes_after.png`, `rooms_after.png`, `task_scenes_after.png`
- `index.json` — machine-readable list of every shot, camera/mean/std/timing

Reproduce with:

```bash
.venv/bin/python scripts/assets/build_app_scenes.py
.venv/bin/python scripts/assets/render_overhaul_evidence.py
```

Renders were inspected and obvious defects fixed during the process:
removed a black tabletop mat, darkened blown-out white laminate, corrected
review cameras that ended up behind backboards, reserved backboard clearance
during object placement, fixed table/object validation failures, lifted dark
evening/dramatic lighting, and changed the PC case from black-on-black to
visible grey frame/interior.

## 6. Validation and preservation

- Library validation: **28/28 tables, 189/189 objects (including drop
  smoke), 24/24 rooms, 36/36 scenes (compile, placement, physics smoke,
  deterministic rebuild), 2/2 robot-ready scenes** (`scripts/assets/validate_library.py`).
- Task library: **330/330 tasks, 927/927 task scenes structurally
  validated** (schema/placement/bounds/determinism + MuJoCo compile/load only;
  no physics/AI executed for task scenes) (`scripts/assets/validate_task_library.py`).
- Harness tests: full suite **370 passed** via `scripts/run_tests.sh -q`
  (Python 3.12, MuJoCo 4.2, offscreen Qt; 2026-12-19), including the targeted
  camera-list checks after removing non-registry review cameras from the
  harness scenes.
- Ground-truth/evaluation separation, opaque body names, task objectives,
  object poses/names and robot control pipeline are unchanged.

## 7. Honest limitations

- This is a real-time classic rasteriser, not a path tracer: no ray-traced
  global illumination, physically based IBL, true soft area shadows, normal
  maps or continuum cloth/cable deformation.  All improvements are geometry,
  UV-mapped albedo textures, materials and multi-light rigs.
- Fine connector pins/contacts are modelled in geometry and visible at close
  range; at 320×240 robot camera resolution some sub-millimetre details remain
  sub-pixel, as with real cameras.
- Task-scene validation is compile/structural only per project constraints;
  physics smoke tests and visual renders were run for library scenes,
  representative task scenes and app scenes, not all 927 task scenes.
- Procedural assets remain deterministic approximations with estimated
  mass/friction/inertia; external/reconstructed assets keep their original
  provenance and meshes.
- App scene workbench tops remain at their original physics height (0.10 m)
  because task poses depend on it; they are dressed as low rolling tool
  carts rather than changing the kinematic setup.
