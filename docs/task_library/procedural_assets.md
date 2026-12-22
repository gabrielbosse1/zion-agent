# Procedural Primitive Asset Catalog

Implementation: `src/zion_agent/assetlib/procedural_assets.py`;
CLI: `scripts/assets/generate_expanded_assets.py`.

To maximise scene/asset count quickly on the 8 GB notebook, the expansion adds
procedural **MJCF-only** assets built from analytical primitives (boxes,
cylinders, spheres, capsules) alongside the existing Blender/OBJ and Poly Haven
assets. They follow the same library conventions:

- metres, Z-up, origin at bottom-centre footprint (`z = 0` resting plane);
- visual geoms `group="1" contype="0" conaffinity="0" density="0"`;
- collision geoms `group="3"` with estimated friction/solref/solimp;
- explicit `<inertial>` with estimated mass/diagonal inertia;
- standalone `object.xml`/`table.xml`, `blender_meta.json`, `asset.json`, and
  manifest entries (`source: "procedural_primitive"`, license
  `CC0-1.0 (project-generated)`);
- no Blender `.blend` file or external texture dependency (flat PBR-ish
  materials from a shared palette).

## Object families

| Domain | Examples |
|---|---|
| Networking / racks | 1U/2U servers, 8/16-port switches, 12/24-port patch panels, router, SFP module, keystone jack, USB hub, server rack cabinet, Ethernet patch cables (blue/red/yellow/coiled), LC fiber cable, console cable, SFP DAC |
| Electrical | 4/6-outlet power strips, 1U/vertical PDUs, duplex/quad wall outlets, US/EU/IEC C13/C19 plugs, IEC/extension power cables, toggle/rocker switch, push button, E-stop, 20A/double breakers, 8-way breaker panel, open junction box, 12-way terminal block, wire spools/segments, multimeter, probe leads |
| Computer hardware | ATX motherboard, CPU, DDR RAM, GPU, 2.5" SSD, 3.5" HDD, M.2 SSD, ATX PSU, PCIe NIC/generic card, M.2/M3/M4/M6 screws, standoff, SATA data/power, PCIe power, USB-A/B/C cables, USB flash drive, SD card, open PC case, ESD bench mat |
| Mechanical assembly | Flange plate, pipe segment/elbow/tee, flange pair, ball valve, spur gear, bearing, keyed shaft, pulley, L-bracket, mounting plate, butt hinge, spring, C-clamp, assembly jig |
| Tools / workshop | Phillips/slotted/precision screwdrivers, combination pliers, adjustable wrench, hex key set, claw hammer, tape measure, utility knife, tweezers, soldering iron, solder reel, bench vise, pegboard panel |
| Household / deformable | Ceramic bowl, plate, spoon, fork, scoop, measuring cup/pitcher, bottle, glass jar/lid, cereal box, snack pouch, shipping boxes, tray organizer, storage bins, folded/unfolded cloths, mini cushion, sponge, scrub brush, wrapped snack bar, cable tie pack, drawer unit, hinged cabinet, narrow partition, cable channel, wall hook, keys, battery, coins, pencils, glass, mugs, kettle, notebook, marker, lab vials/pipette/rack, safety goggles, parts tray, roller conveyor |
| General sorting | Coloured cubes and balls (blue/red/green/yellow/white), pegs, wooden cylinders |

Table/work-surface assets: ESD electronics bench, server build bench, network
lab bench, electrical test bench, heavy workshop bench, mechanical assembly
bench, household dining table, kitchen counter, packing/sorting table, lab
bench, cable-routing bench, small side desk.

## Adding assets

Add/append a spec in `build_object_specs()` / `build_table_specs()` (helper
functions `box`, `cyl`, `sphere`, `capsule`, `_spec`, `_rack_unit`, `_cable`
compute dimensions/origin automatically), then run:

```bash
.venv/bin/python scripts/assets/generate_expanded_assets.py
.venv/bin/python scripts/assets/generate_task_library.py
.venv/bin/python scripts/assets/validate_task_library.py
```

Manifest IDs must remain unique; collision geoms must not use only decoration
primitives (at least one solid collider is enforced) and dimensions/origin are
checked by validation and tests.
