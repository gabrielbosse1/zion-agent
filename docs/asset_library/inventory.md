# Asset, Room and Scene Inventory

_Generated 2026-12-22T01:07:30Z from the library manifests; do not edit by hand — re-run `scripts/assets/write_docs_inventory.py`._

## 1. Summary

| Category | Count | Notes |
|---|---:|---|
| Tables | 28 | 5 reference reconstructions + 11 variations |
| Objects | 209 | 27 reconstructed/generic + 8 Poly Haven CC0 imports |
| Rooms | 24 | 12 benchmark rooms + 12 randomized rooms |
| Scenes | 36 | 12 controlled benchmarks + 24 randomized scenes |
| Robot-ready scenes | 2 | ReBot B601-RS on a pedestal at realistic table height |
| External textures | 12 | Poly Haven CC0 1k albedo maps (PNG companions) |
| Preview stills | 15 | Balanced preset, 640x480 / contact sheets |

Validation status (development notebook, see `validation.md`):

- Tables validated: 28/28
- Objects validated: 209/209
- Rooms validated: 24/24
- Scenes validated: 36/36
- Robot-ready scenes compile-validated: 2/2

Status vocabulary: **created** → **structurally validated** → **MuJoCo-load validated** → **physics smoke tested** → **visually reviewed (preview stills only)** → **ready for dedicated-PC testing**. No asset is marked physically validated or GPU/dedicated-PC validated yet.

## 2. Tables

| ID | Label | Dims L×W×H (m) | Shape / leg style | Source | Refs | Tris | Col. | Status |
|---|---|---|---|---|---|---:|---:|---|
| `proc_cable_routing_bench` | Cable routing bench | 1.50 × 0.70 × 0.78 (est.) | rounded_rect / corner_4 | procedural_primitive | — | 0 | 6 | mujoco_load_and_structural_validated |
| `proc_electrical_bench` | Electrical test bench | 1.40 × 0.72 × 0.78 (est.) | rounded_rect / corner_4 | procedural_primitive | — | 0 | 6 | mujoco_load_and_structural_validated |
| `proc_esd_electronics_bench` | ESD electronics workbench | 1.60 × 0.80 × 0.75 (est.) | rounded_rect / corner_4 | procedural_primitive | — | 0 | 6 | mujoco_load_and_structural_validated |
| `proc_household_dining_table` | Household dining table | 1.20 × 0.80 × 0.75 (est.) | rounded_rect / corner_4 | procedural_primitive | — | 0 | 5 | mujoco_load_and_structural_validated |
| `proc_household_kitchen_counter` | Compact kitchen counter | 1.40 × 0.65 × 0.90 (est.) | rounded_rect / panel_legs | procedural_primitive | — | 0 | 4 | mujoco_load_and_structural_validated |
| `proc_lab_biology_bench` | Laboratory bench | 1.50 × 0.75 × 0.90 (est.) | rounded_rect / corner_4 | procedural_primitive | — | 0 | 6 | mujoco_load_and_structural_validated |
| `proc_mech_assembly_bench` | Mechanical assembly bench | 1.60 × 0.85 × 0.80 (est.) | rounded_rect / corner_4 | procedural_primitive | — | 0 | 6 | mujoco_load_and_structural_validated |
| `proc_network_bench` | Network lab bench | 1.50 × 0.75 × 0.76 (est.) | rounded_rect / corner_4 | procedural_primitive | — | 0 | 6 | mujoco_load_and_structural_validated |
| `proc_packing_table` | Packing and sorting table | 1.50 × 0.90 × 0.76 (est.) | rounded_rect / trestle | procedural_primitive | — | 0 | 8 | mujoco_load_and_structural_validated |
| `proc_server_build_bench` | Server build bench | 1.80 × 0.85 × 0.78 (est.) | rounded_rect / trestle | procedural_primitive | — | 0 | 7 | mujoco_load_and_structural_validated |
| `proc_small_side_desk` | Small side desk | 0.90 × 0.55 × 0.74 (est.) | rounded_rect / corner_4 | procedural_primitive | — | 0 | 5 | mujoco_load_and_structural_validated |
| `proc_workshop_heavy_bench` | Heavy workshop bench | 1.80 × 0.80 × 0.85 (est.) | rounded_rect / corner_4 | procedural_primitive | — | 0 | 6 | mujoco_load_and_structural_validated |
| `ref_light_oak_work_table` | Light oak/ash work table with black edge (reference reconstruction) | 1.60 × 0.80 × 0.75 (est.) | rounded_rect / corner_4 | reconstructed_from_reference | messy_table.jpeg | 2776 | 17 | mujoco_load_and_structural_validated |
| `ref_oak_conference_table` | Long oak laminate conference table with cable management (reference reconstruction) | 2.40 × 1.00 × 0.75 (est.) | rounded_rect / trestle | reconstructed_from_reference | different_wood_table_messy.jpeg | 2460 | 10 | mujoco_load_and_structural_validated |
| `ref_walnut_office_table` | Walnut laminate office table with black steel legs (reference reconstruction) | 1.60 × 0.80 × 0.75 (est.) | rounded_rect / corner_4 | reconstructed_from_reference | clean_wood_table.jpeg | 2776 | 17 | mujoco_load_and_structural_validated |
| `ref_white_curved_desk` | White curved desk with cut-out (reference reconstruction) | 1.50 × 0.75 × 0.74 (est.) | curved_cutout / panel_legs | reconstructed_from_reference | water_cup2.jpeg | 3460 | 10 | mujoco_load_and_structural_validated |
| `ref_white_logo_table` | White branded folding/conference table (reference reconstruction) | 1.40 × 0.70 × 0.74 (est.) | rounded_rect / panel_legs | reconstructed_from_reference | clean_white_table.jpeg, clean_white_table_top.jpeg | 1806 | 8 | mujoco_load_and_structural_validated |
| `var_black_console_table` | Narrow black console table (variation) | 1.20 × 0.45 × 0.80 | rounded_rect / sled | variation_of_reference | clean_wood_table.jpeg | 2020 | 10 | mujoco_load_and_structural_validated |
| `var_grey_lab_bench` | Grey laboratory bench with lower shelf (variation) | 1.50 × 0.75 × 0.90 | rounded_rect / corner_4 | variation_of_reference | messy_table.jpeg | 2884 | 18 | mujoco_load_and_structural_validated |
| `var_oak_round_table` | Round light-oak table on four legs (variation) | 0.90 × 0.90 × 0.75 | round / corner_4 | variation_of_reference | different_wood_table_messy.jpeg | 3256 | 17 | mujoco_load_and_structural_validated |
| `var_oak_sled_training_table` | Long light-oak training table with sled legs (variation) | 1.80 × 0.75 × 0.74 | rounded_rect / sled | variation_of_reference | different_wood_table_messy.jpeg | 2020 | 10 | mujoco_load_and_structural_validated |
| `var_oak_small_desk` | Small light-oak desk (variation) | 1.10 × 0.60 × 0.75 | rounded_rect / corner_4 | variation_of_reference | messy_table.jpeg | 2776 | 17 | mujoco_load_and_structural_validated |
| `var_walnut_cafe_square` | Square walnut cafe table (variation) | 0.80 × 0.80 × 0.75 | rounded_rect / corner_4 | variation_of_reference | clean_wood_table.jpeg | 2776 | 17 | mujoco_load_and_structural_validated |
| `var_walnut_long_training_table` | Long walnut training table with corner legs (variation) | 1.80 × 0.80 × 0.75 | rounded_rect / corner_4 | variation_of_reference | clean_wood_table.jpeg | 2776 | 17 | mujoco_load_and_structural_validated |
| `var_walnut_rounded_table` | Walnut rounded meeting table with trestle base (variation) | 1.40 × 0.80 × 0.75 | rounded_rect / trestle | variation_of_reference | clean_wood_table.jpeg | 2020 | 10 | mujoco_load_and_structural_validated |
| `var_white_boat_conference` | White boat-shaped conference table (variation) | 2.00 × 0.90 × 0.75 | boat / trestle | variation_of_reference | clean_white_table.jpeg | 2308 | 10 | mujoco_load_and_structural_validated |
| `var_white_conference_small` | White laminate conference table, compact (variation) | 1.20 × 0.60 × 0.74 | rounded_rect / panel_legs | variation_of_reference | clean_white_table.jpeg | 1804 | 8 | mujoco_load_and_structural_validated |
| `var_white_round_pedestal` | Round white pedestal table (variation) | 1.00 × 1.00 × 0.74 | round / pedestal | variation_of_reference | clean_white_table.jpeg | 2376 | 5 | mujoco_load_and_structural_validated |

Reference-reconstruction notes and estimated dimensions are also stored in each `library/tables/<id>/asset.json` and `blender_meta.json`.

## 3. Objects

| ID | Label | Source / license | Dims (m) | Mass est. (kg) | Collision | Tris | Status |
|---|---|---|---|---:|---|---:|---|
| `audio_interface_usb` | Compact USB audio interface (3.5 mm jack) | procedural_primitive / CC0-1.0 (project-generated, no third-party mesh data) | 0.060 × 0.049 × 0.028 | 0.095 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `ball_plastic_blue` | Blue plastic ball | procedural_primitive / CC0-1.0 (project-generated) | 0.050 × 0.050 × 0.050 | 0.025 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `ball_plastic_green` | Green plastic ball | procedural_primitive / CC0-1.0 (project-generated) | 0.050 × 0.050 × 0.050 | 0.025 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `ball_plastic_red` | Red plastic ball | procedural_primitive / CC0-1.0 (project-generated) | 0.050 × 0.050 × 0.050 | 0.025 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `ball_plastic_white` | White plastic ball | procedural_primitive / CC0-1.0 (project-generated) | 0.050 × 0.050 × 0.050 | 0.025 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `ball_plastic_yellow` | Yellow plastic ball | procedural_primitive / CC0-1.0 (project-generated) | 0.050 × 0.050 × 0.050 | 0.025 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `ballpoint_pen` | Blue ballpoint pen with clip | reconstructed_from_reference / CC0-1.0 (project-generated) | 0.150 × 0.014 × 0.015 | 0.012 | compound_primitives | 560 | mujoco_load_and_drop_smoke_validated |
| `barrel_plug_cable` | DC barrel plug with cable | procedural_primitive / CC0-1.0 (project-generated, no third-party mesh data) | 0.146 × 0.028 × 0.011 | 0.035 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `battery_aa` | AA battery | procedural_primitive / CC0-1.0 (project-generated) | 0.054 × 0.014 × 0.018 | 0.024 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `bearing_unit` | Bearing unit | procedural_primitive / CC0-1.0 (project-generated) | 0.060 × 0.060 × 0.021 | 0.09 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `black_curved_bracket` | Black curved L-bracket | reconstructed_from_reference / CC0-1.0 (project-generated) | 0.055 × 0.057 × 0.048 | 0.024 | compound_primitives | 464 | mujoco_load_and_drop_smoke_validated |
| `black_power_brick` | Black AC power adapter brick with cable | reconstructed_from_reference / CC0-1.0 (project-generated) | 0.179 × 0.110 × 0.035 | 0.22 | compound_primitives | 528 | mujoco_load_and_drop_smoke_validated |
| `black_ribbed_block` | Black ribbed/checkered block | reconstructed_from_reference / CC0-1.0 (project-generated) | 0.045 × 0.045 × 0.032 | 0.03 | convex_hull | 864 | mujoco_load_and_drop_smoke_validated |
| `block_cube_blue` | Blue wooden cube | procedural_primitive / CC0-1.0 (project-generated) | 0.040 × 0.040 × 0.040 | 0.045 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `block_cube_green` | Green wooden cube | procedural_primitive / CC0-1.0 (project-generated) | 0.040 × 0.040 × 0.040 | 0.045 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `block_cube_red` | Red wooden cube | procedural_primitive / CC0-1.0 (project-generated) | 0.040 × 0.040 × 0.040 | 0.045 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `block_cube_white` | White wooden cube | procedural_primitive / CC0-1.0 (project-generated) | 0.040 × 0.040 × 0.040 | 0.045 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `block_cube_yellow` | Yellow wooden cube | procedural_primitive / CC0-1.0 (project-generated) | 0.040 × 0.040 × 0.040 | 0.045 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `blue_dimpled_block` | Blue 3D-printed dimpled square block | reconstructed_from_reference / CC0-1.0 (project-generated) | 0.046 × 0.046 × 0.026 | 0.032 | convex_hull | 1916 | mujoco_load_and_drop_smoke_validated |
| `blue_fan_frame` | Blue 3D-printed oval fan frame | reconstructed_from_reference / CC0-1.0 (project-generated) | 0.100 × 0.064 × 0.012 | 0.026 | compound_primitives | 2768 | mujoco_load_and_drop_smoke_validated |
| `blue_oval_container` | Blue 3D-printed oval open container/ring | reconstructed_from_reference / CC0-1.0 (project-generated) | 0.096 × 0.066 × 0.038 | 0.03 | compound_primitives | 1344 | mujoco_load_and_drop_smoke_validated |
| `blue_plastic_clip` | Blue plastic loop clip | reconstructed_from_reference / CC0-1.0 (project-generated) | 0.078 × 0.048 × 0.017 | 0.02 | compound_primitives | 1080 | mujoco_load_and_drop_smoke_validated |
| `bottle_water` | Water bottle | procedural_primitive / CC0-1.0 (project-generated) | 0.064 × 0.064 × 0.234 | 0.35 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `bowl_ceramic` | Ceramic bowl | procedural_primitive / CC0-1.0 (project-generated) | 0.180 × 0.180 × 0.052 | 0.35 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `bracket_l_steel` | L-shaped steel bracket | procedural_primitive / CC0-1.0 (project-generated) | 0.060 × 0.074 × 0.070 | 0.22 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `breaker_panel_8way` | 8-way breaker panel fixture | procedural_primitive / CC0-1.0 (project-generated) | 0.420 × 0.300 × 0.023 | 1.2 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `brown_slotted_cup` | Terracotta/brown slotted cylindrical cup | reconstructed_from_reference / CC0-1.0 (project-generated) | 0.062 × 0.062 × 0.056 | 0.042 | compound_primitives | 1928 | mujoco_load_and_drop_smoke_validated |
| `cabinet_hinged_door_fixture` | Mini hinged-door cabinet fixture | procedural_primitive / CC0-1.0 (project-generated) | 0.260 × 0.229 × 0.300 | 2.2 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `cable_channel_fixture` | Cable management channel fixture | procedural_primitive / CC0-1.0 (project-generated) | 0.440 × 0.100 × 0.055 | 0.45 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `cable_tie_pack` | Cable tie pack | procedural_primitive / CC0-1.0 (project-generated) | 0.160 × 0.060 × 0.016 | 0.05 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `cardboard_tray_box` | Open cardboard accessory box | reconstructed_from_reference / CC0-1.0 (project-generated) | 0.250 × 0.232 × 0.205 | 0.12 | compound_primitives | 648 | mujoco_load_and_drop_smoke_validated |
| `ceramic_mug` | Ceramic mug with handle | library_object / CC0-1.0 (project-generated) | 0.118 × 0.082 × 0.092 | 0.28 | compound_primitives | 2102 | mujoco_load_and_drop_smoke_validated |
| `cereal_box` | Cereal box | procedural_primitive / CC0-1.0 (project-generated) | 0.078 × 0.190 × 0.280 | 0.38 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `circuit_breaker_20a` | 20A circuit breaker | procedural_primitive / CC0-1.0 (project-generated) | 0.035 × 0.034 × 0.071 | 0.05 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `circuit_breaker_double` | Double-pole circuit breaker | procedural_primitive / CC0-1.0 (project-generated) | 0.050 × 0.046 × 0.071 | 0.05 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `clamp_c` | C-clamp | procedural_primitive / CC0-1.0 (project-generated) | 0.080 × 0.199 × 0.090 | 0.55 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `closed_laptop` | Closed dark-grey laptop | reconstructed_from_reference / CC0-1.0 (project-generated) | 0.330 × 0.230 × 0.021 | 1.35 | convex_hull | 592 | mujoco_load_and_drop_smoke_validated |
| `cloth_small_yellow` | Small yellow cloth | procedural_primitive / CC0-1.0 (project-generated) | 0.160 × 0.160 × 0.008 | 0.06 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `cloth_square_unfolded` | Unfolded cloth square | procedural_primitive / CC0-1.0 (project-generated) | 0.300 × 0.300 × 0.005 | 0.15 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `coin_stack` | Stack of coins | procedural_primitive / CC0-1.0 (project-generated) | 0.024 × 0.024 × 0.006 | 0.022 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `computer_case_open` | Open PC case fixture | procedural_primitive / CC0-1.0 (project-generated) | 0.473 × 0.323 × 0.457 | 4.5 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `console_cable_rj45_usb` | USB-to-console cable | procedural_primitive / CC0-1.0 (project-generated) | 0.326 × 0.017 × 0.022 | 0.045 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `conveyor_roller_fixture` | Roller conveyor section fixture | procedural_primitive / CC0-1.0 (project-generated) | 0.500 × 0.260 × 0.078 | 3.5 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `cpu_processor` | CPU processor | procedural_primitive / CC0-1.0 (project-generated) | 0.045 × 0.045 × 0.009 | 0.045 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `cylinder_wood` | Wooden cylinder | procedural_primitive / CC0-1.0 (project-generated) | 0.044 × 0.044 × 0.090 | 0.06 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `dac_cable_sfp` | SFP+ DAC cable | procedural_primitive / CC0-1.0 (project-generated) | 0.270 × 0.016 × 0.020 | 0.07 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `dc_power_panel` | DC barrel-jack power panel | procedural_primitive / CC0-1.0 (project-generated, no third-party mesh data) | 0.072 × 0.063 × 0.024 | 0.08 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `din_rail_section` | DIN rail section (35 mm) | procedural_primitive / CC0-1.0 (project-generated, no third-party mesh data) | 0.236 × 0.063 × 0.017 | 0.18 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `drawer_unit_small` | Small drawer unit fixture | procedural_primitive / CC0-1.0 (project-generated) | 0.240 × 0.227 × 0.180 | 1.6 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `electronics_bench_mat` | Anti-static bench mat | procedural_primitive / CC0-1.0 (project-generated) | 0.550 × 0.380 × 0.012 | 1.1 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `emergency_stop_button` | Emergency stop button | procedural_primitive / CC0-1.0 (project-generated) | 0.080 × 0.064 × 0.078 | 0.14 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `ethernet_cable_1m` | Ethernet patch cable 1 m (straight) | procedural_primitive / CC0-1.0 (project-generated) | 0.342 × 0.016 × 0.022 | 0.05 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `ethernet_cable_coiled` | Coiled Ethernet patch cable | procedural_primitive / CC0-1.0 (project-generated) | 0.178 × 0.079 × 0.022 | 0.06 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `ethernet_cable_red_1m` | Ethernet patch cable 1 m (red) | procedural_primitive / CC0-1.0 (project-generated) | 0.342 × 0.016 × 0.022 | 0.05 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `ethernet_cable_yellow_1m` | Ethernet patch cable 1 m (yellow) | procedural_primitive / CC0-1.0 (project-generated) | 0.342 × 0.016 × 0.022 | 0.05 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `ext_cardboard_box_01` | Cardboard Box 01 | polyhaven_cc0 / CC0 1.0; author Rahul Chaudhary | 0.387 × 0.516 × 0.342 | 1.0 | convex_hull | 16952 | mujoco_load_and_drop_smoke_validated |
| `ext_ceramic_pot` | Ceramic Pot | polyhaven_cc0 / CC0 1.0; author Aron Łyczek | 0.295 × 0.226 × 0.167 | 1.0 | convex_hull | 3592 | mujoco_load_and_drop_smoke_validated |
| `ext_classic_laptop` | Classic Laptop | polyhaven_cc0 / CC0 1.0; author Arrangemonk | 0.339 × 0.253 × 0.282 | 1.0 | convex_hull | 14450 | mujoco_load_and_drop_smoke_validated |
| `ext_clipboard` | Clipboard | polyhaven_cc0 / CC0 1.0; author ProgrammerOnCoffee | 0.229 × 0.337 × 0.042 | 1.0 | convex_hull | 6176 | mujoco_load_and_drop_smoke_validated |
| `ext_desk_lamp_arm_01` | Desk Lamp Arm 01 | polyhaven_cc0 / CC0 1.0; author Kuutti Siitonen, Yann Kervran | 0.111 × 0.338 × 0.491 | 4.0 | convex_hull | 24102 | mujoco_load_and_drop_smoke_validated |
| `ext_dining_chair_02` | Dining Chair 02 | polyhaven_cc0 / CC0 1.0; author James Ray Cock | 0.434 × 0.576 × 0.973 | 4.0 | compound_primitives | 22013 | mujoco_load_and_drop_smoke_validated |
| `ext_office_notepads` | Office Notepads | polyhaven_cc0 / CC0 1.0; author Ulan Cabanilla | 0.551 × 0.330 × 0.011 | 1.0 | convex_hull | 666 | mujoco_load_and_drop_smoke_validated |
| `ext_plastic_container` | Plastic Container | polyhaven_cc0 / CC0 1.0; author PierreB3D | 0.537 × 0.376 × 0.258 | 4.0 | convex_hull | 4070 | mujoco_load_and_drop_smoke_validated |
| `fiber_patch_cable_lc` | LC fiber patch cable | procedural_primitive / CC0-1.0 (project-generated) | 0.322 × 0.020 × 0.016 | 0.025 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `fiducial_marker` | Fiducial marker tile (AprilTag-style) | reconstructed_from_reference / CC0-1.0 (project-generated) | 0.060 × 0.060 × 0.002 | 0.004 | compound_primitives | 12 | mujoco_load_and_drop_smoke_validated |
| `flange_plate` | Steel flange plate | procedural_primitive / CC0-1.0 (project-generated) | 0.100 × 0.100 × 0.025 | 0.35 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `folded_towl_cloth` | Folded cloth towel | procedural_primitive / CC0-1.0 (project-generated) | 0.222 × 0.160 × 0.016 | 0.18 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `fork_dinner` | Dinner fork | procedural_primitive / CC0-1.0 (project-generated) | 0.180 × 0.026 × 0.004 | 0.042 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `gear_spur` | Spur gear | procedural_primitive / CC0-1.0 (project-generated) | 0.090 × 0.090 × 0.024 | 0.18 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `glass_tumbler` | Glass tumbler | procedural_primitive / CC0-1.0 (project-generated) | 0.068 × 0.068 × 0.100 | 0.18 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `gold_spool_bushing` | Gold/tan spool bushing with central hole | reconstructed_from_reference / CC0-1.0 (project-generated) | 0.048 × 0.048 × 0.028 | 0.022 | compound_primitives | 2512 | mujoco_load_and_drop_smoke_validated |
| `gpu_card` | PCIe graphics card | procedural_primitive / CC0-1.0 (project-generated) | 0.290 × 0.122 × 0.078 | 0.85 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `green_hook_clip` | Green 3D-printed hook clip | reconstructed_from_reference / CC0-1.0 (project-generated) | 0.099 × 0.036 × 0.010 | 0.015 | compound_primitives | 712 | mujoco_load_and_drop_smoke_validated |
| `grey_angle_bracket` | Grey 3D-printed right-angle gusset bracket | reconstructed_from_reference / CC0-1.0 (project-generated) | 0.062 × 0.061 × 0.050 | 0.028 | compound_primitives | 620 | mujoco_load_and_drop_smoke_validated |
| `grey_square_block` | Grey 3D-printed square block | reconstructed_from_reference / CC0-1.0 (project-generated) | 0.044 × 0.044 × 0.022 | 0.03 | convex_hull | 108 | mujoco_load_and_drop_smoke_validated |
| `hammer_claw` | Claw hammer | procedural_primitive / CC0-1.0 (project-generated) | 0.330 × 0.137 × 0.044 | 0.48 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `hardcover_book` | Hardcover book | library_object / CC0-1.0 (project-generated) | 0.221 × 0.155 × 0.026 | 0.45 | convex_hull | 432 | mujoco_load_and_drop_smoke_validated |
| `hdd_3_5` | 3.5-inch hard drive | procedural_primitive / CC0-1.0 (project-generated) | 0.102 × 0.165 × 0.029 | 0.45 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `headphone_plug_35mm` | 3.5 mm TRS headphone plug with cable | procedural_primitive / CC0-1.0 (project-generated, no third-party mesh data) | 0.134 × 0.028 × 0.008 | 0.02 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `hex_key_set` | Hex key set | procedural_primitive / CC0-1.0 (project-generated) | 0.145 × 0.035 × 0.020 | 0.09 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `hinge_butt` | Butt hinge | procedural_primitive / CC0-1.0 (project-generated) | 0.106 × 0.024 × 0.014 | 0.06 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `hook_wall` | Adhesive wall hook | procedural_primitive / CC0-1.0 (project-generated) | 0.040 × 0.037 × 0.040 | 0.02 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `jar_glass` | Glass jar with lid | procedural_primitive / CC0-1.0 (project-generated) | 0.096 × 0.096 × 0.128 | 0.42 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `jar_lid_separate` | Loose jar lid | procedural_primitive / CC0-1.0 (project-generated) | 0.096 × 0.096 × 0.020 | 0.06 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `junction_box_open` | Open junction box | procedural_primitive / CC0-1.0 (project-generated) | 0.140 × 0.110 × 0.068 | 0.35 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `kettle_small` | Small electric kettle | procedural_primitive / CC0-1.0 (project-generated) | 0.220 × 0.164 × 0.198 | 0.85 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `key_ring` | Key ring with keys | procedural_primitive / CC0-1.0 (project-generated) | 0.069 × 0.028 × 0.004 | 0.025 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `keystone_patch_module` | Keystone jack module | procedural_primitive / CC0-1.0 (project-generated) | 0.141 × 0.089 × 0.024 | 0.012 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `kitchen_sponge` | Yellow/green kitchen sponge (soft contact representation) | reconstructed_from_reference / CC0-1.0 (project-generated) | 0.090 × 0.060 × 0.026 | 0.012 | convex_hull | 296 | mujoco_load_and_drop_smoke_validated |
| `lab_pipette` | Lab pipette | procedural_primitive / CC0-1.0 (project-generated) | 0.028 × 0.028 × 0.195 | 0.055 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `lab_rack_tubes` | Test tube rack | procedural_primitive / CC0-1.0 (project-generated) | 0.150 × 0.060 × 0.100 | 0.18 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `lab_sample_vial` | Sample vial | procedural_primitive / CC0-1.0 (project-generated) | 0.036 × 0.036 × 0.078 | 0.035 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `m2_ssd_stick` | M.2 NVMe SSD | procedural_primitive / CC0-1.0 (project-generated) | 0.089 × 0.022 × 0.006 | 0.008 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `m2_standoff_screw` | M.2 standoff screw | procedural_primitive / CC0-1.0 (project-generated) | 0.008 × 0.008 × 0.008 | 0.001 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `marker_pen` | Dry-erase marker | procedural_primitive / CC0-1.0 (project-generated) | 0.152 × 0.020 × 0.020 | 0.018 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `measuring_cup_pitcher` | Measuring cup / pitcher | procedural_primitive / CC0-1.0 (project-generated) | 0.153 × 0.100 × 0.131 | 0.24 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `mechanical_assembly_jig` | Assembly jig base | procedural_primitive / CC0-1.0 (project-generated) | 0.420 × 0.280 × 0.043 | 2.2 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `motherboard_atx` | ATX motherboard | procedural_primitive / CC0-1.0 (project-generated) | 0.305 × 0.266 × 0.043 | 0.72 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `mounting_plate_parts` | Mounting plate with hole pattern | procedural_primitive / CC0-1.0 (project-generated) | 0.120 × 0.080 × 0.019 | 0.3 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `mug_handle_white` | White ceramic mug | procedural_primitive / CC0-1.0 (project-generated) | 0.119 × 0.080 × 0.090 | 0.3 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `multimeter_handheld` | Handheld digital multimeter | procedural_primitive / CC0-1.0 (project-generated) | 0.086 × 0.040 × 0.159 | 0.28 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `narrow_passage_partition` | Narrow passage partition fixture | procedural_primitive / CC0-1.0 (project-generated) | 0.420 × 0.260 × 0.181 | 1.4 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `network_switch_16port` | 16-port network switch | procedural_primitive / CC0-1.0 (project-generated) | 0.502 × 0.211 × 0.049 | 2.2 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `network_switch_8port` | 8-port managed network switch | procedural_primitive / CC0-1.0 (project-generated) | 0.322 × 0.171 × 0.049 | 1.1 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `notebook_small` | Small notebook | procedural_primitive / CC0-1.0 (project-generated) | 0.144 × 0.198 × 0.024 | 0.18 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `nvme_ssd_module` | M.2 NVMe SSD module (2280) | procedural_primitive / CC0-1.0 (project-generated, no third-party mesh data) | 0.085 × 0.022 × 0.004 | 0.008 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `nvme_usb_enclosure` | NVMe USB-C enclosure (M.2 SSD) | procedural_primitive / CC0-1.0 (project-generated, no third-party mesh data) | 0.115 × 0.041 × 0.016 | 0.07 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `orange_disc` | Orange 3D-printed stepped disc | reconstructed_from_reference / CC0-1.0 (project-generated) | 0.082 × 0.082 × 0.018 | 0.04 | convex_hull | 1432 | mujoco_load_and_drop_smoke_validated |
| `parts_tray_small` | Small parts tray | procedural_primitive / CC0-1.0 (project-generated) | 0.141 × 0.101 × 0.033 | 0.08 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `patch_panel_12port` | 12-port patch panel | procedural_primitive / CC0-1.0 (project-generated) | 0.502 × 0.124 × 0.049 | 0.9 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `patch_panel_24port` | 24-port patch panel | procedural_primitive / CC0-1.0 (project-generated) | 0.502 × 0.124 × 0.049 | 1.1 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `pcb_board_small` | Small PCB assembly board | procedural_primitive / CC0-1.0 (project-generated, no third-party mesh data) | 0.092 × 0.060 × 0.008 | 0.028 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `pcb_enclosure_base` | PCB enclosure base (open, mounting posts) | procedural_primitive / CC0-1.0 (project-generated, no third-party mesh data) | 0.127 × 0.105 × 0.034 | 0.075 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `pcb_snap_case_lid` | PCB enclosure snap-fit lid | procedural_primitive / CC0-1.0 (project-generated, no third-party mesh data) | 0.132 × 0.102 × 0.027 | 0.045 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `pcie_card_generic` | Generic PCIe expansion card | procedural_primitive / CC0-1.0 (project-generated) | 0.180 × 0.108 × 0.051 | 0.14 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `pcie_nic_card` | PCIe network interface card | procedural_primitive / CC0-1.0 (project-generated) | 0.210 × 0.108 × 0.051 | 0.16 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `pcie_power_cable` | PCIe 8-pin power cable | procedural_primitive / CC0-1.0 (project-generated) | 0.306 × 0.027 × 0.015 | 0.065 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `pdu_1u_8outlet` | Rack PDU 8-outlet | procedural_primitive / CC0-1.0 (project-generated) | 0.552 × 0.065 × 0.049 | 2.4 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `pdu_vertical_6outlet` | Vertical rack PDU 6-outlet | procedural_primitive / CC0-1.0 (project-generated) | 0.411 × 0.065 × 0.049 | 1.4 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `peg_plastic` | Cylindrical peg | procedural_primitive / CC0-1.0 (project-generated) | 0.070 × 0.024 × 0.024 | 0.018 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `pegboard_tools_panel` | Pegboard tool panel fixture | procedural_primitive / CC0-1.0 (project-generated) | 0.550 × 0.180 × 0.440 | 2.5 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `pencil_wood` | Wooden pencil | procedural_primitive / CC0-1.0 (project-generated) | 0.185 × 0.007 × 0.007 | 0.008 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `pillow_mini` | Mini cushion | procedural_primitive / CC0-1.0 (project-generated) | 0.224 × 0.160 × 0.055 | 0.28 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `pipe_elbow` | 90-degree pipe elbow | procedural_primitive / CC0-1.0 (project-generated) | 0.080 × 0.040 × 0.080 | 0.16 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `pipe_flange_pair` | Pipe flange pair | procedural_primitive / CC0-1.0 (project-generated) | 0.080 × 0.080 × 0.080 | 0.42 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `pipe_segment` | Pipe segment | procedural_primitive / CC0-1.0 (project-generated) | 0.176 × 0.044 × 0.044 | 0.28 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `pipe_tee` | Pipe tee fitting | procedural_primitive / CC0-1.0 (project-generated) | 0.140 × 0.032 × 0.070 | 0.18 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `plate_dinner` | Dinner plate | procedural_primitive / CC0-1.0 (project-generated) | 0.270 × 0.270 × 0.013 | 0.32 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `pliers_combination` | Combination pliers | procedural_primitive / CC0-1.0 (project-generated) | 0.193 × 0.076 × 0.016 | 0.21 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `power_cable_extension` | Extension cord | procedural_primitive / CC0-1.0 (project-generated) | 0.398 × 0.026 × 0.029 | 0.16 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `power_cable_iec` | IEC power cable | procedural_primitive / CC0-1.0 (project-generated) | 0.367 × 0.026 × 0.029 | 0.12 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `power_plug_eu` | EU Schuko power plug | procedural_primitive / CC0-1.0 (project-generated) | 0.040 × 0.144 × 0.036 | 0.055 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `power_plug_iec_c13` | IEC C13 power connector | procedural_primitive / CC0-1.0 (project-generated) | 0.038 × 0.124 × 0.032 | 0.055 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `power_plug_iec_c19` | IEC C19 power connector | procedural_primitive / CC0-1.0 (project-generated) | 0.038 × 0.124 × 0.032 | 0.055 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `power_plug_us` | US/NEMA power plug | procedural_primitive / CC0-1.0 (project-generated) | 0.038 × 0.141 × 0.032 | 0.055 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `power_strip_4outlet` | 4-outlet power strip with switches | procedural_primitive / CC0-1.0 (project-generated) | 0.371 × 0.065 × 0.049 | 0.45 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `power_strip_6outlet` | 6-outlet power strip | procedural_primitive / CC0-1.0 (project-generated) | 0.452 × 0.065 × 0.049 | 0.65 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `precision_screwdriver` | Precision electronics screwdriver | procedural_primitive / CC0-1.0 (project-generated) | 0.157 × 0.016 × 0.016 | 0.035 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `probe_lead_pair` | Multimeter probe lead pair | procedural_primitive / CC0-1.0 (project-generated) | 0.124 × 0.042 × 0.012 | 0.045 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `psu_atx` | ATX power supply unit | procedural_primitive / CC0-1.0 (project-generated) | 0.153 × 0.253 × 0.097 | 1.6 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `pulley_grooved` | Grooved pulley | procedural_primitive / CC0-1.0 (project-generated) | 0.090 × 0.090 × 0.030 | 0.14 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `purple_snap_frame` | Purple 3D-printed rectangular snap frame with ring cut-outs | reconstructed_from_reference / CC0-1.0 (project-generated) | 0.098 × 0.064 × 0.008 | 0.018 | compound_primitives | 2448 | mujoco_load_and_drop_smoke_validated |
| `push_button` | Green push button | procedural_primitive / CC0-1.0 (project-generated) | 0.045 × 0.032 × 0.038 | 0.05 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `ram_stick_ddr` | DDR RAM module | procedural_primitive / CC0-1.0 (project-generated) | 0.133 × 0.033 × 0.012 | 0.02 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `red_gift_box` | Red patterned gift box | reconstructed_from_reference / CC0-1.0 (project-generated) | 0.162 × 0.162 × 0.160 | 0.16 | convex_hull | 216 | mujoco_load_and_drop_smoke_validated |
| `rocker_switch` | Rocker power switch | procedural_primitive / CC0-1.0 (project-generated) | 0.050 × 0.031 × 0.026 | 0.05 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `router_4port` | Router with 4 LAN ports and antennas | procedural_primitive / CC0-1.0 (project-generated) | 0.282 × 0.151 × 0.040 | 0.45 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `safety_goggles` | Safety goggles | procedural_primitive / CC0-1.0 (project-generated) | 0.160 × 0.140 × 0.014 | 0.06 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `sata_cable_data` | SATA data cable | procedural_primitive / CC0-1.0 (project-generated) | 0.330 × 0.026 × 0.013 | 0.035 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `sata_power_cable` | SATA power cable | procedural_primitive / CC0-1.0 (project-generated) | 0.250 × 0.111 × 0.011 | 0.055 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `scoop_plastic` | Plastic scoop | procedural_primitive / CC0-1.0 (project-generated) | 0.180 × 0.060 × 0.040 | 0.085 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `screw_m3` | M3 machine screw | procedural_primitive / CC0-1.0 (project-generated) | 0.011 × 0.011 × 0.015 | 0.004 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `screw_m4` | M4 machine screw | procedural_primitive / CC0-1.0 (project-generated) | 0.014 × 0.014 × 0.020 | 0.006 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `screw_m6_hex` | M6 hex bolt | procedural_primitive / CC0-1.0 (project-generated) | 0.019 × 0.019 × 0.029 | 0.012 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `screwdriver_phillips` | Phillips screwdriver | procedural_primitive / CC0-1.0 (project-generated) | 0.225 × 0.028 × 0.028 | 0.105 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `screwdriver_slotted` | Slotted flathead screwdriver | procedural_primitive / CC0-1.0 (project-generated) | 0.213 × 0.028 × 0.028 | 0.1 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `scrub_brush` | Dish scrub brush | procedural_primitive / CC0-1.0 (project-generated) | 0.180 × 0.045 × 0.044 | 0.11 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `sd_card` | SD memory card | procedural_primitive / CC0-1.0 (project-generated) | 0.032 × 0.025 × 0.003 | 0.003 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `sensor_pod` | Generic stereo sensor pod (white/black, dual lenses) | reconstructed_from_reference / CC0-1.0 (project-generated) | 0.032 × 0.032 × 0.011 | 0.018 | compound_primitives | 1216 | mujoco_load_and_drop_smoke_validated |
| `server_rack_1u` | 1U rack server (4 RJ45 ports) | procedural_primitive / CC0-1.0 (project-generated) | 0.502 × 0.331 × 0.049 | 4.5 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `server_rack_2u` | 2U rack server (8 RJ45 + 2 SFP) | procedural_primitive / CC0-1.0 (project-generated) | 0.502 × 0.351 × 0.092 | 7.0 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `server_rack_cabinet` | Open server rack cabinet | procedural_primitive / CC0-1.0 (project-generated) | 0.560 × 0.460 × 0.815 | 14.0 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `sfp_switch_module` | SFP switch module insert | procedural_primitive / CC0-1.0 (project-generated) | 0.164 × 0.138 × 0.027 | 0.06 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `shaft_keyed` | Keyed drive shaft | procedural_primitive / CC0-1.0 (project-generated) | 0.160 × 0.040 × 0.040 | 0.22 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `shipping_box_large` | Large cardboard shipping box | procedural_primitive / CC0-1.0 (project-generated) | 0.342 × 0.260 × 0.222 | 1.3 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `shipping_box_small` | Small cardboard shipping box | procedural_primitive / CC0-1.0 (project-generated) | 0.182 × 0.140 × 0.102 | 0.32 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `smartphone_flat` | Smartphone (flat, screen up) | procedural_primitive / CC0-1.0 (project-generated, no third-party mesh data) | 0.150 × 0.075 × 0.011 | 0.185 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `snack_bar_wrapped` | Wrapped snack bar | procedural_primitive / CC0-1.0 (project-generated) | 0.132 × 0.036 × 0.019 | 0.04 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `snack_pouch` | Snack pouch | procedural_primitive / CC0-1.0 (project-generated) | 0.124 × 0.180 × 0.046 | 0.12 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `solder_reel` | Solder reel | procedural_primitive / CC0-1.0 (project-generated) | 0.064 × 0.064 × 0.020 | 0.08 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `soldering_iron` | Soldering iron | procedural_primitive / CC0-1.0 (project-generated) | 0.230 × 0.028 × 0.028 | 0.12 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `soup_spoon` | Soup spoon | procedural_primitive / CC0-1.0 (project-generated) | 0.200 × 0.060 × 0.008 | 0.045 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `sponge_scrub` | Kitchen sponge | procedural_primitive / CC0-1.0 (project-generated) | 0.092 × 0.062 × 0.030 | 0.015 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `spring_compression` | Compression spring | procedural_primitive / CC0-1.0 (project-generated) | 0.060 × 0.038 × 0.038 | 0.035 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `ssd_2_5` | 2.5-inch SSD | procedural_primitive / CC0-1.0 (project-generated) | 0.070 × 0.111 × 0.010 | 0.055 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `stacking_cup_blue` | Stackable cup (blue) | procedural_primitive / CC0-1.0 (project-generated, no third-party mesh data) | 0.084 × 0.084 × 0.091 | 0.045 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `stacking_cup_red` | Stackable cup (red) | procedural_primitive / CC0-1.0 (project-generated, no third-party mesh data) | 0.084 × 0.084 × 0.091 | 0.045 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `stacking_cup_white` | Stackable cup (white) | procedural_primitive / CC0-1.0 (project-generated, no third-party mesh data) | 0.084 × 0.084 × 0.091 | 0.045 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `stacking_cup_yellow` | Stackable cup (yellow) | procedural_primitive / CC0-1.0 (project-generated, no third-party mesh data) | 0.084 × 0.084 × 0.091 | 0.045 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `standoff_hex` | Hex standoff | procedural_primitive / CC0-1.0 (project-generated) | 0.012 × 0.012 × 0.014 | 0.004 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `storage_bin_red` | Red storage bin | procedural_primitive / CC0-1.0 (project-generated) | 0.221 × 0.161 × 0.093 | 0.3 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `storage_bin_small` | Small storage bin | procedural_primitive / CC0-1.0 (project-generated) | 0.221 × 0.161 × 0.093 | 0.3 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `table_button_box` | Raised tabletop push-button box | procedural_primitive / CC0-1.0 (project-generated, no third-party mesh data) | 0.070 × 0.066 × 0.063 | 0.16 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `tactile_button_flat` | Flat tactile tabletop button | procedural_primitive / CC0-1.0 (project-generated, no third-party mesh data) | 0.040 × 0.040 × 0.012 | 0.02 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `tape_measure` | Tape measure | procedural_primitive / CC0-1.0 (project-generated) | 0.073 × 0.065 × 0.035 | 0.16 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `terminal_block_12way` | 12-way terminal block | procedural_primitive / CC0-1.0 (project-generated) | 0.120 × 0.032 × 0.028 | 0.04 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `terminal_block_din_4way` | DIN terminal block (4-way screw) | procedural_primitive / CC0-1.0 (project-generated, no third-party mesh data) | 0.049 × 0.034 × 0.038 | 0.032 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `toggle_switch` | Toggle switch | procedural_primitive / CC0-1.0 (project-generated) | 0.045 × 0.028 × 0.050 | 0.05 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `tray_organizer` | Open tray organizer | procedural_primitive / CC0-1.0 (project-generated) | 0.300 × 0.200 × 0.044 | 0.25 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `tv_remote` | Black TV remote control | reconstructed_from_reference / CC0-1.0 (project-generated) | 0.170 × 0.046 × 0.018 | 0.1 | convex_hull | 1560 | mujoco_load_and_drop_smoke_validated |
| `tweezers_precision` | Precision tweezers | procedural_primitive / CC0-1.0 (project-generated) | 0.120 × 0.020 × 0.004 | 0.02 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `usb_cable_ab` | USB-A to USB-B cable | procedural_primitive / CC0-1.0 (project-generated) | 0.325 × 0.022 × 0.019 | 0.045 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `usb_cable_usbc` | USB-C cable | procedural_primitive / CC0-1.0 (project-generated) | 0.301 × 0.016 × 0.012 | 0.035 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `usb_charger_brick` | USB wall charger brick (USB-A + USB-C) | procedural_primitive / CC0-1.0 (project-generated, no third-party mesh data) | 0.052 × 0.057 × 0.026 | 0.085 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `usb_flash_drive` | USB flash drive | procedural_primitive / CC0-1.0 (project-generated) | 0.076 × 0.017 × 0.011 | 0.01 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `usb_hub_4port` | 4-port USB hub | procedural_primitive / CC0-1.0 (project-generated) | 0.164 × 0.089 × 0.024 | 0.06 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `usb_hub_tight_4port` | Compact 4-port USB hub (tight port spacing) | procedural_primitive / CC0-1.0 (project-generated, no third-party mesh data) | 0.097 × 0.038 × 0.016 | 0.055 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `utility_knife` | Utility knife | procedural_primitive / CC0-1.0 (project-generated) | 0.177 × 0.025 × 0.019 | 0.075 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `valve_ball_handle` | Ball valve with lever handle | procedural_primitive / CC0-1.0 (project-generated) | 0.115 × 0.052 × 0.070 | 0.32 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `vise_bench` | Bench vise | procedural_primitive / CC0-1.0 (project-generated) | 0.160 × 0.200 × 0.095 | 3.0 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `wall_outlet_duplex` | Duplex wall outlet plate | procedural_primitive / CC0-1.0 (project-generated) | 0.092 × 0.019 × 0.118 | 0.12 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `wall_outlet_quad` | Quad wall outlet plate | procedural_primitive / CC0-1.0 (project-generated) | 0.170 × 0.019 × 0.118 | 0.12 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `water_cup_foil_lid` | Peeled foil lid for water cup | reconstructed_from_reference / CC0-1.0 (project-generated) | 0.072 × 0.072 × 0.026 | 0.002 | convex_hull | 768 | mujoco_load_and_drop_smoke_validated |
| `water_cup_open` | Open plastic water cup with blue label | reconstructed_from_reference / CC0-1.0 (project-generated) | 0.074 × 0.074 × 0.089 | 0.012 | compound_primitives | 1422 | mujoco_load_and_drop_smoke_validated |
| `white_elbow_pipe` | White 90-degree elbow pipe | reconstructed_from_reference / CC0-1.0 (project-generated) | 0.068 × 0.068 × 0.046 | 0.045 | compound_primitives | 1532 | mujoco_load_and_drop_smoke_validated |
| `wire_segment_short` | Short stripped wire segment | procedural_primitive / CC0-1.0 (project-generated) | 0.136 × 0.004 × 0.004 | 0.005 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `wire_spool_black` | Black hookup wire spool | procedural_primitive / CC0-1.0 (project-generated) | 0.090 × 0.090 × 0.030 | 0.09 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `wire_spool_red` | Red hookup wire spool | procedural_primitive / CC0-1.0 (project-generated) | 0.090 × 0.090 × 0.030 | 0.09 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |
| `wrench_adjustable` | Adjustable wrench | procedural_primitive / CC0-1.0 (project-generated) | 0.220 × 0.074 × 0.016 | 0.26 | compound_primitives | 0 | mujoco_load_and_drop_smoke_validated |

All mass/friction/inertia values are **engineering estimates** stored under `physical_properties.status = "estimated"`; they are not measured values. External Poly Haven models were rescaled/recentred and given convex-hull or coarse compound-box colliders; see `external_assets.md` and per-asset `blender_meta.json`.

## 4. Generated Rooms

| ID | Style | W×D×H (m) | Wall / floor / ceiling | Lighting | Openings | Scenes | Status |
|---|---|---|---|---|---|---|---|
| `room_bench_conference_cable_table` | wide_open_room | 6.00 × 3.70 × 2.90 | wall_white / floor_tile / ceiling_white | office_daylight | door:left, window:back | `bench_conference_cable_table` | mujoco_load_validated |
| `room_bench_curved_desk_reference` | small_office | 3.80 × 3.60 × 2.70 | wall_white / floor_tile / ceiling_white | office_daylight | door:right, window:back | `bench_curved_desk_reference` | mujoco_load_validated |
| `room_bench_dark_reflective_objects` | dark_studio | 4.00 × 3.60 × 2.80 | wall_dark / floor_wood / ceiling_grey | dramatic_side | door:front, window:left | `bench_dark_reflective_objects` | mujoco_load_validated |
| `room_bench_lab_bench_similar_greys` | storage_room | 4.00 × 3.40 × 2.80 | wall_offwhite / floor_granite / ceiling_grey | lab_bright | door:front, window:left | `bench_lab_bench_similar_greys` | mujoco_load_validated |
| `room_bench_multi_camera_angles` | classroom | 5.60 × 4.40 × 3.00 | wall_plaster / floor_tile / ceiling_white | lab_bright | door:left, window:back | `bench_multi_camera_angles` | mujoco_load_validated |
| `room_bench_narrow_room_small_desk` | narrow_room | 2.70 × 4.40 × 2.60 | wall_white / floor_carpet / ceiling_white | overcast | door:back, window:right | `bench_narrow_room_small_desk` | mujoco_load_validated |
| `room_bench_near_edge_objects` | office_meeting | 4.20 × 3.60 × 2.75 | wall_plaster / floor_wood / ceiling_white | office_warm | door:right, window:left | `bench_near_edge_objects` | mujoco_load_validated |
| `room_bench_occlusion_clutter` | lab_room | 4.80 × 4.00 × 3.00 | wall_white / floor_tile / ceiling_grey | lab_bright | door:front, window:left | `bench_occlusion_clutter` | mujoco_load_validated |
| `room_bench_round_table_manipulation` | home_dining | 4.20 × 3.60 × 2.70 | wall_warm / floor_wood / ceiling_white | office_warm | door:left, window:right | `bench_round_table_manipulation` | mujoco_load_validated |
| `room_bench_similar_blue_clutter` | office_meeting | 4.40 × 3.70 × 2.80 | wall_white / floor_tile / ceiling_white | office_daylight | door:left, window:right | `bench_similar_blue_clutter` | mujoco_load_validated |
| `room_bench_thin_flat_objects` | office_meeting | 4.40 × 3.80 × 2.80 | wall_offwhite / floor_carpet / ceiling_white | overcast | door:front, window:right | `bench_thin_flat_objects` | mujoco_load_validated |
| `room_bench_white_logo_reference` | office_meeting | 4.20 × 3.60 × 2.80 | wall_white / floor_carpet / ceiling_white | office_daylight | door:front, window:back | `bench_white_logo_reference` | mujoco_load_validated |
| `room_rnd_01` | office_meeting | 4.75 × 3.57 × 2.74 | wall_offwhite / floor_wood / ceiling_white | overcast | door:right, window:back | `rnd_01_a`, `rnd_01_b` | mujoco_load_validated |
| `room_rnd_02` | small_office | 2.99 × 2.96 × 2.57 | wall_white / floor_wood / ceiling_white | overcast | door:right, window:left | `rnd_02_a`, `rnd_02_b` | mujoco_load_validated |
| `room_rnd_03` | lab_room | 4.55 × 4.36 × 2.96 | wall_white / floor_granite / ceiling_grey | lab_bright | door:front, window:right | `rnd_03_a`, `rnd_03_b` | mujoco_load_validated |
| `room_rnd_04` | narrow_room | 2.94 × 5.02 × 2.77 | wall_sage / floor_carpet / ceiling_white | office_daylight | door:front, window:left | `rnd_04_a`, `rnd_04_b` | mujoco_load_validated |
| `room_rnd_05` | wide_open_room | 5.89 × 3.49 × 2.74 | wall_white / floor_wood / ceiling_white | lab_bright | door:left, window:right | `rnd_05_a`, `rnd_05_b` | mujoco_load_validated |
| `room_rnd_06` | classroom | 5.77 × 4.98 × 3.03 | wall_offwhite / floor_tile / ceiling_white | office_warm | door:front, window:back | `rnd_06_a`, `rnd_06_b` | mujoco_load_validated |
| `room_rnd_07` | storage_room | 4.39 × 3.71 × 2.92 | wall_grey_plaster / floor_tile / ceiling_white | lab_bright | door:right, window:left | `rnd_07_a`, `rnd_07_b` | mujoco_load_validated |
| `room_rnd_08` | home_dining | 4.40 × 3.58 × 2.89 | wall_white / floor_wood / ceiling_white | evening_lamp | door:left, window:right | `rnd_08_a`, `rnd_08_b` | mujoco_load_validated |
| `room_rnd_09` | dark_studio | 3.77 × 3.22 × 2.77 | wall_dark / floor_tile / ceiling_grey | dramatic_side | door:front, window:back | `rnd_09_a`, `rnd_09_b` | mujoco_load_validated |
| `room_rnd_10` | office_meeting | 4.43 × 3.61 × 2.92 | wall_plaster / floor_wood / ceiling_white | overcast | door:front, window:back | `rnd_10_a`, `rnd_10_b` | mujoco_load_validated |
| `room_rnd_11` | small_office | 3.35 × 3.05 × 2.70 | wall_warm / floor_carpet / ceiling_white | office_daylight | door:right, window:left | `rnd_11_a`, `rnd_11_b` | mujoco_load_validated |
| `room_rnd_12` | lab_room | 4.65 × 4.35 × 3.01 | wall_white / floor_tile / ceiling_grey | overcast | door:back, window:right | `rnd_12_a`, `rnd_12_b` | mujoco_load_validated |

Every room XML (`library/rooms/<id>/room.xml`) is a standalone shell (floor, ceiling, four walls, real door/window gaps, baseboards, frames/glass, optional whiteboard, lighting rig and one camera) that compiles in MuJoCo.

## 5. Simulation Scenes

| ID | Kind | Room | Table | Objects | Chairs | Cameras | Challenges | Status |
|---|---|---|---|---:|---:|---|---|---|
| `bench_conference_cable_table` | benchmark | `room_bench_conference_cable_table` | `ref_oak_conference_table` | 10 | 2 | cam_overhead, cam_oblique, cam_corner_close, cam_room_wide | reference_reconstruction, clutter, large_table, multi_view | mujoco_load_placement_physics_smoke_validated |
| `bench_curved_desk_reference` | benchmark | `room_bench_curved_desk_reference` | `ref_white_curved_desk` | 4 | 1 | cam_overhead, cam_oblique, cam_corner_close | near_edge, thin, reflective, reference_reconstruction | mujoco_load_placement_physics_smoke_validated |
| `bench_dark_reflective_objects` | benchmark | `room_bench_dark_reflective_objects` | `ref_walnut_office_table` | 7 | 0 | cam_overhead, cam_oblique, cam_corner_close | dark_reflective, occlusion, dramatic_lighting | mujoco_load_placement_physics_smoke_validated |
| `bench_lab_bench_similar_greys` | benchmark | `room_bench_lab_bench_similar_greys` | `var_grey_lab_bench` | 8 | 0 | cam_overhead, cam_oblique, cam_corner_close | similar_color, lab_lighting | mujoco_load_placement_physics_smoke_validated |
| `bench_multi_camera_angles` | benchmark | `room_bench_multi_camera_angles` | `ref_light_oak_work_table` | 9 | 2 | cam_overhead, cam_oblique, cam_corner_close, cam_room_wide | multi_view, distance_scale, clutter | mujoco_load_placement_physics_smoke_validated |
| `bench_narrow_room_small_desk` | benchmark | `room_bench_narrow_room_small_desk` | `var_oak_small_desk` | 5 | 0 | cam_overhead, cam_oblique, cam_corner_close | narrow_room, thin | mujoco_load_placement_physics_smoke_validated |
| `bench_near_edge_objects` | benchmark | `room_bench_near_edge_objects` | `ref_walnut_office_table` | 7 | 1 | cam_overhead, cam_oblique, cam_corner_close | near_edge, occlusion | mujoco_load_placement_physics_smoke_validated |
| `bench_occlusion_clutter` | benchmark | `room_bench_occlusion_clutter` | `var_grey_lab_bench` | 9 | 0 | cam_overhead, cam_oblique, cam_corner_close, cam_room_wide | clutter, occlusion, similar_color | mujoco_load_placement_physics_smoke_validated |
| `bench_round_table_manipulation` | benchmark | `room_bench_round_table_manipulation` | `var_oak_round_table` | 7 | 2 | cam_overhead, cam_oblique, cam_corner_close | curved_table, soft_object, handle | mujoco_load_placement_physics_smoke_validated |
| `bench_similar_blue_clutter` | benchmark | `room_bench_similar_blue_clutter` | `ref_white_logo_table` | 8 | 0 | cam_overhead, cam_oblique, cam_corner_close, cam_room_wide | similar_color, occlusion, clutter | mujoco_load_placement_physics_smoke_validated |
| `bench_thin_flat_objects` | benchmark | `room_bench_thin_flat_objects` | `ref_light_oak_work_table` | 8 | 1 | cam_overhead, cam_oblique, cam_corner_close | thin, flat, depth_precision | mujoco_load_placement_physics_smoke_validated |
| `bench_white_logo_reference` | benchmark | `room_bench_white_logo_reference` | `ref_white_logo_table` | 5 | 1 | cam_overhead, cam_oblique, cam_corner_close, cam_room_wide | similar_color, thin, reference_reconstruction | mujoco_load_placement_physics_smoke_validated |
| `rnd_01_a` | random | `room_rnd_01` | `ref_white_logo_table` | 5 | 2 | cam_overhead, cam_oblique, cam_corner_close, cam_room_wide | near_edge | mujoco_load_placement_physics_smoke_validated |
| `rnd_01_b` | random | `room_rnd_01` | `ref_white_logo_table` | 5 | 0 | cam_overhead, cam_oblique, cam_corner_close, cam_room_wide | — | mujoco_load_placement_physics_smoke_validated |
| `rnd_02_a` | random | `room_rnd_02` | `var_oak_sled_training_table` | 3 | 1 | cam_overhead, cam_oblique, cam_corner_close, cam_room_wide | similar_color, occlusion | mujoco_load_placement_physics_smoke_validated |
| `rnd_02_b` | random | `room_rnd_02` | `var_white_round_pedestal` | 8 | 1 | cam_overhead, cam_oblique, cam_corner_close, cam_room_wide | — | mujoco_load_placement_physics_smoke_validated |
| `rnd_03_a` | random | `room_rnd_03` | `proc_lab_biology_bench` | 4 | 1 | cam_overhead, cam_oblique, cam_corner_close, cam_room_wide | similar_color, dark_reflective | mujoco_load_placement_physics_smoke_validated |
| `rnd_03_b` | random | `room_rnd_03` | `var_white_boat_conference` | 7 | 0 | cam_overhead, cam_oblique, cam_corner_close, cam_room_wide | thin, occlusion, dark_reflective | mujoco_load_placement_physics_smoke_validated |
| `rnd_04_a` | random | `room_rnd_04` | `proc_esd_electronics_bench` | 4 | 2 | cam_overhead, cam_oblique, cam_corner_close, cam_room_wide | near_edge | mujoco_load_placement_physics_smoke_validated |
| `rnd_04_b` | random | `room_rnd_04` | `var_oak_round_table` | 7 | 1 | cam_overhead, cam_oblique, cam_corner_close, cam_room_wide | occlusion, near_edge | mujoco_load_placement_physics_smoke_validated |
| `rnd_05_a` | random | `room_rnd_05` | `proc_lab_biology_bench` | 6 | 1 | cam_overhead, cam_oblique, cam_corner_close, cam_room_wide | occlusion, near_edge, dark_reflective | mujoco_load_placement_physics_smoke_validated |
| `rnd_05_b` | random | `room_rnd_05` | `proc_esd_electronics_bench` | 8 | 1 | cam_overhead, cam_oblique, cam_corner_close, cam_room_wide | similar_color, thin, occlusion | mujoco_load_placement_physics_smoke_validated |
| `rnd_06_a` | random | `room_rnd_06` | `ref_walnut_office_table` | 7 | 1 | cam_overhead, cam_oblique, cam_corner_close, cam_room_wide | near_edge, dark_reflective | mujoco_load_placement_physics_smoke_validated |
| `rnd_06_b` | random | `room_rnd_06` | `ref_light_oak_work_table` | 7 | 0 | cam_overhead, cam_oblique, cam_corner_close, cam_room_wide | thin, near_edge, dark_reflective | mujoco_load_placement_physics_smoke_validated |
| `rnd_07_a` | random | `room_rnd_07` | `var_black_console_table` | 4 | 0 | cam_overhead, cam_oblique, cam_corner_close, cam_room_wide | similar_color, occlusion, near_edge | mujoco_load_placement_physics_smoke_validated |
| `rnd_07_b` | random | `room_rnd_07` | `var_black_console_table` | 7 | 1 | cam_overhead, cam_oblique, cam_corner_close, cam_room_wide | similar_color, occlusion | mujoco_load_placement_physics_smoke_validated |
| `rnd_08_a` | random | `room_rnd_08` | `var_grey_lab_bench` | 8 | 0 | cam_overhead, cam_oblique, cam_corner_close, cam_room_wide | similar_color | mujoco_load_placement_physics_smoke_validated |
| `rnd_08_b` | random | `room_rnd_08` | `proc_packing_table` | 8 | 1 | cam_overhead, cam_oblique, cam_corner_close, cam_room_wide | thin | mujoco_load_placement_physics_smoke_validated |
| `rnd_09_a` | random | `room_rnd_09` | `var_grey_lab_bench` | 8 | 0 | cam_overhead, cam_oblique, cam_corner_close, cam_room_wide | thin, dark_reflective | mujoco_load_placement_physics_smoke_validated |
| `rnd_09_b` | random | `room_rnd_09` | `var_walnut_long_training_table` | 5 | 0 | cam_overhead, cam_oblique, cam_corner_close, cam_room_wide | thin, occlusion, near_edge | mujoco_load_placement_physics_smoke_validated |
| `rnd_10_a` | random | `room_rnd_10` | `ref_white_logo_table` | 6 | 1 | cam_overhead, cam_oblique, cam_corner_close, cam_room_wide | similar_color, dark_reflective | mujoco_load_placement_physics_smoke_validated |
| `rnd_10_b` | random | `room_rnd_10` | `var_walnut_long_training_table` | 6 | 1 | cam_overhead, cam_oblique, cam_corner_close, cam_room_wide | similar_color | mujoco_load_placement_physics_smoke_validated |
| `rnd_11_a` | random | `room_rnd_11` | `var_walnut_cafe_square` | 5 | 1 | cam_overhead, cam_oblique, cam_corner_close, cam_room_wide | near_edge | mujoco_load_placement_physics_smoke_validated |
| `rnd_11_b` | random | `room_rnd_11` | `var_white_boat_conference` | 4 | 2 | cam_overhead, cam_oblique, cam_corner_close, cam_room_wide | similar_color, near_edge, dark_reflective | mujoco_load_placement_physics_smoke_validated |
| `rnd_12_a` | random | `room_rnd_12` | `proc_electrical_bench` | 7 | 1 | cam_overhead, cam_oblique, cam_corner_close, cam_room_wide | similar_color, near_edge | mujoco_load_placement_physics_smoke_validated |
| `rnd_12_b` | random | `room_rnd_12` | `proc_household_kitchen_counter` | 6 | 1 | cam_overhead, cam_oblique, cam_corner_close, cam_room_wide | thin | mujoco_load_placement_physics_smoke_validated |

Per-scene files: `library/scenes/<id>/scene.xml`, `params.json` (explicit, reproducible), `ground_truth.json` (evaluation-only poses/labels), `scene.json` (manifest/summary). Scene XML body names for manipulable objects are opaque (`scene_object_01` ...); asset identities and poses exist only in `ground_truth.json` / manifests.

## 6. Robot-Ready Scenes

| ID | Room | Table | Objects | Pedestal elevation (m) | Cameras |
|---|---|---|---:|---:|---|
| `robot_workspace_walnut` | `room_robot_workspace_walnut` | `var_grey_lab_bench` | 7 | 0.8 | cam_overhead, cam_oblique, cam_corner_close, cam_room_wide, overhead_rgb |
| `robot_workspace_white` | `room_robot_workspace_white` | `var_oak_small_desk` | 6 | 0.65 | cam_overhead, cam_oblique, cam_corner_close, cam_room_wide, overhead_rgb |

These scenes attach the vendored ReBot B601-RS MJCF (CERN-OHL-W-2.0) to a pedestal so its workspace sits ~0.10 m above a realistic 0.75–0.90 m tabletop, matching the legacy harness's relative workspace height. They are compile-validated only; arm IK/reach and physics require the dedicated PC/harness controller.

## 7. External Asset Sources and Licenses

All external assets are from **Poly Haven** under **CC0 1.0 Universal** (https://polyhaven.com/license); provenance, authors, URLs, hashes and byte counts are in `library/manifests/external_assets.json` and per-asset `meta.json`.

- Textures: `american_walnut_veneer`, `dirty_carpet`, `fine_grained_wood`, `floor_tiles_02`, `granite_tile`, `grey_plaster`, `marble_01`, `metal_plate`, `oak_veneer_01`, `painted_plaster_wall`, `plywood`, `white_oak_veneer`
- Models: `cardboard_box_01`, `ceramic_pot`, `classic_laptop`, `clipboard`, `desk_lamp_arm_01`, `dining_chair_02`, `office_notepads`, `plastic_container`
- Project-generated textures: `white_laminate`, `white_logo_decal`, `cup_label`, `gift_pattern`, `fiducial_marker` (CC0, deterministic PIL scripts).
- Blender 4.5.9 LTS (GPL-3.0-or-later) is installed under `tools/third_party/blender/` for asset authoring only; its GPL does not cover exported assets.
- MCP for Blender (GPL-3.0-or-later) cloned under `tools/third_party/blender-mcp/` for the authoring bridge.
- ReBot DevArm MJCF/URDF assets: CERN-OHL-W-2.0, vendored from Seeed-Projects/reBot-DevArm (existing project asset, used by robot-ready scenes).

## 8. Known Limitations and Approximations

- Dimensions of all five reference-reconstructed tables are **estimated** from single photographs; undersides/leg frames not visible in the photos are plausible inferences.
- The white table logo strip, cup label, gift-box pattern and fiducial marker are procedural approximations (not official artwork; the fiducial is not a calibrated tag family).
- Object geometry is authored from single/multiple reference views with estimated sizes; slotted/hollow/curved objects use compound primitive colliders that approximate openings.
- External Poly Haven models were converted automatically: scale factors are chosen to be plausible, collision is a convex hull (concavities filled) except the chair's compound boxes, and textures use the diffuse/albedo map only (no PBR normal/roughness maps in classic MuJoCo).
- The kitchen sponge uses soft contact parameters as a practical deformable approximation; there is no continuum/soft-body (flex) asset yet.
- Classic MuJoCo rendering supports textures, shadow maps, Phong specular and a single planar reflection approximation, not PBR/normal maps/IBL/global illumination. Filament (`mujoco.mjrf`) is available in MuJoCo 4.2 and documented in `mujoco_visual_fidelity.md`, but the generated scenes' lights are tuned for the classic renderer.
- Physics parameters (mass, friction, inertia) are placeholders/estimates; no dedicated-PC physics validation or real-world measurement has been done.
- Visual review here is limited to a small set of 640×480 preview stills and asset contact sheets on the development machine; all 36 scenes and all asset variations have not been reviewed exhaustively.

