# Task Taxonomy and Skill Coverage

The canonical taxonomy lives in `src/zion_agent/assetlib/task_library.py`
(`SKILL_TAXONOMY`, `TOP_LEVEL_SKILLS`, `ENV_TEMPLATES`) and is materialised in
`library/manifests/skill_coverage.json` and
[`SKILL_COVERAGE.md`](SKILL_COVERAGE.md).

## Skill ids

Top-level requested categories and focused sub-skills:

| Group | Skill ids |
|---|---|
| Perception | `object_identification`, `localization`, `segmentation_depth`, `occlusion_handling` |
| Grasping / manipulation | `grasping`, `tool_manipulation`, `precision_positioning`, `opening_closing`, `pouring_scooping`, `sorting_organizing`, `deformable_manipulation`, `narrow_space_manipulation` |
| Domain skills | `cable_routing`, `connector_insertion`, `electrical_manipulation`, `computer_hardware_manipulation`, `mechanical_assembly`, `inspection_diagnosis` |
| Planning / robustness | `collision_avoidance`, `multi_step_planning`, `failure_recovery`, `reobservation_verification` |

Every task lists 2–5 skills; every skill is covered by multiple tasks across
domains (see `SKILL_COVERAGE.md`). The coverage matrix reports task counts per
skill, domain, environment template and difficulty and an explicit
`missing_skills` list (`[]` when all taxonomy ids are covered).

## Task domains

- **Networking / server racks** — Ethernet patching to specific switch/patch
  ports, colour-coded connection maps, cable routing/tying, fiber/SFP/DAC,
  server/switch module installation, port inspection and incorrect-connection
  diagnosis.
- **Electrical equipment and connectors** — US/EU/IEC plugs into outlets,
  power strips and PDUs; toggle/rocker switches, push buttons, E-stop,
  breakers; terminal blocks, junction boxes, wire routing; multimeter probing
  and fault inspection (virtual environments only).
- **Computer hardware** — CPU/RAM/GPU/storage/PSU/PCIe installation and
  removal, SATA/PCIe/USB/network cabling, M.2/M3/M4 screws and standoffs,
  open PC case work, narrow-space and occlusion handling.
- **Mechanical assembly and tools** — flanges/pipes/fittings, gears, bearings,
  shafts, pulleys, brackets, hinges/springs, fasteners, screwdrivers, pliers,
  wrenches, hex keys, hammer, vise/C-clamp, soldering, tool organisation.
- **Household / deformable / sorting / packaging / lab** — scooping, pouring,
  stacking, opening/closing, folding cloth and flexible items, wiping, packing
  and unpacking, sorting into bins/trays, small-object manipulation, lab
  sample handling.

## Environment templates

`rack_workspace`, `network_bench`, `electrical_bench`, `breaker_panel_bench`,
`electronics_bench`, `computer_case_bench`, `mechanical_assembly`,
`workshop_bench`, `cable_routing`, `household_table`, `kitchen_counter`,
`sorting_station`, `packing_station`, `drawer_cabinet`, `narrow_passage`,
`lab_bench`, `shelf_storage`.

Each template defines candidate room styles, work surfaces/tables, floor and
lighting choices, default fixtures, minimum table dimensions and camera roles.
Templates deliberately reuse the room shell generator and a compact set of
tables/fixtures so scenes can be generated in large numbers quickly.

## Known coverage gaps / limitations

- **True deformable simulation**: cloth/towel/pouch/pillow are compliant rigid
  primitives (`soft_contact=true`), not continuum/particle cloth or FEM; cable
  bending is limited to rigid multi-part cable assets.
- **Articulated mechanisms**: drawers, cabinet doors, hinges, latches, PC case
  panels and rack doors are static/rigid approximate fixtures, not true joints
  (opening/closing tasks must be adapted on the dedicated PC or extended with
  articulated MJCF joints).
- **Fluid/pouring contents**: pouring/scooping tasks use rigid object
  stand-ins; there is no granular/liquid physics.
- **Fine insertion physics**: RJ45 latches, screw threads, PCIe/DIMM seating
  and connector friction are simplified rigid contacts — contact-rich
  insertion success must be validated/tuned on the dedicated PC.
- **Electrical realism**: no circuit/current simulation; switch/breaker state
  and "connection" verification are based on object poses/contacts.
- **Task execution**: none of the tasks has been executed or physically
  validated; success criteria are declarative specifications for future
  evaluators.
