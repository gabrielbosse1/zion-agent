# Validation Scope and Status

_Updated 2026-12-19: 371 tasks / 1049 scenes (330 original + 41 new alignment/charging/audio/NVMe/button/cup/phone/PCB/snap-fit/DIN tasks, including 10 dual-robot tasks); added analytic reachability/envelope, dual-arm base placement/workspace overlap and per-body force/torque limit metadata validation. See `docs/evidence/sim_realism/`.

Validation CLI: `scripts/assets/validate_task_library.py`;
report: `library/manifests/validation_report_tasks.json`;
generated inventory: [`INVENTORY.md`](INVENTORY.md), [`SKILL_COVERAGE.md`](SKILL_COVERAGE.md).

## What was run on the notebook (lightweight only)

- Procedural asset generation and MuJoCo compile of all new object/table XMLs.
- Task source validation (schema, existing asset ids, templates, skills,
  uniqueness, optional robot_count/dual_roles/dual_arm_assignments) with zero source errors.
- Task/libraries manifests consistency; all taxonomy skills covered.
- Per task scene:
  - file presence; perception config JSON-schema validation + intrinsics;
  - placement/bounds checks (table inside room, objects/fixtures on tabletop
    height, no AABB overlap, cameras inside room, required assets present);
  - opaque body names + ground-truth separation;
  - deterministic rebuild from saved `params.json` (XML hash identical);
  - MuJoCo compile/load of `scene.xml` and presence of every body/camera,
    lights and textures;
  - robot mount/pedestal placement, 0.10 m table-above-base parity, per-object
    reachability in the conservative ReBot B601-RS envelope, fixture footprint
    reachability, AABB approach clearance, dual-arm mount separation and
    workspace-overlap accounting (analytic, no physics stepping);
  - per-body force/force-fragile/torque limit metadata in ground truth/params
    and MuJoCo `<custom><numeric ...>` XML (engineering estimates); for dual
    scenes, dual_roles, two robot POV cameras and dual-arm mount metadata.
- JSON-schema validation of future evaluation/training schemas and their
  empty record builders (`tests/test_task_library.py`).

## What was deliberately NOT run

Per project restrictions for this notebook (8 GB RAM, personal machine):

- **No MuJoCo physics stepping / settling / contact simulation** for the new
  task scenes (`physics_stepped: false`) — not even the short drop/smoke tests;
- **No rendering** of the 1049 task variations (`rendering_checked: false` for task scenes);
  representative show-case scenes are rendered separately in `docs/evidence/sim_realism/`
  (25 registered harness scenes with robot arms + 23 close-ups) – see below;
- **No SAM 3.1**, SmolVLA, Qwen 3.5 0.8B or other model inference;
- **No autonomous robot evaluation** and no per-variation IK/physics/collision sweep;
  reachability is analytic, and IK/inter-robot collision/force-limit smoke tests run on
  the 25 registered harness scenes (`scripts/assets/validate_simulation_suite.py`) rather
  than all 1049 variations; no training or GRPO;
- No downloads.

## Status vocabulary

- `created` — files generated.
- `structurally_validated_compile_only` — the maximum status claimed here:
  schema/placement/determinism/compile checks passed, **no physics, rendering
  or visual validation**.
- `failed` — at least one structural/compile check failed (see report errors).
- Later dedicated-PC statuses (`physics_smoke_validated`,
  `visually_reviewed`, `ready_for_dedicated_pc_testing`) are **not** claimed yet.

## Known limitations (summary)

- Procedural primitive/compound geometry with albedo texture mappings and PBR
  scalar metadata (metallic/roughness) on many materials; recognizable
  shapes/ports/connectors but not photorealistic CAD; classic OpenGL ignores
  true PBR/IBL/normal maps. New assets (USB charger/hub/NVMe/3.5 mm/phone/cups/
  buttons/PCB/snap-fit case/DIN/barrel) have CC0/attribution manifest records;
  8 existing Poly Haven CC0 external models are reused from local cache.
- Analytic reachability envelope is conservative, not full IK feasibility;
  force/damage thresholds are estimates and damage is a simplified friction
  reduction/fault-state model.
- Mass/friction/inertia are engineering estimates; not tuned for grasp/contact.
- Rigid approximations for cables, cloth/pillows/pouches, drawers/cabinets and
  electrical state; no continuum deformables, fluids or circuits.
- No physics smoke test has been run on the new task scenes; packing ensures
  no AABB overlap with margin, but contact/settling stability is unverified.
- Ground-truth JSON contains full task outcomes/criteria for future evaluators;
  it is never used for perception and must stay outside model-facing context.
- Task specifications are authored text instructions/declarative criteria;
  evaluator implementations and robot skills for each task are future work.
