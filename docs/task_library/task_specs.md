# Task Specifications, Variations and Scene Generation

Code: `src/zion_agent/assetlib/task_library.py`,
`src/zion_agent/assetlib/task_scenes.py`;
CLI: `scripts/assets/generate_task_library.py`.

## Task specification

Each task is stored at `library/tasks/specs/<task_id>.json` and aggregated in
`library/manifests/tasks.json`. Schema:
`library/schemas/task_spec.schema.json` (`zion_agent.task_spec.v1`).

Required fields:

- `task_id`, `title`, `domain`, `objective`
- `environment_template` (one of the generator templates)
- `required_assets` (existing object/table asset ids; each has a role in scenes)
- `fixtures` (subset of assets placed static, e.g. rack, panel, case, jig)
- `initial_state` (concrete starting arrangement description)
- `success_criteria` (concrete verifiable criteria list)
- `variations` (variation axis descriptions)
- `perception_prompts` (natural-language SAM 3.1 queries)
- `verification` (independent verification description)
- `skills` (canonical skill ids from the taxonomy)
- `difficulty` (1–5), `estimated_steps`
- `safety_notes`, `tags`

Task source catalogs live in `library/task_sources/<domain>.json` and were
authored by specialised parallel agents (networking/server racks, electrical,
computer hardware, mechanical/tools, household/deformable/sorting/lab,
procedural room/scene generation). `load_task_sources()` validates every
reference (assets exist in manifests, templates/skills known, schema keys,
unique ids) and reports source errors in `tasks.json`.

## Variations and scenes

`variation_count(task)` deterministically selects 2–3 variations per task
(more for higher difficulty). Each scene ID is `<task_id>__vNN`. Each variation
is generated from a recorded seed and varies:

- room style, dimensions, floor/wall material, openings, lighting preset;
- work-surface/table model and yaw;
- camera positions/fovy/angles and whether a room-wide camera is included;
- object placement/yaw and optional domain distractors (0–2);
- room lighting and material combination;
- prepared robot-POV camera pose.

Files per scene under `library/task_scenes/<scene_id>/`:

- `scene.xml` — standalone MuJoCo MJCF (reuses room shell, table, fixtures,
  dynamic objects, cameras, lights);
- `params.json` (`zion_agent.task_scene_params.v1`) — complete deterministic
  parameters (room, table, objects/fixtures with table-local poses/roles,
  cameras, lighting, seed, task snapshot, packing stats);
- `ground_truth.json` — **evaluation only** (`evaluation_only: true`): body
  names, asset ids, labels, poses, dimensions, roles, success criteria;
- `perception.json` — prepared SAM 3.1 + depth config per camera (not executed);
- `scene.json` — manifest summary + XML/params hashes + validation status.

Scene body names in XML are opaque (`scene_object_NN`, `fixture_NN`,
`table_main`); asset labels/poses/success criteria are never embedded in
model-facing geometry names. The generator is deterministic:
`build_task_scene(params)` reproduces the saved XML byte-for-byte (checked by
validation).

## Placement

Items are packed onto the chosen table with axis-aligned bounding-box
separation (fixtures first at the back of the table, larger items before
smaller, deterministic rejection sampling + grid fallback). If required assets
do not fit, the generator tightens spacing and falls back to the template's
largest table/room dimensions. Distractors may be omitted if space is short;
required assets are enforced by validation.

## Regeneration

```bash
.venv/bin/python scripts/assets/generate_task_library.py
# optional debug subset
.venv/bin/python scripts/assets/generate_task_library.py --limit 5
```
