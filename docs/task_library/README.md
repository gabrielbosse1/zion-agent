# Expanded Robotics Task and Simulation Library

This directory documents the large task/simulation expansion layered on top of
the earlier 3D asset, room and scene library (`docs/asset_library/`). The goal
is **quantity and task diversity with good-enough geometry** for future
robot-POV perception testing and agentic training — generated procedurally and
deterministically on the 8 GB notebook, **without executing simulations or AI
models here**.

## Quick links

| Document | Contents |
|---|---|
| [`INVENTORY.md`](INVENTORY.md) | Generated inventory of every task specification and scene variation (counts, IDs, templates, validation status) |
| [`SKILL_COVERAGE.md`](SKILL_COVERAGE.md) | Generated skill coverage matrix (tasks per skill/domain/template/difficulty) |
| [`taxonomy.md`](taxonomy.md) | Manipulation skill taxonomy, environment templates and identified gaps/limitations |
| [`procedural_assets.md`](procedural_assets.md) | Procedural primitive object/table catalog: domains, conventions, examples, how to extend |
| [`task_specs.md`](task_specs.md) | Task specification schema, variation system, scene generation pipeline, regeneration commands |
| [`perception_and_cameras.md`](perception_and_cameras.md) | Camera setup, robot-POV preparation, SAM 3.1 integration policy, depth and ground-truth separation |
| [`evaluation_and_training_data.md`](evaluation_and_training_data.md) | Evaluation and training-data schemas (separate model-interaction vs robot-action trajectories, Qwen 3.5 0.8B multimodal SFT and GRPO preparation) |
| [`validation_and_inventory.md`](validation_and_inventory.md) | Validation scope/status vocabulary, what was and was not run, limitations |
| [`dedicated_pc_execution.md`](dedicated_pc_execution.md) | Exact later execution guide for the dedicated PC (physics, renders, SAM 3.1, robot tasks, SFT/GRPO) |

## Layout

```
library/
  task_sources/<domain>.json         agent-authored domain task catalogs (validated)
  tasks/specs/<task_id>.json         one structured task specification per task
  task_scenes/<scene_id>/            scene.xml, params.json, ground_truth.json,
                                     scene.json, perception.json (multiple variations/task)
  schemas/*.schema.json              JSON Schemas for task specs, perception config,
                                     interaction/action trajectories, evaluation, SFT, GRPO
  manifests/
    tasks.json                       aggregate task manifest (+ validation status)
    task_scenes.json                 aggregate task-scene manifest (+ validation status)
    skill_coverage.json              skill/domain/template coverage matrix
    validation_report_tasks.json     compile-only structural validation report
    objects.json / tables.json       expanded asset manifests (procedural + original)
    library.json                     aggregate counts
```

## Pipeline commands (lightweight, notebook-safe)

```bash
# 1. (re)generate procedural primitive assets and merge manifests
.venv/bin/python scripts/assets/generate_expanded_assets.py

# 2. (re)generate tasks, variations, scenes, perception configs, schemas and inventory docs
.venv/bin/python scripts/assets/generate_task_library.py

# 3. lightweight validation: schema + structural + deterministic rebuild + MuJoCo compile only
#    (NO physics stepping, NO rendering, NO SAM/SmolVLA/Qwen)
.venv/bin/python scripts/assets/validate_task_library.py
```

## Honest status

Everything here is **generated and structurally validated only**. No MuJoCo
physics stepping, robot IK/reach testing, rendering/visual review, SAM 3.1
segmentation, autonomous evaluation, SmolVLA/Qwen inference, training or GRPO
has been executed on this notebook. Assets are primitive/primitive-compound
approximations (good enough for recognition and rigid/compliant manipulation
testing, not photorealistic). Deformable cloth is represented as a compliant
rigid slab; cables are rigid capsule/box assemblies. See
[`validation_and_inventory.md`](validation_and_inventory.md) and
[`dedicated_pc_execution.md`](dedicated_pc_execution.md).
