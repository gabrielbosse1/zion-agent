# Trajectories and datasets

Git holds the tool calls. Everything else is rebuilt.

```
trajectories/<task>.json          exact calls, seeds, provenance      (Git)
  -> MuJoCo replay                same physics, same seeds
  -> cameras + SAM 3.1            fresh images, masks and positions
  -> independent verifier         final physical state must pass
  -> runtime/dataset/             samples for SFT                    (never in Git)
```

```bash
python scripts/trajectories.py list                                  # known tasks
python scripts/trajectories.py rebuild --out runtime/dataset         # all recorded tasks
python scripts/trajectories.py rebuild --tasks pick_place --out out --check-negatives
```

A finished task is reused when nothing it depends on has changed, so an interrupted rebuild
continues where it stopped.

## Where the trajectories come from

Scripted experts in `training/goals_v2.py` and `training/task_plugins/` solve each task with the
same tools the model has. They act on camera images, depth and SAM 3.1, not on simulator
coordinates. No language model is involved. Recording then:

1. removes calls that are not needed, but keeps every call a later number was taken from;
2. replays the result and requires identical messages and images;
3. checks that the verifier rejects the run without its motions, and the run stopped half way.

Record only a new task, or one whose replay fails. Recording and replay run on the same kind of
machine as CI: start the *Record trajectories* workflow, download its artifacts and commit them.

A model-run demonstration uses the same replay gate. `admit_model_demonstration` takes the public
assistant tool calls, exact task seeds and model name, then replays the calls twice with SAM 3.1.
It rejects failed calls, non-public arguments, changed images, and runs that do not pass the
independent verifier or that still pass after the physical result is undone. The trajectory
records its `model_demonstration` source. A saved session or a successful model claim is not
itself an SFT example.

The recordings with `grip_by_sight` in their id were written by hand, because the experts do not use that tool.
They passed the same checks: a verified result, and the run without its motions or stopped half way rejected.

Every recording follows the protocol in the system prompt, in this order: set the TODO objective
first; inspect capabilities, state, the camera list (which cameras give depth/positions) and the
force source before perceiving; localise from fresh images/depth; check IK and collision before
moving; verify pick-grasps by looking (`verify_grasp`; `grip_by_sight` already lifts and looks);
confirm releases and contact skills from fresh images; and finish only after a final fresh-image
verification turn (multiview + TCP + force). Turn texts cite the latest measured evidence.
Grasps that feed a force skill (pull a drawer, turn a knob, plug in) are confirmed by the skill's
measured result and the fresh-image check right after it, because a verification lift would
disturb the grasp pose. Refused/corrected recovery pairs keep the corrected call immediately
after the refused one, with nothing inserted between them.

### Mistakes and their correction

A model that never saw an error repeats a refused call. So 16 recordings contain one, such as a wrong name for
an argument, an unknown camera or a robot that does not exist, and the corrected call right after it. They were
added by hand to a verified recording:

```json
{"name": "get_robot_state", "arguments": {"robot": 0}, "refused": "unknown_arm"}
```

The label of the recording is then `recovery`. On replay the tool really has to refuse the call with that
error, before anything moves, and the error the model reads is the tool's own. The wrong call stays in the
sample as context and is never a training target. Recording such a task again drops the mistake: add it again.

### Many short examples in changed scenes

One recording shows one scene, and a policy that sees only that scene learns its coordinates by heart.
`scripts/trajectories.py vary` therefore makes short examples of simple skills (hover, go to, lift, put into a box or a
frame, sort, press, open a drawer) in scenes that differ in places, colours, layout, starting pose, camera, wording
and language. A scripted expert (`training/varied.py`) solves them. It reads only the compact tool results that the
model reads, so each coordinate it sends stands in an earlier answer. The verifier checks every result in the
simulation, and what it rejects is left out.

```bash
python scripts/trajectories.py vary --count 200 --out runtime/dataset   # adds parts beside the rebuilt ones
python scripts/trajectories.py merge --out runtime/dataset              # one training file from all parts
```

A run that was stopped goes on where it was, and `--shard 1/3` to `3/3` share the work between three processes. The
examples are not in Git: a skill, a seed and SAM 3.1 make the same one again. Searches and grips that fail on the way
stay in the row with their correction, but the loss leaves them out. Seeds from 10000 up are reserved for tests, and
`vary` refuses them.

The same scenes test and train a policy: `scripts/evaluate_tasks.py --tasks varied_lift varied_drawer` plays seeds from
10000 up, and `varied_...` among the tasks of GRPO plays seeds from 5000 to 9999.

### Grasping, bins, drawers, sorting and recovery

`scripts/trajectories.py target` makes whole tasks in scenes with their own geometry, and `takeover` makes recovery
examples from what a model got wrong. Unlike `vary`, which writes its rows after one verified run, both repeat every
run in a new simulation and keep it only when it is identical. See [targeted_tasks.md](targeted_tasks.md).

## Three kinds of validity

Each trajectory stores fingerprints of what it was made with. A change marks only what
depends on it.

| Validity | Depends on | When it changes |
|---|---|---|
| Trajectory | physics, task, tool schemas, control code, verifier | Replay it. Keep it if the verifier accepts. |
| Observation | rendering, cameras, SAM 3.1 revision, camera and perception code | Rebuild images and masks. Keep the calls. |
| Sample | prompt, tool descriptions, row format and exporter code | Format again. Keep the calls. |

So a new texture never costs you a trajectory. The code is `training/trajectories.py`.

## Provenance

A trajectory file records the task and trajectory ids, seeds, plan text and calls, the verifier's
checks and measurements, the software versions and the fingerprints. A rebuilt sample adds the
SAM 3.1 repository and revision, camera settings, prompt version and image hashes.

## Grounding

Rebuilding reports `grounding`: how many Cartesian targets lie near a position the model had
already been shown. A low share means the task teaches the model to guess, and the expert
should localise the object it is moving to.

## Repeatable, within limits

The same machine type gives the same result every time; the CI workflow, started by hand, replays
every trajectory. Another CPU or graphics driver can change the last digits of contact forces and rendered
pixels. Tasks with tight contacts, such as plugs, can then end differently. The verifier
decides, never the recorded numbers.

## Episodes you record yourself

**Export all episodes** on the Recordings screen writes what the recorder saved. `lerobot/` uses the
layout of LeRobot v2, but with one row per camera picture and pictures as files, so LeRobot cannot load
it yet. Each row names where its action comes from in `action_source`:

| Value | Action |
|---|---|
| `next_command` | the joint target of the one command sent before the next observation |
| `next_state` | the next joint state recorded, for moves that report no joint target |
| `state_hold` | the current state, because nothing was recorded afterwards |

Joint values are degrees in the order given by `joint_names`; the gripper is its raw joint, not percent.


## Organized datasets, answer sheets and RTPO preferences

`python scripts/datasets.py organize --parts runtime/targeted/dataset/parts --out runtime/datasets`
writes separated verified/recovery/truthful-failure answer sheets, scenario configs, SFT splits
and provenance. `python scripts/datasets.py rtpo --rows runtime/datasets/sft/sft.jsonl --out
runtime/datasets/rtpo` builds subtle image-grounded chosen/rejected preference pairs with a
held-out split by scenario+seed. Stored preference messages are model-facing and contain no
scenario/seed/label or media path strings; image references stay in metadata with generic
captions (`"image"`) and a loadable relative path that is never rendered into messages. `python scripts/datasets.py validate --datasets runtime/datasets`
checks all of it.
See [dataset_organization.md](dataset_organization.md) and [rtpo.md](rtpo.md). To publish the
result to the private Hugging Face dataset repo used by Colab, follow
[colab_training_guide.md](colab_training_guide.md).

## Dataset freshness gate: rebuilds are forced after commits to `main`

`configs/dataset_stamp.json` records fingerprints of everything a rebuild
depends on (control/observation/verifier/sample code, prompt, tool schemas/text —
the same source lists and AST digests as the per-trajectory fingerprints in
`training/trajectories.py`). Three enforcers fail while the stamp drifts from
the tree:

* the `basic.yml` quality job (every PR and push to `main`),
* `dataset-freshness.yml` (pushes to `main` touching dataset-affecting paths),
* `.githooks/pre-push` locally (`git config core.hooksPath .githooks`, set by
  `scripts/setup.sh`).

When a check fails, rebuild and re-stamp, then commit both:

```bash
python scripts/trajectories.py rebuild --out runtime/dataset
python scripts/check_dataset_freshness.py --write-stamp
git add trajectories configs/dataset_stamp.json
```

Docs-only or formatting-only edits do not trip the gate (AST digests).
`python scripts/check_dataset_freshness.py --json` prints the drifted keys.
For merge blocking, require the **Dataset freshness** status check in
`main`'s branch protection. Full design: [harness_architecture.md](harness_architecture.md).
