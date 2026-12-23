---
name: training-data
description: Trajectories, rebuilding observations, provenance, validity and SFT samples. Use when a trajectory needs recording, replay or repair, when a dataset looks wrong, or when deciding whether data must be regenerated.
---

# Training data

Read `docs/datasets.md` first. Git holds `trajectories/*.json`. Images, masks and samples are
rebuilt into `runtime/`.

## Something changed. What must be redone?

| Changed | Do |
|---|---|
| Texture, light, camera, SAM revision | Rebuild observations. Keep trajectories. |
| Prompt, tool description, sample format | Format samples again. Keep trajectories. |
| Physics, control code, tool arguments, verifier | Replay. Keep if accepted. |
| Replay rejected | Find out why. Fix the bug, or record this one task again. |

Never delete or record everything because one thing changed. Never call a language model to
produce trajectories without the owner's decision.

## Check a sample before training

- The first call can be derived from the prompt, and every later number from earlier results.
- `grounding` in the rebuild report is high.
- Detections are on the target, and the images show no debug geometry.
- The verifier's checks passed, and incomplete versions were rejected.
- No body names, paths or simulator values in any message.
- Held-out tasks and phrasings are not in the training split.

## Do not

- Edit numbers in a trajectory by hand.
- Commit images, `.jsonl` datasets or caches.
- Train on failed, unverified or colour-segmented data.
