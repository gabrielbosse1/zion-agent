# Goal: production-ready SFT, RTPO and real-harness RL

Build the training pipeline so that the model controls robots through the real production
harness, with data and objectives that teach genuine tool use rather than shortcuts, and hand a
stable model from SFT to RTPO to RL.

## Requirements

- **SFT:** model-facing samples use only the real compact policy prompt, the canonical policy
  tool schemas and images; image messages and metadata never leak scenario names, seeds, labels
  or simulator truth; loss masks, image loading, evaluation coverage, tool schemas and
  checkpoint handoff are correct; data is rebalanced across outcomes so objective wording does
  not predict the answer.
- **RTPO:** subtle, image-grounded chosen/rejected pairs anchored to verified SFT decisions;
  no giveaway self-labels or surface templates; genuine failure recovery, repeated-failed-action
  and positive success-completion coverage; SFT-preservation gate against the starting SFT
  adapter; model/verifier-grounded negatives where possible; deterministic regeneration.
- **RL:** Stage 3 must be the real-harness tool-calling policy over simulated robot arms (including
  arms unseen in SFT/RTPO), with stable adapter initialization, successful attempts to learn from,
  anti-reward-hacking verification, and tools that adapt across robot models and camera setups
  (missing depth, wrist camera that does not see the gripper, recoverable wrong grasps, no-gripper
  arms). Tool-policy RL checkpoints must stay compatible with the tool-use format.
- **Dataset rebuild:** rebuild SFT, RTPO and RL-ready data from verified trajectories and
  real SAM 3.1 runs; keep generated artifacts out of Git; only after the review loop approves,
  delete the old files in the Hugging Face dataset repo (updating it in place, not replacing the repo)
  and upload the rebuilt tree at its root.
- **Process:** all nontrivial changes go through independent stage review subagents in a loop
  until approved or the remaining blockers need an explicit larger redesign.
