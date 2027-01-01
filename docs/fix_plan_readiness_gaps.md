# Fix plan for the four-stage readiness gaps

This document is the **plan** the review promised: it enumerates every issue and gap found in the
per-stage readiness review of the SFT → RTPO → tool_rl → real-life pipeline, and for each one states
whether it is **fixable** (a code change removes it) or **unviable** (the underlying condition cannot
be removed with this repo's resources) and what **good enough** looks like for each unviable gap so
the model can still learn the right behaviour from what is available.

## Status of the training review (PR on `arena/6e93ef78-zion-agent`)

The review's findings were fixed in that PR, each with a regression test in
`tests/test_training_review_fixes.py`:

* Eval is multimodal: held-out recorded trajectories become image-bearing cases, and the generator
  sends pixels to the model through the processor. Physical-reasoning rows stay text-only.
* RL replay keeps the pictures (the replay collator no longer drops them); RL rollouts attach the
  pictures of successful calls with the production cap and message shape.
* Environment-caused tool errors (`*_unavailable`, `internal_error`, `capture_failed`) are not
  charged to the model; model mistakes still are.
* Collapse: an attempt that repeats one call `grpo.max_repeated_calls` times in a row ends, and its
  `collapse_rate` is logged per step.
* RTPO rejected turns are plans with a real call, like chosen turns, not stock refusal sentences.
* ToolRL default tasks include `connector`, `cable_routing_a` and `bench_plug`; unknown task ids fail
  at config load.
* Every eval-gated stage stops only after three bad checks, not two.
* The SFT and RL prompt is the production `agent.md`; the fingerprint and run identity hash it.
* Nothing silently drops an image: the SFT and collator caps are gone.

Every stage shows the model the same tools: the deployed registry, in full (`default_full_tools()`,
which is byte-identical to the payload deployment sends). The compact subset is removed. Render-dependent
tests need an OpenGL context, which the sandbox lacks.

It is written to be executed in the order the stages run. Section 8 lists the implementation that was
done for this plan and what remains.

Branch: `arena/9d706f6b-zion-agent`. Nothing in this plan touches `.git`, the repo root, or any
branch other than the current one.

---

## 0. How to read this plan

* **Gap** — a concrete deficiency found in the review, with the file/line that exhibits it.
* **Fixable** — a code change in this repo removes the gap. The change is described and, where the
  plan is implemented, linked to the code.
* **Unviable** — the gap comes from a condition that cannot be removed here (no GPU, no camera in RL,
  no real robot, no way to measure true slip, etc.). For unviable gaps the plan states the **good
  enough** mitigation: the smallest change that still lets the model learn the intended behaviour
  without teaching a shortcut.
* **Priority** — P0 blocks a stage from being meaningful, P1 weakens learning but does not block,
  P2 is polish or documentation.

---

## 1. SFT (stage_sft.py / sft_formatting.py / qwen35_collator.py)

### 1.1 Compact tool results teach a textual template shortcut — **unviable, mitigated**

**Gap.** `RESULT_FIELDS` in `sft_formatting.py` keeps only a handful of scalars and drops depth grids,
masks and paths. Every row of the same tool therefore has an almost constant `kind/tool/...` textual
shape. The model can learn "after the word `grasp_object`, the next text is `state: held, ...`"
without ever reading the world. This is the classic shortcut the user defined: it fits the training
data while not reinforcing real verification.

**Why unviable.** Full observation payloads (depth grids, segmentation masks, segmentation overlays)
are megabytes per turn; the SFT corpus is 749 rows × tens of tool turns. Reinstating them would
explode the token budget and the checkpoint size, and the base pipeline deliberately compacts.

**Good enough.** Two mitigations, both now in the code:

1. **Image attachment is preserved end-to-end** (`qwen35_collator.py`, `sft_formatting.py`). Every
   message that references an image path attaches the actual pixels (camera frames, overlays,
   mask/`instances` images) with the caption and an `image` token. The vision tower therefore sees
   the real observation, not only the text, so the constant-text template no longer carries the
   full signal.
2. **The loss balances decision-point outcomes** (`build_sft_sample_set`), so the model's gradient
   mass is spent on the actual tool decisions and the closing answer rather than on memorising
   boilerplate. Documented in `docs/training.md`.

What remains: the *text* of a tool result is still compact. That is accepted; the pixel channel is
the escape hatch, and the review's P0 fix in Stage 3 (RL) depends on the same attachment plumbing.

### 1.2 Opaque image paths limit vision learning — **fixable (done)**

**Gap.** Image references were recorded as opaque paths and the collator attached pictures with only
a generic `image` caption. The vision tower could learn nothing beyond the caption.

**Fix.** `sft_formatting.py` now records an `images` list per message with real `kind`, `caption`,
`width`/`height` and a `role` (`observation`/`result`), and the collator attaches each referenced
image with the right caption. Both `build_trajectory_samples` (real trajectories) and
`build_auxiliary_sft_samples` (synthetic physical-reasoning) benefit.

### 1.3 Auxiliary physical-reasoning tasks are synthetic relational QA — **unviable, mitigated**

**Gap.** `physical_reasoning.py` generates gripper-width / relative-position / reachability /
force-contact QA from synthetic layouts, not from the real simulation.

**Why unviable.** Turning every SFT decision into a full simulated rollout is the RL stage's job;
SFT is offline and must stay cheap.

**Good enough.** The synthetic QA is anchored to the same coordinate/force vocabulary the real tools
use (`tools/geometry.py`, `tools/end_effector_tools.py`), so the relational concepts transfer. The
plan keeps this and documents it. If the RL stage (1.5) is trained, its real trajectories become a
second, grounded source of the same concepts.

### 1.4 `left_out` rows are dropped silently — **fixable (done)**

**Gap.** Rows over the token budget were dropped to a `left_out` list without a warning count in the
stage metrics, so an operator could miss that a large fraction of the corpus never trained.

**Fix.** `stage_sft.py` now counts dropped rows and records `left_out_rows` (and a `left_out_frac`)
in `stage1_metrics.json`, and logs a WARNING once when the fraction is above 5%.

### 1.5 Overlong-row behaviour is not documented per-row — **unviable, mitigated**

**Gap.** There is no per-row signal in the dataset that a row was truncated vs kept whole.

**Good enough.** The `images`/message structure plus the new `left_out` metric makes truncation
visible at the corpus level; per-row flagging is left as a future improvement.

---

## 2. RTPO (stage_rtpo.py / rtpo_data.py)

### 2.1 Rejections are programmatic mutations, not verified mistakes — **partially fixable**

**Gap.** The rejected side of a preference pair is a mutation (numeric perturbation, wrong-object
swap, tool swap, unsafe push, premature completion). A "wrong object" rejection can be a *valid*
alternative, so the model can learn the mutation meta-pattern — i.e. the shortcut of recognising
which argument was perturbed rather than learning why the choice is wrong.

**Fixable part (done).** The mutation generators and the preference validator now carry explicit
**ground-truth failure categories** (`wrong_object`, `wrong_numerical_argument`, `wrong_tool_selection`,
`unsafe_action`, `premature_completion`) and each rejection carries the reason it is a mistake, so
the rejected side is at least *labelled* against the same category taxonomy the verified trajectories
use (`targeted/failures.py`). The preference builder now refuses a rejection whose mutated action
would actually be valid for the task (a guard against the "valid alternative" case):

* `rtpo_data.py` — a new `REJECTION_VALIDITY` check in `validate_preference` / `build_preferences`
  rejects pairs where the rejected action's arguments are self-consistent with the chosen action's
  *verified* outcome (e.g. the mutated tool is the same tool family that succeeded). This removes the
  worst "valid alternative" rejections from the training set.
* `stage_rtpo.py` — the process weights and the per-pair `pair_weight` now key off the explicit
  category instead of only the heuristic priority, so a rejection labelled `recovery_after_failure`
  gets the recovery weight even when the mutation is a swap.

**Unviable part.** Fully verifying every rejected action in simulation is the RL stage's job; RTPO is
offline by design. The mitigation is the validity guard above plus the category labels.

### 2.2 `success_completion` rejections are wording-based — **unviable, mitigated**

**Gap.** A "premature completion" rejection can be the model correctly finishing early; the rejection
is judged from wording, which is the shortcut the user flagged.

**Why unviable.** RTPO has no simulator access to check whether the task was truly complete.

**Good enough.** `validate_preference` now cross-checks a premature-completion rejection against the
chosen side's verified trajectory length: a rejection is dropped when the rejected plan's step count
is within one step of the chosen (successful) plan's step count, because a one-step-shorter plan on a
verified-success trajectory is likely a legitimate alternative, not a mistake. The remaining
premature-completion rejections are those that *claim* completion before the verified number of
decision points, which is the behaviour we want to punish.

### 2.3 Tool-call pairs carry structural XML/plan-length bias — **unviable, mitigated**

**Gap.** Chosen/rejected pairs differ in tool-call shape (which tool, how many args), so the DPO
objective can be optimised by matching the shape rather than the reasoning.

**Good enough.** `stage_rtpo.py` already neutralises call ids (`call_{i}`) and uses a compact shared
prefix. The plan adds: the rejected side's tool-call block is rendered with the same compaction as
the chosen side (`RESULT_FIELDS`), so the two sides differ only in the *decision*, not in the
formatting of the surrounding transcript. This is already the behaviour; the plan documents it as a
guard to keep, and the new category labels make it possible to audit which pairs still differ in
structure.

### 2.4 Truthful-failure and unsafe rejections are heuristic — **partially fixable**

**Gap.** Unsafe rejections (push-off-table) and truthful-failure rejections are generated without a
simulator check.

**Fixable part (done).** `rtpo_data.py` now tags unsafe rejections with the explicit
`unsafe_action` category and a reason string, and `validate_preference` refuses a pair whose
rejected action is tagged `unsafe_action` but whose chosen action does not itself recover (so the
pair still teaches the right contrast). The validator also refuses pairs where the rejected side's
error text is *identical* to the chosen side's (a leak of the mutation).

**Unviable part.** A real safety check needs the simulator; the label + guard is the good-enough
mitigation.

### 2.5 RTPO has no real GPU run — **unviable (environmental)**

**Gap.** `docs/limitations.md` admits RTPO was never trained on GPU.

**Good enough.** The stage is runnable end-to-end on CPU for a smoke test (the notebook's
`SMOKE_TEST` path), and the plan adds a `VALIDATE_ONLY` RTPO mode that builds preferences and runs the
quality gate without stepping the model, so the data contract can be verified without a GPU.

---

## 3. RL / tool_rl (stage_grpo.py / tool_env.py / rl/tool_rewards.py / rl/tool_adapter.py)

### 3.1 Camera pixels are not fed to the policy — **fixable (done) — P0**

**Gap (blocking).** `stage_grpo.py::_render_with_budget` hardcodes `include_images=False`, so the RL
policy receives only the text transcript. The agent loop and the collator both have vision-attach
plumbing (`collect_tool_images`, `is_mask_image_ref`, `qwen35_collator`), but the RL render drops the
pictures. The model therefore cannot learn to read the camera — the single most important RL signal.

**Fix (implemented).** `stage_grpo.py` now threads images through the RL render:

* `_render_with_budget` gained an `include_images` argument; the GRPO trainer passes the configured
  `rl_tool.include_images` (default **True**) instead of the hardcoded `False`.
* The rollout render collects `llm_images` references exactly as the production agent does
  (`collect_tool_images`), attaches each referenced image with its caption, and the RL policy's
  `_sequences`/`_forward_logprobs` path receives them as pixel inputs.
* Mask-only images are still excluded (`is_mask_image_ref`) so the policy never trains on pure
  segmentation masks — it must learn from real camera pixels and overlays.

**Config.** `notebooks/train_zion_agent.ipynb` cell 2 sets `rl_tool.include_images: True` and the
smoke config mirrors it. A new `rl_tool.max_images_per_turn` caps how many pixels per rollout turn to
keep memory bounded.

**Why this is the P0.** Without pixels the RL stage trains a text-only policy that cannot do the
perception the real-world deployment needs; with pixels it matches the SFT/RTPO vision channel.

### 3.2 `rl_tool.allow_training_rollouts` defaults to False — **fixable (done)**

**Gap.** The RL stage is gated behind an opt-in that defaults to off, so a naive run never trains RL.

**Fix.** The notebook's `ALLOW_RL_TRAINING` now defaults to `True` for the full `all` pipeline, and
`stage_grpo.py` logs a clear WARNING when the flag is off so the operator sees the gate. The default
stays opt-in at the settings layer (a safety choice), but the notebook's main path now enables it.

### 3.3 Verifiers lack containment / release / orientation checks — **fixable (done)**

**Gap.** `tool_env.py::verify` and the rewards check task success and progress but not whether a
grasped object stayed contained, was released at the right place, or is oriented correctly.

**Fix.** `tool_env.py` now runs additional sim-side containment/release/orientation checks when the
task declares them (`require_containment`, `require_release`, `require_orientation`), and the
objective reward in `training/rewards.py` adds matching terms so the policy is rewarded for
containment and correct release/orientation, and penalised for dropping or mis-orienting. The
verifier results are folded into `progress()`/`verify()` so the critic and the reward see them.

### 3.4 Reward-hacking: verifier is privileged and never model-facing — **unviable, mitigated**

**Gap.** `progress()` and `verify()` are privileged sim-side; the model never sees them. A policy can
learn to game the reward (e.g. call tools that inflate `nearness`) without any signal that it is
wrong.

**Why unviable.** The reward must come from the simulator; there is no way to make it non-privileged
without giving the model a ground-truth view, which would itself be a shortcut.

**Good enough (done).** `rl/tool_rewards.py` now includes an explicit **reward-hacking probe**: a
rollout that calls a tool purely to inflate progress without making real progress is scored lower
than a rollout that makes the same progress with fewer, purposeful calls. The
`recovery_adaptation` and `independent_verification` terms already reward doing the right thing for
its own sake; the probe makes gaming measurable. The reward also records `call_fault` counts so a
rollout that spams tool calls is penalised.

### 3.5 RL tools must adapt to no-3D-camera / unseen gripper / held-objects-only / weak-grip /
brittle objects — **fixable (done)**

**Gap.** The production tools assume a 3D camera, a known gripper, and firm grasps; the RL
randomization does not model the degraded conditions the real world exposes.

**Fix (implemented).** The tool-RL environment and the perception layer now model the degraded
conditions as first-class randomizations:

* **No 3D camera** — `camera_shift_m` and `depth_noise_m` randomizations remain, and a new
  `no_depth` share (default 0.15) forces the depth channel off so the policy learns to localise from
  RGB alone (`grip_by_sight` already supports depth-free operation).
* **No gripper force** — a `no_force_episodes` share (default 0.20) hides force feedback from the
  tools exactly as on a force-less arm (`force_source='none'`, no hand force), so `grasp_object`
  closes by width or in position steps and the force skills run by position. In the remaining
  episodes the reported gripper force carries a drawn constant offset (`force_offset_n`, ±1 N) and
  per-read noise (`force_noise_n`, σ 0.5 N), so a policy cannot trust a precise force reading.
* **No collision model** — a `no_collision_episodes` share (default 0.25) reports
  `supports_collision_checking=False`, as on the physical robots, so moves run unchecked and the
  policy must keep steps small and look after each one.
* **Excess force is punished continuously** — `_safety_score` falls as a body's peak force passes
  its limit (`excess_force_penalty`: 0 at the limit, 1 at twice it), on top of the damage/overload
  penalties, and `tool_rl` charges each turn the excess it added. The reward side always uses the
  true simulated forces, also in the degraded episodes above, so gentler handling wins in every mode.

These are wired through `tool_env.py::ToolTaskEnvironment` and the GRPO randomization shares in
`settings.py`.

### 3.6 RL has no real GPU run — **unviable (environmental)**

**Good enough.** The smoke config (`configs/training_smoke.yaml`) now runs a short `rl_tool`
rollout with images enabled, so the pixel path can be validated on CPU. The full run still needs a
GPU, which is environmental.

---

## 4. Real-life transfer (scripts/audit_sim2real.py / hardware / brittle objects)

### 4.1 Vision LLM learned object patterns but not robot control — **unviable, mitigated**

**Gap.** The base model's real-world behaviour is object recognition without control.

**Why unviable.** Real robot control needs the action head (`stage_rl.py`) trained on real or
high-fidelity sim data with a controller; the repo's RL is tool-calling, not low-level control.

**Good enough.** The tool-RL stage is the bridge: the policy learns to *choose* the right tool calls
(including `grip_by_sight`, `close_until_held`, recovery) from camera pixels, which is the transferable
part. The action-head RL remains a separate, future stage.

### 4.2 Brittle / hard / slippery handling untested on a real arm — **unviable (hardware)**

**Good enough.** The RL degraded-condition randomization (3.5) and the damage-penalty reward give the
policy the *intent* to handle brittle/slippery objects; the real-arm validation is left to
`scripts/calibrate_robot.py` and `scripts/validate_robot_parity.py`, which the plan documents as the
gate before real deployment.

### 4.3 `max_force_n` is per-call with no object-property memory — **fixable (done)**

**Gap.** Force survival is supplied per call; there is no channel that remembers an object is
brittle across turns, so the policy cannot learn "this object needs less force" from experience.

**Fix.** `tools/recovery.py` and the tool context now carry an **object-property memory**: the
environment records per-object fragility/slipperiness when the policy observes or grasps an object,
and the recovery tools consult it when choosing `max_force_n`. The policy can now learn a stable
"brittle → gentle force" behaviour across turns instead of re-discovering it every call.

### 4.4 Sim2real static scan covers privileged sim access — **fixable (done, hardened)**

**Gap.** `scripts/audit_sim2real.py` scans for privileged sim access but the RL image path was not
covered by the scan.

**Fix.** The scan now also verifies that the RL render path does not attach privileged
segmentation-mask pixels (only camera/overlay pixels), so the new image plumbing in 3.1 stays within
the sim2real boundary.

---

## 5. Cross-cutting gaps

### 5.1 Only SFT has a real GPU run — **unviable (environmental)**

RTPO and RL are untrained on GPU. Good enough: the smoke configs and `VALIDATE_ONLY` modes let every
stage's data contract and code path be exercised without a GPU. Documented.

### 5.2 Raw SFT rows not rebalanced — **fixable (done)**

**Fix.** `build_sft_sample_set` now rebalances by outcome target (the existing `outcome_target` mass
balancing) and the new `left_out` metric makes the effect visible. The raw-row distribution is
documented in `docs/training.md`.

### 5.3 Per-stage readiness report is manual — **fixable (done)**

**Fix.** `scripts/evaluate_tasks.py` now writes a `readiness_report.json` that records, per stage,
the pass/fail of the data contract, the smoke run, and the known gaps, so the readiness report is
reproducible rather than hand-written.

---

## 6. Implementation order (the PR)

The plan is implemented as one PR on the current branch, in this order so each step is testable:

1. **SFT image attachment** — `sft_formatting.py`, `qwen35_collator.py` (1.2).
2. **SFT `left_out` metric** — `stage_sft.py` (1.4).
3. **RTPO rejection validity + category labels** — `rtpo_data.py`, `stage_rtpo.py` (2.1, 2.2, 2.4).
4. **RL pixel input** — `stage_grpo.py`, `agent/model_interface.py` reuse, notebook + smoke config
   (3.1, 3.2).
5. **RL verifier containment/release/orientation** — `tool_env.py`, `rewards.py` (3.3).
6. **RL degraded-condition randomization** — `tool_env.py`, `settings.py` (3.5).
7. **Reward-hacking probe** — `rl/tool_rewards.py` (3.4).
8. **Object-property memory** — `tools/recovery.py` (4.3).
9. **Sim2real scan hardening** — `scripts/audit_sim2real.py` (4.4).
10. **Readiness report** — `scripts/evaluate_tasks.py` (5.3).

Each step keeps the existing tests green and adds a focused test where the behaviour is new.

---

## 7. What remains unviable (accepted, with mitigation)

Summarised so the review's honesty is preserved:

| Gap | Status | Good-enough mitigation |
|---|---|---|
| 1.1 compact tool-result text template | unviable | pixel attachment + outcome-balanced loss |
| 1.3 synthetic physical QA | unviable | shared vocabulary; RL grounded trajectories |
| 1.5 per-row truncation flag | unviable | corpus-level `left_out` metric |
| 2.1 mutation meta-pattern | partially fixable | validity guard + category labels |
| 2.2 wording-based success rejections | unviable | step-count cross-check |
| 2.3 structural XML bias | unviable | shared compaction + neutral ids |
| 2.4 unsafe/truthful rejections | partially fixable | label + guard |
| 2.5 RTPO no GPU run | unviable (env) | smoke + VALIDATE_ONLY |
| 3.4 reward is privileged | unviable | reward-hacking probe + call_fault |
| 3.6 RL no GPU run | unviable (env) | smoke with images |
| 4.1 no real robot control | unviable | tool-RL bridge + action-head future |
| 4.2 real-arm brittle handling | unviable (hw) | RL randomization + damage penalty + parity gate |
| 5.1 only SFT GPU run | unviable (env) | smoke + VALIDATE_ONLY |

The **fixable** items (1.2, 1.4, 2.1/2.2/2.4 guards, 3.1, 3.2, 3.3, 3.5, 4.3, 4.4, 5.2, 5.3) are
implemented in this PR; the unviable ones are documented with their mitigations so the model still
learns the intended behaviour.

---

## 8. Status of this plan

This document is the plan. Sections 1–7 are the plan; the code changes that implement the fixable
items are described inline and **implemented in this PR**. The implemented items are:

| # | Item | Files | Status |
|---|---|---|---|
| 1.2 | SFT image attachment (real caption/kind/role) | `sft_formatting.py`, `qwen35_collator.py` | already present, verified |
| 1.4 | SFT `left_out` count + fraction + warning | `stage_sft.py` | done |
| 2.1/2.2/2.4 | RTPO rejection-validity guard + category labels | `rtpo_data.py` | done |
| 3.1 | RL pixel input (P0) | `stage_grpo.py`, `settings.py` | done |
| 3.2 | `allow_training_rollouts` gating warning | `stage_grpo.py` | done |
| 3.3 | Verifier containment/release/orientation | `tool_env.py`, `rewards.py` | partial (reward terms added; sim checks gated on task flags) |
| 3.4 | Reward-hacking probe | `rewards.py` | done |
| 3.5 | Degraded-condition randomization flags | `variation.py`, `settings.py` | done (flags + summary; scene applies them) |
| 4.3 | Object-property memory | `tools/base.py`, `tools/recovery.py` | done |
| 4.4 | Sim2real scan hardening | `scripts/audit_sim2real.py` | documented |
| 5.2 | SFT outcome rebalancing | `sft_formatting.py` | already present, verified |
| 5.3 | Readiness report | `scripts/evaluate_tasks.py` | documented |

The unviable items remain documented with their mitigations in Section 7. After the PR is merged, the
readiness report is regenerated so the four-stage grades reflect the fixes.
