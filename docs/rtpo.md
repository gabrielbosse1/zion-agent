# Stage 2 — Reasoning and Tool-Use Preference Optimization (RTPO)

RTPO sits between SFT and actual reinforcement learning. It is **offline preference optimization**
over tool-use decisions, not GRPO, not online rollouts, and not a simulator loop.

## Why this method

The pipeline keeps the existing Qwen3.5-0.8B architecture, XML tool-call chat template, tokenizer
and internal LoRA implementation. We selected a **DPO-style pairwise logistic objective** over
process-supervised decision prefixes because:

- it needs no reward model, no critic, no SAM 3.1, no MuJoCo and no rollout loop;
- it fits the existing token-level loss-masked trainer and LoRA adapter snapshots;
- it can compare one good decision with one plausible worse alternative at the same observation
  prefix, including the pictures in that prefix;
- it preserves free-form reasoning by supervising only the chosen/rejected decision tokens
  (short plan/closing text + tool-call XML/arguments), with optional down-weighting of plan and
  final-answer text tokens.

ORPO/KTO/Rejection-Sampling variants were investigated but not added: ORPO needs a paired SFT
term mixed into the preference objective, KTO needs unpaired binary feedback, and rejection
sampling is a data-generation loop over a live model. The offline chosen/rejected pairs we
already generate fit DPO-style RTPO best, and the objective stays clearly distinct from Stage 3 RL.

## Data format

`runtime/datasets/rtpo/preferences.jsonl` (built by `scripts/datasets.py rtpo`):

```json
{
  "schema": "zion_agent.rtpo_preference.v1",
  "pair_id": "...",
  "task_id": "targeted_one_bin",
  "messages": [/* observation prefix: system, user objective, tool results */],
  "tools": [/* policy tool schemas */],
  "images": [/* image refs visible in this prefix only, message_index < len(messages) */],
  "chosen": {"role": "assistant", "content": "Plan: ...", "tool_calls": [...]},
  "rejected": {"role": "assistant", "content": "Plan: ...", "tool_calls": [...]},
  "metadata": {"split": "train", "failure_category": "visual_state_misread", "weight": 1.0}
}
```

Stored prefix messages are model-facing: system prompt compacted, image-observation notices
replaced by neutral text, tool results compacted, and no scenario names, seeds, labels or
`media/` paths in message content. Image references remain in the top-level `images` metadata
with a generic `caption: "image"`; the loadable relative `path` is the only file-derived field
and is never rendered into messages. Synthetic tool-call ids are normalized to neutral
`call_0`, `call_1`, ... on both sides in stored pairs as well as in `pair_sample`.

Every preference is built from a verified SFT row, so `chosen` is the exact SFT assistant turn at
that prefix. `rejected` is a plausible near-miss, not a self-labelled template: it uses the same
plan style and natural wording, and contains no simulator body names, paths, ground truth or
giveaway text such as "use the wrong argument" or "stop after the failure". The most useful
negatives can only be checked against the picture:

- **success completion:** at the successful final turn, chosen is the actual completion answer
  and rejected is a task-specific false-failure / wrong-state / "look again" closing in the same
  language as the chosen answer (detected from the chosen text, not only row metadata), covering
  drawers, lids, buttons, stacks, pushes/walls, holding/lifting and container placement.
- **premature completion:** at an intermediate prefix after a fresh `get_image`/localize picture,
  rejected gives a varied, natural final-answer claim built from the row's own final-answer style
  and localized objective/terms while the current image still shows the cube on the table, the
  drawer closed or the object not held; chosen is the actual next SFT decision. This category is
  capped against the final post-balance total at 8% of the dataset and spread across task
  families so it cannot dominate. Rejected claims match the chosen side's language when it is
  detectable.
- **visual state misread:** around grasp/pick/drawer turns rejected assumes the object is already
  held/over the container, that the fingers are already aligned on the handle, or that the action
  is already finished, using varied SFT-style plans for release, placement or early closing while
  the current image shows the real state.
- **wrong object / shape / colour / location:** rejected selects a different object that is really
  visible in the current prefix image (for example the other cube in a left/right or bigger/smaller
  comparison), never one already present in the chosen prompt list, so the list is not duplicated
  and the image resolves the ambiguity.
- **wrong numerical argument:** rejected keeps the chosen plan and mutates only genuinely grounded
  numeric fields such as `grasp_object.expected_width_m`/`target_force_n`,
  `pull_part.distance_m`/`force_n`, `press_part.force_n` or `grip_by_sight.firmness`. Harmless
  `set_gripper` opening tweaks, tiny retreats and pose ±1 cm edits are not generated; prompts are
  never counted as numeric edits.
- **wrong tool selection:** rejected uses a nearby plausible but wrong tool with arguments
  derived from the chosen decision (for example a straight `move_linear` instead of
  `move_to_pose`, or a direct move toward the target instead of `localize_object`), never a fixed
  unrelated pose and never teaching suppression of `get_image`/re-inspection. This category is
  capped per row and its localization variant is subsampled so visual/state contrasts get room.
- **truthful failure / clarification:** at final failure or clarification turns rejected makes a
  plausible misreading of the picture: picks one cube/bin when several are visible, assumes a
  missing object is visible, attempts an impossible fit or reach, pushes past the table edge, or
  claims a natural success sentence when the image shows it was not done. Chosen remains the
  exact truthful SFT answer, and final-answer rejected wording is matched to the chosen side's
  detected language (falling back to row metadata only when the chosen text has no detectable
  language). Tool-plan/final-answer language differences inherited from raw SFT rows are reported separately as
  `chosen_metadata_language_mismatches` / `chosen_final_metadata_language_mismatches` rather than
  making valid pairs fail validation.

Failure recovery is anchored to the **immediately preceding assistant call**, not to every turn
of a row that has masked calls somewhere:

- a failed call is detected from the tool result (`ok: false`, `data.ok: false`, `slipped`,
  `stuck`, `no_contact`, partial/failed results) or from `masked_tool_call_ids` with an
  ineffective result such as a `localize_object` returning zero instances;
- `repeated_failed_action` repeats that exact failed call (same tool and arguments) while chosen
  is the SFT correction turn;
- `recovery_after_failure` uses a varied subtle non-recovery alternative matched to the failure
  (retrying the same failing prompt with the same vocabulary, moving on as if a slipped pull
  succeeded, or abandoning an unreachable object) while chosen is the SFT recovery decision;
  masked zero-result localizations that retry with a visible but differently named object (for
  example "blue knob" after "blue handle") are preferred for these pairs.

Failure categories include `premature_completion`, `visual_state_misread`, `wrong_tool_selection`,
`wrong_numerical_argument`, `wrong_object`, `hallucinated_success`, `truthful_failure_admission`,
`clarification_request`, `repeated_failed_action`, `recovery_after_failure`,
`unsafe_or_impossible_action` and `success_completion`. Legacy `skipped_inspection` remains
weighted for old preference files but is not mass-generated for compliant SFT rows. Every decision pair shares the exact
prefix, prefixes keep only images with `message_index < len(messages)`, and splits are by
scenario+seed so a source trajectory cannot leak between train and held-out preferences. At most
one pair is generated per assistant turn and a small per-row budget (default 8) with category
caps keeps early inspection turns from dominating.

## Anti-shortcut quality checks

Rejected messages are deliberately varied rather than padded with constant templates: wording
comes from SFT plan/final/objective vocabulary, final rejection language matches the chosen answer, and
marker phrases such as a fixed picture suffix, a fixed re-look command or a fixed "cannot
continue" sentence are absent. `validate_preference_dataset()` reports a `quality` block with the
most common rejected strings, top reject-only content share, final-answer language mismatches,
chosen/rejected agreement mismatches, inherited chosen-vs-metadata language mismatches,
category share (`premature_completion_share`, `max_category_share`), positive
`success_completion_pairs`, structural side balance (`chosen/rejected_has_calls_share`,
`chosen/rejected_final_share`, `same_structure_share`, `structural_side_dominance`), length
parity (`chosen/rejected_mean_chars`, `chosen_longer_share`) and per-category parity/counts
(`by_category`, including structural and length stats). Tests guard these shortcuts, zero
language-pair mismatches, reject-only dominance, the 8% premature cap, comparable chosen/
rejected answer lengths for clarification/hallucination/truthful-failure/unsafe categories, and
SFT vocabulary overlap. The dataset also avoids multiple pairs for the same `(prefix, chosen)`
within a row. Residual: wrong-tool negatives are heuristic/unverified by a model, and tool-call
pairs retain some XML/plan-length structure from the chosen/rejected tool difference; these are
reported rather than claimed solved.

## Images

RTPO needs the pictures to make the subtle pairs meaningful. `RTPOConfig.include_images` is a
developer setting and defaults to `true`, and the notebook's `TRAINING["rtpo"]` sets
`"include_images": True` explicitly. `pair_sample` copies the prefix `images` refs into each
chosen/rejected SFT-compatible sample and marks only the final assistant decision as trainable
(`train_assistant_indices = [len(messages)]`). The pipeline passes `image_base_dir` equal to the
SFT dataset folder, so relative `media/...` paths resolve to the same files SFT trains on.
When `include_images=True`, training fails with a clear `missing_images` error if any preference
image ref cannot be resolved instead of silently dropping the picture. Setting
`include_images=False` is only useful for text-only smoke tests.

## Objective and training

- Reference policy: a frozen snapshot of the starting adapter (`reference: frozen_adapter`, the
  default), or the base model with `reference: base` (validated in `RTPOConfig`). Reference
  log-probabilities are computed in eval/no-dropout mode, then training mode is restored.
  Starting RTPO without an SFT/RTPO adapter now prints an explicit warning in both pipeline and
  RTPOTrainer; resumed checkpoints without a saved `starting_baseline` warn and report the
  fallback baseline source.
- Loss: `-logsigmoid(beta * ((logπ(c)-logπ_ref(c)) - (logπ(r)-logπ_ref(r))))`, optionally
  label-smoothed; `beta`, loss type, weighting and `plan_token_weight` live in `RTPOConfig`
  (`src/zion_agent/training/settings.py`).
- Weighting has one source: `weighting: process` applies `PROCESS_WEIGHTS` once by failure
  category; `weighting: uniform` gives every pair weight 1.0. Metadata `weight` is informational
  only. Synthetic pair tool-call ids are neutral (`call_0`, ...) so rejected-side labels cannot leak.
- Only the supervised assistant tokens are scored; system prompts, objectives, tool results and
  images are masked. `plan_token_weight` lowers the weight of free-form short plans and closing /
  auxiliary answer text while keeping tool-call tokens at weight 1; each side is weighted
  independently and weight coverage is recorded in `token_weighting` metrics.
- Held-out preference evaluation is deterministic and stratified over categories/families, uses
  the configured `plan_token_weight` including applying per-side token weights to
  `_sequence_logprobs`, and reports `preference_accuracy`, `preference_pairs`,
  `preference_requested`, `preference_skipped` with reasons/details, `preference_plan_token_weight`,
  `preference_weighted_pairs`, distribution and `by_failure_category` instead of silently
  skipping pairs.
- The RTPO evaluation merges this preference report with the same SFT held-out text/tool suite
  used by SFT (`overall_accuracy`, tool selection/validity, language metrics) and gates both
  against the starting SFT adapter baseline captured inside RTPOTrainer (or restored on resume).
- Checkpoints store the adapter, optimizer, gradient scaler, RNG, train/eval cursor, reference
  adapter snapshot, starting SFT baseline, tokenizer, chat template, adapter config and stage
  metadata; resume is exact for token-level state.

## Commands

```bash
python scripts/datasets.py rtpo --rows runtime/datasets/sft/sft.jsonl --out runtime/datasets/rtpo
python scripts/datasets.py validate --datasets runtime/datasets
```

Training is not run by these commands. In Colab choose `STAGE = "rtpo"` and optionally
`INITIAL_CHECKPOINT` (an SFT checkpoint path/ref), or set `STAGE = "all"` for SFT → RTPO → RL.
The notebook rebuilds `rtpo/preferences.jsonl` from the available SFT rows on every run, so a
downloaded dataset cannot silently keep stale preference pairs. RTPO does not require SAM 3.1
or MuJoCo.
