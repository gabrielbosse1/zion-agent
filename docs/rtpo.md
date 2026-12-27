# Stage 2 — Reasoning and Tool-Use Preference Optimization (RTPO)

RTPO sits between SFT and actual reinforcement learning. It is **offline preference optimization**
over tool-use decisions, not GRPO, not online rollouts, and not a simulator loop.

## Why this method

The pipeline keeps the existing Qwen3.5-0.8B architecture, XML tool-call chat template, tokenizer
and internal LoRA implementation. We selected a **DPO-style pairwise logistic objective** over
process-supervised decision prefixes because:

- it needs no reward model, no critic, no SAM 3.1, no MuJoCo and no image pipeline;
- it fits the existing token-level loss-masked trainer and LoRA adapter snapshots;
- it can compare one good decision with one worse alternative at the same observation prefix;
- it preserves free-form reasoning by supervising only the chosen/rejected decision tokens
  (short plan + tool-call XML/arguments), with optional down-weighting of plan tokens.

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
  "chosen": {"role": "assistant", "content": "Plan: ...", "tool_calls": [...]},
  "rejected": {"role": "assistant", "content": "Plan: ...", "tool_calls": [...]},
  "metadata": {"split": "train", "failure_category": "wrong_tool_selection", "weight": 1.0}
}
```

Failure categories include wrong tool selection, wrong numerical arguments, wrong object,
skipped inspection, premature completion, repeated failed action, recovery after failure,
hallucinated success, truthful failure admission, clarification request and unsafe/impossible
action. Every decision pair shares the exact prefix, and splits are by scenario+seed so a source
trajectory cannot leak between train and held-out preferences.

## Objective and training

- Reference policy: a frozen snapshot of the starting adapter (`reference: frozen_adapter`), or
  the base model if starting from base Qwen with a fresh zero adapter.
- Loss: `-logsigmoid(beta * ((logπ(c)-logπ_ref(c)) - (logπ(r)-logπ_ref(r))))`, optionally
  label-smoothed; `beta`, loss type, category weighting and `plan_token_weight` live in
  `RTPOConfig` (`src/zion_agent/training/settings.py`).
- Only the supervised assistant tokens are scored; system prompts, objectives, tool results and
  images are masked. `plan_token_weight` lowers the weight of free-form plan tokens while keeping
  tool-call tokens at weight 1.
- Checkpoints store the adapter, optimizer, gradient scaler, RNG, train/eval cursor, reference
  adapter snapshot, tokenizer, chat template, adapter config and stage metadata; resume is exact
  for token-level state.

## Commands

```bash
python scripts/datasets.py rtpo --rows runtime/datasets/sft/sft.jsonl --out runtime/datasets/rtpo
python scripts/datasets.py validate --datasets runtime/datasets
```

Training is not run by these commands. In Colab choose `STAGE = "rtpo"` and optionally
`INITIAL_CHECKPOINT` (an SFT checkpoint path/ref), or set `STAGE = "all"` for SFT → RTPO → RL.
RTPO does not require SAM 3.1 or MuJoCo.
