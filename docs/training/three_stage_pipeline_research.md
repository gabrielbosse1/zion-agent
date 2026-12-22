# Three-stage Qwen 3.5 0.8B robotics training pipeline — research & design notes

This document records the architecture/checkpoint/template/algorithm investigations and
the concrete design of the Stage 1 SFT → Stage 2 GRPO → Stage 3 general RL pipeline in
`src/zion_agent/training/`. All measurements below distinguish **verified locally** from
**estimated** or **not yet run**.

## 1. Qwen 3.5 0.8B compatibility (verified against real config/tokenizer files)

Model `Qwen/Qwen3.5-0.8B` (revision `2fc06364715b967f1860aea9cf38778875588b17`, Apache-2.0,
public/ungated):

| Property | Verified value |
|---|---|
| Architecture | `Qwen3_5ForConditionalGeneration` (hybrid VLM) |
| Language layers | 24 total: 18 linear-attention Gated DeltaNet + 6 full attention |
| Hidden / FFN | 1024 / 3584 |
| Attention | 8 query heads, 2 KV heads, head_dim 256 (text); linear-attention key/value head dim 128 |
| Tokenizer | Qwen tokenizer, `len(tokenizer) == 248077` (`vocab_size 248044` + added special tokens); vocab padded to 248077 in the config |
| Vision | 12-layer ViT, hidden 768, patch 16, spatial merge 2, temporal patch 2 |
| Precision/weights | BF16 safetensors ~1.746 GB (`1,746,882,752` bytes) |
| Chat template | Qwen3.5 Jinja template with XML tool calls; `enable_thinking=True/False`; multimodal image placeholders |
| Required runtime | `transformers >= 5.27` (local verification used 5.27.1 with torch 2.9.1) |

### Chat/tool-format findings (verified with the real `chat_template.jinja`)

1. **Tool-call arguments must be mappings** in the template message:
   `{"role":"assistant","tool_calls":[{"type":"function","function":{"name":...,"arguments":{...}}}]}`.
   Passing JSON strings raises `TypeError: Can only get item pairs from a mapping` in the
   Jinja template. `qwen35_chat.normalize_messages_for_qwen` converts our dataset's
   `{"name", "arguments"}` representation to this format.
2. Assistant tool calls render as XML:
   ```xml
   <tool_call>
   <function=get_image>
   <parameter=camera>
   overhead
   </parameter>
   </function>
   </tool_call>
   ```
   The legacy VisionPsy2 collator assumed JSON tool calls and could not locate XML tool
   spans. `parse_qwen35_tool_calls_with_errors` parses XML (and tolerantly falls back to
   fenced JSON) and reports malformed XML explicitly.
3. Tool responses render as `<tool_response>` user blocks; assistant turns after the latest
   user query are wrapped in `<think>...</think>` depending on `enable_thinking`.
4. A full dataset row is ~117,028 tokens with all 76 tool schemas; the compacted decision
   point samples are ~2,670–4,340 tokens before images (measured on row 0, real tokenizer).
   Tool schema compaction reduces 76 tools / ~96k JSON chars to 10–14 tools with stripped
   nested parameter descriptions (e.g. 14 core tools ≈ 2,692 JSON chars ≈ 800 tokens).
5. `build_qwen35_loss_mask` locates target character spans in the rendered template and
   maps them to tokens with offset mappings (or processor-expanded-ID reconstruction for
   images), training only valid assistant tool-call XML blocks + guarded short `Plan:` text
   (or auxiliary answer content). On the real dataset row all 22 spans were located
   (`unlocated=0`); smoke assertions confirmed system/user/tool-response/final prose and
   `<|im_end|>` never receive loss.

### Checkpoint alternatives (HF API checked; real accessible public checkpoints)

| Checkpoint | Revision | Why / why not default |
|---|---|---|
| `Qwen/Qwen3.5-0.8B` | `2fc06364…` | **Default**: official post-trained conversational/tool/thinking/multimodal checkpoint, Apache-2.0, strongest starting point for tool-use SFT/RL. General benchmarks are modest, hence this pipeline's specialization. |
| `Qwen/Qwen3.5-0.8B-Base` | `dc7cdfe2…` | Pretrained-only sibling with the same hybrid VLM backbone; its control tokens are trained for chat templates / PEFT, but it lacks post-trained instruction/tool behavior. Supported as explicit config; higher SFT data requirement and forgetting risk. |
| `qvac/VisionPsy2-850M` | `f394118e…` | Third-party fine-tune of Qwen3.5-0.8B with strong in-house vision/OCR/instruction claims and a **non-thinking** template (forces an empty think block). Supported as optional vision-heavy experiment; not default because tool/agentic behavior and benchmarks are third-party/in-house rather than official post-trained. |
| Other 0.8B Hub results | — | Mostly GGUF/quantized, uncensored, task-specific, or derivative merges; not appropriate training foundations. |

## 2. Stage design and algorithm choices

### Stage 1 — optimized tool-use SFT (`stage_sft.py`, `sft_formatting.py`)

* **Decision-point samples** instead of full long demonstrations: each assistant
  tool-calling turn becomes its own compact context → plan/tool-call target. This teaches
  reusable observe → measure → plan → act patterns without memorizing 100k-token action
  histories.
* **Compact observations**: verbose tool responses (depth grids, image paths, RLE masks)
  are reduced to structured summaries preserving `ok`/error/state/telemetry; the system
  prompt is a compact robotics-harness prompt; only relevant/core tools are included.
* **Prompt variation**: only the objective wording varies (EN/pt-BR and structures); tool
  schemas, observations, targets and rewards remain identical.
* **Auxiliary physical reasoning**: deterministic bilingual relational QA rows mixed into
  SFT at `auxiliary_ratio` (default 0.15) with `synthetic_relational_supervision=True`.
* **Loss contract**: exact Qwen3.5 XML span masking; only assistant targets train.
* **Optimization**: AdamW, cosine LR with warmup, gradient clipping, optional gradient
  checkpointing, resumable checkpoints (adapter + optimizer + step + history), periodic
  held-out evaluation and automatic best-checkpoint restore + stop on regression.

### Stage 2 — GRPO for reasoning/physical/control (`stage_grpo.py`)

* Online rollouts use `ToolTaskEnvironment` → production `HarnessApp` → `POVSession` →
  `ToolRegistry` (same tools/safety/sanitization as production; no scripted policy).
* Rewards come from the independent post-attempt verifier plus bounded process terms:
  tool-schema validity, task success, independent verification, safety, concise thinking,
  recovery, multi-view verification, physical observation coverage, action efficiency and
  post-action verification. Model self-claims never earn task/verification reward.
* GRPO group-normalized advantages (clamped ±5), clipped PPO/GRPO ratio, k3 KL estimator
  against a frozen reference adapter (swap-in/out avoids a second 0.8B copy), entropy
  bonus/monitoring, gradient clipping, optional Stage-1 replay SFT, reward-hacking
  detection, KL-spike/regression gates and periodic evaluation.
* **Why GRPO here**: no value critic needed for sequence/tool rollouts, group-relative
  advantages are robust to reward scale, and it fits the verifier-backed task setting. PPO
  with a value head is used in Stage 3 where dense per-step rewards exist.

### Stage 3 — general RL over robot-agnostic MuJoCo/Menagerie (`stage_rl.py`)

* Uses `zion_agent.rl.RobotAgnosticRLEnv` tasks (`reach`, `reach_sorting`, `pick_place*`,
  `sorting`, `connector_insert`) and configured Menagerie robots. No scripted solution or
  demonstration is used as a learning substitute; unavailable Menagerie models are
  explicitly reported and skipped, never silently replaced.
* **Tokenized discrete action codec**: each action dimension is quantized into `n_bins`
  bins (default 5) with token names `<act_bin_i>`; the codec encodes/decodes normalized
  joint-delta/gripper commands in `[-1, 1]`.
* **Qwen-compatible PPO**: Qwen3.5 hidden state of the compact observation prompt feeds a
  lightweight discrete policy head (`action_dim × n_bins`) and value head. LoRA weights +
  heads train with PPO clipping, GAE, value loss, entropy bonus, KL to the frozen Stage-2
  reference (adapter snapshot + reference heads), gradient clipping and Stage-1/2 replay.
  This avoids relying on unsupported vLLM/Unsloth fast inference paths and keeps memory
  bounded on a T4.
* Held-out robot/task configurations and text capability evaluation are run at eval
  intervals; regression/KL gates restore the best checkpoint and stop.

## 3. LoRA vs full fine-tuning investigation

| Option | Trainable params (approx/estimate) | T4 feasibility | Notes |
|---|---|---|---|
| Internal LoRA r=16 on linear-attention + attention + MLP (+ vision) | ~0.3–0.6% of 0.8B (estimate; exact count reported at runtime) | Best default; fits T4 with BF16/FP16 + grad checkpointing | No PEFT dependency; exact target resolution via `lora.resolve_lora_targets`; merge/unmerge supported; adapters small (~tens of MB) and easy to upload/merge. |
| PEFT LoRA (`adapter_backend="peft"`) | same order | feasible | Optional explicit backend; missing `peft` raises `peft_missing`, never silently falls back. |
| QLoRA 4-bit NF4 + LoRA | base weights ~4-bit (~0.9–1.1 GB estimate) + adapters | feasible; lower memory | Requires `bitsandbytes`; explicit error if missing. `adapter_mode="qlora"` or `quantization="4bit"`. |
| Full fine-tuning | 100% (~0.8B) | Tight on T4; needs memory-saving tricks, smaller batch/seq or A100 | Supported for completeness with explicit config; no reference adapter snapshot (KL coefficient should be 0 or a separate reference model used). Higher forgetting risk. |

Hyperparameter guidance: LoRA `r=16`, `alpha=32`, `dropout=0.05` (0.0 if throughput/VRAM
limited), LR ~2e-4 for SFT, ~2e-5 for GRPO, ~1e-4 for Stage-3 heads+LoRA, weight decay
0.01, grad clip 1.0, warmup 5%, cosine decay. Target modules include Qwen3.5 linear-attention
`in_proj_qkv`/`in_proj_z`/`in_proj_a`/`in_proj_b`/`out_proj`, full-attention `q/k/v/o_proj`,
MLP `gate/up/down_proj`, and vision projections; `train_linear_attention=True` is important
because 18/24 layers are Gated DeltaNet layers. Adapters can be merged with
`lora_adapter.merge_lora` for a compact single-model export; the default export keeps the
small adapter + processor + heads for reproducibility.

## 4. Collapse / catastrophic-forgetting safeguards (implemented)

1. KL to frozen reference (Stage 2 `ReferenceAdapter` swap; Stage 3 reference adapter +
   initial heads) with KL-spike stop/restore.
2. Conservative clipped updates (PPO/GRPO ratio clipping, bounded advantages, grad clip).
3. Reward normalization per GRPO group; verifier-gated success reward.
4. Cosine LR schedule with warmup; AdamW weight decay.
5. Stage-1 replay SFT mixed into Stage 2/3 updates (`replay_weight`, deterministic).
6. Held-out evaluation between stages and at intervals (EN/pt-BR, held-out wording/robots/
   dimensions, tool selection/validity, physical reasoning, degenerate outputs).
7. Entropy / KL / loss / grad-norm / reward tracking (`training_stability_metrics`).
8. Reward-hacking detection: repeated identical tool loops, excessive calls, high reward
   without verified success, unverified success claims, invalid tool rate, repetitive text.
9. Automatic stop + best-checkpoint restore on regression gate or KL spike.
10. Frequent resumable checkpoints (adapter/model, optimizer, step/history, processor).
11. Synthetic physical-reasoning auxiliary data + prompt variations to improve
    generalization without changing task semantics.
12. Stage toggles and explicit failures (no silent random-rollout/fake-reward fallback).

## 5. Physical-relationship training

`physical_reasoning.py` generates deterministic bilingual (EN/pt-BR) relational examples
from actual robot model specs and analytic geometry — explicitly labelled synthetic
supervision, not measured sensor data:

* **Gripper width**: closed gap + travel → opening percent via `RobotModelSpec.percent_for_gap`.
* **Relative positions / distances**: TCP current vs target → `move_relative` deltas and
  Euclidean distance.
* **Coordinate transforms**: mount position/yaw world ↔ robot base transforms (rotation
  about +Z, translation).
* **Reachability**: target distance vs reported reach → reachable + suggested tool.
* **Joint-to-TCP FK**: vendored pure-NumPy B601 kinematics.
* **Action displacement**: start + relative delta → resulting TCP position.
* **Force/contact**: force limit, measured force, slip flag → diagnosis/action
  (`over_limit`, `slip`, `no_contact`, `stable_contact`).
* **Tool selection**: robot limits, IK check, collision check, grasp, verify grasp, image,
  force telemetry.

Splits: train uses lower/typical dimensions and in-distribution robots; `eval_heldout` uses
upper/unseen dimensions, held-out robot configurations (`trs_so_arm100`, `trossen_wx250s`)
and unseen wording. A small smoke count still deterministically yields both splits. The
grader checks numeric tolerances/tool names from the structured expected answer. Auxiliary
SFT is mixed into training; evaluation is separate and never used as a substitute for
interactive RL.

## 6. Prompt variation pipeline

`prompt_variation.py` loads the curated 31-task `grpo_dataset_v2_prompts.json` (3 EN +
3 pt-BR human paraphrases per task) and produces 589 variants: canonical/paraphrase plus
concise/detailed/structured/spatial/verification/robot-adaptive wrappers in both languages.
Every variant carries a shared semantic contract hash (`task_id`, action, target body,
target prompt, arm); `apply_prompt_variation` asserts system prompt, tools, assistant/tool
messages and images are unchanged and only the objective wording changes. Train structures
are canonical/paraphrase/concise/detailed; structured/spatial/verification/robot_adaptive
are held out for wording generalization. pt-BR uses curated paraphrases plus fixed
Portuguese templates, not mechanical translation; technical tokens (USB-C, NVMe, P2,
Ethernet, etc.) are preserved.

## 7. Evaluation & tracking

`evaluation.py` builds held-out cases from `eval_heldout` physical rows + bilingual tool
selection cases. Metrics: task success, tool-call validity, tool selection accuracy,
gripper positioning, spatial/kinematic reasoning, physical relationships, overall accuracy,
generalization to unseen objects/dimensions/robots/wording, EN vs pt-BR accuracy,
actions-per-success, degenerate-output rate, reward/KL/entropy/loss/grad-norm history, and
catastrophic-forgetting indicators. Metrics are saved as JSON (`baseline_eval.json`,
`stage*_metrics.json`, `pipeline_result.json`) with an experiment fingerprint.
Regression thresholds are configurable in the notebook's first cell; failures fail closed
and restore the best checkpoint.

## 8. Verification evidence (what was actually run locally)

* Base `.venv` full test suite after implementation: see `GOAL.md` / final run log
  (all tests passing; `.venv` has no torch/transformers, so heavy model paths are exercised
  in `.venv-ai`).
* `.venv-ai` (torch 2.9.1, transformers 5.27.1): real Qwen3.5 tokenizer/chat template loaded
  offline; tiny `Qwen3_5ForConditionalGeneration` model forward/backward; LoRA target
  injection (41 linear targets, 4 non-linear skipped, trainable >0); exact loss mask on
  dataset row (22 spans, 0 unlocated); collator batch with truncated/processor paths; full
  tiny SFT fit + checkpoint resume; full tiny GRPO fit with production MuJoCo env rollout +
  reference KL + replay; full tiny Stage-3 PPO fit in `RobotAgnosticRLEnv` (`reach`) with
  tokenized action codec.
* Not run locally: full `Qwen/Qwen3.5-0.8B` training on a T4/A100, real Menagerie robot
  Stage-3 training campaign, HF upload, private/public GitHub clone inside Colab. These are
  explicitly reported as not run, not claimed as validated.

## 9. Honest limitations

* Full-scale training quality and T4 timings are not measured; memory figures above are
  estimates and must be verified with the notebook smoke mode before production.
* Stage 3's lightweight actor/critic head is a discrete-control baseline, not a full
  continuous VLA policy; image observations are summarized as shape/statistics in the text
  prompt for the lightweight head.
* Stage 2 rollouts use compact text observations (no image attachments) to keep T4 context
  bounded; vision-capable SFT and optional vision LoRA targets are still trained.
* Synthetic relational rows are not sensor data; real force/contact learning comes from
  verifier/telemetry rewards in simulation.
* Local SAM 3.1/SmolVLA/Qwen inference and dedicated-PC asset/task validation limits remain
  as documented in `docs/limitations.md`; the notebook never downloads model weights
  automatically.
