# Zion Agent — pre-run-3 production review

**Date:** 2027-01-01 · **Baseline:** branch `arena/71268ee7-zion-agent` (from `main` @ `50a679b`)
**Scope:** production agent loop, tool registry, SFT → RTPO → tool-RL pipeline, simulation /
benchmark / real-robot parity, simulator-truth leaks, and deployment capability for precise
SAM-guided work (cable plugging, grippers).

## Verdict

**Fix first (small fixes, ~1.5–2.5 focused days), then run a small, instrumented run 3.**
Do not start the full three-stage run today. The harness architecture is fundamentally sound —
one tool path, sanitized observations, verifiable rewards — but there are five cheap defects
that would either silently corrupt the RL signal or make run-3 results untrustworthy. All five
are listed in §9 with effort/value. After those, a deliberately-sized run is a good idea; the
budgets in the code as shipped are too small and partly accidental (§7).

---

## 1. Scores

| Area | /100 | One-line reason |
|---|---|---|
| SFT (format, masking, data correctness) | **74** | Masking/rendering/serving parity excellent; tool coverage poor (29 of ~88 tools demonstrated) |
| RTPO | **60** | Sound DPO mechanics, but rejected data is synthetic templates — the run-2 shortcut pattern is not excluded |
| Tool-RL (stage 3 PPO, the real "RL") | **70** | Production env, honest fault attribution, verifiable reward; logprob/sampling mismatch + accidental tiny budget |
| Legacy GRPO stage | **68** | Same core as tool-RL; group-normalized, healthy guards; superseded by tool-RL in the default pipeline |
| Legacy discrete-action RL (`rl` stage) | **45** | A different policy interface (binned actions, image *statistics*); fine as research, dangerous if mistaken for tool-policy training |
| Harness parity & leak control (sim/bench/real) | **82** | Sanitizer, spatial flagging and force-source honesty are genuinely good; gaps in collision support, render size, context-summary divergence |
| LeRobot benchmarks through the same tools | **76** | Real `ToolRegistry` path, honest no-force/no-depth arms; small picture size and forced pair-camera config |
| Deployment: precise SAM cable plugging | **55** | Tools and RL tasks exist; SFT coverage near-zero (plug_in ×7), precision chain unproven on real hardware |
| Deployment: controlled gripper closure | **78 sim / 70 real** | Three honest closing modes; real B601 force is a torque estimate with ~1 N bias |
| Deployment: general real-life task handling | **62** | Menagerie + variation + benchmarks help; SFT task diversity is thin (55 trajectories, ~11 scene families) |

---

## 2. Data-usage audit — what each stage actually trains on

**SFT** trains only on assistant turns (short plan text + tool-call XML + closing answers),
masked exactly at the rendered spans (`training/qwen35_collator.py`, `qwen35_chat.py`).
System prompt, user messages, tool results and think wrappers are correctly excluded.
Two data-usage problems:

- **Coverage:** the 55 trajectories (823 turns, 1,065 calls) demonstrate only **29 of ~88**
  registry tools (80 literal names + 8 dynamically registered contact skills). Dominant:
  `move_linear` 162, `solve_ik` 142, `set_gripper` 98, `grasp_object` 62, `localize_object` 59,
  `get_depth_map` 57. Near-absent: `grip_by_sight` **4**, `verify_grasp` **2**,
  `assess_grip_stability` **1**, `servo_contact_move` **1**, `plug_in` **7**, `get_image` **5**.
  Never demonstrated: all `todo_*`, script tools, `wam_*`, `move_joint`, `plan_trajectory`,
  `get_camera_list`/`get_camera_intrinsics` (which the system prompt tells the model to read
  first), `get_tracked_objects`, `execute_python`, `emergency_stop`, `open/close_gripper`, waits.
  At deployment these tools exist; the policy must generalize their format from neighbors or
  it will misuse them. The dataset is ~851 samples (749 trajectory + 102 auxiliary,
  `training/settings.py:111`), 220 steps ≈ two 70–75 min T4 sessions.
- **Image count mismatch:** the SFT collator loads *every* recorded image for a sample and
  fails loudly if one is missing (good), but deployment caps images per turn
  (`llm.max_images_per_turn`). SFT rows can therefore contain more images than deployment
  will ever show. Mild, but free to fix by capping at reconstruction time.

**RTPO** trains on real SFT prefixes (chosen = recorded assistant turn, images included)
against *synthetic* rejected continuations (~12 mutation categories). Plan tokens are
down-weighted ×0.25, so most gradient lands on tool-call tokens — good. But inspection turns
are skipped as chosen, so the `skipped_inspection` process weight is inert, and there is no
generator that teaches "*look* before acting when unsure" as a chosen behavior (§6).

**Tool-RL / GRPO** train on the model's own generated spans only (tool results are context,
never targets — correct), with an SFT replay sample mixed in per step
(`replay_weight=0.1`, `training/stage_grpo.py` `_add_replay_gradient` via
`trainer_base.py:144`). The critic additionally reads three *privileged* features (turn
fraction, true task progress so far, failed-call share) from **detached** hidden states
(`training/stage_tool_rl.py:_weigh`, `stage_grpo.py:810`). Privileged features are
training-only and their gradient never reaches the language model — legitimate, and clearly
documented in the module docstring. No leak into the deployed policy.

**Legacy discrete RL** (`training/stage_rl.py`) reduces camera images to mean/std statistics
(`state_values`) and emits binned numeric actions through a separate prompt
(`build_stage3_prompt`). It does not train tool calling at all. Keep it out of the run-3
stage list.

---

## 3. Parity audit (sim / benchmarks / real / stages)

| Surface | Verdict | Evidence |
|---|---|---|
| One tool implementation | ✅ | Everything funnels through `ToolRegistry.execute`; benchmarks attach a robot+cameras to a real `HarnessApp` (`benchmarks/tool_play.py:attach`) |
| System prompt | ✅ mostly | Single versioned `configs/prompts/agent.md`; `build_system_prompt_now` adds context summary + sanitized robot summary (`agent/model_interface.py:100-113`) and is used by deployment, POV sessions and tool-env resets |
| Context summary mid-episode | ⚠️ | Deployment rebuilds the prompt *with* `ContextManager.summary_text()` every request; GRPO `_play` reuses the reset prompt for the whole rollout, so long-horizon summarization behavior is never trained |
| Tool schemas offered | ✅ | Full deployed registry in SFT rows, RL rollouts, eval cases (`default_full_tools()`) and benchmarks (`model_facing` tools) |
| Image delivery | ✅ mostly | Images only as tool results (`llm_images`, masks excluded, capped); RL attaches ≤4/turn like deployment. SFT uncapped (above) |
| Chat format / thinking | ⚠️ **P0** | Training renders `enable_thinking=False` everywhere; the generic OpenAI-compatible deployment provider (`config.py` LLMConfig, temp 0.2, max_tokens 2048) sends no `chat_template_kwargs`, so the server default decides — unverified against the training render |
| Render / camera resolution | ⚠️ **P0** | SFT recording forces 320×240 (`training/recording.py:72`); RL render defaults 320×240 (`settings.py:225-226`); but deployment presets `normal`/`remote` are 640×480 (`config.py` MODE_PRESETS). A policy deployed at 640px sees a different image scale than it trained on |
| Collision checking | ⚠️ | Sim reports real verdicts; real B601 reports `supports_collision_checking=False` and Cartesian moves proceed unchecked (`require_collision_model_for_cartesian` defaults False). SFT demonstrates `check_collision` 54× in sim; on the real arm the model gets "unsupported" and must improvise. RL's `no_collision_episodes=0.25` exists but targeted tasks bypass variation (§7) |
| Force feedback | ✅ | Honest per-adapter sourcing: B601 `motor_torque` estimate in sim and real; LeRobot-class menagerie arms `none`; `sim_contact` only if the model declares a sensor (`robots/simulation.py:_force_feedback_mode`) |
| Sampling (RL-internal) | ⚠️ **P0** | Sequential generation uses temperature+top_k(50)+top_p(0.95) (`stage_grpo.py:296-301`); the batched path uses temperature+top_k only (`training/prompt_cache.py:129`); logprob recompute divides by temperature only (`stage_grpo.py:798`). Behavior ≠ recomputed distribution |

Images appearing only as obvious returns from model-requested tools: **satisfied** in
deployment, RL and benchmarks. The one exception is the *evaluation* suite, which forces
recorded pictures into the prompt (§9, fix 5) — that measures "given pictures, pick the tool",
not "request a picture when needed".

---

## 4. Information leaks

No critical leak found into model-facing messages. The sanitizer (`sim2real.py`) strips
scene/generation/robot-model/provider/timing keys, masks, paths and calibration, renames
`sim:` cameras, and scrubs banned vocabulary fail-closed. Spatial results are honest:
world-frame centroids only with a known camera pose, otherwise camera-frame or flagged
surface estimates with stated error; no-pose/no-depth returns 2D only with "do not guess
metres" (`perception/spatial.py`, `tools/perception_tools.py`). Exact simulator positions
from verification land in provenance files, not training rows
(`training/reconstruct.py:286-314`). Residual risks, in order:

1. `get_perception_status` returns the full `last_result` — its safety depends entirely on
   the sanitizer covering every key spatial computation can emit. Worth an audit test.
2. Benchmark cameras expose exact pose/intrinsics. That is calibration-honest *if* the real
   deployment rig is calibrated the same way; it is not a leak, but it is an assumption.
3. `table_height_m` (default 0.10 m) is a config constant the whole grasp stack trusts.
   Wrong on the real rig ⇒ every surface-relative height is wrong by the same amount.
4. Reset packages carry `seeds` beside model-facing fields; they never enter `messages`
   (verified), but keep it that way — `_prompt_messages` in GRPO is the only consumer.

---

## 5. SFT deep dive

**What's right:** replay-based reconstruction (trajectories are *replayed* through the
production tools with SAM 3.1 and independently verified, never regenerated from stale
recordings); dataset stamp forces rebuild after code/prompt changes; derived seeds make it
repeatable; loss masking is exact at the token-span level; vision LoRA adapters are included
by default in every stage config (`settings.py:52,144,237` `include_vision=True`).

**What's weak:** the demonstrated policy is an open-loop script — short pre-written plans
(≤126 chars) followed by `solve_ik`+`move_linear` sequences. It teaches format and the
happy path well, and recovery poorly (16 of 55 trajectories are labeled recovery, but the
*plans* are still written as if they already knew the outcome). Combined with §2's coverage
gaps, SFT produces a model that is fluent in ~29 tools and improvising in the rest.
`grip_by_sight` — arguably your most deployment-robust grasp tool — appears 4 times in 2
hand-written trajectories. `verify_grasp` (2) and `assess_grip_stability` (1) are effectively
untrained, so the "close, verify, then trust" loop the prompts preach is not the behavior
SFT installs.

## 6. RTPO — will it improve reasoning after SFT plans?

**Partially, and with a named risk.** Mechanically it is a clean DPO-style stage: frozen
SFT adapter as reference, β=0.1 anchor, preference-accuracy eval and a regression gate
against the SFT baseline, 120 steps actually has time to matter but also to drift. It should
improve *calibration at states SFT already visits*: truthful admission vs false "done",
not repeating a failed call verbatim, confirming success after a verification look.
Those categories exist in the rejected generators.

But the run-2 failure mode — "reasoning says it slipped; ignore it and continue" — is a
*style* shortcut, and synthetic template-written rejected text is exactly the kind of signal
a 0.8B model can learn as style rather than substance. Plan-token down-weighting (×0.25)
helps. Nothing in RTPO teaches recovery in states SFT never reached, and because inspection
turns are never chosen, RTPO cannot teach "look first" as a positive behavior. Expect:
honesty ↑, novel-scene recovery ≈ unchanged. Real recovery has to come from tool-RL
rollouts (and, better, from harvesting real failed continuations from those rollouts as
future RTPO pairs — a flywheel the code doesn't have yet).

**Stability for RL:** yes, structurally. Same chat format, same tools, KL anchor + SFT
replay + regression gate in tool-RL all protect the format. The danger is RTPO sharpening a
shortcut that RL then amplifies; the eval gate (§9 fix 5) is currently too weak (tool-name
only) to catch argument-level damage.

## 7. RL deep dive (tool-RL is the stage that matters)

**Environment:** rollouts run the production `ToolTaskEnvironment`
(`HarnessApp → POVSession → ToolRegistry`, SAM 3.1 mandatory). Default tasks:
`targeted_one_bin`, `targeted_straight_drawer`, `targeted_two_colours`, `connector`,
`cable_routing_a`, `bench_plug`; default robots: `franka_emika_panda`, `robotstudio_so101`,
`trossen_wx250s` (`settings.py:482-493`) — genuinely unseen Menagerie-class arms, including
two no-force platforms. Good.

**Variation gap (important):** the GRPO/tool-RL variation shares are well chosen on paper
(clean 0.25 / no-depth 0.15 / some-depth 0.25, camera shift 2 cm + 1.5°, depth noise 2 mm +
0.5% scale + 2% dropout, cable bend 6°, no-force 0.20, no-collision 0.25, force offset/noise)
and flow into `reset(**variation)` — **but** `targeted_*` tasks (3 of the 6 defaults) route to
`_reset_targeted`, which ignores those kwargs entirely, and `varied_*` tasks call
`_unwrap_robots()`, skipping degraded-capability episodes (`training/tool_env.py:299-302,365-399`).
Targeted layouts do randomize placement per seed, so those tasks aren't static — but they get
no camera/depth/force degradation. Effective robustness training is therefore task-dependent
in a way nobody chose deliberately.

**Reward:** verifiable and thoughtfully fault-attributed. Independent post-episode verifier
decides success; progress deltas give signal on unsolved tasks; environment-caused errors
(camera down, SAM unavailable…) score fault 0 instead of punishing the model
(`rewards.py:ENVIRONMENT_ERROR_CODES`, `call_fault`); excess-force penalty is continuous;
process shaping is bounded ≤0.11; group advantages use a 0.1 spread floor so tiny reward
noise isn't amplified into fake lessons. The per-turn split (`turn_rewards`) dumps the
success/speed residual onto the last turn — critic/GAE has to carry credit backward, which
works but is high-variance on 30-turn episodes.

**Math defect (P0):** as noted in §3, behavior sampling applies top-k/top-p warpers that the
logprob recompute ignores, so PPO ratios are biased for tail tokens; and the batched sampler
differs from the sequential one. With images on, collection falls back to sequential, which
limits the blast radius — but the recompute mismatch remains.

**Budget accident (P0):** `ToolRLConfig` inherits `GRPOConfig.max_steps=20`
(`settings.py:155`) unless overridden; 2 of those steps train only the critic. A default
tool-RL run may be ~20 policy steps × group size — far too small to change behavior, and
small enough that "run 3 showed no RL effect" would be a meaningless conclusion. Set the
budget deliberately (see §10).

**Collapse protection:** repeat-streak stop, `collapse_rate` logging, entropy bonus 0.005,
KL to reference (k3 estimator, clamped), replay gradient, regression gate with
stop-after-3-bad-checks. Reasonable. Nothing prevents slow format erosion across many steps
except the gate — whose weakness is fix 5.

## 8. Deployment capability answers

**Precise SAM cable plugging — not yet proven.** The chain exists: SAM localize → depth or
pair-camera triangulation (flagged estimates, xy dropped if >0.25 m with unknown height) →
`plug_in` (force skill, or position-spiral fallback at 2 mm steps when no force) →
`search_hole`/`servo_contact_move`. `connector`, `cable_routing_a`, `bench_plug` are in the
tool-RL task list, so RL will get real, verifiable practice. But SFT demonstrates `plug_in`
7 times, the position fallback's precision is bounded by localization error (centimetres
without depth), and everything trusts `table_height_m`. Before claiming cable competence:
run `bench_plug` on the real B601 in no-depth configuration and measure success + peak force.

**Controlled gripper closure — good design, honest modes.** Force path tracks a free-motion
baseline (so sensor bias doesn't trigger false contact), stops at target force, then reports
`awaiting_verification`. No-force robots divert to width-based or incremental closing.
`grip_by_sight` is genuinely replicable on real hardware: SAM via the same perception
manager, wrist-eye learning from finger motion, picture/movement stopping, and a
lift-and-look "came along" check; its vision-model judge is optional. Real-B601 caveat:
force is a motor-torque estimate (~1 N friction bias, assumed 30 mm lever, scale 1.0 N/N·m
measured in sim) — treat force targets as approximate and prefer `firmness="soft"` for
cables. One inconsistency to fix: the force-path result reports base-class jaw constants
(0.0/0.100 m) while some robots have different travel (`perception/spatial.py` hardcodes
/0.100).

**Real-life task handling:** plausible but unproven. Strengths: same tools everywhere,
Menagerie diversity in RL, benchmark tasks (MetaWorld/RoboCasa behind real arms), language
variants. Weaknesses: thin SFT task diversity, context-summary behavior untrained, 640px
deployment mismatch, collision-unsupported improvisation. The repo already has the right
instruments — `scripts/evaluate_tasks.py` on held-out seeds (5000–9999), the benchmark
runner, filmed environments — use them as the go/no-go gate instead of training loss.

---

## 9. Fix-first list

### P0 — before any run-3 training (all small)

| # | Fix | Effort | Value |
|---|---|---|---|
| 1 | **Thinking/template parity:** send `chat_template_kwargs={"enable_thinking": false}` from the OpenAI-compatible provider (or pin the server template), and diff one rendered deployment prompt against the training render | 2–4 h | Removes a silent train/deploy prompt mismatch on the first generated token |
| 2 | **Sampling-distribution parity:** apply the same temperature+top-k+top-p warpers in `_forward_logprobs` recompute (or sample rollouts with temperature only). Also make batched/sequential samplers identical | ~0.5 d | PPO ratios stop being biased; RL gradient stops teaching artifacts |
| 3 | **Set tool-RL budget deliberately** (`max_steps`, `group_size`, critic warmup proportion) and confirm variation routing for `targeted_*` tasks — either route the shares through or document that targeted layouts carry randomization alone | ~2 h config + optional small code change | Run 3 becomes an actual experiment instead of 20 accidental steps |
| 4 | **Pin deployment resolution to 320×240** for the policy (sim preset + real camera config), or add multi-resolution training later | ~1 h + smoke capture | Removes image-scale shift between training and deployment |
| 5 | **Strengthen the eval gate:** grade arguments (not just tool name) for critical tools, and add a "must look first" case whose correct first call is `get_image`/`inspect_multiview`/`localize_object`. Current grading is name+validity only (`training/evaluation.py:299-304`) | ~0.5 d | Gates actually catch the regressions they exist to catch; run-3 results become trustworthy |

### P1 — before relying on real-robot behavior (can follow the smoke run)

6. **Context-summary parity in RL:** rebuild the system prompt inside `_play` via
   `build_system_prompt_now` as deployment does, or disable summarization for the policy
   profile. (~0.5 d, medium value — matters for long real tasks)
7. **Collision-unsupported behavior:** ensure SFT/RL include episodes where
   `check_collision` returns unsupported for *all* task families (needs fix 3's routing).
   Add a prompt sentence: unsupported ≠ collision-free. (~2 h prompt + data)
8. **Trajectory coverage for the critical tools:** hand-write a handful more trajectories
   exercising `grip_by_sight` (varied prompts/cameras), `verify_grasp`, `plug_in`,
   `assess_grip_stability`; rebuild is cheap and seeded. (~0.5 d, high value per sample)
9. **RTPO data flywheel:** generate *chosen* inspection turns (fix the inert
   `skipped_inspection`), and prefer real failed continuations harvested from tool-RL
   rollouts over synthetic templates for RTPO pairs. (~1 d)
10. **Real-rig calibration check:** measured `table_height_m` on the B601 rig; `bench_plug`
    no-depth test with force logging. (~half day with hardware)

### P2 — polish

11. Deployment temperature/top-p sanity (0.2 greedy + no top-k is fine, but confirm no
    repeat-locking on recovery tasks).
12. Jaw-travel constants: stop hardcoding 0.100 m in results/spatial code; report the
    robot's actual `gripper_gap_m` curve.
13. Label the legacy `rl` stage clearly in docs/notebook as a separate action-head
    interface, not tool-policy training.
14. Audit `get_perception_status` passthrough with a sanitizer test (§4.1).

---

## 10. Recommended run-3 plan (after P0)

1. Apply P0 fixes 1–5. Rebuild the SFT dataset once (stamp invalidation is automatic;
   confirm `all_sam31` in provenance). Seeds make the rebuild repeatable.
2. **SFT:** full 220 steps as configured (~2×75 min on T4). Foundation unchanged; this is
   not the risky stage.
3. **RTPO:** 120 steps, gated against the SFT baseline on the *strengthened* eval suite.
   Compare preference accuracy + argument-level metrics; if the gate trips, ship SFT→RL.
4. **Tool-RL (instrumented smoke→real):** start `max_steps≈60–100`, `group_size=4`,
   warmup 2, `save_every=5`. Abort criteria: `collapse_rate` climbing two evals in a row,
   KL > spike threshold, or 3 consecutive gate regressions. Watch
   `tool_schema_validity` and success rate per task family, especially `bench_plug`.
5. **Go/no-go for real-robot claims:** `evaluate_tasks.py` on held-out seeds, one benchmark
   spot-check (MetaWorld + RoboCasa), and the real-rig `bench_plug` test (fix 10). Only
   then claim cable-plugging competence.

**Where it is now:** the harness deserves to be trained, and the training code deserves the
five P0 fixes first. None of the fixes require redesign; together they convert run 3 from
"expensive smoke test with ambiguous results" into a run whose outcome you can believe —
and whose model you can put on the real arm at the resolution, template and gripper
behavior it was actually trained for.

---

## Implemented after the review (2027-01-01)

Resolution parity (fix 4) was deliberately skipped at the owner's request: training and
deployment stay at 320×240. Everything else above, plus the trajectory protocol, is in:

1. **Thinking parity** — `LLMConfig.enable_thinking` (default off) is sent by the
   OpenAI-compatible provider as `chat_template_kwargs={"enable_thinking": ...}` to Qwen
   servers only; other servers never see the field. `configs/default.yaml` updated.
   *(Superseded the next day at the owner's direction: thinking is now **always on** —
   the recorded `Plan:` text trains as the model's `<think>` content
   (`reasoning_content`), every stage renders/generates with `enable_thinking=True`,
   and the agent prompt (v7) says the plan goes in the thinking block. See
   `tests/test_thinking_always_on.py`.)*
2. **Sampling-distribution parity** — `_warp_logits` (`training/stage_grpo.py`) applies the
   same temperature → top-k(50) → top-p warping in the PPO logprob recompute and in the
   policy forward as generation uses, threaded through GRPO and tool-RL (`top_p`, `TOP_K`).
   Masked tokens take a finite −1e9 so ratios stay finite.
3. **Deliberate RL budget + variation routing** — `ToolRLConfig.max_steps` defaults to 80
   (notebook too), not GRPO's legacy 20. `ToolTaskEnvironment` now forwards the episode
   variation settings into `varied_*` and `targeted_*` resets (`_apply_variation`): camera
   shift/turn, depth error/dropout and no-depth shares, and degraded force/collision
   episodes now reach those tasks too (object placement was already seed-randomized there).
4. **Argument-level eval gate** — grading matches expected arguments (numbers within 0.02,
   strings/lists exact, robot selector ignored); new look-first protocol cases
   (verify the grip by looking, verify placement from fresh images, cameras before
   localising) and an argument-level IK case. Trajectory eval cases carry their string/list
   arguments into grading.
5. **Shuffled replay** — GRPO/tool-RL and the legacy RL stage now cycle replay samples in a
   seeded shuffled order instead of dataset-file order. (SFT already shuffles per epoch and
   its sample set is hash-shuffled; RTPO shuffles its order stream.)
6. **Notebook expansion** — the rebuild path runs `vary` (200) and `target` (200) when
   `EXPAND_WITH_VARIATIONS` is on, then organises rebuilt + varied + targeted parts together.
7. **All 55 trajectories reworked to the prompt protocol** — TODO objective first;
   capabilities/state/camera-list/force inspected before acting; `verify_grasp` after
   pick-grasps (grip-by-sight already self-verifies); fresh-image (+localisation)
   verification after releases and contact skills and in the final turn;
   `assess_grip_stability` on the slippery cable; every turn text rewritten to cite the
   latest measured evidence. Refused/corrected recovery pairs are preserved byte-for-byte
   in call order with no inserts between them. Contact grasps that feed a force skill
   (drawer pull, knob turn, plug insert) are confirmed by the skill's measured result plus
   the fresh-image check after it, instead of a lift that would disturb the grasp pose.
   All non-refused calls validate against the deployed registry schemas. Physics/SAM
   replay on rebuild remains the gate, as before.

Not changed: camera resolution (owner decision, fix 4 skipped).
