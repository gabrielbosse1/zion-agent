# Clean shortest-valid-path dataset v2 (production POV path)

This supersedes the scrapped `../scraps/artifacts_scrap/grpo_dataset_v1/` artifact (kept untouched in
`../scraps/artifacts_scrap/grpo_dataset_v1/`). The clean dataset lives in
`datasets/grpo_dataset_v2/` and contains only:

```
manifest.json
sft.jsonl
media/            # linked RGB camera frames and annotated overlays only
```

Non-training evidence (failed attempts/diagnoses, privileged verifier records, seeds,
minimization logs, replay and sanitization audits) lives outside the dataset under
`datasets/grpo_dataset_v2_diagnostics/`. A standalone chat-bubble visualizer lives in
`datasets/grpo_dataset_v2_viewer/`.

## What changed from v1

* **Real attempts through the production path:** every scenario is attempted through
  `HarnessApp` -> `POVSession` -> `ToolRegistry` using only model-facing observations
  returned by the tools. The deterministic observer policy reads the returned camera
  frame/overlay, metric depth grid, intrinsics/camera pose, robot state/telemetry and
  localisation results; it never reads ground-truth poses, body names, hidden
  coordinates or privileged diagnostics. Ground truth is read only by the independent
  post-attempt verifier and privileged diagnostics writer.
* **Diagnosis and genuine retry:** each failed attempt is logged with its plan, measured
  target evidence, failure reason and independent verifier result. Failed attempts are
  not exported as trainable targets; if a later clean-reset attempt succeeds, the
  episode is labelled `recovery` and every failed-history call/turn is masked
  (`loss_mask=0`). First-attempt clean successes are `one_shot`.
* **Shortest valid path:** after a verified success, the trajectory is minimized by
  remove-and-replay from a clean reset with the recorded seeds. Pure observation and
  planning reads between the first and last physical motion (plus redundant pre-action
  reads) are first tried in one replay-verified batch; the remaining state-changing
  calls are then tested greedily one by one. A removal is accepted only when replay
  still passes independent verification, safety/force limits and the evidence contract
  (initial capability/state inspection, pre-action camera/depth/segmentation
  observations, kinematic and collision preflight, post-action fresh
  image/state/telemetry verification). The saved episode is a fresh replay of the final
  minimal call sequence (exact tool arguments/results and images from that replay), not
  a synthetic recreation.
* **Two labels only:** `one_shot` and `recovery`; no `autocorrected`, no forced 1/3
  balancing, no scripts/ground-truth recipes leaking into model-facing context.
* **Explicit seeds + deterministic replay:** every attempt/replay seeds Python `random`
  and NumPy, resets the environment and clears cached tracking/context state. The
  manifest records `random_seed`, `numpy_seed`, `task_variant_seed` and
  `exploration_seed` per episode, plus the list of exploration seeds tried in the
  privileged diagnostics. Every saved shortest path is replayed from reset and checked
  for identical canonical model-facing trace, identical image SHA256s, verified
  success and clean safety.
* **Mandatory model-facing sanitization:** `sim2real.py` now strips simulator/provider
  bookkeeping, volatile timing metadata, robot IDs/brands and banned vocabulary from
  tool results/definitions/prompts; system prompt and tool descriptions were rewritten
  robot-agnostic (inspect `get_robot_capabilities`/`get_robot_state` first and adapt).
  Internal reset/model-switch helpers are hidden from the model-facing tool list. The
  exporter audits every exported row, caption and manifest field (and runs a raw
  byte-level banned-term grep) and fails closed on any violation.

## Perception note (honest scope)

The attempts use rendered camera RGB frames, metric depth grids (returned as a compact
JSON `depth_grid` by `get_depth_map`), colour-region masks/overlays from the
`localize_object` perception pipeline, robot state/effort/force telemetry and collision/IK
tools. No open-vocabulary model inference was executed on this 8 GB notebook; the
classical colour-region provider (explicitly selected internally, never exposed in
model-facing messages) plus metric depth provides the measurements. The masked overlay
and source RGB frame from each localisation call are linked as media.

## Reproduction and verification

```bash
# Build (real attempts + diagnostics + minimization + replay verification + export;
# isolated task workers + per-task checkpoints allow resume after interruption)
MUJOCO_GL=egl PYTHONPATH=src .venv/bin/python scripts/build_dataset_v2.py --workers 4 --resume

# Independent dataset audit (hygiene + banned-term/model-assumption audit)
PYTHONPATH=src .venv/bin/python scripts/audit_dataset_v2.py --dataset datasets/grpo_dataset_v2
```

Tests: `tests/test_dataset_v2_pipeline.py`, `tests/test_sim2real_contract.py`,
`tests/test_tools.py`, `tests/test_training_pipeline.py`.


## Final build results (measured 2026-12-21)

The previous 29-row pre-genuine-policy dataset/diagnostics/viewer/videos were archived outside
the repository under `../scraps/dataset_v2_pre_genuine_policies/` (kept untouched). The current
build covers **all 31 registered scenarios** with genuine observation-driven policies and
independent physical verifiers (8 dual-arm cooperative tasks + 23 single-arm tasks).

* **Clean dataset:** `datasets/grpo_dataset_v2/` (12 MB) contains only `manifest.json`,
  `sft.jsonl` and `media/` (124 linked JPEG RGB/overlay images, 4 per episode; no standalone
  masks, debug files, DB/cache or absolute paths). Each row links 3 model-facing image
  attachments (annotated localisation overlay + two multi-view RGB frames) and 4 media files
  (the source RGB frame is also linked through `source_image_path`).
* **Episodes:** **31/31 independently verified rows — 31 `one_shot`, 0 `recovery`**, zero
  failed attempts (`failed_attempts.json` empty). No `autocorrected` label and no forced label
  balancing. Every scenario succeeded on its first attempted plan through the production
  `HarnessApp -> POVSession -> ToolRegistry` path; failures were not fabricated to create
  recovery labels.
* **Shortest valid paths:** remove-and-replay minimized **1691 → 554 tool calls** (1137 calls
  removed); pure observation/planning reads between motions and redundant pre-action reads are
  batch-pruned, then remaining calls are greedily removed only when fresh replay still passes
  independent verification, safety/force limits and the evidence contract. Per-task counts:

| Task | Calls before → after | Task | Calls before → after |
|---|---:|---|---:|
| `audio_35mm_insert` | 49 → 13 | `cable_routing_a` | 102 → 32 |
| `cable_routing_b` | 102 → 30 | `cable_slip_oily` | 38 → 18 |
| `connector` | 39 → 15 | `cup_stack` | 47 → 21 |
| `din_terminal_screw` | 95 → 17 | `dual_audio_headphone` | 69 → 17 |
| `dual_chassis_nvme` | 56 → 16 | `dual_handoff_nvme` | 77 → 26 |
| `dual_handoff_phone` | 62 → 20 | `dual_hub_flash` | 63 → 17 |
| `dual_hub_usb` | 59 → 17 | `dual_pcb_snap_lid` | 58 → 17 |
| `dual_strip_plug` | 56 → 20 | `flat_phone_grasp` | 20 → 13 |
| `nvme_awkward_insert` | 41 → 15 | `outlet_plug` | 51 → 14 |
| `pcb_snap_case` | 43 → 14 | `pick_place` | 25 → 15 |
| `rj45_latch_unplug` | 63 → 17 | `sorting` | 51 → 25 |
| `table_button_press` | 13 → 12 | `upgrade_eu_plug` | 41 → 14 |
| `upgrade_hh_pour` | 52 → 16 | `upgrade_mech_valve` | 43 → 14 |
| `upgrade_net_patch` | 41 → 15 | `upgrade_pc_cpu` | 44 → 14 |
| `usb_charger_insert` | 43 → 13 | `usb_port_matrix_a` | 74 → 23 |
| `usb_port_matrix_b` | 74 → 24 | | |

* **Independent verifier coverage examples (post-attempt, privileged):** all 31 rows include
  `all_calls_valid` and `safety_and_force_limits`; single-arm physical checks include
  insertion depth/lateral/axis (`audio_35mm_insert` 0.0228 m pose error; `connector` 0.0136 m
  depth/0.0019 m lateral/0.979 axis; `upgrade_net_patch` 0.0067 m depth/0.0075 m lateral/1.0
  axis; `upgrade_eu_plug` face −0.0012 m/0.0041 m lateral/1.0 axis), valve seating
  (`upgrade_mech_valve` 0.0074 m xy/0.001 m dz/upright 1.0), pour tilt/return
  (`upgrade_hh_pour` 40.43° measured from recorded TCP poses; return xy 0.0124 m/dz 0.006 m/
  upright 0.974), screw angle (99.82°), nested-cup stack poses, cable routing all-plugs-ok
  (3+3 routed plugs), latch extraction (0.1138 m) and oily-plug adaptive regrasp (lift 0.033 m,
  5.01 N adapted target, peak 12.31 N < 14 N). Dual-arm checks add left-holder contact/drift
  and handoff traces: `dual_hub_usb` depth 0.0026 m/lateral 0.0008 m/axis 0.998 + 3 left hold
  contacts; `dual_hub_flash` 0.0057 m/0.0037 m/0.999 + 4 contacts; `dual_chassis_nvme`
  0.0024 m/0.0024 m/1.0 + 6 contacts; `dual_audio_headphone` pose error 0.0244 m/axis 0.945 +
  4 contacts; `dual_pcb_snap_lid` 0.0222 m/up 1.0 + 4 contacts; `dual_strip_plug` face 0.0024 m/
  lateral 0.0021 m/axis 0.939 + 4 contacts; `dual_handoff_phone` sequence left grasp → right
  grasp → left release → right carry → right release, screen-up 1.0, yaw alignment 1.0, xy
  0.0087 m/z 0.0089 m, 4 support contacts; `dual_handoff_nvme` sequence valid, label-up 1.0,
  port-toward-hub 0.894, rotation 120.18°, moved 0.2436 m, 16 table support contacts, cable
  insertion depth 0.0021 m/lateral 0.0082 m/axis 0.998.
* **Replay/seeds:** all **31/31** episodes were replay-refreshed twice from clean reset with
  the recorded Python, NumPy, task-variant and exploration seeds under the fixed engine; both
  replays passed independent verification and produced matching canonical trace signatures and
  image SHA256s. `build_summary.json` reports `replay_all_pass=true`, `seed_coverage` all true,
  and no stored absolute paths. Fixes made during this rebuild: `MuJoCoEngine._init_state`
  resets the periodic force-monitor sampling phase (`_force_eval_counter=0`) so reset/replay
  force/slip telemetry is deterministic; `verify_pour_return` reconstructs pour tilt from
  recorded `get_tcp_pose` observations instead of policy-private state; checkpoint writes
  persist linked JPEGs under `grpo_dataset_v2_diagnostics/checkpoints/media/<task>/` so
  `--resume`/export never loses media after temporary worker directories are removed.
* **Sanitization audit:** `scripts/audit_dataset_v2.py` reports `ok=true`,
  `banned_matches_found=0`, `hygiene_ok=true`, `deterministic_replay_all_pass=true`, clean
  layout and zero absolute paths.
* **Honest exclusions/scope:** none of the 31 registered scenarios is excluded now; the two
  previous failures (`upgrade_net_patch`, `cable_slip_oily`) were fixed with honest
  observation-driven staging/affordances and verified physically. The NVMe handoff task still
  only physically mates the NVMe-side USB-C end of the rigid cable; the opposite USB-A end is
  not mated into the hub socket (the verifier honestly checks that the reoriented drive's port
  aims toward the hub). All policies are deterministic observation-driven experts using the
  explicit colour/depth perception provider (NOT SAM 3.1, not an LLM); no hardware validation.
* **Other diagnostics (outside the clean dataset):**
  `datasets/grpo_dataset_v2_diagnostics/{build_summary,privileged_evaluation,reproducibility,replay_report,minimization_log,failed_attempts,sanitization_audit,audit_report}.json`,
  `checkpoints/` (including stable checkpoint media) and the standalone viewer
  `datasets/grpo_dataset_v2_viewer/`.
* **Scrapped v1/old v2:** `../scraps/artifacts_scrap/grpo_dataset_v1/` was left untouched (469
  files); the previous 29-row v2 build is in `../scraps/dataset_v2_pre_genuine_policies/`.
* **Tests:** see the latest full `scripts/run_tests.sh -q` result recorded in `GOAL.md`; new
  regression tests cover the force-monitor reset phase and recorded-message pour-tilt
  reconstruction.

## Agent-HUD review videos (exact dataset instructions, 2026-12-21)

`scripts/render_dataset_v2_videos.py` rendered one MP4 per clean episode by replaying the exact
assistant instructions, tool names and arguments stored in `sft.jsonl` through the production
`HarnessApp -> POVSession -> ToolRegistry` path from clean reset/reseed, then compositing the
Agent/AttemptRecorder HUD (external observer + two model-facing robot POV tiles, persistent GOAL
line, one-shot status, thinking snippets, tool calls/results, mode pill and verification verdict).

Output lives outside the clean dataset at `datasets/grpo_dataset_v2_videos/` (106.3 MB):
- `one_shot/` — **31 videos** (31 `one_shot`, 0 `recovery`; no masked failed history)
- `index.html` — grouped browser playback page
- `manifest.json` — per-video paths, objectives, call/masked counts, POV cameras, replay checks

All **31/31** videos are 960×480, 12 fps, total duration **1456.2 s**; `ffprobe` verified every
file; trainable replay results match the recorded dataset outputs for **31/31** episodes
(`replay_exact=true`, zero mismatches, 554 tool calls replayed). `scripts/render_dataset_v2_videos.py`
supports `--workers N` (isolated per-episode workers) and skips already-rendered videos unless
`--overwrite` is passed.
