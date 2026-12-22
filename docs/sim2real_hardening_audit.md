# Sim-to-Real Hardening Audit — Anti-Cheating, LeRobot Parity, Recovery Toolkit and Cable Stress Suite

Date: 2026-12-20. Environment: Python 3.12.16 (base `.venv`), MuJoCo 4.2.0 (EGL offscreen),
PyQt6 offscreen, CPU-only simulation; LeRobot 0.7.1 reference package inspected from
`.venv-ai` (RS profile); no physical arm/CAN hardware was available. Commands and raw
records are in `docs/evidence/sim2real_audit.json`, `docs/evidence/robot_parity.json`,
`docs/evidence/cable_stress_results.json`, and `docs/evidence/lerobot_rs_profile.json`.

## 1. Anti-cheating / sim-to-real contract audit

### What was inspected

Every tool definition/handler/return contract (`src/zion_agent/tools/*.py`), the system
prompt and model-request builders (`agent/prompts.py`, `agent/model_interface.py`,
`agent/loop.py`), observation payloads (`tools/observation.py`, `tools/perception_tools.py`),
perception (`perception/*.py`), VLA backends (`vla/*.py`), the robot adapter
(`robots/simulation.py`, `sim/engine.py`), and the evaluation/testing paths that are
supposed to be the only places ground truth may appear.

### Findings and fixes

| # | Finding | Risk | Fix / verification |
|---|---|---|---|
| 1 | Tool payloads returned simulator-only metadata to any caller (`sim_scene`, `sim_generation`, `robot_model_files`/`model_files`, `extra.scene`, `physics_steps`, XML paths) and did not centrally guard against privileged keys. | Model could infer simulator internals/scene identity or a future handler could leak ground truth/raw MuJoCo state. | Added `src/zion_agent/sim2real.py` and a single sanitization gate in `ToolRegistry.execute` for model/sandbox origins (`llm`, `python`): strips simulator-only keys and recursively rejects/strips `ground_truth`, `privileged`, `qpos/qvel`, `oracle`, `scene_state`, XML/engine fields. `llm_images` entries that are standalone masks are dropped. UI/testing origins still get diagnostics but never ground-truth object poses. Audit: 0 forbidden fields across 18 model-origin tool calls (`sim2real_audit.json`); 6 new regression tests. |
| 2 | `SimRobot.move_cartesian` / `move_linear_cartesian` (called directly by the demonstration VLA/backends) bypassed the collision preflight that tools perform. | A learned/scripted policy could command a colliding direct Cartesian motion that the tool path would refuse — a hidden collision bypass / sim-vs-hardware safety gap. | Added `_cartesian_preflight` in `SimRobot` using `engine.check_cartesian_collision`; colliding direct moves now return `unsafe_motion` without moving. Unreachable targets still return the structured `ik_unreachable`. Regression test with monkeypatched collision. |
| 3 | Moving the arm without an explicit gripper target reset the gripper PD target to the *measured* opening, destroying grip preload/contact force during carry (found while testing slip adaptation: force dropped from 8.7 N to 0 on the first lift step). | Held objects/connectors would be released on any arm move; same flaw existed in the physical CAN adapter (`command_joints` sent current gripper position when omitted). | Simulation `move_to_joints` now preserves the last commanded gripper target when `gripper` is omitted; the hardware adapter keeps `_last_command_deg` and preserves the commanded gripper target. Verified by the slip-adaptation loop (holds 8.74 N through lift) and full suite. |
| 4 | Slip/damage telemetry was only evaluated when a caller polled `get_force_telemetry`, and "relative motion" used absolute body speed (false positives while carrying / missed short micro-slides). | Closed-loop grip control could miss real slips/drops; damage detection depended on polling cadence. | `MuJoCoEngine._step_locked` now evaluates `ForceMonitor` every 10 physics steps; contact samples compute true relative velocity between the grasped body and the in-contact robot link/finger and tangent force ratio. Telemetry exposes sticky `slip`/`slip_bodies` plus live `active_slip`/`active_slip_bodies`; `slip_detected` events are recorded with slip velocity and friction ratio. |
| 5 | Small guarded steps (< default 4 mm IK position tolerance) were swallowed by IK convergence (`move_relative`/servo moves of 2 mm reported reached while barely moving). | Contact-rich insertion/retraction could stall or overstep; force-servo loop ineffective. | `move_relative` now scales IK position/rotation tolerance to the requested delta (down to 0.5 mm); `servo_contact_move` uses `move_linear` with a per-step tolerance. Verified by a 2 mm guarded step test. |
| 6 | Observation inspector lost `sim_generation` after model-facing sanitization because records were built from the sanitized tool payload. | Stale-generation filtering in Live Sim/observation views could regress. | Testing `POVSession._emit_observation_events` now injects harness `sim_generation`/`sim_scene` into the harness-side observation record only; model-facing tool messages stay sanitized. |

### Verified invariants (still true after changes)

* No tool, agent prompt, perception provider or VLA backend calls/imports
  `ground_truth_objects`, `render_segmentation`, `body_position`, `body_pose`,
  `project_point` or raw `engine.data.qpos/xpos`. Static scan is clean; those helpers are
  only called from `benchmarks/`, `testing/` verifiers/diagnostics and `tests/`.
* `llm_images` attachments are only `camera_image` (real RGB JPEG) or
  `segmentation_overlay` (SAM 3.1 masks/boxes/labels/centroids/grid composited on the
  original RGB). Standalone binary mask images are excluded and tested.
* Motion executes through the real IK/PD controller (`move_to_joints`/`move_to_pose`/
  `move_linear`/`move_trajectory`) with joint-limit, velocity/acceleration, collision,
  table-safety and e-stop gates; no teleporting/instant pose action exists (only explicit
  simulation `reset_simulation`/scene reset). VLA "succeeded" is never treated as verified
  (`needs_verification=true`).
* VLA tools remain available but the system prompt no longer steers the model to use them:
  they are described as optional and unreliable, and the model decides on its own.

## 2. URDF vs. LeRobot joint/sign/order/offset verification (1-arm and 2-arm)

Supported robots: only the real vendored **ReBot Arm B601-RS** (`rebot_b601_rs`) is
supported, in single-arm (`main`) and dual-arm (`left`/`right` namespaces, shared physics)
setups; it shares its configuration with LeRobot's installed
`rebot_b601_follower` RS profile (`motor_family="rs"`, SocketCAN/MIT) and the installed
`bi_rebot_b601_follower` namespacing (`left_*`/`right_*`, two `RebotB601FollowerConfig`
instances). All other LeRobot platform adapters remain explicitly removed/unsupported
because no real repository model files exist (no silent substitution).

Verification is in `zion_agent/robots/parity_verification.py`
(`verify_robots_parity`), `scripts/validate_robot_parity.py` and
`tests/test_robot_parity_verification.py`. It compares the repository URDF, vendored
light MJCF, canonical config, installed LeRobot RS profile, physical adapter conversion
formula, and pure-NumPy vs MuJoCo FK for both 1-arm and 2-arm mounts.

### Per-joint parity table (identical for `main`, `left` and `right`)

| Joint (order) | Sign/direction `joint_directions` | URDF axis = MJCF axis | Effective sim=hardware limits (deg) | Motor model | CAN IDs (send, feedback) | Zero/home offset (deg) |
|---|---:|---|---|---|---|---:|
| 1 shoulder_pan | -1.0 | yes | [-145.0, 145.0] | rs-06 | (1, 0xFD) | 0.0 / home 0.0 |
| 2 shoulder_lift | -1.0 | yes | [0.0, 170.0] | rs-06 | (2, 0xFD) | 0.0 / home 0.0 |
| 3 elbow_flex | -1.0 | yes | [0.0, 179.908748] | rs-06 | (3, 0xFD) | 0.0 / home 0.0 |
| 4 wrist_flex | -1.0 | yes | [-80.0, 89.954374] | rs-00 | (4, 0xFD) | 0.0 / home 0.0 |
| 5 wrist_yaw | -1.0 | yes | [-89.954374, 89.954374] | rs-00 | (5, 0xFD) | 0.0 / home 0.0 |
| 6 wrist_roll | -1.0 | yes | [-90.0, 90.0] | rs-00 | (6, 0xFD) | 0.0 / home 0.0 |
| 7 gripper | -1.0 | yes (MJCF joint7; 0=closed..270=open) | [0.0, 270.0] | rs-00 | (7, 0xFD) | 0.0 / home 0.0 |

* **Joint ordering**: LeRobot `JOINT_NAMES` == canonical order; bimanual robot exposes
  `left_`/`right_` prefixes over the same 7-joint order; all matched.
* **Signs**: canonical/URDF frame is the negative of LeRobot's public frame
  (`public = direction(-1) × raw`). Hardware adapter conversion
  `motor_rad = radians(-(canonical + offset))`, readback `canonical = -degrees(motor.pos) - offset`
  round-trips for all 7 joints with zero sign flips.
* **Axes/origins**: URDF and MJCF axes/origins agree within tolerances; FK probes with
  each joint +10° produce the same TCP motion direction in hardware kinematics and both
  simulated arms.
* **FK parity**: max position error **5.82e-06 m** and max rotation error **≤7.7e-07 rad**
  (`main`, `left`, `right`).
* **Offsets/calibration**: defaults zero homing/zero offsets, LeRobot calibration fields
  mirrored; per-slot offsets are explicit and bounded. Gear ratios are not exposed as a
  numeric field in LeRobot's RS profile; the verification checks motor model, CAN IDs and
  direction/sign instead (documented, no silent compensation).
* **Quarantine**: `validate_slot_parity` rejects an arm/joint pair before construction
  with `RobotError(code="parity_quarantine")` for unknown joints, non-finite or >±45°
  offsets, invalid limit ranges, or failed static model/LeRobot parity; a post-construction
  gate rejects joint-order/direction mismatch. A bad slot quarantines that named arm
  instead of compensating in UI/prompt. Regression tests cover both valid 2-arm
  construction and quarantined right-arm `wrist_yaw`.

## 3. Toolkit gap analysis and resilient fallbacks

Five genuinely missing recovery capabilities were added (total registered tools 73 → **78**):

| New tool | Category | Why needed | Safety/contract notes |
|---|---|---|---|
| `inspect_multiview` | observation | Re-observe occlusion/alignment from multiple cameras with optional localisation/overlays in one call. | Reuses `get_image`/`localize_object`; returns only camera/overlay images for models. |
| `assess_grip_stability` | observation | Turn slip/force telemetry into a bounded force decision during slippery/contact-rich manipulation. | Reads object force limits; recommends `increase_grip`/`hold`/`back_off`/`release_and_regrasp`; never exceeds safe cap (80 % of max force or 75 % of fragile force if only fragile listed). Hardware `motor_torque` remains an estimate. |
| `rotate_tcp` | control | Wrist-roll/approach-axis reorientation for cable/plug/latch alignment. | Same IK/collision/safety preflight as other motion tools; no motion on refusal. |
| `servo_contact_move` | control | Guarded incremental contact motion for latch/clip depression and connector seating with force-spike backoff. | Uses `move_linear` steps with tight IK tolerance; stops at target force, max distance, timeout, spike/overload and backs off one step; refuses force_source `none`. |
| `plan_regrasp` | control (planning) | Re-measure object and rank alternative grasp points/orientations (nominal, opposite yaw, 90° roll) with IK/collision checks after slip/failure. | Non-destructive (`robot_moved=false`); returns force plan bounded by safe max. |

**Fallbacks when a helper is unavailable/unsuitable** (encoded in the system prompt):
iterative small `move_linear`/`move_relative` IK steps with fresh visual re-checking;
`inspect_multiview`/available camera views; `probe_geometry` around clips/walls;
`rotate_tcp`/`move_relative` deltas for wrist reorientation; `get_effort` +
`get_force_telemetry` for slip/force margins (and explicit no-force handling with
`set_gripper` + visual verification); switch arm / `move_dual_arms` with
`check_inter_robot_collision` for dual-arm hold-depress-pull or handoff. Remaining gaps
(honest): no dedicated force/torque sensor on hardware, no learned grasp planner, no
articulated multi-link cable/continuum material model, and no task-specific latch tool
(generic `servo_contact_move` covers it).

The system prompt was also optimized: adaptive grasp/port frame maths for off-nominal
plug/cable poses (object-frame alignment, roll/tilt feasibility, roll reorientation),
dual-arm cooperation rules, closed-loop force/slip discipline (ramp/backoff/never exceed
fracture limits), and concise/cached reasoning guidance (reuse capabilities/intrinsics/
calibration, re-query only changing state). VLA tools are listed neutrally as optional and
unreliable; the model is never told to use them.

## 4. Hardened cable / port / unplugging / slip scenarios

Generated by `scripts/assets/build_cable_scenarios.py` (deterministic seeds, real MJCF,
evaluation-only metadata `src/zion_agent/sim/assets/cable_scenarios.json`):

* **Randomized & suspended cables (no brick drop)** — `cable_routing_a` (seed 9101) and
  `cable_routing_b` (seed 9207): 4-port colour-coded RJ45 patch panel, 3 Ethernet cable
  plugs (blue/yellow/green) each attached as the flexible end of an anchored
  ball-jointed capsule chain (stiffness/damping, rest path), spawned in **draped**,
  **suspended U-loop** and **coiled slack** states with seed jitter and permuted
  port-label order/target assignments. `usb_port_matrix_a` (seed 9303) and
  `usb_port_matrix_b` (seed 9409): tight 24 mm pitch USB-A/USB-A/USB-C/USB-C row with
  type-specific tunnel geometry and anchored USB-A/USB-C cable plugs (draped/suspended/
  coiled).
* **Multi-port matching & routing** — each cable/colour must be routed to the port with
  the matching label colour; assignments are distinct permutations per variant. Post-check
  `sim/cable_scenarios.evaluate_routing` verifies position/axis/assigned vs other ports.
* **Port-specific USB insertion** — USB-A tunnel 13.2×5.6 mm vs USB-C 9.6×3.6 mm; USB-A
  plug nose 12.4×4.8 mm cannot enter a USB-C tunnel; `evaluate_usb_matrix` checks
  type+label match and seating.
* **Latch/clip release** — `rj45_latch_unplug` (dual-arm mounts `left`/`right`, seed 9501):
  seated RJ45 plug with a hinged spring-loaded latch (`range -0.45..0.02 rad`,
  stiffness 0.8) whose hook catches a port lip. Pulling 8 N for 0.25 s without pressing
  the latch leaves the plug caught; depressing the latch (−0.40 rad) clears the hook and
  the plug extracts ~270 mm with the same pull.
* **Friction shifts & slip adaptation** — `cable_slip_oily` (seed 9603): low-friction
  (`0.30`, `priority=1` overriding gripper friction) oily Ethernet plug with 14 N
  force limit / 18 N fragile limit alongside a normal-friction reference plug, both on
  anchored jointed cables. Per-object limits are loaded as custom numerics.

### Stress-test results (`docs/evidence/cable_stress_results.json`, real MuJoCo)

* **No brick-drop**: every cable has 12–18 ball-jointed segments anchored at z≈0.40 m;
  settled chain vertical spans >0.29 m for routing and draped/coiled/suspended plugs sit
  at z≈0.105–0.109 (draped/coiled on mat) or **z≈0.2256–0.2257** (suspended, >12 cm above
  table). Flex probe on `cable_routing_a` blue plug: +1.5 N upward moves the plug
  **+0.57 m** while anchor drift is **0.0 m** (flexible chain, not a rigid brick).
* **Multi-port routing / USB matching**: all routing assignments colour-matched and
  distinct; all USB kind/label assignments match; wrong-type USB-A→USB-C blocked by
  tunnel width; all 4 new cable/USB scenes load collision-free with finite state.
* **Latch unplug**: 8 N engaged pull extraction **−2.8 mm** (caught, latch stays
  −0.11 rad); depressed latch pull extraction **+270.3 mm** (release). Dual-arm scene
  passes IK/collision validation.
* **Slip-recovery log**: grasp target 1.5 N (actual 1.64 N) → lift → plug stays on table
  (z 0.1085) with slip detected during lift (`slip_detected` events show slip velocities
  0.01–0.23 m/s and friction ratios up to 0.30); `assess_grip_stability` reports
  `increase_grip`, safe ceiling **11.2 N** (80 % of 14 N limit, <18 N fragile), suggests
  **8.4 N**; re-grasp at 8.4 N (actual 8.74 N) → lift succeeds to **z 0.1534 m** (+4.5 cm),
  `assess_grip_stability` reports `hold`, no damage; final force 8.75 N < 14 N limit.
* **Scene suite**: `validate_simulation_suite.py` **31/31 registered scenes OK**
  (22 single + 9 dual) including all six new scenes.

## 5. Latency / thinking benchmarks (`docs/evidence/sim2real_audit.json`)

Measured on this notebook with the base `.venv`, MuJoCo 160×120, fallback perception and
MockLLM (no network/model weights):

| Metric | Result |
|---|---|
| System prompt build (with robot summary + context) | 0.0017 ms median, 23,501 chars |
| Environment snapshot | 19.6 ms median |
| Initial observation message (sanitized JSON) | 4,057 chars |
| Tool definitions | 78 tools, 94,178 JSON chars |
| Tool dispatch median/observed | state/telemetry 2–15 ms; camera render ~550 ms (EGL software); localize ~60 ms; multiview ~56 ms |
| Mock 3-turn agent loop (state → pose → answer) | **95 ms**, 3 iterations, 2 tool calls |
| Context summary size | 6,109 chars (~1,527 estimated tokens) |

Prompt guidance now promotes concise reasoning and reuse of non-changing
capabilities/intrinsics/calibration; the observation message is sanitized/compact.

## 6. Verification summary

* Full automated suite: **420 passed** (`scripts/run_tests.sh -q`, Python 3.12.16, MuJoCo
  4.2, offscreen Qt), including 19 new tests in
  `tests/test_sim2real_contract.py`, `tests/test_robot_parity_verification.py`,
  `tests/test_cable_scenarios.py`.
* Evidence scripts: `scripts/audit_sim2real.py` (ok), `scripts/validate_robot_parity.py`
  (ok, 1-arm + 2-arm + LeRobot installed profile), `scripts/assets/validate_simulation_suite.py`
  (31/31), `scripts/assets/render_simulation_suite.py` (31 scenes + 23 closeups),
  `scripts/cable_stress_suite.py` (ok).
* Honest limitations: no physical arm/CAN/RealSense hardware was tested (fake
  MotorBridge/RealSense only); simulation force is `sim_contact` while hardware remains
  an estimated `motor_torque`; latch depression in the stress probe is applied at the
  hinge joint as the simulated equivalent of a pressed tab (dual-arm IK reach and scene
  collision checks pass, but a full dual-arm grasp-depress-pull policy was not executed);
  task-library 1049 scenes remain compile/static-only per AGENTS.md §33; no SAM
  3.1/SmolVLA/Qwen inference was run in this audit. These are recorded in
  `docs/limitations.md`.
