# Stage 1 Architecture, System Prompt and Robotics Capability Audit

Date: 2026-12-19. Scope: readiness of the Stage 1 foundation for the Stage 2 simulation
collection and subsequent testing with SmolVLA, SAM 3.1 and Qwen 3.5 0.8B on the robot
computer. Nothing in this audit claims hardware verification; hardware paths remain
implemented/unit-tested only where noted.

## 1. System prompt audit

**Original prompt (v1, before this audit).** It described a ReBot B601-RS specifically,
a 8-step loop, the orientation/force conventions, `ask_model`, scripts and WAM
verification. Weaknesses found by reading it as the model: it assumed one robot model;
gave little guidance on uncertainty, deformable/irregular/flat/constrained/tool-assisted
manipulation, whole-arm collision reasoning or recovery; omitted the new capability /
workspace / collision / trajectory / tracking / probe tools; and did not explain
script-scoped tool configuration.

**Revised prompt** is `src/zion_agent/agent/prompts.py:SYSTEM_PROMPT` (injected with the
live `RobotCapabilities.summary()` of the selected robot by `AgentSession`). It now
defines:

* Robot-agnostic identity: inspect `get_robot_capabilities`, never assume joints/gripper/IK.
* Observation-only rule, uncertainty (2.5D not 6-DoF, depth noise, occlusion, tracking
  swaps, `motor_torque` estimate), and no fabricated positions/forces/success.
* A closed-loop workflow scaled to task complexity: capabilities → observe → localise /
  probe geometry → plan geometry → check reachability/safety → act → re-observe → verify
  → update TODOs → recover/replan.
* Tool-selection guidance: direct tools, Python policies, saved scripts, SAM 3.1
  (`localize_object`), geometry/collision/trajectory tools, force-aware grasp/verify,
  `ask_model`, WAM/SmolVLA delegation (never success from "finished").
* General manipulation reasoning for rigid/irregular/occluded objects, deformable cloth
  (corners/edges, slipping, repeat-and-smooth folds), flat objects (no underside
  clearance, edge/tilted grasp), constrained openings (whole arm, dense collision
  checks), tool-assisted scooping (held tool, clearance, forces) and insertion.
* Failure recovery (slip, missed grasp, moved object, unsafe_motion, unreachable,
  `collision_model_unavailable`) and explicit safety rules (e-stop hardware fall, limits,
  margins, no bypassing).
* Frame/unit conventions (flange/default TCP vs effective/tool TCP vs world; approach
  pitch/yaw/roll; jaw gap per robot) and **script-scoped end-effector configuration**
  (`configure_end_effector` / `get_end_effector_config` / `reset_end_effector_config`,
  temporary-only, auto-discarded, tool geometry included in collision/planning,
  constraints tighten-only).

Automated test `test_prompt_mentions_all_core_tools_and_scoping` asserts the prompt stays
consistent with the canonical tool names and scoping rules.

## 2. Tool inventory and schema audit

**70 tools** at the Stage-1 audit (`control` 23, `observation` 15, `task` 14, `code` 6, `vla` 5,
`perception` 4, `meta` 3); the later multi-robot/telemetry upgrade adds 3 tools (73 total). Canonical GR00T-style names with no aliases; all tools go
through `ToolRegistry.execute` and the same handlers are exposed inside the sandbox
(except `code`-category tools, which are never exposed).

Added in this audit:

* Capabilities/geometry: `get_robot_capabilities`, `get_workspace`, `check_collision`,
  `plan_trajectory`, `move_trajectory`, `set_simulation_robot`.
* Perception: `probe_geometry`, `get_tracked_objects`; `localize_object` now reports
  surface normal/tilt/planarity, uncertainty, persistent `track_id` and tracking motion.
* Script-scoped config: `configure_end_effector`, `get_end_effector_config`,
  `reset_end_effector_config`.

**Schema audit findings and fixes.** Every tool has a description, typed JSON-Schema
subset with `additionalProperties: false`, explicit units/frames in descriptions, and
documented returns/side effects; `validate_schema` was extended to validate
`minProperties`, `oneOf`/`anyOf`/`allOf`; the `localize_object` prompts `oneOf` was
replaced with a provider-friendly `type: ["string","array"]` schema. Provider tool
encoders (OpenAI-compatible, Anthropic, mock) are tested with mocked tool-calling
responses. Remaining caveat: schemas are a subset of JSON Schema (no `$ref`, `pattern`,
numeric `multipleOf`), documented in limitations.

## 3. LeRobot compatibility matrix

Verified against LeRobot's current documented hardware list (2026 docs/GitHub). Only
implemented adapters are claimed as supported:

| Platform | LeRobot status | Harness adapter | Tested how |
|---|---|---|---|
| reBot B601 / B601-RS | natively integrated | dedicated `ReBotB601RSAdapter` (SocketCAN/motorbridge, pure-NumPy FK/IK) + vendored MuJoCo model | unit/integration with fake MotorBridge + real MuJoCo; **not physical hardware** |
| SO-101, SO-100 | natively integrated | **removed/unsupported** (no real model files in repo; strict sim==real LeRobot parity not satisfiable) | reported unavailable/removed in registry/UI; construction rejected |
| Koch v1.1 | natively integrated | **removed/unsupported** (same strict parity rule) | reported unavailable/removed; construction rejected |
| OpenArm (7-DOF + gripper) | natively integrated | **removed/unsupported** (same strict parity rule) | reported unavailable/removed; construction rejected |
| OMX, HopeJR Arm, YAM | natively integrated/listed | **removed/unsupported** (same strict parity rule) | reported unavailable/removed; construction rejected |
| LeKiwi, Earth Rover Mini | mobile platforms | **removed/unsupported** (not a single-arm real-model robot) | reason shown in selector |
| Reachy 2, Unitree G1 | humanoid/full-body | **removed/unsupported** (not a single-arm real-model robot) | reason shown in selector |

Each adapter returns a `RobotCapabilities` record (joints/limits, arm DOF, gripper curve,
control modes, workspace, safety, force source, collision-model support, approximation
flag, notes). The generic LeRobot adapter is now disabled: support was removed under the
hard rule that a robot must use real repository model files and match LeRobot configuration
identically in simulation and hardware. The remaining supported robot is the real vendored
Rebot B601-RS pair, with shared LeRobot RS config/limits/scaling/calibration fields from
`robots/rebot_b601_config.py` (verified by `scripts/validate_robot_parity.py`).

## 4. Simulation robot-switching architecture

* `sim/models.py` registers only the real vendored `rebot_b601_rs` model (upstream
  URDF/MJCF/meshes, accurate mesh/mass/inertia) with shared LeRobot RS limits/calibration.
  The former `so101_approx` primitive placeholder is removed and reported unsupported;
  removed models are rejected rather than silently substituted.
* `MuJoCoEngine` composes scene + selected robot XML into one MJCF string (absolute mesh
  dirs), reads joint/actuator/site names, gains, limits and gripper curve from the spec,
  and supports arbitrary arm DOF in state, PD control, IK and collision checking.
* Robot ids are `sim://<model>/<scene>`; `set_simulation_robot` switches model inside the
  current scene (rebuilds/resets the scene; users re-observe). Scenes are unchanged and
  robot-agnostic in structure; scene `<contact><exclude>` entries are filtered to the
  selected robot's bodies.
* Simulation parity is preserved: tools receive only RGB-D + `RobotInterface` state and
  SAM 3.1/fallback perception. Ground-truth helpers remain evaluation-only.

## 5. IK and collision-safety audit

* **IK validity vs safety** are now separate: `solve_ik` collects multiple converged
  solutions across deterministic seeds and ranks them by collision-free status, joint
  limit margin, singularity/manipulability, then joint travel from the current pose.
  Results expose `alternatives`, `limit_margin_deg`, `joint_travel_deg`,
  `manipulability`, `min_singular_value`, `near_singularity`, collision fields.
* **Collision checking** uses MuJoCo geometry: robot-vs-static-environment and self
  collisions block motion; contacts with movable objects are reported separately
  (`object_contacts`) so holding an object does not falsely block lifts. Minimum
  clearance to static geometry is reported. Adapters without a geometric collision model
  return `supported=false` / `collision_free=null` — never a fake safe result.
* **Trajectory validation**: `plan_joint_trajectory`/`plan_trajectory`/`move_trajectory`
  check joint limits, configurable limit margin, per-command joint travel, velocity/
  acceleration-feasible timing and collision at every waypoint; `move_to_pose`,
  `move_linear`, `move_relative` and `move_to_joints` run safety preflight and refuse
  with `unsafe_motion` before commanding motors. Linear paths are sampled + IK-solved +
  collision-checked before execution.
* **Hardware gate**: Cartesian/IK commands on hardware adapters without a collision
  model are refused (`collision_model_unavailable`) unless explicitly overridden in
  config; joint moves remain subject to limits/travel/velocity and the hardware adapter's
  own software ramp, thermal/fault shutdown and e-stop (disables torque → arm falls).
* **Not done / limits**: no continuous swept-volume collision or full configuration-space
  planner; no dynamic obstacle/self-collision model for generic LeRobot arms; collision
  checking works only for the simulated models/scenes. Lightweight pure-NumPy planning
  was chosen over MoveIt/Pinocchio/cuRobo (heavy dependencies, not justified on the
  target CPU stack).

## 6. Perception limitations

SAM 3.1 remains the primary segmentation provider (remote/local subprocess/in-process;
never silently substituted; fallback explicitly labelled NOT SAM 3.1). `localize_object`
adds metric spatial info, extents, footprint, yaw, surface normal/tilt/planarity,
uncertainty, 2.5D pose/grasp suggestion and track ids. `probe_geometry` inspects a pixel
window. Limits: 2.5D visible-surface estimates are not full 6-DoF poses; depth is noisy/
missing on transparent/reflective surfaces; occlusion and cloth deformation are not
modelled; tracking matches by label + centroid proximity only (no appearance model);
real SAM 3.1 was not re-run for every new field in this environment (same code path,
previous real CPU evidence stands).

## 7. Adversarial scenario audit (A–H)

| Scenario | Required observations / tools | Reasoning & safety checks | Verification | Missing capabilities / status |
|---|---|---|---|---|
| A. Fold clothes | RGB, `localize_object`, `probe_geometry` edges/corners, `get_tracked_objects`; scripts/ask_model | non-rigid pinch near corner/edge, small gap, lift/re-observe/reposition, repeat-fold; trajectory safety | fresh localisation of edges/footprint after each fold | **No deformable cloth model/scene yet** (Stage 2); primitives and prompt reasoning in place |
| B. Grab a cube | `get_robot_capabilities`, `localize_object` (pose/width), `get_effort`; solve_ik/check_collision/grasp_object/verify_grasp | reachability + alternative IK ranking, approach above/linear down, force-step close, table clearance | `verify_grasp` (force/opening + lift/re-localise) | Works in sim (tested with real MuJoCo + fallback/test-double segmentation); hardware untested |
| C. Ambiguous irregular object | multiple views/`probe_geometry`, localize extents/normals; plan_trajectory | centre-of-mass heuristic, opposing surfaces, multiple orientation candidates, retry based on failure | re-localise + `verify_grasp`; record failure in TODOs | No learned grasp planner; geometric heuristics only (acceptable; extensible via ask_model) |
| D. Phone flat on table | `probe_geometry` around edges, `check_collision` fingers/table | zero underside clearance → edge/tilted/side grasp or slide-to-edge; tool finger geometry can be configured | verify lift + fresh localisation | No phone/thin-object scenario yet (Stage 2); tools support edge probing and flat-object grasp reasoning |
| E. Scoop popcorn | `localize_object` container/contents, `probe_geometry` walls, force/torque | script-scoped tool geometry for scoop, calibrated TCP offset, wall clearance, short guarded moves, keep grip force | re-observe contents after each scoop; force/contact evidence | No granular/popcorn physics or scoop model yet (Stage 2); tool-configuration + safety primitives ready |
| F. Narrow opening | `get_workspace`, `probe_geometry` boundaries, alternatives IK, `plan_trajectory` dense collisions | whole-arm collision checking (not just TCP), preserve orientation, retract along same path; refuse if collision model unavailable | collision reports + fresh observations | Collision model only covers rigid scene geoms; no articulated-environment scenes yet (Stage 2) |
| G. Dangerous IK alternative | `solve_ik` with alternatives/limit margin/travel/singularity; `check_collision`; `plan_trajectory` | ranking by collision/limit margin/singularity/travel, per-command joint travel limit, refusal `unsafe_motion` | check returned chosen solution/alternatives; robot did not move on refusal | Working for sim + B601 kinematics; no full global planning |
| H. Unexpected slip/failure | fresh RGB-D/localize/effort/state, tracked objects | diagnose slip/move, open/re-approach, update TODOs, never repeat blindly | `verify_grasp` false drives recovery; fresh evidence for completion | Recovery is prompt/script logic; no dedicated slip detector besides force/position change |

## 8. Implemented improvements vs remaining limitations

Implemented and tested (see `tests/test_script_end_effector.py`,
`tests/test_policy_workflow.py`, `tests/test_end_effector.py`, `tests/test_sim.py`):
capability abstraction, real-model/LeRobot parity config + removed-placeholder reporting,
collision checking, IK alternative ranking, trajectory planning/
execution, workspace/tracking/probe tools, revised system prompt, script-scoped
end-effector/IK configuration with isolation/reset/validation and tool-geometry collision.

Remaining limitations: no cloth/deformable or detailed connector insertion physics yet;
real SAM 3.1/SmolVLA/Qwen evaluation deferred to Stage 2 hardware; generic LeRobot arms
were removed/unsupported under strict parity and only the real B601 model is supported; no persistent tool
profile files (temporary per script by design); collision checking is rigid-geometry
based; prompt reasoning for cloth/tool tasks must be validated against Stage 2 scenes.
