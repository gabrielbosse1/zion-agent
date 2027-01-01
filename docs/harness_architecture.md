# Harness architecture: Gate 1 audit, LeRobot decision, Gate 2 layout

This page records a refactor in three parts: what the audit found and
consolidated in the existing code (**Gate 1**), the LeRobot unification
decision and its risks (**trade-off memo**), and the invariant harness +
thin adapters built on top (**Gate 2**). A fourth system — the dataset
freshness stamp — forces dataset rebuilds after commits to `main`.

## Gate 1 — audit, moves and renames (existing code only)

Tool-verified inventory (search over `src/`, `tests/`, `scripts/`):

| Area | Canonical source found | Duplication / drift found |
|---|---|---|
| Tool definitions, schemas, validation, execution | `tools/base.py` (`Tool`, `ToolRegistry`, `ToolResult`, `ToolError`, `validate_schema`, `prop`, `tool_schema`) + factories in `tools/*.py`, registered by `register_builtin_tools` | Robot-error→`ToolError` conversion copy-pasted in `control.py`, `manipulation.py`, `recovery.py` |
| Robot execution / IK | `robots/base.py` (`RobotInterface.solve_ik`/`move_cartesian`), `robots/cartesian.py`, `robots/simulation.py`, `robots/rebot_b601.py`, `robots/lerobot_adapter.py` | None structural; IK was *advisory* (`supports_ik` flag, base raises `unsupported`) instead of required |
| Cameras | `cameras/base.py` + `cameras/manager.py` (dynamic resolve/default) | `rl/env.py` hard-coded `("overhead_rgb", "wrist_rgb")`; benchmark runner hard-codes `"overhead"` (benchmark-internal, left as is) |
| Episode framing | **None single**: `rl/tool_adapter.ToolEnvironmentAdapter`, `benchmarks/tool_play.BenchmarkToolEnvironment`, `training/tool_env.ToolTaskEnvironment`, `rl/env.RobotAgnosticRLEnv`, `training/task_arms` protocols — five `reset/step/verify` shapes | This was the real parallel-implementation problem Gate 2 addresses |
| LeRobot access | Worker process (`lerobot_bridge/worker/`) for robots/datasets/policies; direct imports in `benchmarks/metaworld_tools.py` and `rl/lerobot_metaworld.py` (`lerobot.sim.integrations.metaworld`) | `benchmark_tasks()` defined twice (benchmarks + RL) |
| Training records | `trajectories/*.json` (`tool_trajectory.v1`, tool calls only — already decoupled from pixels) and `rl_tool_trajectory.v1` | `_call_is_valid` twice in training; `validate_schema` name collision (`assetlib/task_schemas` vs tools); `scrub_model_text` name collision with different semantics in `training/sft_formatting.py`; `_claims_success` twice with *different* vocabularies in `rl/tool_rewards.py` vs `training/benchmark_suite.py` (intentional, left alone) |

Moves/renames applied (each verified by imports + tests, aliases kept where
an existing name is referenced):

1. `raise_robot_error()` added once in `tools/base.py` (exported from
   `zion_agent.tools`); the three local copies in `control.py`,
   `manipulation.py`, `recovery.py` deleted, replaced by imports with
   `_raise_robot_error`/`_robot_error` aliases for existing call sites.
2. `training/contracts._call_is_valid` → canonical public `call_is_valid`
   (alias kept); the duplicate in `training/qwen35_chat.py` deleted and
   replaced by the import (behaviour identical: both also reject
   `parse_error` calls).
3. `assetlib/task_schemas.validate_schema` → `validate_task_schema`
   (alias `validate_schema` kept for `tests/test_task_library.py` and
   `scripts/assets/validate_task_library.py`), ending the collision with
   the tool-argument validator.
4. `benchmarks/metaworld_tools.benchmark_tasks` deleted; the single
   definition now lives in `rl/lerobot_metaworld.py` (the LeRobot
   Meta-World RL adapter) and is re-exported from `metaworld_tools`.
5. `training/sft_formatting.scrub_model_text` (which only stripped media
   paths — a different function from `sim2real.scrub_model_text`) deleted;
   its one call site now uses `agent.model_interface.scrub_media_paths`
   directly, with a comment recording why the name must not be reused.

Not consolidated, deliberately: per-task expert helpers in
`training/task_plugins/` and `training/targeted/` share names (`_dbg`,
`_world_cloud`, …) but are independent task implementations, not harness
surface; merging them would be a behaviour change, not a refactor. The
worker-side copies under `lerobot_bridge/worker/` cannot import the main
package (different process/environment by design).

Resulting canonical tree (new code marked `★`):

```
src/zion_agent/
  tools/base.py            Tool/ToolRegistry/ToolResult/ToolError/validate_schema (+ raise_robot_error)
  tools/*.py               tool factories (observation, control, perception, vla, …)
  robots/base.py           RobotInterface (IK contract), Pose, RobotState, …
  cameras/manager.py       dynamic camera discovery/resolution/defaults
  training/trajectories.py per-trajectory fingerprints + validity (unchanged)
  training/dataset_stamp.py ★ dataset freshness stamp (see below)
  harness/
    contracts.py            ★ ToolCall, CameraView/select_cameras, Observation,
                              RawAction, RawStep, RawEpisode, Verification,
                              ToolView, Policy, require_execution_ik
    episode.py              ★ BaseEpisodeAdapter (invariant episode framing)
    dataset.py              ★ trajectory <-> RawEpisode converters, ToolView migration
    adapters/
      simulation.py         ★ native MuJoCo tool envs
      lerobot_robot.py      ★ real LeRobot/B601 robots via HarnessApp
      lerobot_benchmark.py  ★ LeRobot benchmark tool environments (+ probe_lerobot)
      rl.py                 ★ gym-style RL envs (native + LeRobot Meta-World state)
```

## Trade-off memo — unify on LeRobot, or not?

**Inspection first.** LeRobot is *not* installed in the main environment
(`pip show lerobot` → not found; it is absent from `pyproject.toml`), and
that is by design: PyPI's current release, **0.7.1** (the version this repo
validates against, `docs/lerobot.md`), requires **Python ≥ 3.12**,
`torch>=2.7,<2.16`, `numpy>=2,<2.6`, `gymnasium` and `draccus`, while the
app targets Python ≥3.11 with PyQt6 + `mujoco>=4.2`. Worse, LeRobot's
Meta-World extra needs `mujoco<3.17` (`docs/lerobot_datasets.md`), which
directly conflicts with the simulator's `mujoco>=4.2,<5` override in
`pyproject.toml`. The existing answer — a separate `.venv-lerobot` worker
process speaking JSON/arrays (`lerobot_bridge/`) — is therefore not an
accident; it is load-bearing. The two direct-import exceptions
(`benchmarks/metaworld_tools`, `rl/lerobot_metaworld`) only work where
someone installed LeRobot into the main env, and their tests skip where
that is not true.

**Decision: unify the contract, not the runtime.** Simulations and RL keep
their native runtimes (MuJoCo in-process; LeRobot sims in its worker), but
*all* of them — and real robots — now sit behind the one harness episode
contract (`harness/episode.py`) and execute through the one
`ToolRegistry`. Sim-to-real confidence comes from identical tools,
validation, robot interface and episode records across targets, which is
where divergence actually bites, without importing LeRobot's dependency
conflicts into the desktop app or the simulator.

Risks and mitigations:

| Risk | Mitigation in this refactor |
|---|---|
| LeRobot API/version coupling (`0.7.1` pin; private-ish hooks like `MetaworldEnv._format_raw_obs`, `_env._partially_observable`) | LeRobot stays behind the worker boundary; harness code never imports it (`probe_lerobot()` feature-detects via `find_spec`); `LEROBOT_VALIDATED_VERSION = "0.7.1"` is the single recorded pin |
| MuJoCo version conflict (`>=4.2` here vs `<3.17` for LeRobot Meta-World) | Separate processes/envs, unchanged; native sim adapter never touches LeRobot's MuJoCo |
| RL/vectorised-env overhead and gym dict/tensor friction | RL adapter is numeric-action flavour (`step_action`) distinct from tool flavour; gym observations are translated dynamically (any `*image*` key = camera, everything else = state); no vector env is forced through the tool path |
| Data-format friction (LeRobot datasets vs our trajectories) | Raw-episode layer (below) is format-owning; LeRobot datasets remain read via the existing worker (`lerobot_bridge/worker/zion_dataset.py`) |
| Extra abstraction layer slowing iteration | Adapters are thin (one class each, no behaviour change to wrapped envs); the invariant base is ~one file of framing, and existing envs keep their tested internals |

Rejected alternative: routing the native MuJoCo simulation and RL training
*through* LeRobot's env/policy stack in-process. It would maximise surface
similarity with LeRobot benchmarks, but at the cost of the MuJoCo/Python/
torch conflicts above, slower sim iteration, and re-validating every task
scene against a second framework — confidence bought in the wrong layer.

## Gate 2 — base harness, adapters, dataset views

* **Invariant base** (`harness/episode.py`): `reset → (policy|human turns) →
  verify → finalize` framing, raw recording of every step, turn limits.
  Tool flavour executes via `ToolRegistry.execute` (through the wrapped
  env's production path); numeric flavour records raw env actions.
* **Thin adapters** (`harness/adapters/`): `SimulationEpisodeAdapter`
  (native MuJoCo tool envs), `LeRobotRobotEpisodeAdapter` (real arms via
  `HarnessApp.call_tool`; IK required at construction; success only from a
  supplied independent verifier, else `unverified`),
  `LeRobotBenchmarkEpisodeAdapter` (Meta-World/RoboCasa tool envs),
  `RLEpisodeAdapter` (gym-style native + LeRobot state envs).
* **Dataset decoupling** (`harness/dataset.py`, `contracts.ToolView`): raw
  episodes store observations' metadata, actions/IK targets, robot/task
  identifiers and seeds — never pixels, never tool names as authority.
  Existing `trajectories/*.json` and RL trajectory records convert
  losslessly (identity round-trip is tested); renaming tools/arguments is
  a new `ToolView` applied at replay/training time, so **no dataset is
  re-recorded** when the tool surface changes.
* **Sensor agnosticism** (`contracts.select_cameras`): cameras are selected
  from whatever setup exists — 3D, 2D-only, wrist-only, static-only, mixed
  or none — by dynamic metadata, never by index or assumed name.
  `rl/env.py` now uses it instead of its hard-coded camera pair.
* **IK required, model optional**: `require_execution_ik()` rejects robot
  execution adapters without IK (`ik_unavailable`); a jointless benchmark
  hand or the physics-free mock is exempt only at its own layer, recorded
  explicitly. A `Policy` (WAM/VLA, LLM, scripted, Python) is always
  optional — `run_episode(policy=None)` records human/UI episodes, and the
  harness never requires a model to frame, execute or verify an episode.

## Dataset freshness gate — rebuilds are forced, not remembered

`configs/dataset_stamp.json` (committed) records the fingerprints of every
rebuild input, computed by `training/dataset_stamp.py` reusing the exact
source lists + AST digest of `training/trajectories.py`. Enforcement:

* **CI, every PR**: `basic.yml` quality job runs
  `scripts/check_dataset_freshness.py` and fails on drift.
* **CI, every push to `main`** touching dataset-affecting paths:
  `dataset-freshness.yml` fails the same way, printing the remedy.
* **Locally**: `.githooks/pre-push` (installed by `scripts/setup.sh` via
  `core.hooksPath`) blocks the push. Existing clones opt in once with
  `git config core.hooksPath .githooks`.

On failure the remedy is always the same two commands, then commit the
stamp with any trajectory changes:

```bash
python scripts/trajectories.py rebuild --out runtime/dataset
python scripts/check_dataset_freshness.py --write-stamp
git add trajectories configs/dataset_stamp.json
```

To make the gate block merges (recommended), require the
**Dataset freshness** status check in `main`'s branch protection — GitHub
settings, one click, not code. Fingerprints are AST digests normalized
across Python versions (CI's 3.12 `ast.dump` gains fields like
`type_params` that 3.11 lacks), so a stamp written on any supported Python
verifies everywhere; the writing interpreter is still recorded for audit.
