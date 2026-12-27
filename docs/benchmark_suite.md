# Evaluation benchmark and future benchmark readiness

## Held-out evaluation suite

`src/zion_agent/training/benchmark_suite.py` defines 17 benchmark families, held-out seeds
(`>= 10000`), per-family and per-robot metrics, and a comparison table across model stages.
Run it with:

```bash
python scripts/evaluate_benchmark.py --list
python scripts/evaluate_benchmark.py --models base sft/step_000060 rtpo/step_000030 \
  --families drawer_closing combined_drawer hinged_and_mechanisms --attempts 1 --out runtime/evaluation/benchmark
```

Metrics include complete task success, partial completion, physical action success, tool-call
correctness, call count, turns, recovery success, false success claims, correct failure
admissions, premature termination, average episode length, unseen-layout performance and separate
robot configurations. Results are per family; no aggregate hides a weak family.

Ten benchmark-only scenario functions (`bench_*` in `training/targeted/layouts.py`) are not part
of the training generator (`SCENARIOS`/`FAMILIES`); `scripts/trajectories.py target` refuses
them and examples cannot be made from them. They cover held-out close-two, insert/retrieve drawers,
stack tower, shape sorting, lid opening, diagonal push, button sequence, fragile placement and
clarification variants. This prevents training/evaluation leakage.

## Qwen evaluation on new tasks

`scripts/evaluate_new_tasks.py` runs the existing base Qwen3.5-0.8B through the production tool
environment and server (no training, no weight changes). It saves the initial full prompt, tool
schemas, answers, tool calls/results, verification, first mistake, failure attribution and false
success claims. Practice seeds `5000..9999` produce `attempt.json` files compatible with
`scripts/trajectories.py takeover`.

## Baseline evaluation on new practice tasks

Base Qwen3.5-0.8B was evaluated without training using practice seeds `5000..` and saved under
`runtime/evaluation/qwen_practice_fair*`. In the eight non-truncated attempts (320 max new tokens,
6 turns; negative, clarification, drawer, hinge and placement tasks) it solved 0, made 0
false-success claims, and every failure was attributed to `model_decision`; see
`summary.json` in each folder. An earlier 128-token batch also solved 0/3 and was truncated, so it
is reported separately. `targeted_open_lid` takeover failed because the masked model text
contained a banned term; the other attempted takeovers that failed were recorded with reasons.

## Integration status

| Target | Status |
|---|---|
| MuJoCo Menagerie | Robot models vendored under `sim/assets/menagerie`; robot-agnostic RL environments and tests exist; tool-policy adapters accept a `robot_model`. Task-scene tool execution with Menagerie arms is not yet validated end to end. |
| RoboCasa | Existing LeRobot bridge/tool wrapper (`benchmarks/robocasa_tools.py`, `lerobot_bridge/worker/zion_robocasa.py`) is prepared; no real RoboCasa episode was executed in this batch on `zion-pc`. Requires its separate environment. |
| LIBERO | Not integrated. The modular `ToolEnvironmentAdapter` and benchmark adapter pattern are intended for adding a LIBERO worker without changing the agent tool interface. |
| Meta-World | Existing LeRobot Meta-World tool wrapper remains available; no new long run was started in this batch. |

Menagerie provides robot models/assets, not a task benchmark; task logic/rewards still live in our
environments or a benchmark's own interface.
