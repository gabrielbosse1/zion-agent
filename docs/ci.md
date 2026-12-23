# Continuous integration

`.github/workflows/ci.yml` runs on every pull request to `main`, every push to `main`, and on
demand.

| Job | Proves |
|---|---|
| Lint, types and docs | Style, types, links, and no artifacts, credentials or notebook outputs |
| Security | No known vulnerable dependency; safe workflow files |
| Tests (1 to 8) | Unit, integration, MuJoCo, tool, verifier, dataset and UI tests |
| Training stages and resume | SFT, GRPO and PPO start, save, stop and continue with equal weights |
| RL environments | Spaces, control, reward, reset, termination, repeatability |
| SFT/GRPO end to end, one per task | Replay in MuJoCo, real SAM 3.1, verifier, incomplete runs rejected, valid sample |
| All checks | Every job above succeeded |

No check trains the real Qwen model, because that is slow. Before a long run, try the whole path
with `python scripts/train.py --config configs/training_smoke.yaml` on the rebuilt samples.

The task list comes from `trajectories/`, so a new trajectory is tested without editing the
workflow. A skipped or cancelled job counts as a failure in *All checks*.

SAM 3.1 weights are public at `unsloth/sam3.1`, pinned to a revision, and cached. No secret is
needed. Dependencies come from `uv.lock`, and actions are pinned to a commit.

## Protect `main`

In *Settings, Rules, Rulesets*, add a rule for the default branch:

- require a pull request before merging;
- require the status check **All checks**, and require branches to be up to date;
- block force pushes and deletion.

*All checks* is the only required check to select, because it depends on all the others. A
repository administrator must set this; the workflow cannot.

## Other workflow

*Record trajectories* is started by hand (`gh workflow run record-trajectories.yml -f
tasks='["pick_place"]'`) and uploads files for you to review and commit.

## Run the same checks locally

```bash
uv sync --locked --extra sim --extra dev
scripts/run_tests.sh tests/test_tools.py
```

Running everything at once needs about 8 GB of free memory.
