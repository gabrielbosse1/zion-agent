# Continuous integration

Two workflows check the code. Only the quick one starts by itself.

## Basic checks: every pull request and push to `main`

`.github/workflows/basic.yml` takes a few minutes.

| Job | Proves |
|---|---|
| Lint, types and docs | Style, types, links, and no artifacts, credentials or notebook outputs |
| Security | No known vulnerable dependency; safe workflow files |
| Quick tests | Every test file without long simulations. `SLOW` in the workflow lists the files it leaves out |

## CI: every long check, by hand

`.github/workflows/ci.yml` starts only when someone starts it. Run it once, when a change is finished:

```bash
gh workflow run ci.yml --ref <branch>                  # everything
gh workflow run ci.yml --ref <branch> -f scope=tests   # without the simulations that need SAM 3.1
gh workflow run ci.yml --ref <branch> -f scope=lerobot # only the LeRobot bridge
gh run rerun <run id> --failed                         # after a failure: only the failed jobs, on the same commit
```

| Job | Proves |
|---|---|
| Tests (1 to 8) | Unit, integration, MuJoCo, tool, verifier, dataset and UI tests |
| Training stages and resume | SFT, GRPO and PPO start, save, stop and continue with equal weights, also after a crash or without free memory |
| RL environments | Spaces, control, reward, reset, termination, repeatability |
| SFT/GRPO end to end, one per task | Replay in MuJoCo, real SAM 3.1, verifier, incomplete runs rejected, valid sample |
| All checks | Every job of the chosen scope succeeded |

No check trains the real Qwen model, because that is slow. Before a long run, try the whole path
with `python scripts/train.py --config configs/training_smoke.yaml` on the rebuilt samples.

The task list comes from `trajectories/`, so a new trajectory is tested without editing the
workflow. A cancelled job counts as a failure in *All checks*, and so does a skipped one when everything was chosen.

SAM 3.1 weights are public at `unsloth/sam3.1`, pinned to a revision, and cached. No secret is
needed. Dependencies come from `uv.lock`, and actions are pinned to a commit.

## Protect `main`

In *Settings, Rules, Rulesets*, add a rule for the default branch:

- require a pull request before merging;
- require the status checks **Lint, types and docs**, **Security** and **Quick tests**;
- block force pushes and deletion.

With **All checks** required as well, a branch can be merged only after someone ran the long checks on its last
commit. A repository administrator must set this; the workflow cannot.

## Other workflow

*Record trajectories* is started by hand (`gh workflow run record-trajectories.yml -f
tasks='["pick_place"]'`) and uploads files for you to review and commit.

## Run the same checks locally

```bash
uv sync --locked --extra sim --extra dev
scripts/run_tests.sh tests/test_tools.py
```

Running everything at once needs about 8 GB of free memory.
