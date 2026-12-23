---
name: test-and-ci
description: Writing tests and getting GitHub Actions green. Use when adding tests, when a CI job fails, or before saying that work is finished.
---

# Tests and CI

The required loop is in `AGENTS.md`. Job descriptions are in `docs/ci.md`.

## Write a test

- Test behaviour through the public function. Name it after what must hold.
- Use the real part when it is cheap: MuJoCo is cheap, SAM 3.1 runs in the end to end jobs.
- A bug fix needs a test that fails without it. Check that by undoing the fix once.
- Fixed seeds, `tmp_path`, no network, no sleep, no order between tests.
- Compare floats with a tolerance that has a reason.

## A job failed

1. `gh run view <run> --log-failed`, and find the first error, not the last.
2. Reproduce with the same command. Heavy jobs can be reproduced on GitHub with a small branch.
3. Passes locally but not in CI: missing file in Git, missing dependency group, software
   rendering, another CPU, fewer cores.
4. Fails sometimes: treat it as a bug. Look for shared state, time and unseeded randomness.
   Do not add retries.
5. Fix the cause and add a test.

## Never

- `skip`, `xfail`, a wider tolerance or `|| true` to get green.
- A pipe that hides an exit code. Use `shell: bash`, which sets `pipefail`.
- Say "passes" for a run you did not see finish.
- Unpinned actions, or secrets in a job that runs on pull requests.
