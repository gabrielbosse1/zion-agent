# Tests

```bash
scripts/run_tests.sh tests/test_tools.py      # one file
scripts/run_tests.sh -k ik                    # by name
```

The complete suite needs about 8 GB of free memory. The CI workflow, started by hand, runs all of it; see [ci.md](ci.md).

| Marker | Needs |
|---|---|
| `integration` | MuJoCo |
| `ui` | PyQt6, runs without a display |
| `ai` | PyTorch and Transformers (`uv sync --extra ai`) |

## What is real and what is a double

| Part | In tests |
|---|---|
| Physics and rendering | Real MuJoCo |
| SAM 3.1 | Real weights in the end to end jobs. Unit tests use a labelled double in `tests/helpers.py` |
| Verifiers | Real, with correct and incomplete runs |
| Trainers | Real SFT, GRPO and tool-call RL code on a tiny random Qwen3.5 with the real tokenizer |
| Hugging Face Hub | A folder that behaves like the Hub, including broken uploads |
| Language model providers, robot motors, RealSense | Doubles that copy the real interface |

## Add a test

- A new tool: schema, a correct call and a refused call.
- A new verifier: one correct run, one without the motions, one stopped half way.
- A bug fix: a test that fails without the fix.
- Seeds come from the test, never from the clock. Do not download anything inside a test.
- A missing dependency must fail in CI, so do not hide one behind a skip.

The manual pages for driving the simulation as the model does are in
[testing_pov.md](testing_pov.md).
