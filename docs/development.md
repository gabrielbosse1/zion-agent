# Development Guide

## Environments

| Environment | Location | Contents | Needed for |
|---|---|---|---|
| Base (lightweight) | `.venv` (created by `scripts/setup.sh`) | core (`numpy`, `pillow`, `psutil`, `pydantic`, `PyYAML`, `PyQt6`, `requests`), `mujoco`, optional `motorbridge` + `pyrealsense2`, `pytest`, `pytest-qt`; the package installed editable | running the app, simulation, UI, tests, benchmark, sandbox, remote AI backends |
| AI (optional, heavy) | `.venv-ai` (`scripts/setup_ai_env.sh`) | CPU `torch`/`torchvision`, `transformers>=5`, `safetensors`, `huggingface_hub`, `pillow`, `numpy`, `psutil` (+ `lerobot` with `--with-lerobot`) | local SAM 3.1 (`scripts/sam_server.py`, in-process provider) and SmolVLA servers |

The base app never imports torch/transformers/lerobot/pyrealsense2 at module level. The AI
environment is only launched as a subprocess (`local_subprocess` SAM provider or manual
server) on demand and terminated on unload.

This workspace was assembled incrementally on Python 3.12.16 with `uv` (the system Python 3.14
had no wheels for several dependencies); `scripts/setup.sh` encodes the same steps but was not
re-run from scratch on a clean machine (see docs/limitations.md #33). `models/` (SAM 3.1 BF16
checkpoint, 1.6 GB) and `.venv-ai` are git-ignored.

## Common commands

```bash
scripts/start.sh                                   # desktop UI
scripts/start.sh --smoke-seconds 5 --data-dir /tmp/ra_smoke   # startup smoke test (exit 0 = OK)
scripts/run_tests.sh -q                            # 275 tests, offscreen Qt
scripts/run_tests.sh tests/test_sim.py -k ik       # targeted
scripts/benchmark.sh --out docs                    # refresh docs/benchmark_results.{json,md}
scripts/benchmark.sh --sam-provider local_transformers   # only if the RAM check passes / or use remote
scripts/setup_ai_env.sh --with-lerobot             # optional AI env (for SmolVLA server)
.venv-ai/bin/python scripts/download_models.py --sam
scripts/sam_server.sh --model-dir models/sam3.1-bf16 --port 8765
scripts/vla_server.sh --checkpoint lerobot/smolvla_base --port 8766
PYTHONPATH=src .venv/bin/python -m zion_agent --help
```

## Layout recap for contributors

* `src/zion_agent/app.py` – `HarnessApp` facade (single entry point for UI/tests/agent).
* `src/zion_agent/tools/` – every capability (`base.py` registry/schema; `control.py` includes
  the grasp-orientation resolver and end-effector tools).
* `src/zion_agent/robots/b601_kinematics.py` – pure-NumPy FK/IK/linear-path planning parsed
  from the vendored MJCF chain; shared by the hardware adapter and tests.
* `src/zion_agent/sim/engine.py` – MuJoCo engine (PD + gravity compensation, DLS IK,
  `move_linear`, rendering on a dedicated thread).
* `src/zion_agent/perception/` – SAM 3.1 providers (`sam31.py`, `remote.py`), explicit fallback
  (`fallback.py`), spatial math (`spatial.py`), overlays, manager.
* `src/zion_agent/vla/` – delegation manager + demonstration / remote SmolVLA / local SmolVLA /
  mock backends.
* `src/zion_agent/llm/` – provider-independent LLM layer; `src/zion_agent/agent/loop.py` –
  tool-calling agent loop.
* `src/zion_agent/ui/` – PyQt6 views.
* `scripts/sam_server.py`, `scripts/vla_server.py` – self-contained inference servers.

Read `AGENTS.md` before changing anything; §9 lists failure-driven rules (EGL/render thread,
PD gains, IK-first motion, radians/degrees, benchmark methodology, UI status ordering, …).

## Typical development workflows

* **Add a tool**: create a `Tool(...)` in the matching `tools/*.py` factory with docstring-like
  `description`, `side_effects`, JSON-schema subset, handler `(ctx, **args) -> dict`; raise
  `ToolError(code, message, details)` for expected failures; publish domain events via
  `ctx.emit` where useful; add unit tests and (if it moves the robot) an integration test.
* **Add a robot**: implement `RobotInterface` in `robots/`, add a descriptor and a create
  branch in `robots/registry.py`; keep hardware imports inside the adapter.
* **Add a scene**: MJCF under `sim/assets/` including `rebot_rs/mjcf/rs_arm_light.xml`; add a
  `SceneSpec`; verify it with `tests/test_sim.py`-style checks and a benchmark scenario.
* **Add a VLA/vision backend**: implement the ABC; plug into the manager `_build_*`; label
  `is_sam31` / `is_smolvla` truthfully; add availability checks.
* **Change models/dtypes**: update `resources.MODEL_FOOTPRINTS`, `docs/models.md` (with
  measurements) and the config defaults; never load weights in tests.

## Git

The repository uses git with meaningful commits per feature area. `.gitignore` excludes the
virtual environments, `models/`, `data/` runtime state and caches. `docs/screenshots/` and
`docs/evidence/` (small logs/images) are tracked as documentation evidence.
