# Configuration

There is one configuration, defined with types, defaults and checks in `src/zion_agent/config.py`
and, for training, in `src/zion_agent/training/settings.py`. An unknown key or an invalid value
is an error.

Later sources win:

1. defaults in the code;
2. a YAML file: `data/config.yaml` for the application, or the file you pass;
3. environment variables such as `ZION__TRAINING__SFT__MAX_STEPS=5`.

`configs/default.yaml` lists the application settings, `configs/training.yaml` is the place for
training changes, and `configs/training_smoke.yaml` is a run of a few steps.

| Section | Controls |
|---|---|
| `sim` | Scene, physics solver, render size |
| `cameras`, `perception` | Camera size and rate, SAM 3.1 provider, thresholds, memory limits |
| `safety`, `hardware` | Speed, acceleration and force limits, CAN port |
| `execution` | Timeouts, sandbox limits |
| `llm`, `vla`, `voice` | Optional providers |
| `training` | Model, data, the three stages, evaluation, checkpoints, seed |

## Levels

Training settings have a level, set where they are defined:

- **user**: safe to change, shown first in the application;
- **developer**: changes the algorithm, shown under *Developer settings*;
- **internal**: filled in by the program, never shown or saved.

The Configuration page of the application builds its training form from the same definitions, so
there is nothing to keep in step by hand. Saving there also writes values that came from
environment variables into the file.

## Prompts

System prompts are Markdown files in `configs/prompts/` with a name and a `version`. Raise the
version when you change the text: samples record a hash of the prompt, so rebuilt data
shows which prompt it used. `ZION_PROMPT_DIR` points to another folder for experiments.

## Seeds

`training.seed` is the only seed to set. `zion_agent.rng` derives a separate stream for each
stage, task and purpose, so an extra random number in one place does not change any other.

## Credentials

A credential is never a setting. The configuration holds the *name* of the environment variable
(`checkpoint.token_env`, `llm.api_key_env`).

## Verification tolerances

`safety.verified_force_margin` applies to every task: a run is rejected when its peak force is above
the object's limit times this factor. It can be lowered to 1.0 but not raised above 1.15.

Limits that belong to one object, such as how deep a plug sits in its socket, are dimensions of that
simulation. They are next to the check in `training/task_plugins/<task>.py`, or in the task entry in
`tasks_v2.py`, and are not settings. Changing one changes what counts as success, so CI replays the
trajectories.
