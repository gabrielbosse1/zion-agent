---
name: review-code
description: Reviewing changes and keeping the architecture simple. Use when reviewing a diff, refactoring, moving modules or removing old code.
---

# Review and architecture

## Order of a review

1. **Does it do what was asked?** Run it. Read the test.
2. **Can it report false success?** Swallowed exceptions, defaults that hide a missing value, a
   fallback that nobody notices, a check that cannot fail.
3. **Does it leak truth?** Any simulator value reaching a tool result, prompt or image.
4. **Safety.** Limits only tighten. No motion after a failed plan.
5. **State.** Reset, save and resume cover every new field. No global randomness.
6. **Boundaries.** UI, sandbox and models use `ToolRegistry`; only `robots/` and `sim/` know MuJoCo.
7. **Size.** Could it be deleted, or done by code that exists?

Report the problem, the input that triggers it, and the fix. Leave taste to the formatter.

## Refactoring

- Change structure or behaviour, not both in one commit.
- Before deleting, search code, tests, docs, configuration, workflows and strings (`git grep`).
  Things here are also loaded by name: task plugins, tools, scenes, prompts.
- Delete old code. Do not keep a second version or a commented copy; Git has it.
- An abstraction needs two real users.
- Touching files listed in `training/trajectories.py` makes every trajectory replay. That is fine,
  but do it on purpose.
