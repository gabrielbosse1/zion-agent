# Targeted tasks

Grasping, bins, drawers, sorting and getting out of trouble: the skills that the first trained Qwen3.5-0.8B failed
at. Each seed builds its own scene, a scripted expert solves it with the tools of the model, and a verifier reads the
end from the simulation. No language model writes these examples.

## Scenarios

31 scenarios in five families, played in three rooms (workshop, kitchen, storeroom).

| Family | Scenarios | Done when |
|---|---|---|
| `grasp` | `open_table`, `by_wall`, `in_corner`, `on_platform`, `in_clutter`, `odd_shape` | lifted by 5 cm, both fingers touch it and nothing else does |
| `bin` | `one_bin`, `tall_bin`, `over_wall`, `from_platform`, `raised_bin`, `two_objects`, `choose_bin` | inside the named bin, let go, at rest |
| `drawer` | `straight_drawer`, `angled_drawer`, `stiff_drawer`, `part_open`, `choose_drawer`, `long_pull` | open by the wanted length (-8 to +15 mm) and let go |
| `recover` | `missed_grasp`, `moved_object`, `moved_bin`, `snagged`, `missed_bin`, `missed_handle`, `slipped_handle`, `hidden` | as above, after something went wrong |
| `sort` | `two_colours`, `three_colours`, `by_shape`, `close_together` | every object is in its own bin |

In all of them the other things must stay where they are and every bin must stand upright.

A seed decides the room, shapes, sizes, masses, friction, places, turns, bins, handles, drawer resistance, walls,
platforms, light, camera, starting pose, wording and language. MuJoCo compiles each scene, so sizes and masses are
real and not only looks.

Two things can happen on the way, as forces in the simulation: a knock that pushes an object or a bin away after the
first look, and a snag that pulls an object out of the fingers. Neither helps the robot.

## Code

| File | Contents |
|---|---|
| `sim/workcell.py` | Parts of a scene and their MJCF |
| `scripts/assets/build_room_scenes.py` | The three empty rooms |
| `training/targeted/layouts.py` | Scenarios: what a seed stands for |
| `training/targeted/teacher.py` | The scripted expert |
| `training/targeted/goals.py` | The verifier |
| `training/targeted/cases.py` | Run, verify, replay, write a row |
| `training/targeted/numbers.py` | Every number and colour in a taught call needs a source that the model can see |
| `training/targeted/failures.py` | The first wrong decision of a model |
| `training/targeted/takeover.py` | Recovery examples that start from it |

## Seeds

| Seeds | Use |
|---|---|
| 0 to 4999 | Examples |
| 5000 to 9999 | Practice: find out what a model gets wrong. A takeover turns that into an example |
| from 10000 | Tests. The code refuses to make examples from them |

## Commands

They need SAM 3.1. With `--server` it is the one of `scripts/model_server.py`.

```bash
python scripts/trajectories.py target --count 310 --out runtime/targeted/dataset           # all scenarios in turn
python scripts/trajectories.py target --count 40 --only drawer --first-seed 1000           # one family
python scripts/evaluate_tasks.py --models base sft/step_000120 --tasks targeted_drawer     # tests
python scripts/evaluate_tasks.py --models sft/step_000120 --first-seed 5000 --tasks targeted_bin --out runtime/mined
python scripts/trajectories.py takeover --attempts runtime/mined --model sft/step_000120   # recover from its mistakes
python scripts/trajectories.py merge --out runtime/targeted/dataset                        # one training file
```

A run that was stopped goes on where it was. Cases that fail are left out, and the log says why.

## What makes a row

1. The scene is not solved at the start, and the verifier accepts the end.
2. The calls are repeated in a newly built simulation. Every message and picture must be the same again. Only two
   numbers of the object tracker are left out, because they depend on the computer's clock. The model never reads them.
3. Coordinates, widths, angles, pull directions and colours in the taught calls stand in an earlier result or in the
   objective, or are the difference of two shown places.

Mistakes stay in the row as context and are masked: calls that failed, those that the expert made wrong on purpose,
and in a takeover every call of the model.

## Words

People say "bin", but SAM 3.1 found "red bin" in 38 % of the pictures and "red box" in all of them (24 scenes). "Cabinet" and
"drawer" were found in 21 % and 8 %, "brown box" always. So the objective says bin, and the expert searches for a box.

## Where this stands (27 December 2026)

- The scenes, the scripted expert, the verifier, the replay and the takeover work and have tests.
- About 36 examples are made, of the 200 to 300 planned. They are on `zion-pc` in
  `~/zion-work/roadmap-simulations/runtime/targeted/dataset`, not in Git. The same seeds make them again.
- The takeover ran only on a mistake staged in a test. No real failure of Qwen was used yet.
- Qwen3.5-0.8B has not played these tasks yet, and nothing was trained on the examples. Whether they help is not known.

Of the first 41 cases 28 became rows. Five of the others failed because of errors in this code that are now fixed.

| Still fails | Why |
|---|---|
| `stiff_drawer` | The fingers slide on the handle. The drawer comes out only part of the way |
| `in_corner`, `close_together` (some seeds) | No free way to reach down between the neighbours or walls |
| `moved_bin` (some seeds) | The object is out of reach, or the force limit is exceeded |
| `two_objects`, `three_colours` (some seeds) | SAM 3.1 does not find an object or a box |

## What to do next

1. Make fewer simple grasps. Most rows of `grasp` are the same four calls, because `grip_by_sight` does the work. About 20 are
   enough. Spend the time on `drawer`, `sort` and `recover`.
2. Add tasks that cannot be done or are unclear, where the right end is to say so. No row ends like that so far, and the
   model claims success for work it has not done.
3. Add longer tasks with drawers: put something in, take something out, close it again.
4. Add stacking, and instructions such as "the bigger one" or "the one on the left".
5. Let Qwen play the seeds from 5000 on and turn its mistakes into examples with `takeover`. Then test the untrained model
   and the adapter on seeds from 10000, with `varied_reach` and `varied_table_button` beside them, which must not get worse.

A new scenario is a function in `layouts.py` that is listed in `FAMILIES`. If it asks for a new kind of end, add that
to `goals.py` with a test that accepts it and tests that reject it. Changing a scenario changes what its seeds mean:
delete the rows that were made from it.

## Limits of a test run

The trainer used `max_turns: 16` and `max_prompt_tokens: 8192`. The instructions and tools take about 3,800 tokens. Sorting
three objects took the expert 18 calls, and five of the first 28 rows are longer than 8,192 tokens. Beyond that the oldest
results are dropped, with the places of the boxes in them. Test these tasks with at least 26 turns and 12,288 tokens.

## On a card with 8 GB

```bash
python scripts/model_server.py --sam-dtype float32 --vram-gb 7.4 --cool-c 82    # one server for all processes
python scripts/trajectories.py target --count 310 --shard 1/3 --server http://127.0.0.1:8770 --out runtime/targeted/dataset
```

Start the second command three times, with 1/3, 2/3 and 3/3. Five processes were slower than three (1,260 against 2,304
pictures an hour on an RX 6600), because their renderers fill the memory of the card. Do not test Qwen meanwhile.

`--cool-c` makes the server wait while an AMD card is hotter than that. The card of `zion-pc` reached 100 degrees without it.
With its fan at 100 % and `power_dpm_force_performance_level` at `profile_standard` it stayed under 90. Both need root
and are lost at a restart.


## Expansion (27 December 2026)

New task families and scenarios added to `training/targeted/layouts.py`:

| Family | Added scenarios |
|---|---|
| `drawer` | `close_drawer`, `close_stiff_drawer`, `two_drawers_open`, `open_retrieve_close`, `open_insert_close`, `open_close_drawer` |
| `bin` | `narrow_bin` |
| `sort` | `sort_except_colour`, `sort_with_extra_bin`, `objects_in_bin` |
| `select` | `pick_bigger`, `pick_smaller`, `pick_left`, `pick_right`, `pick_behind`, `pick_tallest` |
| `precision` | `stack_two`, `stack_three`, `place_on_platform`, `place_on_shelf` |
| `contact` | `press_button`, `push_to_wall` |
| `negative` | `missing_object`, `ambiguous_object`, `ambiguous_destination`, `impossible_fit`, `out_of_reach`, `unsafe_request`, `unsupported_action` |

Positive teacher runs now start with the prompt-required inspection (`get_robot_capabilities`,
`get_robot_state`, `get_image`) before localizing. Negative tasks inspect, localize and answer
truthfully without moving anything; their verifier checks the scene stayed unchanged and the
answer satisfies the required/forbidden answer contract. `comb` tasks use a `cycle` goal that
checks both the maximum opening reached and the final closed state from simulator history
(`drawer_max_m`). The `press_button` object is a latched sliding cap. See the updated
`targeted/teacher.py`, `targeted/goals.py`, and `sim/workcell.py`.


## Second expansion (27 December 2026)

Added families/scenarios and verifier support:

- Drawers: `close_two_drawers`, `close_two_partial`, `insert_two_close`, `open_retrieve_close_stiff`, `part_open_stiff`; `stiff_drawer`/`part_open` teacher retries up to eight short pulls so partial progress continues instead of terminating.
- Contact: `push_long`, `push_angled`, `push_to_block`, `press_two_buttons`, `open_lid`, `close_lid` (new `Hinge` workcell part with a horizontal lid, hinge joint + handle, physical angle verification).
- Precision: `stack_four`, `place_upright`, `slot_bin`, `fragile_object` (force-limited fragile object using existing force telemetry).
- Negative: `missing_object_in_bin`; `unsupported_action` now uses a simple cube target for real-SAM reliability.
- `open_retrieve_close` grips tray items with the measured surface height passed to `grip_by_sight` and verifies retrieval before closing.
- `push_*` uses a table-clear control move and a midpoint derived from two observed positions before wall contact; long pushes repeat with repositioning and avoid pressing into the wall.
- Teacher long episodes can reach 64 calls.

Benchmark-only scenarios (`bench_*`) are defined separately and never offered to the training
generator. See [benchmark_suite.md](benchmark_suite.md).


### Real-SAM generation and recovery result (27 December 2026)

On `zion-pc` the expanded targeted set produced 622 verified, replay-identical answer sheets
(520 additional demonstrations over the 102-row baseline); 405 have the current
`protocol_compliant` metadata. Real SAM 3.1 verified rows include the new families and scenarios
listed above (for example `open_retrieve_close` 1, `insert_two_close` 1, `stack_four` 1,
`place_upright` 1, `slot_bin` 1, `fragile_object` 1, `sort_by_shape_four` 1, `press_two_buttons` 1,
`push_to_wall` 1, `push_long` 2, `part_open_stiff` 1, `open_lid` 3, `close_lid` 2).
`out_of_reach_edge` and `unsafe_request_edge` were moved away from the camera boundary after
real-SAM failures; their rewritten layouts passed 120/120 negative generation. Two scenarios,
`open_retrieve_close_stiff` and `push_angled`, did not pass real-SAM expert generation on the
tried seeds and are not counted as verified data.

Failure-driven takeover produced five recovery rows from real base-Qwen practice failures
(`missing_object`, `ambiguous_same_bins`, `missing_object_in_bin`, `out_of_reach_edge`,
`place_on_platform`). Replay comparison in takeover now tolerates small perception measurement
jitter between runs while still rejecting real state differences.
