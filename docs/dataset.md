# Dataset Collection, Recording and Export

## What is recorded

An **episode** is one recorded execution (started from the Data view or
`HarnessApp.start_recording(objective)`). Everything is stored under `data/`:

| Data | Storage | Notes |
|---|---|---|
| Episode metadata | `dataset.db` table `episodes` (id, objective, started/ended, status, robot_id, metadata, verification, tags) | status: `recording`, `completed`, `failed`, `truncated` (app closed / new episode / crash); failed and timed-out runs are kept |
| Structured events | `dataset.db` table `episode_events` (ts, kind, source, JSON data) | every bus event while recording: `tool.call`/`tool.result` (tool, arguments, origin, ok, duration, error, bounded data summary), `robot.command` (targets, reached), `perception.request/result` (provider, model_id, prompts, instance counts, latency, overlay path), `vla.started/finished/failed/timed_out/cancelled` (+ `verification_required`), `todo.*` transitions, `python.executed` (code excerpt, ok, tool calls, stdout excerpt), `error`s |
| RGB frames | `data/episodes/<episode_id>/frames/<camera>_<nnnnn>_rgb.jpg` + row in `frames` | JPEG quality configurable (default 85); initial overhead (and wrist) observation is stored automatically at episode start |
| Depth maps | `..._depth.npy` (float16, metres) + row in `frames` | only when depth recording is enabled (`recording.record_depth` or a depth-enabled capture; default OFF in lightweight mode, ON in normal/remote presets) |
| Robot state | JSON in `frames.robot_state` | joint positions/velocities, gripper, TCP pose at the frame timestamp |
| Frame metadata | JSON in `frames.meta` | frame id, intrinsics, camera pose, source of the capture (`get_image`, `get_depth_map`, `localize_object`, `record_observation`, ...) |

Captures that land in the episode: every `get_image`, `get_depth_map`,
`localize_object` (source frame) and `HarnessApp.segment` while recording, the automatic
initial observation, and the Data/Environment "Capture to dataset" button. UI live-preview
frames are **not** recorded. Frames are streamed to disk and never kept in RAM; the in-memory
event buffer flushes every 25 events / 1 s.

## Derived training datasets

`HarnessApp.export_dataset()` / Data view **Export all** writes to
`data/exports/export_<timestamp>/`:

| Folder | Content |
|---|---|
| `lerobot/` | LeRobot-v2-style dataset: `meta/info.json`, `meta/tasks.jsonl`, `meta/episodes.jsonl`, `data/chunk-000/episode_XXXXXX.jsonl` (+ `.parquet` when `pyarrow` is installed), rows with `observation.state` (7 joints), `action` (next commanded targets if any, else state hold), `timestamp`, `frame_index`, `episode_index`, `index`, `task_index`, `camera`, `rgb_path`, `depth_path`, `done` |
| `vla_demonstrations/vla_demonstrations.jsonl` | per-frame `observation.state`, `action` + `action_source` (`next_command` / `state_hold`), image/depth paths, objective, outcome (status) |
| `tool_use/tool_use.jsonl` | tool call/result pairs incl. failures: episode, objective, tool, arguments, origin, result summary, ok, error |
| `planning/planning.jsonl` | objective, episode status, verification and all TODO transitions (add/start/complete/fail/reopen/…) |
| `verification/verification.jsonl` | episode verification plus VLA lifecycle events (so "finished but unverified" can be learned/evaluated) |
| `failures/failures.jsonl` | failed tool results, failed/timed-out/cancelled VLA executions, failed Python runs, error events |
| `manifest.json` | file list and counts |

Guaranteed-success **conversational/tool-use training data** from reviewed LLM-POV and
autonomous evaluation attempts is provided by the separate `zion_agent.testing.TrainingDataset`
(`data/training_dataset.db`): complete model-facing trajectories, Code-as-Policy source/traces,
verification evidence, linked (not duplicated) media paths, explicit confirmation/review labels,
Qwen-style SFT JSONL, excluded-failure records and LeRobot-compatible episode links. See
[testing_pov.md](testing_pov.md) §6 for schema and review rules. LeRobot loader compatibility
of the linked action export remains unvalidated.

### LeRobot compatibility — honest status

The `lerobot/` folder follows the v2 layout (`meta/info.json`, `tasks.jsonl`,
`episodes.jsonl`, chunked episode data, `codebase_version: v2.1-style-export`) and uses the
feature names LeRobot expects for state/action. It is **not** a native LeRobot dataset:

* camera frames are referenced JPEG files instead of MP4-encoded `observation.images.*`
  videos,
* `pyarrow` is optional here, so without it the rows are JSONL only (no Parquet),
* the export has **not** been loaded with `lerobot.datasets.LeRobotDataset` — that validation
  is still pending,
* `codebase_version` is intentionally marked as a style export, and `README_EXPORT.md` in the
  export folder repeats this.

To convert for LeRobot training later: read the JSONL/Parquet rows, encode frames into the
required video streams, compute `dataset_stats` (mean/std/min/max for state/action) and write
a proper `meta/info.json`/`episodes.jsonl` (or build a LeRobot dataset programmatically and
add frames with `add_frame`).

## Storage and privacy notes

* Raw observations (`data/observations/`) and overlays from `localize_object` / `get_image`
  / `get_depth_map` are also kept outside episodes (bounded by disk; safe to delete).
* `data/zion_agent.db` (events), `data/tasks.db` (TODO + context state) and `data/dataset.db`
  use SQLite WAL mode. They survive restarts; the event log is the durable execution trace.
* Nothing is uploaded anywhere.
