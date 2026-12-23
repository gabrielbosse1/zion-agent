# Interactive LLM POV, Inspection, Autonomous Evaluation & Training Dataset

This document describes the testing/inspection subsystem (`zion_agent.testing`,
wired as `HarnessApp.testing`, UI page **Testing** and the localhost OpenCode
API).  It exists to find and fix failures in the **harness itself**: bad
observations, missing context, misleading tool results, unsafe/incorrect
execution, perception limits and planning/interaction-loop problems.

The subsystem is not a mockup or a separate demo: manual tool calls, manual
agent responses, autonomous evaluations and OpenCode all drive the same
model-facing prompt/tool/observation construction and the same
`ToolRegistry.execute` validation/safety/event pipeline used by production.

---

## 1. Human-in-the-loop: operate as the LLM

Open the desktop UI and select **Testing** in the sidebar (or call the API).

### Session controls
* **Start fresh POV** – starts a new manual session with your objective.
* **Take over current task** – starts a session from the persisted TODO/context
  objective (or the objective you type) with the existing task context in the
  system prompt.  The current execution state is shown in the session pill.
* **Reset interaction** – archives the current conversation into the session's
  `resets` history and starts a fresh interaction (optionally a new objective).
* **Interrupt** – stops the interaction; further submissions are refused.
* **Reset environment (sim only)** – resets the MuJoCo scene via the
  `reset_simulation` tool.  Automatic reset is **refused** for physical/mock
  robots (conservative safety default).

### What you can inspect (no silent summarising)
The **LLM POV** tab shows the actual model-facing representation split into:

* **System prompt (model-facing)** – the complete system prompt including all
  system-level instructions, live robot/capabilities summary and the current
  task context.
* **Conversation (model-facing)** – every message with roles and message
  boundaries preserved.  Widget toggle switches between a readable rendering
  and raw JSON; raw JSON includes full content, assistant `tool_calls`, tool
  `tool_call_id`/`name`, and multimodal image attachments (base64 + metadata).
* **Tools & schemas (model-facing + inspection metadata)** – every registered
  tool's name, description, input schema, available arguments, side effects,
  returns and destructive flag; provider-dialect wire schemas are shown
  separately from the canonical definitions.  Inspection-only metadata is
  labelled as not sent as separate fields.
* **Request / usage (model-facing)** – the provider-dialect request preview
  (no auth headers), provider/model/capabilities, context window, heuristic
  context token estimate (always labelled estimated), and provider-reported
  usage only when the provider returned it (otherwise “Unavailable”).
* **Context state (INSPECTION-ONLY)** – the structured `ContextState` payload,
  version hashes (prompt/tools/config/robot/scene/models) and request/reset
  history.  This section is explicitly not a separate model field; the context
  is rendered into the system prompt.

### Manual interaction
1. Read the context as the LLM would.
2. Enter a normal assistant text response and submit it (final / EOS), or add
   commentary without ending the interaction.
3. Use **Manual Tool Calls** to select any registered tool, inspect its schema,
   edit its exact JSON arguments and execute it through the production
   registry.  Validation errors, safety refusals, unknown tools, malformed
   arguments and timeouts are returned exactly as they would be to the model.
4. Issue **multiple tool calls in one assistant turn** with the multi-call JSON
   editor (a JSON list or `{"tool_calls": [...]}`); the assistant message
   contains all calls and one tool message is appended per call.
5. View the exact raw tool result JSON and summary status, then continue from
   the updated context.
6. End with the final-answer action, interrupt, or reset.

Manual submissions support the configured provider's protocol: structured
`LLMToolCall` objects with tool call ids, tool messages with `tool_call_id`,
provider-normalised tool names (namespaces stripped, case-normalised), and the
same `llm_images` attachment rule (images become a user message after all tool
messages only when the provider declares `capabilities.vision`).

Session histories are stored under `data/testing/sessions/<session_id>.json`
with full raw messages, raw tool calls/results, prompts, tool definitions,
versions, environment snapshot, context payload, usage and reset archive.
`POVSession` is the shared class used by manual, OpenCode and autonomous
evaluation paths.

---

## 2. Multimodal observation inspection

The **Observations / Multimodal** tab (and API endpoints) shows the actual
observation data recorded from model-facing tool results.  It does not
re-capture a live scene and does not invent missing depth/poses.

Available inspection data:
* Original camera images (exact saved file) with camera name and timestamp.
* All observation records in the session timeline grouped by camera.
* Latest model-supplied observation per camera shown simultaneously.
* Stored annotated segmentation overlays saved by `localize_object`.
* Individual segmentation instances: label, score, bounding box, area, centroid,
  spatial info and exact RLE mask metadata; checkboxes toggle which instances are
  composited into the combined overlay on the original image. No standalone
  black-and-white mask image is rendered in the UI or sent to the model; the
  inspection `asset/mask` endpoint also returns a composited preview over the
  original image.
* Bounding boxes, segmentation provider/model/backend metadata and thresholds.
* Depth maps: exact saved `.npy` array, real units (metres), scale/dtype,
  validity statistics (`valid_fraction`, min/max/median), intrinsics, camera
  pose and RGB-alignment metadata.  A derived colour preview is labelled as
  derived.  When a tool returned depth-derived spatial values but no saved
  depth map, the inspector says so explicitly instead of fabricating an image.
* Point-cloud samples deprojected from the saved depth map + intrinsics
  (+ camera pose when available); if intrinsics/pose/depth are missing the API
  returns `available: false` with the reason.
* Surface geometry outputs from `probe_geometry` (normal/tilt/planarity).
* Robot joint positions/velocities, TCP pose, active end-effector/tool geometry
  and IK/collision/trajectory tool outputs are recorded in the session tool
  trace and observation records.

Rendering controls: switch between combined, original, segmentation overlay
and depth preview; toggle masks; zoom with the mouse wheel; pan by dragging;
fit zoom; compare the selected observation with another observation from the
same camera (time comparison); view latest observations from multiple cameras
together.

All derived assets include a `source` label such as `exact stored tool image`
or `derived colour preview of the saved metric depth array`.

---

## 3. Code-as-Policy inspection

Every `execute_python` / `run_script` tool result now includes:
* complete generated source code (`code`),
* `execution_environment` (sandbox mode, allowed imports, exposed tool names,
  forbidden names, timeout, memory limit, worker path),
* `tool_exchanges` (complete intermediate tool calls with arguments, raw
  results, timestamps, script-scoped config snapshot and robot state),
* `script_config_history` (initial/final/per-change effective end-effector
  configuration summaries; temporary settings are still auto-discarded at the
  end of execution),
* `robot_state_before` / `robot_state_after`,
* stdout, return value, error/traceback, timeout flag, duration and
  `ask_model` queries.

The **Code as Policy** tab displays the source and all trace fields.  The same
data is preserved in session exports and training samples.

---

## 4. OpenCode integration (HTTP API)

Start the API either from UI **OpenCode API** or:

```bash
export ZION_AGENT_TESTING_TOKEN="choose-a-secret"   # optional bearer auth
scripts/testing_api.sh --config data/config.yaml --host 127.0.0.1 --port 8770
```

Default bind is `127.0.0.1:8770`.  When the token env var (default
`ZION_AGENT_TESTING_TOKEN`) is set, every request requires
`Authorization: Bearer <token>`.  The API is a thin wrapper around
`HarnessApp.testing`; it never exposes simulator ground truth and cannot issue
direct motor/CAN commands or mutate configuration.

### Endpoints

| Method & path | Purpose |
|---|---|
| `GET /` | Service description and endpoint list |
| `GET /status` | Harness snapshot, simulation generation/scene, safety flags, testing session/scenario counts |
| `GET /simulation` | Read-only non-privileged single simulation/viewer state (`generation`, scene, connected state, cameras, `single_instance`); driving still goes through POV tool calls/reset |
| `GET /tools` | Tool definitions/schemas (optional `?session_id=`) |
| `GET /scenarios` | Registered evaluation scenarios & availability |
| `GET /sessions` | Live + on-disk POV sessions |
| `POST /sessions` | Body `{objective, take_over?}` → create/start manual POV session |
| `GET /sessions/{id}` | Full snapshot split into `model_facing` / `inspection_only` |
| `GET /sessions/{id}/context[?model_only=1]` | Model-facing context (or full snapshot) |
| `GET /sessions/{id}/messages` | Raw messages, system prompts, readable transcript |
| `GET /sessions/{id}/tools` | Session tool schemas |
| `GET /sessions/{id}/observations` | Observation list + camera timeline |
| `GET /sessions/{id}/policies` | Code-as-Policy source + execution traces |
| `GET /sessions/{id}/logs` | Session trace + recent bus events |
| `GET /sessions/{id}/export` | Complete exportable session record |
| `POST /sessions/{id}/response` | `{text}` or `{tool_calls:[...]}` (also `action: interrupt/final`) |
| `POST /sessions/{id}/tool_calls` | Multiple tool calls in one assistant turn |
| `POST /sessions/{id}/tools/execute` | Single manual tool call `{name, arguments}` |
| `POST /sessions/{id}/interrupt` | Interrupt current interaction |
| `POST /sessions/{id}/reset` | Reset interaction `{objective?}` |
| `POST /sessions/{id}/replay` | Transcript or live replay `{execute_tools, reset_environment}` |
| `POST /environment/reset` | Reset MuJoCo scene (simulation only; physical refused) |
| `GET /observations[?session_id=&camera=&tool=&raw=1]` | Observation list |
| `GET /observations/{id}` | Full observation metadata + exact tool result |
| `GET /observations/{id}/asset/{original\|overlay\|depth\|depth_npy\|mask\|combined}` | Asset bytes; `mask?mask=0` and `combined?masks=0,1` are composited over the original image (no standalone B&W mask) |
| `GET /observations/{id}/pointcloud[?max_points=&stride=]` | Deprojected points or explicit unavailable reason |
| `POST /evaluate` | `{scenario_id, max_iterations?, record_episode?}` run one autonomous attempt |
| `POST /evaluate/loop` | `{scenario_id, max_attempts?}` iterative loop (no remote fix handler) |
| `GET /evaluations`, `GET /evaluations/{run_id}` | Evaluation run records |
| `GET /dataset/samples[?confirmation_status=&suitable=]` | Training dataset samples |
| `POST /dataset/samples` | Import a session `{session_id, verification?, classification?, episode_id?}` |
| `GET /dataset/samples/{id}`, `/{id}/reviews` | Sample payload + review history |
| `POST /dataset/samples/{id}/review` | `{reviewer, decision: approve\|reject\|correct\|mark_reviewed, notes?, labels?, corrections?}` |
| `POST /dataset/export` | Export Qwen SFT + excluded + manifests + LeRobot links |
| `GET /logs[?limit=&kind_prefix=&session_id=]` | Recent events + session trace |
| `GET /source?path=...` | Read-only project source/docs/config/test file (credential redaction; path-confined) |
| `GET /source/search?q=...&roots=...` | Read-only source search for harness debugging |

### Example OpenCode workflow

```bash
B=http://127.0.0.1:8770
H="Authorization: Bearer $ZION_AGENT_TESTING_TOKEN"

# 1. Inspect context & tools
SID=$(curl -s -H "$H" -H 'Content-Type: application/json' -X POST $B/sessions \
  -d '{"objective":"Pick up the red cube and verify the grasp"}' | jq -r .session_id)
curl -s -H "$H" "$B/sessions/$SID/context" | jq .model_facing
curl -s -H "$H" "$B/sessions/$SID/tools" | jq '.tools[0:3]'

# 2. Execute a manual tool call through the production registry
curl -s -H "$H" -H 'Content-Type: application/json' -X POST $B/sessions/$SID/tools/execute \
  -d '{"name":"get_image","arguments":{"camera":"overhead","format":"jpeg_base64"}}' | jq .tool_result.ok

# 3. Inspect observation and derived mask/depth assets
curl -s -H "$H" "$B/sessions/$SID/observations" | jq .
curl -s -H "$H" "$B/observations/<obs_id>" | jq .inspection_assets
curl -s -H "$H" "$B/observations/<obs_id>/asset/original" -o /tmp/orig.jpg

# 4. Submit model text or structured tool calls; end interaction
curl -s -H "$H" -H 'Content-Type: application/json' -X POST $B/sessions/$SID/response \
  -d '{"text":"Localise the cube and plan a grasp"}'
curl -s -H "$H" "$B/sessions/$SID/logs" | jq .session_trace
```

OpenCode can also call `POST /evaluate` / `POST /evaluate/loop`, read failure
diagnosis, search/read source under the project root, reset the simulation,
retry, review samples and export the dataset.  It cannot access
`engine.ground_truth_objects()` or other privileged simulator state through
this API.

---

## 5. Autonomous harness evaluation

The harness can instantiate a separate agent using its configured LLM (or an
injected provider in code/tests) to test itself through the same POV interface:

```python
rec = app.testing.evaluate_scenario("grasp_cube", max_iterations=12)
print(rec["classification"], rec["verification"], rec["diagnosis"])
```

or iteratively with explicit authorization for fixes:

```python
summary = app.testing.run_evaluation_loop(
    "grasp_cube",
    max_attempts=2,
    authorize_fix=True,
    fix_handler=my_authorized_fix_handler,  # optional; else proposals recorded only
)
print(summary["comparison"])  # first vs final classification, improved/regressed, fixes
```

The autonomous driver:
1. resets the simulation safely (or refuses automatic physical reset),
2. starts a fresh POV session with the **same system prompt, tool schemas,
   environment snapshot and observations** as production,
3. calls the configured provider, submits responses/tool calls through the
   same `POVSession` -> `ToolRegistry` path, and records the complete
   interaction and tool results,
4. runs an **independent verifier after the attempt** (MuJoCo ground-truth
   object positions and/or robot/trace evidence; a tool `ok` or final claim is
   never proof of success),
5. classifies the outcome explicitly,
6. diagnoses non-success using trace/log evidence, relevant source search and
   post-attempt privileged diagnostics (never shown to the model under test),
7. optionally applies an authorized fix, resets and repeats the same scenario,
   checks guard rails and reports whether performance genuinely improved.

### Evaluation scenarios

Built-in scenarios (`zion_agent.testing.scenarios`):
* `grasp_cube` (pick_place, available): lift red cube, verified by ground truth.
* `grasp_irregular_object` (pick_place, available): elongated yellow cylinder.
* `ik_multi_solution_collision_planning` (pick_place, available): IK,
  collision/planning validation, safe motion and final TCP checks.
* `grasp_slip_recovery` (pick_place, available): grasp + `verify_grasp`, retry
  after unconfirmed/slip; recovery detection labels `successful_with_recovery`.
* `phone_flat_on_table`, `fold_cloth`, `scoop_popcorn_narrow_container`,
  `narrow_opening_arm_motion`: **explicitly unavailable** in the current
  assets — evaluation returns `inconclusive` with an honest reason and
  suggested asset work rather than faking success.

Registering a new scenario is one call (docs/API):

```python
from zion_agent.testing import ScenarioDefinition, register_scenario

def my_verifier(ctx):
    # post-attempt independent evidence; ctx.app, ctx.session_record, ctx.initial_gt/final_gt
    ...
    return {"outcome": "success"|"partial_success"|"failure"|"inconclusive",
            "verified": True, "checks": [...], "metrics": {...}}

register_scenario(ScenarioDefinition(
    id="my_task", name="My task", description="...",
    objective="Exact objective shown to the LLM under test",
    scene="pick_place", criteria=[{"id": "c1", "description": "..."}],
    verifier=my_verifier,
))
```

### Classifications & verification labels
`success`, `successful_with_recovery`, `partial_success`, `failure`,
`inconclusive`, `safety_refusal`, `infrastructure_failure`.
Safety blocks/refusals and provider/robot infrastructure failures are distinct
from task failure.  `verified` is true only when independent evidence was
evaluated.  Ground truth used by verifiers is confined to evaluation/scoring
and never enters task-time model-facing context.

### Failure diagnosis & fix guard rails
`FailureDiagnoser` reports findings (perception/observation/context/
tool_design/planning/execution/safety/recovery/infrastructure/unknown),
suggested fixes, read-only source investigation hits and post-attempt logs.
`IterativeEvaluationLoop` rejects a fix (and stops) if:
* the scenario definition/criteria or verifier fingerprint changed,
* evaluator/scenario source files or `tests/` were modified,
* safety config was weakened (collision checking disabled, lower table safety
  height/margin, increased joint/velocity/acceleration limits, etc.).

Rejected fixes are recorded with violations and never credited as improvement.
Without `authorize_fix=True` and a fix handler, only proposals are recorded.

---

## 6. Successful-attempt training dataset

`app.testing.dataset` (`TrainingDataset`, SQLite `data/training_dataset.db`)
stores complete trajectories and media references for fine-tuning (e.g. Qwen
3.5 0.8B) while preserving failures separately.

### Labels
* `confirmation_status`: `confirmed_successful`, `successful_with_recovery`,
  `partially_successful`, `failed`, `unsafe`, `inconclusive`.
* `quality_labels`: e.g. `unreviewed`, `verified_success`, `recovered`,
  `failure_preserved`, `unsafe`, `contains_code_policy`, `multimodal`,
  `human_reviewed`, `suitable_for_training`, `excluded_from_training`.
* `review_status`: `unreviewed`, `approved`, `rejected`, `corrected`,
  `reviewed`.
* `suitable_for_training` defaults **False** for every new sample, including
  confirmed successes.  An explicit human review (`approve`) is required.
  Approval of failed/unsafe/unverified samples is rejected
  (`invalid_review`).  Review history (reviewer, decision, notes, previous/next
  state) is append-only.

CLI/API/UI: select a sample in **Evaluation & Dataset**, enter a reviewer and
approve/reject; `POST /dataset/samples/{id}/review`; or
`app.testing.dataset.review(...)`.

### Stored trajectory fields
System prompt + prompt/tool/config/model version hashes, objective and
scenario metadata, exact model-facing messages (roles/tool calls/tool results),
tools/schemas, media manifest (paths, existence, sizes, content hashes;
reference-only — media files are not duplicated), segmentation/depth metadata,
tool call trace with exact result data, Code-as-Policy source/execution
environment/intermediate exchanges/config history/robot states/errors,
outcome + independent verification, diagnosis, timestamps/IDs/episode link.

### Exports
`app.testing.export_dataset()` / `POST /dataset/export` / UI button:

```
data/testing/exports/dataset_<ts>/
  qwen_sft.jsonl            # approved verified-success trajectories only
  qwen_sft_info.json
  excluded.jsonl            # metadata/labels of everything else (preserved)
  lerobot_compat.json       # sample -> episode links + separate-conversation notes
  lerobot/meta/info.json    # when linked episodes + recorder exist, LeRobot-style export
  manifest.json             # counts by confirmation/review + sample index
```

`qwen_sft.jsonl` rows contain:
```json
{
  "id": "trn_...",
  "messages": [
    {"role": "user", "content": "Objective: ..."},
    {"role": "assistant", "content": "...", "tool_calls": [
      {"id": "c1", "type": "function", "function": {"name": "...", "arguments": "{...}"}}
    ]},
    {"role": "tool", "tool_call_id": "c1", "name": "...", "content": "{...}"},
    {"role": "assistant", "content": "..."}
  ],
  "tools": [{"type": "function", "function": {"name": "...", "description": "...", "parameters": {...}}}],
  "images": [{"message_index": 4, "path": "data/observations/...", "media_type": "image/jpeg", "kind": "..."}],
  "metadata": {"objective": "...", "versions": {...}, "verification": {...}, "confirmation_status": "...", "reviewer": "..."}
}
```

Notes:
* The dataset preserves the conversation/tool sequence; a LeRobot action
  dataset alone is not sufficient for LLM tool-use fine-tuning.  When frames
  were recorded in a linked episode, the existing LeRobot-v2-style recorder
  export can be produced alongside the separate conversational rows.
* Image/depth data stay referenced by original paths/timestamps; no copies are
  made by the training dataset.
* LeRobot loader validation is still pending (see `docs/limitations.md`).

---

## 7. Security, safety and isolation boundaries

* Manual/OpenCode tool calls use `ToolRegistry.execute` -> identical schema
  validation, e-stops, workspace/table safety, collision checks, velocity/joint
  limits, script-scoped configuration isolation and event logging as model
  calls.  No API or UI path issues raw motor/CAN commands.
* Ground-truth simulator APIs (`ground_truth_objects`, `render_segmentation`,
  `body_position`, `project_point`) are never used by POV/tool code or by API
  endpoints.  Evaluators use them only post-attempt for scoring/diagnosis.
* Physical robot resets are not automatic; physical tool calls remain subject
  to existing adapter safety limits.  The API binds localhost and supports
  bearer-token auth; source inspection is read-only, path-confined and redacts
  credential values.  Config mutation is not exposed through the API.
* POV sessions have isolated ids, histories, observation records, tool call
  records and script-scoped end-effector configuration contexts.  Mutating tool
  execution across testing sessions is serialized by a shared lock.  Robot and
  scene state are intentionally live shared harness state; reset between runs.
  Testing provider calls temporarily preserve/restore the production LLM
  provider and manager usage counters.
* Each testing event uses bounded payloads (`testing.observation` carries
  only ids/paths; full data stays in the session/observation record).  Provider
  credentials are never logged or included in snapshots/requests.

---

## 8. Testing status (honest)

New automated tests (`tests/test_pov_session.py`,
`tests/test_observation_inspector.py`, `tests/test_opencode_api.py`,
`tests/test_autonomous_evaluation.py`, `tests/test_training_dataset.py`,
`tests/test_testing_ui.py`) cover: exact prompt/tool parity, manual/multiple
tool calls & validation errors, multimodal image attachments, observation
assets/mask compositing/depth honesty/point clouds, Code-as-Policy traces &
timeout metadata, HTTP API auth/routes/assets/source confinement/evaluation/
dataset review, autonomous execution with mock providers, independent
verification, classification categories, no task-time ground-truth leakage,
failure diagnosis, iterative fix application and rejection of criteria/safety
tampering, dataset labels/review/export/Qwen format/media linking/LeRobot
links, and offscreen UI interactions.

Not yet tested in this environment: a real external LLM driving the POV UI
(providers are tested with mock HTTP/scripted providers), physical robot
safety boundaries beyond existing adapter tests, unavailable asset scenarios
(phone/cloth/popcorn/narrow opening — reported inconclusive), real human
manual click-through on a display (UI tests are offscreen), and LeRobot loader
compatibility of exports.


---

## Attempt videos & diagnostic bundles

`HarnessApp.testing.start_attempt_recording(task_id, attempt=None, session_id=None,
objective=None, fps=None, mode="Idle", mode_lock=False)` (or **Record video** on
the Operate screen) starts `testing/attempt_recorder.py`. The video shows the scene from outside, up to
three robot cameras and, below them, the task, the last steps, the agent's words and the checked result
(`testing/hud.py`). The text never covers a picture. Without a simulation the first camera is the main
picture. The last picture stays for two seconds with the result; "Not checked yet" means that no verifier
decided before the recording stopped. `recording.video_width`, `video_fps` and `video_cameras` set the
size, the pace and the cameras. When drawing is slow the recorder leaves at least half of the time to the
robot, and repeats pictures so that the video keeps its pace.
`stop_attempt_recording(...)` writes `data/testing/attempts/<task_id>/attempt_NN/`:
`attempt.mp4`, `meta.json`, `initial/final_state.json`, `context.json`,
`system_prompt.txt`, `tools.json`, `tool_calls.json`, copied
observations/assets, `perception/calls.json` metadata (masks stay compact RLE; no standalone B&W mask PNGs), `scripts/` +
execution records, logs, `verification.json`, `diagnosis.json` and
`privileged_post_attempt.json` (post-attempt only; never sent to the model).
OpenCode HTTP API adds `GET /attempts`, `POST /attempts/start`,
`POST /attempts/stop`.
