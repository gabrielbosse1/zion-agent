"""Record scripted trajectories or admit public turns from a model demonstration.

Both paths use the production ``HarnessApp -> POVSession -> ToolRegistry`` path
and require deterministic, independently verified replays. Scripted recordings
are minimised by remove-and-replay; model demonstrations keep the public turns.
Reuse existing trajectories unless their replay fails (see
:mod:`zion_agent.training.trajectories`).
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from ..perception.base import SegmentationProvider
from ..sim2real import audit_payload
from .dataset_v2 import (
    MOTION_TOOLS,
    AttemptResult,
    TaskRunner,
    _initial_goal_pose,
    canonical_signature,
    evidence_ok,
    image_hashes,
    minimize_trajectory,
    replay_turns,
    seeds_for_task,
    verify_attempt,
)
from .qwen35_chat import default_full_tools
from .tasks_v2 import TASKS_V2
from .trajectories import TRAJECTORY_SCHEMA, current_fingerprints, digest


class RecordingError(Exception):
    """No verified, deterministic trajectory could be recorded."""


@contextmanager
def task_runner(task_id: str, work_dir: str | Path, *, sam: SegmentationProvider | None = None) -> Iterator[TaskRunner]:
    """Run one task scene in a private data directory and always shut it down.

    Without ``sam`` detections come from the colour segmenter, which is only good for
    tests: anything recorded or rebuilt for training must pass a SAM 3.1 provider.
    """
    if task_id not in TASKS_V2:
        raise KeyError(f"Unknown task {task_id!r}")
    with scene_runner(task_id, work_dir, sam=sam, task=TASKS_V2[task_id]) as runner:
        yield runner


@contextmanager
def scene_runner(
    scene: str, work_dir: str | Path, *, sam: SegmentationProvider | None = None, task: dict[str, Any] | None = None
) -> Iterator[TaskRunner]:
    """The same for any registered scene. Without ``task`` the caller sets ``runner.task`` itself."""
    from ..app import HarnessApp
    from ..config import AppConfig

    data_dir = Path(work_dir) / scene
    data_dir.mkdir(parents=True, exist_ok=True)
    cfg = AppConfig()
    cfg.robot = f"sim://rebot_b601_rs/{scene}"
    cfg.storage.data_dir = str(data_dir)
    cfg.storage.config_file = str(data_dir / "config.yaml")
    cfg.perception.provider = "fallback"
    cfg.vla.backend = "none"
    cfg.sim.render_width, cfg.sim.render_height = 320, 240
    app = HarnessApp(cfg)
    app.start()
    try:
        if app.engine is None or app.robot_system is None:
            # start() swallows robot failures so the UI can open anyway; a batch run
            # must surface the real error here instead of dying later with an
            # AttributeError on None (observed as "'NoneType' has no attribute 'arm_names'").
            detail = getattr(app, "robot_error", None) or "no engine/robot system"
            frames = [ln.strip() for ln in str(getattr(app, "robot_error_traceback", "")).splitlines() if ln.strip()]
            if frames:
                detail += " [" + " | ".join(frames[-3:])[-320:] + "]"
            raise RuntimeError(f"simulation did not start for scene {scene!r}: {detail}")
        if sam is not None:
            app.perception.use_provider(sam)
        yield TaskRunner(app, scene, task or {}, data_dir)
    finally:
        app.shutdown()


def _plans(task: dict[str, Any], limit: int) -> list[dict[str, Any]]:
    combos = itertools.product(
        task.get("phrase_cameras") or task["cameras"], task["pitch_candidates"], task["yaw_candidates"]
    )
    return [{"camera": c, "pitch": float(p), "yaw": float(y)} for c, p, y in itertools.islice(combos, limit)]


def strip_turns(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep only what a replay needs: plan text, tool names and arguments."""
    return [
        {"text": t.get("text", ""), "calls": [{"name": c["name"], "arguments": c["arguments"]} for c in t["calls"]]}
        for t in turns
        if t.get("calls")
    ]


def _select_calls(turns: list[dict[str, Any]], keep: Callable[[int, str], bool]) -> list[dict[str, Any]]:
    index, out = 0, []
    for turn in turns:
        calls = []
        for call in turn["calls"]:
            if keep(index, call["name"]):
                calls.append(call)
            index += 1
        if calls:
            out.append({"text": turn["text"], "calls": calls})
    return out


def incomplete_variants(turns: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Executions that must not verify: looking without acting, and stopping half way."""
    names = [c["name"] for t in turns for c in t["calls"]]
    motions = [i for i, n in enumerate(names) if n in MOTION_TOOLS]
    middle = motions[len(motions) // 2]
    return {
        "observation_only": _select_calls(turns, lambda i, n: n not in MOTION_TOOLS),
        "stopped_half_way": _select_calls(turns, lambda i, n: i < middle),
    }


def check_incomplete_rejected(runner: TaskRunner, turns: list[dict[str, Any]], seeds: dict[str, Any]) -> list[str]:
    """Replay each incomplete variant and require the independent verifier to reject it."""
    variants = incomplete_variants(turns)
    for name, variant in variants.items():
        if replay_turns(runner, variant, seeds).success:
            raise RecordingError(f"{runner.task_id}: verifier accepted an incomplete execution ({name})")
    return sorted(variants)


def check_undone_rejected(runner: TaskRunner, attempt: AttemptResult, seeds: dict[str, Any]) -> list[str]:
    """Undo the result of a successful attempt and require the verifier to reject it.

    The transcript still shows a perfect run, so only a verifier that reads the final
    physical state can tell. Tasks that end where they began (``ends_at_start``) are exempt.
    """
    if runner.task.get("ends_at_start"):
        return []
    runner.reset_and_seed(seeds)
    init_pose = _initial_goal_pose(runner.app, runner.task)
    if verify_attempt(runner.app, runner.task, attempt, init_pose)["outcome"] == "success":
        raise RecordingError(f"{runner.task_id}: verifier accepted a scene where the result was undone")
    return ["result_undone"]


def _trajectory_record(
    runner: TaskRunner,
    replay: AttemptResult,
    turns: list[dict[str, Any]],
    rejected: list[str],
    *,
    trajectory_id: str,
    source: str,
    final_text: str,
    provenance: dict[str, Any],
) -> dict[str, Any]:
    verification = replay.privileged["verification"]
    used = {c["name"] for t in turns for c in t["calls"]}
    return {
        "schema": TRAJECTORY_SCHEMA,
        "trajectory_id": trajectory_id,
        "task_id": runner.task_id,
        "objective": runner.task["objective"],
        "source": source,
        "label": "one_shot",
        "seeds": replay.seeds,
        "turns": turns,
        "final_text": final_text,
        "verification": {
            "outcome": verification["outcome"],
            "checks": [c["id"] for c in verification["checks"]],
            "metrics": verification["metrics"],
            "rejected_variants": rejected,
        },
        "provenance": {
            "scene": runner.task_id,
            "robot": "rebot_b601_rs",
            "timestep_s": float(runner.app.engine.model.opt.timestep),
            "fingerprints": current_fingerprints(runner.app, runner.task, runner.tool_definitions(), used),
            **provenance,
        },
    }


def admit_model_demonstration(
    task_id: str,
    turns: list[dict[str, Any]],
    seeds: dict[str, int],
    work_dir: str | Path,
    sam: SegmentationProvider,
    *,
    model: str,
    final_text: str,
) -> dict[str, Any]:
    """Return a trajectory only after independently replaying a model demonstration.

    The caller supplies the public assistant tool-call turns (``text`` and ``calls``),
    final answer, model identifier and exact seeds from a live POV run of this task.
    Pass the same SAM 3.1 provider used for that run; this function does not run an
    LLM, select a segmentation model, or save a trajectory. Supplied tool results
    and model claims are not evidence of success. No failed calls or hidden tool
    arguments are admitted, and no turns are minimised or substituted.
    """
    from .reconstruct import ReconstructionError, check_perception

    task = TASKS_V2[task_id]
    if task.get("held_out"):
        raise RecordingError(f"{task_id}: this layout is held out for evaluation")
    expected = seeds_for_task({"task_id": task_id, **task})
    if (
        seeds.keys() != expected.keys()
        or any(type(seed) is not int or seed < 0 for seed in seeds.values())
        or any(seeds[key] != value for key, value in expected.items() if key != "exploration_seed")
    ):
        raise RecordingError(f"{task_id}: supply the exact task seeds used for the live demonstration")
    if not model.strip() or not final_text.strip():
        raise RecordingError(f"{task_id}: supply the model identifier and its public final answer")

    offered = {
        t["function"]["name"]: set(t["function"]["parameters"].get("properties", {})) for t in default_full_tools()
    }
    for turn in turns:
        if not isinstance(turn.get("text", ""), str) or not isinstance(turn.get("calls"), list) or not turn["calls"]:
            raise RecordingError(f"{task_id}: expected public assistant tool-call turns")
        for call in turn["calls"]:
            if call.get("name") not in offered or not isinstance(call.get("arguments"), dict) or "refused" in call:
                raise RecordingError(f"{task_id}: expected a public tool call of the deployed registry with arguments")
            unlisted = set(call["arguments"]) - offered[call["name"]]
            if unlisted:
                raise RecordingError(
                    f"{task_id}: {call['name']} passes arguments the deployed schema does not list: {sorted(unlisted)}"
                )
    turns = strip_turns(turns)
    try:
        public = json.dumps([turns, final_text], allow_nan=False)
    except (ValueError, TypeError) as exc:
        raise RecordingError(f"{task_id}: demonstration must contain JSON tool arguments") from exc
    target = str(task.get("target_body") or "")
    if (
        audit_payload([turns, final_text])
        or any(path in public for path in ("/home/", "/tmp/", "/var/folders/"))
        or (target and target not in task["objective"] and target in public)
    ):
        raise RecordingError(f"{task_id}: demonstration contains non-public information")
    ok, reason = evidence_ok([c for t in turns for c in t["calls"]])
    if not ok:
        raise RecordingError(f"{task_id}: demonstration lacks required evidence: {reason}")

    if sam is None:
        raise RecordingError(f"{task_id}: SAM 3.1 is required")
    with task_runner(task_id, work_dir, sam=sam) as runner:
        status = runner.app.perception.status()
        if not status["is_sam31"] or not status["available"]:
            raise RecordingError(f"{task_id}: available SAM 3.1 is required, got {status['name']}")

        def verified_replay() -> AttemptResult:
            attempt = replay_turns(runner, turns, seeds, final_text=final_text)
            verification = attempt.privileged.get("verification", {})
            if not (
                attempt.success
                and verification.get("verified")
                and verification.get("independent")
                and verification.get("outcome") == "success"
            ):
                raise RecordingError(f"{task_id}: model demonstration replay rejected: {attempt.failure_reason}")
            return attempt

        first = verified_replay()
        try:
            check_perception(first, None)
        except ReconstructionError as exc:
            raise RecordingError(f"{task_id}: {exc}") from exc
        signature, images = canonical_signature(first), image_hashes(first)
        repeat = verified_replay()
        if not images or not all(images) or image_hashes(repeat) != images or canonical_signature(repeat) != signature:
            raise RecordingError(f"{task_id}: model demonstration replay messages or images were not identical")
        rejected = check_undone_rejected(runner, repeat, seeds)
        rejected += check_incomplete_rejected(runner, turns, seeds)
        key = digest([model, seeds, turns, final_text])
        return _trajectory_record(
            runner,
            repeat,
            turns,
            rejected,
            trajectory_id=f"{task_id}__model_demonstration_{key}",
            source="model_demonstration",
            final_text=final_text,
            provenance={"model": model, "replay_signature": signature, "image_sha256": images},
        )


def record_trajectory(
    task_id: str, work_dir: str | Path, sam: SegmentationProvider, *, max_attempts: int = 6
) -> dict[str, Any]:
    """Return a verified, minimised and replay-checked trajectory record.

    The expert acts on SAM 3.1 detections, so the coordinates in its later calls come
    from the same observations the trained model will see.

    Raises:
        RecordingError: every attempt failed, SAM 3.1 found nothing for a phrase, or the result was not
            reproducible.
    """
    from .reconstruct import ReconstructionError, check_perception

    if TASKS_V2[task_id].get("held_out"):
        raise RecordingError(f"{task_id}: this layout is held out for evaluation")
    with task_runner(task_id, work_dir, sam=sam) as runner:
        failures = []
        for index, plan in enumerate(_plans(runner.task, max_attempts)):
            attempt = runner.run_attempt(plan, seeds_for_task(runner.task, index), attempt_index=index)
            print(f"[{task_id}] attempt {index}: {'ok' if attempt.success else attempt.failure_reason}", flush=True)
            if attempt.success:
                break
            measured = (attempt.privileged.get("verification") or {}).get("metrics")
            evidence = {k: v for k, v in attempt.privileged.items() if k.endswith("_evidence")}
            print(json.dumps({"measured": measured, **evidence}, default=str), flush=True)
            failures.append(attempt.failure_reason)
        else:
            raise RecordingError(f"{task_id}: all attempts failed: {failures}")
        try:
            check_perception(attempt, None)
        except ReconstructionError as exc:
            raise RecordingError(f"{task_id}: {exc}") from exc
        final, stats = minimize_trajectory(runner, attempt, attempt.seeds, log=[])
        turns = strip_turns(final.turns)
        ok, reason = evidence_ok([c for t in turns for c in t["calls"]])
        if not final.success or not ok:
            raise RecordingError(f"{task_id}: minimised trajectory rejected: {final.failure_reason or reason}")
        replay = replay_turns(runner, turns, attempt.seeds)
        if not (
            replay.success
            and canonical_signature(final) == canonical_signature(replay)
            and image_hashes(final) == image_hashes(replay)
        ):
            raise RecordingError(f"{task_id}: replay was not identical to the recorded run")
        rejected = check_undone_rejected(runner, replay, attempt.seeds)
        rejected += check_incomplete_rejected(runner, turns, attempt.seeds)
        print(f"[{task_id}] {stats['calls_before']} -> {stats['calls_after']} calls", flush=True)
        return _trajectory_record(
            runner,
            replay,
            turns,
            rejected,
            trajectory_id=f"{task_id}__scripted_expert",
            source="scripted_expert",
            final_text=replay.final_text,
            provenance={"failed_attempts_before_success": len(failures)},
        )
