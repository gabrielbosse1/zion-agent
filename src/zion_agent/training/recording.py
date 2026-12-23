"""Record new trajectories with the scripted observation-driven experts (no LLM).

Each task is attempted through the production ``HarnessApp -> POVSession -> ToolRegistry``
path. A verified success is minimised by remove-and-replay, replayed once more from a
clean reset to prove determinism, and only then returned as a trajectory record.
Use this when a trajectory is missing or its replay fails; otherwise reuse the
committed file (see :mod:`zion_agent.training.trajectories`).
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from ..perception.base import SegmentationProvider
from .dataset_v2 import (
    MOTION_TOOLS,
    AttemptResult,
    TaskRunner,
    _body_pose,
    canonical_signature,
    evidence_ok,
    image_hashes,
    minimize_trajectory,
    replay_turns,
    seeds_for_task,
    verify_attempt,
)
from .tasks_v2 import TASKS_V2
from .trajectories import TRAJECTORY_SCHEMA, current_fingerprints


class RecordingError(Exception):
    """No verified, deterministic trajectory could be recorded."""


@contextmanager
def task_runner(task_id: str, work_dir: str | Path, *, sam: SegmentationProvider | None = None) -> Iterator[TaskRunner]:
    """Run one task scene in a private data directory and always shut it down.

    Without ``sam`` detections come from the colour segmenter, which is only good for
    tests: anything recorded or rebuilt for training must pass a SAM 3.1 provider.
    """
    from ..app import HarnessApp
    from ..config import AppConfig

    if task_id not in TASKS_V2:
        raise KeyError(f"Unknown task {task_id!r}")
    data_dir = Path(work_dir) / task_id
    data_dir.mkdir(parents=True, exist_ok=True)
    cfg = AppConfig()
    cfg.robot = f"sim://rebot_b601_rs/{task_id}"
    cfg.storage.data_dir = str(data_dir)
    cfg.storage.config_file = str(data_dir / "config.yaml")
    cfg.perception.provider = "fallback"
    cfg.vla.backend = "none"
    cfg.sim.render_width, cfg.sim.render_height = 320, 240
    app = HarnessApp(cfg)
    app.start()
    try:
        if sam is not None:
            app.perception.use_provider(sam)
        yield TaskRunner(app, task_id, TASKS_V2[task_id], data_dir)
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
    init_pose = _body_pose(runner.app, str(runner.task.get("target_body") or ""))
    if verify_attempt(runner.app, runner.task, attempt, init_pose)["outcome"] == "success":
        raise RecordingError(f"{runner.task_id}: verifier accepted a scene where the result was undone")
    return ["result_undone"]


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
        tools = runner.tool_definitions()
        used = {c["name"] for t in turns for c in t["calls"]}
        verification = replay.privileged["verification"]
        print(f"[{task_id}] {stats['calls_before']} -> {stats['calls_after']} calls", flush=True)
        return {
            "schema": TRAJECTORY_SCHEMA,
            "trajectory_id": f"{task_id}__scripted_expert",
            "task_id": task_id,
            "objective": runner.task["objective"],
            "source": "scripted_expert",
            "label": "one_shot",
            "seeds": attempt.seeds,
            "turns": turns,
            "final_text": replay.final_text,
            "verification": {
                "outcome": verification["outcome"],
                "checks": [c["id"] for c in verification["checks"]],
                "metrics": verification["metrics"],
                "rejected_variants": rejected,
            },
            "provenance": {
                "scene": task_id,
                "robot": "rebot_b601_rs",
                "timestep_s": float(runner.app.engine.model.opt.timestep),
                "failed_attempts_before_success": len(failures),
                "fingerprints": current_fingerprints(runner.app, runner.task, tools, used),
            },
        }
