"""Rebuild training samples from the version-controlled tool calls.

For every trajectory: reset the task scene, replay the recorded calls through the
production tools, let SAM 3.1 segment the freshly rendered frames, check the final
physical state with the independent verifier, and write one training row per success.

Generated rows and images go to a runtime directory that Git ignores. One directory per
task ("part") carries its own provenance, so an unrelated change rebuilds nothing.
"""

from __future__ import annotations

import copy
import hashlib
import json
import shutil
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np

from ..perception.base import SegmentationProvider, SegmentationResponse
from ..perception.sam31 import Sam31LocalProvider
from . import trajectories as store
from .dataset_v2 import (
    AttemptResult,
    canonical_signature,
    image_hashes,
    replay_turns,
    seeds_for_task,
)
from .exporter_v2 import export_dataset_v2
from .recording import check_incomplete_rejected, check_undone_rejected, task_runner

MAX_CACHED_ANSWERS = 256  # a long GRPO run never repeats most frames
PART_SCHEMA = "zion_agent.dataset_part.v1"
# A detection counts as "on target" when it lies within this distance of the target's geometry.
TARGET_TOLERANCE_M = 0.02


class ReconstructionError(Exception):
    """A trajectory did not reproduce a verified, aligned sample."""


class SharedSam(Sam31LocalProvider):
    """One loaded SAM 3.1 model reused across task scenes; ``release`` frees it.

    Identical requests (same pixels, phrases and thresholds) are answered from memory:
    replaying a deterministic trajectory many times costs one inference per distinct frame.
    """

    def __init__(self, model_dir: str | Path, **kwargs: Any):
        super().__init__(str(model_dir), **kwargs)
        self._answers: dict[str, SegmentationResponse] = {}

    def segment(self, image_rgb: np.ndarray, prompts: list[str], **options: Any) -> SegmentationResponse:
        """Segment one image, reusing the answer to an identical earlier request."""
        settings = {k: v for k, v in options.items() if k != "timeout_s"}
        image = np.ascontiguousarray(image_rgb)
        key = hashlib.sha256(
            image.tobytes() + repr((image.shape, prompts, sorted(settings.items()))).encode()
        ).hexdigest()
        if key not in self._answers:
            self._answers[key] = super().segment(image_rgb, prompts, **options)
            if len(self._answers) > MAX_CACHED_ANSWERS:
                self._answers.pop(next(iter(self._answers)))
        return copy.deepcopy(self._answers[key])

    def unload(self) -> None:
        """Ignore per-scene shutdowns; the owner calls :meth:`release`."""

    def release(self) -> None:
        """Free the model."""
        super().unload()


def distance_to_body(model: Any, data: Any, body: str, point: Any) -> float:
    """Distance from a world point to the nearest bounding box of a body's geometry.

    Evaluation only: used to score a detection, never passed to the model.
    """
    import mujoco

    root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)
    if root < 0:
        raise ReconstructionError(f"scene has no body {body!r}")
    best = float("inf")
    for geom in range(model.ngeom):
        owner = int(model.geom_bodyid[geom])
        while owner not in (0, root):
            owner = int(model.body_parentid[owner])
        if owner != root:
            continue
        rotation = np.asarray(data.geom_xmat[geom]).reshape(3, 3)
        local = rotation.T @ (np.asarray(point, dtype=float) - data.geom_xpos[geom])
        center, half = model.geom_aabb[geom][:3], model.geom_aabb[geom][3:]
        best = min(best, float(np.linalg.norm(np.maximum(np.abs(local - center) - half, 0.0))))
    return best


def _tool_results(attempt: AttemptResult) -> list[tuple[str, dict[str, Any]]]:
    results = []
    for message in attempt.session_record.get("messages") or []:
        if message.get("role") == "tool":
            payload = json.loads(message.get("content") or "{}")
            if message.get("tool_call_id") not in attempt.refused_ids:
                results.append((str(message.get("name")), payload.get("data") or {}))
    return results


def check_perception(attempt: AttemptResult, distance: Callable[[Any], float] | None) -> dict[str, Any]:
    """Require a detection for every request and one on the task's target.

    ``distance`` maps a world point to its distance from the target before anything moved.
    """
    calls = [data for name, data in _tool_results(attempt) if name == "localize_object"]
    if not calls:
        raise ReconstructionError("trajectory never localises an object")
    empty = [data.get("prompts") for data in calls if not data.get("instances")]
    if empty:
        raise ReconstructionError(f"no instance found for prompts {empty}")
    points = [
        i["spatial"]["centroid_world_m"]
        for i in calls[0]["instances"]
        if (i.get("spatial") or {}).get("centroid_world_m")
    ]
    if not points:
        raise ReconstructionError("detections carry no world position")
    nearest = min(distance(p) for p in points) if distance else None
    if nearest is not None and nearest > TARGET_TOLERANCE_M:
        raise ReconstructionError(f"closest detection is {nearest:.3f} m from the target")
    return {
        "requests": len(calls),
        "instances": [len(d["instances"]) for d in calls],
        "target_distance_m": None if nearest is None else round(nearest, 4),
        "grounding": grounding(attempt.session_record.get("messages") or []),
    }


def grounding(messages: list[dict[str, Any]], radius_m: float = 0.08) -> dict[str, Any]:
    """Count the Cartesian targets that lie near a position the model had already been shown.

    A target far from everything it was shown can only be learned by heart, so a low share
    means the policy is taught to invent coordinates in that task.
    """
    shown: list[np.ndarray] = []
    targets = grounded = 0

    def collect(value: Any) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                if str(key).endswith(("world_m", "position_m")) and isinstance(item, list) and len(item) == 3:
                    shown.append(np.asarray(item, dtype=float))
                else:
                    collect(item)
        elif isinstance(value, list):
            for item in value:
                collect(item)

    for message in messages:
        if message.get("role") == "tool":
            # The model reads the whole result (as deployment sends it), so the whole result counts.
            collect(json.loads(message.get("content") or "{}"))
        for call in message.get("tool_calls") or []:
            args = call.get("arguments") or {}
            if call.get("name") in ("solve_ik", "move_to_pose", "move_linear") and "x" in args:
                target = np.asarray([args["x"], args["y"]], dtype=float)
                targets += 1
                grounded += any(np.linalg.norm(p[:2] - target) <= radius_m for p in shown)
    return {"cartesian_targets": targets, "near_shown_position": grounded}


def probe_phrases(
    task_id: str,
    sam: SegmentationProvider,
    phrases: list[str],
    work_dir: str | Path,
    frames_dir: str | Path | None = None,
) -> Iterator[dict[str, Any]]:
    """Measure which phrases SAM 3.1 finds on a task's target, for every camera of the task.

    Use this to choose ``target_prompt`` when adding or changing a simulation.
    """
    from PIL import Image

    with task_runner(task_id, work_dir, sam=sam) as runner:
        runner.reset_and_seed(seeds_for_task(runner.task, 0))
        engine, target = runner.app.engine, str(runner.task.get("target_body") or "")
        for camera in runner.task["cameras"]:
            for phrase in phrases:
                result = runner.app.call_tool("localize_object", {"camera": camera, "prompts": [phrase]})
                found = (result.data or {}).get("instances") or [] if result.ok else []
                points = [(i.get("spatial") or {}).get("centroid_world_m") for i in found]
                distances = [distance_to_body(engine.model, engine.data, target, p) for p in points if p and target]
                yield {
                    "task_id": task_id,
                    "camera": camera,
                    "phrase": phrase,
                    "instances": len(found),
                    "scores": [round(float(i["score"]), 2) for i in found],
                    "distances_m": [round(d, 3) for d in distances],
                    "error": None if result.ok else str(result.error),
                }
            if frames_dir is not None:
                Path(frames_dir).mkdir(parents=True, exist_ok=True)
                name = camera if camera in engine.camera_names() else f"{camera}_rgb"
                frame, _ = engine.render(name, width=640, height=480)
                Image.fromarray(frame).save(Path(frames_dir) / f"{task_id}__{camera}.png")


def _part_is_current(part: Path, fingerprints: dict[str, str], record: dict[str, Any]) -> bool:
    path = part / "provenance.json"
    if not path.is_file():
        return False
    saved = json.loads(path.read_text(encoding="utf-8"))
    return (
        saved.get("schema") == PART_SCHEMA
        and saved.get("trajectory_digest") == store.digest(record["turns"])
        and store.assess(saved["fingerprints"], fingerprints).sample == store.VALID
    )


def rebuild_task(
    record: dict[str, Any],
    out: str | Path,
    *,
    sam: SegmentationProvider | None = None,
    work_dir: str | Path | None = None,
    allow_non_sam: bool = False,
    check_negatives: bool = False,
) -> dict[str, Any]:
    """Replay one trajectory and publish ``<out>/<task_id>/{dataset/, provenance.json}``.

    ``check_negatives`` also proves that the verifier rejects incomplete versions of it.

    Raises:
        ReconstructionError: SAM 3.1 is not in use, the replay failed, the verifier
            rejected the final state, or the detections do not match the target.
    """
    task_id = record["task_id"]
    part = Path(out) / task_id
    with (
        tempfile.TemporaryDirectory(prefix="zion_rebuild_", dir=work_dir) as work,
        task_runner(task_id, work, sam=sam) as runner,
    ):
        app = runner.app
        status = app.perception.status()
        if not status["is_sam31"] and not allow_non_sam:
            raise ReconstructionError(f"SAM 3.1 is required, got {status['name']}")
        tools = runner.tool_definitions()
        used = {c["name"] for t in record["turns"] for c in t["calls"]}
        fingerprints = store.current_fingerprints(app, runner.task, tools, used)
        if _part_is_current(part, fingerprints, record):
            return {"task_id": task_id, "status": "reused"}

        runner.reset_and_seed(record["seeds"])
        target = str(runner.task.get("target_body") or "")
        model, start = app.engine.model, copy.copy(app.engine.data)
        attempt = replay_turns(runner, record["turns"], record["seeds"], final_text=record["final_text"])
        if not attempt.success:
            measured = (attempt.privileged.get("verification") or {}).get("metrics")
            raise ReconstructionError(f"replay rejected: {attempt.failure_reason}; measured: {measured}")
        perception = check_perception(
            attempt, (lambda p: distance_to_body(model, start, target, p)) if target else None
        )
        rejected = []
        if check_negatives:
            rejected += check_undone_rejected(runner, attempt, record["seeds"])
            rejected += check_incomplete_rejected(runner, record["turns"], record["seeds"])
        verification = attempt.privileged["verification"]
        episode = {
            "sample_id": f"{task_id}__{record['label']}",
            "task_id": task_id,
            "label": record["label"],
            "masked_tool_call_ids": attempt.refused_ids,
            "objective": record["objective"],
            "final_session_record": attempt.session_record,
            "seeds": record["seeds"],
            "replay_check": {
                "success": True,
                "canonical_signature": canonical_signature(attempt),
                "media_sha256": image_hashes(attempt),
            },
            "verification_clean": {
                "outcome": "success",
                "verified": True,
                "independent": True,
                "checks": [{"id": c["id"], "passed": bool(c["passed"])} for c in verification["checks"]],
            },
            "reviewer": "independent_verifier",
            "approval_source": "replayed and verified trajectory",
        }
        staging = Path(work) / "part"
        note = (
            "Detections come from SAM 3.1 on rendered frames."
            if status["is_sam31"]
            else "Detections come from the colour segmenter; not for training."
        )
        export_dataset_v2([episode], staging / "dataset", manifest_extra={"perception_note": note})
        provenance = {
            "schema": PART_SCHEMA,
            "task_id": task_id,
            "trajectory_id": record["trajectory_id"],
            "trajectory_digest": store.digest(record["turns"]),
            "seeds": record["seeds"],
            "fingerprints": fingerprints,
            "layers": store.assess(record["provenance"]["fingerprints"], fingerprints).__dict__,
            "sam": store.sam_fingerprint(app.config.perception, status),
            "observation": {"width": app.config.sim.render_width, "height": app.config.sim.render_height},
            "versions": store.software_versions(),
            "perception": perception,
            "verification": {"outcome": "success", "metrics": verification["metrics"]},
        }
        (staging / "provenance.json").write_text(json.dumps(provenance, indent=1, default=str) + "\n", encoding="utf-8")
        shutil.rmtree(part, ignore_errors=True)
        part.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(staging), str(part))
    return {"task_id": task_id, "status": "rebuilt", "rejected_variants": rejected, **perception}


def merge_parts(parts_dir: str | Path, out: str | Path, tasks: list[str] | None = None) -> dict[str, Any]:
    """Combine per-task parts into the ``sft.jsonl`` + ``media/`` layout the trainers read."""
    parts = sorted(
        p.parent for p in Path(parts_dir).glob("*/provenance.json") if tasks is None or p.parent.name in tasks
    )
    missing = sorted(set(tasks or []) - {p.name for p in parts})
    if missing or not parts:
        raise ReconstructionError(f"missing dataset parts: {missing or 'all'}")
    out = Path(out)
    staging = Path(tempfile.mkdtemp(prefix=".merge_", dir=out.parent))
    try:
        (staging / "media").mkdir()
        rows, provenance = [], []
        for part in parts:
            rows += [
                json.loads(line) for line in (part / "dataset" / "sft.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            provenance.append(json.loads((part / "provenance.json").read_text(encoding="utf-8")))
            for image in (part / "dataset" / "media").iterdir():
                shutil.copy2(image, staging / "media" / image.name)
        for index, row in enumerate(rows, 1):
            row["row_index"] = index
        (staging / "sft.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows), encoding="utf-8"
        )
        summary = {
            "rows": len(rows),
            "tasks": [p["task_id"] for p in provenance],
            "all_sam31": all(p["sam"]["is_sam31"] for p in provenance),
            "dataset_revision": store.digest([[p["trajectory_digest"], p["fingerprints"]] for p in provenance]),
        }
        (staging / "provenance.json").write_text(
            json.dumps({**summary, "parts": provenance}, indent=1) + "\n", encoding="utf-8"
        )
        shutil.rmtree(out, ignore_errors=True)
        staging.rename(out)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return summary
