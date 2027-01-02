"""Sets up a targeted case, lets the teacher solve it, replays the calls and writes the row for training.

A row is kept only when the verifier accepts the end of the run, rejects the scene as it was at the start, and
when the same calls in a newly built simulation give the same messages, the same pictures and again a pass.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ...mathutil import approach_quat
from ...perception.base import SegmentationProvider
from ...sim.scenes import SCENES, cell_scene
from .. import trajectories as store
from ..dataset_v2 import AttemptResult, TaskRunner, _body_pose, canonical_messages, image_hashes, verify_attempt
from ..exporter_v2 import DatasetV2Error, export_dataset_v2
from ..reconstruct import PART_SCHEMA, grounding
from ..variation import SceneVariation, VariationSettings, draw
from ..varied import CaseError, seeds_of
from .goals import TASK_ID, opening, poses, touching
from .layouts import FAMILIES, FAMILY_OF, FIRST_MINING_SEED, SCENARIOS, Layout, LayoutError, layout
from .numbers import unexplained
from .teacher import Teacher

PREFIX = "targeted_"
START = VariationSettings(start_noise_deg=8.0)
SNAG_N = 30.0
MOST_CALLS = 64  # long-horizon tasks may need 40+ calls; training context is 40960 tokens
CLOCK_FIELDS = ("track_velocity_m_s", "last_seen_ts")
CARRIED_M = 0.05  # an object that is this much higher than at the start is being carried


@dataclass
class Case:
    """One layout in a running simulation."""

    plan: Layout
    runner: TaskRunner
    init_pose: dict[str, Any] | None
    happened: list[str] = field(default_factory=list)

    def after_call(self, name: str) -> None:
        """Let happen what this case has in store. It depends on the state only, so any policy meets it."""
        event, engine = self.plan.event, self.runner.app.engine
        maxima = self.runner.task.setdefault("drawer_max_m", {})
        for one in self.plan.cell.drawers:
            maxima[one.name] = max(float(maxima.get(one.name, 0.0)), opening(engine, one.name))
        if event is None or self.happened:
            return
        if event.kind == "knock" and name == "localize_object":
            self._push(event.part, event.direction, event.distance_m)
        elif event.kind == "snag" and "gripper_left" in touching(engine, event.part):
            up = float(
                engine.data.xpos[engine.model.body(event.part).id][2]
                - self.runner.task["start"][event.part]["position"][2]
            )
            if up < CARRIED_M or name == "grip_by_sight":
                return
            self._tear(event.part)
        else:
            return
        self.happened.append(event.kind)

    def _push(self, part: str, way: tuple[float, float], far: float) -> None:
        """A knock: the part gets the speed with which friction stops it after about ``far`` metres."""
        engine = self.runner.app.engine
        with engine.lock:
            model = engine.model
            body = model.body(part)
            rub = max(float(model.geom_friction[g][0]) for g in range(model.ngeom) if model.geom_bodyid[g] == body.id)
            at = int(model.jnt_dofadr[body.jntadr[0]])
            engine.data.qvel[at : at + 2] = np.array(way) * (2 * rub * 9.81 * far) ** 0.5
        engine.settle(1.0)

    def _tear(self, part: str) -> None:
        """A snag: the part is pulled down until the fingers have lost it."""
        engine = self.runner.app.engine
        body = engine.model.body(part).id
        for _ in range(30):
            engine.data.xfrc_applied[body][2] = -SNAG_N
            engine.settle(0.01)
            if not {b for b in touching(engine, part) if b.startswith("gripper")}:
                break
        engine.data.xfrc_applied[body] = 0.0
        engine.settle(0.6)


def scene_name(plan: Layout) -> str:
    """The scene of one case. It exists only while the case does."""
    return f"cell_{plan.scenario}_{plan.seed}"


def register(plan: Layout) -> str:
    """Make the scene of a layout known to the simulation."""
    return cell_scene(plan.room, scene_name(plan), plan.cell)


def set_up(runner: TaskRunner, plan: Layout) -> Case:
    """Bring a new simulation of the layout into its first state and tell the verifier what counts."""
    engine = runner.app.engine
    if engine is None:
        raise RuntimeError(
            f"simulation did not start for targeted scenario {plan.scenario!r} seed {plan.seed}: "
            f"{getattr(runner.app, 'robot_error', None) or 'no engine/robot system'}"
        )
    runner.reset_and_seed(seeds_of(plan.seed))
    cameras = [c["camera_id"] for c in runner.app.cameras.list_cameras()]
    SceneVariation(engine).move_arms(draw(plan.seed, cameras, START))
    engine.settle(0.3)
    if plan.reach is not None:  # the arm was left above the table
        # Not with a tool: its event, with the time of day, would stand in the first prompt.
        engine.move_to_pose([*plan.reach, 0.24], approach_quat(135.0, 0.0).tolist())
        engine.settle(0.2)
    for camera in cameras:  # the first picture of a new renderer can differ from all later ones by a pixel
        runner.app.cameras.capture(camera, rgb=True, depth=True, emit_event=False)
    names = [p.name for p in (*plan.cell.items, *plan.cell.bins)]
    runner.task = {
        "task_id": TASK_ID,
        "scenario": plan.scenario,
        "family": FAMILY_OF[plan.scenario],
        "objective": plan.objective,
        "cameras": ["overhead"],
        "target_body": plan.target,
        "goals": [asdict(g) for g in plan.goals],
        "sizes": {b.name: b.size for b in plan.cell.bins},
        "item_sizes": {i.name: i.size for i in plan.cell.items},
        "block_sizes": {b.name: b.size for b in plan.cell.blocks},
        "drawer_sizes": {d.name: d.size for d in plan.cell.drawers},
        "buttons": {
            b.name: float(engine.data.qpos[engine.model.joint(f"{b.name}_joint").qposadr[0]]) for b in plan.cell.buttons
        },
        "hinges": {
            h.name: float(engine.data.qpos[engine.model.joint(f"{h.name}_joint").qposadr[0]]) for h in plan.cell.hinges
        },
        "drawers": {d.name: opening(engine, d.name) for d in plan.cell.drawers},
        "drawer_max_m": {d.name: opening(engine, d.name) for d in plan.cell.drawers},
        "pushed": plan.event.part if plan.event else "",
        "outcome": plan.outcome,
        "negative": plan.negative,
        "required_answer_terms": list(plan.required_answer_terms),
        "forbidden_answer_terms": list(plan.forbidden_answer_terms),
        "start": poses(engine, names),
    }
    return Case(plan, runner, _body_pose(runner.app, plan.target))


Prepare = Callable[["Case"], None]


@contextmanager
def open_case(
    plan: Layout, work_dir: str | Path, sam: SegmentationProvider | None, prepare: Prepare | None = None
) -> Iterator[Case]:
    """Build the simulation of a layout and close it again. With ``prepare`` a test installs its own segmenter."""
    from ..recording import scene_runner

    name = register(plan)
    try:
        with scene_runner(name, work_dir, sam=sam) as runner:
            case = set_up(runner, plan)
            turn = runner._turn

            def watched(session: Any, calls: list[tuple[str, dict[str, Any]]], text: str) -> Any:
                answer = turn(session, calls, text)
                case.after_call(calls[-1][0])
                return answer

            runner._turn = watched  # type: ignore[method-assign]
            if prepare is not None:
                prepare(case)
            yield case
    finally:
        SCENES.pop(name, None)


# -- one attempt ------------------------------------------------------------------ #


def new_attempt(case: Case) -> tuple[Any, AttemptResult]:
    """An open session and the empty record of what happens in it."""
    plan, seeds = case.plan, seeds_of(case.plan.seed)
    session = case.runner._new_session(plan.objective, seeds)
    return session, AttemptResult(PREFIX + plan.scenario, plan.objective, {}, seeds, "overhead", session.session_id)


def verified(case: Case, session: Any, result: AttemptResult) -> dict[str, Any]:
    """The verifier's verdict on the state as it is now."""
    result.session_record = session.to_dict(include_image_data=True)
    result.turns = case.runner._turn_records(session)
    return verify_attempt(case.runner.app, case.runner.task, result, case.init_pose)


def _accept(verdict: dict[str, Any]) -> None:
    if verdict["outcome"] != "success":
        failed = [c for c in verdict["checks"] if not c["passed"]]
        raise CaseError(f"rejected: {verdict['reason']} {json.dumps(failed, default=str)[:400]}")


def finish(case: Case, session: Any, result: AttemptResult, text: str, masked: list[str]) -> AttemptResult:
    """End an attempt with its answer. Raises CaseError unless the verifier accepts it and every number has a source."""
    session.submit_text(text, end=True)
    result.final_text, result.refused_ids = text, list(masked)
    verdict = verified(case, session, result)
    _accept(verdict)
    strange = unexplained(result.session_record["messages"], set(masked), case.plan.objective)
    if strange:
        raise CaseError(f"numbers without a source: {strange[:3]}")
    count = sum(len(t["calls"]) for t in result.turns)
    if count > MOST_CALLS:
        raise CaseError(f"{count} calls are more than an example should have")
    result.privileged["verification"] = verdict
    result.success = True
    return result


def play(case: Case) -> AttemptResult:
    """Let the teacher solve a case from its beginning."""
    session, result = new_attempt(case)
    plan = case.plan
    if plan.outcome == "success" and (
        verified(case, session, result)["outcome"] == "success" or _goals_met(case, result)
    ):
        raise CaseError("already solved before the first call")
    teacher = Teacher(case.runner, plan, session)
    text = teacher.solve()
    if plan.outcome != "success":
        forbidden = (
            "move_to_pose",
            "move_linear",
            "move_relative",
            "move_to_joints",
            "move_home",
            "move_ready",
            "rotate_tcp",
            "set_gripper",
            "grasp_object",
            "grip_by_sight",
            "pull_part",
            "plug_in",
            "press_part",
            "turn_part",
            "slide_contact",
            "servo_contact_move",
        )
        moved = [c["name"] for t in result.turns for c in t["calls"] if str(c.get("name")) in forbidden]
        if moved:
            raise CaseError(f"a negative task must not move anything, but called {sorted(set(moved))}")
        if teacher.mistakes:
            raise CaseError("a truthful failure answer must not contain failed tool calls")
    if (plan.event and not case.happened) or (plan.slip and not teacher.mistakes):
        raise CaseError("nothing went wrong, so there is nothing to recover from")
    return finish(case, session, result, text, teacher.mistakes)


def _goals_met(case: Case, result: AttemptResult) -> bool:
    from ..goals_v2 import verify_goal

    return bool(verify_goal(case.runner.app, case.runner.task, result, case.init_pose)["ok"])


def recorded_turns(result: AttemptResult) -> list[dict[str, Any]]:
    """The calls of an attempt with their plans, in order."""
    return [{"text": t.get("text") or "", "calls": t["calls"]} for t in result.turns if t.get("calls")]


def _plain(value: Any) -> Any:
    """A record with the JSON texts in it unpacked and without the tracker's numbers that depend on the clock."""
    if isinstance(value, str) and value[:1] == "{":
        try:
            return _plain(json.loads(value))
        except ValueError:
            return value
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items() if k not in CLOCK_FIELDS}
    return [_plain(v) for v in value] if isinstance(value, list) else value


def _record(result: AttemptResult) -> list[Any]:
    """Every message of an attempt, word for word, in a form that two runs can be compared in."""
    return _plain(canonical_messages(result))


def signature(result: AttemptResult) -> str:
    """A hash of every message, without a speed in real seconds and a time of day that the policy never reads."""
    return hashlib.sha256(json.dumps(_record(result), sort_keys=True, default=str).encode()).hexdigest()


def _differences(one: Any, other: Any, where: str = "") -> list[str]:
    """Where two records of the same calls differ, for the log."""
    if isinstance(one, dict) and isinstance(other, dict):
        return [d for k in sorted({*one, *other}) for d in _differences(one.get(k), other.get(k), f"{where}/{k}")]
    if isinstance(one, list) and isinstance(other, list) and len(one) == len(other):
        return [d for n, (a, b) in enumerate(zip(one, other, strict=True)) for d in _differences(a, b, f"{where}/{n}")]
    if one == other:
        return []
    a, b = str(one), str(other)
    at = next((n for n, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b)))
    return [f"{where}: {a[max(0, at - 40) : at + 60]} | {b[max(0, at - 40) : at + 60]}"]


@contextmanager
def replayed(
    plan: Layout,
    result: AttemptResult,
    work_dir: str | Path,
    sam: SegmentationProvider | None,
    prepare: Prepare | None = None,
) -> Iterator[tuple[Case, dict[str, Any]]]:
    """Repeat the calls in a newly built simulation, and give it with the outcome while it is still open.

    Raises CaseError unless every message and picture is the same again and the verifier accepts the end again.
    """
    with open_case(plan, work_dir, sam, prepare) as case:
        session, again = new_attempt(case)
        for turn in recorded_turns(result):
            case.runner._turn(session, [(c["name"], c["arguments"]) for c in turn["calls"]], turn["text"])
        session.submit_text(result.final_text, end=True)
        again.refused_ids = list(result.refused_ids)
        _accept(verified(case, session, again))
        same, same_pictures = signature(again) == signature(result), image_hashes(again) == image_hashes(result)
        if not (same and same_pictures):
            other = _differences(_record(result), _record(again))
            raise CaseError(f"the replay passed but was not identical (pictures {same_pictures}): {other[:4]}")
        yield (
            case,
            {
                "success": True,
                "replayed": True,
                "canonical_signature_match": True,
                "canonical_signature": signature(result),
                "media_sha256": image_hashes(result),
            },
        )


def write_part(
    case: Case, result: AttemptResult, check: dict[str, Any], parts: str | Path, *, origin: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Write one accepted case as ``<parts>/targeted_<scenario>_<seed>``. ``origin`` tells of an attempt that was taken over."""
    app, plan = case.runner.app, case.plan
    name = f"{PREFIX}{plan.scenario}_{plan.seed:05d}" + ("_taken_over" if origin else "")
    calls = [c for t in result.turns for c in t["calls"]]
    verdict = result.privileged["verification"]
    label = "recovery" if result.refused_ids else "one_shot"
    episode = {
        "sample_id": f"{name}__{label}",
        "task_id": PREFIX + plan.scenario,
        "label": label,
        "outcome": plan.outcome,
        "negative": plan.negative,
        "required_answer_terms": list(plan.required_answer_terms),
        "forbidden_answer_terms": list(plan.forbidden_answer_terms),
        "masked_tool_call_ids": result.refused_ids,
        "objective": plan.objective,
        "final_session_record": result.session_record,
        "seeds": result.seeds,
        "replay_check": check,
        "verification_clean": {
            "outcome": "success" if plan.outcome == "success" else plan.outcome, "verified": True, "independent": True,
            "checks": [{"id": c["id"], "passed": True} for c in verdict["checks"]],
        },
        "reviewer": "independent_verifier",
        "approval_source": "solved from the tool results, verified and replayed",
    }  # fmt: skip
    part = Path(parts) / name
    part.parent.mkdir(parents=True, exist_ok=True)
    task = {k: v for k, v in case.runner.task.items() if k != "start"}
    with tempfile.TemporaryDirectory(prefix=".targeted_", dir=part.parent) as work:
        staging = Path(work) / "part"
        export_dataset_v2([episode], staging / "dataset")
        about: dict[str, Any] = {
            "schema": PART_SCHEMA,
            "task_id": name,
            "trajectory_id": name,
            "trajectory_digest": store.digest([[c["name"], c["arguments"]] for c in calls]),
            "seeds": result.seeds,
            "fingerprints": store.current_fingerprints(app, task, case.runner.tool_definitions(), {c["name"] for c in calls}),
            "sam": store.sam_fingerprint(app.config.perception, app.perception.status()),
            "versions": store.software_versions(),
            "perception": {"grounding": grounding(result.session_record["messages"])},
            "verification": {"outcome": "success", "checks": [c["id"] for c in verdict["checks"]], "metrics": verdict["metrics"]},
            "replay": {"identical": True, "canonical_signature": check["canonical_signature"]},
            "targeted": {
                "family": FAMILY_OF[plan.scenario], "scenario": plan.scenario, "room": plan.room, "language": plan.language,
                "calls": len(calls), "masked_calls": len(result.refused_ids), "event": case.happened, "slip": plan.slip,
                "outcome": plan.outcome, "negative": plan.negative, "selection": plan.selection,
                "taken_over": origin or {},
            },
            "answer_sheet": {
                "scenario_id": name, "task_family": FAMILY_OF[plan.scenario], "scenario": plan.scenario, "seed": plan.seed,
                "difficulty": "long" if len(calls) >= 20 else ("medium" if len(calls) >= 10 else "short"),
                "failure_modes_addressed": sorted({
                    x for x in [plan.negative, plan.selection, plan.slip, *(case.happened)] if x
                } or [FAMILY_OF[plan.scenario]]),
                "expected_final_response": text if (text := result.final_text) else "",
            },
        }  # fmt: skip
        (staging / "provenance.json").write_text(json.dumps(about, indent=1, default=str) + "\n", encoding="utf-8")
        shutil.rmtree(part, ignore_errors=True)
        shutil.move(str(staging), str(part))
    return {
        "case": name, "status": "made", "family": FAMILY_OF[plan.scenario], "label": label, "calls": len(calls),
        "mistakes": len(result.refused_ids), "objective": plan.objective, "outcome": plan.outcome,
        **about["perception"]["grounding"],
    }  # fmt: skip


# -- many cases --------------------------------------------------------------------- #


def scenarios_of(names: Iterable[str]) -> list[str]:
    """Scenario names, where a family stands for all of its scenarios. Nothing means everything."""
    out: list[str] = []
    for name in names or FAMILIES:
        out += [make.__name__ for make in FAMILIES[name]] if name in FAMILIES else [name]
    unknown = sorted(set(out) - set(SCENARIOS))
    if unknown:
        raise KeyError(f"unknown scenarios {unknown}, choose from {sorted(FAMILIES)} or {sorted(SCENARIOS)}")
    return list(dict.fromkeys(out))


def plan_cases(count: int, first_seed: int = 0, only: Iterable[str] = ()) -> list[tuple[str, int]]:
    """``count`` cases, taking the scenarios in turn, each with its own seed."""
    names = scenarios_of(only)
    return [(names[n % len(names)], first_seed + n) for n in range(count)]


def make_case(
    scenario: str, seed: int, parts: str | Path, sam: SegmentationProvider | None, prepare: Prepare | None = None
) -> dict[str, Any]:
    """Solve, verify, replay and write one case."""
    plan = layout(scenario, seed)
    with tempfile.TemporaryDirectory(prefix="zion_targeted_") as work:
        with open_case(plan, Path(work) / "first", sam, prepare) as case:
            result = play(case)
        # The first simulation is closed by now: two at once would need too much memory with several processes.
        with replayed(plan, result, Path(work) / "again", sam, prepare) as (case, check):
            return write_part(case, result, check, parts)


def make_cases(
    cases: list[tuple[str, int]], parts: str | Path, *, sam: SegmentationProvider | None = None,
    prepare: Prepare | None = None, log: Callable[[dict[str, Any]], None] = lambda row: None,
) -> dict[str, int]:  # fmt: skip
    """Make every case that is not there yet. Those that fail are left out and logged with the reason."""
    if any(seed >= FIRST_MINING_SEED for _, seed in cases):
        raise ValueError(f"seeds from {FIRST_MINING_SEED} up are for practice and tests, not for examples")
    if sam is None and prepare is None:
        raise ValueError("training rows need SAM 3.1")
    counts = {"made": 0, "there": 0, "failed": 0}
    for scenario, seed in cases:
        name = f"{PREFIX}{scenario}_{seed:05d}"
        if (Path(parts) / name / "provenance.json").is_file():
            counts["there"] += 1
            continue
        try:
            row = make_case(scenario, seed, parts, sam, prepare)
            counts["made"] += 1
        except Exception as exc:  # one bad seed must not end a batch of hundreds of cases
            reason = (
                str(exc)
                if isinstance(exc, (CaseError, DatasetV2Error, LayoutError))
                else f"{type(exc).__name__}: {exc}"
            )
            row = {"case": name, "status": "failed", "family": FAMILY_OF[scenario], "reason": reason[:700]}
            counts["failed"] += 1
        log(row)
    return counts
