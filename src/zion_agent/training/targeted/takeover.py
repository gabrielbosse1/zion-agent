"""Recovery examples from what a model really got wrong.

A saved attempt is repeated up to its first wrong decision, that one included, so the simulation is in the state
into which the model brought it. Then the teacher takes over with the tool results that stand in the
conversation. All calls of the model stay in the row as context and none is ever a training target.
"""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path
from typing import Any

from ...perception.base import SegmentationProvider
from ..sft_formatting import compact_tool_result
from ..varied import CaseError
from .cases import PREFIX, Prepare, finish, new_attempt, open_case, replayed, write_part
from .layouts import FIRST_MINING_SEED, FIRST_TEST_SEED, layout
from .teacher import Teacher


def _turns(attempt: dict[str, Any], last_call: int) -> list[dict[str, Any]]:
    """The model's turns up to and with one call. What could not be read as a call is left out."""
    turns: dict[int, dict[str, Any]] = {}
    for call in attempt["trace"][: last_call + 1]:
        if call["name"] == "unreadable_call":
            continue
        said = attempt["answers"][call["turn"]].split("<tool_call>")[0].strip()
        turns.setdefault(call["turn"], {"text": said, "calls": []})["calls"].append(call)
    return list(turns.values())


def _same_value(then: Any, now: Any) -> bool:
    """Compare compact results, allowing measurement jitter from repeated perception."""
    if isinstance(then, bool) or isinstance(now, bool):
        return then is now
    if isinstance(then, (int, float)) and isinstance(now, (int, float)):
        return math.isclose(float(then), float(now), rel_tol=0.005, abs_tol=0.01)
    if isinstance(then, dict) and isinstance(now, dict):
        return then.keys() == now.keys() and all(_same_value(then[k], now[k]) for k in then)
    if isinstance(then, list) and isinstance(now, list):
        return len(then) == len(now) and all(_same_value(a, b) for a, b in zip(then, now, strict=True))
    return then == now


def _same(then: dict[str, Any], now: dict[str, Any], name: str) -> bool:
    """Whether a repeated call answered as before."""
    before = json.loads(compact_tool_result({**then, "tool": name}))
    after = json.loads(compact_tool_result({**now, "tool": name}))
    return _same_value(before, after)


def take_over(
    attempt: dict[str, Any],
    parts: str | Path,
    sam: SegmentationProvider | None,
    *,
    model: str,
    prepare: Prepare | None = None,
) -> dict[str, Any]:
    """Write a recovery row for a failed attempt that ``evaluate_tasks`` saved.

    Raises CaseError when the attempt succeeded, belongs to the tests, does not repeat or cannot be saved any more.
    """
    row, mistake = attempt["row"], attempt["row"].get("first_mistake")
    if row["success"] or not mistake:
        raise CaseError("there is no mistake to start from")
    seed = int(row["seed"])
    if not FIRST_MINING_SEED <= seed < FIRST_TEST_SEED:
        raise CaseError("only seeds for practice may become examples, never those of the tests")
    plan = layout(str(row["task"]).removeprefix(PREFIX), seed)
    with tempfile.TemporaryDirectory(prefix="zion_takeover_") as work:
        with open_case(plan, Path(work) / "first", sam, prepare) as case:
            session, result = new_attempt(case)
            masked: list[str] = []
            for turn in _turns(attempt, int(mistake["call"])):
                answers = case.runner._turn(session, [(c["name"], c["arguments"]) for c in turn["calls"]], turn["text"])
                masked += [f"c{case.runner._call_seq}_{n}" for n in range(len(turn["calls"]))]
                for call, answer in zip(turn["calls"], answers, strict=True):
                    if not _same(call["result"], answer, call["name"]):
                        raise CaseError(f"{call['name']} did not answer as in the attempt")
            if not masked:
                raise CaseError("the model did nothing before its mistake")
            teacher = Teacher(case.runner, plan, session)
            teacher.slip = ""  # the model has made its own mistake
            text = teacher.take_over()
            result = finish(case, session, result, text, [*masked, *teacher.mistakes])
        origin = {"model": model, "seed": seed, "model_calls": len(masked), **mistake}
        with replayed(plan, result, Path(work) / "again", sam, prepare) as (case, check):
            return {**write_part(case, result, check, parts, origin=origin), "category": mistake["category"]}


def take_over_all(
    folder: str | Path, parts: str | Path, sam: SegmentationProvider | None, *, model: str, log: Any = print
) -> dict[str, int]:
    """Take over every failed attempt below ``folder`` that has no row yet."""
    counts = {"made": 0, "there": 0, "failed": 0}
    for file in sorted(Path(folder).glob("**/attempt.json")):
        attempt = json.loads(file.read_text(encoding="utf-8"))
        row = attempt["row"]
        if row["success"] or not str(row["task"]).startswith(PREFIX):
            continue
        name = f"{row['task']}_{row['seed']:05d}_taken_over"
        if (Path(parts) / name / "provenance.json").is_file():
            counts["there"] += 1
            continue
        try:
            made = take_over(attempt, parts, sam, model=model)
            counts["made"] += 1
        except Exception as exc:  # one attempt that cannot be saved must not end the others
            made = {"case": name, "status": "failed", "reason": f"{type(exc).__name__}: {exc}"[:500]}
            counts["failed"] += 1
        log(json.dumps(made, ensure_ascii=False))
    return counts
