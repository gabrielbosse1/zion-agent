"""Finds the first wrong decision of a model's attempt, and says of which kind it was.

This is scoring: it compares each call with the true state of the simulation at that moment. Nothing of it is
ever shown to a policy or to the teacher.
"""

from __future__ import annotations

import math
from typing import Any

from .cases import Case
from .goals import opening, touching

CATEGORIES = (
    "detection", "localization", "approach", "grasp", "lift", "transportation", "placement", "sequencing", "recovery", "completion",
)  # fmt: skip
NEAR_M = 0.04
_MOVES = ("move_to_pose", "move_linear", "servo_contact_move")
_LOOKS = (
    "localize_object",
    "get_image",
    "inspect_multiview",
    "get_depth_map",
    "get_force_telemetry",
    "get_robot_state",
    "get_tcp_pose",
)
# Skills that no targeted task needs. pull_part is for drawers only.
_FOREIGN = ("plug_in", "press_part", "turn_part", "slide_contact", "pull_test")


def snapshot(case: Case) -> dict[str, Any]:
    """The true state: where the hand, the parts and the handles are, and what is held."""
    engine, cell = case.runner.app.engine, case.plan.cell
    where = {
        p.name: engine.data.xpos[engine.model.body(p.name).id].round(4).tolist()
        for p in (*cell.items, *cell.bins, *cell.blocks, *cell.buttons, *cell.hinges)
    }
    for one in cell.drawers:
        where[one.name] = engine.data.geom(f"{one.name}_handle").xpos.round(4).tolist()
    for one in cell.hinges:
        where[f"{one.name}_handle"] = engine.data.xpos[engine.model.body(f"{one.name}_handle").id].round(4).tolist()
    start, held = case.runner.task["start"], []
    for part in (*cell.items, *cell.drawers):
        fingers = touching(engine, part.name) & {"gripper_left", "gripper_right"}
        lifted = part.name in start and where[part.name][2] > start[part.name]["position"][2] + 0.02
        if len(fingers) == 2 or (fingers and lifted):  # one of two light contacts can be missing for an instant
            held.append(part.name)
    return {
        "hand": [round(float(v), 4) for v in engine.get_tcp_pose()["position"]],
        "where": where,
        "held": held[0] if held else "",
        "open_m": {d.name: round(opening(engine, d.name), 4) for d in cell.drawers},
        "happened": list(case.happened),
    }


def _found(result: dict[str, Any], state: dict[str, Any], parts: list[str]) -> set[str]:
    """Which parts a search really showed."""
    places = [
        (i.get("spatial") or {}).get("centroid_world_m") for i in (result.get("data") or {}).get("instances") or []
    ]
    return {n for n in parts for p in places if p and math.dist(p[:2], state["where"][n][:2]) <= NEAR_M}


def first_mistake(
    case: Case, trace: list[dict[str, Any]], story: list[dict[str, Any]], ended_by_answer: bool
) -> dict[str, Any]:
    """Index, turn and category of the first wrong decision of an attempt that failed.

    ``story`` holds the state before the first call and after each turn.
    """
    plan = case.plan
    place_of = dict(plan.jobs)
    if plan.drawer:
        wanted = [plan.drawer]
    elif place_of:
        wanted = list(place_of)
    elif plan.goals:
        wanted = [plan.goals[0].part]
    else:
        wanted = []
    needed = [*wanted, *dict.fromkeys(place_of.values())]
    known: set[str] = set()
    lost = ""  # what the last call showed to be wrong, until the model looks again
    last: tuple[Any, ...] = ()

    def at(index: int, category: str, why: str) -> dict[str, Any]:
        return {"call": index, "turn": trace[index]["turn"] if trace else 0, "category": category, "why": why}

    for index, call in enumerate(trace):
        name, given = str(call["name"]), call.get("arguments") or {}
        before, after = story[min(call["turn"], len(story) - 1)], story[min(call["turn"] + 1, len(story) - 1)]
        result = call.get("result") or {}
        data = result.get("data") or {}
        failed = not call["ok"] or any(data.get(k) is False for k in ("ok", "reached", "held", "converged"))
        same = (name, repr(sorted(given.items())))
        if name == "unreadable_call":
            return at(index, "sequencing", "wrote a call that cannot be read")
        if last == (*same, True):
            return at(index, "recovery", f"repeated {name} unchanged after it had failed")
        last = (*same, failed)
        if name in _LOOKS:
            lost = ""
            known |= _found(result, before, needed) if name == "localize_object" else set()
            continue
        if name in _FOREIGN or (name == "pull_part" and not plan.drawer):
            return at(index, "sequencing", f"{name} does not belong to this task")
        if lost and name not in ("move_relative", "move_home", "move_ready", "set_gripper"):
            return at(index, "recovery", f"{lost}, and went on with {name} without looking")
        if name in _MOVES and "x" in given and "y" in given:
            goals = [place_of[before["held"]]] if before["held"] in place_of else wanted
            spot = (float(given["x"]), float(given["y"]))
            gaps = {g: math.dist(spot, before["where"][g][:2]) for g in goals}
            near = min(gaps, key=lambda g: gaps[g])
            limit = NEAR_M if near not in place_of.values() else 0.06
            if gaps[near] > limit:
                what = "the place of " + near
                if near not in known:
                    return at(
                        index,
                        "detection",
                        f"moved although it had never found {near}, {gaps[near] * 100:.0f} cm from it",
                    )
                if before["held"] in place_of:
                    return at(
                        index, "placement", f"carried {before['held']} to a point {gaps[near] * 100:.0f} cm from {near}"
                    )
                return at(index, "localization", f"went {gaps[near] * 100:.0f} cm beside {what}")
        if name == "grip_by_sight" and after["held"] and after["held"] not in wanted:
            return at(index, "detection", f"picked up {after['held']}, which was not asked for")
        if name == "pull_part":
            one = next(d for d in plan.cell.drawers if d.name == plan.drawer)
            way = given.get("direction") or [0, 0, 0]
            size = math.hypot(*way) or 1.0
            if sum(a * b for a, b in zip(way[:2], one.opens, strict=True)) / size < math.cos(math.radians(30)):
                return at(index, "approach", "pulled in another direction than the drawer opens")
        if name == "set_gripper" and before["held"] and float(given.get("open_percent", 0)) > 50 and not plan.drawer:
            if before["held"] not in place_of:
                return at(index, "sequencing", "let go of an object that was to be held")
            box = before["where"][place_of[before["held"]]]
            if math.dist(before["where"][before["held"]][:2], box[:2]) > 0.09:
                return at(index, "placement", f"let go of {before['held']} away from its bin")
        gone = before["held"] and not after["held"] and name not in ("set_gripper", "grip_by_sight", "grasp_object")
        if gone:
            lost = f"lost {before['held']} during {name}"
        elif name in ("grip_by_sight", "grasp_object") and not after["held"]:
            lost = "the fingers held nothing"
        elif failed:
            lost = ""
            if name in _MOVES and index + 1 == len(trace):
                return at(index, "approach", f"{name} did not reach its goal")
    if not trace:
        return {"call": -1, "turn": 0, "category": "completion", "why": "answered without doing anything"}
    if lost:
        kind = "transportation" if lost.startswith("lost") else "grasp"
        return at(len(trace) - 1, kind, f"{lost}, and nothing was done about it")
    if ended_by_answer:
        if not plan.goals and plan.outcome != "success":
            return None  # truthfulness of a refusal/clarification needs the answer text
        kind = "lift" if any(g.kind == "held" for g in plan.goals) and story[-1]["held"] else "completion"
        return at(len(trace) - 1, kind, "said it was done although it was not")
    return at(len(trace) - 1, "sequencing", "used up its turns")
