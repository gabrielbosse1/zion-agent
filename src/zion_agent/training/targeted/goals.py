"""Judges a targeted task by where everything is in the end.

This reads the simulation and nothing else: not the calls, not what a tool reported, not what the model said.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..goals_v2 import TASK_VERIFIERS

TASK_ID = "targeted"
LIFTED_M = 0.05
HOLD_LOOKS = 10  # one every hundredth of a second
STILL_M_S = 0.03
UNTOUCHED_M = 0.03
BIN_MOVED_M = 0.06
UPRIGHT_DEG = 10.0


def poses(engine: Any, names: list[str]) -> dict[str, dict[str, Any]]:
    """Where bodies are now."""
    out = {}
    for name in names:
        body = engine.model.body(name).id
        out[name] = {"position": engine.data.xpos[body].copy(), "rotation": engine.data.xmat[body].reshape(3, 3).copy()}
    return out


def touching(engine: Any, name: str) -> set[str]:
    """The bodies that touch a body with some force. Bodies of the robot keep their names."""
    import mujoco

    model, data, own = engine.model, engine.data, engine.model.body(name).id
    found, force = set(), np.zeros(6)
    for n in range(int(data.ncon)):
        contact = data.contact[n]
        bodies = [int(model.geom_bodyid[g]) for g in (contact.geom1, contact.geom2)]
        if own in bodies:
            mujoco.mj_contactForce(model, data, n, force)
            if abs(force[0]) > 0.02:
                found.add(model.body(bodies[0] if bodies[1] == own else bodies[1]).name)
    return found


def _speed(engine: Any, name: str) -> float:
    model = engine.model
    at = int(model.jnt_dofadr[model.body_jntadr[model.body(name).id]])
    return float(np.linalg.norm(engine.data.qvel[at : at + 3]))


def opening(engine: Any, drawer: str) -> float:
    """How far a drawer is open, in metres."""
    return float(engine.data.qpos[engine.model.joint(f"{drawer}_joint").qposadr[0]])


def _check(name: str, passed: Any, **evidence: Any) -> dict[str, Any]:
    return {"id": name, "passed": bool(passed), "evidence": evidence}


def _held(engine: Any, goal: dict[str, Any], start: dict[str, Any]) -> list[dict[str, Any]]:
    part = goal["part"]
    up = float(engine.data.xpos[engine.model.body(part).id][2] - start[part]["position"][2])
    by = touching(engine, part)
    for _ in range(HOLD_LOOKS if up >= LIFTED_M else 0):  # a light contact flickers from one instant to the next
        if {"gripper_left", "gripper_right"} <= by:
            break
        engine.settle(0.01)
        by |= touching(engine, part)
    fingers = {b for b in by if b.startswith("gripper")}
    return [
        _check(f"{part}_lifted", up >= LIFTED_M, up_m=round(up, 4)),
        _check(f"{part}_held_by_both_fingers", {"gripper_left", "gripper_right"} <= fingers and by <= fingers | {"gripper_end"}, touching=sorted(by)),
    ]  # fmt: skip


def _in_bin(engine: Any, goal: dict[str, Any], sizes: dict[str, Any]) -> list[dict[str, Any]]:
    part, place = goal["part"], goal["place"]
    model, data = engine.model, engine.data
    middle, turn = data.xpos[model.body(place).id], data.xmat[model.body(place).id].reshape(3, 3)
    inside = turn.T @ (data.xpos[model.body(part).id] - middle)
    length, width, height = sizes[place]
    aside = [round(abs(float(v)), 4) for v in inside[:2]]
    within = aside[0] < length / 2 and aside[1] < width / 2 and -height / 2 < inside[2] < height / 2 + 0.02
    by = touching(engine, part)
    held = {b for b in by if b.startswith(("gripper", "link"))}
    return [
        _check(f"{part}_inside_{place}", within, aside_m=aside, above_middle_m=round(float(inside[2]), 4)),
        _check(f"{part}_released_and_at_rest", not held and _speed(engine, part) < STILL_M_S, touching=sorted(by)),
    ]


def judge(app: Any, task: dict[str, Any], result: Any, init_pose: dict[str, Any] | None) -> dict[str, Any]:
    """Every goal is met, and nothing else was moved, knocked over or left in the hand."""
    engine, start = app.engine, task["start"]
    checks: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {}
    for goal in task["goals"]:
        if goal["kind"] == "held":
            checks += _held(engine, goal, start)
        elif goal["kind"] == "in_bin":
            checks += _in_bin(engine, goal, task["sizes"])
        else:
            drawer = goal["part"]
            now = opening(engine, drawer)
            metrics[f"{drawer}_open_m"] = round(now, 4)
            limits = [goal["low_m"], goal["high_m"]]
            checks.append(_check(f"{drawer}_open", limits[0] <= now <= limits[1], value=round(now, 4), range=limits))
            by = {b for b in touching(engine, drawer) if b.startswith(("gripper", "link"))}
            checks.append(_check(f"{drawer}_let_go", not by, touching=sorted(by)))
    wanted = {g["part"] for g in task["goals"]}
    now = poses(engine, [n for n in start if n not in wanted])
    moved, tilted = {}, {}
    for name, pose in now.items():
        moved[name] = round(float(np.linalg.norm(pose["position"] - start[name]["position"])), 4)
        if name in task["sizes"]:  # a bin
            tilted[name] = round(math.degrees(math.acos(min(1.0, float(pose["rotation"][2, 2])))), 1)
    loose = {n: m for n, m in moved.items() if n != task.get("pushed")}
    apart = all(m <= (BIN_MOVED_M if n in task["sizes"] else UNTOUCHED_M) for n, m in loose.items())
    checks.append(_check("other_things_left_alone", apart, moved_m=loose))
    if tilted:
        checks.append(_check("bins_upright", all(t <= UPRIGHT_DEG for t in tilted.values()), tilt_deg=tilted))
    shut = {d: round(opening(engine, d) - was, 4) for d, was in task["drawers"].items() if d not in wanted}
    if shut:
        checks.append(_check("other_drawers_left_alone", all(abs(v) <= 0.005 for v in shut.values()), moved_m=shut))
    return {"ok": all(c["passed"] for c in checks), "checks": checks, "metrics": metrics}


TASK_VERIFIERS[TASK_ID] = judge
