"""Verifiers accept a correct physical state and reject each single violation.

Whole runs, including undone and incomplete ones, are checked per task by the
simulation jobs in CI. These tests cover the judging itself on states set by hand.
"""

from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from zion_agent.training.goals_v2 import TASK_POLICIES, TASK_VERIFIERS, verify_goal
from zion_agent.training.tasks_v2 import TASKS_V2

POLICY_SOURCES = sorted({Path(inspect.getfile(policy)) for policy in TASK_POLICIES.values()})


class Scene:
    """Final body poses, as the engine would report them."""

    def __init__(self, **positions):
        self.positions = positions
        self.tilted: set[str] = set()

    def body_pose(self, body):
        quat = [0.7071, 0.7071, 0.0, 0.0] if body in self.tilted else [1.0, 0.0, 0.0, 0.0]
        return {"position_m": list(self.positions[body]), "quaternion_wxyz": quat}


def judge(task_id, scene, result=None, start=(0.3, -0.2, 0.12)):
    task = {**TASKS_V2[task_id], "task_id": task_id}
    init = {"position_m": list(start), "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}
    return verify_goal(SimpleNamespace(engine=scene), task, result, init)


def test_every_task_has_a_verifier_and_a_way_to_solve_it():
    # varied/targeted add their own verifier entries when those modules are loaded.
    assert set(TASK_VERIFIERS) - {"varied", "targeted"} == set(TASKS_V2)
    assert set(TASKS_V2) - set(TASK_POLICIES) == {"table_button_press"}  # the standard press action


BIN = (0.47, 0.22, 0.10)


@pytest.mark.parametrize(
    "cube, start, accepted",
    [
        ((0.47, 0.22, 0.13), (0.3, -0.2, 0.12), True),
        ((0.30, -0.20, 0.12), (0.3, -0.2, 0.12), False),  # never moved
        ((0.56, 0.22, 0.12), (0.3, -0.2, 0.12), False),  # beside the bin
        ((0.47, 0.22, 0.35), (0.3, -0.2, 0.12), False),  # still held above it
        ((0.47, 0.22, 0.13), (0.47, 0.22, 0.13), False),  # was there from the start
    ],
)
def test_pick_place(cube, start, accepted):
    verdict = judge("pick_place", Scene(red_cube=cube, bin=BIN), start=start)
    assert verdict["ok"] is accepted
    assert all(c["passed"] for c in verdict["checks"]) is accepted


def cups(**changes):
    poses = {"scene_object_01": (0.4, 0, 0.1), "scene_object_02": (0.4, 0, 0.12), "scene_object_03": (0.4, 0, 0.14)}
    return Scene(**{**poses, **changes})


def test_cup_stack():
    assert judge("cup_stack", cups())["ok"]
    assert not judge("cup_stack", cups(scene_object_03=(0.5, 0, 0.1)))["ok"]  # one cup beside the stack
    assert not judge("cup_stack", cups(scene_object_03=(0.4, 0, 0.4)))["ok"]  # one cup held above it
    lying = cups()
    lying.tilted.add("scene_object_02")
    assert not judge("cup_stack", lying)["ok"]


def button_run(*, contact=True, travel=0.02, final=0.0, force=2.0, damage=False):
    telemetry = {"ok": True, "data": {"peak_force_n": force, "contact_force_n": force, "damage": damage}}
    pose = {"ok": True, "data": {"position_m": [0.4, 0.0, 0.2]}}
    return SimpleNamespace(
        privileged={
            "contact_seen_during_action": contact,
            "fixture_cap": {"peak_depression_m": travel, "final_depression_m": final},
            "target_observed": {"centroid_world_m": [0.4, 0.0]},
        },
        session_record={
            "messages": [
                {"role": "tool", "name": "get_force_telemetry", "content": json.dumps(telemetry)},
                {"role": "tool", "name": "get_tcp_pose", "content": json.dumps(pose)},
            ]
        },
    )


@pytest.mark.parametrize(
    "violation",
    [
        {"contact": False},
        {"travel": 0.001},
        {"final": 0.004},
        {"force": 0.0, "travel": 0.001},
        {"travel": 0.0, "contact": True},
    ],
)
def test_button_press(violation):
    assert judge("table_button_press", Scene(), button_run())["ok"]
    assert not judge("table_button_press", Scene(), button_run(**violation))["ok"]
    # A soft-spring cap may never register force; full measured travel with
    # bounded (zero) force is the same ground truth of a press.
    assert judge("table_button_press", Scene(), button_run(force=0.0))["ok"]


def test_an_error_in_a_verifier_is_a_rejection():
    verdict = judge("pick_place", Scene())  # no bodies in this scene
    assert verdict["ok"] is False


def names_in(node):
    return {getattr(n, "id", None) or getattr(n, "attr", None) for n in ast.walk(node)}


@pytest.mark.parametrize("source", POLICY_SOURCES, ids=lambda p: p.stem)
def test_policies_act_on_observations_only(source):
    """Follow every function a policy can call and require that none reads the simulator."""
    tree = ast.parse(source.read_text(encoding="utf-8"))
    functions = {n.name: names_in(n) for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    aliases = {ast.unparse(n.value) for n in tree.body if isinstance(n, ast.Assign) and "POLICY" in names_in(n)}
    methods = {
        m.name for c in tree.body if isinstance(c, ast.ClassDef) for m in c.body if isinstance(m, ast.FunctionDef)
    }
    todo = [n for n in functions if n == "POLICY" or n.startswith("policy_") or n in aliases | methods]
    assert todo
    reachable = set()
    while todo:
        name = todo.pop()
        if name in functions and name not in reachable:
            reachable.add(name)
            todo += functions[name]
    truth = {"engine", "body_pose", "_body_pose", "_body_final_pose", "_contact_with_target"}
    assert {n: functions[n] & truth for n in reachable if functions[n] & truth} == {}


@pytest.mark.parametrize(
    "tool, cube, touched, accepted",
    [
        ((0.31, -0.20, 0.20), (0.3, -0.2, 0.12), False, True),
        ((0.38, -0.20, 0.20), (0.3, -0.2, 0.12), False, False),  # beside it
        ((0.30, -0.20, 0.35), (0.3, -0.2, 0.12), False, False),  # far above it
        ((0.30, -0.20, 0.13), (0.3, -0.2, 0.12), False, False),  # down at the cube
        ((0.32, -0.20, 0.20), (0.32, -0.2, 0.12), False, False),  # pushed the cube, then went over it
        ((0.30, -0.20, 0.20), (0.3, -0.2, 0.12), True, False),  # touched it on the way
    ],
)
def test_reach_cube(tool, cube, touched, accepted):
    scene = Scene(red_cube=cube)
    scene.get_tcp_pose = lambda: {"position": list(tool)}
    result = SimpleNamespace(privileged={"contact_seen_during_action": touched})
    assert judge("reach_cube", scene, result)["ok"] is accepted
