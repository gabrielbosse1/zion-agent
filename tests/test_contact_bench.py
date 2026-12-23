"""The contact bench: five fixtures that only move when the robot pushes, pulls or turns them."""

import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from zion_agent.training.goals_v2 import verify_goal
from zion_agent.training.task_plugins._bench import FIXTURES, HUES, painted
from zion_agent.training.tasks_v2 import TASKS_V2

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "src/zion_agent/sim/assets/scene_contact_bench.xml"

# Task, the tool that has to do the work, and a joint value that solves the task.
SOLVED = [
    ("bench_stop_button", "press_part", 0.008),
    ("bench_knob", "turn_part", math.radians(39.0)),
    ("bench_drawer", "pull_part", 0.05),
    ("bench_cover", "slide_contact", 0.034),
    ("bench_plug", "pull_test", 0.0115),
]


@pytest.fixture(scope="module")
def model():
    return mujoco.MjModel.from_xml_path(str(SCENE))


def verdict(model, task_id, joints, tool, *, ok=True, force=4.0, overload=False):
    data = mujoco.MjData(model)
    for name, value in joints.items():
        data.qpos[model.joint(f"{name}_joint").qposadr[0]] = value
    calls = [
        (tool, {"ok": ok, "result": "done"}),
        ("get_force_telemetry", {"peak_force_n": force, "contact_force_n": 0.0, "overload": overload}),
    ]
    messages = [{"role": "tool", "name": name, "content": json.dumps({"ok": True, "data": out})} for name, out in calls]
    turns = [{"calls": [{"name": name, "arguments": {}}]} for name, _ in calls]
    result = SimpleNamespace(privileged={}, turns=turns, session_record={"messages": messages})
    app = SimpleNamespace(engine=SimpleNamespace(model=model, data=data))
    return verify_goal(app, {**TASKS_V2[task_id], "task_id": task_id}, result, None)


@pytest.mark.parametrize("task_id, tool, solved", SOLVED)
def test_the_verifier_wants_the_fixture_moved_by_the_right_skill(model, task_id, tool, solved):
    fixture = task_id.removeprefix("bench_")
    other = next(f for f in FIXTURES if f != fixture)
    assert verdict(model, task_id, {fixture: solved}, tool)["ok"]
    assert not verdict(model, task_id, {}, tool)["ok"]
    assert not verdict(model, task_id, {fixture: 0.5 * solved}, tool)["ok"]
    assert not verdict(model, task_id, {fixture: solved}, tool, ok=False)["ok"]
    assert not verdict(model, task_id, {fixture: solved}, "move_linear")["ok"]
    assert not verdict(model, task_id, {fixture: solved, other: 0.01}, tool)["ok"]
    assert not verdict(model, task_id, {fixture: solved}, tool, overload=True)["ok"]


@pytest.mark.parametrize("fixture, friction", [("drawer", 3.0), ("plug", 3.5), ("stop_button", 3.0)])
def test_friction_holds_a_fixture_until_the_push_exceeds_it(model, fixture, friction):
    data = mujoco.MjData(model)
    joint = model.joint(f"{fixture}_joint")
    for push, moves in ((0.8 * friction, False), (1.5 * friction, True)):
        mujoco.mj_resetData(model, data)
        data.qfrc_applied[joint.dofadr[0]] = push
        mujoco.mj_step(model, data, 500)
        travel = data.qpos[joint.qposadr[0]]
        assert travel > 0.002 if moves else travel < 1e-4


def test_each_paint_is_told_from_the_others(model):
    paint = {
        "stop_button": "red",
        "plug": "orange",
        "drawer": "green",
        "cover": "blue",
        "knob": "purple",
    }
    assert set(paint) == set(FIXTURES) and set(paint.values()) == set(HUES)
    for fixture, color in paint.items():
        geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == model.body(fixture).id]
        rgba = [model.mat_rgba[model.geom_matid[g]][:3] for g in geoms]
        swatch = (np.asarray(rgba)[None] * 255).astype(np.uint8)
        assert {c for c in HUES if painted(swatch, c).any()} == {color}


def test_the_scene_file_is_what_the_generator_writes(tmp_path):
    spec = importlib.util.spec_from_file_location("bench", ROOT / "scripts/assets/build_contact_bench.py")
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    assert bench.build() == SCENE.read_text(encoding="utf-8")
