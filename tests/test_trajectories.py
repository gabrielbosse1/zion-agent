"""Committed trajectories: structure, separate validity of each layer, and no leaked answers."""

from __future__ import annotations

import json
import random

import numpy as np
import pytest

from zion_agent import rng
from zion_agent.training import trajectories as store
from zion_agent.training.dataset_v2 import carrying_calls
from zion_agent.training.qwen35_chat import default_full_tools
from zion_agent.training.reconstruct import grounding
from zion_agent.training.tasks_v2 import TASKS_V2

RECORDS = store.load_all()


@pytest.mark.parametrize("record", RECORDS, ids=lambda r: r["task_id"])
def test_committed_trajectory(record):
    task = TASKS_V2[record["task_id"]]
    assert store.validate(record) == []
    assert not task.get("held_out")
    assert record["objective"] == task["objective"]
    assert record["verification"]["outcome"] == "success"
    assert {"observation_only", "stopped_half_way"} <= set(record["verification"]["rejected_variants"])
    schemas = {t["function"]["name"]: t["function"]["parameters"]["properties"] for t in default_full_tools()}
    for turn in record["turns"]:
        for call in turn["calls"]:
            assert call["name"] in schemas, "the deployed registry does not offer this tool"
            views = call["arguments"].get("cameras") or []
            assert len(views) == len(set(views)), "the same camera twice shows nothing new"
    said = json.dumps([record["turns"], record["final_text"]])
    assert task["target_body"] not in said or task["target_body"] in record["objective"]
    assert "scene_object_" not in said and "/home/" not in said


# Calls in the committed demonstrations that do not match the deployed schema, as (tool, problem, argument).
# They are data defects, found by checking every call against the schema. They are pinned here so that
# the list can only shrink deliberately: fixing one means removing it, and a new one fails this test.
KNOWN_SCHEMA_DEFECTS = {
    ("solve_ik", "extra", "position"): 2,
    ("localize_object", "extra", "object_prompt"): 3,
    ("localize_object", "missing", "prompts"): 3,
    ("solve_ik", "missing", "x"): 2,
    ("solve_ik", "missing", "y"): 2,
    ("solve_ik", "missing", "z"): 2,
    ("grasp_object", "extra", "width"): 1,
    ("turn_part", "extra", "angle"): 1,
    ("turn_part", "missing", "angle_deg"): 1,
    ("move_to_joints", "extra", "joint_positions_deg"): 1,
    ("move_to_joints", "missing", "positions"): 1,
    ("move_relative", "missing", "dx"): 1,
    ("move_relative", "missing", "dy"): 1,
    ("set_gripper", "extra", "position"): 1,
    ("set_gripper", "missing", "open_percent"): 1,
}


def test_recorded_arguments_match_the_deployed_schema_except_the_known_defects():
    """Every call is checked against the schema the model is shown.

    ``robot`` is the runtime's arm selector: a one-arm robot has nothing to choose, so the schema does not
    list it, and the runtime accepts it anyway.
    """
    from collections import Counter

    schemas = {t["function"]["name"]: t["function"]["parameters"] for t in default_full_tools()}
    found: Counter = Counter()
    for record in RECORDS:
        for turn in record["turns"]:
            for call in turn["calls"]:
                spec = schemas[call["name"]]
                for key in set(call["arguments"]) - set(spec.get("properties", {})) - {"robot"}:
                    found[(call["name"], "extra", key)] += 1
                for key in set(spec.get("required", [])) - set(call["arguments"]):
                    found[(call["name"], "missing", key)] += 1
    assert dict(found) == KNOWN_SCHEMA_DEFECTS


BASE = dict.fromkeys((*store.TRAJECTORY_KEYS, *store.OBSERVATION_KEYS, *store.SAMPLE_KEYS), "a")


@pytest.mark.parametrize(
    "keys, trajectory, observation, sample",
    [
        ((), True, True, True),
        (store.SAMPLE_KEYS, True, True, False),
        (store.OBSERVATION_KEYS, True, False, False),
        (store.TRAJECTORY_KEYS, False, False, False),
    ],
)
def test_a_change_only_invalidates_its_own_layer_and_those_above(keys, trajectory, observation, sample):
    for key in keys or ("nothing",):
        verdict = store.assess(BASE, {**BASE, **({key: "b"} if keys else {})})
        assert (verdict.trajectory == store.VALID) is trajectory, key
        assert (verdict.observation == store.VALID) is observation, key
        assert (verdict.sample == store.VALID) is sample, key


def test_prompt_and_rendering_changes_keep_trajectories():
    for key in ("prompt", "tool_text", "rendering", "perception"):
        assert key not in store.TRAJECTORY_KEYS


def test_streams_are_independent_and_leave_global_state_alone():
    random.seed(1)
    np.random.seed(1)
    before = random.getstate(), np.random.get_state()[1].tolist()
    alone = rng.generator(7, "scene", "a").random(4)
    other = rng.generator(7, "scene", "b")
    other.random(100)
    again = rng.generator(7, "scene", "a").random(4)
    assert alone.tolist() == again.tolist()
    assert other.random() not in alone
    assert (random.getstate(), np.random.get_state()[1].tolist()) == before
    with pytest.raises(ValueError):
        rng.derive_seed(7)


def test_grounding_needs_the_position_to_be_seen_first():
    def call(x):
        return {"role": "assistant", "tool_calls": [{"name": "solve_ik", "arguments": {"x": x, "y": 0.0, "z": 0.1}}]}

    result = {"ok": True, "tool": "get_tcp_pose", "data": {"position_m": [0.4, 0.0, 0.1]}}
    seen = {"role": "tool", "name": "get_tcp_pose", "content": json.dumps(result)}
    assert grounding([seen, call(0.41)]) == {"cartesian_targets": 1, "near_shown_position": 1}
    assert grounding([call(0.41), seen]) == {"cartesian_targets": 1, "near_shown_position": 0}
    assert grounding([seen, call(0.7)]) == {"cartesian_targets": 1, "near_shown_position": 0}


def test_motions_that_carry_an_object_are_never_shortened():
    names = [
        "move_linear",
        "grasp_object",
        "solve_ik",
        "move_linear",
        "move_linear",
        "set_gripper",
        "move_home",
        "move_ready",
    ]
    calls = [{"name": n, "arguments": {"robot": "right"}} for n in names]
    other = {"name": "move_linear", "arguments": {"robot": "left"}}
    assert carrying_calls([*calls[:4], other, *calls[4:]]) == {1, 3, 5, 6, 7}


def test_code_has_the_same_fingerprint_from_python_3_12_on(tmp_path):
    """Data rebuilt with one Python version must stay valid in another. The value is from Python 3.12."""
    source = tmp_path / "code.py"
    source.write_text(
        '"""Text."""\n\n\ndef f(a, *, b=()):\n    """More."""\n    return [a, {}, g()]\n\n\nclass C:\n    pass\n'
    )
    assert store._code_digest([source]) == "be18f5ed223617bbacdd"
