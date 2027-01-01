"""Admission uses replay and the independent verifier, not the model's claim."""

from __future__ import annotations

import json
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from zion_agent.training import reconstruct, recording, trajectories
from zion_agent.training.dataset_v2 import AttemptResult, seeds_for_task
from zion_agent.training.tasks_v2 import TASKS_V2

TASK_ID = "pick_place"
FINAL_TEXT = "I believe the part is in the box."


@pytest.fixture
def demonstration(monkeypatch, tmp_path):
    # Load reconstruction before patching recording so it keeps the real runner.
    assert reconstruct.task_runner is recording.task_runner
    task = {"task_id": TASK_ID, **TASKS_V2[TASK_ID]}
    seeds = seeds_for_task(task, attempt_index=4)
    turns = [
        {"text": text, "calls": [{"name": name, "arguments": {}, "id": str(i)} for name in names]}
        for i, (text, names) in enumerate(
            [
                (
                    "Inspect the workspace.",
                    ("get_robot_capabilities", "get_robot_state", "get_depth_map", "localize_object"),
                ),
                ("Check the move.", ("solve_ik", "check_collision", "move_to_joints", "set_gripper")),
                ("Check the result.", ("get_image", "get_tcp_pose", "get_force_telemetry")),
            ]
        )
    ]
    sam = Mock()
    status = {"is_sam31": True, "available": True, "name": "SAM 3.1"}
    app = SimpleNamespace(
        perception=SimpleNamespace(status=lambda: status),
        engine=SimpleNamespace(model=SimpleNamespace(opt=SimpleNamespace(timestep=0.001))),
    )
    runner = SimpleNamespace(app=app, task_id=TASK_ID, task=task, tool_definitions=list, reset_and_seed=Mock())

    @contextmanager
    def task_runner(task_id, work_dir, *, sam):
        assert task_id == TASK_ID and work_dir == tmp_path and sam is not None
        yield runner

    replays = []
    controls = SimpleNamespace(success=True, independent=True, drift=None, bad_negative=None, detection=True)
    verification = {
        "verified": True,
        "independent": True,
        "outcome": "success",
        "checks": [{"id": "placed_part", "passed": True}],
        "metrics": {"distance_m": 0.01},
    }

    def replay(received_runner, replayed, exact_seeds, *, final_text=None):
        assert received_runner is runner and exact_seeds == seeds
        replays.append(replayed)
        result = AttemptResult(TASK_ID, task["objective"], {}, dict(exact_seeds), "front")
        if final_text is None:
            result.success = len(replays) == controls.bad_negative
            return result
        assert final_text == FINAL_TEXT
        index = len(replays)
        frame = tmp_path / f"frame-{index}.png"
        if controls.drift != "missing":
            frame.write_bytes(b"different pixels" if controls.drift == "images" and index == 2 else b"same pixels")
        result.session_record = {
            "messages": [
                {
                    "role": "tool",
                    "name": "localize_object",
                    "content": json.dumps(
                        {
                            "data": {
                                "prompts": ["part"],
                                "instances": [{"spatial": {"centroid_world_m": [0.4, 0.0, 0.1]}}]
                                if controls.detection
                                else [],
                            }
                        }
                    ),
                },
                {
                    "role": "user",
                    "content": "Changed" if controls.drift == "messages" and index == 2 else "Image",
                    "images": [{"path": str(frame)}],
                },
            ]
        }
        result.success = controls.success
        result.failure_reason = "not physically placed" if not result.success else ""
        result.privileged["verification"] = {**verification, "independent": controls.independent}
        return result

    goal_pose = {"positions": {"part1": [0, 0, 0], "part2": [1, 0, 0]}}
    reset_goal = Mock(return_value=goal_pose)
    undo_verifier = Mock(return_value={"outcome": "failure"})
    monkeypatch.setattr(recording, "task_runner", task_runner)
    monkeypatch.setattr(recording, "replay_turns", replay)
    monkeypatch.setattr(recording, "_initial_goal_pose", reset_goal)
    monkeypatch.setattr(recording, "verify_attempt", undo_verifier)
    monkeypatch.setattr(
        recording, "current_fingerprints", lambda *a: dict.fromkeys(trajectories.TRAJECTORY_KEYS, "hash")
    )

    def admit():
        return recording.admit_model_demonstration(
            TASK_ID, turns, seeds, tmp_path, sam, model="test-model", final_text=FINAL_TEXT
        )

    return SimpleNamespace(
        admit=admit,
        controls=controls,
        replays=replays,
        status=status,
        seeds=seeds,
        turns=turns,
        runner=runner,
        reset_goal=reset_goal,
        undo_verifier=undo_verifier,
        goal_pose=goal_pose,
    )


def test_model_demonstration_keeps_public_turns_and_uses_replay_verdict(demonstration):
    d = demonstration
    record = d.admit()
    assert trajectories.validate(record) == []
    assert record["source"] == "model_demonstration"
    assert record["provenance"]["model"] == "test-model"
    assert record["trajectory_id"].startswith(f"{TASK_ID}__model_demonstration_")
    assert record["seeds"] == d.seeds
    assert record["final_text"] == FINAL_TEXT
    assert record["turns"] == recording.strip_turns(d.turns) == d.replays[0] == d.replays[1]
    assert len(d.replays) == 4
    assert record["verification"] == {
        "outcome": "success",
        "checks": ["placed_part"],
        "metrics": {"distance_m": 0.01},
        "rejected_variants": ["result_undone", "observation_only", "stopped_half_way"],
    }
    d.runner.reset_and_seed.assert_called_once_with(d.seeds)
    d.reset_goal.assert_called_once_with(d.runner.app, d.runner.task)
    assert d.undo_verifier.call_args.args[-1] == d.goal_pose


@pytest.mark.parametrize("drift", ["images", "messages", "missing"])
def test_model_demonstration_rejects_changed_or_missing_replay_evidence(demonstration, drift):
    demonstration.controls.drift = drift
    with pytest.raises(recording.RecordingError, match="messages or images were not identical"):
        demonstration.admit()


@pytest.mark.parametrize("gate", ["success", "independent", "detection"])
def test_model_answer_cannot_replace_physical_verification_or_perception(demonstration, gate):
    setattr(demonstration.controls, gate, False)
    with pytest.raises(recording.RecordingError, match="replay rejected|no instance found"):
        demonstration.admit()


@pytest.mark.parametrize("variant", ["result_undone", "observation_only", "stopped_half_way"])
def test_model_demonstration_rejects_an_accepting_negative_control(demonstration, variant):
    if variant == "result_undone":
        demonstration.undo_verifier.return_value = {"outcome": "success"}
    else:
        demonstration.controls.bad_negative = 3 if variant == "observation_only" else 4
    with pytest.raises(recording.RecordingError, match="result was undone" if variant == "result_undone" else variant):
        demonstration.admit()


def test_model_demonstration_requires_sam31(demonstration):
    demonstration.status.update(is_sam31=False, name="fallback_colour")
    with pytest.raises(recording.RecordingError, match="SAM 3.1"):
        demonstration.admit()
    assert not demonstration.replays


def test_model_demonstration_rejects_wrong_task_seeds(demonstration):
    demonstration.seeds["scene_seed"] += 1
    with pytest.raises(recording.RecordingError, match="exact task seeds"):
        demonstration.admit()
    assert not demonstration.replays


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"name": "reset_simulation"}, "deployed registry"),
        ({"arguments": {"teleport": True}}, "arguments the deployed schema does not list"),
        ({"arguments": {"camera": "/home/example/image.png"}}, "non-public information"),
    ],
)
def test_model_demonstration_rejects_non_public_calls(demonstration, change, error):
    demonstration.turns[0]["calls"][-1].update(change)
    with pytest.raises(recording.RecordingError, match=error):
        demonstration.admit()
    assert not demonstration.replays
