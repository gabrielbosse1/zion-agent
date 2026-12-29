"""The scripted expert solves changed scenes from tool results alone, and only verified cases become rows."""

from __future__ import annotations

import json
from collections import Counter

import numpy as np
import pytest

from helpers import GroundTruthSegmentationProvider, _rle
from zion_agent.perception.base import SegmentationInstance, SegmentationResponse
from zion_agent.training import varied
from zion_agent.training.reconstruct import merge_parts
from zion_agent.training.sft_formatting import build_sft_sample_set, compact_tool_result


class CaseOutlines(GroundTruthSegmentationProvider):
    """The true outlines of the things that a case names, for its first or its plainer phrase."""

    only_plain = False

    def __init__(self, stage: varied.Stage):
        super().__init__(stage.engine)
        self.stage = stage

    def segment(self, image_rgb, prompts, **options):
        height, width = image_rgb.shape[:2]
        ids, _ = self.engine.render_segmentation(self.camera, width, height)
        found = []
        for prompt in prompts:
            for thing, phrases in self.stage.case.names.items():
                mask = np.isin(ids, self.stage.zone(thing) if thing in varied.ZONES else self.stage.geoms(thing))
                if prompt not in (phrases[1:] if self.only_plain else phrases) or mask.sum() < 12:
                    continue
                ys, xs = np.nonzero(mask)
                box = [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]
                middle = [float(xs.mean()), float(ys.mean())]
                found.append(
                    SegmentationInstance(len(found), prompt, 0.95, box, int(mask.sum()), middle, mask_rle=_rle(mask))
                )
        return SegmentationResponse(self.name, self.model_id, "mock", list(prompts), found, 1.0, width, height)


def _use_outlines(stage: varied.Stage, **settings) -> None:
    provider = CaseOutlines(stage)
    vars(provider).update(settings)
    stage.runner.app.perception._provider = provider
    cameras = stage.runner.app.cameras
    for camera in cameras.list_cameras():
        source = cameras.get_source(camera["camera_id"])

        def capture(source=source, take=source.capture, **arguments):
            frame = take(**arguments)
            provider.camera = source.camera_name
            return frame

        source.capture = capture


def _rows(parts, out):
    merge_parts(parts, out)
    return [json.loads(line) for line in (out / "sft.jsonl").read_text(encoding="utf-8").splitlines()]


def test_the_skills_keep_their_shares_and_every_seed_is_another_case():
    cases = varied.plan_cases(200)
    counts = Counter(name for name, _ in cases)
    assert len({seed for _, seed in cases}) == 200
    whole = sum(skill.share for skill in varied.SKILLS.values())
    assert all(abs(counts[name] - 200 * skill.share / whole) <= 1 for name, skill in varied.SKILLS.items())
    # The first part of a run is already a good mixture, so it can be used while the rest is made.
    assert set(varied.SKILLS) == {name for name, _ in cases[:30]}


def test_seeds_for_tests_never_become_training_rows(tmp_path):
    with pytest.raises(ValueError, match="for tests"):
        varied.make_cases([("reach", varied.FIRST_TEST_SEED)], tmp_path, prepare=_use_outlines)


def test_rows_from_changed_scenes(tmp_path):
    parts = tmp_path / "parts"
    log = []
    cases = [("reach", 0), ("reach", 2), ("stop_button", 0), ("stop_button", 1)]
    counts = varied.make_cases(cases, parts, prepare=_use_outlines, log=log.append)
    assert counts == {"made": 4, "there": 0, "failed": 0}, log
    # Every coordinate lies near a position that the model was shown before.
    assert all(row["cartesian_targets"] == row["near_shown_position"] > 0 for row in log)
    assert varied.make_cases(cases, parts, prepare=_use_outlines)["there"] == 4

    rows = _rows(parts, tmp_path / "sft")
    targets = [
        tuple(c["arguments"][k] for k in "xy")
        for r in rows
        for m in r["messages"]
        for c in m.get("tool_calls") or []
        if c["name"] == "move_to_pose"
    ]
    assert len(set(targets)) == len(targets)
    # The objective was drawn with the scene, so nothing may reword it.
    samples = build_sft_sample_set(rows)["samples"]
    assert sorted(s["messages"][1]["content"] for s in samples) == sorted(f"Objective: {r['objective']}" for r in rows)


def test_the_gripper_goes_down_to_a_place(tmp_path):
    log = []
    cases = [("go_to", seed) for seed in range(6)]
    counts = varied.make_cases(cases, tmp_path / "parts", prepare=_use_outlines, log=log.append)
    assert counts["made"] >= 5, log


def test_a_failed_search_is_shown_but_not_learned(tmp_path):
    counts = varied.make_cases(
        [("reach", 4)], tmp_path / "parts", prepare=lambda stage: _use_outlines(stage, only_plain=True)
    )
    assert counts["made"] == 1
    (row,) = _rows(tmp_path / "parts", tmp_path / "sft")
    searches = [c for m in row["messages"] for c in m.get("tool_calls") or [] if c["name"] == "localize_object"]
    assert row["label"] == "recovery"
    assert row["metadata"]["masked_tool_call_ids"] == [c["id"] for c in searches[:-1]]
    assert searches[0]["arguments"]["prompts"] != searches[-1]["arguments"]["prompts"]


def test_a_model_can_be_tested_in_changed_scenes(tmp_path):
    from zion_agent.training.tool_env import ToolTaskEnvironment

    with ToolTaskEnvironment(
        "varied_lift", render_width=320, render_height=240, data_dir=tmp_path, allow_test_provider=True
    ) as env:
        for skill in ("lift", "table_button"):
            start = env.reset(task_id=f"varied_{skill}", seed=varied.FIRST_TEST_SEED + 1)
            assert start["variant_id"] == f"varied_{skill}_10001" and start["scene"] in varied.SKILLS[skill].scenes
            assert not env.verify()["success"] and env.progress() < 0.1
            _use_outlines(env._stage)
            numbers = iter(range(1000))

            def turn(session, calls, text, env=env, numbers=numbers):  # as a model's calls arrive
                env.step(
                    [{"id": f"c{next(numbers)}", "name": n, "arguments": a} for n, a in calls], assistant_text=text
                )

            env.runner._turn = turn
            text = varied.SKILLS[skill].act(varied.Expert(env.runner, env._stage.case, env.session))
            assert text and env.verify()["success"]
        # Practice never sees a scene of a test.
        assert 5000 <= env.reset(task_id="varied_reach", seed=123_456_789)["seeds"]["scene_seed"] < 10_000
        assert env.reset(task_id="pick_place", seed=1)["objective"] != start["objective"] and env._stage is None


def test_the_button_behind_the_arm_needs_another_yaw(tmp_path):
    from zion_agent.training.tool_env import ToolTaskEnvironment

    env = ToolTaskEnvironment("varied_table_button", data_dir=tmp_path, allow_test_provider=True)
    try:
        env.reset(task_id="varied_table_button", seed=10000)
        x, y, z = map(float, env.runner.app.engine.data.geom("fixture_01__button_cap_col").xpos)

        def go(pitch, yaw):
            pose = {"x": x, "y": y, "z": z + 0.06, "approach_pitch_deg": pitch, "approach_yaw_deg": yaw}
            return env.step([{"id": "c", "name": "move_to_pose", "arguments": pose}])["results"][0]

        refused = go(135, 0)
        answer = json.loads(compact_tool_result({**refused, "tool": "move_to_pose"}))
        assert (
            answer["ok"] is False and "approach_pitch_deg=135 and approach_yaw_deg=180" in answer["data"]["message"]
        ), answer
        assert json.loads(compact_tool_result({**go(135, 180), "tool": "move_to_pose"}))["ok"] is True
        steep = go(180, 0)["data"]["message"]
        assert "approach_pitch_deg=135 and approach_yaw_deg=180" in steep, steep
        assert env.runner.app.cameras.resolve("overhead").endswith("cam_overhead")
    finally:
        env.close()
