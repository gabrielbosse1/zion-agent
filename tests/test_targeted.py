"""Targeted tasks: every seed is a sound scene, only a finished task passes, and nothing hidden is taught."""

from __future__ import annotations

import json

import mujoco
import numpy as np
import pytest

from helpers import GroundTruthSegmentationProvider, _rle
from zion_agent.perception.base import SegmentationInstance, SegmentationResponse
from zion_agent.training.goals_v2 import verify_goal
from zion_agent.training.reconstruct import merge_parts
from zion_agent.training.sft_formatting import build_sft_sample_set
from zion_agent.training.targeted import cases, takeover
from zion_agent.training.targeted.failures import CATEGORIES, first_mistake, snapshot
from zion_agent.training.targeted.layouts import FAMILIES, FIRST_MINING_SEED, FIRST_TEST_SEED, SCENARIOS, layout
from zion_agent.training.targeted.numbers import unexplained
from zion_agent.training.varied import CaseError


class Outlines(GroundTruthSegmentationProvider):
    """The true outlines of the parts, under any of their names."""

    def __init__(self, case: cases.Case):
        super().__init__(case.runner.app.engine)
        self.case = case

    def _geoms(self, thing: str) -> list[int]:
        model = self.engine.model
        if thing.startswith("drawer") and not thing.endswith("_cabinet"):
            return [g for g in range(model.ngeom) if model.geom(g).name.startswith(f"{thing}_handle")]
        return [g for g in range(model.ngeom) if model.body(int(model.geom_bodyid[g])).name == thing]

    def segment(self, image_rgb, prompts, **options):
        height, width = image_rgb.shape[:2]
        ids, _ = self.engine.render_segmentation(self.camera, width, height)
        found = []
        for prompt in prompts:
            for thing, words in self.case.plan.names.items():
                mask = np.isin(ids, self._geoms(thing))
                if prompt not in words or mask.sum() < 12:
                    continue
                ys, xs = np.nonzero(mask)
                box = [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]
                middle = [float(xs.mean()), float(ys.mean())]
                found.append(
                    SegmentationInstance(len(found), prompt, 0.95, box, int(mask.sum()), middle, mask_rle=_rle(mask))
                )
        return SegmentationResponse(self.name, self.model_id, "mock", list(prompts), found, 1.0, width, height)


def use_outlines(case: cases.Case) -> None:
    provider = Outlines(case)
    case.runner.app.perception._provider = provider
    cameras = case.runner.app.cameras
    for camera in cameras.list_cameras():
        source = cameras.get_source(camera["camera_id"])

        def capture(source=source, take=source.capture, **arguments):
            frame = take(**arguments)
            provider.camera = source.camera_name
            return frame

        source.capture = capture


@pytest.fixture
def open_case(tmp_path):
    """Opens cases and closes them at the end."""
    opened = []

    def start(scenario, seed):
        manager = cases.open_case(layout(scenario, seed), tmp_path / f"{scenario}{seed}", None, use_outlines)
        opened.append(manager)
        return manager.__enter__()

    yield start
    for manager in opened:
        manager.__exit__(None, None, None)


def verdict(case):
    _, result = cases.new_attempt(case)
    return verify_goal(case.runner.app, case.runner.task, result, case.init_pose)


def failed(case):
    return {c["id"] for c in verdict(case)["checks"] if not c["passed"]}


def put(case, name, position, tilt_deg=0.0):
    engine = case.runner.app.engine
    at = int(engine.model.joint(f"{name}_joint").qposadr[0])
    half = np.radians(tilt_deg) / 2
    engine.data.qpos[at : at + 7] = [*position, np.cos(half), np.sin(half), 0.0, 0.0]
    mujoco.mj_forward(engine.model, engine.data)


# -- layouts -------------------------------------------------------------------- #


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_every_seed_gives_its_own_layout_and_the_same_one_again(scenario):
    plans = [layout(scenario, seed) for seed in range(25)]
    assert plans[3] == layout(scenario, 3)
    assert len({p.room for p in plans}) == 3 and len({p.language for p in plans}) == 2
    assert len({repr((p.cell.items, p.cell.drawers, p.cell.buttons, p.cell.hinges, p.cell.look)) for p in plans}) == 25
    for plan in plans:
        assert plan.objective[0] != " " and "{" not in plan.objective and "*" not in plan.objective
        assert {g.part for g in plan.goals} <= {i.name for i in plan.cell.items} | {
            d.name for d in plan.cell.drawers
        } | {b.name for b in plan.cell.buttons} | {h.name for h in plan.cell.hinges}


@pytest.mark.parametrize("scenario", ["in_corner", "raised_bin", "three_colours", "choose_drawer"])
@pytest.mark.slow
def test_the_scene_rests_until_the_robot_acts(open_case, scenario):
    case = open_case(scenario, 2)
    engine, names = case.runner.app.engine, list(case.runner.task["start"])
    engine.settle(1.0)
    moved = [
        np.linalg.norm(engine.data.xpos[engine.model.body(n).id] - case.runner.task["start"][n]["position"])
        for n in names
    ]
    assert max(moved, default=0.0) < 0.002, dict(zip(names, moved, strict=True))
    assert not verdict(case)["ok"]


# -- verifier -------------------------------------------------------------------- #


@pytest.mark.slow
def test_only_an_object_at_rest_inside_its_own_bin_counts(open_case):
    case = open_case("choose_bin", 1)
    engine, (job,) = case.runner.app.engine, case.plan.jobs
    item, place = job
    wrong = next(b.name for b in case.plan.cell.bins if b.name != place)
    there = engine.data.xpos[engine.model.body(place).id].copy()
    height = next(i.size[2] for i in case.plan.cell.items if i.name == item)
    floor = there[2] - next(b.size[2] for b in case.plan.cell.bins if b.name == place) / 2 + 0.004 + height / 2
    assert f"{item}_inside_{place}" in failed(case)

    put(case, item, (there[0], there[1], floor))
    engine.settle(0.5)
    assert verdict(case)["ok"], verdict(case)["checks"]

    other = engine.data.xpos[engine.model.body(wrong).id].copy()
    put(case, item, (other[0], other[1], other[2]))
    assert f"{item}_inside_{place}" in failed(case)
    put(case, item, (there[0], there[1], there[2] + 0.2))  # over the bin, falling
    engine.settle(0.05)
    assert {f"{item}_inside_{place}", f"{item}_released_and_at_rest"} & failed(case)


@pytest.mark.slow
def test_a_bin_that_was_knocked_over_or_pushed_away_does_not_count(open_case):
    case = open_case("one_bin", 3)
    engine, (_, place) = case.runner.app.engine, case.plan.jobs[0]
    start = engine.data.xpos[engine.model.body(place).id].copy()
    put(case, place, (start[0] + 0.1, start[1], start[2]))
    assert "other_things_left_alone" in failed(case)
    put(case, place, start, tilt_deg=60.0)
    assert "bins_upright" in failed(case)


@pytest.mark.slow
def test_an_object_in_the_air_counts_only_between_the_fingers(open_case):
    case = open_case("open_table", 1)
    item = case.plan.goals[0].part
    start = case.runner.task["start"][item]["position"]
    assert failed(case) == {f"{item}_lifted", f"{item}_held_by_both_fingers"}
    put(case, item, (start[0], start[1], start[2] + 0.1))
    assert failed(case) == {f"{item}_held_by_both_fingers"}


@pytest.mark.slow
def test_only_the_right_drawer_at_the_right_opening_counts(open_case):
    case = open_case("choose_drawer", 1)
    engine, right = case.runner.app.engine, case.plan.drawer
    wrong = next(d.name for d in case.plan.cell.drawers if d.name != right)

    def pull(drawer, opening):
        engine.data.qpos[engine.model.joint(f"{drawer}_joint").qposadr[0]] = opening
        mujoco.mj_forward(engine.model, engine.data)

    goal = case.plan.goals[0]
    assert f"{right}_open" in failed(case)
    pull(right, goal.low_m - 0.005)
    assert f"{right}_open" in failed(case)
    pull(right, case.plan.amount_m)
    assert verdict(case)["ok"], verdict(case)["checks"]
    pull(wrong, 0.03)
    assert "other_drawers_left_alone" in failed(case)


# -- examples --------------------------------------------------------------------- #


@pytest.mark.slow
def test_a_solved_case_is_replayed_and_becomes_a_row(tmp_path):
    log = []
    todo = [("one_bin", 3), ("missed_grasp", 1), ("straight_drawer", 1)]
    counts = cases.make_cases(todo, tmp_path / "parts", prepare=use_outlines, log=log.append)
    assert counts == {"made": 3, "there": 0, "failed": 0}, log
    merge_parts(tmp_path / "parts", tmp_path / "sft")
    rows = [json.loads(line) for line in (tmp_path / "sft" / "sft.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {r["label"] for r in rows} == {"one_shot", "recovery"}
    for row in rows:
        about = json.loads((tmp_path / "parts" / row["sample_id"].split("__")[0] / "provenance.json").read_text())
        assert about["replay"]["identical"]
        assert not unexplained(
            row["messages"], set(row["metadata"].get("masked_tool_call_ids") or []), row["objective"]
        )
    samples = build_sft_sample_set(rows)["samples"]
    assert len(samples) == 3
    mistake = next(s for s in samples if "missed_grasp" in s["sample_id"])
    masked = set(mistake["metadata"]["masked_tool_call_ids"])
    taught = {
        c["id"]
        for i in mistake["metadata"]["train_assistant_indices"]
        for c in mistake["messages"][i].get("tool_calls") or []
    }
    assert masked and not masked & taught
    assert cases.make_cases(todo[:1], tmp_path / "parts", prepare=use_outlines)["there"] == 1


def test_seeds_for_practice_and_tests_never_become_examples(tmp_path):
    for seed in (FIRST_MINING_SEED, FIRST_TEST_SEED):
        with pytest.raises(ValueError, match="practice and tests"):
            cases.make_cases([("one_bin", seed)], tmp_path, prepare=use_outlines)
    attempt = {
        "row": {"success": False, "first_mistake": {"call": 0}, "seed": FIRST_TEST_SEED, "task": "targeted_one_bin"}
    }
    with pytest.raises(CaseError, match="never those of the tests"):
        takeover.take_over(attempt, tmp_path, None, model="x", prepare=use_outlines)


def test_a_number_or_colour_without_a_source_is_found():
    seen = {
        "instances": [
            {
                "spatial": {"centroid_world_m": [0.3, 0.1, 0.14], "yaw_deg": 20.0},
                "grasp_suggestion": {"expected_width_m": 0.03},
            }
        ]
    }
    look = {"role": "tool", "content": json.dumps({"ok": True, "tool": "localize_object", "data": seen})}

    def strange(name, arguments, objective="pega o cubo vermelho"):
        call = {"role": "assistant", "tool_calls": [{"id": "c1", "name": name, "arguments": arguments}]}
        return unexplained([look, call], set(), objective)

    assert not strange("move_to_pose", {"x": 0.3, "y": 0.1, "z": 0.2, "approach_yaw_deg": 20.0})
    assert strange("move_to_pose", {"x": 0.33, "y": 0.1, "z": 0.2})
    assert strange("move_to_pose", {"x": 0.3, "y": 0.1, "z": 0.2, "approach_yaw_deg": 35.0})
    assert strange("grasp_object", {"expected_width_m": 0.05})
    assert not strange("grip_by_sight", {"object_prompt": "red cube"})
    assert strange("grip_by_sight", {"object_prompt": "blue cube"})


# -- a model's attempts -------------------------------------------------------------- #


def _call(turn, name, arguments, ok=True, **data):
    return {"turn": turn, "name": name, "arguments": arguments, "ok": ok, "result": {"ok": ok, "data": data}}


@pytest.mark.slow
def test_the_first_wrong_decision_is_named(open_case):
    drawer = open_case("straight_drawer", 1)
    state = snapshot(drawer)
    x, y, z = state["where"]["drawer_1"]
    look = _call(0, "localize_object", {}, instances=[{"spatial": {"centroid_world_m": [x, y, z]}}])
    trace = [look, _call(1, "move_to_pose", {"x": x, "y": y, "z": z}), _call(2, "plug_in", {"direction": [0, 0, -1]})]
    found = first_mistake(drawer, trace, [state] * 4, True)
    assert (found["category"], found["call"]) == ("sequencing", 2)
    trace[2] = _call(2, "pull_part", {"direction": [0.0, 0.0, 1.0], "distance_m": 0.05})
    assert first_mistake(drawer, trace, [state] * 4, True)["category"] == "approach"

    box = open_case("one_bin", 1)
    state = {**snapshot(box), "held": "item_1"}
    x, y, z = state["where"]["item_1"]
    look = _call(0, "localize_object", {}, instances=[{"spatial": {"centroid_world_m": [x, y, z]}}])
    there = _call(1, "move_to_pose", {"x": x - 0.15, "y": y, "z": 0.2})
    assert first_mistake(box, [look, there], [state] * 3, True)["category"] == "detection"  # it never found the bin
    idle = {**state, "held": ""}
    assert first_mistake(box, [look], [idle] * 2, True)["category"] == "completion"
    again = _call(1, "grip_by_sight", {"object_prompt": "x"}, held=False)
    twice = first_mistake(box, [look, again, {**again, "turn": 2}], [idle] * 4, False)
    assert twice["category"] == "recovery" and {twice["category"]} <= set(CATEGORIES)


@pytest.mark.slow
def test_a_model_plays_a_case_and_the_teacher_takes_over(tmp_path):
    """An attempt that goes beside the object is repeated, corrected, verified and replayed."""
    from zion_agent.training.tool_env import ToolTaskEnvironment

    seed = FIRST_MINING_SEED + 1
    with ToolTaskEnvironment(
        "targeted_one_bin", render_width=320, render_height=240, data_dir=tmp_path / "env", allow_test_provider=True
    ) as env:
        start = env.reset(task_id="targeted_one_bin", seed=seed)
        assert start["variant_id"].endswith(f"_{seed:05d}") and start["scene"].startswith("cell_")
        use_outlines(env._case)
        item = env._case.plan.names["item_1"][0]
        wrong = [("localize_object", {"camera": "overhead", "prompts": [item]}), ("move_to_pose", {"x": 0.25, "y": 0.0, "z": 0.24, "approach_pitch_deg": 135.0, "approach_yaw_deg": 0.0})]  # fmt: skip
        trace = []
        for turn, (name, arguments) in enumerate(wrong):
            answer = env.step([{"id": f"g{turn}_0", "name": name, "arguments": arguments}], assistant_text="Plan: try.")
            trace.append(
                {"turn": turn, "name": name, "arguments": arguments, "ok": True, "result": answer["results"][0]}
            )
        assert not env.verify()["success"]
        mistake = env.diagnose(trace, True)
        assert mistake["call"] == 1 and mistake["category"] == "localization"
    attempt = {
        "row": {"success": False, "seed": seed, "task": "targeted_one_bin", "first_mistake": mistake},
        "answers": ["Plan: try.", "Plan: try."], "trace": trace,
    }  # fmt: skip
    row = takeover.take_over(attempt, tmp_path / "parts", None, model="test", prepare=use_outlines)
    assert row["label"] == "recovery" and row["mistakes"] >= 2
    about = json.loads((tmp_path / "parts" / row["case"] / "provenance.json").read_text())
    assert about["targeted"]["taken_over"]["category"] == "localization"


def test_portuguese_teacher_templates_cover_plans_and_finals():
    from zion_agent.training.targeted.language import localize_assistant, localize_final, localize_plan

    assert localize_plan("Inspect the robot: capabilities and limits.") == "Inspecione o robô: capacidades e limites."
    assert localize_plan("Pick up the red cube.") == "Pegue o cubo vermelho."
    assert localize_plan("Open the fingers a little wider than the blue handle.") == (
        "Abra os dedos um pouco mais que o puxador azul."
    )
    assert localize_plan("Check that the red cube is in the blue open box.") == (
        "Verifique que o cubo vermelho está dentro da caixa aberta azul."
    )
    assert localize_assistant("Plan: Inspect the robot: capabilities and limits.", has_calls=True) == (
        "Plan: Inspecione o robô: capacidades e limites."
    )
    assert localize_final("The red cube is in the blue open box. The last picture shows it there.") == (
        "O cubo vermelho está dentro da caixa aberta azul. A última imagem mostra isso."
    )
    assert localize_final("The drawer is open: its handle came out by 5.0 cm.") == (
        "A gaveta está aberta: o puxador saiu 5.0 cm."
    )
    assert localize_final("The drawer is closed: the blue handle cabinet moved back by 4.5 cm.") == (
        "A gaveta está fechada: o armário com puxador azul voltou 4.5 cm."
    )
    negative = "Olhei a mesa e não encontrei o cubo vermelho; não há cubo vermelho na vista."
    assert localize_assistant(negative, has_calls=False) == negative


def test_a_scene_that_cannot_start_fails_with_the_real_error(tmp_path, monkeypatch):
    """app.start() swallows robot failures for the UI; scene_runner must surface them.

    Regression: batch runs died with "'NoneType' object has no attribute 'arm_names'"
    whenever simulation startup failed (for example file descriptors or GL contexts
    exhausted after many cases in one process), hiding the underlying error.
    """
    from zion_agent.app import HarnessApp
    from zion_agent.training.recording import scene_runner

    def broken_start(self) -> None:  # the real start() also just records the error
        self.robot_error = "probe failure: engine could not be created"
        self.robot_error_traceback = (
            "Traceback (most recent call last):\nValueError: probe failure: engine could not be created"
        )

    monkeypatch.setattr(HarnessApp, "start", broken_start)
    with pytest.raises(RuntimeError) as excinfo:
        with scene_runner("choose_drawer", tmp_path):
            pass
    message = str(excinfo.value)
    assert message.startswith("simulation did not start for scene 'choose_drawer': probe failure")
    assert "ValueError: probe failure" in message  # the traceback tail travels with the error


def test_scene_variation_without_an_engine_says_so():
    """The original crash site: move_arms on a missing engine must not be an AttributeError."""
    from zion_agent.training.variation import SceneVariation, VariationSettings, draw

    change = draw(7, ["overhead"], VariationSettings(start_noise_deg=3.0))
    with pytest.raises(RuntimeError, match="no simulation engine"):
        SceneVariation(None).move_arms(change)


def test_the_families_of_the_request_are_all_there():
    assert list(FAMILIES) == ["grasp", "bin", "drawer", "recover", "sort", "select", "precision", "contact", "negative"]
    assert all(len(makes) >= 2 for makes in FAMILIES.values())
    assert {
        "close_drawer",
        "open_close_drawer",
        "open_insert_close",
        "stack_two",
        "pick_bigger",
        "press_button",
        "missing_object",
    } <= set(SCENARIOS)
