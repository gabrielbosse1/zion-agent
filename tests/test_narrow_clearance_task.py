"""Exercise the clearance task in MuJoCo without a renderer or SAM weights."""

from __future__ import annotations

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from zion_agent.app import HarnessApp
from zion_agent.sim.scenes import get_scene
from zion_agent.training.goals_v2 import GoalPolicy, verify_goal
from zion_agent.training.task_plugins.narrow_clearance_pick import POLICY
from zion_agent.training.tasks_v2 import TASKS_V2

pytestmark = pytest.mark.integration
_TASK = "narrow_clearance_pick"
_TARGET = "scene_object_04"


def _final(app, task, start):
    return verify_goal(app, task, None, start)


def _passed(outcome, check_id):
    return next(check["passed"] for check in outcome["checks"] if check["id"] == check_id)


def _run_policy(app, task):
    def turn(_session, calls, _text):
        results = []
        for name, args in calls:
            if name == "get_perception_status":
                # Only the perception responses are substituted in this test.
                results.append({"ok": True, "data": {"status": {"is_sam31": True}}})
            elif name == "localize_object":
                assert args["prompts"] == [task["target_prompt"]]
                results.append(
                    {
                        "ok": True,
                        "data": {
                            "instances": [
                                {
                                    "label": task["target_prompt"],
                                    "spatial": {
                                        "valid": True,
                                        "bbox_3d_min_m": [0.300, -0.020, 0.134],
                                        "bbox_3d_max_m": [0.340, 0.020, 0.146],
                                    },
                                }
                            ]
                        },
                    }
                )
            else:
                response = app.call_tool(name, args)
                results.append({"name": name, "ok": response.ok, "data": response.data, "error": response.error})
        return results

    runner = SimpleNamespace(task=task, _turn=turn)
    return POLICY(GoalPolicy(runner, None, {}, {}, {}, SimpleNamespace(privileged={}), None))


@pytest.fixture
def physical_hold(make_config):
    cfg = make_config(robot=f"sim://rebot_b601_rs/{_TASK}")
    cfg.vla.backend = "none"
    app = HarnessApp(cfg)
    app.start()
    try:
        task = {**TASKS_V2[_TASK], "task_id": _TASK}
        start = app.engine.body_pose(_TARGET)
        assert _run_policy(app, task) == (True, "")
        # Verify a copy so negative tests can modify it without driving the robot.
        model = app.engine.model
        final = mujoco.MjData(model)
        mujoco.mj_copyData(final, model, app.engine.data)
        app_for_verifier = SimpleNamespace(engine=SimpleNamespace(model=model, data=final))
        yield app_for_verifier, task, start
    finally:
        app.shutdown()


def test_registered_policy_physically_holds_target_above_flanks(physical_hold):
    app, task, start = physical_hold
    outcome = _final(app, task, start)
    assert outcome["ok"], outcome
    assert outcome["metrics"]["pad_upward_force_n"] == pytest.approx(0.022 * 9.81, rel=0.10)


@pytest.mark.parametrize("mode", ["air", "one_pad", "fast", "tilt_below_flank"])
def test_rejects_incomplete_or_unstable_lifts(physical_hold, mode):
    app, task, start = physical_hold
    model, data = app.engine.model, app.engine.data
    joint = model.body(_TARGET).jntadr[0]
    addr = model.jnt_qposadr[joint]
    if mode == "air":
        data.qpos[addr + 2] += 0.10
        failed = "held_by_both_pads"
    elif mode == "one_pad":
        data.qpos[addr + 1] += 0.0015
        failed = "held_by_both_pads"
    elif mode == "fast":
        data.qvel[model.jnt_dofadr[joint] + 2] = 0.12
        failed = "held_still"
    else:
        # Centre stays above the flank but the cylinder's underside is below it.
        data.qpos[addr + 2] = 0.186
        data.qpos[addr + 3 : addr + 7] = [0.924, 0, 0.383, 0]
        failed = "fully_clear_of_flanks"
    mujoco.mj_forward(model, data)
    outcome = _final(app, task, start)
    assert not outcome["ok"] and not _passed(outcome, failed), outcome
    if mode == "one_pad":
        loads = outcome["metrics"]
        assert min(loads["left_pad_load_n"], loads["right_pad_load_n"]) == 0
        assert max(loads["left_pad_load_n"], loads["right_pad_load_n"]) > 0.08


def test_rejects_missing_or_already_lifted_start(physical_hold):
    app, task, start = physical_hold
    lifted_start = {**start, "position_m": app.engine.data.body(_TARGET).xpos.copy()}
    for invalid in (None, lifted_start, {**start, "position_m": [np.nan, 0, 0.13]}):
        outcome = _final(app, task, invalid)
        assert not outcome["ok"] and not _passed(outcome, "started_on_pedestal"), outcome


def test_attachment_check_is_specific_to_the_target():
    scene = mujoco.MjSpec.from_file(str(get_scene(_TASK).xml_path))
    for body in ("scene_object_01", _TARGET):
        scene.add_equality(
            name=f"{body}_test_weld",
            type=mujoco.mjtEq.mjEQ_WELD,
            objtype=mujoco.mjtObj.mjOBJ_BODY,
            name1=body,
            name2="gripper_end",
            active=False,
        )
    model = scene.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    task = {**TASKS_V2[_TASK], "task_id": _TASK}
    app = SimpleNamespace(engine=SimpleNamespace(model=model, data=data))
    data.eq_active[model.equality("scene_object_01_test_weld").id] = True
    assert _passed(_final(app, task, None), "target_not_attached")
    data.eq_active[model.equality(f"{_TARGET}_test_weld").id] = True
    assert not _passed(_final(app, task, None), "target_not_attached")
