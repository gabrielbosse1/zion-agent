"""Test the registered sorting objective, not just the standalone physics pilot."""

from pathlib import Path
from types import SimpleNamespace

import mujoco
import pytest

from zion_agent.sim.scenes import get_scene
from zion_agent.training.goals_v2 import verify_goal
from zion_agent.training.tasks_v2 import TASKS_V2

pytestmark = pytest.mark.integration
_TASK = "bin_sort_two_step"


@pytest.fixture
def attempt():
    model = mujoco.MjModel.from_xml_path(
        str(Path(__file__).resolve().parents[1] / "src/zion_agent/sim/assets" / get_scene(_TASK).xml_file)
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    task = {**TASKS_V2[_TASK], "task_id": _TASK}
    initial = {
        "bodies": {
            name: {"position_m": data.body(name).xpos.copy(), "quaternion_wxyz": data.body(name).xquat.copy()}
            for name in task["verification_bodies"]
        }
    }
    app = SimpleNamespace(engine=SimpleNamespace(model=model, data=data))
    return model, data, task, initial, app


def _drop_into(model, data, payload, bin_body):
    joint_id = model.body(payload).jntadr[0]
    addr = model.jnt_qposadr[joint_id]
    data.qpos[addr : addr + 3] = data.body(bin_body).xpos + [0.0, 0.0, 0.11]


def test_registered_verifier_checks_both_payloads_and_their_reset(attempt):
    model, data, task, initial, app = attempt
    assert not verify_goal(app, task, None, initial)["ok"]
    cube, cylinder = task["verification_bodies"]
    _drop_into(model, data, cube, "scene_object_01")
    mujoco.mj_step(model, data, nstep=500)
    mujoco.mj_forward(model, data)
    assert not verify_goal(app, task, None, initial)["ok"]
    _drop_into(model, data, cylinder, "scene_object_02")
    mujoco.mj_step(model, data, nstep=500)
    mujoco.mj_forward(model, data)
    assert verify_goal(app, task, None, initial)["ok"]
    assert not verify_goal(app, task, None, None)["ok"]
    initial["bodies"][cylinder]["position_m"] = data.body(cylinder).xpos.copy() + [0.0, 0.0, 0.1]
    result = verify_goal(app, task, None, initial)
    assert not result["ok"]
    assert [c["id"] for c in result["checks"] if not c["passed"]] == ["cylinder_started_outside"]
