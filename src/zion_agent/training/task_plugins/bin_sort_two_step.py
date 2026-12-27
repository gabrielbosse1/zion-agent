"""Put two distinct objects fully inside their matching bins and release them."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from zion_agent.sim.bin_sort_pilot import BinSortVerifier
from zion_agent.training.task_plugins._bin_sort_policy import POLICY as POLICY


def VERIFIER(app: Any, task: dict[str, Any], result: Any, init_pose: dict[str, Any] | None) -> dict[str, Any]:
    import mujoco

    model, final = app.engine.model, app.engine.data
    start_bodies = (init_pose or {}).get("bodies") or {}
    if not all(start_bodies.get(body) for body in task["verification_bodies"]):
        return {"ok": False, "checks": [{"id": "payload_start_known", "passed": False}], "metrics": {}}
    reset = mujoco.MjData(model)
    for name in task["verification_bodies"]:
        pose = start_bodies[name]
        joint = int(model.body(name).jntadr[0])
        if model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError(f"expected a free payload: {name}")
        addr = int(model.jnt_qposadr[joint])
        reset.qpos[addr : addr + 3] = pose["position_m"]
        reset.qpos[addr + 3 : addr + 7] = pose["quaternion_wxyz"]
    mujoco.mj_kinematics(model, reset)
    outcome = BinSortVerifier(model, reset).evaluate(final)
    checks = []
    metrics = {}
    for label, payload in (("cube", outcome.cube), ("cylinder", outcome.cylinder)):
        fields = asdict(payload)
        checks.extend(
            {"id": f"{label}_{name}", "passed": passed} for name, passed in fields.items() if isinstance(passed, bool)
        )
        metrics[f"{label}_floor_load_n"] = payload.floor_load_n
    return {"ok": outcome.ok, "checks": checks, "metrics": metrics}
