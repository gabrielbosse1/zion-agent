"""Hold the gripper above the red cube without touching it: finding a place and moving there."""

from __future__ import annotations

import math
from typing import Any

from zion_agent.training.dataset_v2 import _body_pose
from zion_agent.training.task_plugins._bench import ORIENTATIONS, look

HEIGHT_M = 0.06


def POLICY(d: Any) -> tuple[bool, str]:
    """Measure the cube from above and go to the place over it."""
    seen = look(d, "red")
    if seen is None:
        return False, "cube_not_seen"
    x, y, top = (float(v) for v in seen["middle"])
    ok, _ = d.plan_move(d.arm, [x, y, top + HEIGHT_M], ORIENTATIONS, duration_s=1.4, timeout_s=18.0)
    return ok, "" if ok else "move_failed"


def VERIFIER(app: Any, task: dict[str, Any], result: Any, init_pose: dict[str, Any] | None) -> dict[str, Any]:
    """Judge where the tool point stands now, and whether the cube lies where it lay."""
    cube = _body_pose(app, str(task["target_body"]))
    if not cube or not init_pose:
        raise ValueError("the pose of the cube is not available")
    tool, place = app.engine.get_tcp_pose()["position"], cube["position_m"]
    aside = math.dist(tool[:2], place[:2])
    above = float(tool[2] - place[2])
    moved = math.dist(place, init_pose["position_m"])
    touched = bool(result.privileged.get("contact_seen_during_action"))
    checks = [
        {"id": "over_the_cube", "passed": aside <= 0.025, "evidence": {"aside_m": round(aside, 4)}},
        {
            "id": "at_the_height",
            # The cube's centre is about 2 cm below its top.
            "passed": aside <= 0.06 and 0.045 <= above <= 0.115,
            "evidence": {"above_centre_m": round(above, 4)},
        },
        {"id": "cube_untouched", "passed": moved <= 0.005 and not touched, "evidence": {"moved_m": round(moved, 4)}},
    ]
    return {"ok": all(c["passed"] for c in checks), "checks": checks, "metrics": {"aside_m": round(aside, 4)}}
