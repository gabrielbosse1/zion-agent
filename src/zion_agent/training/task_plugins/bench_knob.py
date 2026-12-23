"""Turn the purple knob by a wanted angle."""

from __future__ import annotations

import math
from typing import Any

from zion_agent.training.task_plugins._bench import judge
from zion_agent.training.task_plugins._bench import policy_knob as POLICY  # noqa: F401


def VERIFIER(app: Any, task: dict[str, Any], result: Any, init_pose: dict[str, Any] | None) -> dict[str, Any]:
    """Judge where the fixture stands now."""
    return judge(
        app, result, "knob", math.radians(task["min_turn_deg"]), math.radians(task["turn_deg"] + 10.0), tool="turn_part"
    )
