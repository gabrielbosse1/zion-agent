"""Press the red button until it stays down."""

from __future__ import annotations

from typing import Any

from zion_agent.training.task_plugins._bench import judge
from zion_agent.training.task_plugins._bench import policy_stop_button as POLICY  # noqa: F401


def VERIFIER(app: Any, task: dict[str, Any], result: Any, init_pose: dict[str, Any] | None) -> dict[str, Any]:
    """Judge where the fixture stands now."""
    return judge(app, result, "stop_button", task["min_travel_m"], 0.009, tool="press_part")
