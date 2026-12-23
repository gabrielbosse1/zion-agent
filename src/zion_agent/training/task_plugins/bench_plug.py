"""Seat the orange plug and prove with a tug that it holds."""

from __future__ import annotations

from typing import Any

from zion_agent.training.task_plugins._bench import judge
from zion_agent.training.task_plugins._bench import policy_plug as POLICY  # noqa: F401


def VERIFIER(app: Any, task: dict[str, Any], result: Any, init_pose: dict[str, Any] | None) -> dict[str, Any]:
    """Judge where the fixture stands now."""
    return judge(app, result, "plug", task["seat_m"] - task["max_gap_m"], task["seat_m"] + 0.001, tool="pull_test")
