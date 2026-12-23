"""Slide the blue cover open while pressing on it."""

from __future__ import annotations

from typing import Any

from zion_agent.training.task_plugins._bench import judge
from zion_agent.training.task_plugins._bench import policy_cover as POLICY  # noqa: F401


def VERIFIER(app: Any, task: dict[str, Any], result: Any, init_pose: dict[str, Any] | None) -> dict[str, Any]:
    """Judge where the fixture stands now."""
    return judge(app, result, "cover", task["min_slide_m"], task["slide_m"] + 0.012, tool="slide_contact")
