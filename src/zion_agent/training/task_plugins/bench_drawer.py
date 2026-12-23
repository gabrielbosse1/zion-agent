"""Pull the drawer open by its green handle."""

from __future__ import annotations

from typing import Any

from zion_agent.training.task_plugins._bench import judge
from zion_agent.training.task_plugins._bench import policy_drawer as POLICY  # noqa: F401


def VERIFIER(app: Any, task: dict[str, Any], result: Any, init_pose: dict[str, Any] | None) -> dict[str, Any]:
    """Judge where the fixture stands now."""
    return judge(app, result, "drawer", task["min_open_m"], task["open_m"] + 0.012, tool="pull_part")
