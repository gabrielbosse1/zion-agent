"""The arms a task exposes must match the simulator, and its training tool list must name them."""

from __future__ import annotations

import json
from pathlib import Path

from zion_agent.training.qwen35_chat import deployed_tool_definitions
from zion_agent.training.task_arms import TASK_ARMS, arms_for_task

ROOT = Path(__file__).resolve().parents[1]


def test_every_recorded_task_has_its_arms():
    tasks = {json.loads(p.read_text())["task_id"] for p in (ROOT / "trajectories").glob("*.json")}
    assert tasks <= set(TASK_ARMS)
    for task in tasks:
        assert arms_for_task(task) in {("main",), ("left", "right")}


def test_dual_arm_tool_list_names_left_and_right_and_single_arm_names_main():
    def robot_enum(arms):
        tools = {t["name"]: t for t in deployed_tool_definitions(arms)}
        return tools["get_robot_state"]["input_schema"]["properties"]["robot"]["enum"]

    assert robot_enum(("left", "right")) == ["left", "right"]
    assert robot_enum(("main",)) == ["main"]
