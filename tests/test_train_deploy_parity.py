"""Parity tests: the training suite (SFT, RTPO, RL, eval) must show the model exactly
what the real-life harness sends at deployment.

These lock in the four parity fixes:
  1. System prompt: training uses the production ``agent.md`` prompt, not the compact
     ``qwen35.md`` training-only prompt.
  2. Tool set: training exposes the full production tool registry, not the 30-tool
     ``POLICY_TOOLS`` subset.
  3. Tool result format: training preserves the full sanitized tool result (via
     ``result_to_tool_message``), not the SFT-compacted ``RESULT_FIELDS`` subset.
  4. User message: training preserves the production observation message (objective +
     environment snapshot), not the stripped ``compact_user_message``.
"""

from __future__ import annotations

import json

import pytest


def _row(calls=("get_robot_state", "move_linear"), system="prod system prompt", user=None):
    """A minimal exported-trajectory row with production-format messages."""
    if user is None:
        user = "Objective: pick the cube\n\nEnvironment snapshot (JSON): {\"robot\": \"main\"}"
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    for i, name in enumerate(calls):
        messages += [
            {
                "role": "assistant",
                "content": "Plan: next.",
                "tool_calls": [{"id": f"c{i}", "name": name, "arguments": {"x": i}}],
            },
            {
                "role": "tool",
                "tool_call_id": f"c{i}",
                "name": name,
                "content": json.dumps(
                    {
                        "ok": True,
                        "tool": name,
                        "data": {"camera": "overhead", "width": 320, "height": 240, "depth_grid": [1, 2, 3]},
                        "error": None,
                    }
                ),
            },
        ]
    # A closing assistant answer makes the last decision a target and keeps all tool
    # results in the context (as a real exported trajectory would).
    messages.append({"role": "assistant", "content": "Done."})
    # The row must list every tool the trajectory calls (validated against the registry).
    tools = [
        {"type": "function", "function": {"name": n, "description": n, "parameters": {"type": "object", "properties": {}}}}
        for n in dict.fromkeys(calls)
    ]
    return {
        "sample_id": "parity__row",
        "messages": messages,
        "tools": tools,
        "images": [],
        "metadata": {"task_id": "parity", "label": "one_shot"},
    }


def test_sft_preserves_production_system_prompt():
    from zion_agent.agent.prompt_files import load_prompt
    from zion_agent.training.sft_formatting import build_trajectory_samples

    prod_prompt = load_prompt("agent").text
    row = _row(system=prod_prompt)
    (sample,) = build_trajectory_samples(row, variations=[None])
    system_msg = next(m for m in sample["messages"] if m["role"] == "system")
    assert system_msg["content"] == prod_prompt


def test_sft_preserves_production_user_message_with_env_snapshot():
    from zion_agent.training.sft_formatting import build_trajectory_samples

    user = "Objective: pick the cube\n\nEnvironment snapshot (JSON): {\"robot\": \"main\"}"
    row = _row(user=user)
    (sample,) = build_trajectory_samples(row, variations=[None])
    user_msg = next(m for m in sample["messages"] if m["role"] == "user")
    assert user_msg["content"] == user
    assert "Environment snapshot" in user_msg["content"]


def test_sft_preserves_full_tool_result_not_compacted():
    from zion_agent.training.sft_formatting import build_trajectory_samples

    full_result = json.dumps(
        {
            "ok": True,
            "tool": "get_image",
            "data": {"camera": "overhead", "width": 320, "height": 240, "depth_grid": [1, 2, 3]},
            "error": None,
        }
    )
    row = _row(calls=("get_image",))
    row["messages"][3]["content"] = full_result
    (sample,) = build_trajectory_samples(row, variations=[None])
    tool_msg = next(m for m in sample["messages"] if m["role"] == "tool")
    # The full result (including depth_grid) is preserved, not reduced to RESULT_FIELDS.
    assert tool_msg["content"] == full_result
    assert "depth_grid" in tool_msg["content"]


def test_sft_uses_full_tool_registry(tmp_path):
    from zion_agent.tools import ToolRegistry, register_builtin_tools
    from zion_agent.training.qwen35_chat import normalize_tool_list
    from zion_agent.training.sft_formatting import build_trajectory_samples

    live = [tool.to_dict() for tool in register_builtin_tools(ToolRegistry()).list()]
    row = _row()
    row["tools"] = live
    (sample,) = build_trajectory_samples(row, variations=[None])
    expected = normalize_tool_list(live)
    assert json.dumps(sample["tools"], sort_keys=True) == json.dumps(expected, sort_keys=True)
    # The full registry has more than the 30-tool POLICY_TOOLS subset.
    from zion_agent.training.qwen35_chat import POLICY_TOOLS

    assert len(sample["tools"]) > len(POLICY_TOOLS)


def test_sft_does_not_use_compact_training_prompt():
    from zion_agent.agent.prompt_files import load_prompt
    from zion_agent.training.sft_formatting import build_trajectory_samples

    compact = load_prompt("qwen35").text
    prod = load_prompt("agent").text
    assert compact != prod  # the two prompts differ
    row = _row(system=prod)
    (sample,) = build_trajectory_samples(row, variations=[None])
    system_msg = next(m for m in sample["messages"] if m["role"] == "system")
    assert system_msg["content"] != compact
    assert system_msg["content"] == prod


def test_rl_prompt_messages_use_env_production_content():
    from zion_agent.training.stage_grpo import _prompt_messages

    prod_prompt = "prod system prompt from env"
    user = "Objective: pick the cube\n\nEnvironment snapshot (JSON): {\"robot\": \"main\"}"
    reset = {
        "messages": [
            {"role": "system", "content": prod_prompt},
            {"role": "user", "content": user},
        ],
        "system_prompt": prod_prompt,
    }
    msgs = _prompt_messages(reset)
    assert msgs[0]["role"] == "system" and msgs[0]["content"] == prod_prompt
    assert msgs[1]["role"] == "user" and msgs[1]["content"] == user


def test_rl_prompt_messages_add_system_when_env_omits_it():
    from zion_agent.training.stage_grpo import _prompt_messages

    reset = {
        "messages": [{"role": "user", "content": "Objective: pick the cube"}],
        "system_prompt": "env system prompt",
    }
    msgs = _prompt_messages(reset)
    assert msgs[0]["role"] == "system" and msgs[0]["content"] == "env system prompt"
    assert msgs[1]["role"] == "user"


def test_rl_production_tool_content_matches_result_to_tool_message():
    from zion_agent.agent.model_interface import result_to_tool_message
    from zion_agent.tools.base import ToolResult
    from zion_agent.training.stage_grpo import _production_tool_content

    res = ToolResult(
        ok=True,
        tool="get_image",
        data={"camera": "overhead", "width": 320, "height": 240, "depth_grid": [1, 2, 3]},
        error=None,
    )
    # The production tool message content.
    prod_msg = result_to_tool_message("get_image", "call_1", res)
    # The RL helper produces the same content from the env.step result dict.
    step_res = {
        "ok": True,
        "data": res.data,
        "error": None,
        "raw": res.to_dict(),
    }
    rl_content = _production_tool_content(step_res, "get_image")
    assert rl_content == prod_msg.content


def test_rl_production_tool_content_without_raw_field():
    from zion_agent.training.stage_grpo import _production_tool_content

    # A toy env may not provide the ``raw`` field; the helper builds from ok/data/error.
    content = _production_tool_content({"ok": False, "data": {}, "error": {"code": "x", "message": "y"}}, "tool_x")
    parsed = json.loads(content)
    assert parsed["ok"] is False
    assert parsed["tool"] == "tool_x"
    assert parsed["error"] == {"code": "x", "message": "y"}


def test_rtpo_preserves_production_content():
    from zion_agent.training.rtpo_data import _copy_message

    system = "prod system prompt"
    user = "Objective: pick the cube\n\nEnvironment snapshot (JSON): {\"robot\": \"main\"}"
    tool = json.dumps({"ok": True, "tool": "get_image", "data": {"depth_grid": [1, 2, 3]}, "error": None})
    for role, content in [("system", system), ("user", user), ("tool", tool)]:
        msg = {"role": role, "content": content}
        out = _copy_message(msg)
        assert out["content"] == content, f"{role} content was altered"


def test_eval_uses_production_system_prompt_and_full_tools():
    from zion_agent.training.evaluation import make_tool_selection_cases
    from zion_agent.training.qwen35_chat import default_full_tools

    cases = make_tool_selection_cases()
    assert cases
    full = default_full_tools()
    # The eval tool_selection cases use the full registry, not the 30-tool subset.
    assert json.dumps(cases[0].tools, sort_keys=True) == json.dumps(full, sort_keys=True)


def test_eval_system_prompt_is_production_agent_prompt():
    from zion_agent.agent.prompt_files import load_prompt
    from zion_agent.training.evaluation import make_qwen35_generate_fn

    prod = load_prompt("agent").text
    # The eval generate function uses SYSTEM_PROMPT (agent.md) when compact_system=True.
    # Verify via the module-level import path it uses.
    from zion_agent.agent.prompts import SYSTEM_PROMPT

    assert SYSTEM_PROMPT == prod
