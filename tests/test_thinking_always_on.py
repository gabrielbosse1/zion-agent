"""Thinking is always on: the recorded plan is the model's <think> text, everywhere.

Training renders ``enable_thinking=True`` and SFT moves each tool turn's plan text from
visible content into ``reasoning_content``; deployment asks Qwen servers for the same and
carries the reasoning through the agent history, so train and deploy prompts match.
"""

from __future__ import annotations

import inspect
import json
import re
import zlib
from types import SimpleNamespace

import pytest

from zion_agent.training.qwen35_chat import (
    build_qwen35_labels_for_processor_ids,
    build_qwen35_loss_mask,
    render_qwen35_chat,
)
from zion_agent.training.sft_formatting import build_trajectory_samples


class _ThinkTok:
    """Minimal Qwen3.5-like template: reasoning_content renders inside <think>."""

    def apply_chat_template(
        self, messages, tools=None, tokenize=False, add_generation_prompt=False, enable_thinking=True, **_
    ):
        parts = []
        if tools:
            parts.append("<tools>" + json.dumps(tools) + "</tools>\n")
        for m in messages:
            role = m["role"]
            if role == "assistant":
                text = ""
                if m.get("reasoning_content"):
                    text += f"<think>\n{m['reasoning_content']}\n</think>\n\n"
                text += str(m.get("content") or "")
                parts.append(f"<|im_start|>assistant\n{text}")
                for c in m.get("tool_calls") or []:
                    fn = c.get("function") if isinstance(c.get("function"), dict) else c
                    args = fn.get("arguments") or {}
                    if isinstance(args, str):
                        args = json.loads(args)
                    params = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in args.items())
                    parts.append(f"<tool_call>\n<function={fn.get('name')}>\n{params}</function>\n</tool_call>")
                parts.append("<|im_end|>\n")
            elif role == "tool":
                parts.append(f"<|im_start|>user\n<tool_response>\n{m.get('content', '')}\n</tool_response><|im_end|>\n")
            else:
                parts.append(f"<|im_start|>{role}\n{m.get('content', '')}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        return "".join(parts)

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        found = list(re.finditer(r"<[^>]+>|\.?\n+|\w+|.", text))
        out = {"input_ids": [zlib.crc32(m.group().encode()) % 1000003 + 1 for m in found]}
        if return_offsets_mapping:
            out["offset_mapping"] = [(m.start(), m.end()) for m in found]
        return out


def _row() -> dict:
    return {
        "sample_id": "think_row",
        "messages": [
            {"role": "system", "content": "prompt"},
            {"role": "user", "content": "Objective: press the button"},
            {
                "role": "assistant",
                "content": "Plan: look at the button first.",
                "tool_calls": [{"id": "c0", "name": "get_image", "arguments": {}}],
            },
            {"role": "tool", "tool_call_id": "c0", "name": "get_image", "content": '{"ok": true}'},
            {"role": "assistant", "content": "Done, the button is pressed."},
        ],
        "tools": [{"name": "get_image", "description": "g", "input_schema": {"type": "object", "properties": {}}}],
        "metadata": {"task_id": "think_row"},
    }


def test_the_plan_becomes_reasoning_content_not_visible_text():
    [sample] = build_trajectory_samples(_row())
    messages = sample["messages"]
    tool_turn = next(m for m in messages if m.get("tool_calls"))
    assert tool_turn["content"] == ""
    assert tool_turn["reasoning_content"] == "Plan: look at the button first."
    closing = messages[-1]
    assert closing["content"] == "Done, the button is pressed."
    assert "reasoning_content" not in closing


def test_the_plan_trains_inside_the_think_block():
    [sample] = build_trajectory_samples(_row())
    tok = _ThinkTok()
    rendered, _ = render_qwen35_chat(sample["messages"], tok, tools=sample["tools"])
    assert "<think>\nPlan: look at the button first.\n</think>" in rendered
    res = build_qwen35_loss_mask(
        sample["messages"],
        tok,
        tools=sample["tools"],
        train_assistant_indices=set(sample["metadata"]["train_assistant_indices"]),
    )
    assert res.unlocated == []
    plans = [s for s in res.spans if s.kind == "short_plan"]
    assert plans and plans[0].text.startswith("Plan: look at the button first.")
    assert any(x != -100 for x in res.labels)


def test_thinking_defaults_on_in_rendering_and_settings():
    for fn in (render_qwen35_chat, build_qwen35_loss_mask, build_qwen35_labels_for_processor_ids):
        assert inspect.signature(fn).parameters["enable_thinking"].default is True
    from zion_agent.config import LLMConfig
    from zion_agent.training.settings import GRPOConfig

    assert LLMConfig().enable_thinking is True
    assert GRPOConfig().enable_thinking is True


def test_thinking_defaults_on_in_the_collator_and_the_rollout():
    pytest.importorskip("torch")
    from zion_agent.training.qwen35_collator import Qwen35LossMaskedCollator
    from zion_agent.training.stage_grpo import collect_grpo_rollout

    assert inspect.signature(Qwen35LossMaskedCollator.__init__).parameters["enable_thinking"].default is True
    assert inspect.signature(collect_grpo_rollout).parameters["enable_thinking"].default is True


def test_deployment_sends_thinking_on_and_carries_the_reasoning():
    from zion_agent.llm.base import LLMMessage
    from zion_agent.llm.providers import create_provider

    cfg = SimpleNamespace(
        provider="openai_compatible",
        model="Qwen/Qwen3.5-0.8B",
        base_url="http://localhost:8000/v1",
        api_key_env="",
        temperature=0.2,
        max_tokens=2048,
        timeout_s=60.0,
        context_window=0,
        # no enable_thinking attribute: the factory default must be on
    )
    provider = create_provider(cfg)
    assert provider is not None
    assert provider.enable_thinking is True

    message = LLMMessage(role="assistant", content="", reasoning="Plan: look.", tool_calls=[])
    assert message.to_dict()["reasoning_content"] == "Plan: look."
    encoded = provider._encode_messages([message])
    assert encoded[0]["reasoning_content"] == "Plan: look."


def test_rollout_history_puts_the_think_text_in_reasoning_content():
    pytest.importorskip("torch")
    from zion_agent.training.stage_grpo import _split_think

    # The generation prompt already opened <think>: the completion only closes it.
    reasoning, rest = _split_think(
        "Plan: look.\n</think>\n\n<tool_call>\n<function=get_image>\n</function>\n</tool_call>"
    )
    assert reasoning == "Plan: look."
    assert "<think>" not in rest and "</think>" not in rest
    # A complete block inside the text splits the same way.
    reasoning, rest = _split_think("<think>\nPlan: look.\n</think>\n\nanswer")
    assert reasoning == "Plan: look."
    assert rest.strip() == "answer"
    # No thinking at all: untouched.
    assert _split_think("plain answer") == ("", "plain answer")
