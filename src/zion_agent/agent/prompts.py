"""System prompt construction for the reasoning agent (no LLM needed to build it).

The prompt is written for a general tool-calling LLM receiving only this text,
the current task context, a compact environment snapshot and the JSON schemas
of the registered tools.  It is **robot-model agnostic**: the model inspects
the selected robot's reported capabilities/state instead of assuming a
particular arm, joint layout, gripper, workspace or frame convention.  It gives
the model the objective, the observable world contract and the available
capabilities; tool/strategy choices (including optional learned policies, which
are unreliable) are left to the model.
"""

from __future__ import annotations

from typing import Any

from ..sim2real import scrub_model_text
from .prompt_files import load_prompt

# One system prompt for every path: deployment, recorded sessions, RL, evaluation and training rows.
# Scrubbing happens here, once, so no path can differ in whitespace or vocabulary.
SYSTEM_PROMPT = scrub_model_text(load_prompt("agent").text)
POLICY_PROMPT = load_prompt("policies").text


def build_system_prompt(
    context_text: str = "",
    *,
    max_context_chars: int = 12000,
    robot_capabilities_summary: str = "",
    policies: bool = False,
) -> str:
    """Return the system prompt followed by live robot info and compacted task context.

    Args:
        context_text: Output of :meth:`zion_agent.context.ContextManager.summary_text`.
        max_context_chars: Truncate excessively long context to protect the window.
        robot_capabilities_summary: Compact summary of the currently selected robot
            (from :meth:`RobotCapabilities.summary`) injected so the model does not
            assume a particular arm.  It is sanitized before inclusion.
        policies: A learned policy is switched on, so explain its tools.
    """
    from ..sim2real import scrub_model_text

    prompt = SYSTEM_PROMPT
    if policies:
        prompt += "\n\n" + POLICY_PROMPT
    if robot_capabilities_summary:
        summary = scrub_model_text(str(robot_capabilities_summary))[:2500]
        prompt += "\n\n# Currently Selected Robot (live)\n" + summary
    if context_text:
        ctx = scrub_model_text(str(context_text))
        if len(ctx) > max_context_chars:
            ctx = ctx[:max_context_chars] + "\n...<context truncated>"
        prompt += "\n\n# Current Task Context\n" + ctx
    return prompt


def build_observation_message(objective: str, environment: dict[str, Any] | None = None) -> str:
    """User message that starts a task: objective plus a compact environment snapshot."""
    from ..sim2real import sanitize_model_payload

    text = f"Objective: {objective}"
    if environment:
        import json

        safe_env = sanitize_model_payload(environment)
        text += "\n\nEnvironment snapshot (JSON):\n" + json.dumps(safe_env, default=str)[:4000]
    return text
