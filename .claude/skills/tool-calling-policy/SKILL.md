---
name: tool-calling-policy
description: System prompts, tool schemas, tool results and the agent loop for language models that control the robot, especially the small Qwen3.5-0.8B. Use when editing prompts, adding tools or debugging a model's tool calls.
---

# Tool calling for a small model

## Prompt

`configs/prompts/agent.md` is the one prompt for every model, trained or not, and for every stage.
Raise `version` when you edit. For a 0.8B model:

- one instruction per line, in the order things happen;
- say what to do, and forbid only what it really does wrong;
- name tools and units exactly as in the schema;
- no long examples: they cost context and are copied word for word;
- always say that values come from tool results and that success needs new evidence.

Only `configs/prompts/` holds prompt text. A change makes samples stale, not trajectories.

## Tools

A tool does one thing, has a verb name, forbids unknown arguments, and says units and directions
in the description. Return numbers, not prose. Return an error code with the next useful step.
Never return simulator object names or poses.

`RESULT_FIELDS` in `training/sft_formatting.py` decides what the trained model sees of a result.
Ask: which number does the next call need? If it is not there, the model makes it up.

## Debug a bad call

1. Print the exact messages the model saw, after shortening.
2. Could a person choose the right call from that text alone? If not, fix the text or fields.
3. Check the format: Qwen3.5 needs arguments as a mapping and writes calls as XML.
4. Only then look at training.

Do not repair wrong arguments silently. Return the error so that the model learns from it.
