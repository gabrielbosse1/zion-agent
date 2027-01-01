"""Qwen 3.5 chat-template, tool-call parsing and exact loss-mask utilities.

Verified against ``Qwen/Qwen3.5-0.8B`` (architecture
``Qwen3_5ForConditionalGeneration``, hybrid Gated DeltaNet + full attention VLM,
``transformers>=5.27``).  Its chat template differs from the JSON tool-call
format assumed by the older VisionPsy2 collator:

* assistant tool calls are rendered as XML
  ``<tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>``;
* tool-call arguments must be mappings (not JSON strings) when passed to
  ``apply_chat_template``;
* tool responses are rendered as ``<tool_response>`` user blocks;
* assistant turns after the latest user query are wrapped in
  ``<think>...</think>`` and the template supports ``enable_thinking``.

This module converts our recorded dataset messages into that format, parses
both XML and JSON model outputs, and builds token-level labels that train ONLY
the selected assistant target spans (tool-call XML blocks, optional guarded
short plan text, the final closing answer, or explicit auxiliary answer
targets).  Everything else — system prompt, tools header, user objective,
observations, tool responses, images/vision tokens, template think wrappers and
prose on tool-calling turns — is masked (``label = -100``).  Ambiguous/unlocated
targets fail closed and are reported explicitly.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Iterable

from .contracts import ALLOWED_THINK_MAX_CHARS, TrainingContractError, is_guarded_short_think

XML_TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*<function=([^>\s]+)>\s*(.*?)</function>\s*</tool_call>",
    re.DOTALL,
)
XML_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.DOTALL)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


# --------------------------------------------------------------------------- #
# Tool schema / message normalization
# --------------------------------------------------------------------------- #


def _compact_schema_value(value: Any, *, max_desc: int = 180, max_depth: int = 6, depth: int = 0) -> Any:
    if depth > max_depth:
        return value
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if k in ("description", "title", "$comment") and isinstance(v, str):
                out[k] = v if len(v) <= max_desc else (v[: max(0, max_desc - 3)].rstrip() + "...")
            else:
                out[k] = _compact_schema_value(v, max_desc=max_desc, max_depth=max_depth, depth=depth + 1)
        return out
    if isinstance(value, list):
        return [_compact_schema_value(v, max_desc=max_desc, max_depth=max_depth, depth=depth + 1) for v in value]
    return value


def _strip_schema_descriptions(value: Any, *, max_depth: int = 8, depth: int = 0) -> Any:
    """Keep parameter names/types/enums/bounds but drop verbose schema descriptions."""
    if depth > max_depth:
        return value
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if k in ("description", "title", "$comment", "examples", "example", "default"):
                continue
            out[k] = _strip_schema_descriptions(v, max_depth=max_depth, depth=depth + 1)
        return out
    if isinstance(value, list):
        return [_strip_schema_descriptions(v, max_depth=max_depth, depth=depth + 1) for v in value]
    return value


def _ultra_compact_schema(value: Any, *, max_depth: int = 8, depth: int = 0) -> Any:
    """Keep only type/property/required/enum/items information from a JSON schema."""
    if depth > max_depth:
        return value
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if k == "properties" and isinstance(v, dict):
                out[k] = {pk: _ultra_compact_schema(pv, max_depth=max_depth, depth=depth + 1) for pk, pv in v.items()}
            elif k in ("type", "required", "enum", "items", "anyOf", "oneOf"):
                out[k] = _ultra_compact_schema(v, max_depth=max_depth, depth=depth + 1)
        return out
    if isinstance(value, list):
        return [_ultra_compact_schema(v, max_depth=max_depth, depth=depth + 1) for v in value]
    return value


def normalize_tool_schema(
    tool: dict[str, Any],
    *,
    max_description_chars: int = 220,
    strip_param_descriptions: bool = False,
    ultra_compact: bool = False,
) -> dict[str, Any] | None:
    """Convert a harness tool definition to compact OpenAI/Qwen function schema."""
    if not isinstance(tool, dict):
        return None
    if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
        fn = dict(tool["function"])
    elif tool.get("name"):
        fn = {
            "name": str(tool.get("name")),
            "description": str(tool.get("description") or ""),
            "parameters": tool.get("parameters") or tool.get("input_schema") or {"type": "object", "properties": {}},
        }
    else:
        return None
    name = str(fn.get("name") or "").strip()
    if not name:
        return None
    desc = str(fn.get("description") or "").strip()
    if max_description_chars is not None and max_description_chars <= 0:
        desc = ""
    elif max_description_chars and len(desc) > max_description_chars:
        desc = desc[: max(0, max_description_chars - 3)].rstrip() + "..."
    params = fn.get("parameters") or {"type": "object", "properties": {}}
    if not isinstance(params, dict):
        params = {"type": "object", "properties": {}}
    params = _compact_schema_value(
        params, max_desc=max_description_chars if max_description_chars and max_description_chars > 0 else 10_000
    )
    if strip_param_descriptions:
        params = _strip_schema_descriptions(params)
    if ultra_compact:
        params = _ultra_compact_schema(params)
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": params}}


def normalize_tool_list(
    tools: Iterable[dict[str, Any]] | None,
    *,
    max_description_chars: int = 220,
    strip_param_descriptions: bool = False,
    ultra_compact: bool = False,
) -> list[dict[str, Any]]:
    """Normalize/deduplicate a tool list preserving order."""
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for tool in tools or []:
        norm = normalize_tool_schema(
            tool,
            max_description_chars=max_description_chars,
            strip_param_descriptions=strip_param_descriptions,
            ultra_compact=ultra_compact,
        )
        if norm is None:
            continue
        name = norm["function"]["name"]
        if name in seen:
            continue
        seen.add(name)
        out.append(norm)
    return out


# The tools the small policy model is trained with and may call, always in this order.
# SFT, GRPO, evaluation and deployment must show the same list: a list that depended on the
# sample would tell the model which tool comes next.
POLICY_TOOLS = (
    "get_robot_capabilities",
    "get_robot_state",
    "get_tcp_pose",
    "get_force_telemetry",
    "get_image",
    "inspect_multiview",
    "get_depth_map",
    "localize_object",
    "solve_ik",
    "check_collision",
    "plan_trajectory",
    "move_to_pose",
    "move_linear",
    "move_relative",
    "move_to_joints",
    "move_home",
    "move_ready",
    "rotate_tcp",
    "servo_contact_move",
    "plug_in",
    "press_part",
    "pull_part",
    "pull_test",
    "turn_part",
    "slide_contact",
    "set_gripper",
    "grasp_object",
    "grip_by_sight",
    "verify_grasp",
    "assess_grip_stability",
)

# Optional arguments the policy is not shown. Their defaults are right for it, or another argument
# or tool says the same (an orientation needs one form, not four). They would take a tenth of its prompt.
POLICY_HIDDEN_ARGUMENTS = frozenset(
    {
        "all_arms",
        "approach_direction",
        "attempts",
        "auto_relax_threshold",
        "box_threshold",
        "check_collisions",
        "compute_spatial",
        "dpitch_deg",
        "droll_deg",
        "dyaw_deg",
        "euler_rpy_deg",
        "hold_s",
        "include_masks",
        "lift_duration_s",
        "mask_threshold",
        "max_acceleration_deg_s2",
        "max_step_deg",
        "max_velocity_deg_s",
        "min_force_n",
        "min_open_percent",
        "min_opening_percent",
        "orientation_weight",
        "proposed_increment_n",
        "quality",
        "search_radius_m",
        "speed_m_s",
        "try_restarts",
    }
)


# These two take a pose or joint angles. solve_ik comes first and gives the angles, so the pose is not shown.
POLICY_JOINTS_ONLY = ("check_collision", "plan_trajectory")
POSE_ARGUMENTS = frozenset(
    {"x", "y", "z", "quaternion", "approach_pitch_deg", "approach_yaw_deg", "roll_deg", "keep_orientation"}
)


_DEFAULT_POLICY_TOOLS: list[dict[str, Any]] | None = None
_DEFAULT_FULL_TOOLS: list[dict[str, Any]] | None = None


def _deployed_registry() -> Any:
    """The built-in registry with the visibility a deployed model gets (VLA off, single arm).

    Recorded sessions, RL rollouts and deployment all list tools through ``registry.list()``,
    which hides the VLA category while no policy backend is set. Using the same rule here keeps
    the tool set identical across SFT, RL and real operation.
    """
    from ..tools import ToolRegistry, register_builtin_tools

    registry = register_builtin_tools(ToolRegistry())
    # A single-arm policy has no arm to choose; match the schemas stored in SFT rows.
    registry.robot_names = lambda: ("main",)
    registry.show_category_when("vla", lambda: False)
    return registry


def default_policy_tools() -> list[dict[str, Any]]:
    """The compact policy tool schemas from the built-in registry, in the fixed training order."""
    global _DEFAULT_POLICY_TOOLS
    if _DEFAULT_POLICY_TOOLS is None:
        registry = _deployed_registry()
        _DEFAULT_POLICY_TOOLS = policy_tools([tool.to_dict() for tool in registry.list()])
    return [json.loads(json.dumps(tool)) for tool in _DEFAULT_POLICY_TOOLS]


def default_full_tools() -> list[dict[str, Any]]:
    """The full production tool registry schemas (normalized), matching deployment.

    Used by evaluation so the model is graded on the same tool set it sees at real-life
    deployment, not the compact 30-tool training subset.
    """
    global _DEFAULT_FULL_TOOLS
    if _DEFAULT_FULL_TOOLS is None:
        registry = _deployed_registry()
        _DEFAULT_FULL_TOOLS = normalize_tool_list([tool.to_dict() for tool in registry.list()])
    return [json.loads(json.dumps(tool)) for tool in _DEFAULT_FULL_TOOLS]


def policy_tools(tools: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the compact schemas of :data:`POLICY_TOOLS`, in their fixed order.

    The registry's full schemas cost about 25k tokens, more than the training context.
    """
    by_name = {
        t["function"]["name"]: t
        for t in normalize_tool_list(tools, max_description_chars=60, strip_param_descriptions=True, ultra_compact=True)
    }
    missing = [n for n in POLICY_TOOLS if n not in by_name]
    if missing:
        raise ValueError(f"the tool registry does not provide {missing}")
    for name in POLICY_TOOLS:
        schema = by_name[name]["function"]["parameters"]
        hidden = POLICY_HIDDEN_ARGUMENTS | (POSE_ARGUMENTS if name in POLICY_JOINTS_ONLY else frozenset())
        hidden -= set(schema.get("required", ()))
        properties = {k: v for k, v in schema.get("properties", {}).items() if k not in hidden}
        # A bare registry injects a generic robot selector; a single-arm policy has no arm to select.
        # Multi-arm registries keep the selector with their enum of arm names.
        robot = properties.get("robot")
        if isinstance(robot, dict) and "enum" not in robot:
            properties.pop("robot", None)
        schema["properties"] = properties
        # Datasets are written with sorted keys. The prompt of a rollout has to read the same.
        by_name[name]["function"]["parameters"] = json.loads(json.dumps(schema, sort_keys=True))
    return [by_name[n] for n in POLICY_TOOLS]


def normalize_messages_for_qwen(
    messages: list[dict[str, Any]],
    *,
    images_by_message: dict[int, list[Any]] | None = None,
    include_images: bool = True,
) -> tuple[list[dict[str, Any]], list[Any]]:
    """Convert harness/dataset messages into Qwen3.5 template messages.

    Tool calls use ``{"type": "function", "function": {"name", "arguments": dict}}``
    because Qwen3.5's Jinja template iterates over argument mappings.  Image
    attachments become ``{"type": "image", "image": PIL.Image}`` content parts
    for template rendering; the returned ``images`` list is in placeholder
    order for the HF processor.
    """
    qwen_messages: list[dict[str, Any]] = []
    all_images: list[Any] = []
    images_by_message = images_by_message or {}
    for i, msg in enumerate(messages):
        role = str(msg.get("role") or "user")
        content = msg.get("content", "")
        imgs: list[Any] = []
        if include_images:
            for img in msg.get("images") or []:
                if isinstance(img, dict):
                    raw = img.get("image")
                    if raw is not None:
                        imgs.append(raw)
            for img in images_by_message.get(i, []):
                imgs.append(img)
        if imgs:
            parts: list[dict[str, Any]] = [{"type": "image", "image": im} for im in imgs]
            if content:
                parts.append({"type": "text", "text": str(content)})
            content_out: Any = parts
            all_images.extend(imgs)
        else:
            content_out = content if isinstance(content, str) else str(content)
        entry: dict[str, Any] = {"role": role, "content": content_out}
        calls = msg.get("tool_calls") or []
        if calls:
            qcalls = []
            for c in calls:
                if not isinstance(c, dict):
                    continue
                name = str(c.get("name") or "")
                args = c.get("arguments")
                if not isinstance(args, dict):
                    if isinstance(args, str):
                        try:
                            parsed = json.loads(args)
                            args = parsed if isinstance(parsed, dict) else {}
                        except Exception:
                            args = {}
                    else:
                        args = {}
                cid = c.get("id")
                qcalls.append(
                    {
                        "id": cid,
                        "type": "function",
                        "function": {"name": name, "arguments": args},
                    }
                )
            if qcalls:
                entry["tool_calls"] = qcalls
        if msg.get("tool_call_id") is not None:
            entry["tool_call_id"] = msg["tool_call_id"]
        if msg.get("name") is not None:
            entry["name"] = msg["name"]
        if msg.get("reasoning_content") is not None:
            entry["reasoning_content"] = str(msg.get("reasoning_content"))
        qwen_messages.append(entry)
    return qwen_messages, all_images


def render_qwen35_chat(
    messages: list[dict[str, Any]],
    tokenizer: Any,
    *,
    tools: list[dict[str, Any]] | None = None,
    add_generation_prompt: bool = False,
    enable_thinking: bool = False,
    include_images: bool = False,
    images_by_message: dict[int, list[Any]] | None = None,
) -> tuple[str, list[Any]]:
    """Render Qwen3.5 chat text and return ``(text, images_in_order)``."""
    qmsgs, images = normalize_messages_for_qwen(
        messages, images_by_message=images_by_message, include_images=include_images
    )
    ntools = normalize_tool_list(tools) if tools else None
    kwargs: dict[str, Any] = {
        "tools": ntools,
        "tokenize": False,
        "add_generation_prompt": bool(add_generation_prompt),
    }
    try:
        text = tokenizer.apply_chat_template(qmsgs, enable_thinking=bool(enable_thinking), **kwargs)
    except TypeError:
        text = tokenizer.apply_chat_template(qmsgs, **kwargs)
    return str(text), images


# --------------------------------------------------------------------------- #
# Tool-call parsing (Qwen3.5 XML + tolerant JSON fallback)
# --------------------------------------------------------------------------- #


def _parse_parameter_value(raw: str) -> Any:
    s = raw.strip()
    if s == "":
        return ""
    try:
        # The chat template writes true as "True", so that is what the model learns to write.
        return json.loads({"True": "true", "False": "false", "None": "null"}.get(s, s))
    except Exception:
        pass
    # Bare numbers/booleans/null are parsed above; leave arbitrary text as string.
    return raw.strip()


def parse_qwen35_tool_calls(text: str) -> list[dict[str, Any]]:
    """Parse tool calls from Qwen3.5 XML (preferred) or JSON fallback.

    Returns a list of ``{"id", "name", "arguments", "raw"}``.  Malformed calls
    are skipped; use :func:`parse_qwen35_tool_calls_with_errors` for diagnostics.
    """
    calls, _ = parse_qwen35_tool_calls_with_errors(text)
    return calls


def parse_qwen35_tool_calls_with_errors(text: str) -> tuple[list[dict[str, Any]], list[str]]:
    """Parse tool calls and report malformed segments explicitly."""
    text = str(text or "")
    calls: list[dict[str, Any]] = []
    errors: list[str] = []
    # Strip optional thinking block for parsing; tool calls may appear after it.
    for m in XML_TOOL_CALL_RE.finditer(text):
        name = m.group(1).strip()
        body = m.group(2)
        args: dict[str, Any] = {}
        try:
            for pm in XML_PARAM_RE.finditer(body):
                key = pm.group(1).strip()
                if key:
                    args[key] = _parse_parameter_value(pm.group(2))
        except Exception as exc:
            errors.append(f"parameter_parse_error:{name}:{exc}")
        if not name:
            errors.append("empty_function_name")
            continue
        calls.append(
            {
                "id": f"qwen_call_{len(calls)}",
                "name": name,
                "arguments": args,
                "raw": m.group(0),
            }
        )
    if calls:
        return calls, errors
    # JSON fallback for compatibility with older prompts/scripts.
    candidates = [m.group(1) for m in _FENCE_RE.finditer(text)]
    candidates.append(text)
    for raw in candidates:
        raw = raw.strip()
        if not raw:
            continue
        # Find balanced JSON objects rather than greedy regex for nested args.
        for obj_text in _extract_json_objects(raw):
            try:
                parsed = json.loads(obj_text)
            except Exception:
                continue
            items = parsed if isinstance(parsed, list) else [parsed]
            for it in items:
                if not isinstance(it, dict):
                    continue
                fn = it.get("function") if isinstance(it.get("function"), dict) else None
                name = it.get("name") or (fn or {}).get("name")
                args = it.get("arguments") if "arguments" in it else (fn or {}).get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        errors.append(f"invalid_json_arguments:{name}")
                        args = None
                if name and isinstance(args, dict):
                    calls.append(
                        {
                            "id": f"qwen_call_{len(calls)}",
                            "name": str(name),
                            "arguments": args,
                            "raw": obj_text,
                        }
                    )
            if calls:
                return calls, errors
    if "<tool_call>" in text and not calls:
        errors.append("malformed_tool_call_xml")
    return calls, errors


def _extract_json_objects(text: str) -> list[str]:
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] in "{[":
            start = i
            depth = 0
            in_str = False
            esc = False
            while i < n:
                ch = text[i]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                else:
                    if ch == '"':
                        in_str = True
                    elif ch in "{[":
                        depth += 1
                    elif ch in "}]":
                        depth -= 1
                        if depth == 0:
                            out.append(text[start : i + 1])
                            i += 1
                            break
                i += 1
            else:
                break
        else:
            i += 1
    return out


# --------------------------------------------------------------------------- #
# Loss-mask construction
# --------------------------------------------------------------------------- #


@dataclass
class Qwen35TargetSpan:
    kind: str
    message_index: int
    call_id: str = ""
    start: int = 0
    end: int = 0
    text: str = ""


@dataclass
class Qwen35MaskResult:
    input_ids: list[int]
    attention_mask: list[int]
    labels: list[int]
    loss_mask: list[int]
    spans: list[Qwen35TargetSpan] = field(default_factory=list)
    unlocated: list[str] = field(default_factory=list)
    text: str = ""
    assistant_masks: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_ids": list(self.input_ids),
            "attention_mask": list(self.attention_mask),
            "labels": list(self.labels),
            "loss_mask": list(self.loss_mask),
            "spans": [s.__dict__ for s in self.spans],
            "unlocated": list(self.unlocated),
            "assistant_token_count": int(sum(self.loss_mask)),
        }


def _call_is_valid(call: dict[str, Any]) -> bool:
    return bool(
        isinstance(call, dict)
        and str(call.get("name") or "").strip()
        and isinstance(call.get("arguments"), dict)
        and not str(call.get("parse_error") or "").strip()
    )


def _find_assistant_blocks(text: str, assistant_count: int) -> list[tuple[int, int]]:
    """Return ``(block_start, block_end)`` char offsets for each assistant turn."""
    marker = "<|im_start|>assistant\n"
    blocks: list[tuple[int, int]] = []
    cursor = 0
    for _ in range(assistant_count):
        start = text.find(marker, cursor)
        if start < 0:
            break
        body_start = start + len(marker)
        end = text.find("<|im_end|>", body_start)
        if end < 0:
            end = len(text)
        blocks.append((body_start, end))
        cursor = end + len("<|im_end|>")
    return blocks


def _reach_end_of_turn(spans: list[Qwen35TargetSpan], rendered: str, end: int) -> None:
    """Let each target of a turn run up to the next one, and the last one through ``<|im_end|>``.

    The model writes the characters in between itself. Without the end mark it never learns to
    hand over after a call, or to stop when the task is done.
    """
    end += len("<|im_end|>") if rendered.startswith("<|im_end|>", end) else 0
    for span, stop in zip(spans, [*(s.start for s in spans[1:]), end], strict=False):
        span.end = stop
        span.text = rendered[span.start : stop]


def _extract_target_spans(
    messages: list[dict[str, Any]],
    qwen_messages: list[dict[str, Any]],
    rendered: str,
    *,
    label: str = "one_shot",
    masked_tool_call_ids: list[str] | None = None,
    allow_short_think: bool = True,
    max_short_think_chars: int = ALLOWED_THINK_MAX_CHARS,
    auxiliary_target: bool = False,
    train_tool_call_tags: bool = True,
    train_assistant_indices: set[int] | None = None,
) -> tuple[list[Qwen35TargetSpan], list[str]]:
    """Locate target char spans in the rendered Qwen3.5 chat text."""
    masked = {str(x) for x in (masked_tool_call_ids or []) if str(x)}
    if label == "recovery" and not masked:
        raise TrainingContractError("recovery_mask_required", "Recovery episodes must specify masked_tool_call_ids.")
    assistant_msgs = [(i, m) for i, m in enumerate(messages) if str(m.get("role")) == "assistant"]
    blocks = _find_assistant_blocks(rendered, len(assistant_msgs))
    if len(blocks) != len(assistant_msgs):
        # Fallback: use rendered assistant blocks count; report mismatch fail-closed.
        return [], [f"assistant_block_count_mismatch:{len(blocks)}/{len(assistant_msgs)}"]
    spans: list[Qwen35TargetSpan] = []
    unlocated: list[str] = []
    masked_found: set[str] = set()
    for (mi, msg), (bstart, bend) in zip(assistant_msgs, blocks):
        first = len(spans)
        block = rendered[bstart:bend]
        content = str(msg.get("content") or "")
        calls = [c for c in (msg.get("tool_calls") or []) if isinstance(c, dict)]
        trainable_calls: list[dict[str, Any]] = []
        for c in calls:
            cid = str(c.get("id") or "")
            if cid in masked:
                masked_found.add(cid)
                continue
            if _call_is_valid(c):
                trainable_calls.append(c)
        if train_assistant_indices is not None and mi not in train_assistant_indices:
            # Decision-point samples keep earlier assistant turns as context only.
            continue
        if auxiliary_target:
            # Auxiliary QA/relational rows train the assistant answer content only.
            target_text = content.strip()
            if target_text:
                pos = block.find(target_text)
                if pos >= 0:
                    spans.append(
                        Qwen35TargetSpan(
                            "auxiliary_answer",
                            mi,
                            start=bstart + pos,
                            end=bstart + pos + len(target_text),
                            text=target_text,
                        )
                    )
                else:
                    unlocated.append(f"auxiliary_answer:{mi}")
            _reach_end_of_turn(spans[first:], rendered, bend)
            continue
        if not calls:
            # Prose is a target only where the sample asks for it: the closing message.
            target_text = content.strip()
            if train_assistant_indices is not None and target_text:
                pos = block.find(target_text)
                if pos >= 0:
                    end = bstart + pos + len(target_text)
                    spans.append(Qwen35TargetSpan("closing", mi, start=bstart + pos, end=end, text=target_text))
                    _reach_end_of_turn(spans[first:], rendered, bend)
                else:
                    unlocated.append(f"closing:{mi}")
            continue
        # Train guarded short plan text only on turns that have at least one trainable call.
        if (
            trainable_calls
            and allow_short_think
            and content.strip()
            and is_guarded_short_think(content, max_chars=max_short_think_chars)
        ):
            target_text = content.strip()
            # Locate after the template think prefix when present; search whole block.
            pos = block.find(target_text)
            if pos >= 0:
                spans.append(
                    Qwen35TargetSpan(
                        "short_plan", mi, start=bstart + pos, end=bstart + pos + len(target_text), text=target_text
                    )
                )
            else:
                unlocated.append(f"short_plan:{mi}")
        # Locate tool-call XML blocks in order; each corresponds to one call.
        xml_blocks: list[tuple[int, int, str]] = []
        scan = 0
        while True:
            a = block.find("<tool_call>", scan)
            if a < 0:
                break
            b = block.find("</tool_call>", a)
            if b < 0:
                break
            b_end = b + len("</tool_call>")
            xml_blocks.append((a, b_end, block[a:b_end]))
            scan = b_end
        if len(xml_blocks) != len(calls):
            unlocated.append(f"tool_call_block_count:{mi}:{len(xml_blocks)}/{len(calls)}")
            continue
        for call, (a, b, raw_block) in zip(calls, xml_blocks):
            cid = str(call.get("id") or "")
            if cid not in {str(x.get("id") or "") for x in trainable_calls}:
                continue
            # Train full tool-call block (tags + function name + parameters) or just inner body.
            if train_tool_call_tags:
                tstart, tend = a, b
                target_text = raw_block
            else:
                inner_a = raw_block.find(">") + 1 if ">" in raw_block else 0
                inner_b = raw_block.rfind("</tool_call>")
                tstart, tend = a + inner_a, a + inner_b
                target_text = raw_block[inner_a:inner_b]
            spans.append(
                Qwen35TargetSpan(
                    "tool_call", mi, call_id=cid, start=bstart + tstart, end=bstart + tend, text=target_text
                )
            )
        if len(trainable_calls) == len(calls) and train_tool_call_tags:
            _reach_end_of_turn(spans[first:], rendered, bend)
    if label == "recovery":
        missing = sorted(masked - masked_found)
        if missing:
            raise TrainingContractError(
                "masked_call_not_found", f"masked_tool_call_ids not present in assistant messages: {missing}"
            )
    elif masked:
        raise TrainingContractError("unexpected_mask", "masked_tool_call_ids requires a recovery episode.")
    return spans, unlocated


def _char_spans_to_token_mask(
    offsets: list[tuple[int, int]], spans: list[Qwen35TargetSpan], n_tokens: int
) -> list[int]:
    mask = [0] * n_tokens
    for sp in spans:
        a, b = sp.start, sp.end
        for i, (ta, tb) in enumerate(offsets):
            if tb > a and ta < b:
                mask[i] = 1
    return mask


def _tokenize_with_offsets(tokenizer: Any, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    try:
        enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = [int(x) for x in enc["input_ids"]]
        offs = [(int(a), int(b)) for a, b in enc["offset_mapping"]]
        if len(offs) == len(ids):
            return ids, offs
    except Exception:
        pass
    enc = tokenizer(text, add_special_tokens=False)
    ids = [int(x) for x in enc["input_ids"]]
    return ids, []


def _find_subsequence(haystack: list[int], needle: list[int], start: int = 0) -> int:
    if not needle or len(needle) > len(haystack):
        return -1
    first = needle[0]
    last = len(haystack) - len(needle)
    for i in range(max(0, start), last + 1):
        if haystack[i] == first and haystack[i : i + len(needle)] == needle:
            return i
    return -1


def _positions_without_insertions(text_ids: list[int], ids: list[int]) -> list[int] | None:
    """Where each token of the plain text is in ``ids``, which also hold image tokens and padding.

    A target cannot be searched by its own tokens: "Look." and the blank line after it share one.
    Returns None when ``ids`` are not the text with insertions.
    """
    positions = []
    at = 0
    for token in text_ids:
        while at < len(ids) and ids[at] != token:
            at += 1
        if at == len(ids):
            return None
        positions.append(at)
        at += 1
    return positions


def _mask_via_snippets(
    input_ids: list[int], spans: list[Qwen35TargetSpan], tokenizer: Any
) -> tuple[list[int], list[str]]:
    """Fallback for image-expanded sequences: locate target token subsequences."""
    mask = [0] * len(input_ids)
    unlocated: list[str] = []
    cursor = 0
    for sp in spans:
        found = False
        # Try exact target and trimmed/leading-newline variants.
        variants = [sp.text, sp.text.strip(), "\n" + sp.text.strip(), "\n\n" + sp.text.strip()]
        for variant in variants:
            if not variant:
                continue
            try:
                ids = [int(x) for x in tokenizer(variant, add_special_tokens=False)["input_ids"]]
            except Exception:
                continue
            pos = _find_subsequence(input_ids, ids, cursor)
            if pos < 0:
                pos = _find_subsequence(input_ids, ids, 0)
            if pos >= 0:
                for k in range(pos, pos + len(ids)):
                    mask[k] = 1
                cursor = pos + len(ids)
                found = True
                break
        if not found:
            unlocated.append(f"{sp.kind}:{sp.call_id or sp.message_index}")
    return mask, unlocated


def build_qwen35_loss_mask(
    messages: list[dict[str, Any]],
    tokenizer: Any,
    *,
    tools: list[dict[str, Any]] | None = None,
    label: str = "one_shot",
    masked_tool_call_ids: list[str] | None = None,
    allow_short_think: bool = True,
    max_short_think_chars: int = ALLOWED_THINK_MAX_CHARS,
    auxiliary_target: bool = False,
    train_tool_call_tags: bool = True,
    enable_thinking: bool = False,
    max_length: int | None = None,
    images_by_message: dict[int, list[Any]] | None = None,
    train_assistant_indices: list[int] | set[int] | None = None,
) -> Qwen35MaskResult:
    """Build exact token labels for one Qwen3.5 SFT sample.

    For text-only samples, char offset mapping gives exact token spans.  For
    image-expanded processor inputs (caller passes ``input_ids`` through the
    collator), the same target snippets are located by token-subsequence
    matching.  Unlocated targets are reported and cause training to fail closed.
    """
    qmsgs, _ = normalize_messages_for_qwen(
        messages, images_by_message=images_by_message, include_images=bool(images_by_message)
    )
    ntools = normalize_tool_list(tools) if tools else None
    kwargs: dict[str, Any] = {"tools": ntools, "tokenize": False, "add_generation_prompt": False}
    try:
        rendered = str(tokenizer.apply_chat_template(qmsgs, enable_thinking=bool(enable_thinking), **kwargs))
    except TypeError:
        rendered = str(tokenizer.apply_chat_template(qmsgs, **kwargs))
    spans, unlocated = _extract_target_spans(
        messages,
        qmsgs,
        rendered,
        label=label,
        masked_tool_call_ids=masked_tool_call_ids,
        allow_short_think=allow_short_think,
        max_short_think_chars=max_short_think_chars,
        auxiliary_target=auxiliary_target,
        train_tool_call_tags=train_tool_call_tags,
        train_assistant_indices=(
            set(int(x) for x in train_assistant_indices) if train_assistant_indices is not None else None
        ),
    )
    input_ids, offsets = _tokenize_with_offsets(tokenizer, rendered)
    if offsets:
        loss_mask = _char_spans_to_token_mask(offsets, spans, len(input_ids))
    else:
        loss_mask, extra = _mask_via_snippets(input_ids, spans, tokenizer)
        unlocated.extend(extra)
    if max_length is not None and len(input_ids) > int(max_length):
        input_ids = input_ids[: int(max_length)]
        loss_mask = loss_mask[: int(max_length)]
    labels = [int(tok) if bit else -100 for tok, bit in zip(input_ids, loss_mask)]
    if not spans and not auxiliary_target:
        unlocated.append("no_trainable_spans")
    return Qwen35MaskResult(
        input_ids=input_ids,
        attention_mask=[1] * len(input_ids),
        labels=labels,
        loss_mask=loss_mask,
        spans=spans,
        unlocated=unlocated,
        text=rendered,
    )


def build_qwen35_labels_for_processor_ids(
    input_ids: list[int],
    messages: list[dict[str, Any]],
    tokenizer: Any,
    *,
    tools: list[dict[str, Any]] | None = None,
    label: str = "one_shot",
    masked_tool_call_ids: list[str] | None = None,
    allow_short_think: bool = True,
    max_short_think_chars: int = ALLOWED_THINK_MAX_CHARS,
    auxiliary_target: bool = False,
    train_tool_call_tags: bool = True,
    enable_thinking: bool = False,
    max_length: int | None = None,
    train_assistant_indices: list[int] | set[int] | None = None,
) -> dict[str, Any]:
    """Build labels for processor-expanded ``input_ids`` (e.g. with images)."""
    qmsgs, _ = normalize_messages_for_qwen(messages, include_images=False)
    ntools = normalize_tool_list(tools) if tools else None
    kwargs: dict[str, Any] = {"tools": ntools, "tokenize": False, "add_generation_prompt": False}
    try:
        rendered = str(tokenizer.apply_chat_template(qmsgs, enable_thinking=bool(enable_thinking), **kwargs))
    except TypeError:
        rendered = str(tokenizer.apply_chat_template(qmsgs, **kwargs))
    spans, unlocated = _extract_target_spans(
        messages,
        qmsgs,
        rendered,
        label=label,
        masked_tool_call_ids=masked_tool_call_ids,
        allow_short_think=allow_short_think,
        max_short_think_chars=max_short_think_chars,
        auxiliary_target=auxiliary_target,
        train_tool_call_tags=train_tool_call_tags,
        train_assistant_indices=(
            set(int(x) for x in train_assistant_indices) if train_assistant_indices is not None else None
        ),
    )
    ids = [int(x) for x in input_ids]
    text_ids, offsets = _tokenize_with_offsets(tokenizer, rendered)
    positions = _positions_without_insertions(text_ids, ids) if offsets else None
    if positions is not None:
        loss_mask = [0] * len(ids)
        for position, trained in zip(positions, _char_spans_to_token_mask(offsets, spans, len(text_ids)), strict=True):
            loss_mask[position] = trained
    else:
        loss_mask, extra = _mask_via_snippets(ids, spans, tokenizer)
        unlocated.extend(extra)
    if max_length is not None and len(ids) > int(max_length):
        ids = ids[: int(max_length)]
        loss_mask = loss_mask[: int(max_length)]
    labels = [int(tok) if bit else -100 for tok, bit in zip(ids, loss_mask)]
    return {
        "input_ids": ids,
        "labels": labels,
        "loss_mask": loss_mask,
        "spans": [s.__dict__ for s in spans],
        "unlocated": unlocated,
    }


def qwen35_chat_template_supports_tools(tokenizer: Any) -> bool:
    """Whether the tokenizer exposes a Qwen3.5-like chat template."""
    tpl = getattr(tokenizer, "chat_template", None) or ""
    return isinstance(tpl, str) and "<tool_call>" in tpl and "<|im_start|>" in tpl
