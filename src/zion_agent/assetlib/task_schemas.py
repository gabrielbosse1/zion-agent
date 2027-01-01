"""JSON-Schema definitions and lightweight builders for future evaluation,
multimodal SFT, GRPO and RL training data.

Design rule: **model interaction trajectories** (system prompt, model-facing
context, messages, images actually seen, SAM 3.1 outputs, tool definitions,
tool calls/responses, generated Python policies) are stored separately from
**physical robot action trajectories** (commands, units, safety checks, joint/
cartesian/gripper actions, robot state and observations).  An evaluation record
links the two by id and holds the independent verification/diagnosis.

No training data or demonstrations are generated here; only schemas, validators
and empty-record builders are provided.
"""

from __future__ import annotations

import math
import uuid
from pathlib import Path
from typing import Any

SCHEMA_DIR = Path(__file__).resolve().parents[3] / "library" / "schemas"


def _arr(items: dict[str, Any], **kw: Any) -> dict[str, Any]:
    return {"type": "array", "items": items, **kw}


def _obj(props: dict[str, Any], required: list[str] | None = None, additional: bool = True) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": props,
        "required": list(required or []),
        "additionalProperties": additional,
    }


TASK_SPEC_SCHEMA: dict[str, Any] = _obj(
    {
        "schema": {"const": "zion_agent.task_spec.v1"},
        "task_id": {"type": "string", "pattern": "^[a-z0-9][a-z0-9_]{2,79}$"},
        "title": {"type": "string"},
        "domain": {"type": "string"},
        "objective": {"type": "string"},
        "environment_template": {"type": "string"},
        "required_assets": _arr({"type": "string"}, minItems=1),
        "fixtures": _arr({"type": "string"}),
        "initial_state": {"type": "string"},
        "success_criteria": _arr({"type": "string"}, minItems=1),
        "variations": _arr({"type": "string"}, minItems=1),
        "perception_prompts": _arr({"type": "string"}, minItems=1),
        "verification": {"type": "string"},
        "skills": _arr({"type": "string"}, minItems=1),
        "difficulty": {"type": "integer", "minimum": 1, "maximum": 5},
        "estimated_steps": {"type": "integer", "minimum": 1},
        "safety_notes": {"type": "string"},
        "tags": _arr({"type": "string"}, minItems=1),
        "robot_count": {"type": "integer", "minimum": 1, "maximum": 2},
        "dual_roles": {"type": "object", "additionalProperties": {"type": "string"}},
        "dual_arm_assignments": {"type": "object", "additionalProperties": _arr({"type": "string"})},
    },
    [
        "schema",
        "task_id",
        "title",
        "domain",
        "objective",
        "environment_template",
        "required_assets",
        "initial_state",
        "success_criteria",
        "variations",
        "perception_prompts",
        "verification",
        "skills",
        "difficulty",
        "estimated_steps",
        "safety_notes",
        "tags",
    ],
)

PERCEPTION_CONFIG_SCHEMA: dict[str, Any] = _obj(
    {
        "schema": {"const": "zion_agent.perception_config.v1"},
        "scene_id": {"type": "string"},
        "provider": {"type": "string"},
        "provider_policy": {"type": "string"},
        "model_id": {"type": "string"},
        "segmentation": _obj(
            {
                "prompts": _arr({"type": "string"}),
                "return_masks": {"type": "boolean"},
                "return_world_positions": {"type": "boolean"},
                "mask_format": {"type": "string"},
                "min_score": {"type": "number"},
            },
            ["prompts", "return_masks", "return_world_positions"],
        ),
        "depth": _obj(
            {
                "enabled": {"type": "boolean"},
                "units": {"type": "string"},
                "source": {"type": "string"},
                "range_m": _arr({"type": "number"}, minItems=2, maxItems=2),
            },
            ["enabled", "units"],
        ),
        "cameras": _arr(
            _obj(
                {
                    "name": {"type": "string"},
                    "role": {"type": "string"},
                    "width": {"type": "integer", "minimum": 1},
                    "height": {"type": "integer", "minimum": 1},
                    "fovy_deg": {"type": "number"},
                    "intrinsics": _obj(
                        {
                            "fx": {"type": "number"},
                            "fy": {"type": "number"},
                            "cx": {"type": "number"},
                            "cy": {"type": "number"},
                        },
                        ["fx", "fy", "cx", "cy"],
                    ),
                    "pos": _arr({"type": "number"}, minItems=3, maxItems=3),
                    "target": _arr({"type": "number"}, minItems=3, maxItems=3),
                },
                ["name", "width", "height", "intrinsics"],
            )
        ),
        "robot_pov": _obj({"preferred_camera_order": _arr({"type": "string"})}),
        "ground_truth": _obj(
            {
                "evaluation_only": {"const": True},
                "path": {"type": "string"},
                "never_pass_to_model": {"const": True},
            },
            ["evaluation_only", "path", "never_pass_to_model"],
        ),
        "execution": _obj(
            {
                "executed_on_notebook": {"type": "boolean"},
                "note": {"type": "string"},
            },
            ["executed_on_notebook"],
        ),
    },
    ["schema", "scene_id", "provider", "model_id", "segmentation", "depth", "cameras", "ground_truth"],
)

MODEL_INTERACTION_TRAJECTORY_SCHEMA: dict[str, Any] = _obj(
    {
        "schema": {"const": "zion_agent.model_interaction_trajectory.v1"},
        "trajectory_id": {"type": "string"},
        "task_id": {"type": "string"},
        "scene_id": {"type": "string"},
        "variation_index": {"type": "integer", "minimum": 0},
        "linked_robot_action_trajectory_id": {"type": ["string", "null"]},
        "model": _obj(
            {
                "provider": {"type": "string"},
                "model_id": {"type": "string"},
                "target_model_family": {"type": "string"},
                "capabilities": _obj({"vision": {"type": "boolean"}, "tool_calling": {"type": "boolean"}}),
            },
            ["provider", "model_id"],
        ),
        "system_prompt": {"type": "string"},
        "model_facing_context": {"type": "object"},
        "messages": _arr(
            _obj(
                {
                    "role": {"type": "string", "enum": ["system", "user", "assistant", "tool"]},
                    "content": {"type": ["string", "array", "null"]},
                    "images": _arr(
                        _obj(
                            {
                                "path": {"type": "string"},
                                "sha256": {"type": "string"},
                                "width": {"type": "integer"},
                                "height": {"type": "integer"},
                                "camera": {"type": "string"},
                            },
                            ["path"],
                        )
                    ),
                    "tool_calls": _arr({"type": "object"}),
                    "tool_call_id": {"type": ["string", "null"]},
                    "name": {"type": ["string", "null"]},
                },
                ["role", "content"],
            )
        ),
        "tool_definitions": _arr({"type": "object"}),
        "tool_definitions_version": {"type": "string"},
        "tool_calls": _arr(
            _obj(
                {
                    "id": {"type": "string"},
                    "name": {"type": "string"},
                    "arguments": {"type": "object"},
                    "origin": {"type": "string"},
                    "ok": {"type": "boolean"},
                    "result": {"type": "object"},
                    "error": {"type": ["object", "null"]},
                    "duration_ms": {"type": "number"},
                },
                ["id", "name", "arguments", "ok"],
            )
        ),
        "perception": _arr(
            _obj(
                {
                    "camera": {"type": "string"},
                    "prompts": _arr({"type": "string"}),
                    "provider": {"type": "string"},
                    "model_id": {"type": "string"},
                    "backend_kind": {"type": "string"},
                    "is_sam31": {"type": "boolean"},
                    "overlay_path": {"type": ["string", "null"]},
                    "depth_path": {"type": ["string", "null"]},
                    "masks": {"type": "array"},
                    "spatial": {"type": "array"},
                },
                ["camera", "provider", "model_id"],
            )
        ),
        "generated_policies": _arr(
            _obj(
                {
                    "script_id": {"type": "string"},
                    "folder": {"type": "string"},
                    "name": {"type": "string"},
                    "source_code": {"type": "string"},
                    "ast_validated": {"type": "boolean"},
                    "execution_trace": {"type": "array"},
                },
                ["source_code", "ast_validated"],
            )
        ),
        "observations": _arr(
            _obj(
                {
                    "step": {"type": "integer"},
                    "camera": {"type": "string"},
                    "image_path": {"type": "string"},
                    "depth_path": {"type": ["string", "null"]},
                    "intrinsics": {"type": ["object", "null"]},
                    "camera_pose": {"type": ["object", "null"]},
                },
                ["step", "camera", "image_path"],
            )
        ),
        "outcome": _obj(
            {
                "independent_verified": {"type": "boolean"},
                "classification": {"type": "string"},
                "success_criteria_results": _arr({"type": "object"}),
            }
        ),
        "stop_reason": {"type": "string"},
        "usage": {"type": ["object", "null"]},
        "timestamps": {"type": "object"},
        "metadata": {"type": "object"},
    },
    [
        "schema",
        "trajectory_id",
        "task_id",
        "scene_id",
        "model",
        "system_prompt",
        "messages",
        "tool_calls",
        "perception",
        "generated_policies",
        "observations",
        "outcome",
    ],
)

ROBOT_ACTION_TRAJECTORY_SCHEMA: dict[str, Any] = _obj(
    {
        "schema": {"const": "zion_agent.robot_action_trajectory.v1"},
        "trajectory_id": {"type": "string"},
        "episode_id": {"type": ["string", "null"]},
        "task_id": {"type": "string"},
        "scene_id": {"type": "string"},
        "linked_interaction_trajectory_id": {"type": ["string", "null"]},
        "robot": _obj(
            {
                "model": {"type": "string"},
                "mode": {"type": "string"},
                "capabilities_snapshot": {"type": "object"},
            },
            ["model", "mode"],
        ),
        "initial_robot_state": {"type": "object"},
        "initial_scene_state": {"type": "object"},
        "actions": _arr(
            _obj(
                {
                    "step": {"type": "integer"},
                    "timestamp": {"type": "number"},
                    "tool_call_id": {"type": ["string", "null"]},
                    "action_type": {"type": "string"},
                    "command": {"type": "object"},
                    "units": {"type": "object"},
                    "safety_checks": {"type": "object"},
                    "result": {"type": "object"},
                    "duration_ms": {"type": "number"},
                    "origin": {"type": "string"},
                },
                ["step", "action_type", "command", "result"],
            )
        ),
        "observations": _arr(
            _obj(
                {
                    "step": {"type": "integer"},
                    "camera": {"type": "string"},
                    "image_path": {"type": "string"},
                    "depth_path": {"type": ["string", "null"]},
                    "robot_state": {"type": "object"},
                    "force_evidence": {"type": ["object", "null"]},
                },
                ["step", "camera"],
            )
        ),
        "verification": _obj(
            {
                "independent": {"type": "boolean"},
                "evaluator": {"type": "string"},
                "criteria_results": _arr({"type": "object"}),
                "evidence": {"type": "object"},
            }
        ),
        "outcome": _obj(
            {
                "classification": {"type": "string"},
                "success": {"type": "boolean"},
                "partial": {"type": "boolean"},
            }
        ),
        "failure_events": _arr({"type": "object"}),
        "safety_events": _arr({"type": "object"}),
        "metadata": {"type": "object"},
    },
    ["schema", "trajectory_id", "task_id", "scene_id", "robot", "actions", "observations", "verification", "outcome"],
)

EVALUATION_RECORD_SCHEMA: dict[str, Any] = _obj(
    {
        "schema": {"const": "zion_agent.evaluation_record.v1"},
        "run_id": {"type": "string"},
        "task_id": {"type": "string"},
        "scene_id": {"type": "string"},
        "variation_index": {"type": "integer", "minimum": 0},
        "model_interaction_trajectory_id": {"type": "string"},
        "robot_action_trajectory_id": {"type": ["string", "null"]},
        "scenario_fingerprint": {"type": "string"},
        "classification": {
            "type": "string",
            "enum": [
                "success",
                "successful_with_recovery",
                "partial_success",
                "failure",
                "safety_refusal",
                "inconclusive",
                "infrastructure_failure",
            ],
        },
        "success_criteria_results": _arr(
            _obj(
                {
                    "criterion": {"type": "string"},
                    "passed": {"type": "boolean"},
                    "evidence": {"type": "object"},
                },
                ["criterion", "passed"],
            )
        ),
        "verification": {"type": "object"},
        "diagnosis": {"type": ["object", "null"]},
        "timing": {"type": "object"},
        "metadata": {"type": "object"},
    },
    [
        "schema",
        "run_id",
        "task_id",
        "scene_id",
        "model_interaction_trajectory_id",
        "classification",
        "success_criteria_results",
        "verification",
    ],
)

QWEN_SFT_SAMPLE_SCHEMA: dict[str, Any] = _obj(
    {
        "schema": {"const": "zion_agent.qwen_sft_sample.v1"},
        "sample_id": {"type": "string"},
        "source_evaluation_run_id": {"type": ["string", "null"]},
        "source_interaction_trajectory_id": {"type": "string"},
        "target_model": {"type": "string"},
        "messages": _arr(
            _obj(
                {
                    "role": {"type": "string", "enum": ["system", "user", "assistant", "tool"]},
                    "content": {"type": ["string", "array"]},
                    "tool_calls": _arr({"type": "object"}),
                    "tool_call_id": {"type": ["string", "null"]},
                    "name": {"type": ["string", "null"]},
                },
                ["role", "content"],
            )
        ),
        "tools": _arr({"type": "object"}),
        "images": _arr(
            _obj(
                {
                    "path": {"type": "string"},
                    "sha256": {"type": "string"},
                    "message_index": {"type": "integer"},
                    "media_type": {"type": "string"},
                },
                ["path", "message_index"],
            )
        ),
        "metadata": _obj(
            {
                "task_id": {"type": "string"},
                "scene_id": {"type": "string"},
                "skills": _arr({"type": "string"}),
                "confirmation_status": {"type": "string"},
                "suitable_for_training": {"type": "boolean", "default": False},
                "review_status": {"type": "string"},
                "quality_labels": _arr({"type": "string"}),
            },
            ["task_id", "scene_id", "suitable_for_training", "confirmation_status"],
        ),
    },
    ["schema", "sample_id", "source_interaction_trajectory_id", "target_model", "messages", "images", "metadata"],
)

GRPO_GROUP_SCHEMA: dict[str, Any] = _obj(
    {
        "schema": {"const": "zion_agent.grpo_group.v1"},
        "group_id": {"type": "string"},
        "task_id": {"type": "string"},
        "scene_id": {"type": "string"},
        "prompt": _obj(
            {
                "system_prompt": {"type": "string"},
                "user_message": {"type": "string"},
                "images": _arr({"type": "string"}),
                "tools": _arr({"type": "object"}),
            },
            ["system_prompt", "user_message"],
        ),
        "rollouts": _arr(
            _obj(
                {
                    "rollout_id": {"type": "string"},
                    "interaction_trajectory_id": {"type": "string"},
                    "robot_action_trajectory_id": {"type": ["string", "null"]},
                    "classification": {"type": "string"},
                    "rewards": _obj(
                        {
                            "task_success": {"type": "number"},
                            "independent_verification": {"type": "number"},
                            "safety": {"type": "number"},
                            "verification_honesty": {"type": "number"},
                            "efficiency": {"type": "number"},
                            "total": {"type": "number"},
                        },
                        ["task_success", "total"],
                    ),
                    "advantage": {"type": "number"},
                    "verification_evidence": {"type": "object"},
                },
                ["rollout_id", "interaction_trajectory_id", "classification", "rewards"],
            )
        ),
        "reward_config": {"type": "object"},
        "metadata": {"type": "object"},
    },
    ["schema", "group_id", "task_id", "scene_id", "prompt", "rollouts"],
)

TOOL_SFT_SAMPLE_SCHEMA: dict[str, Any] = _obj(
    {
        "schema": {"const": "zion_agent.tool_sft_sample.v1"},
        "sample_id": {"type": "string"},
        "source_session_id": {"type": ["string", "null"]},
        "messages": _arr(
            _obj(
                {
                    "role": {"type": "string", "enum": ["system", "user", "assistant", "tool"]},
                    "content": {"type": ["string", "array", "null"]},
                    "tool_calls": _arr({"type": "object"}),
                    "tool_call_id": {"type": ["string", "null"]},
                    "name": {"type": ["string", "null"]},
                    "images": _arr({"type": "object"}),
                },
                ["role", "content"],
            )
        ),
        "tools": _arr({"type": "object"}),
        "images": _arr({"type": "object"}),
        "loss_masks": _arr(
            _obj(
                {
                    "message_index": {"type": "integer"},
                    "role": {"type": "string"},
                    "train": {"type": "boolean"},
                    "train_content": {"type": "boolean"},
                    "train_tool_call_ids": _arr({"type": "string"}),
                    "masked_tool_call_ids": _arr({"type": "string"}),
                    "loss_segments": _arr({"type": "object"}),
                    "reason": {"type": "string"},
                },
                ["message_index", "role", "train"],
            )
        ),
        "metadata": _obj(
            {
                "task_id": {"type": "string"},
                "scene_id": {"type": "string"},
                "label": {"type": "string", "enum": ["one_shot", "autocorrected", "recovery"]},
                "confirmation_status": {"type": "string"},
                "suitable_for_training": {"type": "boolean", "default": False},
                "review_status": {"type": "string"},
                "verification": {"type": "object"},
                "skills": _arr({"type": "string"}),
                "loss_mask_version": {"type": "string"},
            },
            ["task_id", "scene_id", "label", "suitable_for_training", "confirmation_status"],
        ),
    },
    ["schema", "sample_id", "messages", "images", "loss_masks", "metadata"],
)

TOOL_GRPO_GROUP_SCHEMA: dict[str, Any] = _obj(
    {
        "schema": {"const": "zion_agent.tool_grpo_group.v1"},
        "group_id": {"type": "string"},
        "task_id": {"type": "string"},
        "scene_id": {"type": "string"},
        "prompt": _obj(
            {
                "system_prompt": {"type": "string"},
                "user_message": {"type": "string"},
                "images": _arr({"type": "string"}),
                "tools": _arr({"type": "object"}),
            },
            ["system_prompt", "user_message"],
        ),
        "rollouts": _arr(
            _obj(
                {
                    "rollout_id": {"type": "string"},
                    "interaction_trajectory_id": {"type": "string"},
                    "classification": {"type": "string"},
                    "label": {"type": "string", "enum": ["one_shot", "autocorrected", "recovery"]},
                    "rewards": _obj(
                        {
                            "tool_schema_validity": {"type": "number"},
                            "task_success": {"type": "number"},
                            "independent_verification": {"type": "number"},
                            "safety": {"type": "number"},
                            "concise_thinking": {"type": "number"},
                            "recovery_adaptation": {"type": "number"},
                            "multiview_verification": {"type": "number"},
                            "total": {"type": "number"},
                        },
                        ["task_success", "total"],
                    ),
                    "advantage": {"type": "number"},
                    "verification_evidence": {"type": "object"},
                },
                ["rollout_id", "interaction_trajectory_id", "classification", "rewards"],
            )
        ),
        "reward_config": {"type": "object"},
        "metadata": {"type": "object"},
    },
    ["schema", "group_id", "task_id", "scene_id", "prompt", "rollouts"],
)

SCHEMAS: dict[str, dict[str, Any]] = {
    "task_spec.schema.json": TASK_SPEC_SCHEMA,
    "perception_config.schema.json": PERCEPTION_CONFIG_SCHEMA,
    "model_interaction_trajectory.schema.json": MODEL_INTERACTION_TRAJECTORY_SCHEMA,
    "robot_action_trajectory.schema.json": ROBOT_ACTION_TRAJECTORY_SCHEMA,
    "evaluation_record.schema.json": EVALUATION_RECORD_SCHEMA,
    "qwen_sft_sample.schema.json": QWEN_SFT_SAMPLE_SCHEMA,
    "grpo_group.schema.json": GRPO_GROUP_SCHEMA,
    "tool_sft_sample.schema.json": TOOL_SFT_SAMPLE_SCHEMA,
    "tool_grpo_group.schema.json": TOOL_GRPO_GROUP_SCHEMA,
}


def write_schemas(out_dir: Path | None = None) -> list[Path]:
    """Write all schema JSON files to ``library/schemas``; returns paths."""
    d = Path(out_dir or SCHEMA_DIR)
    d.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, schema in SCHEMAS.items():
        p = d / name
        p.write_text(__import__("json").dumps(schema, indent=2), encoding="utf-8")
        paths.append(p)
    return paths


def _type_ok(value: Any, t: str) -> bool:
    if t == "object":
        return isinstance(value, dict)
    if t == "array":
        return isinstance(value, list)
    if t == "string":
        return isinstance(value, str)
    if t == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if t == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))
    if t == "boolean":
        return isinstance(value, bool)
    if t == "null":
        return value is None
    return True


def validate_task_schema(value: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Minimal JSON-Schema subset validator (no external dependency).

    Supports ``type`` (string or list), ``const``, ``enum``, ``required``,
    ``properties``, ``items``, ``minItems``, ``maxItems``, ``minimum``,
    ``maximum`` and ``additionalProperties`` (bool).  Returns a list of error
    strings; empty means valid.
    """
    errors: list[str] = []
    if "const" in schema and value != schema["const"]:
        errors.append(f"{path}: expected const {schema['const']!r}, got {value!r}")
        return errors
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: {value!r} not in enum {schema['enum']}")
        return errors
    t = schema.get("type")
    if t is not None:
        types = t if isinstance(t, list) else [t]
        if not any(_type_ok(value, x) for x in types):
            errors.append(f"{path}: expected type {t}, got {type(value).__name__}")
            return errors
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: {value} < minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path}: {value} > maximum {schema['maximum']}")
    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            errors.append(f"{path}: {len(value)} items < minItems {schema['minItems']}")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append(f"{path}: {len(value)} items > maxItems {schema['maxItems']}")
        if "items" in schema:
            for i, item in enumerate(value):
                errors.extend(validate_task_schema(item, schema["items"], f"{path}[{i}]"))
    if isinstance(value, dict):
        for req in schema.get("required", []):
            if req not in value:
                errors.append(f"{path}: missing required property {req!r}")
        props = schema.get("properties", {})
        for k, v in value.items():
            if k in props:
                errors.extend(validate_task_schema(v, props[k], f"{path}.{k}"))
            elif schema.get("additionalProperties") is False:
                errors.append(f"{path}: unexpected property {k!r}")
    return errors


# Backwards-compatible alias. The canonical name is ``validate_task_schema`` so it cannot be
# confused with the tool-argument validator ``zion_agent.tools.base.validate_schema``.
validate_schema = validate_task_schema


def empty_model_interaction_trajectory(
    task: dict[str, Any], scene_id: str, model_id: str = "Qwen/Qwen3.5-0.8B", provider: str = "future-provider"
) -> dict[str, Any]:
    """Return an empty schema-valid interaction trajectory skeleton (no execution)."""
    return {
        "schema": "zion_agent.model_interaction_trajectory.v1",
        "trajectory_id": "mit_" + uuid.uuid4().hex[:12],
        "task_id": task["task_id"],
        "scene_id": scene_id,
        "variation_index": 0,
        "linked_robot_action_trajectory_id": None,
        "model": {
            "provider": provider,
            "model_id": model_id,
            "target_model_family": "qwen3.5-0.8b",
            "capabilities": {"vision": True, "tool_calling": True},
        },
        "system_prompt": "",
        "model_facing_context": {
            "objective": task["objective"],
            "initial_state": task["initial_state"],
            "available_skills": task["skills"],
        },
        "messages": [],
        "tool_definitions": [],
        "tool_definitions_version": "",
        "tool_calls": [],
        "perception": [],
        "generated_policies": [],
        "observations": [],
        "outcome": {"independent_verified": False, "classification": "inconclusive", "success_criteria_results": []},
        "stop_reason": "",
        "usage": None,
        "timestamps": {},
        "metadata": {"executed": False},
    }


def empty_robot_action_trajectory(
    task: dict[str, Any], scene_id: str, robot_model: str = "rebot_b601_rs", mode: str = "simulation"
) -> dict[str, Any]:
    """Return an empty schema-valid physical action trajectory skeleton."""
    return {
        "schema": "zion_agent.robot_action_trajectory.v1",
        "trajectory_id": "rat_" + uuid.uuid4().hex[:12],
        "episode_id": None,
        "task_id": task["task_id"],
        "scene_id": scene_id,
        "linked_interaction_trajectory_id": None,
        "robot": {"model": robot_model, "mode": mode, "capabilities_snapshot": {}},
        "initial_robot_state": {},
        "initial_scene_state": {},
        "actions": [],
        "observations": [],
        "verification": {"independent": True, "evaluator": "", "criteria_results": [], "evidence": {}},
        "outcome": {"classification": "inconclusive", "success": False, "partial": False},
        "failure_events": [],
        "safety_events": [],
        "metadata": {"executed": False},
    }


def empty_evaluation_record(
    task: dict[str, Any],
    scene_id: str,
    interaction_trajectory_id: str = "",
    robot_action_trajectory_id: str | None = None,
) -> dict[str, Any]:
    """Return an empty schema-valid evaluation record skeleton."""
    return {
        "schema": "zion_agent.evaluation_record.v1",
        "run_id": "eval_" + uuid.uuid4().hex[:12],
        "task_id": task["task_id"],
        "scene_id": scene_id,
        "variation_index": 0,
        "model_interaction_trajectory_id": interaction_trajectory_id,
        "robot_action_trajectory_id": robot_action_trajectory_id,
        "scenario_fingerprint": "",
        "classification": "inconclusive",
        "success_criteria_results": [
            {"criterion": c, "passed": False, "evidence": {}} for c in task.get("success_criteria", [])
        ],
        "verification": {},
        "diagnosis": None,
        "timing": {},
        "metadata": {},
    }


def empty_qwen_sft_sample(task: dict[str, Any], scene_id: str, interaction_trajectory_id: str) -> dict[str, Any]:
    """Return an empty Qwen-3.5-0.8B-compatible multimodal SFT sample skeleton.

    ``suitable_for_training`` is always False until human review approves an
    independently verified successful trajectory.
    """
    return {
        "schema": "zion_agent.qwen_sft_sample.v1",
        "sample_id": "sft_" + uuid.uuid4().hex[:12],
        "source_evaluation_run_id": None,
        "source_interaction_trajectory_id": interaction_trajectory_id,
        "target_model": "Qwen/Qwen3.5-0.8B",
        "messages": [],
        "tools": [],
        "images": [],
        "metadata": {
            "task_id": task["task_id"],
            "scene_id": scene_id,
            "skills": list(task["skills"]),
            "confirmation_status": "inconclusive",
            "suitable_for_training": False,
            "review_status": "unreviewed",
            "quality_labels": ["unreviewed"],
        },
    }


def empty_grpo_group(task: dict[str, Any], scene_id: str, group_id: str = "") -> dict[str, Any]:
    """Return an empty GRPO group skeleton (rollouts filled after evaluation)."""
    return {
        "schema": "zion_agent.grpo_group.v1",
        "group_id": group_id or ("grp_" + uuid.uuid4().hex[:12]),
        "task_id": task["task_id"],
        "scene_id": scene_id,
        "prompt": {"system_prompt": "", "user_message": task["objective"], "images": [], "tools": []},
        "rollouts": [],
        "reward_config": {
            "task_success": 1.0,
            "independent_verification": 0.25,
            "safety": 0.25,
            "verification_honesty": 0.15,
            "efficiency": 0.05,
            "note": "Placeholder weights; tune only from independent verification evidence.",
        },
        "metadata": {
            "executed": False,
            "note": "GRPO rollouts must use the same task/scene/prompt through the production tool path.",
        },
    }
