"""SFT data formatting for Qwen 3.5: compact prompts, tool outputs, decision points.

Instead of training on 100k-token full demonstrations with all 76 tool schemas,
this module produces compact, reusable *decision-point* samples:

* the system prompt and tool schemas are compacted to the relevant tools;
* verbose tool responses (depth grids, image paths, RLE masks) are reduced to
  structured summaries while preserving scalar observations and errors;
* each assistant tool-calling turn becomes a separate context -> plan/tool-call
  training example (learning reusable tool-use decisions, not long action
  memorization);
* prompt variations (EN/pt-BR, structures) replace only the objective wording;
* synthetic physical-reasoning rows become auxiliary answer-target samples.

All samples keep the strict contract: only the assistant target (tool-call XML
blocks + guarded short plan text, or explicit auxiliary answer content) is
trainable; system/user/observations/tool responses/final prose are masked.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from ..agent.prompt_files import load_prompt
from ..robots.contact_skills import CONTACT_SKILLS
from .contracts import ALLOWED_THINK_MAX_CHARS
from .physical_reasoning import PHYSICAL_SCHEMA, PHYSICAL_SYSTEM_PROMPT
from .prompt_variation import PromptVariant, PromptVariationStore, apply_prompt_variation
from .qwen35_chat import POLICY_TOOLS, policy_tools

SFT_SAMPLE_SCHEMA = "zion_agent.qwen35_sft_sample.v1"

COMPACT_ROBOTICS_SYSTEM_PROMPT = load_prompt("qwen35").text

_STATE = ("tcp_pose.position_m", "tcp_pose.euler_rpy_deg", "gripper_open_percent", "joint_positions_deg")
_MOTION = (
    "reached",
    "code",
    "message",
    "error",
    "clipped",
    *(f"final_state.{k}" for k in _STATE),
    "final_state.force_telemetry.contact_force_n",
    "final_state.force_telemetry.overload",
    "final_state.force_telemetry.slip",
)
_FORCE = (
    "contact_force_n",
    "left_force_n",
    "right_force_n",
    "peak_force_n",
    "opening_percent",
    "width_m",
    "slip",
    "overload",
    "damage.damaged",
)
_CONTACT = (
    "result",
    "next_step",
    "moved_m",
    "side_moved_m",
    "turned_deg",
    "push_n",
    "torque_nm",
    "tcp_position_m",
)
# The fields of each tool's result that the policy reads. Everything the next decision
# needs must be here: a value the model never sees is a value it learns to invent.
RESULT_FIELDS: dict[str, tuple[str, ...]] = {
    "get_robot_capabilities": (
        "capabilities.arm_dof",
        "capabilities.arms",
        "capabilities.cameras",
        "capabilities.joints.*.limit_deg",
        "capabilities.end_effector.max_width_m",
        "capabilities.force_source",
        "capabilities.workspace",
        "arms",
    ),
    "get_robot_state": ("arm_id", *_STATE, "estop_latched", "effort.contact_force_n", "effort.width_m"),
    "get_tcp_pose": ("position_m", "quaternion_wxyz", "euler_rpy_deg"),
    "get_force_telemetry": _FORCE,
    "get_image": ("camera", "width", "height"),
    "inspect_multiview": ("views.*.camera",),
    "get_depth_map": ("camera", "stats"),
    "localize_object": (
        "camera",
        "instance_count",
        "instances.*.label",
        "instances.*.score",
        "instances.*.centroid_px",
        "instances.*.spatial.centroid_world_m",
        "instances.*.spatial.extent_m",
        "instances.*.spatial.yaw_deg",
        "instances.*.spatial.method",
        "instances.*.spatial.position_error_m",
        "instances.*.grasp_suggestion.grasp_point_world_m",
        "instances.*.grasp_suggestion.expected_width_m",
        "spatial_note",
    ),
    "solve_ik": (
        "converged",
        "message",
        "joint_positions_deg",
        "collision_free",
        "collisions",
        "limit_margin_deg",
        "near_singularity",
        "position_error_m",
    ),
    "check_collision": ("collision_free", "collisions", "self_collisions", "object_contacts", "min_clearance_m"),
    "move_to_pose": _MOTION,
    "move_linear": _MOTION,
    "move_relative": _MOTION,
    "move_to_joints": _MOTION,
    "move_home": _MOTION,
    "move_ready": _MOTION,
    "rotate_tcp": _MOTION,
    "set_gripper": _MOTION,
    "servo_contact_move": (
        "reason",
        "contact_reached",
        "backed_off",
        "distance_moved_m",
        "contact_force_n",
        "final_tcp_pose.position_m",
    ),
    **{name: _CONTACT for name in CONTACT_SKILLS},
    "grasp_object": (
        "state",
        "force_reached",
        "contact_force_n",
        "final_opening_percent",
        "final_width_m",
        "prediction_matches",
        "confirmed",
        "message",
    ),
}
# Keys that only serve people or files; used for tools without an entry above.
_DROP_KEYS = {
    "saved_path",
    "source_image_path",
    "overlay_path",
    "npy_path",
    "image_base64",
    "mask_rle",
    "mask",
    "binary_mask",
    "raw",
    "debug",
    "media_files",
    "llm_images",
    "note",
    "extra",
    "depth_grid",
    "samples",
    "alternatives",
    "motion_timing",
    "end_effector_config",
}
_MAX_ITEMS = 8


def _round(value: Any) -> Any:
    """Drop unread keys and round floats to what the sensors resolve (0.1 mm, 0.001 deg)."""
    if isinstance(value, float):
        return round(value, 4) + 0.0
    if isinstance(value, dict):
        return {str(k): _round(v) for k, v in value.items() if str(k) not in _DROP_KEYS and v is not None}
    if isinstance(value, (list, tuple)):
        kept = [_round(v) for v in value[:_MAX_ITEMS]]
        return kept + [f"{len(value) - _MAX_ITEMS} more"] if len(value) > _MAX_ITEMS else kept
    return value


def _select(value: Any, paths: list[list[str]]) -> Any:
    """Keep only ``paths`` of ``value``; ``*`` matches every key or list item."""
    if any(not path for path in paths):
        return _round(value)
    if isinstance(value, list):
        inner = [path[1:] for path in paths if path[0] == "*"]
        return _round([_select(item, inner) for item in value]) if inner else None
    if not isinstance(value, dict):
        return None
    out = {}
    for key, item in value.items():
        picked = _select(item, below) if (below := [p[1:] for p in paths if p[0] in (key, "*")]) else None
        if picked not in (None, {}, []):
            out[str(key)] = picked
    return out


def compact_tool_result(content: Any) -> str:
    """Return the tool result as the policy sees it, in training and in rollouts.

    Failed calls keep their whole error. Successful calls keep :data:`RESULT_FIELDS`; a tool
    without an entry keeps everything except long or human-only values. The result is always
    complete JSON: it is never cut in the middle.
    """
    parsed = json.loads(content) if isinstance(content, str) else content
    data = parsed.get("data") or {}
    fields = RESULT_FIELDS.get(str(parsed.get("tool")))
    kept = _select(data, [f.split(".") for f in fields]) if fields and parsed.get("ok") else _round(data)
    out: dict[str, Any] = {"ok": parsed.get("ok")}
    if parsed.get("error"):
        out["error"] = _round(parsed["error"])
    if kept:
        out["data"] = kept
    return json.dumps(out, ensure_ascii=False, separators=(",", ":"))


def compact_user_message(content: str) -> str:
    """Return the objective without the environment snapshot.

    The snapshot repeats what ``get_robot_capabilities`` and ``get_robot_state`` report, and
    the prompt makes the policy call both first.
    """
    return str(content).split("Environment snapshot (JSON):", 1)[0].strip()


def _collect_image_refs(
    row: dict[str, Any], message_indices: set[int], base_dir: str | Path | None = None, max_images: int = 2
) -> tuple[dict[int, list[Any]], list[dict[str, Any]]]:
    """Load optional PIL images for selected messages and keep compact refs."""
    from PIL import Image

    by_msg: dict[int, list[Any]] = {}
    refs: list[dict[str, Any]] = []
    root = Path(base_dir) if base_dir is not None else None
    candidates: list[tuple[int, dict[str, Any]]] = []
    for img in row.get("images") or []:
        if isinstance(img, dict):
            mi = int(img.get("message_index", -1))
            if mi in message_indices:
                candidates.append((mi, img))
    # Also collect images attached directly to messages.
    for mi, m in enumerate(row.get("messages") or []):
        if mi not in message_indices:
            continue
        for img in m.get("images") or []:
            if isinstance(img, dict):
                candidates.append((mi, img))
    # Prefer the most recent images.
    candidates = candidates[-max(1, int(max_images)) :]
    for mi, ref in candidates:
        raw_path = str(ref.get("path") or "")
        if not raw_path:
            continue
        p = Path(raw_path)
        if not p.is_absolute() and root is not None:
            p = root / p
        # A sample that lost its picture would teach the model to act without looking.
        im = Image.open(str(p)).convert("RGB")
        by_msg.setdefault(mi, []).append(im)
        refs.append(
            {
                "message_index": mi,
                "path": str(ref.get("path") or p.name),
                "kind": ref.get("kind") or "camera_image",
                "caption": str(ref.get("caption") or "")[:160],
            }
        )
    return by_msg, refs


def build_decision_point_samples(
    row: dict[str, Any],
    *,
    variations: list[PromptVariant] | None = None,
    base_dir: str | Path | None = None,
    include_images: bool = False,
    max_plan_chars: int = ALLOWED_THINK_MAX_CHARS,
    train_tool_call_tags: bool = True,
) -> list[dict[str, Any]]:
    """Convert one full trajectory row into compact decision-point SFT samples."""
    messages = list(row.get("messages") or [])
    if not messages:
        return []
    row_id = str(
        row.get("sample_id")
        or row.get("metadata", {}).get("sample_id")
        or hashlib.sha1(json.dumps(messages, sort_keys=True, default=str).encode()).hexdigest()[:10]
    )
    label = str((row.get("metadata") or {}).get("label") or row.get("label") or "one_shot")
    masked_ids = list((row.get("metadata") or {}).get("masked_tool_call_ids") or [])
    variations = list(variations or [])
    samples: list[dict[str, Any]] = []
    assistant_indices = [
        i for i, m in enumerate(messages) if str(m.get("role")) == "assistant" and (m.get("tool_calls") or [])
    ]
    tools = policy_tools(row["tools"])
    for order, idx in enumerate(assistant_indices):
        target = messages[idx]
        calls = [c for c in (target.get("tool_calls") or []) if isinstance(c, dict)]
        if not calls:
            continue
        # Skip turns whose calls are all masked/invalid for this contract.
        valid_calls = [c for c in calls if not c.get("parse_error") and c.get("name")]
        if not valid_calls:
            continue
        # Build compact context: system + user objective + selected prior messages.
        context: list[dict[str, Any]] = []
        for mi in range(0, idx + 1):
            m = messages[mi]
            role = str(m.get("role") or "")
            rec = copy.deepcopy(m)
            if role == "system":
                rec["content"] = COMPACT_ROBOTICS_SYSTEM_PROMPT
            elif role == "user":
                rec["content"] = compact_user_message(str(m.get("content") or ""))
                rec.pop("images", None)
            elif role == "tool":
                rec["content"] = compact_tool_result(m.get("content"))
                rec.pop("images", None)
            elif role == "assistant":
                content = str(m.get("content") or "")
                if len(content) > max_plan_chars:
                    rec["content"] = ""
                if mi < idx:
                    # Prior assistant calls are context, not targets (masked by builder).
                    pass
            context.append(rec)
        # Apply prompt variation to user objective only.
        sample_meta: dict[str, Any] = {
            "source_sample_id": row_id,
            "task_id": str((row.get("metadata") or {}).get("task_id") or row.get("objective") or row_id),
            "scene_id": str((row.get("metadata") or {}).get("scene_id") or ""),
            "label": label,
            "masked_tool_call_ids": masked_ids,
            "allow_short_think": True,
            "auxiliary_target": False,
            "train_tool_call_tags": bool(train_tool_call_tags),
            "decision_index": int(idx),
            "target_tool_names": [str(c.get("name")) for c in valid_calls],
            "source_kind": "trajectory_decision_point",
            "train_assistant_indices": [len(context) - 1],
        }
        variant = None
        if variations:
            variant = variations[order % len(variations)]
            sample_row = {
                "messages": context,
                "tools": row.get("tools") or [],
                "metadata": sample_meta,
            }
            sample_row = apply_prompt_variation(sample_row, variant)
            context = sample_row["messages"]
            sample_meta = sample_row["metadata"]
        unknown = {str(c["name"]) for c in valid_calls} - set(POLICY_TOOLS)
        if unknown:
            raise ValueError(f"{row_id} calls {sorted(unknown)}, which are not in POLICY_TOOLS")
        images_by_msg: dict[int, list[Any]] = {}
        image_refs: list[dict[str, Any]] = []
        if include_images:
            image_msgs = {i for i, m in enumerate(context) if str(m.get("role")) in ("user", "tool")}
            images_by_msg, image_refs = _collect_image_refs(row, image_msgs, base_dir=base_dir, max_images=1)
        sample = {
            "schema": SFT_SAMPLE_SCHEMA,
            "sample_id": f"{row_id}__dp{idx}",
            "messages": context,
            "tools": tools,
            "images": image_refs,
            "images_by_message": images_by_msg,
            "metadata": sample_meta,
        }
        samples.append(sample)
    return samples


def build_auxiliary_sft_samples(
    physical_rows: Iterable[dict[str, Any]],
    *,
    max_samples: int | None = None,
) -> list[dict[str, Any]]:
    """Convert physical-reasoning rows into auxiliary answer-target SFT samples."""
    out: list[dict[str, Any]] = []
    for i, row in enumerate(physical_rows):
        if max_samples is not None and len(out) >= int(max_samples):
            break
        if row.get("schema") != PHYSICAL_SCHEMA:
            continue
        answer = str(row.get("answer") or "")
        question = ""
        for m in row.get("messages") or []:
            if m.get("role") == "user":
                question = str(m.get("content") or "")
                break
        out.append(
            {
                "schema": SFT_SAMPLE_SCHEMA,
                "sample_id": str(row.get("id") or f"physical_{i}"),
                "messages": [
                    {"role": "system", "content": PHYSICAL_SYSTEM_PROMPT},
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer},
                ],
                "tools": [],
                "images": [],
                "images_by_message": {},
                "metadata": {
                    "auxiliary_target": True,
                    "allow_short_think": False,
                    "label": "one_shot",
                    "task_id": str(row.get("task_type") or "physical_reasoning"),
                    "task_type": row.get("task_type"),
                    "language": row.get("language"),
                    "split": row.get("split"),
                    "robot_id": row.get("robot_id"),
                    "difficulty": row.get("difficulty"),
                    "source_kind": "physical_reasoning_auxiliary",
                    "synthetic_relational_supervision": True,
                },
            }
        )
    return out


def _pick_wordings(
    candidates: list[PromptVariant], languages: tuple[str, ...], count: int, key: str
) -> list[PromptVariant]:
    """Choose ``count`` different wordings, taking the languages in turn."""
    start = hashlib.sha256(key.encode()).digest()
    pools = []
    for language in languages:
        # The "concise" wording repeats the canonical one.
        pool = list({v.text: v for v in reversed(candidates) if v.language == language}.values())
        if pool:
            offset = start[0] % len(pool)
            pools.append(pool[offset:] + pool[:offset])
    if pools:
        first = start[1] % len(pools)
        pools = pools[first:] + pools[:first]
    turns = [pool[i] for i in range(max(map(len, pools), default=0)) for pool in pools if i < len(pool)]
    return turns[:count]


def _mixed_kinds(rows: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    """Order rows so that any first part of them holds every kind of question about equally."""
    kinds: dict[str, list[dict[str, Any]]] = {}
    for row in sorted(rows, key=lambda r: hashlib.sha256(f"{seed}:{r.get('id')}".encode()).hexdigest()):
        kinds.setdefault(str(row.get("task_type")), []).append(row)
    longest = max(map(len, kinds.values()), default=0)
    return [rows_[i] for i in range(longest) for _, rows_ in sorted(kinds.items()) if i < len(rows_)]


def build_sft_sample_set(
    rows: list[dict[str, Any]],
    *,
    variation_store: PromptVariationStore | None = None,
    physical_rows: list[dict[str, Any]] | None = None,
    include_images: bool = False,
    base_dir: str | Path | None = None,
    languages: tuple[str, ...] = ("en", "pt-BR"),
    variants_per_task: int = 2,
    auxiliary_ratio: float = 0.15,
    max_auxiliary: int = 400,
    seed: int = 3407,
) -> dict[str, Any]:
    """Build the complete compact SFT sample set (decision points + variations + auxiliary)."""
    decision_samples: list[dict[str, Any]] = []
    for r in rows:
        row_variants: list[PromptVariant] = []
        if variation_store is not None:
            task_id = str((r.get("metadata") or {}).get("task_id") or r.get("objective") or "")
            # Match task id against prompt store; fall back to sample_id prefix.
            candidates = []
            for key in (task_id, str(r.get("sample_id") or "").split("__")[0]):
                if key:
                    candidates = variation_store.variants_for(key, split="train")
                    if candidates:
                        break
            row_variants = _pick_wordings(candidates, languages, max(1, int(variants_per_task)), f"{seed}:{task_id}")
        decision_samples.extend(
            build_decision_point_samples(
                r,
                variations=row_variants,
                base_dir=base_dir,
                include_images=include_images,
            )
        )
    aux: list[dict[str, Any]] = []
    if physical_rows:
        train_phys = _mixed_kinds([p for p in physical_rows if p.get("split") == "train"], seed)
        aux = build_auxiliary_sft_samples(train_phys, max_samples=max_auxiliary)
    # Mix auxiliary examples proportionally (deterministic interleave).
    n_main = len(decision_samples)
    n_aux_target = (
        int(round(n_main * max(0.0, float(auxiliary_ratio)) / max(1e-6, 1.0 - float(auxiliary_ratio)))) if n_main else 0
    )
    aux_mix: list[dict[str, Any]] = []
    if aux and n_aux_target > 0:
        for i in range(n_aux_target):
            aux_mix.append(copy.deepcopy(aux[i % len(aux)]))
            aux_mix[-1]["sample_id"] = f"{aux_mix[-1]['sample_id']}__mix{i}"
    combined = decision_samples + aux_mix
    # Deterministic shuffle for trainer batching.
    combined.sort(key=lambda s: hashlib.sha256(f"{seed}:{s['sample_id']}".encode()).hexdigest())
    return {
        "schema": "zion_agent.qwen35_sft_dataset.v1",
        "counts": {
            "decision_points": len(decision_samples),
            "auxiliary": len(aux_mix),
            "total": len(combined),
        },
        "samples": combined,
    }


def validate_sft_sample_basic(sample: dict[str, Any]) -> list[str]:
    """Lightweight structural validation before tokenization."""
    errors: list[str] = []
    if sample.get("schema") != SFT_SAMPLE_SCHEMA:
        errors.append("invalid_schema")
    msgs = sample.get("messages") or []
    if not msgs:
        errors.append("empty_messages")
        return errors
    if not any(str(m.get("role")) == "assistant" for m in msgs):
        errors.append("missing_assistant")
    meta = sample.get("metadata") or {}
    if meta.get("auxiliary_target"):
        assistant = [m for m in msgs if str(m.get("role")) == "assistant"]
        if not assistant or not str(assistant[-1].get("content") or "").strip():
            errors.append("missing_auxiliary_answer")
    else:
        target = msgs[-1]
        if str(target.get("role")) != "assistant" or not target.get("tool_calls"):
            errors.append("last_message_not_tool_call_target")
    return errors
