"""SFT data formatting for Qwen 3.5: production-matched prompts, tool outputs, decision points.

The recorded session messages already carry exactly what the production harness sends to
the model: the system prompt (``agent.md``), the user observation message (objective +
environment snapshot), and the full sanitized tool result.  This module preserves that
content verbatim so the model trains on the same prompt it sees at deployment, and
produces reusable *decision-point* samples:

* the system prompt, tool schemas and tool results are kept as the harness sends them
  (full tool registry, full sanitized results), not a compacted training-only re-format;
* each assistant tool-calling turn becomes a separate context -> plan/tool-call
  training example (learning reusable tool-use decisions, not long action
  memorization);
* prompt variations (EN/pt-BR, structures) replace only the objective wording;
* synthetic physical-reasoning rows become auxiliary answer-target samples.

All samples keep the strict contract: only the assistant target (tool-call XML
blocks, guarded short plan text, the closing final answer, or explicit auxiliary
answer content) is trainable; system/user/observations/tool responses and prose
on tool-calling turns are masked.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from ..agent.model_interface import IMAGE_NOTICE_LEAD, scrub_media_paths
from ..robots.contact_skills import CONTACT_SKILLS
from .contracts import ALLOWED_THINK_MAX_CHARS
from .physical_reasoning import PHYSICAL_SCHEMA
from .prompt_variation import PromptVariant, PromptVariationStore, apply_prompt_variation
from .qwen35_chat import deployed_tool_definitions, normalize_tool_list

SFT_SAMPLE_SCHEMA = "zion_agent.qwen35_sft_sample.v1"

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
)
_FORCE = (
    "contact_force_n",
    "left_force_n",
    "right_force_n",
    "opening_percent",
    "width_m",
    "overload",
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
        "capabilities.end_effector.jaw_gap_closed_m",
        "capabilities.end_effector.jaw_gap_travel_m",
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
        "instances.*.bbox_xyxy",
        "instances.*.spatial.centroid_world_m",
        "instances.*.spatial.extent_m",
        "instances.*.spatial.bbox_3d_min_m",
        "instances.*.spatial.bbox_3d_max_m",
        "instances.*.spatial.yaw_deg",
        "instances.*.spatial.reason",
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
    "check_collision": ("collision_free", "collisions", "self_collisions", "within_margin"),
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
        "next_step",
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
    "grip_by_sight": ("held", "state", "stopped_by", "grip_force_n", "width_m", "attempts", "message"),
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
    "recovery_hint",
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


IMAGE_OBSERVATION_MESSAGE = "Images returned by the tool call(s) above."


# NOTE: this module previously defined its own ``scrub_model_text`` that only stripped media
# paths. That behaviour is ``agent.model_interface.scrub_media_paths`` (imported above); the
# sim2real ``scrub_model_text`` is a different, stronger sanitiser and must not be confused
# with it, so the misleading duplicate name was removed rather than aliased.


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
    # A tool can run without doing what was asked, such as a movement to a place out of reach.
    done = parsed.get("ok") and not (isinstance(data, dict) and data.get("ok") is False)
    out: dict[str, Any] = {"ok": done}
    if parsed.get("error"):
        out["error"] = _round(parsed["error"])
    if kept:
        out["data"] = kept
    rendered = json.dumps(out, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    # The compact policy has no get_tracked_objects tool; never point the model at it.
    return rendered.replace("get_tracked_objects", "localize_object")


def compact_user_message(content: Any, *, has_images: bool = False) -> str:
    """Return the objective without the environment snapshot or image paths.

    Image-observation notices and paths are replaced with neutral text, so scenario names,
    labels, seeds and media filenames never reach the model as prompt content.
    """
    text = str(content or "")
    if text.lstrip().lower().startswith("images returned") or (
        has_images and not text.lstrip().startswith("Objective:")
    ):
        return IMAGE_OBSERVATION_MESSAGE
    text = text.split("Environment snapshot (JSON):", 1)[0].strip()
    return scrub_media_paths(text).strip()


def model_message_for_training(
    message: dict[str, Any],
    *,
    max_plan_chars: int | None = ALLOWED_THINK_MAX_CHARS,
    move_plan_to_reasoning: bool = True,
) -> dict[str, Any]:
    """Copy one message preserving the production model-facing content exactly.

    The recorded session messages already carry what the production harness sends to the
    model: the system prompt (``agent.md`` via ``build_system_prompt``), the user observation
    message (objective + environment snapshot via ``build_observation_message``), and the full
    sanitized tool result (via ``result_to_tool_message``).  SFT and RTPO keep them verbatim so
    the model trains on exactly what it sees at deployment, instead of a compacted training-only
    re-format.  Image payloads are stripped (re-attached separately by the image collector) and
    assistant plan text is truncated to ``max_plan_chars`` (a training design choice, not a
    deployment mismatch: at deployment the model generates its own reasoning).

    Thinking is always on: on a tool-calling turn the recorded plan text becomes the message's
    ``reasoning_content`` (rendered inside ``<think>`` by the chat template, and the span the
    collator trains), leaving ``content`` empty.  A closing answer without calls keeps its text
    as ``content``.
    """
    rec = {k: copy.deepcopy(v) for k, v in message.items() if k not in ("images", "image_data")}
    role = str(rec.get("role") or "")
    # Rows recorded before the shared builder carry file paths in this text; production now writes
    # the scrubbed form, so training must show the same words.
    if role == "user" and IMAGE_NOTICE_LEAD in str(rec.get("content") or ""):
        rec["content"] = scrub_media_paths(rec["content"])
    if role == "assistant" and rec.get("tool_calls") and move_plan_to_reasoning:
        plan = str(rec.get("content") or "")
        if max_plan_chars is not None and len(plan) > int(max_plan_chars):
            plan = ""
        if plan and not str(rec.get("reasoning_content") or ""):
            rec["reasoning_content"] = plan
        rec["content"] = ""
    elif (
        role == "assistant" and max_plan_chars is not None and len(str(rec.get("content") or "")) > int(max_plan_chars)
    ):
        rec["content"] = ""
    return rec


def _collect_image_refs(
    row: dict[str, Any],
    message_indices: set[int],
    base_dir: str | Path | None = None,
) -> tuple[dict[int, list[Any]], list[dict[str, Any]]]:
    """Load every PIL image of the selected messages and keep compact refs.

    No cap: a dropped picture is missing evidence (a slip seen early, an object found once), so
    every image the recording holds goes to the model, at the message it belongs to.
    """
    from PIL import Image

    by_msg: dict[int, list[Any]] = {}
    refs: list[dict[str, Any]] = []
    root = Path(base_dir) if base_dir is not None else None
    candidates: list[tuple[int, dict[str, Any]]] = []
    seen: set[tuple[int, str]] = set()
    for img in row.get("images") or []:
        if isinstance(img, dict):
            mi = int(img.get("message_index", -1))
            if mi in message_indices:
                key = (mi, str(img.get("path") or ""))
                if key not in seen:
                    seen.add(key)
                    candidates.append((mi, img))
    # Also collect images attached directly to messages that the row index does not list.
    for mi, m in enumerate(row.get("messages") or []):
        if mi not in message_indices:
            continue
        for img in m.get("images") or []:
            if isinstance(img, dict):
                key = (mi, str(img.get("path") or ""))
                if key not in seen:
                    seen.add(key)
                    candidates.append((mi, img))
    candidates.sort(key=lambda item: item[0])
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
                # Generic caption: scenario/seed/label tokens must not leak into image metadata.
                # The loadable dataset-relative path stays only as an opaque loading reference
                # and is never rendered into model messages.
                "caption": "image",
            }
        )
    return by_msg, refs


def build_trajectory_samples(
    row: dict[str, Any],
    *,
    variations: list[PromptVariant] | None = None,
    base_dir: str | Path | None = None,
    include_images: bool = False,
    max_plan_chars: int = ALLOWED_THINK_MAX_CHARS,
    train_tool_call_tags: bool = True,
) -> list[dict[str, Any]]:
    """Convert one trajectory into one sample per wording of its objective.

    Every decision of the trajectory is a target of the same sample. The model sees only what
    comes before a token, so each decision is learned from exactly the prompt it gets in a
    rollout, and the long shared beginning is computed once instead of once per decision.
    """
    messages = list(row.get("messages") or [])
    if not include_images:  # a note about pictures that this model does not get, in a rollout neither
        messages = [m for m in messages if not (str(m.get("role")) == "user" and m.get("images"))]
    metadata = row.get("metadata") or {}
    row_id = str(
        row.get("sample_id")
        or metadata.get("sample_id")
        or hashlib.sha1(json.dumps(messages, sort_keys=True, default=str).encode()).hexdigest()[:10]
    )
    refused = set(metadata.get("masked_tool_call_ids") or [])
    targets: list[int] = []
    names: list[str] = []
    for i, m in enumerate(messages):
        if str(m.get("role")) != "assistant":
            continue
        # A turn whose calls are all invalid or refused is context, not something to learn.
        called = [
            str(c["name"])
            for c in m.get("tool_calls") or []
            if isinstance(c, dict) and c.get("name") and not c.get("parse_error") and c.get("id") not in refused
        ]
        if called:
            targets.append(i)
            names += called
    if not targets:
        return []
    closing = messages[-1]
    if str(closing.get("role")) == "assistant" and not closing.get("tool_calls") and closing.get("content"):
        targets.append(len(messages) - 1)  # the model stops by answering without a call

    def _tool_name(t: dict[str, Any]) -> str:
        """Extract a tool name from either the flat or the nested function schema format."""
        fn = t.get("function") if isinstance(t.get("function"), dict) else None
        if fn:
            return str(fn.get("name") or "")
        return str(t.get("name") or "")

    offered = {_tool_name(t) for t in (row.get("tools") or []) if isinstance(t, dict)}
    unknown = set(names) - offered
    if unknown:
        raise ValueError(f"{row_id} calls {sorted(unknown)}, which are not in the tool registry")
    context: list[dict[str, Any]] = []
    for m in messages[: targets[-1] + 1]:
        # Preserve the production model-facing content (system prompt, observation message,
        # full tool result) exactly as the harness sends it; only assistant plan text is
        # truncated (a training design choice).
        context.append(model_message_for_training(m, max_plan_chars=max_plan_chars))
    images_by_msg: dict[int, list[Any]] = {}
    image_refs: list[dict[str, Any]] = []
    if include_images:
        image_msgs = {i for i, m in enumerate(context) if str(m.get("role")) in ("user", "tool")}
        images_by_msg, image_refs = _collect_image_refs(row, image_msgs, base_dir=base_dir)
    outcome = str(metadata.get("outcome") or "success")
    category = str(metadata.get("category") or "")
    if category not in ("success", "recovery", "truthful_failure"):
        if outcome in ("truthful_failure", "clarification"):
            category = "truthful_failure"
        elif str(metadata.get("label") or row.get("label") or "") == "recovery":
            category = "recovery"
        else:
            category = "success"
    base = {
        "messages": context,
        "tools": row.get("tools") or [],
        "metadata": {
            "source_sample_id": row_id,
            "task_id": str(metadata.get("task_id") or row.get("objective") or row_id),
            "scene_id": str(metadata.get("scene_id") or ""),
            "label": str(metadata.get("label") or row.get("label") or "one_shot"),
            "outcome": outcome,
            "category": category,
            "language": str(metadata.get("language") or row.get("language") or "en"),
            "masked_tool_call_ids": sorted(refused),
            "allow_short_think": True,
            "auxiliary_target": False,
            "train_tool_call_tags": bool(train_tool_call_tags),
            "target_tool_names": names,
            "source_kind": "trajectory",
            "train_assistant_indices": targets,
        },
    }
    tools = normalize_tool_list(row["tools"])
    samples = []
    for number, variant in enumerate(variations or [None]):  # type: ignore[list-item]
        worded = apply_prompt_variation(base, variant) if variant is not None else base
        samples.append(
            {
                "schema": SFT_SAMPLE_SCHEMA,
                "sample_id": f"{row_id}__w{number}",
                "messages": worded["messages"],
                "tools": list(tools),
                "images": image_refs,
                "images_by_message": images_by_msg,
                "metadata": worded["metadata"],
            }
        )
    return samples


def build_auxiliary_sft_samples(
    physical_rows: Iterable[dict[str, Any]],
    *,
    max_samples: int | None = None,
) -> list[dict[str, Any]]:
    """Convert physical-reasoning rows into auxiliary answer-target SFT samples."""
    out: list[dict[str, Any]] = []
    tools = deployed_tool_definitions()  # one list for the whole build: the deployed tools
    for i, row in enumerate(physical_rows):
        if max_samples is not None and len(out) >= int(max_samples):
            break
        if row.get("schema") != PHYSICAL_SCHEMA:
            continue
        answer = str(row.get("answer") or "")
        # The prompt is the production one, as the row stores it; only the answer is the target.
        prompt = [m for m in row.get("messages") or [] if m.get("role") != "assistant"]
        out.append(
            {
                "schema": SFT_SAMPLE_SCHEMA,
                "sample_id": str(row.get("id") or f"physical_{i}"),
                "messages": [*prompt, {"role": "assistant", "content": answer}],
                "tools": list(tools),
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
    """Build the complete SFT sample set: trajectories in several wordings, and auxiliary answers."""
    main: list[dict[str, Any]] = []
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
        main.extend(
            build_trajectory_samples(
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
    n_main = len(main)
    n_aux_target = (
        int(round(n_main * max(0.0, float(auxiliary_ratio)) / max(1e-6, 1.0 - float(auxiliary_ratio)))) if n_main else 0
    )
    aux_mix: list[dict[str, Any]] = []
    if aux and n_aux_target > 0:
        # Sample without replacement: never exceed the available train auxiliary rows.
        for i in range(min(n_aux_target, len(aux))):
            aux_mix.append(copy.deepcopy(aux[i]))
    # Balance outcome categories by target mass: each category contributes the same total
    # weighted trainable-target count, without dropping verified rows.
    if main:
        targets_by_category: dict[str, int] = {}
        for sample in main:
            category = str(sample["metadata"].get("category") or "success")
            targets_by_category[category] = targets_by_category.get(category, 0) + len(
                sample["metadata"]["train_assistant_indices"]
            )
        total_targets = sum(targets_by_category.values())
        category_count = max(1, len(targets_by_category))
        for sample in main:
            category = str(sample["metadata"].get("category") or "success")
            cat_targets = max(1, targets_by_category.get(category, 1))
            sample["metadata"]["outcome_weight"] = round(total_targets / (category_count * cat_targets), 4)
    for sample in aux_mix:
        sample["metadata"]["outcome_weight"] = 1.0
    combined = main + aux_mix
    # Deterministic shuffle for trainer batching.
    combined.sort(key=lambda s: hashlib.sha256(f"{seed}:{s['sample_id']}".encode()).hexdigest())
    return {
        "schema": "zion_agent.qwen35_sft_dataset.v1",
        "counts": {
            "decision_points": sum(len(s["metadata"]["train_assistant_indices"]) for s in main),
            "auxiliary": len(aux_mix),
            "total": len(combined),
            "outcome_targets": dict(sorted(targets_by_category.items())) if main else {},
            "outcome_weights": {
                category: round(total_targets / (category_count * count), 4)
                for category, count in sorted(targets_by_category.items())
            }
            if main
            else {},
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
        if str(target.get("role")) != "assistant" or not (target.get("tool_calls") or target.get("content")):
            errors.append("last_message_not_a_target")
    return errors
