"""Model-facing contract: keep internal/simulator details out of model payloads.

The harness talks to simulated and physical robots through the same
``RobotInterface`` and tool registry.  A model (or code-as-policy script) must
only ever receive what a real deployed robot can observe: camera images/depth,
segmentation results computed from those images, robot state/telemetry and the
legal outputs of the shared tools.

This module is the single gate that strips internal bookkeeping, provider
metadata and privileged fields before a tool result or tool definition is
handed to a model-origin caller (``origin="llm"`` or ``origin="python"``).
It also provides text/dataset auditors used by tests and export hygiene checks.
"""

from __future__ import annotations

import re
from typing import Any

# Keys that must never reach a model-facing payload.  Exact matches and a
# conservative substring rule for names containing these tokens.
FORBIDDEN_KEY_TOKENS: tuple[str, ...] = (
    "ground_truth",
    "groundtruth",
    "privileged",
    "oracle",
    "qpos",
    "qvel",
    "mjcf",
    "sim_scene",
    "simulation_scene",
    "sim_generation",
    "simulation_generation",
    "engine_state",
    "scene_state",
    "init_pose",
    "initial_pose",
    "hidden_pose",
    "source_session_id",
    "episode_generation",
    "dataset_generation",
)

# Internal/simulator/provider/robot-brand bookkeeping fields that are never
# surfaced to a model.  They remain available to UI/diagnostic callers.
SIM_ONLY_KEYS: frozenset[str] = frozenset(
    {
        "sim_scene",
        "sim_generation",
        "simulation_scene",
        "simulation_generation",
        "scene",
        "scene_id",
        "scene_label",
        "robot_model",
        "robot_model_label",
        "robot_model_is_approximation",
        "robot_model_notes",
        "robot_model_files",
        "model_files",
        "model",
        "model_label",
        "model_id",
        "manufacturer",
        "xml_path",
        "physics_timestep_s",
        "physics_steps",
        "sim_time",
        "notes_list",
        "engine_info",
        "provider",
        "backend_kind",
        "is_sam31",
        "is_smolvla",
        "latency_ms",
        "transport",
        "supports_simulation",
        # filled in for one kind of robot only, so their presence tells which kind it is
        "model_source",
        "actuator_types",
        "calibration",
        "hardware_verified",
        "contact_impulse_total_ns",
        "contact_count",
        "can_port",
        "port",
        "mock",
        "configured_provider",
        "last_overlay_path",
        "last_result",
        "lerobot_config",
        "joint_frame",
        "approximation",
        # provider/VLA status blocks are not robot observables
        "perception",
        "vla",
        # volatile timing/session metadata (also keeps traces deterministic)
        "duration_ms",
        "duration_s",
        "elapsed_s",
        "started_at",
        "finished_at",
        "ts",
        "timestamp",
        "frame_id",
        "camera_frame_id",
        "frame_number",
        "session_id",
        "request_id",
        "generated_at",
        "created_at",
        "updated_at",
        # internal per-body identifiers / configured limits are not model-facing
        "slip_bodies",
        "active_slip_bodies",
        "slipping_bodies",
        "contact_impulses_ns",
        "limits",
        "configured_force_limits",
        "bodies",
        "events",
        "target_fields_used_for_generation_only",
        # no sensor reports these; tools do not return them, and this stops any that slips through
        "slip",
        "active_slip",
        "damage",
        "checked_body_count",
        "body_limits",
        "limit_body",
        "contact_bodies",
        # where loose objects are is for cameras to find out, not for the collision model
        "object_contacts",
        "min_clearance_m",
        # kebab/camel variants
        "simTime",
        "simScene",
        "simGeneration",
    }
)

# Image attachments with these kinds/paths are standalone masks and are never
# allowed as model-facing images.
_MASK_KINDS = frozenset({"mask", "binary_mask", "mask_png", "standalone_mask"})

MODEL_ORIGINS = frozenset({"llm", "python"})

# Banned terms in model-facing prompts, tool definitions, messages, captions and
# exported dataset metadata.  Compiled case-insensitively.
_BANNED_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (name, re.compile(pat, re.IGNORECASE))
    for name, pat in (
        ("simulation", r"simulat(?:ion|ed|or|ors|ing)"),
        ("mujoco", r"mujoco"),
        ("physics", r"physics(?:_steps|_timestep_s)?"),
        ("sim_time", r"sim_time"),
        ("sim_contact", r"sim_contact"),
        ("robot_uri", r"\b(?:sim|hardware|mock)://"),
        ("sim_camera_id", r"\bsim:[A-Za-z0-9_\-]+\:[A-Za-z0-9_\-]+"),
        ("sim_metadata", r"sim_(?:generation|scene)"),
        ("scene", r"scene(?:_id|_label|_object|_state)?"),
        ("mock", r"mock(?:ed|s|ing)?"),
        ("fallback", r"fallback(?:_colour|_color)?"),
        ("not_sam31", r"NOT SAM 3\.1"),
        ("test_double", r"test double"),
        ("fake", r"fake"),
        ("stub", r"stub"),
        ("unavailable_backend", r"unavailable backend"),
        ("mock_llm", r"MockLLMProvider"),
        ("scripted", r"scripted"),
        ("oracle", r"oracle"),
        ("evaluation_only", r"evaluation_only"),
        ("ground_truth", r"ground[_ ]truth"),
        ("privileged", r"privileged(?:_diagnostics)?"),
        ("expected_steps", r"expected_steps"),
        ("source_session_id", r"source_session_id"),
        ("dataset_generation", r"(?:episode|dataset)_generation"),
        ("canonical_example", r"canonical example"),
        ("manufacturer", r"seeed studio"),
        ("in_process", r"in-process"),
        ("supports_simulation", r"supports_simulation"),
        ("canonical_frame", r"canonical URDF/MJCF"),
    )
)

_BANNED_RE = re.compile(
    "|".join(f"(?:{pat.pattern})" for _, pat in _BANNED_PATTERNS),
    re.IGNORECASE,
)

# Replacements applied to strings before a final fail-closed redaction.  They
# keep useful observable meaning while removing internal vocabulary.
_TEXT_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:sim|hardware|mock)://(?:lerobot/)?([A-Za-z0-9_\-]+)[^\s\"'\),;\]]*", re.I), r"\1"),
    # "ReBot Arm B601-RS (Simulation: Pick and place) [left]": only the robot's own name stays.
    (re.compile(r"\s*\((?:Simulation|Physical|Mock)\b[^)]*\)", re.I), ""),
    (re.compile(r"\bsim:[A-Za-z0-9_\-]+\:([A-Za-z0-9_\-]+)", re.I), r"\1"),
    (re.compile(r"Seeed Studio\s*/\s*reBot-DevArm", re.I), ""),
    (re.compile(r"MuJoCo physics \(in-process\)", re.I), "robot interface"),
    (re.compile(r"multi[_-]?simulation", re.I), "multi-arm"),
    (re.compile(r"\bMuJoCo\b", re.I), "robot"),
    (re.compile(r"\bsim_contact\b", re.I), "contact_sensor"),
    (re.compile(r"\s+in (?:the |a )?simulation\b", re.I), ""),
    (re.compile(r"\bsimulated\s+", re.I), ""),
    (re.compile(r"simulat(?:ions?|ors?|ed|ing|e)", re.I), "robot"),
    (re.compile(r"\btcp site \(gripper_end\)", re.I), "gripper_end"),
    (re.compile(r"\bsim_time\b", re.I), "time"),
    (re.compile(r"\bphysics_timestep_s\b", re.I), "step_time"),
    (re.compile(r"\bphysics_steps\b", re.I), "control_steps"),
    (re.compile(r"\bphysics\b", re.I), "dynamics"),
    (re.compile(r"\bNOT SAM 3\.1\b", re.I), "segmentation service"),
    (re.compile(r"\bfallback_colour\b|\bfallback\b", re.I), "segmentation"),
    (re.compile(r"\bmock(?:ed|s|ing)?\b", re.I), "generic"),
    (re.compile(r"\btest double\b", re.I), "generic"),
    (re.compile(r"\bfake\b|\bstub\b", re.I), "generic"),
    (re.compile(r"\bscripted\b", re.I), "guarded"),
    (re.compile(r"\boracle\b", re.I), "reference"),
    (re.compile(r"\bevaluation_only\b|\bground[_ ]truth\b|\bprivileged(?:_diagnostics)?\b", re.I), "internal"),
    (re.compile(r"\bexpected_steps\b|\bsource_session_id\b", re.I), "unavailable"),
    (re.compile(r"\b(?:episode|dataset)_generation\b", re.I), "generation"),
    (re.compile(r"scene_id|scene_label|scene_state|sim_scene", re.I), "environment_id"),
    (re.compile(r"scene_([a-z0-9_]+)", re.I), r"object_\1"),
    (re.compile(r"scene", re.I), "environment"),
    (re.compile(r"\bsupports_simulation\b", re.I), "supports_motion"),
    (re.compile(r"\bin-process\b", re.I), "local"),
    (re.compile(r"\bcanonical example\b", re.I), "selected robot"),
    (re.compile(r"\bLeRobot\b", re.I), "robot"),
    (re.compile(r"\bURDF/MJCF\b|\bMJCF\b|\bURDF\b", re.I), "robot"),
)


_BRAND = re.compile(
    r"\bReBot[_\s-]*(?:Arm[_\s-]*)?B601(?:[_\s-]*RS)?\b|\bB601(?:[-_ ]?RS)?\b|\brebot[_a-z0-9-]*\b", re.I
)
_ROBOT_KINDS = frozenset({"simulation", "hardware", "mock", "multi_hardware"})


def is_standalone_mask(ref: Any) -> bool:
    """True when an ``llm_images`` entry refers to a standalone binary mask image."""
    if not isinstance(ref, dict):
        return False
    kind = str(ref.get("kind") or "").lower()
    if kind in _MASK_KINDS:
        return True
    path = str(ref.get("path") or "").replace("\\", "/").lower()
    if kind != "segmentation_overlay" and ("/perception/masks/" in path or path.endswith("_mask.png")):
        return True
    return False


# Local file locations of tool outputs. The model sees the images and values, never where they were
# saved, so training and deployment both drop these keys.
MODEL_HIDDEN_PATH_KEYS = frozenset({"npy_path", "saved_path", "source_image_path", "overlay_path"})


def _key_is_forbidden(key: str) -> bool:
    low = str(key).lower()
    if low in SIM_ONLY_KEYS:
        return True
    return any(tok in low for tok in FORBIDDEN_KEY_TOKENS)


def audit_model_text(text: Any) -> list[dict[str, str]]:
    """Return banned-term matches in a model-facing string (empty if clean)."""
    s = str(text or "")
    findings: list[dict[str, str]] = []
    for name, pat in _BANNED_PATTERNS:
        for m in pat.finditer(s):
            findings.append({"term": name, "match": m.group(0), "context": s[max(0, m.start() - 30) : m.end() + 30]})
            if len(findings) >= 40:
                return findings
    return findings


def scrub_model_text(text: Any) -> str:
    """Replace internal/simulation/provider/robot-brand vocabulary in text.

    Deterministic and fail-closed: after known-phrase replacements, any
    residual banned match is redacted so a model-facing string can never leak
    an internal term.
    """
    s = str(text)
    for pat, repl in _TEXT_REPLACEMENTS:
        s = pat.sub(repl, s)
    # Fail closed for anything the targeted replacements did not catch.
    s = _BANNED_RE.sub("unavailable", s)
    # Normalise accidental double spaces from removed brand tokens.
    s = re.sub(r"[ \t]{2,}", " ", s)
    return s.strip()


def _camera_name(value: str) -> str:
    s = str(value)
    m = re.match(r"^sim:[^:]+:(.+)$", s)
    if m:
        return m.group(1)
    return s


def _neutral_capability_summary(caps: dict[str, Any], name: str = "") -> str:
    """Build a concise runtime-only capability summary from sanitized fields."""
    parts: list[str] = [str(name or "Selected robot")]
    arm_dof = caps.get("arm_dof")
    if arm_dof is not None:
        parts.append(f"arm_dof={arm_dof}")
    control = caps.get("control_modes")
    if isinstance(control, list) and control:
        parts.append("control_modes=" + ",".join(str(c) for c in control))
    ws = caps.get("workspace")
    if isinstance(ws, dict) and ws:
        parts.append("workspace=" + str(ws))
    joints = caps.get("joints")
    if isinstance(joints, dict) and joints:
        parts.append("joints=" + ",".join(str(j) for j in joints))
    ee = caps.get("end_effector")
    if isinstance(ee, dict) and ee:
        safe_ee = {
            k: ee.get(k)
            for k in (
                "type",
                "max_width_m",
                "jaw_gap_travel_m",
                "jaw_gap_closed_m",
                "tcp_frame",
                "approach_axis",
                "fingers_open_axis",
            )
            if k in ee
        }
        if safe_ee:
            parts.append("end_effector=" + str(safe_ee))
    if caps.get("supports_cartesian") is not None:
        parts.append(f"supports_cartesian={bool(caps.get('supports_cartesian'))}")
    if caps.get("force_source"):
        parts.append(f"force_source={caps.get('force_source')}")
    if caps.get("position_feedback"):
        parts.append(f"position_feedback={caps.get('position_feedback')}")
    if caps.get("unmeasured_joints"):
        parts.append(
            f"no position is measured for {','.join(caps['unmeasured_joints'])}: their reported value is the last "
            "command, so check motion and grasps with a camera"
        )
    return scrub_model_text("; ".join(parts))


def _clean_capability_summary_text(text: str) -> str:
    """Scrub an existing capability summary, dropping internal notes lines."""
    kept: list[str] = []
    for line in str(text).splitlines():
        if _BANNED_RE.search(line):
            # Keep the informative prefix before a 'Notes:' clause, if any.
            line = re.split(r"Notes:\s*", line, maxsplit=1)[0]
            if _BANNED_RE.search(line):
                continue
        cleaned = scrub_model_text(line)
        if cleaned:
            kept.append(cleaned)
    return "\n".join(kept)


def sanitize_model_payload(data: Any, _key: str = "") -> Any:
    """Return a copy of ``data`` safe to show a model.

    Recursively walks dicts/lists.  Simulator/provider bookkeeping fields are
    removed, provider/robot identifiers are mapped to neutral observables,
    volatile timing metadata is removed (deterministic traces), standalone
    binary mask attachments are dropped, and any residual internal vocabulary
    in strings is scrubbed fail-closed.
    """
    if isinstance(data, dict):
        out: dict[str, Any] = {}
        for k, v in data.items():
            key = str(k)
            if _key_is_forbidden(key) or key in MODEL_HIDDEN_PATH_KEYS:
                continue
            low = key.lower()
            if low == "kind" and (str(v).lower() in _ROBOT_KINDS or _BANNED_RE.search(str(v))):
                continue
            if low == "environment" and isinstance(v, str):
                out[key] = "obstacle"  # the name of the body says what the object is
                continue
            if low == "camera_id" and isinstance(v, str):
                out[key] = _camera_name(v)
                continue
            if low == "camera" and isinstance(v, str):
                out[key] = _camera_name(v)
                continue
            caps = data.get("capabilities")
            if isinstance(v, str) and (low == "capabilities_summary" or (low == "summary" and isinstance(caps, dict))):
                out[key] = (
                    _neutral_capability_summary(caps, data.get("name") or caps.get("name", ""))
                    if isinstance(caps, dict)
                    else _clean_capability_summary_text(v)
                )
                continue
            if low in ("note", "notes"):
                notes = [n for n in v if not _BANNED_RE.search(str(n))] if isinstance(v, list) else v
                if notes and not _BANNED_RE.search(str(notes)):
                    out[key] = sanitize_model_payload(notes)
                continue
            if key == "llm_images" and isinstance(v, list):
                refs = []
                for r in v:
                    if not isinstance(r, dict) or is_standalone_mask(r):
                        continue
                    ref = sanitize_model_payload(r)
                    ref.pop("path", None)  # a local file location is never shown to the model
                    if isinstance(ref.get("caption"), str):
                        ref["caption"] = scrub_model_text(ref["caption"])
                    refs.append(ref)
                out[key] = refs
                continue
            out[key] = sanitize_model_payload(v, key)
        return out
    if isinstance(data, list):
        return [sanitize_model_payload(v, _key) for v in data]
    if isinstance(data, tuple):
        return [sanitize_model_payload(v, _key) for v in data]
    if isinstance(data, str):
        return scrub_model_text(data)
    return data


def audit_payload(data: Any, path: str = "$", *, argument_names: bool = False) -> list[dict[str, str]]:
    """Collect forbidden/privileged fields or banned terms in a payload.

    Returns a list of ``{"path": ..., "key": ..., "reason": ...}`` records;
    empty means the payload is model-safe. ``argument_names`` is set for the names of a tool's
    arguments: an argument called like an observation field (``duration_s``) is an input, not a leak.
    """
    findings: list[dict[str, str]] = []
    if isinstance(data, dict):
        for k, v in data.items():
            key = str(k)
            low = key.lower()
            if not argument_names and (key in SIM_ONLY_KEYS or _key_is_forbidden(key)):
                findings.append({"path": path, "key": key, "reason": "simulator_only_field"})
            elif any(tok in low for tok in FORBIDDEN_KEY_TOKENS):
                findings.append({"path": path, "key": key, "reason": "forbidden_privileged_field"})
            if key == "llm_images" and isinstance(v, list):
                for i, ref in enumerate(v):
                    if isinstance(ref, dict) and is_standalone_mask(ref):
                        findings.append(
                            {"path": f"{path}.llm_images[{i}]", "key": "llm_images", "reason": "standalone_mask_image"}
                        )
            is_arguments = key == "properties" and path.endswith("input_schema")
            findings.extend(audit_payload(v, f"{path}.{key}", argument_names=is_arguments))
    elif isinstance(data, (list, tuple)):
        for i, item in enumerate(data):
            findings.extend(audit_payload(item, f"{path}[{i}]"))
    elif isinstance(data, str):
        for hit in audit_model_text(data)[:5]:
            findings.append({"path": path, "key": "<string>", "reason": f"banned_term:{hit['term']}"})
    return findings


def assert_model_safe(data: Any) -> None:
    """Raise ``AssertionError`` if a payload contains forbidden fields or terms."""
    bad = audit_payload(data)
    if bad:
        raise AssertionError(f"model-facing payload is not model-safe: {bad[:5]}")


_ADAPT_SENTENCE = " Inspect get_robot_capabilities/get_robot_state and adapt to the reported robot."


def _neutral_brand(data: Any) -> Any:
    """Tool texts are the same for every robot, so they name none."""
    if isinstance(data, dict):
        return {k: _neutral_brand(v) for k, v in data.items()}
    if isinstance(data, (list, tuple)):
        return [_neutral_brand(v) for v in data]
    return _BRAND.sub("selected robot", data) if isinstance(data, str) else data


def _schema_text(value: Any) -> Any:
    """Copy a JSON schema: every key and structure kept, every string text-scrubbed."""
    if isinstance(value, dict):
        return {k: _schema_text(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_schema_text(v) for v in value]
    return scrub_model_text(value) if isinstance(value, str) else value


def sanitize_tool_definition(tool_def: dict[str, Any]) -> dict[str, Any]:
    """Return a model-facing tool definition with neutral, robot-agnostic text.

    Removes internal vocabulary from description/schema strings and ensures
    every tool description tells the model to inspect capabilities/state first.
    """
    if not isinstance(tool_def, dict):
        return {"definition": sanitize_model_payload(tool_def)}
    # Observation fields are removed by name (``duration_s`` among them). An argument is not an
    # observation: its name stays, and only its text is cleaned.
    rest = {k: v for k, v in tool_def.items() if k != "input_schema"}
    out = sanitize_model_payload(_neutral_brand(rest))
    if "input_schema" in tool_def:
        out["input_schema"] = _schema_text(_neutral_brand(tool_def["input_schema"]))
    desc = str(out.get("description") or "")
    if "get_robot_capabilities" not in desc or "get_robot_state" not in desc:
        desc = (desc.rstrip() + _ADAPT_SENTENCE).strip()
    out["description"] = scrub_model_text(desc)
    return out


def sanitize_tool_result_dict(result_dict: dict[str, Any]) -> dict[str, Any]:
    """Sanitize a serialised ``ToolResult`` for model consumption."""
    out = {
        "ok": bool(result_dict.get("ok")),
        "tool": str(result_dict.get("tool") or ""),
        "data": sanitize_model_payload(result_dict.get("data") or {}),
        "error": sanitize_model_payload(result_dict.get("error")) if result_dict.get("error") else None,
    }
    return out


def audit_tool_definition(tool_def: dict[str, Any]) -> list[dict[str, str]]:
    """Audit one model-facing tool definition for banned terms/model assumptions."""
    blob = {
        "name": tool_def.get("name"),
        "description": tool_def.get("description"),
        "side_effects": tool_def.get("side_effects"),
        "returns": tool_def.get("returns"),
        "input_schema": tool_def.get("input_schema"),
    }
    findings = audit_payload(blob)
    # Robot-model assumption checks (hardcoded model/brand/joint examples).
    text = str(blob)
    for term in (
        "ReBot",
        "B601",
        "canonical example",
        "shoulder_pan",
        "elbow_flex",
        "wrist_flex",
        "wrist_yaw",
        "wrist_roll",
        "gripper_end",
    ):
        if term.lower() in text.lower():
            findings.append({"path": "$tool", "key": "description", "reason": f"robot_model_assumption:{term}"})
    return findings


def audit_sft_row_model_facing(row: dict[str, Any]) -> list[str]:
    """Audit one exported SFT row's model-facing fields for banned terms.

    Runtime values returned by ``get_robot_capabilities``/``get_robot_state``
    (joint names, limits) are permitted inside those tool responses; all
    system/user/assistant/tool text, tool definitions, image captions and
    metadata that is not explicitly privileged must be free of banned terms.
    """
    problems: list[str] = []
    for i, msg in enumerate(row.get("messages") or []):
        role = str(msg.get("role") or "")
        content = str(msg.get("content") or "")
        hits = audit_model_text(content)
        # Runtime capability/state responses may legitimately contain the
        # dynamically reported joint layout; still forbid simulation/brand terms.
        if role == "tool" and msg.get("name") in (
            "get_robot_capabilities",
            "get_robot_state",
            "get_robot_status",
            "get_joint_positions",
        ):
            hits = [h for h in hits if h["term"] not in ("scene", "canonical_frame")]
        for h in hits:
            problems.append(f"messages[{i}].{role}: banned term {h['term']} ({h['match']})")
        for j, tc in enumerate(msg.get("tool_calls") or []):
            for h in audit_model_text(json_dumps_compact(tc)):
                problems.append(f"messages[{i}].tool_calls[{j}]: banned term {h['term']}")
        for j, img in enumerate(msg.get("images") or []):
            for h in audit_model_text(json_dumps_compact(img)):
                problems.append(f"messages[{i}].images[{j}]: banned term {h['term']}")
    for t in row.get("tools") or []:
        for f in audit_tool_definition(t):
            problems.append(f"tools[{f.get('path')}]: {f.get('reason')}")
    for k in ("system_prompt",):
        for h in audit_model_text(row.get(k) or ""):
            problems.append(f"{k}: banned term {h['term']}")
    return problems


def json_dumps_compact(obj: Any) -> str:
    import json

    try:
        return json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str)
    except Exception:
        return str(obj)
