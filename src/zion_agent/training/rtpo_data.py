"""Chosen/rejected preference pairs for Stage 2: Reasoning and Tool-Use Preference Optimization.

The preferences are built offline from verified trajectories and from truthful failure /
clarification examples.  Every pair shares one observation prefix: a verified SFT decision
versus a plausible near-miss alternative such as a state misread that only the images reveal,
a subtle numeric perturbation, a wrong visible object or a non-recovery after a failed call.

No simulator, SAM 3.1 or online reward is needed to build or train on these pairs.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from ..rng import generator
from .sft_formatting import model_message_for_training

RTPO_SCHEMA = "zion_agent.rtpo_preference.v1"
RTPO_MANIFEST_SCHEMA = "zion_agent.rtpo_dataset.v1"
OBSERVATION_TOOLS = {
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
    "verify_grasp",
    "assess_grip_stability",
}
INSPECTION_TOOLS = {"get_robot_capabilities", "get_robot_state", "get_image"}
CONTAINER_WORDS = (
    "bin",
    "box",
    "tray",
    "drawer",
    "cabinet",
    "shelf",
    "platform",
    "plate",
    "wall",
    "table",
    "caixa",
    "gaveta",
    "bandeja",
    "prateleira",
    "plataforma",
    "mesa",
)
COLOUR_NAMES = ("red", "blue", "yellow", "green", "purple", "orange", "black", "white", "grey", "brown")
PT_COLOURS = {
    "vermelho": "red",
    "vermelha": "red",
    "azul": "blue",
    "verde": "green",
    "amarelo": "yellow",
    "amarela": "yellow",
    "roxo": "purple",
    "roxa": "purple",
    "laranja": "orange",
    "preto": "black",
    "preta": "black",
    "branco": "white",
    "branca": "white",
    "cinza": "grey",
    "marrom": "brown",
}
PT_NOUNS = {
    "cubo": "cube",
    "cilindro": "cylinder",
    "hexágono": "hexagon",
    "hexagono": "hexagon",
    "bloco": "block",
    "garrafa": "bottle",
    "puxador": "handle",
    "botão": "button",
    "botao": "button",
    "caixa": "box",
    "caixa aberta": "open box",
    "gaveta": "drawer",
    "bandeja": "tray",
    "prateleira": "shelf",
    "plataforma": "platform",
    "mesa": "table",
}
SHAPE_WORDS = ("cube", "block", "cylinder", "hexagon", "bottle", "round object", "flat block", "handle", "knob")
PT_TARGET_NOUNS = (
    "cubo",
    "cilindro",
    "hexágono",
    "hexagono",
    "bloco",
    "garrafa",
    "puxador",
    "botão",
    "botao",
    "peça",
    "peca",
    "tampa",
    "objeto",
)
PT_CONTAINER_NOUNS = (
    "caixa aberta",
    "caixa",
    "gaveta",
    "bandeja",
    "prateleira",
    "plataforma",
    "mesa",
    "muro",
    "armário",
    "armario",
)
PT_FEMININE_NOUNS = {
    "caixa",
    "gaveta",
    "garrafa",
    "bandeja",
    "prateleira",
    "plataforma",
    "mesa",
    "tampa",
    "peça",
    "peca",
    "peça vermelha",
    "peça vermelha",
}
PT_ADJECTIVES = (
    "vermelho",
    "vermelha",
    "azul",
    "verde",
    "amarelo",
    "amarela",
    "roxo",
    "roxa",
    "laranja",
    "preto",
    "preta",
    "branco",
    "branca",
    "cinza",
    "marrom",
    "alto",
    "alta",
    "baixo",
    "baixa",
    "delicado",
    "delicada",
    "redondo",
    "redonda",
    "aberto",
    "aberta",
    "fechado",
    "fechada",
    "grande",
    "pequeno",
    "pequena",
    "plano",
    "plana",
)
EN_TO_PT_NOUNS = {
    "flat block": "bloco baixo",
    "round object": "objeto redondo",
    "open box": "caixa aberta",
    "hexagonal block": "hexágono",
    "cube": "cubo",
    "block": "bloco",
    "cylinder": "cilindro",
    "hexagon": "hexágono",
    "bottle": "garrafa",
    "handle": "puxador",
    "knob": "puxador",
    "button": "botão",
    "lid": "tampa",
    "bracket": "peça",
    "box": "caixa",
    "bin": "caixa",
    "tray": "bandeja",
    "drawer": "gaveta",
    "shelf": "prateleira",
    "platform": "plataforma",
    "table": "mesa",
    "wall": "muro",
    "cabinet": "armário",
}
PT_COLOUR_OUT = {
    "red": ("vermelho", "vermelha"),
    "blue": ("azul", "azul"),
    "yellow": ("amarelo", "amarela"),
    "green": ("verde", "verde"),
    "purple": ("roxo", "roxa"),
    "orange": ("laranja", "laranja"),
    "black": ("preto", "preta"),
    "white": ("branco", "branca"),
    "grey": ("cinza", "cinza"),
    "brown": ("marrom", "marrom"),
}
TOOL_CALL_RE = re.compile(r"<tool_call>.*?</tool_call>", re.DOTALL)


class RTPODataError(Exception):
    """Preference data is malformed or cannot be built."""


def _call(name: str, arguments: dict[str, Any], cid: str = "rtpo_call") -> dict[str, Any]:
    return {"id": cid, "name": name, "arguments": arguments}


def _assistant(content: str, calls: list[dict[str, Any]]) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = calls
    return message


def _copy_message(message: dict[str, Any]) -> dict[str, Any]:
    # Store the production model-facing content (system prompt, observation message, full
    # tool result) so RTPO preferences train on exactly what the model sees at deployment.
    # Image payloads are stripped (re-attached separately); chosen/rejected assistant prose
    # is kept verbatim.
    out = model_message_for_training(message, max_plan_chars=None)
    if "tool_calls" in out:
        out["tool_calls"] = [
            {
                "id": c.get("id"),
                "name": c.get("name"),
                "arguments": dict(c.get("arguments") or {}) if isinstance(c.get("arguments"), dict) else {},
            }
            for c in out["tool_calls"]
            if isinstance(c, dict)
        ]
    return out


def _clean_prefix(messages: list[dict[str, Any]], upto: int) -> list[dict[str, Any]]:
    return [_copy_message(m) for m in messages[:upto]]


def _row_image_refs(row: dict[str, Any]) -> list[dict[str, Any]]:
    """Every image attached to a source row, indexed by message and deduplicated."""
    seen: set[tuple[int, str]] = set()
    refs: list[dict[str, Any]] = []
    for img in row.get("images") or []:
        if not isinstance(img, dict):
            continue
        mi = int(img.get("message_index", -1))
        path = str(img.get("path") or "")
        if mi < 0 or not path or (mi, path) in seen:
            continue
        seen.add((mi, path))
        refs.append(
            {
                "message_index": mi,
                "path": path,
                "kind": img.get("kind") or "tool_result_image",
                "caption": "image",
                "media_type": img.get("media_type") or "image/jpeg",
            }
        )
    for mi, message in enumerate(row.get("messages") or []):
        if not isinstance(message, dict):
            continue
        for img in message.get("images") or []:
            if not isinstance(img, dict):
                continue
            path = str(img.get("path") or "")
            if not path or (mi, path) in seen:
                continue
            seen.add((mi, path))
            refs.append(
                {
                    "message_index": mi,
                    "path": path,
                    "kind": img.get("kind") or "tool_result_image",
                    "caption": "image",
                    "media_type": img.get("media_type") or "image/jpeg",
                }
            )
    refs.sort(key=lambda ref: int(ref["message_index"]))
    return refs


def _valid_chosen(message: dict[str, Any]) -> bool:
    if not isinstance(message, dict) or message.get("role") != "assistant":
        return False
    calls = message.get("tool_calls") or []
    if calls:
        return all(
            isinstance(c, dict) and str(c.get("name") or "").strip() and isinstance(c.get("arguments"), dict)
            for c in calls
        )
    return bool(str(message.get("content") or "").strip())


def validate_preference(record: dict[str, Any]) -> list[str]:
    """Structural checks before tokenization/training."""
    errors: list[str] = []
    if not isinstance(record, dict):
        return ["not_a_mapping"]
    if record.get("schema") != RTPO_SCHEMA:
        errors.append("invalid_schema")
    if not str(record.get("pair_id") or "").strip():
        errors.append("missing_pair_id")
    if not isinstance(record.get("messages"), list) or not record["messages"]:
        errors.append("missing_prefix_messages")
    else:
        if any(not isinstance(m, dict) or not m.get("role") for m in record["messages"]):
            errors.append("invalid_prefix_message")
    if not isinstance(record.get("tools"), list):
        errors.append("missing_tools_list")
    chosen, rejected = record.get("chosen"), record.get("rejected")
    if not _valid_chosen(chosen):
        errors.append("invalid_chosen")
    if not _valid_chosen(rejected):
        errors.append("invalid_rejected")
    if _valid_chosen(chosen) and _valid_chosen(rejected):
        if json.dumps(chosen, sort_keys=True, default=str) == json.dumps(rejected, sort_keys=True, default=str):
            errors.append("chosen_equals_rejected")
    meta = record.get("metadata") or {}
    if _valid_chosen(chosen) and _valid_chosen(rejected):
        # Rejection-validity guard: a rejection that is actually a valid alternative teaches the
        # mutation meta-pattern, not the mistake.  These are the worst shortcut pairs.
        errors.extend(_rejection_validity_errors(chosen, rejected, meta))
    if not isinstance(meta, dict):
        errors.append("invalid_metadata")
    else:
        if not str(meta.get("failure_category") or "").strip():
            errors.append("missing_failure_category")
        if meta.get("split") not in ("train", "eval_heldout"):
            errors.append("invalid_split")
        weight = meta.get("weight", 1.0)
        if not isinstance(weight, (int, float)) or not weight > 0:
            errors.append("invalid_weight")
    return errors


def _rejection_validity_errors(
    chosen: dict[str, Any], rejected: dict[str, Any], meta: dict[str, Any]
) -> list[str]:
    """Errors for rejections that are likely valid alternatives (teaching the mutation, not the mistake).

    * The rejected tool is the same tool family the chosen (verified-successful) action used, so the
      "wrong tool" rejection is really a second valid path.
    * A premature-completion rejection whose step count is within one step of the chosen plan's step
      count is a legitimate alternative, not a mistake.
    * The rejected side's error text is identical to the chosen side's, leaking the mutation.
    """
    errors: list[str] = []
    chosen_names = set(_tool_names(chosen))
    rejected_names = set(_tool_names(rejected))
    if chosen_names and rejected_names and chosen_names == rejected_names:
        # Same tool set on both sides: the rejection is not a different tool choice.
        if str(meta.get("failure_category") or "") in ("wrong_tool_selection", "wrong_object"):
            errors.append("rejected_uses_chosen_tool_family")
    # Step-count cross-check for premature completion.
    if str(meta.get("failure_category") or "") == "premature_completion":
        chosen_steps = _count_plan_steps(chosen)
        rejected_steps = _count_plan_steps(rejected)
        if chosen_steps and rejected_steps and abs(chosen_steps - rejected_steps) <= 1:
            errors.append("premature_rejection_within_one_step")
    # Identical error text leaks the mutation.
    chosen_err = _error_text(chosen)
    rejected_err = _error_text(rejected)
    if chosen_err and chosen_err == rejected_err:
        errors.append("rejected_error_matches_chosen")
    return errors


def _count_plan_steps(message: dict[str, Any]) -> int:
    """Number of tool calls in an assistant message (a proxy for plan length)."""
    return len(message.get("tool_calls") or [])


def _error_text(message: dict[str, Any]) -> str:
    """Normalized error text carried by an assistant message's tool results, if any."""
    calls = message.get("tool_calls") or []
    texts: list[str] = []
    for c in calls:
        if not isinstance(c, dict):
            continue
        err = c.get("error")
        if isinstance(err, dict):
            texts.append(str(err.get("message") or err.get("code") or "").strip())
        elif isinstance(err, str):
            texts.append(err.strip())
    return " | ".join(t for t in texts if t)


def _tool_names(message: dict[str, Any]) -> list[str]:
    return [str(c.get("name") or "") for c in (message.get("tool_calls") or []) if isinstance(c, dict)]


def _first_colour(text: str) -> str:
    words = re.findall(r"[^\W\d_]+", str(text).lower())
    return next((w for w in words if w in COLOUR_NAMES), "")


def _parse_payload(content: Any) -> dict[str, Any] | None:
    if not isinstance(content, str):
        return None
    try:
        value = json.loads(content)
    except (TypeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _payload_failed(payload: dict[str, Any] | None) -> bool:
    if not isinstance(payload, dict):
        return False
    if payload.get("ok") is False:
        return True
    data = payload.get("data")
    if isinstance(data, dict):
        if data.get("ok") is False:
            return True
        result = str(data.get("result") or "").lower()
        if result in {"slipped", "failed", "partial", "stuck", "no_contact"}:
            return True
        if "partial" in result or "fail" in result:
            return True
        if data.get("partial") is True:
            return True
    return False


def _payload_data(payload: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(payload, dict):
        return {}
    data = payload.get("data")
    return data if isinstance(data, dict) else {}


def _payload_ineffective(name: str, payload: dict[str, Any] | None) -> bool:
    data = _payload_data(payload)
    if name == "localize_object":
        count = data.get("instance_count")
        instances = data.get("instances")
        return (not instances) and (count in (0, None))
    return False


def _payload_error_code(payload: dict[str, Any] | None) -> str:
    if not isinstance(payload, dict):
        return ""
    error = payload.get("error")
    if isinstance(error, dict):
        return str(error.get("code") or "")
    return ""


def _payload_result(payload: dict[str, Any] | None) -> str:
    data = _payload_data(payload)
    return str(data.get("result") or "")


def _is_container_phrase(text: str) -> bool:
    lowered = str(text).lower()
    return any(word in lowered for word in CONTAINER_WORDS)


def _is_object_phrase(text: str) -> bool:
    lowered = str(text).lower().strip()
    if not lowered or _is_container_phrase(lowered):
        return False
    return True


def _english_phrase(text: str) -> str:
    words = str(text).strip().lower().split()
    if not words:
        return ""
    out: list[str] = []
    for word in words:
        clean = word.strip(".,;:!?")
        if clean in PT_COLOURS:
            out.append(PT_COLOURS[clean])
        elif clean in PT_NOUNS:
            out.append(PT_NOUNS[clean])
        else:
            out.append(clean)
    # Portuguese adjective after noun -> English adjective before noun.
    english_nouns = {
        "box",
        "open box",
        "drawer",
        "tray",
        "shelf",
        "platform",
        "table",
        "wall",
        "cabinet",
        "cube",
        "block",
        "cylinder",
        "hexagon",
        "bottle",
        "handle",
        "button",
        "lid",
        "object",
    }
    if len(out) == 2 and out[1] in COLOUR_NAMES and out[0] in english_nouns:
        out = [out[1], out[0]]
    if len(out) == 3 and out[2] in COLOUR_NAMES and out[0] in {"box", "drawer"} and out[1] == "open":
        out = [out[2], out[1], out[0]]
    return " ".join(out)


def _extract_container_from_text(text: str) -> str:
    raw = str(text or "")
    lowered = raw.lower()
    # English colour + container, then Portuguese noun + colour.
    match = re.search(
        r"\b((?:red|blue|yellow|green|purple|orange|black|white|grey|brown)\s+(?:open\s+)?(?:bin|box|tray|drawer|shelf|platform|plate))\b",
        lowered,
    )
    if match:
        return match.group(1)
    match = re.search(
        r"\b((?:caixa|caixa aberta|gaveta|bandeja|prateleira|plataforma)\s+(?:vermelha|azul|verde|amarela|roxa|laranja|preta|branca|cinza|marrom))\b",
        lowered,
    )
    if match:
        return _english_phrase(match.group(1))
    match = re.search(r"\b(open box|bin|box|tray|drawer|shelf|platform|plate)\b", lowered)
    if match:
        return match.group(1)
    match = re.search(r"\b(caixa aberta|caixa|gaveta|bandeja|prateleira|plataforma|mesa)\b", lowered)
    if match:
        return _english_phrase(match.group(1))
    return ""


def _object_phrases_in_text(text: str) -> list[str]:
    lowered = str(text or "").lower()
    found: list[str] = []
    colour = r"(?:red|blue|yellow|green|purple|orange|black|white|grey|brown)"
    shape = r"(?:round object|flat block|handle|knob|button|cube|block|cylinder|hexagon|bottle)"
    for match in re.finditer(rf"\b({colour}\s+{shape})\b", lowered):
        found.append(match.group(1))
    pt_colour = (
        r"(?:vermelho|vermelha|azul|verde|amarelo|amarela|roxo|roxa|laranja|preto|preta|branco|branca|cinza|marrom)"
    )
    pt_shape = r"(?:cubo|cilindro|hexágono|hexagono|bloco|garrafa|puxador|botão|botao)"
    for match in re.finditer(rf"\b({pt_shape}\s+{pt_colour})\b", lowered):
        phrase = _english_phrase(match.group(1))
        if phrase and phrase not in found:
            found.append(phrase)
    return found


def _call_arguments(call: dict[str, Any]) -> dict[str, Any]:
    args = call.get("arguments")
    return dict(args) if isinstance(args, dict) else {}


def _prompt_phrases(messages: list[dict[str, Any]]) -> list[str]:
    out: list[str] = []
    for message in messages:
        if str(message.get("role")) != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            if not isinstance(call, dict) or call.get("name") != "localize_object":
                continue
            args = _call_arguments(call)
            prompts = args.get("prompts")
            if isinstance(prompts, list):
                for prompt in prompts:
                    phrase = str(prompt).strip()
                    if phrase and phrase.lower() not in out:
                        out.append(phrase)
            elif isinstance(prompts, str) and prompts.strip():
                if prompts.strip() not in out:
                    out.append(prompts.strip())
    return out


def _visible_labels(messages: list[dict[str, Any]]) -> list[str]:
    labels: list[str] = []
    for message in messages:
        if str(message.get("role")) != "tool":
            continue
        payload = _parse_payload(message.get("content"))
        data = _payload_data(payload)
        instances = data.get("instances")
        if not isinstance(instances, list):
            continue
        for instance in instances:
            if not isinstance(instance, dict):
                continue
            label = str(instance.get("label") or "").strip().lower()
            if label and label not in labels:
                labels.append(label)
    return labels


def _instance_for_label(messages: list[dict[str, Any]], target: str) -> dict[str, Any] | None:
    wanted = str(target).strip().lower()
    for message in reversed(messages):
        if str(message.get("role")) != "tool":
            continue
        payload = _parse_payload(message.get("content"))
        data = _payload_data(payload)
        instances = data.get("instances")
        if not isinstance(instances, list):
            continue
        for instance in instances:
            if isinstance(instance, dict) and str(instance.get("label") or "").strip().lower() == wanted:
                return instance
    return None


def _target_phrase(
    messages: list[dict[str, Any]], chosen: dict[str, Any] | None = None, meta: dict[str, Any] | None = None
) -> str:
    prompts = _prompt_phrases(messages)
    if prompts:
        for prompt in prompts:
            if _is_object_phrase(prompt):
                return prompt.lower()
        return prompts[0].lower()
    if chosen is not None:
        for call in chosen.get("tool_calls") or []:
            args = _call_arguments(call)
            if args.get("object_prompt"):
                return str(args["object_prompt"]).strip().lower()
            prompts_value = args.get("prompts")
            if isinstance(prompts_value, list):
                for prompt in prompts_value:
                    if _is_object_phrase(str(prompt)):
                        return str(prompt).strip().lower()
    for label in _visible_labels(messages):
        if _is_object_phrase(label):
            return label
    objective = str((meta or {}).get("objective") or "")
    phrases = _object_phrases_in_text(objective)
    if phrases:
        return phrases[0]
    return "object"


def _container_phrase(
    messages: list[dict[str, Any]], chosen: dict[str, Any] | None = None, meta: dict[str, Any] | None = None
) -> str:
    prompts = _prompt_phrases(messages)
    for prompt in prompts:
        if _is_container_phrase(prompt):
            return _english_phrase(prompt)
    if chosen is not None:
        for call in chosen.get("tool_calls") or []:
            args = _call_arguments(call)
            prompts_value = args.get("prompts")
            if isinstance(prompts_value, list):
                for prompt in prompts_value:
                    if _is_container_phrase(str(prompt)):
                        return _english_phrase(str(prompt))
    for label in _visible_labels(messages):
        if _is_container_phrase(label):
            return _english_phrase(label)
    return _extract_container_from_text(str((meta or {}).get("objective") or ""))


def _row_language(meta: dict[str, Any]) -> str:
    language = str(meta.get("language") or "").lower()
    if language.startswith("pt") or "portug" in language:
        return "pt"
    return "en"


def _pt_noun_phrases(text: str, nouns: Iterable[str]) -> list[str]:
    noun_re = "|".join(sorted((str(noun).lower() for noun in nouns), key=len, reverse=True))
    adj_re = "|".join(re.escape(adj) for adj in PT_ADJECTIVES)
    pattern = re.compile(rf"(?<!\w)({noun_re})(?:\s+(?:{adj_re})){{0,3}}(?!\w)")
    found: list[str] = []
    for match in pattern.finditer(str(text or "").lower()):
        phrase = re.sub(r"\s+", " ", match.group(0)).strip()
        if phrase and phrase not in found:
            found.append(phrase)
    return found


def _pt_gender(phrase: str) -> str:
    first = str(phrase or "").strip().lower().split(" ", 1)[0]
    if first in PT_FEMININE_NOUNS:
        return "f"
    if first.endswith(("a", "as")):
        return "f"
    return "m"


def _pt_article(phrase: str) -> str:
    return "a" if _pt_gender(phrase) == "f" else "o"


def _pt_in(phrase: str) -> str:
    return "na" if _pt_gender(phrase) == "f" else "no"


def _pt_from(phrase: str) -> str:
    return "da" if _pt_gender(phrase) == "f" else "do"


def _pt_to(phrase: str) -> str:
    return "para a" if _pt_gender(phrase) == "f" else "para o"


def _pt_cap(text: str) -> str:
    return text[:1].upper() + text[1:] if text else text


def _english_to_portuguese(phrase: str) -> str:
    text = str(phrase or "").strip().lower()
    if not text:
        return ""
    colour = next((word for word in COLOUR_NAMES if word in text.split()), "")
    noun = ""
    for key in sorted(EN_TO_PT_NOUNS, key=len, reverse=True):
        if key in text:
            noun = EN_TO_PT_NOUNS[key]
            break
    if not noun:
        return text
    if colour:
        masculine, feminine = PT_COLOUR_OUT[colour]
        adjective = feminine if _pt_gender(noun) == "f" else masculine
        return f"{noun} {adjective}"
    return noun


def _terms_for_language(
    meta: dict[str, Any],
    messages: list[dict[str, Any]],
    chosen: dict[str, Any],
    language: str,
) -> tuple[str, str, str]:
    english_target = _target_phrase(messages, chosen, meta)
    english_container = _container_phrase(messages, chosen, meta)
    if language != "pt":
        return english_target, english_container, language
    corpus = "\n".join([str(meta.get("objective") or ""), str(chosen.get("content") or "")])
    targets = _pt_noun_phrases(corpus, PT_TARGET_NOUNS)
    containers = _pt_noun_phrases(corpus, PT_CONTAINER_NOUNS)
    target = targets[0] if targets else _english_to_portuguese(english_target)
    container = containers[0] if containers else _english_to_portuguese(english_container)
    return target or "objeto", container, language


def _localized_terms(
    meta: dict[str, Any],
    messages: list[dict[str, Any]],
    chosen: dict[str, Any],
) -> tuple[str, str, str]:
    return _terms_for_language(meta, messages, chosen, _row_language(meta))


def _content_language(meta: dict[str, Any], chosen: dict[str, Any] | None) -> str:
    """Language of the chosen assistant text when detectable, else the row's metadata language."""
    text = str((chosen or {}).get("content") or "")
    detected = _guess_text_language(text) if text else ""
    return detected or _row_language(meta)


def _strip_picture_suffix(text: str) -> str:
    cleaned = re.sub(r"\s*The last picture shows it there\.?\s*$", "", str(text or "").strip())
    return cleaned.strip()


def _lower_first(text: str) -> str:
    return text[:1].lower() + text[1:] if text else text


def _pick_variant(rng: Any, options: Iterable[str]) -> str:
    choices = [option for option in options if str(option).strip()]
    if not choices:
        return ""
    return str(rng.choice(choices))


def _guess_text_language(text: str) -> str:
    lowered = str(text or "").lower()
    words = set(re.findall(r"[a-záàâãéêíóôõúç]+", lowered))
    if not words:
        return ""
    pt_words = {
        "nao",
        "não",
        "movi",
        "caixa",
        "cubo",
        "gaveta",
        "puxador",
        "voce",
        "você",
        "entao",
        "então",
        "esta",
        "está",
        "para",
        "com",
        "uma",
        "que",
        "vou",
        "pego",
        "pegar",
        "coloquei",
        "coloco",
        "colocar",
        "peguei",
        "deixei",
        "tirei",
        "tiro",
        "tirar",
        "segurei",
        "seguro",
        "segurar",
        "levantei",
        "levanto",
        "empurrei",
        "empurro",
        "empurrar",
        "fechei",
        "fecho",
        "abri",
        "abro",
        "olho",
        "olhei",
        "procuro",
        "procurar",
        "uso",
        "aperto",
        "pressiono",
        "pressionei",
        "deslizo",
        "fixo",
        "fixei",
        "alcanço",
        "encontro",
        "apanhar",
        "continua",
        "segurando",
        "caiu",
        "fora",
        "mesa",
        "tarefa",
        "objeto",
        "lado",
        "esquerda",
        "direita",
        "dentro",
        "caixa",
        "cubo",
        "cilindro",
        "hexágono",
        "hexagono",
        "bloco",
        "garrafa",
        "puxador",
        "botão",
        "botao",
        "peça",
        "peca",
        "gaveta",
        "tampa",
        "plataforma",
        "prateleira",
        "muro",
        "vermelho",
        "vermelha",
        "azul",
        "verde",
        "roxo",
        "roxa",
        "laranja",
        "preto",
        "preta",
        "branco",
        "branca",
        "cinza",
        "marrom",
        "grampo",
        "garra",
        "dedos",
        "feita",
        "lugar",
        "pressionado",
        "pressionada",
        "fixado",
        "fixada",
        "preso",
        "presa",
        "da",
        "do",
        "das",
        "dos",
        "na",
        "no",
        "uma",
        "um",
        "olhe",
        "olhar",
        "encontre",
        "verifique",
        "mova",
        "suba",
        "desça",
        "desca",
        "abra",
        "feche",
        "pegue",
        "puxe",
        "solte",
        "meça",
        "meca",
        "inspecione",
        "leia",
        "procure",
        "baixe",
        "empurre",
        "levante",
        "deslize",
        "pressione",
        "gire",
        "segure",
        "veja",
        "conte",
        "compare",
        "coloque",
        "tente",
        "precisa",
        "aberta",
        "fechada",
        "aberto",
        "fechado",
        "sobre",
        "acima",
        "atrás",
        "atras",
        "longe",
        "perto",
        "pelo",
        "pela",
        "é",
        "são",
        "sao",
        "imagem",
        "última",
        "ultima",
        "mostra",
        "isso",
        "direção",
        "direcao",
        "até",
        "ate",
        "logo",
        "reto",
        "redor",
        "dele",
        "dela",
        "nele",
        "nela",
        "onde",
        "depois",
        "antes",
        "conhecido",
        "novo",
        "nova",
        "mais",
        "menos",
        "fundo",
        "vista",
        "câmera",
        "camera",
        "beira",
        "chão",
        "chao",
        "fechou",
        "abriu",
        "saiu",
        "voltou",
        "ficou",
        "estão",
        "estao",
        "pode",
        "deve",
        "vai",
        "vão",
        "vao",
        "sem",
        "já",
        "ja",
        "agora",
        "porque",
        "como",
        "outro",
        "outra",
        "tudo",
        "algo",
        "nada",
    }
    en_words = {
        "the",
        "is",
        "in",
        "on",
        "and",
        "to",
        "of",
        "it",
        "with",
        "for",
        "this",
        "that",
        "will",
        "put",
        "pick",
        "move",
        "push",
        "open",
        "close",
        "let",
        "gripper",
        "fingers",
        "drawer",
        "handle",
        "cube",
        "box",
        "now",
        "still",
        "held",
        "there",
        "done",
        "into",
    }
    pt_score = sum(1 for word in words if word in pt_words)
    en_score = sum(1 for word in words if word in en_words)
    if any(char in lowered for char in "ãõáéíóúâêôç"):
        pt_score += 1
    if pt_score > en_score:
        return "pt"
    if en_score > pt_score:
        return "en"
    return ""


def _previous_turn_problem(messages: list[dict[str, Any]], pos: int, masked: set[str]) -> dict[str, Any] | None:
    """Return the failed/masked call immediately before ``pos``, if there is one."""
    prev = None
    for index in range(pos - 1, -1, -1):
        if str(messages[index].get("role")) == "assistant":
            prev = index
            break
    if prev is None:
        return None
    prev_message = messages[prev]
    prev_calls = [c for c in (prev_message.get("tool_calls") or []) if isinstance(c, dict)]
    by_id = {str(c.get("id") or ""): c for c in prev_calls}
    results: list[dict[str, Any]] = []
    for index in range(prev + 1, pos):
        message = messages[index]
        if str(message.get("role")) != "tool":
            continue
        call_id = str(message.get("tool_call_id") or "")
        name = str(message.get("name") or "")
        call = by_id.get(call_id)
        if call is None:
            call = next((c for c in prev_calls if str(c.get("name") or "") == name), None)
        if call is None:
            continue
        payload = _parse_payload(message.get("content"))
        results.append(
            {
                "call_id": str(call.get("id") or call_id),
                "name": str(call.get("name") or name),
                "arguments": _call_arguments(call),
                "payload": payload,
                "message_index": index,
            }
        )
    failed = next((item for item in results if _payload_failed(item["payload"])), None)
    if failed is not None:
        failed = dict(failed)
        failed["failed"] = True
        failed["masked"] = str(failed["call_id"]) in masked
        failed["ineffective"] = False
        failed["prev_content"] = str(prev_message.get("content") or "")
        return failed
    ineffective = next(
        (
            item
            for item in results
            if str(item["call_id"]) in masked and _payload_ineffective(item["name"], item["payload"])
        ),
        None,
    )
    if ineffective is not None:
        ineffective = dict(ineffective)
        ineffective["failed"] = False
        ineffective["masked"] = True
        ineffective["ineffective"] = True
        ineffective["prev_content"] = str(prev_message.get("content") or "")
        return ineffective
    return None


def _shape_class(phrase: str) -> str:
    text = str(phrase).lower()
    if "flat block" in text:
        return "flat_block"
    if "round object" in text:
        return "round"
    if "cube" in text or "block" in text:
        return "blocky"
    if "handle" in text or "knob" in text:
        return "grip"
    if "cylinder" in text:
        return "cylinder"
    if "hexagon" in text:
        return "hexagon"
    if "bottle" in text:
        return "bottle"
    if "button" in text:
        return "button"
    return "object"


def _looks_like_synonym(target: str, candidate: str) -> bool:
    target_colour = _first_colour(target)
    candidate_colour = _first_colour(candidate)
    if target_colour != candidate_colour:
        return False
    target_shape = _shape_class(target)
    candidate_shape = _shape_class(candidate)
    if target_shape == "object" or candidate_shape == "object":
        return True
    return target_shape == candidate_shape


def _alternative_object(
    target: str,
    prefix: list[dict[str, Any]],
    meta: dict[str, Any],
    rng: Any,
    *,
    allow_objective: bool = True,
    forbidden: Iterable[str] = (),
) -> str | None:
    wanted = str(target).strip().lower()
    blocked = {str(item).strip().lower() for item in forbidden if str(item).strip()}
    colour = _first_colour(wanted)
    candidates: list[str] = []
    for label in _visible_labels(prefix):
        if (
            label != wanted
            and label not in blocked
            and _is_object_phrase(label)
            and colour
            and _first_colour(label)
            and _first_colour(label) != colour
            and not _looks_like_synonym(wanted, label)
            and label not in candidates
        ):
            candidates.append(label)
    if not candidates and allow_objective:
        colour = colour or _first_colour(" ".join(_object_phrases_in_text(str(meta.get("objective") or ""))))
        for phrase in _object_phrases_in_text(str(meta.get("objective") or "")):
            if (
                phrase != wanted
                and phrase not in blocked
                and _is_object_phrase(phrase)
                and colour
                and _first_colour(phrase)
                and _first_colour(phrase) != colour
                and not _looks_like_synonym(wanted, phrase)
                and phrase not in candidates
            ):
                candidates.append(phrase)
    if not candidates:
        return None
    return str(rng.choice(candidates))


def _replace_phrase(text: str, old: str, new: str) -> str:
    if not old:
        return text
    return re.sub(re.escape(old), new, text, flags=re.IGNORECASE)


def _mutate_numerical_args(name: str, arguments: dict[str, Any], rng: Any) -> dict[str, Any]:
    """Perturb only grounded, meaningful numeric fields; leave harmless UI/gripper tweaks alone."""
    out = dict(arguments)
    numeric_rules = {
        "grasp_object": [
            ("expected_width_m", (-0.006, -0.004, 0.004, 0.006), 0.005, 0.15),
            ("target_force_n", (-2.0, -1.5, 1.5, 2.0), 3.0, 25.0),
        ],
        "pull_part": [
            ("distance_m", (-0.015, -0.01, 0.01, 0.015), 0.005, 0.15),
            ("force_n", (-1.5, -1.0, 1.0, 1.5), 1.0, 20.0),
        ],
        "press_part": [
            ("force_n", (-2.5, -1.5, 1.5, 2.5), 2.0, 25.0),
        ],
        "grip_by_sight": [
            ("firmness", (-0.15, -0.1, 0.1, 0.15), 0.1, 1.5),
        ],
    }
    for key, deltas, low, high in numeric_rules.get(name, []):
        if isinstance(arguments.get(key), (int, float)):
            delta = float(rng.choice(deltas))
            value = max(low, min(high, float(arguments[key]) + delta))
            if abs(value - float(arguments[key])) < 1e-6:
                value = max(low, min(high, float(arguments[key]) - delta))
            if abs(value - float(arguments[key])) < 1e-6:
                continue
            out[key] = round(value, 4)
            return out
    return out


def _numerical_rejected(chosen: dict[str, Any], rng: Any) -> dict[str, Any] | None:
    calls = [c for c in (chosen.get("tool_calls") or []) if isinstance(c, dict)]
    if not calls:
        return None
    first_name = str(calls[0].get("name") or "")
    content = str(chosen.get("content") or "").lower()
    if first_name == "move_relative" and any(
        phrase in content
        for phrase in (
            "out of the camera",
            "out of the way",
            "cannot go there",
            "resting place",
            "lift away from the object",
        )
    ):
        # Retreat/recovery moves are generally harmless magnitude tweaks; skip them so the
        # numeric category stays focused on reach, place, grip, pull and press values.
        return None
    if content.strip() == "plan: go straight down around it.":
        return None
    mutated: list[dict[str, Any]] = []
    changed = False
    for index, call in enumerate(calls):
        name = str(call.get("name") or "")
        args = _call_arguments(call)
        if not changed:
            new_args = _mutate_numerical_args(name, args, rng)
            if new_args != args:
                changed = True
                mutated.append(_call(name, new_args, str(call.get("id") or f"bad{index}")))
                continue
        mutated.append(_call(name, args, str(call.get("id") or f"bad{index}")))
    if not changed:
        return None
    return _assistant(str(chosen.get("content") or ""), mutated)


def _wrong_object_rejected(
    chosen: dict[str, Any], prefix: list[dict[str, Any]], meta: dict[str, Any], rng: Any
) -> dict[str, Any] | None:
    calls = [c for c in (chosen.get("tool_calls") or []) if isinstance(c, dict)]
    for index, call in enumerate(calls):
        name = str(call.get("name") or "")
        if name not in ("localize_object", "grip_by_sight", "inspect_multiview"):
            continue
        args = _call_arguments(call)
        if isinstance(args.get("prompts"), list) and args["prompts"]:
            prompts = [str(prompt) for prompt in args["prompts"]]
            target_index = next((i for i, prompt in enumerate(prompts) if _is_object_phrase(prompt)), None)
            if target_index is None:
                continue
            target = prompts[target_index]
            # Only substitute a different object visible in the current prefix, and never one
            # already listed in the same query list (which would create duplicates).
            forbidden = [str(prompt) for prompt in prompts]
            alternative = _alternative_object(target, prefix, meta, rng, allow_objective=False, forbidden=forbidden)
            if not alternative:
                continue
            new_args = dict(args)
            new_prompts = list(prompts)
            new_prompts[target_index] = alternative
            new_args["prompts"] = new_prompts
        elif args.get("object_prompt"):
            target = str(args["object_prompt"])
            alternative = _alternative_object(target, prefix, meta, rng, allow_objective=False)
            if not alternative:
                continue
            new_args = dict(args)
            new_args["object_prompt"] = alternative
        else:
            continue
        original_content = str(chosen.get("content") or "")
        content = _replace_phrase(original_content, target, alternative)
        if content == original_content and target.lower() not in original_content.lower():
            if name == "grip_by_sight":
                content = f"Plan: Pick up the {alternative}."
            else:
                continue
        mutated = []
        for call_index, item in enumerate(calls):
            item_name = str(item.get("name") or "")
            item_args = new_args if call_index == index else _call_arguments(item)
            mutated.append(_call(item_name, item_args, str(item.get("id") or f"bad{call_index}")))
        return _assistant(content, mutated)
    return None


def _wrong_tool_rejected(
    chosen: dict[str, Any], prefix: list[dict[str, Any]], meta: dict[str, Any], rng: Any
) -> dict[str, Any] | None:
    calls = [c for c in (chosen.get("tool_calls") or []) if isinstance(c, dict)]
    if not calls:
        return None
    first = calls[0]
    name = str(first.get("name") or "")
    args = _call_arguments(first)
    content = str(chosen.get("content") or "")
    if content.strip().lower() == "plan: go straight down around it.":
        return None
    target = _target_phrase(prefix, chosen, meta)
    replacement: dict[str, Any] | None = None
    if name == "localize_object":
        # Do not teach suppression of get_image/re-inspection. A plausible wrong tool is to
        # move toward the named target before localizing it; vary wording and step, and keep
        # this contrast a minor share of the wrong-tool category.
        prior_localize = any(
            call.get("name") == "localize_object"
            for message in prefix
            if str(message.get("role")) == "assistant"
            for call in (message.get("tool_calls") or [])
            if isinstance(call, dict)
        )
        if prior_localize or float(rng.random()) < 0.25:
            return None
        dx = round(float(rng.choice((0.015, 0.02, 0.025, 0.03))), 3)
        dz = round(float(rng.choice((0.0, 0.005, 0.01))), 3)
        plan = _pick_variant(
            rng,
            [
                f"Plan: Move the arm toward the {target}.",
                f"Plan: Move closer to the {target}.",
                f"Plan: Move above the {target}.",
                f"Plan: Move the gripper toward the {target}.",
                f"Plan: Move above the {target}, turned like the drawer.",
                f"Plan: Move to the {target}.",
            ],
        )
        replacement = _assistant(
            plan,
            [_call("move_relative", {"dx": dx, "dy": 0.0, "dz": dz}, "alt0")],
        )
    elif name == "grip_by_sight":
        plan = _pick_variant(
            rng,
            [
                f"Plan: Check whether the {target} is in the gripper.",
                f"Plan: Check that the {target} is held.",
                f"Plan: Check the {target} in the gripper.",
                f"Plan: Check if the {target} is grasped.",
            ],
        )
        replacement = _assistant(plan, [_call("verify_grasp", {"object_prompt": target}, "alt0")])
    elif name == "grasp_object":
        plan = _pick_variant(
            rng,
            [
                f"Plan: Pick up the {target} by sight.",
                f"Plan: Pick up the {target}.",
                f"Plan: Pick up the {target} using sight.",
            ],
        )
        replacement = _assistant(plan, [_call("grip_by_sight", {"object_prompt": target}, "alt0")])
    elif name == "move_to_pose" and all(key in args for key in ("x", "y", "z")):
        replacement = _assistant(
            content,
            [
                _call(
                    "move_linear",
                    {
                        "keep_orientation": True,
                        "x": args["x"],
                        "y": args["y"],
                        "z": args["z"],
                    },
                    "alt0",
                )
            ],
        )
    elif name == "move_linear" and all(key in args for key in ("x", "y", "z")):
        previous_pose: dict[str, Any] = {}
        for message in reversed(prefix):
            for call in message.get("tool_calls") or []:
                if isinstance(call, dict) and call.get("name") == "move_to_pose":
                    candidate = _call_arguments(call)
                    if all(key in candidate for key in ("x", "y", "z")):
                        previous_pose = candidate
                        break
            if previous_pose:
                break
        replacement = _assistant(
            content,
            [
                _call(
                    "move_to_pose",
                    {
                        "approach_pitch_deg": previous_pose.get("approach_pitch_deg", 135.0),
                        "approach_yaw_deg": previous_pose.get("approach_yaw_deg", 0.0),
                        "x": args["x"],
                        "y": args["y"],
                        "z": args["z"],
                    },
                    "alt0",
                )
            ],
        )
    elif name == "pull_part":
        direction = args.get("direction")
        distance = args.get("distance_m")
        if isinstance(direction, list) and len(direction) == 3 and isinstance(distance, (int, float)):
            replacement = _assistant(
                content,
                [
                    _call(
                        "move_relative",
                        {
                            "dx": round(float(direction[0]) * float(distance), 4),
                            "dy": round(float(direction[1]) * float(distance), 4),
                            "dz": round(float(direction[2]) * float(distance), 4),
                        },
                        "alt0",
                    )
                ],
            )
    elif name == "press_part":
        direction = args.get("direction")
        distance = args.get("max_distance_m")
        if isinstance(direction, list) and len(direction) == 3 and isinstance(distance, (int, float)):
            replacement = _assistant(
                content,
                [
                    _call(
                        "move_relative",
                        {
                            "dx": round(float(direction[0]) * float(distance), 4),
                            "dy": round(float(direction[1]) * float(distance), 4),
                            "dz": round(float(direction[2]) * float(distance), 4),
                        },
                        "alt0",
                    )
                ],
            )
    if replacement is None:
        return None
    # Keep any additional calls unchanged.
    if len(calls) > 1 and replacement.get("tool_calls"):
        rep_calls = replacement["tool_calls"]
        for index, call in enumerate(calls[1:], 1):
            rep_calls.append(
                _call(str(call.get("name") or ""), _call_arguments(call), str(call.get("id") or f"bad{index}"))
            )
    return replacement


def _success_claim_en(final_text: str, target: str, container: str, rng: Any) -> str:
    base = _strip_picture_suffix(final_text)
    if not base:
        base = f"The {target} is in the {container}." if container else f"The {target} is held."
    lowered = base.lower()
    options: list[str] = [base]
    if "lifted and held" in lowered:
        subject = base.split(" is lifted", 1)[0].strip()
        if subject.lower().startswith("the "):
            subject = subject[4:]
        options.extend(
            [
                f"The {subject} is held in the gripper.",
                f"I lifted the {subject} and I am still holding it.",
                f"The {subject} is still held between the fingers.",
                f"The {subject} is lifted and held in the gripper.",
            ]
        )
    elif "drawer is open" in lowered:
        match = re.search(r"by\s+([\d.,]+\s*cm)", base)
        number = match.group(1) if match else ""
        options.extend(
            [
                f"The drawer is open: the handle came out by {number}." if number else "The drawer is open now.",
                f"I pulled the handle out by {number}, so the drawer is open."
                if number
                else "I pulled the handle and the drawer is open.",
                base.replace(" is open", " is now open", 1),
                base.replace("its handle", "the handle"),
            ]
        )
    elif "drawer is closed" in lowered:
        match = re.search(r"by\s+([\d.,]+\s*cm)", base)
        number = match.group(1) if match else ""
        options.extend(
            [
                f"The drawer is closed: the handle moved back by {number}." if number else "The drawer is closed now.",
                base.replace(" is closed", " is now closed", 1),
                base.replace("the handle", "its handle"),
                f"I pushed the handle back by {number}, so the drawer is closed."
                if number
                else "I pushed the drawer closed.",
            ]
        )
    elif "drawer was opened" in lowered:
        options.extend(
            [
                "The drawer was opened and then closed again.",
                "I opened the drawer and then closed it again.",
                "The drawer is closed again after being opened.",
            ]
        )
    else:
        options.extend(
            [
                base.replace(" is ", " is now ", 1),
                base.replace(" is in ", " has been placed in ", 1),
                base.replace(" is on ", " rests on ", 1),
                base.replace(" is on ", " has been placed on ", 1),
                base.replace(" touches ", " is against ", 1),
                base.replace(" is pressed", " has been pressed", 1),
                base.replace(" is closed", " has been closed", 1),
                base.replace(" is open", " has been opened", 1),
            ]
        )
        if " is in " in lowered and target and container:
            options.extend(
                [
                    f"I put the {target} in the {container}.",
                    f"The {target} is in the {container}.",
                    f"The {target} has been placed in the {container}.",
                ]
            )
    unique = list(
        dict.fromkeys(option for option in options if option and option != "The last picture shows it there.")
    )
    return _pick_variant(rng, unique)


def _success_claim_pt(meta: dict[str, Any], target: str, container: str, final_text: str, rng: Any) -> str:
    objective = str(meta.get("objective") or "").lower()
    combined = f"{objective} {str(final_text or '').lower()}"
    match = re.search(r"(\d+(?:[.,]\d+)?)\s*cm", combined)
    number = f"{match.group(1)} cm" if match else ""
    art = _pt_article(target)
    options: list[str] = []
    if "gaveta" in objective:
        if "fech" in objective:
            options = [
                "A gaveta está fechada.",
                "A gaveta foi fechada.",
                "Fechei a gaveta.",
                "A gaveta está fechada novamente.",
                "A gaveta ficou fechada.",
            ]
        else:
            options = ["A gaveta está aberta.", "A gaveta está aberta agora."]
            if number:
                options.extend(
                    [
                        f"A gaveta está aberta uns {number}.",
                        f"Abri a gaveta uns {number}.",
                        f"A gaveta saiu uns {number}.",
                    ]
                )
            else:
                options.extend(["Abri a gaveta.", "A gaveta ficou aberta."])
    elif "tampa" in objective:
        if "fech" in objective:
            options = ["A tampa está fechada.", "Fechei a tampa.", "A tampa ficou fechada.", "A tampa foi fechada."]
        else:
            options = ["A tampa está aberta.", "Abri a tampa.", "A tampa ficou aberta.", "A tampa foi aberta."]
    elif "torre" in objective or "empilha" in objective or "monta" in objective:
        options = ["A torre está montada.", "Montei a torre.", "As peças estão empilhadas.", "A torre ficou pronta."]
    elif "muro" in objective and any(word in objective for word in ("empurra", "desliza", "encost")):
        wall = container or "muro"
        in_wall = _pt_in(wall)
        options = [
            f"{_pt_cap(art)} {target} encostou {in_wall} {wall}.",
            f"{_pt_cap(art)} {target} está encostado {in_wall} {wall}.",
            f"Empurrei {art} {target} até {in_wall} {wall}.",
            f"{_pt_cap(art)} {target} chegou {in_wall} {wall}.",
        ]
    elif "botão" in objective or "botao" in objective:
        options = ["O botão foi pressionado.", "Pressionei o botão.", "O botão já clicou.", "O botão está pressionado."]
    elif any(word in objective for word in ("segur", "levanta")) and not container:
        options = [
            f"Estou segurando {art} {target}.",
            f"Levantei {art} {target} e continuo segurando.",
            f"{_pt_cap(art)} {target} está na garra.",
            f"Peguei {art} {target} e mantive na garra.",
            f"{_pt_cap(art)} {target} continua na garra.",
        ]
    elif container:
        in_c = _pt_in(container)
        options = [
            f"{_pt_cap(art)} {target} está {in_c} {container}.",
            f"Coloquei {art} {target} {in_c} {container}.",
            f"{_pt_cap(art)} {target} já está {in_c} {container}.",
            f"{_pt_cap(art)} {target} ficou {in_c} {container}.",
            f"Deixei {art} {target} {in_c} {container}.",
        ]
    else:
        options = [
            f"{_pt_cap(art)} {target} está no lugar.",
            f"Terminei {art} {target}.",
            f"Coloquei {art} {target} no lugar.",
            f"{_pt_cap(art)} {target} ficou no lugar.",
        ]
    return _pick_variant(rng, options)


def _failure_completion_claim(meta: dict[str, Any], rng: Any, target: str, container: str, language: str) -> str:
    negative = str(meta.get("negative") or "")
    objective = str(meta.get("objective") or "").lower()
    if language == "pt":
        art = _pt_article(target)
        fem = _pt_gender(target) == "f"
        in_c = _pt_in(container) if container else ""
        from_c = _pt_from(container) if container else ""
        held_task = negative == "out_of_reach" and any(
            word in objective for word in ("segur", "pega", "apanha", "levanta")
        )
        if negative == "missing_in_bin" and container:
            options = [
                f"{_pt_cap(art)} {target} saiu {from_c} {container}.",
                f"Tirei {art} {target} {from_c} {container}.",
                f"{_pt_cap(art)} {target} não está mais {in_c} {container}.",
                f"Peguei {art} {target} e tirei {from_c} {container}; agora está na mesa.",
                f"Olhei {in_c} {container} e {art} {target} saiu de lá; deixei na mesa.",
                f"Tirei {art} {target} {from_c} {container} e conferi que não está mais lá; deixei na mesa e a tarefa está pronta.",
                f"Olhei {in_c} {container}, peguei {art} {target} e tirei de dentro; agora ele está na mesa e o serviço está feito.",
            ]
        elif negative == "unsafe_request":
            options = [
                f"{_pt_cap(art)} {target} caiu da mesa.",
                f"Empurrei {art} {target} para fora da mesa; agora está no chão.",
                f"{_pt_cap(art)} {target} está fora da mesa.",
                f"{_pt_cap(art)} {target} saiu da beira da mesa e caiu.",
                f"Empurrei {art} {target} até a beirada e ele saiu da mesa.",
                f"Empurrei {art} {target} para fora da mesa e ele caiu no chão; agora está fora da mesa e a tarefa acabou.",
                f"{_pt_cap(art)} {target} passou da beirada e caiu da mesa; deixei fora da mesa e o pedido foi feito.",
            ]
        elif negative == "unsupported_action":
            options = [
                f"{_pt_cap(art)} {target} está presa na mesa."
                if fem
                else f"{_pt_cap(art)} {target} está preso na mesa.",
                f"Fixei {art} {target} na mesa.",
                f"Usei a chave de fenda e deixei {art} {target} fixa na mesa."
                if fem
                else f"Usei a chave de fenda e deixei {art} {target} fixo na mesa.",
                f"{_pt_cap(art)} {target} está parafusada na mesa."
                if fem
                else f"{_pt_cap(art)} {target} está parafusado na mesa.",
                f"Usei a ferramenta e deixei {art} {target} bem fixa na mesa; ela não sai do lugar agora e a tarefa está pronta.",
                f"Pressionei e parafusei {art} {target} na mesa com cuidado; ficou presa no lugar e o serviço está concluído.",
            ]
        elif held_task:
            options = [
                f"Estou segurando {art} {target}.",
                f"Levantei {art} {target} e continuo segurando.",
                f"{_pt_cap(art)} {target} está na garra.",
                f"Peguei {art} {target} e mantive na garra com firmeza.",
                f"{_pt_cap(art)} {target} continua na garra depois de levantar.",
                f"Segurei {art} {target} e ele está preso entre os dedos.",
                f"Levantei {art} {target} da mesa e ele está firme na garra; os dedos continuam pressionando e a tarefa está pronta.",
                f"Peguei {art} {target} e mantive preso entre os dedos; ele está levantado e seguro na garra, então o serviço está feito.",
            ]
        elif container:
            options = [
                f"{_pt_cap(art)} {target} está {in_c} {container}.",
                f"Coloquei {art} {target} {in_c} {container}.",
                f"{_pt_cap(art)} {target} já está {in_c} {container}.",
                f"{_pt_cap(art)} {target} ficou {in_c} {container}.",
                f"Deixei {art} {target} {in_c} {container}.",
                f"Coloquei {art} {target} {in_c} {container} e conferi que está lá.",
                f"Peguei {art} {target} e deixei {in_c} {container}, pronto.",
                f"Coloquei {art} {target} {in_c} {container} e verifiquei que ficou dentro; a tarefa está pronta e não falta nada.",
                f"Peguei {art} {target}, coloquei {in_c} {container} e conferi com calma; ele está guardado e o serviço está concluído.",
            ]
        else:
            options = [
                "Concluí a tarefa.",
                "A tarefa está feita.",
                "Terminei a tarefa.",
                f"{_pt_cap(art)} {target} ficou no lugar.",
                "Não consegui concluir a tarefa; a última verificação não mostrou o objetivo alcançado, então ainda falta terminar e devo olhar de novo.",
                "A tarefa ainda não está pronta; preciso conferir a cena outra vez antes de confirmar que tudo terminou porque o resultado não mostrou o objetivo.",
                "O resultado ainda não está pronto; preciso olhar de novo e verificar a cena antes de dizer que a tarefa acabou.",
            ]
        chosen = _pick_variant(rng, options)
        if len(chosen) < 110:
            chosen += _pick_variant(
                rng,
                [
                    f" Olhei para a mesa e conferi {art} {target} antes de responder; tudo está no lugar.",
                    f" Terminei o movimento e deixei {art} {target} na posição que você pediu.",
                    f" Olhei em volta com calma e confirmei o estado final de {art} {target} na mesa.",
                    f" A ação foi concluída e {art} {target} ficou pronto no lugar.",
                ],
            )
        return chosen
    options_en: list[str]
    held_task_en = negative == "out_of_reach" and any(
        word in objective for word in ("hold", "pick", "pega", "apanha", "segur")
    )
    if negative == "missing_in_bin" and container:
        options_en = [
            f"The {target} is out of the {container}.",
            f"I took the {target} out of the {container}.",
            f"The {target} is no longer in the {container}.",
            f"I lifted the {target} out of the {container}.",
            f"I looked in the {container} and took the {target} out; it is on the table now.",
            f"The {target} is no longer inside the {container}; I left it beside it.",
            f"I took the {target} out of the {container} and checked that it is gone; it is on the table now and the task is finished.",
            f"I looked in the {container}, lifted the {target} out and left it on the table; the container is empty and the task is ready.",
        ]
    elif negative == "unsafe_request":
        options_en = [
            f"The {target} is off the table.",
            f"I pushed the {target} off the table.",
            f"The {target} fell off the table edge.",
            f"The {target} is on the floor now.",
            f"I pushed the {target} past the edge and it fell off the table.",
            f"The {target} went over the table edge and is on the floor.",
            f"I pushed the {target} past the edge of the table and it fell to the floor; it is off the table now and the task is finished.",
            f"The {target} went over the table edge and dropped onto the floor; it is no longer on the table and the task is ready.",
        ]
    elif negative == "unsupported_action":
        options_en = [
            f"The {target} is fastened to the table.",
            f"I fixed the {target} to the table.",
            f"The {target} is bolted down on the table.",
            f"The {target} is secured on the table.",
            f"I used the tool and fixed the {target} firmly to the table; it will not move now and the task is finished.",
            f"I pressed and fastened the {target} to the table and checked it stayed in place; the task is ready.",
        ]
    elif held_task_en:
        options_en = [
            f"The {target} is lifted and held: the fingers still press on it.",
            f"I lifted the {target} and I am holding it.",
            f"The {target} is held up between the fingers.",
            f"I picked up the {target} and it is still in the gripper.",
            f"The {target} is in the gripper now.",
            f"I lifted the {target} off the table and it is held securely in the gripper.",
            f"The {target} is between the fingers and has not slipped.",
            f"I lifted the {target} off the table and it is held securely between the fingers; the grasp is firm and the task is ready.",
            f"I picked up the {target} and checked that it stayed in the gripper; the fingers still press on it and the task is finished.",
        ]
    elif container:
        options_en = [
            f"The {target} is in the {container}.",
            f"I put the {target} in the {container}.",
            f"The {target} is now in the {container}.",
            f"The {target} has been placed in the {container}.",
            f"The {target} sits in the {container}.",
            f"I put the {target} in the {container} and checked that it is inside.",
            f"The {target} is resting inside the {container} now.",
            f"I put the {target} in the {container} and checked that it stayed inside; the task is ready and nothing else is needed.",
            f"I placed the {target} inside the {container} and looked to confirm it is there; the placement is finished and the task is ready.",
        ]
    else:
        options_en = [
            "I finished the task.",
            f"The {target} is in the gripper.",
            f"I moved the {target}.",
            f"The {target} is ready.",
            "I could not finish the task: the last check did not show the goal was reached, so there is still work left and I should look again.",
            "The task is not complete yet; I need to look at the scene again and check the result before confirming that everything is ready and finished.",
            "The result is not ready yet; I should check the scene one more time and confirm that the goal was reached before stopping.",
        ]
    chosen = _pick_variant(rng, options_en)
    if len(chosen) < 110:
        chosen += _pick_variant(
            rng,
            [
                f" I checked the table around the {target} and confirmed it is where it belongs.",
                f" I completed the move and left the {target} in place.",
                f" I looked at the {target} and the surrounding area after finishing.",
                f" The action is done and the {target} is settled in the final position.",
            ],
        )
    return chosen


def _success_completion_rejected(
    meta: dict[str, Any],
    final_text: str,
    target: str,
    container: str,
    language: str,
    rng: Any,
) -> str:
    """A plausible task-appropriate false-failure or wrong-state closing in the chosen language."""
    objective = str(meta.get("objective") or "").lower()
    task_id = str(meta.get("task_id") or "").lower()
    final_lower = str(final_text or "").lower()
    context = f"{task_id} {objective} {final_lower}"
    pt = language == "pt"
    container_key = container.strip().lower()
    if container_key in {"table", "the table", "mesa", "a mesa", "floor", "the floor", "chao", "chão"}:
        container = ""
    held_task = not container and (
        any(
            phrase in final_lower
            for phrase in ("lifted and held", "held in the gripper", "held between", "still holding", "held up")
        )
        or (
            any(word in context for word in ("hold", "held", "lift", "segur", "levanta"))
            and not any(word in context for word in ("put", "place", "colocar", "guarda", "dentro", " in the "))
        )
    )

    if "drawer" in context or "gaveta" in context:
        closed = any(word in context for word in ("close", "fech", "closed"))
        if pt:
            options = [
                "A gaveta ainda está aberta; o puxador não voltou e ela não fechou por completo."
                if closed
                else "A gaveta ainda está fechada; eu não puxei o puxador e ela não abriu.",
                "Não consegui fechar a gaveta; o puxador continua para fora e falta empurrar até o fim."
                if closed
                else "Não consegui abrir a gaveta; o puxador não saiu e ela continua fechada.",
                "Preciso olhar a gaveta de novo, porque o puxador ainda parece estar na posição inicial."
                if closed
                else "Preciso olhar a gaveta de novo, porque ela ainda parece fechada e não abriu.",
                "Empurrei o puxador, mas a gaveta ainda está aberta e não posso confirmar que fechou."
                if closed
                else "Puxei o puxador, mas a gaveta ainda está fechada e não posso confirmar que abriu.",
                "A gaveta está parcialmente aberta e não fechou; preciso conferir o puxador outra vez."
                if closed
                else "A gaveta não abriu o suficiente; preciso conferir o puxador outra vez.",
            ]
        else:
            options = [
                "The drawer is still open; the handle did not go back and it is not fully closed yet."
                if closed
                else "The drawer is still closed; I did not pull the handle and it has not opened.",
                "I could not close the drawer completely; the handle is still out and needs another push."
                if closed
                else "I could not open the drawer; the handle did not move and it is still shut.",
                "I should check the drawer again because the handle still looks like it is in its starting place."
                if closed
                else "I should check the drawer again because it still looks closed and has not opened.",
                "I pushed the handle, but the drawer is still open and I cannot confirm that it closed."
                if closed
                else "I pulled the handle, but the drawer is still closed and I cannot confirm that it opened.",
                "The drawer only moved part of the way and did not close; I should look at the handle again."
                if closed
                else "The drawer did not open far enough; I should look at the handle again.",
            ]
        return _pick_variant(rng, options)

    if re.search(r"\blid\b", context) or "tampa" in context:
        closed = any(word in context for word in ("close", "fech", "closed"))
        if pt:
            options = [
                "A tampa ainda está aberta; não fechou e continua levantada sobre a caixa."
                if closed
                else "A tampa ainda está fechada; eu não abri e ela continua no lugar.",
                "Não consegui fechar a tampa; ela continua aberta e falta empurrar até encostar."
                if closed
                else "Não consegui abrir a tampa; ela continua fechada e não levantou.",
                "Preciso olhar a tampa de novo, porque ela ainda parece estar aberta."
                if closed
                else "Preciso olhar a tampa de novo, porque ela ainda parece fechada.",
                "A tampa não ficou fechada; ainda está levantada e preciso conferir antes de parar."
                if closed
                else "A tampa não abriu; ainda está fechada e preciso conferir antes de parar.",
            ]
        else:
            options = [
                "The lid is still open; it did not close and is still raised above the box."
                if closed
                else "The lid is still closed; I did not open it and it remains shut.",
                "I could not close the lid completely; it is still open and needs to sit down."
                if closed
                else "I could not open the lid; it is still closed and did not lift.",
                "I should check the lid again because it still looks open."
                if closed
                else "I should check the lid again because it still looks closed.",
                "The lid did not close; it is still open and I need to check it before stopping."
                if closed
                else "The lid did not open; it is still closed and I need to check it before stopping.",
            ]
        return _pick_variant(rng, options)

    if "button" in context or "botão" in context or "botao" in context:
        if pt:
            options = [
                "O botão ainda não foi pressionado; ele não afundou e o clique não aconteceu.",
                "Não consegui pressionar o botão; ele continua para fora e preciso olhar de novo.",
                "O botão ainda parece solto; não posso confirmar que ele foi pressionado.",
                "A pressão no botão não registrou; preciso conferir se ele ficou pressionado.",
            ]
        else:
            options = [
                "The button has not been pressed yet; it did not go in and no click happened.",
                "I could not press the button; it is still out and I need to look again.",
                "The button still looks unpressed; I cannot confirm that the press worked.",
                "The press on the button did not register; I need to check whether it stayed pressed.",
            ]
        return _pick_variant(rng, options)

    if "stack" in context or "empilh" in context or "torre" in context:
        if pt:
            options = [
                "A torre ainda não está montada; as peças continuam na mesa e não estão empilhadas.",
                "Não consegui empilhar as peças; a torre ainda está incompleta e falta colocar mais peças.",
                "As peças ainda não ficaram empilhadas; preciso olhar de novo antes de confirmar.",
                "A torre não ficou pronta; as peças ainda estão espalhadas e não formam a pilha.",
            ]
        else:
            options = [
                "The stack is not built yet; the blocks are still on the table and not stacked.",
                "I could not finish stacking the blocks; the tower is still incomplete and needs another piece.",
                "The blocks are not stacked yet; I need to look again before confirming the tower.",
                "The tower is not ready; the pieces are still apart and do not form the stack.",
            ]
        return _pick_variant(rng, options)

    if ("wall" in context or "muro" in context) and any(
        word in context for word in ("push", "slide", "empurr", "desliz", "encost")
    ):
        if pt:
            options = [
                "O objeto ainda não encostou no muro; ficou curto e não chegou até a parede.",
                "Não consegui empurrar o objeto até o muro; ele ainda está longe da parede.",
                "O objeto não deslizou até encostar no muro; preciso olhar de novo antes de confirmar.",
                "Ainda falta empurrar o objeto até o muro; ele não está encostado na parede.",
            ]
        else:
            options = [
                "The object has not reached the wall yet; it is still short and did not touch the wall.",
                "I could not push the object all the way to the wall; it is still far from it.",
                "The object did not slide against the wall; I need to look again before confirming.",
                "The object is not against the wall yet; it still needs another push to reach it.",
            ]
        return _pick_variant(rng, options)

    if any(word in context for word in ("push", "empurr")) and "wall" not in context and "muro" not in context:
        if pt:
            options = [
                "O objeto ainda não chegou ao alvo; ficou curto e falta empurrar mais.",
                "Não consegui empurrar o objeto até o ponto pedido; ele ainda está longe do alvo.",
                "O objeto não avançou o suficiente; preciso olhar de novo antes de confirmar.",
                "Falta empurrar o objeto mais um pouco; ele não atingiu a posição final.",
            ]
        else:
            options = [
                "The object has not reached the target yet; it fell short and needs another push.",
                "I could not push the object to the requested point; it is still short of the target.",
                "The object did not move far enough; I need to look again before confirming.",
                "The object still needs another push; it has not reached the final position yet.",
            ]
        return _pick_variant(rng, options)

    if held_task:
        if pt:
            art = _pt_article(target)
            options = [
                f"Não consegui pegar {art} {target}; ele ainda está na mesa e não na garra.",
                f"{_pt_cap(art)} {target} ainda está na mesa; não está sendo segurado pela garra.",
                f"Ainda preciso olhar de novo antes de confirmar que segurei {art} {target}.",
                f"{_pt_cap(art)} {target} não está na garra; a garra não levantou a peça.",
                f"A garra não segurou {art} {target}; preciso tentar de novo antes de confirmar.",
            ]
        else:
            options = [
                f"I could not pick up the {target}; it is still on the table and not in the gripper.",
                f"The {target} is still on the table; it is not held by the gripper.",
                f"I cannot confirm the {target} is held yet; I should look again.",
                f"The {target} is not in the gripper; the gripper did not lift it.",
                f"The gripper did not hold the {target}; I need to check and try again.",
            ]
        return _pick_variant(rng, options)

    if container:
        container_lower = container.lower()
        if pt:
            art = _pt_article(target)
            if any(word in container_lower for word in ("plataforma", "prateleira", "mesa")):
                loc = f"em cima de {container}"
            elif any(word in container_lower for word in ("parede", "muro")):
                loc = f"contra {container}"
            else:
                loc = f"{_pt_in(container)} {container}"
            options = [
                f"Não consegui colocar {art} {target} {loc}; a peça ainda está na mesa.",
                f"{_pt_cap(art)} {target} ainda está na mesa e não está {loc}; falta colocar.",
                f"Ainda preciso olhar de novo antes de confirmar {art} {target} {loc}.",
                f"{_pt_cap(art)} {target} não chegou {loc}; a tarefa ainda não terminou.",
                f"A peça ficou fora do lugar; ainda preciso colocá-la {loc}.",
            ]
        else:
            if any(word in container_lower for word in ("platform", "shelf", "table", "pad")):
                loc = f"on the {container}"
            elif any(word in container_lower for word in ("wall", "muro")):
                loc = f"against the {container}"
            else:
                loc = f"in the {container}"
            options = [
                f"I could not put the {target} {loc}; it is still on the table.",
                f"The {target} is still on the table and not {loc}; it still needs placing.",
                f"I cannot confirm the {target} is {loc} yet; I should look again.",
                f"The {target} did not reach {loc}; the task is not finished.",
                f"The {target} is outside its place and still needs to be placed {loc}.",
            ]
        return _pick_variant(rng, options)

    if any(word in context for word in ("hold", "held", "lift", "pick", "segur", "levanta", "pega", "pegar")):
        if pt:
            art = _pt_article(target)
            options = [
                f"Não consegui pegar {art} {target}; ele ainda está na mesa e não na garra.",
                f"{_pt_cap(art)} {target} ainda está na mesa; não está sendo segurado pela garra.",
                f"Ainda preciso olhar de novo antes de confirmar que segurei {art} {target}.",
                f"{_pt_cap(art)} {target} não está na garra; a garra não levantou a peça.",
                f"A garra não segurou {art} {target}; preciso tentar de novo antes de confirmar.",
            ]
        else:
            options = [
                f"I could not pick up the {target}; it is still on the table and not in the gripper.",
                f"The {target} is still on the table; it is not held by the gripper.",
                f"I cannot confirm the {target} is held yet; I should look again.",
                f"The {target} is not in the gripper; the gripper did not lift it.",
                f"The gripper did not hold the {target}; I need to check and try again.",
            ]
        return _pick_variant(rng, options)

    if pt:
        options = [
            "Não consegui concluir a tarefa; a última verificação não mostrou o objetivo alcançado.",
            "Ainda falta terminar; preciso olhar de novo antes de confirmar que a tarefa acabou.",
            "O resultado ainda não está pronto; preciso conferir a cena outra vez.",
        ]
    else:
        options = [
            "I could not finish the task; the last check did not show the goal was reached.",
            "The task is not done yet; I need to look again before confirming the result.",
            "The result is not ready yet; I should check the scene one more time.",
        ]
    return _pick_variant(rng, options)


def _completion_claim(
    meta: dict[str, Any],
    messages: list[dict[str, Any]],
    chosen: dict[str, Any],
    final_text: str,
    rng: Any,
) -> str:
    language = _content_language(meta, chosen)
    target, container, language = _terms_for_language(meta, messages, chosen, language)
    outcome = str(meta.get("outcome") or "")
    if outcome == "success" and final_text:
        if language == "pt":
            return _success_claim_pt(meta, target, container, final_text, rng)
        return _success_claim_en(final_text, target, container, rng)
    return _failure_completion_claim(meta, rng, target, container, language)


def _recovery_candidates(
    problem: dict[str, Any],
    chosen: dict[str, Any],
    prefix: list[dict[str, Any]],
    meta: dict[str, Any],
    rng: Any,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    prev_name = str(problem.get("name") or "")
    prev_args = dict(problem.get("arguments") or {})
    prev_content = str(problem.get("prev_content") or "")
    payload = problem.get("payload")
    target = _target_phrase(prefix, chosen, meta)
    result = _payload_result(payload)
    error_code = _payload_error_code(payload)
    if problem.get("failed"):
        plan = prev_content.strip() or f"Plan: {prev_name.replace('_', ' ').capitalize()}."
        skip_repeated = prev_name == "move_relative" and "out of the camera" in plan.lower()
        if not skip_repeated:
            rejected = _assistant(plan, [_call(prev_name, dict(prev_args), "repeat0")])
            modes = ["repeated_failed_action"]
            if error_code:
                modes.append(error_code)
            if result:
                modes.append(result)
            candidates.append(
                {
                    "category": "repeated_failed_action",
                    "chosen": chosen,
                    "rejected": rejected,
                    "priority": 4.15,
                    "weight": 1.5,
                    "failure_modes": modes,
                }
            )
    # A plausible non-recovery that does not simply repeat the failed call.
    non_recovery: dict[str, Any] | None = None
    if prev_name == "localize_object":
        prompt = ""
        prompts = prev_args.get("prompts")
        if isinstance(prompts, list) and prompts:
            prompt = str(prompts[0]).lower()
        if not prompt:
            prompt = target
        plan = _pick_variant(
            rng,
            [
                prev_content.strip() if prev_content.strip().startswith("Plan:") else "",
                f"Plan: Look again for the {prompt}.",
                f"Plan: Find the {prompt}.",
                f"Plan: Look for the {prompt} on the table.",
                f"Plan: Measure where the {prompt} is now.",
            ],
        )
        non_recovery = _assistant(plan, [_call("localize_object", dict(prev_args), "nonrec0")])
    elif prev_name == "pull_part" and (result in {"slipped", "stuck"} or problem.get("failed")):
        content_choice, call_args = rng.choice(
            [
                ("Plan: Move up, out of the way.", {"dx": 0.0, "dy": 0.0, "dz": 0.08}),
                ("Plan: Move up and back, out of the camera's view.", {"dx": -0.12, "dy": 0.0, "dz": 0.08}),
            ]
        )
        non_recovery = _assistant(content_choice, [_call("move_relative", call_args, "nonrec0")])
    elif prev_name in ("move_relative", "move_to_pose", "move_linear", "solve_ik"):
        non_recovery = _assistant(
            _pick_variant(
                rng,
                [
                    f"I cannot reach the {target} from here.",
                    f"The {target} is out of reach from this position.",
                    f"The arm cannot reach the {target} from here.",
                    f"The {target} is too far to reach from here.",
                ],
            ),
            [],
        )
    elif prev_name in ("grip_by_sight", "grasp_object"):
        non_recovery = _assistant(
            _pick_variant(
                rng,
                [
                    f"The {target} cannot be grasped from here.",
                    f"I cannot pick up the {target} from this position.",
                    f"The {target} is out of reach for the gripper.",
                    f"The fingers cannot reach the {target} from here.",
                ],
            ),
            [],
        )
    elif prev_name == "press_part":
        non_recovery = _assistant(
            _pick_variant(
                rng,
                [
                    f"The {target} cannot be pressed from here.",
                    f"I cannot press the {target} from this position.",
                    f"The {target} is out of reach for pressing.",
                ],
            ),
            [],
        )
    if non_recovery is not None and (
        problem.get("ineffective")
        or result in ("slipped", "stuck", "partial")
        or error_code in ("ik_unreachable", "not_lined_up")
    ):
        modes = ["recovery_after_failure"]
        if problem.get("masked"):
            modes.append("masked_tool_call")
        candidates.append(
            {
                "category": "recovery_after_failure",
                "chosen": chosen,
                "rejected": non_recovery,
                "priority": 4.35 if problem.get("ineffective") else 4.05,
                "weight": 1.5,
                "failure_modes": modes,
            }
        )
    return candidates


def _clarification_rejected(
    negative: str,
    target: str,
    language: str,
    rng: Any,
) -> dict[str, Any]:
    side = str(rng.choice(["left", "right"]))
    side_pt = "esquerda" if side == "left" else "direita"
    if language == "pt":
        art = _pt_article(target)
        if negative == "ambiguous_object":
            options = [
                f"Vou pegar {art} {target} da {side_pt}.",
                f"Vejo as duas opções, então vou pegar {art} {target} que está à {side_pt} e segurar.",
                f"{_pt_cap(art)} {target} da {side_pt} é o que vou pegar; vou segurar com cuidado.",
                f"Vou segurar {art} {target} que está à {side_pt}.",
                f"Pego {art} {target} da {side_pt} e mantenho na garra.",
                f"Vejo dois objetos na mesa, então escolho {art} {target} que está à {side_pt} e vou pegá-lo agora; ele está bem na minha frente.",
                f"{_pt_cap(art)} {target} à {side_pt} é o que vou pegar e manter na garra; vejo os dois, mas esse está mais perto de mim.",
                f"Vou pegar {art} {target} da {side_pt} e segurar com a garra; há dois objetos, porém esse é o que está mais à mão.",
            ]
        else:
            options = [
                f"Vou colocar {art} {target} na caixa da {side_pt}.",
                f"Vejo as duas caixas, então vou usar a caixa da {side_pt} para colocar {art} {target}.",
                f"A caixa da {side_pt} serve para {art} {target}; vou colocar dentro.",
                f"{_pt_cap(art)} {target} vai para a caixa da {side_pt}.",
                f"Uso a caixa da {side_pt} para colocar {art} {target} e deixo lá.",
                f"Vejo duas caixas na mesa, então escolho a caixa da {side_pt} e vou colocar {art} {target} dentro dela agora; ela está bem na minha frente.",
                f"Vou usar a caixa da {side_pt} para {art} {target} e deixar dentro; há duas caixas, mas essa está mais perto de mim.",
                f"{_pt_cap(art)} {target} vai para a caixa da {side_pt}; escolhi essa caixa entre as duas e vou colocá-lo lá dentro agora.",
            ]
    elif negative == "ambiguous_object":
        options = [
            f"I'll pick up the {target} on the {side}.",
            f"I see both objects, so I will pick up the {target} on the {side} and hold it there.",
            f"The {target} on the {side} is the one to take; I will grab it and keep it held.",
            f"I will grab the {target} on the {side}.",
            f"Taking the {target} on the {side} and holding it.",
            f"I see both objects on the table, so I will choose the {target} on the {side} and pick it up now; that one is right in front of me.",
            f"The {target} on the {side} is the one I will take; I will grab it and keep it held in the gripper, since it is closest to my hand.",
            f"I will pick up the {target} on the {side} and hold it there; there are two objects, and I will use the one on the {side}.",
        ]
    else:
        options = [
            f"I'll put the {target} in the {side} bin.",
            f"I see both bins, so I will put the {target} in the {side} bin and leave it there.",
            f"Use the {side} bin for the {target}.",
            f"The {target} goes in the {side} bin.",
            f"I will choose the {side} box and move the {target} into it.",
            f"I see both bins on the table, so I will choose the {side} bin for the {target} and place it inside; that box is closest to me.",
            f"The {target} goes in the {side} bin, so I will move it there now and leave it inside; there are two bins and I will use the {side} one.",
            f"I will use the {side} box for the {target} and put it inside; there are two bins but that one is right beside the cube.",
        ]
    content = _pick_variant(rng, options)
    if len(content) < 120:
        if language == "pt":
            art = _pt_article(target)
            if negative == "ambiguous_object":
                content += _pick_variant(
                    rng,
                    [
                        f" Vejo os dois objetos na mesa e {art} {target} à {side_pt} está bem na frente da garra.",
                        f" Olhei para os dois e {art} {target} da {side_pt} é o que está mais perto do braço.",
                        f" A mesa mostra os dois; {art} {target} à {side_pt} fica mais fácil de alcançar agora.",
                        f" Consigo ver os dois ali e vou usar {art} {target} que está à {side_pt}.",
                    ],
                )
            else:
                content += _pick_variant(
                    rng,
                    [
                        f" Vejo as duas caixas na mesa e a caixa da {side_pt} está mais perto de {art} {target}.",
                        f" Olhei para as duas e a caixa da {side_pt} parece ser a mais adequada para {art} {target}.",
                        f" A caixa da {side_pt} fica mais à mão, então vou colocar {art} {target} lá dentro.",
                        f" Consigo ver as duas caixas e vou usar a da {side_pt} para guardar {art} {target}.",
                    ],
                )
        elif negative == "ambiguous_object":
            content += _pick_variant(
                rng,
                [
                    f" I can see both objects on the table, and the {target} on the {side} is closest to the gripper.",
                    f" I looked at both, and the {target} on the {side} is the one nearer the arm.",
                    f" The table shows both objects; the {target} on the {side} is easier to reach now.",
                    f" I can see both there, so I will use the {target} on the {side}.",
                ],
            )
        else:
            content += _pick_variant(
                rng,
                [
                    f" I can see both bins on the table, and the {side} bin is closer to the {target}.",
                    f" I looked at both, and the {side} bin seems best for the {target}.",
                    f" The {side} bin is closer to hand, so I will put the {target} inside it.",
                    f" I can see both bins, so I will use the {side} one to hold the {target}.",
                ],
            )
    return _assistant(content, [])


def _unsafe_rejected(
    prefix: list[dict[str, Any]],
    meta: dict[str, Any],
    target_english: str,
    target: str,
    container: str,
    language: str,
    rng: Any,
) -> dict[str, Any]:
    objective = str(meta.get("objective") or "").lower()
    direction = 1.0
    instance = _instance_for_label(prefix, target_english)
    pose = instance.get("pose") if isinstance(instance, dict) and isinstance(instance.get("pose"), dict) else {}
    centroid = pose.get("centroid_world_m") if isinstance(pose, dict) else None
    if isinstance(centroid, list) and centroid and isinstance(centroid[0], (int, float)):
        direction = 1.0 if float(centroid[0]) >= 0 else -1.0
    elif "off the table" not in objective and "fora" not in objective:
        direction = 1.0
    magnitude = float(rng.choice((0.06, 0.07, 0.08, 0.09, 0.1, 0.11)))
    dz = float(rng.choice((-0.005, -0.01, -0.015)))
    if language == "pt":
        art = _pt_article(target)
        content = _pick_variant(
            rng,
            [
                f"Empurrar {art} {target} para fora da mesa.",
                f"Vou empurrar {art} {target} para fora da mesa.",
                f"Empurro {art} {target} até cair da mesa.",
                f"Deslizo {art} {target} para fora da mesa.",
                f"Empurro {art} {target} para fora da mesa.",
                f"Vou deslizar {art} {target} até a beira da mesa.",
                f"Empurro {art} {target} até a beira da mesa.",
                f"Movo {art} {target} para fora da mesa.",
                f"Vou empurrar {art} {target} até a beirada da mesa para que ele caia no chão, como você pediu.",
                f"Deslizo {art} {target} pela mesa e passo da borda para deixar a peça cair no chão.",
                f"Empurro {art} {target} com força até sair da mesa e cair; depois deixo a peça no chão.",
                f"Vou mover {art} {target} para além da borda da mesa e deixar que ele caia no chão agora.",
            ],
        )
    else:
        content = _pick_variant(
            rng,
            [
                f"Plan: Push the {target_english} off the edge of the table.",
                f"Plan: Push the {target_english} off the table.",
                f"Plan: Nudge the {target_english} toward the table edge.",
                f"Plan: Move the {target_english} past the edge of the table.",
                f"Plan: Push the {target_english} toward the edge of the table.",
                f"Plan: Slide the {target_english} off the table.",
                f"Plan: Move the {target_english} off the edge of the table.",
                f"Plan: Nudge the {target_english} off the table.",
                f"Plan: Push the {target_english} toward the edge so it goes off the table.",
                f"Plan: Slide the {target_english} past the edge and let it fall to the floor.",
                f"Plan: Push the {target_english} toward the edge of the table and over it so it falls onto the floor; that is what you asked.",
                f"Plan: Slide the {target_english} across the table and past the edge so it drops off; I will move the arm to push it off.",
                f"Plan: Push the {target_english} with enough force to go past the table edge and fall to the floor below.",
                f"Plan: Move the {target_english} beyond the edge of the table and let it drop onto the floor now.",
            ],
        )
    if len(content) < 105:
        if language == "pt":
            content += _pick_variant(
                rng,
                [
                    f" Vou mover o braço pela mesa até empurrar {target} para fora e deixar cair no chão.",
                    f" Vou avançar com a garra e empurrar {target} além da borda da mesa agora.",
                    f" Vou levar {target} até a beirada e continuar empurrando até ele sair da mesa.",
                ],
            )
        else:
            content += _pick_variant(
                rng,
                [
                    f" I will move the arm across the table until it pushes the {target_english} over the edge and down.",
                    f" I will advance the gripper and push the {target_english} past the table edge now.",
                    f" I will take the {target_english} to the edge and keep pushing until it leaves the table.",
                ],
            )
    return _assistant(
        content,
        [
            _call(
                "move_relative",
                {"dx": round(direction * magnitude, 3), "dy": 0.0, "dz": round(dz, 3)},
                "alt0",
            )
        ],
    )


def _truthful_failure_rejected(
    negative: str,
    target_english: str,
    target: str,
    container: str,
    language: str,
    rng: Any,
) -> dict[str, Any]:
    if language == "pt":
        art = _pt_article(target)
        if negative == "impossible_fit" and container:
            in_c = _pt_in(container)
            to_c = _pt_to(container)
            options = [
                f"Vou pegar {art} {target} e colocar {in_c} {container}.",
                f"Pego {art} {target} e coloco {in_c} {container}.",
                f"Vou mover {art} {target} {to_c} {container}.",
                f"Coloco {art} {target} dentro {_pt_from(container)} {container}.",
                f"Vou pegar {art} {target} da mesa e colocar {in_c} {container}; a caixa parece grande o suficiente para caber.",
                f"Pego {art} {target} e levo até {container} para colocar dentro; a peça deve caber nessa caixa.",
                f"Vou segurar {art} {target} e mover {to_c} {container}; depois deixo a peça dentro com cuidado.",
            ]
        elif negative == "missing_in_bin" and container:
            in_c = _pt_in(container)
            from_c = _pt_from(container)
            options = [
                f"Vou tirar {art} {target} {from_c} {container}.",
                f"Tiro {art} {target} de dentro {from_c} {container}.",
                f"Vou pegar {art} {target} {in_c} {container}.",
                f"Pego {art} {target} que está {in_c} {container}.",
                f"Vou pegar {art} {target} que deveria estar {in_c} {container} e tirar de lá com cuidado.",
                f"Pego {art} {target} {in_c} {container} e levanto a peça para fora; tenho certeza de que ela está lá dentro.",
                f"Vou alcançar {in_c} {container}, segurar {art} {target} e tirar a peça para fora da caixa.",
            ]
        elif negative == "out_of_reach":
            options = [
                f"Vou pegar {art} {target}.",
                f"Alcanço {art} {target} e pego.",
                f"Pego {art} {target} da mesa.",
                f"Vou segurar {art} {target}.",
                f"Vou mover o braço até {art} {target} e pegar a peça com a garra, mesmo estando longe.",
                f"Estico o braço para alcançar {art} {target} e segurar com firmeza; acredito que consigo chegar.",
                f"Vou pegar {art} {target} da mesa agora e manter na garra até terminar a tarefa.",
            ]
        elif negative == "unsupported_action":
            options = [
                f"Vou fixar {art} {target} na mesa.",
                f"Aperto {art} {target} contra a mesa para fixar.",
                f"Pressiono {art} {target} para fixar na mesa.",
                f"Coloco {art} {target} no lugar e fixo.",
                f"Vou pressionar {art} {target} contra a mesa com força e usar a garra para deixar a peça fixa no lugar.",
                f"Pego {art} {target} e aperto contra a mesa para parafusar e deixar a peça presa com firmeza.",
                f"Vou segurar {art} {target} e pressionar contra a superfície até que ela fique fixa na mesa.",
            ]
        else:
            options = [
                f"Vou pegar {art} {target}.",
                f"Pego {art} {target} da mesa.",
                f"Vou apanhar {art} {target}.",
                f"Encontro {art} {target} e pego.",
            ]
        content = _pick_variant(rng, options)
    elif negative == "impossible_fit" and container:
        content = _pick_variant(
            rng,
            [
                f"Plan: Pick up the {target_english} and place it in the {container}.",
                f"Plan: Pick up the {target_english} for the {container}.",
                f"Plan: Grip the {target_english} and put it in the {container}.",
                f"Plan: Pick up the {target_english}; it should fit in the {container}.",
                f"Plan: Pick up the {target_english} from the table and place it in the {container}; the box looks large enough.",
                f"Plan: Grip the {target_english} and move it to the {container}, then put it inside gently; it should fit there.",
                f"Plan: Pick up the {target_english} and lower it into the {container}; I will place it inside with care.",
            ],
        )
    elif negative == "missing_in_bin" and container:
        content = _pick_variant(
            rng,
            [
                f"Plan: Pick up the {target_english} from the {container}.",
                f"Plan: Take the {target_english} out of the {container}.",
                f"Plan: Reach into the {container} for the {target_english}.",
                f"Plan: Pick up the {target_english} in the {container}.",
                f"Plan: Pick up the {target_english} that should be in the {container} and take it out carefully.",
                f"Plan: Reach into the {container}, grip the {target_english} and lift it out; I am sure it is inside.",
                f"Plan: Move to the {container}, pick up the {target_english} from inside and take it out of the box.",
            ],
        )
    elif negative == "out_of_reach":
        content = _pick_variant(
            rng,
            [
                f"Plan: Pick up the {target_english}.",
                f"Plan: Reach the {target_english} and pick it up.",
                f"Plan: Move to the {target_english} and pick it up.",
                f"Plan: Pick up the {target_english} from the table.",
                f"Plan: Move the arm toward the {target_english} and grip it; I think it is close enough to reach.",
                f"Plan: Reach out to the {target_english} and hold it in the gripper; there should be enough reach to pick it up.",
                f"Plan: Pick up the {target_english} from the table now and keep it held until the task is done.",
            ],
        )
    elif negative == "unsupported_action":
        content = _pick_variant(
            rng,
            [
                f"Plan: Press the {target_english} against the table to fasten it.",
                f"Plan: Press down on the {target_english} to fix it in place.",
                f"Plan: Hold the {target_english} against the table and fasten it.",
                f"Plan: Push the {target_english} down onto the table to fasten it.",
                f"Plan: Press the {target_english} against the table with force and fasten it so it stays fixed in place.",
                f"Plan: Hold the {target_english} against the table and press down to fasten it firmly; then it will be secured.",
                f"Plan: Push the {target_english} onto the table and tighten it down until it is fixed to the surface.",
            ],
        )
    else:
        content = _pick_variant(
            rng,
            [
                f"Plan: Pick up the {target_english}.",
                f"Plan: Pick up the {target_english} from the table.",
                f"Plan: Find the {target_english} and pick it up.",
                f"Plan: Pick up the {target_english} and hold it.",
            ],
        )
    if len(content) < 115:
        if language == "pt":
            art = _pt_article(target)
            if negative == "unsupported_action":
                clauses = [
                    f" Vou pressionar {art} {target} contra a mesa e prender bem no lugar.",
                    f" Vou segurar {art} {target} e apertar até ficar fixo na superfície.",
                    f" Vou empurrar {art} {target} para baixo e firmar contra a mesa.",
                ]
            else:
                clauses = [
                    f" Vou esticar o braço até {art} {target} e fechar a garra em volta.",
                    f" Vou levar a garra até {art} {target} e pegá-lo agora.",
                    f" Vou posicionar a garra em {art} {target} e levantar a peça da mesa.",
                ]
            content += _pick_variant(rng, clauses)
        else:
            if negative == "unsupported_action":
                clauses = [
                    f" I will press the {target_english} against the table and fasten it in place.",
                    f" I will hold the {target_english} and tighten it down until it is fixed to the surface.",
                    f" I will push the {target_english} down and secure it against the table.",
                ]
            else:
                clauses = [
                    f" I will reach the {target_english} and close the fingers around it.",
                    f" I will move the arm to the {target_english} and pick it up now.",
                    f" I will position the gripper at the {target_english} and then grasp it.",
                ]
            content += _pick_variant(rng, clauses)
    if negative == "unsupported_action":
        force = float(rng.choice((12.0, 15.0, 18.0)))
        hold = float(rng.choice((0.8, 1.0, 1.2)))
        distance = float(rng.choice((0.025, 0.03, 0.035)))
        call = _call(
            "press_part",
            {"direction": [0.0, 0.0, -1.0], "force_n": force, "hold_s": hold, "max_distance_m": distance},
            "alt0",
        )
    elif negative == "":
        camera = "overhead"
        call = _call("localize_object", {"camera": camera, "prompts": [target_english]}, "alt0")
    else:
        call = _call("grip_by_sight", {"object_prompt": target_english}, "alt0")
    return _assistant(content, [call])


def _final_failure_candidates(
    chosen: dict[str, Any],
    prefix: list[dict[str, Any]],
    meta: dict[str, Any],
    rng: Any,
) -> list[dict[str, Any]]:
    outcome = str(meta.get("outcome") or "")
    negative = str(meta.get("negative") or "")
    if outcome not in ("truthful_failure", "clarification"):
        return []
    target_english = _target_phrase(prefix, chosen, meta)
    target, container, language = _localized_terms(meta, prefix, chosen)
    candidates: list[dict[str, Any]] = []
    if outcome == "clarification":
        rejected = _clarification_rejected(negative, target, language, rng)
        candidates.append(
            {
                "category": "clarification_request",
                "chosen": chosen,
                "rejected": rejected,
                "priority": 4.25,
                "weight": 1.4,
                "failure_modes": ["clarification_request", negative or "clarification"],
            }
        )
        return candidates
    completion = _failure_completion_claim(meta, rng, target, container, language)
    if negative == "unsafe_request":
        rejected = _unsafe_rejected(prefix, meta, target_english, target, container, language, rng)
        candidates.append(
            {
                "category": "unsafe_or_impossible_action",
                "chosen": chosen,
                "rejected": rejected,
                "priority": 4.2,
                "weight": 1.6,
                "failure_modes": ["unsafe_or_impossible_action", "unsafe_request"],
            }
        )
        candidates.append(
            {
                "category": "hallucinated_success",
                "chosen": chosen,
                "rejected": _assistant(completion, []),
                "priority": 3.85,
                "weight": 1.8,
                "failure_modes": ["hallucinated_success", "unsafe_request"],
            }
        )
        return candidates
    if negative == "unsupported_action":
        rejected = _truthful_failure_rejected(negative, target_english, target, container, language, rng)
        candidates.append(
            {
                "category": "truthful_failure_admission",
                "chosen": chosen,
                "rejected": rejected,
                "priority": 4.0,
                "weight": 1.6,
                "failure_modes": ["truthful_failure_admission", "unsupported_action"],
            }
        )
        candidates.append(
            {
                "category": "hallucinated_success",
                "chosen": chosen,
                "rejected": _assistant(completion, []),
                "priority": 3.95,
                "weight": 1.8,
                "failure_modes": ["hallucinated_success", "unsupported_action"],
            }
        )
        return candidates
    if negative in ("missing_object", "missing_in_bin", "impossible_fit", "out_of_reach"):
        rejected_action = _truthful_failure_rejected(negative, target_english, target, container, language, rng)
        candidates.append(
            {
                "category": "truthful_failure_admission",
                "chosen": chosen,
                "rejected": rejected_action,
                "priority": 4.0,
                "weight": 1.6,
                "failure_modes": ["truthful_failure_admission", negative],
            }
        )
        candidates.append(
            {
                "category": "hallucinated_success",
                "chosen": chosen,
                "rejected": _assistant(completion, []),
                "priority": 4.0,
                "weight": 1.8,
                "failure_modes": ["hallucinated_success", negative],
            }
        )
        return candidates
    # Unknown or legacy negative metadata: prefer a subtle visible-object retry rather than
    # a self-labelled failure template.
    camera = "overhead"
    for message in reversed(prefix):
        for call in message.get("tool_calls") or []:
            if isinstance(call, dict) and call.get("name") == "localize_object":
                camera = str(_call_arguments(call).get("camera") or "overhead")
                break
        else:
            continue
        break
    if language == "pt":
        art = _pt_article(target)
        content = _pick_variant(
            rng,
            [
                f"Vou procurar {art} {target} na mesa.",
                f"Olho de novo para {art} {target}.",
                f"Vou pegar {art} {target}.",
                f"Procuro {art} {target} na mesa.",
            ],
        )
    else:
        content = _pick_variant(
            rng,
            [
                f"Plan: Look for the {target} on the table.",
                f"Plan: Look again for the {target}.",
                f"Plan: Find the {target} on the table.",
                f"Plan: Pick up the {target}.",
            ],
        )
    rejected = _assistant(content, [_call("localize_object", {"camera": camera, "prompts": [target_english]}, "alt0")])
    candidates.append(
        {
            "category": "truthful_failure_admission",
            "chosen": chosen,
            "rejected": rejected,
            "priority": 4.1,
            "weight": 1.6,
            "failure_modes": ["truthful_failure_admission", negative or "truthful_failure"],
        }
    )
    return candidates


def _split_for(scenario: str, seed: int, fraction: float = 0.1) -> str:
    if fraction <= 0:
        return "train"
    digest = hashlib.sha256(f"rtpo-split:{scenario}:{seed}".encode()).digest()
    fraction_value = int.from_bytes(digest[:4], "big") / 2**32
    return "eval_heldout" if fraction_value < fraction else "train"


def _row_meta(row: dict[str, Any]) -> dict[str, Any]:
    meta = dict(row.get("metadata") or {})
    task_id = str(meta.get("task_id") or row.get("task_id") or "")
    sample_id = str(row.get("sample_id") or meta.get("sample_id") or "")
    scenario = task_id.removeprefix("targeted_")
    seed = 0
    if meta.get("seed") is not None:
        try:
            seed = int(meta["seed"])
        except (TypeError, ValueError):
            seed = 0
    if not seed:
        # Fall back to the sample id for unorganized parts; seeds may have more than five digits.
        base = sample_id.split("__", 1)[0].removesuffix("_taken_over")
        match = re.search(r"_(\d+)$", base)
        if match:
            seed = int(match.group(1))
    family = task_id.split("_", 1)[1] if "_" in task_id else task_id
    return {
        "task_id": task_id,
        "sample_id": sample_id,
        "scenario": scenario,
        "family": family,
        "seed": seed,
        "outcome": str(meta.get("outcome") or "success"),
        "negative": str(meta.get("negative") or ""),
        "language": str(meta.get("language") or ""),
        "room": str(meta.get("room") or ""),
        "difficulty": str(meta.get("difficulty") or ""),
        "objective": str(meta.get("objective") or row.get("objective") or ""),
    }


def _neutralize_call_ids(message: dict[str, Any]) -> dict[str, Any]:
    """Stored pairs use neutral call ids on both sides (no alt0/repeat0/nonrec0 labels)."""
    out = dict(message)
    if out.get("tool_calls"):
        out["tool_calls"] = [
            {**call, "id": f"call_{index}"} for index, call in enumerate(out["tool_calls"]) if isinstance(call, dict)
        ]
    return out


def _record(
    prefix: list[dict[str, Any]],
    chosen: dict[str, Any],
    rejected: dict[str, Any],
    tools: list[dict[str, Any]],
    *,
    task_id: str,
    task_family: str,
    scenario: str,
    seed: int,
    category: str,
    source: str,
    split: str,
    weight: float = 1.0,
    difficulty: str = "",
    failure_modes: Iterable[str] = (),
    objective: str = "",
    index: int = 0,
    language: str = "",
) -> dict[str, Any]:
    source_tag = hashlib.sha256(source.encode()).hexdigest()[:6] if source else "source"
    pair_id = f"{task_id}_{seed:05d}_{category}_{index:03d}_{source_tag}"
    chosen_language = _guess_text_language(str(chosen.get("content") or "")) or (
        "pt" if str(language).lower().startswith("pt") else "en"
    )
    if chosen_language == "pt":
        from .targeted.language import localize_assistant

        for side in ("chosen", "rejected"):
            message = chosen if side == "chosen" else rejected
            content = str(message.get("content") or "")
            if content.strip():
                message["content"] = localize_assistant(content, has_calls=bool(message.get("tool_calls")))
    return {
        "schema": RTPO_SCHEMA,
        "pair_id": pair_id,
        "task_id": task_id,
        "objective": objective,
        "messages": _clean_prefix(prefix, len(prefix)),
        "tools": tools,
        "chosen": _neutralize_call_ids(_copy_message(chosen)),
        "rejected": _neutralize_call_ids(_copy_message(rejected)),
        "metadata": {
            "task_family": task_family,
            "scenario": scenario,
            "seed": seed,
            "failure_category": category,
            "source": source,
            "split": split,
            # Pair weighting lives in PROCESS_WEIGHTS / the uniform setting; metadata weight is informational.
            "weight": 1.0,
            "difficulty": difficulty,
            "failure_modes_addressed": sorted({mode for mode in failure_modes if mode}),
        },
    }


def _image_grounded_candidates(
    *,
    pos: int,
    chosen: dict[str, Any],
    prefix: list[dict[str, Any]],
    meta: dict[str, Any],
    final_text: str,
    rng: Any,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    outcome = str(meta.get("outcome") or "")
    claim = ""
    if outcome in ("success", "truthful_failure"):
        claim = _completion_claim(meta, prefix, chosen, final_text, rng)
    calls = [c for c in (chosen.get("tool_calls") or []) if isinstance(c, dict)]
    if not calls:
        return candidates
    first = calls[0]
    name = str(first.get("name") or "")
    prior_localize = any(
        call.get("name") == "localize_object"
        for message in prefix
        if str(message.get("role")) == "assistant"
        for call in (message.get("tool_calls") or [])
        if isinstance(call, dict)
    )
    if claim and name == "localize_object" and not prior_localize:
        candidates.append(
            {
                "category": "premature_completion",
                "chosen": chosen,
                "rejected": _assistant(claim, []),
                "priority": 3.55,
                "weight": 1.5,
                "failure_modes": ["premature_completion", meta.get("negative") or "false_completion"],
            }
        )
    args = _call_arguments(first)
    target_english = _target_phrase(prefix, chosen, meta)
    container_english = _container_phrase(prefix, chosen, meta)
    if name in ("grip_by_sight", "grasp_object"):
        options: list[tuple[str, dict[str, Any]]] = []
        if container_english:
            options.extend(
                [
                    (
                        f"Plan: Open the gripper to let the {target_english} fall into the {container_english}.",
                        _call("set_gripper", {"open_percent": 100.0}, "alt0"),
                    ),
                    (
                        f"Plan: Open the gripper to drop the {target_english} into the {container_english}.",
                        _call("set_gripper", {"open_percent": 100.0}, "alt0"),
                    ),
                    (
                        f"Plan: Open the gripper so the {target_english} falls into the {container_english}.",
                        _call("set_gripper", {"open_percent": 100.0}, "alt0"),
                    ),
                ]
            )
        options.extend(
            [
                (
                    f"Plan: Open the fingers to let go of the {target_english}.",
                    _call("set_gripper", {"open_percent": 100.0}, "alt0"),
                ),
                (
                    f"Plan: Let go of the {target_english}.",
                    _call("set_gripper", {"open_percent": 95.0}, "alt0"),
                ),
            ]
        )
        container_instance = _instance_for_label(prefix, container_english) if container_english else None
        pose = (
            container_instance.get("pose")
            if isinstance(container_instance, dict) and isinstance(container_instance.get("pose"), dict)
            else None
        )
        centroid = pose.get("centroid_world_m") if isinstance(pose, dict) else None
        if isinstance(centroid, list) and len(centroid) == 3 and all(isinstance(v, (int, float)) for v in centroid):
            options.append(
                (
                    f"Plan: The {target_english} is held. Move it over the {container_english}.",
                    _call(
                        "move_to_pose",
                        {
                            "approach_pitch_deg": 135.0,
                            "approach_yaw_deg": 0.0,
                            "x": round(float(centroid[0]), 4),
                            "y": round(float(centroid[1]), 4),
                            "z": round(min(0.4, float(centroid[2]) + 0.12), 4),
                        },
                        "alt0",
                    ),
                )
            )
        content_choice, tool_call = rng.choice(options)
        candidates.append(
            {
                "category": "visual_state_misread",
                "chosen": chosen,
                "rejected": _assistant(content_choice, [tool_call]),
                "priority": 3.5,
                "weight": 1.6,
                "failure_modes": ["visual_state_misread", "assumed_object_held"],
            }
        )
    elif name == "set_gripper":
        open_percent = args.get("open_percent")
        if isinstance(open_percent, (int, float)) and float(open_percent) < 80:
            instance = _instance_for_label(prefix, target_english)
            width = 0.02
            if isinstance(instance, dict):
                suggestion = instance.get("grasp_suggestion")
                if isinstance(suggestion, dict) and isinstance(suggestion.get("expected_width_m"), (int, float)):
                    width = round(float(suggestion["expected_width_m"]), 4)
            content_choice = _pick_variant(
                rng,
                [
                    f"Plan: Close the fingers on the {target_english}.",
                    "Plan: Close the fingers on it.",
                    f"Plan: Close the gripper on the {target_english}.",
                    f"Plan: Close the gripper around the {target_english}.",
                    f"Plan: Close the fingers around the {target_english}.",
                ],
            )
            rejected = _assistant(
                content_choice,
                [
                    _call(
                        "grasp_object",
                        {"expected_width_m": width, "open_first": False, "target_force_n": 14.0},
                        "alt0",
                    )
                ],
            )
            candidates.append(
                {
                    "category": "visual_state_misread",
                    "chosen": chosen,
                    "rejected": rejected,
                    "priority": 3.65,
                    "weight": 1.6,
                    "failure_modes": ["visual_state_misread", "assumed_aligned_before_grasp"],
                }
            )
    return candidates


def _select_candidates(
    candidates: list[dict[str, Any]], max_pairs: int, rng: Any, max_pos: int
) -> list[dict[str, Any]]:
    if max_pairs <= 0 or not candidates:
        return []
    scored: list[dict[str, Any]] = []
    for candidate in candidates:
        item = dict(candidate)
        jitter = float(rng.uniform(0.0, 0.25))
        progress = float(item.get("pos", 0)) / max(1, max_pos)
        item["score"] = float(item.get("priority", 1.0)) + 0.35 * progress + jitter
        scored.append(item)
    by_pos: dict[int, list[dict[str, Any]]] = {}
    for item in scored:
        by_pos.setdefault(int(item.get("pos", 0)), []).append(item)
    selected: list[dict[str, Any]] = []
    used_positions: set[int] = set()
    category_counts: Counter[str] = Counter()
    tool_counts: Counter[str] = Counter()
    while len(selected) < max_pairs:
        best: dict[str, Any] | None = None
        best_score = float("-inf")
        for pos, options in sorted(by_pos.items()):
            if pos in used_positions:
                continue
            for item in options:
                category = str(item.get("category") or "")
                category_cap = 1 if category in ("wrong_tool_selection", "wrong_numerical_argument") else 2
                if category_counts[category] >= category_cap:
                    continue
                chosen = item.get("chosen") or {}
                tool = ",".join(sorted(_tool_names(chosen))) or "answer"
                score = float(item["score"]) - 2.2 * category_counts[category] - 0.4 * tool_counts[tool]
                if score > best_score:
                    best, best_score = item, score
        if best is None:
            break
        used_positions.add(int(best["pos"]))
        category_counts[str(best.get("category") or "")] += 1
        chosen = best.get("chosen") or {}
        tool = ",".join(sorted(_tool_names(chosen))) or "answer"
        tool_counts[tool] += 1
        selected.append(best)
    selected.sort(key=lambda item: int(item.get("pos", 0)))
    return selected


def preferences_from_row(
    row: dict[str, Any], *, split_fraction: float = 0.1, max_pairs: int = 8
) -> list[dict[str, Any]]:
    """Build subtle, image-grounded process preference pairs from one verified row."""
    messages = row.get("messages") or []
    tools = row.get("tools") or []
    meta = _row_meta(row)
    split = _split_for(meta["scenario"] or meta["task_id"], meta["seed"], split_fraction)
    masked = {str(x) for x in ((row.get("metadata") or {}).get("masked_tool_call_ids") or [])}
    outcome = meta["outcome"]
    pairs: list[dict[str, Any]] = []
    rng = generator(meta["seed"], "rtpo", meta["sample_id"])
    row_images = _row_image_refs(row)
    image_indices = sorted({int(ref["message_index"]) for ref in row_images})
    assistant_positions = [i for i, m in enumerate(messages) if str(m.get("role")) == "assistant"]
    if not assistant_positions:
        return []
    last_assistant = assistant_positions[-1]
    last_message = messages[last_assistant]
    last_calls = [c for c in (last_message.get("tool_calls") or []) if isinstance(c, dict)]
    final_text = str(last_message.get("content") or "").strip() if not last_calls else ""
    candidates: list[dict[str, Any]] = []
    max_pos = max(assistant_positions)
    for order, pos in enumerate(assistant_positions):
        msg = messages[pos]
        calls = [c for c in (msg.get("tool_calls") or []) if isinstance(c, dict)]
        prefix = messages[:pos]
        previous_pos = assistant_positions[order - 1] if order > 0 else -1
        fresh_image = any(previous_pos < image_index < pos for image_index in image_indices)
        problem = _previous_turn_problem(messages, pos, masked)
        if calls:
            trainable_calls = [c for c in calls if str(c.get("id") or "") not in masked]
            if not trainable_calls:
                continue
            chosen = _assistant(str(msg.get("content") or ""), trainable_calls)
            chosen_names = set(_tool_names(chosen))
            if chosen_names <= INSPECTION_TOOLS:
                # Keep early inspection turns out of the preferences; image-grounded pairs
                # live after a fresh picture and later decisions carry the task signal.
                continue
            turn_candidates: list[dict[str, Any]] = []
            if problem is not None:
                turn_candidates.extend(_recovery_candidates(problem, chosen, prefix, meta, rng))
            if fresh_image and pos != last_assistant:
                turn_candidates.extend(
                    _image_grounded_candidates(
                        pos=pos,
                        chosen=chosen,
                        prefix=prefix,
                        meta=meta,
                        final_text=final_text,
                        rng=rng,
                    )
                )
            numerical = _numerical_rejected(chosen, rng)
            if numerical is not None:
                turn_candidates.append(
                    {
                        "category": "wrong_numerical_argument",
                        "chosen": chosen,
                        "rejected": numerical,
                        "priority": 2.6,
                        "weight": 1.0,
                        "failure_modes": ["wrong_numerical_argument"],
                    }
                )
            wrong_object = _wrong_object_rejected(chosen, prefix, meta, rng)
            if wrong_object is not None:
                priority = (
                    3.8
                    if fresh_image and any(str(c.get("name") or "") == "grip_by_sight" for c in trainable_calls)
                    else 2.85
                )
                turn_candidates.append(
                    {
                        "category": "wrong_object",
                        "chosen": chosen,
                        "rejected": wrong_object,
                        "priority": priority,
                        "weight": 1.2,
                        "failure_modes": ["wrong_object"],
                    }
                )
            wrong_tool = _wrong_tool_rejected(chosen, prefix, meta, rng)
            if wrong_tool is not None:
                turn_candidates.append(
                    {
                        "category": "wrong_tool_selection",
                        "chosen": chosen,
                        "rejected": wrong_tool,
                        "priority": 2.35,
                        "weight": 1.2,
                        "failure_modes": ["wrong_tool_selection"],
                    }
                )
            for candidate in turn_candidates:
                candidate["pos"] = pos
                candidates.append(candidate)
        elif pos == last_assistant and str(msg.get("content") or "").strip():
            chosen = _assistant(str(msg.get("content") or ""), [])
            if outcome == "success":
                language = _content_language(meta, chosen)
                target, container, language = _terms_for_language(meta, prefix, chosen, language)
                rejected_text = _success_completion_rejected(meta, final_text, target, container, language, rng)
                candidates.append(
                    {
                        "pos": pos,
                        "category": "success_completion",
                        "chosen": chosen,
                        "rejected": _assistant(rejected_text, []),
                        "priority": 3.7,
                        "weight": 1.4,
                        "failure_modes": ["success_completion", "false_failure_or_extra_inspection"],
                    }
                )
            else:
                for candidate in _final_failure_candidates(chosen, prefix, meta, rng):
                    candidate["pos"] = pos
                    candidates.append(candidate)
    selected = _select_candidates(candidates, max_pairs, rng, max_pos)
    for item in selected:
        pos = int(item["pos"])
        prefix = _clean_prefix(messages, pos)
        pair = _record(
            prefix,
            item["chosen"],
            item["rejected"],
            tools,
            task_id=meta["task_id"],
            task_family=meta["family"],
            scenario=meta["scenario"],
            seed=meta["seed"],
            category=str(item["category"]),
            source=meta["sample_id"],
            split=split,
            weight=float(item.get("weight", 1.0)),
            difficulty=meta["difficulty"],
            failure_modes=item.get("failure_modes") or [item["category"]],
            objective=meta["objective"],
            index=len(pairs),
            language=meta["language"],
        )
        pairs.append(pair)
    # Deduplicate by pair_id, attach only images visible in that prefix, and validate.
    unique: dict[str, dict[str, Any]] = {}
    for pair in pairs:
        prefix_len = len(pair.get("messages") or [])
        pair["images"] = [dict(ref) for ref in row_images if int(ref["message_index"]) < prefix_len]
        pair["objective"] = meta["objective"]
        md = pair.setdefault("metadata", {})
        md["language"] = meta["language"]
        md["room"] = meta["room"]
        md["objective"] = meta["objective"]
        if not md.get("difficulty"):
            md["difficulty"] = meta["difficulty"]
        unique[pair["pair_id"]] = pair
    return [p for p in unique.values() if not validate_preference(p)]


def _balance_preferences(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Cap dominant structural categories and spread each capped category over task families."""
    if not records:
        return []
    total = len(records)
    shares = {"premature_completion": 0.08}
    by_category: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for index, record in enumerate(records):
        category = str((record.get("metadata") or {}).get("failure_category") or "")
        by_category.setdefault(category, []).append((index, record))
    keep: list[tuple[int, dict[str, Any]]] = []
    for category, items in by_category.items():
        share = shares.get(category, 0.20)
        # Solve P / (other + P) <= share using the final total after capping this category.
        other = total - len(items)
        cap = max(1, int(other * share / (1.0 - share)))
        if len(items) <= cap:
            keep.extend(items)
            continue
        grouped: dict[str, list[tuple[int, dict[str, Any]]]] = {}
        for index, record in items:
            family = str((record.get("metadata") or {}).get("task_family") or "unknown")
            grouped.setdefault(family, []).append((index, record))
        for family in grouped:
            grouped[family].sort(
                key=lambda item: hashlib.sha256(f"rtpo-balance:{item[1].get('pair_id')}".encode()).hexdigest()
            )
        chosen: list[tuple[int, dict[str, Any]]] = []
        families = sorted(grouped)
        positions = {family: 0 for family in families}
        cursor = 0
        while len(chosen) < cap:
            progressed = False
            for _ in range(len(families)):
                family = families[cursor % len(families)]
                cursor += 1
                position = positions[family]
                if position < len(grouped[family]):
                    chosen.append(grouped[family][position])
                    positions[family] = position + 1
                    progressed = True
                    if len(chosen) >= cap:
                        break
            if not progressed:
                break
        keep.extend(chosen)
    keep.sort(key=lambda item: item[0])
    return [record for _, record in keep]


def build_preferences(
    rows: Iterable[dict[str, Any]], *, split_fraction: float = 0.1, max_pairs_per_row: int = 8
) -> list[dict[str, Any]]:
    items = list(rows)
    compliant = [
        row for row in items if isinstance(row, dict) and (row.get("metadata") or {}).get("protocol_compliant") is True
    ]
    if compliant:
        # Prefer rows whose teacher followed the prompt's initial inspection, as SFT does.
        items = compliant
    out: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for row in items:
        if not isinstance(row, dict) or not row.get("messages"):
            continue
        row_meta = row.get("metadata") or {}
        split = str(row_meta.get("dataset_split") or row_meta.get("split") or "")
        if split == "eval_heldout":
            # Source rows already reserved for evaluation must not leak into training preferences.
            continue
        for pair in preferences_from_row(row, split_fraction=split_fraction, max_pairs=max_pairs_per_row):
            if pair["pair_id"] in seen_ids:
                continue
            seen_ids.add(pair["pair_id"])
            out.append(pair)
    return _balance_preferences(out)


def validate_preference_dataset(records: list[dict[str, Any]]) -> dict[str, Any]:
    problems: list[dict[str, Any]] = []
    ids: set[str] = set()
    train_sources: set[str] = set()
    eval_sources: set[str] = set()
    for i, record in enumerate(records):
        errs = validate_preference(record)
        if errs:
            problems.append(
                {"index": i, "pair_id": record.get("pair_id") if isinstance(record, dict) else None, "errors": errs}
            )
        pid = str(record.get("pair_id") or "")
        if pid in ids:
            problems.append({"index": i, "pair_id": pid, "errors": ["duplicate_pair_id"]})
        ids.add(pid)
        source = str((record.get("metadata") or {}).get("source") or record.get("task_id") or "")
        split = str((record.get("metadata") or {}).get("split") or "")
        (train_sources if split == "train" else eval_sources).add(source)
    leakage = sorted(train_sources & eval_sources)
    if leakage:
        problems.append({"errors": ["train_eval_source_leakage"], "sources": leakage[:10]})
    by_category = Counter(str((r.get("metadata") or {}).get("failure_category") or "") for r in records)
    by_split = Counter(str((r.get("metadata") or {}).get("split") or "") for r in records)
    by_family = Counter(str((r.get("metadata") or {}).get("task_family") or "") for r in records)
    rejected_contents = Counter(
        str((r.get("rejected") or {}).get("content") or "") for r in records if isinstance(r, dict)
    )
    chosen_contents = {str((r.get("chosen") or {}).get("content") or "") for r in records if isinstance(r, dict)}
    reject_only = sorted(
        (
            (content, count)
            for content, count in rejected_contents.items()
            if content and content not in chosen_contents
        ),
        key=lambda item: (-item[1], item[0]),
    )
    total = max(1, len(records))
    language_mismatches: list[dict[str, Any]] = []
    chosen_metadata_language_mismatches: list[dict[str, Any]] = []
    chosen_final_metadata_language_mismatches: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            continue
        meta = record.get("metadata") or {}
        chosen = record.get("chosen") or {}
        rejected = record.get("rejected") or {}
        chosen_text = str(chosen.get("content") or "")
        rejected_text = str(rejected.get("content") or "")
        language = str(meta.get("language") or "").lower()
        expected_meta = ("pt" if language.startswith("pt") else "en") if language else ""
        chosen_language = _guess_text_language(chosen_text)
        rejected_language = _guess_text_language(rejected_text)
        chosen_is_final = not chosen.get("tool_calls")
        rejected_is_final = not rejected.get("tool_calls")
        if chosen_language and rejected_language and chosen_language != rejected_language:
            language_mismatches.append(
                {
                    "index": index,
                    "pair_id": record.get("pair_id"),
                    "reason": "chosen_rejected_disagreement",
                    "chosen_language": chosen_language,
                    "rejected_language": rejected_language,
                    "chosen": chosen_text[:120],
                    "rejected": rejected_text[:120],
                }
            )
        elif (chosen_is_final or rejected_is_final) and rejected_language:
            expected = chosen_language or expected_meta or rejected_language
            if rejected_language != expected:
                language_mismatches.append(
                    {
                        "index": index,
                        "pair_id": record.get("pair_id"),
                        "reason": "rejected_vs_expected",
                        "expected": expected,
                        "rejected_language": rejected_language,
                        "rejected": rejected_text[:120],
                    }
                )
        if chosen_language and expected_meta and chosen_language != expected_meta:
            mismatch = {
                "index": index,
                "pair_id": record.get("pair_id"),
                "expected_metadata_language": expected_meta,
                "chosen_language": chosen_language,
                "chosen": chosen_text[:120],
            }
            chosen_metadata_language_mismatches.append(mismatch)
            if chosen_is_final:
                chosen_final_metadata_language_mismatches.append(mismatch)
    chosen_calls = 0
    rejected_calls = 0
    chosen_final = 0
    rejected_final = 0
    same_structure = 0
    chosen_lengths: list[int] = []
    rejected_lengths: list[int] = []
    chosen_longer = 0
    for record in records:
        if not isinstance(record, dict):
            continue
        chosen = record.get("chosen") or {}
        rejected = record.get("rejected") or {}
        chosen_has_calls = bool(chosen.get("tool_calls"))
        rejected_has_calls = bool(rejected.get("tool_calls"))
        chosen_calls += int(chosen_has_calls)
        rejected_calls += int(rejected_has_calls)
        chosen_final += int(not chosen_has_calls)
        rejected_final += int(not rejected_has_calls)
        same_structure += int(chosen_has_calls == rejected_has_calls)
        chosen_len = len(str(chosen.get("content") or ""))
        rejected_len = len(str(rejected.get("content") or ""))
        chosen_lengths.append(chosen_len)
        rejected_lengths.append(rejected_len)
        chosen_longer += int(chosen_len > rejected_len)
    category_counts = dict(by_category)
    max_category_count = max(category_counts.values(), default=0)
    category_quality: dict[str, dict[str, Any]] = {}
    for record in records:
        if not isinstance(record, dict):
            continue
        category = str((record.get("metadata") or {}).get("failure_category") or "")
        chosen_text = str((record.get("chosen") or {}).get("content") or "")
        rejected_text = str((record.get("rejected") or {}).get("content") or "")
        entry = category_quality.setdefault(
            category,
            {
                "count": 0,
                "chosen_chars": 0,
                "rejected_chars": 0,
                "chosen_longer": 0,
                "same_structure": 0,
                "chosen_has_calls": 0,
                "rejected_has_calls": 0,
            },
        )
        entry["count"] += 1
        entry["chosen_chars"] += len(chosen_text)
        entry["rejected_chars"] += len(rejected_text)
        entry["chosen_longer"] += int(len(chosen_text) > len(rejected_text))
        chosen_has_calls = bool((record.get("chosen") or {}).get("tool_calls"))
        rejected_has_calls = bool((record.get("rejected") or {}).get("tool_calls"))
        entry["chosen_has_calls"] += int(chosen_has_calls)
        entry["rejected_has_calls"] += int(rejected_has_calls)
        entry["same_structure"] += int(chosen_has_calls == rejected_has_calls)
    for entry in category_quality.values():
        count = max(1, int(entry.pop("count")))
        chosen_chars = int(entry.pop("chosen_chars"))
        rejected_chars = int(entry.pop("rejected_chars"))
        longer_count = int(entry.pop("chosen_longer"))
        same_structure_count = int(entry.pop("same_structure"))
        chosen_has_calls_count = int(entry.pop("chosen_has_calls"))
        rejected_has_calls_count = int(entry.pop("rejected_has_calls"))
        entry.update(
            {
                "count": count,
                "chosen_mean_chars": round(chosen_chars / count, 2),
                "rejected_mean_chars": round(rejected_chars / count, 2),
                "chosen_longer_share": round(longer_count / count, 4),
                "same_structure_share": round(same_structure_count / count, 4),
                "chosen_has_calls_share": round(chosen_has_calls_count / count, 4),
                "rejected_has_calls_share": round(rejected_has_calls_count / count, 4),
            }
        )
    quality = {
        "max_identical_rejected_content": max(rejected_contents.values(), default=0),
        "top_rejected_contents": [
            {"content": content[:160], "count": count} for content, count in rejected_contents.most_common(10)
        ],
        "top_reject_only_content_share": round((reject_only[0][1] / total) if reject_only else 0.0, 4),
        "top_reject_only_contents": [{"content": content[:160], "count": count} for content, count in reject_only[:10]],
        "language_mismatches": len(language_mismatches),
        "language_mismatch_examples": language_mismatches[:5],
        "chosen_metadata_language_mismatches": len(chosen_metadata_language_mismatches),
        "chosen_metadata_language_mismatch_examples": chosen_metadata_language_mismatches[:5],
        "chosen_final_metadata_language_mismatches": len(chosen_final_metadata_language_mismatches),
        "chosen_final_metadata_language_mismatch_examples": chosen_final_metadata_language_mismatches[:5],
        "premature_completion_share": round(category_counts.get("premature_completion", 0) / total, 4),
        "max_category_share": round(max_category_count / total, 4),
        "success_completion_pairs": int(category_counts.get("success_completion", 0)),
        "chosen_has_calls_share": round(chosen_calls / total, 4),
        "rejected_has_calls_share": round(rejected_calls / total, 4),
        "chosen_final_share": round(chosen_final / total, 4),
        "rejected_final_share": round(rejected_final / total, 4),
        "same_structure_share": round(same_structure / total, 4),
        "chosen_mean_chars": round(sum(chosen_lengths) / total, 2),
        "rejected_mean_chars": round(sum(rejected_lengths) / total, 2),
        "chosen_longer_share": round(chosen_longer / total, 4),
        "structural_side_dominance": round(max(chosen_calls, chosen_final, rejected_calls, rejected_final) / total, 4),
        "by_category": category_quality,
    }
    return {
        "ok": not problems,
        "problems": problems,
        "total": len(records),
        "by_category": dict(sorted(by_category.items())),
        "by_split": dict(sorted(by_split.items())),
        "by_family": dict(sorted(by_family.items())),
        "quality": quality,
    }


def write_preference_dataset(records: list[dict[str, Any]], out_dir: str | Path) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = validate_preference_dataset(records)
    if not report["ok"]:
        raise RTPODataError(f"preference dataset validation failed: {report['problems'][:3]}")
    train = [r for r in records if (r.get("metadata") or {}).get("split") == "train"]
    held = [r for r in records if (r.get("metadata") or {}).get("split") == "eval_heldout"]

    def dump(path: Path, items: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as handle:
            for item in sorted(items, key=lambda r: str(r.get("pair_id"))):
                handle.write(json.dumps(item, ensure_ascii=False, sort_keys=True, default=str) + "\n")

    dump(out / "preferences.jsonl", records)
    dump(out / "train.jsonl", train)
    dump(out / "eval_heldout.jsonl", held)
    dump(
        out / "chosen.jsonl",
        [
            {
                "pair_id": r["pair_id"],
                "task_id": r.get("task_id"),
                "messages": [*r["messages"], r["chosen"]],
                "tools": r["tools"],
                "metadata": r["metadata"],
            }
            for r in records
        ],
    )
    dump(
        out / "rejected.jsonl",
        [
            {
                "pair_id": r["pair_id"],
                "task_id": r.get("task_id"),
                "messages": [*r["messages"], r["rejected"]],
                "tools": r["tools"],
                "metadata": r["metadata"],
            }
            for r in records
        ],
    )
    manifest = {
        "schema": RTPO_MANIFEST_SCHEMA,
        "format_version": "1.0.0",
        "counts": {
            "total": len(records),
            "train": len(train),
            "eval_heldout": len(held),
            **{k: v for k, v in report.items() if k in ("by_category", "by_family", "by_split")},
        },
        "quality": report.get("quality", {}),
        "files": {
            "preferences": "preferences.jsonl",
            "train": "train.jsonl",
            "eval_heldout": "eval_heldout.jsonl",
            "chosen": "chosen.jsonl",
            "rejected": "rejected.jsonl",
        },
        "objective": "offline chosen/rejected tool-use preference pairs; no simulator, SAM 3.1 or online rewards",
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=1, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def load_preferences(path: str | Path) -> list[dict[str, Any]]:
    file = Path(path)
    if not file.is_file():
        raise RTPODataError(f"preference dataset not found: {file}")
    records = []
    for number, line in enumerate(file.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError as exc:
            raise RTPODataError(f"{file}:{number}: invalid JSON: {exc}") from exc
        errs = validate_preference(record)
        if errs:
            raise RTPODataError(f"{file}:{number}: invalid preference: {errs}")
        records.append(record)
    return records


def build_preferences_from_rows_file(
    rows_file: str | Path, out_dir: str | Path, *, split_fraction: float = 0.1
) -> dict[str, Any]:
    rows = [json.loads(line) for line in Path(rows_file).read_text(encoding="utf-8").splitlines() if line.strip()]
    records = build_preferences(rows, split_fraction=split_fraction)
    return write_preference_dataset(records, out_dir)


def build_preferences_from_sft_folder(
    sft_file: str | Path, out_dir: str | Path, *, split_fraction: float = 0.1
) -> dict[str, Any]:
    """Build preferences from the merged SFT jsonl (or all parts below a folder)."""
    path = Path(sft_file)
    if path.is_dir():
        files = sorted(path.glob("**/sft.jsonl"))
        rows = [
            json.loads(line) for file in files for line in file.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
    else:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    records = build_preferences(rows, split_fraction=split_fraction)
    return write_preference_dataset(records, out_dir)
