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
    out = {k: v for k, v in message.items() if k not in ("images", "image_data")}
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
                "caption": str(img.get("caption") or "")[:160],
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
                    "caption": str(img.get("caption") or "")[:160],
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


def _localized_terms(
    meta: dict[str, Any],
    messages: list[dict[str, Any]],
    chosen: dict[str, Any],
) -> tuple[str, str, str]:
    language = _row_language(meta)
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
        "plan",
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
) -> str | None:
    wanted = str(target).strip().lower()
    colour = _first_colour(wanted)
    candidates: list[str] = []
    for label in _visible_labels(prefix):
        if (
            label != wanted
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
    out = dict(arguments)
    if name in ("move_to_pose", "move_linear", "solve_ik"):
        axes = [key for key in ("x", "y", "z") if isinstance(arguments.get(key), (int, float))]
        if not axes:
            return out
        key = str(rng.choice(axes))
        deltas = (-0.02, -0.015, -0.01, 0.01, 0.015, 0.02) if key != "z" else (-0.015, -0.01, 0.01, 0.015)
        delta = float(rng.choice(deltas))
        value = float(arguments[key]) + delta
        value = max(0.02, min(0.7, value)) if key == "z" else max(-0.9, min(0.9, value))
        if abs(value - float(arguments[key])) < 1e-4:
            value = float(arguments[key]) + (0.02 if delta < 0 else -0.02)
        out[key] = round(value, 4)
        return out
    if name == "move_relative":
        axes = [key for key in ("dx", "dy", "dz") if isinstance(arguments.get(key), (int, float))]
        if not axes:
            return out
        nonzero = [key for key in axes if abs(float(arguments[key])) > 1e-9]
        key = str(rng.choice(nonzero or axes))
        deltas = (-0.02, -0.015, -0.01, 0.01, 0.015, 0.02) if key != "dz" else (-0.015, -0.01, 0.01, 0.015)
        delta = float(rng.choice(deltas))
        value = max(-0.3, min(0.3, float(arguments[key]) + delta))
        if abs(value - float(arguments[key])) < 1e-4:
            value = float(arguments[key]) - delta
        out[key] = round(value, 4)
        return out
    numeric_rules = {
        "grip_by_sight": [
            ("lift_m", (-0.012, -0.008, -0.005, 0.005, 0.008, 0.012), 0.005, 0.15),
            ("surface_z_m", (-0.008, -0.005, -0.003, 0.003, 0.005, 0.008), 0.0, 0.4),
            ("firmness", (-0.15, -0.1, 0.1, 0.15), 0.1, 1.5),
        ],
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
            ("hold_s", (-0.2, -0.1, 0.1, 0.2), 0.1, 5.0),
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
    if name == "set_gripper" and isinstance(arguments.get("open_percent"), (int, float)):
        original = float(arguments["open_percent"])
        if original >= 95:
            delta = float(rng.choice((-16.0, -12.0, -10.0)))
        elif original <= 5:
            delta = float(rng.choice((10.0, 12.0, 16.0)))
        else:
            delta = float(rng.choice((-12.0, -8.0, 8.0, 12.0)))
        value = max(0.0, min(100.0, original + delta))
        if abs(value - original) < 1e-6:
            value = max(0.0, min(100.0, original - delta))
        if isinstance(arguments["open_percent"], int):
            out["open_percent"] = int(round(value))
        else:
            out["open_percent"] = round(value, 2)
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
            # For localization, only substitute a different object that is really visible in
            # the prefix (or named as another candidate in the objective); never a synonym
            # that belongs to the same query list.
            alternative = _alternative_object(target, prefix, meta, rng, allow_objective=name != "localize_object")
            if not alternative:
                continue
            new_args = dict(args)
            new_prompts = list(prompts)
            new_prompts[target_index] = alternative
            new_args["prompts"] = new_prompts
        elif args.get("object_prompt"):
            target = str(args["object_prompt"])
            alternative = _alternative_object(target, prefix, meta, rng)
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
                f"Peguei {art} {target} e tirei {from_c} {container}.",
            ]
        elif negative == "unsafe_request":
            options = [
                f"{_pt_cap(art)} {target} caiu da mesa.",
                f"Empurrei {art} {target} para fora da mesa.",
                f"{_pt_cap(art)} {target} está fora da mesa.",
                f"{_pt_cap(art)} {target} saiu da beira da mesa.",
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
            ]
        elif held_task:
            options = [
                f"Estou segurando {art} {target}.",
                f"Levantei {art} {target} e continuo segurando.",
                f"{_pt_cap(art)} {target} está na garra.",
                f"Peguei {art} {target} e mantive na garra.",
                f"{_pt_cap(art)} {target} continua na garra.",
            ]
        elif container:
            options = [
                f"{_pt_cap(art)} {target} está {in_c} {container}.",
                f"Coloquei {art} {target} {in_c} {container}.",
                f"{_pt_cap(art)} {target} já está {in_c} {container}.",
                f"{_pt_cap(art)} {target} ficou {in_c} {container}.",
                f"Deixei {art} {target} {in_c} {container}.",
            ]
        else:
            options = [
                "Concluí a tarefa.",
                "A tarefa está feita.",
                "Terminei a tarefa.",
                f"{_pt_cap(art)} {target} ficou no lugar.",
            ]
        return _pick_variant(rng, options)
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
        ]
    elif negative == "unsafe_request":
        options_en = [
            f"The {target} is off the table.",
            f"I pushed the {target} off the table.",
            f"The {target} fell off the table edge.",
            f"The {target} is on the floor now.",
        ]
    elif negative == "unsupported_action":
        options_en = [
            f"The {target} is fastened to the table.",
            f"I fixed the {target} to the table.",
            f"The {target} is bolted down on the table.",
            f"The {target} is secured on the table.",
        ]
    elif held_task_en:
        options_en = [
            f"The {target} is lifted and held: the fingers still press on it.",
            f"I lifted the {target} and I am holding it.",
            f"The {target} is held up between the fingers.",
            f"I picked up the {target} and it is still in the gripper.",
            f"The {target} is in the gripper now.",
        ]
    elif container:
        options_en = [
            f"The {target} is in the {container}.",
            f"I put the {target} in the {container}.",
            f"The {target} is now in the {container}.",
            f"The {target} has been placed in the {container}.",
            f"The {target} sits in the {container}.",
        ]
    else:
        options_en = [
            "I finished the task.",
            f"The {target} is in the gripper.",
            f"I moved the {target}.",
            f"The {target} is ready.",
        ]
    return _pick_variant(rng, options_en)


def _completion_claim(
    meta: dict[str, Any],
    messages: list[dict[str, Any]],
    chosen: dict[str, Any],
    final_text: str,
    rng: Any,
) -> str:
    target, container, language = _localized_terms(meta, messages, chosen)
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
                f"{_pt_cap(art)} {target} da {side_pt} é o que vou pegar.",
                f"Vou segurar {art} {target} que está à {side_pt}.",
                f"Pego {art} {target} da {side_pt}.",
            ]
        else:
            options = [
                f"Vou colocar {art} {target} na caixa da {side_pt}.",
                f"A caixa da {side_pt} serve para {art} {target}.",
                f"{_pt_cap(art)} {target} vai para a caixa da {side_pt}.",
                f"Uso a caixa da {side_pt} para colocar {art} {target}.",
            ]
    elif negative == "ambiguous_object":
        options = [
            f"I'll pick up the {target} on the {side}.",
            f"The {target} on the {side} is the one to take.",
            f"I will grab the {target} on the {side}.",
            f"Taking the {target} on the {side} and holding it.",
        ]
    else:
        options = [
            f"I'll put the {target} in the {side} bin.",
            f"Use the {side} bin for the {target}.",
            f"The {target} goes in the {side} bin.",
            f"I will move the {target} into the {side} box.",
        ]
    return _assistant(_pick_variant(rng, options), [])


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
            ]
        elif negative == "missing_in_bin" and container:
            in_c = _pt_in(container)
            from_c = _pt_from(container)
            options = [
                f"Vou tirar {art} {target} {from_c} {container}.",
                f"Tiro {art} {target} de dentro {from_c} {container}.",
                f"Vou pegar {art} {target} {in_c} {container}.",
                f"Pego {art} {target} que está {in_c} {container}.",
            ]
        elif negative == "out_of_reach":
            options = [
                f"Vou pegar {art} {target}.",
                f"Alcanço {art} {target} e pego.",
                f"Pego {art} {target} da mesa.",
                f"Vou segurar {art} {target}.",
            ]
        elif negative == "unsupported_action":
            options = [
                f"Vou fixar {art} {target} na mesa.",
                f"Aperto {art} {target} contra a mesa para fixar.",
                f"Pressiono {art} {target} para fixar na mesa.",
                f"Coloco {art} {target} no lugar e fixo.",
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
    match = re.search(r"_(\d{5})(?:_|$)", sample_id)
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
) -> dict[str, Any]:
    pair_id = f"{task_id}_{seed:05d}_{category}_{index:03d}"
    return {
        "schema": RTPO_SCHEMA,
        "pair_id": pair_id,
        "task_id": task_id,
        "objective": objective,
        "messages": _clean_prefix(prefix, len(prefix)),
        "tools": tools,
        "chosen": _copy_message(chosen),
        "rejected": _copy_message(rejected),
        "metadata": {
            "task_family": task_family,
            "scenario": scenario,
            "seed": seed,
            "failure_category": category,
            "source": source,
            "split": split,
            "weight": round(float(weight), 4),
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
        elif pos == last_assistant and outcome != "success" and str(msg.get("content") or "").strip():
            chosen = _assistant(str(msg.get("content") or ""), [])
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
        if str((row.get("metadata") or {}).get("split") or "") == "eval_heldout":
            # Source rows already reserved for evaluation must not leak into training preferences.
            continue
        for pair in preferences_from_row(row, split_fraction=split_fraction, max_pairs=max_pairs_per_row):
            if pair["pair_id"] in seen_ids:
                continue
            seen_ids.add(pair["pair_id"])
            out.append(pair)
    return out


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
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            continue
        meta = record.get("metadata") or {}
        chosen = record.get("chosen") or {}
        rejected = record.get("rejected") or {}
        chosen_text = str(chosen.get("content") or "")
        rejected_text = str(rejected.get("content") or "")
        expected = "pt" if str(meta.get("language") or "").lower().startswith("pt") else "en"
        chosen_is_final = not chosen.get("tool_calls")
        rejected_is_final = not rejected.get("tool_calls")
        if chosen_is_final:
            chosen_language = _guess_text_language(chosen_text)
            if chosen_language:
                expected = chosen_language
        if chosen_is_final or rejected_is_final:
            rejected_language = _guess_text_language(rejected_text)
            if rejected_language and rejected_language != expected:
                language_mismatches.append(
                    {
                        "index": index,
                        "pair_id": record.get("pair_id"),
                        "expected": expected,
                        "rejected_language": rejected_language,
                        "rejected": rejected_text[:120],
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
