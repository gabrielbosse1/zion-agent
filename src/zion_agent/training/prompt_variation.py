"""Bilingual prompt-variation pipeline (English + Brazilian Portuguese).

Variations change ONLY the natural-language task instruction.  The system
prompt, tool schemas, observations, expected tool calls, rewards and
verification criteria stay identical, so every variation is a semantically
equivalent instance of the same physical task.

The base English and pt-BR paraphrases come from the curated
``grpo_dataset_v2_prompts.json`` file (human-authored, meaning-preserving,
technical terms such as USB-C/NVMe/P2/Ethernet preserved).  Additional
structural/detail variants wrap the curated task clause in deterministic
English/Portuguese templates; no mechanical word-for-word translation is
performed.  Splits separate train wording from held-out evaluation wording.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

PROMPT_SCHEMA = "zion_agent.prompt_variations.v1"

_EN_WRAPPERS: dict[str, str] = {
    "concise": "{base}",
    "detailed": (
        "Complete this robotics task using the available tools: {base}. "
        "First inspect the robot and scene, then plan and act safely, and finally "
        "verify the outcome from fresh evidence."
    ),
    "structured": (
        "Goal: {base}\n"
        "Requirements: observe the robot and scene first; use bounded, collision-free motion; "
        "verify success independently before finishing."
    ),
    "spatial": (
        "Use the camera, depth and robot-state observations to identify the relevant object(s), "
        "their dimensions and relative positions, then {base}."
    ),
    "verification": (
        "Measure the geometry and plan the motion before acting, then {base}. "
        "Finish only after a fresh observation confirms the result."
    ),
    "robot_adaptive": (
        "Inspect the reported robot capabilities and adapt the plan to its joints, end effector, "
        "limits and workspace, then {base}."
    ),
}

_PT_BR_WRAPPERS: dict[str, str] = {
    "concise": "{base}",
    "detailed": (
        "Conclua esta tarefa de robótica usando as ferramentas disponíveis: {base}. "
        "Primeiro inspecione o robô e a cena, depois planeje e aja com segurança e, por fim, "
        "verifique o resultado com evidências novas."
    ),
    "structured": (
        "Objetivo: {base}\n"
        "Requisitos: observe primeiro o robô e a cena; use movimentos limitados e livres de colisão; "
        "verifique o sucesso de forma independente antes de concluir."
    ),
    "spatial": (
        "Use as observações de câmera, profundidade e estado do robô para identificar o(s) objeto(s) "
        "relevante(s), suas dimensões e posições relativas, e então {base}."
    ),
    "verification": (
        "Meça a geometria e planeje o movimento antes de agir, e então {base}. "
        "Conclua somente depois que uma observação nova confirmar o resultado."
    ),
    "robot_adaptive": (
        "Inspecione as capacidades relatadas do robô e adapte o plano às suas juntas, efetuador, "
        "limites e espaço de trabalho, e então {base}."
    ),
}

_TRAIN_STRUCTURES = ("canonical", "paraphrase", "concise", "detailed")
_EVAL_STRUCTURES = ("structured", "spatial", "verification", "robot_adaptive")


@dataclass
class PromptVariant:
    """One semantically consistent wording of a task instruction."""

    variant_id: str
    task_id: str
    language: str  # "en" | "pt-BR"
    structure: str
    text: str
    split: str  # "train" | "eval_heldout"
    semantic_contract: dict[str, Any] = field(default_factory=dict)
    source: str = "curated_paraphrase"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def semantic_contract(task_id: str, task: dict[str, Any] | None = None) -> dict[str, Any]:
    """Stable semantic contract that must match across all wording variations."""
    t = dict(task or {})
    base = {
        "task_id": str(task_id),
        "action": str(t.get("action") or ""),
        "target_body": str(t.get("target_body") or ""),
        "target_prompt": str(t.get("target_prompt") or ""),
        "arm": str(t.get("arm") or "main"),
    }
    base["contract_hash"] = hashlib.sha256(
        json.dumps({k: v for k, v in base.items() if k != "contract_hash"}, sort_keys=True).encode()
    ).hexdigest()[:16]
    return base


def load_base_prompts(path: str | Path) -> list[dict[str, Any]]:
    """Load curated prompt records (``grpo_dataset_v2_prompts.json`` shape)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and "prompts" in data:
        return list(data["prompts"])
    if isinstance(data, list):
        return list(data)
    raise ValueError(f"Unrecognized prompt file format: {path}")


def _variants_from_record(rec: dict[str, Any], *, task_meta: dict[str, Any] | None = None) -> list[PromptVariant]:
    task_id = str(rec.get("task_id") or rec.get("sample_id") or "").strip()
    if not task_id:
        raise ValueError("Prompt record is missing task_id")
    contract = semantic_contract(task_id, task_meta)
    base_en = str(rec.get("prompt") or "").strip()
    en_paraphrases = [str(x).strip() for x in (rec.get("variations") or []) if str(x).strip()]
    pt_paraphrases = [str(x).strip() for x in (rec.get("variations_pt_br") or []) if str(x).strip()]
    base_pt = pt_paraphrases[0] if pt_paraphrases else base_en
    out: list[PromptVariant] = []

    def add(lang: str, structure: str, text: str, source: str) -> None:
        idx = len([v for v in out if v.language == lang])
        split = "train" if structure in _TRAIN_STRUCTURES else "eval_heldout"
        out.append(PromptVariant(
            variant_id=f"{task_id}__{lang}__{structure}__{idx}",
            task_id=task_id, language=lang, structure=structure, text=text,
            split=split, semantic_contract=dict(contract), source=source,
        ))

    add("en", "canonical", base_en, "curated_canonical")
    for i, text in enumerate(en_paraphrases):
        add("en", "paraphrase", text, f"curated_paraphrase_{i + 1}")
    for structure in ("concise", "detailed", "structured", "spatial", "verification", "robot_adaptive"):
        add("en", structure, _EN_WRAPPERS[structure].format(base=base_en), "template_wrapper_en")

    add("pt-BR", "canonical", base_pt, "curated_pt_br_canonical")
    for i, text in enumerate(pt_paraphrases):
        # First PT paraphrase equals canonical; add the remaining curated ones as paraphrases.
        if i == 0 and text == base_pt:
            continue
        add("pt-BR", "paraphrase", text, f"curated_pt_br_paraphrase_{i + 1}")
    for structure in ("concise", "detailed", "structured", "spatial", "verification", "robot_adaptive"):
        add("pt-BR", structure, _PT_BR_WRAPPERS[structure].format(base=base_pt), "template_wrapper_pt_br")
    return out


def build_prompt_variation_set(
    prompts_path: str | Path,
    *,
    task_metadata: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build the full bilingual variation set with train/held-out splits."""
    records = load_base_prompts(prompts_path)
    variants: list[PromptVariant] = []
    for rec in records:
        task_id = str(rec.get("task_id") or "")
        meta = (task_metadata or {}).get(task_id)
        variants.extend(_variants_from_record(rec, task_meta=meta))
    # Validate uniqueness and consistency.
    seen_ids: set[str] = set()
    errors: list[str] = []
    by_task: dict[str, list[PromptVariant]] = {}
    for v in variants:
        if v.variant_id in seen_ids:
            errors.append(f"duplicate_variant_id:{v.variant_id}")
        seen_ids.add(v.variant_id)
        if not v.text.strip():
            errors.append(f"empty_text:{v.variant_id}")
        by_task.setdefault(v.task_id, []).append(v)
    for task_id, items in by_task.items():
        contracts = {json.dumps(v.semantic_contract, sort_keys=True) for v in items}
        if len(contracts) != 1:
            errors.append(f"semantic_contract_mismatch:{task_id}")
        langs = {v.language for v in items}
        if not {"en", "pt-BR"} <= langs:
            errors.append(f"missing_language:{task_id}")
        splits = {v.split for v in items}
        if not {"train", "eval_heldout"} <= splits:
            errors.append(f"missing_split:{task_id}")
    if errors:
        raise ValueError("Invalid prompt variation set: " + "; ".join(errors[:10]))
    return {
        "schema": PROMPT_SCHEMA,
        "count": len(variants),
        "tasks": len(by_task),
        "languages": ["en", "pt-BR"],
        "train_structures": list(_TRAIN_STRUCTURES),
        "eval_heldout_structures": list(_EVAL_STRUCTURES),
        "note": (
            "Only the user objective wording varies. System prompt, tools, observations, "
            "expected tool calls, rewards and verification stay identical across languages/wording. "
            "pt-BR variants are curated paraphrases plus fixed Portuguese wrappers, not mechanical translation."
        ),
        "variants": [v.to_dict() for v in variants],
    }


def write_prompt_variation_set(prompts_path: str | Path, output_path: str | Path,
                               *, task_metadata: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    data = build_prompt_variation_set(prompts_path, task_metadata=task_metadata)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return data


class PromptVariationStore:
    """Indexed access to prompt variants by task/language/split."""

    def __init__(self, data: dict[str, Any]):
        if data.get("schema") != PROMPT_SCHEMA:
            raise ValueError(f"Unsupported prompt variation schema: {data.get('schema')!r}")
        self.data = data
        self.variants = [PromptVariant(**v) for v in data.get("variants") or []]
        self._by_task: dict[str, list[PromptVariant]] = {}
        for v in self.variants:
            self._by_task.setdefault(v.task_id, []).append(v)

    @classmethod
    def from_file(cls, path: str | Path) -> "PromptVariationStore":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def tasks(self) -> list[str]:
        return sorted(self._by_task)

    def variants_for(self, task_id: str, *, language: str | None = None,
                     split: str | None = None) -> list[PromptVariant]:
        out = list(self._by_task.get(str(task_id), []))
        if language is not None:
            out = [v for v in out if v.language == language]
        if split is not None:
            out = [v for v in out if v.split == split]
        return out

    def get(self, variant_id: str) -> PromptVariant:
        for v in self.variants:
            if v.variant_id == variant_id:
                return v
        raise KeyError(f"Unknown prompt variant {variant_id!r}")


def _objective_line(content: str) -> tuple[str, str]:
    """Split a harness user message into ``(objective_line_prefix, remainder)``."""
    text = str(content)
    idx = text.find("\n\nEnvironment snapshot")
    if idx >= 0:
        return text[:idx], text[idx:]
    if "\n" in text:
        first, rest = text.split("\n", 1)
        if first.strip().lower().startswith("objective:"):
            return first, "\n" + rest
    return text, ""


def apply_prompt_variation(row: dict[str, Any], variant: PromptVariant) -> dict[str, Any]:
    """Return a copy of a dataset/SFT row with only the objective wording changed.

    The system prompt, tools, assistant tool calls, tool responses and images
    are verified to be byte-identical after the transformation.
    """
    out = copy.deepcopy(row)
    messages = out.get("messages") or []
    user_idx = next((i for i, m in enumerate(messages) if str(m.get("role")) == "user"), None)
    if user_idx is None:
        raise ValueError("Sample has no user message to apply prompt variation to")
    msg = messages[user_idx]
    content = str(msg.get("content") or "")
    prefix, rest = _objective_line(content)
    if prefix.strip().lower().startswith("objective:"):
        new_content = f"Objective: {variant.text}" + rest
    else:
        new_content = f"Objective: {variant.text}\n\n{content}"
    msg["content"] = new_content
    meta = out.setdefault("metadata", {})
    meta["language"] = variant.language
    meta["prompt_variant_id"] = variant.variant_id
    meta["prompt_structure"] = variant.structure
    meta["prompt_split"] = variant.split
    meta["objective"] = variant.text
    meta["semantic_contract"] = dict(variant.semantic_contract)
    # Verify non-objective structure unchanged.
    for i, m in enumerate(messages):
        if i == user_idx:
            continue
        if m != row.get("messages", [])[i]:
            raise AssertionError("Prompt variation modified a non-user message")
    if out.get("tools") != row.get("tools"):
        raise AssertionError("Prompt variation modified tool definitions")
    return out


def validate_variation_pair(base: PromptVariant, variant: PromptVariant) -> list[str]:
    """Validate that two variants represent the same task semantics."""
    errs: list[str] = []
    if base.task_id != variant.task_id:
        errs.append("task_id_mismatch")
    if base.semantic_contract != variant.semantic_contract:
        errs.append("semantic_contract_mismatch")
    if not variant.text.strip():
        errs.append("empty_text")
    if variant.language not in ("en", "pt-BR"):
        errs.append("unsupported_language")
    return errs
