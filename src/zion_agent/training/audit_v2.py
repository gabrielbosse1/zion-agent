"""Automated sanitization / robot-agnosticism audit for a clean v2 dataset.

Audits model-facing chat messages, tool definitions, captions and manifest text
for banned simulation/mock/fallback/scripted/oracle/ground-truth/robot-brand
terms, absolute local paths, robot-model assumptions, clean-room layout, seed
coverage and deterministic-replay success flags.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .exporter_v2 import hygiene_dataset_v2
from ..sim2real import audit_model_text, audit_sft_row_model_facing

BANNED_GREP_TERMS = [
    "simulation", "simulated", "simulator", "mujoco", "physics", "sim_contact",
    "sim://", "sim:", "sim_generation", "sim_scene", "scene", "mock", "fallback",
    "NOT SAM 3.1", "test double", "fake", "stub", "unavailable backend",
    "MockLLMProvider", "scripted", "oracle", "evaluation_only", "ground_truth",
    "privileged", "expected_steps", "source_session_id", "episode_generation",
    "dataset_generation", "rebot", "b601", "canonical example", "in-process",
    "supports_simulation", "manufacturer",
]
ABS_PATH_RE = re.compile(r"(?:/tmp|/home|/var/folders|/content|/Users)/[^\s\"'\\,;)\]}]+")
MODEL_ASSUMPTION_TERMS = ["ReBot", "B601", "canonical example", "shoulder_pan",
                          "elbow_flex", "wrist_flex", "wrist_yaw", "wrist_roll", "gripper_end"]


def audit_dataset_v2(out_dir: str | Path) -> dict[str, Any]:
    root = Path(out_dir)
    findings: list[str] = []
    hygiene_ok = False
    try:
        hygiene = hygiene_dataset_v2(root)
        hygiene_ok = bool(hygiene.get("ok"))
    except Exception as exc:
        findings.append(f"hygiene: {exc}")
        hygiene = {"ok": False}
    rows: list[dict[str, Any]] = []
    sft = root / "sft.jsonl"
    if sft.is_file():
        for ln, line in enumerate(sft.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except Exception as exc:
                findings.append(f"sft.jsonl:{ln}: invalid JSON: {exc}")
                continue
            rows.append(row)
            hits = audit_model_text(line)
            findings.extend(f"sft.jsonl:{ln}: banned term {h['term']} ({h['match']})" for h in hits[:10])
            if ABS_PATH_RE.search(line):
                findings.append(f"sft.jsonl:{ln}: absolute path present")
            for p in audit_sft_row_model_facing(row):
                if p not in findings:
                    findings.append(f"sft.jsonl:{ln}: {p}")
            for t in row.get("tools") or []:
                blob = json.dumps(t, sort_keys=True, default=str)
                for term in MODEL_ASSUMPTION_TERMS:
                    if term.lower() in blob.lower():
                        findings.append(f"sft.jsonl:{ln}: tool {t.get('name')} assumes {term!r}")
            for img in row.get("images") or []:
                cap = str(img.get("caption") or "")
                for h in audit_model_text(cap):
                    findings.append(f"sft.jsonl:{ln}: caption banned term {h['term']}")
                if ABS_PATH_RE.search(cap):
                    findings.append(f"sft.jsonl:{ln}: absolute path in caption")
    manifest: dict[str, Any] = {}
    mpath = root / "manifest.json"
    if mpath.is_file():
        text = mpath.read_text(encoding="utf-8")
        try:
            manifest = json.loads(text)
        except Exception as exc:
            findings.append(f"manifest: invalid JSON: {exc}")
        for h in audit_model_text(text):
            findings.append(f"manifest: banned term {h['term']} ({h['match']})")
        if ABS_PATH_RE.search(text):
            findings.append("manifest: absolute path present")
    # Raw byte-level grep over every dataset file (excluding binary media).
    grep_hits: list[dict[str, Any]] = []
    for p in sorted(root.rglob("*")) if root.is_dir() else []:
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if rel.startswith("media/"):
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except Exception:
            continue
        low = text.lower()
        for term in BANNED_GREP_TERMS:
            if term.lower() in low:
                idx = low.find(term.lower())
                grep_hits.append({"file": rel, "term": term, "context": text[max(0, idx - 40):idx + 60]})
    for h in grep_hits[:30]:
        msg = f"grep: {h['file']} matched {h['term']!r}: {h['context'][:100]!r}"
        if msg not in findings:
            findings.append(msg)
    counts = {k: sum(1 for r in rows if r.get("label") == k) for k in ("one_shot", "recovery")}
    return {
        "schema": "zion_agent.dataset_v2_audit.v1",
        "dataset": str(out_dir),
        "ok": bool(hygiene_ok and not findings),
        "hygiene_ok": hygiene_ok,
        "counts": {"total": len(rows), "labels": counts,
                   "media_files": len(list((root / "media").glob("*"))) if (root / "media").is_dir() else 0},
        "banned_grep_terms_checked": BANNED_GREP_TERMS,
        "banned_matches_found": len(findings),
        "findings": findings[:50],
        "deterministic_replay_all_pass": bool((((manifest.get("reproducibility") or {})
                                                .get("deterministic_replay") or {}).get("all_pass"))),
        "seed_coverage": {
            k: all((((manifest.get("reproducibility") or {}).get("episodes") or {})
                    .get(r.get("sample_id"), {}).get(k) is not None) for r in rows)
            for k in ("random_seed", "numpy_seed", "task_variant_seed", "exploration_seed")
        },
    }

