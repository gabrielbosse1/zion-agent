#!/usr/bin/env python3
"""Generate the expanded robotics task + scene library.

Reads domain task catalogs from ``library/task_sources/*.json`` (authored by
specialised agents, validated against the asset manifest), expands every task
into deterministic scene variations and writes:

* ``library/tasks/specs/<task_id>.json`` and ``library/manifests/tasks.json``
* ``library/task_scenes/<scene_id>/{scene.xml,params.json,ground_truth.json,scene.json,perception.json}``
* ``library/manifests/task_scenes.json``
* ``library/manifests/skill_coverage.json``
* ``library/schemas/*.schema.json``
* ``docs/task_library/INVENTORY.md`` and ``SKILL_COVERAGE.md``

No simulation, rendering, SAM 3.1 or other model inference is executed.
Deterministic: re-running with the same sources reproduces identical scene XML.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from zion_agent.assetlib import catalog, task_schemas
from zion_agent.assetlib import task_library as TL
from zion_agent.assetlib import task_scenes as TS

LIB = ROOT / "library"
TASKS_DIR = LIB / "tasks"
TASK_SPECS_DIR = TASKS_DIR / "specs"
TASK_SCENES_DIR = LIB / "task_scenes"
MAN_DIR = LIB / "manifests"
DOCS_DIR = ROOT / "docs" / "task_library"
BASE_SEED = 50000


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _write_markdown(
    tasks: list[dict[str, Any]], scenes: list[dict[str, Any]], coverage: dict[str, Any], source_errors: list[str]
) -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    # skill coverage matrix
    lines = [
        "# Skill Coverage Matrix",
        "",
        "_Generated from `library/manifests/tasks.json`; do not edit by hand._",
        "",
        f"- Tasks: **{len(tasks)}**",
        f"- Task scenes: **{len(scenes)}**",
        f"- Missing taxonomy skills: **{', '.join(coverage['missing_skills']) or 'none'}**",
        "",
        "## Tasks per top-level skill",
        "",
        "| Skill | Group | Tasks | Example tasks |",
        "|---|---|---:|---|",
    ]
    for sid in TL.TOP_LEVEL_SKILLS:
        info = coverage["skills"][sid]
        sample = ", ".join(f"`{t}`" for t in info["tasks"][:4])
        lines.append(f"| `{sid}` — {info['name']} | {info['group']} | {info['task_count']} | {sample} |")
    lines += ["", "## Tasks per domain", "", "| Domain | Tasks |", "|---|---:|"]
    for d, n in coverage["by_domain"].items():
        lines.append(f"| `{d}` | {n} |")
    lines += ["", "## Tasks per environment template", "", "| Template | Tasks |", "|---|---:|"]
    for d, n in coverage["by_template"].items():
        lines.append(f"| `{d}` | {n} |")
    lines += ["", "## Tasks per difficulty", "", "| Difficulty | Tasks |", "|---|---:|"]
    for d, n in coverage["by_difficulty"].items():
        lines.append(f"| {d} | {n} |")
    lines += ["", "## Sub-skill / extended ids", "", "| Skill | Group | Tasks |", "|---|---|---:|"]
    for sid, info in coverage["skills"].items():
        if sid not in TL.TOP_LEVEL_SKILLS:
            lines.append(f"| `{sid}` — {info['name']} | {info['group']} | {info['task_count']} |")
    (DOCS_DIR / "SKILL_COVERAGE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # inventory
    inv = [
        "# Task and Task-Scene Inventory",
        "",
        f"_Generated {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')} from manifests; "
        "re-run `scripts/assets/generate_task_library.py`._",
        "",
        "## Summary",
        "",
        f"- Task specifications: **{len(tasks)}**",
        f"- Task scenes / variations: **{len(scenes)}**",
        f"- Source catalogs: {', '.join(sorted({t.get('source_file', '') for t in tasks}))}",
        "- Validation: **created / structurally validated only** (see `validation_report_tasks.json`; "
        "no physics or rendering executed on the notebook).",
        "",
        "## Tasks by domain",
        "",
        "| Domain | Tasks | Scenes |",
        "|---|---:|---:|",
    ]
    dom_scenes: dict[str, int] = {}
    for s in scenes:
        dom_scenes[s.get("domain") or "unknown"] = dom_scenes.get(s.get("domain") or "unknown", 0) + 1
    for d in sorted(coverage["by_domain"]):
        inv.append(f"| `{d}` | {coverage['by_domain'][d]} | {dom_scenes.get(d, 0)} |")
    inv += [
        "",
        "## Task specifications",
        "",
        "| Task ID | Domain | Template | Difficulty | Variations | Scene IDs | Title |",
        "|---|---|---|---:|---:|---|---|",
    ]
    scenes_by_task: dict[str, list[str]] = {}
    for s in scenes:
        scenes_by_task.setdefault(s["task_id"], []).append(s["scene_id"])
    for t in tasks:
        sids = scenes_by_task.get(t["task_id"], [])
        inv.append(
            f"| `{t['task_id']}` | {t['domain']} | `{t['environment_template']}` | "
            f"{t['difficulty']} | {len(sids)} | {', '.join('`' + x + '`' for x in sids)} | {t['title']} |"
        )
    if source_errors:
        inv += ["", "## Source warnings", ""] + [f"- {e}" for e in source_errors[:100]]
    (DOCS_DIR / "INVENTORY.md").write_text("\n".join(inv) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-dir", default=None)
    ap.add_argument("--tasks-only", action="store_true", help="write task specs/manifests without scenes")
    ap.add_argument("--scenes-only", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="debug: limit number of tasks")
    args = ap.parse_args()

    t0 = time.time()
    tasks, errors = TL.load_task_sources(Path(args.source_dir) if args.source_dir else None)
    if errors:
        print(f"WARN: {len(errors)} source validation issue(s)")
        for e in errors[:30]:
            print("  ERR", e)
    if args.limit:
        tasks = tasks[: args.limit]
    if not tasks:
        print("ERROR: no valid tasks loaded", file=sys.stderr)
        return 1
    print(f"Loaded {len(tasks)} tasks")

    # schemas
    task_schemas.write_schemas()

    # task specs
    if not args.scenes_only:
        TASK_SPECS_DIR.mkdir(parents=True, exist_ok=True)
        for old in TASK_SPECS_DIR.glob("*.json"):
            if old.stem not in {t["task_id"] for t in tasks}:
                old.unlink()
        task_entries = []
        for i, t in enumerate(tasks):
            spec = {k: v for k, v in t.items() if k not in ("template_config",)}
            spec["base_seed"] = BASE_SEED + i * 37
            spec["variations_planned"] = TL.variation_count(t)
            spec["source"] = "agent_generated_domain_catalog"
            spec["execution_status"] = "not_executed"
            _write_json(TASK_SPECS_DIR / f"{t['task_id']}.json", spec)
            task_entries.append(spec)

    coverage = TL.coverage_matrix(tasks)

    # scenes
    scene_entries: list[dict[str, Any]] = []
    if not args.tasks_only:
        TASK_SCENES_DIR.mkdir(parents=True, exist_ok=True)
        planned_ids: set[str] = set()
        for i, t in enumerate(tasks):
            base_seed = BASE_SEED + i * 37
            n_var = TL.variation_count(t)
            for vi in range(n_var):
                sid = f"{t['task_id']}__v{vi + 1:02d}"
                planned_ids.add(sid)
                d = TASK_SCENES_DIR / sid
                d.mkdir(parents=True, exist_ok=True)
                params = TS.sample_task_scene_params(t, vi, base_seed, scene_id=sid)
                xml, gt, summary = TS.build_task_scene(params)
                (d / "scene.xml").write_text(xml, encoding="utf-8")
                _write_json(d / "params.json", params)
                _write_json(d / "ground_truth.json", gt)
                perception = TL.perception_config(t, params["cameras"], sid)
                _write_json(d / "perception.json", perception)
                entry = dict(summary)
                entry.update(
                    {
                        "schema": "zion_agent.task_scene_manifest.v1",
                        "generator_version": TS.TASK_SCENE_GENERATOR_VERSION,
                        "xml": str((d / "scene.xml").relative_to(ROOT)),
                        "params": str((d / "params.json").relative_to(ROOT)),
                        "ground_truth": str((d / "ground_truth.json").relative_to(ROOT)),
                        "perception": str((d / "perception.json").relative_to(ROOT)),
                        "xml_sha256": _sha(xml),
                        "params_sha256": _sha(json.dumps(params, sort_keys=True)),
                        "packing": params.get("packing"),
                        "status": "created",
                        "validation": {},
                    }
                )
                _write_json(d / "scene.json", entry)
                scene_entries.append(entry)
            if (i + 1) % 40 == 0:
                print(f"  generated {i + 1}/{len(tasks)} tasks, {len(scene_entries)} scenes")
        # prune removed scene directories not in planned ids
        for child in TASK_SCENES_DIR.iterdir():
            if child.is_dir() and child.name not in planned_ids:
                for f in child.glob("*"):
                    try:
                        f.unlink()
                    except OSError:
                        pass
                try:
                    child.rmdir()
                except OSError:
                    pass
        _write_json(
            MAN_DIR / "task_scenes.json",
            {
                "schema": "zion_agent.assetlib.task_scenes.v1",
                "generator_version": TS.TASK_SCENE_GENERATOR_VERSION,
                "count": len(scene_entries),
                "scenes": sorted(scene_entries, key=lambda s: s["scene_id"]),
            },
        )

    # tasks manifest (attach scene ids)
    scenes_by_task: dict[str, list[str]] = {}
    for s in scene_entries:
        scenes_by_task.setdefault(s["task_id"], []).append(s["scene_id"])
    for spec in task_entries:
        spec["scene_ids"] = sorted(scenes_by_task.get(spec["task_id"], []))
    _write_json(
        MAN_DIR / "tasks.json",
        {
            "schema": "zion_agent.assetlib.tasks.v1",
            "generator_version": TL.GENERATOR_VERSION,
            "count": len(task_entries),
            "source_errors": errors,
            "tasks": sorted(task_entries, key=lambda t: t["task_id"]),
        },
    )
    _write_json(MAN_DIR / "skill_coverage.json", coverage)

    # update library summary
    lib_path = MAN_DIR / "library.json"
    summary = json.loads(lib_path.read_text()) if lib_path.exists() else {}
    summary.setdefault("schema", "zion_agent.assetlib.library.v1")
    summary["generator_version_tasks"] = TL.GENERATOR_VERSION
    counts = summary.setdefault("counts", {})
    tables = catalog.load_tables_manifest()
    objects = catalog.load_objects_manifest()
    counts["tables"] = tables.get("count", 0)
    counts["objects"] = objects.get("count", 0)
    counts["tasks"] = len(task_entries)
    counts["task_scenes"] = len(scene_entries)
    counts["skills"] = len(TL.SKILL_TAXONOMY)
    counts["schemas"] = len(task_schemas.SCHEMAS)
    manifests = summary.setdefault("manifests", {})
    manifests.update(
        {
            "tasks": "library/manifests/tasks.json",
            "task_scenes": "library/manifests/task_scenes.json",
            "skill_coverage": "library/manifests/skill_coverage.json",
            "validation_report_tasks": "library/manifests/validation_report_tasks.json",
            "schemas": "library/schemas/",
        }
    )
    _write_json(lib_path, summary)

    _write_markdown(task_entries, scene_entries, coverage, errors)
    elapsed = round(time.time() - t0, 2)
    print(f"DONE tasks={len(task_entries)} task_scenes={len(scene_entries)} elapsed={elapsed}s")
    if errors:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
