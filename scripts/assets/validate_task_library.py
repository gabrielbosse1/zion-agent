#!/usr/bin/env python3
"""Lightweight structural validation of the expanded task/scene library.

On the 8 GB notebook this script intentionally performs **no simulation
stepping, no rendering and no AI inference**.  It checks:

* task spec schema + asset/skill/template references + uniqueness,
* each task-scene XML: file integrity, MuJoCo compile (load only),
  camera/light/texture presence, ground-truth bodies present + opaque names,
  table/room bounds, object/fixture placement non-overlap and tabletop height,
  camera bounds, perception config schema/intrinsics,
* deterministic rebuild from saved ``params.json`` (XML hash),
* manifest/schema consistency.

Updates task/task-scene manifest statuses and writes
``library/manifests/validation_report_tasks.json``.  Physics settling, IK,
rendering, SAM 3.1 and full dedicated-PC validation remain future work.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from zion_agent.assetlib import (
    catalog,
    task_schemas,
)
from zion_agent.assetlib import compliance as COMPLIANCE
from zion_agent.assetlib import reachability as REACH
from zion_agent.assetlib import task_library as TL
from zion_agent.assetlib import task_scenes as TS

MAN = ROOT / "library" / "manifests"
SCENES_DIR = ROOT / "library" / "task_scenes"
STATUS = "structurally_validated_compile_only"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_task(task: dict[str, Any]) -> dict[str, Any]:
    problems = list(task_schemas.validate_schema(task, task_schemas.TASK_SPEC_SCHEMA))
    known = {e.id for e in catalog.list_objects()} | {e.id for e in catalog.list_tables()}
    for aid in task.get("required_assets", []) + task.get("fixtures", []):
        if aid not in known:
            problems.append(f"unknown asset {aid}")
    for s in task.get("skills", []):
        if s not in TL.SKILL_TAXONOMY:
            problems.append(f"unknown skill {s}")
    if task.get("environment_template") not in TL.ENV_TEMPLATES:
        problems.append(f"unknown template {task.get('environment_template')}")
    if not task.get("scene_ids"):
        problems.append("no scene variations generated")
    return {"ok": not problems, "problems": problems, "scene_count": len(task.get("scene_ids", []))}


def validate_scene(entry: dict[str, Any], task: dict[str, Any], compile_model: bool = True) -> dict[str, Any]:
    sid = entry["scene_id"]
    d = SCENES_DIR / sid
    problems: list[str] = []
    for fn in ("scene.xml", "params.json", "ground_truth.json", "scene.json", "perception.json"):
        if not (d / fn).is_file():
            problems.append(f"missing {fn}")
    if problems:
        return {"ok": False, "scene_id": sid, "problems": problems}
    xml_path = d / "scene.xml"
    xml_text = xml_path.read_text(encoding="utf-8")
    params = _load(d / "params.json")
    gt = _load(d / "ground_truth.json")
    perception = _load(d / "perception.json")

    # perception config schema
    for err in task_schemas.validate_schema(perception, task_schemas.PERCEPTION_CONFIG_SCHEMA):
        problems.append(f"perception: {err}")
    if perception.get("provider") != "auto" or "never falls back" not in perception.get("provider_policy", "").lower():
        problems.append("perception provider policy must be SAM 3.1-only auto chain")
    if perception.get("ground_truth", {}).get("evaluation_only") is not True:
        problems.append("ground truth must be evaluation_only")
    for cam in perception.get("cameras", []):
        intr = cam.get("intrinsics", {})
        if not all(float(intr.get(k, 0)) > 0 for k in ("fx", "fy", "cx", "cy")):
            problems.append(f"invalid intrinsics for {cam.get('name')}")

    if gt.get("evaluation_only") is not True:
        problems.append("ground_truth.json evaluation_only != true")

    # structural placement checks from params/gt
    room = params["room"]
    W, D, H = (room["dimensions_m"][k] for k in ("width", "depth", "height"))
    tx, ty = float(params["table"]["x"]), float(params["table"]["y"])
    yaw_t = float(params["table"]["yaw_deg"])
    tL, tW, tH = (gt["table"]["dimensions_m"][k] for k in ("length", "width", "height"))
    eff_L, eff_W = (tL, tW) if abs(math.cos(math.radians(yaw_t))) > 0.5 else (tW, tL)
    if abs(tx) + eff_L / 2.0 > W / 2.0 + 1e-6 or abs(ty) + eff_W / 2.0 > D / 2.0 + 1e-6:
        problems.append("table footprint exceeds room interior")
    if tH >= H - 0.2:
        problems.append("table too close to ceiling")
    # required assets present
    present = [o["asset_id"] for o in gt.get("objects", [])] + [f["asset_id"] for f in gt.get("fixtures", [])]
    for aid in task.get("required_assets", []):
        if aid not in present:
            problems.append(f"required asset not placed: {aid}")
    # object/fixture placement within tabletop and non-overlap (AABB)
    placed_boxes = []
    for rec in list(gt.get("objects", [])) + list(gt.get("fixtures", [])):
        lx = float(rec["table_local"]["x"])
        ly = float(rec["table_local"]["y"])
        yaw = float(rec["table_local"]["yaw_deg"])
        dx, dy, _ = rec["dimensions_m"]
        a = math.radians(yaw)
        hx = 0.5 * (dx * abs(math.cos(a)) + dy * abs(math.sin(a)))
        hy = 0.5 * (dx * abs(math.sin(a)) + dy * abs(math.cos(a)))
        if abs(lx) + hx > eff_L / 2.0 + 0.003 or abs(ly) + hy > eff_W / 2.0 + 0.003:
            # Ground truth only stores the 4 eff_L/eff_W swap; use table dims directly
            if abs(lx) + hx > tL / 2.0 + 0.003 or abs(ly) + hy > tW / 2.0 + 0.003:
                problems.append(f"{rec['body_name']} outside tabletop")
        if abs(float(rec["pose"]["z"]) - tH) > 0.01:
            problems.append(f"{rec['body_name']} not on tabletop height")
        for other in placed_boxes:
            if abs(lx - other[0]) < hx + other[2] - 0.002 and abs(ly - other[1]) < hy + other[3] - 0.002:
                problems.append(f"placement overlap {rec['body_name']} & {other[4]}")
        placed_boxes.append((lx, ly, hx, hy, rec["body_name"]))
    for cam in params.get("cameras", []):
        p = cam["pos"]
        if abs(p[0]) > W / 2.0 + 1e-6 or abs(p[1]) > D / 2.0 + 1e-6 or not (0.2 < p[2] < H):
            problems.append(f"camera {cam['name']} outside room bounds")
        if not (10 < float(cam.get("fovy_deg", 0)) < 120):
            problems.append(f"camera {cam['name']} invalid fovy")
    cam_names = [c["name"] for c in params.get("cameras", [])]
    if len(set(cam_names)) != len(cam_names):
        problems.append("duplicate camera names")
    if "cam_robot_pov" not in cam_names:
        problems.append("missing prepared robot POV camera")
    robot_count = int(params.get("robot_count", 1) or 1)
    gt_robot_count = int(gt.get("robot_count", 1) or 1)
    if robot_count != gt_robot_count:
        problems.append(f"robot_count mismatch params={robot_count} gt={gt_robot_count}")
    if robot_count == 2:
        if not gt.get("dual_robot"):
            problems.append("dual scene missing dual_robot flag in ground truth")
        for arm in ("left", "right"):
            if f"cam_robot_pov_{arm}" not in cam_names:
                problems.append(f"dual scene missing cam_robot_pov_{arm}")
        if len(gt.get("robots", [])) != 2:
            problems.append("dual scene must define exactly two robot mounts")
        if not gt.get("dual_roles"):
            problems.append("dual scene missing dual_roles description")
    reach_report = REACH.validate_scene_reachability(params, gt)
    for rissue in reach_report["issues"]:
        problems.append(f"reachability: {rissue}")
    # Force/torque limit metadata must be present for every physics body.
    gt_limits = gt.get("force_limits") or COMPLIANCE.force_limits_for_scene(params)
    for body in list(gt.get("objects", [])) + list(gt.get("fixtures", [])):
        if not body.get("force_limits"):
            problems.append(f"{body.get('body_name')} missing force_limits metadata")
        if f'name="force_limit_N__{body.get("body_name")}"' not in xml_text:
            problems.append(f"{body.get('body_name')} missing force_limit numeric in XML")
    if params.get("reachability", {}).get("ok") is False:
        problems.append("saved params reachability ok=false")
    for c in params.get("cameras", []):
        if c["name"] not in [x["name"] for x in perception.get("cameras", [])]:
            problems.append(f"camera {c['name']} missing from perception config")

    # opaque names / no leakage in XML
    for o in gt.get("objects", []):
        if not o["body_name"].startswith("scene_object_"):
            problems.append(f"non-opaque body name {o['body_name']}")
        if f'body name="{o["body_name"]}"' not in xml_text:
            problems.append(f"body {o['body_name']} missing from XML")
    for f in gt.get("fixtures", []):
        if not f["body_name"].startswith("fixture_"):
            problems.append(f"non-opaque fixture body {f['body_name']}")
        if f'body name="{f["body_name"]}"' not in xml_text:
            problems.append(f"fixture body {f['body_name']} missing from XML")

    # determinism: rebuild XML from saved params
    repro_ok = False
    try:
        xml2, _, _ = TS.build_task_scene(params)
        repro_ok = _sha(xml2) == _sha(xml_text)
        if not repro_ok:
            problems.append("rebuild from saved params differs from saved XML")
    except Exception as exc:
        problems.append(f"reproducibility rebuild failed: {exc}")

    # MuJoCo compile only (no mj_forward/mj_step)
    compile_info: dict[str, Any] = {"ok": False}
    if compile_model:
        os.environ.setdefault("MUJOCO_GL", "egl")
        import mujoco

        try:
            model = mujoco.MjModel.from_xml_path(str(xml_path))
            names = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(model.nbody)}
            cams = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i) for i in range(model.ncam)}
            for bc in [o["body_name"] for o in gt.get("objects", [])] + [
                f["body_name"] for f in gt.get("fixtures", [])
            ]:
                if bc not in names:
                    problems.append(f"body {bc} not in compiled model")
            for cn in cam_names:
                if cn not in cams:
                    problems.append(f"camera {cn} not in compiled model")
            if model.nlight < 1:
                problems.append("no lights in compiled scene")
            if model.ntex < 1:
                problems.append("no textures in compiled scene")
            compile_info = {
                "ok": True,
                "nbody": int(model.nbody),
                "ngeom": int(model.ngeom),
                "ncam": int(model.ncam),
                "nlight": int(model.nlight),
                "ntex": int(model.ntex),
                "nmaterial": int(model.nmat),
            }
        except Exception as exc:
            problems.append(f"mujoco compile failed: {exc}")
    return {
        "ok": not problems,
        "scene_id": sid,
        "task_id": entry.get("task_id"),
        "problems": problems,
        "compile": compile_info,
        "compile_checked": bool(compile_model),
        "physics_stepped": False,
        "reproducible_from_saved_params": repro_ok,
        "object_count": len(gt.get("objects", [])),
        "fixture_count": len(gt.get("fixtures", [])),
        "camera_count": len(params.get("cameras", [])),
        "robot_count": robot_count,
        "dual_robot": robot_count == 2,
        "reachability_checked": True,
        "reachability": {
            "ok": reach_report["ok"],
            "issues": reach_report["issues"],
            "min_neighbor_gap_m": reach_report.get("min_neighbor_gap_m"),
            "workspace_overlap": reach_report.get("workspace_overlap"),
            "method": reach_report.get("method"),
        },
        "inter_robot_static_checked": robot_count == 2,
        "force_limits_checked": True,
        "force_limits_bodies": len(gt_limits),
        "status": STATUS if not problems else "failed",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-compile", action="store_true", help="skip MuJoCo compile (fast metadata check)")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    tasks_doc = _load(MAN / "tasks.json")
    scenes_doc = _load(MAN / "task_scenes.json")
    tasks = tasks_doc["tasks"]
    scenes = scenes_doc["scenes"]
    if args.limit:
        tasks = tasks[: args.limit]
        ids = {t["task_id"] for t in tasks}
        scenes = [s for s in scenes if s["task_id"] in ids]
    task_by_id = {t["task_id"]: t for t in tasks}

    task_results: dict[str, Any] = {}
    scene_results: dict[str, Any] = {}
    errors: list[str] = []
    for t in tasks:
        r = validate_task(t)
        task_results[t["task_id"]] = r
        if not r["ok"]:
            errors.append(f"task {t['task_id']}: {r['problems']}")
    print(f"Validating {len(scenes)} task scenes (compile={not args.no_compile}) ...")
    for i, s in enumerate(scenes):
        r = validate_scene(s, task_by_id.get(s["task_id"], {}), compile_model=not args.no_compile)
        scene_results[s["scene_id"]] = r
        if not r["ok"]:
            errors.append(f"scene {s['scene_id']}: {r['problems']}")
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(scenes)} scenes checked, errors={len(errors)}")
    # update manifests
    for t in tasks:
        t["validation"] = task_results[t["task_id"]]
        t["status"] = STATUS if task_results[t["task_id"]]["ok"] else "failed"
    _write = MAN / "tasks.json"
    tasks_doc["tasks"] = tasks
    _write.write_text(json.dumps(tasks_doc, indent=2), encoding="utf-8")
    for s in scenes:
        s["validation"] = scene_results[s["scene_id"]]
        s["status"] = STATUS if scene_results[s["scene_id"]]["ok"] else "failed"
    scenes_doc["scenes"] = scenes
    (MAN / "task_scenes.json").write_text(json.dumps(scenes_doc, indent=2), encoding="utf-8")

    report = {
        "schema": "zion_agent.assetlib.task_validation_report.v1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "machine": "development notebook (8 GB RAM class)",
        "scope": (
            "structural + deterministic rebuild + MuJoCo compile/load only; "
            "NO physics stepping, NO rendering, NO SAM 3.1/model inference"
        ),
        "compile_checked": not args.no_compile,
        "physics_stepped": False,
        "rendering_checked": False,
        "ai_models_executed": False,
        "reachability_checked": True,
        "inter_robot_static_checked": True,
        "force_limits_checked": True,
        "tasks": task_results,
        "scenes": scene_results,
        "summary": {
            "tasks_total": len(tasks),
            "tasks_ok": sum(1 for r in task_results.values() if r["ok"]),
            "task_scenes_total": len(scenes),
            "task_scenes_ok": sum(1 for r in scene_results.values() if r["ok"]),
            "errors": len(errors),
            "elapsed_s": round(time.time() - t0, 2),
        },
        "errors": errors,
        "ok": not errors,
    }
    (MAN / "validation_report_tasks.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    for e in errors[:30]:
        print("ERR", e)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
