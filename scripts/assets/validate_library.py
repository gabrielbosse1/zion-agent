#!/usr/bin/env python3
"""Run lightweight validation for the whole library and update manifests.

Checks (on the 8 GB notebook, no rendering):
* asset file integrity, OBJ mesh validity, texture validity, dependencies,
  scale/origin sanity, MuJoCo compile, object drop-settle smoke test,
* room compile,
* scene compile, camera/light/asset checks, independent placement overlap and
  bounds checks, initial contact/penetration checks, short physics settle
  smoke test, reproducibility from saved params.

Writes ``library/manifests/validation_report.json`` and updates the
``status``/``validation`` fields of tables/objects/rooms/scenes manifests.
This is *not* visual review or full GPU/physics validation; those remain for
the dedicated PC.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from zion_agent.assetlib import catalog
from zion_agent.assetlib import validation as V

MAN = ROOT / "library" / "manifests"


def main() -> int:
    t0 = time.time()
    print("Validating tables and objects ...")
    assets = V.validate_asset_collection()
    print("Validating rooms ...")
    rooms = V.validate_all_rooms()
    print("Validating scenes ...")
    scenes = V.validate_all_scenes()
    print("Validating robot-ready scenes ...")
    robot_scenes = V.validate_robot_scenes()

    # Update manifests
    for kind, key, res_key in (("tables", "tables", "tables"), ("objects", "objects", "objects")):
        path = MAN / f"{kind}.json"
        data = json.loads(path.read_text())
        for item in data[key]:
            r = assets[res_key].get(item["id"])
            if r is None:
                continue
            item["validation"] = {
                k: r[k]
                for k in (
                    "ok",
                    "problems",
                    "dependencies_ok",
                    "mesh_checks_ok",
                    "mujoco_compile",
                    "scale_plausible",
                    "origin_bottom_center",
                    "physics_drop_smoke",
                )
                if k in r
            }
            item["status"] = r["status"]
        path.write_text(json.dumps(data, indent=2))

    path = MAN / "rooms.json"
    data = json.loads(path.read_text())
    for item in data["rooms"]:
        r = rooms["rooms"].get(item["id"], {})
        item["validation"] = r
        item["status"] = "mujoco_load_validated" if r.get("ok") else "failed"
    path.write_text(json.dumps(data, indent=2))

    path = MAN / "scenes.json"
    data = json.loads(path.read_text())
    for item in data["scenes"]:
        r = scenes["scenes"].get(item["scene_id"], {})
        item["validation"] = r
        item["status"] = "mujoco_load_placement_physics_smoke_validated" if r.get("ok") else "failed"
    path.write_text(json.dumps(data, indent=2))

    # per-asset directories get updated asset.json too
    for e in catalog.list_tables() + catalog.list_objects():
        ap = e.xml_path.parent / "asset.json"
        if ap.exists():
            d = json.loads(ap.read_text())
            source = assets["tables" if e.kind == "table" else "objects"].get(e.id)
            if source:
                d["status"] = source["status"]
                d["validation"] = {
                    k: source[k]
                    for k in (
                        "ok",
                        "problems",
                        "dependencies_ok",
                        "mujoco_compile",
                        "scale_plausible",
                        "physics_drop_smoke",
                    )
                    if k in source
                }
                ap.write_text(json.dumps(d, indent=2))

    report = {
        "schema": "zion_agent.assetlib.validation_report.v1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "machine": "development notebook (CPU/software GL, 8 GB RAM class)",
        "scope": "structural + MuJoCo compile + short physics settle smoke tests; no rendering review, no dedicated-PC validation",
        "assets": assets,
        "rooms": rooms,
        "scenes": scenes,
        "robot_scenes": robot_scenes,
        "summary": {
            "tables_total": len(assets["tables"]),
            "tables_ok": sum(1 for r in assets["tables"].values() if r["ok"]),
            "objects_total": len(assets["objects"]),
            "objects_ok": sum(1 for r in assets["objects"].values() if r["ok"]),
            "rooms_total": len(rooms["rooms"]),
            "rooms_ok": sum(1 for r in rooms["rooms"].values() if r["ok"]),
            "scenes_total": len(scenes["scenes"]),
            "scenes_ok": sum(1 for r in scenes["scenes"].values() if r["ok"]),
            "robot_scenes_total": len(robot_scenes["scenes"]),
            "robot_scenes_ok": sum(1 for r in robot_scenes["scenes"].values() if r["ok"]),
            "elapsed_s": round(time.time() - t0, 2),
        },
        "ok": bool(assets["ok"] and rooms["ok"] and scenes["ok"] and robot_scenes["ok"]),
    }
    (MAN / "validation_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["summary"], indent=2))
    if report["errors"] if "errors" in report else assets["errors"]:
        for e in assets["errors"][:40]:
            print("ERR", e)
    for e in rooms["errors"][:20]:
        print("ERR", e)
    for e in scenes["errors"][:60]:
        print("ERR", e)
    for e in robot_scenes["errors"][:10]:
        print("ERR", e)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
