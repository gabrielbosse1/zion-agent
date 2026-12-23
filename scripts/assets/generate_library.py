#!/usr/bin/env python3
"""Generate the procedural room and scene library deterministically.

Creates:
* 12 controlled benchmark scenes (``bench_*``) + 12 rooms,
* 12 randomized rooms (``room_rnd_01`` ...) and 24 randomized scenes
  (two per room, seeds 4000..4023),
* per-scene ``scene.xml``, ``params.json``, ``ground_truth.json``,
  ``scene.json``;
* per-room ``room.xml``, ``room.json`` and manifest entries;
* ``library/manifests/rooms.json``, ``scenes.json`` and ``library.json``.

Run (from repo root)::

    .venv/bin/python scripts/assets/generate_library.py
    .venv/bin/python scripts/assets/generate_library.py --only-benchmarks
    .venv/bin/python scripts/assets/generate_library.py --from-params library/scenes/<id>/params.json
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

from zion_agent.assetlib import catalog
from zion_agent.assetlib import rooms as R
from zion_agent.assetlib import scenes as S

LIB = ROOT / "library"
ROOMS_DIR = LIB / "rooms"
SCENES_DIR = LIB / "scenes"
MAN_DIR = LIB / "manifests"

RANDOM_ROOM_COUNT = 12
RANDOM_SCENES_PER_ROOM = 2


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _strip_room(room: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in room.items() if not k.startswith("_")}
    return out


def write_room(room_params: dict[str, Any], scene_ids: list[str]) -> dict[str, Any]:
    rid = room_params["room_id"]
    d = ROOMS_DIR / rid
    d.mkdir(parents=True, exist_ok=True)
    clean = _strip_room(room_params)
    xml = S.build_room_only_xml(clean)
    (d / "room.xml").write_text(xml, encoding="utf-8")
    (d / "room.json").write_text(json.dumps(clean, indent=2), encoding="utf-8")
    entry = {
        "id": rid,
        "style": clean["style"],
        "seed": clean["seed"],
        "dimensions_m": clean["dimensions_m"],
        "wall_material": clean["wall_material"],
        "floor_material": clean["floor_material"],
        "ceiling_material": clean["ceiling_material"],
        "lighting": clean["lighting"],
        "door": clean.get("door"),
        "window": clean.get("window"),
        "whiteboard": clean.get("whiteboard", False),
        "scenes": sorted(scene_ids),
        "xml": str((d / "room.xml").relative_to(ROOT)),
        "params": str((d / "room.json").relative_to(ROOT)),
        "status": "created",
    }
    (d / "room.json").write_text(json.dumps(clean, indent=2), encoding="utf-8")
    (d / "room_meta.json").write_text(json.dumps(entry, indent=2), encoding="utf-8")
    return entry


def write_scene(params: dict[str, Any]) -> dict[str, Any]:
    sid = params["scene_id"]
    d = SCENES_DIR / sid
    d.mkdir(parents=True, exist_ok=True)
    xml, gt, summary = S.build_scene(params)
    (d / "scene.xml").write_text(xml, encoding="utf-8")
    (d / "params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    (d / "ground_truth.json").write_text(json.dumps(gt, indent=2), encoding="utf-8")
    entry = dict(summary)
    entry.update(
        {
            "schema": "zion_agent.assetlib.scene_manifest.v1",
            "generator_version": S.GENERATOR_VERSION,
            "xml": str((d / "scene.xml").relative_to(ROOT)),
            "params": str((d / "params.json").relative_to(ROOT)),
            "ground_truth": str((d / "ground_truth.json").relative_to(ROOT)),
            "xml_sha256": _sha(xml),
            "params_sha256": _sha(json.dumps(params, sort_keys=True)),
            "status": "created",
            "validation": {},
        }
    )
    (d / "scene.json").write_text(json.dumps(entry, indent=2), encoding="utf-8")
    return entry


def benchmark_params() -> list[dict[str, Any]]:
    out = []
    for sid, spec in S.BENCHMARK_SCENES.items():
        params = S.sample_scene_params(
            seed=spec["seed"],
            scene_id=sid,
            kind="benchmark",
            style=spec["style"],
            room_overrides=spec.get("room_overrides"),
            table_id=spec["table_id"],
            object_entries=spec.get("object_entries"),
            clutter=spec.get("clutter"),
            lighting=spec.get("lighting"),
            near_edge_indices=spec.get("near_edge_indices", ()),
            occlusion_pair=spec.get("occlusion_pair"),
            n_chairs=spec.get("n_chairs", 0),
            floor_props=spec.get("floor_props"),
            include_wide_camera=spec.get("include_wide", True),
            challenges=spec.get("challenges", ()),
            bench_focus=spec.get("focus"),
            label=spec.get("label"),
        )
        out.append(params)
    return out


def random_params() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    room_params_list: list[dict[str, Any]] = []
    scene_params_list: list[dict[str, Any]] = []
    styles = list(R.ROOM_STYLES)
    for i in range(RANDOM_ROOM_COUNT):
        style = styles[i % len(styles)]
        room_seed = 3000 + i
        rid = f"room_rnd_{i + 1:02d}"
        rp = R.sample_room_params(style, room_seed, rid)
        room_params_list.append(rp)
        for j in range(RANDOM_SCENES_PER_ROOM):
            scene_seed = 4000 + 2 * i + j
            sid = f"rnd_{i + 1:02d}_{'ab'[j]}"
            params = S.sample_scene_params(
                seed=scene_seed,
                scene_id=sid,
                kind="random",
                style=style,
                room_params=rp,
                camera_width=640,
                camera_height=480,
                label=f"Randomized {style.replace('_', ' ')} scene {sid}",
            )
            scene_params_list.append(params)
    return room_params_list, scene_params_list


def regenerate_from_params(params_path: Path) -> list[dict[str, Any]]:
    params = json.loads(params_path.read_text(encoding="utf-8"))
    return [write_scene(params)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only-benchmarks", action="store_true")
    ap.add_argument("--only-random", action="store_true")
    ap.add_argument("--scene-id", action="append", default=[])
    ap.add_argument("--from-params", default=None)
    args = ap.parse_args()

    t0 = time.time()
    if args.from_params:
        entries = regenerate_from_params(Path(args.from_params))
        print(f"REGENERATED {len(entries)} scene(s) from {args.from_params}")
        return 0

    params_list: list[dict[str, Any]] = []
    room_params_list: list[dict[str, Any]] = []
    if not args.only_random:
        if not args.scene_id:
            params_list.extend(benchmark_params())
        else:
            for sid in args.scene_id:
                if sid in S.BENCHMARK_SCENES:
                    spec = S.BENCHMARK_SCENES[sid]
                    params_list.append(
                        S.sample_scene_params(
                            seed=spec["seed"],
                            scene_id=sid,
                            kind="benchmark",
                            style=spec["style"],
                            room_overrides=spec.get("room_overrides"),
                            table_id=spec["table_id"],
                            object_entries=spec.get("object_entries"),
                            clutter=spec.get("clutter"),
                            lighting=spec.get("lighting"),
                            near_edge_indices=spec.get("near_edge_indices", ()),
                            occlusion_pair=spec.get("occlusion_pair"),
                            n_chairs=spec.get("n_chairs", 0),
                            floor_props=spec.get("floor_props"),
                            include_wide_camera=spec.get("include_wide", True),
                            challenges=spec.get("challenges", ()),
                            bench_focus=spec.get("focus"),
                            label=spec.get("label"),
                        )
                    )
    if not args.only_benchmarks:
        rp, sp = random_params()
        if not args.scene_id:
            room_params_list.extend(rp)
            params_list.extend(sp)
        else:
            params_list.extend(p for p in sp if p["scene_id"] in args.scene_id)
            used_ids = {p["room"]["room_id"] for p in params_list}
            room_params_list.extend(r for r in rp if r["room_id"] in used_ids)

    scenes_by_room: dict[str, list[str]] = {}
    for p in params_list:
        scenes_by_room.setdefault(p["room"]["room_id"], []).append(p["scene_id"])

    scene_entries = []
    for p in params_list:
        entry = write_scene(p)
        scene_entries.append(entry)
        print(
            f"SCENE {p['scene_id']}: {entry['object_count']} objects, "
            f"table={entry['table_asset']}, room={entry['room_id']}"
        )

    room_entries = []
    for rp in room_params_list:
        rid = rp["room_id"]
        entry = write_room(rp, scenes_by_room.get(rid, []))
        room_entries.append(entry)
    # also write any bench room not in room_params_list
    written = {r["id"] for r in room_entries}
    for p in params_list:
        rid = p["room"]["room_id"]
        if rid not in written:
            room_entries.append(write_room(p["room"], scenes_by_room.get(rid, [])))
            written.add(rid)

    MAN_DIR.mkdir(parents=True, exist_ok=True)
    # merge scene manifests if partial regeneration
    existing_scenes = {}
    if (MAN_DIR / "scenes.json").exists() and (args.scene_id or args.only_benchmarks or args.only_random):
        old = json.loads((MAN_DIR / "scenes.json").read_text())
        existing_scenes = {s["scene_id"]: s for s in old.get("scenes", [])}
    for e in scene_entries:
        existing_scenes[e["scene_id"]] = e
    all_scenes = sorted(existing_scenes.values(), key=lambda s: s["scene_id"])
    (MAN_DIR / "scenes.json").write_text(
        json.dumps(
            {
                "schema": "zion_agent.assetlib.scenes.v1",
                "generator_version": S.GENERATOR_VERSION,
                "count": len(all_scenes),
                "scenes": all_scenes,
            },
            indent=2,
        )
    )

    existing_rooms = {}
    if (MAN_DIR / "rooms.json").exists() and (args.scene_id or args.only_benchmarks or args.only_random):
        old = json.loads((MAN_DIR / "rooms.json").read_text())
        existing_rooms = {r["id"]: r for r in old.get("rooms", [])}
    for e in room_entries:
        existing_rooms[e["id"]] = e
    all_rooms = sorted(existing_rooms.values(), key=lambda r: r["id"])
    (MAN_DIR / "rooms.json").write_text(
        json.dumps(
            {
                "schema": "zion_agent.assetlib.rooms.v1",
                "generator_version": S.GENERATOR_VERSION,
                "count": len(all_rooms),
                "rooms": all_rooms,
            },
            indent=2,
        )
    )

    tables = catalog.load_tables_manifest()
    objects = catalog.load_objects_manifest()
    summary = {
        "schema": "zion_agent.assetlib.library.v1",
        "generator_version": S.GENERATOR_VERSION,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "counts": {
            "tables": tables.get("count", 0),
            "objects": objects.get("count", 0),
            "rooms": len(all_rooms),
            "scenes": len(all_scenes),
            "benchmark_scenes": sum(1 for s in all_scenes if s.get("kind") == "benchmark"),
            "random_scenes": sum(1 for s in all_scenes if s.get("kind") == "random"),
        },
        "manifests": {
            "tables": "library/manifests/tables.json",
            "objects": "library/manifests/objects.json",
            "rooms": "library/manifests/rooms.json",
            "scenes": "library/manifests/scenes.json",
            "external_assets": "library/manifests/external_assets.json",
        },
        "generation_seconds": round(time.time() - t0, 2),
    }
    (MAN_DIR / "library.json").write_text(json.dumps(summary, indent=2))
    print(f"DONE rooms={len(all_rooms)} scenes={len(all_scenes)} in {summary['generation_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
