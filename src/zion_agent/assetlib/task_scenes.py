"""Procedural task-scene parameter sampling and MJCF composition.

Each robotics task from the task library is materialised into multiple concrete
scene variations.  A variation changes room style/dimensions/materials,
work-surface/table asset, lighting preset, camera poses/resolutions, object
placement/orientation, and optional domain distractors.  Scenes reuse the room
shell generator, the asset catalog and the deterministic placement approach of
:mod:`zion_agent.assetlib.scenes`.

Safety/evaluation guarantees preserved from the base library:

* Model-facing geometry has opaque body names (``scene_object_NN``,
  ``fixture_NN``); asset labels/poses/success criteria live only in
  ``ground_truth.json`` marked ``evaluation_only``.
* Cameras include a prepared robot-POV view and 3-5 library views; every scene
  has a separate ``perception.json`` for the SAM 3.1 pipeline (not executed).
* Everything is deterministic from the saved ``params.json``; rebuilding
  produces byte-identical XML.
"""

from __future__ import annotations

import importlib.util
import math
import random
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from . import catalog
from . import compliance as COMPLIANCE
from . import lighting as L
from . import reachability as REACH
from . import rooms as R
from . import scenes as S
from . import task_affordances as AFF
from . import task_library as TL

TASK_SCENE_GENERATOR_VERSION = "1.0.0"
TASK_SCENE_PARAMS_SCHEMA = "zion_agent.task_scene_params.v1"

_DISTRACTOR_POOL = [
    "block_cube_blue",
    "block_cube_red",
    "block_cube_green",
    "block_cube_yellow",
    "screw_m3",
    "screw_m4",
    "cable_tie_pack",
    "parts_tray_small",
    "pencil_wood",
    "marker_pen",
    "sponge_scrub",
    "coin_stack",
    "key_ring",
    "battery_aa",
    "notebook_small",
    "peg_plastic",
    "cylinder_wood",
    "ball_plastic_blue",
    "ball_plastic_red",
    "snack_bar_wrapped",
]


def _quat_yaw(deg: float) -> str:
    a = math.radians(deg) / 2.0
    return f"{math.cos(a):.6f} 0 0 {math.sin(a):.6f}"


def _quat_mul(a: list[float], b: list[float]) -> list[float]:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return [
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ]


def _rot2(x: float, y: float, deg: float) -> tuple[float, float]:
    return S._rot2(x, y, deg)


def _apply_task_staging_plugin(task_id: str, fixtures: list[dict[str, Any]], objects: list[dict[str, Any]]) -> None:
    """Apply an optional task-local staging override module (mutates records)."""
    if not task_id:
        return
    path = Path(__file__).with_name("task_staging") / f"{task_id}.py"
    if not path.is_file():
        return
    spec = importlib.util.spec_from_file_location(f"_staging_plugin_{task_id}", path)
    if spec is None or spec.loader is None:
        return
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fn = getattr(mod, "apply", None)
    if callable(fn):
        fn(fixtures, objects)


def _aabb_half(dx: float, dy: float, yaw: float) -> tuple[float, float]:
    a = math.radians(yaw)
    return (
        0.5 * (dx * abs(math.cos(a)) + dy * abs(math.sin(a))),
        0.5 * (dx * abs(math.sin(a)) + dy * abs(math.cos(a))),
    )


def _overlaps(a: dict[str, Any], b: dict[str, Any], gap: float) -> bool:
    return abs(a["lx"] - b["lx"]) < a["hx"] + b["hx"] + gap and abs(a["ly"] - b["ly"]) < a["hy"] + b["hy"] + gap


def _pack_items(
    table_id: str,
    L: float,
    W: float,
    items: list[dict[str, Any]],
    rng: random.Random,
    margin: float = 0.022,
    gap: float = 0.012,
    reach_mounts: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Place items on a rectangular tabletop with AABB separation and reach checks.

    ``items`` entries have ``asset_id``, ``dims`` (dx, dy, dz), ``static``,
    ``role``, optional ``allowed_arms`` (list of arm ids) and ``index``.
    Every placed item must have its centre inside at least one robot arm's
    conservative workspace envelope (dual scenes use the union, restricted by
    ``allowed_arms`` when specified).  Returns placements with table-local
    coordinates; items that cannot fit/reach are returned with ``placed=False``.
    """
    placed: list[dict[str, Any]] = []
    exclusions = S.TABLE_EXCLUSIONS.get(table_id, [])
    back = S.table_backboard_clearance(table_id)
    W_eff = W - 2.0 * back
    mounts = REACH._mount_local_view(reach_mounts or [])

    if mounts:
        mxs = [float(m.get("local_x", 0.0)) for m in mounts]
        mys = [float(m.get("local_y", 0.0)) for m in mounts]
        rmin_x = max(-L / 2.0, min(mxs) - REACH.LATERAL_LIMIT_M)
        rmax_x = min(L / 2.0, max(mxs) + REACH.LATERAL_LIMIT_M)
        rmin_y = max(-W_eff / 2.0, min(mys) + REACH.FORWARD_MIN_M)
        rmax_y = min(W_eff / 2.0, max(mys) + REACH.MAX_REACH_M)
    else:
        rmin_x, rmax_x, rmin_y, rmax_y = -L / 2.0, L / 2.0, -W_eff / 2.0, W_eff / 2.0

    def _reach_ok(lx: float, ly: float, allowed: list[str] | None) -> bool:
        if not mounts:
            return True
        return REACH.point_reachable(lx, ly, mounts, allowed)

    def valid(
        lx: float, ly: float, hx: float, hy: float, allowed: list[str] | None = None, is_fixture: bool = False
    ) -> bool:
        if abs(lx) + hx > L / 2.0 - margin or abs(ly) + hy > W_eff / 2.0 - margin:
            return False
        if mounts:
            if is_fixture:
                if not REACH.footprint_reachable(lx, ly, hx, hy, mounts, allowed):
                    return False
            elif not _reach_ok(lx, ly, allowed):
                return False
        for ex, ey, ew, ed in exclusions:
            if abs(lx - ex) < ew / 2 + hx + 0.01 and abs(ly - ey) < ed / 2 + hy + 0.01:
                return False
        cand = {"lx": lx, "ly": ly, "hx": hx, "hy": hy}
        for p in placed:
            if _overlaps(cand, p, gap):
                return False
        return True

    order = sorted(
        range(len(items)),
        key=lambda i: (0 if items[i].get("static") else 1, -(items[i]["dims"][0] * items[i]["dims"][1]), i),
    )
    results: dict[int, dict[str, Any]] = {}
    attempts = 0
    for idx in order:
        it = items[idx]
        dx, dy, dz = it["dims"]
        allowed = list(it.get("allowed_arms") or []) or None
        yaw_options = [0.0, 180.0, 90.0, 270.0]
        rng.shuffle(yaw_options)
        if not it.get("static"):
            yaw_options += [round(rng.uniform(0, 360), 2) for _ in range(4)]
        found = None
        n_try = 2600
        for _ in range(n_try):
            yaw = rng.choice(yaw_options)
            hx, hy = _aabb_half(dx, dy, yaw)
            is_static = bool(it.get("static"))
            is_anchor = is_static or max(dx, dy) >= 0.34
            if is_anchor and mounts:
                lo_x = -L / 2 + hx + margin
                hi_x = L / 2 - hx - margin
                lo_y = -W_eff / 2 + hy + margin
                hi_y = W_eff / 2 - hy - margin
            else:
                lo_x = max(-L / 2 + hx + margin, rmin_x + hx)
                hi_x = min(L / 2 - hx - margin, rmax_x - hx)
                lo_y = max(-W_eff / 2 + hy + margin, rmin_y + hy)
                hi_y = min(W_eff / 2 - hy - margin, rmax_y - hy)
            if lo_x > hi_x or lo_y > hi_y:
                continue
            if is_static:
                # Prefer back of the table so fixture volume does not block the
                # robot-facing approach corridor.
                ly = rng.uniform(max(lo_y, hi_y - min(0.10, max(0.01, hi_y - lo_y) * 0.45)), hi_y)
            else:
                ly = rng.uniform(lo_y, hi_y)
            lx = rng.uniform(lo_x, hi_x)
            attempts += 1
            if valid(lx, ly, hx, hy, allowed, is_fixture=is_anchor):
                found = {"lx": lx, "ly": ly, "yaw": yaw, "hx": hx, "hy": hy}
                break
        # deterministic grid fallback
        if found is None:
            for gy in range(28):
                for gx in range(28):
                    is_static = bool(it.get("static"))
                    is_anchor = is_static or max(dx, dy) >= 0.34
                    for yaw in (0.0, 90.0, 180.0, 270.0):
                        hx, hy = _aabb_half(dx, dy, yaw)
                        if is_anchor and mounts:
                            lo_x = -L / 2 + hx + margin
                            hi_x = L / 2 - hx - margin
                            lo_y = -W_eff / 2 + hy + margin
                            hi_y = W_eff / 2 - hy - margin
                        else:
                            lo_x = max(-L / 2 + hx + margin, rmin_x + hx)
                            hi_x = min(L / 2 - hx - margin, rmax_x - hx)
                            lo_y = max(-W_eff / 2 + hy + margin, rmin_y + hy)
                            hi_y = min(W_eff / 2 - hy - margin, rmax_y - hy)
                        if lo_x > hi_x or lo_y > hi_y:
                            continue
                        lx = lo_x + (hi_x - lo_x) * gx / 27.0
                        ly = lo_y + (hi_y - lo_y) * gy / 27.0
                        if valid(lx, ly, hx, hy, allowed, is_fixture=is_anchor):
                            found = {"lx": lx, "ly": ly, "yaw": yaw, "hx": hx, "hy": hy}
                            break
                    if found:
                        break
                if found:
                    break
        if found is None:
            results[idx] = dict(
                it, placed=False, lx=0.0, ly=0.0, yaw=0.0, hx=_aabb_half(dx, dy, 0.0)[0], hy=_aabb_half(dx, dy, 0.0)[1]
            )
            continue
        lx, ly = found["lx"], found["ly"]
        arm_id = REACH.nearest_arm(lx, ly, mounts, allowed) if mounts else "main"
        rec = dict(
            it,
            placed=True,
            lx=round(lx, 4),
            ly=round(ly, 4),
            yaw=round(found["yaw"], 2),
            hx=found["hx"],
            hy=found["hy"],
            arm_id=arm_id,
        )
        if allowed:
            rec["allowed_arms"] = allowed
            rec["assigned_arm"] = arm_id
        placed.append(found)
        results[idx] = rec
    out = [results[i] for i in range(len(items))]
    stats = {
        "attempts": attempts,
        "placed": sum(1 for r in out if r["placed"]),
        "unplaced": [r["asset_id"] for r in out if not r["placed"]],
    }
    out_meta = {"placements": out, "stats": stats}
    return out, out_meta


def _object_entry(asset_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    e = catalog.get_object(asset_id)
    meta = S._asset_meta(e)
    return e, meta


def sample_task_scene_params(
    task: dict[str, Any],
    variation_index: int,
    base_seed: int,
    scene_id: str | None = None,
    n_distractors: int | None = None,
) -> dict[str, Any]:
    """Deterministically sample one scene variation for ``task``.

    ``variation_index`` is 0-based.  The returned dict fully specifies room,
    table, objects (with roles and table-local placements), static fixtures,
    cameras, lighting and prepared perception settings.
    """
    tmpl_name = task["environment_template"]
    tmpl = TL.ENV_TEMPLATES[tmpl_name]
    seed = int(base_seed) + 97 * int(variation_index) + 13 * len(task["task_id"])
    rng = random.Random(seed)
    sid = scene_id or f"{task['task_id']}__v{variation_index + 1:02d}"

    # ---- room style / dimensions
    style_raw = tmpl["styles"][(variation_index + rng.randrange(len(tmpl["styles"]))) % len(tmpl["styles"])]
    style = TL.STYLE_ALIAS.get(style_raw, style_raw)
    if style not in R.ROOM_STYLES:
        style = "lab_room"
    floor_choices = [f for f in tmpl.get("room_floors", []) if f in L.ROOM_MATERIALS] or None
    lighting_choices = [l for l in tmpl.get("lightings", []) if l in L.LIGHTING_CONDITIONS]
    lighting = (
        lighting_choices[(variation_index + rng.randrange(len(lighting_choices))) % len(lighting_choices)]
        if lighting_choices
        else "office_daylight"
    )
    overrides: dict[str, Any] = {"lighting": lighting}
    if floor_choices:
        overrides["floor_material"] = rng.choice(floor_choices)
    # sample a base room, then enforce minimum dimensions for the template
    room = R.sample_room_params(style, seed + 101, f"room_{sid}", overrides=overrides)
    min_w, min_d = tmpl.get("table_min_m", (1.2, 0.65))
    room_dims = room["dimensions_m"]
    room_dims["width"] = round(max(float(room_dims["width"]), min_w + 1.35), 2)
    room_dims["depth"] = round(max(float(room_dims["depth"]), min_d + 1.25), 2)
    room_dims["height"] = round(max(float(room_dims["height"]), 2.6), 2)
    # keep opening offsets inside enlarged rooms
    for opk in ("door", "window"):
        op = room.get(opk)
        if op:
            wall = op["wall"]
            wl = room_dims["width"] if wall in ("front", "back") else room_dims["depth"]
            maxoff = max(0.0, wl / 2.0 - float(op["width_m"]) / 2.0 - 0.4)
            op["offset_m"] = round(max(-maxoff, min(maxoff, float(op["offset_m"]))), 3)

    # ---- table selection (template tables only; enlarge room if needed)
    known_table_ids = {e.id for e in catalog.list_tables()}
    tmpl_tables = [t for t in tmpl["tables"] if t in known_table_ids] or ["proc_packing_table"]
    candidate_tables = []
    for tid in tmpl_tables:
        fits, req = S._table_fits(tid, room, 0.45)
        if fits:
            candidate_tables.append((tid, req))
    if not candidate_tables:
        tid = max(tmpl_tables, key=lambda t: S._table_dims(t)[0] * S._table_dims(t)[1])
        tL0, tW0, _ = S._table_dims(tid)
        room_dims["width"] = round(max(room_dims["width"], tL0 + 1.35), 2)
        room_dims["depth"] = round(max(room_dims["depth"], tW0 + 1.25), 2)
        fits, req = S._table_fits(tid, room, 0.45)
        if not fits:
            room_dims["width"] = round(max(room_dims["width"], tW0 + 1.35), 2)
            room_dims["depth"] = round(max(room_dims["depth"], tL0 + 1.25), 2)
            fits, req = S._table_fits(tid, room, 0.35)
        candidate_tables = [(tid, req)]

    table_pose: dict[str, Any] = {}

    def _setup_table(table_id: str, yaw_req: int) -> tuple[float, float, float, float, float]:
        nonlocal table_pose
        L_, W_, H_ = S._table_dims(table_id)
        if yaw_req == 90:
            yaw_t = 90.0
        elif (
            variation_index % 2 == 1 and style in ("wide_open_room", "storage_room", "lab_room") and rng.random() < 0.25
        ):
            yaw_t = 90.0
        else:
            yaw_t = 0.0
        eff_L, eff_W = (L_, W_) if yaw_t == 0.0 else (W_, L_)
        clr = 0.35
        xmax = max(0.0, room_dims["width"] / 2.0 - eff_L / 2.0 - clr)
        ymax = max(0.0, room_dims["depth"] / 2.0 - eff_W / 2.0 - clr)
        tx_ = round(rng.uniform(-min(xmax, 0.18), min(xmax, 0.18)), 4) if xmax > 0.02 else 0.0
        ty_ = round(rng.uniform(-min(ymax, 0.15), min(ymax, 0.15)), 4) if ymax > 0.02 else 0.0
        table_pose = {"asset_id": table_id, "x": tx_, "y": ty_, "yaw_deg": yaw_t}
        room["_table_pos"] = (tx_, ty_, H_)
        return L_, W_, H_, tx_, ty_

    chosen_table, yaw_req = candidate_tables[
        (variation_index + rng.randrange(len(candidate_tables))) % len(candidate_tables)
    ]
    L_, W_, H_, tx, ty = _setup_table(chosen_table, yaw_req)

    robot_count = int(task.get("robot_count", 1) or 1)
    arm_names = ["left", "right"] if robot_count == 2 else ["main"]

    def _reach_mounts() -> list[dict[str, Any]]:
        return REACH.robot_mounts_for_table(chosen_table, table_pose, robot_count, arm_names=arm_names)

    # Dual-arm assignment map (asset_id -> allowed arm names) from task metadata.
    arm_by_asset: dict[str, list[str]] = {}
    for arm_name, aids in (task.get("dual_arm_assignments") or {}).items():
        for asset_id in aids or []:
            arm_by_asset.setdefault(str(asset_id), [])
            if arm_name not in arm_by_asset[asset_id]:
                arm_by_asset[asset_id].append(arm_name)

    # ---- items: fixtures (static) + dynamic task assets + optional distractors
    fixture_assets = TL.task_fixture_assets(task)
    dynamic_assets = TL.task_dynamic_assets(task)
    # Deduplicate explicit template default fixtures only when task has none and
    # the template's primary fixture is meaningful for the domain.
    if not fixture_assets:
        tmpl_fix = tmpl.get("default_fixtures") or []
        if tmpl_fix and tmpl_fix[0] in {e.id for e in catalog.list_objects()}:
            e = catalog.get_object(tmpl_fix[0])
            if e.data.get("manipulable") is False or e.data.get("category") == "fixture":
                fixture_assets = [tmpl_fix[0]]

    # determine role helper
    asset_categories = {}
    for aid in set(fixture_assets + dynamic_assets):
        e = catalog.get_object(aid)
        asset_categories[aid] = (e.data.get("category"), e.data.get("tags", []), e.data.get("domain"))

    def role_for(aid: str, idx: int, static: bool) -> str:
        if static:
            return "fixture"
        cat, tags, dom = asset_categories.get(aid, (None, [], None))
        if cat == "tools":
            return "tool"
        if cat in ("cables",) or any(t in tags for t in ("cable", "connector", "plug", "wire")):
            return "connector_or_cable"
        if cat in ("computer_hardware", "mechanical", "electronics"):
            return "component"
        return "target" if idx == 0 else "manipulable"

    items: list[dict[str, Any]] = []
    for aid in fixture_assets:
        _, meta = _object_entry(aid)
        dims = S._object_dims(aid)
        items.append(
            {
                "asset_id": aid,
                "dims": dims,
                "mass": meta.get("physical_properties", {}).get("mass_kg_estimate"),
                "static": True,
                "role": "fixture",
                "allowed_arms": arm_by_asset.get(aid),
            }
        )
    for i, aid in enumerate(dynamic_assets):
        _, meta = _object_entry(aid)
        dims = S._object_dims(aid)
        items.append(
            {
                "asset_id": aid,
                "dims": dims,
                "mass": meta.get("physical_properties", {}).get("mass_kg_estimate"),
                "static": False,
                "role": role_for(aid, i, False),
                "allowed_arms": arm_by_asset.get(aid),
            }
        )

    # optional distractors (same domain pool, small enough not to overflow)
    all_ids = {e.id for e in catalog.list_objects()}
    nd = (
        n_distractors
        if n_distractors is not None
        else (0 if variation_index == 0 else (1 if task["difficulty"] <= 3 else 2))
    )
    if task.get("dual_roles"):
        nd = 0
    if str(task.get("task_id") or "") in {
        "din_terminal_tighten_screw_with_precision_driver",
        "elec_insert_eu_plug_into_strip",
        "grab_flat_phone_off_table",
        "hh_003_bottle_pour_into_mug",
        "mech_ball_valve_inline_install",
        "net_insert_ethernet_behind_patch_panel_crowded",
        "nvme_connect_via_cable_to_hub_awkward_rotation",
        "stack_cups_three_high",
    }:
        nd = 0
    nd = min(nd, max(0, 9 - len(items)))
    pool = [a for a in _DISTRACTOR_POOL if a in all_ids and a not in {it["asset_id"] for it in items}]
    rng.shuffle(pool)
    for aid in pool[:nd]:
        _, meta = _object_entry(aid)
        items.append(
            {
                "asset_id": aid,
                "dims": S._object_dims(aid),
                "mass": meta.get("physical_properties", {}).get("mass_kg_estimate"),
                "static": False,
                "role": "distractor",
            }
        )

    placements, pack_meta = _pack_items(chosen_table, L_, W_, items, rng, reach_mounts=_reach_mounts())
    required_ids = set(fixture_assets) | set(dynamic_assets)

    def _missing_required(pls: list[dict[str, Any]]) -> list[str]:
        return [p["asset_id"] for p in pls if (not p["placed"]) and p["asset_id"] in required_ids]

    if _missing_required(placements):
        placements, pack_meta = _pack_items(
            chosen_table, L_, W_, items, rng, margin=0.015, gap=0.014, reach_mounts=_reach_mounts()
        )
    if _missing_required(placements):
        # drop optional distractors, then retry with the template's largest table
        items = [
            it
            for it in items
            if it["asset_id"] not in {p["asset_id"] for p in placements if not p["placed"]}
            or it["asset_id"] in required_ids
        ]
        items = [it for it in items if it.get("static") or it["asset_id"] in required_ids]
        placements, pack_meta = _pack_items(
            chosen_table, L_, W_, items, rng, margin=0.015, gap=0.014, reach_mounts=_reach_mounts()
        )
    if _missing_required(placements):
        # retry with the largest table in the template, enlarging the room if needed
        big = max(tmpl_tables, key=lambda t: S._table_dims(t)[0] * S._table_dims(t)[1])
        bL, bW, _ = S._table_dims(big)
        room_dims["width"] = round(max(room_dims["width"], bL + 1.45), 2)
        room_dims["depth"] = round(max(room_dims["depth"], bW + 1.45), 2)
        fits, req = S._table_fits(big, room, 0.40)
        if not fits:
            room_dims["width"] = round(max(room_dims["width"], bW + 1.45), 2)
            room_dims["depth"] = round(max(room_dims["depth"], bL + 1.45), 2)
            fits, req = S._table_fits(big, room, 0.35)
        chosen_table, yaw_req = big, req
        L_, W_, H_, tx, ty = _setup_table(chosen_table, yaw_req)
        placements, pack_meta = _pack_items(
            chosen_table, L_, W_, items, rng, margin=0.012, gap=0.012, reach_mounts=_reach_mounts()
        )
    if _missing_required(placements):
        # last resort: largest known library table + expanded room
        big = max((e.id for e in catalog.list_tables()), key=lambda t: S._table_dims(t)[0] * S._table_dims(t)[1])
        bL, bW, _ = S._table_dims(big)
        room_dims["width"] = round(max(room_dims["width"], max(bL, bW) + 1.55), 2)
        room_dims["depth"] = round(max(room_dims["depth"], max(bL, bW) + 1.45), 2)
        fits, req = S._table_fits(big, room, 0.35)
        if not fits:
            room_dims["width"] = round(max(room_dims["width"], bL + 1.55), 2)
            room_dims["depth"] = round(max(room_dims["depth"], bW + 1.45), 2)
            fits, req = S._table_fits(big, room, 0.35)
        chosen_table, yaw_req = big, req
        L_, W_, H_, tx, ty = _setup_table(chosen_table, yaw_req)
        placements, pack_meta = _pack_items(
            chosen_table, L_, W_, items, rng, margin=0.010, gap=0.012, reach_mounts=_reach_mounts()
        )

    # Compact task layouts for manipulation scenarios whose default sampled
    # placements sit near the reach boundary: pull every placed item toward
    # its arm mount to a comfortable radius while staying on the tabletop.
    _COMPACT_TASKS = {
        "net_insert_ethernet_behind_patch_panel_crowded",
        "mech_ball_valve_inline_install",
        "hh_003_bottle_pour_into_mug",
        "power_insert_us_plug_wall_outlet",
        "audio_insert_35mm_headphone_plug",
        "nvme_connect_via_cable_to_hub_awkward_rotation",
        "din_terminal_tighten_screw_with_precision_driver",
        "dual_stabilize_hub_insert_usb_cable",
        "dual_stabilize_hub_insert_flash_drive",
        "dual_stabilize_power_strip_insert_plug",
        "dual_hold_chassis_insert_nvme",
        "dual_hold_pcb_press_snapfit_lid",
        "dual_hold_audio_interface_insert_headphone",
        "dual_bimanual_handoff_nvme_orientation",
        "dual_bimanual_handoff_phone_reorient",
    }
    if str(task.get("task_id") or "") in _COMPACT_TASKS:
        import math as _m

        mounts_c = _reach_mounts() or [{"local_x": 0.0, "local_y": -0.44}]
        for p in placements:
            if not p.get("placed"):
                continue
            m = min(
                mounts_c,
                key=lambda mm: _m.hypot(
                    float(p["lx"]) - float(mm.get("local_x", 0.0)), float(p["ly"]) - float(mm.get("local_y", -0.44))
                ),
            )
            mx = float(m.get("local_x", 0.0))
            my = float(m.get("local_y", -0.44))
            dx = float(p["lx"]) - mx
            dy = float(p["ly"]) - my
            rr = _m.hypot(dx, dy)
            max_r = 0.36
            if rr > max_r and rr > 1e-6:
                p["lx"] = mx + dx / rr * max_r
                p["ly"] = my + dy / rr * max_r
            # keep fully on the tabletop with margin
            p["lx"] = max(-L_ / 2.0 + 0.07, min(L_ / 2.0 - 0.07, float(p["lx"])))
            p["ly"] = max(-W_ / 2.0 + 0.075, min(W_ / 2.0 - 0.075, float(p["ly"])))
        if str(task.get("task_id") or "") == "hh_003_bottle_pour_into_mug" and variation_index == 0:
            # Keep the mug in a comfortable right-front reach of the arm with
            # the tray moved aside, so the bottle can be carried upright and
            # tilted about the mouth over the mug without changing gripper roll.
            for p in placements:
                if p.get("asset_id") == "ceramic_mug":
                    p["lx"], p["ly"] = 0.15, -0.12
                elif p.get("asset_id") == "tray_organizer":
                    p["lx"], p["ly"] = -0.20, -0.12

    if str(task.get("task_id") or "") == "din_terminal_tighten_screw_with_precision_driver":
        # Lay the precision driver with its handle on a small holder block near
        # the robot side and shaft pointing away (+Y world) so the arm can
        # approach from above-behind and tip the shaft down into the terminal
        # screw with the wrist in a reachable configuration.
        import math as _m2

        m0 = (_reach_mounts() or [{"local_x": 0.0, "local_y": -0.44}])[0]
        tyaw = _m2.radians(float(table_pose.get("yaw_deg", 0.0)))

        def _w(lx, ly):
            return (
                _m2.cos(tyaw) * lx - _m2.sin(tyaw) * ly + float(table_pose["x"]),
                _m2.sin(tyaw) * lx + _m2.cos(tyaw) * ly + float(table_pose["y"]),
            )

        def _inv(wx, wy):
            dx = wx - float(table_pose["x"])
            dy = wy - float(table_pose["y"])
            return (_m2.cos(tyaw) * dx + _m2.sin(tyaw) * dy, -_m2.sin(tyaw) * dx + _m2.cos(tyaw) * dy)

        bx, by = _w(float(m0.get("local_x", 0.0)), float(m0.get("local_y", -0.44)))
        # Feasible grip location found for top-down roll-180 grasp and the
        # vertical tightening turn near the DIN terminal screw.
        hwx, hwy = bx + 0.2786, by + 0.13
        bwx, bwy = hwx, hwy + 0.04075
        lx, ly = _inv(bwx, bwy)
        for p in placements:
            if p.get("asset_id") == "precision_screwdriver" and p.get("placed"):
                p["lx"], p["ly"] = lx, ly
                p["yaw"] = (90.0 - float(table_pose.get("yaw_deg", 0.0))) % 360.0

    if str(task.get("task_id") or "") == "grab_flat_phone_off_table":
        # Keep the phone fully supported on the round tabletop within a
        # comfortable reach, with its long axis radial so the low-profile
        # width grasp is both feasible and stable.
        for p in placements:
            if p.get("asset_id") == "smartphone_flat":
                p["lx"], p["ly"] = -0.160, -0.200
                p["yaw"] = 120.0
    if str(task.get("task_id") or "") == "stack_cups_three_high":
        # Spread the three cups in a compact reachable arc on the table with
        # the blue base cup centered so nested cup placement is comfortable.
        _CUP_POS = {
            "stacking_cup_blue": (-0.160, -0.150),
            "stacking_cup_red": (-0.300, -0.120),
            "stacking_cup_yellow": (0.170, -0.130),
        }
        for p in placements:
            if p.get("asset_id") in _CUP_POS:
                px, py = _CUP_POS[p["asset_id"]]
                p["lx"], p["ly"] = px, py
    if str(task.get("task_id") or "") == "nvme_connect_via_cable_to_hub_awkward_rotation":
        # Stage the USB-C cable on the open bench away from the raised NVMe
        # enclosure so the horizontal-grip approach is unobstructed; the
        # enclosure sits on a taller bench stand in build_task_scene.
        for p in placements:
            if p.get("asset_id") == "usb_cable_usbc":
                p["lx"], p["ly"] = -0.110, -0.240
                p["yaw"] = 225.0
            elif p.get("asset_id") == "nvme_usb_enclosure":
                p["lx"], p["ly"] = 0.0827, -0.1084
                p["yaw"] = 45.0
    if str(task.get("task_id") or "") == "elec_insert_eu_plug_into_strip":
        # Stage the power strip and EU plug in a comfortable central bench
        # region so the plug can be reoriented vertically and inserted.
        for p in placements:
            if p.get("asset_id") == "power_strip_6outlet":
                p["lx"], p["ly"] = -0.100, -0.120
                p["yaw"] = 0.0
            elif p.get("asset_id") == "power_plug_eu":
                p["lx"], p["ly"] = -0.114, -0.2685
                p["yaw"] = 180.0
    if str(task.get("task_id") or "") == "net_insert_ethernet_behind_patch_panel_crowded":
        # Compact networking layout: all fixtures and cables sit inside the
        # single-arm arch without AABB overlaps, with the switch target near
        # the centre and the blue patch cable staged in front of it.
        _NET_POS = {
            "ethernet_cable_1m": (0.200, -0.240, 0.0),
            "ethernet_cable_red_1m": (0.000, -0.360, 0.0),
            "ethernet_cable_yellow_1m": (-0.550, -0.345, 0.0),
            "network_switch_8port": (-0.150, -0.180, 90.0),
            "patch_panel_12port": (-0.420, 0.040, 90.0),
            "server_rack_cabinet": (0.520, 0.080, 90.0),
        }
        for p in placements:
            if p.get("asset_id") in _NET_POS:
                px, py, pyaw = _NET_POS[p["asset_id"]]
                p["lx"], p["ly"] = px, py
                p["yaw"] = pyaw
    if str(task.get("task_id") or "") == "mech_ball_valve_inline_install":
        # Spread the assembly parts on the open bench away from the mounting
        # jig footprint (previously several parts spawned intersecting the
        # static jig and were violently ejected at reset).
        _VALVE_POS = {
            "mechanical_assembly_jig": (0.30, 0.12, 180.0),
            "valve_ball_handle": (0.0004, -0.2150, 331.0),
            "pipe_segment": (-0.36, -0.26, 13.0),
            "pipe_flange_pair": (0.42, -0.34, 90.0),
            "wrench_adjustable": (0.20, -0.31, 0.0),
            "screw_m6_hex": (0.48, -0.20, 90.0),
        }
        for p in placements:
            if p.get("asset_id") in _VALVE_POS:
                px, py, pyaw = _VALVE_POS[p["asset_id"]]
                p["lx"], p["ly"] = px, py
                p["yaw"] = pyaw
    if str(task.get("task_id") or "") == "elec_insert_eu_plug_into_strip":
        for p in placements:
            if p.get("asset_id") == "electronics_bench_mat":
                p["lx"], p["ly"] = -0.420, 0.160
                p["yaw"] = 0.0
            elif p.get("asset_id") == "power_cable_extension":
                p["lx"], p["ly"] = 0.420, -0.020
                p["yaw"] = 0.0
    if (
        str(task.get("task_id") or "") == "din_terminal_tighten_screw_with_precision_driver"
        and int(variation_index) > 0
    ):
        _DIN_POS = {
            "terminal_block_din_4way": (0.080, -0.140, 0.0),
            "din_rail_section": (-0.150, -0.100, 0.0),
            "precision_screwdriver": (0.250, -0.250, 90.0),
        }
        for p in placements:
            if p.get("asset_id") in _DIN_POS:
                px, py, pyaw = _DIN_POS[p["asset_id"]]
                p["lx"], p["ly"] = px, py
                p["yaw"] = pyaw
    if str(task.get("task_id") or "") == "hh_003_bottle_pour_into_mug":
        _HH_POS = {
            "bottle_water": (0.300, -0.150, 0.0),
            "ceramic_mug": (0.100, -0.160, 0.0),
            "glass_tumbler": (0.100, 0.020, 0.0),
            "tray_organizer": (-0.200, 0.050, 0.0),
        }
        for p in placements:
            if p.get("asset_id") in _HH_POS:
                px, py, pyaw = _HH_POS[p["asset_id"]]
                p["lx"], p["ly"] = px, py
                p["yaw"] = pyaw

    # Explicit cooperative staging for the dual-arm showcase tasks: every
    # manipulated component sits inside the shared workspace reachable by both
    # arms so the left arm can genuinely stabilize/hold while the right arm
    # inserts or transfers, with no impossible cross-bench reaches.
    _DUAL_STAGE: dict[str, dict[str, tuple[float, float, float]]] = {
        "dual_stabilize_hub_insert_usb_cable": {
            "usb_hub_tight_4port": (0.00, -0.20, 90.0),
            "usb_cable_usbc": (0.28, -0.235, 0.0),
            "electronics_bench_mat": (-0.25, 0.12, 0.0),
        },
        "dual_stabilize_hub_insert_flash_drive": {
            "usb_hub_tight_4port": (0.08, -0.20, 90.0),
            "usb_flash_drive": (0.28, -0.235, 0.0),
            "electronics_bench_mat": (-0.25, 0.12, 0.0),
        },
        "dual_stabilize_power_strip_insert_plug": {
            "power_strip_6outlet": (0.048, -0.074, 90.0),
            "power_plug_us": (0.20, -0.28, 90.0),
            "breaker_panel_8way": (-0.35, 0.12, 0.0),
        },
        "dual_hold_audio_interface_insert_headphone": {
            "audio_interface_usb": (-0.10, -0.30, 0.0),
            "headphone_plug_35mm": (0.344, -0.110, 270.0),
            "electronics_bench_mat": (-0.25, 0.12, 0.0),
        },
        "dual_hold_chassis_insert_nvme": {
            "pcb_board_small": (-0.12, -0.22, 0.0),
            "nvme_usb_enclosure": (0.02, -0.20, 180.0),
            "usb_cable_usbc": (0.28, -0.235, 0.0),
            "computer_case_open": (-0.35, 0.15, 180.0),
        },
        "dual_hold_pcb_press_snapfit_lid": {
            "pcb_enclosure_base": (0.264, 0.142, 90.0),
            "pcb_board_small": (-0.10, -0.20, 0.0),
            "pcb_snap_case_lid": (0.37, -0.147, 180.0),
        },
        "dual_bimanual_handoff_phone_reorient": {
            "smartphone_flat": (-0.04, -0.28, 0.0),
            "electronics_bench_mat": (0.24, -0.02, -90.0),
        },
        "dual_bimanual_handoff_nvme_orientation": {
            "nvme_usb_enclosure": (-0.12, -0.19, 30.0),
            "usb_hub_tight_4port": (-0.02, -0.06, 0.0),
            "usb_cable_usbc": (0.35, -0.30, 0.0),
            "computer_case_open": (-0.35, 0.16, 180.0),
        },
    }
    _stage = _DUAL_STAGE.get(str(task.get("task_id") or ""))
    if _stage:
        for p in placements:
            if p.get("asset_id") in _stage:
                lx, ly, yaw = _stage[p["asset_id"]]
                p["lx"], p["ly"], p["yaw"] = float(lx), float(ly), float(yaw)
    objects = []
    fixtures = []
    for p in placements:
        rec = {
            "asset_id": p["asset_id"],
            "role": p["role"],
            "local_x": p["lx"],
            "local_y": p["ly"],
            "yaw_local_deg": p["yaw"],
            "dims_m": [round(float(v), 4) for v in p["dims"]],
            "mass_kg_estimate": p.get("mass"),
            "placed": bool(p["placed"]),
            "arm_id": p.get("arm_id", "main"),
        }
        if p.get("allowed_arms"):
            rec["allowed_arms"] = list(p["allowed_arms"])
            rec["assigned_arm"] = p.get("assigned_arm", p.get("arm_id", "main"))
        if p.get("static"):
            fixtures.append(rec)
        else:
            objects.append(rec)

    # Task-specific physical layout refinement: rotate the charger brick 90 deg
    # so the long cable rests along the supported bench length instead of
    # overhanging the table front edge during insertion.
    if str(task.get("task_id") or "") == "usb_plug_cable_into_charger_brick":
        for rec in fixtures:
            if rec.get("asset_id") == "usb_charger_brick":
                rec["yaw_local_deg"] = (float(rec.get("yaw_local_deg", 0.0)) + 90.0) % 360.0
    if str(task.get("task_id") or "") == "power_insert_us_plug_wall_outlet":
        for rec in fixtures:
            if rec.get("asset_id") == "wall_outlet_duplex":
                rec["yaw_local_deg"] = (float(rec.get("yaw_local_deg", 0.0)) + 180.0) % 360.0
    if str(task.get("task_id") or "") == "usb_plug_cable_into_charger_brick":
        # Stage the charger brick and USB-C cable together in a comfortable
        # central workspace with the plug nose already facing the receptacle.
        for rec in fixtures:
            if rec.get("asset_id") == "usb_charger_brick":
                rec["local_x"], rec["local_y"] = -0.220, -0.220
                rec["yaw_local_deg"] = 90.0
        for rec in objects:
            if rec.get("asset_id") == "usb_cable_usbc":
                rec["local_x"], rec["local_y"] = 0.042, -0.210
                rec["yaw_local_deg"] = 0.0

    _apply_task_staging_plugin(str(task.get("task_id") or ""), fixtures, objects)

    # ---- cameras (library views + prepared robot POV)
    roles = tmpl.get("camera_roles", [])
    width = 640
    height = 480
    cams = S.default_cameras(room, table_pose, rng, include_wide=("room_wide" in roles), width=width, height=height)
    # robot POV camera from the front/side edge of the table
    final_eff_W = W_ if abs(math.cos(math.radians(float(table_pose["yaw_deg"])))) > 0.5 else L_
    cam_pos_local = (tx, ty - (final_eff_W / 2.0 + 0.62), H_ + rng.uniform(0.34, 0.46))
    hx_room = room_dims["width"] / 2.0 - 0.16
    hy_room = room_dims["depth"] / 2.0 - 0.16
    robot_cam = {
        "name": "cam_robot_pov",
        "role": "robot_pov",
        "pos": [
            round(max(-hx_room, min(hx_room, cam_pos_local[0])), 4),
            round(max(-hy_room, min(hy_room, cam_pos_local[1])), 4),
            round(min(room_dims["height"] - 0.15, cam_pos_local[2]), 4),
        ],
        "target": [round(tx, 4), round(ty, 4), round(H_ + 0.04, 4)],
        "fovy_deg": round(rng.uniform(54.0, 62.0), 2),
        "width": width,
        "height": height,
    }
    if math.hypot(robot_cam["pos"][0] - tx, robot_cam["pos"][1] - ty) < 0.50:
        # fall back to oblique view position if room is too narrow
        obl = next((c for c in cams if c["name"] == "cam_oblique"), cams[0])
        robot_cam["pos"] = list(obl["pos"])
    cams.append(robot_cam)
    if robot_count == 2:
        # Per-arm robot POV cameras for coordinated dual-arm observation.
        for mi, m in enumerate(_reach_mounts()):
            arm = str(m.get("arm_id", f"arm{mi + 1}"))
            pose = m["pos"]
            pos = [
                max(-hx_room, min(hx_room, float(pose[0]) + (m.get("local_x", 0.0) * -0.04))),
                max(-hy_room, min(hy_room, float(pose[1]) + 0.06)),
                min(room_dims["height"] - 0.15, float(pose[2]) + 0.54),
            ]
            target_x = tx + float(m.get("local_x", 0.0)) * 0.55
            cams.append(
                {
                    "name": f"cam_robot_pov_{arm}",
                    "role": "robot_pov",
                    "pos": [round(v, 4) for v in pos],
                    "target": [round(target_x, 4), round(ty - 0.02, 4), round(H_ + 0.03, 4)],
                    "fovy_deg": 62.0,
                    "width": width,
                    "height": height,
                }
            )

    challenges = []
    if any(o["role"] == "distractor" for o in objects):
        challenges.append("distractors")
    if variation_index > 0:
        challenges.append("variation_shifted_layout")
    if task["difficulty"] >= 4:
        challenges.append("high_difficulty")
    challenges.extend(
        sorted(set(task.get("tags", [])) & {"narrow", "small", "thin", "occlusion", "cable", "precision"})
    )

    robots = _reach_mounts()
    params = {
        "schema": TASK_SCENE_PARAMS_SCHEMA,
        "generator_version": TASK_SCENE_GENERATOR_VERSION,
        "scene_id": sid,
        "task_id": task["task_id"],
        "variation_index": variation_index,
        "variation_seed": seed,
        "task": {
            "task_id": task["task_id"],
            "title": task["title"],
            "domain": task["domain"],
            "objective": task["objective"],
            "environment_template": tmpl_name,
            "skills": task["skills"],
            "difficulty": task["difficulty"],
            "robot_count": robot_count,
            "initial_state": task["initial_state"],
            "success_criteria": task["success_criteria"],
            "verification": task["verification"],
            "perception_prompts": task["perception_prompts"],
            "variations": task["variations"],
            "safety_notes": task["safety_notes"],
        },
        "seed": seed,
        "base_seed": int(base_seed),
        "label": f"{task['title']} (variation {variation_index + 1})",
        "focus": f"{task['objective']} [variation {variation_index + 1}]",
        "challenges": challenges,
        "room": room,
        "table": table_pose,
        "robot_count": robot_count,
        "dual": robot_count == 2,
        "robots": robots,
        "dual_roles": task.get("dual_roles") if robot_count == 2 else None,
        "objects": objects,
        "fixtures": fixtures,
        "chairs": [],
        "floor_props": [],
        "cameras": cams,
        "lighting": lighting,
        "packing": pack_meta["stats"],
    }
    params["force_limits"] = COMPLIANCE.force_limits_for_scene(params)
    reach = REACH.validate_scene_reachability(params)
    params["reachability"] = {
        "ok": reach["ok"],
        "issues": reach["issues"],
        "robot_count": reach["robot_count"],
        "dual": reach["dual"],
        "robot_arms": reach["robot_arms"],
        "workspace_overlap": reach["workspace_overlap"],
        "min_neighbor_gap_m": reach["min_neighbor_gap_m"],
        "applied_approach_clearance_m": reach["applied_approach_clearance_m"],
        "checked_objects": reach["checked_objects"],
        "checked_fixtures": reach["checked_fixtures"],
        "method": reach["method"],
    }
    return params


# ---------------------------------------------------------------------------
# MJCF composition
# ---------------------------------------------------------------------------
def _key(el: ET.Element) -> tuple[str, str]:
    return el.tag, el.get("name") or el.get("file") or ""


def build_task_scene(params: dict[str, Any]) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Build ``(xml, ground_truth, summary)`` for one task scene variation."""
    room = dict(params["room"])
    table_pose = dict(params["table"])
    tid = table_pose["asset_id"]
    tL, tW, tH = S._table_dims(tid)
    room["_table_pos"] = (float(table_pose["x"]), float(table_pose["y"]), tH)
    rb = R.build_room_shell(room)

    root = ET.Element("mujoco", {"model": f"zion_agent_task_{params['scene_id']}"})
    ET.SubElement(root, "compiler", {"angle": "radian", "meshdir": "../../", "texturedir": "../../"})
    ET.SubElement(
        root,
        "option",
        {
            "timestep": "0.002",
            "iterations": "60",
            "solver": "Newton",
            "integrator": "Euler",
            "gravity": "0 0 -9.81",
        },
    )
    if rb.statistic:
        ET.SubElement(root, "statistic", rb.statistic)
    force_limits = params.get("force_limits") or COMPLIANCE.force_limits_for_scene(params)
    if force_limits:
        custom_el = ET.SubElement(root, "custom")
        for bname, lim in force_limits.items():
            for key, nm in (
                ("max_force_n", "force_limit_N__"),
                ("fragile_force_n", "force_fragile_N__"),
                ("max_torque_nm", "force_torque_limit_Nm__"),
            ):
                if key in lim and lim[key] is not None:
                    ET.SubElement(
                        custom_el,
                        "numeric",
                        {
                            "name": f"{nm}{bname}",
                            "data": f"{float(lim[key]):g}",
                        },
                    )
    root.append(ET.fromstring(L.visual_xml(rb.lighting)))
    asset_el = ET.SubElement(root, "asset")
    seen: set[tuple[str, str]] = set()
    for a in rb.assets:
        k = _key(a)
        if k not in seen:
            seen.add(k)
            asset_el.append(a)
    wb = ET.SubElement(root, "worldbody")
    for el in rb.world:
        wb.append(el)

    def import_asset_xml(xml_path: Path):
        tree = ET.parse(str(xml_path)).getroot()
        src_asset = tree.find("asset")
        if src_asset is not None:
            for ch in src_asset:
                k = _key(ch)
                if k not in seen:
                    seen.add(k)
                    asset_el.append(ch)
        return tree

    # robot mounting pedestals (static; base top at elevation so tabletop is 0.10 m above base)
    gt_robots: list[dict[str, Any]] = []
    robot_mounts = list(params.get("robots") or [])
    if not robot_mounts and params.get("robot_count", 1):
        robot_mounts = REACH.robot_mounts_for_table(tid, table_pose, int(params.get("robot_count", 1)))
    for ri, m in enumerate(robot_mounts, start=1):
        mr = float(m.get("mount_radius_m", REACH.BASE_RADIUS_M))
        elev = float(m.get("elevation_m", tH - REACH.TABLE_Z_ABOVE_BASE_M))
        wx, wy = float(m["pos"][0]), float(m["pos"][1])
        bname = str(m.get("pedestal_body") or f"robot_pedestal_{ri:02d}")
        pb = ET.SubElement(wb, "body", {"name": bname, "pos": f"{wx:.5f} {wy:.5f} 0"})
        col_h = max(0.02, elev - 0.012)
        ET.SubElement(
            pb,
            "geom",
            {
                "name": f"{bname}_column",
                "type": "cylinder",
                "size": f"{max(0.085, mr):.4f} {col_h / 2:.4f}",
                "pos": f"0 0 {col_h / 2:.4f}",
                "material": "env_metal",
                "friction": "0.9 0.01 0.001",
            },
        )
        ET.SubElement(
            pb,
            "geom",
            {
                "name": f"{bname}_foot",
                "type": "box",
                "size": f"{max(0.11, mr + 0.035):.4f} {max(0.11, mr + 0.035):.4f} 0.010",
                "pos": "0 0 0.010",
                "material": "env_plastic_dark",
                "friction": "0.9 0.01 0.001",
            },
        )
        ET.SubElement(
            pb,
            "geom",
            {
                "name": f"{bname}_flange",
                "type": "cylinder",
                "size": f"{max(0.105, mr + 0.03):.4f} 0.008",
                "pos": f"0 0 {elev - 0.008:.4f}",
                "material": "env_metal",
                "friction": "0.9 0.01 0.001",
            },
        )
        gt_robots.append(
            {
                "arm_id": str(m.get("arm_id", f"arm{ri}")),
                "pedestal_body": bname,
                "pose": {"x": round(wx, 5), "y": round(wy, 5), "z": 0.0, "yaw_deg": float(m.get("yaw_deg", 0.0))},
                "base_elevation_m": round(elev, 4),
                "mount_radius_m": mr,
                "reach_radius_m": float(m.get("reach_radius_m", REACH.REACH_RADIUS_M)),
                "table_local": {"x": float(m.get("local_x", 0.0)), "y": float(m.get("local_y", 0.0))},
            }
        )

    # table
    table_entry = catalog.get_table(tid)
    S._asset_meta(table_entry)
    t_tree = import_asset_xml(table_entry.xml_path)
    t_src = t_tree.find("./worldbody/body")
    t_body = ET.SubElement(
        wb,
        "body",
        {
            "name": "table_main",
            "pos": f"{float(table_pose['x']):g} {float(table_pose['y']):g} 0",
            "quat": _quat_yaw(float(table_pose["yaw_deg"])),
        },
    )
    for ch in list(t_src):
        if ch.tag == "geom" and ch.get("name"):
            ch.set("name", f"table_main__{ch.get('name')}")
        t_body.append(ch)

    yaw_t = float(table_pose["yaw_deg"])
    tx, ty = float(table_pose["x"]), float(table_pose["y"])

    def world_xy(lx: float, ly: float) -> tuple[float, float]:
        wx, wy = _rot2(lx, ly, yaw_t)
        return wx + tx, wy + ty

    # static fixtures
    gt_fixtures = []
    for fi, fp in enumerate(params.get("fixtures", []), start=1):
        if fp.get("placed") is False:
            continue
        aid = fp["asset_id"]
        entry = catalog.get_object(aid)
        meta = S._asset_meta(entry)
        tree = import_asset_xml(entry.xml_path)
        src = tree.find("./worldbody/body")
        wx, wy = world_xy(float(fp["local_x"]), float(fp["local_y"]))
        bname = f"fixture_{fi:02d}"
        yaw = (yaw_t + float(fp["yaw_local_deg"])) % 360.0
        b = ET.SubElement(
            wb,
            "body",
            {
                "name": bname,
                "pos": f"{wx:.5f} {wy:.5f} {tH + 0.0008:.5f}",
                "quat": _quat_yaw(yaw),
            },
        )
        for ch in list(src):
            if ch.tag == "inertial":
                continue
            if ch.tag == "geom" and ch.get("name"):
                ch.set("name", f"{bname}__{ch.get('name')}")
            b.append(ch)
        AFF.apply_task_affordances(b, bname, aid, str(params.get("task_id") or ""))
        gt_fixtures.append(
            {
                "body_name": bname,
                "asset_id": aid,
                "label": meta.get("label", aid),
                "role": "fixture",
                "pose": {"x": round(wx, 5), "y": round(wy, 5), "z": round(tH, 5), "yaw_deg": round(yaw, 3)},
                "table_local": {"x": fp["local_x"], "y": fp["local_y"], "yaw_deg": fp["yaw_local_deg"]},
                "dimensions_m": fp["dims_m"],
                "tags": entry.tags,
                "arm_id": fp.get("arm_id", "main"),
                "force_limits": force_limits.get(bname),
            }
        )

    # dynamic objects
    gt_objects = []
    _nvme_riser = None
    for oi, op in enumerate(params.get("objects", []), start=1):
        if op.get("placed") is False:
            continue
        aid = op["asset_id"]
        entry = catalog.get_object(aid)
        meta = S._asset_meta(entry)
        tree = import_asset_xml(entry.xml_path)
        src = tree.find("./worldbody/body")
        wx, wy = world_xy(float(op["local_x"]), float(op["local_y"]))
        wz = tH + 0.0008
        bname = f"scene_object_{oi:02d}"
        yaw = (yaw_t + float(op["yaw_local_deg"])) % 360.0
        body_quat = _quat_yaw(yaw)
        fixed_mount = False
        rest_h = 0.0
        if str(params.get("task_id") or "") == "elec_insert_eu_plug_into_strip" and aid == "power_strip_6outlet":
            # Rest the power strip on its long side so the outlet face is
            # vertical and accessible for straight horizontal EU plug
            # insertion without rotating or sliding the strip.
            wz = tH + 0.0008 + 0.0326
            _hy = math.radians(yaw) / 2.0
            _qy = [math.cos(_hy), 0.0, 0.0, math.sin(_hy)]
            _qr = [math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0]
            _q = _quat_mul(_qy, _qr)
            body_quat = f"{_q[0]:.6f} {_q[1]:.6f} {_q[2]:.6f} {_q[3]:.6f}"
        if (
            str(params.get("task_id") or "") == "din_terminal_tighten_screw_with_precision_driver"
            and aid == "terminal_block_din_4way"
        ):
            # The DIN terminal block is already mounted steady on the bench for
            # the tightening task; this matches the source task's "mount/steady
            # the terminal block" precondition and prevents reaction torque from
            # spinning it while keeping the screw within comfortable arm reach.
            wz = tH + 0.0008
            fixed_mount = True
        elif (
            str(params.get("task_id") or "") == "nvme_connect_via_cable_to_hub_awkward_rotation"
            and aid == "nvme_usb_enclosure"
        ):
            # Mount the enclosure in a fixed bench test holder so its side
            # USB-C port clears the tabletop for horizontal plug insertion.
            wz = wz + 0.100
            fixed_mount = True
            _nvme_riser = (wx, wy, yaw)
        elif (
            str(params.get("task_id") or "") == "din_terminal_tighten_screw_with_precision_driver"
            and aid == "precision_screwdriver"
        ):
            # Small static tool holder raising the driver so the parallel
            # fingers can close on the handle from above without grazing the
            # bench, matching a real bench tool stand.
            rest_h = 0.020
            wz = tH + 0.0008 + rest_h
            hrx, hry = _rot2(-0.04075, 0.0, yaw)
            hrx_w, hry_w = wx + hrx, wy + hry
            # table-local coordinates for the static holder geoms
            slx, sly = _rot2(hrx_w - tx, hry_w - ty, -yaw_t)
            for gname, grp, mat in (
                (f"tool_rest_{oi}_vis", "1", "mat_metal_dark"),
                (f"tool_rest_{oi}_col", "3", "mat_metal_dark"),
            ):
                attrs = {
                    "name": gname,
                    "type": "box",
                    "size": f"0.004 0.015 {rest_h / 2.0:.5f}",
                    "pos": f"{slx:.5f} {sly:.5f} {tH + rest_h / 2.0:.5f}",
                    "material": mat,
                    "group": grp,
                }
                if grp == "3":
                    attrs.update({"contype": "1", "conaffinity": "1", "mass": "0.08", "friction": "0.9 0.01 0.001"})
                else:
                    attrs.update({"contype": "0", "conaffinity": "0", "density": "0"})
                t_body.append(ET.Element("geom", attrs))
        b = ET.SubElement(
            wb,
            "body",
            {
                "name": bname,
                "pos": f"{wx:.5f} {wy:.5f} {wz:.5f}",
                "quat": body_quat,
            },
        )
        if not fixed_mount:
            ET.SubElement(b, "freejoint", {"name": f"joint_{bname}"})
        for ch in list(src):
            if ch.tag == "geom" and ch.get("name"):
                ch.set("name", f"{bname}__{ch.get('name')}")
            b.append(ch)
        AFF.apply_task_affordances(b, bname, aid, str(params.get("task_id") or ""))
        mat = meta.get("material") or ""
        color = catalog.color_family(mat, entry.tags)
        gt_objects.append(
            {
                "body_name": bname,
                "instance_index": oi,
                "asset_id": aid,
                "label": meta.get("label", aid),
                "role": op.get("role"),
                "pose": {"x": round(wx, 5), "y": round(wy, 5), "z": round(tH, 5), "yaw_deg": round(yaw, 3)},
                "table_local": {"x": op["local_x"], "y": op["local_y"], "yaw_deg": op["yaw_local_deg"]},
                "dimensions_m": op["dims_m"],
                "mass_kg_estimate": op.get("mass_kg_estimate"),
                "physical_properties_status": "estimated",
                "color_family": color,
                "category": entry.data.get("category"),
                "domain": entry.data.get("domain"),
                "tags": entry.tags,
                "collision_mode": meta.get("collision", {}).get("mode"),
                "arm_id": op.get("arm_id", "main"),
                "assigned_arm": op.get("assigned_arm"),
                "force_limits": force_limits.get(bname),
            }
        )

    if _nvme_riser is not None:
        rwx, rwy, ryaw = _nvme_riser
        # Offset the support post slightly toward the port side, away from
        # the inline cable grip, while keeping it under the enclosure COM.
        offx, offy = _rot2(-0.010, 0.0, ryaw)
        rbdy = ET.SubElement(
            wb,
            "body",
            {
                "name": "nvme_bench_riser",
                "pos": f"{rwx + offx:.5f} {rwy + offy:.5f} {tH:.5f}",
                "quat": _quat_yaw(ryaw),
            },
        )
        for gname, grp in (("nvme_bench_riser_vis", "1"),):
            attrs = {
                "name": gname,
                "type": "box",
                "size": "0.030 0.012 0.050",
                "pos": "0 0 0.050",
                "material": "mat_metal_dark",
                "group": grp,
                "contype": "0",
                "conaffinity": "0",
                "density": "0",
            }
            rbdy.append(ET.Element("geom", attrs))
    # cameras
    for cam in params.get("cameras", []):
        wb.append(ET.fromstring(L.camera_xml(cam)))

    ET.indent(root, space="  ")
    xml_str = ET.tostring(root, encoding="unicode") + "\n"

    task = params.get("task", {})
    ground_truth = {
        "schema": "zion_agent.task_scene_ground_truth.v1",
        "evaluation_only": True,
        "warning": "Evaluation/debugging only. Never pass to models, tools or agent context; observations come from rendered RGB-D/segmentation cameras.",
        "scene_id": params["scene_id"],
        "task_id": params.get("task_id"),
        "variation_index": params.get("variation_index"),
        "seed": params.get("seed"),
        "room_id": room.get("room_id"),
        "objective": task.get("objective"),
        "success_criteria": task.get("success_criteria", []),
        "verification": task.get("verification"),
        "skills": task.get("skills", []),
        "table": {
            "body_name": "table_main",
            "asset_id": tid,
            "pose": {"x": tx, "y": ty, "z": 0.0, "yaw_deg": yaw_t},
            "dimensions_m": {"length": tL, "width": tW, "height": tH},
        },
        "robot_count": int(params.get("robot_count", len(robot_mounts) or 1)),
        "dual_robot": bool(int(params.get("robot_count", len(robot_mounts) or 1)) == 2),
        "robots": gt_robots,
        "dual_roles": params.get("dual_roles"),
        "objects": gt_objects,
        "fixtures": gt_fixtures,
        "force_limits": force_limits,
        "reachability": params.get("reachability"),
        "cameras": params.get("cameras", []),
        "lighting": params.get("lighting"),
        "challenges": params.get("challenges", []),
    }
    summary = {
        "scene_id": params["scene_id"],
        "task_id": params.get("task_id"),
        "variation_index": params.get("variation_index"),
        "label": params.get("label"),
        "focus": params.get("focus"),
        "seed": params.get("seed"),
        "variation_seed": params.get("variation_seed"),
        "room_id": room.get("room_id"),
        "style": room.get("style"),
        "lighting": params.get("lighting"),
        "table_asset": tid,
        "environment_template": task.get("environment_template"),
        "domain": task.get("domain"),
        "difficulty": task.get("difficulty"),
        "skills": task.get("skills", []),
        "object_count": len(gt_objects),
        "fixture_count": len(gt_fixtures),
        "objects": [o["asset_id"] for o in gt_objects],
        "fixtures": [f["asset_id"] for f in gt_fixtures],
        "cameras": [c["name"] for c in params.get("cameras", [])],
        "camera_specs": params.get("cameras", []),
        "challenges": params.get("challenges", []),
        "room_dimensions_m": room["dimensions_m"],
        "robot_count": int(params.get("robot_count", len(robot_mounts) or 1)),
        "dual_robot": bool(int(params.get("robot_count", len(robot_mounts) or 1)) == 2),
        "robots": [
            {
                "arm_id": r["arm_id"],
                "pedestal_body": r["pedestal_body"],
                "pose": r["pose"],
                "base_elevation_m": r["base_elevation_m"],
            }
            for r in gt_robots
        ],
        "force_limits_count": len(force_limits),
        "reachability": params.get("reachability"),
    }
    return xml_str, ground_truth, summary
