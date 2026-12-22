"""Procedural scene parameter sampling and MuJoCo scene composition.

Two layers:

* :func:`sample_scene_params` deterministically picks a room, table, valid
  tabletop object placements, optional chairs/floor props, cameras and
  lighting, and returns a fully explicit JSON-serialisable parameter dict.
* :func:`build_scene` turns such a parameter dict into a complete MuJoCo MJCF
  model plus a separate evaluation-only ground-truth dictionary.  The XML uses
  opaque body names (``scene_object_01`` ...) and never embeds asset labels or
  poses; those live only in ``ground_truth.json``.

All geometry/placement rules are deterministic; no simulation rendering or AI
model is needed to generate scenes.
"""

from __future__ import annotations

import math
import random
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Sequence

from . import catalog
from . import lighting as L
from . import rooms as R

GENERATOR_VERSION = "1.0.0"

# Local table coordinates exclusions for raised surface features (cable
# management modules / grommet on the reference conference table).
TABLE_EXCLUSIONS: dict[str, list[tuple[float, float, float, float]]] = {
    "ref_oak_conference_table": [
        (-0.45, 0.0, 0.17, 0.095),
        (0.25, 0.0, 0.17, 0.095),
        (0.62, 0.0, 0.11, 0.08),
    ],
}

STYLE_TABLE_PREFERENCES: dict[str, list[str]] = {
    "office_meeting": [
        "ref_oak_conference_table",
        "var_white_boat_conference",
        "ref_walnut_office_table",
        "var_walnut_long_training_table",
        "var_walnut_rounded_table",
        "ref_white_logo_table",
    ],
    "small_office": [
        "var_oak_small_desk",
        "ref_light_oak_work_table",
        "var_walnut_cafe_square",
        "ref_white_logo_table",
        "var_white_conference_small",
        "var_black_console_table",
    ],
    "lab_room": [
        "var_grey_lab_bench",
        "ref_light_oak_work_table",
        "ref_oak_conference_table",
        "var_oak_sled_training_table",
    ],
    "narrow_room": [
        "var_oak_small_desk",
        "var_black_console_table",
        "var_oak_round_table",
        "var_walnut_cafe_square",
        "ref_white_curved_desk",
        "var_white_conference_small",
    ],
    "wide_open_room": [
        "ref_oak_conference_table",
        "var_white_boat_conference",
        "var_oak_sled_training_table",
        "ref_walnut_office_table",
        "var_walnut_long_training_table",
    ],
    "classroom": [
        "ref_light_oak_work_table",
        "ref_white_logo_table",
        "var_oak_sled_training_table",
        "var_oak_small_desk",
        "var_walnut_long_training_table",
    ],
    "storage_room": ["var_grey_lab_bench", "ref_light_oak_work_table", "var_oak_small_desk", "ref_white_logo_table"],
    "home_dining": [
        "var_oak_round_table",
        "var_white_round_pedestal",
        "var_walnut_rounded_table",
        "var_walnut_cafe_square",
        "ref_white_curved_desk",
    ],
    "dark_studio": [
        "var_black_console_table",
        "ref_walnut_office_table",
        "var_grey_lab_bench",
        "var_black_console_table",
        "ref_white_curved_desk",
    ],
}

DEFAULT_CAMERA_RES = (640, 480)


def _asset_meta(entry: catalog.AssetEntry) -> dict[str, Any]:
    import json

    p = entry.xml_path.parent / "blender_meta.json"
    return json.loads(p.read_text(encoding="utf-8"))


_BACKBOARD_CACHE: dict[str, float] = {}


def table_backboard_clearance(table_id: str) -> float:
    """Extra back-edge keep-out depth (m) for tables with a rear backboard."""
    if table_id in _BACKBOARD_CACHE:
        return _BACKBOARD_CACHE[table_id]
    try:
        entry = catalog.get_table(table_id)
        meta = _asset_meta(entry)
        parts = meta.get("parts", [])
        has = any((p.get("part") == "backboard") or (str(p.get("name", "")).endswith("backboard")) for p in parts)
        # backboard in procedural/Blender tables is ~25 mm thick centered at
        # width/2 - 20 mm, with mounting/shelf lips protruding further inward
        clear = 0.060 if has else 0.0
    except Exception:
        clear = 0.0
    _BACKBOARD_CACHE[table_id] = clear
    return clear


def _table_dims(table_id: str) -> tuple[float, float, float]:
    meta = _asset_meta(catalog.get_table(table_id))
    d = meta["dimensions_m"]
    return float(d["length"]), float(d["width"]), float(d["height"])


def _object_dims(obj_id: str) -> tuple[float, float, float]:
    meta = _asset_meta(catalog.get_object(obj_id))
    d = meta["dimensions_m"]
    return float(d["x"]), float(d["y"]), float(d["z"])


def _rot2(x: float, y: float, deg: float) -> tuple[float, float]:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return x * c - y * s, x * s + y * c


def _quat_yaw(deg: float) -> str:
    a = math.radians(deg) / 2.0
    return f"{math.cos(a):.6f} 0 0 {math.sin(a):.6f}"


# ---------------------------------------------------------------------------
# Table + object placement
# ---------------------------------------------------------------------------


def _table_fits(table_id: str, room: dict[str, Any], clearance: float) -> tuple[bool, int]:
    L, W, _ = _table_dims(table_id)
    rx = room["dimensions_m"]["width"] / 2.0
    ry = room["dimensions_m"]["depth"] / 2.0
    if L / 2 + clearance <= rx and W / 2 + clearance <= ry:
        return True, 0
    if W / 2 + clearance <= rx and L / 2 + clearance <= ry:
        return True, 90
    return False, 0


def _inside_table_shape(
    shape: str, L: float, W: float, corner_r: float, x: float, y: float, hx: float, hy: float, margin: float
) -> bool:
    """Check that a rotated object footprint box (half extents hx, hy) lies on the top."""
    if shape == "round":
        rad = math.sqrt((L / 2.0) ** 2)  # circular radius
        # conservative: farthest footprint corner stays within the disc
        reach = math.hypot(hx, hy)
        return math.hypot(x, y) + reach <= rad - margin
    if shape == "boat":
        ax = max(L / 2.0 - hx - margin, 1e-4)
        ay = max(W / 2.0 - hy - margin, 1e-4)
        return abs(x / ax) ** 2.6 + abs(y / ay) ** 2.0 <= 1.0
    if shape == "curved_cutout":
        Rc = float(corner_r)  # cutout radius stored in corner_radius slot
        # cut-out circle centred at front edge (0, -W/2)
        if math.hypot(x, y + W / 2.0) < Rc + math.hypot(hx, hy) - 0.004:
            return False
    # rounded rectangle (conservative inset)
    if abs(x) + hx > L / 2.0 - margin:
        return False
    if abs(y) + hy > W / 2.0 - margin:
        return False
    return True


def _placement_valid(
    table_id: str,
    shape: str,
    corner_r: float,
    L: float,
    W: float,
    lx: float,
    ly: float,
    dx: float,
    dy: float,
    yaw_local: float,
    placed: list[dict[str, Any]],
    margin: float,
) -> bool:
    a = math.radians(yaw_local)
    hx = (dx * abs(math.cos(a)) + dy * abs(math.sin(a))) / 2.0
    hy = (dx * abs(math.sin(a)) + dy * abs(math.cos(a))) / 2.0
    back = table_backboard_clearance(table_id)
    if not _inside_table_shape(shape, L, W - 2.0 * back, corner_r, lx, ly, hx, hy, margin):
        return False
    # raised-feature exclusions
    for ex, ey, ew, ed in TABLE_EXCLUSIONS.get(table_id, []):
        if abs(lx - ex) < ew / 2 + hx and abs(ly - ey) < ed / 2 + hy:
            return False
    # collision-free with already placed objects (bounding circles)
    r = 0.5 * math.hypot(dx, dy)
    for p in placed:
        rp = 0.5 * math.hypot(p["dims_m"][0], p["dims_m"][1])
        if math.hypot(lx - p["local_x"], ly - p["local_y"]) < r + rp + 0.010:
            return False
    return True


def _sample_object_position(
    table_id: str,
    shape: str,
    corner_r: float,
    L: float,
    W: float,
    dx: float,
    dy: float,
    rng: random.Random,
    placed: list[dict[str, Any]],
    near_edge: bool = False,
) -> tuple[float, float] | None:
    a_half = 0.5 * math.hypot(dx, dy)
    margin = 0.006 if near_edge else 0.025
    for attempt in range(900):
        if near_edge:
            # sample close to one of the long/short edges
            side = rng.choice(("px", "nx", "py", "ny"))
            if side in ("px", "nx"):
                lx = (1 if side == "px" else -1) * (L / 2.0 - a_half - margin - rng.uniform(0.0, 0.01))
                ly = rng.uniform(-W / 2.0 + a_half, W / 2.0 - a_half)
            else:
                ly = (1 if side == "py" else -1) * (W / 2.0 - a_half - margin - rng.uniform(0.0, 0.01))
                lx = rng.uniform(-L / 2.0 + a_half, L / 2.0 - a_half)
        else:
            lx = rng.uniform(-L / 2.0 + margin, L / 2.0 - margin)
            ly = rng.uniform(-W / 2.0 + margin, W / 2.0 - margin)
        yaw = rng.uniform(0.0, 360.0)
        if _placement_valid(table_id, shape, corner_r, L, W, lx, ly, dx, dy, yaw, placed, margin):
            return lx, ly
    return None


def _relaxed_object_position(
    table_id: str,
    shape: str,
    corner_r: float,
    L: float,
    W: float,
    dx: float,
    dy: float,
    rng: random.Random,
    placed: list[dict[str, Any]],
    near_edge: bool = False,
) -> tuple[float, float, float] | None:
    """Position sampler returning (x, y, yaw) with yaw retries."""
    a_half = 0.5 * math.hypot(dx, dy)
    margin = 0.006 if near_edge else 0.020
    for _ in range(2500):
        if near_edge:
            side = rng.choice(("px", "nx", "py", "ny"))
            if side in ("px", "nx"):
                lx = (1 if side == "px" else -1) * (L / 2.0 - a_half - margin - rng.uniform(0.0, 0.008))
                ly = rng.uniform(-W / 2.0 + a_half, W / 2.0 - a_half)
            else:
                ly = (1 if side == "py" else -1) * (W / 2.0 - a_half - margin - rng.uniform(0.0, 0.008))
                lx = rng.uniform(-L / 2.0 + a_half, L / 2.0 - a_half)
        else:
            lx = rng.uniform(-L / 2.0 + margin, L / 2.0 - margin)
            ly = rng.uniform(-W / 2.0 + margin, W / 2.0 - margin)
        yaw = rng.uniform(0.0, 360.0)
        if _placement_valid(table_id, shape, corner_r, L, W, lx, ly, dx, dy, yaw, placed, margin):
            return lx, ly, yaw
    return None


def place_objects(
    table_id: str,
    table_meta: dict[str, Any],
    object_entries: list[tuple[str, str | None]],
    rng: random.Random,
    near_edge_indices: set[int] | None = None,
    occlusion_pair: tuple[int, int] | None = None,
    camera_for_occlusion: dict[str, Any] | None = None,
    table_pose: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Place objects on a tabletop with deterministic rejection sampling.

    ``object_entries`` is a list of ``(asset_id, role)``.  Returns placement
    dicts in **table-local** coordinates (``local_x``, ``local_y``,
    ``yaw_local_deg``), including dimensions/meta needed for world conversion.
    Invalid candidates are skipped; remaining entries are packed greedily
    without overlaps, inside the top boundary and avoiding raised features.
    """
    d = table_meta["dimensions_m"]
    L, W, _H = float(d["length"]), float(d["width"]), float(d["height"])
    shape = table_meta.get("shape", "rounded_rect")
    corner_r = 0.0
    if shape == "curved_cutout":
        # cutout radius stored in specs; fall back to 0.22
        corner_r = 0.22
        # read actual from asset description? specs holds it; use 0.22 default
        spec_path = catalog.REPO_ROOT / "scripts" / "assets" / "specs.py"
        try:
            import sys as _sys

            if str(spec_path.parent) not in _sys.path:
                _sys.path.insert(0, str(spec_path.parent))
            from specs import TABLES as _T

            corner_r = float(_T.get(table_id, {}).get("cutout_radius", 0.22))
        except Exception:
            pass
    placed: list[dict[str, Any]] = []
    near_edge_indices = near_edge_indices or set()
    occ_target = occlusion_pair[0] if occlusion_pair else None
    occ_occluder = occlusion_pair[1] if occlusion_pair else None

    order = list(range(len(object_entries)))
    # Place occluders / normal objects before the target they should occlude,
    # but place the target at its normal time; occluder gets positioned after
    # all other objects using the camera line-of-sight rule.
    for idx in order:
        asset_id, role = object_entries[idx]
        if idx == occ_occluder:
            continue
        if asset_id not in [e.id for e in catalog.list_objects()]:
            continue
        en = catalog.get_object(asset_id)
        meta = _asset_meta(en)
        dx, dy, dz = _object_dims(asset_id)
        near = idx in near_edge_indices
        pos = _relaxed_object_position(table_id, shape, corner_r, L, W, dx, dy, rng, placed, near_edge=near)
        if pos is None:
            continue
        lx, ly, yaw = pos
        placed.append(
            {
                "asset_id": asset_id,
                "role": role,
                "local_x": round(lx, 4),
                "local_y": round(ly, 4),
                "yaw_local_deg": round(yaw, 2),
                "dims_m": [round(dx, 4), round(dy, 4), round(dz, 4)],
                "mass_kg_estimate": meta.get("physical_properties", {}).get("mass_kg_estimate"),
                "index": idx,
            }
        )

    # Occluder placed between the target and the camera along the sight line.
    if occ_occluder is not None and occ_target is not None and camera_for_occlusion:
        tg = next((p for p in placed if p["index"] == occ_target), None)
        if tg is not None:
            # find target asset role/id
            occ_asset = object_entries[occ_occluder][0]
            if occ_asset in [e.id for e in catalog.list_objects()]:
                en = catalog.get_object(occ_asset)
                meta = _asset_meta(en)
                dx, dy, dz = _object_dims(occ_asset)
                tp = table_pose or {"x": 0.0, "y": 0.0, "yaw_deg": 0.0}
                # Convert target local -> world -> direction to camera in table-local
                wx, wy = _rot2(tg["local_x"], tg["local_y"], float(tp["yaw_deg"]))
                wx += float(tp["x"])
                wy += float(tp["y"])
                cpos = camera_for_occlusion["pos"]
                vx, vy = float(cpos[0]) - wx, float(cpos[1]) - wy
                n = math.hypot(vx, vy)
                if n > 1e-4:
                    # convert world direction back into table local
                    lvx, lvy = _rot2(vx / n, vy / n, -float(tp["yaw_deg"]))
                    rt = 0.5 * math.hypot(tg["dims_m"][0], tg["dims_m"][1])
                    ro = 0.5 * math.hypot(dx, dy)
                    for step in (1.0, 1.15, 1.3):
                        dist = (rt + ro + 0.03) * step
                        lx = tg["local_x"] + lvx * dist
                        ly = tg["local_y"] + lvy * dist
                        yaw = rng.uniform(0.0, 360.0)
                        if _placement_valid(table_id, shape, corner_r, L, W, lx, ly, dx, dy, yaw, placed, 0.012):
                            placed.append(
                                {
                                    "asset_id": occ_asset,
                                    "role": "occluder",
                                    "local_x": round(lx, 4),
                                    "local_y": round(ly, 4),
                                    "yaw_local_deg": round(yaw, 2),
                                    "dims_m": [round(dx, 4), round(dy, 4), round(dz, 4)],
                                    "mass_kg_estimate": meta.get("physical_properties", {}).get("mass_kg_estimate"),
                                    "index": occ_occluder,
                                }
                            )
                            break
    placed.sort(key=lambda p: p["index"])
    return placed


def place_chairs(
    room: dict[str, Any],
    table_pose: dict[str, Any],
    table_dims: tuple[float, float],
    rng: random.Random,
    n_chairs: int,
    chair_id: str = "ext_dining_chair_02",
) -> list[dict[str, Any]]:
    """Place up to ``n_chairs`` chairs around a table without collisions."""
    try:
        chair_entry = catalog.get_object(chair_id)
    except KeyError:
        return []
    chair_meta = _asset_meta(chair_entry)
    cdx, cdy, cdz = _object_dims(chair_id)
    # Determine local backrest side from collider metadata (fallback +Y).
    back_sign = 1.0
    for c in chair_meta.get("colliders", []):
        if c.get("name") == "backrest":
            back_sign = 1.0 if float(c["pos"][1]) >= 0 else -1.0
    W = room["dimensions_m"]["width"]
    D = room["dimensions_m"]["depth"]
    hx, hy = W / 2.0, D / 2.0
    L, Wd, _ = _table_dims(table_pose["asset_id"])
    yaw_t = float(table_pose["yaw_deg"])
    tx, ty = float(table_pose["x"]), float(table_pose["y"])
    # Table world-axis half extents
    thx = (L if abs(math.cos(math.radians(yaw_t))) > 0.5 else Wd) / 2.0
    thy = (Wd if abs(math.cos(math.radians(yaw_t))) > 0.5 else L) / 2.0
    # Candidate sides in world coords: (name, chair pos offsets, facing dir to table)
    sides = [
        ("back", (0.0, thy + cdy / 2.0 + 0.12), (0.0, -1.0)),
        ("front", (0.0, -(thy + cdy / 2.0 + 0.12)), (0.0, 1.0)),
        ("right", (thx + cdx / 2.0 + 0.12, 0.0), (-1.0, 0.0)),
        ("left", (-(thx + cdx / 2.0 + 0.12), 0.0), (1.0, 0.0)),
    ]
    # Door zone to avoid blocking doorway
    door = room.get("door")
    chairs: list[dict[str, Any]] = []
    order = list(range(4))
    rng.shuffle(order)
    for si in order:
        if len(chairs) >= n_chairs:
            break
        name, (offx, offy), (fx, fy) = sides[si]
        cx, cy = tx + offx, ty + offy
        # chair rotated bounding footprint (conservative circle)
        cr = 0.5 * math.hypot(cdx, cdy)
        if abs(cx) + cr > hx - 0.08 or abs(cy) + cr > hy - 0.08:
            continue
        # avoid table footprint overlap
        if abs(cx - tx) < thx + 0.5 * cdx + 0.03 and abs(cy - ty) < thy + 0.5 * cdy + 0.03:
            continue
        # avoid collision with other chairs
        ok = True
        for ch in chairs:
            if math.hypot(cx - ch["x"], cy - ch["y"]) < 2 * cr + 0.05:
                ok = False
                break
        if not ok:
            continue
        # avoid door opening area (door swing approximated 1.0 m semicircle at opening)
        if door is not None:
            dw = door["wall"]
            off = float(door["offset_m"])
            if dw == "front":
                dx0, dy0 = off, -hy
            elif dw == "back":
                dx0, dy0 = off, hy
            elif dw == "left":
                dx0, dy0 = -hx, off
            else:
                dx0, dy0 = hx, off
            if math.hypot(cx - dx0, cy - dy0) < 1.15:
                continue
        # yaw so chair front (local (0, -back_sign)) faces table direction (fx, fy)
        s = back_sign
        yaw = math.degrees(math.atan2(s * fx, -s * fy)) % 360.0
        chairs.append(
            {
                "asset_id": chair_id,
                "x": round(cx, 4),
                "y": round(cy, 4),
                "z": 0.0,
                "yaw_deg": round(yaw, 2),
                "side": name,
            }
        )
    return chairs


def place_floor_prop(
    room: dict[str, Any],
    table_pose: dict[str, Any],
    table_dims: tuple[float, float],
    occupied: list[dict[str, Any]],
    rng: random.Random,
    asset_id: str,
) -> dict[str, Any] | None:
    """Place a static floor prop near a wall, clear of table/chairs/door."""
    try:
        _ = catalog.get_object(asset_id)
    except KeyError:
        return None
    dx, dy, dz = _object_dims(asset_id)
    W = room["dimensions_m"]["width"]
    D = room["dimensions_m"]["depth"]
    hx, hy = W / 2.0, D / 2.0
    L, Wd = table_dims[0], table_dims[1]
    tx, ty = float(table_pose["x"]), float(table_pose["y"])
    thx, thy = L / 2.0, Wd / 2.0
    r = 0.5 * math.hypot(dx, dy)
    candidates = []
    for side in ("back", "left", "right", "front"):
        for t in (-0.35, -0.15, 0.0, 0.15, 0.35):
            if side == "back":
                cx, cy = t * W, hy - dy / 2.0 - 0.06
            elif side == "front":
                cx, cy = t * W, -(hy - dy / 2.0 - 0.06)
            elif side == "left":
                cx, cy = -(hx - dx / 2.0 - 0.06), t * D
            else:
                cx, cy = hx - dx / 2.0 - 0.06, t * D
            candidates.append((cx, cy))
    rng.shuffle(candidates)
    door = room.get("door")
    for cx, cy in candidates:
        if abs(cx) + dx / 2.0 > hx - 0.04 or abs(cy) + dy / 2.0 > hy - 0.04:
            continue
        # AABB clearance from table
        if abs(cx - tx) < thx + dx / 2.0 + 0.15 and abs(cy - ty) < thy + dy / 2.0 + 0.15:
            continue
        bad = False
        for ob in occupied:
            if math.hypot(cx - ob["x"], cy - ob["y"]) < r + ob.get("r", 0.25) + 0.12:
                bad = True
                break
        if bad:
            continue
        if door is not None:
            dw = door["wall"]
            off = float(door["offset_m"])
            dx0, dy0 = {"front": (off, -hy), "back": (off, hy), "left": (-hx, off), "right": (hx, off)}[dw]
            if math.hypot(cx - dx0, cy - dy0) < 1.2:
                continue
        return {
            "asset_id": asset_id,
            "x": round(cx, 4),
            "y": round(cy, 4),
            "z": 0.0,
            "yaw_deg": round(rng.uniform(0, 360), 2),
            "r": round(r, 4),
        }
    return None


# ---------------------------------------------------------------------------
# Cameras
# ---------------------------------------------------------------------------


def default_cameras(
    room: dict[str, Any],
    table_pose: dict[str, Any],
    rng: random.Random,
    include_wide: bool = True,
    width: int = 640,
    height: int = 480,
) -> list[dict[str, Any]]:
    """Generate 3-4 valid cameras inside the room watching the table."""
    W = room["dimensions_m"]["width"]
    D = room["dimensions_m"]["depth"]
    H = room["dimensions_m"]["height"]
    hx, hy = W / 2.0, D / 2.0
    tx, ty = float(table_pose["x"]), float(table_pose["y"])
    L, Wd, th = _table_dims(table_pose["asset_id"])
    half_diag = 0.5 * math.hypot(L, Wd)
    margin = 0.16

    def clamp_room(p):
        return [
            max(-hx + margin, min(hx - margin, p[0])),
            max(-hy + margin, min(hy - margin, p[1])),
            max(0.35, min(H - 0.15, p[2])),
        ]

    cams = []
    # Overhead
    oh = min(H - 0.18, th + rng.uniform(1.05, 1.22))
    cams.append(
        {
            "name": "cam_overhead",
            "role": "overhead_table",
            "pos": [round(tx + rng.uniform(-0.04, 0.04), 4), round(ty + rng.uniform(-0.04, 0.04), 4), round(oh, 4)],
            "target": [tx, ty, round(th + 0.02, 4)],
            "fovy_deg": round(rng.uniform(50.0, 58.0), 2),
            "width": width,
            "height": height,
        }
    )

    # Oblique front view.  For tables with a rear backboard keep the review
    # cameras on the front (-local-Y) side so the backboard never blocks the
    # tabletop view.
    if table_backboard_clearance(table_pose["asset_id"]) > 0.0:
        base_angle = float(table_pose.get("yaw_deg", 0.0)) - 90.0 + rng.uniform(-55.0, 55.0)
        base_angle %= 360.0
    else:
        base_angle = rng.uniform(0.0, 360.0)
    ang = math.radians(base_angle)
    dist = max(half_diag + 0.55, rng.uniform(1.25, 1.65))
    p = clamp_room([tx + dist * math.cos(ang), ty + dist * math.sin(ang), th + rng.uniform(0.50, 0.72)])
    # keep camera off the table volume
    if math.hypot(p[0] - tx, p[1] - ty) < half_diag + 0.30:
        p = clamp_room(
            [tx + (half_diag + 0.55) * math.cos(ang), ty + (half_diag + 0.55) * math.sin(ang), max(p[2], th + 0.65)]
        )
    cams.append(
        {
            "name": "cam_oblique",
            "role": "table_oblique",
            "pos": [round(v, 4) for v in p],
            "target": [tx, ty, round(th + 0.03, 4)],
            "fovy_deg": round(rng.uniform(50.0, 60.0), 2),
            "width": width,
            "height": height,
        }
    )

    # Corner close-up
    ang2 = math.radians(base_angle + rng.choice([60.0, -60.0, 75.0, -75.0, 90.0]))
    dist2 = max(half_diag + 0.25, rng.uniform(0.85, 1.15))
    p2 = clamp_room([tx + dist2 * math.cos(ang2), ty + dist2 * math.sin(ang2), th + rng.uniform(0.36, 0.55)])
    if math.hypot(p2[0] - tx, p2[1] - ty) < half_diag + 0.18:
        p2 = clamp_room(
            [tx + (half_diag + 0.28) * math.cos(ang2), ty + (half_diag + 0.28) * math.sin(ang2), max(p2[2], th + 0.45)]
        )
    cams.append(
        {
            "name": "cam_corner_close",
            "role": "table_closeup",
            "pos": [round(v, 4) for v in p2],
            "target": [tx, ty, round(th + 0.05, 4)],
            "fovy_deg": round(rng.uniform(44.0, 52.0), 2),
            "width": width,
            "height": height,
        }
    )

    if include_wide:
        sx = rng.choice([-1, 1])
        sy = rng.choice([-1, 1])
        pw = clamp_room([sx * (hx - 0.42), sy * (hy - 0.42), min(H - 0.22, rng.uniform(1.75, 2.0))])
        cams.append(
            {
                "name": "cam_room_wide",
                "role": "room_wide",
                "pos": [round(v, 4) for v in pw],
                "target": [tx, ty, round(min(0.75, th * 0.9), 4)],
                "fovy_deg": round(rng.uniform(64.0, 74.0), 2),
                "width": width,
                "height": height,
            }
        )
    return cams


# ---------------------------------------------------------------------------
# Scene parameter sampling
# ---------------------------------------------------------------------------


def sample_scene_params(
    seed: int,
    scene_id: str,
    kind: str = "random",
    style: str | None = None,
    room_params: dict[str, Any] | None = None,
    table_id: str | None = None,
    object_entries: Sequence[Sequence[str] | str] | None = None,
    clutter: float | None = None,
    lighting: str | None = None,
    near_edge_indices: Sequence[int] = (),
    occlusion_pair: tuple[int, int] | None = None,
    n_chairs: int | None = None,
    floor_props: Sequence[str] | None = None,
    include_wide_camera: bool = True,
    room_overrides: dict[str, Any] | None = None,
    camera_width: int = 640,
    camera_height: int = 480,
    challenges: Sequence[str] = (),
    bench_focus: str | None = None,
    label: str | None = None,
) -> dict[str, Any]:
    """Deterministically sample a complete scene parameter dictionary.

    ``object_entries`` may contain asset-id strings or ``(asset_id, role)``
    pairs; duplicates are allowed (instances are numbered).  When omitted, a
    varied set is sampled from the manipulable object catalog according to
    ``clutter`` and perception-challenge flags.
    """
    rng = random.Random(int(seed))
    if room_params is None:
        style = style or rng.choice(R.ROOM_STYLES)
        room_seed = int(seed) + 101
        room_params = R.sample_room_params(style, room_seed, f"room_{scene_id}", overrides=room_overrides)
    else:
        room_params = dict(room_params)
        style = style or room_params["style"]
    if lighting:
        room_params["lighting"] = lighting
    room = room_params

    # ---- table selection & pose
    all_tables = [e.id for e in catalog.list_tables()]
    clr_candidates = [0.55, 0.45, 0.35, 0.25]
    chosen_table = table_id
    yaw_req = 0
    if chosen_table is None:
        prefs = [t for t in STYLE_TABLE_PREFERENCES.get(style, []) if t in all_tables]
        prefs = list(dict.fromkeys(prefs))
        pool = prefs + [t for t in all_tables if t not in prefs]
        for clr in clr_candidates:
            fitting = []
            for t in pool:
                fits, req = _table_fits(t, room, clr)
                if fits:
                    fitting.append((t, req))
            if fitting:
                # Prefer style preferences but allow all; weight first 4 higher.
                weights = [1.0 if idx < max(2, len(prefs)) else 0.35 for idx in range(len(fitting))]
                chosen_table, yaw_req = rng.choices(fitting, weights=weights, k=1)[0]
                break
        if chosen_table is None:
            chosen_table = "var_walnut_cafe_square"
            yaw_req = 0
    else:
        fit0, req0 = _table_fits(chosen_table, room, 0.15)
        if not fit0:
            raise ValueError(f"Table {chosen_table} does not fit room {room['room_id']}")
        yaw_req = req0

    L, Wd, H = _table_dims(chosen_table)
    # Choose yaw: fixed required orientation or random 0/90
    if table_id is not None:
        yaw_t = float(yaw_req)
    else:
        yaw_t = float(yaw_req if yaw_req == 90 else rng.choice([0.0, 0.0, 90.0]))
    eff_L, eff_W = (L, Wd) if yaw_t in (0.0, 180.0) else (Wd, L)
    clr = 0.50
    while clr > 0.2 and (
        eff_L / 2 + clr > room["dimensions_m"]["width"] / 2.0 - 0.05
        or eff_W / 2 + clr > room["dimensions_m"]["depth"] / 2.0 - 0.05
    ):
        clr -= 0.05
    clr = max(0.12, clr)
    xmax = max(0.0, room["dimensions_m"]["width"] / 2.0 - eff_L / 2.0 - clr)
    ymax = max(0.0, room["dimensions_m"]["depth"] / 2.0 - eff_W / 2.0 - clr)
    tx = round(rng.uniform(-xmax, xmax) if xmax > 0.02 else 0.0, 4)
    ty = round(rng.uniform(-ymax, ymax) if ymax > 0.02 else 0.0, 4)
    if table_id is not None:
        # reference/benchmark tables centered unless room is too narrow to center
        tx = round(max(-xmax, min(xmax, rng.uniform(-0.15, 0.15) if xmax > 0.2 else 0.0)), 4)
        ty = round(max(-ymax, min(ymax, rng.uniform(-0.12, 0.12) if ymax > 0.2 else 0.0)), 4)
    table_pose = {"asset_id": chosen_table, "x": tx, "y": ty, "yaw_deg": yaw_t}
    room["_table_pos"] = (tx, ty, H)

    # ---- object selection
    table_meta = _asset_meta(catalog.get_table(chosen_table))
    catalog_ids = [e.id for e in catalog.list_manipulable_objects()]
    obj_meta_by_id = {e.id: _asset_meta(e) for e in catalog.list_manipulable_objects()}
    color_by_id = {}
    for e in catalog.list_manipulable_objects():
        meta = obj_meta_by_id[e.id]
        mat = meta.get("material") or (meta.get("materials") or {}).get("name", "")
        color_by_id[e.id] = catalog.color_family(mat, e.tags)

    challenges = list(challenges or [])
    entries: list[tuple[str, str | None]] = []
    near_edge: set[int] = set()
    occ_pair = occlusion_pair
    if object_entries is not None:
        for ent in object_entries:
            if isinstance(ent, str):
                entries.append((ent, None))
            else:
                entries.append((str(ent[0]), str(ent[1]) if len(ent) > 1 and ent[1] else None))
    else:
        clutter_v = clutter if clutter is not None else rng.uniform(0.25, 0.85)
        clutter_v = max(0.0, min(1.0, float(clutter_v)))
        count = max(2, round(2 + clutter_v * 8))
        count = min(count, len(catalog_ids))
        want_similar = ("similar_color" in challenges) or (not challenges and rng.random() < 0.35)
        want_thin = ("thin" in challenges) or (not challenges and rng.random() < 0.45)
        want_occ = ("occlusion" in challenges) or (not challenges and rng.random() < 0.35)
        want_edge = ("near_edge" in challenges) or (not challenges and rng.random() < 0.4)
        want_dark = ("dark_reflective" in challenges) or (not challenges and rng.random() < 0.3)
        picked: list[str] = []
        # large occluder candidates
        large_ids = [i for i in catalog_ids if max(_object_dims(i)[:2]) >= 0.15]
        thin_ids = [
            i for i in catalog_ids if "thin" in (catalog.get_object(i).tags) or max(_object_dims(i)[2], 0.01) <= 0.012
        ]
        dark_ids = [i for i in catalog_ids if color_by_id.get(i) == "dark"]
        if want_occ and large_ids:
            occ = rng.choice(large_ids)
            picked.append(occ)
        if want_thin and thin_ids:
            t = rng.choice(thin_ids)
            if t not in picked:
                picked.append(t)
        if want_dark and dark_ids:
            d = rng.choice(dark_ids)
            if d not in picked:
                picked.append(d)
        if want_similar:
            fams = {}
            for i in catalog_ids:
                fams.setdefault(color_by_id[i], []).append(i)
            fam_multi = [f for f, ids in fams.items() if len(ids) >= 2 and f not in ("other",)]
            if fam_multi:
                fam = rng.choice(fam_multi)
                sim = rng.sample(fams[fam], min(len(fams[fam]), rng.choice([2, 3])))
                for s in sim:
                    if s not in picked:
                        picked.append(s)
        remaining = [i for i in catalog_ids if i not in picked]
        rng.shuffle(remaining)
        for i in remaining:
            if len(picked) >= count:
                break
            picked.append(i)
        picked = picked[: max(count, len([p for p in picked]))]
        for i, aid in enumerate(picked):
            role = None
            if want_occ and i == 0 and aid in large_ids:
                role = "occluder"
            entries.append((aid, role))
        if want_occ and len(entries) >= 3:
            # choose a later small target for the occluder at index 0
            tgt = None
            for i in range(1, len(entries)):
                aid = entries[i][0]
                if aid in catalog_ids:
                    dx_i, dy_i, _ = _object_dims(aid)
                    if 0.5 * math.hypot(dx_i, dy_i) < 0.10:
                        tgt = i
                        break
            if tgt is None:
                tgt = len(entries) - 1
            occ_pair = (tgt, 0)
            entries[tgt] = (entries[tgt][0], "occlusion_target")
        if want_edge and entries:
            k = min(len(entries), rng.choice([1, 2]))
            for idx in rng.sample(range(len(entries)), k):
                if idx != (occ_pair[1] if occ_pair else -1):
                    near_edge.add(idx)
        challenges = list(
            dict.fromkeys(
                challenges
                + [
                    c
                    for c, on in (
                        ("similar_color", want_similar),
                        ("thin", want_thin),
                        ("occlusion", want_occ),
                        ("near_edge", want_edge),
                        ("dark_reflective", want_dark),
                    )
                    if on
                ]
            )
        )

    if near_edge_indices:
        near_edge |= set(int(i) for i in near_edge_indices)

    # Generate base cameras first so occlusion can use the oblique view.
    pre_cams = default_cameras(
        room, table_pose, rng, include_wide=include_wide_camera, width=camera_width, height=camera_height
    )
    oblique_cam = next((c for c in pre_cams if c["name"] == "cam_oblique"), pre_cams[0])
    placed = place_objects(
        chosen_table,
        table_meta,
        entries,
        rng,
        near_edge_indices=near_edge,
        occlusion_pair=occ_pair,
        camera_for_occlusion=oblique_cam,
        table_pose=table_pose,
    )

    # Roles for near-edge objects
    for p in placed:
        if p["index"] in near_edge and p["role"] is None:
            p["role"] = "near_edge"
        elif p["index"] in near_edge and p["role"] not in ("occluder",):
            p["role"] = "near_edge"

    # ---- chairs
    if n_chairs is None:
        if kind == "benchmark":
            n_chairs = 0
        else:
            n_chairs = rng.choice([0, 1, 1, 2])
    chairs = place_chairs(room, table_pose, (L, Wd), rng, int(n_chairs))

    # ---- floor props
    props = []
    prop_ids = list(floor_props) if floor_props is not None else []
    if floor_props is None and kind == "random" and rng.random() < 0.55:
        cand = [
            i for i in ("ext_cardboard_box_01", "ext_plastic_container") if i in [e.id for e in catalog.list_objects()]
        ]
        if cand:
            prop_ids = [rng.choice(cand)]
    occupied = [{"x": c["x"], "y": c["y"], "r": 0.32} for c in chairs]
    for pid in prop_ids:
        fp = place_floor_prop(room, table_pose, (L, Wd), occupied, rng, pid)
        if fp is not None:
            props.append(fp)
            occupied.append({"x": fp["x"], "y": fp["y"], "r": fp["r"]})

    cameras = pre_cams
    return {
        "schema": "zion_agent.assetlib.scene_params.v1",
        "generator_version": GENERATOR_VERSION,
        "scene_id": scene_id,
        "kind": kind,
        "label": label or scene_id,
        "focus": bench_focus,
        "seed": int(seed),
        "challenges": challenges,
        "room": room,
        "table": table_pose,
        "objects": placed,
        "chairs": chairs,
        "floor_props": props,
        "cameras": cameras,
        "lighting": room["lighting"],
    }


# ---------------------------------------------------------------------------
# MJCF scene composition
# ---------------------------------------------------------------------------


def _asset_key(el: ET.Element) -> tuple[str, str]:
    name = el.get("name") or el.get("file") or ""
    return el.tag, name


def _merge_asset(root: ET.Element, asset_el: ET.Element, seen: set[tuple[str, str]]):
    for child in asset_el:
        key = _asset_key(child)
        if key in seen:
            continue
        seen.add(key)
        root.append(child)


def build_scene(params: dict[str, Any]) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Build a complete scene MJCF from explicit parameters.

    Returns ``(xml_string, ground_truth, summary)``.  ``ground_truth`` is
    evaluation-only and is never embedded in the MJCF; body names in the XML
    are opaque (``scene_object_01`` ...).
    """
    room = dict(params["room"])
    table_pose = dict(params["table"])
    tid = table_pose["asset_id"]
    tL, tW, tH = _table_dims(tid)
    room["_table_pos"] = (float(table_pose["x"]), float(table_pose["y"]), tH)
    room_build = R.build_room_shell(room)

    root = ET.Element("mujoco", {"model": f"zion_agent_library_{params['scene_id']}"})
    ET.SubElement(
        root,
        "compiler",
        {
            "angle": "radian",
            "meshdir": "../../",
            "texturedir": "../../",
        },
    )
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
    if room_build.statistic:
        ET.SubElement(root, "statistic", room_build.statistic)
    root.append(ET.fromstring(L.visual_xml(room_build.lighting)))
    asset_el = ET.SubElement(root, "asset")
    seen: set[tuple[str, str]] = set()
    # room_build.assets are individual <texture>/<material> elements
    for a in room_build.assets:
        key = _asset_key(a)
        if key in seen:
            continue
        seen.add(key)
        asset_el.append(a)

    wb = ET.SubElement(root, "worldbody")
    for el in room_build.world:
        wb.append(el)

    # helper to append asset XML's <asset> children into scene asset
    def import_asset_xml(xml_path: Path):
        tree = ET.parse(str(xml_path)).getroot()
        src_asset = tree.find("asset")
        if src_asset is not None:
            for ch in src_asset:
                key = _asset_key(ch)
                if key not in seen:
                    seen.add(key)
                    asset_el.append(ch)
        return tree

    # ---- table
    table_entry = catalog.get_table(tid)
    table_meta = _asset_meta(table_entry)
    t_tree = import_asset_xml(table_entry.xml_path)
    t_src_body = t_tree.find("./worldbody/body")
    t_body = ET.SubElement(
        wb,
        "body",
        {
            "name": "table_main",
            "pos": f"{table_pose['x']:g} {table_pose['y']:g} 0",
            "quat": _quat_yaw(float(table_pose["yaw_deg"])),
        },
    )
    for ch in list(t_src_body):
        if ch.tag == "geom" and ch.get("name"):
            ch.set("name", f"table_main__{ch.get('name')}")
        t_body.append(ch)

    # ---- dynamic objects
    gt_objects = []
    object_body_names = []
    yaw_t = float(table_pose["yaw_deg"])
    tx, ty = float(table_pose["x"]), float(table_pose["y"])
    for idx, p in enumerate(params.get("objects", []), start=1):
        oid = p["asset_id"]
        entry = catalog.get_object(oid)
        meta = _asset_meta(entry)
        o_tree = import_asset_xml(entry.xml_path)
        o_src_body = o_tree.find("./worldbody/body")
        # world pose from table-local placement
        lx, ly = float(p["local_x"]), float(p["local_y"])
        wx, wy = _rot2(lx, ly, yaw_t)
        wx += tx
        wy += ty
        wz = tH + 0.0008
        body_name = f"scene_object_{idx:02d}"
        o_yaw = (yaw_t + float(p["yaw_local_deg"])) % 360.0
        new_body = ET.SubElement(
            wb,
            "body",
            {
                "name": body_name,
                "pos": f"{wx:.5f} {wy:.5f} {wz:.5f}",
                "quat": _quat_yaw(o_yaw),
            },
        )
        ET.SubElement(new_body, "freejoint", {"name": f"joint_{body_name}"})
        for ch in list(o_src_body):
            if ch.tag == "geom" and ch.get("name"):
                ch.set("name", f"{body_name}__{ch.get('name')}")
            new_body.append(ch)
        object_body_names.append(body_name)
        mat = meta.get("material") or ""
        color = catalog.color_family(mat, entry.tags)
        if meta.get("source") == "polyhaven_cc0":
            mats = meta.get("materials") or {}
            first_mat = next(iter(mats.values()), {}).get("source_material", mat)
            color = catalog.color_family(first_mat, entry.tags)
        gt_objects.append(
            {
                "body_name": body_name,
                "instance_index": idx,
                "asset_id": oid,
                "label": meta.get("label", oid),
                "role": p.get("role"),
                "pose": {"x": round(wx, 5), "y": round(wy, 5), "z": round(tH, 5), "yaw_deg": round(o_yaw, 3)},
                "table_local": {"x": lx, "y": ly, "yaw_deg": p.get("yaw_local_deg")},
                "dimensions_m": p["dims_m"],
                "mass_kg_estimate": p.get("mass_kg_estimate"),
                "physical_properties_status": "estimated",
                "color_family": color,
                "tags": entry.tags,
                "collision_mode": meta.get("collision", {}).get("mode"),
            }
        )

    # ---- static chairs & floor props
    gt_static = []
    for ci, ch in enumerate(params.get("chairs", []), start=1):
        cid = ch["asset_id"]
        entry = catalog.get_object(cid)
        c_tree = import_asset_xml(entry.xml_path)
        c_src = c_tree.find("./worldbody/body")
        bname = f"chair_{ci:02d}"
        b = ET.SubElement(
            wb,
            "body",
            {
                "name": bname,
                "pos": f"{ch['x']:g} {ch['y']:g} {ch.get('z', 0.0):g}",
                "quat": _quat_yaw(float(ch["yaw_deg"])),
            },
        )
        for child in list(c_src):
            if child.tag == "inertial":
                continue
            if child.tag == "geom" and child.get("name"):
                child.set("name", f"{bname}__{child.get('name')}")
            b.append(child)
        gt_static.append(
            {
                "body_name": bname,
                "asset_id": cid,
                "role": "chair",
                "pose": {"x": ch["x"], "y": ch["y"], "z": ch.get("z", 0.0), "yaw_deg": ch["yaw_deg"]},
            }
        )
    for pi, fp in enumerate(params.get("floor_props", []), start=1):
        oid = fp["asset_id"]
        entry = catalog.get_object(oid)
        o_tree = import_asset_xml(entry.xml_path)
        o_src = o_tree.find("./worldbody/body")
        bname = f"floor_prop_{pi:02d}"
        b = ET.SubElement(
            wb,
            "body",
            {
                "name": bname,
                "pos": f"{fp['x']:g} {fp['y']:g} {fp.get('z', 0.0):g}",
                "quat": _quat_yaw(float(fp["yaw_deg"])),
            },
        )
        for child in list(o_src):
            if child.tag == "inertial":
                continue
            if child.tag == "geom" and child.get("name"):
                child.set("name", f"{bname}__{child.get('name')}")
            b.append(child)
        gt_static.append(
            {
                "body_name": bname,
                "asset_id": oid,
                "role": "floor_prop",
                "pose": {"x": fp["x"], "y": fp["y"], "z": fp.get("z", 0.0), "yaw_deg": fp["yaw_deg"]},
            }
        )

    # ---- cameras
    for cam in params.get("cameras", []):
        wb.append(ET.fromstring(L.camera_xml(cam)))

    ET.indent(root, space="  ")
    xml_str = ET.tostring(root, encoding="unicode") + "\n"

    ground_truth = {
        "schema": "zion_agent.assetlib.ground_truth.v1",
        "evaluation_only": True,
        "warning": "Ground truth for evaluation/debugging only. Never pass to models, tools or agent context; normal observations come from rendered RGB-D/segmentation cameras.",
        "scene_id": params["scene_id"],
        "seed": params["seed"],
        "kind": params.get("kind"),
        "room_id": room.get("room_id"),
        "table": {
            "body_name": "table_main",
            "asset_id": tid,
            "pose": {"x": tx, "y": ty, "z": 0.0, "yaw_deg": yaw_t},
            "dimensions_m": {"length": tL, "width": tW, "height": tH},
            "collision_topproxy": table_meta.get("colliders"),
        },
        "objects": gt_objects,
        "static_objects": gt_static,
        "cameras": params.get("cameras", []),
        "lighting": params.get("lighting"),
        "challenges": params.get("challenges", []),
    }
    summary = {
        "scene_id": params["scene_id"],
        "kind": params.get("kind"),
        "label": params.get("label"),
        "focus": params.get("focus"),
        "seed": params["seed"],
        "room_id": room.get("room_id"),
        "style": room.get("style"),
        "lighting": params.get("lighting"),
        "table_asset": tid,
        "object_count": len(gt_objects),
        "objects": [o["asset_id"] for o in gt_objects],
        "chairs": len(params.get("chairs", [])),
        "floor_props": len(params.get("floor_props", [])),
        "cameras": [c["name"] for c in params.get("cameras", [])],
        "camera_specs": params.get("cameras", []),
        "challenges": params.get("challenges", []),
        "room_dimensions_m": room["dimensions_m"],
    }
    return xml_str, ground_truth, summary


def build_room_only_xml(room_params: dict[str, Any]) -> str:
    """Build a standalone room-shell MJCF (no furniture or objects)."""
    room = dict(room_params)
    room.setdefault("_table_pos", (0.0, 0.0, 0.75))
    rb = R.build_room_shell(room)
    root = ET.Element("mujoco", {"model": f"zion_agent_room_{room['room_id']}"})
    ET.SubElement(root, "compiler", {"angle": "radian", "meshdir": "../../", "texturedir": "../../"})
    ET.SubElement(root, "option", {"timestep": "0.002", "iterations": "60", "solver": "Newton", "integrator": "Euler"})
    if rb.statistic:
        ET.SubElement(root, "statistic", rb.statistic)
    root.append(ET.fromstring(L.visual_xml(rb.lighting)))
    asset_el = ET.SubElement(root, "asset")
    seen = set()
    for a in rb.assets:
        key = _asset_key(a)
        if key not in seen:
            seen.add(key)
            asset_el.append(a)
    wb = ET.SubElement(root, "worldbody")
    for el in rb.world:
        wb.append(el)
    # one overview camera
    W = room["dimensions_m"]["width"]
    D = room["dimensions_m"]["depth"]
    H = room["dimensions_m"]["height"]
    cam = {
        "name": "cam_room_wide",
        "pos": [W / 2 - 0.45, D / 2 - 0.45, min(H - 0.25, 1.9)],
        "target": [0, 0, 0.8],
        "fovy_deg": 70.0,
        "width": 640,
        "height": 480,
    }
    wb.append(ET.fromstring(L.camera_xml(cam)))
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode") + "\n"


# ---------------------------------------------------------------------------
# Controlled benchmark scene definitions
# ---------------------------------------------------------------------------

BENCHMARK_SCENES: dict[str, dict[str, Any]] = {
    "bench_white_logo_reference": {
        "label": "Reference white branded table (perception baseline)",
        "focus": "Reference reconstruction of refs/table/clean_white_table*.jpeg; low clutter, white table and walls, similar-color white/blue objects.",
        "style": "office_meeting",
        "seed": 1101,
        "room_overrides": {
            "dimensions_m": {"width": 4.2, "depth": 3.6, "height": 2.8},
            "wall_material": "wall_white",
            "floor_material": "floor_carpet",
            "lighting": "office_daylight",
            "door": {
                "wall": "front",
                "offset_m": -0.9,
                "width_m": 0.9,
                "height_m": 2.05,
                "sill_m": 0.0,
                "material": "door_white",
            },
            "window": {"wall": "back", "offset_m": 0.6, "width_m": 1.4, "height_m": 1.2, "sill_m": 0.9},
            "whiteboard": False,
        },
        "table_id": "ref_white_logo_table",
        "object_entries": [
            ("water_cup_open", "similar_target"),
            ("sensor_pod", "similar_target"),
            ("blue_dimpled_block", "clutter"),
            ("tv_remote", "clutter"),
            ("fiducial_marker", "clutter"),
        ],
        "n_chairs": 1,
        "include_wide": True,
        "challenges": ["similar_color", "thin", "reference_reconstruction"],
    },
    "bench_curved_desk_reference": {
        "label": "Reference curved white desk with cut-out",
        "focus": "Reference reconstruction of the curved desk in refs/objects/water_cup2.jpeg; cup near the cut-out edge tests collision and depth boundaries.",
        "style": "small_office",
        "seed": 1102,
        "room_overrides": {
            "dimensions_m": {"width": 3.8, "depth": 3.6, "height": 2.7},
            "wall_material": "wall_white",
            "floor_material": "floor_tile",
            "lighting": "office_daylight",
            "door": {
                "wall": "right",
                "offset_m": 0.8,
                "width_m": 0.9,
                "height_m": 2.05,
                "sill_m": 0.0,
                "material": "door_white",
            },
            "window": {"wall": "back", "offset_m": -0.4, "width_m": 1.3, "height_m": 1.2, "sill_m": 0.85},
            "whiteboard": False,
        },
        "table_id": "ref_white_curved_desk",
        "object_entries": [
            ("water_cup_open", "near_cutout"),
            ("water_cup_foil_lid", "thin_target"),
            ("sensor_pod", "clutter"),
            ("ceramic_mug", "reflective"),
        ],
        "near_edge_indices": [0],
        "n_chairs": 1,
        "include_wide": False,
        "challenges": ["near_edge", "thin", "reflective", "reference_reconstruction"],
    },
    "bench_similar_blue_clutter": {
        "label": "Similar-colour blue clutter on white table",
        "focus": "Blue/purple 3D-printed objects and white sensor pods against a white table: tests colour-ambiguous segmentation, partial occlusion and clutter.",
        "style": "office_meeting",
        "seed": 1103,
        "room_overrides": {
            "dimensions_m": {"width": 4.4, "depth": 3.7, "height": 2.8},
            "wall_material": "wall_white",
            "floor_material": "floor_tile",
            "lighting": "office_daylight",
            "whiteboard": False,
        },
        "table_id": "ref_white_logo_table",
        "object_entries": [
            ("blue_dimpled_block", None),
            ("blue_dimpled_block", None),
            ("purple_snap_frame", None),
            ("blue_plastic_clip", None),
            ("blue_oval_container", "occlusion_target"),
            ("sensor_pod", None),
            ("blue_fan_frame", None),
            ("sensor_pod", None),
        ],
        "clutter": 0.65,
        "occlusion_pair": (4, 7),
        "n_chairs": 0,
        "include_wide": True,
        "challenges": ["similar_color", "occlusion", "clutter"],
    },
    "bench_thin_flat_objects": {
        "label": "Thin and flat objects on light oak table",
        "focus": "Thin/flat objects (frame, fiducial tiles, pen, foil lid, book, remote): depth noise and thin-object segmentation challenges.",
        "style": "office_meeting",
        "seed": 1104,
        "room_overrides": {
            "dimensions_m": {"width": 4.4, "depth": 3.8, "height": 2.8},
            "wall_material": "wall_offwhite",
            "floor_material": "floor_carpet",
            "lighting": "overcast",
        },
        "table_id": "ref_light_oak_work_table",
        "object_entries": [
            ("purple_snap_frame", None),
            ("fiducial_marker", None),
            ("fiducial_marker", None),
            ("ballpoint_pen", None),
            ("water_cup_foil_lid", None),
            ("hardcover_book", None),
            ("tv_remote", None),
            ("water_cup_open", None),
        ],
        "clutter": 0.55,
        "n_chairs": 1,
        "include_wide": False,
        "challenges": ["thin", "flat", "depth_precision"],
    },
    "bench_dark_reflective_objects": {
        "label": "Dark/reflective objects under dramatic side light",
        "focus": "Black 3D prints, foil, mug and cup on a dark walnut table with side light: low-contrast, specularity and shadow challenges.",
        "style": "dark_studio",
        "seed": 1105,
        "room_overrides": {
            "dimensions_m": {"width": 4.0, "depth": 3.6, "height": 2.8},
            "wall_material": "wall_dark",
            "floor_material": "floor_wood",
            "lighting": "dramatic_side",
            "whiteboard": False,
            "door": {
                "wall": "front",
                "offset_m": 1.2,
                "width_m": 0.9,
                "height_m": 2.05,
                "sill_m": 0.0,
                "material": "door_white",
            },
            "window": {"wall": "left", "offset_m": 0.0, "width_m": 1.2, "height_m": 1.25, "sill_m": 0.85},
        },
        "table_id": "ref_walnut_office_table",
        "object_entries": [
            ("black_curved_bracket", None),
            ("black_ribbed_block", None),
            ("black_power_brick", None),
            ("water_cup_foil_lid", None),
            ("ceramic_mug", None),
            ("water_cup_open", None),
            ("tv_remote", None),
            ("closed_laptop", None),
        ],
        "clutter": 0.65,
        "occlusion_pair": (4, 7),
        "n_chairs": 0,
        "include_wide": False,
        "challenges": ["dark_reflective", "occlusion", "dramatic_lighting"],
    },
    "bench_occlusion_clutter": {
        "label": "High-clutter occlusion on grey lab bench",
        "focus": "Dense clutter with a large occluder between the oblique camera and a small target; tests occlusion reasoning and stable packing.",
        "style": "lab_room",
        "seed": 1106,
        "room_overrides": {
            "dimensions_m": {"width": 4.8, "depth": 4.0, "height": 3.0},
            "wall_material": "wall_white",
            "floor_material": "floor_tile",
            "lighting": "lab_bright",
        },
        "table_id": "var_grey_lab_bench",
        "object_entries": [
            ("closed_laptop", "occluder"),
            ("red_gift_box", None),
            ("grey_square_block", "occlusion_target"),
            ("gold_spool_bushing", None),
            ("grey_angle_bracket", None),
            ("sensor_pod", None),
            ("brown_slotted_cup", None),
            ("fiducial_marker", None),
            ("blue_plastic_clip", None),
            ("orange_disc", None),
        ],
        "clutter": 0.9,
        "occlusion_pair": (2, 0),
        "n_chairs": 0,
        "include_wide": True,
        "challenges": ["clutter", "occlusion", "similar_color"],
    },
    "bench_near_edge_objects": {
        "label": "Objects near table edges (risk of push/fall)",
        "focus": "Objects placed close to table edges to test near-boundary depth perception, stable placement and manipulation safety.",
        "style": "office_meeting",
        "seed": 1107,
        "room_overrides": {
            "dimensions_m": {"width": 4.2, "depth": 3.6, "height": 2.75},
            "wall_material": "wall_plaster",
            "floor_material": "floor_wood",
            "lighting": "office_warm",
        },
        "table_id": "ref_walnut_office_table",
        "object_entries": [
            ("water_cup_open", None),
            ("orange_disc", None),
            ("gold_spool_bushing", None),
            ("grey_square_block", None),
            ("green_hook_clip", None),
            ("fiducial_marker", None),
            ("brown_slotted_cup", None),
        ],
        "near_edge_indices": [0, 1, 2, 3, 4, 5],
        "n_chairs": 1,
        "include_wide": False,
        "challenges": ["near_edge", "occlusion"],
    },
    "bench_conference_cable_table": {
        "label": "Reference oak conference table with cable management",
        "focus": "Reference reconstruction of refs/table/different_wood_table_messy.jpeg: long cable-management table, 4 chairs, many desk objects and multi-view cameras.",
        "style": "wide_open_room",
        "seed": 1108,
        "room_overrides": {
            "dimensions_m": {"width": 6.0, "depth": 3.7, "height": 2.9},
            "wall_material": "wall_white",
            "floor_material": "floor_tile",
            "lighting": "office_daylight",
        },
        "table_id": "ref_oak_conference_table",
        "object_entries": [
            ("closed_laptop", None),
            ("ext_classic_laptop", None),
            ("ext_office_notepads", None),
            ("ext_clipboard", None),
            ("black_power_brick", None),
            ("red_gift_box", None),
            ("cardboard_tray_box", None),
            ("ballpoint_pen", None),
            ("sensor_pod", None),
            ("ceramic_mug", None),
        ],
        "clutter": 0.75,
        "n_chairs": 2,
        "include_wide": True,
        "challenges": ["reference_reconstruction", "clutter", "large_table", "multi_view"],
    },
    "bench_narrow_room_small_desk": {
        "label": "Narrow room with compact oak desk",
        "focus": "Narrow room geometry with close camera distances; tests tight viewpoints, wall proximity and compact table placement.",
        "style": "narrow_room",
        "seed": 1109,
        "room_overrides": {
            "dimensions_m": {"width": 2.7, "depth": 4.4, "height": 2.6},
            "wall_material": "wall_white",
            "floor_material": "floor_carpet",
            "lighting": "overcast",
        },
        "table_id": "var_oak_small_desk",
        "object_entries": [
            ("ceramic_mug", None),
            ("blue_oval_container", None),
            ("orange_disc", None),
            ("grey_angle_bracket", None),
            ("ballpoint_pen", None),
        ],
        "clutter": 0.4,
        "n_chairs": 0,
        "include_wide": False,
        "challenges": ["narrow_room", "thin"],
    },
    "bench_round_table_manipulation": {
        "label": "Round oak table manipulation mix",
        "focus": "Round table with diverse shapes/materials (mug with handle, cup, gift box, sponge, hook, book); tests curved table boundaries and varied grasp affordances.",
        "style": "home_dining",
        "seed": 1110,
        "room_overrides": {
            "dimensions_m": {"width": 4.2, "depth": 3.6, "height": 2.7},
            "wall_material": "wall_warm",
            "floor_material": "floor_wood",
            "lighting": "office_warm",
            "whiteboard": False,
        },
        "table_id": "var_oak_round_table",
        "object_entries": [
            ("ceramic_mug", None),
            ("water_cup_open", None),
            ("red_gift_box", None),
            ("kitchen_sponge", None),
            ("green_hook_clip", None),
            ("hardcover_book", None),
            ("gold_spool_bushing", None),
        ],
        "clutter": 0.5,
        "n_chairs": 2,
        "include_wide": False,
        "challenges": ["curved_table", "soft_object", "handle"],
    },
    "bench_multi_camera_angles": {
        "label": "Multi-camera distance/angle perception test",
        "focus": "Four simultaneous viewpoints at different distances/orientations (overhead, oblique, close corner, room-wide) with varied object sizes.",
        "style": "classroom",
        "seed": 1111,
        "room_overrides": {
            "dimensions_m": {"width": 5.6, "depth": 4.4, "height": 3.0},
            "wall_material": "wall_plaster",
            "floor_material": "floor_tile",
            "lighting": "lab_bright",
        },
        "table_id": "ref_light_oak_work_table",
        "object_entries": [
            ("closed_laptop", None),
            ("ceramic_mug", None),
            ("water_cup_open", None),
            ("red_gift_box", None),
            ("purple_snap_frame", None),
            ("ballpoint_pen", None),
            ("grey_square_block", None),
            ("blue_fan_frame", None),
            ("sensor_pod", None),
        ],
        "clutter": 0.7,
        "n_chairs": 2,
        "include_wide": True,
        "challenges": ["multi_view", "distance_scale", "clutter"],
    },
    "bench_lab_bench_similar_greys": {
        "label": "Grey lab bench with similar grey/white objects",
        "focus": "Grey/white/dark objects on a grey lab bench under bright overhead lighting: low colour contrast and reflection tests.",
        "style": "storage_room",
        "seed": 1112,
        "room_overrides": {
            "dimensions_m": {"width": 4.0, "depth": 3.4, "height": 2.8},
            "wall_material": "wall_offwhite",
            "floor_material": "floor_granite",
            "lighting": "lab_bright",
            "whiteboard": False,
        },
        "table_id": "var_grey_lab_bench",
        "object_entries": [
            ("grey_square_block", None),
            ("grey_angle_bracket", None),
            ("sensor_pod", None),
            ("gold_spool_bushing", None),
            ("water_cup_open", None),
            ("blue_plastic_clip", None),
            ("black_curved_bracket", None),
            ("fiducial_marker", None),
        ],
        "clutter": 0.6,
        "n_chairs": 0,
        "include_wide": False,
        "challenges": ["similar_color", "lab_lighting"],
    },
}
