"""Procedural indoor room shell generator (walls, floor, ceiling, openings).

Generates standard MuJoCo MJCF elements for a room with:
* four walls (with real gaps for doors and windows),
* floor and ceiling slabs,
* baseboards, door frame + open leaf, window frames + glass panes,
* an optional wall-mounted whiteboard on a free wall segment,
* lighting fixtures and scene lights from :mod:`zion_agent.assetlib.lighting`.

The room interior spans x in [-width/2, width/2], y in [-depth/2, depth/2],
z in [0, height]; wall thickness extends outward so the interior clear
dimensions are exactly the requested width/depth.
"""

from __future__ import annotations

import random
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Any

from . import environment as E
from . import lighting as L

WALL_T = 0.12
FLOOR_T = 0.10


@dataclass
class RoomBuild:
    """Result of building the static room shell."""

    assets: list[ET.Element] = field(default_factory=list)
    world: list[ET.Element] = field(default_factory=list)
    lighting: dict[str, Any] = field(default_factory=dict)
    fixtures: list[dict[str, Any]] = field(default_factory=list)
    openings: list[dict[str, Any]] = field(default_factory=list)
    interior: dict[str, float] = field(default_factory=dict)
    decor: list[dict[str, Any]] = field(default_factory=list)
    statistic: dict[str, str] = field(default_factory=dict)


STYLE_DEFAULTS: dict[str, dict[str, Any]] = {
    "office_meeting": {
        "dims": (4.5, 3.8, 2.8),
        "dim_ranges": ((3.6, 5.4), (3.2, 4.4), (2.6, 3.1)),
        "walls": ["wall_white", "wall_plaster", "wall_offwhite"],
        "floors": ["floor_carpet", "floor_wood", "floor_tile"],
        "ceilings": ["ceiling_white"],
        "lighting": ["office_daylight", "office_warm", "overcast"],
        "door_wall": ["front", "left", "right"],
        "window_wall": ["back", "left", "right"],
        "window": True,
        "whiteboard_prob": 0.7,
    },
    "small_office": {
        "dims": (3.2, 3.0, 2.6),
        "dim_ranges": ((2.7, 3.7), (2.6, 3.4), (2.45, 2.8)),
        "walls": ["wall_white", "wall_warm", "wall_plaster"],
        "floors": ["floor_carpet", "floor_wood"],
        "ceilings": ["ceiling_white"],
        "lighting": ["office_warm", "office_daylight", "overcast"],
        "door_wall": ["front", "right"],
        "window_wall": ["back", "left"],
        "window": True,
        "whiteboard_prob": 0.4,
    },
    "lab_room": {
        "dims": (5.0, 4.2, 3.0),
        "dim_ranges": ((4.2, 6.0), (3.6, 4.8), (2.8, 3.2)),
        "walls": ["wall_white", "wall_offwhite"],
        "floors": ["floor_tile", "floor_granite"],
        "ceilings": ["ceiling_white", "ceiling_grey"],
        "lighting": ["lab_bright", "overcast"],
        "door_wall": ["front", "back"],
        "window_wall": ["left", "right"],
        "window": True,
        "whiteboard_prob": 0.8,
    },
    "narrow_room": {
        "dims": (2.9, 4.6, 2.7),
        "dim_ranges": ((2.5, 3.3), (4.0, 5.4), (2.5, 2.9)),
        "walls": ["wall_white", "wall_plaster", "wall_sage"],
        "floors": ["floor_carpet", "floor_tile", "floor_wood"],
        "ceilings": ["ceiling_white"],
        "lighting": ["overcast", "office_daylight", "office_warm"],
        "door_wall": ["back", "front"],
        "window_wall": ["left", "right"],
        "window": True,
        "whiteboard_prob": 0.3,
    },
    "wide_open_room": {
        "dims": (6.0, 3.7, 2.9),
        "dim_ranges": ((5.2, 6.6), (3.3, 4.2), (2.7, 3.2)),
        "walls": ["wall_white", "wall_plaster", "wall_blue", "wall_sage"],
        "floors": ["floor_wood", "floor_tile", "floor_carpet", "floor_marble"],
        "ceilings": ["ceiling_white"],
        "lighting": ["office_daylight", "dramatic_side", "lab_bright"],
        "door_wall": ["front", "left"],
        "window_wall": ["back", "right"],
        "window": True,
        "whiteboard_prob": 0.5,
    },
    "classroom": {
        "dims": (5.5, 4.5, 3.1),
        "dim_ranges": ((4.6, 6.2), (4.0, 5.2), (2.9, 3.3)),
        "walls": ["wall_offwhite", "wall_plaster", "wall_warm"],
        "floors": ["floor_tile", "floor_wood", "floor_carpet"],
        "ceilings": ["ceiling_white"],
        "lighting": ["lab_bright", "office_daylight", "office_warm"],
        "door_wall": ["front", "left"],
        "window_wall": ["back", "right"],
        "window": True,
        "whiteboard_prob": 0.9,
    },
    "storage_room": {
        "dims": (4.0, 3.4, 2.8),
        "dim_ranges": ((3.4, 4.8), (3.0, 4.0), (2.6, 3.0)),
        "walls": ["wall_grey_plaster", "wall_offwhite", "wall_white"],
        "floors": ["floor_granite", "floor_tile"],
        "ceilings": ["ceiling_grey", "ceiling_white"],
        "lighting": ["lab_bright", "overcast", "evening_lamp"],
        "door_wall": ["front", "right"],
        "window_wall": ["back", "left"],
        "window": True,
        "whiteboard_prob": 0.0,
    },
    "home_dining": {
        "dims": (4.2, 3.6, 2.7),
        "dim_ranges": ((3.6, 4.8), (3.2, 4.2), (2.5, 2.9)),
        "walls": ["wall_warm", "wall_white", "wall_sage"],
        "floors": ["floor_wood", "floor_plywood", "floor_tile"],
        "ceilings": ["ceiling_white"],
        "lighting": ["office_warm", "evening_lamp", "dramatic_side"],
        "door_wall": ["front", "left"],
        "window_wall": ["back", "right"],
        "window": True,
        "whiteboard_prob": 0.0,
    },
    "dark_studio": {
        "dims": (4.0, 3.6, 2.8),
        "dim_ranges": ((3.4, 4.8), (3.2, 4.2), (2.6, 3.0)),
        "walls": ["wall_dark", "wall_grey_plaster", "wall_blue"],
        "floors": ["floor_wood", "floor_granite", "floor_tile"],
        "ceilings": ["ceiling_grey"],
        "lighting": ["dramatic_side", "evening_lamp"],
        "door_wall": ["front", "right"],
        "window_wall": ["back", "left"],
        "window": True,
        "whiteboard_prob": 0.0,
    },
}

ROOM_STYLES = tuple(STYLE_DEFAULTS.keys())


def _wall_length(wall: str, width: float, depth: float) -> float:
    return width if wall in ("front", "back") else depth


def _wall_xml_box(
    wall: str,
    u_center: float,
    u_width: float,
    z0: float,
    z1: float,
    material: str,
    width: float,
    depth: float,
    thickness: float,
    group: str = "0",
    contype: str = "1",
    name: str | None = None,
    inward_offset: float = 0.0,
) -> ET.Element:
    hx, hy = width / 2.0, depth / 2.0
    zc = (z0 + z1) / 2.0
    zh = max(z1 - z0, 1e-4)
    attrs: dict[str, str] = {
        "type": "box",
        "material": material,
        "group": group,
        "contype": contype,
        "conaffinity": contype,
        # Room shell pieces receive light/shadows but must not block the
        # scene's directional/spot lights when located outside or overhead.
        "castshadow": "false",
    }
    if name:
        attrs["name"] = name
    if wall == "back":
        x, y = u_center, hy + thickness / 2.0 - inward_offset
        sx, sy = u_width, thickness
    elif wall == "front":
        x, y = u_center, -hy - thickness / 2.0 + inward_offset
        sx, sy = u_width, thickness
    elif wall == "left":
        x, y = -hx - thickness / 2.0 + inward_offset, u_center
        sx, sy = thickness, u_width
    elif wall == "right":
        x, y = hx + thickness / 2.0 - inward_offset, u_center
        sx, sy = thickness, u_width
    else:
        raise ValueError(wall)
    attrs["size"] = f"{sx / 2:g} {sy / 2:g} {zh / 2:g}"
    attrs["pos"] = f"{x:g} {y:g} {zc:g}"
    return ET.Element("geom", attrs)


def _wall_inward_normal(wall: str) -> tuple[float, float]:
    return {"back": (0, -1), "front": (0, 1), "left": (1, 0), "right": (-1, 0)}[wall]


def sample_room_params(style: str, seed: int, room_id: str, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Deterministically sample a valid room configuration for ``style``.

    All random choices come from ``random.Random(seed)``; the returned dict
    fully specifies the room so it can be regenerated/rebuilt deterministically.
    """
    if style not in STYLE_DEFAULTS:
        raise KeyError(f"Unknown room style {style!r}; choose from {ROOM_STYLES}")
    d = STYLE_DEFAULTS[style]
    rng = random.Random(int(seed))
    (w0, d0, h0) = d["dims"]
    (wr, dr, hr) = d["dim_ranges"]
    width = round(rng.uniform(*wr), 2)
    depth = round(rng.uniform(*dr), 2)
    height = round(rng.uniform(*hr), 2)
    wall_mat = rng.choice(d["walls"])
    floor_mat = rng.choice(d["floors"])
    ceil_mat = rng.choice(d["ceilings"])
    light = rng.choice(d["lighting"])

    # Door on a style-approved wall, near an end but clear of corners.
    door_wall = rng.choice(d["door_wall"])
    dl = _wall_length(door_wall, width, depth)
    door_w = 0.90
    door_h = min(2.05, height - 0.25)
    door_off = rng.choice([-1, 1]) * rng.uniform(0.30, max(0.31, dl / 2.0 - door_w / 2.0 - 0.35))
    door = {
        "wall": door_wall,
        "offset_m": round(door_off, 3),
        "width_m": door_w,
        "height_m": round(door_h, 2),
        "sill_m": 0.0,
        "material": "door_white" if style in ("lab_room", "small_office", "office_meeting") else "door_wood",
    }

    window = None
    if d["window"]:
        # Prefer a different wall than the door so the opening is on a free wall.
        candidates = [w for w in d["window_wall"] if w != door_wall] or list(d["window_wall"])
        win_wall = rng.choice(candidates)
        wl = _wall_length(win_wall, width, depth)
        win_w = min(round(rng.uniform(1.0, 1.5), 2), max(0.6, wl - 0.8))
        win_h = round(rng.uniform(1.0, 1.35), 2)
        sill = round(rng.uniform(0.82, 1.0), 2)
        if sill + win_h > height - 0.15:
            sill = max(0.75, height - win_h - 0.15)
        win_off = (
            rng.uniform(-(wl / 2.0 - win_w / 2.0 - 0.35), (wl / 2.0 - win_w / 2.0 - 0.35))
            if wl / 2.0 - win_w / 2.0 - 0.35 > 0
            else 0.0
        )
        window = {
            "wall": win_wall,
            "offset_m": round(win_off, 3),
            "width_m": round(win_w, 2),
            "height_m": round(win_h, 2),
            "sill_m": round(sill, 2),
        }

    params = {
        "room_id": room_id,
        "style": style,
        "seed": int(seed),
        "dimensions_m": {"width": width, "depth": depth, "height": height},
        "wall_material": wall_mat,
        "floor_material": floor_mat,
        "ceiling_material": ceil_mat,
        "trim_material": "trim_white" if wall_mat != "wall_dark" else "trim_dark",
        "door": door,
        "window": window,
        "lighting": light,
        "whiteboard": rng.random() < float(d["whiteboard_prob"]),
    }
    if overrides:
        for k, v in overrides.items():
            if k == "dimensions_m" and isinstance(v, dict):
                params["dimensions_m"].update(v)
            else:
                params[k] = v
    return params


def _find_free_interval(
    length: float, openings: list[dict[str, Any]], need: float, margin: float = 0.2
) -> tuple[float, float] | None:
    """Find an opening-free [start, end] interval along a wall of given length."""
    blocked = []
    for op in openings:
        a = op["offset_m"] - op["width_m"] / 2.0 - margin
        b = op["offset_m"] + op["width_m"] / 2.0 + margin
        blocked.append((max(-length / 2.0, a), min(length / 2.0, b)))
    blocked.sort()
    cursor = -length / 2.0
    for a, b in blocked:
        if a - cursor >= need:
            return cursor, a
        cursor = max(cursor, b)
    if length / 2.0 - cursor >= need:
        return cursor, length / 2.0
    return None


def build_room_shell(room_params: dict[str, Any], texture_resolver=None) -> RoomBuild:
    """Build MuJoCo asset/world elements for a room shell (no furniture).

    ``texture_resolver(name) -> str | None`` returns the library-relative PNG
    path for a room material's texture directory (``textures/<dir>/albedo.png``).
    """
    W = float(room_params["dimensions_m"]["width"])
    D = float(room_params["dimensions_m"]["depth"])
    H = float(room_params["dimensions_m"]["height"])
    hx, hy = W / 2.0, D / 2.0
    res = texture_resolver or (lambda name: f"textures/{name}/albedo.png")

    build = RoomBuild(interior={"width": W, "depth": D, "height": H, "hx": hx, "hy": hy})

    # --- Materials + room asset (deduplicated by scene builder later)
    asset = ET.Element("asset")
    used_mats: dict[str, tuple[str, tuple[float, float]]] = {}

    def add_mat(mat_name: str, key: str, repeat: tuple[float, float]):
        if mat_name in used_mats:
            return
        spec = dict(L.ROOM_MATERIALS[key])
        tex = None
        if spec.get("texture"):
            tex = res(spec["texture"])
        used_mats[mat_name] = (key, repeat)
        wrapper = ET.fromstring(f"<r>{L.material_xml(mat_name, spec, tex, repeat)}</r>")
        for child in wrapper:
            asset.append(child)

    # texrepeat chosen for the longest wall; box segments use per-face UV 0..1
    add_mat("room_wall", room_params["wall_material"], (max(W, D) / 1.6, H / 1.6))
    floor_spec = L.ROOM_MATERIALS.get(room_params["floor_material"], {})
    floor_tile_size = float(floor_spec.get("tile", 1.0))
    add_mat("room_floor", room_params["floor_material"], (W / floor_tile_size, D / floor_tile_size))
    add_mat("room_ceiling", room_params["ceiling_material"], (1.0, 1.0))
    add_mat("room_trim", room_params["trim_material"], (1.0, 1.0))
    add_mat("room_window_frame", "window_frame", (1.0, 1.0))
    add_mat("room_window_glass", "window_glass", (1.0, 1.0))
    add_mat("room_board", "whiteboard", (1.0, 1.0))
    add_mat("room_board_frame", "board_frame", (1.0, 1.0))
    add_mat("room_light_panel", "light_panel", (1.0, 1.0))
    if room_params.get("door"):
        add_mat("room_door", room_params["door"].get("material", "door_wood"), (1.0, 1.5))

    # --- Floor, ceiling, walls
    wb = build.world
    build.statistic = {
        "center": f"0 0 {H * 0.45:g}",
        "extent": f"{max(W, D) * 0.78:g}",
    }
    wb.append(
        ET.Element(
            "geom",
            {
                "name": "room_floor",
                "type": "box",
                "size": f"{hx + WALL_T:g} {hy + WALL_T:g} {FLOOR_T / 2:g}",
                "pos": f"0 0 {-FLOOR_T / 2:g}",
                "material": "room_floor",
                "group": "0",
                "contype": "1",
                "conaffinity": "1",
                "castshadow": "false",
                "friction": "0.9 0.01 0.001",
            },
        )
    )
    wb.append(
        ET.Element(
            "geom",
            {
                "name": "room_ceiling",
                "type": "box",
                "size": f"{hx + WALL_T:g} {hy + WALL_T:g} {FLOOR_T / 2:g}",
                "pos": f"0 0 {H + FLOOR_T / 2:g}",
                "material": "room_ceiling",
                "group": "0",
                "contype": "1",
                "conaffinity": "1",
                "castshadow": "false",
            },
        )
    )

    openings_by_wall: dict[str, list[dict[str, Any]]] = {"front": [], "back": [], "left": [], "right": []}
    for kind in ("door", "window"):
        op = room_params.get(kind)
        if not op:
            continue
        rec = dict(op)
        rec["kind"] = kind
        rec["sill_m"] = float(op.get("sill_m", 0.0))
        rec["top_m"] = rec["sill_m"] + float(op["height_m"])
        openings_by_wall[rec["wall"]].append(rec)
        build.openings.append(rec)

    for wall in ("front", "back", "left", "right"):
        Lw = _wall_length(wall, W, D)
        ops = sorted(openings_by_wall[wall], key=lambda o: o["offset_m"] - o["width_m"] / 2)
        cursor = -Lw / 2.0
        piece = 0
        for op in ops:
            a = max(-Lw / 2.0, op["offset_m"] - op["width_m"] / 2.0)
            b = min(Lw / 2.0, op["offset_m"] + op["width_m"] / 2.0)
            if a - cursor > 1e-4:
                wb.append(
                    _wall_xml_box(
                        wall,
                        (cursor + a) / 2.0,
                        a - cursor,
                        0.0,
                        H,
                        "room_wall",
                        W,
                        D,
                        WALL_T,
                        name=f"wall_{wall}_{piece}",
                    )
                )
                piece += 1
            if op["sill_m"] > 1e-4:
                wb.append(
                    _wall_xml_box(
                        wall,
                        (a + b) / 2.0,
                        b - a,
                        0.0,
                        op["sill_m"],
                        "room_wall",
                        W,
                        D,
                        WALL_T,
                        name=f"wall_{wall}_{piece}",
                    )
                )
                piece += 1
            if op["top_m"] < H - 1e-4:
                wb.append(
                    _wall_xml_box(
                        wall,
                        (a + b) / 2.0,
                        b - a,
                        op["top_m"],
                        H,
                        "room_wall",
                        W,
                        D,
                        WALL_T,
                        name=f"wall_{wall}_{piece}",
                    )
                )
                piece += 1
            cursor = b
        if Lw / 2.0 - cursor > 1e-4:
            wb.append(
                _wall_xml_box(
                    wall,
                    (cursor + Lw / 2.0) / 2.0,
                    Lw / 2.0 - cursor,
                    0.0,
                    H,
                    "room_wall",
                    W,
                    D,
                    WALL_T,
                    name=f"wall_{wall}_{piece}",
                )
            )

        # Baseboard strips along solid wall segments (visual, thin collision-free)
        cursor = -Lw / 2.0
        for op in ops:
            a = max(-Lw / 2.0, op["offset_m"] - op["width_m"] / 2.0)
            b = min(Lw / 2.0, op["offset_m"] + op["width_m"] / 2.0)
            if op["sill_m"] <= 1e-4:  # door gap interrupts baseboard
                if a - cursor > 0.05:
                    wb.append(
                        _wall_xml_box(
                            wall,
                            (cursor + a) / 2.0,
                            a - cursor,
                            0.0,
                            0.075,
                            "room_trim",
                            W,
                            D,
                            0.018,
                            group="1",
                            contype="0",
                            inward_offset=0.018,
                            name=f"base_{wall}_{piece}",
                        )
                    )
                cursor = b
        if Lw / 2.0 - cursor > 0.05:
            wb.append(
                _wall_xml_box(
                    wall,
                    (cursor + Lw / 2.0) / 2.0,
                    Lw / 2.0 - cursor,
                    0.0,
                    0.075,
                    "room_trim",
                    W,
                    D,
                    0.018,
                    group="1",
                    contype="0",
                    inward_offset=0.018,
                    name=f"base_{wall}_end",
                )
            )

    # --- Door frames, open leaf, window frames and glass
    for op in build.openings:
        wall = op["wall"]
        u0 = op["offset_m"] - op["width_m"] / 2.0
        u1 = op["offset_m"] + op["width_m"] / 2.0
        z0, z1 = op["sill_m"], op["top_m"]
        if op["kind"] == "door":
            frame_t = 0.05
            frame_w = 0.07
            # vertical jambs
            for idx, u in enumerate((u0 - frame_w / 2.0, u1 + frame_w / 2.0)):
                wb.append(
                    _wall_xml_box(
                        wall,
                        u,
                        frame_w,
                        0.0,
                        z1 + frame_w,
                        "room_trim",
                        W,
                        D,
                        WALL_T + 0.03,
                        group="1",
                        contype="0",
                        name=f"door_jamb_{wall}_{idx}_{op['offset_m']}",
                    )
                )
            # head jamb
            wb.append(
                _wall_xml_box(
                    wall,
                    op["offset_m"],
                    op["width_m"] + 2 * frame_w,
                    z1,
                    z1 + frame_w,
                    "room_trim",
                    W,
                    D,
                    WALL_T + 0.03,
                    group="1",
                    contype="0",
                    name=f"door_head_{wall}_{op['offset_m']}",
                )
            )
            # open door leaf: lies almost flush along the interior wall next
            # to the opening (pivot at jamb, opened ~95 degrees)
            leaf_w = op["width_m"] * 0.96
            leaf_h = op["height_m"] - 0.03
            leaf_center_u = u0 - leaf_w / 2.0 - frame_w
            # Use a thin box protruding slightly into the room.
            nx, ny = _wall_inward_normal(wall)
            leaf = _wall_xml_box(
                wall,
                leaf_center_u,
                leaf_w,
                0.01,
                0.01 + leaf_h,
                "room_door",
                W,
                D,
                0.035,
                group="0",
                contype="1",
                name=f"door_leaf_{wall}_{op['offset_m']}",
            )
            # move slightly inward from the inner wall face
            pos = [float(v) for v in leaf.get("pos").split()]
            pos[0] += nx * (WALL_T / 2.0 + 0.020)
            pos[1] += ny * (WALL_T / 2.0 + 0.020)
            leaf.set("pos", " ".join(f"{v:g}" for v in pos))
            leaf.set("material", "room_door")
            wb.append(leaf)
        else:  # window
            nx, ny = _wall_inward_normal(wall)
            # glass pane (visual only, alpha blended)
            glass_thick = 0.012
            g = _wall_xml_box(
                wall,
                op["offset_m"],
                op["width_m"],
                z0,
                z1,
                "room_window_glass",
                W,
                D,
                glass_thick,
                group="1",
                contype="0",
                name=f"window_glass_{wall}_{op['offset_m']}",
            )
            wb.append(g)
            # frame bars (visual only, tiny protrusion)
            frame_t = 0.045
            for idx, u in enumerate((u0 - frame_t / 2.0, u1 + frame_t / 2.0)):
                wb.append(
                    _wall_xml_box(
                        wall,
                        u,
                        frame_t,
                        z0 - frame_t,
                        z1 + frame_t,
                        "room_window_frame",
                        W,
                        D,
                        WALL_T + 0.02,
                        group="1",
                        contype="0",
                        name=f"win_vframe_{wall}_{idx}_{op['offset_m']}",
                    )
                )
            for idx, z in enumerate((z0 - frame_t / 2.0, z1 + frame_t / 2.0)):
                wb.append(
                    _wall_xml_box(
                        wall,
                        op["offset_m"],
                        op["width_m"] + frame_t,
                        z - frame_t / 2.0,
                        z + frame_t / 2.0,
                        "room_window_frame",
                        W,
                        D,
                        WALL_T + 0.02,
                        group="1",
                        contype="0",
                        name=f"win_hframe_{wall}_{idx}_{op['offset_m']}",
                    )
                )
            # central vertical mullion
            wb.append(
                _wall_xml_box(
                    wall,
                    op["offset_m"],
                    0.028,
                    z0,
                    z1,
                    "room_window_frame",
                    W,
                    D,
                    WALL_T + 0.015,
                    group="1",
                    contype="0",
                    name=f"win_mullion_{wall}_{op['offset_m']}",
                )
            )

    # --- Whiteboard on a free interior wall segment
    decor = []
    if room_params.get("whiteboard", False):
        best = None
        for wall in ("back", "left", "right", "front"):
            Lw = _wall_length(wall, W, D)
            iv = _find_free_interval(Lw, openings_by_wall[wall], need=1.45, margin=0.25)
            if iv is not None:
                best = (wall, iv, Lw)
                break
        if best is not None:
            wall, (a, b), Lw = best
            board_w = min(1.3, b - a - 0.05)
            board_h = 0.85
            board_z = 1.55
            u_c = (a + b) / 2.0
            nx, ny = _wall_inward_normal(wall)
            # board surface slightly proud of wall
            board = _wall_xml_box(
                wall,
                u_c,
                board_w,
                board_z - board_h / 2.0,
                board_z + board_h / 2.0,
                "room_board",
                W,
                D,
                0.022,
                group="1",
                contype="0",
                inward_offset=0.022,
                name=f"whiteboard_{wall}",
            )
            wb.append(board)
            decor.append(
                {
                    "type": "whiteboard",
                    "wall": wall,
                    "pos": [float(v) for v in board.get("pos").split()],
                    "width_m": board_w,
                    "height_m": board_h,
                }
            )

    # --- Procedural room environment: service details, rug, furniture, decor
    env_summary = E.build_environment(room_params, openings_by_wall, add_mat, wb)
    build.decor.extend([{"type": "environment", **env_summary}])

    # --- Lighting rig, skybox and emissive ceiling fixtures
    table_pos = room_params.get("_table_pos", (0.0, 0.0, 0.75))
    rig = L.lighting_rig(room_params["lighting"], W, D, H, table_pos)
    build.lighting = rig
    build.fixtures = rig.get("fixtures", [])
    for i, fx in enumerate(build.fixtures):
        fx_pos = fx["pos"]
        fx_size = fx["size"]
        wb.append(
            ET.Element(
                "geom",
                {
                    "name": f"ceiling_light_panel_{i}",
                    "type": "box",
                    "size": f"{fx_size[0] / 2:g} {fx_size[1] / 2:g} {fx_size[2] / 2:g}",
                    "pos": f"{fx_pos[0]:g} {fx_pos[1]:g} {fx_pos[2] - 0.02:g}",
                    "material": "room_light_panel",
                    "group": "1",
                    "contype": "0",
                    "conaffinity": "0",
                    "castshadow": "false",
                },
            )
        )
    for light_el in ET.fromstring(f"<lights>{L.lighting_xml(rig)}</lights>"):
        wb.append(light_el)

    # skybox texture must be part of <asset>
    sky = ET.fromstring(L.skybox_xml(rig))
    build.assets = [sky] + list(asset)
    build.decor = decor
    return build
