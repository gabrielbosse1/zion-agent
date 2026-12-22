"""Reusable procedurally generated indoor environment dressing.

``build_room_shell`` builds the architectural shell (walls, openings, floor,
ceiling, trim).  This module adds the human-scale furniture and service
details that make a room read as a real workspace rather than an empty box:

* area rug under the work surface,
* wall-mounted electrical outlets with recessed socket openings, switch
  plates, surface conduit runs, clips and junction boxes,
* framed posters / safety notices / wall clocks / cork notice boards,
* low storage cabinets, workbench side cabinets and open shelving loaded
  with books, binders, storage bins and cardboard boxes,
* wall shelves with brackets and small props,
* a floor plant and waste bin where space permits.

Everything is deterministic from the room seed, uses the same material
conventions as :mod:`zion_agent.assetlib.lighting`, keeps visual geoms in
group 1 with ``contype=0 conaffinity=0`` (plus a small number of simple
collision boxes in group 3 for large floor furniture), and stays flush with
wall faces so it does not intrude into the tabletop manipulation volume.
"""

from __future__ import annotations

import math
import random
import xml.etree.ElementTree as ET
from typing import Any, Callable

from . import lighting as L

WALL_NORMALS = {"front": (0.0, 1.0), "back": (0.0, -1.0), "left": (1.0, 0.0), "right": (-1.0, 0.0)}


def _wall_len(wall: str, W: float, D: float) -> float:
    return W if wall in ("front", "back") else D


def _geom_box(
    name: str,
    wall: str,
    u: float,
    z: float,
    du: float,
    dz: float,
    depth: float,
    material: str,
    W: float,
    D: float,
    *,
    embed: float = 0.0,
    group: str = "1",
    contype: str = "0",
    castshadow: str = "false",
    quat: str | None = None,
) -> ET.Element:
    """Place a box on a wall at wall-local u (along wall), z (height)."""
    nx, ny = WALL_NORMALS[wall]
    face = {"front": (0.0, -D / 2.0), "back": (0.0, D / 2.0), "left": (-W / 2.0, 0.0), "right": (W / 2.0, 0.0)}[wall]
    off = depth / 2.0 - embed
    cx = face[0] + nx * off
    cy = face[1] + ny * off
    if wall in ("front", "back"):
        sx, sy = du, depth
        px = u
        py = cy
    else:
        sx, sy = depth, du
        px = cx
        py = u
    attrs = {
        "name": name,
        "type": "box",
        "size": f"{sx / 2:g} {sy / 2:g} {dz / 2:g}",
        "pos": f"{px:g} {py:g} {z:g}",
        "material": material,
        "group": group,
        "contype": contype,
        "conaffinity": contype,
        "castshadow": castshadow,
    }
    if quat:
        attrs["quat"] = quat
    return ET.Element("geom", attrs)


def _floor_box(
    name: str,
    x: float,
    y: float,
    z: float,
    sx: float,
    sy: float,
    sz: float,
    material: str,
    *,
    yaw_deg: float = 0.0,
    group: str = "1",
    contype: str = "0",
    castshadow: str = "false",
) -> ET.Element:
    attrs = {
        "name": name,
        "type": "box",
        "size": f"{sx / 2:g} {sy / 2:g} {sz / 2:g}",
        "pos": f"{x:g} {y:g} {z:g}",
        "material": material,
        "group": group,
        "contype": contype,
        "conaffinity": contype,
        "castshadow": castshadow,
    }
    if abs(yaw_deg) > 1e-6:
        a = math.radians(yaw_deg) / 2.0
        attrs["quat"] = f"{math.cos(a):.6f} 0 0 {math.sin(a):.6f}"
    return ET.Element("geom", attrs)


def _box_xml(
    name: str,
    x: float,
    y: float,
    z: float,
    sx: float,
    sy: float,
    sz: float,
    material: str,
    *,
    yaw_deg: float = 0.0,
    group: str = "1",
    contype: str = "0",
    castshadow: str = "false",
    quat: str | None = None,
) -> ET.Element:
    attrs = {
        "name": name,
        "type": "box",
        "size": f"{sx / 2:g} {sy / 2:g} {sz / 2:g}",
        "pos": f"{x:g} {y:g} {z:g}",
        "material": material,
        "group": group,
        "contype": contype,
        "conaffinity": contype,
        "castshadow": castshadow,
    }
    if quat:
        attrs["quat"] = quat
    elif abs(yaw_deg) > 1e-6:
        a = math.radians(yaw_deg) / 2.0
        attrs["quat"] = f"{math.cos(a):.6f} 0 0 {math.sin(a):.6f}"
    return ET.Element("geom", attrs)


def _wall_point(wall: str, u: float, depth_offset: float, W: float, D: float) -> tuple[float, float]:
    """World (x, y) of a wall-local coordinate offset inward by depth_offset."""
    nx, ny = WALL_NORMALS[wall]
    face = {"front": (0.0, -D / 2.0), "back": (0.0, D / 2.0), "left": (-W / 2.0, 0.0), "right": (W / 2.0, 0.0)}[wall]
    if wall in ("front", "back"):
        return u, face[1] + ny * depth_offset
    return face[0] + nx * depth_offset, u


def _blocked_intervals(
    room: dict[str, Any], wall: str, W: float, D: float, margin: float = 0.12
) -> list[tuple[float, float]]:
    Lw = _wall_len(wall, W, D)
    out: list[tuple[float, float]] = []
    for kind in ("door", "window"):
        op = room.get(kind)
        if not op or op.get("wall") != wall:
            continue
        a = float(op["offset_m"]) - float(op["width_m"]) / 2.0 - margin
        b = float(op["offset_m"]) + float(op["width_m"]) / 2.0 + margin
        out.append((max(-Lw / 2.0, a), min(Lw / 2.0, b)))
    return sorted(out)


def _free_intervals(
    room: dict[str, Any], wall: str, W: float, D: float, margin: float = 0.12
) -> list[tuple[float, float]]:
    Lw = _wall_len(wall, W, D)
    blocked = _blocked_intervals(room, wall, W, D, margin)
    out = []
    cursor = -Lw / 2.0 + 0.08
    end = Lw / 2.0 - 0.08
    for a, b in blocked:
        if a - cursor > 0.25:
            out.append((cursor, a))
        cursor = max(cursor, b)
    if end - cursor > 0.25:
        out.append((cursor, end))
    return out


def _pick_interval(
    intervals: list[tuple[float, float]], need: float, rng: random.Random, prefer_side: int = 0
) -> tuple[float, float] | None:
    good = [iv for iv in intervals if iv[1] - iv[0] >= need]
    if not good:
        return None
    if prefer_side:
        scored = sorted(good, key=lambda iv: (iv[0] + iv[1]) / 2.0 * prefer_side)
        return scored[0]
    return rng.choice(good)


# ---------------------------------------------------------------------------
# Individual prop builders
# ---------------------------------------------------------------------------


def _add_rug(wb: list[ET.Element], room: dict[str, Any], W: float, D: float, rng: random.Random) -> None:
    tx, ty = room.get("_table_pos", (0.0, 0.0))[:2]
    mat = rng.choice(("env_rug", "env_cloth", "env_counter"))
    if mat != "env_rug":
        # fall back to rug texture; other choices just vary harmless tint
        mat = "env_rug"
    rw = min(max(W * 0.42, 1.5), W - 1.15)
    rd = min(max(D * 0.42, 1.15), D - 1.15)
    if rw < 0.8 or rd < 0.7:
        return
    x = max(-W / 2 + rw / 2 + 0.20, min(W / 2 - rw / 2 - 0.20, tx))
    y = max(-D / 2 + rd / 2 + 0.20, min(D / 2 - rd / 2 - 0.20, ty))
    wb.append(_floor_box("env_rug", x, y, 0.004, rw, rd, 0.006, mat))


def _add_outlets(wb: list[ET.Element], room: dict[str, Any], W: float, D: float, rng: random.Random) -> None:
    """Wall outlet plates with recessed socket shapes, switch and conduit."""
    walls = ["front", "back", "left", "right"]
    rng.shuffle(walls)
    added = 0
    for wall in walls:
        if added >= 2:
            break
        free = [iv for iv in _free_intervals(room, wall, W, D, 0.10) if iv[1] - iv[0] >= 0.35]
        if not free:
            continue
        iv = rng.choice(free)
        u = round(rng.uniform(iv[0] + 0.18, iv[1] - 0.18), 3)
        z = 0.32 if room.get("style") not in ("lab_room", "storage_room") else 0.62
        prefix = f"env_outlet_{wall}_{added}"
        nx, ny = WALL_NORMALS[wall]
        # Plate body, slightly proud of the wall.
        wb.append(_geom_box(prefix + "_plate", wall, u, z, 0.115, 0.085, 0.014, "env_outlet", W, D, embed=0.006))
        # Duplex sockets: two recessed dark faces with slot details.
        for gi, du in enumerate((-0.028, 0.028)):
            wb.append(
                _geom_box(f"{prefix}_face_{gi}", wall, u + du, z, 0.050, 0.060, 0.004, "env_outlet", W, D, embed=-0.008)
            )
            wb.append(
                _geom_box(
                    f"{prefix}_face_{gi}c", wall, u + du, z, 0.044, 0.054, 0.003, "env_outlet_dark", W, D, embed=-0.0105
                )
            )
            for si, sx_off in enumerate((-0.010, 0.010)):
                wb.append(
                    _geom_box(
                        f"{prefix}_slot_{gi}_{si}",
                        wall,
                        u + du + sx_off,
                        z + 0.006,
                        0.006,
                        0.022,
                        0.003,
                        "env_outlet_dark",
                        W,
                        D,
                        embed=-0.012,
                    )
                )
            wb.append(
                _geom_box(
                    f"{prefix}_gnd_{gi}",
                    wall,
                    u + du,
                    z - 0.015,
                    0.012,
                    0.014,
                    0.003,
                    "env_outlet_dark",
                    W,
                    D,
                    embed=-0.012,
                )
            )
            # mounting screw
            wb.append(
                _geom_box(
                    f"{prefix}_screw_{gi}",
                    wall,
                    u + du,
                    z + 0.043,
                    0.008,
                    0.008,
                    0.004,
                    "env_metal",
                    W,
                    D,
                    embed=-0.008,
                )
            )
        # Conduit run from outlet up to ceiling with clips and junction box.
        u2 = iv[0] + 0.08 if u - iv[0] > iv[1] - u else iv[1] - 0.08
        H = float(room["dimensions_m"]["height"])
        wb.append(
            _geom_box(
                prefix + "_conduit",
                wall,
                u2,
                (z + 0.05 + H) / 2.0,
                0.022,
                max(0.1, H - z - 0.05),
                0.022,
                "env_conduit",
                W,
                D,
                embed=-0.004,
            )
        )
        for ci in range(3):
            cz = z + 0.12 + ci * max(0.3, (H - z - 0.4) / 3.0)
            wb.append(
                _geom_box(f"{prefix}_clip_{ci}", wall, u2, cz, 0.045, 0.022, 0.030, "env_metal", W, D, embed=-0.006)
            )
        wb.append(
            _geom_box(
                prefix + "_jbox",
                wall,
                u2,
                min(H - 0.35, z + 0.62),
                0.13,
                0.13,
                0.055,
                "env_plastic_grey",
                W,
                D,
                embed=-0.010,
            )
        )
        wb.append(
            _geom_box(
                prefix + "_jbox_lid",
                wall,
                u2,
                min(H - 0.35, z + 0.62),
                0.10,
                0.10,
                0.012,
                "env_metal",
                W,
                D,
                embed=-0.030,
            )
        )
        # Light switch beside the outlet.
        wb.append(
            _geom_box(
                prefix + "_switch", wall, u + 0.085, z + 0.02, 0.075, 0.115, 0.012, "env_outlet", W, D, embed=0.004
            )
        )
        wb.append(
            _geom_box(
                prefix + "_switch_rocker",
                wall,
                u + 0.085,
                z + 0.02,
                0.028,
                0.050,
                0.010,
                "env_outlet",
                W,
                D,
                embed=-0.010,
            )
        )
        added += 1
        # horizontal conduit to the junction box is omitted when very short.
        _ = (nx, ny)
    _ = rng


def _add_wall_decor(
    wb: list[ET.Element],
    room: dict[str, Any],
    W: float,
    D: float,
    rng: random.Random,
    openings_used: set[tuple[str, float]],
) -> None:
    """Add a clock, framed poster/safety sign and a cork/peg board."""
    walls = ["front", "back", "left", "right"]
    rng.shuffle(walls)
    placed = 0
    want = 2 if rng.random() < 0.7 else 3
    H = float(room["dimensions_m"]["height"])
    for wall in walls:
        if placed >= want:
            break
        free = [iv for iv in _free_intervals(room, wall, W, D, 0.14) if iv[1] - iv[0] >= 0.55]
        if not free:
            continue
        iv = rng.choice(free)
        span = iv[1] - iv[0]
        if placed == 0 and span >= 0.75:
            # Framed poster / safety sign.
            pw = min(0.72, span - 0.20)
            ph = pw * 0.75
            pz = min(H - 0.45, 1.48 + rng.uniform(-0.08, 0.12))
            u = (iv[0] + iv[1]) / 2.0
            mat = (
                "env_sign_safety"
                if room.get("style") in ("lab_room", "storage_room", "dark_studio")
                else "env_poster_blueprint"
            )
            wb.append(
                _geom_box(
                    f"env_poster_{wall}_frame",
                    wall,
                    u,
                    pz,
                    pw + 0.045,
                    ph + 0.045,
                    0.022,
                    "env_clock_rim",
                    W,
                    D,
                    embed=0.008,
                )
            )
            wb.append(_geom_box(f"env_poster_{wall}_art", wall, u, pz, pw, ph, 0.010, mat, W, D, embed=-0.014))
            # small caption plate beneath
            wb.append(
                _geom_box(
                    f"env_poster_{wall}_plate",
                    wall,
                    u,
                    pz - ph / 2 - 0.045,
                    0.18,
                    0.028,
                    0.008,
                    "env_metal",
                    W,
                    D,
                    embed=-0.006,
                )
            )
            openings_used.add((wall, round(u, 2)))
            placed += 1
        elif placed == 1 and span >= 0.70:
            # Wall clock (round face with hands and rim).
            u = iv[0] + min(span - 0.35, 0.42)
            cz = min(H - 0.35, 2.02)
            nx, ny = WALL_NORMALS[wall]
            x, y = _wall_point(wall, u, 0.016, W, D)
            q = "0.707107 0.707107 0 0" if wall in ("front", "back") else "0.707107 0 0.707107 0"
            wb.append(
                ET.Element(
                    "geom",
                    {
                        "name": f"env_clock_{wall}_rim",
                        "type": "cylinder",
                        "size": "0.145 0.012",
                        "pos": f"{x:g} {y:g} {cz:g}",
                        "quat": q,
                        "material": "env_clock_rim",
                        "group": "1",
                        "contype": "0",
                        "conaffinity": "0",
                        "castshadow": "false",
                    },
                )
            )
            x2, y2 = _wall_point(wall, u, 0.030, W, D)
            wb.append(
                ET.Element(
                    "geom",
                    {
                        "name": f"env_clock_{wall}_face",
                        "type": "cylinder",
                        "size": "0.130 0.006",
                        "pos": f"{x2:g} {y2:g} {cz:g}",
                        "quat": q,
                        "material": "env_clock_face",
                        "group": "1",
                        "contype": "0",
                        "conaffinity": "0",
                        "castshadow": "false",
                    },
                )
            )
            # Hands are thin boxes in the wall plane.
            wb.append(
                _geom_box(
                    f"env_clock_{wall}_hand_h",
                    wall,
                    u + 0.030,
                    cz + 0.010,
                    0.070,
                    0.012,
                    0.004,
                    "env_clock_hand",
                    W,
                    D,
                    embed=-0.036,
                )
            )
            wb.append(
                _geom_box(
                    f"env_clock_{wall}_hand_m",
                    wall,
                    u,
                    cz + 0.045,
                    0.012,
                    0.100,
                    0.004,
                    "env_clock_hand",
                    W,
                    D,
                    embed=-0.038,
                )
            )
            wb.append(
                ET.Element(
                    "geom",
                    {
                        "name": f"env_clock_{wall}_pin",
                        "type": "cylinder",
                        "size": "0.012 0.004",
                        "pos": f"{x2:g} {y2:g} {cz:g}",
                        "quat": q,
                        "material": "env_metal",
                        "group": "1",
                        "contype": "0",
                        "conaffinity": "0",
                        "castshadow": "false",
                    },
                )
            )
            placed += 1
            _ = (nx, ny)
        elif placed >= 1:
            # Pegboard / tool board or cork notice board.
            bw = min(1.05, span - 0.22)
            bh = 0.68
            bz = min(H - 0.42, 1.50)
            u = (iv[0] + iv[1]) / 2.0
            wb.append(
                _geom_box(
                    f"env_board_{wall}_frame",
                    wall,
                    u,
                    bz,
                    bw + 0.06,
                    bh + 0.06,
                    0.022,
                    "env_wood_dark",
                    W,
                    D,
                    embed=0.008,
                )
            )
            wb.append(
                _geom_box(
                    f"env_board_{wall}_face",
                    wall,
                    u,
                    bz,
                    bw,
                    bh,
                    0.010,
                    "env_wood_cabinet"
                    if room.get("style") in ("lab_room", "workshop", "storage_room")
                    else "env_plant_dark",
                    W,
                    D,
                    embed=-0.012,
                )
            )
            # pinned notes / tool silhouettes
            for k in range(4):
                nu = u - bw * 0.33 + k * bw * 0.22
                nz = bz + rng.uniform(-0.12, 0.12)
                wb.append(
                    _geom_box(
                        f"env_board_{wall}_note_{k}", wall, nu, nz, 0.13, 0.16, 0.004, "env_paper", W, D, embed=-0.020
                    )
                )
                wb.append(
                    _geom_box(
                        f"env_board_{wall}_pin_{k}",
                        wall,
                        nu,
                        nz + 0.065,
                        0.016,
                        0.016,
                        0.008,
                        rng.choice(("env_book_red", "env_bin_blue", "env_metal")),
                        W,
                        D,
                        embed=-0.026,
                    )
                )
            placed += 1


def _add_cabinet(wb: list[ET.Element], room: dict[str, Any], W: float, D: float, rng: random.Random, idx: int) -> bool:
    """Low storage cabinet / workbench side cabinet against a free wall."""
    float(room["dimensions_m"]["height"])
    walls = ["front", "back", "left", "right"]
    rng.shuffle(walls)
    style = room.get("style", "")
    for wall in walls:
        free = [iv for iv in _free_intervals(room, wall, W, D, 0.22) if iv[1] - iv[0] >= 1.15]
        if not free:
            continue
        iv = rng.choice(free)
        cw = min(rng.uniform(0.95, 1.35), iv[1] - iv[0] - 0.22)
        cd = 0.40 if style in ("lab_room", "storage_room") else 0.36
        ch = 0.82 if style not in ("lab_room", "storage_room") else 0.88
        u = rng.uniform(iv[0] + cw / 2 + 0.12, iv[1] - cw / 2 - 0.12)
        x, y = _wall_point(wall, u, cd / 2 + 0.015, W, D)
        pref = f"env_cabinet_{idx}"
        if style in ("lab_room", "storage_room"):
            body = "env_metal"
            top = "env_lab_top"
            door = "env_plastic_grey"
        elif style in ("home_dining", "office_meeting", "small_office"):
            body = "env_wood_cabinet"
            top = "env_counter" if style == "home_dining" else "env_wood_dark"
            door = "env_wood_cabinet"
        else:
            body = "env_wood_cabinet"
            top = "env_wood_dark"
            door = "env_wood_cabinet"
        # carcass + top + plinth
        wb.append(_box_xml(pref + "_body", x, y, ch / 2, cw, cd, ch, body))
        wb.append(_box_xml(pref + "_top", x, y, ch + 0.02, cw + 0.05, cd + 0.04, 0.04, top))
        wb.append(_box_xml(pref + "_plinth", x, y, 0.035, cw * 0.94, cd * 0.88, 0.07, "env_clock_rim"))
        # collision proxy for large furniture (static)
        wb.append(_box_xml(pref + "_col", x, y, (ch + 0.04) / 2, cw, cd, ch + 0.04, body, group="3", contype="1"))
        # front face: doors/drawers on inward-facing side
        nx, ny = WALL_NORMALS[wall]
        fx, fy = _wall_point(wall, u, 0.015, W, D)
        # units: two doors or three drawers, oriented along wall
        ndoor = 2 if rng.random() < 0.55 else 3
        gap = 0.012
        if wall in ("front", "back"):
            unit_w = (cw - gap * (ndoor + 1)) / ndoor
            for i in range(ndoor):
                du = u - cw / 2 + gap + unit_w / 2 + i * (unit_w + gap)
                wb.append(
                    _geom_box(
                        f"{pref}_door_{i}", wall, du, ch / 2 + 0.025, unit_w, ch - 0.12, 0.018, door, W, D, embed=-0.012
                    )
                )
                hx, hy = _wall_point(wall, du, 0.045, W, D)
                wb.append(
                    _box_xml(
                        f"{pref}_handle_{i}",
                        hx,
                        hy + ny * 0.008,
                        ch * 0.66,
                        0.022,
                        0.022,
                        0.10,
                        "env_metal",
                        yaw_deg=0.0,
                    )
                )
        else:
            unit_w = (cw - gap * (ndoor + 1)) / ndoor
            for i in range(ndoor):
                du = u - cw / 2 + gap + unit_w / 2 + i * (unit_w + gap)
                wb.append(
                    _geom_box(
                        f"{pref}_door_{i}", wall, du, ch / 2 + 0.025, unit_w, ch - 0.12, 0.018, door, W, D, embed=-0.012
                    )
                )
                hx, hy = _wall_point(wall, du, 0.045, W, D)
                wb.append(
                    _box_xml(f"{pref}_handle_{i}", hx + nx * 0.008, hy, ch * 0.66, 0.10, 0.022, 0.022, "env_metal")
                )
        # clutter on top: stack of books / bins / boxes
        top_z = ch + 0.04
        nxr = random.Random(int(room.get("seed", 0)) + 31 + idx)
        n_items = 3
        for k in range(n_items):
            du = u + (k - 1) * (cw * 0.28) + nxr.uniform(-0.03, 0.03)
            dep_off = cd / 2 + 0.01 - nxr.uniform(0.10, 0.22)
            px, py = _wall_point(wall, du, dep_off, W, D)
            kind = nxr.choice(("bin", "box", "books", "binder"))
            if kind == "bin":
                bw, bd, bh = 0.20, 0.16, 0.14
                mat = nxr.choice(("env_bin_blue", "env_plastic_grey", "env_plastic_white"))
                wb.append(_box_xml(f"{pref}_bin_{k}", px, py, top_z + bh / 2, bw, bd, bh, mat))
                wb.append(
                    _box_xml(
                        f"{pref}_binrim_{k}",
                        px,
                        py,
                        top_z + bh,
                        bw + 0.02,
                        bd + 0.02,
                        0.012,
                        "env_plastic_dark" if mat != "env_bin_blue" else "env_plastic_white",
                    )
                )
            elif kind == "box":
                bw, bd, bh = 0.24, 0.17, 0.16
                wb.append(_box_xml(f"{pref}_box_{k}", px, py, top_z + bh / 2, bw, bd, bh, "env_cardboard"))
                wb.append(_box_xml(f"{pref}_tape_{k}", px, py, top_z + bh + 0.002, bw * 0.95, 0.04, 0.004, "env_paper"))
            elif kind == "books":
                for bi in range(4):
                    bx = px + nx * (bi * 0.032 - 0.048)
                    by = py + ny * (bi * 0.032 - 0.048)
                    wb.append(
                        _box_xml(
                            f"{pref}_book_{k}_{bi}",
                            bx,
                            by,
                            top_z + 0.105,
                            0.030,
                            0.15,
                            0.21,
                            nxr.choice(("env_book_red", "env_book_blue", "env_book_green", "env_book_yellow")),
                        )
                    )
            else:
                wb.append(
                    _box_xml(
                        f"{pref}_binder_{k}",
                        px,
                        py,
                        top_z + 0.125,
                        0.07,
                        0.24,
                        0.25,
                        nxr.choice(("env_book_blue", "env_book_red", "env_plastic_grey")),
                    )
                )
                wb.append(_box_xml(f"{pref}_binderlabel_{k}", px, py, top_z + 0.16, 0.071, 0.12, 0.04, "env_paper"))
        return True
    return False


def _add_wall_shelf(
    wb: list[ET.Element], room: dict[str, Any], W: float, D: float, rng: random.Random, idx: int
) -> bool:
    """Wall-mounted shelf with brackets and small props."""
    H = float(room["dimensions_m"]["height"])
    walls = ["front", "back", "left", "right"]
    rng.shuffle(walls)
    for wall in walls:
        free = [iv for iv in _free_intervals(room, wall, W, D, 0.16) if iv[1] - iv[0] >= 0.95]
        if not free:
            continue
        iv = rng.choice(free)
        sw = min(1.0, iv[1] - iv[0] - 0.18)
        u = (iv[0] + iv[1]) / 2.0
        z = min(H - 0.42, max(1.45, H * 0.55))
        dep = 0.22
        pref = f"env_shelf_{idx}"
        wb.append(_geom_box(pref + "_board", wall, u, z, sw, 0.035, dep, "env_wood_dark", W, D, embed=-0.080))
        # brackets
        for bi, du in enumerate((-sw / 2 + 0.09, sw / 2 - 0.09)):
            wb.append(
                _geom_box(
                    f"{pref}_bracket_{bi}", wall, u + du, z - 0.10, 0.025, 0.18, 0.035, "env_metal", W, D, embed=-0.06
                )
            )
            wb.append(
                _geom_box(
                    f"{pref}_bracket_h_{bi}",
                    wall,
                    u + du,
                    z - 0.022,
                    0.025,
                    0.025,
                    dep * 0.75,
                    "env_metal",
                    W,
                    D,
                    embed=-0.080,
                )
            )
        # items: storage bins, binders, plant, labelled boxes
        nr = random.Random(int(room.get("seed", 0)) + 53 + idx)
        n = max(2, int(sw / 0.25))
        for k in range(n):
            du = u - sw / 2 + (k + 0.5) * sw / n
            px, py = _wall_point(wall, du, dep * 0.55, W, D)
            kind = nr.choice(("bin", "box", "books", "plant", "binder"))
            base_z = z + 0.02
            if kind == "bin":
                wb.append(
                    _box_xml(
                        f"{pref}_bin_{k}",
                        px,
                        py,
                        base_z + 0.070,
                        0.16,
                        0.14,
                        0.14,
                        nr.choice(("env_bin_blue", "env_bin_green", "env_plastic_grey")),
                    )
                )
                wb.append(_box_xml(f"{pref}_binlabel_{k}", px, py, base_z + 0.075, 0.10, 0.10, 0.035, "env_paper"))
            elif kind == "box":
                wb.append(_box_xml(f"{pref}_box_{k}", px, py, base_z + 0.085, 0.20, 0.15, 0.17, "env_cardboard"))
                wb.append(_box_xml(f"{pref}_boxlabel_{k}", px, py, base_z + 0.095, 0.12, 0.09, 0.05, "env_paper"))
            elif kind == "books":
                for bi in range(3):
                    wb.append(
                        _box_xml(
                            f"{pref}_book_{k}_{bi}",
                            px + nx_off(bi, wall, 0.034),
                            py + ny_off(bi, wall, 0.034),
                            base_z + 0.10,
                            0.030,
                            0.16,
                            0.20,
                            nr.choice(("env_book_red", "env_book_blue", "env_book_green")),
                        )
                    )
            elif kind == "binder":
                for bi in range(2):
                    wb.append(
                        _box_xml(
                            f"{pref}_binder_{k}_{bi}",
                            px,
                            py,
                            base_z + 0.125,
                            0.065,
                            0.20,
                            0.25,
                            nr.choice(("env_book_blue", "env_book_red")),
                        )
                    )
            else:
                wb.append(
                    ET.Element(
                        "geom",
                        {
                            "name": f"{pref}_pot_{k}",
                            "type": "cylinder",
                            "size": "0.055 0.065",
                            "pos": f"{px:g} {py:g} {base_z + 0.065:g}",
                            "material": "env_pot",
                            "group": "1",
                            "contype": "0",
                            "conaffinity": "0",
                            "castshadow": "false",
                        },
                    )
                )
                for li in range(4):
                    ang = li * 45.0
                    wb.append(
                        _box_xml(
                            f"{pref}_leaf_{k}_{li}",
                            px,
                            py,
                            base_z + 0.19,
                            0.085,
                            0.035,
                            0.18,
                            "env_plant",
                            yaw_deg=ang,
                            quat=None,
                        )
                    )
                wb.append(_box_xml(f"{pref}_leafcore_{k}", px, py, base_z + 0.17, 0.04, 0.04, 0.16, "env_plant_dark"))
        return True
    return False


def nx_off(i: int, wall: str, step: float) -> float:
    return (i - 1) * step if wall in ("front", "back") else 0.0


def ny_off(i: int, wall: str, step: float) -> float:
    return (i - 1) * step if wall in ("left", "right") else 0.0


def _add_floor_plant_and_bin(
    wb: list[ET.Element],
    room: dict[str, Any],
    W: float,
    D: float,
    rng: random.Random,
    taken: list[tuple[float, float, float]],
) -> None:
    H = float(room["dimensions_m"]["height"])
    style = room.get("style", "")
    # floor plant in a free corner away from openings
    corners = [(-1, -1), (1, -1), (-1, 1), (1, 1)]
    rng.shuffle(corners)
    for sx, sy in corners:
        px = sx * (W / 2 - 0.28)
        py = sy * (D / 2 - 0.28)
        if any(math.hypot(px - tx, py - ty) < 0.65 for tx, ty, _ in taken):
            continue
        # avoid blocked wall corners near door/window
        blocked = False
        for wall in ("front", "back", "left", "right"):
            if (wall in ("front", "back") and abs(py) < D / 2 - 0.5) or (
                wall in ("left", "right") and abs(px) < W / 2 - 0.5
            ):
                continue
            for kind in ("door", "window"):
                op = room.get(kind)
                if op and op.get("wall") == wall:
                    u = px if wall in ("front", "back") else py
                    if abs(u - float(op["offset_m"])) < float(op["width_m"]) / 2 + 0.35:
                        blocked = True
        if blocked:
            continue
        # pot + stem + leaves
        wb.append(
            ET.Element(
                "geom",
                {
                    "name": "env_plant_pot",
                    "type": "cylinder",
                    "size": "0.16 0.14",
                    "pos": f"{px:g} {py:g} 0.16",
                    "material": "env_pot",
                    "group": "1",
                    "contype": "0",
                    "conaffinity": "0",
                    "castshadow": "false",
                },
            )
        )
        wb.append(_box_xml("env_plant_pot_rim", px, py, 0.305, 0.34, 0.34, 0.04, "env_wood_dark"))
        wb.append(
            ET.Element(
                "geom",
                {
                    "name": "env_plant_stem",
                    "type": "cylinder",
                    "size": "0.028 0.36",
                    "pos": f"{px:g} {py:g} 0.66",
                    "material": "env_plant_dark",
                    "group": "1",
                    "contype": "0",
                    "conaffinity": "0",
                    "castshadow": "false",
                },
            )
        )
        for li in range(8):
            ang = li * 45.0
            rad = math.radians(ang)
            lx = px + 0.13 * math.cos(rad)
            ly = py + 0.13 * math.sin(rad)
            lz = 0.72 + (li % 3) * 0.11
            wb.append(
                _box_xml(
                    f"env_plant_leaf_{li}",
                    lx,
                    ly,
                    lz,
                    0.30,
                    0.11,
                    0.022,
                    "env_plant" if li % 2 else "env_plant_dark",
                    yaw_deg=ang,
                )
            )
        taken.append((px, py, 0.32))
        break

    # Waste bin by a wall, not in corner/table
    for wall in rng.sample(["front", "back", "left", "right"], 4):
        free = [iv for iv in _free_intervals(room, wall, W, D, 0.10) if iv[1] - iv[0] >= 0.30]
        if not free:
            continue
        iv = rng.choice(free)
        u = (iv[0] + iv[1]) / 2.0
        px, py = _wall_point(wall, u, 0.22, W, D)
        if any(math.hypot(px - tx, py - ty) < 0.7 for tx, ty, _ in taken):
            continue
        wb.append(
            ET.Element(
                "geom",
                {
                    "name": "env_bin_body",
                    "type": "cylinder",
                    "size": "0.13 0.22",
                    "pos": f"{px:g} {py:g} 0.22",
                    "material": "env_bin_green" if style in ("lab_room", "office_meeting") else "env_plastic_grey",
                    "group": "1",
                    "contype": "0",
                    "conaffinity": "0",
                    "castshadow": "false",
                },
            )
        )
        wb.append(
            ET.Element(
                "geom",
                {
                    "name": "env_bin_rim",
                    "type": "cylinder",
                    "size": "0.145 0.02",
                    "pos": f"{px:g} {py:g} 0.445",
                    "material": "env_plastic_dark",
                    "group": "1",
                    "contype": "0",
                    "conaffinity": "0",
                    "castshadow": "false",
                },
            )
        )
        taken.append((px, py, 0.3))
        break
    _ = H


def _add_wall_panels(
    wb: list[ET.Element],
    room: dict[str, Any],
    W: float,
    D: float,
    rng: random.Random,
    openings_by_wall: dict[str, list[dict[str, Any]]],
) -> None:
    """Add wainscot/chair-rail trim and a door-side coat hook/handrail detail."""
    H = float(room["dimensions_m"]["height"])
    wall_mat = "env_wood_dark" if room.get("style") in ("home_dining", "dark_studio") else "room_trim"
    # Chair rail around walls at 0.92 m (interrupted by door openings).
    for wall in ("front", "back", "left", "right"):
        Lw = _wall_len(wall, W, D)
        ops = sorted(openings_by_wall.get(wall, []), key=lambda o: o["offset_m"])
        cursor = -Lw / 2.0 + 0.05
        for op in ops:
            a = max(-Lw / 2.0 + 0.05, float(op["offset_m"]) - float(op["width_m"]) / 2 - 0.09)
            b = min(Lw / 2.0 - 0.05, float(op["offset_m"]) + float(op["width_m"]) / 2 + 0.09)
            if op.get("kind") == "door" and a - cursor > 0.08:
                wb.append(
                    _geom_box(
                        f"env_rail_{wall}_{len(wb)}",
                        wall,
                        (cursor + a) / 2,
                        0.94,
                        a - cursor,
                        0.045,
                        0.022,
                        wall_mat,
                        W,
                        D,
                        embed=-0.012,
                    )
                )
            cursor = max(cursor, b)
        if Lw / 2.0 - 0.05 - cursor > 0.08:
            wb.append(
                _geom_box(
                    f"env_rail_{wall}_{len(wb)}",
                    wall,
                    (cursor + Lw / 2 - 0.05) / 2,
                    0.94,
                    Lw / 2 - 0.05 - cursor,
                    0.045,
                    0.022,
                    wall_mat,
                    W,
                    D,
                    embed=-0.012,
                )
            )
    # subtle wall vent grille high on one wall
    for wall in rng.sample(["front", "back", "left", "right"], 4):
        free = [iv for iv in _free_intervals(room, wall, W, D, 0.10) if iv[1] - iv[0] >= 0.5]
        if not free:
            continue
        iv = rng.choice(free)
        u = (iv[0] + iv[1]) / 2.0
        vz = min(H - 0.28, 2.38)
        wb.append(_geom_box("env_vent_frame", wall, u, vz, 0.36, 0.18, 0.018, "env_metal", W, D, embed=-0.008))
        wb.append(_geom_box("env_vent_grille", wall, u, vz, 0.32, 0.14, 0.016, "env_plastic_dark", W, D, embed=-0.012))
        for i in range(5):
            wb.append(
                _geom_box(
                    f"env_vent_slat_{i}",
                    wall,
                    u,
                    vz - 0.052 + i * 0.026,
                    0.30,
                    0.012,
                    0.010,
                    "env_metal",
                    W,
                    D,
                    embed=-0.020,
                )
            )
        break


def _add_ceiling_grid(wb: list[ET.Element], room: dict[str, Any], W: float, D: float) -> None:
    """Thin suspended-ceiling T-bar grid lines under the ceiling slab."""
    H = float(room["dimensions_m"]["height"])
    z = H - 0.018
    step = 0.75
    nx = max(1, int(W / step))
    ny = max(1, int(D / step))
    mat = "env_plastic_white"
    for i in range(1, nx):
        x = -W / 2 + i * W / nx
        wb.append(_box_xml(f"env_ceilbar_x_{i}", x, 0, z, 0.028, D, 0.018, mat))
    for j in range(1, ny):
        y = -D / 2 + j * D / ny
        wb.append(_box_xml(f"env_ceilbar_y_{j}", 0, y, z, W, 0.028, 0.018, mat))


def build_environment(
    room_params: dict[str, Any],
    openings_by_wall: dict[str, list[dict[str, Any]]],
    add_material: Callable[[str, str, tuple[float, float]], None],
    world: list[ET.Element],
) -> dict[str, Any]:
    """Append procedural environment dressing to ``world`` and return summary.

    Args:
        room_params: Room parameter dictionary (dimensions, style, seed,
            door/window, floor/wall materials, optional ``_table_pos``).
        openings_by_wall: Door/window opening records grouped by wall name.
        add_material: Callback registering ``(material_name, palette_key,
            texrepeat)`` with the scene's asset element.
        world: Worldbody element list to append generated geoms to.

    Returns:
        Summary dict with counts/names of generated environment features.
    """
    W = float(room_params["dimensions_m"]["width"])
    D = float(room_params["dimensions_m"]["depth"])
    H = float(room_params["dimensions_m"]["height"])
    seed = int(room_params.get("seed", 0))
    rng = random.Random(seed + 1771)
    tx, ty = room_params.get("_table_pos", (0.0, 0.0))[:2]
    taken: list[tuple[float, float, float]] = [(tx, ty, 0.75)]

    # Register environment materials used by this module.
    for mat, key, repeat in (
        ("env_wood_cabinet", "env_wood_cabinet", (1.2, 1.2)),
        ("env_wood_dark", "env_wood_dark", (1.2, 1.2)),
        ("env_counter", "env_counter", (1.5, 1.5)),
        ("env_lab_top", "env_lab_top", (1.2, 1.2)),
        ("env_metal", "env_metal", (1.5, 1.5)),
        ("env_plastic_dark", "env_plastic_dark", (1, 1)),
        ("env_plastic_grey", "env_plastic_grey", (1, 1)),
        ("env_plastic_white", "env_plastic_white", (1, 1)),
        ("env_cardboard", "env_cardboard", (1, 1)),
        ("env_bin_blue", "env_bin_blue", (1, 1)),
        ("env_bin_green", "env_bin_green", (1, 1)),
        ("env_book_red", "env_book_red", (1, 1)),
        ("env_book_blue", "env_book_blue", (1, 1)),
        ("env_book_green", "env_book_green", (1, 1)),
        ("env_book_yellow", "env_book_yellow", (1, 1)),
        ("env_paper", "env_paper", (1, 1)),
        ("env_plant", "env_plant", (1, 1)),
        ("env_plant_dark", "env_plant_dark", (1, 1)),
        ("env_pot", "env_pot", (1, 1)),
        ("env_cloth", "env_cloth", (1, 1)),
        ("env_outlet", "env_outlet", (1, 1)),
        ("env_outlet_dark", "env_outlet_dark", (1, 1)),
        ("env_conduit", "env_conduit", (1, 1)),
        ("env_poster_blueprint", "env_poster_blueprint", (1, 1)),
        ("env_sign_safety", "env_sign_safety", (1, 1)),
        ("env_clock_face", "env_clock_face", (1, 1)),
        ("env_clock_rim", "env_clock_rim", (1, 1)),
        ("env_clock_hand", "env_clock_hand", (1, 1)),
        ("env_rug", "env_rug", (1.4, 1.2)),
    ):
        spec = L.ROOM_MATERIALS.get(key, {})
        tex = None
        if spec.get("texture"):
            tdir = spec["texture"]
            # _add_mat in rooms resolves relative to texturedir ../../ (library/)
            tex = f"textures/{tdir}/albedo.png"
        add_material(mat, key, repeat)
        _ = tex

    before = len(world)
    _add_ceiling_grid(world, room_params, W, D)
    _add_rug(world, room_params, W, D, rng)
    _add_wall_panels(world, room_params, W, D, rng, openings_by_wall)
    _add_outlets(world, room_params, W, D, rng)
    used: set[tuple[str, float]] = set()
    _add_wall_decor(world, room_params, W, D, rng, used)
    cab = _add_cabinet(world, room_params, W, D, rng, 1)
    shelf = _add_wall_shelf(world, room_params, W, D, rng, 2)
    if rng.random() < 0.75:
        cab2 = _add_cabinet(world, room_params, W, D, rng, 3)
        _ = cab2
    _add_floor_plant_and_bin(world, room_params, W, D, rng, taken)
    _ = H
    return {
        "features": ["ceiling_grid", "rug", "outlets", "wall_decor", "cabinet", "wall_shelf", "plant_bin"],
        "geoms": len(world) - before,
        "cabinet": cab,
        "wall_shelf": shelf,
    }
