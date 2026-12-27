"""Workcells: a room with a task table, furnished for one episode with parts of any size.

A :class:`Cell` says what stands where: loose items, open bins that can be knocked over, cabinets with a
drawer, fixed blocks (walls, obstacles, platforms) and the look (light, table, camera). ``furnish`` writes it
into the room's MJCF before MuJoCo compiles it, so every episode has its own geometry with correct masses,
inertias and collision shapes. Nothing is moved by script afterwards.

Masses, friction and drawer resistance are estimates for plastic, wood and sheet metal. Items decide the
friction of their contacts (``priority``), because the fingers' own value would hold anything.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import numpy as np

TABLE_Z = 0.10
ROOMS = ("workshop", "kitchen", "storeroom")
COLOURS = {
    "red": (0.86, 0.07, 0.05),
    "blue": (0.03, 0.34, 0.90),
    "yellow": (0.98, 0.74, 0.04),
    "green": (0.08, 0.55, 0.18),
    "purple": (0.45, 0.13, 0.72),
    "orange": (0.96, 0.40, 0.03),
    "black": (0.06, 0.06, 0.07),
    "white": (0.93, 0.93, 0.91),
    "grey": (0.42, 0.44, 0.46),
    "brown": (0.36, 0.23, 0.13),
}
KINDS = ("cube", "block", "slab", "box", "cylinder", "hexagon", "bar", "bottle", "cup", "bracket")
HANDLES = ("fin", "knob", "bar", "post")

_SOLID = {"solref": "0.003 1", "solimp": "0.98 0.995 0.0005"}
_PLATE = 0.003  # thickness of bin walls and floors


@dataclass(frozen=True)
class Item:
    """A loose object. ``size`` is its length, width and height in metres, ``z`` what it stands on."""

    name: str
    kind: str
    colour: str
    size: tuple[float, float, float]
    xy: tuple[float, float]
    yaw_deg: float = 0.0
    z: float = TABLE_Z
    mass_kg: float = 0.06
    friction: float = 0.7
    fragile: bool = False


@dataclass(frozen=True)
class Bin:
    """An open box that stands loose on the table. ``size`` is its outer length, width and height."""

    name: str
    colour: str
    size: tuple[float, float, float]
    xy: tuple[float, float]
    yaw_deg: float = 0.0
    z: float = TABLE_Z
    mass_kg: float = 0.3
    lining: str = ""  # another colour for the floor, so that things of the bin's own colour stand out in it


@dataclass(frozen=True)
class Drawer:
    """A cabinet, fixed to the table, with one drawer.

    ``yaw_deg`` turns it: at 0 the drawer opens towards the robot (-X), at 30 it opens towards (-cos 30, -sin 30).
    ``friction_n`` is what holds it still, ``start_m`` how far it is open at the beginning.
    """

    name: str
    colour: str
    handle: str
    handle_size: tuple[float, float, float]
    size: tuple[float, float, float]
    xy: tuple[float, float]
    yaw_deg: float = 0.0
    z: float = TABLE_Z
    travel_m: float = 0.08
    friction_n: float = 3.0
    start_m: float = 0.0
    body_colour: str = "brown"

    @property
    def opens(self) -> tuple[float, float]:
        """The direction in which it opens, seen from above."""
        turn = math.radians(self.yaw_deg)
        return -math.cos(turn), -math.sin(turn)


@dataclass(frozen=True)
class Block:
    """Something fixed: a wall, an obstacle or a platform. ``size`` holds whole lengths."""

    name: str
    colour: str
    size: tuple[float, float, float]
    xy: tuple[float, float]
    yaw_deg: float = 0.0
    z: float = TABLE_Z


@dataclass(frozen=True)
class Button:
    """A fixed switch or push button that latches when it is pressed far enough."""

    name: str
    colour: str
    radius: float
    height: float
    xy: tuple[float, float]
    yaw_deg: float = 0.0
    z: float = TABLE_Z
    travel_m: float = 0.014
    friction_n: float = 2.0


@dataclass(frozen=True)
class Hinge:
    """A flat lid or door panel on a fixed hinge with a handle near its free edge.

    ``start_open_deg`` is 0 when closed (panel pointing along +X and lying flat) and positive
    when the free edge is raised. Rotation is about the local Y axis.
    """

    name: str
    colour: str
    handle_colour: str
    size: tuple[float, float, float]  # length from hinge, width, thickness
    xy: tuple[float, float]  # hinge point on the table
    yaw_deg: float = 0.0
    z: float = TABLE_Z
    start_open_deg: float = 0.0
    max_open_deg: float = 85.0
    friction_n: float = 0.065  # hinge friction torque, N*m
    handle_radius: float = 0.015
    handle_height: float = 0.040


@dataclass(frozen=True)
class Look:
    """Light and camera. The camera looks from ``eye`` to ``at`` and is rolled a little."""

    light: float = 1.0
    warmth: float = 0.0  # -1 cold, 1 warm
    lamp_xy: tuple[float, float] = (0.38, 0.0)
    table: tuple[float, float, float] = (1.0, 1.0, 1.0)
    eye: tuple[float, float, float] = (0.34, 0.0, 0.82)
    at: tuple[float, float, float] = (0.34, 0.0, TABLE_Z)
    roll_deg: float = 0.0
    fovy_deg: float = 50.0


@dataclass(frozen=True)
class Cell:
    """One furnished workcell."""

    items: tuple[Item, ...] = ()
    bins: tuple[Bin, ...] = ()
    drawers: tuple[Drawer, ...] = ()
    blocks: tuple[Block, ...] = ()
    buttons: tuple[Button, ...] = ()
    hinges: tuple[Hinge, ...] = ()
    look: Look = field(default_factory=Look)


def _numbers(values: object) -> str:
    return " ".join(f"{float(v):.6g}" for v in values)  # type: ignore[attr-defined]


def _geom(body: ET.Element, kind: str, size: object, pos: object, material: str, **more: str) -> ET.Element:
    given = {"type": kind, "size": _numbers(size), "pos": _numbers(pos), "material": material, **_SOLID, **more}
    return ET.SubElement(body, "geom", given)


def _body(parent: ET.Element, name: str, pos: object, yaw_deg: float) -> ET.Element:
    turn = _numbers((0, 0, math.radians(yaw_deg)))
    return ET.SubElement(parent, "body", {"name": name, "pos": _numbers(pos), "euler": turn})


def _hexagon(across: float, length: float) -> str:
    """Corners of a prism with six sides, ``across`` wide between two flat sides, along Z."""
    corners = [
        (across / math.sqrt(3) * math.cos(a), across / math.sqrt(3) * math.sin(a)) for a in np.arange(6) * math.pi / 3
    ]
    return _numbers(v for z in (-length / 2, length / 2) for x, y in corners for v in (x, y, z))


def _shape(asset: ET.Element, body: ET.Element, item: Item, material: str) -> None:
    """The geoms of an item. Its origin is in the middle of its height."""
    length, width, height = item.size
    grip = {"friction": f"{item.friction:.3g} 0.006 0.0003", "priority": "1", "condim": "4"}

    def geom(kind: str, size: object, pos: object, share: float, **more: str) -> None:
        name = f"{item.name}_{len(body.findall('geom'))}"
        _geom(body, kind, size, pos, material, name=name, mass=f"{item.mass_kg * share:.6g}", **grip, **more)

    if item.kind in ("cube", "block", "slab", "box"):
        geom("box", (length / 2, width / 2, height / 2), (0, 0, 0), 1.0)
    elif item.kind == "cylinder":
        geom("cylinder", (width / 2, height / 2), (0, 0, 0), 1.0)
    elif item.kind in ("hexagon", "bar"):
        lying = item.kind == "bar"
        corners = _hexagon(height if lying else width, length if lying else height)
        ET.SubElement(asset, "mesh", {"name": f"{item.name}_mesh", "vertex": corners})
        # Lying down, the prism rests on a flat side, so it does not roll away.
        turn = {"quat": "0.5 0.5 0.5 0.5"} if lying else {}
        given = {"type": "mesh", "mesh": f"{item.name}_mesh", "material": material, "name": f"{item.name}_0"}
        ET.SubElement(body, "geom", {**given, "mass": f"{item.mass_kg:.6g}", **_SOLID, **grip, **turn})
    elif item.kind == "bottle":
        low, neck = 0.66 * height, 0.34 * height
        geom("cylinder", (width / 2, low / 2), (0, 0, (low - height) / 2), 0.85)
        geom("cylinder", (0.24 * width, neck / 2), (0, 0, (height - neck) / 2), 0.15)
    elif item.kind == "cup":
        sides, wall = 12, 0.0035
        radius = width / 2 - wall / 2
        half = (width / 2) * math.tan(math.pi / sides)
        geom("cylinder", (width / 2 - wall, wall / 2), (0, 0, (wall - height) / 2), 0.2)
        for n in range(sides):
            a = 2 * math.pi * n / sides
            at = (radius * math.cos(a), radius * math.sin(a), 0)
            geom("box", (wall / 2, half, height / 2), at, 0.8 / sides, euler=_numbers((0, 0, a)))
    elif item.kind == "bracket":
        thick = 0.45 * width
        long_share = length * thick / (length * thick + (width - thick) * thick)
        geom("box", (length / 2, thick / 2, height / 2), (0, (thick - width) / 2, 0), long_share)
        at = ((thick - length) / 2, thick / 2, 0)
        geom("box", (thick / 2, (width - thick) / 2, height / 2), at, 1 - long_share)
    else:
        raise ValueError(f"unknown kind of item: {item.kind}")


def _add_bin(world: ET.Element, one: Bin, material: str, floor_material: str) -> None:
    length, width, height = one.size
    body = _body(world, one.name, (*one.xy, one.z + height / 2), one.yaw_deg)
    ET.SubElement(body, "freejoint", {"name": f"{one.name}_joint"})
    floor, long_side = length * width, length * height
    short_side = width * height
    whole = floor + 2 * long_side + 2 * short_side
    more = {"friction": "0.6 0.006 0.0003", "priority": "1"}
    parts = [
        ("floor", (length / 2, width / 2, _PLATE / 2), (0, 0, (_PLATE - height) / 2), floor),
        ("left", (length / 2, _PLATE / 2, height / 2), (0, (width - _PLATE) / 2, 0), long_side),
        ("right", (length / 2, _PLATE / 2, height / 2), (0, (_PLATE - width) / 2, 0), long_side),
        ("far", (_PLATE / 2, width / 2 - _PLATE, height / 2), ((length - _PLATE) / 2, 0, 0), short_side),
        ("near", (_PLATE / 2, width / 2 - _PLATE, height / 2), ((_PLATE - length) / 2, 0, 0), short_side),
    ]
    for part, size, pos, area in parts:
        mass = f"{one.mass_kg * area / whole:.6g}"
        look = floor_material if part == "floor" else material
        _geom(body, "box", size, pos, look, name=f"{one.name}_{part}", mass=mass, **more)


def _add_handle(body: ET.Element, one: Drawer, front: float, material: str) -> None:
    """A handle on the front of the drawer, which lies at x = ``front``. ``handle_size``: sticks out, width, height."""
    out, width, height = one.handle_size
    grip = {"density": "0", "friction": "0.8 0.006 0.0003", "priority": "1", "condim": "4"}

    def geom(part: str, kind: str, size: object, pos: object, **more: str) -> None:
        _geom(body, kind, size, pos, material, name=f"{one.name}_handle{part}", **grip, **more)

    middle = front - out / 2
    if one.handle == "fin":
        geom("", "box", (out / 2, width / 2, height / 2), (middle, 0, 0))
    elif one.handle == "knob":  # a round knob on a stem; its axis is the direction of the drawer
        geom("_stem", "cylinder", (0.28 * width, 0.25 * out), (front - 0.25 * out, 0, 0), quat="0.707107 0 0.707107 0")
        geom("", "cylinder", (width / 2, 0.3 * out), (front - 0.7 * out, 0, 0), quat="0.707107 0 0.707107 0")
    elif one.handle == "bar":  # a cross bar on two posts, held at its ends
        for side in (-1, 1):
            at = (front - 0.3 * out, side * 0.3 * width, 0)
            geom(f"_leg{side + 1}", "box", (0.3 * out, 0.003, 0.004), at)
        geom("", "box", (0.2 * out, width / 2, height / 2), (front - 0.8 * out, 0, 0))
    elif one.handle == "post":  # an upright pin on a short arm
        geom("_arm", "box", (0.35 * out, 0.005, 0.004), (front - 0.35 * out, 0, -0.3 * height))
        geom("", "cylinder", (width / 2, height / 2), (front - out + width / 2, 0, 0))
    else:
        raise ValueError(f"unknown handle: {one.handle}")


def _add_drawer(world: ET.Element, one: Drawer, shell: str, inside: str, material: str) -> None:
    """The cabinet's origin is in the middle of its front edge, on the table."""
    length, width, height = one.size
    body = _body(world, one.name + "_cabinet", (*one.xy, one.z), one.yaw_deg)
    board = 0.004

    def side(part: str, size: tuple[float, ...], pos: tuple[float, ...]) -> None:
        _geom(body, "box", size, pos, shell, name=f"{one.name}_{part}")

    side("left", (length / 2, board / 2, height / 2), (length / 2, (width - board) / 2, height / 2))
    side("right", (length / 2, board / 2, height / 2), (length / 2, (board - width) / 2, height / 2))
    side("top", (length / 2, width / 2, board / 2), (length / 2, 0, height - board / 2))
    side("back", (board / 2, width / 2, height / 2), (length - board / 2, 0, height / 2))
    room_y, room_z = width / 2 - board - 0.0015, height - 2 * board
    drawer = _body(body, one.name, (-0.0045 - one.start_m, 0, height / 2 - board / 2), 0.0)
    drawer.set("gravcomp", "1")  # the runners of a real drawer carry it
    mass = 0.08 + 14.0 * length * width * height * 10
    inertia = (width**2 + height**2, length**2 + height**2, length**2 + width**2)
    ET.SubElement(
        drawer,
        "inertial",
        {
            "pos": _numbers((length / 2, 0, 0)),
            "mass": f"{mass:.4g}",
            "diaginertia": _numbers(mass / 12 * v for v in inertia),
        },
    )
    joint = {
        "name": f"{one.name}_joint", "type": "slide", "axis": "-1 0 0", "limited": "true", "armature": "0.01",
        "range": _numbers((0, one.travel_m)), "ref": f"{one.start_m:.6g}", "frictionloss": f"{one.friction_n:.4g}", "damping": "10",
        "solreffriction": "0.002 1", "solimpfriction": "0.9999 0.9999 0.0001",
        "solreflimit": "0.004 1", "solimplimit": "0.98 0.999 0.0005",
    }  # fmt: skip
    ET.SubElement(drawer, "joint", joint)
    light = {"density": "0"}
    _geom(drawer, "box", (0.004, width / 2 - 0.001, room_z / 2), (0, 0, 0), shell, name=f"{one.name}_front", **light)
    tray = length - 0.012
    low = -room_z / 2 + 0.003
    _geom(
        drawer, "box", (tray / 2, room_y, 0.002), (0.004 + tray / 2, 0, low), inside, name=f"{one.name}_tray", **light
    )
    _add_handle(drawer, one, -0.004, material)


def _add_button(world: ET.Element, one: Button, material: str) -> None:
    """A fixed housing with a springless cap that slides down and stays where it was pressed."""
    body = _body(world, one.name, (*one.xy, one.z), one.yaw_deg)
    base_h = one.height * 0.45
    cap_h = one.height * 0.55
    support_h = max(0.004, base_h - one.travel_m)
    _geom(
        body,
        "cylinder",
        (one.radius * 1.25, support_h / 2),
        (0, 0, support_h / 2),
        "cell_grey",
        name=f"{one.name}_base",
        density="0",
    )
    cap = ET.SubElement(
        body, "body", {"name": f"{one.name}_cap", "pos": _numbers((0, 0, base_h + cap_h / 2)), "gravcomp": "1"}
    )
    ET.SubElement(
        cap,
        "joint",
        {
            "name": f"{one.name}_joint",
            "type": "slide",
            "axis": "0 0 -1",
            "limited": "true",
            "range": _numbers((0, one.travel_m)),
            "frictionloss": f"{one.friction_n:.4g}",
            "damping": "0.5",
        },
    )
    _geom(
        cap,
        "cylinder",
        (one.radius, cap_h / 2),
        (0, 0, 0),
        material,
        name=f"{one.name}_cap_geom",
        mass="0.03",
        friction="0.8 0.006 0.0003",
        priority="1",
    )


def _add_hinge(world: ET.Element, one: Hinge, material: str, handle_material: str) -> None:
    """A flat hinged lid with a small upright handle near its far edge."""
    length, width, thick = one.size
    body = _body(world, one.name + "_mount", (*one.xy, one.z + 0.032), one.yaw_deg)
    _geom(
        body, "box", (length / 2, width / 2, 0.032 / 2), (length / 2, 0, -0.016), "cell_grey", name=f"{one.name}_base"
    )
    start = max(0.0, min(one.start_open_deg, one.max_open_deg - 1.0))
    lid = ET.SubElement(
        body,
        "body",
        {"name": one.name, "pos": "0 0 0.006", "euler": _numbers((0, -math.radians(start), 0))},
    )
    low = -math.radians(one.max_open_deg - start)
    high = math.radians(start)
    ET.SubElement(
        lid,
        "joint",
        {
            "name": f"{one.name}_joint",
            "type": "hinge",
            "axis": "0 1 0",
            "limited": "true",
            "range": _numbers((low, high)),
            "frictionloss": f"{one.friction_n:.4g}",
            "damping": "0.08",
            "armature": "0.002",
        },
    )
    mass = 0.05 + 18.0 * length * width * thick
    ET.SubElement(
        lid,
        "inertial",
        {
            "pos": _numbers((length / 2, 0, 0)),
            "mass": f"{mass:.4g}",
            "diaginertia": _numbers(
                (mass / 12 * width**2, mass / 12 * (length**2 + width**2), mass / 12 * (length**2 + 4 * thick**2))
            ),
        },
    )
    _geom(
        lid,
        "box",
        (length / 2, width / 2, thick / 2),
        (length / 2, 0, 0),
        material,
        name=f"{one.name}_panel",
        friction="0.7 0.006 0.0003",
        priority="1",
    )
    handle_body = ET.SubElement(
        lid,
        "body",
        {"name": f"{one.name}_handle", "pos": _numbers((length * 0.78, 0, thick / 2 + one.handle_height * 0.5))},
    )
    _geom(
        handle_body,
        "cylinder",
        (one.handle_radius, one.handle_height / 2),
        (0, 0, 0),
        handle_material,
        name=f"{one.name}_handle_geom",
        mass="0.015",
        friction="0.8 0.006 0.0003",
        priority="1",
    )


def _axes(look: Look) -> str:
    """The camera's x and y axis. Its picture has the robot's X to the right and Y up, before the roll."""
    back = np.subtract(look.eye, look.at).astype(float)
    back /= np.linalg.norm(back)
    right = np.array([1.0, 0.0, 0.0]) - back[0] * back
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    c, s = math.cos(math.radians(look.roll_deg)), math.sin(math.radians(look.roll_deg))
    return _numbers([*(c * right + s * up), *(c * up - s * right)])


def _light(root: ET.Element, look: Look) -> None:
    tint = np.array([1.0 + 0.12 * look.warmth, 1.0, 1.0 - 0.16 * look.warmth]) * look.light
    for light in root.iter("light"):
        for key in ("diffuse", "ambient"):
            if light.get(key):
                value = np.array([float(v) for v in str(light.get(key)).split()])
                light.set(key, _numbers(np.clip(value * tint, 0.0, 1.0)))
        if light.get("name") == "lamp":
            light.set("pos", _numbers((*look.lamp_xy, str(light.get("pos")).split()[2])))


def furnish(root: ET.Element, cell: Cell) -> None:
    """Write a cell into the parsed MJCF of its room."""
    asset, world, custom = root.find("asset"), root.find("worldbody"), root.find("custom")
    assert asset is not None and world is not None
    if custom is None:
        custom = ET.SubElement(root, "custom")
    parts = [*cell.items, *cell.bins, *cell.drawers, *cell.blocks, *cell.buttons, *cell.hinges]
    names = [p.name for p in parts]
    if len(set(names)) != len(names):
        raise ValueError(f"two parts of a cell share a name: {sorted(names)}")
    colours = (
        {p.colour for p in parts}
        | {b.lining for b in cell.bins if b.lining}
        | {d.body_colour for d in cell.drawers}
        | {h.handle_colour for h in cell.hinges}
        | ({"grey"} if cell.drawers or cell.buttons or cell.hinges else set())
    )
    for colour in sorted(colours):
        rgba = _numbers((*COLOURS[colour], 1))
        ET.SubElement(
            asset, "material", {"name": f"cell_{colour}", "rgba": rgba, "specular": "0.3", "shininess": "0.3"}
        )

    def limit(body: str, most: float) -> None:
        for key, value in (("limit_N", most), ("fragile_N", 1.6 * most), ("torque_limit_Nm", 0.1 * most)):
            ET.SubElement(custom, "numeric", {"name": f"force_{key}__{body}", "data": f"{value:g}"})

    for item in cell.items:
        body = _body(world, item.name, (*item.xy, item.z + item.size[2] / 2), item.yaw_deg)
        ET.SubElement(body, "freejoint", {"name": f"{item.name}_joint"})
        _shape(asset, body, item, f"cell_{item.colour}")
        limit(item.name, 12.0 if item.fragile else 45.0)
    for one in cell.bins:
        _add_bin(world, one, f"cell_{one.colour}", f"cell_{one.lining or one.colour}")
        limit(one.name, 40.0)
    for drawer in cell.drawers:
        _add_drawer(world, drawer, f"cell_{drawer.body_colour}", "cell_grey", f"cell_{drawer.colour}")
        limit(drawer.name, 60.0)
    for block in cell.blocks:
        body = _body(world, block.name, (*block.xy, block.z + block.size[2] / 2), block.yaw_deg)
        half = tuple(v / 2 for v in block.size)
        _geom(body, "box", half, (0, 0, 0), f"cell_{block.colour}", name=f"{block.name}_0", friction="0.6 0.006 0.0003")
    for button in cell.buttons:
        _add_button(world, button, f"cell_{button.colour}")
        limit(button.name, 30.0)
    for hinge in cell.hinges:
        _add_hinge(world, hinge, f"cell_{hinge.colour}", f"cell_{hinge.handle_colour}")
        limit(hinge.name, 25.0)

    _light(root, cell.look)
    for camera in world.findall("camera"):
        if camera.get("name") == "overhead_rgb":
            camera.set("pos", _numbers(cell.look.eye))
            camera.set("xyaxes", _axes(cell.look))
            camera.set("fovy", f"{cell.look.fovy_deg:g}")
    for geom in world.iter("geom"):
        if geom.get("name") == "task_table_geom":
            geom.set("rgba", _numbers((*cell.look.table, 1)))


SHOWCASE = Cell(
    items=(
        Item("item_1", "cube", "red", (0.04, 0.04, 0.04), (0.27, -0.20), 15.0),
        Item("item_2", "bottle", "blue", (0.045, 0.045, 0.10), (0.33, -0.10)),
        Item("item_3", "bar", "yellow", (0.09, 0.024, 0.024), (0.36, 0.09), 60.0),
    ),
    bins=(Bin("bin_1", "green", (0.15, 0.12, 0.06), (0.46, 0.21), 10.0),),
    drawers=(Drawer("drawer_1", "orange", "fin", (0.028, 0.014, 0.03), (0.11, 0.10, 0.07), (0.44, -0.10), -10.0),),
)
