#!/usr/bin/env python3
"""Build the three rooms of the targeted tasks: a workshop, a kitchen and a storeroom.

    python scripts/assets/build_room_scenes.py

A room holds the walls, furniture, lights, the overhead camera and the empty task table. What lies on the
table is added for every episode by ``zion_agent.sim.workcell``.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import build_app_scenes as app

DOOR = {"width_m": 0.92, "height_m": 2.06, "sill_m": 0.0}
TABLE_FRICTION = "0.45 0.006 0.0003"  # estimate for plastic on laminate, wood or steel

MATS = {
    "room_top_laminate": {"texture": "textures/white_laminate/albedo.png", "texrepeat": "2 2", "reflectance": 0.05},
    "room_top_oak": {"texture": "textures/oak_veneer_01/albedo.png", "texrepeat": "1.6 1.6", "reflectance": 0.05},
    "room_top_steel": {"texture": "textures/brushed_metal/albedo.png", "texrepeat": "2 2", "reflectance": 0.12},
    "room_tiles": {"texture": "textures/floor_tiles_02/albedo.png", "texrepeat": "4 2", "reflectance": 0.1},
}


def shelf(sc: app.Scene, x: float, y: float, turn: float, width: float, height: float, load: str) -> None:
    """A storage shelf with bins and boxes along a wall."""
    things = {
        "parts": [("app_bin_blue", -0.3, 0.0, 0.11, "bin"), ("app_bin_red", 0.0, 0.0, 0.11, "bin"), ("app_cardboard", 0.3, 0.0, 0.55, "box")],
        "boxes": [("app_cardboard", -0.3, 0.0, 0.11, "box"), ("app_cardboard", 0.05, 0.0, 0.55, "box"), ("app_cardboard", 0.3, 0.0, 0.95, "box")],
    }  # fmt: skip
    app.add_storage_shelf(sc, x, y, 0.0, turn, width, 0.42, height, things[load])


def furniture_kitchen(sc: app.Scene) -> None:
    """A worktop with cupboards, a tiled wall behind it and a tall fridge."""
    for n, y in enumerate((-1.2, -0.4, 0.4, 1.2)):
        sc.wb.append(app._box(f"kitchen_cupboard_{n}", 2.05, y, 0.43, 0.60, 0.78, 0.86, "app_cabinet"))
        sc.wb.append(app._box(f"kitchen_door_{n}", 1.742, y, 0.45, 0.012, 0.74, 0.70, "app_cabinet_dark"))
        sc.wb.append(app._box(f"kitchen_pull_{n}", 1.728, y + 0.30, 0.62, 0.014, 0.014, 0.16, "app_metal"))
    sc.wb.append(app._box("kitchen_worktop", 2.03, 0.0, 0.88, 0.64, 3.2, 0.04, "app_work_top"))
    sc.wb.append(app._box("kitchen_tiles", 2.34, 0.0, 1.20, 0.01, 3.2, 0.60, "room_tiles"))
    sc.wb.append(app._box("kitchen_sink", 1.98, -0.4, 0.895, 0.40, 0.48, 0.012, "app_metal"))
    sc.wb.append(app._cyl("kitchen_tap", 2.22, -0.4, 1.03, 0.014, 0.26, "app_metal"))
    sc.wb.append(app._box("kitchen_fridge", -2.0, 1.35, 0.92, 0.62, 0.64, 1.84, "app_steel"))
    sc.wb.append(app._box("kitchen_fridge_line", -1.688, 1.35, 1.15, 0.006, 0.64, 0.012, "app_metal_dark"))


def build(
    name: str, style: str, seed: int, walls: str, floor: str, light: str, top: str, size: tuple[float, float]
) -> None:
    """Write one room."""
    width, depth = size
    door = {**DOOR, "wall": "front", "offset_m": -0.9, "material": "door_white" if name != "kitchen" else "door_wood"}
    room = app.make_room(
        style, seed, f"room_{name}", width=width, depth=depth, height=2.7,
        overrides={
            "wall_material": walls, "floor_material": floor, "ceiling_material": "ceiling_white", "lighting": light,
            "door": door, "whiteboard": name == "workshop",
            "window": {"wall": "back", "offset_m": 0.5, "width_m": 1.3, "height_m": 1.1, "sill_m": 0.95},
        },
    )  # fmt: skip
    sc = app.Scene(f"room_{name}", room, seed)
    sc.assemble()
    sc.add_materials({**app.COMMON_MATS, **MATS})
    app.add_workbench_base(sc, 0.25, 0.45)
    if name == "kitchen":
        furniture_kitchen(sc)
    else:
        app.add_robot_area_markings(sc)
        load = "parts" if name == "workshop" else "boxes"
        shelf(sc, width / 2 - 0.35, depth / 2 - 0.55, 180.0, 1.05, 1.85, load)
        shelf(sc, 0.35 - width / 2, -0.4, 90.0, 1.4, 0.95 if name == "workshop" else 1.85, load)
    app.add_camera_overhead(sc)
    app.add_task_table(sc, top)
    table = next(g for g in sc.wb.iter("geom") if g.get("name") == "task_table_geom")
    table.set("friction", TABLE_FRICTION)
    lamp = next(e for e in sc.wb.iter("light") if e.get("directional") != "true")
    lamp.set("name", "lamp")
    path = app.OUT / f"scene_room_{name}.xml"
    note = (
        f" Empty {name} for the targeted tasks, written by scripts/assets/build_room_scenes.py. Do not edit by hand. "
    )
    sc.write(path, note)
    print(f"wrote {path.name}: {sum(1 for _ in ET.parse(path).iter('geom'))} geoms")


def main() -> None:
    """Write all rooms."""
    build(
        "workshop", "lab_room", 9101, "wall_offwhite", "floor_wood", "office_daylight", "room_top_laminate", (5.0, 4.4)
    )
    build("kitchen", "home_dining", 9102, "wall_warm", "floor_tile", "office_daylight", "room_top_oak", (4.8, 4.2))
    build(
        "storeroom",
        "storage_room",
        9103,
        "wall_grey_plaster",
        "floor_granite",
        "office_daylight",
        "room_top_steel",
        (4.6, 4.0),
    )


if __name__ == "__main__":
    main()
