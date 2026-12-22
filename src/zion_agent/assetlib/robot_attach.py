"""Attach the vendored ReBot B601-RS MJCF to a generated library scene.

Used to prepare robot-ready scene files for the robotics harness / dedicated
PC.  The robot model is the same vendored Seeed reBot-DevArm MJCF used by
``src/zion_agent/sim/engine.py`` (CERN-OHL-W-2.0, see its README).  Because a
realistic table top is ~0.75 m high while the arm's workspace in the legacy
harness scenes is ~0.10 m above its base, the robot can be mounted on a
pedestal of configurable height (``elevation_m``) whose top is at that height.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from . import catalog

ROBOT_XML = catalog.REPO_ROOT / "src" / "zion_agent" / "sim" / "assets" / "rebot_rs" / "mjcf" / "rs_arm_light.xml"


def _key(el: ET.Element) -> tuple[str, str]:
    return el.tag, el.get("name") or el.get("file") or ""


def attach_rebot(
    scene_xml: str,
    *,
    elevation_m: float = 0.65,
    robot_xml: Path = ROBOT_XML,
    pedestal_size_m: tuple[float, float] = (0.24, 0.24),
    add_legacy_camera: bool = True,
) -> str:
    """Return a new scene XML string with the ReBot arm mounted on a pedestal.

    ``elevation_m`` is the height of the robot base above the floor.  The
    default 0.65 m places the arm at the same relative height above a 0.75 m
    table as in the harness's legacy scenes (table top 0.10 m above the arm
    base).  Robot mesh references are rewritten relative to the library root
    (``../src/zion_agent/sim/assets/rebot_rs/meshes/...``) so the combined
    scene compiles standalone with ``mujoco.MjModel.from_xml_path``.
    """
    scene_root = ET.fromstring(scene_xml)
    robot_root = ET.parse(str(robot_xml)).getroot()
    asset_el = scene_root.find("asset")
    if asset_el is None:
        asset_el = ET.SubElement(scene_root, "asset")
    seen = {_key(ch) for ch in asset_el}
    rb_asset = robot_root.find("asset")
    if rb_asset is not None:
        for ch in rb_asset:
            if ch.tag == "mesh":
                f = ch.get("file")
                if f:
                    ch.set("file", f"../src/zion_agent/sim/assets/rebot_rs/meshes/{f}")
            k = _key(ch)
            if k in seen:
                continue
            seen.add(k)
            asset_el.append(ch)

    for tag in ("equality", "contact", "actuator", "tendon"):
        for el in robot_root.findall(tag):
            scene_root.append(el)
        # defaults, if any, are not used by the light robot XML
        for el in robot_root.findall("default"):
            scene_root.append(el)

    wb = scene_root.find("worldbody")
    if wb is None:
        raise ValueError("scene has no worldbody")
    robot_wb = robot_root.find("worldbody")
    if robot_wb is None:
        raise ValueError("robot XML has no worldbody")

    # Pedestal under the robot (visual + collision), with a dark metal finish.
    mat_name = "robot_pedestal_mat"
    if not any(m.get("name") == mat_name for m in asset_el.findall("material")):
        ET.SubElement(
            asset_el,
            "material",
            {
                "name": mat_name,
                "rgba": "0.08 0.085 0.09 1",
                "specular": "0.35",
                "shininess": "0.35",
                "reflectance": "0.06",
            },
        )
    sx, sy = pedestal_size_m
    # pedestal is a static child of worldbody: box from floor to elevation
    pedestal = ET.Element("body", {"name": "robot_pedestal", "pos": "0 0 0"})
    ET.SubElement(
        pedestal,
        "geom",
        {
            "name": "robot_pedestal_geom",
            "type": "box",
            "size": f"{sx / 2:g} {sy / 2:g} {max(elevation_m, 0.01) / 2:g}",
            "pos": f"0 0 {max(elevation_m, 0.01) / 2:g}",
            "material": mat_name,
            "group": "0",
            "contype": "1",
            "conaffinity": "1",
            "friction": "0.9 0.01 0.001",
        },
    )
    # Top flange plate
    ET.SubElement(
        pedestal,
        "geom",
        {
            "name": "robot_pedestal_plate",
            "type": "cylinder",
            "size": f"{max(sx, sy) * 0.62:g} {0.008:g}",
            "pos": f"0 0 {max(elevation_m, 0.01) - 0.008:g}",
            "material": mat_name,
            "group": "0",
            "contype": "1",
            "conaffinity": "1",
        },
    )
    wb.insert(0, pedestal)

    # Insert robot bodies before room geoms/cameras (order does not matter for
    # physics, but keeps the XML readable). Raise base_link to elevation.
    insert_at = 0
    for i, child in enumerate(list(robot_wb)):
        if child.tag == "light":
            wb.insert(insert_at, child)
            insert_at += 1
            continue
        if child.tag == "body" and child.get("name") == "base_link":
            child.set("pos", f"0 0 {elevation_m:g}")
        elif child.tag == "body" and child.get("pos") is None:
            child.set("pos", f"0 0 {elevation_m:g}")
        elif child.tag == "body":
            # other root-level bodies (if any) also need the elevation
            p = [float(v) for v in child.get("pos", "0 0 0").split()]
            p[2] += elevation_m
            child.set("pos", " ".join(f"{v:g}" for v in p))
        wb.insert(insert_at, child)
        insert_at += 1

    # Copy a legacy-compatible camera name alias if the scene has cam_overhead.
    if add_legacy_camera and not any(c.get("name") == "overhead_rgb" for c in wb.findall("camera")):
        for cam in wb.findall("camera"):
            if cam.get("name") == "cam_overhead":
                alias = ET.Element("camera", dict(cam.attrib))
                alias.set("name", "overhead_rgb")
                wb.append(alias)
                break

    ET.indent(scene_root, space="  ")
    return ET.tostring(scene_root, encoding="unicode") + "\n"
