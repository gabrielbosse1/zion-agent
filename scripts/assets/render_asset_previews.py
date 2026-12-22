#!/usr/bin/env python3
"""Render small neutral-background previews of every table and object asset.

Also composes two labelled contact sheets under ``library/previews/`` for
visual review.  Uses the classic MuJoCo rasteriser (balanced preset) with one
renderer per asset at low resolution; meant for the development notebook.
"""

from __future__ import annotations

import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import mujoco  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from zion_agent.assetlib import catalog, lighting as L  # noqa: E402
from zion_agent.sim import visual_fidelity as vf  # noqa: E402

OUT = ROOT / "library" / "previews" / "assets"


def _studio_xml(asset_xml: Path, is_table: bool) -> tuple[str, dict]:
    root = ET.parse(str(asset_xml)).getroot()
    comp = root.find("compiler")
    if comp is None:
        comp = ET.SubElement(root, "compiler")
    comp.set("angle", "radian")
    comp.set("meshdir", str(catalog.LIBRARY_ROOT.resolve()) + "/")
    comp.set("texturedir", str(catalog.LIBRARY_ROOT.resolve()) + "/")
    # remove existing option/visual/statistic and rebuild studio rig
    for tag in ("option", "visual", "statistic"):
        for el in list(root.findall(tag)):
            root.remove(el)
    ET.SubElement(root, "option", {"timestep": "0.002", "iterations": "40"})
    asset_el = root.find("asset")
    # neutral studio environment
    asset_el.append(ET.fromstring(
        '<texture type="skybox" builtin="gradient" rgb1="0.42 0.48 0.56" rgb2="0.08 0.09 0.11" width="512" height="3072"/>'))
    asset_el.append(ET.fromstring('<material name="studio_floor_mat" rgba="0.36 0.37 0.38 1" reflectance="0.05"/>'))
    root.append(ET.fromstring(
        '<visual><headlight diffuse="0.30 0.30 0.30" ambient="0.28 0.28 0.29" specular="0.12 0.12 0.12"/>'
        '<global azimuth="135" elevation="-20"/><quality shadowsize="2048"/></visual>'))
    wb = root.find("worldbody")
    # dims from body geoms metadata via blender_meta
    meta_path = asset_xml.parent / "blender_meta.json"
    meta = json.loads(meta_path.read_text())
    if is_table:
        dm = meta["dimensions_m"]
        sx, sy, sz = dm["length"], dm["width"], dm["height"]
        d = max(sx, sy)
        pos = (1.05 * d, -1.15 * d, sz + 0.80 * d)
        target = (0, 0, sz * 0.42)
        fovy = 38.0
    else:
        dm = meta["dimensions_m"]
        sx, sy, sz = dm["x"], dm["y"], dm["z"]
        d = max(sx, sy, sz)
        dist = 0.20 + d * 2.8
        pos = (dist * 0.65, -dist * 0.70, max(0.10, sz * 0.55 + dist * 0.38))
        target = (0, 0, sz * 0.45)
        fovy = 34.0
    # floor
    floor = ET.Element("geom", {
        "name": "studio_floor", "type": "plane", "size": "6 6 0.05",
        "material": "studio_floor_mat", "pos": "0 0 0", "group": "0",
        "contype": "0", "conaffinity": "0", "castshadow": "false",
    })
    wb.insert(0, floor)
    # studio lights
    for attrs in [
        {"pos": f"{d*0.6:g} {-d*0.7:g} {sz + d*0.9:g}", "dir": "-0.5 0.6 -0.8",
         "directional": "true", "diffuse": "0.72 0.70 0.64", "specular": "0.25 0.24 0.22",
         "castshadow": "true"},
        {"pos": f"{-d*0.6:g} {d*0.5:g} {sz + d*0.5:g}", "dir": "0.5 -0.5 -0.6",
         "directional": "true", "diffuse": "0.28 0.31 0.36", "specular": "0.05 0.05 0.06",
         "castshadow": "false"},
        {"pos": f"{-d*0.5:g} {-d*0.6:g} {sz + d*0.4:g}", "dir": "0.4 0.5 -0.5",
         "directional": "true", "diffuse": "0.18 0.19 0.22", "specular": "0.0 0.0 0.0",
         "castshadow": "false"},
    ]:
        wb.insert(0, ET.Element("light", {k: str(v) for k, v in attrs.items()}))
    right, up = L.camera_axes(pos, target)
    cam = ET.Element("camera", {
        "name": "studio_cam", "mode": "fixed",
        "pos": " ".join(f"{v:g}" for v in pos),
        "xyaxes": " ".join(f"{v:.6f}" for v in (*right, *up)),
        "fovy": f"{fovy:g}",
    })
    wb.append(cam)
    ET.SubElement(root, "statistic", {
        "center": f"0 0 {sz*0.45:g}",
        "extent": f"{max(d, 0.2) * 1.15:g}",
    })
    return ET.tostring(root, encoding="unicode"), {"d": d, "sz": sz}


def render_asset(entry, is_table: bool, out_path: Path, w: int = 320, h: int = 256):
    xml_str, info = _studio_xml(entry.xml_path, is_table)
    model = mujoco.MjModel.from_xml_string(xml_str)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    opts = vf.apply_preset(model, "balanced")
    model.vis.global_.offwidth = w
    model.vis.global_.offheight = h
    renderer = mujoco.Renderer(model, height=h, width=w, max_geom=opts.max_geom)
    try:
        so = vf.make_scene_option(opts)
        renderer.update_scene(data, camera="studio_cam", scene_option=so)
        vf.apply_render_flags(renderer, opts)
        rgb = renderer.render()
    finally:
        renderer.close()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(out_path)
    return rgb


def contact_sheet(items: list[tuple[str, Path]], cols: int, out_path: Path,
                  tile=(320, 256)):
    font = ImageFont.load_default()
    rows = (len(items) + cols - 1) // cols
    label_h = 18
    sheet = Image.new("RGB", (cols * tile[0], rows * (tile[1] + label_h)), (20, 20, 22))
    draw = ImageDraw.Draw(sheet)
    for idx, (label, img_path) in enumerate(items):
        r, c = divmod(idx, cols)
        x = c * tile[0]
        y = r * (tile[1] + label_h)
        try:
            im = Image.open(img_path).convert("RGB").resize(tile)
            sheet.paste(im, (x, y))
        except Exception:
            draw.rectangle([x, y, x + tile[0], y + tile[1]], fill=(60, 30, 30))
        draw.text((x + 4, y + tile[1] + 3), label, fill=(230, 230, 230), font=font)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return sheet.size


def main() -> int:
    tables = catalog.list_tables()
    objects = catalog.list_objects()
    table_items, object_items = [], []
    for e in tables:
        out = OUT / f"table_{e.id}.png"
        try:
            render_asset(e, True, out)
            table_items.append((e.id, out))
            print("RENDERED table", e.id)
        except Exception as exc:
            print("FAILED table", e.id, type(exc).__name__, exc)
    for e in objects:
        out = OUT / f"object_{e.id}.png"
        try:
            render_asset(e, False, out)
            object_items.append((e.id, out))
            print("RENDERED object", e.id)
        except Exception as exc:
            print("FAILED object", e.id, type(exc).__name__, exc)
    s1 = contact_sheet(table_items, 4, ROOT / "library" / "previews" / "tables_contact_sheet.png")
    s2 = contact_sheet(object_items, 6, ROOT / "library" / "previews" / "objects_contact_sheet.png")
    print("CONTACT_SHEETS", s1, s2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
