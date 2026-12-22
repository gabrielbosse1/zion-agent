#!/usr/bin/env python3
"""Render before/after evidence for the global visual overhaul.

Renders representative and systematic MuJoCo stills under
``docs/evidence/visual_overhaul/after/`` plus contact sheets.  Uses the
classic OpenGL rasteriser via ``mujoco.Renderer`` and the ``balanced`` preset
from :mod:`zion_agent.sim.visual_fidelity`.  No AI inference or physics batch
is run (a handful of app images settle a few physics steps only).

Run: ``.venv/bin/python scripts/assets/render_overhaul_evidence.py``
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from zion_agent.sim import visual_fidelity as vf  # noqa: E402

OUT = ROOT / "docs" / "evidence" / "visual_overhaul"
BEFORE = OUT / "before"
AFTER = OUT / "after"
W, H = 640, 480


def _font(size: int = 14):
    for p in ("/usr/share/fonts/TTF/DejaVuSans.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def render_xml(xml_path: Path, camera: str, out_path: Path,
               settle_steps: int = 0, preset: str = "balanced",
               free_cam: dict | None = None) -> dict:
    t0 = time.time()
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    if settle_steps:
        for _ in range(settle_steps):
            mujoco.mj_step(model, data)
    else:
        mujoco.mj_forward(model, data)
    opts = vf.apply_preset(model, preset)
    model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), W)
    model.vis.global_.offheight = max(int(model.vis.global_.offheight), H)
    renderer = mujoco.Renderer(model, height=H, width=W, max_geom=opts.max_geom)
    try:
        cams = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i)
                for i in range(model.ncam)]
        if free_cam is not None:
            cam_obj = mujoco.MjvCamera()
            mujoco.mjv_defaultCamera(cam_obj)
            cam_obj.type = mujoco.mjtCamera.mjCAMERA_FREE
            pos = np.asarray(free_cam["pos"], dtype=float)
            target = np.asarray(free_cam["target"], dtype=float)
            delta = pos - target
            dist = float(np.linalg.norm(delta))
            cam_obj.lookat[:] = target
            cam_obj.distance = dist
            cam_obj.azimuth = (float(np.degrees(np.arctan2(delta[1], delta[0]))) + 180.0) % 360.0
            cam_obj.elevation = float(-np.degrees(np.arcsin(delta[2] / dist)))
            camera = "free"
            renderer.update_scene(data, camera=cam_obj, scene_option=vf.make_scene_option(opts))
        else:
            if camera not in cams:
                camera = cams[0]
            renderer.update_scene(data, camera=camera, scene_option=vf.make_scene_option(opts))
        vf.apply_render_flags(renderer, opts)
        rgb = np.ascontiguousarray(renderer.render(), dtype=np.uint8)
    finally:
        renderer.close()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(out_path)
    arr = rgb.astype(np.float32)
    return {
        "image": str(out_path.relative_to(ROOT)),
        "camera": camera,
        "width": W, "height": H,
        "mean_rgb": [round(float(v), 1) for v in arr.reshape(-1, 3).mean(axis=0)],
        "std_rgb": round(float(arr.std()), 1),
        "seconds": round(time.time() - t0, 2),
    }


def make_sheet(items: list[tuple[str, Path]], out_path: Path, cols: int,
               thumb: tuple[int, int] = (240, 180)) -> None:
    """Compose a labelled contact sheet."""
    if not items:
        return
    tw, th = thumb
    label_h = 22
    rows = (len(items) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tw, rows * (th + label_h)), (24, 26, 30))
    draw = ImageDraw.Draw(sheet)
    font = _font(12)
    for idx, (label, path) in enumerate(items):
        r, c = divmod(idx, cols)
        x, y = c * tw, r * (th + label_h)
        try:
            im = Image.open(path).convert("RGB")
            im.thumbnail((tw, th))
            sheet.paste(im, (x + (tw - im.width) // 2, y + (th - im.height) // 2))
        except Exception:
            draw.rectangle([x, y, x + tw, y + th], fill=(60, 40, 40))
        draw.text((x + 4, y + th + 4), label[:38], fill=(230, 230, 225), font=font)
        draw.rectangle([x, y, x + tw - 1, y + th - 1], outline=(70, 74, 80))
    sheet.save(out_path)


def main() -> int:
    AFTER.mkdir(parents=True, exist_ok=True)
    index: list[dict] = []

    # ---- 1. app scenes: matching before/after + review angles
    app_specs = [
        ("app_pick_place", "pick_place", "overhead_rgb", 50),
        ("app_sorting", "sorting", "overhead_rgb", 50),
        ("app_connector", "connector", "overhead_rgb", 50),
        ("app_pick_place_oblique", "pick_place", "free", 50),
        ("app_sorting_oblique", "sorting", "free", 50),
        ("app_connector_oblique", "connector", "free", 50),
        ("app_pick_place_wide", "pick_place", "free", 50),
        ("app_sorting_wide", "sorting", "free", 50),
        ("app_connector_wide", "connector", "free", 50),
        ("app_connector_server_closeup", "connector", "free", 50),
    ]
    app_free = {
        "_oblique": {"pos": [-1.55, -1.65, 1.45], "target": [0.28, 0.0, 0.18], "fov": 55},
        "_wide": {"pos": [-2.00, -1.75, 1.95], "target": [0.10, 0.0, 0.55], "fov": 68},
        "_server_closeup": {"pos": [0.26, -0.46, 0.34], "target": [0.50, -0.05, 0.215], "fov": 48},
    }
    for name, scene, cam, steps in app_specs:
        xml = ROOT / "src" / "zion_agent" / "sim" / "assets" / f"scene_{scene}.xml"
        free = None
        for suffix, spec in app_free.items():
            if name.endswith(suffix) and cam == "free":
                free = spec
                break
        try:
            meta = render_xml(xml, cam, AFTER / f"{name}.png", settle_steps=steps, free_cam=free)
            meta.update({"group": "app_scene", "name": name, "scene": scene})
            index.append(meta)
            print("RENDERED", name, meta["seconds"], "s")
        except Exception as exc:
            print("FAILED", name, type(exc).__name__, exc)

    # ---- 2. matching before/after library + task samples
    matched = [
        ("lib_bench_white_logo", ROOT / "library/scenes/bench_white_logo_reference/scene.xml", "cam_oblique"),
        ("lib_bench_conference", ROOT / "library/scenes/bench_conference_cable_table/scene.xml", "cam_oblique"),
        ("lib_rnd_01_a", ROOT / "library/scenes/rnd_01_a/scene.xml", "cam_oblique"),
        ("task_net_sfp", ROOT / "library/task_scenes/net_install_sfp_module_into_switch__v01/scene.xml", "cam_oblique"),
        ("task_pc_gpu", ROOT / "library/task_scenes/pc_install_gpu_in_pcie_slot__v01/scene.xml", "cam_oblique"),
        ("task_hh_scoop", ROOT / "library/task_scenes/hh_001_scoop_blocks_to_bin__v01/scene.xml", "cam_oblique"),
    ]
    for name, xml, cam in matched:
        if not xml.exists():
            continue
        try:
            meta = render_xml(xml, cam, AFTER / f"{name}.png")
            meta.update({"group": "before_after_sample", "name": name})
            index.append(meta)
            print("RENDERED", name, meta["seconds"], "s")
        except Exception as exc:
            print("FAILED", name, type(exc).__name__, exc)

    # ---- 3. all 36 library scenes
    lib_items = []
    lib_dir = ROOT / "library" / "scenes"
    for d in sorted(p for p in lib_dir.iterdir() if (p / "scene.xml").exists()):
        try:
            meta = render_xml(d / "scene.xml", "cam_oblique", AFTER / f"lib_{d.name}.png")
            meta.update({"group": "library_scene", "name": d.name})
            index.append(meta)
            lib_items.append((d.name, AFTER / f"lib_{d.name}.png"))
        except Exception as exc:
            print("FAILED lib", d.name, type(exc).__name__, exc)
    print("library scenes rendered:", len(lib_items))

    # ---- 4. all 24 room shells
    room_items = []
    room_dir = ROOT / "library" / "rooms"
    for d in sorted(p for p in room_dir.iterdir() if (p / "room.xml").exists()):
        try:
            meta = render_xml(d / "room.xml", "cam_room_wide", AFTER / f"room_{d.name}.png")
            meta.update({"group": "room_shell", "name": d.name})
            index.append(meta)
            room_items.append((d.name, AFTER / f"room_{d.name}.png"))
        except Exception as exc:
            print("FAILED room", d.name, type(exc).__name__, exc)
    print("rooms rendered:", len(room_items))

    # ---- 5. representative task scenes across every domain + key assets
    task_dir = ROOT / "library" / "task_scenes"
    tasks_manifest = json.loads((ROOT / "library/manifests/tasks.json").read_text())
    chosen: list[str] = []
    for dom in sorted({t["domain"] for t in tasks_manifest["tasks"]}):
        t = next(x for x in tasks_manifest["tasks"] if x["domain"] == dom)
        if t.get("scene_ids"):
            chosen.append(t["scene_ids"][0])
    extra = [
        "net_install_sfp_module_into_switch__v01",
        "net_insert_ethernet_behind_patch_panel_crowded__v01",
        "pc_install_gpu_in_pcie_slot__v01",
        "pc_install_cpu_into_socket__v01",
        "pc_inspect_motherboard_standoffs__v01",
        "elec_install_single_breaker__v01",
        "elec_insert_eu_plug_into_strip__v01",
        "elec_measure_wall_outlet_voltage__v01",
        "mech_gear_spur__v01",
        "hh_004_kettle_pour_cup__v01",
        "hh_003_bottle_pour_into_mug__v01",
    ]
    for sid in extra:
        if (task_dir / sid / "scene.xml").exists() and sid not in chosen:
            chosen.append(sid)
    task_items = []
    for sid in chosen:
        xml = task_dir / sid / "scene.xml"
        if not xml.exists():
            continue
        try:
            meta = render_xml(xml, "cam_oblique", AFTER / f"task_{sid}.png")
            meta.update({"group": "task_scene", "name": sid})
            index.append(meta)
            task_items.append((sid, AFTER / f"task_{sid}.png"))
        except Exception as exc:
            print("FAILED task", sid, type(exc).__name__, exc)
    print("task scenes rendered:", len(task_items))

    # ---- contact sheets
    # before/after rows for the matched 9 samples
    ba_rows = []
    for name, _, _ in matched[:6]:
        b = BEFORE / f"{name}.png"
        a = AFTER / f"{name}.png"
        if b.exists() and a.exists():
            ba_rows.append((name, b, a))
    for app_name, scene in (("app_pick_place", "pick_place"),
                            ("app_sorting", "sorting"),
                            ("app_connector", "connector")):
        b = BEFORE / f"{app_name}.png"
        a = AFTER / f"{app_name}.png"
        if b.exists() and a.exists():
            ba_rows.append((app_name, b, a))
    if ba_rows:
        tw, th, lh = 360, 270, 24
        sheet = Image.new("RGB", (2 * tw, len(ba_rows) * (th + lh)), (22, 24, 28))
        dr = ImageDraw.Draw(sheet)
        font = _font(14)
        for ri, (name, bp, ap) in enumerate(ba_rows):
            y = ri * (th + lh)
            for ci, (tag, path) in enumerate((("BEFORE", bp), ("AFTER", ap))):
                im = Image.open(path).convert("RGB")
                im.thumbnail((tw, th))
                sheet.paste(im, (ci * tw + (tw - im.width) // 2, y))
                dr.text((ci * tw + 6, y + th + 3), f"{name} — {tag}", fill=(235, 235, 230), font=font)
        sheet.save(OUT / "before_after.png")

    make_sheet(lib_items, OUT / "library_scenes_after.png", cols=6)
    make_sheet(room_items, OUT / "rooms_after.png", cols=6)
    make_sheet(task_items, OUT / "task_scenes_after.png", cols=4)

    (OUT / "index.json").write_text(json.dumps({
        "schema": "zion_agent.visual_overhaul.evidence.v1",
        "generated_note": "Rendered with MuJoCo 4.2 classic OpenGL rasteriser on the development notebook (CPU/software EGL), 640x480, visual_fidelity balanced preset.",
        "before_screenshots": sorted(str(p.relative_to(ROOT)) for p in BEFORE.glob("*.png")),
        "after_screenshots": sorted(str(p.relative_to(ROOT)) for p in AFTER.glob("*.png")),
        "shots": index,
        "contact_sheets": ["before_after.png", "library_scenes_after.png",
                           "rooms_after.png", "task_scenes_after.png"],
    }, indent=2))
    print("Wrote", len(index), "after shots and contact sheets")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
