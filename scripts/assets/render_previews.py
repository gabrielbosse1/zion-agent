#!/usr/bin/env python3
"""Render lightweight preview stills of library scenes (development machine).

Uses MuJoCo's classic OpenGL rasteriser through ``mujoco.Renderer`` with the
presets in ``zion_agent.sim.visual_fidelity``.  One renderer is created and
closed per frame to keep memory low; only a handful of scenes should be
rendered on the 8 GB notebook.  Preview images are for visual review only.

Example::

    .venv/bin/python scripts/assets/render_previews.py --preset balanced
    .venv/bin/python scripts/assets/render_previews.py --scene bench_white_logo_reference --camera cam_overhead --preset lightweight_dev

Outputs ``library/previews/<scene>__<camera>.png`` plus an index JSON.
"""

from __future__ import annotations

import argparse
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
from PIL import Image  # noqa: E402

from zion_agent.sim import visual_fidelity as vf  # noqa: E402

DEFAULT_SHOTS = [
    ("bench_white_logo_reference", "cam_oblique"),
    ("bench_white_logo_reference", "cam_overhead"),
    ("bench_similar_blue_clutter", "cam_overhead"),
    ("bench_dark_reflective_objects", "cam_oblique"),
    ("bench_occlusion_clutter", "cam_oblique"),
    ("bench_conference_cable_table", "cam_oblique"),
    ("bench_round_table_manipulation", "cam_oblique"),
    ("bench_narrow_room_small_desk", "cam_oblique"),
    ("bench_curved_desk_reference", "cam_oblique"),
    ("bench_thin_flat_objects", "cam_oblique"),
    ("bench_near_edge_objects", "cam_oblique"),
    ("bench_multi_camera_angles", "cam_oblique"),
    ("bench_lab_bench_similar_greys", "cam_oblique"),
]


def render_shot(scene_id: str, camera: str, preset: str, out_dir: Path,
                width: int | None = None, height: int | None = None) -> dict:
    scene_dir = ROOT / "library" / "scenes" / scene_id
    xml_path = scene_dir / "scene.xml"
    params = json.loads((scene_dir / "params.json").read_text())
    t0 = time.time()
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    opts = vf.apply_preset(model, preset, condition=params.get("lighting"))
    w = int(width or opts.width)
    h = int(height or opts.height)
    # Keep offscreen size consistent with the requested output resolution.
    model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), w)
    model.vis.global_.offheight = max(int(model.vis.global_.offheight), h)
    renderer = mujoco.Renderer(model, height=h, width=w, max_geom=opts.max_geom)
    try:
        scene_opt = vf.make_scene_option(opts)
        renderer.update_scene(data, camera=camera, scene_option=scene_opt)
        vf.apply_render_flags(renderer, opts)
        rgb = renderer.render()
    finally:
        renderer.close()
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{scene_id}__{camera}.png"
    Image.fromarray(rgb).save(out)
    arr = np.asarray(rgb, dtype=np.float32)
    return {
        "scene_id": scene_id, "camera": camera, "preset": preset,
        "width": w, "height": h,
        "image": str(out.relative_to(ROOT)) if out.is_relative_to(ROOT) else str(out),
        "seconds": round(time.time() - t0, 2),
        "mean_rgb": [round(float(v), 1) for v in arr.reshape(-1, 3).mean(axis=0)],
        "std_rgb": round(float(arr.std()), 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scene", action="append", default=[])
    ap.add_argument("--camera", default=None)
    ap.add_argument("--preset", default="balanced", choices=list(vf.presets()))
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--height", type=int, default=None)
    ap.add_argument("--out-dir", default=str(ROOT / "library" / "previews"))
    args = ap.parse_args()
    shots = DEFAULT_SHOTS
    if args.scene:
        shots = []
        for sid in args.scene:
            if args.camera:
                shots.append((sid, args.camera))
            else:
                shots.extend(s for s in DEFAULT_SHOTS if s[0] == sid)
                if not any(s[0] == sid for s in DEFAULT_SHOTS):
                    shots.append((sid, "cam_oblique"))
    out_dir = Path(args.out_dir)
    index = []
    for sid, cam in shots:
        try:
            res = render_shot(sid, cam, args.preset, out_dir, args.width, args.height)
            index.append(res)
            print(f"RENDERED {sid} {cam}: {res['width']}x{res['height']} "
                  f"{res['seconds']}s mean={res['mean_rgb']} -> {res['image']}")
        except Exception as exc:
            print(f"FAILED {sid} {cam}: {type(exc).__name__}: {exc}")
    if index:
        (out_dir / "index.json").write_text(json.dumps({
            "preset": args.preset, "shots": index,
            "note": "Preview stills for visual review on the development notebook; not a benchmark.",
        }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
