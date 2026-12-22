#!/usr/bin/env python3
"""Render the registered simulation suite with robot arm(s) and build contact sheets.

Covers every scene registered in :mod:`zion_agent.sim.scenes` (legacy harness
scenes + upgraded/new single- and dual-robot showcase scenes).  Robot arm(s)
are placed at the scene's stored pedestal mounts and posed at the ready pose,
then rendered with the classic MuJoCo rasteriser using the ``balanced`` preset.
Also renders close-up inspection views/crops of cables, connectors, snap-fit
clips, buttons and fragile objects for visual verification.

Scope note: this script renders the registered harness simulation suite (25
scenes), not all 1049 task-library variations; the expanded task library stays
compile/static-validation-only on the development notebook per AGENTS.md §33.
No AI inference is executed.  Ground truth is read only by this offline visual
inspection script to aim close-up cameras; it is never written into model-facing
data.

Run from repo root::

    MUJOCO_GL=egl .venv/bin/python scripts/assets/render_simulation_suite.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from zion_agent.config import AppConfig  # noqa: E402
from zion_agent.robots.base import READY_POSE_DEG  # noqa: E402
from zion_agent.robots.registry import RobotRegistry  # noqa: E402
from zion_agent.sim import visual_fidelity as vf  # noqa: E402
from zion_agent.sim.scenes import list_scenes  # noqa: E402

DEFAULT_OUT = ROOT / "docs" / "evidence" / "sim_realism"
LIB_TASK_SCENES = ROOT / "library" / "task_scenes"

# Close-up inspection targets: scene -> list of (label, asset_id or body_name, azimuth, elevation, distance)
CLOSEUPS: dict[str, list[tuple[str, str, float, float, float]]] = {
    "pick_place": [("legacy_red_cube_gripper_clearance", "red_cube", 140.0, -32.0, 0.42)],
    "outlet_plug": [("wall_outlet_prong_contact", "power_plug_us", 165.0, -28.0, 0.34),
                    ("wall_outlet_face", "wall_outlet_duplex", 145.0, -35.0, 0.38)],
    "usb_charger_insert": [("usb_c_charger_port", "usb_charger_brick", 155.0, -30.0, 0.30),
                           ("usb_c_cable_connector", "usb_cable_usbc", 145.0, -35.0, 0.34)],
    "audio_35mm_insert": [("3p5mm_jack_contact", "audio_interface_usb", 155.0, -30.0, 0.33),
                          ("3p5mm_plug_trs", "headphone_plug_35mm", 145.0, -36.0, 0.31)],
    "nvme_awkward_insert": [("nvme_enclosure_usbc", "nvme_usb_enclosure", 150.0, -30.0, 0.34),
                            ("usb_hub_tight_ports", "usb_hub_tight_4port", 150.0, -32.0, 0.33)],
    "pcb_snap_case": [("pcb_snapfit_lid_clips", "pcb_snap_case_lid", 150.0, -30.0, 0.38),
                      ("pcb_case_posts", "pcb_enclosure_base", 145.0, -32.0, 0.38),
                      ("pcb_board_mounting_holes", "pcb_board_small", 155.0, -36.0, 0.32)],
    "dual_pcb_snap_lid": [("dual_snapfit_lid_clips", "pcb_snap_case_lid", 150.0, -26.0, 0.42),
                          ("dual_pcb_case_arms", "pcb_enclosure_base", 145.0, -24.0, 0.50)],
    "dual_hub_usb": [("dual_hub_cable_clearance", "usb_hub_tight_4port", 150.0, -28.0, 0.44),
                     ("dual_cable_connector", "usb_cable_usbc", 145.0, -30.0, 0.42)],
    "audio_35mm_insert": [("3p5mm_jack_contact", "audio_interface_usb", 155.0, -30.0, 0.33)],
    "flat_phone_grasp": [("flat_phone_edge_clearance", "smartphone_flat", 150.0, -25.0, 0.34)],
    "cup_stack": [("cup_stack_rims", "stacking_cup_blue", 150.0, -30.0, 0.38)],
    "table_button_press": [("table_button_collar", "table_button_box", 150.0, -28.0, 0.33)],
    "upgrade_pc_cpu": [("cpu_notch_socket_alignment", "cpu_processor", 150.0, -34.0, 0.30)],
    "upgrade_eu_plug": [("eu_plug_strip_contacts", "power_plug_eu", 150.0, -32.0, 0.36)],
    "upgrade_net_patch": [("patch_panel_rj45_crowded", "patch_panel_12port", 150.0, -30.0, 0.40)],
    "din_terminal_screw": [("din_terminal_screwdriver_contact", "terminal_block_din_4way", 150.0, -32.0, 0.34)],
    "dual_handoff_nvme": [("dual_handoff_nvme_clearance", "nvme_usb_enclosure", 150.0, -26.0, 0.50)],
}


def _font(size: int = 13):
    for p in ("/usr/share/fonts/TTF/DejaVuSans.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _gt_for_scene(scene_id: str) -> dict[str, Any]:
    p = LIB_TASK_SCENES / scene_id / "ground_truth.json"
    if p.is_file():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _target_world(scene_spec: Any, asset_or_body: str, engine: Any, gt: dict[str, Any]) -> list[float] | None:
    for kind in ("objects", "fixtures"):
        for rec in gt.get(kind, []):
            if rec.get("asset_id") == asset_or_body or rec.get("body_name") == asset_or_body:
                pose = rec.get("pose", {})
                dims = rec.get("dimensions_m") or [0.04, 0.04, 0.04]
                return [float(pose.get("x", 0)), float(pose.get("y", 0)),
                        float(pose.get("z", 0)) + float(dims[2]) * 0.5]
    if scene_spec.library_scene_id:
        return None
    # Legacy scenes: look up via engine evaluation helper (offline inspection only).
    pos = engine.body_position(asset_or_body)
    return [float(v) for v in pos] if pos else None


def render_scene(scene_spec: Any, out_dir: Path, *, width: int, height: int, preset: str) -> dict[str, Any]:
    t0 = time.time()
    cfg = AppConfig()
    cfg.sim.render_width = width
    cfg.sim.render_height = height
    rid = f"sim://rebot_b601_rs/{scene_spec.name}"
    system, engine = RobotRegistry.create_system(rid, cfg)
    meta: dict[str, Any] = {
        "scene": scene_spec.name, "label": scene_spec.label,
        "reference_task_id": scene_spec.reference_task_id or None,
        "robot_model": engine.robot_model_name,
        "robot_model_xml": str(engine.robot_model.xml_path),
        "robot_count": len(system.arm_names), "dual": bool(system.is_dual),
        "arm_names": list(system.arm_names),
        "robot_ids": [r.robot_id for r in system],
        "cameras": engine.camera_names(),
        "status": "rendered",
    }
    try:
        system.connect_all()
        # Move each arm to the vendor ready pose so the robot is visibly present.
        for arm_id, robot in system.items():
            try:
                if robot.is_connected:
                    robot.command_joints(dict(READY_POSE_DEG), duration_s=0.35, timeout_s=3.0)
            except Exception as exc:  # pragma: no cover - presentation only
                meta.setdefault("pose_warnings", []).append(f"{arm_id}: {exc}")
        if system.is_dual:
            inter = system.check_inter_robot_collision()
            meta["inter_robot_at_ready"] = {
                "supported": inter.get("supported"), "collision_free": inter.get("collision_free"),
                "min_distance_m": inter.get("min_distance_m"),
            }
        gt = _gt_for_scene(scene_spec.library_scene_id) if scene_spec.library_scene_id else {}
        # Lighting condition (if known to visual_fidelity) for renderer settings.
        cond = None
        if gt:
            lt = gt.get("lighting")
            try:
                if lt in vf.lighting_conditions():
                    cond = lt
            except Exception:
                cond = None
        opts = vf.apply_preset(engine.model, preset, condition=cond)
        cams = engine.camera_names()
        if system.is_dual:
            camera = "cam_oblique" if "cam_oblique" in cams else ("cam_robot_pov" if "cam_robot_pov" in cams else cams[0])
        elif scene_spec.library_scene_id:
            # Robot POV is in front of the robot looking over its arm into the workspace.
            camera = "cam_robot_pov" if "cam_robot_pov" in cams else ("cam_oblique" if "cam_oblique" in cams else cams[0])
        else:
            camera = "overhead_rgb" if "overhead_rgb" in cams else cams[0]
        rgb, _ = engine.render(camera, width=width, height=height, depth=False)
        (out_dir / "renders").mkdir(parents=True, exist_ok=True)
        (out_dir / "closeups").mkdir(parents=True, exist_ok=True)
        img_rel = f"renders/{scene_spec.name}__{camera}.png"
        Image.fromarray(rgb).save(out_dir / img_rel)
        arr = rgb.astype(np.float32)
        meta.update({
            "camera": camera, "image": img_rel,
            "width": int(rgb.shape[1]), "height": int(rgb.shape[0]),
            "mean_rgb": [round(float(v), 1) for v in arr.reshape(-1, 3).mean(axis=0)],
            "std_rgb": round(float(arr.std()), 1),
            "render_seconds": round(time.time() - t0, 2),
            "closeups": [],
        })
        # Close-up inspection views (free observer camera, offline review only).
        for label, target, az, el, dist in CLOSEUPS.get(scene_spec.name, []):
            pos = _target_world(scene_spec, target, engine, gt)
            if pos is None:
                continue
            try:
                crgb, _ = engine.render_observer(width=640, height=480, lookat=pos, distance=dist,
                                                 azimuth=az, elevation=el, show_contacts=False)
                crel = f"closeups/{scene_spec.name}__{label}.png"
                Image.fromarray(crgb).save(out_dir / crel)
                m = {"scene": scene_spec.name, "label": label, "target": target,
                     "image": crel, "lookat_m": [round(float(v), 4) for v in pos],
                     "distance_m": dist, "azimuth_deg": az, "elevation_deg": el,
                     "dual": bool(system.is_dual), "arm_names": list(system.arm_names)}
                # Also save a centre crop from the main render when the target projects inside the frame.
                try:
                    proj = engine.project_point(camera, pos, width=width, height=height)
                    if proj.get("visible") and proj.get("u") is not None:
                        u, v = float(proj["u"]), float(proj["v"])
                        cw, ch = 180, 150
                        x0 = int(max(0, min(rgb.shape[1] - cw, u - cw / 2)))
                        y0 = int(max(0, min(rgb.shape[0] - ch, v - ch / 2)))
                        crop_path = f"closeups/{scene_spec.name}__{label}__crop.png"
                        Image.fromarray(rgb[y0:y0 + ch, x0:x0 + cw]).save(out_dir / crop_path)
                        m["crop_image"] = crop_path
                        m["projected_uv"] = [round(u, 1), round(v, 1)]
                except Exception:
                    pass
                meta["closeups"].append(m)
            except Exception as exc:  # pragma: no cover
                meta.setdefault("closeup_errors", []).append(f"{label}: {exc}")
    except Exception as exc:
        meta["status"] = "failed"
        meta["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            system.disconnect_all()
        except Exception:
            pass
        try:
            if engine is not None:
                engine.close()
        except Exception:
            pass
    meta["elapsed_s"] = round(time.time() - t0, 2)
    return meta


def _make_sheet(items: list[dict[str, Any]], out_path: Path, cols: int,
                thumb: tuple[int, int] = (320, 240)) -> None:
    if not items:
        return
    tw, th = thumb
    label_h = 40
    rows = (len(items) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tw, rows * (th + label_h)), (22, 24, 28))
    draw = ImageDraw.Draw(sheet)
    font = _font(12)
    font_small = _font(10)
    for idx, item in enumerate(items):
        r, c = divmod(idx, cols)
        x, y = c * tw, r * (th + label_h)
        img_path = item.get("image_path")
        try:
            im = Image.open(img_path).convert("RGB")
            im.thumbnail((tw - 4, th - 4))
            sheet.paste(im, (x + (tw - im.width) // 2, y + (th - im.height) // 2))
        except Exception:
            draw.rectangle([x, y, x + tw, y + th], fill=(55, 38, 38))
        dual = bool(item.get("dual"))
        border = (255, 150, 40) if dual else (70, 170, 235)
        draw.rectangle([x, y, x + tw - 1, y + th - 1], outline=border, width=3)
        tag = f"DUAL-ROBOT ({item.get('robot_count', 2)} arms)" if dual else "SINGLE-ROBOT (1 arm)"
        title = str(item.get("scene", ""))
        if "label" in item:
            title = f"{item.get('scene')} — {item.get('label')}"
        draw.text((x + 5, y + th + 4), title[:44], fill=(235, 235, 230), font=font)
        draw.text((x + 5, y + th + 21), tag, fill=border, font=font_small)
    sheet.save(out_path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--preset", default="balanced", choices=list(vf.presets()))
    ap.add_argument("--scene", action="append", default=[])
    ap.add_argument("--skip-closeups", action="store_true")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    global CLOSEUPS
    if args.skip_closeups:
        CLOSEUPS = {}
    specs = list_scenes()
    if args.scene:
        want = set(args.scene)
        specs = [s for s in specs if s.name in want]
    results: list[dict[str, Any]] = []
    for i, spec in enumerate(specs):
        print(f"[{i + 1}/{len(specs)}] rendering {spec.name} ...", flush=True)
        meta = render_scene(spec, out_dir, width=args.width, height=args.height, preset=args.preset)
        meta["image_path"] = str(out_dir / meta["image"]) if meta.get("image") else None
        results.append(meta)
        print(f"    {meta['status']} arms={meta.get('robot_count')} {meta.get('elapsed_s')}s "
              f"{meta.get('error', '')}", flush=True)
    closeups: list[dict[str, Any]] = []
    for meta in results:
        for cu in meta.get("closeups", []):
            entry = dict(cu)
            entry["image_path"] = str(out_dir / cu["image"])
            if cu.get("crop_image"):
                entry["crop_path"] = str(out_dir / cu["crop_image"])
            closeups.append(entry)
    all_items = results
    _make_sheet(all_items, out_dir / "contact_sheet_all_simulations.png", cols=5)
    singles = [r for r in results if not r.get("dual")]
    duals = [r for r in results if r.get("dual")]
    _make_sheet(singles, out_dir / "contact_sheet_single_robot.png", cols=4)
    _make_sheet(duals, out_dir / "contact_sheet_dual_robot.png", cols=4)
    if closeups:
        _make_sheet(closeups, out_dir / "contact_sheet_closeups.png", cols=3)
    index = {
        "schema": "zion_agent.simulation_suite_renders.v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "renderer": "classic MuJoCo OpenGL (software/EGL) via dedicated render thread",
        "preset": args.preset, "width": args.width, "height": args.height,
        "note": ("Renders every registered harness simulation scene (legacy + upgraded/new "
                 "single/dual showcase) with robot arm(s) placed; expanded task-library "
                 "variations remain static/compile-validated per AGENTS.md."),
        "scene_count": len(results),
        "single_robot_scenes": [r["scene"] for r in singles],
        "dual_robot_scenes": [r["scene"] for r in duals],
        "sheets": {
            "all": "contact_sheet_all_simulations.png",
            "single": "contact_sheet_single_robot.png",
            "dual": "contact_sheet_dual_robot.png",
            "closeups": "contact_sheet_closeups.png" if closeups else None,
        },
        "scenes": results,
        "closeups": closeups,
    }
    (out_dir / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    print(f"DONE scenes={len(results)} closeups={len(closeups)} -> {out_dir}")
    return 0 if all(r["status"] == "rendered" for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
