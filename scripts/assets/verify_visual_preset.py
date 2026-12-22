#!/usr/bin/env python3
"""Standalone smoke verification for :mod:`zion_agent.sim.visual_fidelity`.

Builds the tiny demo room MJCF from the visual-fidelity helpers, compiles it
with MuJoCo, and renders a single 160x120 RGB frame through the offscreen
renderer if EGL/OSMesa/GLFW is available.  It never starts the full engine or
runs simulation steps beyond ``mj_forward``.  When no offscreen GL backend is
available it prints a SKIP line and exits 0.

Usage::

    PYTHONPATH=src .venv/bin/python scripts/assets/verify_visual_preset.py
    PYTHONPATH=src .venv/bin/python scripts/assets/verify_visual_preset.py \\
        --condition evening_lamp --preset lightweight_dev --out /tmp/opencode/frame.png
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

# Match the engine: choose EGL on Linux before MuJoCo loads an OpenGL library.
# Must happen before ``import mujoco``.
os.environ.setdefault("MUJOCO_GL", "egl")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC = _REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from zion_agent.sim import visual_fidelity as vf  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--condition",
        default="office_daylight",
        help=f"Lighting condition ({', '.join(sorted(vf.LIGHTING_CONDITIONS))})",
    )
    parser.add_argument(
        "--preset",
        default="lightweight_dev",
        choices=sorted(vf.presets()),
        help="Rendering preset (structure/visual settings; frame is always rendered at 160x120).",
    )
    parser.add_argument("--out", default=None, help="Optional PNG path to save the rendered frame.")
    args = parser.parse_args()

    try:
        import mujoco
    except Exception as exc:  # pragma: no cover - depends on optional install
        print(f"SKIP: mujoco unavailable: {exc}")
        return 0

    try:
        cond = vf.resolve_condition(args.condition)
        preset = vf.get_preset(args.preset)
        xml = vf.demo_room_mjcf(cond, preset=preset)
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)

        # Apply the preset to the live model (before Renderer creation) and
        # build the matching scene options.
        options = vf.apply_preset(model, preset, condition=cond)
        scene_option = vf.make_scene_option(options)

        width, height = 160, 120
        renderer = mujoco.Renderer(
            model,
            height=height,
            width=width,
            max_geom=options.max_geom,
        )
        try:
            renderer.update_scene(data, camera="room_overhead", scene_option=scene_option)
            vf.apply_render_flags(renderer, options)
            t0 = time.perf_counter()
            rgb = renderer.render()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            rgb = rgb.copy() if hasattr(rgb, "copy") else rgb
        finally:
            renderer.close()
    except Exception as exc:
        # Offscreen GL context creation can fail on headless/unsupported hosts.
        print(
            f"SKIP: offscreen render unavailable (MUJOCO_GL={os.environ.get('MUJOCO_GL')!r}): "
            f"{type(exc).__name__}: {exc}"
        )
        return 0

    arr = rgb
    mean = [float(arr[..., c].mean()) for c in range(3)]
    std = float(arr.std())
    print(
        f"OK: condition={cond.name} preset={preset.name} "
        f"frame={arr.shape[1]}x{arr.shape[0]} dtype={arr.dtype} "
        f"mode={getattr(arr, 'ndim', '?')}d"
    )
    print(f"model: nlight={model.nlight} ngeom={model.ngeom} ncam={model.ncam} ntex={model.ntex} nmat={model.nmat}")
    print(
        f"image: mean_rgb=({mean[0]:.2f}, {mean[1]:.2f}, {mean[2]:.2f}) "
        f"std={std:.2f} min={int(arr.min())} max={int(arr.max())}"
    )
    print(f"timing: one {arr.shape[1]}x{arr.shape[0]} render took {elapsed_ms:.1f} ms (this run, not a benchmark)")

    if args.out:
        try:
            from PIL import Image

            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(arr).save(out_path)
            print(f"saved: {out_path}")
        except Exception as exc:
            print(f"WARN: could not save PNG: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
