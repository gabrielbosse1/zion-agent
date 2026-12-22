#!/usr/bin/env python3
"""Build two ReBot-ready library scenes (realistic tables + arm on pedestal).

These scenes compile standalone in MuJoCo with the vendored ReBot B601-RS arm
mounted on a 0.65 m pedestal so its workspace sits ~0.10 m above a realistic
0.75 m table top (same relative geometry as the legacy harness table scenes).
They are intended for later harness / dedicated-PC integration; only
compile + static checks are run on the development notebook.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from zion_agent.assetlib import catalog, robot_attach
from zion_agent.assetlib import rooms as R
from zion_agent.assetlib import scenes as S

OUT = ROOT / "library" / "robot_scenes"


def _place_reachable(
    table_id: str, rng: random.Random, object_ids: list[str], x_range=(0.03, 0.25), lx_range=(-0.28, 0.28)
) -> list[dict]:
    """Place objects on the robot-side strip of the table (table-local coords)."""
    meta = S._asset_meta(catalog.get_table(table_id))
    L, W, H = (float(meta["dimensions_m"][k]) for k in ("length", "width", "height"))
    placed = []
    for oid in object_ids:
        entry = catalog.get_object(oid)
        ometa = S._asset_meta(entry)
        dx, dy, dz = S._object_dims(oid)
        ok = False
        for _ in range(3000):
            lx = rng.uniform(*lx_range)
            ly = rng.uniform(*x_range)
            yaw = rng.uniform(0, 360)
            if S._placement_valid(
                table_id, meta.get("shape", "rounded_rect"), 0.0, L, W, lx, ly, dx, dy, yaw, placed, 0.020
            ):
                placed.append(
                    {
                        "asset_id": oid,
                        "role": None,
                        "local_x": round(lx, 4),
                        "local_y": round(ly, 4),
                        "yaw_local_deg": round(yaw, 2),
                        "dims_m": [round(dx, 4), round(dy, 4), round(dz, 4)],
                        "mass_kg_estimate": ometa.get("physical_properties", {}).get("mass_kg_estimate"),
                        "index": len(placed),
                    }
                )
                ok = True
                break
        if not ok:
            print(f"  WARN could not place {oid}")
    return placed


def build_scene(
    seed: int,
    scene_id: str,
    table_id: str,
    object_ids: list[str],
    elevation_m: float = 0.65,
    table_x: float = 0.68,
    lighting: str = "office_daylight",
    label: str = "",
) -> dict:
    rng = random.Random(seed)
    room = R.sample_room_params(
        "office_meeting",
        seed + 7,
        f"room_{scene_id}",
        overrides={
            "dimensions_m": {"width": 4.6, "depth": 3.8, "height": 2.8},
            "wall_material": "wall_white",
            "floor_material": "floor_wood",
            "lighting": lighting,
            "whiteboard": False,
            "door": {
                "wall": "front",
                "offset_m": -1.1,
                "width_m": 0.9,
                "height_m": 2.05,
                "sill_m": 0.0,
                "material": "door_white",
            },
            "window": {"wall": "back", "offset_m": 0.8, "width_m": 1.3, "height_m": 1.2, "sill_m": 0.9},
        },
    )
    L, W, H = S._table_dims(table_id)
    table_pose = {"asset_id": table_id, "x": table_x, "y": 0.0, "yaw_deg": 90.0}
    room["_table_pos"] = (table_x, 0.0, H)
    placed = _place_reachable(table_id, rng, object_ids)
    cams = S.default_cameras(room, table_pose, rng, include_wide=True, width=640, height=480)
    # Extra fixed workspace camera similar to the harness's overhead view
    cams.append(
        {
            "name": "overhead_rgb",
            "role": "legacy_overhead_alias",
            "pos": [round(table_x, 4), 0.0, round(H + 0.95, 4)],
            "target": [round(table_x, 4), 0.0, round(H + 0.02, 4)],
            "fovy_deg": 55.0,
            "width": 640,
            "height": 480,
        }
    )
    params = {
        "schema": "zion_agent.assetlib.scene_params.v1",
        "generator_version": S.GENERATOR_VERSION,
        "scene_id": scene_id,
        "kind": "robot_ready",
        "label": label or scene_id,
        "focus": "ReBot B601-RS mounted on pedestal; reachable objects on realistic tabletop.",
        "seed": seed,
        "challenges": ["robot_ready", "realistic_table_height"],
        "room": room,
        "table": table_pose,
        "objects": placed,
        "chairs": [],
        "floor_props": [],
        "cameras": cams,
        "lighting": room["lighting"],
        "robot": {
            "model": "rebot_b601_rs",
            "elevation_m": elevation_m,
            "pedestal_size_m": [0.24, 0.24],
            "note": "Robot base elevated on pedestal so table top is ~0.10 m above base, matching legacy harness scenes.",
        },
    }
    xml, gt, summary = S.build_scene(params)
    xml_robot = robot_attach.attach_rebot(xml, elevation_m=elevation_m)
    d = OUT / scene_id
    d.mkdir(parents=True, exist_ok=True)
    (d / "scene.xml").write_text(xml_robot, encoding="utf-8")
    (d / "params.json").write_text(json.dumps(params, indent=2))
    (d / "ground_truth.json").write_text(json.dumps(gt, indent=2))
    summary.update(
        {
            "xml": str((d / "scene.xml").relative_to(ROOT)),
            "params": str((d / "params.json").relative_to(ROOT)),
            "ground_truth": str((d / "ground_truth.json").relative_to(ROOT)),
            "robot": params["robot"],
            "requirement": "ReBot arm mesh assets are referenced from src/zion_agent/sim/assets/rebot_rs/meshes (vendored upstream, CERN-OHL-W-2.0).",
        }
    )
    (d / "scene.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    scenes = [
        (
            7101,
            "robot_workspace_white",
            "var_oak_small_desk",
            [
                "grey_square_block",
                "blue_dimpled_block",
                "orange_disc",
                "water_cup_open",
                "purple_snap_frame",
                "sensor_pod",
            ],
            "office_daylight",
            "ReBot-ready workspace on small oak desk (daylight)",
        ),
        (
            7102,
            "robot_workspace_walnut",
            "var_grey_lab_bench",
            [
                "red_gift_box",
                "ceramic_mug",
                "gold_spool_bushing",
                "green_hook_clip",
                "blue_plastic_clip",
                "fiducial_marker",
                "water_cup_open",
            ],
            "office_warm",
            "ReBot-ready workspace on grey lab bench (warm light)",
        ),
    ]
    for seed, sid, table_id, objs, lighting, label in scenes:
        # table height must be ~0.75; check
        _, _, H = S._table_dims(table_id)
        elevation = round(H - 0.10, 3)
        summary = build_scene(
            seed, sid, table_id, objs, elevation_m=elevation, table_x=0.68, lighting=lighting, label=label
        )
        print(f"ROBOT_SCENE {sid}: table={table_id} h={H} objects={summary['object_count']} elevation={elevation}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
