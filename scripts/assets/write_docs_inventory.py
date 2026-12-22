#!/usr/bin/env python3
"""Generate the machine-backed inventory document and JSON from manifests.

Outputs:
* ``library/manifests/inventory.json``
* ``docs/asset_library/inventory.md``
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


LIB = ROOT / "library"
MAN = LIB / "manifests"
DOC = ROOT / "docs" / "asset_library"


def _load(name: str) -> dict:
    p = MAN / name
    return json.loads(p.read_text()) if p.exists() else {}


def main() -> int:
    tables = _load("tables.json")
    objects = _load("objects.json")
    rooms = _load("rooms.json")
    scenes = _load("scenes.json")
    external = _load("external_assets.json")
    report = _load("validation_report.json")
    library = _load("library.json")
    robot_scenes = []
    for d in sorted((LIB / "robot_scenes").glob("*")):
        if (d / "scene.json").exists():
            robot_scenes.append(json.loads((d / "scene.json").read_text()))

    inventory = {
        "schema": "zion_agent.assetlib.inventory.v1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "counts": library.get("counts", {}),
        "tables": tables.get("tables", []),
        "objects": objects.get("objects", []),
        "rooms": rooms.get("rooms", []),
        "scenes": scenes.get("scenes", []),
        "robot_scenes": robot_scenes,
        "external_assets": {
            "textures": sorted((external.get("textures") or {}).keys()),
            "models": sorted((external.get("models") or {}).keys()),
            "license": external.get("license"),
        },
        "validation_summary": report.get("summary", {}),
    }
    (MAN / "inventory.json").write_text(json.dumps(inventory, indent=2))

    lines: list[str] = []
    A = lines.append
    A("# Asset, Room and Scene Inventory")
    A("")
    A(
        f"_Generated {inventory['generated_utc']} from the library manifests; do not edit by hand "
        "— re-run `scripts/assets/write_docs_inventory.py`._"
    )
    A("")
    c = inventory["counts"]
    A("## 1. Summary")
    A("")
    A("| Category | Count | Notes |")
    A("|---|---:|---|")
    A(f"| Tables | {c.get('tables', len(tables.get('tables', [])))} | 5 reference reconstructions + 11 variations |")
    A(
        f"| Objects | {c.get('objects', len(objects.get('objects', [])))} | 27 reconstructed/generic + 8 Poly Haven CC0 imports |"
    )
    A(f"| Rooms | {c.get('rooms', len(rooms.get('rooms', [])))} | 12 benchmark rooms + 12 randomized rooms |")
    A(
        f"| Scenes | {c.get('scenes', len(scenes.get('scenes', [])))} | 12 controlled benchmarks + 24 randomized scenes |"
    )
    A(f"| Robot-ready scenes | {len(robot_scenes)} | ReBot B601-RS on a pedestal at realistic table height |")
    A(
        f"| External textures | {len(inventory['external_assets']['textures'])} | Poly Haven CC0 1k albedo maps (PNG companions) |"
    )
    A(f"| Preview stills | {len(list((LIB / 'previews').glob('*.png')))} | Balanced preset, 640x480 / contact sheets |")
    A("")
    st = inventory["validation_summary"]
    A("Validation status (development notebook, see `validation.md`):")
    A("")
    A(f"- Tables validated: {st.get('tables_ok', '?')}/{st.get('tables_total', '?')}")
    A(f"- Objects validated: {st.get('objects_ok', '?')}/{st.get('objects_total', '?')}")
    A(f"- Rooms validated: {st.get('rooms_ok', '?')}/{st.get('rooms_total', '?')}")
    A(f"- Scenes validated: {st.get('scenes_ok', '?')}/{st.get('scenes_total', '?')}")
    A(f"- Robot-ready scenes compile-validated: {st.get('robot_scenes_ok', '?')}/{st.get('robot_scenes_total', '?')}")
    A("")
    A(
        "Status vocabulary: **created** → **structurally validated** → **MuJoCo-load validated** → "
        "**physics smoke tested** → **visually reviewed (preview stills only)** → **ready for dedicated-PC testing**. "
        "No asset is marked physically validated or GPU/dedicated-PC validated yet."
    )
    A("")

    # Tables
    A("## 2. Tables")
    A("")
    A("| ID | Label | Dims L×W×H (m) | Shape / leg style | Source | Refs | Tris | Col. | Status |")
    A("|---|---|---|---|---|---|---:|---:|---|")
    for t in tables.get("tables", []):
        d = t["dimensions_m"]
        refs = ", ".join(Path(r).name for r in t.get("reference_images", [])) or "—"
        dim_mark = " (est.)" if t.get("estimated_dimensions") else ""
        A(
            f"| `{t['id']}` | {t['label']} | {d['length']:.2f} × {d['width']:.2f} × {d['height']:.2f}{dim_mark} "
            f"| {t.get('shape')} / {t.get('style')} | {t['source']} | {refs} | {t.get('triangles', '?')} "
            f"| {t.get('colliders_count', '?')} | {t.get('status')} |"
        )
    A("")
    A(
        "Reference-reconstruction notes and estimated dimensions are also stored in each "
        "`library/tables/<id>/asset.json` and `blender_meta.json`."
    )
    A("")

    # Objects
    A("## 3. Objects")
    A("")
    A("| ID | Label | Source / license | Dims (m) | Mass est. (kg) | Collision | Tris | Status |")
    A("|---|---|---|---|---:|---|---:|---|")
    for o in objects.get("objects", []):
        d = o["dimensions_m"]
        mass = (o.get("physical_properties") or {}).get("mass_kg_estimate")
        lic = o.get("license") or "CC0-1.0 (project-generated)"
        if o.get("source") == "polyhaven_cc0":
            lic = f"CC0 1.0; author {o.get('author', '?')}"
        col = (o.get("collision") or {}).get("mode")
        A(
            f"| `{o['id']}` | {o['label']} | {o['source']} / {lic} | "
            f"{d.get('x', 0):.3f} × {d.get('y', 0):.3f} × {d.get('z', 0):.3f} | "
            f"{mass if mass is not None else '—'} | {col} | {o.get('triangles', '?')} | {o.get('status')} |"
        )
    A("")
    A(
        "All mass/friction/inertia values are **engineering estimates** stored under "
        '`physical_properties.status = "estimated"`; they are not measured values. '
        "External Poly Haven models were rescaled/recentred and given convex-hull or coarse "
        "compound-box colliders; see `external_assets.md` and per-asset `blender_meta.json`."
    )
    A("")

    # Rooms
    A("## 4. Generated Rooms")
    A("")
    A("| ID | Style | W×D×H (m) | Wall / floor / ceiling | Lighting | Openings | Scenes | Status |")
    A("|---|---|---|---|---|---|---|---|")
    for r in rooms.get("rooms", []):
        d = r["dimensions_m"]
        ops = []
        if r.get("door"):
            ops.append(f"door:{r['door']['wall']}")
        if r.get("window"):
            ops.append(f"window:{r['window']['wall']}")
        sc = ", ".join(f"`{s}`" for s in r.get("scenes", [])) or "—"
        A(
            f"| `{r['id']}` | {r['style']} | {d['width']:.2f} × {d['depth']:.2f} × {d['height']:.2f} | "
            f"{r['wall_material']} / {r['floor_material']} / {r['ceiling_material']} | {r['lighting']} | "
            f"{', '.join(ops) or '—'} | {sc} | {r.get('status')} |"
        )
    A("")
    A(
        "Every room XML (`library/rooms/<id>/room.xml`) is a standalone shell (floor, ceiling, four walls, "
        "real door/window gaps, baseboards, frames/glass, optional whiteboard, lighting rig and one camera) "
        "that compiles in MuJoCo."
    )
    A("")

    # Scenes
    A("## 5. Simulation Scenes")
    A("")
    A("| ID | Kind | Room | Table | Objects | Chairs | Cameras | Challenges | Status |")
    A("|---|---|---|---|---:|---:|---|---|---|")
    for s in scenes.get("scenes", []):
        A(
            f"| `{s['scene_id']}` | {s.get('kind')} | `{s.get('room_id')}` | `{s.get('table_asset')}` | "
            f"{s.get('object_count')} | {s.get('chairs', 0)} | {', '.join(s.get('cameras', []))} | "
            f"{', '.join(s.get('challenges', [])) or '—'} | {s.get('status')} |"
        )
    A("")
    A(
        "Per-scene files: `library/scenes/<id>/scene.xml`, `params.json` (explicit, reproducible), "
        "`ground_truth.json` (evaluation-only poses/labels), `scene.json` (manifest/summary). "
        "Scene XML body names for manipulable objects are opaque (`scene_object_01` ...); "
        "asset identities and poses exist only in `ground_truth.json` / manifests."
    )
    A("")

    A("## 6. Robot-Ready Scenes")
    A("")
    A("| ID | Room | Table | Objects | Pedestal elevation (m) | Cameras |")
    A("|---|---|---|---:|---:|---|")
    for rs in robot_scenes:
        A(
            f"| `{rs['scene_id']}` | `{rs.get('room_id')}` | `{rs.get('table_asset')}` | "
            f"{rs.get('object_count')} | {(rs.get('robot') or {}).get('elevation_m')} | "
            f"{', '.join(rs.get('cameras', []))} |"
        )
    A("")
    A(
        "These scenes attach the vendored ReBot B601-RS MJCF (CERN-OHL-W-2.0) to a pedestal so its "
        "workspace sits ~0.10 m above a realistic 0.75–0.90 m tabletop, matching the legacy harness's "
        "relative workspace height. They are compile-validated only; arm IK/reach and physics require "
        "the dedicated PC/harness controller."
    )
    A("")

    A("## 7. External Asset Sources and Licenses")
    A("")
    A(
        "All external assets are from **Poly Haven** under **CC0 1.0 Universal** "
        "(https://polyhaven.com/license); provenance, authors, URLs, hashes and byte counts are in "
        "`library/manifests/external_assets.json` and per-asset `meta.json`."
    )
    A("")
    A("- Textures: " + ", ".join(f"`{t}`" for t in inventory["external_assets"]["textures"]))
    A("- Models: " + ", ".join(f"`{m}`" for m in inventory["external_assets"]["models"]))
    A(
        "- Project-generated textures: `white_laminate`, `white_logo_decal`, `cup_label`, "
        "`gift_pattern`, `fiducial_marker` (CC0, deterministic PIL scripts)."
    )
    A(
        "- Blender 4.5.9 LTS (GPL-3.0-or-later) is installed under `tools/third_party/blender/` for asset "
        "authoring only; its GPL does not cover exported assets."
    )
    A("- MCP for Blender (GPL-3.0-or-later) cloned under `tools/third_party/blender-mcp/` for the authoring bridge.")
    A(
        "- ReBot DevArm MJCF/URDF assets: CERN-OHL-W-2.0, vendored from Seeed-Projects/reBot-DevArm "
        "(existing project asset, used by robot-ready scenes)."
    )
    A("")

    A("## 8. Known Limitations and Approximations")
    A("")
    A(
        "- Dimensions of all five reference-reconstructed tables are **estimated** from single "
        "photographs; undersides/leg frames not visible in the photos are plausible inferences."
    )
    A(
        "- The white table logo strip, cup label, gift-box pattern and fiducial marker are "
        "procedural approximations (not official artwork; the fiducial is not a calibrated tag family)."
    )
    A(
        "- Object geometry is authored from single/multiple reference views with estimated sizes; "
        "slotted/hollow/curved objects use compound primitive colliders that approximate openings."
    )
    A(
        "- External Poly Haven models were converted automatically: scale factors are chosen to be "
        "plausible, collision is a convex hull (concavities filled) except the chair's compound boxes, "
        "and textures use the diffuse/albedo map only (no PBR normal/roughness maps in classic MuJoCo)."
    )
    A(
        "- The kitchen sponge uses soft contact parameters as a practical deformable approximation; "
        "there is no continuum/soft-body (flex) asset yet."
    )
    A(
        "- Classic MuJoCo rendering supports textures, shadow maps, Phong specular and a single "
        "planar reflection approximation, not PBR/normal maps/IBL/global illumination. Filament "
        "(`mujoco.mjrf`) is available in MuJoCo 4.2 and documented in `mujoco_visual_fidelity.md`, "
        "but the generated scenes' lights are tuned for the classic renderer."
    )
    A(
        "- Physics parameters (mass, friction, inertia) are placeholders/estimates; no "
        "dedicated-PC physics validation or real-world measurement has been done."
    )
    A(
        "- Visual review here is limited to a small set of 640×480 preview stills and asset contact "
        "sheets on the development machine; all 36 scenes and all asset variations have not been "
        "reviewed exhaustively."
    )
    A("")

    DOC.mkdir(parents=True, exist_ok=True)
    (DOC / "inventory.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"WROTE {MAN / 'inventory.json'} and {DOC / 'inventory.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
