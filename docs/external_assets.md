# External CC0 Assets (Poly Haven)

## Purpose

`library/textures/`, `library/external/` and `library/manifests/external_assets.json`
hold a small, license-clean set of external 1k assets for table/office/room scenes.
Everything comes from **Poly Haven** (https://polyhaven.com) and is released under
**CC0 1.0 Universal (public domain dedication)** — see
<https://polyhaven.com/license>. No attribution is legally required under CC0; author
names are still recorded in every `meta.json` and in the manifest for provenance.

## How to re-run

```bash
.venv/bin/python scripts/assets/fetch_external_assets.py
```

The script is idempotent: if a local file exists and its recorded `sha256` matches
`meta.json`, it is reused without network access (a full no-op re-run takes <1 s).
Missing or modified files are re-downloaded atomically (`*.part` → rename) and
hash/MD5/size/PIL-validated. It uses `https://api.polyhaven.com/info/<id>` and
`/files/<id>` with a descriptive `User-Agent`, requests only `1k` JPG maps and `1k`
glTF packages, and refuses any model package estimated above 40 MB. Network or
validation failures are recorded in the manifest's `failures` array and do not stop
the remaining assets. No model inference is performed and no external Python
packages beyond Pillow (already in `.venv`) are required.

## Selection

### Textures (12, albedo/diffuse map only, 1024×1024 JPEG)

| Local id | Intended use | Author |
|---|---|---|
| `oak_veneer_01` | warm oak table/furniture veneer | Jenelle van Heerden |
| `american_walnut_veneer` | dark walnut table/furniture veneer | Jenelle van Heerden |
| `white_oak_veneer` | light wood shelves/cabinets | Jenelle van Heerden |
| `plywood` | utility wood surface / crates | Rob Tuytel |
| `fine_grained_wood` | generic desk/floor wood | Rob Tuytel |
| `dirty_carpet` | office carpet | Rohit Seervi |
| `floor_tiles_02` | kitchen/bath floor tiles | Rob Tuytel |
| `granite_tile` | stone countertop / floor tile | Charlotte Baglioni |
| `painted_plaster_wall` | painted interior wall | Amal Kumar |
| `grey_plaster` | grey plaster wall | Rob Tuytel |
| `metal_plate` | industrial metal panel / frame | Rob Tuytel |
| `marble_01` | polished marble tabletop/floor | Rob Tuytel |

Each texture lives at `library/textures/<id>/albedo.jpg` with a sibling `meta.json`
that records the asset id, source page and API URL, author, CC0 license, resolution,
the original map name, SHA-256/MD5, byte size, PIL-validated image format/size/mode,
and which supplementary maps (normal, roughness, ARM, AO, Metal, Displacement) are
available at 1k but **not** downloaded. Authors are as reported by the Poly Haven
API `/info` endpoint at fetch time; the full author maps are stored in each
`meta.json`.

### Models (8, 1k glTF + `.bin` + 1k JPG textures, self-contained)

| Local id | Intended use | Author | Package size | Vertices / triangles |
|---|---|---|---|---|
| `classic_laptop` | office desk prop | Arrangemonk | 2.18 MB | 13,182 / 14,450 |
| `cardboard_box_01` | packaging prop | Rahul Chaudhary | 2.17 MB | 8,757 / 16,952 |
| `desk_lamp_arm_01` | articulated desk lamp | Kuutti Siitonen, Yann Kervran | 2.88 MB | 18,506 / 24,102 |
| `dining_chair_02` | chair | James Ray Cock | 0.92 MB | 12,891 / 22,013 |
| `office_notepads` | desk stationery | Ulan Cabanilla | 1.33 MB | 497 / 666 |
| `clipboard` | desk/office prop | ProgrammerOnCoffee | 1.79 MB | 4,608 / 6,176 |
| `plastic_container` | tabletop container | PierreB3D | 1.34 MB | 3,747 / 4,070 |
| `ceramic_pot` | tabletop vessel | Aron Łyczek | 1.64 MB | 2,075 / 3,592 |

Every model directory contains the `.gltf`, its `.bin`, `textures/`, and `meta.json`
with source URLs, authors, CC0 license, resolution, per-file byte size/SHA-256/MD5,
and an entrypoint. Vertex/triangle counts and the axis-aligned bounding box are
derived cheaply from glTF accessor metadata (`POSITION` min/max); **node transforms
are not applied**, so bounding boxes are in mesh-local space and should be treated
as indicative only. The model's glTF `buffer`/`image` URIs were verified to resolve
to local files.

## Total size

12 textures ≈ 7.2 MiB (about 7.6 MB decimal); 8 models ≈ 14 MiB (about 14.2 MB
decimal); total ≈ **20.7 MiB** of asset payload (manifest and `meta.json` files add
a few tens of KiB). Well under the ~300 MB budget and the 40 MB per-model cap.

## Candidates considered and not selected

No candidate failed size/download checks; the only rejection criterion was curation
redundancy:

- `black_walnut_veneer_01` — redundant with `american_walnut_veneer`; omitted to keep
  the texture set near 12.
- `modern_arm_chair_01` (1k glTF package ≈ 2.70 MB, 7 included files) — valid
  alternative chair, but `dining_chair_02` is smaller (0.92 MB) and simpler; omitted
  to keep the model set at 8.
- `vintage_stapler` (≈ 2.32 MB) and `wooden_bowl_01` (≈ 1.82 MB) — inspected via the
  files API and accepted size-wise, but left out because the curated set already
  covered desk props/containers.
- `grey_plaster` / others were all fetched successfully; there were **0 failures**.

## Caveats and what was / was not inspected

- **Programmatic checks only.** All 12 albedo JPEGs and all model texture JPEGs were
  validated with Pillow (`Image.verify()` + dimension/mode read; all 12 albedos are
  1024×1024 RGB JPEG). The script also rejects HTML/XML error pages via magic bytes.
  A human/agent did **not** visually inspect every image or render/model the glTF
  files in a viewer, so visual quality, exact orientation and texture tiling were
  not verified by eye.
- **Textures are raw albedo only.** Normal/roughness/ARM maps exist upstream at 1k
  but are not downloaded. Materials still need shader/material assignment, UV
  scaling and roughness/reflectance tuning in Blender or the MJCF `<material>`
  definition. The physical tiling size (`dimensions` in `/info`) is not stored in
  `meta.json` yet; consult the Poly Haven source page if real-world scale matters.
- **Models are visual assets, not MuJoCo-ready.** Poly Haven glTF packages contain
  render meshes and PBR textures only — no collision geoms, mass/inertia, joints or
  physics metadata. Before use in MuJoCo they need inspection and conversion in
  Blender (scale/origin check, decimation where desirable — several are 14k–24k
  triangles — collision-mesh simplification, material simplification, export to
  OBJ/STL/MJCF). Some textures are 1k PBR maps with an ARM packed map, which MuJoCo
  does not consume directly.
- **License provenance is per the Poly Haven API.** Poly Haven states all assets
  are CC0; no per-file license text is bundled. If Poly Haven changes or an id is
  removed, re-running the script will fail that asset and report it under
  `failures` while preserving already-downloaded files.
