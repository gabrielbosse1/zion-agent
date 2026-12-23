"""Convert downloaded Poly Haven CC0 glTF models for the MuJoCo library.

Each external model is imported into Blender, scaled to a sensible real-world
size, recentred so its bottom-centre sits at the origin, split into one OBJ
per source material (so MuJoCo can bind a diffuse texture per part), and given
a convex-hull collision mesh (except the dining chair which gets an automatic
seat/back/leg compound collider).

Output: ``library/objects/ext_<id>/`` with OBJs, ``blender_meta.json`` and
(converted later by the library builder) PNG diffuse textures.

Run:
    tools/third_party/blender/blender -b --python scripts/assets/blender/convert_external.py
"""

from __future__ import annotations

import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import bmesh
import bpy
from common import export_part_obj, write_json
from mathutils import Vector

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
EXT_ROOT = os.path.join(ROOT, "library", "external")
OUT_ROOT = os.path.join(ROOT, "library", "objects")

CONFIG = {
    "cardboard_box_01": {
        "scale": 1.0,
        "category": "room_prop",
        "manipulable": True,
        "usage": "floor/table storage box",
        "hull": True,
    },
    "ceramic_pot": {
        "scale": 0.45,
        "category": "table_prop",
        "manipulable": True,
        "usage": "small tabletop planter/vessel",
        "hull": True,
    },
    "classic_laptop": {
        "scale": 0.52,
        "category": "table_prop",
        "manipulable": True,
        "usage": "open laptop on desk",
        "hull": True,
    },
    "clipboard": {
        "scale": 1.0,
        "category": "table_prop",
        "manipulable": True,
        "usage": "flat office prop",
        "hull": True,
    },
    "desk_lamp_arm_01": {
        "scale": 0.55,
        "category": "table_prop",
        "manipulable": False,
        "usage": "articulated desk lamp",
        "hull": True,
    },
    "dining_chair_02": {
        "scale": 1.0,
        "category": "furniture",
        "manipulable": False,
        "usage": "chair around table",
        "hull": False,
        "chair": True,
    },
    "office_notepads": {
        "scale": 0.50,
        "category": "table_prop",
        "manipulable": True,
        "usage": "stack/pad collection",
        "hull": True,
    },
    "plastic_container": {
        "scale": 0.60,
        "category": "table_prop",
        "manipulable": False,
        "usage": "open storage crate",
        "hull": True,
    },
}


def _find_base_image(mat):
    if not mat or not mat.use_nodes:
        return None
    nt = mat.node_tree
    principled = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if principled is None:
        return None
    seen = set()

    def walk(socket):
        for link in socket.links:
            node = link.from_node
            if node in seen:
                continue
            seen.add(node)
            if node.type == "TEX_IMAGE" and node.image:
                return node.image
            for inp in node.inputs:
                img = walk(inp)
                if img is not None:
                    return img
        return None

    return walk(principled.inputs["Base Color"])


def _join_and_normalize(scale: float):
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    for o in bpy.context.scene.objects:
        o.select_set(False)
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    bpy.ops.object.join()
    obj = bpy.context.active_object
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    obj.scale = (scale, scale, scale)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    bpy.context.view_layer.update()
    bb = [Vector(c) for c in obj.bound_box]
    mins = [min(v[i] for v in bb) for i in range(3)]
    maxs = [max(v[i] for v in bb) for i in range(3)]
    cx, cy = (mins[0] + maxs[0]) / 2.0, (mins[1] + maxs[1]) / 2.0
    for v in obj.data.vertices:
        v.co.x -= cx
        v.co.y -= cy
        v.co.z -= mins[2]
    obj.data.update()
    bpy.context.view_layer.update()
    dims = [maxs[i] - mins[i] for i in range(3)]
    return obj, dims


def _convex_hull_obj(obj, path, max_tris=220):
    dup = obj.copy()
    dup.data = obj.data.copy()
    bpy.context.collection.objects.link(dup)
    me = dup.data
    bm = bmesh.new()
    bm.from_mesh(me)
    res = bmesh.ops.convex_hull(bm, input=bm.verts[:], use_existing_faces=False)
    hull_faces = [g for g in res["geom"] if isinstance(g, bmesh.types.BMFace)]
    hull_set = set(hull_faces)
    for f in list(bm.faces):
        if f not in hull_set:
            bm.faces.remove(f)
    used = {v for f in bm.faces for v in f.verts}
    for v in list(bm.verts):
        if v not in used:
            bm.verts.remove(v)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(me)
    bm.free()
    me.calc_loop_triangles()
    # Skip Decimate (it can move vertices outside flat scanned surfaces).
    info = export_part_obj(dup, path, uv_mode="none")
    bpy.data.objects.remove(dup, do_unlink=True)
    return info


def convert_one(asset_id: str, cfg: dict) -> dict:
    d = os.path.join(EXT_ROOT, asset_id)
    gf = glob.glob(os.path.join(d, "*.gltf"))
    if not gf:
        raise FileNotFoundError(f"no gltf in {d}")
    src_meta = json.load(open(os.path.join(d, "meta.json")))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=gf[0])
    obj, dims = _join_and_normalize(cfg["scale"])

    out_id = f"ext_{asset_id}"
    out_dir = os.path.join(OUT_ROOT, out_id)
    os.makedirs(out_dir, exist_ok=True)

    hull_meta = None
    if cfg.get("hull", True) and not cfg.get("chair"):
        hull_meta = _convex_hull_obj(obj, os.path.join(out_dir, "collision_hull.obj"))

    # Separate by material so each OBJ can bind one MuJoCo material/texture.
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.separate(type="MATERIAL")
    bpy.ops.object.mode_set(mode="OBJECT")
    parts_objs = [o for o in bpy.context.selected_objects if o.type == "MESH"]
    if not parts_objs:
        parts_objs = [obj]

    # map material name -> base image
    part_infos = []
    asset_materials = {}
    for i, po in enumerate(sorted(parts_objs, key=lambda o: o.name)):
        po.name = f"part_{i}"
        mat = po.material_slots[0].material if po.material_slots else None
        mat_name = mat.name if mat else "default"
        img = _find_base_image(mat)
        tex_src = bpy.path.abspath(img.filepath) if img is not None else None
        info = export_part_obj(po, os.path.join(out_dir, f"part_{i}.obj"), uv_mode="box")
        mat_key = f"extmat_{asset_id}_{i}"
        asset_materials[mat_key] = {
            "name": mat_key,
            "source_material": mat_name,
            "source_texture": tex_src,
            "texture_png": f"objects/{out_id}/textures/part_{i}.png" if tex_src else None,
            "output_texture": f"textures/part_{i}.png" if tex_src else None,
            "rgba": [0.7, 0.7, 0.7, 1.0],
        }
        info.update({"part": f"part_{i}", "material": mat_key})
        part_infos.append(info)

    colliders = []
    if cfg.get("chair"):
        W, D, H = dims
        # Find which Y side the tall backrest sits on using top-slice vertices.
        top_ys = [v.co.y for v in obj.data.vertices if v.co.z > 0.72 * H]
        back_sign = 1.0 if (sum(top_ys) / max(len(top_ys), 1)) >= 0 else -1.0
        colliders.append(
            {
                "name": "seat",
                "type": "box",
                "size": [0.86 * W, 0.78 * D, 0.09 * H],
                "pos": [0, 0, 0.46 * H],
                "yaw_deg": 0,
            }
        )
        colliders.append(
            {
                "name": "backrest",
                "type": "box",
                "size": [0.82 * W, 0.10 * D, 0.50 * H],
                "pos": [0, back_sign * 0.42 * D, 0.75 * H],
                "yaw_deg": 0,
            }
        )
        for sx in (-1, 1):
            for sy in (-1, 1):
                colliders.append(
                    {
                        "name": f"leg_{sx}_{sy}",
                        "type": "box",
                        "size": [0.07 * W, 0.07 * D, 0.44 * H],
                        "pos": [sx * 0.38 * W, sy * 0.36 * D, 0.22 * H],
                        "yaw_deg": 0,
                    }
                )
    xs, ys, zs = [], [], []
    for p in part_infos:
        for k, arr in enumerate((xs, ys, zs)):
            arr.extend([p["bbox_min"][k], p["bbox_max"][k]])
    dims_final = [round(max(xs) - min(xs), 4), round(max(ys) - min(ys), 4), round(max(zs) - min(zs), 4)]

    meta = {
        "id": out_id,
        "kind": "object",
        "label": src_meta.get("name", asset_id),
        "description": f"Poly Haven CC0 model '{src_meta.get('name', asset_id)}' converted for MuJoCo ({cfg['usage']}).",
        "source": "polyhaven_cc0",
        "source_url": src_meta.get("source_page"),
        "author": src_meta.get("author"),
        "license": "CC0 1.0 Universal",
        "reference_images": [],
        "builder": "external_gltf",
        "category": cfg.get("category", "table_prop"),
        "manipulable": bool(cfg.get("manipulable", True)),
        "conversion": {
            "source_scale": cfg["scale"],
            "source_unit": "metres (assumed)",
            "up_axis": "Z",
            "origin": "bottom-centre",
        },
        "dimensions_m": {"x": dims_final[0], "y": dims_final[1], "z": dims_final[2]},
        "bbox_min": [round(min(xs), 4), round(min(ys), 4), round(min(zs), 4)],
        "bbox_max": [round(max(xs), 4), round(max(ys), 4), round(max(zs), 4)],
        "parts": part_infos,
        "materials": asset_materials,
        "colliders": colliders,
        "collision": {
            "mode": "compound_primitives" if colliders else "convex_hull",
            "hull_mesh": hull_meta["mesh"] if hull_meta else None,
            "hull_triangles": hull_meta["triangles"] if hull_meta else None,
        },
        "physical_properties": {
            "status": "estimated",
            "mass_kg_estimate": 1.0 if cfg.get("manipulable") else 4.0,
            "friction_estimate": 0.55,
            "soft_contact": False,
            "notes": "Mass/friction are engineering placeholders; geometry/material from Poly Haven CC0 with scale/centering modifications; collision is a convex hull or coarse compound boxes, not a measured physical model.",
        },
        "tags": ["external", "polyhaven", "cc0", cfg.get("category", "prop")],
    }
    write_json(os.path.join(out_dir, "blender_meta.json"), meta)
    return meta


def main():
    failures = []
    for asset_id, cfg in CONFIG.items():
        try:
            import time

            t0 = time.time()
            meta = convert_one(asset_id, cfg)
            print(
                f"CONVERTED {asset_id} -> {meta['id']} dims={meta['dimensions_m']} "
                f"parts={len(meta['parts'])} in {time.time() - t0:.1f}s"
            )
        except Exception as exc:
            import traceback

            failures.append(asset_id)
            print(f"FAILED {asset_id}: {exc}")
            traceback.print_exc()
    print(f"EXTERNAL_CONVERT_DONE failures={failures}")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
