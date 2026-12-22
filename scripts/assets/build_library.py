#!/usr/bin/env python3
"""Assemble per-asset MuJoCo XML files and manifests from Blender outputs.

Reads ``library/{tables,objects}/*/blender_meta.json`` (produced by the
Blender builders) and writes:

* ``library/tables/<id>/table.xml`` and ``library/objects/<id>/object.xml``
  — self-contained MJCF models (visual geoms group 1, collision geoms group 3)
  with shared materials/textures under the library-relative ``meshdir`` /
  ``texturedir`` (``../../``).
* ``library/manifests/tables.json`` and ``library/manifests/objects.json``.

The convention keeps visual and collision geometry separate: visual meshes
use ``contype=0 conaffinity=0``; collision proxies carry physics parameters.

Run: ``.venv/bin/python scripts/assets/build_library.py``
"""

from __future__ import annotations

import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from specs import MATERIALS, OBJECTS, TABLES

LIB = ROOT / "library"
TABLES_DIR = LIB / "tables"
OBJECTS_DIR = LIB / "objects"
MANIFEST_DIR = LIB / "manifests"

# material texture_hint -> (texture directory, texrepeat, note)
TEXTURE_MAP = {
    "white_laminate": ("white_laminate", 1.25),
    "white_logo_decal": ("white_logo_decal", 1.0),
    "walnut_veneer": ("fine_grained_wood", 1.10),
    "light_oak": ("oak_veneer_01", 1.10),
    "oak_ash": ("white_oak_veneer", 1.10),
    "cup_label": ("cup_label", 1.0),
    "gift_pattern": ("gift_pattern", 6.25),
    "fiducial_marker": ("fiducial_marker", 1.0),
}


def _tex_path(tex_dir: str) -> str | None:
    d = LIB / "textures" / tex_dir
    for name in ("albedo.png", "albedo.jpg"):
        p = d / name
        if p.exists():
            return f"textures/{tex_dir}/{name}"
    return None


def _mat_xml(asset_el: ET.Element, material_key: str, extra_materials: dict | None = None):
    name = f"mat_{material_key}"
    if extra_materials and material_key in extra_materials:
        m = extra_materials[material_key]
        tex_png = m.get("output_texture")
        if tex_png:
            OBJECTS_DIR / m["_object_id"] / "textures" / Path(tex_png).name
        else:
            pass
        mat = ET.SubElement(
            asset_el,
            "material",
            {
                "name": name,
                "specular": "0.3",
                "shininess": "0.25",
                "reflectance": "0.05",
            },
        )
        return mat
    spec = MATERIALS.get(material_key, {"rgba": [0.7, 0.7, 0.7, 1.0], "roughness": 0.5})
    hint = spec.get("texture_hint")
    if hint and hint in TEXTURE_MAP:
        tex_dir, repeat = TEXTURE_MAP[hint]
        rel = _tex_path(tex_dir)
        if rel is not None:
            tex_name = f"tex_{material_key}"
            if asset_el.find(f"texture[@name='{tex_name}']") is None:
                ET.SubElement(
                    asset_el,
                    "texture",
                    {
                        "type": "2d",
                        "name": tex_name,
                        "file": rel,
                    },
                )
            spec_attr = "0.25" if hint in ("white_logo_decal", "cup_label") else "0.18"
            mat = ET.SubElement(
                asset_el,
                "material",
                {
                    "name": name,
                    "texture": tex_name,
                    "texrepeat": f"{repeat:g} {repeat:g}",
                    "specular": spec_attr,
                    "shininess": "0.25",
                    "reflectance": str(spec.get("reflectance", 0.04)),
                },
            )
            return mat
    rgba = " ".join(f"{v:g}" for v in spec.get("rgba", [0.7, 0.7, 0.7, 1.0]))
    attrs = {"name": name, "rgba": rgba}
    if spec.get("reflectance"):
        attrs["reflectance"] = str(spec["reflectance"])
    if spec.get("metallic"):
        attrs["specular"] = "0.6"
        attrs["shininess"] = "0.5"
    mat = ET.SubElement(asset_el, "material", attrs)
    return mat


def _quat_from_yaw(yaw_deg: float) -> str:
    a = math.radians(yaw_deg) / 2.0
    return f"{math.cos(a):.6f} 0 0 {math.sin(a):.6f}"


def _add_collider_geoms(
    body: ET.Element,
    colliders: list[dict],
    mesh_prefix: str,
    asset_el: ET.Element,
    mesh_files: dict[str, str],
    physics: dict,
    prefix: str,
    mass_each: float | None = None,
    soft: bool = False,
    mesh_dir: str | None = None,
):
    for i, c in enumerate(colliders):
        common = {
            "name": f"col_{prefix}_{c.get('name', i)}",
            "group": "3",
            "contype": "1",
            "conaffinity": "1",
            "friction": " ".join(str(v) for v in physics.get("friction", [1.0, 0.01, 0.001])),
            "solref": physics.get("solref", "0.004 1"),
            "solimp": physics.get("solimp", "0.95 0.99 0.001"),
        }
        for key in ("solref", "solimp"):
            val = common[key]
            if isinstance(val, (list, tuple)):
                common[key] = " ".join(f"{float(v):g}" for v in val)
        if soft:
            common["solref"] = "0.03 1"
            common["solimp"] = "0.85 0.97 0.003"
        if "mesh" in c:
            mesh_name = f"{mesh_prefix}__{Path(c['mesh']).stem}"
            if mesh_name not in mesh_files:
                mesh_files[mesh_name] = f"{mesh_dir or prefix}/{c['mesh']}"
            attrs = dict(common, type="mesh", mesh=mesh_name)
        elif c["type"] == "box":
            sx, sy, sz = c["size"]
            attrs = dict(
                common, type="box", size=f"{sx / 2:g} {sy / 2:g} {sz / 2:g}", pos=" ".join(f"{v:g}" for v in c["pos"])
            )
            if abs(float(c.get("yaw_deg", 0.0))) > 1e-9:
                attrs["quat"] = _quat_from_yaw(float(c["yaw_deg"]))
        elif c["type"] == "cylinder":
            attrs = dict(
                common,
                type="cylinder",
                size=f"{c['radius']:g} {c['height'] / 2:g}",
                pos=" ".join(f"{v:g}" for v in c["pos"]),
            )
            axis = c.get("axis", "z")
            if axis == "x":
                attrs["quat"] = "0.707107 0 0.707107 0"
            elif axis == "y":
                attrs["quat"] = "0.707107 0.707107 0 0"
        else:
            raise ValueError(f"unknown collider {c}")
        if mass_each is not None:
            attrs["mass"] = f"{mass_each:g}"
        ET.SubElement(body, "geom", attrs)


def build_table_xml(tid: str, meta: dict) -> ET.Element:
    root = ET.Element("mujoco", {"model": f"table_{tid}"})
    ET.SubElement(root, "compiler", {"angle": "radian", "meshdir": "../../", "texturedir": "../../"})
    asset_el = ET.SubElement(root, "asset")
    materials_used = []
    for p in meta["parts"]:
        if p["material"] not in materials_used:
            materials_used.append(p["material"])
    for mk in materials_used:
        _mat_xml(asset_el, mk)
    # mesh files
    for p in meta["parts"]:
        attrs = {"name": f"{tid}__{p['part']}", "file": f"tables/{tid}/{p['mesh']}"}
        if p["part"] == "decal":
            attrs["inertia"] = "shell"
        ET.SubElement(asset_el, "mesh", attrs)
    wb = ET.SubElement(root, "worldbody")
    body = ET.SubElement(wb, "body", {"name": tid, "pos": "0 0 0"})
    for p in meta["parts"]:
        ET.SubElement(
            body,
            "geom",
            {
                "name": f"vis_{tid}_{p['part']}",
                "type": "mesh",
                "mesh": f"{tid}__{p['part']}",
                "material": f"mat_{p['material']}",
                "group": "1",
                "contype": "0",
                "conaffinity": "0",
                "density": "0",
            },
        )
    mesh_files = {}
    _add_collider_geoms(
        body,
        meta["colliders"],
        tid,
        asset_el,
        mesh_files,
        meta.get("physics", {}),
        prefix=tid,
        mesh_dir=f"tables/{tid}",
    )
    for mesh_name, rel in mesh_files.items():
        ET.SubElement(asset_el, "mesh", {"name": mesh_name, "file": rel})
    return root


def _prepare_external_textures(oid: str, meta: dict) -> None:
    tdir = OBJECTS_DIR / oid / "textures"
    for mk, m in meta.get("materials", {}).items():
        src = m.get("source_texture")
        if not src or not Path(src).exists():
            m["output_texture"] = None
            continue
        tdir.mkdir(parents=True, exist_ok=True)
        out = tdir / (Path(m["output_texture"]).stem + ".png")
        if not out.exists() or out.stat().st_size == 0:
            img = Image.open(src)
            if img.mode in ("RGBA", "LA", "P"):
                img = img.convert("RGBA")
            else:
                img = img.convert("RGB")
            # Flatten alpha onto mid-grey/white if present to avoid MuJoCo alpha surprises
            if img.mode == "RGBA":
                bg = Image.new("RGB", img.size, (220, 220, 220))
                bg.paste(img, mask=img.split()[-1])
                img = bg
            img.save(out, optimize=True)
        m["output_texture"] = f"textures/{out.name}"


def build_object_xml(oid: str, meta: dict) -> ET.Element:
    root = ET.Element("mujoco", {"model": f"object_{oid}"})
    ET.SubElement(root, "compiler", {"angle": "radian", "meshdir": "../../", "texturedir": "../../"})
    asset_el = ET.SubElement(root, "asset")
    materials_used = []
    for p in meta["parts"]:
        if p["material"] not in materials_used:
            materials_used.append(p["material"])
    extra = meta.get("materials")
    for mk in materials_used:
        if extra and mk in extra:
            m = extra[mk]
            tex = m.get("output_texture")
            if tex:
                ET.SubElement(
                    asset_el,
                    "texture",
                    {
                        "type": "2d",
                        "name": f"tex_{mk}",
                        "file": f"objects/{oid}/{tex}",
                    },
                )
                ET.SubElement(
                    asset_el,
                    "material",
                    {
                        "name": f"mat_{mk}",
                        "texture": f"tex_{mk}",
                        "texrepeat": "1 1",
                        "specular": "0.3",
                        "shininess": "0.25",
                        "reflectance": "0.04",
                    },
                )
            else:
                ET.SubElement(
                    asset_el,
                    "material",
                    {
                        "name": f"mat_{mk}",
                        "rgba": "0.7 0.7 0.7 1",
                        "specular": "0.2",
                        "shininess": "0.2",
                    },
                )
        else:
            _mat_xml(asset_el, mk)
    ext = bool(extra)
    for p in meta["parts"]:
        mattrs = {"name": f"{oid}__{p['part']}", "file": f"objects/{oid}/{p['mesh']}"}
        if ext:
            mattrs["inertia"] = "shell"
        ET.SubElement(asset_el, "mesh", mattrs)
    hull = meta.get("collision", {}).get("hull_mesh")
    if hull:
        ET.SubElement(
            asset_el,
            "mesh",
            {
                "name": f"{oid}__collision_hull",
                "file": f"objects/{oid}/{hull}",
            },
        )
    wb = ET.SubElement(root, "worldbody")
    body = ET.SubElement(wb, "body", {"name": oid, "pos": "0 0 0"})
    phys = meta.get("physical_properties", {})
    friction = float(phys.get("friction_estimate") or 0.55)
    mass = float(phys.get("mass_kg_estimate") or 0.05)
    # Explicit estimated inertial (uniform bbox approximation) so visual meshes
    # never contribute fictitious mass. Clearly marked as an estimate in the manifest.
    bmin = meta.get("bbox_min", [-0.05, -0.05, 0.0])
    bmax = meta.get("bbox_max", [0.05, 0.05, 0.05])
    cx = (bmin[0] + bmax[0]) / 2.0
    cy = (bmin[1] + bmax[1]) / 2.0
    cz = (bmin[2] + bmax[2]) / 2.0
    dx = max(bmax[0] - bmin[0], 1e-3)
    dy = max(bmax[1] - bmin[1], 1e-3)
    dz = max(bmax[2] - bmin[2], 1e-3)
    ixx = mass * (dy * dy + dz * dz) / 12.0
    iyy = mass * (dx * dx + dz * dz) / 12.0
    izz = mass * (dx * dx + dy * dy) / 12.0
    # enforce triangle inequalities for a valid inertia tensor
    max(ixx, iyy, izz)
    ixx = max(ixx, (iyy + izz) * 0.5001)
    iyy = max(iyy, (ixx + izz) * 0.5001)
    izz = max(izz, (ixx + iyy) * 0.5001)
    ET.SubElement(
        body,
        "inertial",
        {
            "pos": f"{cx:g} {cy:g} {cz:g}",
            "mass": f"{mass:g}",
            "diaginertia": f"{ixx:.8g} {iyy:.8g} {izz:.8g}",
        },
    )
    for p in meta["parts"]:
        ET.SubElement(
            body,
            "geom",
            {
                "name": f"vis_{oid}_{p['part']}",
                "type": "mesh",
                "mesh": f"{oid}__{p['part']}",
                "material": f"mat_{p['material']}",
                "group": "1",
                "contype": "0",
                "conaffinity": "0",
                "density": "0",
            },
        )
    colliders = meta.get("colliders") or []
    physics = {"friction": [friction, 0.01, 0.001], "solref": "0.004 1", "solimp": "0.95 0.99 0.001"}
    soft = bool(phys.get("soft_contact", False))
    if colliders:
        mass_each = mass / max(1, len(colliders))
        _add_collider_geoms(body, colliders, oid, asset_el, {}, physics, prefix=oid, mass_each=mass_each, soft=soft)
    elif hull:
        _add_collider_geoms(
            body, [{"name": "hull", "mesh": hull}], oid, asset_el, {}, physics, prefix=oid, mass_each=mass, soft=soft
        )
    else:
        raise ValueError(f"object {oid} has no collision representation")
    return root


def write_xml(path: Path, root: ET.Element) -> None:
    ET.indent(root, space="  ")
    path.write_text(ET.tostring(root, encoding="unicode") + "\n", encoding="utf-8")


def _rel(p: Path) -> str:
    return str(p.relative_to(ROOT))


def main():
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    tables_manifest = []
    objects_manifest = []

    for tid in TABLES:
        d = TABLES_DIR / tid
        meta_path = d / "blender_meta.json"
        if not meta_path.exists():
            print(f"MISSING blender build for table {tid}")
            continue
        meta = json.loads(meta_path.read_text())
        root = build_table_xml(tid, meta)
        write_xml(d / "table.xml", root)
        entry = {
            "id": tid,
            "kind": "table",
            "label": meta["label"],
            "description": meta["description"],
            "source": meta["source"],
            "variation_of": meta.get("variation_of"),
            "reference_images": meta.get("reference_images", []),
            "estimated_dimensions": meta.get("estimated_dimensions", False),
            "dimensions_m": meta["dimensions_m"],
            "shape": meta.get("shape"),
            "style": meta.get("style"),
            "materials": meta.get("materials"),
            "parts_count": len(meta["parts"]),
            "triangles": sum(p["triangles"] for p in meta["parts"]),
            "colliders_count": len(meta["colliders"]),
            "tags": meta.get("tags", []),
            "notes": meta.get("notes", ""),
            "xml": _rel(d / "table.xml"),
            "blend": _rel(d / "table.blend"),
            "status": "created",
            "validation": {},
        }
        tables_manifest.append(entry)
        if tid not in OBJECTS and meta.get("source") != "polyhaven_cc0":
            pass
        # store per-asset manifest too
        (d / "asset.json").write_text(json.dumps(entry, indent=2))

    all_obj_meta = {}
    for d in sorted(OBJECTS_DIR.iterdir()):
        mp = d / "blender_meta.json"
        if d.is_dir() and mp.exists():
            all_obj_meta[d.name] = json.loads(mp.read_text())

    for oid, meta in all_obj_meta.items():
        d = OBJECTS_DIR / oid
        if meta.get("source") == "polyhaven_cc0":
            _prepare_external_textures(oid, meta)
            (d / "blender_meta.json").write_text(json.dumps(meta, indent=2))
        root = build_object_xml(oid, meta)
        write_xml(d / "object.xml", root)
        entry = {
            "id": oid,
            "kind": "object",
            "label": meta["label"],
            "description": meta["description"],
            "source": meta["source"],
            "source_url": meta.get("source_url"),
            "author": meta.get("author"),
            "license": meta.get(
                "license",
                "CC0-1.0 (project-generated)"
                if meta.get("source", "").startswith("reconstructed") or meta.get("source") == "library_object"
                else "see source",
            ),
            "reference_images": meta.get("reference_images", []),
            "dimensions_m": meta["dimensions_m"],
            "parts_count": len(meta["parts"]),
            "triangles": sum(p["triangles"] for p in meta["parts"]),
            "collision": meta.get("collision"),
            "colliders_count": len(meta.get("colliders") or []),
            "physical_properties": meta.get("physical_properties"),
            "category": meta.get("category"),
            "manipulable": meta.get("manipulable"),
            "tags": meta.get("tags", []),
            "xml": _rel(d / "object.xml"),
            "blend": _rel(d / "object.blend") if (d / "object.blend").exists() else None,
            "status": "created",
            "validation": {},
        }
        objects_manifest.append(entry)
        (d / "asset.json").write_text(json.dumps(entry, indent=2))

    (MANIFEST_DIR / "tables.json").write_text(
        json.dumps(
            {
                "schema": "zion_agent.assetlib.tables.v1",
                "count": len(tables_manifest),
                "tables": tables_manifest,
            },
            indent=2,
        )
    )
    (MANIFEST_DIR / "objects.json").write_text(
        json.dumps(
            {
                "schema": "zion_agent.assetlib.objects.v1",
                "count": len(objects_manifest),
                "objects": objects_manifest,
            },
            indent=2,
        )
    )
    print(f"WROTE {len(tables_manifest)} table XMLs, {len(objects_manifest)} object XMLs")


if __name__ == "__main__":
    main()
