"""Build all library tables in Blender and export OBJ parts + metadata.

Run:
    tools/third_party/blender/blender -b --python scripts/assets/blender/build_tables.py -- [table_id ...]

Each table directory receives ``table.blend``, one OBJ per material/part,
``collision_top.obj`` (convex top collider for convex top shapes), and
``blender_meta.json``.  The MuJoCo XML builder consumes the metadata.
"""

from __future__ import annotations

import math
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import bpy
from common import (
    add_bevel,
    apply_all_transforms,
    boolean_difference,
    export_part_obj,
    get_material,
    make_box,
    make_cylinder,
    make_ellipse_outline,
    make_prism,
    reset_scene,
    rounded_rect_outline,
    save_blend,
    write_json,
)
from specs import MATERIALS, TABLES

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
LIB = os.path.join(ROOT, "library", "tables")
TEX_DIR = os.path.join(ROOT, "library", "textures")


def _mat(key: str):
    spec = MATERIALS.get(key, {"rgba": [0.7, 0.7, 0.7, 1.0], "roughness": 0.5})
    c = spec["rgba"]
    return get_material(key, (c[0], c[1], c[2]), spec.get("roughness", 0.5), spec.get("metallic", 0.0))


def _top_outline(spec: dict, length: float, width: float) -> list[tuple[float, float]]:
    shape = spec.get("shape", "rounded_rect")
    if shape == "round":
        return make_ellipse_outline(length / 2.0, width / 2.0, 64)
    if shape == "boat":
        pts = []
        n = 56
        for i in range(n):
            t = 2 * math.pi * i / n
            c, s = math.cos(t), math.sin(t)
            x = (length / 2.0) * math.copysign(abs(c) ** 0.72, c)
            y = (width / 2.0) * math.copysign(abs(s) ** 0.90, s)
            pts.append((x, y))
        return pts
    return rounded_rect_outline(length, width, spec.get("corner_radius", 0.02), 10)


def _part(parts: list, name: str, obj, material: str, uv_mode: str = "box"):
    """Register a built object as an exported part."""
    parts.append({"name": name, "obj": obj, "material": material, "uv_mode": uv_mode})


def _collider_box(colliders, name, size, pos, yaw_deg=0.0):
    colliders.append(
        {
            "name": name,
            "type": "box",
            "size": [float(v) for v in size],
            "pos": [float(v) for v in pos],
            "yaw_deg": float(yaw_deg),
        }
    )


def _collider_cyl(colliders, name, radius, height, pos, axis="z"):
    colliders.append(
        {
            "name": name,
            "type": "cylinder",
            "radius": float(radius),
            "height": float(height),
            "pos": [float(v) for v in pos],
            "axis": axis,
        }
    )


def build_table(tid: str, spec: dict) -> dict:
    reset_scene()
    t0 = time.time()
    L, W, H, T = (float(spec[k]) for k in ("length", "width", "height", "top_thickness"))
    edge_w = float(spec.get("edge_band_width", 0.0025))
    inset = float(spec.get("leg_inset", 0.06))
    leg_s = float(spec.get("leg_size", 0.04))
    style = spec.get("style", "corner_4")
    shape = spec.get("shape", "rounded_rect")

    parts: list[dict] = []
    colliders: list[dict] = []

    # --- Tabletop: edge band slab + upper inlay (or two panels around cable strip)
    band_outline = _top_outline(spec, L, W)
    band = make_prism("top_band", band_outline, T, z0=H - T, bevel=0.0015, material=_mat(spec["edge_material"]))
    _part(parts, "top_band", band, spec["edge_material"])

    # Curve cut-out (boolean cylinder removed from a copy of the top inlay/band)
    cable = spec.get("cable_strip")
    if cable:
        strip_w = float(cable["width"])
        panel_w = W - 2 * edge_w
        side_w = (panel_w - strip_w) / 2.0
        for side, sign in (("left", 1), ("right", -1)):
            dict(spec)
            # rounded outline for each wood panel
            outline = rounded_rect_outline(L - 2 * edge_w, side_w, 0.004, 4)
            cy = sign * (strip_w / 2.0 + side_w / 2.0)
            obj = make_prism(
                f"top_{side}",
                outline,
                T + 0.0008,
                z0=H - T,
                location=(0, cy, 0),
                bevel=0.0012,
                material=_mat(spec["top_material"]),
            )
            _part(parts, f"top_{side}", obj, spec["top_material"])
        strip = make_box(
            "cable_strip",
            (L - 2 * edge_w, strip_w, T * 0.96),
            location=(0, float(cable.get("offset", 0.0)), H - T / 2.0 - 0.0005),
            bevel=0.001,
            material=_mat("cable_strip_black"),
        )
        _part(parts, "cable_strip", strip, "cable_strip_black")
        # Flush metal outlet modules with dark socket cut-out appearance
        for i, mx in enumerate(cable.get("modules", [])):
            mw, md = (float(v) for v in cable.get("module_size", [0.16, 0.085]))
            mat_box = make_box(
                f"outlet_module_{i}",
                (mw, md, 0.005),
                location=(float(mx), float(cable.get("offset", 0.0)), H + 0.0015),
                bevel=0.001,
                material=_mat("outlet_metal"),
            )
            _part(parts, f"outlet_module_{i}", mat_box, "outlet_metal")
            for j in range(2):
                sx = float(mx) - mw / 4 + j * mw / 2
                sock = make_box(
                    f"outlet_socket_{i}_{j}",
                    (mw * 0.28, md * 0.42, 0.0015),
                    location=(sx, float(cable.get("offset", 0.0)) + 0.005, H + 0.0045),
                    material=_mat("outlet_socket"),
                )
                _part(parts, f"outlet_socket_{i}_{j}", sock, "outlet_socket")
            # small pin holes / visible slots
        # Brush grommet
        if cable.get("grommet_at") is not None:
            gw, gd = (float(v) for v in cable.get("grommet_size", [0.10, 0.07]))
            gx = float(cable["grommet_at"])
            grommet = make_box(
                "brush_grommet_frame",
                (gw, gd, 0.004),
                location=(gx, float(cable.get("offset", 0.0)), H + 0.0012),
                bevel=0.001,
                material=_mat("outlet_metal"),
            )
            _part(parts, "brush_grommet_frame", grommet, "outlet_metal")
            slot = make_box(
                "brush_grommet_slot",
                (gw * 0.8, gd * 0.55, 0.002),
                location=(gx, float(cable.get("offset", 0.0)), H + 0.0034),
                material=_mat("dark_rubber"),
            )
            _part(parts, "brush_grommet_slot", slot, "dark_rubber")
    else:
        # Inlay: slightly smaller outline raised 0.8 mm above the edge band
        if shape == "curved_cutout":
            R = float(spec.get("cutout_radius", 0.22))
            inlay = make_prism(
                "top_inlay",
                _top_outline(spec, L - 2 * edge_w, W - 2 * edge_w),
                T + 0.0008,
                z0=H - T,
                bevel=0.0012,
                material=_mat(spec["top_material"]),
            )
            cutter = make_cylinder("cutout_cutter", R, T + 0.05, vertices=64, location=(0, -W / 2.0, H - T / 2.0))
            inlay = boolean_difference(inlay, cutter)
            add_bevel(inlay, 0.0012)
            _part(parts, "top_inlay", inlay, spec["top_material"])
            # remove the same cylinder from band by reconstructing band with boolean
        else:
            inlay = make_prism(
                "top_inlay",
                _top_outline(spec, L - 2 * edge_w, W - 2 * edge_w),
                T + 0.0008,
                z0=H - T,
                bevel=0.0012,
                material=_mat(spec["top_material"]),
            )
            _part(parts, "top_inlay", inlay, spec["top_material"])
        if shape == "curved_cutout":
            # top_band was already exported later; replace it with cut version
            R = float(spec.get("cutout_radius", 0.22))
            cutter = make_cylinder("band_cutter", R, T + 0.05, vertices=64, location=(0, -W / 2.0, H - T / 2.0))
            band2 = boolean_difference(band, cutter)
            add_bevel(band2, 0.0015)
            parts[0]["obj"] = band2

    # --- Optional decal (thin plane just above the top surface, UV 0..1)
    decal = spec.get("decal")
    if decal:
        dw = L * float(decal.get("width_frac", 0.6))
        dd = float(decal.get("depth_m", 0.085))
        dy = float(decal.get("offset_y", 0.2))
        z = H + 0.0015
        mesh = bpy.data.meshes.new("decal_mesh")
        verts = [
            (-dw / 2, dy - dd / 2, z),
            (dw / 2, dy - dd / 2, z),
            (dw / 2, dy + dd / 2, z),
            (-dw / 2, dy + dd / 2, z),
        ]
        mesh.from_pydata(verts, [], [(0, 1, 2, 3)])
        mesh.update()
        obj = bpy.data.objects.new("decal", mesh)
        bpy.context.collection.objects.link(obj)
        obj.data.materials.append(_mat("white_laminate_logo"))
        _part(parts, "decal", obj, "white_laminate_logo", uv_mode="planar_xy")

    # --- Collision representation for the tabletop
    colliders.append({"name": "collision_top", "mesh": "collision_top.obj"})
    if shape == "curved_cutout":
        # Export a non-convex cut top for preview, but for physics split into
        # three boxes that avoid the cut-out region.
        colliders.pop()
        R = float(spec.get("cutout_radius", 0.22))
        # side wings full depth
        wing_w = L / 2.0 - R
        _collider_box(colliders, "collision_top_left", [wing_w, W, T], [-L / 4.0 - R / 2.0, 0, H - T / 2.0])
        _collider_box(colliders, "collision_top_right", [wing_w, W, T], [L / 4.0 + R / 2.0, 0, H - T / 2.0])
        # back strip behind the semicircular cut-out
        back_depth = W / 2.0 + R
        _collider_box(
            colliders, "collision_top_back", [2 * R, back_depth, T], [0, W / 2.0 - back_depth / 2.0, H - T / 2.0]
        )

    # --- Legs and understructure
    leg_top = H - T
    leg_count = 0

    def add_leg_box(name, size, pos, mat_key=None):
        obj = make_box(
            name,
            size,
            location=pos,
            bevel=min(0.0025, min(size) * 0.08),
            material=_mat(mat_key or spec["leg_material"]),
        )
        _part(parts, name, obj, mat_key or spec["leg_material"])
        _collider_box(colliders, "collision_" + name, size, pos)

    if style in ("corner_4", "sled"):
        lx = L / 2.0 - inset - leg_s / 2.0
        ly = W / 2.0 - inset - leg_s / 2.0
        if style == "corner_4":
            for sx in (-1, 1):
                for sy in (-1, 1):
                    # rubber foot pad + square tube leg
                    foot_h = 0.010
                    fp = (sx * lx, sy * ly, foot_h / 2.0)
                    add_leg_box(f"leg_foot_{leg_count}", [leg_s * 1.08, leg_s * 1.08, foot_h], fp, "dark_rubber")
                    lp = (sx * lx, sy * ly, foot_h + (leg_top - foot_h) / 2.0)
                    add_leg_box(f"leg_{leg_count}", [leg_s, leg_s, leg_top - foot_h], lp)
                    leg_count += 1
            # apron bars under the top
            ap_h = float(spec.get("apron_height", 0.04))
            ap_t = 0.020
            ap_z = leg_top - ap_h / 2.0
            ai = float(spec.get("apron_inset", inset))
            ax = L / 2.0 - ai - ap_t / 2.0
            ay = W / 2.0 - ai - ap_t / 2.0
            add_leg_box("apron_long_a", [L - 2 * ai, ap_t, ap_h], (0, ay, ap_z))
            add_leg_box("apron_long_b", [L - 2 * ai, ap_t, ap_h], (0, -ay, ap_z))
            add_leg_box("apron_side_a", [ap_t, W - 2 * ai, ap_h], (ax, 0, ap_z))
            add_leg_box("apron_side_b", [ap_t, W - 2 * ai, ap_h], (-ax, 0, ap_z))
            # lower stretcher frame
            sh = spec.get("stretcher_height")
            if sh is not None:
                sh = float(sh)
                st = max(0.018, leg_s * 0.55)
                add_leg_box("stretcher_side_a", [st, W - 2 * inset - leg_s, st], (lx, 0, sh))
                add_leg_box("stretcher_side_b", [st, W - 2 * inset - leg_s, st], (-lx, 0, sh))
                add_leg_box("stretcher_long_a", [L - 2 * inset - leg_s, st, st], (0, ly, sh))
                add_leg_box("stretcher_long_b", [L - 2 * inset - leg_s, st, st], (0, -ly, sh))
        else:  # sled: end frames in the Y-Z plane
            sx = L / 2.0 - inset - leg_s / 2.0
            for s in (-1, 1):
                x = s * sx
                add_leg_box(
                    f"sled_runner_{s}", [leg_s * 1.1, W - 2 * inset, leg_s * 0.75], (x, 0, (leg_s * 0.75) / 2.0)
                )
                for sy in (-1, 1):
                    y = sy * (W / 2.0 - inset - leg_s / 2.0)
                    add_leg_box(
                        f"sled_leg_{s}_{sy}",
                        [leg_s, leg_s, leg_top - leg_s * 0.75],
                        (x, y, leg_s * 0.75 + (leg_top - leg_s * 0.75) / 2.0),
                    )
                    leg_count += 1
                add_leg_box(f"sled_top_rail_{s}", [leg_s, W - 2 * inset, leg_s * 0.75], (x, 0, leg_top - leg_s * 0.375))
            # longitudinal beam connecting sled frames
            add_leg_box("sled_beam", [L - 2 * inset - leg_s, 0.035, 0.045], (0, 0, leg_top - 0.0225))

    elif style == "trestle":
        tx = L / 2.0 - inset - 0.03
        W_in = W - 2 * inset
        for s in (-1, 1):
            x = s * tx
            add_leg_box(f"trestle_top_beam_{s}", [0.06, W_in, 0.045], (x, 0, leg_top - 0.0225))
            add_leg_box(f"trestle_foot_{s}", [0.07, W_in * 0.86, 0.035], (x, 0, 0.0175))
            for sy in (-1, 1):
                y = sy * (W_in / 2.0 - 0.07)
                Hleg = leg_top - 0.045 - 0.035
                # visual leg is slightly splayed; collision box remains vertical
                obj = make_box(
                    f"trestle_leg_{s}_{sy}",
                    [0.05, 0.05, Hleg],
                    location=(x, y, 0.035 + Hleg / 2.0),
                    rotation=(sy * math.radians(5.0), 0, 0),
                    bevel=0.002,
                    material=_mat(spec["leg_material"]),
                )
                _part(parts, f"trestle_leg_{s}_{sy}", obj, spec["leg_material"])
                _collider_box(
                    colliders, f"collision_trestle_leg_{s}_{sy}", [0.05, 0.05, Hleg], (x, y, 0.035 + Hleg / 2.0)
                )
                leg_count += 1
        add_leg_box("trestle_beam", [L - 2 * inset - 0.06, 0.055, 0.060], (0, 0, leg_top - 0.030))

    elif style == "panel_legs":
        px = L / 2.0 - inset - 0.025
        panel_h = leg_top - 0.030
        for s in (-1, 1):
            x = s * px
            add_leg_box(
                f"panel_leg_{s}",
                [0.032, W - 2 * inset - 0.08, panel_h],
                (x, 0, 0.030 + panel_h / 2.0),
                spec["leg_material"],
            )
            add_leg_box(f"panel_foot_{s}", [0.050, W - 2 * inset - 0.04, 0.030], (x, 0, 0.015), spec["leg_material"])
            add_leg_box(
                f"panel_top_rail_{s}",
                [0.050, W - 2 * inset - 0.04, 0.030],
                (x, 0, leg_top - 0.015),
                spec["leg_material"],
            )
            leg_count += 2
        add_leg_box(
            "panel_crossbeam", [L - 2 * inset - 0.10, 0.045, 0.055], (0, 0, leg_top - 0.0275), spec["leg_material"]
        )

    elif style == "pedestal":
        col_h = leg_top - 0.08
        col = make_cylinder(
            "pedestal_column",
            leg_s / 2.0,
            col_h,
            vertices=40,
            location=(0, 0, 0.045 + col_h / 2.0),
            bevel=0.002,
            material=_mat(spec["leg_material"]),
        )
        _part(parts, "pedestal_column", col, spec["leg_material"])
        _collider_cyl(colliders, "collision_pedestal_column", leg_s / 2.0, col_h, (0, 0, 0.045 + col_h / 2.0))
        base_len = min(L, W) * 0.46
        for i in range(2):
            yaw = 0.0 if i == 0 else 90.0
            rot = (0, 0, math.radians(yaw))
            obj = make_box(
                f"pedestal_base_{i}",
                [base_len, 0.065, 0.035],
                location=(0, 0, 0.0175),
                rotation=rot,
                bevel=0.003,
                material=_mat(spec["leg_material"]),
            )
            _part(parts, f"pedestal_base_{i}", obj, spec["leg_material"])
            colliders.append(
                {
                    "name": f"collision_pedestal_base_{i}",
                    "type": "box",
                    "size": [base_len, 0.065, 0.035],
                    "pos": [0, 0, 0.0175],
                    "yaw_deg": yaw,
                }
            )
        top_plate = make_cylinder(
            "pedestal_top_plate",
            leg_s * 1.1,
            0.025,
            vertices=40,
            location=(0, 0, leg_top - 0.0125),
            material=_mat(spec["leg_material"]),
        )
        _part(parts, "pedestal_top_plate", top_plate, spec["leg_material"])
        _collider_cyl(colliders, "collision_pedestal_top_plate", leg_s * 1.1, 0.025, (0, 0, leg_top - 0.0125))

    # --- Optional lower shelf (lab bench)
    shelf = spec.get("lower_shelf")
    if shelf:
        sh_z = float(shelf.get("height", 0.22))
        sh_t = float(shelf.get("thickness", 0.022))
        obj = make_box(
            "lower_shelf",
            [L - 2 * inset - leg_s, W - 2 * inset - leg_s, sh_t],
            location=(0, 0, sh_z + sh_t / 2.0),
            bevel=0.002,
            material=_mat(spec.get("edge_material", "black_edge")),
        )
        _part(parts, "lower_shelf", obj, spec.get("edge_material", "black_edge"))
        _collider_box(
            colliders,
            "collision_lower_shelf",
            [L - 2 * inset - leg_s, W - 2 * inset - leg_s, sh_t],
            (0, 0, sh_z + sh_t / 2.0),
        )

    # --- Export everything
    out_dir = os.path.join(LIB, tid)
    os.makedirs(out_dir, exist_ok=True)
    part_meta = []
    # save blend before transforms are baked (keeps named parts editable)
    save_blend(os.path.join(out_dir, "table.blend"))
    for p in parts:
        apply_all_transforms(p["obj"])
        info = export_part_obj(p["obj"], os.path.join(out_dir, p["name"] + ".obj"), uv_mode=p["uv_mode"])
        info.update({"part": p["name"], "material": p["material"]})
        part_meta.append(info)

    # Convex top collider mesh
    if any(c.get("mesh") == "collision_top.obj" for c in colliders):
        col = make_prism("collision_top", band_outline, T, z0=H - T)
        apply_all_transforms(col)
        export_part_obj(col, os.path.join(out_dir, "collision_top.obj"))

    meta = {
        "id": tid,
        "kind": "table",
        "label": spec["label"],
        "description": spec["description"],
        "source": spec.get("source", "generated"),
        "variation_of": spec.get("variation_of"),
        "reference_images": spec.get("reference_images", []),
        "estimated_dimensions": bool(spec.get("estimated_dimensions", False)),
        "shape": shape,
        "style": style,
        "dimensions_m": {"length": L, "width": W, "height": H, "top_thickness": T},
        "materials": {"top": spec["top_material"], "edge": spec["edge_material"], "leg": spec["leg_material"]},
        "tags": spec.get("tags", []),
        "notes": spec.get("notes", ""),
        "parts": part_meta,
        "colliders": colliders,
        "physics": {"friction": [1.0, 0.02, 0.002], "solref": [0.004, 1.0], "solimp": [0.95, 0.99, 0.001]},
        "build_time_s": round(time.time() - t0, 2),
    }
    write_json(os.path.join(out_dir, "blender_meta.json"), meta)
    return meta


def main():
    argv = sys.argv
    ids = argv[argv.index("--") + 1 :] if "--" in argv else []
    ids = ids or list(TABLES.keys())
    failures = []
    for tid in ids:
        try:
            meta = build_table(tid, TABLES[tid])
            print(f"BUILT table {tid}: {len(meta['parts'])} parts, {len(meta['colliders'])} colliders")
        except Exception:
            failures.append(tid)
            print(f"FAILED table {tid}")
            traceback.print_exc()
    print(f"TABLE_BUILD_DONE total={len(ids)} failures={failures}")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
