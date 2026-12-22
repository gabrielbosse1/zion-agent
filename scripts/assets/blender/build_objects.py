"""Build all reconstructed/generic library objects in Blender.

Run:
    tools/third_party/blender/blender -b --python scripts/assets/blender/build_objects.py -- [object_id ...]

Outputs per object under ``library/objects/<id>/``:
``object.blend``, material/part OBJs, optional ``collision_hull.obj`` and
``blender_meta.json`` (sizes, parts, collider primitives, estimates).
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

import bmesh  # noqa: E402
import bpy  # noqa: E402
from mathutils import Vector  # noqa: E402

from common import (  # noqa: E402
    add_bevel, apply_all_transforms, boolean_difference, boolean_union,
    export_part_obj, get_material, join_objects, make_box, make_curve_tube,
    make_cylinder, make_ellipse_outline, make_prism, make_ring_prism,
    make_sphere, make_torus, reset_scene,
    rounded_rect_outline, save_blend, uv_box_project, write_json,
)
from specs import MATERIALS, OBJECTS  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
LIB = os.path.join(ROOT, "library", "objects")


def _mat(key: str):
    spec = MATERIALS.get(key, {"rgba": [0.7, 0.7, 0.7, 1.0], "roughness": 0.5})
    c = spec["rgba"]
    return get_material(key, (c[0], c[1], c[2]), spec.get("roughness", 0.5),
                        spec.get("metallic", 0.0))


class Builder:
    def __init__(self, oid: str, spec: dict):
        self.oid = oid
        self.spec = spec
        self.parts: list[dict] = []
        self.colliders: list[dict] = []
        self.hull = bool(spec.get("collision_hull", False))
        self.mat_key = spec.get("material", "print_grey")
        self.mat = _mat(self.mat_key)

    def add(self, name: str, obj, material_key: str | None = None,
            uv_mode: str = "box"):
        mk = material_key or self.mat_key
        self.parts.append({"name": name, "obj": obj, "material": mk, "uv_mode": uv_mode})
        return obj

    def box_col(self, name, size, pos, yaw=0.0):
        self.colliders.append({"name": name, "type": "box",
                               "size": [float(v) for v in size],
                               "pos": [float(v) for v in pos], "yaw_deg": float(yaw)})

    def cyl_col(self, name, radius, height, pos, axis="z"):
        self.colliders.append({"name": name, "type": "cylinder",
                               "radius": float(radius), "height": float(height),
                               "pos": [float(v) for v in pos], "axis": axis})

    def ring_cols(self, rx, ry, radial_t, height, n, z_center, prefix="ring",
                  skip_angles=()):
        for i in range(n):
            ang = 2 * math.pi * i / n
            if any(abs(math.sin((ang - s) / 2.0)) < 0.25 for s in skip_angles):
                continue
            cx, cy = rx * math.cos(ang), ry * math.sin(ang)
            tan = 2 * math.pi * math.sqrt((rx * rx + ry * ry) / 2.0) / n * 1.05
            self.box_col(f"{prefix}_{i}", [radial_t * 1.15, tan, height],
                         (cx, cy, z_center), yaw=math.degrees(ang) + 90.0)


def make_profile_xz(name: str, xz_points, thickness_y: float, center_y: float,
                    material=None, bevel: float = 0.0):
    """Extrude a closed 2D profile given in (x, z) along Y."""
    thickness = float(thickness_y)
    # make_prism extrudes along local Z from 0..thickness using outline in XY.
    obj = make_prism(name, [(x, z) for x, z in xz_points], thickness,
                     z0=0.0, location=(0, 0, 0), bevel=0.0, material=material)
    # rotate local XY -> world XZ: local Y -> world Z, local Z -> world -Y
    obj.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    obj.location = (0.0, center_y + thickness / 2.0, 0.0)
    if bevel > 0:
        # apply rotation before bevel for uniform width
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
        add_bevel(obj, bevel)
        obj.select_set(False)
    return obj


def make_tube_shell(name, points, outer_r, inner_r, material=None,
                    boolean_solver="EXACT"):
    """Hollow curved tube by boolean-subtracting two swept circle curves."""
    outer = make_curve_tube(name + "_outer", points, outer_r, material=material,
                            bevel_resolution=4, resolution_u=10)
    inner = make_curve_tube(name + "_inner", points, inner_r,
                            bevel_resolution=4, resolution_u=10)
    # extend inner slightly is unnecessary; boolean along full path
    result = boolean_difference(outer, inner, solver=boolean_solver)
    result.name = name
    return result


def make_frustum_shell(name, r_bottom, r_top, height, location=(0, 0, 0),
                       segments=56, material=None):
    """Open-ended tapered tube surface (no caps) for labels/cups."""
    mesh = bpy.data.meshes.new(name + "_mesh")
    bm = bmesh.new()
    rings = []
    for i in range(segments):
        a = 2 * math.pi * i / segments
        c, s = math.cos(a), math.sin(a)
        rings.append((bm.verts.new((r_bottom * c, r_bottom * s, 0.0)),
                      bm.verts.new((r_top * c, r_top * s, height))))
    for i in range(segments):
        a0, a1 = rings[i], rings[(i + 1) % segments]
        bm.faces.new((a0[0], a1[0], a1[1], a0[1]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.location = location
    if material is not None:
        obj.data.materials.append(material)
    for p in obj.data.polygons:
        p.use_smooth = True
    return obj


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------

def b_angle_bracket(b: Builder):
    base = make_box("base", [0.062, 0.055, 0.010], (0, 0, 0.005), bevel=0.0018, material=b.mat)
    upright = make_box("upright", [0.012, 0.055, 0.050], (-0.025, 0, 0.025),
                       bevel=0.0015, material=b.mat)
    # triangular gusset in X-Z, extruded 0.034 in Y
    pts = [(-0.019, 0.009), (0.026, 0.009), (-0.019, 0.046)]
    gusset = make_profile_xz("gusset", pts, 0.034, -0.017, material=b.mat, bevel=0.0012)
    ribs = []
    # three raised ribs along the diagonal of the gusset (parallel to hypotenuse)
    for i, y in enumerate((-0.010, 0.0, 0.010)):
        rib = make_box(f"rib_{i}", [0.040, 0.003, 0.004],
                       location=(-0.002 + 0.001 * i, y, 0.024 + 0.001 * i),
                       rotation=(0, math.radians(-42), 0), bevel=0.0008,
                       material=b.mat)
        ribs.append(rib)
    obj = join_objects([base, upright, gusset] + ribs, "body")
    b.add("body", obj)
    return b.spec.get("collision")


def b_purple_frame(b: Builder):
    outer = rounded_rect_outline(0.098, 0.064, 0.014, 6)
    inner = rounded_rect_outline(0.086, 0.052, 0.008, 6)
    frame = make_ring_prism("frame", outer, inner, 0.008, bevel=0.0015, material=b.mat)
    rings = []
    for i, x in enumerate((0.010, 0.031)):
        ring = make_ring_prism(
            f"ring_{i}",
            make_ellipse_outline(0.0115, 0.0115, 28),
            make_ellipse_outline(0.0065, 0.0065, 28),
            0.008, bevel=0.0012, location=(x, -0.001, 0.0), material=b.mat)
        rings.append(ring)
    tabs = []
    for i, (tx, ty, sx, sy) in enumerate([
        (0.0, 0.028, 0.012, 0.006), (0.0, -0.028, 0.012, 0.006),
        (0.025, 0.0, 0.006, 0.012), (0.018, 0.012, 0.004, 0.008),
    ]):
        tabs.append(make_box(f"tab_{i}", [sx, sy, 0.007], (tx, ty, 0.0035),
                             bevel=0.0008, material=b.mat))
    obj = join_objects([frame] + rings + tabs, "body")
    b.add("body", obj)
    return b.spec.get("collision")


def b_dimpled_block(b: Builder):
    block = make_box("block", [0.046, 0.046, 0.026], (0, 0, 0.013), bevel=0.004,
                     segments=3, material=b.mat)
    cutters = []
    for ix in range(3):
        for iy in range(3):
            x = (ix - 1) * 0.012
            y = (iy - 1) * 0.012
            cutters.append(make_cylinder(f"cut_{ix}_{iy}", 0.0028, 0.008,
                                         location=(x, y, 0.026),
                                         vertices=16, material=b.mat))
    cutter = join_objects(cutters, "dimple_cutter")
    block = boolean_difference(block, cutter)
    add_bevel(block, 0.0012)
    b.add("body", block)
    return None


def b_square_block(b: Builder):
    obj = make_box("body", [0.044, 0.044, 0.022], (0, 0, 0.011), bevel=0.003,
                   segments=2, material=b.mat)
    b.add("body", obj)
    return None


def b_spool_bushing(b: Builder):
    outer = make_cylinder("outer", 0.024, 0.020, (0, 0, 0.010), vertices=56,
                          bevel=0.0015, material=b.mat)
    top = make_cylinder("top_boss", 0.018, 0.028, (0, 0, 0.014), vertices=48,
                        bevel=0.0012, material=b.mat)
    body = boolean_union(outer, top)
    hole = make_cylinder("hole", 0.009, 0.040, (0, 0, 0.014), vertices=40)
    body = boolean_difference(body, hole)
    add_bevel(body, 0.001)
    b.add("body", body)
    return b.spec.get("collision")


def b_curved_bracket(b: Builder):
    base = make_box("base", [0.055, 0.042, 0.010], (0, 0, 0.005), bevel=0.0015,
                    material=b.mat)
    upright = make_box("upright", [0.012, 0.042, 0.048], (0.021, 0, 0.024),
                       bevel=0.0015, material=b.mat)
    # concave curved web profile in X-Z
    pts = [(-0.0275, 0.010)]
    cx, cz, R = -0.020, 0.050, 0.040
    for i in range(15):
        t = math.radians(78.0 * i / 14)
        pts.append((cx + R * math.sin(t), cz - R * math.cos(t)))
    pts += [(0.016, 0.010)]
    web = make_profile_xz("web", pts, 0.036, -0.018, material=b.mat, bevel=0.0012)
    obj = join_objects([base, upright, web], "body")
    b.add("body", obj)
    return b.spec.get("collision")


def b_ribbed_block(b: Builder):
    base = make_box("base", [0.044, 0.044, 0.028], (0, 0, 0.014), bevel=0.002,
                    material=b.mat)
    s = 0.022
    ribs = []
    for k in range(-3, 4):
        c = k * 0.006
        length = 2 * (s * math.sqrt(2) - abs(c)) - 0.001
        if length <= 0.004:
            continue
        px, py = -c / math.sqrt(2), c / math.sqrt(2)
        bar = make_box(f"rib_{k}", [length, 0.0036, 0.004],
                       location=(px, py, 0.0295), rotation=(0, 0, math.radians(45)),
                       bevel=0.0006, material=b.mat)
        ribs.append(bar)
    obj = join_objects([base] + ribs, "body")
    b.add("body", obj)
    return None


def b_orange_disc(b: Builder):
    lower = make_cylinder("lower", 0.041, 0.010, (0, 0, 0.005), vertices=64,
                          bevel=0.002, material=b.mat)
    upper = make_cylinder("upper", 0.031, 0.018, (0, 0, 0.009), vertices=56,
                          bevel=0.0025, material=b.mat)
    obj = join_objects([lower, upper], "body")
    b.add("body", obj)
    return None


def b_green_hook(b: Builder):
    base = make_box("base", [0.038, 0.036, 0.010], (-0.030, 0, 0.005), bevel=0.002,
                    material=b.mat)
    slot = make_box("slot", [0.016, 0.016, 0.020], (-0.036, 0, 0.005))
    base = boolean_difference(base, slot)
    stem = make_box("stem", [0.060, 0.013, 0.010], (0.005, 0, 0.005), bevel=0.002,
                    material=b.mat)
    head = make_cylinder("head", 0.017, 0.010, (0.033, 0, 0.005), vertices=40,
                         bevel=0.002, material=b.mat)
    obj = join_objects([base, stem, head], "body")
    b.add("body", obj)
    return b.spec.get("collision")


def b_oval_container(b: Builder):
    outer = make_ellipse_outline(0.048, 0.033, 56)
    inner = make_ellipse_outline(0.036, 0.023, 56)
    ring = make_ring_prism("body", outer, inner, 0.038, bevel=0.003, material=b.mat)
    b.add("body", ring)
    b.ring_cols(0.042, 0.028, 0.010, 0.038, 16, 0.019, prefix="ring")
    return b.colliders


def b_elbow_pipe(b: Builder):
    pts = []
    cx = cy = 0.0
    Rc = 0.022
    z = 0.022
    for i in range(21):
        a = math.radians(90.0 * i / 20)
        pts.append((cx + Rc * math.cos(a), cy + Rc * math.sin(a), z))
    # short straight extensions
    pts = [(pts[0][0] + 0.010, pts[0][1], z)] + pts + [(pts[-1][0], pts[-1][1] + 0.010, z)]
    body = make_tube_shell("body", pts, 0.023, 0.0175, material=b.mat)
    # centre footprint around origin, bottom at z=0
    bpy.context.view_layer.update()
    bb = [body.matrix_world @ Vector(c) for c in body.bound_box]
    minx = min(v.x for v in bb); maxx = max(v.x for v in bb)
    miny = min(v.y for v in bb); maxy = max(v.y for v in bb)
    minz = min(v.z for v in bb)
    body.location.x -= (minx + maxx) / 2.0
    body.location.y -= (miny + maxy) / 2.0
    body.location.z -= minz
    b.add("body", body)
    # compound L collider in centred coordinates
    b.box_col("arm_x", [0.060, 0.046, 0.046], (0.011, 0.0, 0.023))
    b.box_col("arm_y", [0.046, 0.060, 0.046], (0.0, 0.011, 0.023))
    return b.colliders


def b_fan_frame(b: Builder):
    outer = make_ellipse_outline(0.050, 0.031, 56)
    inner = make_ellipse_outline(0.036, 0.022, 56)
    ring = make_ring_prism("frame", outer, inner, 0.012, bevel=0.002, material=b.mat)
    hub = make_cylinder("hub", 0.012, 0.011, (0, 0, 0.0065), vertices=32,
                        bevel=0.001, material=b.mat)
    blades = []
    for i in range(7):
        ang = 2 * math.pi * i / 7
        r = 0.022
        bx, by = r * math.cos(ang), r * math.sin(ang)
        blade = make_box(f"blade_{i}", [0.020, 0.009, 0.003],
                         location=(bx, by, 0.006), rotation=(math.radians(18), 0, ang),
                         bevel=0.0008, material=b.mat)
        blades.append(blade)
    guard = make_ring_prism("guard", make_ellipse_outline(0.024, 0.017, 36),
                            make_ellipse_outline(0.021, 0.014, 36), 0.004,
                            location=(0, 0, 0.008), material=b.mat)
    obj = join_objects([ring, hub, guard] + blades, "body")
    b.add("body", obj)
    b.ring_cols(0.043, 0.0265, 0.010, 0.012, 16, 0.006, prefix="ring")
    b.cyl_col("hub", 0.012, 0.012, (0, 0, 0.006))
    return b.colliders


def b_slotted_cup(b: Builder):
    outer = make_cylinder("outer", 0.031, 0.056, (0, 0, 0.028), vertices=56,
                          bevel=0.0015, material=b.mat)
    inner = make_cylinder("inner", 0.025, 0.070, (0, 0, 0.042), vertices=48)
    body = boolean_difference(outer, inner)
    slot = make_box("slot", [0.016, 0.030, 0.030], (0, 0.024, 0.034), bevel=0.0)
    body = boolean_difference(body, slot)
    add_bevel(body, 0.001)
    b.add("body", body)
    b.cyl_col("bottom", 0.031, 0.008, (0, 0, 0.004))
    b.ring_cols(0.028, 0.028, 0.008, 0.056, 14, 0.028, prefix="wall",
                skip_angles=(math.pi / 2.0,))
    return b.colliders


def b_blue_clip(b: Builder):
    outer = rounded_rect_outline(0.078, 0.048, 0.020, 8)
    inner = rounded_rect_outline(0.050, 0.022, 0.010, 8)
    loop = make_ring_prism("loop", outer, inner, 0.014, bevel=0.0025, material=b.mat)
    tabs = [
        make_box("tab_a", [0.018, 0.008, 0.017], (0.030, 0.020, 0.0085),
                 bevel=0.0015, material=b.mat),
        make_box("tab_b", [0.018, 0.008, 0.017], (-0.030, 0.020, 0.0085),
                 bevel=0.0015, material=b.mat),
    ]
    obj = join_objects([loop] + tabs, "body")
    b.add("body", obj)
    b.box_col("top_bar", [0.048, 0.014, 0.014], (0, 0.017, 0.007))
    b.box_col("bottom_bar", [0.048, 0.014, 0.014], (0, -0.017, 0.007))
    b.box_col("side_l", [0.014, 0.044, 0.014], (-0.032, 0, 0.007))
    b.box_col("side_r", [0.014, 0.044, 0.014], (0.032, 0, 0.007))
    return b.colliders


def b_sensor_pod(b: Builder):
    body = make_box("body", [0.032, 0.032, 0.008], (0, 0, 0.004), bevel=0.004,
                    segments=3, material=_mat("sensor_white"))
    glass = make_box("glass", [0.028, 0.028, 0.0025], (0, 0, 0.0085), bevel=0.003,
                     segments=2, material=_mat("gloss_black"))
    lenses = []
    for i, (x, y) in enumerate(((-0.006, 0.004), (0.006, -0.004))):
        lenses.append(make_cylinder(
            f"lens_{i}", 0.0045, 0.0016, (x, y, 0.0102), vertices=32,
            material=_mat("sensor_lens")))
        lenses.append(make_torus(
            f"lens_ring_{i}", 0.0050, 0.0007, location=(x, y, 0.0105),
            material=_mat("brushed_steel"), major_segments=28, minor_segments=6))
    b.add("body", body, "sensor_white")
    b.add("glass", glass, "gloss_black")
    b.add("lenses", join_objects(lenses, "lenses"), "sensor_lens")
    return b.spec.get("collision")


def b_water_cup(b: Builder):
    outer = make_cylinder("outer", 0.026, 0.088, (0, 0, 0.044), vertices=56,
                          radius_top=0.036, material=_mat("cup_plastic"))
    inner = make_cylinder("inner_cut", 0.0225, 0.100, (0, 0, 0.053), vertices=48,
                          radius_top=0.0335)
    cup = boolean_difference(outer, inner)
    rim = make_torus("rim", 0.0352, 0.0018, location=(0, 0, 0.0875),
                     material=_mat("cup_plastic"), major_segments=56, minor_segments=8)
    body = join_objects([cup, rim], "body")
    b.add("body", body, "cup_plastic")
    # label sleeve (slightly larger tapered shell, lower 70% of cup)
    z0, z1 = 0.010, 0.072
    r_at = lambda z: 0.026 + (0.036 - 0.026) * (z / 0.088) + 0.00035
    label = make_frustum_shell("label", r_at(z0), r_at(z1), z1 - z0,
                               location=(0, 0, z0), segments=56,
                               material=_mat("cup_label"))
    b.add("label", label, "cup_label", uv_mode="cylindrical_z")
    b.cyl_col("bottom", 0.0265, 0.010, (0, 0, 0.005))
    b.ring_cols(0.031, 0.031, 0.007, 0.080, 16, 0.044, prefix="wall")
    return b.colliders


def b_foil_lid(b: Builder):
    # circular foil disc with one side peeled up and curled
    seg = 32
    rings = 6
    mesh = bpy.data.meshes.new("foil_mesh")
    bm = bmesh.new()
    verts = []
    rx = 0.036
    verts.append(bm.verts.new((0.0, 0.0, 0.0)))
    for ri in range(1, rings + 1):
        rr = rx * ri / rings
        row = []
        for si in range(seg):
            a = 2 * math.pi * si / seg
            x, y = rr * math.cos(a), rr * math.sin(a)
            # peel up the +X side with a smooth curl and slight crumple
            t = max(0.0, (x + 0.004) / (rx + 0.004))
            z = 0.001 + 0.024 * (t ** 1.8) + 0.0012 * math.sin(5 * a) * t
            row.append(bm.verts.new((x, y, z)))
        verts.append(row)
    # fan for innermost ring
    row1 = verts[1]
    for si in range(seg):
        bm.faces.new((verts[0], row1[si], row1[(si + 1) % seg]))
    for ri in range(1, rings):
        r0, r1 = verts[ri], verts[ri + 1]
        for si in range(seg):
            sj = (si + 1) % seg
            bm.faces.new((r0[si], r1[si], r1[sj], r0[sj]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("foil", mesh)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(b.mat)
    sol = obj.modifiers.new("Solidify", "SOLIDIFY")
    sol.thickness = 0.0005
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=sol.name)
    for p in obj.data.polygons:
        p.use_smooth = True
    b.add("body", obj)
    return None


def b_power_brick(b: Builder):
    body = make_box("body", [0.145, 0.068, 0.032], (0, 0, 0.016), bevel=0.003,
                    segments=2, material=b.mat)
    label = make_box("label", [0.040, 0.016, 0.0006], (-0.035, 0, 0.0322),
                     material=_mat("print_white"))
    port = make_box("port", [0.008, 0.012, 0.004], (-0.072, 0, 0.016),
                    material=_mat("gloss_black"))
    # cable: short loop rising from the brick end and lying near the table
    pts = []
    for i in range(25):
        t = i / 24.0
        ang = math.pi * 1.55 * t
        x = -0.072 - 0.030 * t + 0.012 * math.sin(2 * ang)
        y = 0.060 * math.sin(ang) * (1 - 0.2 * t)
        z = max(0.004, 0.016 + 0.020 * math.sin(ang) - 0.012 * t)
        pts.append((x, y, z))
    cable = make_curve_tube("cable", pts, 0.0028, material=_mat("cable_black"),
                            bevel_resolution=2, resolution_u=6)
    b.add("body", body, b.mat_key)
    b.add("label", label, "print_white")
    b.add("port", port, "gloss_black")
    b.add("cable", cable, "cable_black")
    b.box_col("collision_brick", [0.145, 0.068, 0.032], (0, 0, 0.016))
    return b.colliders


def b_cardboard_box(b: Builder):
    L, W, H, t = 0.25, 0.18, 0.075, 0.004
    bottom = make_box("bottom", [L, W, t], (0, 0, t / 2.0), bevel=0.0008, material=b.mat)
    walls = [
        make_box("wall_front", [L, t, H - t], (0, -W / 2.0 + t / 2.0, t + (H - t) / 2.0),
                 bevel=0.0008, material=b.mat),
        make_box("wall_back", [L, t, H - t], (0, W / 2.0 - t / 2.0, t + (H - t) / 2.0),
                 bevel=0.0008, material=b.mat),
        make_box("wall_left", [t, W - 2 * t, H - t], (-L / 2.0 + t / 2.0, 0, t + (H - t) / 2.0),
                 bevel=0.0008, material=b.mat),
        make_box("wall_right", [t, W - 2 * t, H - t], (L / 2.0 - t / 2.0, 0, t + (H - t) / 2.0),
                 bevel=0.0008, material=b.mat),
    ]
    # open lid flap hinged on back wall
    ang = math.radians(68.0)
    flap_len = 0.14
    hy, hz = W / 2.0 - t / 2.0, H
    cy = hy + (flap_len / 2.0) * math.cos(ang)
    cz = hz + (flap_len / 2.0) * math.sin(ang)
    flap = make_box("lid_flap", [L, flap_len, 0.003], (0, cy, cz),
                    rotation=(ang, 0, 0), bevel=0.0006, material=_mat("cardboard"))
    obj = join_objects([bottom] + walls, "body")
    b.add("body", obj, b.mat_key)
    b.add("lid_flap", flap, "cardboard")
    b.box_col("bottom", [L, W, t], (0, 0, t / 2.0))
    b.box_col("wall_front", [L, t, H - t], (0, -W / 2.0 + t / 2.0, t + (H - t) / 2.0))
    b.box_col("wall_back", [L, t, H - t], (0, W / 2.0 - t / 2.0, t + (H - t) / 2.0))
    b.box_col("wall_left", [t, W - 2 * t, H - t], (-L / 2.0 + t / 2.0, 0, t + (H - t) / 2.0))
    b.box_col("wall_right", [t, W - 2 * t, H - t], (L / 2.0 - t / 2.0, 0, t + (H - t) / 2.0))
    return b.colliders


def b_gift_box(b: Builder):
    body = make_box("body", [0.156, 0.156, 0.130], (0, 0, 0.065), bevel=0.003,
                    segments=2, material=b.mat)
    lid = make_box("lid", [0.162, 0.162, 0.030], (0, 0, 0.145), bevel=0.003,
                   segments=2, material=b.mat)
    obj = join_objects([body, lid], "body")
    b.add("body", obj, b.mat_key, uv_mode="box")
    return None


def b_fiducial(b: Builder):
    obj = make_box("body", [0.060, 0.060, 0.002], (0, 0, 0.001), bevel=0.0,
                   material=b.mat)
    b.add("body", obj, b.mat_key, uv_mode="planar_xy")
    return b.spec.get("collision")


def b_remote(b: Builder):
    body = make_box("body", [0.170, 0.046, 0.016], (0, 0, 0.008), bevel=0.005,
                    segments=3, material=b.mat)
    buttons = []
    for row in range(4):
        for col in range(3):
            x = -0.045 + col * 0.016
            y = -0.012 + row * 0.008
            if row == 0 and col == 1:
                buttons.append(make_cylinder("btn_power", 0.004, 0.0018,
                                             (x, y, 0.0168), vertices=20,
                                             material=_mat("remote_button")))
            else:
                buttons.append(make_box(f"btn_{row}_{col}", [0.012, 0.005, 0.0018],
                                        (x, y, 0.0168), bevel=0.0005,
                                        material=_mat("remote_button")))
    # directional pad on the right side
    dpad = make_cylinder("dpad", 0.012, 0.0018, (0.050, 0, 0.0168), vertices=28,
                         material=_mat("remote_button"))
    buttons.append(dpad)
    b.add("body", body)
    b.add("buttons", join_objects(buttons, "buttons"), "remote_button")
    return None


def b_closed_laptop(b: Builder):
    body = make_box("body", [0.330, 0.230, 0.014], (0, 0, 0.009), bevel=0.004,
                    segments=2, material=b.mat)
    lid = make_box("lid", [0.326, 0.226, 0.004], (0, 0, 0.017), bevel=0.0015,
                   segments=2, material=b.mat)
    seam = make_box("seam", [0.328, 0.228, 0.0006], (0, 0, 0.0145),
                    material=_mat("gloss_black"))
    emblem = make_cylinder("emblem", 0.016, 0.0006, (0, 0, 0.0212), vertices=32,
                           material=_mat("brushed_steel"))
    feet = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            feet.append(make_cylinder(f"foot_{sx}_{sy}", 0.006, 0.002,
                                      (sx * 0.14, sy * 0.09, 0.001), vertices=16,
                                      material=_mat("dark_rubber")))
    main = join_objects([body, lid, seam, emblem], "body")
    b.add("body", main, b.mat_key)
    b.add("feet", join_objects(feet, "feet"), "dark_rubber")
    return None


def b_pen(b: Builder):
    r = 0.0065
    barrel = make_cylinder("barrel", r, 0.125, (-0.005, 0, r),
                           rotation=(0, math.radians(90), 0), vertices=24,
                           material=b.mat)
    cap = make_cylinder("cap", r * 1.08, 0.030, (-0.060, 0, r),
                        rotation=(0, math.radians(90), 0), vertices=24,
                        bevel=0.001, material=b.mat)
    tip = make_cylinder("tip", 0.0022, 0.018, (0.066, 0, r),
                        rotation=(0, math.radians(90), 0), vertices=20,
                        radius_top=0.0012, material=_mat("pen_metal"))
    clip = make_box("clip", [0.045, 0.0025, 0.002], (-0.050, 0, r + 0.0075),
                    bevel=0.0006, material=_mat("pen_metal"))
    b.add("body", join_objects([barrel, cap], "body"), b.mat_key)
    b.add("metal", join_objects([tip, clip], "metal"), "pen_metal")
    return b.spec.get("collision")


def b_sponge(b: Builder):
    base = make_box("base", [0.090, 0.060, 0.021], (0, 0, 0.0105), bevel=0.006,
                    segments=3, material=_mat("sponge"))
    scour = make_box("scour", [0.090, 0.060, 0.006], (0, 0, 0.023), bevel=0.002,
                     segments=2, material=_mat("sponge_scour"))
    b.add("base", base, "sponge")
    b.add("scour", scour, "sponge_scour")
    return None


def b_mug(b: Builder):
    outer = make_cylinder("outer", 0.041, 0.092, (0, 0, 0.046), vertices=56,
                          bevel=0.002, material=b.mat)
    inner = make_cylinder("inner_cut", 0.035, 0.100, (0, 0, 0.060), vertices=48)
    cup = boolean_difference(outer, inner)
    add_bevel(cup, 0.0015)
    handle_pts = []
    cx, cz = 0.041, 0.046
    for i in range(17):
        a = math.radians(-80 + 160 * i / 16)
        handle_pts.append((cx + 0.030 * math.cos(a), 0.0, cz + 0.030 * math.sin(a)))
    handle = make_curve_tube("handle", handle_pts, 0.006, material=b.mat,
                             bevel_resolution=4, resolution_u=10)
    body = join_objects([cup, handle], "body")
    b.add("body", body, b.mat_key)
    b.cyl_col("bottom", 0.041, 0.010, (0, 0, 0.005))
    b.ring_cols(0.038, 0.038, 0.008, 0.092, 16, 0.046, prefix="wall")
    b.box_col("handle_outer", [0.016, 0.014, 0.050], (0.078, 0, 0.046))
    b.box_col("handle_top", [0.028, 0.014, 0.012], (0.062, 0, 0.074))
    b.box_col("handle_bottom", [0.028, 0.014, 0.012], (0.062, 0, 0.018))
    return b.colliders


def b_book(b: Builder):
    pages = make_box("pages", [0.214, 0.150, 0.019], (0, 0, 0.013),
                     bevel=0.001, material=_mat("book_pages"))
    top = make_box("cover_top", [0.220, 0.155, 0.0035], (0, 0, 0.0243),
                   bevel=0.001, material=b.mat)
    bottom = make_box("cover_bottom", [0.220, 0.155, 0.0035], (0, 0, 0.00175),
                      bevel=0.001, material=b.mat)
    spine = make_box("spine", [0.008, 0.155, 0.026], (-0.107, 0, 0.013),
                     bevel=0.0015, material=b.mat)
    b.add("pages", pages, "book_pages")
    b.add("cover", join_objects([top, bottom, spine], "cover"), b.mat_key)
    return None


BUILDERS = {
    "angle_bracket": b_angle_bracket,
    "purple_frame": b_purple_frame,
    "dimpled_block": b_dimpled_block,
    "square_block": b_square_block,
    "spool_bushing": b_spool_bushing,
    "curved_bracket": b_curved_bracket,
    "ribbed_block": b_ribbed_block,
    "orange_disc": b_orange_disc,
    "green_hook": b_green_hook,
    "oval_container": b_oval_container,
    "elbow_pipe": b_elbow_pipe,
    "fan_frame": b_fan_frame,
    "slotted_cup": b_slotted_cup,
    "blue_clip": b_blue_clip,
    "sensor_pod": b_sensor_pod,
    "water_cup": b_water_cup,
    "foil_lid": b_foil_lid,
    "power_brick": b_power_brick,
    "cardboard_box": b_cardboard_box,
    "gift_box": b_gift_box,
    "fiducial": b_fiducial,
    "remote": b_remote,
    "closed_laptop": b_closed_laptop,
    "pen": b_pen,
    "sponge": b_sponge,
    "mug": b_mug,
    "book": b_book,
}


def export_collision_hull(parts: list[dict], path: str, max_tris: int = 220) -> dict:
    """Convex hull of the visual parts, decimated to a compact collision mesh."""
    copies = []
    for p in parts:
        obj = p["obj"]
        dup = obj.copy()
        dup.data = obj.data.copy()
        bpy.context.collection.objects.link(dup)
        dup.matrix_world = obj.matrix_world.copy()
        copies.append(dup)
    merged = join_objects(copies, "collision_hull_src")
    apply_all_transforms(merged)
    me = merged.data
    bm = bmesh.new()
    bm.from_mesh(me)
    res = bmesh.ops.convex_hull(bm, input=bm.verts[:], use_existing_faces=False)
    hull_faces = [g for g in res["geom"] if isinstance(g, bmesh.types.BMFace)]
    hull_set = set(hull_faces)
    # Keep only the newly generated convex-hull faces; discard original and
    # interior geometry, otherwise duplicate/overlapping faces corrupt decimation.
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
    # Decimation is intentionally skipped: quadric collapse on large flat hull
    # faces moved vertices slightly outside the true hull (observed -3 cm on a
    # scanned box), causing spurious table penetration.  Raw convex hulls are
    # compact enough for the handful of manipulative objects that use them.
    info = export_part_obj(merged, path, uv_mode="none")
    bpy.data.objects.remove(merged, do_unlink=True)
    return info


def build_object(oid: str, spec: dict) -> dict:
    reset_scene()
    t0 = time.time()
    b = Builder(oid, spec)
    fn = BUILDERS[spec["builder"]]
    spec_collision = fn(b)
    colliders = list(b.colliders) if b.colliders else (spec_collision or [])
    if not colliders and not b.hull and not spec.get("collision_hull"):
        b.hull = True

    out_dir = os.path.join(LIB, oid)
    os.makedirs(out_dir, exist_ok=True)
    save_blend(os.path.join(out_dir, "object.blend"))
    part_meta = []
    for p in b.parts:
        apply_all_transforms(p["obj"])
        info = export_part_obj(p["obj"], os.path.join(out_dir, p["name"] + ".obj"),
                               uv_mode=p["uv_mode"])
        info.update({"part": p["name"], "material": p["material"]})
        part_meta.append(info)

    hull_meta = None
    if b.hull:
        hull_meta = export_collision_hull(b.parts, os.path.join(out_dir, "collision_hull.obj"))

    # World bbox from all exported parts
    xs, ys, zs = [], [], []
    for p in part_meta:
        for i, arr in enumerate((xs, ys, zs)):
            arr.extend([p["bbox_min"][i], p["bbox_max"][i]])
    dims = [round(max(xs) - min(xs), 4), round(max(ys) - min(ys), 4),
            round(max(zs) - min(zs), 4)]

    meta = {
        "id": oid,
        "kind": "object",
        "label": spec["label"],
        "description": spec["description"],
        "source": spec.get("source", "generated"),
        "reference_images": spec.get("reference_images", []),
        "builder": spec["builder"],
        "dimensions_m": {"x": dims[0], "y": dims[1], "z": dims[2]},
        "bbox_min": [round(min(xs), 4), round(min(ys), 4), round(min(zs), 4)],
        "bbox_max": [round(max(xs), 4), round(max(ys), 4), round(max(zs), 4)],
        "parts": part_meta,
        "colliders": colliders,
        "collision": {
            "mode": "compound_primitives" if colliders else "convex_hull",
            "hull_mesh": hull_meta["mesh"] if hull_meta else None,
            "hull_triangles": hull_meta["triangles"] if hull_meta else None,
        },
        "physical_properties": {
            "status": "estimated",
            "mass_kg_estimate": spec.get("mass_kg_estimate"),
            "friction_estimate": spec.get("friction_estimate"),
            "soft_contact": bool(spec.get("soft_contact", False)),
            "notes": "Mass/friction are engineering estimates for simulation only, not measured values.",
        },
        "tags": spec.get("tags", []),
        "build_time_s": round(time.time() - t0, 2),
    }
    write_json(os.path.join(out_dir, "blender_meta.json"), meta)
    return meta


def main():
    argv = sys.argv
    ids = argv[argv.index("--") + 1:] if "--" in argv else []
    ids = ids or list(OBJECTS.keys())
    failures = []
    for oid in ids:
        try:
            meta = build_object(oid, OBJECTS[oid])
            print(f"BUILT object {oid}: {len(meta['parts'])} parts, "
                  f"{meta['collision']['mode']}, dims={meta['dimensions_m']}")
        except Exception:
            failures.append(oid)
            print(f"FAILED object {oid}")
            traceback.print_exc()
    print(f"OBJECT_BUILD_DONE total={len(ids)} failures={failures}")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
