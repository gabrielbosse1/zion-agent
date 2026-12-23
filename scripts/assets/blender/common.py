"""Shared Blender helpers for the Zion Agent asset pipeline.

Runs inside Blender's bundled Python (3.11) via ``blender -b --python ...``.
Every builder works in metres, Z-up, with the asset origin at the bottom
centre of its footprint (resting on z = 0).  Parts are exported as separate
OBJ files with box-projected UVs so MuJoCo can bind one material/texture per
part.  Geometry is kept at game-ready polygon counts; appearance details come
from bevels, silhouettes and textures rather than dense scans.
"""

from __future__ import annotations

import json
import math
import os
from typing import Iterable, Sequence

import bmesh
import bpy
from mathutils import Vector

# ---------------------------------------------------------------------------
# Scene / object utilities
# ---------------------------------------------------------------------------


def reset_scene() -> None:
    """Start from a completely empty Blender scene (no default cube/light)."""
    bpy.ops.wm.read_factory_settings(use_empty=True)


def get_material(
    name: str, color=(0.8, 0.8, 0.8), roughness: float = 0.5, metallic: float = 0.0, image_path: str | None = None
):
    """Create (or fetch) a Principled BSDF material for Blender preview/export."""
    mat = bpy.data.materials.get(name)
    if mat is not None:
        return mat
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (*color, 1.0)
        bsdf.inputs["Roughness"].default_value = float(roughness)
        bsdf.inputs["Metallic"].default_value = float(metallic)
        if image_path and os.path.isfile(image_path):
            tex = mat.node_tree.nodes.new("ShaderNodeTexImage")
            tex.image = bpy.data.images.load(image_path, check_existing=True)
            mat.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def _assign_material(obj, mat) -> None:
    if mat is None:
        return
    if obj.data.materials:
        obj.data.materials[0] = mat
    else:
        obj.data.materials.append(mat)


def _apply_modifier(obj, mod_name: str) -> None:
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=mod_name)


def _smooth(obj, angle_deg: float = 35.0) -> None:
    """Smooth shading with sharp edges preserved on hard bevel corners."""
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    for poly in obj.data.polygons:
        poly.use_smooth = True
    try:
        bpy.ops.object.shade_smooth_by_angle(angle=math.radians(angle_deg))
    except Exception:
        pass
    obj.select_set(False)


def add_bevel(obj, width: float, segments: int = 2, angle_deg: float = 35.0):
    """Add and apply a bevel modifier (no-op for width <= 0)."""
    if width <= 0:
        return obj
    mod = obj.modifiers.new("Bevel", "BEVEL")
    mod.width = float(width)
    mod.segments = int(segments)
    mod.limit_method = "ANGLE"
    mod.angle_limit = math.radians(angle_deg)
    mod.harden_normals = True
    _apply_modifier(obj, mod.name)
    _smooth(obj)
    return obj


def make_box(
    name: str,
    size: Sequence[float],
    location: Sequence[float] = (0, 0, 0),
    rotation: Sequence[float] = (0, 0, 0),
    bevel: float = 0.0,
    segments: int = 2,
    material=None,
):
    """Axis-aligned (optionally rotated) box centred at ``location``."""
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=location, rotation=rotation)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = (float(size[0]), float(size[1]), float(size[2]))
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    _assign_material(obj, material)
    if bevel > 0:
        add_bevel(obj, bevel, segments)
    return obj


def make_cylinder(
    name: str,
    radius: float,
    depth: float,
    location: Sequence[float] = (0, 0, 0),
    rotation: Sequence[float] = (0, 0, 0),
    vertices: int = 48,
    bevel: float = 0.0,
    segments: int = 2,
    material=None,
    radius_top: float | None = None,
):
    """Cylinder (or tapered cone when ``radius_top`` is given) along local Z."""
    if radius_top is None:
        bpy.ops.mesh.primitive_cylinder_add(
            vertices=vertices,
            radius=radius,
            depth=depth,
            location=location,
            rotation=rotation,
        )
    else:
        bpy.ops.mesh.primitive_cone_add(
            vertices=vertices,
            radius1=radius,
            radius2=radius_top,
            depth=depth,
            location=location,
            rotation=rotation,
        )
    obj = bpy.context.active_object
    obj.name = name
    _assign_material(obj, material)
    if bevel > 0:
        add_bevel(obj, bevel, segments)
    _smooth(obj)
    return obj


def make_sphere(name: str, radius: float, location=(0, 0, 0), segments: int = 24, rings: int = 16, material=None):
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=segments,
        ring_count=rings,
        radius=radius,
        location=location,
    )
    obj = bpy.context.active_object
    obj.name = name
    _assign_material(obj, material)
    _smooth(obj)
    return obj


def make_torus(
    name: str,
    major: float,
    minor: float,
    location=(0, 0, 0),
    rotation=(0, 0, 0),
    major_segments: int = 40,
    minor_segments: int = 10,
    material=None,
):
    bpy.ops.mesh.primitive_torus_add(
        major_radius=major,
        minor_radius=minor,
        major_segments=major_segments,
        minor_segments=minor_segments,
        location=location,
        rotation=rotation,
    )
    obj = bpy.context.active_object
    obj.name = name
    _assign_material(obj, material)
    _smooth(obj)
    return obj


# ---------------------------------------------------------------------------
# Rounded / custom outline solids
# ---------------------------------------------------------------------------


def rounded_rect_outline(
    length: float, width: float, radius: float, corner_segments: int = 8
) -> list[tuple[float, float]]:
    """CCW outline of a rounded rectangle centred on the origin."""
    hx, hy = length / 2.0, width / 2.0
    r = max(0.0, min(radius, hx - 1e-5, hy - 1e-5))
    if r <= 1e-6:
        return [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]
    pts: list[tuple[float, float]] = []
    corners = [
        (hx - r, -hy + r, -90.0),
        (hx - r, hy - r, 0.0),
        (-hx + r, hy - r, 90.0),
        (-hx + r, -hy + r, 180.0),
    ]
    for cx, cy, start in corners:
        for i in range(corner_segments + 1):
            a = math.radians(start + 90.0 * i / corner_segments)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def make_prism(
    name: str,
    outline: Sequence[Sequence[float]],
    height: float,
    z0: float = 0.0,
    location: Sequence[float] = (0, 0, 0),
    bevel: float = 0.0,
    segments: int = 2,
    material=None,
):
    """Extrude a closed 2D outline (CCW) from ``z0`` to ``z0 + height``."""
    mesh = bpy.data.meshes.new(name + "_mesh")
    bm = bmesh.new()
    bottom = [bm.verts.new((float(x), float(y), float(z0))) for x, y in outline]
    bm.faces.new(bottom)
    bm.normal_update()
    bm.faces.ensure_lookup_table()
    face = bm.faces[0]
    res = bmesh.ops.extrude_face_region(bm, geom=[face])
    extruded = [v for v in res["geom"] if isinstance(v, bmesh.types.BMVert)]
    bmesh.ops.translate(bm, vec=Vector((0, 0, height)), verts=extruded)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.location = location
    _assign_material(obj, material)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    if bevel > 0:
        add_bevel(obj, bevel, segments)
    else:
        _smooth(obj)
    obj.select_set(False)
    return obj


def make_plate(
    name: str,
    length: float,
    width: float,
    height: float,
    corner_radius: float = 0.0,
    center_z: float | None = None,
    location=(0, 0, 0),
    bevel: float = 0.0,
    corner_segments: int = 8,
    material=None,
):
    """Rounded rectangular plate centred at ``location``.

    If ``center_z`` is given the plate spans ``center_z ± height/2`` in local Z;
    otherwise it spans ``0..height`` (relative to ``location``).
    """
    outline = rounded_rect_outline(length, width, corner_radius, corner_segments)
    0.0 if center_z is None else center_z - height / 2.0
    (location[0], location[1], location[2] + (center_z or 0.0))
    obj = make_prism(
        name,
        outline,
        height,
        z0=0.0 if center_z is None else center_z - height / 2.0,
        location=(location[0], location[1], location[2]),
        bevel=bevel,
        material=material,
    )
    # make_prism uses z0 relative to object location; shift logic above keeps it simple
    return obj


def make_ellipse_outline(rx: float, ry: float, segments: int = 48) -> list[tuple[float, float]]:
    return [
        (rx * math.cos(2 * math.pi * i / segments), ry * math.sin(2 * math.pi * i / segments)) for i in range(segments)
    ]


def make_ring_prism(
    name: str,
    outer: Sequence[Sequence[float]],
    inner: Sequence[Sequence[float]],
    height: float,
    z0: float = 0.0,
    location=(0, 0, 0),
    bevel: float = 0.0,
    material=None,
):
    """Extruded closed ring (outer and inner outlines of equal vertex count)."""
    assert len(outer) == len(inner)
    mesh = bpy.data.meshes.new(name + "_mesh")
    bm = bmesh.new()
    n = len(outer)
    ob = [bm.verts.new((float(x), float(y), float(z0))) for x, y in outer]
    ib = [bm.verts.new((float(x), float(y), float(z0))) for x, y in inner]
    ot = [bm.verts.new((float(x), float(y), float(z0 + height))) for x, y in outer]
    it = [bm.verts.new((float(x), float(y), float(z0 + height))) for x, y in inner]
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new((ob[i], ob[j], ot[j], ot[i]))  # outer wall
        bm.faces.new((ib[j], ib[i], it[i], it[j]))  # inner wall
        bm.faces.new((ot[i], ot[j], it[j], it[i]))  # top rim
        bm.faces.new((ob[j], ob[i], ib[i], ib[j]))  # bottom rim
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.location = location
    _assign_material(obj, material)
    bpy.context.view_layer.objects.active = obj
    if bevel > 0:
        add_bevel(obj, bevel)
    else:
        _smooth(obj)
    return obj


def make_curve_tube(
    name: str,
    points: Sequence[Sequence[float]],
    radius: float,
    bevel_resolution: int = 3,
    resolution_u: int = 12,
    cyclic: bool = False,
    material=None,
    fill_caps: bool = True,
):
    """Sweep a circular profile of ``radius`` along a 3D polyline using a curve."""
    curve = bpy.data.curves.new(name + "_curve", "CURVE")
    curve.dimensions = "3D"
    curve.resolution_u = resolution_u
    curve.bevel_depth = float(radius)
    curve.bevel_resolution = bevel_resolution
    curve.use_fill_caps = fill_caps
    spline = curve.splines.new("POLY")
    spline.points.add(len(points) - 1)
    for i, p in enumerate(points):
        spline.points[i].co = (float(p[0]), float(p[1]), float(p[2]), 1.0)
    spline.use_cyclic_u = cyclic
    obj = bpy.data.objects.new(name, curve)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.convert(target="MESH")
    obj = bpy.context.active_object
    obj.name = name
    _assign_material(obj, material)
    _smooth(obj)
    obj.select_set(False)
    return obj


def boolean_difference(obj, cutter, solver: str = "EXACT"):
    """Apply a boolean difference modifier and delete the cutter."""
    mod = obj.modifiers.new("Boolean", "BOOLEAN")
    mod.operation = "DIFFERENCE"
    mod.object = cutter
    mod.solver = solver
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.data.objects.remove(cutter, do_unlink=True)
    return obj


def boolean_union(obj, other, solver: str = "EXACT"):
    mod = obj.modifiers.new("Boolean", "BOOLEAN")
    mod.operation = "UNION"
    mod.object = other
    mod.solver = solver
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.data.objects.remove(other, do_unlink=True)
    return obj


def join_objects(objs: Iterable, name: str):
    """Join objects into one mesh object (materials lost, use same material)."""
    objs = [o for o in objs if o is not None]
    if not objs:
        raise ValueError("join_objects needs at least one object")
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.join()
    obj = bpy.context.active_object
    obj.name = name
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    obj.select_set(False)
    return obj


def apply_all_transforms(obj) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    obj.select_set(False)


def set_origin_bottom_center(obj) -> None:
    """Move object origin to the bottom-centre of its world bounding box."""
    bpy.context.view_layer.update()
    bb = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    xs = [v.x for v in bb]
    ys = [v.y for v in bb]
    zs = [v.z for v in bb]
    target = Vector(((min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0, min(zs)))
    cur = obj.matrix_world.translation.copy()
    obj.data.transform(obj.matrix_world)
    obj.matrix_world.identity()
    obj.location = cur - target if False else Vector((0, 0, 0))
    # Shift mesh so bottom-centre lands at origin while preserving world position:
    delta = target - Vector((0, 0, 0))
    # obj vertices were baked to world; subtract bottom-centre
    for v in obj.data.vertices:
        v.co -= delta
    obj.location = (0, 0, 0)
    bpy.context.view_layer.update()


def bake_world(obj) -> None:
    """Bake object transform into mesh data and reset transform."""
    obj.data.transform(obj.matrix_world)
    obj.matrix_world.identity()


# ---------------------------------------------------------------------------
# UV projection
# ---------------------------------------------------------------------------


def uv_box_project(obj, scale: float = 1.0) -> None:
    """World-aligned box projection: UV = local metres * ``scale``."""
    mesh = obj.data
    if not mesh.uv_layers:
        mesh.uv_layers.new(name="UVMap")
    uv_layer = mesh.uv_layers.active.data
    for poly in mesh.polygons:
        n = poly.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for li in poly.loop_indices:
            co = mesh.vertices[mesh.loops[li].vertex_index].co
            if az >= ax and az >= ay:
                u, v = co.x, co.y
            elif ax >= ay:
                u, v = co.y, co.z
            else:
                u, v = co.x, co.z
            uv_layer[li].uv = (u * scale, v * scale)


def uv_planar_01(obj, axes: str = "xy") -> None:
    """Map the object's bounding box onto UV [0,1] x [0,1] (for decals/labels)."""
    mesh = obj.data
    if not mesh.uv_layers:
        mesh.uv_layers.new(name="UVMap")
    uv_layer = mesh.uv_layers.active.data
    coords = [v.co for v in mesh.vertices]
    if axes == "xy":
        a = [c.x for c in coords]
        b = [c.y for c in coords]
    elif axes == "xz":
        a = [c.x for c in coords]
        b = [c.z for c in coords]
    elif axes == "yz":
        a = [c.y for c in coords]
        b = [c.z for c in coords]
    else:
        raise ValueError(axes)
    amin, amax, bmin, bmax = min(a), max(a), min(b), max(b)
    da = max(amax - amin, 1e-9)
    db = max(bmax - bmin, 1e-9)
    for poly in mesh.polygons:
        for li in poly.loop_indices:
            c = mesh.vertices[mesh.loops[li].vertex_index].co
            ua = {"x": c.x, "y": c.y, "z": c.z}[axes[0]]
            ub = {"x": c.x, "y": c.y, "z": c.z}[axes[1]]
            uv_layer[li].uv = ((ua - amin) / da, (ub - bmin) / db)


def uv_cylindrical(obj, around: str = "z", v_axis: str = "z") -> None:
    """Cylindrical UV mapping around ``around`` axis (u in [0,1], v in [0,1])."""
    mesh = obj.data
    if not mesh.uv_layers:
        mesh.uv_layers.new(name="UVMap")
    uv_layer = mesh.uv_layers.active.data
    coords = [v.co for v in mesh.vertices]
    if around == "z":
        zs = [c.z for c in coords]
        zmin, zmax = min(zs), max(zs)
        dz = max(zmax - zmin, 1e-9)
    for poly in mesh.polygons:
        for li in poly.loop_indices:
            c = mesh.vertices[mesh.loops[li].vertex_index].co
            if around == "z":
                ang = math.atan2(c.y, c.x)
                u = (ang + math.pi) / (2 * math.pi)
                v = (c.z - zmin) / dz
            else:
                ang = math.atan2(c.z, c.x)
                u = (ang + math.pi) / (2 * math.pi)
                v = (c.y - min(cc.y for cc in coords)) / max(
                    max(cc.y for cc in coords) - min(cc.y for cc in coords), 1e-9
                )
            uv_layer[li].uv = (u, v)


# ---------------------------------------------------------------------------
# Export / metadata
# ---------------------------------------------------------------------------


def export_part_obj(obj, path: str, uv_scale: float = 1.0, uv_mode: str = "box") -> dict:
    """Export one object as a triangulated OBJ in MuJoCo axes (Z-up)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if uv_mode == "box":
        uv_box_project(obj, scale=uv_scale)
    elif uv_mode == "planar_xy":
        uv_planar_01(obj, "xy")
    elif uv_mode == "planar_xz":
        uv_planar_01(obj, "xz")
    elif uv_mode == "planar_yz":
        uv_planar_01(obj, "yz")
    elif uv_mode == "cylindrical_z":
        uv_cylindrical(obj, "z")
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.wm.obj_export(
        filepath=path,
        export_selected_objects=True,
        apply_modifiers=True,
        export_uv=True,
        export_normals=True,
        export_materials=False,
        export_triangulated_mesh=True,
        forward_axis="Y",
        up_axis="Z",
        global_scale=1.0,
    )
    obj.select_set(False)
    mesh = obj.data
    mesh.calc_loop_triangles()
    bb = [Vector(c) for c in obj.bound_box]
    dims = obj.dimensions
    info = {
        "mesh": os.path.basename(path),
        "vertices": len(mesh.vertices),
        "triangles": len(mesh.loop_triangles),
        "dimensions_m": [round(float(dims.x), 5), round(float(dims.y), 5), round(float(dims.z), 5)],
        "bbox_min": [round(min(v[i] for v in bb), 5) for i in range(3)],
        "bbox_max": [round(max(v[i] for v in bb), 5) for i in range(3)],
    }
    return info


def save_blend(path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=path, check_existing=False)


def write_json(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=False)


def object_world_bbox(objs: Sequence) -> tuple[list[float], list[float]]:
    bpy.context.view_layer.update()
    mins = [1e9, 1e9, 1e9]
    maxs = [-1e9, -1e9, -1e9]
    for obj in objs:
        for corner in obj.bound_box:
            w = obj.matrix_world @ Vector(corner)
            for i in range(3):
                mins[i] = min(mins[i], w[i])
                maxs[i] = max(maxs[i], w[i])
    return mins, maxs


def translate_object(obj, delta: Sequence[float]) -> None:
    bpy.context.view_layer.update()
    obj.location = Vector(obj.location) + Vector(delta)
    bpy.context.view_layer.update()
