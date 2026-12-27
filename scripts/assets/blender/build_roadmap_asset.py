"""Export one roadmap asset from a dedicated, otherwise empty Blender session.

Call ``build_asset(asset_id, output_dir)`` in Blender, including over MCP. The
output includes the editable blend, meshes in MuJoCo axes and measured bounds.
"""

from __future__ import annotations

from importlib import import_module, reload
from pathlib import Path

import bpy
from common import export_part_obj, object_world_bbox, write_json


def build_asset(asset_id: str, output_dir: str) -> dict:
    """Build and export an asset serially; remove only objects this call creates."""
    if not asset_id.startswith("roadmap_") or not asset_id.isidentifier():
        raise ValueError(f"Invalid roadmap asset id: {asset_id}")
    source = reload(import_module(asset_id))
    out = Path(output_dir) / asset_id
    out.mkdir(parents=True, exist_ok=True)
    if bpy.context.scene.objects:
        raise RuntimeError("Use an empty, dedicated Blender scene to export a roadmap asset")
    try:
        parts = source.build()
        if not parts or any(part.type != "MESH" for part in parts):
            raise ValueError(f"{asset_id} must return a non-empty list of mesh objects")
        lo, hi = object_world_bbox(parts)
        if abs(lo[2]) > 1e-6:
            raise ValueError(f"{asset_id} does not rest at z = 0: {lo}")
        meta = {"id": asset_id, "bounds_m": [lo, hi], "parts": [], "colliders": source.COLLIDERS}
        for index, part in enumerate(parts):
            info = export_part_obj(part, str(out / f"part_{index:02d}.obj"))
            info["name"] = part.name
            info["materials"] = [mat.name for mat in part.data.materials if mat is not None]
            meta["parts"].append(info)
        bpy.ops.wm.save_as_mainfile(filepath=str(out / "object.blend"), check_existing=False, copy=True)
        write_json(str(out / "blender_meta.json"), meta)
        return meta
    finally:
        for obj in list(bpy.context.scene.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
