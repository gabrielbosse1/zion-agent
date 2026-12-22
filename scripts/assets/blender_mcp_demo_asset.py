#!/usr/bin/env python3
"""Run a real Blender modeling operation through the Blender MCP server.

Connects an MCP client to ``mcp-for-blender`` (which bridges to the running
Blender add-on socket on 127.0.0.1:9876), executes Blender Python that creates
a bevelled calibration block with a material, saves a ``.blend`` file and
exports an OBJ into ``library/evidence/``.  Used to prove that the MCP
integration can perform actual asset operations (not just a round-trip ping).

Run with the MCP venv:
    tools/third_party/blender-mcp/.venv/bin/python scripts/assets/blender_mcp_demo_asset.py
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "library" / "evidence"


CODE = r"""
import bpy, json, os
out_dir = r'%OUT%'
os.makedirs(out_dir, exist_ok=True)
# non-destructive: operate on whatever scene is open, tag created objects
bpy.ops.mesh.primitive_cube_add(size=0.05, location=(0.25, -0.25, 0.025))
obj = bpy.context.active_object
obj.name = 'MCP_Demo_Calibration_Block'
bev = obj.modifiers.new('Bevel', 'BEVEL')
bev.width = 0.003
bev.segments = 3
bpy.context.view_layer.objects.active = obj
bpy.ops.object.modifier_apply(modifier=bev.name)
mat = bpy.data.materials.new('MCP_Demo_Material')
mat.use_nodes = True
bsdf = mat.node_tree.nodes.get('Principled BSDF')
bsdf.inputs['Base Color'].default_value = (0.12, 0.38, 0.72, 1.0)
bsdf.inputs['Roughness'].default_value = 0.35
obj.data.materials.append(mat)
for o in bpy.context.scene.objects:
    o.select_set(False)
obj.select_set(True)
obj_path = os.path.join(out_dir, 'mcp_demo_block.obj')
bpy.ops.wm.obj_export(filepath=obj_path, export_selected_objects=True, apply_modifiers=True)
blend_path = os.path.join(out_dir, 'mcp_demo_block.blend')
bpy.ops.wm.save_as_mainfile(filepath=blend_path, check_existing=False)
print('MCP_DEMO_JSON=' + json.dumps({
    'object': obj.name,
    'dimensions': [round(float(v), 4) for v in obj.dimensions],
    'vertices': len(obj.data.vertices),
    'obj': obj_path,
    'blend': blend_path,
    'obj_bytes': os.path.getsize(obj_path),
    'blender_version': bpy.app.version_string,
}))
bpy.data.objects.remove(obj, do_unlink=True)
""".replace("%OUT%", str(OUT_DIR))


async def _call() -> None:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    env = dict(os.environ)
    env.update({"BLENDER_HOST": "127.0.0.1", "BLENDER_PORT": "9876",
                "BLENDERMCP_NO_UPDATE_CHECK": "1"})
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "blender_mcp"], env=env)
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            res = await session.call_tool("execute_blender_code", {"code": CODE})
            text = "\n".join(getattr(c, "text", "") for c in (res.content or []))
            print(text.strip())
            if res.isError or "MCP_DEMO_JSON=" not in text:
                raise SystemExit(2)


if __name__ == "__main__":
    asyncio.run(_call())
