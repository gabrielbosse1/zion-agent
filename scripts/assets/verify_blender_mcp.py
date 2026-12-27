#!/usr/bin/env python3
"""Verify the Blender MCP integration end to end.

Spawns the official ``mcp-for-blender`` MCP server over stdio, lists its tools,
and calls ``execute_blender_code`` against a running Blender instance whose
add-on socket server listens on 127.0.0.1:9876 (default).

Usage (from the repository root)::

    tools/third_party/blender-mcp/.venv/bin/python scripts/assets/verify_blender_mcp.py

Exit status 0 means the MCP handshake and a code execution round-trip through
Blender succeeded.  The script only creates and deletes one temporary object, so
it is safe to run on a live Blender session.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys


async def _run(command: list[str], env: dict[str, str], code: str) -> dict:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(command=command[0], args=command[1:], env=env)
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            names = sorted(t.name for t in tools.tools)
            result = await session.call_tool("execute_blender_code", {"code": code})
            text = "\n".join(getattr(item, "text", "") for item in (result.content or []))
            is_error = getattr(result, "is_error", getattr(result, "isError", False))
            return {"tools": names, "is_error": bool(is_error), "text": text}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default="9876")
    parser.add_argument(
        "--server",
        nargs="+",
        default=[sys.executable, "-m", "blender_mcp"],
        help="MCP server command (default: current python -m blender_mcp)",
    )
    args = parser.parse_args()

    code = (
        "import bpy, json\n"
        "bpy.ops.mesh.primitive_cube_add(size=0.123, location=(1.0, 2.0, 3.0))\n"
        "obj = bpy.context.active_object\n"
        "obj.name = 'MCP_VERIFY_TEMP_CUBE'\n"
        "data = {'object': obj.name, 'dimensions': list(obj.dimensions),\n"
        "        'blender_version': bpy.app.version_string,\n"
        "        'objects_in_scene': len(bpy.context.scene.objects)}\n"
        "bpy.data.objects.remove(obj, do_unlink=True)\n"
        "print('MCP_VERIFY_JSON=' + json.dumps(data))\n"
    )
    env = {
        "BLENDER_HOST": args.host,
        "BLENDER_PORT": str(args.port),
        "BLENDERMCP_NO_UPDATE_CHECK": "1",
    }
    try:
        import os

        merged = dict(os.environ)
        merged.update(env)
        out = asyncio.run(_run(args.server, merged, code))
    except Exception as exc:  # pragma: no cover - verification script
        print(f"FAIL: {type(exc).__name__}: {exc}")
        return 1
    print("TOOLS:", ", ".join(out["tools"]))
    print("IS_ERROR:", out["is_error"])
    print(out["text"].strip())
    ok = (not out["is_error"]) and "MCP_VERIFY_JSON=" in out["text"]
    if ok:
        payload = out["text"].split("MCP_VERIFY_JSON=", 1)[1].splitlines()[0]
        print("VERIFIED:", json.dumps(json.loads(payload)))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
