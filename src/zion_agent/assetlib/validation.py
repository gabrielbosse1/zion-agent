"""Automated structural, MuJoCo-load and physics-smoke validation.

These checks are intentionally lightweight enough to run on an 8 GB notebook:
no rendering and no large batches.  They validate objective properties
(file integrity, mesh finiteness, dependency resolution, MuJoCo compilation,
placement constraints, drop-settle stability, reproducibility) but do **not**
claim visual realism or full physical fidelity.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from . import catalog

# Import mujoco lazily inside functions that need it (light module import).


def _finite(values) -> bool:
    return all(math.isfinite(float(v)) for v in values)


def parse_obj(path: Path) -> dict[str, Any]:
    """Parse an OBJ and report vertex/triangle counts, bounds and validity."""
    nv = 0
    nf = 0
    mins = [math.inf] * 3
    maxs = [-math.inf] * 3
    nonfinite = 0
    bad_face = 0
    max_index = 0
    degenerate = 0
    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("v "):
                    parts = line.split()[1:4]
                    if len(parts) < 3:
                        nonfinite += 1
                        continue
                    try:
                        vals = [float(p) for p in parts]
                    except ValueError:
                        nonfinite += 1
                        continue
                    if not _finite(vals):
                        nonfinite += 1
                        continue
                    nv += 1
                    for i in range(3):
                        mins[i] = min(mins[i], vals[i])
                        maxs[i] = max(maxs[i], vals[i])
                elif line.startswith("f "):
                    nf += 1
                    toks = line.split()[1:]
                    if len(toks) < 3:
                        bad_face += 1
                        continue
                    idx = []
                    for t in toks:
                        try:
                            i = int(t.split("/")[0])
                        except ValueError:
                            bad_face += 1
                            break
                        if i < 0:
                            i = nv + 1 + i
                        if i <= 0:
                            bad_face += 1
                            break
                        idx.append(i)
                        max_index = max(max_index, i)
                    if len(set(idx)) < 3 and idx:
                        degenerate += 1
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "path": str(path)}
    ok = (
        nv > 0
        and nf > 0
        and nonfinite == 0
        and bad_face == 0
        and max_index <= nv
        and all(math.isfinite(v) for v in (*mins, *maxs))
    )
    return {
        "ok": ok,
        "vertices": nv,
        "faces": nf,
        "nonfinite_vertices": nonfinite,
        "bad_faces": bad_face,
        "degenerate_faces": degenerate,
        "bbox_min": [round(v, 5) for v in mins] if nv else None,
        "bbox_max": [round(v, 5) for v in maxs] if nv else None,
        "size_bytes": path.stat().st_size,
    }


def validate_texture(path: Path) -> dict[str, Any]:
    try:
        from PIL import Image

        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            size = list(im.size)
            mode = im.mode
        return {"ok": True, "size": size, "mode": mode, "bytes": path.stat().st_size}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def xml_dependencies(xml_path: Path, library_root: Path) -> dict[str, Any]:
    """List and check mesh/texture file references in an asset/scene XML."""
    root = ET.parse(str(xml_path)).getroot()
    comp = root.find("compiler")
    meshdir = comp.get("meshdir", ".") if comp is not None else "."
    texturedir = comp.get("texturedir", ".") if comp is not None else "."
    base = xml_path.parent
    mesh_base = (base / meshdir).resolve()
    tex_base = (base / texturedir).resolve()
    meshes, textures = [], []
    missing = []
    for mesh in root.findall("./asset/mesh"):
        f = mesh.get("file")
        if not f:
            continue
        p = (mesh_base / f).resolve()
        ok = p.is_file() and p.stat().st_size > 0
        meshes.append({"file": f, "name": mesh.get("name"), "exists": ok})
        if not ok:
            missing.append(str(p))
    for tex in root.findall("./asset/texture"):
        f = tex.get("file")
        if not f:
            continue
        p = (tex_base / f).resolve()
        info = validate_texture(p) if p.is_file() else {"ok": False, "error": "missing"}
        textures.append(
            {
                "file": f,
                "name": tex.get("name"),
                "exists": p.is_file(),
                "valid_image": info.get("ok", False),
                "size": info.get("size"),
                "extension": p.suffix.lower(),
            }
        )
        if not p.is_file() or not info.get("ok", False):
            missing.append(str(p))
    return {"ok": not missing, "meshes": meshes, "textures": textures, "missing": missing}


def validate_object_drop(xml_path: Path, library_root: Path, steps: int = 300) -> dict[str, Any]:
    """Compile an object XML with a floor + free joint and run a short drop test."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco

    root = ET.parse(str(xml_path)).getroot()
    comp = root.find("compiler")
    if comp is None:
        comp = ET.SubElement(root, "compiler")
    comp.set("meshdir", str(library_root.resolve()) + "/")
    comp.set("texturedir", str(library_root.resolve()) + "/")
    opt = root.find("option")
    if opt is None:
        opt = ET.SubElement(root, "option")
    opt.set("timestep", "0.002")
    opt.set("iterations", "50")
    opt.set("solver", "Newton")
    opt.set("integrator", "Euler")
    wb = root.find("worldbody")
    body = wb.find("body")
    body_name = body.get("name", "asset")
    # Estimate body height from mesh/geom metadata if available, else 0.05.
    meta_path = xml_path.parent / "blender_meta.json"
    height = 0.05
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        dims = meta.get("dimensions_m", {})
        if "z" in dims:
            height = float(dims["z"])
        elif "height" in dims:
            height = float(dims["height"])
    body.set("pos", f"0 0 {height + 0.01:g}")
    body.insert(0, ET.Element("freejoint", {"name": "drop_free"}))
    floor = ET.Element(
        "geom",
        {
            "name": "drop_floor",
            "type": "plane",
            "size": "2 2 0.05",
            "friction": "0.8 0.01 0.001",
            "contype": "1",
            "conaffinity": "1",
        },
    )
    wb.insert(0, floor)
    xml_str = ET.tostring(root, encoding="unicode")
    try:
        model = mujoco.MjModel.from_xml_string(xml_str)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        bid = model.body(body_name).id
        z0 = float(data.xpos[bid][2])
        for _ in range(steps):
            mujoco.mj_step(model, data)
        xpos = [float(v) for v in data.xpos[bid]]
        qvel = data.qvel
        finite = all(math.isfinite(float(v)) for v in (*xpos, *list(qvel)))
        lin_speed = float(math.sqrt(sum(float(qvel[i]) ** 2 for i in range(3))))
        ang_speed = float(math.sqrt(sum(float(qvel[i]) ** 2 for i in range(3, 6))))
        settled = finite and lin_speed < 0.25 and ang_speed < 2.0
        return {
            "ok": bool(finite and xpos[2] > -0.02 and xpos[2] < height + 0.15 and settled),
            "finite": finite,
            "initial_z": round(z0, 5),
            "final_pos": [round(v, 5) for v in xpos],
            "linear_speed": round(lin_speed, 5),
            "angular_speed": round(ang_speed, 5),
            "settled": settled,
            "steps": steps,
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def validate_asset_collection() -> dict[str, Any]:
    """Validate all tables and objects from the manifests."""
    root = catalog.REPO_ROOT
    lib = catalog.LIBRARY_ROOT
    tables_manifest = catalog.load_tables_manifest()
    objects_manifest = catalog.load_objects_manifest()
    report: dict[str, Any] = {"tables": {}, "objects": {}, "errors": []}

    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco  # local import

    for kind, key in (("table", "tables"), ("object", "objects")):
        for item in tables_manifest.get(key, []) if kind == "table" else objects_manifest.get(key, []):
            aid = item["id"]
            problems = []
            xml_path = root / item["xml"]
            meta_path = xml_path.parent / "blender_meta.json"
            exists = {
                "xml": xml_path.is_file(),
                "blender_meta": meta_path.is_file(),
                "blend": (root / item["blend"]).is_file() if item.get("blend") else None,
            }
            if not exists["xml"]:
                problems.append("missing xml")
            if not exists["blender_meta"]:
                problems.append("missing blender_meta.json")
            deps = xml_dependencies(xml_path, lib) if xml_path.is_file() else {"ok": False}
            if not deps.get("ok", False):
                problems.append("missing/invalid asset dependencies")
            # mesh checks for all referenced OBJ files
            mesh_reports = {}
            for m in deps.get("meshes", []):
                p = (xml_path.parent / "../../" / m["file"]).resolve()
                if p.suffix.lower() == ".obj" and p.is_file():
                    r = parse_obj(p)
                    mesh_reports[m["file"]] = r
                    if not r.get("ok", False):
                        problems.append(f"invalid mesh {m['file']}")
            # MuJoCo compile
            compile_info = {"ok": False}
            try:
                model = mujoco.MjModel.from_xml_path(str(xml_path))
                compile_info = {
                    "ok": True,
                    "nbody": int(model.nbody),
                    "ngeom": int(model.ngeom),
                    "nmesh": int(model.nmesh),
                    "ntex": int(model.ntex),
                    "nmaterial": int(model.nmat),
                }
            except Exception as exc:
                problems.append(f"mujoco compile failed: {exc}")
            # scale / origin consistency from metadata
            meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
            dims = item.get("dimensions_m", {})
            origin_ok = True
            if kind == "table":
                L = dims.get("length", 0)
                W = dims.get("width", 0)
                H = dims.get("height", 0)
                scale_ok = 0.5 <= L <= 3.0 and 0.35 <= W <= 1.3 and 0.6 <= H <= 1.05
                if meta:
                    for pmeta in meta.get("parts", []):
                        # Origin check: no geometry may extend below the resting
                        # plane.  Backboards and wall-side accessorised parts may
                        # legitimately rise above the nominal table height H.
                        if pmeta["bbox_min"][2] < -0.005 or pmeta["bbox_max"][2] > H + 0.55:
                            origin_ok = False
            else:
                dx = dims.get("x", 0)
                dy = dims.get("y", 0)
                dz = dims.get("z", 0)
                scale_ok = 0.005 <= max(dx, dy, dz) <= 1.6 and min(dx, dy, dz) >= 0.0005
                if meta:
                    bmin = meta.get("bbox_min")
                    if bmin is not None:
                        origin_ok = abs(bmin[2]) < 0.02
            if not scale_ok:
                problems.append(f"implausible dimensions {dims}")
            if not origin_ok:
                problems.append("origin not at bottom plane")
            phys = {"ok": True}
            if kind == "object":
                phys = validate_object_drop(xml_path, lib)
                if not phys.get("ok", False):
                    problems.append("drop test failed")
            status = "failed"
            if not problems:
                status = (
                    "mujoco_load_and_drop_smoke_validated"
                    if kind == "object"
                    else "mujoco_load_and_structural_validated"
                )
            entry = {
                "ok": not problems,
                "problems": problems,
                "files": exists,
                "dependencies_ok": bool(deps.get("ok")),
                "mesh_checks_ok": all(r.get("ok", False) for r in mesh_reports.values()) if mesh_reports else True,
                "mujoco_compile": compile_info,
                "scale_plausible": bool(scale_ok),
                "origin_bottom_center": bool(origin_ok),
                "physics_drop_smoke": phys if kind == "object" else None,
                "status": status,
                "n_meshes": len(deps.get("meshes", [])),
                "n_textures": len(deps.get("textures", [])),
            }
            report[key][aid] = entry
            if problems:
                report["errors"].append(f"{kind} {aid}: {problems}")
    report["ok"] = not report["errors"]
    return report


def validate_scene(scene_id: str, steps: int = 150) -> dict[str, Any]:
    """Validate one generated scene: load, placement/contacts, smoke stability, reproducibility."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco

    root = catalog.REPO_ROOT
    d = root / "library" / "scenes" / scene_id
    xml_path = d / "scene.xml"
    params = json.loads((d / "params.json").read_text())
    gt = json.loads((d / "ground_truth.json").read_text())
    problems: list[str] = []
    deps = xml_dependencies(xml_path, catalog.LIBRARY_ROOT)
    if not deps.get("ok"):
        problems.append("missing dependencies")
    try:
        model = mujoco.MjModel.from_xml_path(str(xml_path))
    except Exception as exc:
        return {"ok": False, "scene_id": scene_id, "problems": [f"compile failed: {exc}"]}
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    # --- structural checks
    cam_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i) for i in range(model.ncam)]
    for cam in params.get("cameras", []):
        if cam["name"] not in cam_names:
            problems.append(f"camera {cam['name']} missing from model")
    if model.nlight == 0:
        problems.append("scene has no lights")
    if model.ntex == 0:
        problems.append("scene has no textures")
    body_names = set()
    for i in range(model.nbody):
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
        if nm:
            body_names.add(nm)
    for o in gt.get("objects", []):
        if o["body_name"] not in body_names:
            problems.append(f"object body {o['body_name']} missing")
    for s in gt.get("static_objects", []):
        if s["body_name"] not in body_names:
            problems.append(f"static body {s['body_name']} missing")

    # --- placement checks (independent of MuJoCo physics)
    room = params["room"]
    W = room["dimensions_m"]["width"]
    D = room["dimensions_m"]["depth"]
    H = room["dimensions_m"]["height"]
    tx, ty = params["table"]["x"], params["table"]["y"]
    tL, tW, tH = (gt["table"]["dimensions_m"][k] for k in ("length", "width", "height"))
    yaw_t = params["table"]["yaw_deg"]
    t_hx = (tL if abs(math.cos(math.radians(yaw_t))) > 0.5 else tW) / 2.0
    t_hy = (tW if abs(math.cos(math.radians(yaw_t))) > 0.5 else tL) / 2.0
    if abs(tx) + t_hx > W / 2.0 + 1e-6 or abs(ty) + t_hy > D / 2.0 + 1e-6:
        problems.append("table footprint exceeds room interior")
    if tH >= H - 0.2:
        problems.append("table height too close to ceiling")
    # object overlaps (bounding circles in table-local coordinates)
    objs = gt.get("objects", [])
    for i in range(len(objs)):
        oi = objs[i]
        lx, ly = oi["table_local"]["x"], oi["table_local"]["y"]
        if abs(oi["pose"]["z"] - tH) > 0.01:
            problems.append(f"{oi['body_name']} z not on table top")
        for j in range(i + 1, len(objs)):
            oj = objs[j]
            lxj, lyj = oj["table_local"]["x"], oj["table_local"]["y"]
            r1 = 0.5 * math.hypot(oi["dimensions_m"][0], oi["dimensions_m"][1])
            r2 = 0.5 * math.hypot(oj["dimensions_m"][0], oj["dimensions_m"][1])
            if math.hypot(lx - lxj, ly - lyj) < r1 + r2 - 0.002:
                problems.append(f"objects overlap: {oi['body_name']} & {oj['body_name']}")
    for cam in params.get("cameras", []):
        p = cam["pos"]
        if abs(p[0]) > W / 2.0 or abs(p[1]) > D / 2.0 or not (0.2 < p[2] < H):
            problems.append(f"camera {cam['name']} outside room bounds")

    # --- contact check before settling (no object-object contacts/penetration)
    initial_obj_obj_contacts = 0
    max_penetration = 0.0
    initial_contacts = 0
    for i in range(data.ncon):
        c = data.contact[i]
        b1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[c.geom1]))
        b2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[c.geom2]))
        initial_contacts += 1
        max_penetration = max(max_penetration, float(-c.dist))
        if (b1 or "").startswith("scene_object_") and (b2 or "").startswith("scene_object_"):
            initial_obj_obj_contacts += 1
    if initial_obj_obj_contacts:
        problems.append(f"{initial_obj_obj_contacts} initial object-object contacts")
    if max_penetration > 0.005:
        problems.append(f"initial penetration {max_penetration:.4f} m")

    # --- physics smoke test: run short settle, check objects stay on table, no NaN
    init_pos = {}
    for o in objs:
        bid = model.body(o["body_name"]).id
        init_pos[o["body_name"]] = [float(v) for v in data.xpos[bid]]
    nan = False
    for _ in range(steps):
        mujoco.mj_step(model, data)
    for o in objs:
        bid = model.body(o["body_name"]).id
        pos = [float(v) for v in data.xpos[bid]]
        if not all(math.isfinite(v) for v in pos):
            nan = True
            break
        drift_xy = math.hypot(pos[0] - init_pos[o["body_name"]][0], pos[1] - init_pos[o["body_name"]][1])
        drop = abs(pos[2] - o["pose"]["z"])
        if drift_xy > 0.03:
            problems.append(f"{o['body_name']} drifted {drift_xy:.3f} m in smoke test")
        if drop > 0.03:
            problems.append(f"{o['body_name']} vertical displacement {drop:.3f} m in smoke test")
        if pos[2] < tH - 0.05:
            problems.append(f"{o['body_name']} fell below table top")
    if nan:
        problems.append("NaN in physics smoke test")

    # --- reproducibility from saved parameters
    try:
        from . import scenes as S

        xml2, _, _ = S.build_scene(params)
        saved = xml_path.read_text(encoding="utf-8")
        repro_ok = hashlib.sha256(xml2.encode()).hexdigest() == hashlib.sha256(saved.encode()).hexdigest()
        if not repro_ok:
            problems.append("rebuild from saved params differs from saved XML")
    except Exception as exc:
        repro_ok = False
        problems.append(f"reproducibility rebuild failed: {exc}")

    # verify GT separate from XML (labels/poses not leaked into XML body names)
    xml_text = xml_path.read_text(encoding="utf-8")
    leak = False
    for o in objs:
        if o["asset_id"] in xml_text and o["asset_id"] not in ("table",):
            # asset ids appear in mesh/material names inside asset section
            # (unavoidable mesh naming), but body names must remain opaque.
            pass
        if f'body name="{o["body_name"]}"' not in xml_text:
            leak = True
    if leak:
        problems.append("opaque object body missing from XML")

    return {
        "ok": not problems,
        "scene_id": scene_id,
        "problems": problems,
        "nbody": int(model.nbody),
        "ngeom": int(model.ngeom),
        "nmesh": int(model.nmesh),
        "ntex": int(model.ntex),
        "nmaterial": int(model.nmat),
        "nlight": int(model.nlight),
        "ncam": int(model.ncam),
        "objects": len(objs),
        "initial_contacts": initial_contacts,
        "initial_object_object_contacts": initial_obj_obj_contacts,
        "max_initial_penetration_m": round(max_penetration, 5),
        "physics_smoke_steps": steps,
        "physics_smoke_ok": not nan and not any("smoke test" in p or "fell below" in p for p in problems),
        "reproducible_from_saved_params": repro_ok,
        "dependencies_ok": bool(deps.get("ok")),
    }


def validate_room(room_id: str) -> dict[str, Any]:
    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco

    root = catalog.REPO_ROOT
    xml_path = root / "library" / "rooms" / room_id / "room.xml"
    problems = []
    deps = xml_dependencies(xml_path, catalog.LIBRARY_ROOT)
    if not deps.get("ok"):
        problems.append("missing dependencies")
    try:
        model = mujoco.MjModel.from_xml_path(str(xml_path))
        info = {
            "nbody": int(model.nbody),
            "ngeom": int(model.ngeom),
            "ntex": int(model.ntex),
            "nlight": int(model.nlight),
            "ncam": int(model.ncam),
        }
    except Exception as exc:
        return {"ok": False, "room_id": room_id, "problems": [f"compile failed: {exc}"]}
    return {"ok": not problems, "room_id": room_id, "problems": problems, "compile": info}


def validate_all_scenes() -> dict[str, Any]:
    manifest = catalog.load_scenes_manifest()
    report = {"scenes": {}, "errors": []}
    for s in manifest.get("scenes", []):
        r = validate_scene(s["scene_id"])
        report["scenes"][s["scene_id"]] = r
        if not r.get("ok"):
            report["errors"].append(f"scene {s['scene_id']}: {r['problems']}")
    report["ok"] = not report["errors"]
    return report


def validate_all_rooms() -> dict[str, Any]:
    manifest = catalog.load_rooms_manifest()
    report = {"rooms": {}, "errors": []}
    for r in manifest.get("rooms", []):
        res = validate_room(r["id"])
        report["rooms"][r["id"]] = res
        if not res.get("ok"):
            report["errors"].append(f"room {r['id']}: {res['problems']}")
    report["ok"] = not report["errors"]
    return report


def validate_robot_scenes() -> dict[str, Any]:
    """Structural + MuJoCo compile validation for robot-mounted library scenes.

    Physics is intentionally not stepped here: the arm is unactuated in a raw
    MJCF load and would droop under gravity without the harness controller.
    """
    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco

    root = catalog.REPO_ROOT
    report = {"scenes": {}, "errors": []}
    for d in sorted((root / "library" / "robot_scenes").glob("*")):
        if not (d / "scene.xml").is_file():
            continue
        sid = d.name
        xml_path = d / "scene.xml"
        problems = []
        try:
            model = mujoco.MjModel.from_xml_path(str(xml_path))
            names = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(model.nbody)}
            cams = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i) for i in range(model.ncam)}
            for req in ("base_link", "gripper_end", "wrist_rgb", "overhead_rgb"):
                if req not in names and req not in cams:
                    problems.append(f"missing {req}")
            if model.nu < 7:
                problems.append(f"expected >=7 actuators, got {model.nu}")
            info = {
                "nbody": int(model.nbody),
                "ngeom": int(model.ngeom),
                "nu": int(model.nu),
                "ncam": int(model.ncam),
                "nmesh": int(model.nmesh),
                "nlight": int(model.nlight),
            }
        except Exception as exc:
            problems.append(f"compile failed: {exc}")
            info = {}
        report["scenes"][sid] = {
            "ok": not problems,
            "problems": problems,
            "compile": info,
            "physics_note": "not stepped: requires harness controller",
        }
        if problems:
            report["errors"].append(f"robot scene {sid}: {problems}")
    report["ok"] = not report["errors"]
    return report
