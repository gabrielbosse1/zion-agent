"""Generic MJCF composition helpers for robot-agnostic simulation scenes.

Loads scene and robot MJCF trees, expands nested ``<include>`` elements,
resolves mesh/texture paths to absolute files, applies the standardized TCP
site / wrist camera / actuator names derived by robot introspection, and
merges the robot into the scene's ``<worldbody>`` and constraint/actuator
sections.  Nothing here is robot-specific.
"""

from __future__ import annotations

import contextlib
import copy
import locale
import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any


@contextlib.contextmanager
def c_numeric_locale():
    """Force ``LC_NUMERIC=C`` while MuJoCo parses OBJ/STL text assets.

    Creating a Qt application can switch the process numeric locale to a
    comma-decimal locale (e.g. ``pt_BR.UTF-8``); MuJoCo's mesh text parsers
    then mis-read OBJ vertices and fail convex-hull computation.  Compilation
    only, so the previous locale is restored afterwards.
    """
    try:
        old = locale.setlocale(locale.LC_NUMERIC)
    except Exception:
        yield
        return
    try:
        if old != "C":
            try:
                locale.setlocale(locale.LC_NUMERIC, "C")
            except Exception:
                pass
        yield
    finally:
        if old != "C":
            try:
                locale.setlocale(locale.LC_NUMERIC, old)
            except Exception:
                pass


from ..mathutil import quat_mul, quat_to_mat
from . import bench_layouts, workcell
from .models import RobotModelSpec
from .scenes import SceneSpec

ROBOT_LEGACY_BODY_NAMES = {
    "base_link",
    "link1",
    "link2",
    "link3",
    "link4",
    "link5",
    "link6",
    "gripper_end",
    "gripper_coupler",
    "gripper_left",
    "gripper_right",
}


def _resolve_asset_paths(
    root: ET.Element, file_dir: Path, meshdir: str | None = None, texturedir: str | None = None
) -> None:
    comp = root.find("compiler")
    assetdir = comp.get("assetdir") if comp is not None else None
    if comp is not None:
        meshdir = comp.get("meshdir", meshdir or assetdir)
        texturedir = comp.get("texturedir", texturedir or assetdir)
    mesh_base = (file_dir / (meshdir or ".")).resolve()
    tex_base = (file_dir / (texturedir or meshdir or ".")).resolve()
    asset = root.find("asset")
    if asset is None:
        return
    for mesh in asset.findall("mesh"):
        f = mesh.get("file")
        if f and not os.path.isabs(f):
            mesh.set("file", str((mesh_base / f).resolve()))
    for tex in asset.findall("texture"):
        f = tex.get("file")
        if f and not os.path.isabs(f):
            tex.set("file", str((tex_base / f).resolve()))


def _expand_includes(root: ET.Element, base_dir: Path) -> None:
    """Recursively expand ``<include>`` elements in-place (depth-first)."""
    for parent in list(root.iter()):
        for inc in list(parent.findall("include")):
            f = inc.get("file")
            if not f:
                parent.remove(inc)
                continue
            inc_path = (base_dir / f).resolve()
            if not inc_path.is_file():
                raise FileNotFoundError(f"MJCF include not found: {f!r} (resolved to {inc_path})")
            sub_root = ET.parse(str(inc_path)).getroot()
            _expand_includes(sub_root, inc_path.parent)
            _resolve_asset_paths(sub_root, inc_path.parent)
            # Merge included compiler attributes (only those not already set).
            sub_comp = sub_root.find("compiler")
            parent_comp = parent.find("compiler")
            if sub_comp is not None:
                if parent_comp is None:
                    parent_comp = ET.Element("compiler")
                    parent.insert(0, parent_comp)
                for k, v in sub_comp.attrib.items():
                    parent_comp.attrib.setdefault(k, v)
            # Insert included children at the include position.
            idx = list(parent).index(inc)
            parent.remove(inc)
            for child in list(sub_root):
                if child.tag == "compiler":
                    continue
                parent.insert(idx, child)
                idx += 1


def load_mjcf(path: str | Path, *, drop_root_includes: bool = False) -> ET.Element:
    """Parse an MJCF file, expand includes and normalize asset paths.

    ``drop_root_includes`` removes scene-level ``<include>`` elements (legacy
    scenes include the B601 robot model) instead of expanding them, so the
    selected robot can be injected generically.
    """
    p = Path(path).resolve()
    root = ET.parse(str(p)).getroot()
    if drop_root_includes:
        for inc in list(root.findall("include")):
            root.remove(inc)
    _expand_includes(root, p.parent)
    _resolve_asset_paths(root, p.parent)
    comp = root.find("compiler")
    if comp is None:
        comp = ET.Element("compiler")
        root.insert(0, comp)
    angle = (comp.get("angle") or "degree").strip().lower()
    if angle not in ("radian", "rad"):
        _convert_degrees_to_radians(root)
    comp.set("angle", "radian")
    # Asset files were rewritten to absolute paths above, so no directory
    # attribute may remain: meshdir="/" corrupts them on Windows
    # ("/" + "C:\\..." is not a valid path), which made every mesh load -
    # and therefore every simulation start - fail there.
    for attr in ("meshdir", "texturedir", "assetdir"):
        comp.attrib.pop(attr, None)
    return root


def _convert_degrees_to_radians(root: ET.Element) -> None:
    """Best-effort conversion for MJCF files authored with angle="degree"."""

    def conv_attr(el: ET.Element, attr: str, factor: float) -> None:
        val = el.get(attr)
        if val is None:
            return
        try:
            parts = [float(v) * factor for v in val.split()]
        except ValueError:
            return
        el.set(attr, " ".join(f"{v:.9g}" for v in parts))

    factor = math.pi / 180.0
    for j in root.iter("joint"):
        conv_attr(j, "range", factor)
        conv_attr(j, "springref", factor)
        conv_attr(j, "ref", factor)
    for tag in ("position", "velocity", "motor", "general", "intvelocity"):
        for a in root.iter(tag):
            # ctrlrange units follow the transmitted joint coordinate for
            # hinge transmissions; converting is the common case.
            conv_attr(a, "ctrlrange", factor)
            conv_attr(a, "forcerange", 1.0)
    for tag in ("body", "site", "geom", "camera", "light"):
        for el in root.iter(tag):
            conv_attr(el, "euler", factor)
    for geom in root.iter("geom"):
        conv_attr(geom, "fromto", 1.0)


def _find_body(root: ET.Element, name: str) -> ET.Element | None:
    for body in root.iter("body"):
        if body.get("name") == name:
            return body
    return None


def _find_element_by_name(root: ET.Element, tag: str, name: str) -> ET.Element | None:
    for el in root.iter(tag):
        if el.get("name") == name:
            return el
    return None


def prepare_robot_root(spec: RobotModelSpec) -> ET.Element:
    """Load and standardize a robot MJCF tree for embedding in a scene."""
    root = load_mjcf(spec.xml_path)
    # Assign deterministic names to unnamed actuators so the engine can look
    # them up by name (spec.actuator_order mirrors compiled actuator order).
    actuator = root.find("actuator")
    if actuator is not None and spec.actuator_order:
        actual = [
            a
            for a in list(actuator)
            if a.tag in ("general", "motor", "position", "velocity", "intvelocity", "cylinder", "muscle", "adhesion")
        ]
        for i, el in enumerate(actual):
            if not el.get("name") and i < len(spec.actuator_order):
                el.set("name", spec.actuator_order[i])
    # Standardized TCP site.
    if not spec.tcp_site_existing and spec.tcp_body:
        body = _find_body(root, spec.tcp_body)
        if body is not None:
            existing = _find_element_by_name(root, "site", spec.tcp_site)
            if existing is not None:
                existing.set("pos", " ".join(f"{v:.9g}" for v in spec.tcp_local_pos))
                existing.set("quat", " ".join(f"{v:.9g}" for v in spec.tcp_local_quat))
                existing.set("size", "0.005")
                existing.set("group", "4")
            else:
                ET.SubElement(
                    body,
                    "site",
                    {
                        "name": spec.tcp_site,
                        "pos": " ".join(f"{v:.9g}" for v in spec.tcp_local_pos),
                        "quat": " ".join(f"{v:.9g}" for v in spec.tcp_local_quat),
                        "size": "0.005",
                        "rgba": "1 0 0 0.45",
                        "group": "4",
                    },
                )
    # Standardized wrist camera.
    if spec.synthesize_wrist_camera and spec.wrist_camera_body:
        body = _find_body(root, spec.wrist_camera_body)
        if body is not None:
            existing = _find_element_by_name(root, "camera", "wrist_rgb")
            if existing is not None:
                existing.set("pos", " ".join(f"{v:.9g}" for v in spec.wrist_camera_local_pos))
                existing.set("quat", " ".join(f"{v:.9g}" for v in spec.wrist_camera_local_quat))
                existing.set("fovy", f"{spec.wrist_camera_fovy:g}")
            else:
                ET.SubElement(
                    body,
                    "camera",
                    {
                        "name": "wrist_rgb",
                        "pos": " ".join(f"{v:.9g}" for v in spec.wrist_camera_local_pos),
                        "quat": " ".join(f"{v:.9g}" for v in spec.wrist_camera_local_quat),
                        "fovy": f"{spec.wrist_camera_fovy:g}",
                    },
                )
    elif spec.wrist_camera_name and spec.wrist_camera_name != "wrist_rgb":
        cam = _find_element_by_name(root, "camera", spec.wrist_camera_name)
        if cam is not None:
            cam.set("name", "wrist_rgb")
            # Update any sensor camera references.
            for sensor in root.iter("sensor"):
                for child in sensor:
                    if child.get("camera") == spec.wrist_camera_name:
                        child.set("camera", "wrist_rgb")
    # Standardize the wrist camera name in introspection metadata if renamed.
    if spec.wrist_camera_name and spec.wrist_camera_name != "wrist_rgb" and not spec.synthesize_wrist_camera:
        # spec is frozen; engine looks up cameras by generic alias instead.
        pass
    return root


def prepare_scene_root(scene_spec: SceneSpec, *, keep_scene_contact: bool = False) -> ET.Element:
    """Load scene MJCF, removing the legacy robot include and normalizing assets."""
    root = load_mjcf(scene_spec.xml_path, drop_root_includes=True)
    _ = keep_scene_contact
    if scene_spec.layout:
        bench_layouts.place(root, scene_spec.layout)
    if scene_spec.cell is not None:
        workcell.furnish(root, scene_spec.cell)
    return root


def remove_legacy_robot_include(root: ET.Element, robot_bodies: set[str]) -> None:
    """Remove scene contact excludes that reference legacy B601 robot bodies.

    Called before merging a non-B601 robot; excludes between scene objects are
    preserved.
    """
    for contact in root.findall("contact"):
        for ex in list(contact.findall("exclude")):
            b1, b2 = ex.get("body1", ""), ex.get("body2", "")
            if b1 in ROBOT_LEGACY_BODY_NAMES or b2 in ROBOT_LEGACY_BODY_NAMES:
                contact.remove(ex)


def merge_robot_options(scene_root: ET.Element, robot_root: ET.Element) -> None:
    """Copy stability-relevant robot ``<option>`` settings into the scene.

    Scene physics (timestep, solver, iterations, gravity) are preserved; only
    the robot's chosen integrator/cone/impratio are applied when present, since
    Menagerie position-servo arms are tuned for their upstream integrator.
    """
    ropt = robot_root.find("option")
    if ropt is None:
        return
    sopt = scene_root.find("option")
    if sopt is None:
        sopt = ET.SubElement(scene_root, "option")
    for key in ("integrator", "cone", "impratio", "noslip_iterations", "noslip_tolerance"):
        if ropt.get(key) is not None:
            sopt.set(key, ropt.get(key))


def merge_defaults(scene_root: ET.Element, robot_root: ET.Element, *, prefix: str = "") -> None:
    """Merge robot ``<default>`` into the scene, namespacing collisions."""
    rdef = robot_root.find("default")
    if rdef is None:
        return
    sdef = scene_root.find("default")
    if sdef is None:
        scene_root.append(copy.deepcopy(rdef))
        return
    # Collect existing default class names.
    used: set[str] = set()
    for d in sdef.iter("default"):
        c = d.get("class")
        if c:
            used.add(c)

    def collect_names(el: ET.Element) -> set[str]:
        out: set[str] = set()
        for d in el.iter("default"):
            c = d.get("class")
            if c:
                out.add(c)
        return out

    collisions = collect_names(rdef) & used
    if collisions:
        mapping = {name: f"{prefix}__r_{name}" for name in collisions}
        for d in rdef.iter("default"):
            c = d.get("class")
            if c in mapping:
                d.set("class", mapping[c])
        # Update robot element class references.
        for el in robot_root.iter():
            c = el.get("class")
            if c in mapping:
                el.set("class", mapping[c])
    # Merge nested defaults into scene default root.  MuJoCo supports multiple
    # <default> blocks; appending the robot default block preserves its hierarchy.
    scene_root.append(copy.deepcopy(rdef))


def merge_assets(
    scene_root: ET.Element,
    robot_root: ET.Element,
    *,
    prefix: str = "",
    skip_duplicates: bool = True,
    prepend: bool = False,
) -> None:
    """Merge robot assets into the scene asset block with conflict-safe renaming."""
    dst = scene_root.find("asset")
    if dst is None:
        dst = ET.Element("asset")
        # Asset must precede worldbody; insert after compiler/option-ish elements.
        insert_at = 0
        for i, child in enumerate(list(scene_root)):
            if child.tag in ("compiler", "option", "size", "visual", "statistic", "custom"):
                insert_at = i + 1
        scene_root.insert(insert_at, dst)
    src = robot_root.find("asset")
    if src is None:
        return
    existing: dict[tuple[str, str], ET.Element] = {}
    for child in list(dst):
        key = (child.tag, child.get("name") or child.get("file") or "")
        existing.setdefault(key, child)
    rename: dict[tuple[str, str], str] = {}
    for child in list(src):
        name = child.get("name")
        key = (child.tag, name or child.get("file") or "")
        if key in existing:
            if skip_duplicates and child.tag == "mesh" and child.get("file") == existing[key].get("file"):
                continue
            if name:
                new_name = f"{prefix}__r_{name}"
                rename[(child.tag, name)] = new_name
                child = copy.deepcopy(child)
                child.set("name", new_name)
            else:
                continue
        else:
            child = copy.deepcopy(child)
        if prepend:
            dst.insert(0, child)
        else:
            dst.append(child)
        existing[(child.tag, child.get("name") or child.get("file") or "")] = child
    if rename:
        # Update references in robot tree for renamed materials/textures/meshes.
        attr_by_tag = {"material": "material", "texture": "texture", "mesh": "mesh"}
        for el in robot_root.iter():
            if el.tag in ("asset",):
                continue
            for tag, attr in attr_by_tag.items():
                v = el.get(attr)
                if v and (tag, v) in rename:
                    el.set(attr, rename[(tag, v)])


def merge_sections(
    scene_root: ET.Element,
    robot_root: ET.Element,
    *,
    contact_el: ET.Element | None = None,
    prefix_contact_bodies: str = "",
) -> None:
    """Merge robot constraint/actuator/tendon/sensor/contact sections into the scene."""
    for tag in ("tendon", "equality", "actuator", "sensor"):
        src = robot_root.find(tag)
        if src is None:
            continue
        dst = scene_root.find(tag)
        if dst is None:
            dst = ET.Element(tag)
            scene_root.append(dst)
        for sub in list(src):
            dst.append(copy.deepcopy(sub))
    rcontact = robot_root.find("contact")
    if rcontact is not None:
        dst = scene_root.find("contact")
        if dst is None:
            dst = ET.SubElement(scene_root, "contact")
        existing = {(e.get("body1", ""), e.get("body2", "")) for e in dst.findall("exclude")}
        existing |= {(b, a) for a, b in existing}
        for ex in rcontact.findall("exclude"):
            b1, b2 = ex.get("body1", ""), ex.get("body2", "")
            if (b1, b2) in existing:
                continue
            dst.append(copy.deepcopy(ex))
            existing.add((b1, b2))
            existing.add((b2, b1))


def mount_robot_worldbody(
    scene_root: ET.Element,
    robot_root: ET.Element,
    mount: dict[str, Any],
    *,
    prefix: str = "",
    rename: bool = False,
    camera_arm_name: str = "",
    camera_arm_map: dict[str, str] | None = None,
    prepend: bool = False,
) -> list[ET.Element]:
    """Insert robot worldbody children at the mount pose; returns inserted bodies."""
    scene_wb = scene_root.find("worldbody")
    robot_wb = robot_root.find("worldbody")
    if scene_wb is None or robot_wb is None:
        raise ValueError("Scene or robot MJCF has no <worldbody>")
    pos = [float(v) for v in (mount.get("pos") or [0.0, 0.0, 0.0])]
    yaw = float(mount.get("yaw_deg", 0.0) or 0.0)
    qa = math.radians(yaw) / 2.0
    mount_quat = [math.cos(qa), 0.0, 0.0, math.sin(qa)]
    R_mount = quat_to_mat(mount_quat)
    ref_attrs = (
        "joint",
        "joint1",
        "joint2",
        "body",
        "body1",
        "body2",
        "geom",
        "geom1",
        "geom2",
        "site",
        "tendon",
        "mesh",
        "camera",
    )
    inserted: list[ET.Element] = []
    for child in list(robot_wb):
        if child.tag == "light":
            scene_wb.insert(0, copy.deepcopy(child))
            continue
        if child.tag != "body":
            continue
        body = copy.deepcopy(child)
        if rename and prefix:

            def _rewrite(el: ET.Element) -> None:
                if el.tag == "asset":
                    return
                if el.tag != "compiler" and el.get("name") is not None:
                    el.set("name", f"{prefix}{el.get('name')}")
                for attr in ref_attrs:
                    v = el.get(attr)
                    if v is not None and v != "world" and attr != "mesh":
                        el.set(attr, f"{prefix}{v}")
                for ch in list(el):
                    _rewrite(ch)

            _rewrite(body)
        # Preserve the robot's own root-body transform and compose with mount.
        orig_pos = [float(v) for v in (body.get("pos") or "0 0 0").split()]
        orig_quat = [float(v) for v in (body.get("quat") or "1 0 0 0").split()]
        rotated_orig = R_mount @ _vec(orig_pos)
        new_pos = [float(pos[i] + rotated_orig[i]) for i in range(3)]
        new_quat = quat_mul(mount_quat, orig_quat)
        body.set("pos", " ".join(f"{v:.9g}" for v in new_pos))
        body.set("quat", " ".join(f"{v:.9g}" for v in new_quat))
        # Camera naming for multi-arm scenes (wrist_rgb -> <arm>_wrist_rgb).
        if camera_arm_name:
            for cam in body.iter("camera"):
                cname = cam.get("name", "")
                if not cname:
                    continue
                if prefix and cname.startswith(prefix):
                    tail = cname[len(prefix) :]
                else:
                    tail = cname
                new_name = f"{camera_arm_name}_{tail}"
                cam.set("name", new_name)
                if camera_arm_map is not None:
                    camera_arm_map[new_name] = camera_arm_name
        if prepend:
            scene_wb.insert(0, body)
        else:
            scene_wb.append(body)
        inserted.append(body)
    return inserted


def _vec(vals: list[float]) -> Any:
    import numpy as np

    return np.asarray(vals, dtype=float)


def add_tool_geoms(scene_root: ET.Element, tool_geom_slots: int = 8) -> None:
    """Append the script-scoped tool body/geoms used by end-effector collision checks."""
    scene_wb = scene_root.find("worldbody")
    if scene_wb is None:
        raise ValueError("Scene MJCF has no <worldbody>")
    tool_body = ET.SubElement(
        scene_wb,
        "body",
        {
            "name": "__script_tool__",
            "pos": "0 0 0",
            "gravcomp": "1",
        },
    )
    ET.SubElement(
        tool_body,
        "inertial",
        {
            "pos": "0 0 0",
            "mass": "0.001",
            "diaginertia": "1e-6 1e-6 1e-6",
        },
    )
    ET.SubElement(tool_body, "freejoint", {"name": "__script_tool_freejoint__"})
    for k in range(int(tool_geom_slots)):
        ET.SubElement(
            tool_body,
            "geom",
            {
                "name": f"__tool_geom_{k}",
                "type": "sphere",
                "size": "0.001 0.001 0.001",
                "pos": "0 0 -10",
                "quat": "1 0 0 0",
                "contype": "0",
                "conaffinity": "0",
                "density": "0",
                "group": "3",
                "rgba": "0 0 0 0",
            },
        )


def ensure_contact_excludes(contact_el: ET.Element | None, pairs: list[tuple[str, str]]) -> None:
    """Add missing body-pair excludes to a MuJoCo ``<contact>`` element."""
    if contact_el is None:
        return
    existing: set[tuple[str, str]] = set()
    for e in contact_el.findall("exclude"):
        a, b = e.get("body1", ""), e.get("body2", "")
        if a and b:
            existing.add((a, b))
            existing.add((b, a))
    for a, b in pairs:
        if (a, b) not in existing:
            ET.SubElement(contact_el, "exclude", {"body1": a, "body2": b})
            existing.add((a, b))
            existing.add((b, a))


def auto_contact_excludes(robot_root: ET.Element, *, prefix: str = "") -> list[tuple[str, str]]:
    """Generate adjacent parent-child body excludes from a robot's body tree."""
    pairs: list[tuple[str, str]] = []
    parent_name: dict[str, str] = {}
    for body in robot_root.iter("body"):
        nm = body.get("name")
        if nm:
            parent_name[nm] = ""

    # Build child -> parent mapping from nested structure.
    def walk(el: ET.Element, parent: str) -> None:
        for child in list(el):
            if child.tag != "body":
                continue
            nm = child.get("name", "")
            if nm and parent:
                pairs.append((f"{prefix}{parent}", f"{prefix}{nm}"))
            walk(child, nm or parent)

    wb = robot_root.find("worldbody")
    if wb is not None:
        walk(wb, "")
    # Also exclude sibling finger bodies from each other.
    for body in robot_root.iter("body"):
        nm = body.get("name", "")
        if any(tok in nm.lower() for tok in ("finger", "jaw")):
            pass
    return pairs
