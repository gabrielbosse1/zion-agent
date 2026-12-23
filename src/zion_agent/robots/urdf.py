"""Read a robot arm from a URDF file and build its :class:`ChainKinematics`.

Only joints and frames are read, so meshes are never needed. The robot's own joint names, signs and
zeros often differ from the URDF's; :class:`JointMap` records the difference in one place.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .kinematics import ChainJoint, ChainKinematics, rpy_matrix, transform

MAX_URDF_BYTES = 20_000_000


class UrdfError(ValueError):
    """The URDF cannot be used. ``code`` says why."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class UrdfJoint:
    """One ``<joint>`` element."""

    name: str
    kind: str
    parent: str
    child: str
    origin: np.ndarray
    axis: np.ndarray
    lower: float | None = None
    upper: float | None = None
    mimic: bool = False

    @property
    def moves(self) -> bool:
        return self.kind in ("revolute", "continuous", "prismatic") and not self.mimic


@dataclass(frozen=True)
class JointMap:
    """How a robot joint relates to a URDF joint: ``urdf = sign * robot + offset_deg``."""

    robot: str
    urdf: str
    sign: float = 1.0
    offset_deg: float = 0.0


@dataclass
class UrdfModel:
    """Joints of a URDF, indexed by the link they lead to."""

    name: str
    joints: list[UrdfJoint]
    links: set[str]
    path: Path | None = None
    by_child: dict[str, UrdfJoint] = field(init=False)

    def __post_init__(self) -> None:
        self.by_child = {}
        for joint in self.joints:
            if joint.child in self.by_child:
                raise UrdfError("invalid_urdf", f"Link {joint.child!r} has two parent joints")
            self.by_child[joint.child] = joint

    def path_between(self, base: str, tip: str) -> list[UrdfJoint]:
        """Joints from ``base`` to ``tip``."""
        for link in (base, tip):
            if link not in self.links:
                raise UrdfError("unknown_frame", f"The URDF has no link {link!r}")
        out: list[UrdfJoint] = []
        link, seen = tip, set()
        while link != base:
            joint = self.by_child.get(link)
            if joint is None or link in seen:
                raise UrdfError("unknown_frame", f"{tip!r} is not attached to {base!r}")
            seen.add(link)
            out.append(joint)
            link = joint.parent
        return out[::-1]

    def root(self) -> str:
        """The link without a parent."""
        roots = sorted(self.links - set(self.by_child))
        if len(roots) != 1:
            raise UrdfError("invalid_urdf", f"Expected one root link, found {roots}")
        return roots[0]

    def tips(self) -> list[str]:
        """Links without children, the candidates for a tool frame."""
        return sorted(self.links - {j.parent for j in self.joints})

    def describe(self) -> dict[str, Any]:
        """What the setup screen needs to let a person choose frames and joints."""
        return {
            "name": self.name,
            "root": self.root(),
            "tips": self.tips(),
            "links": sorted(self.links),
            "moving_joints": [j.name for j in self.joints if j.moves],
        }


def _floats(text: str | None, default: str, count: int, where: str) -> list[float]:
    try:
        values = [float(v) for v in (text or default).split()]
    except ValueError as exc:
        raise UrdfError("invalid_urdf", f"{where}: {text!r} is not a list of numbers") from exc
    if len(values) != count or not all(math.isfinite(v) for v in values):
        raise UrdfError("invalid_urdf", f"{where}: expected {count} finite numbers, got {text!r}")
    return values


def load_urdf(path: str | Path) -> UrdfModel:
    """Parse a URDF file.

    Raises:
        UrdfError: The file is missing, too large, not a URDF or malformed.
    """
    p = Path(path).expanduser()
    if not p.is_file():
        raise UrdfError("urdf_not_found", f"URDF file not found: {p}")
    if p.stat().st_size > MAX_URDF_BYTES:
        raise UrdfError("invalid_urdf", f"{p.name} is larger than {MAX_URDF_BYTES // 1_000_000} MB")
    text = p.read_text(encoding="utf-8", errors="replace")
    if "<!ENTITY" in text:
        raise UrdfError("invalid_urdf", "Entity declarations are not allowed in a URDF")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise UrdfError("invalid_urdf", f"{p.name} is not valid XML: {exc}") from exc
    if root.tag != "robot":
        raise UrdfError("invalid_urdf", f"{p.name} is not a URDF (expected <robot>, found <{root.tag}>)")
    joints = []
    for el in root.findall("joint"):
        name = el.get("name", "")
        parent, child, origin = el.find("parent"), el.find("child"), el.find("origin")
        if parent is None or child is None:
            raise UrdfError("invalid_urdf", f"Joint {name!r} has no parent or child")
        xyz = _floats(origin.get("xyz") if origin is not None else None, "0 0 0", 3, f"joint {name!r} origin")
        rpy = _floats(origin.get("rpy") if origin is not None else None, "0 0 0", 3, f"joint {name!r} origin")
        axis_el, limit, kind = el.find("axis"), el.find("limit"), el.get("type", "")
        axis = np.array(
            _floats(axis_el.get("xyz") if axis_el is not None else None, "1 0 0", 3, f"joint {name!r} axis")
        )
        norm = float(np.linalg.norm(axis))
        if norm < 1e-9 and kind != "fixed":
            raise UrdfError("invalid_urdf", f"Joint {name!r} has a zero axis")
        bounds: list[float | None] = [None, None]
        if limit is not None and kind in ("revolute", "prismatic"):
            bounds = [_floats(limit.get(k), "0", 1, f"joint {name!r} limit")[0] for k in ("lower", "upper")]
        joints.append(
            UrdfJoint(
                name=name,
                kind=kind,
                parent=parent.get("link", ""),
                child=child.get("link", ""),
                origin=transform(xyz, rpy_matrix(rpy)),
                axis=axis / norm if norm >= 1e-9 else axis,
                lower=bounds[0],
                upper=bounds[1],
                mimic=el.find("mimic") is not None,
            )
        )
    links = {el.get("name", "") for el in root.findall("link")} | {j.parent for j in joints} | {j.child for j in joints}
    return UrdfModel(root.get("name", p.stem), joints, links, p)


def build_kinematics(
    model: UrdfModel,
    *,
    base: str = "",
    tip: str,
    joints: Sequence[JointMap] = (),
    tool_xyz_m: Sequence[float] = (0.0, 0.0, 0.0),
    tool_rpy_deg: Sequence[float] = (0.0, 0.0, 0.0),
    base_rpy_deg: Sequence[float] = (0.0, 0.0, 0.0),
) -> ChainKinematics:
    """Build the solver for the chain from ``base`` to ``tip``, in the robot's joint names and degrees.

    Args:
        model: Parsed URDF.
        base: Base link; the root link when empty.
        tip: Link that carries the tool.
        joints: Names, signs and zeros of the robot's joints. Empty means they equal the URDF's.
        tool_xyz_m / tool_rpy_deg: Tool frame relative to ``tip``. The result must point along +X.
        base_rpy_deg: Rotation that turns the URDF base so that X is forward and Z is up.

    Raises:
        UrdfError: A frame or joint is missing, or a moving joint of the chain is not mapped.
    """
    by_urdf = {m.urdf: m for m in joints}
    path = model.path_between(base or model.root(), tip)
    missing = set(by_urdf) - {j.name for j in path if j.moves}
    if missing:
        raise UrdfError("unknown_joint", f"Not on the chain to {tip!r}: {', '.join(sorted(missing))}")
    chain: list[ChainJoint] = []
    pending = transform((0.0, 0.0, 0.0), rpy_matrix([math.radians(float(v)) for v in base_rpy_deg]))
    for joint in path:
        pending = pending @ joint.origin
        if joint.kind == "fixed":
            continue
        if not joint.moves:
            raise UrdfError("unsupported_joint", f"Joint {joint.name!r} ({joint.kind or 'no type'}) cannot be driven")
        m = by_urdf.get(joint.name) if joints else JointMap(joint.name, joint.name)
        if m is None:
            raise UrdfError("unknown_joint", f"Joint {joint.name!r} moves the tool but no robot joint is mapped to it")
        prismatic = joint.kind == "prismatic"
        unit = 1000.0 if prismatic else 180.0 / math.pi
        span = (
            [-180.0, 180.0]
            if joint.kind == "continuous"
            else [(joint.lower or 0.0) * unit, (joint.upper or 0.0) * unit]
        )
        lo, hi = sorted((v - m.offset_deg) * m.sign for v in span)
        if hi - lo <= 0:
            raise UrdfError("invalid_urdf", f"Joint {joint.name!r} has no range of motion")
        axis = joint.axis * m.sign
        fixed = ChainJoint(m.robot, pending, joint.axis, (lo, hi), prismatic)
        # The zero offset is a fixed motion of the same joint, applied before the robot's own value.
        offset = pending @ fixed.motion(m.offset_deg / unit)
        chain.append(ChainJoint(m.robot, offset, axis, (lo, hi), prismatic))
        pending = np.eye(4)
    if not chain:
        raise UrdfError("invalid_urdf", f"Nothing moves between {base or model.root()!r} and {tip!r}")
    tool = pending @ transform(tool_xyz_m, rpy_matrix([math.radians(float(v)) for v in tool_rpy_deg]))
    return ChainKinematics(chain, tool)
