"""Where the URDF of each LeRobot robot comes from, and how its joints relate to LeRobot's.

Files are downloaded on first use from a pinned commit, checked against a SHA-256 and cached. Only the
URDF itself is fetched: kinematics needs no meshes. A robot without an entry works in joint space, and
gets IK once its owner points the robot profile at a URDF file.

``confirmed`` records whether the joint names, signs and zeros are documented to match LeRobot's:

* True: LeRobot or the robot's maker uses this file with these joint values.
* False: the geometry is right, but nobody states how its zeros and signs relate to a LeRobot
  calibration. Cartesian motion on the real robot stays locked until a person confirms the match.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import requests

from .kinematics import ChainKinematics, transform
from .urdf import MAX_URDF_BYTES, JointMap, UrdfError, build_kinematics, load_urdf

_HUB = "https://huggingface.co/datasets/lerobot/robot-urdfs/resolve/9c54fe5407f1998765b05ec510535a2cd94f4996/"
_ROBOTIS = (
    "https://raw.githubusercontent.com/ROBOTIS-GIT/open_manipulator/"
    "9d66eee9d563c30df8776dff8681d80279d877e1/open_manipulator_description/urdf/"
)
_MANISKILL = (
    "https://raw.githubusercontent.com/haosulab/ManiSkill/"
    "62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/mani_skill/assets/robots/"
)
VENDORED_B601 = Path(__file__).resolve().parents[1] / "sim" / "assets" / "rebot_rs" / "urdf" / "ReBot_Arm_RS.urdf"

# Tool frames in the catalogue point along +Z; the harness wants the approach on +X and the jaws on Y.
_Z_TOOL_JAWS_X = (-90.0, -90.0, 0.0)
_Z_TOOL_JAWS_Y = (0.0, -90.0, 0.0)


@dataclass(frozen=True)
class UrdfSource:
    """A pinned URDF file."""

    url: str
    sha256: str
    license: str


@dataclass(frozen=True)
class ArmModel:
    """The chain of one arm inside a URDF."""

    source: UrdfSource
    tip: str
    joints: tuple[JointMap, ...]
    base: str = ""
    tool_xyz_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    tool_rpy_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    base_rpy_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    confirmed: bool = False
    note: str = ""


_SO101 = UrdfSource(
    _HUB + "so101/so101_new_calib.urdf",
    "3a65d2d35e68a8d2f0c2cc176d19b884506543c93ba72980145b80abe276022c",
    "Apache-2.0",
)
_OPENARM = UrdfSource(
    _HUB + "openarm/openarm_bimanual.urdf",
    "9ce52e175b2781888e334c40ef6721ca6c4c6cfe8992e7d2e44b9ca16cbb71c5",
    "Apache-2.0",
)
_YAM = UrdfSource(
    _HUB + "yam/v1/linear_4310.urdf", "c12e52566a0b8507a7891f17ab51deea7f89e3ab81512934f3b2c494284dc7c8", "MIT"
)
_METAL = UrdfSource(
    _HUB + "metal/v1/metal_with_gripper.urdf",
    "e72b253bf3cf509191300ea0f1a6d1f1a639f83a83686cb80ccf7247541912fd",
    "Apache-2.0",
)
_OMX = UrdfSource(
    _ROBOTIS + "omx_f/omx_f.urdf", "d06720f50c71b380daa91f6cf52ae089725bc588617e5f42ed2433b6e665b809", "Apache-2.0"
)
_KOCH = UrdfSource(
    _MANISKILL + "koch/follower_arm_v1.1.urdf",
    "b84b226e06b87b31a7ba03469d5258542dae83786cd696a40311ecbc77f61606",
    "Apache-2.0",
)

_FIVE = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")


def _numbered(robot: str, urdf: str, count: int) -> tuple[JointMap, ...]:
    return tuple(JointMap(robot.format(i), urdf.format(i)) for i in range(1, count + 1))


_SO_ARM = ArmModel(
    _SO101,
    "gripper_frame_link",
    tuple(JointMap(j, j) for j in _FIVE),
    tool_rpy_deg=_Z_TOOL_JAWS_X,
    confirmed=True,
    note="LeRobot uses this file for both the SO-100 and the SO-101 with its middle-of-range calibration.",
)


def _openarm(side: str) -> ArmModel:
    return ArmModel(
        _OPENARM,
        f"openarm_{side}_hand_tcp",
        _numbered("joint_{}", f"openarm_{side}_joint{{}}", 7),
        tool_rpy_deg=_Z_TOOL_JAWS_Y,
        confirmed=True,
        note="Positions are measured from the shared body, so both arms use one frame.",
    )


# LeRobot robot type -> arm. A two-arm robot is listed once per side as "<type>/<side>".
ARM_MODELS: dict[str, ArmModel] = {
    "so100_follower": _SO_ARM,
    "so101_follower": _SO_ARM,
    "openarm_follower/left": _openarm("left"),
    "openarm_follower/right": _openarm("right"),
    "yam_follower": ArmModel(
        _YAM,
        "gripper",
        _numbered("joint_{}", "joint{}", 6),
        tool_xyz_m=(0.0, 0.0, 0.0546),
        tool_rpy_deg=_Z_TOOL_JAWS_X,
        confirmed=True,
        note="The tool point is between the finger mounts, the last frame the model defines.",
    ),
    "metal_follower": ArmModel(
        _METAL,
        "Link6",
        _numbered("joint_{}", "JOINT{}", 6),
        note="The model has no gripper frame. Set the tool offset under Advanced to your gripper before using IK.",
    ),
    "omx_follower": ArmModel(
        _OMX, "end_effector_link", tuple(JointMap(j, f"joint{i}") for i, j in enumerate(_FIVE, start=1))
    ),
    "koch_follower": ArmModel(
        _KOCH,
        "gripper_tcp",
        tuple(JointMap(j, f"joint_{i}") for i, j in enumerate(_FIVE, start=1)),
        tool_rpy_deg=_Z_TOOL_JAWS_X,
        base_rpy_deg=(0.0, 0.0, 90.0),
    ),
}
for _side in ("left", "right"):
    ARM_MODELS[f"bi_so_follower/{_side}"] = _SO_ARM
    ARM_MODELS[f"bi_openarm_follower/{_side}"] = _openarm(_side)
    ARM_MODELS[f"bi_yam_follower/{_side}"] = ARM_MODELS["yam_follower"]
    ARM_MODELS[f"bi_metal_follower/{_side}"] = ARM_MODELS["metal_follower"]


def arm_model(robot_type: str, side: str = "") -> ArmModel | None:
    """Catalogue entry of a LeRobot robot type, or None when it needs a file from the user."""
    return ARM_MODELS.get(f"{robot_type}/{side}" if side else robot_type)


def fetch_urdf(source: UrdfSource, cache_dir: str | Path, *, timeout_s: float = 30.0) -> Path:
    """Return the cached file, downloading and checking it the first time.

    Raises:
        UrdfError: ``download_failed`` or ``checksum_mismatch``. A bad file is never kept.
    """
    target = Path(cache_dir) / f"{source.sha256[:16]}.urdf"
    if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == source.sha256:
        return target
    try:
        response = requests.get(source.url, timeout=timeout_s)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise UrdfError(
            "download_failed",
            f"Could not download the robot model ({exc.__class__.__name__}). Connect to the internet once, "
            "or choose a URDF file in the robot's settings.",
        ) from exc
    data = response.content
    if len(data) > MAX_URDF_BYTES or hashlib.sha256(data).hexdigest() != source.sha256:
        raise UrdfError("checksum_mismatch", "The downloaded robot model is not the expected file; it was discarded.")
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=target.parent, suffix=".part")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return target


def load_arm(
    model: ArmModel, cache_dir: str | Path, *, tool_offset_m: Sequence[float] = (0.0, 0.0, 0.0)
) -> ChainKinematics:
    """Solver of a catalogue arm, in LeRobot's joint names and degrees.

    ``tool_offset_m`` moves the tool point, along the tool frame (+X forward, +Y between the jaws).
    """
    chain = build_kinematics(
        load_urdf(fetch_urdf(model.source, cache_dir)),
        base=model.base,
        tip=model.tip,
        joints=model.joints,
        tool_xyz_m=model.tool_xyz_m,
        tool_rpy_deg=model.tool_rpy_deg,
        base_rpy_deg=model.base_rpy_deg,
    )
    chain.tool = chain.tool @ transform(tool_offset_m, np.eye(3))
    return chain
