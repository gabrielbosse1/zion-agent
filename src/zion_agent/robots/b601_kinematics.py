"""Pure-NumPy forward/inverse kinematics of the ReBot Arm B601-RS (no MuJoCo needed).

The kinematic chain is parsed directly from the vendored MuJoCo description
(``sim/assets/rebot_rs/mjcf/rs_arm_light.xml``): body offsets/orientations, hinge joints
``joint1..joint6`` and the fixed ``gripper_end`` body whose frame is the TCP site used by
the simulation.  No meshes, physics or rendering are loaded, so this module costs only a
few MiB and runs on any platform — it is used by the physical CAN adapter for TCP pose
reporting, end-effector IK, Cartesian moves and linear Cartesian paths, and by tests to
cross-check the MuJoCo Jacobian IK.

Conventions (identical to the simulation):
    * joints in canonical order ``shoulder_pan, shoulder_lift, elbow_flex, wrist_flex,
      wrist_yaw, wrist_roll`` in degrees (raw/URDF frame);
    * TCP pose: position in metres in the base frame and quaternion ``[w, x, y, z]``;
    * the solver itself is :class:`~zion_agent.robots.kinematics.ChainKinematics`, shared with
      every arm read from a URDF; this module only reads the vendored model.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from ..mathutil import quat_to_mat
from .base import ARM_JOINT_NAMES, READY_POSE_DEG
from .kinematics import ChainJoint, ChainKinematics, IKResult, transform

__all__ = ["B601Kinematics", "IKResult", "default_b601_kinematics"]

DEFAULT_ARM_XML = Path(__file__).resolve().parents[1] / "sim" / "assets" / "rebot_rs" / "mjcf" / "rs_arm_light.xml"

# MJCF joint name -> canonical joint name (arm only).
_MJCF_TO_CANONICAL = {f"joint{i + 1}": name for i, name in enumerate(ARM_JOINT_NAMES)}

# Deterministic multi-start seeds (degrees), identical to the MuJoCo engine's list.
_IK_SEEDS_DEG: list[list[float]] = [
    [READY_POSE_DEG[j] for j in ARM_JOINT_NAMES],
    [30.0, 60.0, 90.0, -30.0, 0.0, 0.0],
    [0.0, 90.0, 90.0, -90.0, 0.0, 0.0],
    [0.0, 100.0, 110.0, -80.0, 0.0, 0.0],
    [0.0, 75.0, 95.0, -70.0, 0.0, 0.0],
    [0.0, 110.0, 120.0, -90.0, 0.0, 0.0],
    [0.0, 60.0, 100.0, -60.0, 0.0, 0.0],
    [0.0, 100.0, 130.0, -70.0, 0.0, 0.0],
    [0.0, 130.0, 140.0, -80.0, 0.0, 0.0],
]


class B601Kinematics(ChainKinematics):
    """Kinematics of the 6-DoF ReBot Arm B601-RS parsed from the vendored MJCF body chain.

    Args:
        xml_path: MJCF file containing the body tree (default ``rs_arm_light.xml``).
    """

    def __init__(self, xml_path: str | Path | None = None):
        self.xml_path = Path(xml_path) if xml_path else DEFAULT_ARM_XML
        joints, tool = self._parse(self.xml_path)
        super().__init__(joints, tool, seeds=_IK_SEEDS_DEG)

    @staticmethod
    def _parse(path: Path) -> tuple[list[ChainJoint], np.ndarray]:
        root = ET.parse(str(path)).getroot()
        world = root.find("worldbody")
        if world is None:
            raise ValueError("MJCF has no <worldbody>")
        # Locate the base body and follow the unique path that contains joint1..joint6 and the TCP body.
        base = None
        for body in world.findall("body"):
            if body.get("name") == "base_link":
                base = body
                break
        if base is None:
            raise ValueError("MJCF has no base_link body")

        joints_found: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        tcp_local: np.ndarray | None = None

        def walk(body: ET.Element) -> bool:
            """Record the local transform of each body on the path base_link → gripper_end."""
            nonlocal tcp_local
            name = body.get("name", "")
            pos = [float(v) for v in (body.get("pos") or "0 0 0").split()]
            quat = [float(v) for v in (body.get("quat") or "1 0 0 0").split()]
            T_local = transform(pos, quat_to_mat(quat))
            joint_el = body.find("joint")
            if joint_el is not None:
                jname = joint_el.get("name", "")
                if jname in _MJCF_TO_CANONICAL:
                    axis = np.array([float(v) for v in (joint_el.get("axis") or "0 0 1").split()], dtype=float)
                    axis = axis / (np.linalg.norm(axis) or 1.0)
                    rng = [float(v) for v in (joint_el.get("range") or "-3.14159 3.14159").split()]
                    joints_found[_MJCF_TO_CANONICAL[jname]] = (T_local.copy(), axis, np.array(rng))
            if name == "gripper_end":
                tcp_local = T_local.copy()
                return True
            for child in body.findall("body"):
                if walk(child):
                    return True
            return False

        res = walk(base)
        if not res or tcp_local is None or len(joints_found) != len(ARM_JOINT_NAMES):
            raise ValueError("Could not find the arm chain base_link → gripper_end in the MJCF")
        chain = []
        for j in ARM_JOINT_NAMES:
            T_local, axis, rng = joints_found[j]
            chain.append(ChainJoint(j, T_local, axis, (math.degrees(float(rng[0])), math.degrees(float(rng[1])))))
        return chain, tcp_local.copy()


_DEFAULT_KINEMATICS: B601Kinematics | None = None


def default_b601_kinematics() -> B601Kinematics:
    """Return a lazily created shared :class:`B601Kinematics` instance (read-only use)."""
    global _DEFAULT_KINEMATICS
    if _DEFAULT_KINEMATICS is None:
        _DEFAULT_KINEMATICS = B601Kinematics()
    return _DEFAULT_KINEMATICS
