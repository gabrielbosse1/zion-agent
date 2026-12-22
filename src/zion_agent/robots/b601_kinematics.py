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
    * ``solve_ik`` is damped least-squares (Levenberg) with joint-limit clamping, step
      clamping, adaptive damping and deterministic multi-start seeds — the same algorithm
      as ``MuJoCoEngine.solve_ik`` but with a numerical Jacobian computed from FK.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..mathutil import mat_to_quat, quat_error_rotvec, quat_normalize, quat_to_mat
from .base import ARM_JOINT_NAMES, READY_POSE_DEG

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


@dataclass
class IKResult:
    """Result of an inverse-kinematics solve (shared by simulation and hardware kinematics).

    Attributes:
        converged: True when the final residual is within the requested tolerances.
        joint_positions_deg: Canonical arm joint angles (gripper excluded).
        position_error_m: Final TCP position error in metres.
        rotation_error_rad: Final orientation error (angle of the residual rotation) in radians.
        iterations: Number of DLS iterations used for the winning seed.
        message: Human readable status.
    """

    converged: bool
    joint_positions_deg: dict[str, float]
    position_error_m: float
    rotation_error_rad: float
    iterations: int
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "converged": self.converged,
            "joint_positions_deg": {k: round(v, 3) for k, v in self.joint_positions_deg.items()},
            "position_error_m": round(self.position_error_m, 5),
            "rotation_error_rad": round(self.rotation_error_rad, 5),
            "iterations": self.iterations,
            "message": self.message,
        }


def _rpy_matrix(rpy: Sequence[float]) -> np.ndarray:
    """URDF-style fixed-axis RPY (x, y, z) rotation matrix: Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    r, p, y = [float(v) for v in rpy]
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def _axis_angle_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues rotation matrix for a unit axis and angle in radians."""
    x, y, z = axis
    c, s = math.cos(angle), math.sin(angle)
    C = 1.0 - c
    return np.array(
        [
            [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
        ]
    )


def _transform(pos: Sequence[float], rot: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = rot
    T[:3, 3] = [float(v) for v in pos]
    return T


class B601Kinematics:
    """Kinematics of the 6-DoF ReBot Arm B601-RS parsed from the vendored MJCF body chain.

    Args:
        xml_path: MJCF file containing the body tree (default ``rs_arm_light.xml``).
    """

    def __init__(self, xml_path: str | Path | None = None):
        self.xml_path = Path(xml_path) if xml_path else DEFAULT_ARM_XML
        self._chain: list[dict[str, Any]] = []  # links from base_link to the TCP body
        self._limits_deg: dict[str, tuple[float, float]] = {}
        self._parse(self.xml_path)
        if len(self._chain) != len(ARM_JOINT_NAMES):
            raise ValueError(f"Expected {len(ARM_JOINT_NAMES)} joints in {self.xml_path}, found {len(self._chain)}")
        self._lo = np.array([math.radians(self._limits_deg[j][0]) for j in ARM_JOINT_NAMES])
        self._hi = np.array([math.radians(self._limits_deg[j][1]) for j in ARM_JOINT_NAMES])

    # -- parsing ------------------------------------------------------------ #

    def _parse(self, path: Path) -> None:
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
            T_local = _transform(pos, quat_to_mat(quat))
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
        for j in ARM_JOINT_NAMES:
            T_local, axis, rng = joints_found[j]
            self._chain.append({"joint": j, "T_local": T_local, "axis": axis})
            self._limits_deg[j] = (math.degrees(float(rng[0])), math.degrees(float(rng[1])))
        self._T_tcp_local: np.ndarray = tcp_local.copy()

    # -- limits ------------------------------------------------------------- #

    def get_joint_limits_deg(self) -> dict[str, tuple[float, float]]:
        """Joint limits in canonical degrees (from the MJCF ranges)."""
        return dict(self._limits_deg)

    # -- forward kinematics -------------------------------------------------- #

    def forward_matrix(self, q_deg: Sequence[float] | dict[str, float]) -> np.ndarray:
        """Return the 4×4 TCP pose matrix in the base frame for arm joint angles ``q_deg``."""
        if isinstance(q_deg, dict):
            q = [float(q_deg.get(j, 0.0)) for j in ARM_JOINT_NAMES]
        else:
            q = [float(v) for v in q_deg]
        T = np.eye(4)
        for i, comp in enumerate(self._chain):
            T = T @ comp["T_local"]
            T = T @ _transform((0.0, 0.0, 0.0), _axis_angle_matrix(comp["axis"], math.radians(q[i])))
        return T @ self._T_tcp_local

    def forward(self, q_deg: Sequence[float] | dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(position_m, quaternion_wxyz)`` of the TCP for ``q_deg``."""
        T = self.forward_matrix(q_deg)
        return T[:3, 3].copy(), mat_to_quat(T[:3, :3])

    def forward_deg(self, q_deg: Sequence[float] | dict[str, float]) -> dict[str, float]:
        """TCP position as a plain dict ``{'x','y','z'}`` (small helper for tests/reports)."""
        pos, _ = self.forward(q_deg)
        return {"x": float(pos[0]), "y": float(pos[1]), "z": float(pos[2])}

    def jacobian(
        self, q_rad: np.ndarray, target_quat: np.ndarray | None = None, eps: float = 1e-6
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Numerical geometric Jacobian (6×6) by central differences.

        Returns:
            ``(J_position(3×6), J_rotation(3×6), position, quaternion)`` evaluated at ``q_rad``.
            The rotational part maps joint velocities to the world angular velocity of the TCP.
        """
        q_deg = [math.degrees(float(v)) for v in q_rad]
        T0 = self.forward_matrix(q_deg)
        p0 = T0[:3, 3]
        q0 = mat_to_quat(T0[:3, :3])
        Jp = np.zeros((3, 6))
        Jr = np.zeros((3, 6))
        for i in range(6):
            qp = list(q_deg)
            qp[i] += math.degrees(eps)
            qm = list(q_deg)
            qm[i] -= math.degrees(eps)
            Tp = self.forward_matrix(qp)
            Tm = self.forward_matrix(qm)
            Jp[:, i] = (Tp[:3, 3] - Tm[:3, 3]) / (2.0 * eps)
            qp_q = mat_to_quat(Tp[:3, :3])
            qm_q = mat_to_quat(Tm[:3, :3])
            # world angular velocity ω with q̇ = +1 for joint i: ω ≈ 2 * (q(θ+ε) - q(θ-ε)) / (2ε) in the tangent
            # Using rotation vectors relative to q0 keeps the sign consistent:
            Jr[:, i] = (quat_error_rotvec(qp_q, q0) - quat_error_rotvec(qm_q, q0)) / (2.0 * eps)
        return Jp, Jr, p0, q0

    # -- inverse kinematics -------------------------------------------------- #

    def solve_ik(
        self,
        target_position_m: Sequence[float] | np.ndarray,
        target_quaternion_wxyz: Sequence[float] | None = None,
        *,
        q_init_deg: dict[str, float] | Sequence[float] | None = None,
        max_iterations: int = 120,
        position_tolerance_m: float = 0.004,
        rotation_tolerance_rad: float = 0.04,
        damping: float = 0.05,
        orientation_weight: float = 0.5,
        max_step_rad: float = 0.25,
        try_ready_seed: bool = True,
        limits_deg: dict[str, tuple[float, float]] | None = None,
    ) -> IKResult:
        """Damped least-squares IK for the TCP pose.

        Args:
            target_position_m: Desired TCP position in metres (base frame).
            target_quaternion_wxyz: Desired orientation ``[w, x, y, z]`` or None (position only).
            q_init_deg: Optional seed (dict or 6-sequence in degrees).
            max_iterations: Iteration limit per seed.
            position_tolerance_m / rotation_tolerance_rad: Convergence tolerances.
            damping: DLS damping factor.
            orientation_weight: Weight of the orientation residual relative to position.
            max_step_rad: Per-iteration joint step clamp.
            try_ready_seed: Try the deterministic multi-start seeds when the first seed fails.
            limits_deg: Optional joint-limit override in canonical degrees (e.g. the physical
                adapter's conservative soft limits) instead of the MJCF ranges.

        Returns:
            :class:`IKResult` (never moves anything).  Raises ``ValueError`` for non-finite targets.
        """
        target_pos = np.asarray(target_position_m, dtype=float).reshape(3)
        if not np.all(np.isfinite(target_pos)):
            raise ValueError("IK target position must be finite")
        target_quat = quat_normalize(target_quaternion_wxyz) if target_quaternion_wxyz is not None else None
        lo, hi = self._limits_arrays(limits_deg)
        seeds: list[np.ndarray] = []
        if q_init_deg is not None:
            if isinstance(q_init_deg, dict):
                seeds.append(np.radians([float(q_init_deg.get(j, 0.0)) for j in ARM_JOINT_NAMES]))
            else:
                seeds.append(np.radians(np.asarray(q_init_deg, dtype=float).reshape(6)))
        else:
            seeds.append(np.zeros(6))
        if try_ready_seed:
            for sd in _IK_SEEDS_DEG:
                seeds.append(np.radians(np.array(sd, dtype=float)))
        best: IKResult | None = None
        best_cost = float("inf")
        for seed in seeds:
            res = self._ik_from_seed(
                target_pos,
                target_quat,
                np.clip(seed, lo, hi),
                max_iterations,
                position_tolerance_m,
                rotation_tolerance_rad,
                damping,
                orientation_weight,
                max_step_rad,
                lo,
                hi,
            )
            cost = res.position_error_m + 0.1 * res.rotation_error_rad
            if cost < best_cost:
                best, best_cost = res, cost
            if res.converged:
                return res
        assert best is not None
        return best

    def _limits_arrays(self, limits_deg: dict[str, tuple[float, float]] | None) -> tuple[np.ndarray, np.ndarray]:
        """Return (low, high) limit arrays in radians, optionally overridden per joint."""
        if not limits_deg:
            return self._lo, self._hi
        lo = np.array([math.radians(float(limits_deg.get(j, self._limits_deg[j])[0])) for j in ARM_JOINT_NAMES])
        hi = np.array([math.radians(float(limits_deg.get(j, self._limits_deg[j])[1])) for j in ARM_JOINT_NAMES])
        return lo, hi

    def _ik_from_seed(
        self,
        target_pos: np.ndarray,
        target_quat: np.ndarray | None,
        q: np.ndarray,
        max_iterations: int,
        pos_tol: float,
        rot_tol: float,
        damping: float,
        orientation_weight: float,
        max_step_rad: float,
        lo: np.ndarray | None = None,
        hi: np.ndarray | None = None,
    ) -> IKResult:
        lo = self._lo if lo is None else lo
        hi = self._hi if hi is None else hi
        best_q = q.copy()
        best_pos_err = float("inf")
        best_rot_err = float("inf")
        converged = False
        it = 0
        for it in range(1, max_iterations + 1):
            Jp, Jr, p, cur_q = self.jacobian(q, target_quat)
            e_pos = target_pos - p
            pos_err = float(np.linalg.norm(e_pos))
            rot_err = 0.0
            e_rot = np.zeros(3)
            if target_quat is not None:
                e_rot = quat_error_rotvec(target_quat, cur_q)
                rot_err = float(np.linalg.norm(e_rot))
            if pos_err + 0.1 * rot_err < best_pos_err + 0.1 * best_rot_err:
                best_pos_err, best_rot_err, best_q = pos_err, rot_err, q.copy()
            if pos_err <= pos_tol and (target_quat is None or rot_err <= rot_tol):
                converged = True
                best_q = q.copy()
                break
            if target_quat is None:
                J = Jp
                err = e_pos
                n = 3
            else:
                J = np.vstack([Jp, orientation_weight * Jr])
                err = np.concatenate([e_pos, orientation_weight * e_rot])
                n = 6
            lam = damping * (2.0 if pos_err > 0.1 else 1.0)
            A = J @ J.T + (lam * lam) * np.eye(n)
            try:
                dq = J.T @ np.linalg.solve(A, err)
            except np.linalg.LinAlgError:  # pragma: no cover
                dq = J.T @ np.linalg.lstsq(A, err, rcond=None)[0]
            m = float(np.max(np.abs(dq)))
            if m > max_step_rad:
                dq *= max_step_rad / m
            q = np.clip(q + dq, lo, hi)
        return IKResult(
            converged=converged,
            joint_positions_deg={j: math.degrees(float(best_q[i])) for i, j in enumerate(ARM_JOINT_NAMES)},
            position_error_m=best_pos_err,
            rotation_error_rad=best_rot_err,
            iterations=it,
            message="converged" if converged else "did not converge to tolerance",
        )

    # -- Cartesian path planning --------------------------------------------- #

    def plan_linear_path(
        self,
        start_position_m: Sequence[float],
        start_quaternion_wxyz: Sequence[float],
        target_position_m: Sequence[float],
        target_quaternion_wxyz: Sequence[float] | None = None,
        *,
        q_start_deg: Sequence[float] | dict[str, float] | None = None,
        max_step_m: float = 0.004,
        max_rot_step_rad: float = 0.05,
        max_waypoints: int = 80,
        position_tolerance_m: float = 0.002,
        rotation_tolerance_rad: float = 0.02,
        limits_deg: dict[str, tuple[float, float]] | None = None,
    ) -> dict[str, Any]:
        """Plan joint waypoints for a straight-line TCP move (position linear, orientation slerp).

        Args:
            start_position_m / start_quaternion_wxyz: Current TCP pose.
            target_position_m: Target TCP position.
            target_quaternion_wxyz: Target orientation; ``None`` keeps the start orientation.
            q_start_deg: Joint seed for the first waypoint (current joints recommended).
            max_step_m / max_rot_step_rad: Maximum TCP translation / rotation per waypoint.
            max_waypoints: Upper bound on waypoint count (steps are enlarged beyond it).
            position_tolerance_m / rotation_tolerance_rad: IK tolerances per waypoint.

        Returns:
            Dict ``{"ok", "waypoints_deg": [[6 floats]...], "count", "path_length_m",
            "failed_index", "position_error_m", "rotation_error_rad", "message"}``.
            No motion is performed.
        """
        from ..mathutil import quat_angle_between, quat_slerp

        p0 = np.asarray(start_position_m, dtype=float).reshape(3)
        p1 = np.asarray(target_position_m, dtype=float).reshape(3)
        q0 = quat_normalize(start_quaternion_wxyz)
        q1 = quat_normalize(target_quaternion_wxyz) if target_quaternion_wxyz is not None else q0.copy()
        dist = float(np.linalg.norm(p1 - p0))
        ang = quat_angle_between(q0, q1)
        n = max(1, int(math.ceil(dist / max(max_step_m, 1e-4))), int(math.ceil(ang / max(max_rot_step_rad, 1e-4))))
        n = min(max(n, 1), max(1, int(max_waypoints)))
        if q_start_deg is None:
            seed: list[float] = [0.0] * 6
        elif isinstance(q_start_deg, dict):
            seed = [float(q_start_deg.get(j, 0.0)) for j in ARM_JOINT_NAMES]
        else:
            seed = [float(v) for v in q_start_deg]
        waypoints: list[list[float]] = []
        prev_seed = list(seed)
        for k in range(1, n + 1):
            s = k / float(n)
            wp_pos = p0 + (p1 - p0) * s
            wp_quat = quat_slerp(q0, q1, s)
            ik = self.solve_ik(
                wp_pos,
                wp_quat,
                q_init_deg=prev_seed,
                max_iterations=100,
                position_tolerance_m=position_tolerance_m,
                rotation_tolerance_rad=rotation_tolerance_rad,
                try_ready_seed=(k == 1),
                limits_deg=limits_deg,
            )
            if not ik.converged:
                return {
                    "ok": False,
                    "waypoints_deg": waypoints,
                    "count": len(waypoints),
                    "path_length_m": dist,
                    "failed_index": k - 1,
                    "position_error_m": ik.position_error_m,
                    "rotation_error_rad": ik.rotation_error_rad,
                    "message": (
                        f"Waypoint {k}/{n} is not reachable (position error {ik.position_error_m * 100:.2f} cm, "
                        f"rotation error {math.degrees(ik.rotation_error_rad):.1f} deg); the robot did not move."
                    ),
                }
            prev_seed = [ik.joint_positions_deg[j] for j in ARM_JOINT_NAMES]
            waypoints.append(prev_seed)
        return {
            "ok": True,
            "waypoints_deg": waypoints,
            "count": len(waypoints),
            "path_length_m": dist,
            "failed_index": None,
            "position_error_m": 0.0,
            "rotation_error_rad": 0.0,
            "message": "path planned",
        }


_DEFAULT_KINEMATICS: B601Kinematics | None = None


def default_b601_kinematics() -> B601Kinematics:
    """Return a lazily created shared :class:`B601Kinematics` instance (read-only use)."""
    global _DEFAULT_KINEMATICS
    if _DEFAULT_KINEMATICS is None:
        _DEFAULT_KINEMATICS = B601Kinematics()
    return _DEFAULT_KINEMATICS
