"""Forward and inverse kinematics of any serial arm, in NumPy.

:class:`ChainKinematics` needs only the list of joints between the base and the tool, so the same
solver serves the vendored B601 model (``b601_kinematics.py``) and every arm read from a URDF
(``urdf.py``). No meshes, physics or rendering are loaded.

Conventions:
    * joint values are degrees for revolute joints and millimetres for prismatic ones;
    * poses are metres in the base frame and quaternions ``[w, x, y, z]``;
    * the tool frame's +X is the approach axis, as everywhere in the harness.

An arm with fewer than six joints cannot reach a freely chosen orientation. A SO-101 aims at a
point by turning its base, so the direction it leans in follows from the position. For such arms
``free_yaw`` leaves the rotation about the base's vertical axis out of the problem: position,
approach pitch and roll are still solved and checked, and the result says which yaw came out.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from ..mathutil import mat_to_quat, quat_angle_between, quat_error_rotvec, quat_normalize, quat_slerp, quat_to_mat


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
        yaw_offset_deg: Rotation about the base vertical between the requested and the reached
            orientation. Only arms that cannot choose their yaw report a value.
    """

    converged: bool
    joint_positions_deg: dict[str, float]
    position_error_m: float
    rotation_error_rad: float
    iterations: int
    message: str = ""
    yaw_offset_deg: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        out = {
            "converged": self.converged,
            "joint_positions_deg": {k: round(v, 3) for k, v in self.joint_positions_deg.items()},
            "position_error_m": round(self.position_error_m, 5),
            "rotation_error_rad": round(self.rotation_error_rad, 5),
            "iterations": self.iterations,
            "message": self.message,
        }
        if self.yaw_offset_deg:
            out["yaw_offset_deg"] = round(self.yaw_offset_deg, 2)
        return out


def rpy_matrix(rpy: Sequence[float]) -> np.ndarray:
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


def axis_angle_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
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


def transform(pos: Sequence[float], rot: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = rot
    T[:3, 3] = [float(v) for v in pos]
    return T


@dataclass
class ChainJoint:
    """One moving joint: its fixed offset from the previous joint, then motion along ``axis``.

    ``limits`` are degrees, or millimetres for a prismatic joint.
    """

    name: str
    offset: np.ndarray
    axis: np.ndarray
    limits: tuple[float, float]
    prismatic: bool = False

    def motion(self, q: float) -> np.ndarray:
        """Transform produced by moving the joint to ``q`` (radians or metres)."""
        if self.prismatic:
            return transform(self.axis * q, np.eye(3))
        return transform((0.0, 0.0, 0.0), axis_angle_matrix(self.axis, q))


def _nearest_yaw(target: np.ndarray, current: np.ndarray) -> float:
    """Angle about base Z that brings the ``target`` rotation closest to ``current``."""
    m = current @ target.T
    return math.atan2(m[1, 0] - m[0, 1], m[0, 0] + m[1, 1])


class ChainKinematics:
    """Kinematics of a serial chain from the robot base to its tool.

    Args:
        joints: Moving joints from base to tool.
        tool: Fixed transform from the last joint to the tool frame.
        seeds: Extra IK starting points in degrees, tried when the first one fails.
        free_yaw: Leave yaw about the base vertical free. Defaults to True below six joints.
    """

    def __init__(
        self,
        joints: Sequence[ChainJoint],
        tool: np.ndarray,
        *,
        seeds: Sequence[Sequence[float]] = (),
        free_yaw: bool | None = None,
    ):
        if not joints:
            raise ValueError("The kinematic chain has no moving joints")
        self.joints = list(joints)
        self.joint_names = tuple(j.name for j in self.joints)
        self.tool = np.asarray(tool, dtype=float)
        self.seeds = [list(s) for s in seeds] or self._default_seeds()
        self.free_yaw = len(self.joints) < 6 if free_yaw is None else free_yaw
        self._scale = np.array([1e-3 if j.prismatic else math.pi / 180.0 for j in self.joints])
        self._lo, self._hi = self._limits_arrays(None)

    def _default_seeds(self) -> list[list[float]]:
        """Deterministic starting points spread through the joint ranges."""
        mid = np.array([sum(j.limits) / 2.0 for j in self.joints])
        half = np.array([(j.limits[1] - j.limits[0]) / 2.0 for j in self.joints])
        n = len(self.joints)
        patterns = [np.zeros(n)]
        for k in range(1, 9):
            # A low-discrepancy sequence covers the space evenly without a random generator.
            patterns.append(np.array([2.0 * ((k * (i + 1) * 0.6180339887498949) % 1.0) - 1.0 for i in range(n)]) * 0.6)
        return [list(mid + half * p) for p in patterns]

    # -- values ------------------------------------------------------------- #

    def _values(self, q: Sequence[float] | Mapping[str, float]) -> np.ndarray:
        """Joint values in chain order as radians or metres."""
        if isinstance(q, Mapping):
            q = [float(q.get(name, 0.0)) for name in self.joint_names]
        arr = np.asarray(q, dtype=float)
        if arr.shape != (len(self.joints),):
            raise ValueError(f"Expected {len(self.joints)} joint values, got {arr.size}")
        return arr * self._scale

    def get_joint_limits_deg(self) -> dict[str, tuple[float, float]]:
        """Joint limits of the model, in degrees (millimetres for prismatic joints)."""
        return {j.name: j.limits for j in self.joints}

    def _limits_arrays(self, limits_deg: Mapping[str, tuple[float, float]] | None) -> tuple[np.ndarray, np.ndarray]:
        pairs = [(limits_deg or {}).get(j.name, j.limits) for j in self.joints]
        return (
            np.array([float(p[0]) for p in pairs]) * self._scale,
            np.array([float(p[1]) for p in pairs]) * self._scale,
        )

    # -- forward ------------------------------------------------------------ #

    def _frames(self, q: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
        """Frame of each joint before it moves, and the tool frame."""
        frames, t = [], np.eye(4)
        for joint, value in zip(self.joints, q):
            t = t @ joint.offset
            frames.append(t)
            t = t @ joint.motion(float(value))
        return frames, t @ self.tool

    def forward_matrix(self, q_deg: Sequence[float] | Mapping[str, float]) -> np.ndarray:
        """4x4 pose of the tool in the base frame."""
        return self._frames(self._values(q_deg))[1]

    def forward(self, q_deg: Sequence[float] | Mapping[str, float]) -> tuple[np.ndarray, np.ndarray]:
        """``(position_m, quaternion_wxyz)`` of the tool."""
        t = self.forward_matrix(q_deg)
        return t[:3, 3].copy(), mat_to_quat(t[:3, :3])

    def forward_deg(self, q_deg: Sequence[float] | Mapping[str, float]) -> dict[str, float]:
        """Tool position as ``{'x','y','z'}``."""
        pos, _ = self.forward(q_deg)
        return {"x": float(pos[0]), "y": float(pos[1]), "z": float(pos[2])}

    def jacobian(self, q_rad: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """``(J_position, J_rotation, position, quaternion)`` at ``q_rad`` (radians or metres).

        The rotational part maps joint speeds to the tool's angular velocity in the base frame.
        """
        frames, t = self._frames(np.asarray(q_rad, dtype=float))
        p = t[:3, 3]
        jp, jr = np.zeros((3, len(self.joints))), np.zeros((3, len(self.joints)))
        for i, (joint, frame) in enumerate(zip(self.joints, frames)):
            axis = frame[:3, :3] @ joint.axis
            if joint.prismatic:
                jp[:, i] = axis
            else:
                jp[:, i] = np.cross(axis, p - frame[:3, 3])
                jr[:, i] = axis
        return jp, jr, p, mat_to_quat(t[:3, :3])

    # -- inverse ------------------------------------------------------------ #

    def solve_ik(
        self,
        target_position_m: Sequence[float] | np.ndarray,
        target_quaternion_wxyz: Sequence[float] | np.ndarray | None = None,
        *,
        q_init_deg: Mapping[str, float] | Sequence[float] | None = None,
        max_iterations: int = 120,
        position_tolerance_m: float = 0.004,
        rotation_tolerance_rad: float = 0.04,
        damping: float = 0.05,
        orientation_weight: float = 0.5,
        max_step_rad: float = 0.25,
        try_ready_seed: bool = True,
        limits_deg: Mapping[str, tuple[float, float]] | None = None,
    ) -> IKResult:
        """Damped least-squares IK. Never moves anything.

        Args:
            target_position_m: Tool position in metres (base frame).
            target_quaternion_wxyz: Tool orientation, or None to solve position only.
            q_init_deg: First starting point; the zero pose when omitted.
            max_iterations: Limit for each starting point.
            position_tolerance_m / rotation_tolerance_rad: What counts as converged.
            damping: Damping factor.
            orientation_weight: Weight of orientation relative to position.
            max_step_rad: Largest joint step of one iteration.
            try_ready_seed: Try the other starting points when the first fails.
            limits_deg: Tighter joint limits, such as an adapter's soft limits.

        Raises:
            ValueError: The target is not finite.
        """
        target_pos = np.asarray(target_position_m, dtype=float).reshape(3)
        if not np.all(np.isfinite(target_pos)):
            raise ValueError("IK target position must be finite")
        target_quat = quat_normalize(target_quaternion_wxyz) if target_quaternion_wxyz is not None else None
        lo, hi = self._limits_arrays(limits_deg)
        starts = [self._values(q_init_deg) if q_init_deg is not None else np.zeros(len(self.joints))]
        if try_ready_seed:
            starts += [self._values(s) for s in self.seeds]
        options = (
            max_iterations,
            position_tolerance_m,
            rotation_tolerance_rad,
            damping,
            orientation_weight,
            max_step_rad,
        )
        best: IKResult | None = None
        for start in starts:
            res = self._ik_from_seed(target_pos, target_quat, np.clip(start, lo, hi), lo, hi, *options)
            if res.converged:
                return res
            if best is None or _cost(res) < _cost(best):
                best = res
        assert best is not None
        return best

    def _ik_from_seed(
        self,
        target_pos: np.ndarray,
        target_quat: np.ndarray | None,
        q: np.ndarray,
        lo: np.ndarray,
        hi: np.ndarray,
        max_iterations: int,
        pos_tol: float,
        rot_tol: float,
        damping: float,
        orientation_weight: float,
        max_step_rad: float,
    ) -> IKResult:
        target_rot = quat_to_mat(target_quat) if target_quat is not None else None
        best_q, best_pos, best_rot, best_yaw = q.copy(), float("inf"), float("inf"), 0.0
        converged, it = False, 0
        for it in range(1, max_iterations + 1):
            jp, jr, p, cur_quat = self.jacobian(q)
            e_pos = target_pos - p
            pos_err, rot_err, yaw = float(np.linalg.norm(e_pos)), 0.0, 0.0
            j, err = jp, e_pos
            if target_rot is not None and target_quat is not None:
                goal = target_quat
                if self.free_yaw:
                    yaw = _nearest_yaw(target_rot, quat_to_mat(cur_quat))
                    goal = mat_to_quat(axis_angle_matrix(np.array([0.0, 0.0, 1.0]), yaw) @ target_rot)
                e_rot = quat_error_rotvec(goal, cur_quat)
                rot_err = float(np.linalg.norm(e_rot))
                # With a free yaw only the two tilt components are constraints.
                rows = slice(0, 2) if self.free_yaw else slice(0, 3)
                j = np.vstack([jp, orientation_weight * jr[rows]])
                err = np.concatenate([e_pos, orientation_weight * e_rot[rows]])
            if pos_err + 0.1 * rot_err < best_pos + 0.1 * best_rot:
                best_q, best_pos, best_rot, best_yaw = q.copy(), pos_err, rot_err, yaw
            if pos_err <= pos_tol and rot_err <= rot_tol:
                converged = True
                best_q, best_pos, best_rot, best_yaw = q.copy(), pos_err, rot_err, yaw
                break
            lam = damping * (2.0 if pos_err > 0.1 else 1.0)
            dq = j.T @ np.linalg.solve(j @ j.T + (lam * lam) * np.eye(len(err)), err)
            step = float(np.max(np.abs(dq)))
            if step > max_step_rad:
                dq *= max_step_rad / step
            q = np.clip(q + dq, lo, hi)
        return IKResult(
            converged=converged,
            joint_positions_deg={n: float(v) for n, v in zip(self.joint_names, best_q / self._scale)},
            position_error_m=best_pos,
            rotation_error_rad=best_rot,
            iterations=it,
            message="converged" if converged else "did not converge to tolerance",
            yaw_offset_deg=math.degrees(best_yaw),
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
            Dict ``{"ok", "waypoints_deg": [[one float per joint]...], "count", "path_length_m",
            "failed_index", "position_error_m", "rotation_error_rad", "message"}``.
            No motion is performed.
        """
        p0 = np.asarray(start_position_m, dtype=float).reshape(3)
        p1 = np.asarray(target_position_m, dtype=float).reshape(3)
        q0 = quat_normalize(start_quaternion_wxyz)
        q1 = quat_normalize(target_quaternion_wxyz) if target_quaternion_wxyz is not None else q0.copy()
        dist = float(np.linalg.norm(p1 - p0))
        ang = quat_angle_between(q0, q1)
        n = max(1, int(math.ceil(dist / max(max_step_m, 1e-4))), int(math.ceil(ang / max(max_rot_step_rad, 1e-4))))
        n = min(max(n, 1), max(1, int(max_waypoints)))
        if q_start_deg is None:
            seed: list[float] = [0.0] * len(self.joint_names)
        elif isinstance(q_start_deg, dict):
            seed = [float(q_start_deg.get(j, 0.0)) for j in self.joint_names]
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
            prev_seed = [ik.joint_positions_deg[j] for j in self.joint_names]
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


def _cost(res: IKResult) -> float:
    return res.position_error_m + 0.1 * res.rotation_error_rad
