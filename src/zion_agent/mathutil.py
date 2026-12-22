"""Small, dependency-light 3D math helpers (quaternions and rotation matrices).

Quaternions are always ``[w, x, y, z]`` (scalar first) to match MuJoCo and
the robot interface conventions.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def quat_normalize(q: Sequence[float]) -> np.ndarray:
    """Return a unit quaternion (falls back to identity for zero length)."""
    arr = np.asarray(q, dtype=float).reshape(4)
    n = float(np.linalg.norm(arr))
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    return arr / n


def quat_conj(q: Sequence[float]) -> np.ndarray:
    """Quaternion conjugate (inverse for unit quaternions)."""
    w, x, y, z = quat_normalize(q)
    return np.array([w, -x, -y, -z])


def quat_mul(a: Sequence[float], b: Sequence[float]) -> np.ndarray:
    """Hamilton product ``a * b`` (apply ``b`` first, then ``a``)."""
    aw, ax, ay, az = quat_normalize(a)
    bw, bx, by, bz = quat_normalize(b)
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ]
    )


def quat_to_mat(q: Sequence[float]) -> np.ndarray:
    """Rotation matrix (3x3) for quaternion ``q``."""
    w, x, y, z = quat_normalize(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def mat_to_quat(R: Sequence[Sequence[float]]) -> np.ndarray:
    """Quaternion ``[w, x, y, z]`` from a rotation matrix (Shepperd's method)."""
    m = np.asarray(R, dtype=float).reshape(3, 3)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    return quat_normalize([w, x, y, z])


def quat_rotate(q: Sequence[float], v: Sequence[float]) -> np.ndarray:
    """Rotate vector ``v`` by quaternion ``q``."""
    return quat_to_mat(q) @ np.asarray(v, dtype=float).reshape(3)


def quat_error_rotvec(q_target: Sequence[float], q_current: Sequence[float]) -> np.ndarray:
    """Rotation vector (axis * angle, radians, world frame) taking current to target."""
    qe = quat_mul(q_target, quat_conj(q_current))
    if qe[0] < 0:
        qe = -qe
    v = qe[1:]
    vn = float(np.linalg.norm(v))
    if vn < 1e-12:
        return np.zeros(3)
    angle = 2.0 * math.atan2(vn, float(qe[0]))
    return v / vn * angle


def quat_angle_between(a: Sequence[float], b: Sequence[float]) -> float:
    """Smallest rotation angle in radians between two orientations."""
    return float(np.linalg.norm(quat_error_rotvec(a, b)))


def quat_slerp(q0: Sequence[float], q1: Sequence[float], t: float) -> np.ndarray:
    """Spherical linear interpolation between two unit quaternions (shortest arc)."""
    a = quat_normalize(q0)
    b = quat_normalize(q1)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    if dot > 0.9995:
        return quat_normalize(a + (b - a) * float(t))
    theta0 = math.acos(min(1.0, max(-1.0, dot)))
    sin0 = math.sin(theta0)
    s0 = math.sin((1.0 - t) * theta0) / sin0
    s1 = math.sin(t * theta0) / sin0
    return quat_normalize(a * s0 + b * s1)


def euler_rpy_to_quat(roll_rad: float, pitch_rad: float, yaw_rad: float) -> np.ndarray:
    """Quaternion ``[w,x,y,z]`` for intrinsic XYZ (roll, pitch, yaw) angles in radians.

    Rotation matrix ``R = Rz(yaw) @ Ry(pitch) @ Rx(roll)`` (same convention as
    :func:`zion_agent.robots.base.quat_to_euler`).
    """
    cr, sr = math.cos(roll_rad / 2.0), math.sin(roll_rad / 2.0)
    cp, sp = math.cos(pitch_rad / 2.0), math.sin(pitch_rad / 2.0)
    cy, sy = math.cos(yaw_rad / 2.0), math.sin(yaw_rad / 2.0)
    return quat_normalize(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ]
    )


def approach_direction(pitch_from_up_deg: float, yaw_deg: float = 0.0) -> np.ndarray:
    """Unit vector the gripper points along, from the harness grasp-angle convention.

    ``pitch_from_up_deg`` is measured from **straight up (+Z)** in the vertical plane
    selected by ``yaw_deg``:

    * ``0``   = pointing straight **up** (approach axis = +Z)
    * ``90``  = **horizontal**, parallel to the table (yaw 0 → +X, 90 → +Y, 180 → −X, −90 → −Y)
    * ``135`` = 45° **below horizontal** (pointing down toward the table at 45°; yaw 0 → +X/down)
    * ``180`` = straight **down** into the table (approach axis = −Z)

    Vector = ``(sin(pitch)·cos(yaw), sin(pitch)·sin(yaw), cos(pitch))``.
    """
    p = math.radians(float(pitch_from_up_deg))
    y = math.radians(float(yaw_deg))
    return np.array([math.sin(p) * math.cos(y), math.sin(p) * math.sin(y), math.cos(p)])


def approach_angles_from_direction(direction: Sequence[float]) -> tuple[float, float]:
    """Inverse of :func:`approach_direction`: ``(pitch_from_up_deg, yaw_deg)`` for a direction vector.

    Raises ``ValueError`` for a zero or non-finite vector.
    """
    v = np.asarray(direction, dtype=float).reshape(3)
    if not np.all(np.isfinite(v)):
        raise ValueError("approach_direction must be finite")
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        raise ValueError("approach_direction must be a non-zero vector")
    v = v / n
    pitch = math.degrees(math.acos(max(-1.0, min(1.0, float(v[2])))))
    yaw = math.degrees(math.atan2(float(v[1]), float(v[0]))) if abs(v[0]) + abs(v[1]) > 1e-9 else 0.0
    return pitch, yaw


def approach_quat(pitch_from_up_deg: float = 90.0, yaw_deg: float = 0.0, roll_deg: float = 0.0) -> np.ndarray:
    """TCP orientation quaternion for a gripper approach direction (grasp-angle convention).

    The gripper's approach axis is +X of the TCP frame, its two fingers open along ±Y of the
    TCP frame, and +Z is the palm normal.  The rotation is
    ``Rz(yaw) · Ry(pitch_from_up − 90°) · Rx(roll)`` so that:

    * the approach axis equals :func:`approach_direction` (pitch from up, see there),
    * the fingers stay horizontal (opening symmetrically left/right of the lean direction)
      when ``roll_deg = 0``,
    * ``roll_deg`` spins the gripper about its own approach axis (positive = right-hand rule
      around the approach direction).

    Examples: ``pitch=180`` is the vertical top-down grasp (approach = −Z); ``pitch=135,
    yaw=0`` approaches from above at 45° toward +X; ``pitch=90, yaw=0`` points forward
    horizontally; ``pitch=0`` points straight up.
    """
    q_yaw = np.array([math.cos(math.radians(yaw_deg) / 2.0), 0.0, 0.0, math.sin(math.radians(yaw_deg) / 2.0)])
    tilt = math.radians(float(pitch_from_up_deg) - 90.0)
    q_tilt = np.array([math.cos(tilt / 2.0), 0.0, math.sin(tilt / 2.0), 0.0])
    q_roll = np.array([math.cos(math.radians(roll_deg) / 2.0), math.sin(math.radians(roll_deg) / 2.0), 0.0, 0.0])
    return quat_normalize(quat_mul(quat_mul(q_yaw, q_tilt), q_roll))


def downward_approach_quat(tilt_deg: float = 0.0) -> np.ndarray:
    """TCP orientation whose gripper approach axis points mostly down.

    ``tilt_deg = 0`` is exactly vertical (approach = −Z); larger values lean the approach
    toward +X (``tilt_deg = 45`` → 45° below horizontal).  Equivalent to
    ``approach_quat(180 − tilt_deg, yaw=0)``.
    """
    return approach_quat(180.0 - float(tilt_deg), 0.0, 0.0)


def look_at_quat(eye: Sequence[float], target: Sequence[float], up: Sequence[float] = (0.0, 0.0, 1.0)) -> np.ndarray:
    """Quaternion for a camera-style frame at ``eye`` looking at ``target`` (OpenGL axes: -Z forward)."""
    eye_v = np.asarray(eye, dtype=float)
    f = np.asarray(target, dtype=float) - eye_v
    fn = np.linalg.norm(f)
    if fn < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    f = f / fn
    up_v = np.asarray(up, dtype=float)
    r = np.cross(f, up_v)
    rn = np.linalg.norm(r)
    if rn < 1e-12:
        r = np.array([1.0, 0.0, 0.0])
    else:
        r = r / rn
    u = np.cross(r, f)
    # Columns are camera axes in world: +X right, +Y up, +Z backward (camera looks along -Z).
    R = np.column_stack([r, u, -f])
    return mat_to_quat(R)
