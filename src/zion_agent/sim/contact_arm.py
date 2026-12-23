"""The simulated arm as seen by the contact skills of :mod:`zion_agent.robots.contact_skills`."""

from __future__ import annotations

import math
import threading
import time
from typing import TYPE_CHECKING

import mujoco
import numpy as np

from ..mathutil import mat_to_quat, quat_error_rotvec
from ..robots.contact_skills import Reading

if TYPE_CHECKING:
    from .engine import MuJoCoEngine

TICK_S = 0.01
_ROTATION_WEIGHT = 0.3  # metres per radian: one degree counts as much as 5 mm
_DAMPING = 0.01


class SimContactArm:
    """Turns TCP targets into joint targets of the engine's active arm, one control tick at a time.

    The caller holds the engine lock and has selected the arm with ``arm_context``.
    """

    def __init__(
        self,
        engine: MuJoCoEngine,
        *,
        stop: threading.Event,
        estop: threading.Event,
        timeout_s: float,
        max_joint_speed_deg_s: float,
    ):
        self.engine = engine
        self._rt = engine._rt()
        self._stop, self._estop = stop, estop
        self._deadline = time.monotonic() + timeout_s
        self._steps = max(1, round(TICK_S / engine.dt))
        self.tick_s = self._steps * engine.dt
        self._max_step = math.radians(max_joint_speed_deg_s) * self.tick_s
        limits = [engine._limits_deg[j] for j in self._rt.arm_joints]
        self._low = np.radians([lo for lo, _ in limits])
        self._high = np.radians([hi for _, hi in limits])
        self._plan = mujoco.MjData(engine.model)  # kinematics of the commanded pose
        self._plan.qpos[:] = engine.data.qpos

    def read(self) -> Reading:
        """Return the TCP pose, the wrench on the hand and the jaw width."""
        engine = self.engine
        force, torque = engine.get_hand_wrench()
        pose = engine.get_tcp_pose()
        width = None
        if self._rt.has_gripper:
            width = float(engine.robot_model.gap_for_percent(engine.get_gripper_open_percent()))
        monitor = engine._force_monitor
        return Reading(
            position=np.asarray(pose["position"], dtype=float),
            quaternion=np.asarray(pose["quaternion"], dtype=float),
            force=force,
            torque=torque,
            width_m=width,
            overload=bool(monitor is not None and monitor.overloaded),
        )

    def command(self, position: np.ndarray, quaternion: np.ndarray) -> bool:
        """Move the joint targets towards a TCP pose and advance the physics by one tick."""
        engine, rt, plan = self.engine, self._rt, self._plan
        q = rt.target_arm_rad.copy()
        first = q.copy()
        jacp, jacr = np.zeros((3, engine.model.nv)), np.zeros((3, engine.model.nv))
        error = np.zeros(3)
        for _ in range(3):
            plan.qpos[rt.arm_qpos] = q
            mujoco.mj_kinematics(engine.model, plan)
            mujoco.mj_comPos(engine.model, plan)
            error = position - plan.site_xpos[rt.tcp_site]
            here = mat_to_quat(plan.site_xmat[rt.tcp_site].reshape(3, 3))
            twist = quat_error_rotvec(quaternion, here)
            mujoco.mj_jacSite(engine.model, plan, jacp, jacr, rt.tcp_site)
            jac = np.vstack([jacp[:, rt.arm_dof], _ROTATION_WEIGHT * jacr[:, rt.arm_dof]])
            gap = np.concatenate([error, _ROTATION_WEIGHT * twist])
            q = q + jac.T @ np.linalg.solve(jac @ jac.T + _DAMPING**2 * np.eye(6), gap)
            q = np.clip(q, self._low, self._high)
        q = first + np.clip(q - first, -self._max_step, self._max_step)
        rt.target_arm_rad[:] = q
        engine._step_locked(self._steps)
        at_limit = bool(np.any((q <= self._low + 1e-6) | (q >= self._high - 1e-6)))
        return not (at_limit and float(np.linalg.norm(error)) > 0.002)

    def interrupted(self) -> str | None:
        """Return why the motion must end now, if it must."""
        if self._estop.is_set():
            return "estop"
        if self._stop.is_set():
            return "stopped"
        return "timeout" if time.monotonic() > self._deadline else None

    def relax(self) -> None:
        """Aim the arm at its present pose. The grip target stays, so a held part is not dropped."""
        rt = self._rt
        rt.target_arm_rad[:] = self.engine.data.qpos[rt.arm_qpos]
        self.engine._step_locked(self._steps)
