"""RoboCasa's kitchens for the application, one attempt at a time. Runs in RoboCasa's environment.

The start, the actions, the step limit and the success test are LeRobot's
(``lerobot.sim.integrations.robocasa``). What leaves this file is what the robot itself knows: its own pose,
its joints, its fingers and the pictures of its cameras, with their lens and place. Object positions, names
in the scene and depth never do. ``solve`` uses the arm's own geometry only, not what stands around it.

Frame: the base of the arm, X forward, Y left, Z up. The hand points along X of its frame, its fingers
move along Y.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

ARM_JOINTS = [f"robot0_joint{i}" for i in range(1, 8)]
FINGERS = ("gripper0_right_finger_joint1", "gripper0_right_finger_joint2")
BASE, HAND = "mobilebase0_center", "gripper0_right_grip_site"
CAMERAS = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")  # those of LeRobot
HAND_AXES = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])  # RoboCasa's hand points along Z

_thread = ThreadPoolExecutor(1)  # a rendering context belongs to one thread
_kitchen: Any = None


class Kitchen:
    """One task of the benchmark."""

    def __init__(self, task: str):
        from lerobot.sim.integrations.robocasa import RoboCasaEnv

        class Env(RoboCasaEnv):
            def _format_raw_obs(self, raw_obs: dict) -> Any:
                return raw_obs

        self.task = task
        self._env: Any = Env(task)
        self._planned: Any = None

    @property
    def _inner(self) -> Any:
        return self._env._env.env

    def reset(self, seed: int) -> dict[str, Any]:
        self._env.reset(seed=seed)
        # LeRobot takes three pictures after every step. Here they are taken on request.
        for name, observable in self._inner._observables.items():
            if name.endswith("_image"):
                observable.set_enabled(False)
        self._env._env.get_observation = lambda raw_obs: raw_obs
        self._model, self._data = self._inner.sim.model._model, self._inner.sim.data._data
        self._planned = None
        self._qpos = [int(self._model.joint(name).qposadr[0]) for name in ARM_JOINTS]
        self._dofs = [int(self._model.joint(name).dofadr[0]) for name in ARM_JOINTS]
        return {
            "instruction": str(self._env.task_description),
            "max_steps": int(self._env._max_episode_steps),
            "step_s": 1.0 / float(self._inner.control_freq),
            "limits_deg": np.degrees(self._limits()).tolist(),
            "state": self.state(),
        }

    def step(self, action: Any) -> dict[str, Any]:
        """One step with LeRobot's twelve numbers."""
        _, _, over, _, info = self._env.step(np.asarray(action, dtype=np.float32))
        return {"success": bool(info["is_success"]), "over": bool(over), "state": self.state()}

    # -- what the robot knows about itself ------------------------------------ #

    def _limits(self) -> np.ndarray:
        return np.array([self._model.joint(name).range for name in ARM_JOINTS], dtype=float)

    def _in_base(self, data: Any, position: Any, matrix: Any) -> tuple[np.ndarray, np.ndarray]:
        base = data.site(BASE)
        turn = np.array(base.xmat).reshape(3, 3).T
        return turn @ (np.array(position) - np.array(base.xpos)), turn @ np.array(matrix).reshape(3, 3)

    def _hand(self, data: Any) -> tuple[np.ndarray, np.ndarray]:
        hand = data.site(HAND)
        position, turn = self._in_base(data, hand.xpos, hand.xmat)
        return position, turn @ HAND_AXES

    def state(self) -> dict[str, Any]:
        position, rotation = self._hand(self._data)
        first, second = (float(self._data.qpos[self._model.joint(name).qposadr[0]]) for name in FINGERS)
        return {
            "position": position,
            "rotation": rotation,
            "gap_m": first - second,
            "joints_deg": np.degrees(self._data.qpos[self._qpos]),
        }

    def solve(self, position: Any, rotation: Any, start_deg: Any, tolerance: Any, iterations: int) -> dict[str, Any]:
        """Joint angles that bring the hand to a pose, or the closest found. ``rotation`` None leaves it free."""
        import mujoco

        if self._planned is None:
            self._planned = mujoco.MjData(self._model)
        plan, limits = self._planned, self._limits()
        plan.qpos[:] = self._data.qpos
        target = np.asarray(position, dtype=float)
        base = np.array(self._data.site(BASE).xmat).reshape(3, 3).T
        site = self._model.site(HAND).id
        jacobian = np.zeros((2, 3, self._model.nv))
        rng = np.random.default_rng(0)
        best: tuple[float, dict[str, Any]] | None = None
        q0 = np.radians(np.asarray(start_deg, dtype=float))
        starts = [q0, limits.mean(axis=1), *(rng.uniform(limits[:, 0], limits[:, 1]) for _ in range(4))]
        for start in starts:
            q = np.clip(start, limits[:, 0], limits[:, 1])
            for turn_no in range(iterations + 1):
                plan.qpos[self._qpos] = q
                mujoco.mj_kinematics(self._model, plan)
                mujoco.mj_comPos(self._model, plan)
                at, turned = self._hand(plan)
                error = np.zeros(6)
                error[:3] = target - at
                if rotation is not None:
                    error[3:] = rotation_vector(np.asarray(rotation, dtype=float) @ turned.T)
                off, twist = float(np.linalg.norm(error[:3])), float(np.linalg.norm(error[3:]))
                reached = off <= tolerance[0] and twist <= tolerance[1]
                if best is None or off + 0.1 * twist < best[0]:
                    best = off + 0.1 * twist, {
                        "converged": reached, "joints_deg": np.degrees(q), "position_error_m": off,
                        "rotation_error_rad": twist, "iterations": turn_no,
                    }  # fmt: skip
                if reached:
                    return best[1] | {"converged": True, "joints_deg": np.degrees(q)}
                mujoco.mj_jacSite(self._model, plan, jacobian[0], jacobian[1], site)
                rows = np.vstack([base @ jacobian[0][:, self._dofs], base @ jacobian[1][:, self._dofs]])
                if rotation is None:
                    rows, error = rows[:3], error[:3]
                step = rows.T @ np.linalg.solve(rows @ rows.T + 1e-3 * np.eye(len(rows)), error)
                step *= min(1.0, 0.3 / max(float(np.abs(step).max()), 1e-9))
                q = np.clip(q + step, limits[:, 0], limits[:, 1])
        assert best is not None
        return best[1]

    # -- cameras --------------------------------------------------------------- #

    def camera(self, name: str) -> dict[str, Any]:
        """Lens angle and place, as they would be measured once on a real robot."""
        if name not in CAMERAS:
            raise ValueError(f"Not a camera of the benchmark: {name}")
        camera = self._data.camera(name)
        position, rotation = self._in_base(self._data, camera.xpos, camera.xmat)
        return {
            "fovy_deg": float(self._model.cam_fovy[self._model.camera(name).id]),
            "position": position,
            "rotation": rotation,
        }

    def picture(self, name: str, width: int, height: int) -> np.ndarray:
        if name not in CAMERAS:
            raise ValueError(f"Not a camera of the benchmark: {name}")
        sim = self._inner.sim
        sim._render_context_offscreen.vopt.sitegroup[:] = 0  # markers that no real camera sees
        return np.ascontiguousarray(sim.render(camera_name=name, width=width, height=height)[::-1])

    def close(self) -> None:
        self._env.close()


def rotation_vector(matrix: np.ndarray) -> np.ndarray:
    """Axis times angle of a rotation."""
    import mujoco

    quaternion, vector = np.zeros(4), np.zeros(3)
    mujoco.mju_mat2Quat(quaternion, np.asarray(matrix, dtype=float).ravel())
    mujoco.mju_quat2Vel(vector, quaternion, 1.0)
    return vector


def _run(name: str, *args: Any) -> Any:
    def work() -> Any:
        if _kitchen is None:
            raise RuntimeError("No RoboCasa task was started.")
        return getattr(_kitchen, name)(*args)

    return _thread.submit(work).result()


def _reset(task: str, seed: int) -> dict[str, Any]:
    global _kitchen
    if _kitchen is None or _kitchen.task != task:
        _close()
        _kitchen = Kitchen(task)
    return _kitchen.reset(seed)


def _close() -> None:
    global _kitchen
    kitchen, _kitchen = _kitchen, None
    if kitchen is not None:
        kitchen.close()


def reset(task: str, seed: int) -> dict[str, Any]:
    return _thread.submit(_reset, task, seed).result()


def step(action: Any) -> dict[str, Any]:
    return _run("step", action)


def solve(position: Any, rotation: Any, start_deg: Any, tolerance: Any, iterations: int) -> dict[str, Any]:
    return _run("solve", position, rotation, start_deg, tolerance, iterations)


def camera(name: str) -> dict[str, Any]:
    return _run("camera", name)


def picture(name: str, width: int, height: int) -> np.ndarray:
    return _run("picture", name, width, height)


def close() -> None:
    _thread.submit(_close).result()
