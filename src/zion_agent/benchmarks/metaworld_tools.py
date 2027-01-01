"""LeRobot's Meta-World benchmark, played with this project's tools.

A policy in LeRobot answers every picture with a small movement. Here the agent works as on any other
robot: it looks, asks for objects and calls movement tools. :class:`MetaWorldArm` turns those calls into
the benchmark's own actions, so tasks, start states, the 500-step limit and the success test stay
LeRobot's (``lerobot.sim.integrations.metaworld``).

What the agent gets is what a policy gets there: the picture of the benchmark's camera, the position
of the hand and the opening of the gripper. Two things are added, as on a real robot that was set up once:
the lens and the place of that camera. Object positions, depth and the success test are never given.

One picture without depth says where things on the table are, but not how high a button is. With
``second_camera`` the tools can also use another camera of the scene and measure that. No policy gets it
in LeRobot, so such a result must say so.

The scene also draws coloured dots on handles, goals and fingertips. They show the answer and exist on no real
robot, so the tools never see them. Only where a dot is the sole sign of the goal (``GOAL_DOTS``) it stays, and
the task text says so. LeRobot shows a policy all of them.

Frame: X forward, Y left, Z up, with the origin at the base of the arm. Meta-World's own is turned by 90 degrees.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from ..mathutil import mat_to_quat, quat_to_mat
from ..rl.lerobot_metaworld import benchmark_tasks as lerobot_benchmark_tasks
from ..robots.base import CommandResult, Pose, RobotError, RobotState
from .tool_play import BenchmarkArm, BenchmarkCamera, BenchmarkToolEnvironment
from .tool_play import benchmark_seed as benchmark_seed

MAX_STEPS = 500
CAMERA = "corner2"  # the only camera that LeRobot shows a policy
SECOND_CAMERA = "corner"  # also in the benchmark's scene, on the other side of the table
CAMERA_NAMES = {CAMERA: "overhead", SECOND_CAMERA: "side"}  # what the tools call them
TO_WORLD = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # Meta-World to this project's frame
# Fingers down; they open and close along X. Meta-World never turns the hand.
HAND = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]])
STEP_M = 0.01  # a full action moves the hand's target this far
ARRIVED_M = 0.004
SETTLED_M = 0.0015  # in one step; a faster hand would run past the goal
SLOW_M = 0.003  # in one step
NEAR_M, PUSH_GAIN = 0.05, 0.08  # close to the goal, a slow hand needs a little more pull
MAX_PUSH_M = 0.12
STALLED_STEPS = 16  # standing still for so long, something blocks the hand
LOST_STEPS = 40  # moving, but coming no nearer
OPEN_M, CLOSED_M = 0.1, 0.03  # between the finger centres; the benchmark reports it as a share of OPEN_M
MAX_TILT_DEG = 15.0
PICTURE = 480  # what LeRobot renders
GOAL_DOTS = {  # tasks whose goal is a bare point, and the colour of the ball that marks it
    **dict.fromkeys(("reach-v3", "reach-wall-v3"), "red"),
    **dict.fromkeys(("push-v3", "push-wall-v3", "push-back-v3"), "green"),
    **dict.fromkeys(("pick-place-v3", "pick-place-wall-v3"), "blue"),
}
SHOWN_GROUP = 5  # the only group of markers that is drawn; the benchmark leaves it empty


class MetaWorldEpisode:
    """One attempt at one task, stepped only through the benchmark's actions."""

    max_steps = MAX_STEPS

    def __init__(self, task: str):
        from lerobot.sim.integrations.metaworld import MetaworldEnv

        class Env(MetaworldEnv):
            def _format_raw_obs(self, raw_obs: np.ndarray) -> Any:
                return raw_obs  # LeRobot renders after every step; here a picture is taken on request

        self.task = task
        self._env: Any = Env(task, camera_name=CAMERA)
        self.instruction = str(self._env.task_description)
        self._drawn: Any = None
        if task in GOAL_DOTS:
            self.instruction = f"{self.instruction.rstrip('.')}. The small {GOAL_DOTS[task]} ball marks the goal."
        self.steps, self.success = 0, False
        self._raw = np.zeros(39)
        self._renderer: Any = None
        self.on_step: Callable[[], None] = lambda: None

    @property
    def over(self) -> bool:
        """Solved, or out of steps. LeRobot ends the attempt at that moment too."""
        return self.success or self.steps >= MAX_STEPS

    @property
    def step_s(self) -> float:
        """Simulated time of one step."""
        return float(self._env._env.dt)

    def reset(self, seed: int) -> None:
        """Start the episode that LeRobot gives this seed."""
        self._raw, _ = self._env.reset(seed=seed)
        self.steps, self.success = 0, False

    def step(self, move: np.ndarray, squeeze: float) -> None:
        """One of the benchmark's steps: ``move`` in this project's frame, both from -1 to 1."""
        if self.over:
            raise RobotError("attempt_over", "The attempt is over, so the arm no longer moves. Stop here.")
        action = np.append(TO_WORLD.T @ np.asarray(move, dtype=float), squeeze)
        self._raw, _, _, _, info = self._env.step(np.clip(action, -1.0, 1.0).astype(np.float32))
        self.steps += 1
        self.success = bool(info["is_success"])
        self.on_step()

    @property
    def tcp(self) -> np.ndarray:
        """The point between the fingertips."""
        return TO_WORLD @ np.asarray(self._env._env.tcp_center, dtype=float)

    @property
    def reach(self) -> tuple[np.ndarray, np.ndarray]:
        """The corners of the box in which the benchmark lets the hand's target move."""
        env = self._env._env
        # The benchmark guides a point above the fingertips. Its lowest place puts them on the table.
        corners = [TO_WORLD @ (c - [0.0, 0.0, env.mocap_low[2]]) for c in (env.mocap_low, env.mocap_high)]
        return np.minimum(*corners), np.maximum(*corners)

    @property
    def opening(self) -> float:
        """How far the gripper is open, from 0 (fingers touch) to 1, from the benchmark's own observation."""
        return float(np.clip((self._raw[3] * OPEN_M - CLOSED_M) / (OPEN_M - CLOSED_M), 0.0, 1.0))

    def lens(self, camera: str, width: int, height: int) -> dict[str, float]:
        """Pinhole model of a camera's picture."""
        model = self._env._env.model
        f = 0.5 * height / math.tan(math.radians(float(model.cam_fovy[model.camera(camera).id])) / 2.0)
        return {"width": width, "height": height, "fx": f, "fy": f, "cx": width / 2.0, "cy": height / 2.0}

    def camera_pose(self, name: str) -> dict[str, Any]:
        """Where a camera is, for its picture turned the right way up."""
        import mujoco

        env = self._env._env
        mujoco.mj_forward(env.model, env.data)
        camera = env.data.camera(name)
        upright = np.array(camera.xmat).reshape(3, 3) @ np.diag([-1.0, -1.0, 1.0])
        return {
            "position_m": (TO_WORLD @ np.array(camera.xpos)).tolist(),
            "quaternion_wxyz": mat_to_quat(TO_WORLD @ upright).tolist(),
            "frame_convention": "opengl_camera_to_world",
        }

    def picture(self, camera: str, width: int, height: int) -> np.ndarray:
        """What a camera shows now, turned as LeRobot does: they all hang upside down."""
        import mujoco

        env = self._env._env
        if self._renderer is None or (self._renderer.width, self._renderer.height) != (width, height):
            self._close_renderer()
            screen = getattr(env.model.vis, "global_")
            screen.offwidth, screen.offheight = max(screen.offwidth, width), max(screen.offheight, height)
            self._renderer = mujoco.Renderer(env.model, height=height, width=width)
            self._drawn = mujoco.MjvOption()
            self._drawn.sitegroup[:] = [group == SHOWN_GROUP for group in range(len(self._drawn.sitegroup))]
            if self.task in GOAL_DOTS:
                env.model.site("goal").group = SHOWN_GROUP
        self._renderer.update_scene(env.data, camera=camera, scene_option=self._drawn)
        return self._renderer.render()[::-1, ::-1].copy()

    def _close_renderer(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def close(self) -> None:
        """Release the simulation."""
        self._close_renderer()
        self._env.close()


class MetaWorldArm(BenchmarkArm):
    """The benchmark's Sawyer arm behind the normal robot interface.

    The benchmark moves only the hand, along X, Y and Z, and squeezes. There are no joint commands, the
    hand cannot turn, and nothing reports a force. Movements run at the benchmark's own speed, because
    an attempt lasts only 6.25 seconds of simulated time.
    """

    robot_id, name = "sim://sawyer/metaworld", "Sawyer (Meta-World)"
    jaw_m = OPEN_M - CLOSED_M
    episode: MetaWorldEpisode

    def __init__(self, episode: MetaWorldEpisode):
        super().__init__(episode)
        self._target = episode.tcp  # what the actions so far ask for; the hand follows up to 4 cm behind
        self._push = np.zeros(3)  # how far beyond a goal the target has to be for the hand to get there

    # -- introspection ------------------------------------------------------ #

    def get_info(self) -> dict[str, Any]:
        return {
            "robot_id": self.robot_id,
            "name": self.name,
            "kind": self.kind,
            "model": "Sawyer",
            "transport": "LeRobot Meta-World benchmark",
            "supports_cartesian": True,
            "cameras": [CAMERA],
            "workspace": {"x_m": [0.4, 1.0], "y_m": [-0.5, 0.5], "z_m": [0.0, 0.5], "table_z_m": 0.0},
            "notes_list": [
                "Only the hand can be moved, in X, Y and Z. It always points down and cannot turn; the fingers "
                "open and close along X. There are no joint commands, no home position and no force sensing.",
            ],
        }

    def get_joint_limits(self) -> dict[str, tuple[float, float]]:
        return {"gripper": (0.0, 270.0)}

    def get_capabilities(self) -> Any:
        capabilities = super().get_capabilities()
        capabilities.control_modes = ["cartesian", "gripper"]
        capabilities.supports_ik = capabilities.supports_trajectory = False
        capabilities.end_effector.update(jaw_gap_closed_m=0.0, jaw_gap_travel_m=self.jaw_m)
        capabilities.end_effector["max_width_m"] = self.jaw_m
        return capabilities

    def get_state(self) -> RobotState:
        if not self._connected:
            raise RobotError("not_connected", f"{self.name} is not connected.")
        opening = self.episode.opening * 100.0
        return RobotState(
            ts=time.time(),
            joint_positions_deg={"gripper": self.gripper_percent_to_raw(opening)},
            gripper_open_percent=opening,
            tcp_pose=Pose(self.episode.tcp.tolist(), mat_to_quat(HAND).tolist()),
            estop_latched=self.estop_latched,
            sim_time=self.clock_s(),
        )

    # -- motion ------------------------------------------------------------- #

    def _step(self, towards: np.ndarray) -> None:
        """One step that brings the hand's target closer to ``towards``."""
        if self.stop_requested:
            raise RobotError("stopped", "Motion was stopped.")
        # The benchmark's action is a force, so the wanted opening is held by pushing towards it.
        squeeze = -1.0 if self._opening >= 1.0 else 1.0 if self._opening <= 0.0 else None
        if squeeze is None:
            squeeze = float(np.clip(10.0 * (self.episode.opening - self._opening), -1.0, 1.0))
        move = (np.clip(towards, *self.episode.reach) - self._target) / STEP_M
        move /= max(1.0, float(np.abs(move).max()))
        self.episode.step(move, squeeze)
        self._target = self._target + move * STEP_M

    def _hold(self) -> None:
        self._step(self._target)

    def move_linear_cartesian(
        self,
        position_m: list[float],
        quaternion_wxyz: list[float] | None = None,
        *,
        duration_s: float | None = None,
        timeout_s: float = 10.0,
        keep_orientation: bool = True,
        ik_options: dict[str, Any] | None = None,
    ) -> CommandResult:
        self._begin_motion()
        target, kept = np.asarray(position_m, dtype=float).reshape(3), ""
        if quaternion_wxyz is not None:
            turn = np.trace(quat_to_mat(quaternion_wxyz).T @ HAND)
            if math.degrees(math.acos(float(np.clip((turn - 1.0) / 2.0, -1.0, 1.0)))) > MAX_TILT_DEG:
                if np.linalg.norm(target - self.episode.tcp) < ARRIVED_M:
                    raise RobotError(
                        "unsupported", "This hand cannot turn. It always points down and closes along X. Go on without."
                    )
                kept = " The hand cannot turn: it still points down and its fingers close along X."
        if self.episode.over:
            self._hold()  # says that the attempt is over
        start, best, since, stuck = self.clock_s(), math.inf, 0, 0
        push, before = self._push, self.episode.tcp
        while True:
            way = target - self.episode.tcp
            distance = float(np.linalg.norm(way))
            speed = float(np.linalg.norm(self.episode.tcp - before))
            if self.episode.over or (distance <= ARRIVED_M and speed <= SETTLED_M):
                break
            since = 0 if distance < best - 5e-4 else since + 1
            best = min(best, distance)
            stuck = stuck + 1 if since and speed < SETTLED_M else 0
            if stuck >= STALLED_STEPS or since >= LOST_STEPS:
                self._push = np.zeros(3)
                return self._finished(
                    start, False, f"The hand stopped {distance * 1000:.0f} mm before the target: something blocks "
                    "it, or the target is outside its range.", position_error_m=round(distance, 4),
                )  # fmt: skip
            if stuck >= STALLED_STEPS // 2:
                push = push + way / distance * STEP_M  # push harder
            elif speed < SLOW_M and distance < NEAR_M:
                push = push + PUSH_GAIN * way
            push = push * min(1.0, MAX_PUSH_M / max(1e-9, float(np.linalg.norm(push))))
            before = self.episode.tcp
            self._step(target + push)
        reached = distance <= ARRIVED_M
        self._push = push
        message = ("Target reached." if reached else "The attempt ended during this movement.") + kept
        return self._finished(start, reached or self.episode.success, message, position_error_m=round(distance, 4))

    def solve_ik(self, *_: Any, **__: Any) -> Any:
        raise RobotError(
            "unsupported", "This benchmark has no joints. Move the hand with move_linear or move_relative."
        )

    def command_joints(
        self,
        positions_deg: dict[str, float],
        *,
        duration_s: float | None = None,
        timeout_s: float = 10.0,
        max_velocity_deg_s: float | None = None,
    ) -> CommandResult:
        if set(positions_deg) == {"gripper"}:
            return self.set_gripper(self.gripper_raw_to_percent(positions_deg["gripper"]))
        raise RobotError("unsupported", "This benchmark has no joint commands. Move the hand with move_linear.")


def cameras(episode: MetaWorldEpisode, arm: MetaWorldArm, *, second_camera: bool = False) -> list[BenchmarkCamera]:
    """The benchmark's camera and, when wanted, the one that LeRobot's policies do not have."""
    return [
        BenchmarkCamera(episode, arm.robot_id, name, alias, PICTURE)
        for name, alias in CAMERA_NAMES.items()
        if name == CAMERA or second_camera
    ]


class MetaWorldToolEnvironment(BenchmarkToolEnvironment):
    """Meta-World's tasks, played with the tools.

    Args:
        data_dir: Where the app keeps pictures and logs.
        sam: SAM 3.1 for ``localize_object``.
        second_camera: Give the tools a camera that LeRobot's policies do not have.
    """

    name = "Meta-World"
    picture_px = PICTURE
    lowest_m = 0.0  # the table; the app's own limit is for a higher one
    episode: MetaWorldEpisode

    def __init__(self, data_dir: str | Path, sam: Any = None, *, second_camera: bool = False):
        super().__init__(data_dir, sam)
        self.second_camera = second_camera

    def start(self, task: str) -> MetaWorldEpisode:
        return MetaWorldEpisode(task)

    def robot(self) -> tuple[MetaWorldArm, list[BenchmarkCamera]]:
        arm = MetaWorldArm(self.episode)
        return arm, cameras(self.episode, arm, second_camera=self.second_camera)

    def pictures(self, side: int) -> list[tuple[str, np.ndarray]]:
        return [("The camera of the benchmark", self.episode.picture(CAMERA, side, side))]


# Canonical definition lives in rl.lerobot_metaworld (the LeRobot Meta-World RL adapter);
# re-exported here so existing imports of ``metaworld_tools.benchmark_tasks`` keep working.
benchmark_tasks = lerobot_benchmark_tasks


def by_difficulty(summary: dict[str, Any]) -> dict[str, Any]:
    """Average success of the tasks in each of LeRobot's difficulty groups."""
    out = {}
    for group, names in benchmark_tasks().items():
        rates = [summary["tasks"][n]["success_rate"] for n in names if n in summary["tasks"]]
        if rates:
            out[group] = {"tasks": len(rates), "success_rate": round(float(np.mean(rates)), 4)}
    return out
