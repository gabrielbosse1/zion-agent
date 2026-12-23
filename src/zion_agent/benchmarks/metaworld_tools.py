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
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from ..cameras.base import CameraError, CameraFrame, CameraSource
from ..mathutil import mat_to_quat
from ..robots.base import CommandResult, Pose, RobotError, RobotInterface, RobotState
from ..robots.system import RobotSystem
from ..testing.hud import HudState, HudStep, draw_frame, layout
from ..wording import tool_title

MAX_STEPS = 500
CAMERA = "corner2"  # the only camera that LeRobot shows a policy
SECOND_CAMERA = "corner"  # also in the benchmark's scene, on the other side of the table
CAMERA_NAMES = {CAMERA: "overhead", SECOND_CAMERA: "side"}  # what the tools call them
TO_WORLD = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # Meta-World to this project's frame
# Fingers down; they open and close along X. Meta-World never turns the hand.
HAND = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]])
STEP_M = 0.01  # a full action moves the hand's target this far
ARRIVED_M = 0.004
STALLED_STEPS = 12
OPEN_M, CLOSED_M = 0.1, 0.03  # between the finger centres; the benchmark reports it as a share of OPEN_M
GRIPPER_STEPS = 30
MAX_TILT_DEG = 15.0
FIRST_SEED = 1000  # the default of LeRobot's evaluation
FILM_WIDTH, FILM_FPS = 1280, 20
GOAL_DOTS = {  # tasks whose goal is a bare point, and the colour of the ball that marks it
    **dict.fromkeys(("reach-v3", "reach-wall-v3"), "red"),
    **dict.fromkeys(("push-v3", "push-wall-v3", "push-back-v3"), "green"),
    **dict.fromkeys(("pick-place-v3", "pick-place-wall-v3"), "blue"),
}
SHOWN_GROUP = 5  # the only group of markers that is drawn; the benchmark leaves it empty


class MetaWorldEpisode:
    """One attempt at one task, stepped only through the benchmark's actions."""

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


class MetaWorldArm(RobotInterface):
    """The benchmark's Sawyer arm behind the normal robot interface.

    The benchmark moves only the hand, along X, Y and Z, and squeezes. There are no joint commands, the
    hand cannot turn, and nothing reports a force. Movements run at the benchmark's own speed, because
    an attempt lasts only 6.25 seconds of simulated time.
    """

    def __init__(self, episode: MetaWorldEpisode):
        super().__init__()
        self.episode = episode
        self.robot_id, self.name, self.kind = "sim://sawyer/metaworld", "Sawyer (Meta-World)", "simulation"
        self._opening = 1.0  # wanted, from 0 to 1

    # -- lifecycle ---------------------------------------------------------- #

    def connect(self) -> None:
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    def clock_s(self) -> float:
        return self.episode.steps * self.episode.step_s

    def advance(self, seconds: float) -> None:
        self._hold(round(seconds / self.episode.step_s))

    def emergency_stop(self) -> None:
        self._estop.set()
        self._stop.set()

    def release_emergency_stop(self) -> None:
        self._estop.clear()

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
        capabilities.end_effector.update(jaw_gap_closed_m=0.0, jaw_gap_travel_m=OPEN_M - CLOSED_M)
        capabilities.end_effector["max_width_m"] = OPEN_M - CLOSED_M
        return capabilities

    def gripper_gap_m(self, open_percent: float) -> float:
        return (OPEN_M - CLOSED_M) * min(100.0, max(0.0, float(open_percent))) / 100.0

    def gripper_percent_for_gap_m(self, gap_m: float) -> float:
        return min(100.0, max(0.0, float(gap_m) / (OPEN_M - CLOSED_M) * 100.0))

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

    def _step(self, move: np.ndarray) -> None:
        if self.stop_requested:
            raise RobotError("stopped", "Motion was stopped.")
        # The benchmark's action is a force, so the wanted opening is held by pushing towards it.
        squeeze = -1.0 if self._opening >= 1.0 else 1.0 if self._opening <= 0.0 else None
        if squeeze is None:
            squeeze = float(np.clip(10.0 * (self.episode.opening - self._opening), -1.0, 1.0))
        self.episode.step(move, squeeze)

    def _hold(self, steps: int) -> None:
        for _ in range(steps):
            self._step(np.zeros(3))

    def _finished(self, start: float, reached: bool, message: str, **details: Any) -> CommandResult:
        return CommandResult(
            ok=reached,
            message=message,
            reached=reached,
            final_state=self.get_state(),
            error=None if reached else {"code": "not_reached", "message": message},
            duration_ms=round((self.clock_s() - start) * 1000.0, 1),
            details=details,
        )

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
        target = np.asarray(position_m, dtype=float).reshape(3)
        if quaternion_wxyz is not None:
            q = np.asarray(quaternion_wxyz, dtype=float) / np.linalg.norm(quaternion_wxyz)
            turn = 2.0 * math.degrees(math.acos(min(1.0, abs(float(q @ mat_to_quat(HAND))))))
            if turn > MAX_TILT_DEG:
                raise RobotError(
                    "unsupported", "This hand always points down and cannot turn. Move without giving an orientation."
                )
        start, best, since = self.clock_s(), math.inf, 0
        while (distance := float(np.linalg.norm(way := target - self.episode.tcp))) > ARRIVED_M:
            since = 0 if distance < best - 5e-4 else since + 1
            best = min(best, distance)
            if since >= STALLED_STEPS:
                return self._finished(
                    start, False, f"The hand stopped {distance * 1000:.0f} mm before the target: something blocks "
                    "it, or the target is outside its range.", position_error_m=round(distance, 4),
                )  # fmt: skip
            # The hand follows its target with a delay, so the last part is made slower.
            move = way / STEP_M
            self._step(move / max(1.0, float(np.abs(move).max())))
            if self.episode.over:
                break
        reached = distance <= ARRIVED_M
        message = "Target reached." if reached else "The attempt ended during this movement."
        return self._finished(start, reached or self.episode.success, message, position_error_m=round(distance, 4))

    def solve_ik(self, *_: Any, **__: Any) -> Any:
        raise RobotError(
            "unsupported", "This benchmark has no joints. Move the hand with move_linear or move_relative."
        )

    def move_cartesian(
        self,
        position_m: list[float],
        quaternion_wxyz: list[float] | None = None,
        *,
        duration_s: float | None = None,
        timeout_s: float = 10.0,
        ik_options: dict[str, Any] | None = None,
    ) -> CommandResult:
        return self.move_linear_cartesian(position_m, quaternion_wxyz, timeout_s=timeout_s)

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

    def set_gripper(
        self, open_percent: float, *, duration_s: float | None = None, timeout_s: float = 5.0
    ) -> CommandResult:
        self._begin_motion()
        self._opening = min(1.0, max(0.0, float(open_percent) / 100.0))
        start, last, still = self.clock_s(), self.episode.opening, 0
        for _ in range(GRIPPER_STEPS):
            self._hold(1)
            still = still + 1 if abs(self.episode.opening - last) < 5e-3 else 0
            last = self.episode.opening
            if still >= 4 or self.episode.over:
                break
        reached = abs(last - self._opening) < 0.05
        return self._finished(
            start, True, "Gripper at the wanted opening." if reached else "The fingers stopped at something."
        )

    def stream_gripper(self, open_percent: float, duration_s: float) -> CommandResult:
        self._begin_motion()
        self._opening = min(1.0, max(0.0, float(open_percent) / 100.0))
        self._hold(max(1, round(duration_s / self.episode.step_s)))
        return self._streamed()


class MetaWorldCamera(CameraSource):
    """A camera of the benchmark: colour only, with a known lens and place."""

    kind = "benchmark"
    supports_depth = False

    def __init__(self, episode: MetaWorldEpisode, robot_id: str, camera_name: str = CAMERA, size: int = 480):
        self.episode, self.robot_id, self.camera_name, self.size = episode, robot_id, camera_name, size
        self.camera_id, self.alias = f"metaworld:{camera_name}", CAMERA_NAMES[camera_name]
        self._connected, self._frame = False, 0

    def connect(self) -> None:
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    @property
    def connected(self) -> bool:
        return self._connected

    def info(self, width: int | None = None, height: int | None = None) -> dict[str, Any]:
        side = min(self.size, int(width or self.size), int(height or self.size))
        return {
            "camera_id": self.camera_id,
            "name": self.camera_name,
            "display_name": self.alias,
            "alias": self.alias,
            "kind": self.kind,
            "robot_id": self.robot_id,
            "connected": self._connected,
            "supports_depth": False,
            "width": side,
            "height": side,
            "fps": 80.0,
            "intrinsics": self.episode.lens(self.camera_name, side, side),
            "camera_pose": self.episode.camera_pose(self.camera_name),
        }

    def capture(
        self,
        *,
        width: int | None = None,
        height: int | None = None,
        rgb: bool = True,
        depth: bool = False,
        timeout_s: float = 2.0,
    ) -> CameraFrame:
        if not self._connected:
            raise CameraError("not_connected", f"Camera {self.camera_id} is not connected.")
        info = self.info(width, height)
        self._frame += 1
        return CameraFrame(
            camera=self.camera_id,
            frame_id=self._frame,
            rgb=self.episode.picture(self.camera_name, info["width"], info["height"]) if rgb else None,
            width=info["width"],
            height=info["height"],
            intrinsics=info["intrinsics"],
            camera_pose=info["camera_pose"],
            source_kind=self.kind,
            extra={"camera_name": self.camera_name},
        )


def attach(app: Any, episode: MetaWorldEpisode, *, second_camera: bool = False) -> MetaWorldArm:
    """Make the benchmark the robot of a started app that has none selected."""
    arm = MetaWorldArm(episode)
    arm.connect()
    app.robot_system = RobotSystem([("main", arm)], robot_id=arm.robot_id)
    app.robots, app.robot, app.engine = app.robot_system.robots, arm, None
    cameras = [MetaWorldCamera(episode, arm.robot_id, name) for name in CAMERA_NAMES if name == CAMERA or second_camera]
    for camera in cameras:
        camera.connect()
    app.cameras._sources = {camera.camera_id: camera for camera in cameras}
    return arm


class MetaWorldToolEnvironment:
    """Benchmark tasks for :func:`~zion_agent.training.task_eval.evaluate_tasks`, one attempt at a time.

    Args:
        data_dir: Where the app keeps pictures and logs.
        sam: SAM 3.1 for ``localize_object``. Without it a colour segmenter answers, which is only for tests.
        second_camera: Give the tools a camera that LeRobot's policies do not have.
    """

    def __init__(self, data_dir: str | Path, sam: Any = None, *, second_camera: bool = False):
        from ..app import HarnessApp
        from ..config import AppConfig

        cfg = AppConfig()
        cfg.robot, cfg.vla.backend, cfg.perception.provider = "none", "none", "fallback"
        cfg.perception.table_height_m = 0.0
        cfg.storage.data_dir, cfg.storage.config_file = str(data_dir), str(Path(data_dir) / "config.yaml")
        self.app = HarnessApp(cfg)
        self.app.start()
        if sam is not None:
            self.app.perception.use_provider(sam)
        self.second_camera = second_camera
        self.film: Path | None = None
        self.episode: MetaWorldEpisode | None = None
        self.session: Any = None
        self._contact_seen = False  # the benchmark does not say
        self._writer: Any = None
        self._done: list[HudStep] = []
        self._now, self._said = "", ""

    def reset(self, *, task_id: str, seed: int, **_: Any) -> dict[str, Any]:
        """Start LeRobot's episode ``seed`` of a task and return what the model gets to read."""
        if self.episode is None or self.episode.task != task_id:
            if self.episode is not None:
                self.episode.close()
            self.episode = MetaWorldEpisode(task_id)
        self.episode.reset(seed)
        attach(self.app, self.episode, second_camera=self.second_camera)
        if self.session is not None:
            self.app.testing.forget_session(self.session.session_id)
        self.session = self.app.testing.create_session(self.episode.instruction)
        self._done, self._now, self._said = [], "", ""
        if self.film is not None:
            self._start_film(self.film / "attempt.mp4")
        facing = self.session.model_snapshot()["model_facing"]
        return {
            "task_id": task_id,
            "objective": self.episode.instruction,
            "messages": facing["messages"],
            "tools": facing["tools"],
        }

    def step(self, tool_calls: list[dict[str, Any]], *, assistant_text: str = "", **_: Any) -> dict[str, Any]:
        """Run the model's tool calls one after the other."""
        assert self.episode is not None
        results: list[dict[str, Any]] = []
        self._said = assistant_text.split("<tool_call>")[0].strip()
        for call in tool_calls:
            self._now = tool_title(call["name"])
            self._frame()
            out = self.session.submit_tool_calls([call], assistant_text=assistant_text)
            results += out["results"]
            ok = bool(results[-1].get("ok"))
            self._done.append(HudStep(self._now, ok, self.episode.steps * self.episode.step_s))
            self._now = ""
            self._frame(FILM_FPS // 2)
        return {"results": results}

    def verify(self) -> dict[str, Any]:
        """LeRobot's own success test."""
        assert self.episode is not None
        won = self.episode.success
        outcome = "success" if won else "failure"
        self._frame(FILM_FPS * 2, outcome)
        reason = "solved" if won else "out of steps" if self.episode.over else "the model stopped before it was solved"
        return {
            "verification": {"outcome": outcome, "verified": True, "reason": reason},
            "outcome": outcome,
            "verified": True,
            "success": won,
            "classification": outcome,
            "telemetry": {},
            "robot_time_s": round(self.episode.steps * self.episode.step_s, 4),
        }

    # -- film ---------------------------------------------------------------- #

    def _start_film(self, path: Path) -> None:
        assert self.episode is not None
        self._writer = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24"]
            + ["-s", f"{FILM_WIDTH}x{FILM_WIDTH * 9 // 16}", "-r", str(FILM_FPS), "-i", "-", "-c:v", "libx264"]
            + ["-crf", "23", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
            stdin=subprocess.PIPE,
        )
        every = max(1, round(1.0 / (FILM_FPS * self.episode.step_s)))
        episode = self.episode
        episode.on_step = lambda: self._frame() if episode.steps % every == 0 else None
        self._frame(FILM_FPS)

    def _frame(self, times: int = 1, outcome: str = "pending") -> None:
        if self._writer is None or self.episode is None:
            return
        side = layout(FILM_WIDTH, 0)[0][1]
        hud = HudState(
            task=self.episode.instruction,
            seconds=self.episode.steps * self.episode.step_s,
            steps=[*self._done, *([HudStep(self._now)] if self._now else [])],
            said=self._said,
            note=f"LeRobot Meta-World, {self.episode.task}: step {self.episode.steps} of {MAX_STEPS}",
            outcome=outcome,
        )
        picture = draw_frame(
            hud, ("The camera of the benchmark", self.episode.picture(CAMERA, side, side)), [], FILM_WIDTH
        )
        self._writer.stdin.write(picture.tobytes() * times)

    def stop_filming(self) -> None:
        """Finish the video, also after an attempt that broke off."""
        writer, self._writer = self._writer, None
        if self.episode is not None:
            self.episode.on_step = lambda: None
        if writer is not None:
            writer.stdin.close()
            writer.wait()

    def close(self) -> None:
        """Release the benchmark and the app."""
        self.stop_filming()
        if self.episode is not None:
            self.episode.close()
        self.app.shutdown()


def benchmark_seed(_task: str, attempt: int) -> int:
    """The seed of LeRobot's episode number ``attempt``, counted from 0."""
    return FIRST_SEED + attempt


def benchmark_tasks() -> dict[str, list[str]]:
    """LeRobot's 50 tasks by difficulty."""
    from lerobot.sim.integrations.metaworld import DIFFICULTY_TO_TASKS

    return {group: list(DIFFICULTY_TO_TASKS[group]) for group in ("easy", "medium", "hard", "very_hard")}


def by_difficulty(summary: dict[str, Any]) -> dict[str, Any]:
    """Average success of the tasks in each of LeRobot's difficulty groups."""
    out = {}
    for group, names in benchmark_tasks().items():
        rates = [summary["tasks"][n]["success_rate"] for n in names if n in summary["tasks"]]
        if rates:
            out[group] = {"tasks": len(rates), "success_rate": round(float(np.mean(rates)), 4)}
    return out
