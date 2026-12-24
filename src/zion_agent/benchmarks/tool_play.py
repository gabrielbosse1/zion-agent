"""What every LeRobot benchmark needs to be played with this project's tools.

A benchmark brings an episode (its simulation, stepped only through its own actions), an arm behind the
normal robot interface and the names of its cameras. The rest is the same for all of them: the tools see
the cameras and the state of the arm, the model's calls run one after the other, and the benchmark's own
success test decides. Nothing here reads the state of a simulation.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from ..cameras.base import CameraError, CameraFrame, CameraSource
from ..robots.base import CommandResult, RobotInterface
from ..robots.system import RobotSystem
from ..testing.hud import HudState, HudStep, draw_frame, layout
from ..wording import tool_title

FIRST_SEED = 1000  # the default of LeRobot's evaluation
GRIPPER_STEPS = 30
FILM_WIDTH, FILM_FPS = 1280, 20


class BenchmarkEpisode(Protocol):
    """One attempt at one task."""

    task: str
    instruction: str
    steps: int
    max_steps: int
    success: bool
    on_step: Callable[[], None]

    @property
    def over(self) -> bool:
        """Solved, or out of steps. LeRobot ends the attempt at that moment too."""

    @property
    def step_s(self) -> float:
        """Simulated time of one step."""

    def reset(self, seed: int) -> None:
        """Start the episode that LeRobot gives this seed."""

    def lens(self, camera: str, width: int, height: int) -> dict[str, float]:
        """Pinhole model of a camera's picture."""

    def camera_pose(self, name: str) -> dict[str, Any]:
        """Where a camera is, in the frame of the robot."""

    def picture(self, camera: str, width: int, height: int) -> np.ndarray:
        """What a camera shows now."""

    def close(self) -> None:
        """Release the simulation."""


class BenchmarkArm(RobotInterface):
    """What the arms of all benchmarks have in common. A benchmark adds its state and its movements.

    Movements run at the benchmark's own speed, because the steps of an attempt are limited.
    """

    kind = "simulation"
    yields = True  # a hand that is blocked stays where it is and the movement ends
    jaw_m = 0.0  # between the open fingers
    near_enough = 0.0  # share of the opening within which a half-open gripper has arrived

    def __init__(self, episode: Any):
        super().__init__()
        self.episode = episode
        self._opening = 1.0  # wanted, from 0 to 1

    def _hold(self) -> None:
        """One step of the benchmark in which the hand stays where it is."""
        raise NotImplementedError

    # -- lifecycle ---------------------------------------------------------- #

    def connect(self) -> None:
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    def clock_s(self) -> float:
        return self.episode.steps * self.episode.step_s

    def advance(self, seconds: float) -> None:
        for _ in range(max(1, round(seconds / self.episode.step_s))):
            self._hold()

    def emergency_stop(self) -> None:
        self._estop.set()
        self._stop.set()

    def release_emergency_stop(self) -> None:
        self._estop.clear()

    def gripper_gap_m(self, open_percent: float) -> float:
        return self.jaw_m * min(100.0, max(0.0, float(open_percent))) / 100.0

    def gripper_percent_for_gap_m(self, gap_m: float) -> float:
        return min(100.0, max(0.0, float(gap_m) / self.jaw_m * 100.0))

    # -- motion ------------------------------------------------------------- #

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

    def set_gripper(
        self, open_percent: float, *, duration_s: float | None = None, timeout_s: float = 5.0
    ) -> CommandResult:
        self._begin_motion()
        self._opening = min(1.0, max(0.0, float(open_percent) / 100.0))
        start, last, still = self.clock_s(), self.episode.opening, 0
        for _ in range(GRIPPER_STEPS):
            self._hold()
            still = still + 1 if abs(self.episode.opening - last) < 5e-3 else 0
            last = self.episode.opening
            arrived = 0.0 < self._opening < 1.0 and abs(last - self._opening) < self.near_enough
            if still >= 4 or arrived or self.episode.over:
                break
        reached = abs(last - self._opening) < max(0.05, self.near_enough)
        return self._finished(
            start, True, "Gripper at the wanted opening." if reached else "The fingers stopped at something."
        )

    def stream_gripper(self, open_percent: float, duration_s: float) -> CommandResult:
        self._begin_motion()
        self._opening = min(1.0, max(0.0, float(open_percent) / 100.0))
        self.advance(duration_s)
        return self._streamed()


class BenchmarkCamera(CameraSource):
    """A camera of the benchmark: colour only, with a known lens and place."""

    kind = "benchmark"
    supports_depth = False

    def __init__(self, episode: BenchmarkEpisode, robot_id: str, camera_name: str, alias: str, size: int):
        self.episode, self.robot_id, self.camera_name, self.size = episode, robot_id, camera_name, size
        self.camera_id, self.alias = f"{robot_id.rsplit('/', 1)[-1]}:{camera_name}", alias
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
            "fps": round(1.0 / self.episode.step_s, 1),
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


def attach(app: Any, arm: RobotInterface, cameras: list[BenchmarkCamera]) -> None:
    """Make the benchmark the robot of a started app that has none selected."""
    arm.connect()
    app.robot_system = RobotSystem([("main", arm)], robot_id=arm.robot_id)
    app.robots, app.robot, app.engine = app.robot_system.robots, arm, None
    for camera in cameras:
        camera.connect()
    app.cameras._sources = {camera.camera_id: camera for camera in cameras}
    app.perception.clear_last_result(reason="a new attempt")


class BenchmarkToolEnvironment:
    """Benchmark tasks for :func:`~zion_agent.training.task_eval.evaluate_tasks`, one attempt at a time.

    Args:
        data_dir: Where the app keeps pictures and logs.
        sam: SAM 3.1 for ``localize_object``. Without it a colour segmenter answers, which is only for tests.
    """

    name = ""  # of the benchmark, for the video
    table_height_m = 0.0  # known since the robot was set up, like the place of the cameras
    picture_px: int | None = None  # side of the pictures; None keeps the app's size, at most 240 here
    lowest_m: float | None = None  # what the hand may be lowered to; None keeps the app's own limit

    def __init__(self, data_dir: str | Path, sam: Any = None):
        from ..app import HarnessApp
        from ..config import AppConfig

        cfg = AppConfig()
        cfg.robot, cfg.vla.backend, cfg.perception.provider = "none", "none", "fallback"
        cfg.perception.table_height_m = self.table_height_m
        cfg.perception.pair_cameras = True  # these cameras have no depth
        if self.picture_px is not None:
            cfg.cameras.width = cfg.cameras.height = self.picture_px
        if self.lowest_m is not None:
            cfg.safety.table_safety_z_m = self.lowest_m
        cfg.storage.data_dir, cfg.storage.config_file = str(data_dir), str(Path(data_dir) / "config.yaml")
        self.app = HarnessApp(cfg)
        self.app.start()
        if sam is not None:
            self.app.perception.use_provider(sam)
        self.film: Path | None = None
        self.episode: BenchmarkEpisode | None = None
        self.session: Any = None
        self._contact_seen = False  # the benchmark does not say
        self._writer: Any = None
        self._done: list[HudStep] = []
        self._now, self._said = "", ""

    def start(self, task: str) -> BenchmarkEpisode:
        """Open one task of the benchmark."""
        raise NotImplementedError

    def robot(self) -> tuple[RobotInterface, list[BenchmarkCamera]]:
        """The arm at the start of an attempt and the cameras that the tools may use."""
        raise NotImplementedError

    def pictures(self, side: int) -> list[tuple[str, np.ndarray]]:
        """What the video shows, each with its caption. The first is the large one, ``side`` pixels high."""
        raise NotImplementedError

    def reset(self, *, task_id: str, seed: int, **_: Any) -> dict[str, Any]:
        """Start LeRobot's episode ``seed`` of a task and return what the model gets to read."""
        if self.episode is None or self.episode.task != task_id:
            if self.episode is not None:
                self.episode.close()
            self.episode = self.start(task_id)
        self.episode.reset(seed)
        attach(self.app, *self.robot())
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
        hud = HudState(
            task=self.episode.instruction,
            seconds=self.episode.steps * self.episode.step_s,
            steps=[*self._done, *([HudStep(self._now)] if self._now else [])],
            said=self._said,
            note=f"LeRobot {self.name}, {self.episode.task}: step {self.episode.steps} of {self.episode.max_steps}",
            outcome=outcome,
        )
        main, *others = self.pictures(layout(FILM_WIDTH, 0)[0][1])
        picture = draw_frame(hud, main, list(others), FILM_WIDTH)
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
