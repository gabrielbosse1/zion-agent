"""LeRobot's RoboCasa benchmark, played with this project's tools.

:class:`RoboCasaArm` turns the calls of the movement tools into the benchmark's own actions, so kitchens,
start states, step limits and success tests stay LeRobot's (``lerobot.sim.integrations.robocasa``).

RoboCasa needs an older MuJoCo than this project, so it runs in its own Python environment, behind the
process that also runs LeRobot (``lerobot_bridge/worker/zion_robocasa.py``).

What the agent gets is what a policy gets there: the pictures of the two cameras beside the arm and of the
one on the hand, the pose of the hand and the opening of the fingers. As on a real robot that was set up
once, it also knows its joints, the lens and place of its cameras, and the height of the worktops, which is
the same in every kitchen. Object positions, depth and the success test are never given.

The arm stands on a mobile base. It is not driven here, so :data:`TASKS` lists tasks within reach.

Frame: X forward, Y left, Z up, with the origin at the base of the arm, 0.7 m above the floor.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from ..lerobot_bridge.client import LeRobotWorker, WorkerError
from ..mathutil import mat_to_quat, quat_to_mat
from ..robots.base import CommandResult, Pose, RobotError, RobotState
from ..robots.kinematics import IKResult
from .tool_play import BenchmarkArm, BenchmarkCamera, BenchmarkToolEnvironment

TASKS = (  # on the worktop, within reach, and startable with the objects that LeRobot's setup downloads
    "TurnOnElectricKettle",
    "TurnOnSinkFaucet",
    "TurnOnToaster",
    "CloseToasterOvenDoor",
    "CloseStandMixerHead",
    "PickPlaceCounterToSink",
)
CAMERA_NAMES = {  # LeRobot's three cameras, and what the tools call them
    "robot0_agentview_right": "overhead",  # sees more past the arm where that starts
    "robot0_agentview_left": "side",
    "robot0_eye_in_hand": "wrist",
}
PICTURE = 512  # LeRobot asks for 256 unless --env.observation_width says otherwise
WORKTOP_M, FLOOR_M = 0.22, -0.7
JAW_M = 0.08
ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 8))
STEP_M, STEP_RAD = 0.05, 0.5  # a full action moves the hand's target this far
GAIN = 2.0  # the hand covers only part of an action's way within its step
GRIPPER_STEP = 0.1  # one action moves the target of the fingers by this share of their way
ARRIVED_M, ARRIVED_RAD = 0.004, 0.04
STILL_M, STILL_STEPS = 0.001, 8  # moving less than this for so long, something blocks the hand
LOST_STEPS = 30  # after a long way the arm sways for up to a second, so coming no nearer takes longer to tell
RESET_S = 900.0  # the first start of a kitchen also loads its files


class RoboCasaEpisode:
    """One attempt at one task, stepped only through the benchmark's actions."""

    def __init__(self, task: str, worker: LeRobotWorker):
        self.task, self.instruction, self._worker = task, "", worker
        self.steps, self.max_steps, self.success, self._ended = 0, 0, False, False
        self.step_s = 0.05
        self.limits_deg: list[list[float]] = []
        self.state: dict[str, Any] = {}
        self.on_step: Callable[[], None] = lambda: None

    @property
    def over(self) -> bool:
        """Solved, or out of steps. LeRobot ends the attempt at that moment too."""
        return self.success or self._ended or self.steps >= self.max_steps

    def reset(self, seed: int) -> None:
        """Start the episode that LeRobot gives this seed."""
        start = self._worker.call("robocasa_reset", task=self.task, seed=int(seed), timeout_s=RESET_S)
        self.instruction, self.max_steps, self.step_s = start["instruction"], start["max_steps"], start["step_s"]
        self.limits_deg, self.state = start["limits_deg"], start["state"]
        self.steps, self.success, self._ended = 0, False, False

    def step(self, move: np.ndarray, turn: np.ndarray, close: bool) -> None:
        """One of the benchmark's steps: ``move`` and ``turn`` along the axes of the base, from -1 to 1."""
        if self.over:
            raise RobotError("attempt_over", "The attempt is over, so the arm no longer moves. Stop here.")
        # Base motion (4), base or arm, hand position (3), hand rotation (3), fingers
        action = np.concatenate([np.zeros(4), [-1.0], move, turn, [1.0 if close else -1.0]])
        done = self._worker.call("robocasa_step", action=np.clip(action, -1.0, 1.0), timeout_s=60.0)
        self.steps += 1
        self.state, self.success, self._ended = done["state"], done["success"], done["over"]
        self.on_step()

    @property
    def tcp(self) -> np.ndarray:
        """The point between the fingertips."""
        return np.asarray(self.state["position"])

    @property
    def rotation(self) -> np.ndarray:
        """Of the hand: it points along X, its fingers move along Y."""
        return np.asarray(self.state["rotation"])

    @property
    def opening(self) -> float:
        """How far the gripper is open, from 0 (fingers touch) to 1."""
        return float(np.clip(self.state["gap_m"] / JAW_M, 0.0, 1.0))

    def solve(self, position: Any, rotation: Any, start_deg: Any, tolerance: list[float], tries: int) -> dict[str, Any]:
        """Joint angles for a pose of the hand, from the geometry of the arm alone."""
        return self._worker.call(
            "robocasa_solve", position=np.asarray(position, dtype=float), rotation=rotation,
            start_deg=np.asarray(start_deg, dtype=float), tolerance=tolerance, iterations=tries, timeout_s=60.0,
        )  # fmt: skip

    def lens(self, camera: str, width: int, height: int) -> dict[str, float]:
        """Pinhole model of a camera's picture."""
        angle = math.radians(self._worker.call("robocasa_camera", name=camera)["fovy_deg"])
        f = 0.5 * height / math.tan(angle / 2.0)
        return {"width": width, "height": height, "fx": f, "fy": f, "cx": width / 2.0, "cy": height / 2.0}

    def camera_pose(self, name: str) -> dict[str, Any]:
        """Where a camera is now. The one on the hand moves with it."""
        camera = self._worker.call("robocasa_camera", name=name)
        return {
            "position_m": camera["position"].tolist(),
            "quaternion_wxyz": mat_to_quat(camera["rotation"]).tolist(),
            "frame_convention": "opengl_camera_to_world",
        }

    def picture(self, camera: str, width: int, height: int) -> np.ndarray:
        """What a camera shows now."""
        return self._worker.call("robocasa_picture", name=camera, width=width, height=height, timeout_s=60.0)

    def close(self) -> None:
        """Release the kitchen."""
        try:
            self._worker.call("robocasa_close", start=False, timeout_s=60.0)
        except WorkerError:
            pass  # it is gone already


class RoboCasaArm(BenchmarkArm):
    """The benchmark's Panda arm behind the normal robot interface.

    The benchmark moves the hand, in any direction and around any axis, and opens or closes the fingers.
    It takes no joint angles, and nothing reports a force.
    """

    robot_id, name = "sim://panda/robocasa", "Panda (RoboCasa)"
    jaw_m = JAW_M
    near_enough = 0.75 * GRIPPER_STEP
    episode: RoboCasaEpisode

    def __init__(self, episode: RoboCasaEpisode):
        super().__init__(episode)
        self._opening = self._sent = episode.opening
        self._stay()

    def _stay(self) -> None:
        """From now on the hand is wanted where it is."""
        self._at, self._turned = self.episode.tcp, self.episode.rotation

    # -- introspection ------------------------------------------------------ #

    def get_info(self) -> dict[str, Any]:
        return {
            "robot_id": self.robot_id,
            "name": self.name,
            "kind": self.kind,
            "model": "Franka Panda",
            "transport": "LeRobot RoboCasa benchmark",
            "supports_cartesian": True,
            "cameras": list(CAMERA_NAMES),
            "workspace": {"x_m": [0.2, 0.85], "y_m": [-0.6, 0.6], "z_m": [-0.6, 1.0], "table_z_m": WORKTOP_M},
            "notes_list": [
                f"The kitchen worktop is at z = {WORKTOP_M} m and the floor at z = {FLOOR_M} m. The robot stays "
                "where it stands. Move the hand with move_linear, move_relative or move_to_pose. There are no "
                "joint commands, no home position and no force sensing.",
            ],
        }

    def normalize_joint_name(self, name: str) -> str:
        key = str(name).strip().lower().replace("_", "")
        key = f"joint{key[1:]}" if key[:1] == "j" and key[1:].isdigit() else key
        if key not in (*ARM_JOINTS, "gripper"):
            raise RobotError("invalid_joint", f"Unknown joint {name!r}. Joints: {', '.join(ARM_JOINTS)}, gripper")
        return key

    def get_joint_limits(self) -> dict[str, tuple[float, float]]:
        arm = {j: (float(lo), float(hi)) for j, (lo, hi) in zip(ARM_JOINTS, self.episode.limits_deg, strict=True)}
        return arm | {"gripper": (0.0, 270.0)}

    def get_capabilities(self) -> Any:
        capabilities = super().get_capabilities()
        capabilities.control_modes = ["cartesian", "gripper"]
        capabilities.supports_trajectory = False
        capabilities.end_effector.update(jaw_gap_closed_m=0.0, jaw_gap_travel_m=JAW_M, max_width_m=JAW_M)
        return capabilities

    def get_state(self) -> RobotState:
        if not self._connected:
            raise RobotError("not_connected", f"{self.name} is not connected.")
        opening = self.episode.opening * 100.0
        joints = dict(zip(ARM_JOINTS, map(float, self.episode.state["joints_deg"]), strict=True))
        return RobotState(
            ts=time.time(),
            joint_positions_deg=joints | {"gripper": self.gripper_percent_to_raw(opening)},
            gripper_open_percent=opening,
            tcp_pose=Pose(self.episode.tcp.tolist(), mat_to_quat(self.episode.rotation).tolist()),
            estop_latched=self.estop_latched,
            sim_time=self.clock_s(),
        )

    # -- motion ------------------------------------------------------------- #

    def _way(self) -> tuple[np.ndarray, np.ndarray]:
        """What is missing to the wanted pose: metres, and axis times angle."""
        return self._at - self.episode.tcp, rotation_vector(self._turned @ self.episode.rotation.T)

    def _hold(self) -> None:
        """One step towards the wanted pose. Without a pull the hand would sink under what it carries."""
        if self.stop_requested:
            raise RobotError("stopped", "Motion was stopped.")
        way, turn = self._way()
        move, turn = GAIN * way / STEP_M, GAIN * turn / STEP_RAD
        # The benchmark knows only opening and closing, so another opening is held by going to and fro.
        close = self._opening <= 0.0 or (self._opening < 1.0 and self._sent > self._opening)
        self._sent = min(1.0, max(0.0, self._sent + (-GRIPPER_STEP if close else GRIPPER_STEP)))
        self.episode.step(move / max(1.0, float(np.abs(move).max())), turn / max(1.0, float(np.abs(turn).max())), close)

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
        self._at = np.asarray(position_m, dtype=float).reshape(3)
        self._turned = self.episode.rotation if quaternion_wxyz is None else quat_to_mat(quaternion_wxyz)
        start, best, since, still = self.clock_s(), math.inf, 0, 0
        while True:
            way, turn = self._way()
            distance, angle = float(np.linalg.norm(way)), float(np.linalg.norm(turn))
            details = {"position_error_m": round(distance, 4), "rotation_error_rad": round(angle, 4)}
            if distance <= ARRIVED_M and angle <= ARRIVED_RAD:
                return self._finished(start, True, "Target reached.", **details)
            if self.episode.over:
                if self.clock_s() == start:
                    self._hold()  # says that the attempt is over
                return self._finished(start, self.episode.success, "The attempt ended during this movement.", **details)
            missing = distance + 0.1 * angle
            since = 0 if missing < best - 5e-4 else since + 1
            best = min(best, missing)
            if since >= LOST_STEPS or still >= STILL_STEPS:
                self._stay()
                return self._finished(
                    start, False, f"The hand stopped {distance * 1000:.0f} mm and {math.degrees(angle):.0f} degrees "
                    "before the target: something blocks it, or the target is outside its range.", **details,
                )  # fmt: skip
            before = way, turn
            self._hold()
            moved = float(np.linalg.norm(self._way()[0] - before[0]) + 0.1 * np.linalg.norm(self._way()[1] - before[1]))
            still = still + 1 if moved < STILL_M else 0

    def solve_ik(
        self,
        position_m: list[float],
        quaternion_wxyz: list[float] | None = None,
        *,
        q_init_deg: dict[str, float] | list[float] | None = None,
        **ik_options: Any,
    ) -> IKResult:
        start = list(self.episode.state["joints_deg"])
        if isinstance(q_init_deg, dict):
            start = [q_init_deg.get(joint, now) for joint, now in zip(ARM_JOINTS, start, strict=True)]
        elif q_init_deg is not None:
            start = list(q_init_deg)
        tolerance = [
            float(ik_options.get("position_tolerance_m") or ARRIVED_M),
            float(ik_options.get("rotation_tolerance_rad") or ARRIVED_RAD),
        ]
        rotation = None if quaternion_wxyz is None else quat_to_mat(quaternion_wxyz)
        found = self.episode.solve(position_m, rotation, start, tolerance, int(ik_options.get("max_iterations") or 60))
        return IKResult(
            converged=found["converged"],
            joint_positions_deg=dict(zip(ARM_JOINTS, map(float, found["joints_deg"]), strict=True)),
            position_error_m=found["position_error_m"],
            rotation_error_rad=found["rotation_error_rad"],
            iterations=found["iterations"],
            message="reachable" if found["converged"] else "The arm cannot bring its hand there.",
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


def rotation_vector(matrix: np.ndarray) -> np.ndarray:
    """Axis times angle of a rotation, the short way round."""
    w, *axis = mat_to_quat(matrix)
    length = float(np.linalg.norm(axis))
    if length < 1e-9:
        return np.zeros(3)
    angle = 2.0 * math.atan2(length, abs(w))
    return np.asarray(axis) * math.copysign(angle / length, w)


class RoboCasaToolEnvironment(BenchmarkToolEnvironment):
    """RoboCasa's tasks, played with the tools.

    Args:
        data_dir: Where the app keeps pictures and logs.
        sam: SAM 3.1 for ``localize_object``.
        python: Python of the environment in which LeRobot and RoboCasa are installed.
    """

    name = "RoboCasa"
    table_height_m = WORKTOP_M
    picture_px = PICTURE
    lowest_m = FLOOR_M + 0.05
    episode: Any

    def __init__(self, data_dir: str | Path, sam: Any = None, *, python: str = ""):
        super().__init__(data_dir, sam)
        self.worker = LeRobotWorker(
            python, log_path=Path(data_dir) / "robocasa.log", min_free_memory_mb=6000, idle_stop_s=0.0
        )

    def start(self, task: str) -> RoboCasaEpisode:
        return RoboCasaEpisode(task, self.worker)

    def robot(self) -> tuple[RoboCasaArm, list[BenchmarkCamera]]:
        arm = RoboCasaArm(self.episode)
        return arm, [
            BenchmarkCamera(self.episode, arm.robot_id, n, alias, PICTURE) for n, alias in CAMERA_NAMES.items()
        ]

    def pictures(self, side: int) -> list[tuple[str, np.ndarray]]:
        captions = {
            "overhead": "Camera right of the arm",
            "side": "Camera left of the arm",
            "wrist": "Camera on the hand",
        }
        size = [side, side // 2, side // 2]
        return [
            (captions[alias], self.episode.picture(name, s, s))
            for (name, alias), s in zip(CAMERA_NAMES.items(), size, strict=True)
        ]

    def close(self) -> None:
        super().close()
        self.worker.close()
