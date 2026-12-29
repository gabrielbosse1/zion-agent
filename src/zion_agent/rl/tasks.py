"""Robot-independent RL task definitions and reward functions.

Tasks reuse the existing MuJoCo simulation scenes (pick_place, sorting,
connector) and add a robot-agnostic reach task.  Task logic never references a
concrete robot, joint count or gripper layout: observations/actions come from
the selected ``MuJoCoEngine`` model and rewards use task-level object/target
geometry.

Ground-truth object poses are used **only** inside reward/termination
evaluation (the RL equivalent of a benchmark verifier).  They are never placed
in default policy observations; see ``zion_agent.rl.env`` for the explicit,
off-by-default privileged observation option.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class RewardConfig:
    """Weights for dense task-shaping rewards (evaluation-side only)."""

    reach_weight: float = 0.6
    grasp_weight: float = 0.8
    transport_weight: float = 1.2
    success_bonus: float = 5.0
    speed_bonus: float = 2.0  # added to a success, scaled by the unused fraction of the episode
    failure_penalty: float = 1.0  # the same at any step


@dataclass(frozen=True)
class TaskSpec:
    """Description of one robot-agnostic manipulation/reach task.

    Attributes:
        id: Task identifier.
        scene: Default simulation scene name.
        description: Human readable objective (no scripted solution).
        kind: ``pick_place`` | ``sorting`` | ``connector`` | ``reach``.
        object_names: Ground-truth body names involved in the task.
        targets: Optional fixed target positions ``{object: [x,y,z]}``; when
            empty targets are resolved from the scene (bin/server) or sampled
            at reset (reach).
        success_tolerance_m: Distance tolerance for task success.
        max_episode_steps: Default truncation horizon.
        reward: Dense reward weights.
        randomization: Default domain-randomization settings.
        include_goal_observation: Whether observations include a task goal
            vector (always true for ``reach``; target is the task input, not
            hidden object state).
    """

    id: str
    scene: str
    description: str
    kind: str
    object_names: tuple[str, ...] = ()
    targets: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    success_tolerance_m: float = 0.06
    max_episode_steps: int = 200
    reward: RewardConfig = field(default_factory=RewardConfig)
    randomization: dict[str, Any] = field(default_factory=dict)
    include_goal_observation: bool = False


_DEFAULT_RANDOMIZATION: dict[str, Any] = {
    "object_xy_m": 0.03,
    "object_yaw_rad": 3.141592653589793,
    "object_z_m": 0.0,
    "friction_scale": [0.75, 1.25],
    "mass_scale": [0.85, 1.15],
    "joint_noise_deg": 1.5,
}


TASKS: dict[str, TaskSpec] = {
    "reach": TaskSpec(
        id="reach",
        scene="pick_place",
        description="Move the end-effector TCP to a randomly sampled reachable target point.",
        kind="reach",
        object_names=(),
        success_tolerance_m=0.045,
        max_episode_steps=120,
        reward=RewardConfig(reach_weight=12.0, grasp_weight=0.0, transport_weight=0.0),
        randomization={"joint_noise_deg": 2.0},
        include_goal_observation=True,
    ),
    "reach_sorting": TaskSpec(
        id="reach_sorting",
        scene="sorting",
        description="Reach task in the object-sorting scene (target sampled from the robot workspace).",
        kind="reach",
        object_names=(),
        success_tolerance_m=0.045,
        max_episode_steps=120,
        reward=RewardConfig(reach_weight=12.0, grasp_weight=0.0, transport_weight=0.0),
        randomization={"joint_noise_deg": 2.0},
        include_goal_observation=True,
    ),
    "pick_place": TaskSpec(
        id="pick_place",
        scene="pick_place",
        description="Pick up the red cube and place it inside the green bin.",
        kind="pick_place",
        object_names=("red_cube",),
        success_tolerance_m=0.055,
        max_episode_steps=250,
        reward=RewardConfig(),
        randomization=dict(_DEFAULT_RANDOMIZATION),
    ),
    "pick_place_blue": TaskSpec(
        id="pick_place_blue",
        scene="pick_place",
        description="Pick up the blue block and place it inside the green bin.",
        kind="pick_place",
        object_names=("blue_block",),
        success_tolerance_m=0.055,
        max_episode_steps=250,
        reward=RewardConfig(),
        randomization=dict(_DEFAULT_RANDOMIZATION),
    ),
    "pick_place_yellow": TaskSpec(
        id="pick_place_yellow",
        scene="pick_place",
        description="Pick up the yellow cylinder and place it inside the green bin.",
        kind="pick_place",
        object_names=("yellow_cylinder",),
        success_tolerance_m=0.055,
        max_episode_steps=250,
        reward=RewardConfig(),
        randomization=dict(_DEFAULT_RANDOMIZATION),
    ),
    "sorting": TaskSpec(
        id="sorting",
        scene="sorting",
        description="Move each coloured object to its matching coloured target zone.",
        kind="sorting",
        object_names=("red_cube", "blue_block", "yellow_cylinder"),
        targets={
            "red_cube": (0.49, -0.16, 0.105),
            "blue_block": (0.49, 0.0, 0.105),
            "yellow_cylinder": (0.49, 0.16, 0.105),
        },
        success_tolerance_m=0.045,
        max_episode_steps=300,
        reward=RewardConfig(transport_weight=1.4),
        randomization=dict(_DEFAULT_RANDOMIZATION),
    ),
    "connector_insert": TaskSpec(
        id="connector_insert",
        scene="connector",
        description="Align and insert the Ethernet plug into a server port.",
        kind="connector",
        object_names=("ethernet_plug",),
        # Port 0 cavity centre in world coordinates (server body at [0.5,-0.04,0.1]).
        targets={"ethernet_plug": (0.4896, -0.17, 0.21)},
        success_tolerance_m=0.035,
        max_episode_steps=250,
        reward=RewardConfig(transport_weight=1.4),
        randomization={
            "object_xy_m": 0.015,
            "object_yaw_rad": 0.0,
            "object_z_m": 0.0,
            "friction_scale": [0.8, 1.2],
            "mass_scale": [0.9, 1.1],
            "joint_noise_deg": 1.5,
        },
    ),
}


def get_task(task_id: str) -> TaskSpec:
    """Return a task spec or raise ``KeyError`` with available ids."""
    key = str(task_id)
    if key not in TASKS:
        raise KeyError(f"Unknown RL task {task_id!r}. Available: {sorted(TASKS)}")
    return TASKS[key]


def object_positions(engine: Any) -> dict[str, np.ndarray]:
    """Ground-truth positions of scene objects (evaluation/reward use only)."""
    out: dict[str, np.ndarray] = {}
    try:
        for rec in engine.ground_truth_objects():
            name = str(rec.get("name", ""))
            if not name or name.startswith("__"):
                continue
            out[name] = np.asarray(rec.get("position_m", [0.0, 0.0, 0.0]), dtype=float)
    except Exception:
        pass
    return out


def resolve_targets(task: TaskSpec, engine: Any, rng: np.random.RandomState | None = None) -> dict[str, np.ndarray]:
    """Resolve task target positions for the current scene/robot.

    For ``pick_place`` the bin interior is read from the scene; for ``reach`` a
    reachable TCP point is sampled from the robot's forward kinematics.
    """
    if task.targets:
        return {k: np.asarray(v, dtype=float) for k, v in task.targets.items()}
    if task.kind == "pick_place":
        bin_pos = engine.body_position("bin")
        if bin_pos is None:
            bin_pos = [0.47, 0.22, 0.13]
        target = np.asarray(bin_pos, dtype=float) + np.array([0.0, 0.0, 0.035])
        return {name: target.copy() for name in task.object_names}
    if task.kind == "sorting":
        return {k: np.asarray(v, dtype=float) for k, v in task.targets.items()}
    return {}


def sample_reach_target(engine: Any, rng: np.random.RandomState) -> np.ndarray:
    """Sample a guaranteed-reachable TCP target via random valid joint configs."""
    limits = engine.get_joint_limits_deg()
    arm = list(engine.arm_joints)
    best = None
    for _ in range(40):
        q = {j: float(rng.uniform(*limits[j])) for j in arm}
        fk = engine.forward_kinematics(q)
        if fk.get("supported"):
            p = np.asarray(fk["position_m"], dtype=float)
            # Prefer targets above the table and within a sensible forward workspace.
            if p[2] > 0.08 and (best is None or p[0] > best[0]):
                best = p
                if 0.15 <= p[0] <= 0.55 and 0.10 <= p[2] <= 0.55:
                    return p
    if best is not None:
        return best
    return np.asarray([0.3, 0.0, 0.3], dtype=float)


def _norm_reach(dist: float, scale: float = 0.35) -> float:
    return float(np.exp(-max(0.0, dist) / max(scale, 1e-6)))


def task_progress(
    task: TaskSpec,
    *,
    tcp_position: np.ndarray,
    object_positions_now: dict[str, np.ndarray],
    initial_object_positions: dict[str, np.ndarray],
    targets: dict[str, np.ndarray],
    reach_target: np.ndarray | None = None,
    lifted: set[str] | None = None,
) -> dict[str, float]:
    """How far the task has come in this state, as weighted reach, grasp and transport terms.

    This is a pure function over privileged evaluation state; it is never
    exposed as a model-facing observation.
    """
    rw = task.reward
    terms = {"reach": 0.0, "grasp": 0.0, "transport": 0.0}
    if task.kind == "reach":
        target = reach_target if reach_target is not None else next(iter(targets.values()), None)
        if target is None:
            target = np.asarray([0.3, 0.0, 0.3], dtype=float)
        dist = float(np.linalg.norm(tcp_position - np.asarray(target, dtype=float)))
        terms["reach"] = rw.reach_weight * _norm_reach(dist, 0.25)
        return terms
    reach_sum = grasp_sum = transport_sum = 0.0
    n = max(1, len(task.object_names))
    for name in task.object_names:
        obj_now = object_positions_now.get(name)
        target = targets.get(name)
        if obj_now is None:
            continue
        dist_tcp = float(np.linalg.norm(tcp_position - obj_now))
        reach_sum += _norm_reach(dist_tcp, 0.22)
        init = initial_object_positions.get(name, obj_now)
        lift = float(obj_now[2] - init[2])
        grasp_sum += float(np.clip(lift / 0.10, 0.0, 1.0))
        if target is not None and (lifted is None or name in lifted):
            # Sliding or pushing an object along the table must not earn transport reward.
            dist_target = float(np.linalg.norm(obj_now - np.asarray(target, dtype=float)))
            transport_sum += _norm_reach(dist_target, 0.25)
    terms["reach"] = rw.reach_weight * (reach_sum / n)
    terms["grasp"] = rw.grasp_weight * (grasp_sum / n)
    terms["transport"] = rw.transport_weight * (transport_sum / n)
    return terms


def compute_reward(
    task: TaskSpec,
    *,
    progress: dict[str, float],
    previous_progress: dict[str, float],
    success: bool = False,
    failed: bool = False,
    time_left: float = 0.0,
) -> tuple[float, dict[str, float]]:
    """Reward of one step and its terms.

    Progress is paid once, when it is made, so waiting in a good state earns nothing. Only a
    success earns the speed bonus, scaled by ``time_left`` (the unused fraction of the episode).
    A failure costs the same at any step, so failing early never costs less.
    """
    rw = task.reward
    terms = {name: progress[name] - previous_progress[name] for name in progress}
    terms["success"] = rw.success_bonus if success else 0.0
    terms["speed"] = rw.speed_bonus * float(np.clip(time_left, 0.0, 1.0)) if success else 0.0
    terms["failure"] = -rw.failure_penalty if failed and not success else 0.0
    return float(sum(terms.values())), terms


def check_success(
    task: TaskSpec,
    *,
    tcp_position: np.ndarray,
    object_positions_now: dict[str, np.ndarray],
    targets: dict[str, np.ndarray],
    reach_target: np.ndarray | None = None,
    lifted: set[str] | None = None,
) -> bool:
    """Task success check using evaluation-side scene state."""
    tol = float(task.success_tolerance_m)
    if task.kind == "reach":
        target = reach_target if reach_target is not None else next(iter(targets.values()), None)
        if target is None:
            return False
        return float(np.linalg.norm(tcp_position - np.asarray(target, dtype=float))) <= tol
    if not task.object_names:
        return False
    for name in task.object_names:
        obj = object_positions_now.get(name)
        target = targets.get(name)
        if obj is None or target is None:
            return False
        if lifted is not None and name not in lifted:
            return False  # the task requires picking it up, not only sliding it there
        target = np.asarray(target, dtype=float)
        if task.kind == "pick_place":
            # XY containment in the bin with a released height band.
            if float(np.linalg.norm(obj[:2] - target[:2])) > tol:
                return False
            if not (0.095 <= float(obj[2]) <= 0.185):
                return False
        elif task.kind == "sorting":
            if float(np.linalg.norm(obj[:2] - target[:2])) > tol:
                return False
            if not (0.085 <= float(obj[2]) <= 0.15):
                return False
        elif task.kind == "connector":
            if float(np.linalg.norm(obj - target)) > tol:
                return False
        else:
            if float(np.linalg.norm(obj - target)) > tol:
                return False
    return True
