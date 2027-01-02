"""Small differences between episodes, so a policy learns to adapt instead of memorising a scene.

Every value is drawn from the episode's seed: the same seed gives the same episode, and all
rollouts of one GRPO group face the same problem. Some episodes stay as recorded, and the others
differ by centimetres and degrees, because a task that can no longer be solved teaches nothing.

The variation belongs to the scene and its cameras. It never reaches the model as text: the policy
finds out from the tools, as with a real robot, that a camera has no depth or a cable lies elsewhere.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..mathutil import quat_mul
from ..rng import generator

# A change may press things into each other by this much more than before; otherwise it is halved.
MAX_EXTRA_OVERLAP_M = 0.001
HALVINGS = 3
# After it has come to rest, the target may be this far from its usual place. Bent cables carry a plug furthest.
MAX_DISTANCE_M = 0.06
MAX_HEIGHT_CHANGE_M = 0.015
SETTLE_S, SETTLE_CABLE_S = 0.1, 0.6


@dataclass(frozen=True)
class VariationSettings:
    """How much episodes may differ. Zero everywhere gives the recorded scene."""

    clean_episodes: float = 0.0
    move_m: float = 0.0
    cable_bend_deg: float = 0.0
    start_noise_deg: float = 0.0
    camera_shift_m: float = 0.0
    camera_turn_deg: float = 0.0
    camera_place_error_m: float = 0.0
    no_depth_episodes: float = 0.0
    some_depth_episodes: float = 0.0
    depth_noise_m: float = 0.0
    depth_scale_error: float = 0.0
    depth_dropout: float = 0.0
    # Degraded-capability randomization: shares of episodes where the tools see no gripper force
    # (or a biased/noisy one) or report no collision model, as on the physical robots. The reward
    # side always keeps the true forces. Zero everywhere keeps the clean recorded scene.
    no_force_episodes: float = 0.0
    no_collision_episodes: float = 0.0
    force_offset_n: float = 0.0  # constant bias (±) added to the reported gripper force
    force_noise_n: float = 0.0  # per-read noise (σ) on the reported gripper force


@dataclass(frozen=True)
class CameraChange:
    """What is different about one camera. Shifts are along its own axes: right, up, back."""

    depth: bool = True
    shift_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    turn_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class Variation:
    """Everything that is different in one episode."""

    seed: int
    clean: bool
    shift_m: tuple[float, float]
    cameras: dict[str, CameraChange]
    settings: VariationSettings
    # Degraded capabilities drawn for this episode (see VariationSettings). False/0 on clean ones.
    no_force: bool = False
    no_collision: bool = False
    force_offset_n: float = 0.0
    force_noise_n: float = 0.0

    def summary(self) -> dict[str, Any]:
        """For logs and the training history, never for the model."""
        return {
            "clean": self.clean,
            "shift_m": [round(v, 4) for v in self.shift_m],
            "without_depth": sorted(name for name, c in self.cameras.items() if not c.depth),
            "cameras": len(self.cameras),
            "without_force": self.no_force,
            "without_collision_model": self.no_collision,
            "force_offset_n": round(self.force_offset_n, 4),
            "force_noise_n": round(self.force_noise_n, 4),
        }


def draw(seed: int, cameras: list[str], settings: VariationSettings) -> Variation:
    """Choose the variation of one episode."""
    kind = generator(seed, "variation", "kind")
    clean = bool(kind.random() < settings.clean_episodes)
    names = sorted(cameras)
    if clean:
        return Variation(seed, True, (0.0, 0.0), {n: CameraChange() for n in names}, VariationSettings())
    place = generator(seed, "variation", "place").uniform(-settings.move_m, settings.move_m, 2)

    chance, blind = float(kind.random()), set()
    if chance < settings.no_depth_episodes:
        blind = set(names)
    elif chance < settings.no_depth_episodes + settings.some_depth_episodes and len(names) > 1:
        # At least one camera without depth and at least one that still has it.
        count = int(kind.integers(1, len(names)))
        blind = {str(n) for n in kind.choice(names, size=count, replace=False)}

    changes = {}
    for name in names:
        rng = generator(seed, "variation", "camera", name)
        side, up, back = rng.uniform(-1.0, 1.0, 3) * settings.camera_shift_m * np.array([1.0, 0.5, 0.5])
        turn = rng.uniform(-settings.camera_turn_deg, settings.camera_turn_deg, 3)
        changes[name] = CameraChange(
            name not in blind,
            (float(side), float(up), float(back)),
            (float(turn[0]), float(turn[1]), float(turn[2])),
        )
    degraded = generator(seed, "variation", "degraded")
    return Variation(
        seed,
        False,
        (float(place[0]), float(place[1])),
        changes,
        settings,
        no_force=bool(kind.random() < settings.no_force_episodes),
        no_collision=bool(kind.random() < settings.no_collision_episodes),
        force_offset_n=float(degraded.uniform(-settings.force_offset_n, settings.force_offset_n)),
        force_noise_n=float(settings.force_noise_n),
    )


def _overlap(engine: Any) -> float:
    """How far all bodies of the scene are pressed into each other, in metres."""
    data = engine.data
    return float(sum(max(0.0, -float(data.contact[i].dist)) for i in range(int(data.ncon))))


class SceneVariation:
    """Applies the physical part of variations to one simulation, and takes it back."""

    def __init__(self, engine: Any):
        self.engine = engine
        self._mounts: dict[int, np.ndarray] = {}

    def restore(self) -> None:
        """Put moved mounts back. The simulation's own reset does the rest: it does not know the model changed."""
        with self.engine.lock:
            for body, position in self._mounts.items():
                self.engine.model.body_pos[body] = position
            self._mounts.clear()

    def _chain(self, body: str) -> tuple[list[int], list[int]]:
        """The bodies from ``body`` up to the one that stands in the world, and all joints between."""
        import mujoco

        model = self.engine.model
        bodies, joints = [], []
        at = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body))
        while at > 0:
            bodies.append(at)
            first = int(model.body_jntadr[at])
            joints += [first + k for k in range(int(model.body_jntnum[at]))]
            at = int(model.body_parentid[at])
        return bodies, joints

    def _try(self, change: Any) -> None:
        """Apply ``change(share)`` with the largest share that does not press things into each other."""
        import mujoco

        engine = self.engine
        with engine.lock:
            mujoco.mj_forward(engine.model, engine.data)
            before, qpos = _overlap(engine), engine.data.qpos.copy()
            share = 1.0
            for _ in range(HALVINGS):
                change(share)
                mujoco.mj_forward(engine.model, engine.data)
                if _overlap(engine) <= before + MAX_EXTRA_OVERLAP_M:
                    return
                engine.data.qpos[:] = qpos
                share /= 2
            change(0.0)
            mujoco.mj_forward(engine.model, engine.data)

    def move(self, body: str, variation: Variation) -> bool:
        """Move an object, a cable with its far end, or a mounted part with its base, and let it come to rest.

        Returns False when it ended up too far away, so the caller must reset the scene. A part without any joint, such as a card in its slot, stays:
        moved alone it would leave the slot that it belongs to.
        """
        import mujoco

        model, data = self.engine.model, self.engine.data
        bodies, joints = self._chain(body)
        shift = np.array([*variation.shift_m, 0.0])
        if not joints or not (shift.any() or variation.settings.cable_bend_deg):
            return True
        kinds = {j: int(model.jnt_type[j]) for j in joints}
        free = [j for j, kind in kinds.items() if kind == int(mujoco.mjtJoint.mjJNT_FREE)]
        balls = [j for j, kind in kinds.items() if kind == int(mujoco.mjtJoint.mjJNT_BALL)]
        rest, before = data.qpos.copy(), data.xpos[bodies[0]].copy()
        if free:
            address = int(model.jnt_qposadr[free[0]])

            def change(share: float) -> None:
                data.qpos[address : address + 3] = rest[address : address + 3] + share * shift

            self._try(change)
            return self._rested(bodies[0], before, SETTLE_S)

        mount = bodies[-1]
        home = self._mounts.setdefault(mount, model.body_pos[mount].copy())
        # Many small bends add up like a random walk, so each is smaller than the whole.
        spread = math.radians(variation.settings.cable_bend_deg) / math.sqrt(max(1, len(balls)))
        bends = generator(variation.seed, "variation", "cable").normal(0.0, spread, (len(balls), 3))

        def change_mounted(share: float) -> None:
            model.body_pos[mount] = home + share * shift
            for joint, bend in zip(balls, bends, strict=True):
                angle = float(np.linalg.norm(bend)) * share
                axis = bend / max(float(np.linalg.norm(bend)), 1e-9)
                turn = np.array([math.cos(angle / 2), *(axis * math.sin(angle / 2))])
                at = int(model.jnt_qposadr[joint])
                data.qpos[at : at + 4] = quat_mul(rest[at : at + 4], turn)

        self._try(change_mounted)
        return self._rested(bodies[0], before, SETTLE_CABLE_S if balls else SETTLE_S)

    def _rested(self, body: int, before: np.ndarray, seconds: float) -> bool:
        """Let the scene settle, and say whether the target is still near its usual place."""
        self.engine.settle(seconds)
        moved = self.engine.data.xpos[body] - before
        return bool(np.linalg.norm(moved[:2]) <= MAX_DISTANCE_M and abs(moved[2]) <= MAX_HEIGHT_CHANGE_M)

    def move_arms(self, variation: Variation) -> None:
        """Let every arm start a few degrees away from its usual pose."""
        if self.engine is None:
            raise RuntimeError("SceneVariation has no simulation engine: the simulation did not start")
        spread = variation.settings.start_noise_deg
        if spread <= 0:
            return
        engine = self.engine
        for arm in engine.arm_names:
            rng = generator(variation.seed, "variation", "arm", arm)
            with engine.arm_context(arm):
                joints = list(engine.arm_joints)
                now = engine.get_joint_positions_deg()
                noise = dict(zip(joints, rng.uniform(-spread, spread, len(joints)), strict=True))
                self._try(lambda share: engine.set_joint_state({j: now[j] + share * noise[j] for j in joints}))  # noqa: B023


def set_cameras(app: Any, variation: Variation | None) -> None:
    """Give every simulated camera its variation, or its usual behaviour with ``None``."""
    from ..cameras.depth_error import DepthError
    from ..cameras.sim import CameraVariation, SimCameraSource
    from ..tools.visual_grasp import forget_cameras

    forget_cameras(app.cameras)

    for camera in app.cameras.list_cameras():
        name = camera["camera_id"]
        source = app.cameras.get_source(name)
        if not isinstance(source, SimCameraSource):
            continue
        if variation is None or variation.clean:
            source.set_variation(None)
            source.set_depth_error(None)
            continue
        cfg, change = variation.settings, variation.cameras[name]
        source.set_variation(
            CameraVariation(
                depth=change.depth,
                shift_m=change.shift_m,
                turn_deg=change.turn_deg,
                place_error_m=cfg.camera_place_error_m,
                seed=variation.seed,
            )
        )
        noisy = change.depth and (cfg.depth_noise_m or cfg.depth_scale_error or cfg.depth_dropout)
        source.set_depth_error(
            DepthError(variation.seed, cfg.depth_noise_m, cfg.depth_scale_error, cfg.depth_dropout) if noisy else None
        )
