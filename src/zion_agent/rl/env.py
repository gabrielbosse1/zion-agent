"""Robot-agnostic Gymnasium-style RL environments over the MuJoCo scenes.

Each environment wraps a :class:`~zion_agent.sim.engine.MuJoCoEngine` for a
selected scene and robot model.  Actions are normalized joint targets/deltas
adapted automatically to the robot's DOF, actuator types and optional gripper;
observations contain robot proprioception, TCP pose/velocity, optional camera
RGB-D and optional task-goal vectors.  Rewards and termination are computed by
the robot-independent task definitions in :mod:`zion_agent.rl.tasks`.

No scripted solutions, demonstrations or hard-coded action sequences exist
here: an RL policy must discover task-solving behavior by interacting with the
environment.  Ground-truth object poses are used only inside reward/verifier
evaluation and are excluded from default observations.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..harness.contracts import select_cameras
from ..mathutil import quat_mul
from .dm_control_env import PREFIX as DM_CONTROL
from .dm_control_env import SUITE_TASKS, DMControlEnv
from .dm_control_env import is_available as dm_control_available
from .metaworld_env import PREFIX as METAWORLD
from .metaworld_env import MetaWorldEnv
from .spaces import Box, DictSpace, Space
from .tasks import (
    TaskSpec,
    check_success,
    get_task,
    object_positions,
    resolve_targets,
    sample_reach_target,
    task_progress,
)
from .tasks import compute_reward as _compute_task_reward


class RobotAgnosticRLEnv:
    """Single-scene, robot-agnostic RL environment (Gymnasium-style API).

    Args:
        scene: Scene id; defaults to the task's scene.
        task: Task id in :data:`zion_agent.rl.tasks.TASKS`.
        robot_model: ``rebot_b601_rs`` or any MuJoCo Menagerie model id.
        mounts: Optional explicit robot mount list (passed to ``MuJoCoEngine``).
        engine: Optional pre-built ``MuJoCoEngine`` (scene/robot must match).
        width / height: Camera render resolution used for visual observations.
        include_camera: Add camera RGB images to observations.
        camera_names: Cameras to include (defaults to the engine's cameras,
            preferring ``overhead_rgb`` and ``wrist_rgb``).
        include_depth: Include metric depth maps with camera observations.
        include_privileged_state: Explicitly add ground-truth object positions
            to observations for research/benchmark use.  Off by default; such
            observations are privileged simulator state and must not be used by
            the harness model-facing tools.
        action_mode: ``joint_delta`` (default), ``joint_target`` or ``tcp_delta``, which moves the
            tool point in the arm's base frame and leaves the joints to its Jacobian.
        action_scale_deg: Maximum arm joint delta per step for ``joint_delta`` and ``tcp_delta``.
        action_scale_m: Maximum tool point movement per axis and step for ``tcp_delta``.
        control_dt: Simulated seconds advanced per environment step.
        frame_skip: Optional explicit physics substeps per step (overrides
            ``control_dt``).
        max_episode_steps: Override task truncation horizon.
        randomize: Enable domain randomization on reset.
        seed: Optional initial RNG seed.
        position_error_m: How wrong the observed goal is, like a position measured by a camera: a
            constant error per episode and a third of it again at every step.
        start_noise_deg: Overrides how far each joint starts from its usual angle.
    """

    def __init__(
        self,
        *,
        scene: str | None = None,
        task: str = "pick_place",
        robot_model: str = "rebot_b601_rs",
        mounts: list[dict[str, Any]] | None = None,
        engine: Any = None,
        width: int = 160,
        height: int = 120,
        include_camera: bool = False,
        camera_names: list[str] | None = None,
        include_depth: bool = False,
        include_privileged_state: bool = False,
        action_mode: str = "joint_delta",
        action_scale_deg: float = 4.0,
        action_scale_m: float = 0.04,
        control_dt: float = 0.02,
        frame_skip: int | None = None,
        max_episode_steps: int | None = None,
        randomize: bool = True,
        seed: int | None = None,
        fail_on_out_of_bounds: bool = True,
        position_error_m: float = 0.0,
        start_noise_deg: float | None = None,
    ):
        if action_mode not in ("joint_delta", "joint_target", "tcp_delta"):
            raise ValueError("action_mode must be 'joint_delta', 'joint_target' or 'tcp_delta'")
        self.task_spec: TaskSpec = get_task(task)
        self.task = self.task_spec.id
        self.scene = str(scene or self.task_spec.scene)
        self.include_camera = bool(include_camera)
        self.include_depth = bool(include_depth)
        self.include_privileged_state = bool(include_privileged_state)
        self.action_mode = action_mode
        self.action_scale_deg = float(action_scale_deg)
        self.action_scale_m = float(action_scale_m)
        self.control_dt = float(control_dt)
        self.randomize = bool(randomize)
        self.fail_on_out_of_bounds = bool(fail_on_out_of_bounds)
        self.max_episode_steps = int(max_episode_steps or self.task_spec.max_episode_steps)
        self.width = int(width)
        self.height = int(height)
        self.position_error_m, self.start_noise_deg = float(position_error_m), start_noise_deg
        self._error = np.zeros(3)
        self._rng = np.random.RandomState(int(seed) if seed is not None else 0)
        self._seed_value = seed
        self._closed = False
        self._step_count = 0
        self._last_tcp: dict[str, np.ndarray] = {}
        self._initial_object_positions: dict[str, np.ndarray] = {}
        self._lifted: set[str] = set()
        self._targets: dict[str, np.ndarray] = {}
        self._reach_target: np.ndarray | None = None
        self._last_reward_terms: dict[str, float] = {}
        self._progress: dict[str, float] = {}

        if engine is not None:
            self.engine = engine
            self.robot_model = str(getattr(engine, "robot_model_name", robot_model))
            self.scene = str(getattr(engine, "scene", self.scene))
        else:
            from ..sim.engine import MuJoCoEngine

            self.engine = MuJoCoEngine(
                self.scene,
                robot_model=robot_model,
                width=self.width,
                height=self.height,
                robots=mounts,
            )
            self.robot_model = str(self.engine.robot_model_name)
        self.engine.width = self.width
        self.engine.height = self.height
        self.dt = float(self.engine.dt)
        self.frame_skip = (
            int(frame_skip) if frame_skip is not None else max(1, int(round(self.control_dt / max(self.dt, 1e-6))))
        )
        self.step_dt = self.dt * self.frame_skip

        # Cache per-arm interfaces (DOF/gripper/limits) so actions adapt automatically.
        self._arm_specs: list[dict[str, Any]] = []
        self.arm_names = tuple(self.engine.arm_names)
        for arm in self.arm_names:
            with self.engine.arm_context(arm):
                limits = self.engine.get_joint_limits_deg()
                arm_joints = tuple(self.engine.arm_joints)
                has_gripper = bool(self.engine._has_gripper)
                gname = self.engine.robot_model.gripper_name if has_gripper else None
                self._arm_specs.append(
                    {
                        "name": arm,
                        "arm_joints": arm_joints,
                        "has_gripper": has_gripper,
                        "gripper_name": gname,
                        "limits": {j: (float(lo), float(hi)) for j, (lo, hi) in limits.items()},
                        "action_dim": (3 if action_mode == "tcp_delta" else len(arm_joints)) + int(has_gripper),
                        "obs_dim": len(arm_joints) + (1 if has_gripper else 0),
                    }
                )
        self.action_dim = int(sum(a["action_dim"] for a in self._arm_specs))
        self.action_space = Box(low=-1.0, high=1.0, shape=(self.action_dim,), dtype=np.float32)

        # Camera selection.
        all_cams = list(self.engine.camera_names())
        if camera_names is not None:
            self.camera_names = [c for c in camera_names if c in all_cams]
            missing = [c for c in camera_names if c not in all_cams]
            if missing:
                raise ValueError(f"Unknown camera(s) {missing}; available: {all_cams}")
        else:
            # Dynamic selection (harness contract): overhead/wrist roles when the
            # setup has them, otherwise every camera it actually has — never an
            # assumed name, index or required stream.
            picked = select_cameras(all_cams, prefer_keywords=("overhead", "wrist"), kinds=("overhead", "wrist"))
            self.camera_names = [view.name for view in picked] or all_cams
        self.observation_space = self._build_observation_space()

        # Save original model parameters for domain randomization restore.
        self._orig_geom_friction = self.engine.model.geom_friction.copy()
        self._orig_body_mass = self.engine.model.body_mass.copy()
        self._object_body_ids: dict[str, int] = {}
        self._object_geom_ids: dict[str, list[int]] = {}
        for name in self.task_spec.object_names:
            bid = int(self._body_id(name))
            if bid >= 0:
                self._object_body_ids[name] = bid
                self._object_geom_ids[name] = [
                    g for g in range(int(self.engine.model.ngeom)) if int(self.engine.model.geom_bodyid[g]) == bid
                ]
        # Initial pose snapshot (used to derive reset randomization centers).
        self._reset_scene_poses = self._snapshot_scene_poses()

    # -- helpers ----------------------------------------------------------- #

    def _body_id(self, name: str) -> int:
        import mujoco

        return int(mujoco.mj_name2id(self.engine.model, mujoco.mjtObj.mjOBJ_BODY, str(name)))

    def _snapshot_scene_poses(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        import mujoco

        out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        m = self.engine.model
        for name in self.task_spec.object_names:
            bid = self._body_id(name)
            if bid < 0:
                continue
            jid = int(m.body_jntadr[bid])
            n = int(m.body_jntnum[bid])
            for k in range(n):
                j = jid + k
                if int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
                    adr = int(m.jnt_qposadr[j])
                    q = np.asarray(m.qpos0[adr : adr + 7], dtype=float).copy()
                    out[name] = (q[:3].copy(), q[3:7].copy())
                    break
        return out

    def _obs_key(self, arm: str, key: str) -> str:
        return key if len(self._arm_specs) == 1 else f"arm_{arm}_{key}"

    def _build_observation_space(self) -> DictSpace:
        spaces: dict[str, Space] = {}
        for spec in self._arm_specs:
            arm = spec["name"]
            n = spec["obs_dim"]
            spaces[self._obs_key(arm, "joint_positions")] = Box(-1.0, 1.0, (n,), np.float32)
            spaces[self._obs_key(arm, "joint_velocities")] = Box(-10.0, 10.0, (n,), np.float32)
            spaces[self._obs_key(arm, "tcp_pose")] = Box(-10.0, 10.0, (7,), np.float32)
            spaces[self._obs_key(arm, "tcp_velocity")] = Box(-10.0, 10.0, (3,), np.float32)
            if self.task_spec.include_goal_observation or self.task_spec.kind == "reach":
                spaces[self._obs_key(arm, "goal")] = Box(-10.0, 10.0, (3,), np.float32)
        if self.include_camera:
            for cam in self.camera_names:
                spaces[f"camera_{cam}"] = Box(0.0, 255.0, (self.height, self.width, 3), np.uint8)
                if self.include_depth:
                    spaces[f"depth_{cam}"] = Box(0.0, 20.0, (self.height, self.width), np.float32)
        if self.include_privileged_state:
            n_obj = max(1, len(self.task_spec.object_names))
            spaces["privileged_object_positions"] = Box(-10.0, 10.0, (3 * n_obj,), np.float32)
        return DictSpace(spaces=spaces)

    # -- observations ------------------------------------------------------ #

    def _arm_obs(self, arm: str, spec: dict[str, Any]) -> dict[str, np.ndarray]:
        with self.engine.arm_context(arm):
            positions = self.engine.get_joint_positions_deg()
            velocities = self.engine.get_joint_velocities_deg_s()
            tcp = self.engine.get_tcp_pose()
            gname = spec["gripper_name"]
            arm_joints = spec["arm_joints"]
            limits = spec["limits"]
            norm_pos = []
            norm_vel = []
            for j in arm_joints:
                lo, hi = limits[j]
                span = max(hi - lo, 1e-6)
                v = float(positions.get(j, 0.0))
                norm_pos.append(float(np.clip(2.0 * (v - lo) / span - 1.0, -1.0, 1.0)))
                norm_vel.append(float(np.clip(float(velocities.get(j, 0.0)) / 180.0, -9.9, 9.9)))
            if spec["has_gripper"] and gname:
                pct = float(np.clip(float(self.engine.get_gripper_open_percent()) / 100.0, 0.0, 1.0))
                norm_pos.append(pct)
                norm_vel.append(float(np.clip(float(velocities.get(gname, 0.0)) / 100.0, -9.9, 9.9)))
            tcp_pos = np.asarray(tcp["position"], dtype=float)
            tcp_quat = np.asarray(tcp["quaternion"], dtype=float)
            prev = self._last_tcp.get(arm)
            if prev is not None:
                tcp_vel = (tcp_pos - prev) / max(self.step_dt, 1e-6)
            else:
                tcp_vel = np.zeros(3, dtype=float)
            self._last_tcp[arm] = tcp_pos.copy()
            out = {
                self._obs_key(arm, "joint_positions"): np.asarray(norm_pos, dtype=np.float32),
                self._obs_key(arm, "joint_velocities"): np.asarray(norm_vel, dtype=np.float32),
                self._obs_key(arm, "tcp_pose"): np.concatenate([tcp_pos, tcp_quat]).astype(np.float32),
                self._obs_key(arm, "tcp_velocity"): np.asarray(np.clip(tcp_vel, -9.9, 9.9), dtype=np.float32),
            }
            if self.task_spec.include_goal_observation or self.task_spec.kind == "reach":
                target = self._reach_target
                if target is None and self._targets:
                    target = next(iter(self._targets.values()))
                if target is None:
                    target = tcp_pos
                scale = max(float(getattr(self.engine.robot_model, "reach_m", 0.5) or 0.5), 0.2)
                goal = (np.asarray(target, dtype=float) + self._measuring_error() - tcp_pos) / scale
                out[self._obs_key(arm, "goal")] = np.asarray(np.clip(goal, -9.9, 9.9), dtype=np.float32)
            return out

    def _measuring_error(self) -> np.ndarray:
        if self.position_error_m <= 0:
            return np.zeros(3)
        return self._error + self._rng.normal(0.0, self.position_error_m / 3, 3)

    def _build_obs(self) -> dict[str, Any]:
        obs: dict[str, Any] = {}
        for spec in self._arm_specs:
            obs.update(self._arm_obs(spec["name"], spec))
        if self.include_camera:
            for cam in self.camera_names:
                rgb, depth = self.engine.render(cam, width=self.width, height=self.height, depth=self.include_depth)
                obs[f"camera_{cam}"] = np.ascontiguousarray(rgb, dtype=np.uint8)
                if self.include_depth and depth is not None:
                    obs[f"depth_{cam}"] = np.ascontiguousarray(np.clip(depth, 0.0, 20.0), dtype=np.float32)
        if self.include_privileged_state:
            positions = object_positions(self.engine)
            vals: list[float] = []
            for name in self.task_spec.object_names:
                p = positions.get(name, np.zeros(3))
                vals.extend([float(p[0]), float(p[1]), float(p[2])])
            if not vals:
                vals = [0.0, 0.0, 0.0]
            obs["privileged_object_positions"] = np.asarray(vals, dtype=np.float32)
        return obs

    # -- reset / step ------------------------------------------------------ #

    def _restore_model_randomization(self) -> None:
        self.engine.model.geom_friction[:] = self._orig_geom_friction
        self.engine.model.body_mass[:] = self._orig_body_mass

    def _apply_model_randomization(self, rng: np.random.RandomState, cfg: dict[str, Any]) -> None:
        fr = cfg.get("friction_scale", [1.0, 1.0])
        mr = cfg.get("mass_scale", [1.0, 1.0])
        f_lo, f_hi = (float(fr[0]), float(fr[1])) if isinstance(fr, (list, tuple)) else (float(fr), float(fr))
        m_lo, m_hi = (float(mr[0]), float(mr[1])) if isinstance(mr, (list, tuple)) else (float(mr), float(mr))
        for name, gids in self._object_geom_ids.items():
            if not gids:
                continue
            fscale = float(rng.uniform(f_lo, f_hi))
            mscale = float(rng.uniform(m_lo, m_hi))
            for g in gids:
                self.engine.model.geom_friction[g][0] = float(self._orig_geom_friction[g][0]) * fscale
                self.engine.model.geom_friction[g][1] = float(self._orig_geom_friction[g][1]) * fscale
            bid = self._object_body_ids.get(name)
            if bid is not None:
                self.engine.model.body_mass[bid] = float(self._orig_body_mass[bid]) * mscale

    def _set_object_pose(self, name: str, position: Any, quaternion: Any = None) -> None:
        pos = np.asarray(position, dtype=float).reshape(3)
        quat = None
        if quaternion is not None:
            quat = np.asarray(quaternion, dtype=float).reshape(4)
        self.engine.set_body_pose(name, pos, quat)

    def reset(
        self, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Reset scene/robot/task state; returns ``(observation, info)``."""
        if self._closed:
            raise RuntimeError("Environment is closed.")
        if seed is not None:
            self._seed_value = int(seed)
            self._rng = np.random.RandomState(int(seed))
        opts = dict(options or {})
        if isinstance(opts.get("initial_state"), dict):
            merged = dict(opts["initial_state"])
            merged.update({k: v for k, v in opts.items() if k != "initial_state"})
            opts = merged
        if "objects" in opts and "object_poses" not in opts:
            opts["object_poses"] = opts["objects"]
        if "joint_positions" in opts and "joint_positions_deg" not in opts:
            opts["joint_positions_deg"] = opts["joint_positions"]
        do_randomize = bool(opts.get("randomize", self.randomize))
        self._restore_model_randomization()
        self.engine.reset()
        self._last_tcp.clear()
        self._step_count = 0
        self._last_reward_terms = {}

        # Optional explicit / randomized joint initial state.
        joint_noise = 0.0
        if do_randomize:
            cfg_rand = dict(self.task_spec.randomization)
            joint_noise = float(cfg_rand.get("joint_noise_deg", 0.0) or 0.0)
            if self.start_noise_deg is not None:
                joint_noise = float(self.start_noise_deg)
            self._apply_model_randomization(self._rng, cfg_rand)
        explicit_joints = opts.get("joint_positions_deg")
        for spec in self._arm_specs:
            arm = spec["name"]
            arm_target: dict[str, float] = {}
            if isinstance(explicit_joints, dict) and explicit_joints:
                if arm in explicit_joints and isinstance(explicit_joints[arm], dict):
                    arm_target = {str(k): float(v) for k, v in explicit_joints[arm].items()}
                elif len(self._arm_specs) == 1:
                    arm_target = {str(k): float(v) for k, v in explicit_joints.items()}
            if not arm_target and do_randomize and joint_noise > 0:
                for j in spec["arm_joints"]:
                    lo, hi = spec["limits"][j]
                    home = float(self.engine.robot_model.home_pose_deg.get(j, 0.0))
                    arm_target[j] = float(np.clip(home + self._rng.uniform(-joint_noise, joint_noise), lo, hi))
            if arm_target:
                with self.engine.arm_context(arm):
                    self.engine.set_joint_state(arm_target)
        if "gripper_percent" in opts:
            gp = float(opts["gripper_percent"])
            with self.engine.arm_context(self._arm_specs[0]["name"]):
                self.engine.set_joint_state({}, gripper_percent=gp)

        # Randomize / override object poses.
        explicit_poses = opts.get("object_poses") or {}
        cfg_rand = dict(self.task_spec.randomization)
        for name in self.task_spec.object_names:
            if name not in self._object_body_ids:
                continue
            pose_override = explicit_poses.get(name) if isinstance(explicit_poses, dict) else None
            if pose_override is not None:
                if isinstance(pose_override, dict):
                    self._set_object_pose(
                        name, pose_override.get("position_m", [0, 0, 0]), pose_override.get("quaternion_wxyz")
                    )
                else:
                    self._set_object_pose(name, pose_override)
                continue
            if not do_randomize:
                continue
            orig = self._reset_scene_poses.get(name)
            if orig is None:
                continue
            pos, quat = orig
            xy = float(cfg_rand.get("object_xy_m", 0.0) or 0.0)
            znoise = float(cfg_rand.get("object_z_m", 0.0) or 0.0)
            yaw_range = float(cfg_rand.get("object_yaw_rad", 0.0) or 0.0)
            new_pos = pos.copy()
            if xy > 0:
                new_pos[0] += float(self._rng.uniform(-xy, xy))
                new_pos[1] += float(self._rng.uniform(-xy, xy))
            if znoise > 0:
                new_pos[2] += float(self._rng.uniform(0.0, znoise))
            new_quat = quat.copy()
            if yaw_range > 0:
                yaw = float(self._rng.uniform(-yaw_range, yaw_range))
                qyaw = np.array([math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)])
                new_quat = quat_mul(qyaw, quat)
            self._set_object_pose(name, new_pos, new_quat)

        self.engine.settle(float(opts.get("settle_s", 0.05)))
        self._targets = resolve_targets(self.task_spec, self.engine, self._rng)
        if "reach_target" in opts and opts["reach_target"] is not None:
            self._reach_target = np.asarray(opts["reach_target"], dtype=float).reshape(3)
        elif self.task_spec.kind == "reach":
            self._reach_target = sample_reach_target(self.engine, self._rng)
        else:
            self._reach_target = None
        self._error = self._rng.normal(0.0, self.position_error_m, 3) if self.position_error_m > 0 else np.zeros(3)
        self._initial_object_positions = object_positions(self.engine)
        self._lifted = set()
        _, self._progress = self._evaluate(self._initial_object_positions)
        obs = self._build_obs()
        info = self._make_info(success=False, terminated=False, truncated=False, reason="reset")
        return obs, info

    def _parse_action(self, action: Any) -> list[dict[str, Any]]:
        arr = np.asarray(action, dtype=float).reshape(-1)
        if arr.shape != (self.action_dim,):
            raise ValueError(f"Action shape {arr.shape} does not match action space {self.action_space.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Action contains non-finite values.")
        arr = np.clip(arr, -1.0, 1.0)
        parsed = []
        idx = 0
        for spec in self._arm_specs:
            n_arm = spec["action_dim"] - int(spec["has_gripper"])
            a_arm = arr[idx : idx + n_arm]
            idx += n_arm
            a_grip = float(arr[idx]) if spec["has_gripper"] else None
            if spec["has_gripper"]:
                idx += 1
            parsed.append({"spec": spec, "arm": a_arm, "gripper": a_grip})
        return parsed

    def step(self, action: Any) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        """Apply one normalized action and advance physics; returns ``(obs, reward, terminated, truncated, info)``."""
        if self._closed:
            raise RuntimeError("Environment is closed.")
        arr = np.asarray(action, dtype=float).reshape(-1)
        parsed = self._parse_action(arr)
        for item in parsed:
            spec = item["spec"]
            arm = spec["name"]
            with self.engine.arm_context(arm):
                cur = self.engine.get_joint_positions_deg()
                targets: dict[str, float] = {}
                moves = item["arm"]
                if self.action_mode == "tcp_delta":
                    change = np.degrees(self.engine.joint_change_for(moves * self.action_scale_m))
                    # Shortened as a whole, so the tool keeps its direction.
                    moves = change / max(self.action_scale_deg, float(np.abs(change).max()))
                for i, j in enumerate(spec["arm_joints"]):
                    lo, hi = spec["limits"][j]
                    a = float(moves[i])
                    if self.action_mode != "joint_target":
                        val = float(cur.get(j, 0.0)) + a * self.action_scale_deg
                    else:
                        val = lo + (a + 1.0) * 0.5 * (hi - lo)
                    targets[j] = float(np.clip(val, lo, hi))
                grip_pct = None
                if spec["has_gripper"] and item["gripper"] is not None:
                    grip_pct = float((item["gripper"] + 1.0) * 50.0)
                self.engine.set_joint_targets(targets, gripper_percent=grip_pct)
        self.engine.step(self.frame_skip)
        self._step_count += 1

        # Evaluation-side state for reward/termination.
        obj_now = object_positions(self.engine)
        success, progress = self._evaluate(obj_now)
        reason = "success" if success else ""
        terminated = bool(success)
        if not terminated and self.fail_on_out_of_bounds and self.task_spec.object_names:
            for name in self.task_spec.object_names:
                p = obj_now.get(name)
                if p is not None and (float(p[2]) < -0.05 or abs(float(p[0])) > 2.0 or abs(float(p[1])) > 2.0):
                    terminated = True
                    reason = "object_out_of_bounds"
                    break
        truncated = bool(self._step_count >= self.max_episode_steps and not terminated)
        reward, self._last_reward_terms = _compute_task_reward(
            self.task_spec,
            progress=progress,
            previous_progress=self._progress,
            success=success,
            failed=terminated or truncated,
            time_left=1.0 - self._step_count / self.max_episode_steps,
        )
        self._progress = progress
        obs = self._build_obs()
        info = self._make_info(success=success, terminated=terminated, truncated=truncated, reason=reason)
        return obs, float(reward), terminated, truncated, info

    def _make_info(self, *, success: bool, terminated: bool, truncated: bool, reason: str) -> dict[str, Any]:
        return {
            "task": self.task,
            "scene": self.scene,
            "robot_model": self.robot_model,
            "step": int(self._step_count),
            "success": bool(success),
            "is_success": bool(success),
            # The episode ended without success, also at the time limit; its penalty is in the reward.
            "failed": bool((terminated or truncated) and not success),
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "terminated_reason": reason,
            "reward_terms": dict(self._last_reward_terms),
        }

    # -- evaluation / rendering / utilities -------------------------------- #

    def _evaluate(self, obj_now: dict[str, np.ndarray]) -> tuple[bool, dict[str, float]]:
        """Success and task progress of the current state (evaluation-side, never observed)."""
        with self.engine.arm_context(self._arm_specs[0]["name"]):
            tcp_pos = np.asarray(self.engine.get_tcp_pose()["position"], dtype=float)
        for name in self.task_spec.object_names:
            now = obj_now.get(name)
            initial = self._initial_object_positions.get(name)
            if now is not None and initial is not None and float(now[2] - initial[2]) > 0.02:
                self._lifted.add(name)
        success = check_success(
            self.task_spec,
            tcp_position=tcp_pos,
            object_positions_now=obj_now,
            targets=self._targets,
            reach_target=self._reach_target,
            lifted=self._lifted,
        )
        progress = task_progress(
            self.task_spec,
            tcp_position=tcp_pos,
            object_positions_now=obj_now,
            initial_object_positions=self._initial_object_positions,
            targets=self._targets,
            reach_target=self._reach_target,
            lifted=self._lifted,
        )
        return success, progress

    def render(
        self, camera: str = "overhead_rgb", *, width: int | None = None, height: int | None = None, depth: bool = False
    ) -> Any:
        """Render a camera frame (RGB array, or ``(rgb, depth)`` when ``depth=True``)."""
        cams = self.engine.camera_names()
        if camera not in cams and cams:
            camera = cams[0]
        rgb, depth_map = self.engine.render(
            camera, width=width or self.width, height=height or self.height, depth=depth
        )
        return (rgb, depth_map) if depth else rgb

    def camera_names(self) -> list[str]:
        return list(self.engine.camera_names())

    def camera_info(self, camera: str, width: int | None = None, height: int | None = None) -> dict[str, Any]:
        return self.engine.camera_info(camera, width=width or self.width, height=height or self.height)

    def get_robot_state(self) -> dict[str, Any]:
        """Standardized robot state (world-frame TCP pose + joint state) for the primary arm."""
        primary = self._arm_specs[0]["name"]
        with self.engine.arm_context(primary):
            return {
                "arm_id": primary,
                "joint_positions_deg": self.engine.get_joint_positions_deg(),
                "joint_velocities_deg_s": self.engine.get_joint_velocities_deg_s(),
                "gripper_open_percent": self.engine.get_gripper_open_percent(),
                "tcp_pose": self.engine.get_tcp_pose(),
                "base_pose": self.engine.arm_mount_pose(primary),
                "sim_time": float(self.engine.data.time),
            }

    def get_ground_truth_state(self) -> dict[str, Any]:
        """Evaluation-only scene state (object positions, task targets, TCP pose)."""
        primary = self._arm_specs[0]["name"]
        with self.engine.arm_context(primary):
            tcp = self.engine.get_tcp_pose()
        return {
            "objects": {k: v.tolist() for k, v in object_positions(self.engine).items()},
            "targets": {k: np.asarray(v).tolist() for k, v in self._targets.items()},
            "reach_target": None if self._reach_target is None else self._reach_target.tolist(),
            "tcp_pose": tcp,
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.engine.close()
        except Exception:
            pass

    def __enter__(self) -> "RobotAgnosticRLEnv":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def make_env(
    task: str = "pick_place",
    robot_model: str = "rebot_b601_rs",
    *,
    scene: str | None = None,
    **kwargs: Any,
) -> Any:
    """Create an environment for a task and robot, ``dm_control/<domain>-<task>`` or ``metaworld/<task>``."""
    if task.startswith(DM_CONTROL):
        # The suite fixes robot, scene and control mode; only these options carry over.
        options = {k: kwargs[k] for k in ("seed", "action_repeat", "max_episode_steps") if kwargs.get(k) is not None}
        return DMControlEnv(task, **options)
    if task.startswith(METAWORLD):
        names = ("seed", "action_repeat", "max_episode_steps", "goal_set")
        return MetaWorldEnv(task, **{k: kwargs[k] for k in names if kwargs.get(k) is not None})
    return RobotAgnosticRLEnv(scene=scene, task=task, robot_model=robot_model, **kwargs)


def available_environments() -> list[dict[str, Any]]:
    """Discover compatible (task, robot) environment combinations without building them."""
    from ..sim.menagerie import is_model_available
    from ..sim.models import ROBOT_MODELS
    from ..sim.scenes import SCENES
    from .tasks import TASKS

    out: list[dict[str, Any]] = []
    for task in TASKS.values():
        if task.scene not in SCENES:
            continue
        for model_id in sorted(ROBOT_MODELS):
            available, reason = True, ""
            if model_id != "rebot_b601_rs":
                available, reason = is_model_available(model_id)
            out.append(
                {
                    "env_id": f"{task.id}/{model_id}",
                    "task": task.id,
                    "scene": task.scene,
                    "robot_model": model_id,
                    "available": bool(available),
                    "reason": reason,
                }
            )
    ok, reason = dm_control_available()
    out += [
        {
            "env_id": DM_CONTROL + name,
            "task": DM_CONTROL + name,
            "scene": "dm_control",
            "robot_model": name.split("-")[0],
            "available": ok,
            "reason": reason,
        }
        for name in SUITE_TASKS
    ]
    return out
