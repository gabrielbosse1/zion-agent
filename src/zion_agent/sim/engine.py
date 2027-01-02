"""MuJoCo simulation engine for the ReBot Arm B601-RS.

Why MuJoCo (see ``docs/simulation.md``):
    * lightweight CPU physics (~0.1 ms per physics step for this model),
    * CPU-only offscreen RGB **and depth** rendering through
      :class:`mujoco.Renderer` (OpenGL via GLFW/EGL software rasteriser),
    * accurate articulated-body dynamics for a 7-actuator arm with measured
      masses/inertias from the upstream B601-RS description,
    * the upstream project already ships a validated MJCF model of the robot,
      which we vendor unchanged in ``sim/assets/rebot_rs``.

Control model
-------------
The MJCF arm joints are driven by torque ``<motor>`` actuators.  The engine
implements a joint-space PD controller with gravity/Coriolis compensation
(``data.qfrc_bias``) at every physics step, mirroring the MIT-mode impedance
control used by the physical RobStride motors.  This lets the simulated arm
hold a pose against gravity, follow smooth joint trajectories, and stop
immediately when an emergency stop is latched (in simulation the brakes hold;
the real arm would fall — see hardware docs).

Thread-safety
-------------
All public methods acquire a re-entrant lock, so the UI (rendering, state
queries) and tool calls (motion) can share one engine instance safely.
"""

from __future__ import annotations

import logging
import math
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

# On Linux, default to MuJoCo's EGL backend for offscreen rendering: it needs no
# window/display and avoids GLFW context losses on Wayland/XWayland.  Set
# ``MUJOCO_GL=glfw`` (or ``osmesa``) before starting the app to override.
if sys.platform.startswith("linux") and not os.environ.get("MUJOCO_GL"):
    os.environ["MUJOCO_GL"] = "egl"

from ..mathutil import (
    mat_to_quat,
    quat_angle_between,
    quat_error_rotvec,
    quat_mul,
    quat_normalize,
    quat_rotate,
    quat_slerp,
)
from ..robots.b601_kinematics import IKResult
from ..robots.base import (
    RobotError,
    normalize_joint_name,
)
from .compose import (
    add_tool_geoms,
    auto_contact_excludes,
    c_numeric_locale,
    ensure_contact_excludes,
    merge_assets,
    merge_defaults,
    merge_robot_options,
    merge_sections,
    mount_robot_worldbody,
    prepare_robot_root,
    prepare_scene_root,
    remove_legacy_robot_include,
)
from .models import DEFAULT_ROBOT_MODEL, ROBOT_MODELS, RobotModelSpec, get_robot_model
from .scenes import SceneSpec, get_scene

logger = logging.getLogger(__name__)

try:  # MuJoCo is an optional dependency (``zion_agent[sim]``); import lazily for clear errors.
    import mujoco
except Exception as exc:  # pragma: no cover - exercised only without mujoco installed
    mujoco = None  # type: ignore[assignment]
    _MUJOCO_IMPORT_ERROR = exc
else:
    _MUJOCO_IMPORT_ERROR = None

# Canonical joint name -> MJCF joint name.
MJCF_JOINT_NAMES: dict[str, str] = {
    "shoulder_pan": "joint1",
    "shoulder_lift": "joint2",
    "elbow_flex": "joint3",
    "wrist_flex": "joint4",
    "wrist_yaw": "joint5",
    "wrist_roll": "joint6",
    "gripper": "joint7",
}

# Default gripper travel of the reference model (kept as a module constant for tests).
GRIPPER_TRAVEL_M = 0.05
# Number of spare hidden geoms used for script-scoped tool collision geometry.
TOOL_GEOM_SLOTS = 8
# Default convenient poses (HOME_POSE_DEG, READY_POSE_DEG) live in robots.base.

# Default PD gains for the reference B601-RS model (per-model gains live in sim.models).
_KP_ARM = np.array([90.0, 180.0, 180.0, 70.0, 70.0, 70.0])
_KD_ARM = np.array([4.0, 12.0, 12.0, 2.2, 1.3, 0.7])
_KP_GRIPPER = 2500.0
_KD_GRIPPER = 20.0

# Adjacent robot links must not self-collide (same exclusions as the legacy
# scene MJCF). Task-library scenes are generated without these <contact> entries;
# omitting them made base_link/link1 collide and blocked shoulder_pan motion.
_ROBOT_EXCLUDE_PAIRS: tuple[tuple[str, str], ...] = (
    ("world", "link1"),
    ("base_link", "link1"),
    ("link1", "link2"),
    ("link2", "link3"),
    ("link2", "link5"),
    ("link3", "link4"),
    ("link3", "link5"),
    ("link4", "link5"),
    ("link5", "link6"),
    ("gripper_left", "gripper_right"),
)


def _ensure_contact_excludes(contact_el: Any, pairs: list[tuple[str, str]]) -> None:
    """Add missing body-pair excludes to a MuJoCo ``<contact>`` element."""
    if contact_el is None:
        return
    existing: set[tuple[str, str]] = set()
    for e in contact_el.findall("exclude"):
        a, b = e.get("body1", ""), e.get("body2", "")
        if a and b:
            existing.add((a, b))
            existing.add((b, a))
    for a, b in pairs:
        if (a, b) not in existing:
            import xml.etree.ElementTree as ET

            ET.SubElement(contact_el, "exclude", {"body1": a, "body2": b})
            existing.add((a, b))
            existing.add((b, a))


class SimError(Exception):
    """Simulation error with a machine-readable ``code``.

    Attributes:
        code: ``unknown_camera``, ``render_unavailable``, ``motion_too_long``,
            ``ik_unreachable``, ``closed`` ...
    """

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class _ArmRuntime:
    """Internal per-arm MuJoCo index mapping and controller state."""

    name: str
    prefix: str
    joint_ids: dict[str, int]
    qpos_adr: dict[str, int]
    dof_adr: dict[str, int]
    act_ids: dict[str, int]
    arm_joints: tuple[str, ...]
    joint_names: tuple[str, ...]
    n_arm: int
    has_gripper: bool
    grip_qpos: int
    grip_dof: int
    arm_qpos: np.ndarray
    arm_dof: np.ndarray
    tcp_site: int
    ctrl_lo: np.ndarray
    ctrl_hi: np.ndarray
    left_finger_geoms: set[int]
    right_finger_geoms: set[int]
    robot_geoms: set[int]
    limits_deg: dict[str, tuple[float, float]]
    target_arm_rad: np.ndarray
    target_grip_m: float = 0.0
    gripper_act_ids: list[int] = field(default_factory=list)
    base_body: str = ""
    robot_bodies: set[str] = field(default_factory=set)


class MuJoCoEngine:
    """Owns the MuJoCo model/data, PD controller, IK and offscreen renderers.

    Supports one or two robot mounts in the same physics world.  Callers select
    an arm namespace with :meth:`arm_context` (nested calls inherit the active
    arm); the default arm is ``main`` (single) or the first mount name (dual).

    Args:
        scene: Scene name in :data:`zion_agent.sim.scenes.SCENES`.
        robot_model: Default robot model name when ``robots`` is omitted.
        robots: Optional explicit mount list (1..2 entries) with keys
            ``name``, ``pos`` (base mounting position metres), optional
            ``yaw_deg``/``quat`` and optional ``model``.  All mounts in one
            world share the same kinematic model in this version.
        width / height: Default RGB/depth render resolution.
        solver_iterations: MuJoCo Newton solver iterations (physics quality).
        gravity_compensation: Add ``qfrc_bias`` feed-forward to PD torques.
        max_steps_per_call: Upper bound on physics steps for one motion call.
        force_limits: Optional list/dict of per-body force limits; the engine
            also reads ``force_limit_N__<body>`` / ``force_torque_limit_Nm__<body>``
            custom numerics embedded in task-scene XML.
    """

    def __init__(
        self,
        scene: str = "pick_place",
        *,
        robot_model: str = DEFAULT_ROBOT_MODEL,
        width: int = 320,
        height: int = 240,
        solver_iterations: int = 50,
        gravity_compensation: bool = True,
        max_steps_per_call: int = 20000,
        robots: list[dict[str, Any]] | None = None,
        force_limits: dict[str, dict[str, float]] | list[dict[str, Any]] | None = None,
    ):
        if mujoco is None:  # pragma: no cover
            raise SimError(
                "mujoco_missing",
                f"MuJoCo is not installed ({_MUJOCO_IMPORT_ERROR}). Either run inside the uv "
                "environment (`uv run python ...`, after `uv sync --locked --extra sim`), or install "
                "into this Python with `bash scripts/setup_training.sh`.",
            )
        _version = str(getattr(mujoco, "__version__", ""))
        _major = int(_version.split(".")[0]) if _version[:1].isdigit() else 0
        if _major < 4:
            raise SimError(
                "mujoco_version",
                f"MuJoCo {_version or 'unknown'} is too old: zion-agent requires mujoco>=4.2,<5 "
                "(pyproject 'sim' extra). Sync the environment, e.g.: uv sync --locked --extra sim",
            )
        self.scene_spec: SceneSpec = get_scene(scene)
        self.scene = scene
        if not robots:
            if robot_model not in ROBOT_MODELS:
                raise SimError(
                    "unknown_robot_model",
                    f"Unknown simulation robot model {robot_model!r}. Available: {sorted(ROBOT_MODELS)}",
                )
            try:
                spec0 = get_robot_model(robot_model)
            except KeyError as exc:
                raise SimError("unknown_robot_model", str(exc)) from exc
            if spec0 is None:
                raise SimError(
                    "unknown_robot_model",
                    f"Unknown simulation robot model {robot_model!r}. Available: {sorted(ROBOT_MODELS)}",
                )
            mounts = [{"name": "main", "pos": [0.0, 0.0, 0.0], "yaw_deg": 0.0, "model": spec0.name}]
        else:
            mounts = []
            for i, raw in enumerate(robots):
                if not isinstance(raw, dict):
                    raise SimError("invalid_mount", f"Robot mount {i} must be a mapping")
                m = dict(raw)
                m.setdefault("name", f"arm{i + 1}")
                m.setdefault("pos", [0.0, 0.0, 0.0])
                m.setdefault("yaw_deg", 0.0)
                m.setdefault("model", robot_model)
                mounts.append(m)
            if len(mounts) > 2:
                raise SimError("invalid_mount", f"At most 2 robot mounts are supported, got {len(mounts)}")
        names = [str(m["name"]).strip() for m in mounts]
        if any(not n for n in names) or len(set(names)) != len(names):
            raise SimError("invalid_mount", f"Robot mount names must be non-empty and unique: {names}")
        model_names = [str(m.get("model") or robot_model) for m in mounts]
        if len(set(model_names)) != 1:
            raise SimError(
                "unsupported_model_mix", f"Dual mounts currently require the same robot model, got {model_names}"
            )
        try:
            self.robot_model: RobotModelSpec = get_robot_model(model_names[0])
        except KeyError as exc:
            raise SimError("unknown_robot_model", str(exc)) from exc
        self.robot_model_name = self.robot_model.name
        self._mounts = mounts
        self._arms: dict[str, _ArmRuntime] = {}
        self._arm_order: tuple[str, ...] = tuple(names)
        self._active_arm: str = names[0]
        self._prefixes: dict[str, str] = {n: ("" if len(mounts) == 1 else f"{n}__") for n in names}
        self._camera_arm_map: dict[str, str] = {}
        xml = self._compose_xml_single() if len(mounts) == 1 else self._compose_xml_multi(mounts)
        try:
            with c_numeric_locale():
                self.model = mujoco.MjModel.from_xml_string(xml)
                self._camera_homes: dict[str, tuple[np.ndarray, np.ndarray]] = {}  # of cameras that were moved
        except Exception as exc:
            raise SimError(
                "model_load_failed", f"Failed to load scene {scene!r} with robot {self.robot_model.name!r}: {exc}"
            ) from exc
        self.model.opt.iterations = int(solver_iterations)
        # No-slip friction refinement: without it, sustained tangential loads
        # (held objects, inserted connectors) exhibit slow contact creep under
        # the regular Newton friction solver.  A few no-slip passes suppress
        # the creep while keeping the same contact parameters.
        try:
            self.model.opt.noslip_iterations = 8
            self.model.opt.noslip_tolerance = 1e-8
        except Exception:
            pass
        self.data = mujoco.MjData(self.model)
        self.lock = threading.RLock()
        self.width = int(width)
        self.height = int(height)
        self.dt = float(self.model.opt.timestep)
        self.max_steps_per_call = int(max_steps_per_call)
        self.gravity_compensation = bool(gravity_compensation)
        self._closed = False
        self._renderers: dict[tuple[str, int, int], tuple[Any, Any]] = {}
        self._render_failures: dict[tuple[str, int, int], str] = {}
        self._observer_renderers: dict[tuple[int, int], tuple[Any, Any]] = {}
        # All OpenGL/MuJoCo rendering happens on one dedicated thread.  EGL/GLFW
        # contexts are created and used on that thread only, which makes camera
        # captures safe from UI, tool and VLA worker threads alike.
        self._render_thread_name = "mujoco-render"
        self._render_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=self._render_thread_name)

        # Resolve joint/actuator/site/geom indices for every arm namespace.
        self._env_geoms: set[int] = set()
        self._all_robot_geoms: set[int] = set()
        for m in mounts:
            self._resolve_arm_runtime(m)

        # Spare hidden tool geometry remains engine-scoped (script-scoped config
        # is only active for one arm call at a time).
        self._tool_geom_ids: list[int] = []
        for k in range(TOOL_GEOM_SLOTS):
            gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"__tool_geom_{k}")
            if gid >= 0:
                self._tool_geom_ids.append(int(gid))
        self._tool_geom_ids_set: set[int] = set(self._tool_geom_ids)
        self._env_geoms = set(range(int(self.model.ngeom))) - self._all_robot_geoms - self._tool_geom_ids_set
        self._geom_arm: dict[int, str] = {}
        for arm, rt in self._arms.items():
            for gid in rt.robot_geoms:
                self._geom_arm[int(gid)] = arm
        self._tool_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "__script_tool__")
        self._tool_free_adr = -1
        if self._tool_body_id >= 0:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "__script_tool_freejoint__")
            if jid >= 0:
                self._tool_free_adr = int(self.model.jnt_qposadr[jid])

        # PD controller gains (shared model parameters).
        spec = self.robot_model
        self._kp_arm = np.asarray(spec.kp_arm, dtype=float)
        self._kd_arm = np.asarray(spec.kd_arm, dtype=float)
        self._force_limits = self._load_force_limits(force_limits)
        self._force_monitor = None
        self.settled_s = 0.0  # time since the reset in which motions only settled
        self._peak_read_n = 0.0  # largest contact force at the moments a tool read the forces
        try:
            from .force_monitor import ForceMonitor

            self._force_monitor = ForceMonitor(self._force_limits)
        except Exception:  # pragma: no cover - optional telemetry module
            self._force_monitor = None
        self._init_state()

    # ---- arm runtime/property plumbing ---------------------------------- #

    def _rt(self) -> _ArmRuntime:
        try:
            return self._arms[self._active_arm]
        except KeyError:
            raise SimError("no_active_arm", f"No active arm {self._active_arm!r}") from None

    def arm_context(self, arm: str | None = None) -> "Any":
        """Return a context manager selecting ``arm`` inside the engine lock."""
        engine = self

        class _ArmCtx:
            def __enter__(self_inner):
                engine.lock.acquire()
                self_inner._prev = engine._active_arm
                if arm is not None:
                    key = str(arm)
                    if key not in engine._arms:
                        engine.lock.release()
                        raise RobotError(
                            "unknown_arm",
                            f"Unknown arm {arm!r}. Available arms: {', '.join(engine._arm_order)}.",
                            {"available_arms": list(engine._arm_order)},
                        )
                    engine._active_arm = key
                return engine

            def __exit__(self_inner, exc_type, exc, tb):
                try:
                    engine._active_arm = self_inner._prev
                finally:
                    engine.lock.release()
                return False

        return _ArmCtx()

    @property
    def arm_names(self) -> tuple[str, ...]:
        return self._arm_order

    def _resolve_arm_runtime(self, mount: dict[str, Any]) -> None:
        spec = self.robot_model
        name = str(mount["name"])
        prefix = self._prefixes[name]

        def p(n: str) -> str:
            return f"{prefix}{n}"

        joint_ids: dict[str, int] = {}
        qpos_adr: dict[str, int] = {}
        dof_adr: dict[str, int] = {}
        act_ids: dict[str, int] = {}
        for jname in spec.all_joints:
            mj_name = p(spec.joint_map[jname])
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, mj_name)
            if jid < 0:
                raise SimError("model_invalid", f"Joint {mj_name!r} missing from scene {self.scene!r}")
            joint_ids[jname] = jid
            qpos_adr[jname] = int(self.model.jnt_qposadr[jid])
            dof_adr[jname] = int(self.model.jnt_dofadr[jid])
            mj_act = p(spec.actuator_map[jname])
            aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, mj_act)
            if aid < 0:
                raise SimError("model_invalid", f"Actuator {mj_act!r} missing from scene {self.scene!r}")
            act_ids[jname] = aid
        arm_joints = tuple(spec.arm_joints)
        joint_names = tuple(spec.all_joints)
        arm_qpos = np.array([qpos_adr[j] for j in arm_joints], dtype=int)
        arm_dof = np.array([dof_adr[j] for j in arm_joints], dtype=int)
        has_gripper = bool(spec.gripper_name and spec.gripper_name in qpos_adr)
        grip_qpos = qpos_adr[spec.gripper_name] if has_gripper else 0
        grip_dof = dof_adr[spec.gripper_name] if has_gripper else 0
        site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, p(spec.tcp_site))
        if site_id < 0:
            raise SimError("model_invalid", f"TCP site {p(spec.tcp_site)!r} missing from robot model")
        ctrl_lo_list: list[float] = []
        ctrl_hi_list: list[float] = []
        for j in joint_names:
            aid_j = act_ids[j]
            if bool(self.model.actuator_ctrllimited[aid_j]):
                lo_j, hi_j = (
                    float(self.model.actuator_ctrlrange[aid_j, 0]),
                    float(self.model.actuator_ctrlrange[aid_j, 1]),
                )
            else:
                lo_j, hi_j = -1e9, 1e9
            ctrl_lo_list.append(lo_j)
            ctrl_hi_list.append(hi_j)
        ctrl_lo = np.array(ctrl_lo_list, dtype=float)
        ctrl_hi = np.array(ctrl_hi_list, dtype=float)
        gripper_act_ids: list[int] = []
        if spec.gripper_name:
            for aname in spec.gripper_actuators or (spec.actuator_map.get(spec.gripper_name, ""),):
                if not aname:
                    continue
                aid_g = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, p(aname))
                if aid_g >= 0:
                    gripper_act_ids.append(int(aid_g))
            if not gripper_act_ids and spec.gripper_name in act_ids:
                gripper_act_ids = [int(act_ids[spec.gripper_name])]
        robot_bodies = {p(b) for b in spec.robot_bodies}
        fb = tuple(spec.finger_bodies) if spec.finger_bodies else ("", "")
        left_name = p(fb[0]) if fb[0] else ""
        right_name = p(fb[1]) if len(fb) > 1 and fb[1] else ""
        left_geoms: set[int] = set()
        right_geoms: set[int] = set()
        robot_geoms: set[int] = set()
        for gid in range(self.model.ngeom):
            bid = int(self.model.geom_bodyid[gid])
            bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
            if bname in robot_bodies:
                robot_geoms.add(gid)
                if int(self.model.geom_contype[gid]) != 0 or int(self.model.geom_conaffinity[gid]) != 0:
                    if bname == left_name:
                        left_geoms.add(gid)
                    elif bname == right_name:
                        right_geoms.add(gid)
        self._all_robot_geoms |= robot_geoms
        limits_deg: dict[str, tuple[float, float]] = {}
        for jname in arm_joints:
            jid = joint_ids[jname]
            if bool(self.model.jnt_limited[jid]):
                lo, hi = self.model.jnt_range[jid]
                lo_deg, hi_deg = math.degrees(float(lo)), math.degrees(float(hi))
            else:
                fallback = (
                    spec.joint_limits_deg.get(jname, (-180.0, 180.0))
                    if hasattr(spec, "joint_limits_deg")
                    else (-180.0, 180.0)
                )
                lo_deg, hi_deg = float(fallback[0]), float(fallback[1])
            cons = spec.conservative_limits_deg.get(jname)
            if cons is not None:
                lo_deg = max(lo_deg, float(cons[0]))
                hi_deg = min(hi_deg, float(cons[1]))
                if lo_deg > hi_deg:  # pragma: no cover - configuration error guard
                    raise ValueError(f"Conservative joint limits for {jname} do not overlap the MJCF range.")
            limits_deg[jname] = (lo_deg, hi_deg)
        if spec.gripper_name:
            limits_deg[spec.gripper_name] = (0.0, float(spec.gripper_raw_deg_max))
        rt = _ArmRuntime(
            name=name,
            prefix=prefix,
            joint_ids=joint_ids,
            qpos_adr=qpos_adr,
            dof_adr=dof_adr,
            act_ids=act_ids,
            arm_joints=arm_joints,
            joint_names=joint_names,
            n_arm=len(arm_joints),
            has_gripper=has_gripper,
            grip_qpos=grip_qpos,
            grip_dof=grip_dof,
            arm_qpos=arm_qpos,
            arm_dof=arm_dof,
            tcp_site=int(site_id),
            ctrl_lo=ctrl_lo,
            ctrl_hi=ctrl_hi,
            left_finger_geoms=left_geoms,
            right_finger_geoms=right_geoms,
            robot_geoms=robot_geoms,
            limits_deg=limits_deg,
            target_arm_rad=np.zeros(len(arm_joints), dtype=float),
            target_grip_m=0.0,
            gripper_act_ids=gripper_act_ids,
            base_body=p(spec.base_body or spec.root_body or ""),
            robot_bodies=set(robot_bodies),
        )
        self._arms[name] = rt

    # Property aliases so existing single-arm methods operate on the active arm.
    @property
    def arm_joints(self) -> tuple[str, ...]:
        return self._rt().arm_joints

    @property
    def joint_names(self) -> tuple[str, ...]:
        return self._rt().joint_names

    @property
    def n_arm(self) -> int:
        return self._rt().n_arm

    @property
    def _has_gripper(self) -> bool:
        return self._rt().has_gripper

    @property
    def _grip_qpos(self) -> int:
        return self._rt().grip_qpos

    @property
    def _grip_dof(self) -> int:
        return self._rt().grip_dof

    @property
    def _joint_ids(self) -> dict[str, int]:
        return self._rt().joint_ids

    @property
    def _qpos_adr(self) -> dict[str, int]:
        return self._rt().qpos_adr

    @property
    def _dof_adr(self) -> dict[str, int]:
        return self._rt().dof_adr

    @property
    def _act_ids(self) -> dict[str, int]:
        return self._rt().act_ids

    @property
    def _arm_qpos(self) -> np.ndarray:
        return self._rt().arm_qpos

    @property
    def _arm_dof(self) -> np.ndarray:
        return self._rt().arm_dof

    @property
    def _tcp_site(self) -> int:
        return self._rt().tcp_site

    @property
    def _ctrl_lo(self) -> np.ndarray:
        return self._rt().ctrl_lo

    @property
    def _ctrl_hi(self) -> np.ndarray:
        return self._rt().ctrl_hi

    @property
    def _left_finger_geoms(self) -> set[int]:
        return self._rt().left_finger_geoms

    @property
    def _right_finger_geoms(self) -> set[int]:
        return self._rt().right_finger_geoms

    @property
    def _robot_geoms(self) -> set[int]:
        return self._rt().robot_geoms

    @property
    def _limits_deg(self) -> dict[str, tuple[float, float]]:
        return self._rt().limits_deg

    @property
    def _target_arm_rad(self) -> np.ndarray:
        return self._rt().target_arm_rad

    @_target_arm_rad.setter
    def _target_arm_rad(self, value: Any) -> None:
        self._rt().target_arm_rad = value

    @property
    def _target_grip_m(self) -> float:
        return self._rt().target_grip_m

    @_target_grip_m.setter
    def _target_grip_m(self, value: float) -> None:
        self._rt().target_grip_m = float(value)

    def _load_force_limits(self, extra: Any) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        if isinstance(extra, list):
            for rec in extra:
                if isinstance(rec, dict) and rec.get("body"):
                    out[str(rec["body"])] = {
                        k: float(v)
                        for k, v in rec.items()
                        if k in ("max_force_n", "max_torque_nm", "fragile_force_n") and isinstance(v, (int, float))
                    }
        elif isinstance(extra, dict):
            for body, vals in extra.items():
                if isinstance(vals, dict):
                    out[str(body)] = {k: float(v) for k, v in vals.items() if isinstance(v, (int, float))}
        # Read per-body custom numerics from the scene XML/MJCF.
        try:
            for i in range(int(self.model.nnumeric)):
                nm = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_NUMERIC, i)
                if not nm:
                    continue
                val = self.model.numeric_data[int(self.model.numeric_adr[i])] if self.model.numeric_size[i] else None
                if val is None or not math.isfinite(float(val)):
                    continue
                if nm.startswith("force_limit_N__"):
                    body = nm[len("force_limit_N__") :]
                    out.setdefault(body, {})["max_force_n"] = float(val)
                elif nm.startswith("force_fragile_N__"):
                    body = nm[len("force_fragile_N__") :]
                    out.setdefault(body, {})["fragile_force_n"] = float(val)
                elif nm.startswith("force_torque_limit_Nm__"):
                    body = nm[len("force_torque_limit_Nm__") :]
                    out.setdefault(body, {})["max_torque_nm"] = float(val)
        except Exception:  # pragma: no cover - defensive
            pass
        return out

    @staticmethod
    def _normalize_mesh_files(asset_el: Any, xml_path: Any, declared_meshdir: str | None) -> None:
        """Rewrite mesh file paths relative to a common root so scene + robot meshes coexist."""
        root = Path(__file__).resolve().parents[3]
        base = (Path(xml_path).parent / (declared_meshdir or ".")).resolve()
        for mesh in asset_el.findall("mesh"):
            f = mesh.get("file")
            if not f:
                continue
            p = Path(f)
            if not p.is_absolute():
                p = (base / p).resolve()
            try:
                rel = os.path.relpath(str(p), str(root))
                mesh.set("file", rel.replace(os.sep, "/"))
            except Exception:
                mesh.set("file", str(p).replace(os.sep, "/"))

    def _compose_xml_single(self) -> str:
        """Compose the scene MJCF string with the selected robot model and spare tool geoms."""
        import xml.etree.ElementTree as ET

        scene_root = prepare_scene_root(self.scene_spec)
        robot_root = prepare_robot_root(self.robot_model)
        if self.robot_model.name != "rebot_b601_rs":
            remove_legacy_robot_include(scene_root, set(self.robot_model.robot_bodies))
        merge_robot_options(scene_root, robot_root)
        merge_defaults(scene_root, robot_root)
        merge_assets(scene_root, robot_root, prepend=True)
        merge_sections(scene_root, robot_root)
        mount0 = self._mounts[0] if self._mounts else {}
        mount_robot_worldbody(scene_root, robot_root, mount0, prepend=True)
        contact_el = scene_root.find("contact")
        if contact_el is None:
            contact_el = ET.SubElement(scene_root, "contact")
        pairs: list[tuple[str, str]] = []
        if self.robot_model.name == "rebot_b601_rs":
            pairs.extend(_ROBOT_EXCLUDE_PAIRS)
        else:
            pairs.extend(auto_contact_excludes(robot_root))
            fb = [b for b in self.robot_model.finger_bodies if b]
            if len(set(fb)) >= 2:
                pairs.append((fb[0], fb[1]))
        ensure_contact_excludes(contact_el, pairs)
        add_tool_geoms(scene_root, TOOL_GEOM_SLOTS)
        ET.indent(scene_root)
        return ET.tostring(scene_root, encoding="unicode")

    def _compose_xml_multi(self, mounts: list[dict[str, Any]]) -> str:
        """Compose a dual-robot scene by namespacing two copies of the robot MJCF."""
        import copy
        import xml.etree.ElementTree as ET

        scene_root = prepare_scene_root(self.scene_spec)
        remove_legacy_robot_include(scene_root, set(self.robot_model.robot_bodies))
        template = prepare_robot_root(self.robot_model)
        merge_robot_options(scene_root, template)
        merge_defaults(scene_root, template, prefix="multi")
        merge_assets(scene_root, template)
        ref_attrs = (
            "joint",
            "joint1",
            "joint2",
            "body",
            "body1",
            "body2",
            "geom",
            "geom1",
            "geom2",
            "site",
            "tendon",
            "camera",
        )
        contact_el = scene_root.find("contact")
        if contact_el is None:
            contact_el = ET.SubElement(scene_root, "contact")
        for mount in mounts:
            name = str(mount["name"])
            prefix = f"{name}__"
            robot_root = copy.deepcopy(template)

            def _rewrite(el: ET.Element) -> None:
                if el.tag == "asset":
                    return
                if el.tag != "compiler" and el.get("name") is not None:
                    el.set("name", f"{prefix}{el.get('name')}")  # noqa: B023
                for attr in ref_attrs:
                    v = el.get(attr)
                    if v is not None and v != "world":
                        el.set(attr, f"{prefix}{v}")  # noqa: B023
                for ch in list(el):
                    _rewrite(ch)

            _rewrite(robot_root)
            merge_sections(scene_root, robot_root)
            mount_robot_worldbody(
                scene_root,
                robot_root,
                mount,
                prefix=prefix,
                rename=False,
                camera_arm_name=name,
                camera_arm_map=self._camera_arm_map,
            )
            if self.robot_model.name == "rebot_b601_rs":
                pairs = [
                    (f"{prefix}{a}", f"{prefix}{b}") for a, b in _ROBOT_EXCLUDE_PAIRS if a != "world" and b != "world"
                ]
            else:
                pairs = auto_contact_excludes(robot_root)
                fb = [f"{prefix}{b}" for b in self.robot_model.finger_bodies if b]
                if len(set(fb)) >= 2:
                    pairs.append((fb[0], fb[1]))
            ensure_contact_excludes(contact_el, pairs)
        add_tool_geoms(scene_root, TOOL_GEOM_SLOTS)
        ET.indent(scene_root)
        return ET.tostring(scene_root, encoding="unicode")

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #

    def _init_state(self) -> None:
        prev = self._active_arm
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.model.qpos0
        spec = self.robot_model
        home = spec.home_pose_deg or {}
        raw_max = float(spec.gripper_raw_deg_max) or 1.0
        travel = float(spec.gripper_travel_m) or 1.0
        for arm in self._arm_order:
            self._active_arm = arm
            if spec.home_qpos_by_joint:
                prefix = self._prefixes.get(arm, "")
                for mj_jname, qval in spec.home_qpos_by_joint.items():
                    jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}{mj_jname}")
                    if jid >= 0:
                        self.data.qpos[int(self.model.jnt_qposadr[jid])] = float(qval)
            for name in self.arm_joints:
                v = float(home.get(name, 0.0))
                lo, hi = self._limits_deg[name]
                v = min(max(v, lo), hi)
                self.data.qpos[self._qpos_adr[name]] = math.radians(v)
            self._target_arm_rad[:] = [math.radians(float(home.get(j, 0.0))) for j in self.arm_joints]
            if self._has_gripper:
                gname = spec.gripper_name
                raw = float(home.get(gname, 0.0))
                frac = min(1.0, max(0.0, raw / raw_max))
                if spec.name == "rebot_b601_rs":
                    q_g = frac * travel
                else:
                    q_g = float(spec.gripper_closed_q) + frac * (
                        float(spec.gripper_open_q) - float(spec.gripper_closed_q)
                    )
                self.data.qpos[self._grip_qpos] = q_g
                self._target_grip_m = frac * travel
            else:
                self._target_grip_m = 0.0
        self._active_arm = prev
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        if hasattr(self, "_damage_orig_friction"):
            for gid, fr in list(self._damage_orig_friction.items()):
                self.model.geom_friction[gid] = fr.copy()
            self._damage_orig_friction.clear()
        if self._force_monitor is not None:
            self._force_monitor.reset()
        self._peak_read_n = 0.0
        self.settled_s = 0.0
        # Reset the periodic contact/force-monitor sampling phase so replays
        # from a fresh reset see identical force/slip telemetry timing.
        self._force_eval_counter = 0
        mujoco.mj_forward(self.model, self.data)
        try:
            self._apply_controls_locked()
        except Exception:  # pragma: no cover - controller must not break reset
            pass

    def reset(self) -> None:
        """Reset the whole scene: arm folded at home, objects at initial poses."""
        with self.lock:
            self._ensure_open()
            self._init_state()

    def _on_render_thread(self, fn: Any) -> Any:
        """Run ``fn`` on the dedicated render thread and return its result (or raise)."""
        if threading.current_thread().name.startswith(self._render_thread_name):
            return fn()
        return self._render_pool.submit(fn).result()

    def close(self) -> None:
        """Release cached GL renderers on the render thread and shut it down (idempotent)."""
        if self._closed:
            return
        self._closed = True

        def _close_renderers() -> None:
            with self.lock:
                for renderer, _opt in self._renderers.values():
                    try:
                        renderer.close()
                    except Exception:  # pragma: no cover
                        pass
                self._renderers.clear()
                for renderer, _opt in self._observer_renderers.values():
                    try:
                        renderer.close()
                    except Exception:  # pragma: no cover
                        pass
                self._observer_renderers.clear()

        try:
            self._on_render_thread(_close_renderers)
        finally:
            self._render_pool.shutdown(wait=True)

    def _ensure_open(self) -> None:
        if self._closed:
            raise SimError("closed", "Simulation engine is closed.")

    # ------------------------------------------------------------------ #
    # State
    # ------------------------------------------------------------------ #

    def get_joint_limits_deg(self) -> dict[str, tuple[float, float]]:
        """Canonical joint limits in degrees (gripper in raw degrees)."""
        return dict(self._limits_deg)

    def _normalize_joint(self, name: str) -> str:
        """Map a joint name/alias to a joint actuated by the selected robot model."""
        raw = str(name).strip()
        if raw in self._joint_ids:
            return raw
        try:
            canonical = normalize_joint_name(name)
        except RobotError:
            canonical = ""
        if canonical and canonical in self._joint_ids:
            return canonical
        # Generic case-insensitive match and index aliases (J1/joint1/joint_1).
        lowered = {j.lower(): j for j in self._joint_ids}
        key = raw.lower().replace("-", "_").replace(" ", "_")
        if key in lowered:
            return lowered[key]
        import re

        m = re.fullmatch(r"(?:j|joint)[_ ]?0*([1-9][0-9]*)", key)
        if m:
            idx = int(m.group(1)) - 1
            if 0 <= idx < len(self.arm_joints):
                return self.arm_joints[idx]
        if key in ("gripper", "jaw") and self._has_gripper:
            return str(self.robot_model.gripper_name)
        raise RobotError(
            "invalid_joint",
            f"Joint {name!r} is not actuated on {self.robot_model.label}. Available: {', '.join(self.joint_names)}",
        )

    def get_joint_positions_deg(self) -> dict[str, float]:
        """Current joint positions in canonical degrees (includes raw gripper)."""
        with self.lock:
            out = {}
            for j in self.arm_joints:
                out[j] = math.degrees(float(self.data.qpos[self._qpos_adr[j]]))
            if self._has_gripper:
                out[self.robot_model.gripper_name] = self.get_gripper_raw_deg()
            return out

    def get_joint_velocities_deg_s(self) -> dict[str, float]:
        """Current joint velocities in degrees per second."""
        with self.lock:
            out = {}
            for j in self.arm_joints:
                out[j] = math.degrees(float(self.data.qvel[self._dof_adr[j]]))
            if self._has_gripper:
                out[self.robot_model.gripper_name] = self.get_gripper_raw_deg(velocity=True)
            return out

    def get_gripper_raw_deg(self, velocity: bool = False) -> float:
        """Gripper position (or velocity) in raw degrees (0=closed, max=open)."""
        spec = self.robot_model
        raw_max = float(spec.gripper_raw_deg_max)
        travel = float(spec.gripper_travel_m) or 1.0
        if velocity:
            with self.lock:
                if not self._has_gripper:
                    return 0.0
                if spec.name == "rebot_b601_rs":
                    return math.degrees(float(self.data.qvel[self._grip_dof])) / travel * raw_max
                denom = float(spec.gripper_open_q) - float(spec.gripper_closed_q)
                if abs(denom) < 1e-9:
                    return 0.0
                return float(self.data.qvel[self._grip_dof]) / denom * raw_max
        if spec.name == "rebot_b601_rs":
            # Preserve the exact legacy B601 arithmetic (validated slip/grasp tests).
            with self.lock:
                if not self._has_gripper:
                    return 0.0
                m = float(self.data.qpos[self._grip_qpos])
            frac = max(0.0, min(travel, m)) / travel
            if frac >= 0.99:
                frac = 1.0
            elif frac <= 0.01:
                frac = 0.0
            return frac * raw_max
        return self.get_gripper_open_percent() / 100.0 * raw_max

    def get_gripper_open_percent(self) -> float:
        """Gripper opening in percent (0 closed .. 100 open)."""
        with self.lock:
            spec = self.robot_model
            if not self._has_gripper:
                return 0.0
            if spec.name == "rebot_b601_rs":
                return self.get_gripper_raw_deg() / float(spec.gripper_raw_deg_max) * 100.0
            denom = float(spec.gripper_open_q) - float(spec.gripper_closed_q)
            q = float(self.data.qpos[self._grip_qpos])
            frac = (q - float(spec.gripper_closed_q)) / denom if abs(denom) > 1e-9 else 0.0
            return min(100.0, max(0.0, frac * 100.0))

    def get_gripper_effort(self) -> dict[str, Any]:
        """Gripper force feedback from simulated contacts on the finger geoms.

        Returns:
            Dict with ``force_source="sim_contact"``; ``contact_force_n`` (sum of normal
            contact forces over both fingers against non-robot geoms), ``left_force_n`` /
            ``right_force_n``, ``contact_count``, ``gripper_torque_nm`` (gripper
            actuator force; also mirrored as ``finger_torque_nm``), ``opening_percent`` and
            ``width_m`` (jaw gap from the opening curve).
        """
        with self.lock:
            self._ensure_open()
            d = self.data
            arr = np.zeros(6, dtype=float)
            left = right = 0.0
            count = 0
            for i in range(int(d.ncon)):
                c = d.contact[i]
                g1, g2 = int(c.geom1), int(c.geom2)
                s1 = 1 if g1 in self._left_finger_geoms else (2 if g1 in self._right_finger_geoms else 0)
                s2 = 1 if g2 in self._left_finger_geoms else (2 if g2 in self._right_finger_geoms else 0)
                if s1 and s2:
                    continue  # finger-finger contact
                if not (s1 or s2):
                    continue
                other = g2 if s1 else g1
                if other in self._all_robot_geoms:
                    continue  # contact with this robot or the other arm
                mujoco.mj_contactForce(self.model, d, i, arr)
                f = abs(float(arr[0]))
                if s1 == 1 or s2 == 1:
                    left += f
                if s1 == 2 or s2 == 2:
                    right += f
                count += 1
            pct = self.get_gripper_open_percent()
            grip_name = self.robot_model.gripper_name or "gripper"
            torque = round(float(d.actuator_force[self._act_ids[grip_name]]), 4) if self._has_gripper else None
            per_joint_torque = {}
            for j in self.joint_names:
                try:
                    per_joint_torque[j] = round(float(d.actuator_force[self._act_ids[j]]), 4)
                except Exception:  # pragma: no cover
                    pass
            return {
                "force_source": "sim_contact",
                "contact_force_n": round(left + right, 4),
                "left_force_n": round(left, 4),
                "right_force_n": round(right, 4),
                "contact_count": count,
                "gripper_torque_nm": torque,
                "finger_torque_nm": torque,
                "opening_percent": round(pct, 2),
                "width_m": round(self.robot_model.gap_for_percent(pct), 4),
                "arm_id": self._active_arm,
                "torque_nm": per_joint_torque,
            }

    def get_hand_wrench(self) -> tuple[np.ndarray, np.ndarray]:
        """Force (N) and torque about the TCP (N*m) that the world applies to the active arm, in world axes.

        This is what a force sensor in the wrist feels: the squeeze of the two fingers cancels, and
        the weight of a held object, a socket it touches or a handle it turns does not.
        """
        with self.lock:
            self._ensure_open()
            rt = self._rt()
            mujoco.mj_rnePostConstraint(self.model, self.data)
            tcp = np.asarray(self.data.site_xpos[rt.tcp_site], dtype=float)
            force, torque = np.zeros(3), np.zeros(3)
            for body in rt.robot_bodies:
                bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body)
                if bid < 0:
                    continue
                wrench = self.data.cfrc_ext[bid]  # torque and force about the centre of mass of the arm
                centre = self.data.subtree_com[int(self.model.body_rootid[bid])]
                force += wrench[3:]
                torque += wrench[:3] + np.cross(centre - tcp, wrench[3:])
        return force, torque

    # ---- force / damage telemetry ---------------------------------------- #

    def _contact_samples_locked(self) -> list[dict[str, Any]]:
        """Per-body force/torque samples between the active arm and non-robot geoms."""
        d = self.data
        arm_geoms = self._robot_geoms
        samples: dict[str, dict[str, Any]] = {}
        arr = np.zeros(6, dtype=float)
        for i in range(int(d.ncon)):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            a1, a2 = g1 in arm_geoms, g2 in arm_geoms
            if a1 == a2:
                continue
            other = g2 if a1 else g1
            if other in self._all_robot_geoms:
                continue
            if other in self._env_geoms and other in self._static_env_geoms():
                # Static fixtures/environment still can crush an object only if
                # the arm presses through it; include only movable candidates.
                pass
            body_id = int(self.model.geom_bodyid[other])
            body = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, body_id) or f"body_{body_id}"
            if body in self.robot_model.robot_bodies:
                continue
            mujoco.mj_contactForce(self.model, d, i, arr)
            force = float(np.linalg.norm(arr[:3]))
            torque = float(np.linalg.norm(arr[3:]))
            normal = abs(float(arr[0]))
            tangent = math.hypot(float(arr[1]), float(arr[2]))
            arm_geom = g1 if a1 else g2
            arm_body = int(self.model.geom_bodyid[arm_geom])
            other_body = int(self.model.geom_bodyid[other])
            rel_lin = 0.0
            rel_ang = 0.0
            try:
                # True relative motion between the grasped body and the robot
                # link/finger in contact (not absolute world velocity).
                rel_lin = float(np.linalg.norm(d.cvel[other_body][3:6] - d.cvel[arm_body][3:6]))
                rel_ang = float(np.linalg.norm(d.cvel[other_body][:3] - d.cvel[arm_body][:3]))
            except Exception:
                pass
            rec = samples.setdefault(
                body,
                {
                    "body": body,
                    "force_n": 0.0,
                    "torque_nm": 0.0,
                    "contact_count": 0,
                    "relative_motion": False,
                    "slip": False,
                    "slip_velocity_m_s": 0.0,
                    "tangent_force_n": 0.0,
                    "friction_ratio": 0.0,
                },
            )
            rec["force_n"] = max(rec["force_n"], force)
            rec["torque_nm"] = max(rec["torque_nm"], torque)
            rec["contact_count"] += 1
            rec["tangent_force_n"] = max(rec["tangent_force_n"], tangent)
            rec["friction_ratio"] = max(rec["friction_ratio"], tangent / max(normal, 1e-6))
            slipping = bool(rel_lin > 0.012 or rel_ang > 0.25)
            rec["slip_velocity_m_s"] = max(rec["slip_velocity_m_s"], rel_lin)
            if slipping and normal > 0.02:
                rec["relative_motion"] = True
                rec["slip"] = True
        return list(samples.values())

    def _apply_damage_friction_locked(self, state: dict[str, Any]) -> None:
        """Apply a friction drop to bodies recorded as damaged (restored on reset)."""
        if not hasattr(self, "_damage_orig_friction"):
            self._damage_orig_friction: dict[int, np.ndarray] = {}
        damaged = set((state.get("damage") or {}).get("bodies", {}).keys())
        for gid in range(int(self.model.ngeom)):
            bid = int(self.model.geom_bodyid[gid])
            bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
            if bname in damaged:
                if gid not in self._damage_orig_friction:
                    self._damage_orig_friction[gid] = self.model.geom_friction[gid].copy()
                self.model.geom_friction[gid][0] = max(0.05, float(self._damage_orig_friction[gid][0]) * 0.25)
            elif gid in self._damage_orig_friction:
                self.model.geom_friction[gid] = self._damage_orig_friction[gid].copy()
                del self._damage_orig_friction[gid]
        for arm in self._arm_order:
            for gid in self._arms[arm].robot_geoms:
                pass

    def force_record(self) -> dict[str, Any]:
        """What happened to objects since the reset, for verifiers. No sensor reports it, so tools do not show it."""
        with self.lock:
            state = self._force_monitor.get_state() if self._force_monitor is not None else {}
            peaks = (
                self._force_monitor.peak_summary()
                if self._force_monitor is not None
                else {"max_ratio": 0.0, "bodies": {}}
            )
            return {
                "peak_force_n": round(self._peak_read_n, 4),
                "peak_ratio": peaks["max_ratio"],
                "body_peaks": peaks["bodies"],
                "damage": bool(state.get("damaged")),
                **{k: bool(state.get(k)) for k in ("overload", "slip", "active_slip")},
            }

    def note_force_read(self, peak_force_n: float) -> None:
        """Keep the largest force for :meth:`force_record`."""
        with self.lock:
            self._peak_read_n = max(self._peak_read_n, float(peak_force_n))

    def get_force_telemetry(self) -> dict[str, Any]:
        """Applied force, torque, contact impulses, grip strength and damage state.

        Evaluates the active arm's contacts against non-robot bodies and updates
        the deterministic :class:`~zion_agent.sim.force_monitor.ForceMonitor`.
        Thresholds are engineering estimates; exceeding them reports overload
        and can transition a body to a damaged/fault state (friction reduced).

        Returns:
            Dict with ``arm_id``, ``force_source``, ``applied_force_n``,
            ``contact_force_n``, ``grip_strength_n``, ``torque_nm`` (per joint),
            ``contact_impulses_ns`` (force * dt estimates), ``limits``,
            ``overload``, ``slip``, ``damage`` and ``checked_body_count``.
        """
        with self.lock:
            self._ensure_open()
            effort = self.get_gripper_effort()
            samples = self._contact_samples_locked()
            monitor_state = {
                "overload": False,
                "slip": False,
                "damaged": False,
                "damage": {"damaged": False, "bodies": {}, "fault_code": None, "fault_codes": [], "events": []},
                "bodies": {},
            }
            if self._force_monitor is not None:
                monitor_state = self._force_monitor.evaluate(samples, dt=self.dt)
                self._apply_damage_friction_locked(monitor_state)
            applied = float(effort.get("contact_force_n") or 0.0)
            # Peak arm contact force (links + fingers) and per-body impulses.
            max_force = max([applied] + [float(s["force_n"]) for s in samples])
            impulses = [
                {
                    "body": s["body"],
                    "force_n": round(float(s["force_n"]), 4),
                    "impulse_ns": round(float(s["force_n"]) * self.dt, 6),
                    "torque_nm": round(float(s["torque_nm"]), 4),
                    "contact_count": int(s["contact_count"]),
                }
                for s in samples
            ]
            limits = {}
            for body in {s["body"] for s in samples}:
                if self._force_monitor is not None:
                    limits[body] = self._force_monitor._limit(body)
            per_joint = {j: float(effort.get("torque_nm", {}).get(j, 0.0)) for j in self.joint_names}
            return {
                "arm_id": self._active_arm,
                "force_source": "sim_contact",
                "applied_force_n": round(applied, 4),
                "contact_force_n": round(applied, 4),
                "grip_strength_n": round(applied, 4),
                "left_force_n": effort.get("left_force_n"),
                "right_force_n": effort.get("right_force_n"),
                "contact_count": int(effort.get("contact_count", 0)),
                "peak_force_n": round(max_force, 4),
                "torque_nm": {k: round(v, 4) for k, v in per_joint.items()},
                "contact_impulses_ns": impulses,
                "contact_impulse_total_ns": round(sum(float(i["impulse_ns"]) for i in impulses), 6),
                "opening_percent": effort.get("opening_percent"),
                "width_m": effort.get("width_m"),
                "overload": bool(monitor_state.get("overload", False)),
                "peak_ratio": (
                    self._force_monitor.peak_summary()["max_ratio"] if self._force_monitor is not None else 0.0
                ),
                "body_peaks": (self._force_monitor.peak_summary()["bodies"] if self._force_monitor is not None else {}),
                "slip": bool(monitor_state.get("slip", False)),
                "slip_bodies": list(monitor_state.get("slip_bodies", [])),
                "active_slip": bool(monitor_state.get("active_slip", False)),
                "active_slip_bodies": list(monitor_state.get("active_slip_bodies", [])),
                "damage": monitor_state.get("damage"),
                "limits": limits,
                "configured_force_limits": self._force_limits,
                "checked_body_count": len(samples),
                "note": (
                    "Simulated contact force/torque in newtons/newton-metres; "
                    "impulses approximate force x timestep. Damage thresholds are estimates."
                ),
            }

    def get_tcp_pose(self) -> dict[str, Any]:
        """TCP pose from the ``tcp`` site: position (m) and quaternion ``[w,x,y,z]``."""
        with self.lock:
            # mj_step integrates qpos after computing kinematics, so refresh FK for qpos
            # consistency (and to match the pure-NumPy B601 kinematics exactly).
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            pos = np.array(self.data.site_xpos[self._tcp_site], dtype=float)
            mat = np.array(self.data.site_xmat[self._tcp_site], dtype=float).reshape(3, 3)
            quat = mat_to_quat(mat)
        return {"position": pos.tolist(), "quaternion": quat.tolist()}

    # ------------------------------------------------------------------ #
    # Physics & PD control
    # ------------------------------------------------------------------ #

    def _apply_controls_locked(self) -> None:
        """Drive every arm/gripper actuator according to its detected control type.

        Torque-motor robots (e.g. the B601) use the mass-matrix-aware PD +
        gravity compensation controller.  Menagerie position-servo actuators
        receive their target joint coordinate directly in actuator control
        units (``ctrl = offset + scale * q_target``).  Velocity actuators get
        a proportional command.  Dual-arm scenes drive all arms every step.
        """
        data = self.data
        spec = self.robot_model
        types = spec.actuator_types or {}
        need_torque = any(types.get(j, "torque") == "torque" for rt in self._arms.values() for j in rt.arm_joints)
        full_m = None
        have_m = False
        if need_torque:
            nv = int(self.model.nv)
            if getattr(self, "_mass_mat_buf", None) is None or self._mass_mat_buf.shape != (nv, nv):
                self._mass_mat_buf = np.zeros((nv, nv), dtype=float)
            try:
                mujoco.mj_fullM(self.model, data, self._mass_mat_buf)
                full_m = self._mass_mat_buf
                have_m = bool(np.all(np.isfinite(full_m)))
            except Exception:
                full_m = None
                have_m = False
        for _arm_name, rt in self._arms.items():
            q = np.array([data.qpos[rt.qpos_adr[j]] for j in rt.arm_joints])
            qd = np.array([data.qvel[rt.dof_adr[j]] for j in rt.arm_joints])
            tau: np.ndarray | None = None
            for i, name in enumerate(rt.arm_joints):
                aid = rt.act_ids[name]
                ctype = types.get(name, "torque")
                if ctype == "position":
                    scale = float(spec.actuator_ctrl_scale.get(name, 1.0))
                    offset = float(spec.actuator_ctrl_offset.get(name, 0.0))
                    val = offset + scale * float(rt.target_arm_rad[i])
                    if bool(self.model.actuator_ctrllimited[aid]):
                        lo_a, hi_a = self.model.actuator_ctrlrange[aid]
                        val = min(max(val, float(lo_a)), float(hi_a))
                    data.ctrl[aid] = float(val)
                elif ctype == "velocity":
                    val = float((rt.target_arm_rad[i] - q[i]) * 5.0)
                    if bool(self.model.actuator_ctrllimited[aid]):
                        lo_a, hi_a = self.model.actuator_ctrlrange[aid]
                        val = min(max(val, float(lo_a)), float(hi_a))
                    data.ctrl[aid] = float(val)
                else:
                    if tau is None:
                        arm_dofs = np.asarray(rt.arm_dof, dtype=int)
                        e_pos = rt.target_arm_rad - q
                        rhs = self._kp_arm * e_pos - self._kd_arm * qd
                        tau = rhs
                        try:
                            if have_m and full_m is not None:
                                m_arm = np.array(full_m[np.ix_(arm_dofs, arm_dofs)], dtype=float)
                                a_mat = m_arm + self.dt * np.diag(self._kd_arm)
                                w = np.linalg.solve(a_mat, rhs)
                                tau = m_arm @ w
                        except Exception:
                            tau = rhs
                        if self.gravity_compensation:
                            tau = tau + np.array([data.qfrc_bias[rt.dof_adr[j]] for j in rt.arm_joints])
                    data.ctrl[aid] = float(np.clip(tau[i], rt.ctrl_lo[i], rt.ctrl_hi[i]))
            if rt.has_gripper and rt.grip_qpos >= 0 and rt.grip_dof >= 0:
                gname = spec.gripper_name or "gripper"
                travel = float(spec.gripper_travel_m) or 1.0
                frac = min(1.0, max(0.0, float(rt.target_grip_m) / travel))
                gtype = types.get(gname, "torque")
                g_aids = list(rt.gripper_act_ids) or ([rt.act_ids[gname]] if gname in rt.act_ids else [])
                if gtype == "position":
                    for aid in g_aids:
                        if aid is None or aid < 0:
                            continue
                        aname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, int(aid)) or ""
                        base_name = aname[len(rt.prefix) :] if rt.prefix and aname.startswith(rt.prefix) else aname
                        closed = float(
                            spec.gripper_closed_ctrl.get(base_name, spec.gripper_closed_ctrl.get(aname, 0.0))
                        )
                        openv = float(spec.gripper_open_ctrl.get(base_name, spec.gripper_open_ctrl.get(aname, 1.0)))
                        val = closed + frac * (openv - closed)
                        if bool(self.model.actuator_ctrllimited[int(aid)]):
                            lo_a, hi_a = self.model.actuator_ctrlrange[int(aid)]
                            val = min(max(val, float(lo_a)), float(hi_a))
                        data.ctrl[int(aid)] = float(val)
                elif gtype == "velocity":
                    for aid in g_aids:
                        if aid is None or aid < 0:
                            continue
                        data.ctrl[int(aid)] = 0.0
                else:
                    qg = float(data.qpos[rt.grip_qpos])
                    qdg = float(data.qvel[rt.grip_dof])
                    target_q = float(spec.gripper_closed_q) + frac * (
                        float(spec.gripper_open_q) - float(spec.gripper_closed_q)
                    )
                    tg = spec.kp_gripper * (target_q - qg) - spec.kd_gripper * qdg
                    for aid in g_aids:
                        if aid is None or aid < 0:
                            continue
                        if bool(self.model.actuator_ctrllimited[int(aid)]):
                            lo_a, hi_a = self.model.actuator_ctrlrange[int(aid)]
                            val = min(max(tg, float(lo_a)), float(hi_a))
                        else:
                            val = tg
                        data.ctrl[int(aid)] = float(val)

    def _settle_locked(self, steps: int) -> None:
        self._step_locked(steps)
        self.settled_s += steps * self.dt

    def _step_locked(self, n: int = 1) -> None:
        for k in range(int(n)):
            self._apply_controls_locked()
            mujoco.mj_step(self.model, self.data)
            # Continuously evaluate contact telemetry/slip/damage while the
            # arm moves (also catches short micro-slides without requiring the
            # caller to poll telemetry at every instant).
            if self._force_monitor is not None and not getattr(self, "_suspend_force_monitor", False):
                self._force_eval_counter = getattr(self, "_force_eval_counter", 0) + 1
                if self._force_eval_counter % 10 == 0:
                    try:
                        samples = self._contact_samples_locked()
                        state = self._force_monitor.evaluate(samples, dt=self.dt * 10.0)
                        self._apply_damage_friction_locked(state)
                    except Exception:  # pragma: no cover - telemetry must not break physics
                        pass

    def step(self, n: int = 1) -> None:
        """Advance physics ``n`` steps holding the current control targets."""
        with self.lock:
            self._ensure_open()
            self._step_locked(n)

    def set_joint_targets(
        self,
        targets_deg: dict[str, float],
        *,
        gripper_percent: float | None = None,
    ) -> None:
        """Set joint-space control targets without running a motion profile.

        Used by RL environments and fast stepping loops.  Joint names/aliases
        are resolved for the active arm; targets are clipped to limits.
        ``gripper_percent`` is optional and maps 0..100 to the calibrated
        closed/open state of the selected robot's end effector.
        """
        with self.lock:
            self._ensure_open()
            rt = self._rt()
            for raw_name, value in (targets_deg or {}).items():
                name = self._normalize_joint(raw_name)
                v = float(value)
                if not math.isfinite(v):
                    raise RobotError("invalid_argument", f"Non-finite joint target for {name!r}.")
                lo, hi = self._limits_deg[name]
                v = min(max(v, lo), hi)
                if name in rt.arm_joints:
                    idx = rt.arm_joints.index(name)
                    rt.target_arm_rad[idx] = math.radians(v)
                elif rt.has_gripper and name == self.robot_model.gripper_name:
                    frac = min(1.0, max(0.0, v / (float(self.robot_model.gripper_raw_deg_max) or 1.0)))
                    rt.target_grip_m = frac * float(self.robot_model.gripper_travel_m)
            if gripper_percent is not None and rt.has_gripper:
                frac = min(1.0, max(0.0, float(gripper_percent) / 100.0))
                rt.target_grip_m = frac * float(self.robot_model.gripper_travel_m)

    def joint_change_for(self, tcp_change_m: Any, *, damping: float = 0.05) -> np.ndarray:
        """Joint changes (radians) that move the tool point by a small step in the arm's base frame.

        One damped least-squares step; the orientation is free. Large steps need :meth:`solve_ik`.
        """
        with self.lock:
            self._ensure_open()
            step = np.asarray(self.base_to_world(tcp_change_m)) - np.asarray(self.base_to_world([0.0, 0.0, 0.0]))
            jacobian = np.zeros((3, self.model.nv))
            mujoco.mj_jacSite(self.model, self.data, jacobian, None, self._tcp_site)
            j = jacobian[:, self._arm_dof]
            return j.T @ np.linalg.solve(j @ j.T + damping**2 * np.eye(3), step)

    def set_joint_state(
        self,
        positions_deg: dict[str, float] | None = None,
        *,
        gripper_percent: float | None = None,
        reset_velocities: bool = True,
    ) -> dict[str, float]:
        """Teleport the active arm to a joint state (configuration initialization).

        Used for configurable RL initial states; sets both qpos and controller
        targets so the arm holds the requested state.  Returns the applied
        canonical joint positions in degrees.
        """
        with self.lock:
            self._ensure_open()
            rt = self._rt()
            for raw_name, value in (positions_deg or {}).items():
                name = self._normalize_joint(raw_name)
                v = float(value)
                if not math.isfinite(v):
                    raise RobotError("invalid_argument", f"Non-finite joint state for {name!r}.")
                lo, hi = self._limits_deg[name]
                v = min(max(v, lo), hi)
                if name in rt.arm_joints:
                    idx = rt.arm_joints.index(name)
                    self.data.qpos[rt.qpos_adr[name]] = math.radians(v)
                    rt.target_arm_rad[idx] = math.radians(v)
                elif rt.has_gripper and name == self.robot_model.gripper_name:
                    frac = min(1.0, max(0.0, v / (float(self.robot_model.gripper_raw_deg_max) or 1.0)))
                    spec = self.robot_model
                    q_g = float(spec.gripper_closed_q) + frac * (
                        float(spec.gripper_open_q) - float(spec.gripper_closed_q)
                    )
                    self.data.qpos[rt.grip_qpos] = q_g
                    rt.target_grip_m = frac * float(spec.gripper_travel_m)
            if gripper_percent is not None and rt.has_gripper:
                frac = min(1.0, max(0.0, float(gripper_percent) / 100.0))
                spec = self.robot_model
                q_g = float(spec.gripper_closed_q) + frac * (float(spec.gripper_open_q) - float(spec.gripper_closed_q))
                self.data.qpos[rt.grip_qpos] = q_g
                rt.target_grip_m = frac * float(spec.gripper_travel_m)
            if reset_velocities:
                self.data.qvel[:] = 0.0
            mujoco.mj_forward(self.model, self.data)
            return self.get_joint_positions_deg()

    def set_body_pose(
        self,
        body_name: str,
        position_m: list[float] | np.ndarray,
        quaternion_wxyz: list[float] | None = None,
    ) -> bool:
        """Set the world pose of a free-joint body (object reset/randomization).

        Returns True when the body has a free joint and the pose was applied;
        raises ``RobotError('unknown_body')`` for missing bodies.
        """
        with self.lock:
            self._ensure_open()
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, str(body_name))
            if bid < 0:
                raise RobotError("unknown_body", f"Body {body_name!r} not found in scene {self.scene!r}.")
            jid = int(self.model.body_jntadr[bid])
            n = int(self.model.body_jntnum[bid])
            free_j = None
            for k in range(n):
                j = jid + k
                if int(self.model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
                    free_j = j
                    break
            if free_j is None:
                return False
            adr = int(self.model.jnt_qposadr[free_j])
            pos = np.asarray(position_m, dtype=float).reshape(3)
            quat = np.asarray(quaternion_wxyz if quaternion_wxyz is not None else [1.0, 0.0, 0.0, 0.0], dtype=float)
            nq = np.linalg.norm(quat)
            if nq <= 1e-9:
                quat = np.array([1.0, 0.0, 0.0, 0.0])
            else:
                quat = quat / nq
            self.data.qpos[adr : adr + 3] = pos
            self.data.qpos[adr + 3 : adr + 7] = quat
            dof = int(self.model.jnt_dofadr[free_j])
            self.data.qvel[dof : dof + 6] = 0.0
            mujoco.mj_forward(self.model, self.data)
            return True

    def arm_mount_pose(self, arm: str | None = None) -> dict[str, Any]:
        """World pose of an arm's mounting base (position + quaternion wxyz)."""
        arm_name = str(arm or self._active_arm)
        mount = next((m for m in self._mounts if str(m.get("name")) == arm_name), None)
        if mount is None:
            mount = self._mounts[0] if self._mounts else {}
        pos = [float(v) for v in (mount.get("pos") or [0.0, 0.0, 0.0])]
        yaw = math.radians(float(mount.get("yaw_deg", 0.0) or 0.0))
        return {
            "position_m": pos,
            "quaternion_wxyz": [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)],
            "yaw_deg": float(mount.get("yaw_deg", 0.0) or 0.0),
            "arm": arm_name,
        }

    def world_to_base(self, point_world: list[float] | np.ndarray, arm: str | None = None) -> list[float]:
        """Transform a world-frame point into the arm's base frame."""
        pose = self.arm_mount_pose(arm)
        p = np.asarray(point_world, dtype=float).reshape(3)
        m = np.asarray(pose["position_m"], dtype=float)
        from ..mathutil import quat_to_mat

        R = quat_to_mat(np.asarray(pose["quaternion_wxyz"], dtype=float))
        return (R.T @ (p - m)).tolist()

    def base_to_world(self, point_base: list[float] | np.ndarray, arm: str | None = None) -> list[float]:
        """Transform a point from the arm's base frame into world coordinates."""
        pose = self.arm_mount_pose(arm)
        p = np.asarray(point_base, dtype=float).reshape(3)
        m = np.asarray(pose["position_m"], dtype=float)
        from ..mathutil import quat_to_mat

        R = quat_to_mat(np.asarray(pose["quaternion_wxyz"], dtype=float))
        return (R @ p + m).tolist()

    def hold_current_position(self) -> None:
        """Set PD targets to the current joint positions (brake/hold)."""
        with self.lock:
            self._target_arm_rad[:] = [float(self.data.qpos[self._qpos_adr[j]]) for j in self.arm_joints]
            if self._has_gripper:
                spec = self.robot_model
                travel = float(spec.gripper_travel_m) or 1.0
                if spec.name == "rebot_b601_rs":
                    self._target_grip_m = float(np.clip(self.data.qpos[self._grip_qpos], 0.0, travel))
                else:
                    q = float(self.data.qpos[self._grip_qpos])
                    denom = float(spec.gripper_open_q) - float(spec.gripper_closed_q)
                    frac = (q - float(spec.gripper_closed_q)) / denom if abs(denom) > 1e-9 else 0.0
                    self._target_grip_m = float(np.clip(frac, 0.0, 1.0)) * travel

    def settle(self, seconds: float = 0.2) -> None:
        """Step physics for ``seconds`` holding the current targets (lets objects settle)."""
        with self.lock:
            self._ensure_open()
            self._step_locked(max(1, int(round(seconds / self.dt))))

    # ------------------------------------------------------------------ #
    # Motion
    # ------------------------------------------------------------------ #

    def _targets_to_rad(self, targets_deg: dict[str, float]) -> tuple[np.ndarray, float]:
        arm_rad = np.array(
            [
                math.radians(targets_deg.get(j, math.degrees(float(self.data.qpos[self._qpos_adr[j]]))))
                for j in self.arm_joints
            ],
            dtype=float,
        )
        gname = self.robot_model.gripper_name or "gripper"
        grip_deg = float(targets_deg.get(gname, self.get_gripper_raw_deg() if self._has_gripper else 0.0))
        grip_m = grip_deg / float(self.robot_model.gripper_raw_deg_max) * float(self.robot_model.gripper_travel_m)
        return arm_rad, grip_m

    def move_to_joints(
        self,
        targets_deg: dict[str, float],
        *,
        duration_s: float | None = None,
        max_velocity_deg_s: float | None = None,
        stop_event: threading.Event | None = None,
        estop_event: threading.Event | None = None,
        settle_s: float = 0.15,
        tolerance_deg: float = 2.0,
        blend: bool = True,
    ) -> dict[str, Any]:
        """Move joints to ``targets_deg`` using a smooth minimum-jerk profile.

        Args:
            targets_deg: Canonical joint names -> target degrees (missing joints hold).
            duration_s: Motion duration; ``None`` derives it from the largest
                joint delta and ``max_velocity_deg_s`` (default 60 deg/s).
            max_velocity_deg_s: Velocity used when ``duration_s`` is None.
            stop_event: When set during motion, the arm brakes at the current pose.
            estop_event: When set during motion, motion aborts with ``estop``.
            settle_s: Extra hold time after the profile to let PD converge.
            tolerance_deg: Final position error considered "reached".
            blend: Use cosine ease-in/ease-out (False = linear).

        Returns:
            Dict with ``ok``, ``reached``, ``message``, ``final_positions_deg``,
            ``error_deg``, ``duration_s``, ``steps``.
        """
        with self.lock:
            self._ensure_open()
            names_ok = {self._normalize_joint(k): float(v) for k, v in targets_deg.items()}
            start_deg = self.get_joint_positions_deg()
            goal = {j: start_deg[j] for j in self.joint_names}
            for k, v in names_ok.items():
                if k not in goal:
                    raise RobotError(
                        "invalid_joint",
                        f"Joint {k!r} is not actuated in simulation (available: {', '.join(self.joint_names)}).",
                    )
                if not math.isfinite(v):
                    raise RobotError("invalid_argument", f"Non-finite target for joint {k!r}.")
                lo, hi = self._limits_deg[k]
                goal[k] = min(max(v, lo), hi)
            start_arm = np.array([start_deg[j] for j in self.arm_joints])
            goal_arm = np.array([goal[j] for j in self.arm_joints])
            # Controller targets are in radians; keep the degree copies for delta math.
            start_arm_rad = np.radians(start_arm)
            goal_arm_rad = np.radians(goal_arm)
            gname = self.robot_model.gripper_name
            raw_max = float(self.robot_model.gripper_raw_deg_max)
            travel_m = float(self.robot_model.gripper_travel_m)
            start_g = start_deg.get(gname, 0.0) if gname else 0.0
            hold_grip_target = False
            hold_grip_m = 0.0
            if gname and gname in names_ok:
                goal_g = goal.get(gname, start_g)
            elif gname:
                # Preserve the commanded gripper preload when moving the arm
                # without a gripper target.  Interpolating from the *measured*
                # opening to this target would momentarily drop the PD target
                # to the current finger position, releasing contact force and
                # letting a held object slip during the first part of every
                # arm motion.  Hold the previous commanded preload constant
                # for the whole motion instead.
                hold_grip_target = True
                hold_grip_m = float(self._target_grip_m)
                goal_g = hold_grip_m / max(travel_m, 1e-9) * raw_max
            else:
                goal_g = 0.0
            grip_delta = 0.0 if hold_grip_target else (abs(goal_g - start_g) / max(raw_max / 10.0, 1.0))
            max_delta = max(
                float(np.max(np.abs(goal_arm - start_arm))) if self.n_arm else 0.0,
                grip_delta,
            )
            if duration_s is None:
                vmax = float(max_velocity_deg_s or 60.0)
                dur = min(8.0, max(0.15, max_delta / max(vmax, 1.0)))
            else:
                dur = float(duration_s)
            dur = min(max(dur, 0.02), 30.0)
            n = max(1, int(round(dur / self.dt)))
            total_steps = n + int(round(max(0.0, settle_s) / self.dt))
            if total_steps > self.max_steps_per_call:
                raise SimError(
                    "motion_too_long",
                    f"Motion needs {total_steps} physics steps which exceeds the limit "
                    f"of {self.max_steps_per_call}. Reduce duration_s.",
                )
            start_time = time.monotonic()
            steps_done = 0
            aborted: str | None = None
            for k in range(1, n + 1):
                if estop_event is not None and estop_event.is_set():
                    aborted = "estop"
                    break
                if stop_event is not None and stop_event.is_set():
                    aborted = "stopped"
                    break
                s = k / n
                b = 0.5 - 0.5 * math.cos(math.pi * s) if blend else s
                self._target_arm_rad[:] = start_arm_rad + (goal_arm_rad - start_arm_rad) * b
                if self._has_gripper:
                    if hold_grip_target:
                        self._target_grip_m = hold_grip_m
                    else:
                        self._target_grip_m = (start_g + (goal_g - start_g) * b) / raw_max * travel_m
                self._step_locked(1)
                steps_done += 1
            if aborted is not None:
                self.hold_current_position()
                final = self.get_joint_positions_deg()
                if aborted == "estop":
                    return {
                        "ok": False,
                        "reached": False,
                        "message": "Emergency stop latched during motion.",
                        "final_positions_deg": final,
                        "error_deg": 0.0,
                        "duration_s": time.monotonic() - start_time,
                        "steps": steps_done,
                        "code": "estop",
                    }
                return {
                    "ok": True,
                    "reached": False,
                    "message": "Motion stopped by request; holding current pose.",
                    "final_positions_deg": final,
                    "error_deg": 0.0,
                    "duration_s": time.monotonic() - start_time,
                    "steps": steps_done,
                    "code": "stopped",
                }
            # Hold the goal while settling.
            self._target_arm_rad[:] = goal_arm_rad
            if self._has_gripper:
                self._target_grip_m = hold_grip_m if hold_grip_target else goal_g / raw_max * travel_m
            self._settle_locked(max(0, total_steps - n))
            steps_done += max(0, total_steps - n)
            # Closed-loop settle extension: wait a little longer if joint
            # tracking is still converging after the nominal settle window.
            extra_budget = int(round(0.6 / max(self.dt, 1e-6)))
            extra_done = 0
            while extra_done < extra_budget:
                q_now = np.array([self.data.qpos[self._qpos_adr[j]] for j in self.arm_joints])
                if float(np.max(np.abs(goal_arm_rad - q_now))) <= math.radians(0.06):
                    break
                chunk = min(20, extra_budget - extra_done)
                self._settle_locked(chunk)
                steps_done += chunk
                extra_done += chunk
            final = self.get_joint_positions_deg()
            diffs = {j: abs(final[j] - goal[j]) for j in self.joint_names}
            arm_err = max((diffs[j] for j in self.arm_joints), default=0.0)
            # Only arm joints decide "reached": the gripper may stall against an
            # object or at its mechanical stop (e.g. closing on a cube), which is
            # expected and not an arm tracking failure.
            reached = arm_err <= tolerance_deg
            return {
                "ok": True,
                "reached": bool(reached),
                "message": "reached target"
                if reached
                else f"holding pose near target (max arm error {arm_err:.2f} deg)",
                "final_positions_deg": final,
                "error_deg": round(float(arm_err), 3),
                "duration_s": time.monotonic() - start_time,
                "steps": steps_done,
                "code": "ok" if reached else "not_reached",
            }

    def set_gripper_open_percent(
        self,
        open_percent: float,
        *,
        duration_s: float | None = None,
        stop_event: threading.Event | None = None,
        estop_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Open/close the gripper; ``open_percent`` is clamped to 0..100."""
        if not self._has_gripper:
            raise RobotError("unsupported", f"{self.robot_model.label} has no gripper.")
        pct = float(min(100.0, max(0.0, open_percent)))
        raw_deg = pct / 100.0 * float(self.robot_model.gripper_raw_deg_max)
        dur = duration_s if duration_s is not None else 0.4 + 0.6 * abs(pct - self.get_gripper_open_percent()) / 100.0
        res = self.move_to_joints(
            {self.robot_model.gripper_name: raw_deg},
            duration_s=dur,
            stop_event=stop_event,
            estop_event=estop_event,
            settle_s=0.2,
        )
        res["gripper_open_percent"] = self.get_gripper_open_percent()
        return res

    def stream_gripper(self, open_percent: float, duration_s: float, stopped: Callable[[], bool]) -> None:
        """Move the gripper command to ``open_percent`` at constant speed, without waiting for the fingers.

        Consecutive calls join into one motion, because each starts from the last command and not from where
        the fingers are.
        """
        with self.lock:
            self._ensure_open()
            start = self._target_grip_m
            goal = min(100.0, max(0.0, open_percent)) / 100.0 * float(self.robot_model.gripper_travel_m)
            steps = max(1, round(duration_s / self.dt))
            for i in range(1, steps + 1):
                if stopped():
                    return
                self._target_grip_m = start + (goal - start) * i / steps
                self._step_locked(1)

    # ------------------------------------------------------------------ #
    # Inverse kinematics
    # ------------------------------------------------------------------ #

    def move_trajectory(
        self,
        waypoints_deg: list[dict[str, float]],
        *,
        durations_s: list[float] | None = None,
        stop_event: threading.Event | None = None,
        estop_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Execute joint waypoints in one continuous motion (simulation).

        The per-waypoint PD targets are linearly/min-jerk interpolated across
        ``durations_s`` (derived from joint deltas at 60 deg/s when omitted).
        Stops at the first aborted waypoint.
        """
        with self.lock:
            self._ensure_open()
            if not waypoints_deg:
                return {"ok": True, "reached": True, "message": "Empty trajectory (no motion).", "waypoints": 0}
            prev = np.array([float(self.data.qpos[self._qpos_adr[j]]) for j in self.arm_joints])
            prev_deg = [math.degrees(float(v)) for v in prev]
            for i, wp in enumerate(waypoints_deg):
                target = [float(wp.get(j, prev_deg[k])) for k, j in enumerate(self.arm_joints)]
                delta = max((abs(target[k] - prev_deg[k]) for k in range(self.n_arm)), default=0.0)
                dur = durations_s[i] if durations_s and i < len(durations_s) else None
                if dur is None:
                    dur = min(5.0, max(0.08, float(delta) / 60.0))
                dur = float(dur)
                n = max(1, int(round(dur / self.dt)))
                start_rad = np.radians(prev_deg)
                goal_rad = np.radians(target)
                for k in range(1, n + 1):
                    s = k / float(n)
                    b = 0.5 - 0.5 * math.cos(math.pi * s)
                    self._target_arm_rad[:] = start_rad + (goal_rad - start_rad) * b
                    if stop_event is not None and stop_event.is_set():
                        self.hold_current_position()
                        return {
                            "ok": True,
                            "reached": False,
                            "code": "stopped",
                            "message": "Trajectory stopped by request; holding current pose.",
                        }
                    if estop_event is not None and estop_event.is_set():
                        self.hold_current_position()
                        return {
                            "ok": False,
                            "reached": False,
                            "code": "estop",
                            "message": "Emergency stop latched during trajectory.",
                        }
                    self._step_locked(1)
                self._settle_locked(int(round(0.05 / self.dt)))
                prev_deg = target
            final = self.get_joint_positions_deg()
            diffs = [abs(final[j] - prev_deg[k]) for k, j in enumerate(self.arm_joints)]
            reached = max(diffs, default=0.0) <= 2.0
            return {
                "ok": True,
                "reached": bool(reached),
                "message": "trajectory executed"
                if reached
                else f"trajectory finished near target (max {max(diffs, default=0.0):.2f} deg error)",
                "waypoints": len(waypoints_deg),
                "final_positions_deg": final,
            }

    def solve_ik(
        self,
        target_position_m: list[float] | np.ndarray,
        target_quaternion_wxyz: list[float] | None = None,
        *,
        q_init_deg: dict[str, float] | np.ndarray | None = None,
        max_iterations: int = 120,
        position_tolerance_m: float = 0.004,
        rotation_tolerance_rad: float = 0.04,
        damping: float = 0.05,
        orientation_weight: float = 0.5,
        max_step_rad: float = 0.25,
        try_ready_seed: bool = True,
    ) -> IKResult:
        """Damped least-squares IK for the TCP site.

        Does not move the robot and restores the simulation state before
        returning.  Position-only when ``target_quaternion_wxyz`` is None.

        Args:
            target_position_m: Desired TCP position in the world/base frame.
            target_quaternion_wxyz: Desired TCP orientation ``[w,x,y,z]`` or None.
            q_init_deg: Optional seed (dict or array of 6 arm joint degrees).
            max_iterations: Iteration limit per seed.
            position_tolerance_m / rotation_tolerance_rad: Convergence tolerances.
            damping: DLS damping factor (radians scale).
            orientation_weight: Weight of orientation error relative to position.
            max_step_rad: Per-iteration joint step clamp.
            try_ready_seed: Retry from the ready pose if the first seed fails.

        Returns:
            :class:`IKResult` with arm joint positions in canonical degrees
            (gripper excluded) and residual errors.
        """
        target_pos = np.asarray(target_position_m, dtype=float).reshape(3)
        if not np.all(np.isfinite(target_pos)):
            raise RobotError("invalid_argument", "IK target position must be finite.")
        target_quat = quat_normalize(target_quaternion_wxyz) if target_quaternion_wxyz is not None else None
        with self.lock:
            self._ensure_open()
            lo = np.array([math.radians(self._limits_deg[j][0]) for j in self.arm_joints])
            hi = np.array([math.radians(self._limits_deg[j][1]) for j in self.arm_joints])
            saved_qpos = self.data.qpos.copy()
            saved_qvel = self.data.qvel.copy()
            try:
                seeds: list[np.ndarray] = []
                current_seed = np.array([float(self.data.qpos[a]) for a in self._arm_qpos])
                if q_init_deg is not None:
                    if isinstance(q_init_deg, dict):
                        seeds.append(np.array([math.radians(float(q_init_deg.get(j, 0.0))) for j in self.arm_joints]))
                    else:
                        seeds.append(np.radians(np.asarray(q_init_deg, dtype=float).reshape(self.n_arm)))
                else:
                    seeds.append(current_seed)
                if try_ready_seed:
                    for sd in self.robot_model.ik_seeds_deg:
                        seeds.append(np.radians(np.array(sd, dtype=float)))
                solutions: list[IKResult] = []
                best: IKResult | None = None
                for seed in seeds:
                    res = self._ik_from_seed_locked(
                        target_pos,
                        target_quat,
                        np.clip(seed, lo, hi),
                        lo,
                        hi,
                        max_iterations,
                        position_tolerance_m,
                        rotation_tolerance_rad,
                        damping,
                        orientation_weight,
                        max_step_rad,
                    )
                    if best is None or (res.position_error_m + 0.1 * res.rotation_error_rad) < (
                        best.position_error_m + 0.1 * best.rotation_error_rad
                    ):
                        best = res
                    if res.converged:
                        solutions.append(res)
                # Rank converged solutions: smallest joint travel from the seed/current
                # configuration first, then largest joint-limit margin (ties: first seed).
                ref = seeds[0]

                def _score(r: IKResult) -> tuple[float, float]:
                    q = np.radians([r.joint_positions_deg[j] for j in self.arm_joints])
                    travel = float(np.max(np.abs(q - ref))) if len(q) else 0.0
                    margin = float(np.min(np.minimum(q - lo, hi - q))) if len(q) else 0.0
                    return (round(travel, 6), -round(margin, 6))

                if solutions:
                    solutions.sort(key=_score)
                    return solutions[0]
                assert best is not None
                return best
            finally:
                self.data.qpos[:] = saved_qpos
                self.data.qvel[:] = saved_qvel
                mujoco.mj_forward(self.model, self.data)

    def _ik_from_seed_locked(
        self,
        target_pos: np.ndarray,
        target_quat: np.ndarray | None,
        q: np.ndarray,
        lo: np.ndarray,
        hi: np.ndarray,
        max_iterations: int,
        pos_tol: float,
        rot_tol: float,
        damping: float,
        orientation_weight: float,
        max_step_rad: float,
    ) -> IKResult:
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        n = 3 if target_quat is None else 6
        best_q = q.copy()
        best_pos_err = float("inf")
        best_rot_err = float("inf")
        converged = False
        it = 0
        for it in range(1, max_iterations + 1):
            self.data.qpos[self._arm_qpos] = q
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            site_pos = np.array(self.data.site_xpos[self._tcp_site], dtype=float)
            site_mat = np.array(self.data.site_xmat[self._tcp_site], dtype=float).reshape(3, 3)
            e_pos = target_pos - site_pos
            pos_err = float(np.linalg.norm(e_pos))
            rot_err = 0.0
            if target_quat is not None:
                cur_quat = mat_to_quat(site_mat)
                e_rot = quat_error_rotvec(target_quat, cur_quat)
                rot_err = float(np.linalg.norm(e_rot))
            if pos_err + 0.1 * rot_err < best_pos_err + 0.1 * best_rot_err:
                best_pos_err, best_rot_err, best_q = pos_err, rot_err, q.copy()
            if pos_err <= pos_tol and (target_quat is None or rot_err <= rot_tol):
                converged = True
                best_q = q.copy()
                break
            mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self._tcp_site)
            jp = jacp[:, self._arm_dof]
            if target_quat is None:
                J = jp
                err = e_pos
            else:
                jr = jacr[:, self._arm_dof]
                J = np.vstack([jp, orientation_weight * jr])
                err = np.concatenate([e_pos, orientation_weight * e_rot])
            # Adaptive damping: larger steps far from the goal, precise near it.
            lam = damping * (2.0 if pos_err > 0.1 else 1.0)
            A = J @ J.T + (lam * lam) * np.eye(n)
            try:
                dq = J.T @ np.linalg.solve(A, err)
            except np.linalg.LinAlgError:  # pragma: no cover - singular safeguard
                dq = J.T @ np.linalg.lstsq(A, err, rcond=None)[0]
            m = float(np.max(np.abs(dq)))
            if m > max_step_rad:
                dq *= max_step_rad / m
            q = np.clip(q + dq, lo, hi)
        self.data.qpos[self._arm_qpos] = best_q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        return IKResult(
            converged=converged,
            joint_positions_deg={j: math.degrees(float(best_q[i])) for i, j in enumerate(self.arm_joints)},
            position_error_m=best_pos_err,
            rotation_error_rad=best_rot_err,
            iterations=it,
            message="converged" if converged else "did not converge to tolerance",
        )

    def move_to_pose(
        self,
        position_m: list[float],
        quaternion_wxyz: list[float] | None = None,
        *,
        duration_s: float | None = None,
        stop_event: threading.Event | None = None,
        estop_event: threading.Event | None = None,
        **ik_kwargs: Any,
    ) -> dict[str, Any]:
        """IK + joint-space motion to a Cartesian TCP pose.

        Returns a dict with ``ok``, ``reached``, ``converged``, ``ik``,
        ``final_tcp_position_error_m`` and motion fields.  If IK cannot reach
        the target within 1.5 cm the robot does not move and ``ok`` is False
        with ``code="ik_unreachable"``.
        """
        with self.lock:
            ik = self.solve_ik(position_m, quaternion_wxyz, **ik_kwargs)
            rot_tol = float(ik_kwargs.get("rotation_tolerance_rad", 0.04))
            rot_bad = quaternion_wxyz is not None and ik.rotation_error_rad > max(rot_tol, 0.04) * 1.25
            if (not ik.converged and ik.position_error_m > 0.015) or rot_bad:
                msg = f"IK did not converge: position error {ik.position_error_m * 100:.2f} cm"
                if rot_bad:
                    msg += f", rotation error {math.degrees(ik.rotation_error_rad):.1f} deg"
                return {
                    "ok": False,
                    "reached": False,
                    "converged": False,
                    "code": "ik_unreachable",
                    "message": msg,
                    "ik": ik.to_dict(),
                }
            res = self.move_to_joints(
                ik.joint_positions_deg,
                duration_s=duration_s,
                stop_event=stop_event,
                estop_event=estop_event,
            )
            target = np.asarray(position_m, dtype=float).reshape(3)
            tcp = self.get_tcp_pose()
            pos_err = float(np.linalg.norm(target - np.asarray(tcp["position"])))
            res["ik"] = ik.to_dict()
            res["converged"] = bool(ik.converged)
            res["final_tcp_position_error_m"] = pos_err
            res["reached"] = bool(res.get("reached") and pos_err < 0.015)
            return res

    def move_linear(
        self,
        position_m: list[float] | np.ndarray,
        quaternion_wxyz: list[float] | None = None,
        *,
        duration_s: float | None = None,
        stop_event: threading.Event | None = None,
        estop_event: threading.Event | None = None,
        keep_orientation: bool = True,
        max_step_m: float = 0.004,
        max_rot_step_rad: float = 0.05,
        max_waypoints: int = 80,
        position_tolerance_m: float = 0.002,
        rotation_tolerance_rad: float = 0.02,
        settle_s: float = 0.15,
        final_position_tolerance_m: float = 0.012,
    ) -> dict[str, Any]:
        """Move the TCP along a straight line to ``position_m`` (orientation slerp).

        The path is planned first: N waypoints (≤ ``max_waypoints``) are spaced along the
        line/rotation, each solved with IK seeded by the previous solution.  If any waypoint
        is unreachable the robot does not move and ``code="ik_unreachable"`` is returned.
        The joint trajectory through the waypoints is then executed with the PD controller.

        Args:
            position_m: Target TCP position in metres (base frame).
            quaternion_wxyz: Target orientation; ``None`` keeps the start orientation when
                ``keep_orientation=True``, otherwise orientation is left free.
            duration_s: Total duration; ``None`` derives it from the joint path length
                (60 °/s, minimum 0.3 s).
            stop_event / estop_event: Cooperative stop / e-stop events.
            keep_orientation: Keep the start orientation when no target quaternion is given.
            max_step_m / max_rot_step_rad: Maximum TCP translation / rotation per waypoint.
            max_waypoints: Cap on the waypoint count (steps are enlarged if needed).
            position_tolerance_m / rotation_tolerance_rad: IK tolerance per waypoint.
            settle_s: Extra hold at the goal.
            final_position_tolerance_m: Final TCP distance from the target for ``reached``.

        Returns:
            Dict with ``ok``, ``reached``, ``converged``, ``code``, ``message``,
            ``waypoints``, ``path_length_m``, ``final_tcp_position_error_m``,
            ``final_tcp_orientation_error_rad`` and ``final_tcp_pose``.
        """
        with self.lock:
            self._ensure_open()
            target = np.asarray(position_m, dtype=float).reshape(3)
            if target.shape != (3,) or not np.all(np.isfinite(target)):
                raise RobotError("invalid_argument", "move_linear target position must be 3 finite numbers.")
            start = self.get_tcp_pose()
            p0 = np.asarray(start["position"], dtype=float)
            q0 = quat_normalize(start["quaternion"])
            if quaternion_wxyz is not None:
                q_target: np.ndarray | None = quat_normalize(quaternion_wxyz)
            elif keep_orientation:
                q_target = q0.copy()
            else:
                q_target = None
            start_deg = self.get_joint_positions_deg()
            q_start = [float(start_deg[j]) for j in self.arm_joints]
            dist = float(np.linalg.norm(target - p0))
            ang = quat_angle_between(q0, q_target) if q_target is not None else 0.0
            n = max(1, int(math.ceil(dist / max(max_step_m, 1e-4))), int(math.ceil(ang / max(max_rot_step_rad, 1e-4))))
            n = min(n, max(1, int(max_waypoints)))
            waypoints: list[list[float]] = []
            prev_seed = list(q_start)
            for k in range(1, n + 1):
                s = k / float(n)
                wp_pos = p0 + (target - p0) * s
                wp_quat = quat_slerp(q0, q_target, s) if q_target is not None else None
                ik = self.solve_ik(
                    wp_pos,
                    wp_quat,
                    q_init_deg=prev_seed,
                    max_iterations=(120 if k == 1 else 60),
                    position_tolerance_m=position_tolerance_m,
                    rotation_tolerance_rad=rotation_tolerance_rad,
                    try_ready_seed=(k == 1),
                )
                ok_wp = ik.converged or (
                    ik.position_error_m <= max(position_tolerance_m, 0.004)
                    and (wp_quat is None or ik.rotation_error_rad <= max(rotation_tolerance_rad, 0.04))
                )
                if not ok_wp:
                    return {
                        "ok": False,
                        "reached": False,
                        "converged": False,
                        "code": "ik_unreachable",
                        "message": (
                            f"Linear path waypoint {k}/{n} is not reachable (position error {ik.position_error_m * 100:.2f} cm, "
                            f"rotation error {math.degrees(ik.rotation_error_rad):.1f} deg); the robot did not move."
                        ),
                        "waypoints": 0,
                        "failed_waypoint": k - 1,
                        "path_length_m": dist,
                        "target_pose_m": [round(float(v), 5) for v in target],
                        "target_quaternion_wxyz": [round(float(v), 6) for v in q_target]
                        if q_target is not None
                        else None,
                        "ik": ik.to_dict(),
                        "final_tcp_pose": self.get_tcp_pose(),
                    }
                prev_seed = [ik.joint_positions_deg[j] for j in self.arm_joints]
                waypoints.append(prev_seed)
            # Joint-space path length and timing.
            path_deg = 0.0
            prev = q_start
            for wp in waypoints:
                path_deg += max((abs(wp[i] - prev[i]) for i in range(self.n_arm)), default=0.0)
                prev = wp
            if duration_s is None:
                dur = min(15.0, max(0.3, path_deg / 60.0))
            else:
                dur = min(30.0, max(0.05, float(duration_s)))
            total_steps = max(2, int(round(dur / self.dt)))
            settle_steps = max(0, int(round(max(0.0, settle_s) / self.dt)))
            if total_steps + settle_steps > self.max_steps_per_call:
                raise SimError("motion_too_long", "Linear motion exceeds max_steps_per_call; reduce duration_s.")
            t_start = time.monotonic()
            aborted: str | None = None
            steps_done = 0
            for step_idx in range(1, total_steps + 1):
                if estop_event is not None and estop_event.is_set():
                    aborted = "estop"
                    break
                if stop_event is not None and stop_event.is_set():
                    aborted = "stopped"
                    break
                u = step_idx / float(total_steps)
                seg_f = u * n
                seg_idx = min(n - 1, int(seg_f))
                local = seg_f - seg_idx
                local_b = 0.5 - 0.5 * math.cos(math.pi * local)  # ease within each waypoint segment
                a = q_start if seg_idx == 0 else waypoints[seg_idx - 1]
                b = waypoints[seg_idx]
                self._target_arm_rad[:] = np.radians([a[i] + (b[i] - a[i]) * local_b for i in range(self.n_arm)])
                self._step_locked(1)
                steps_done += 1
            if aborted is not None:
                self.hold_current_position()
                pose = self.get_tcp_pose()
                msg = {
                    "estop": "Emergency stop latched during linear motion.",
                    "stopped": "Linear motion stopped by request; holding current pose.",
                }[aborted]
                return {
                    "ok": aborted != "estop",
                    "reached": False,
                    "converged": False,
                    "code": aborted,
                    "message": msg,
                    "waypoints": n,
                    "path_length_m": dist,
                    "duration_s": time.monotonic() - t_start,
                    "steps": steps_done,
                    "final_tcp_position_error_m": float(np.linalg.norm(target - np.asarray(pose["position"]))),
                    "final_tcp_orientation_error_rad": quat_angle_between(pose["quaternion"], q_target)
                    if q_target is not None
                    else 0.0,
                    "final_tcp_pose": pose,
                }
            final = waypoints[-1]
            final_rad = np.radians(final)
            self._target_arm_rad[:] = final_rad
            self._settle_locked(settle_steps)
            steps_done += settle_steps
            # Adaptive extra settle for precise final TCP placement (bounded).
            extra_budget = int(round(0.6 / max(self.dt, 1e-6)))
            extra_done = 0
            while extra_done < extra_budget:
                q_now = np.array([self.data.qpos[self._qpos_adr[j]] for j in self.arm_joints])
                if float(np.max(np.abs(final_rad - q_now))) <= math.radians(0.06):
                    break
                chunk = min(20, extra_budget - extra_done)
                self._settle_locked(chunk)
                steps_done += chunk
                extra_done += chunk
            pose = self.get_tcp_pose()
            pos_err = float(np.linalg.norm(target - np.asarray(pose["position"])))
            rot_err = quat_angle_between(pose["quaternion"], q_target) if q_target is not None else 0.0
            reached = pos_err <= final_position_tolerance_m and (q_target is None or rot_err <= 0.08)
            return {
                "ok": True,
                "reached": bool(reached),
                "converged": True,
                "code": "ok" if reached else "not_reached",
                "message": (
                    "reached target along straight-line path"
                    if reached
                    else f"finished linear path (TCP error {pos_err * 1000:.1f} mm, {math.degrees(rot_err):.2f} deg)"
                ),
                "waypoints": n,
                "path_length_m": dist,
                "duration_s": time.monotonic() - t_start,
                "steps": steps_done,
                "final_tcp_position_error_m": pos_err,
                "final_tcp_orientation_error_rad": rot_err,
                "final_tcp_pose": pose,
                "target_pose_m": [round(float(v), 5) for v in target],
                "target_quaternion_wxyz": [round(float(v), 6) for v in q_target] if q_target is not None else None,
            }

    # ------------------------------------------------------------------ #
    # Rendering & cameras
    # ------------------------------------------------------------------ #

    def camera_names(self) -> list[str]:
        """Names of cameras defined in the scene (including the wrist camera)."""
        out = []
        for i in range(self.model.ncam):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_CAMERA, i)
            if name:
                out.append(name)
        return out

    def _get_renderer(self, camera: str, width: int, height: int) -> tuple[Any, Any]:
        """Return a cached (Renderer, MjvOption) pair; creates it on first use."""
        key = (camera, int(width), int(height))
        if key in self._renderers:
            return self._renderers[key]
        if key in self._render_failures:
            raise SimError("render_unavailable", self._render_failures[key])
        try:
            renderer = mujoco.Renderer(self.model, height=int(height), width=int(width))
            opt = mujoco.MjvOption()
            # Render visual geoms (group 1) and default geoms (group 0); hide collision
            # proxies (group 3) and inactive wrist-camera variants (group 4).
            opt.geomgroup[:] = [1, 1, 0, 0, 0, 0]
            self._renderers[key] = (renderer, opt)
            return renderer, opt
        except Exception as exc:
            msg = f"Offscreen rendering unavailable for {camera!r} at {width}x{height}: {exc}"
            self._render_failures[key] = msg
            raise SimError("render_unavailable", msg) from exc

    def render(
        self,
        camera: str = "overhead_rgb",
        *,
        width: int | None = None,
        height: int | None = None,
        depth: bool = False,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Render an RGB image and, optionally, a metric depth map.

        Args:
            camera: Camera name from :meth:`camera_names`.
            width / height: Output resolution (defaults to engine resolution).
            depth: Also render depth (metres along the camera optical axis).

        Returns:
            ``(rgb, depth)`` where ``rgb`` is ``uint8 (H, W, 3)`` and ``depth``
            is ``float32 (H, W)`` in metres or ``None``.

        Raises:
            SimError: ``closed``, ``unknown_camera`` or ``render_unavailable``.

        Thread-safety: safe to call from any thread; the actual GL work is
        executed on the engine's dedicated render thread.
        """
        self._ensure_open()
        return self._on_render_thread(lambda: self._render_impl(camera, width=width, height=height, depth=depth))

    def _get_observer_renderer(self, width: int, height: int) -> tuple[Any, Any]:
        """Return a cached offscreen renderer for the free observer camera.

        The observer renderer is used only by the human-facing visualizer; it is
        never exposed to tools or the model under test.
        """
        key = (int(width), int(height))
        if key in self._observer_renderers:
            return self._observer_renderers[key]
        if key in self._render_failures:
            raise SimError("render_unavailable", self._render_failures[key])
        try:
            # A context takes its largest size from the model when it is made. Only this one needs more.
            screen = self.model.vis.global_
            largest = (int(screen.offwidth), int(screen.offheight))
            screen.offwidth, screen.offheight = max(largest[0], int(width)), max(largest[1], int(height))
            try:
                renderer = mujoco.Renderer(self.model, height=int(height), width=int(width))
            finally:
                screen.offwidth, screen.offheight = largest
            opt = mujoco.MjvOption()
            opt.geomgroup[:] = [1, 1, 0, 0, 0, 0]
            self._observer_renderers[key] = (renderer, opt)
            return renderer, opt
        except Exception as exc:
            msg = f"Observer rendering unavailable at {width}x{height}: {exc}"
            self._render_failures[key] = msg
            raise SimError("render_unavailable", msg) from exc

    def render_observer(
        self,
        *,
        width: int = 480,
        height: int = 360,
        lookat: tuple[float, float, float] | list[float] = (0.30, 0.0, 0.18),
        distance: float = 0.85,
        azimuth: float = 140.0,
        elevation: float = -25.0,
        depth: bool = False,
        show_contacts: bool = True,
        markers: list[tuple[Any, float, tuple[float, float, float, float]]] | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Render the scene from a movable free observer camera (human/debug view).

        This is the interactive MuJoCo orbit camera used by the live simulation
        visualizer.  It renders the real physics state on the engine's dedicated
        render thread and must never be routed to model-facing observations.

        Args:
            width / height: Output resolution in pixels.
            lookat: World-frame point (metres) the camera orbits/looks at.
            distance: Distance from ``lookat`` in metres.
            azimuth / elevation: MuJoCo free-camera angles in degrees.
            depth: Also return a metric depth map.
            show_contacts: Overlay MuJoCo contact points (debugging aid).
            markers: Spheres to draw into this picture only, as (position, radius, RGBA).

        Returns:
            ``(rgb, depth)`` where ``depth`` is ``None`` unless requested.
        """
        self._ensure_open()
        return self._on_render_thread(
            lambda: self._render_observer_impl(
                width=width,
                height=height,
                lookat=lookat,
                distance=distance,
                azimuth=azimuth,
                elevation=elevation,
                depth=depth,
                show_contacts=show_contacts,
                markers=markers or [],
            )
        )

    def _render_observer_impl(
        self,
        *,
        width: int,
        height: int,
        lookat: tuple[float, float, float] | list[float],
        distance: float,
        azimuth: float,
        elevation: float,
        depth: bool,
        show_contacts: bool,
        markers: list[tuple[Any, float, tuple[float, float, float, float]]],
    ) -> tuple[np.ndarray, np.ndarray | None]:
        w, h = int(width), int(height)
        if w <= 0 or h <= 0 or w > 2048 or h > 2048:
            raise SimError("invalid_resolution", f"Invalid render resolution {w}x{h}")
        with self.lock:
            self._ensure_open()
            renderer, opt = self._get_observer_renderer(w, h)
            cam = mujoco.MjvCamera()
            mujoco.mjv_defaultCamera(cam)
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = np.asarray(lookat, dtype=float)
            cam.distance = float(distance)
            cam.azimuth = float(azimuth)
            cam.elevation = float(elevation)
            try:
                flag = mujoco.mjtVisFlag.mjVIS_CONTACTPOINT
                opt.flags[flag] = 1 if show_contacts else 0
            except Exception:  # pragma: no cover - MuJoCo enum differences
                pass
            renderer.update_scene(self.data, camera=cam, scene_option=opt)
            for position, radius, rgba in markers:
                scene = renderer.scene
                if scene.ngeom >= scene.maxgeom:
                    break
                mujoco.mjv_initGeom(
                    scene.geoms[scene.ngeom],
                    mujoco.mjtGeom.mjGEOM_SPHERE,
                    np.full(3, float(radius)),
                    np.asarray(position, dtype=float),
                    np.eye(3).ravel(),
                    np.asarray(rgba, dtype=np.float32),
                )
                scene.ngeom += 1
            rgb = np.ascontiguousarray(renderer.render(), dtype=np.uint8).copy()
            depth_map = None
            if depth:
                renderer.enable_depth_rendering()
                try:
                    renderer.update_scene(self.data, camera=cam, scene_option=opt)
                    depth_map = np.ascontiguousarray(renderer.render(), dtype=np.float32).copy()
                finally:
                    renderer.disable_depth_rendering()
            return rgb, depth_map

    def _render_impl(
        self,
        camera: str = "overhead_rgb",
        *,
        width: int | None = None,
        height: int | None = None,
        depth: bool = False,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        w = int(width or self.width)
        h = int(height or self.height)
        if w <= 0 or h <= 0 or w > 2048 or h > 2048:
            raise SimError("invalid_resolution", f"Invalid render resolution {w}x{h}")
        with self.lock:
            self._ensure_open()
            if camera not in self.camera_names():
                raise SimError("unknown_camera", f"Unknown camera {camera!r}. Available: {self.camera_names()}")
            renderer, opt = self._get_renderer(camera, w, h)
            renderer.update_scene(self.data, camera=camera, scene_option=opt)
            rgb = renderer.render()
            rgb = np.ascontiguousarray(rgb, dtype=np.uint8).copy()
            depth_map = None
            if depth:
                renderer.enable_depth_rendering()
                try:
                    renderer.update_scene(self.data, camera=camera, scene_option=opt)
                    depth_map = np.ascontiguousarray(renderer.render(), dtype=np.float32).copy()
                finally:
                    renderer.disable_depth_rendering()
            return rgb, depth_map

    def move_camera(self, camera: str, shift_m: Any = (0.0, 0.0, 0.0), turn_deg: Any = (0.0, 0.0, 0.0)) -> None:
        """Place a camera relative to where the scene file puts it. Zeros put it back exactly.

        Args:
            shift_m: Along the camera's own axes: right, up, back.
            turn_deg: Rotation vector about the same axes, in degrees.
        """
        with self.lock:
            self._ensure_open()
            camid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
            if camid < 0:
                raise SimError("unknown_camera", f"Unknown camera {camera!r}. Available: {self.camera_names()}")
            place = (self.model.cam_pos[camid].copy(), self.model.cam_quat[camid].copy())
            position, quaternion = self._camera_homes.setdefault(camera, place)
            shift, turn = np.asarray(shift_m, float), np.radians(np.asarray(turn_deg, float))
            self.model.cam_pos[camid] = position + quat_rotate(quaternion, shift) if shift.any() else position
            angle = float(np.linalg.norm(turn))
            if angle:
                half = np.concatenate([[math.cos(angle / 2)], math.sin(angle / 2) * turn / angle])
                quaternion = quat_mul(quaternion, half)
            self.model.cam_quat[camid] = quaternion
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_camlight(self.model, self.data)

    def camera_info(self, camera: str, width: int | None = None, height: int | None = None) -> dict[str, Any]:
        """Pinhole intrinsics and world pose of a camera.

        ``quaternion_wxyz`` and ``rotation_camera_to_world`` describe the
        OpenGL camera frame (X right, Y up, Z backward; the camera looks along
        -Z).  Intrinsics assume square pixels and MuJoCo's vertical ``fovy``.
        """
        w = int(width or self.width)
        h = int(height or self.height)
        with self.lock:
            self._ensure_open()
            camid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
            if camid < 0:
                raise SimError("unknown_camera", f"Unknown camera {camera!r}. Available: {self.camera_names()}")
            mujoco.mj_kinematics(self.model, self.data)
            pos = np.array(self.data.cam_xpos[camid], dtype=float)
            rot = np.array(self.data.cam_xmat[camid], dtype=float).reshape(3, 3)
            quat = mat_to_quat(rot)
        fovy_deg = float(self.model.cam_fovy[camid])
        f = 0.5 * h / math.tan(math.radians(fovy_deg) / 2.0)
        return {
            "camera": camera,
            "width": w,
            "height": h,
            "fovy_deg": fovy_deg,
            "fx": f,
            "fy": f,
            "cx": w / 2.0,
            "cy": h / 2.0,
            "position_m": pos.tolist(),
            "quaternion_wxyz": quat.tolist(),
            "rotation_camera_to_world": rot.tolist(),
            "frame_convention": "opengl_camera_to_world",
        }

    def project_point(
        self, camera: str, point_world: list[float] | np.ndarray, width: int | None = None, height: int | None = None
    ) -> dict[str, Any]:
        """Project a world point into a camera image (for tests and benchmarks)."""
        info = self.camera_info(camera, width, height)
        p = np.asarray(point_world, dtype=float).reshape(3)
        rot = np.asarray(info["rotation_camera_to_world"], dtype=float)
        pc = rot.T @ (p - np.asarray(info["position_m"], dtype=float))  # OpenGL camera coords
        depth = -pc[2]
        if depth <= 1e-9:
            return {"visible": False, "u": None, "v": None, "depth_m": float(depth)}
        u = info["cx"] + info["fx"] * pc[0] / depth
        v = info["cy"] - info["fy"] * pc[1] / depth
        visible = 0 <= u < info["width"] and 0 <= v < info["height"]
        return {"visible": bool(visible), "u": float(u), "v": float(v), "depth_m": float(depth)}

    def render_segmentation(
        self, camera: str, width: int | None = None, height: int | None = None
    ) -> tuple[np.ndarray, dict[int, str]]:
        """Render a geometry-ID map (ground truth for benchmarks only).

        Returns:
            ``(ids, id_to_body)`` where ``ids`` is ``int32 (H,W)`` with ``-1``
            for background and ``id_to_body`` maps geom ids to body names.
            This must only be used to *evaluate* segmentation quality; it is
            never exposed through tools or the perception pipeline.

        Thread-safety: executed on the engine's dedicated render thread.
        """
        self._ensure_open()
        return self._on_render_thread(lambda: self._render_segmentation_impl(camera, width, height))

    def _render_segmentation_impl(
        self, camera: str, width: int | None = None, height: int | None = None
    ) -> tuple[np.ndarray, dict[int, str]]:
        w = int(width or self.width)
        h = int(height or self.height)
        with self.lock:
            self._ensure_open()
            if camera not in self.camera_names():
                raise SimError("unknown_camera", f"Unknown camera {camera!r}")
            seg: np.ndarray | None = None
            last_exc: Exception | None = None
            # Segmentation readback occasionally returns corrupted IDs on software GL
            # after other render modes were used on the same cached Renderer.  In that
            # case the cached renderer is discarded and a fresh one is tried.
            for attempt in range(2):
                renderer, opt = self._get_renderer(camera, w, h)
                renderer.enable_segmentation_rendering()
                try:
                    renderer.update_scene(self.data, camera=camera, scene_option=opt)
                    raw = np.asarray(renderer.render())
                    seg = np.ascontiguousarray(raw[..., 0] if raw.ndim == 3 else raw, dtype=np.int32).copy()
                except (IndexError, ValueError) as exc:
                    last_exc = exc
                    seg = None
                    key = (camera, int(w), int(h))
                    old = self._renderers.pop(key, None)
                    if old is not None:
                        try:
                            old[0].close()
                        except Exception:  # pragma: no cover
                            pass
                finally:
                    try:
                        renderer.disable_segmentation_rendering()
                    except Exception:  # pragma: no cover
                        pass
                if seg is not None:
                    break
            if seg is None:
                raise SimError("render_unavailable", f"Segmentation rendering failed for {camera!r}: {last_exc}")
        id_to_body: dict[int, str] = {}
        for gid in np.unique(seg):
            gid = int(gid)
            if gid < 0:
                continue
            bid = int(self.model.geom_bodyid[gid])
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid) or f"body_{bid}"
            id_to_body[gid] = name
        return seg, id_to_body

    def body_position(self, body_name: str) -> list[float] | None:
        """World position of a body's frame (evaluation / debug helper)."""
        with self.lock:
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
            if bid < 0 or bid >= int(self.model.nbody):
                return None
            return [float(x) for x in self.data.xpos[bid]]

    def body_pose(self, body_name: str) -> dict[str, Any] | None:
        """World position + quaternion ``[w,x,y,z]`` of a body (evaluation/debug only).

        Used by post-attempt verification and tests for anchored/jointed objects
        (cable plugs, latch tabs) that are not free-joint bodies and therefore do
        not appear in :meth:`ground_truth_objects`.  Never exposed through tools.
        """
        with self.lock:
            bid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name))
            if bid < 0 or bid >= int(self.model.nbody):
                return None
            return {
                "body": body_name,
                "position_m": [float(x) for x in self.data.xpos[bid]],
                "quaternion_wxyz": [float(x) for x in self.data.xquat[bid]],
            }

    def body_velocity(self, body_name: str) -> list[float] | None:
        """Linear velocity of a body (evaluation / debug helper)."""
        with self.lock:
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
            if bid < 0:
                return None
            dofadr = int(self.model.body_dofadr[bid])
            ndof = int(self.model.body_dofnum[bid])
            if ndof < 3:
                return [0.0, 0.0, 0.0]
            return [float(x) for x in self.data.qvel[dofadr : dofadr + 3]]

    def ground_truth_objects(self) -> list[dict[str, Any]]:
        """Ground-truth poses of free bodies (benchmark evaluation ONLY).

        Never expose this through the tool system: it exists so benchmark
        scenarios can measure manipulation success (e.g. "is the cube inside
        the bin?") without giving the agent privileged information.
        """
        out: list[dict[str, Any]] = []
        with self.lock:
            for bid in range(self.model.nbody):
                name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid)
                if not name:
                    continue
                jnt = int(self.model.body_jntadr[bid])
                if jnt < 0 or int(self.model.body_jntnum[bid]) < 1:
                    continue
                if int(self.model.jnt_type[jnt]) != int(mujoco.mjtJoint.mjJNT_FREE):
                    continue
                out.append(
                    {
                        "name": name,
                        "position_m": [float(x) for x in self.data.xpos[bid]],
                        "quaternion_wxyz": [float(x) for x in self.data.xquat[bid]],
                    }
                )
        return out

    # ------------------------------------------------------------------ #
    # IK candidates, collision checking and geometry queries
    # ------------------------------------------------------------------ #

    def _geom_body_name(self, gid: int) -> str:
        bid = int(self.model.geom_bodyid[gid])
        return mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid) or f"body_{bid}"

    def _static_env_geoms(self) -> set[int]:
        """Environment geoms belonging to static bodies (no joint at all).

        Bodies with any joint (free, slide, hinge, ball) are movable/articulated
        subjects of manipulation: contact with them is reported as
        ``object_contacts`` instead of a blocking static-environment collision,
        so guarded contact tasks (e.g. spring-loaded button caps or hinged
        latches) can press through their intended travel while physical contact
        still prevents interpenetration in the simulation.
        """
        out: set[int] = set()
        for gid in self._env_geoms:
            bid = int(self.model.geom_bodyid[gid])
            b = bid
            articulated = False
            while b > 0:
                if int(self.model.body_jntnum[b]) > 0:
                    articulated = True
                    break
                b = int(self.model.body_parentid[b])
            if not articulated:
                out.add(gid)
        return out

    def forward_kinematics(self, positions_deg: dict[str, float] | None = None) -> dict[str, Any]:
        """Return the TCP pose for a joint configuration without moving the robot.

        ``positions_deg`` maps canonical joint names to degrees (arm joints);
        omitted joints use the current configuration.  Restores the simulation
        state afterwards.
        """
        with self.lock:
            self._ensure_open()
            saved_qpos = self.data.qpos.copy()
            saved_qvel = self.data.qvel.copy()
            try:
                if positions_deg:
                    for raw_name, value in positions_deg.items():
                        name = self._normalize_joint(raw_name)
                        if name not in self.arm_joints:
                            continue
                        v = float(value)
                        if not math.isfinite(v):
                            raise RobotError("invalid_argument", f"Non-finite joint angle for {name!r}.")
                        lo, hi = self._limits_deg[name]
                        self.data.qpos[self._qpos_adr[name]] = math.radians(min(max(v, lo), hi))
                self.data.qvel[:] = 0.0
                mujoco.mj_kinematics(self.model, self.data)
                mujoco.mj_comPos(self.model, self.data)
                pos = np.array(self.data.site_xpos[self._tcp_site], dtype=float)
                mat = np.array(self.data.site_xmat[self._tcp_site], dtype=float).reshape(3, 3)
                quat = mat_to_quat(mat)
                return {
                    "supported": True,
                    "position_m": [round(float(v), 5) for v in pos],
                    "quaternion_wxyz": [round(float(v), 6) for v in quat],
                    "joint_positions_deg": self.get_joint_positions_deg(),
                }
            finally:
                self.data.qpos[:] = saved_qpos
                self.data.qvel[:] = saved_qvel
                mujoco.mj_forward(self.model, self.data)

    def find_ik_solutions(
        self,
        target_position_m: list[float] | np.ndarray,
        target_quaternion_wxyz: list[float] | None = None,
        *,
        q_init_deg: dict[str, float] | np.ndarray | None = None,
        max_iterations: int = 120,
        position_tolerance_m: float = 0.004,
        rotation_tolerance_rad: float = 0.04,
        damping: float = 0.05,
        orientation_weight: float = 0.5,
        max_step_rad: float = 0.25,
        try_ready_seed: bool = True,
        max_solutions: int = 8,
    ) -> list[IKResult]:
        """Return up to ``max_solutions`` distinct converged IK solutions.

        Unlike :meth:`solve_ik` (which returns the ranked best), this collects
        every converged seed so callers can compare joint travel, limit margin
        and collision state before choosing one.
        """
        target_pos = np.asarray(target_position_m, dtype=float).reshape(3)
        if not np.all(np.isfinite(target_pos)):
            raise RobotError("invalid_argument", "IK target position must be finite.")
        target_quat = quat_normalize(target_quaternion_wxyz) if target_quaternion_wxyz is not None else None
        with self.lock:
            self._ensure_open()
            lo = np.array([math.radians(self._limits_deg[j][0]) for j in self.arm_joints])
            hi = np.array([math.radians(self._limits_deg[j][1]) for j in self.arm_joints])
            saved_qpos = self.data.qpos.copy()
            saved_qvel = self.data.qvel.copy()
            try:
                seeds: list[np.ndarray] = []
                current_seed = np.array([float(self.data.qpos[a]) for a in self._arm_qpos])
                if q_init_deg is not None:
                    if isinstance(q_init_deg, dict):
                        seeds.append(np.radians(np.array([float(q_init_deg.get(j, 0.0)) for j in self.arm_joints])))
                    else:
                        seeds.append(np.radians(np.asarray(q_init_deg, dtype=float).reshape(self.n_arm)))
                else:
                    seeds.append(current_seed)
                if try_ready_seed:
                    for sd in self.robot_model.ik_seeds_deg:
                        seeds.append(np.radians(np.array(sd, dtype=float)))
                found: list[IKResult] = []
                for seed in seeds:
                    res = self._ik_from_seed_locked(
                        target_pos,
                        target_quat,
                        np.clip(seed, lo, hi),
                        lo,
                        hi,
                        max_iterations,
                        position_tolerance_m,
                        rotation_tolerance_rad,
                        damping,
                        orientation_weight,
                        max_step_rad,
                    )
                    if not res.converged:
                        continue
                    q = np.array([res.joint_positions_deg[j] for j in self.arm_joints])
                    if any(
                        np.max(np.abs(q - np.array([f.joint_positions_deg[j] for j in self.arm_joints]))) < 1.0
                        for f in found
                    ):
                        continue
                    found.append(res)
                    if len(found) >= max(1, int(max_solutions)):
                        break
                return found
            finally:
                self.data.qpos[:] = saved_qpos
                self.data.qvel[:] = saved_qvel
                mujoco.mj_forward(self.model, self.data)

    def _ignored_self_pairs(self, arm: str) -> set[tuple[str, str]]:
        """Body pairs excluded from self-collision checks (adjacent links, fingers, mounts)."""
        prefix = self._prefixes.get(arm, "")

        def p(b):
            return f"{prefix}{b}".lower()

        out: set[tuple[str, str]] = set()
        if self.robot_model.name == "rebot_b601_rs":
            pairs = {
                ("base_link", "link1"),
                ("link1", "link2"),
                ("link2", "link3"),
                ("link2", "link5"),
                ("link3", "link4"),
                ("link3", "link5"),
                ("link4", "link5"),
                ("link5", "link6"),
                ("gripper_left", "gripper_right"),
                ("link6", "gripper_coupler"),
                ("gripper_coupler", "gripper_left"),
                ("gripper_coupler", "gripper_right"),
                ("gripper_end", "gripper_left"),
                ("gripper_end", "gripper_right"),
            }
            for a, b in pairs:
                out.add((p(a), p(b)))
                out.add((a.lower(), b.lower()))
            return out
        # Generic: ignore adjacent parent/child bodies and paired finger bodies.
        rt = self._arms.get(arm)
        if rt is None:
            return out
        robot_lower = {b.lower() for b in rt.robot_bodies}
        for bname in rt.robot_bodies:
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, bname)
            if bid <= 0:
                continue
            pid = int(self.model.body_parentid[bid])
            pname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, pid) or ""
            if pname and pname.lower() in robot_lower:
                out.add((bname.lower(), pname.lower()))
                out.add((pname.lower(), bname.lower()))
        fb = [f"{prefix}{b}".lower() for b in self.robot_model.finger_bodies if b]
        if len(set(fb)) >= 2:
            out.add((fb[0], fb[1]))
            out.add((fb[1], fb[0]))
        return out

    def _is_base_body(self, bname: str) -> bool:
        """Whether a (possibly arm-prefixed) body name is the fixed robot base."""
        low = str(bname).lower()
        if low.endswith("base_link") or low.endswith("__base") or low in ("base", "world"):
            return True
        spec = self.robot_model
        for arm, prefix in self._prefixes.items():
            if prefix and low.startswith(prefix.lower()):
                tail = low[len(prefix) :]
            else:
                tail = low
            for cand in (spec.base_body, spec.root_body, spec.ee_base_body):
                if cand and tail == str(cand).lower() and tail == str(spec.base_body or spec.root_body).lower():
                    return True
        return False

    def check_inter_robot_collision(
        self,
        configurations: dict[str, dict[str, float]] | None = None,
        *,
        margin_m: float = 0.005,
    ) -> dict[str, Any]:
        """Check collisions and minimum clearance between the mounted arms.

        Args:
            configurations: Optional per-arm joint target overrides
                ``{arm_name: {joint: degrees}}`` (gripper = open percent).
                Omitted arms keep their current configuration.
            margin_m: Desired clearance between non-base arm links (metres).

        Returns:
            Dict with ``supported``, ``collision_free``,
            ``inter_robot_collisions``, ``min_distance_m``, ``within_margin``,
            ``checked_arms`` and ``checked_configurations``.
        """
        if len(self._arm_order) < 2:
            return {
                "supported": False,
                "collision_free": True,
                "reason": "single-arm engine",
                "inter_robot_collisions": [],
                "min_distance_m": None,
                "within_margin": False,
                "checked_arms": list(self._arm_order),
            }
        configurations = configurations or {}
        unknown = [a for a in configurations if a not in self._arms]
        if unknown:
            raise RobotError(
                "unknown_arm",
                f"Unknown arm(s) {unknown}; available: {list(self._arm_order)}",
                {"available_arms": list(self._arm_order)},
            )
        with self.lock:
            self._ensure_open()
            saved_qpos = self.data.qpos.copy()
            saved_qvel = self.data.qvel.copy()
            try:
                for arm, q_deg in configurations.items():
                    rt = self._arms[arm]
                    for raw_name, value in (q_deg or {}).items():
                        prev = self._active_arm
                        self._active_arm = arm
                        try:
                            name = self._normalize_joint(raw_name)
                            v = float(value)
                            if not math.isfinite(v):
                                raise RobotError("invalid_argument", f"Non-finite joint target for {name!r}.")
                            lo, hi = self._limits_deg[name]
                            if name == self.robot_model.gripper_name:
                                m = min(100.0, max(0.0, v)) / 100.0 * float(self.robot_model.gripper_travel_m)
                                self.data.qpos[self._qpos_adr[name]] = m
                            else:
                                self.data.qpos[self._qpos_adr[name]] = math.radians(min(max(v, lo), hi))
                        finally:
                            self._active_arm = prev
                        _ = rt
                self.data.qvel[:] = 0.0
                mujoco.mj_forward(self.model, self.data)
                by_arm: dict[str, set[int]] = {}
                for arm, rt in self._arms.items():
                    links = {g for g in rt.robot_geoms if not self._is_base_body(self._geom_body_name(g))}
                    by_arm[arm] = links
                collisions: list[dict[str, Any]] = []
                for i in range(int(self.data.ncon)):
                    c = self.data.contact[i]
                    g1, g2 = int(c.geom1), int(c.geom2)
                    a1, a2 = self._geom_arm.get(g1), self._geom_arm.get(g2)
                    if a1 is not None and a2 is not None and a1 != a2:
                        collisions.append(
                            {
                                "a": self._geom_body_name(g1),
                                "b": self._geom_body_name(g2),
                                "arm_a": a1,
                                "arm_b": a2,
                                "kind": "inter_robot",
                                "penetration_m": round(float(c.dist), 5),
                            }
                        )
                min_dist: float | None = None
                arms = list(self._arm_order)
                if len(arms) >= 2:
                    fromto = np.zeros(6, dtype=float)
                    distmax = max(0.25, float(margin_m) + 0.15)
                    for g1 in by_arm.get(arms[0], set()):
                        for g2 in by_arm.get(arms[1], set()):
                            try:
                                dist = float(mujoco.mj_geomDistance(self.model, self.data, g1, g2, distmax, fromto))
                            except Exception:  # pragma: no cover
                                continue
                            if min_dist is None or dist < min_dist:
                                min_dist = dist
                within_margin = bool(min_dist is not None and min_dist < float(margin_m))
                return {
                    "supported": True,
                    "collision_free": not collisions,
                    "inter_robot_collisions": collisions,
                    "min_distance_m": round(float(min_dist), 5) if min_dist is not None else None,
                    "within_margin": within_margin,
                    "margin_m": float(margin_m),
                    "checked_arms": list(self._arm_order),
                    "checked_configurations": {arm: self._joint_snapshot_for_arm(arm) for arm in self._arm_order},
                    "note": (
                        "Inter-robot contacts are contacts between geoms owned by different "
                        "arms; base_link mounts are excluded from clearance distance but "
                        "included in contact detection."
                    ),
                }
            finally:
                self.data.qpos[:] = saved_qpos
                self.data.qvel[:] = saved_qvel
                mujoco.mj_forward(self.model, self.data)

    def _joint_snapshot_for_arm(self, arm: str) -> dict[str, float]:
        prev = self._active_arm
        self._active_arm = arm
        try:
            return {k: round(float(v), 3) for k, v in self.get_joint_positions_deg().items()}
        finally:
            self._active_arm = prev

    def _least_distance(self, moving: list[int], fixed: list[int], limit: float) -> float | None:
        """Smallest distance between two groups of geoms, or ``limit`` when all are further apart.

        The distance between two bounding spheres is never more than that of the geoms inside. Pairs are taken in
        that order, so the search ends as soon as no pair that is left can be nearer.
        """
        if not moving or not fixed:
            return None
        a, b = np.asarray(moving), np.asarray(fixed)
        apart = np.linalg.norm(self.data.geom_xpos[a][:, None] - self.data.geom_xpos[b][None], axis=2)
        apart -= self.model.geom_rbound[a][:, None] + self.model.geom_rbound[b][None]
        endless = (self.model.geom_rbound[a] <= 0)[:, None] | (self.model.geom_rbound[b] <= 0)[None]
        apart[endless] = -np.inf  # a plane has no sphere around it
        least, fromto = float(limit), np.zeros(6, dtype=float)
        for flat in np.argsort(apart, axis=None):
            i, j = divmod(int(flat), len(b))
            if apart[i, j] >= least:
                break
            least = min(least, float(mujoco.mj_geomDistance(self.model, self.data, a[i], b[j], limit, fromto)))
        return least

    def _collision_impl_locked(
        self, q_deg: dict[str, float] | None, margin_m: float, ee_config: Any = None
    ) -> dict[str, Any]:
        saved_qpos = self.data.qpos.copy()
        saved_qvel = self.data.qvel.copy()
        saved_tool: list[tuple[int, Any, Any, Any, Any, Any, Any, Any, Any]] = []
        active_tool: list[int] = []
        try:
            if q_deg:
                for raw_name, value in q_deg.items():
                    name = self._normalize_joint(raw_name)
                    if not math.isfinite(float(value)):
                        raise RobotError("invalid_argument", f"Non-finite joint target for {name!r}.")
                    lo, hi = self._limits_deg[name]
                    v = float(value)
                    if name == self.robot_model.gripper_name:
                        # Collision-check overrides take the gripper as open percent 0..100.
                        m = min(100.0, max(0.0, v)) / 100.0 * float(self.robot_model.gripper_travel_m)
                        self.data.qpos[self._qpos_adr[name]] = m
                    else:
                        self.data.qpos[self._qpos_adr[name]] = math.radians(min(max(v, lo), hi))
            self.data.qvel[:] = 0.0
            # Configure script-scoped virtual tool collision geoms in world coordinates.
            tool_names: dict[int, str] = {}
            if ee_config is not None and getattr(ee_config, "tool_geometry", None) and self._tool_geom_ids:
                from ..robots.end_effector import effective_pose_from_default, tool_primitive_world_pose

                if self._tool_free_adr >= 0:
                    # Keep the dynamic tool body at the world origin with identity orientation;
                    # geom_pos/quat below are therefore directly world coordinates.  (A free
                    # joint puts the tool geoms into MuJoCo's dynamic BVH, which is rebuilt
                    # on every mj_forward when the shapes change.)
                    self.data.qpos[self._tool_free_adr : self._tool_free_adr + 7] = [0, 0, 0, 1, 0, 0, 0]
                    dof = int(
                        self.model.jnt_dofadr[
                            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "__script_tool_freejoint__")
                        ]
                    )
                    self.data.qvel[dof : dof + 6] = 0.0
                mujoco.mj_kinematics(self.model, self.data)
                mujoco.mj_comPos(self.model, self.data)
                pos_def = np.array(self.data.site_xpos[self._tcp_site], dtype=float)
                mat_def = np.array(self.data.site_xmat[self._tcp_site], dtype=float).reshape(3, 3)
                quat_def = mat_to_quat(mat_def)
                p_eff, q_eff = effective_pose_from_default(pos_def, quat_def, ee_config)
                type_map = {
                    "box": int(mujoco.mjtGeom.mjGEOM_BOX),
                    "sphere": int(mujoco.mjtGeom.mjGEOM_SPHERE),
                    "cylinder": int(mujoco.mjtGeom.mjGEOM_CYLINDER),
                    "capsule": int(mujoco.mjtGeom.mjGEOM_CAPSULE),
                }
                for idx, prim in enumerate(ee_config.tool_geometry[:TOOL_GEOM_SLOTS]):
                    gid = self._tool_geom_ids[idx]
                    saved_tool.append(
                        (
                            gid,
                            int(self.model.geom_type[gid]),
                            self.model.geom_size[gid].copy(),
                            self.model.geom_pos[gid].copy(),
                            self.model.geom_quat[gid].copy(),
                            int(self.model.geom_contype[gid]),
                            int(self.model.geom_conaffinity[gid]),
                            float(self.model.geom_rbound[gid]),
                            self.model.geom_aabb[gid].copy(),
                        )
                    )
                    p_w, q_w = tool_primitive_world_pose(p_eff, q_eff, prim)
                    size = np.zeros(3, dtype=float)
                    if prim.type == "box":
                        size[:] = list(prim.size_m)[:3]
                    elif prim.type == "sphere":
                        size[0] = prim.size_m[0]
                    else:
                        size[0] = prim.size_m[0]
                        size[1] = prim.size_m[1]
                    self.model.geom_type[gid] = type_map.get(prim.type, int(mujoco.mjtGeom.mjGEOM_BOX))
                    self.model.geom_size[gid] = size
                    self.model.geom_pos[gid] = np.asarray(p_w, dtype=float)
                    self.model.geom_quat[gid] = np.asarray(q_w, dtype=float)
                    self.model.geom_contype[gid] = 1
                    self.model.geom_conaffinity[gid] = 1
                    # Broad-phase bounds/aabb must match the new shape (otherwise contacts are missed).
                    if prim.type == "box":
                        aabb_max = [float(size[0]), float(size[1]), float(size[2])]
                    elif prim.type == "sphere":
                        r = float(size[0])
                        aabb_max = [r, r, r]
                    elif prim.type == "cylinder":
                        r, h = float(size[0]), float(size[1])
                        aabb_max = [r, r, h]
                    else:  # capsule
                        r, h = float(size[0]), float(size[1])
                        aabb_max = [r, r, h + r]
                    self.model.geom_aabb[gid] = np.array([0.0, 0.0, 0.0, *aabb_max], dtype=float)
                    self.model.geom_rbound[gid] = float(np.linalg.norm(aabb_max))
                    active_tool.append(gid)
                    tool_names[gid] = prim.name or f"tool_{idx}"
                if active_tool:
                    # MuJoCo caches geometry constants/BVH at compile time; refresh them for the
                    # temporary tool shapes (fast, <1 ms) so contacts are actually generated.
                    mujoco.mj_setConst(self.model, self.data)
            mujoco.mj_forward(self.model, self.data)
            static_env = self._static_env_geoms()
            tool_set = set(active_tool)
            collisions: list[dict[str, Any]] = []
            self_collisions: list[dict[str, Any]] = []
            inter_robot_collisions: list[dict[str, Any]] = []
            object_contacts: list[dict[str, Any]] = []
            active_arm = self._active_arm
            geom_arm = getattr(self, "_geom_arm", {})
            active_bodies = {self._geom_body_name(g) for g in self._robot_geoms}
            for i in range(int(self.data.ncon)):
                c = self.data.contact[i]
                g1, g2 = int(c.geom1), int(c.geom2)
                t1, t2 = g1 in tool_set, g2 in tool_set
                a1, a2 = geom_arm.get(g1), geom_arm.get(g2)
                r1, r2 = a1 == active_arm, a2 == active_arm
                if t1 or t2:
                    if r1 or r2 or (a1 is not None) or (a2 is not None):
                        continue  # tool attached to the robot: ignore robot-tool overlap
                    tg, eg = (g1, g2) if t1 else (g2, g1)
                    entry = {
                        "tool": tool_names.get(tg, "tool"),
                        "environment": self._geom_body_name(eg),
                        "penetration_m": round(float(c.dist), 5),
                    }
                    if eg in static_env:
                        entry["kind"] = "tool_environment"
                        collisions.append(entry)
                    else:
                        entry["kind"] = "tool_movable_object"
                        object_contacts.append(entry)
                    continue
                if a1 is not None and a2 is not None:
                    if a1 != a2:
                        inter_robot_collisions.append(
                            {
                                "a": self._geom_body_name(g1),
                                "b": self._geom_body_name(g2),
                                "arm_a": a1,
                                "arm_b": a2,
                                "kind": "inter_robot",
                                "penetration_m": round(float(c.dist), 5),
                            }
                        )
                    elif r1 and r2:
                        b1, b2 = self._geom_body_name(g1), self._geom_body_name(g2)
                        if self._is_base_body(b1) or self._is_base_body(b2) or b1 == b2:
                            continue
                        if (b1, b2) in self._ignored_self_pairs(active_arm) or (b2, b1) in self._ignored_self_pairs(
                            active_arm
                        ):
                            continue
                        self_collisions.append(
                            {
                                "a": b1,
                                "b": b2,
                                "kind": "self",
                                "penetration_m": round(float(c.dist), 5),
                            }
                        )
                    continue
                if not (r1 or r2):
                    continue
                if (
                    r1 and self._geom_body_name(g1) in active_bodies and self._is_base_body(self._geom_body_name(g1))
                ) or (
                    r2 and self._geom_body_name(g2) in active_bodies and self._is_base_body(self._geom_body_name(g2))
                ):
                    continue  # fixed base mount
                rg, eg = (g1, g2) if r1 else (g2, g1)
                entry = {
                    "robot_link": self._geom_body_name(rg),
                    "environment": self._geom_body_name(eg),
                    "penetration_m": round(float(c.dist), 5),
                }
                if eg in static_env:
                    entry["kind"] = "environment"
                    collisions.append(entry)
                else:
                    entry["kind"] = "movable_object"
                    object_contacts.append(entry)
            # Clearance: closest distance between robot/tool geoms and static environment geoms.
            min_clearance = None
            if static_env:
                distmax = max(0.15, float(margin_m) + 0.10)
                check_geoms = [
                    rg for rg in self._robot_geoms if not self._is_base_body(self._geom_body_name(rg))
                ] + list(active_tool)
                min_clearance = self._least_distance(check_geoms, sorted(static_env), distmax)
            collision_free = not collisions and not self_collisions and not inter_robot_collisions
            tool_checked = bool(ee_config is not None and getattr(ee_config, "tool_geometry", None))
            out: dict[str, Any] = {
                "supported": True,
                "arm_id": active_arm,
                "collision_free": bool(collision_free),
                "collisions": collisions,
                "self_collisions": self_collisions,
                "inter_robot_collisions": inter_robot_collisions,
                "object_contacts": object_contacts,
                "min_clearance_m": round(float(min_clearance), 5) if min_clearance is not None else None,
                "margin_m": float(margin_m),
                "within_margin": bool(min_clearance is not None and min_clearance < float(margin_m)),
                "checked_joints_deg": self.get_joint_positions_deg(),
                "tool_geometry_checked": tool_checked,
                "tool_geometry_count": len(active_tool),
                "note": (
                    "collision_free covers robot-vs-static-environment, self collisions and active "
                    "script-scoped tool geometry vs static environment; object_contacts lists contacts "
                    "with movable objects (expected while holding one)."
                ),
            }
            if ee_config is not None and hasattr(ee_config, "summary"):
                out["end_effector_config"] = ee_config.summary()
            return out
        finally:
            for gid, gtype, gsize, gpos, gquat, ctype, caff, rbound, aabb in saved_tool:
                self.model.geom_type[gid] = gtype
                self.model.geom_size[gid] = gsize
                self.model.geom_pos[gid] = gpos
                self.model.geom_quat[gid] = gquat
                self.model.geom_contype[gid] = ctype
                self.model.geom_conaffinity[gid] = caff
                self.model.geom_rbound[gid] = rbound
                self.model.geom_aabb[gid] = aabb
            if saved_tool:
                mujoco.mj_setConst(self.model, self.data)
            self.data.qpos[:] = saved_qpos
            self.data.qvel[:] = saved_qvel
            mujoco.mj_forward(self.model, self.data)

    def check_collision(
        self, positions_deg: dict[str, float] | None = None, *, margin_m: float = 0.005, end_effector_config: Any = None
    ) -> dict[str, Any]:
        """Check robot-vs-static-environment and self collisions at a joint configuration.

        Args:
            positions_deg: Optional configuration override (canonical joint names;
                gripper as open percent 0..100).  ``None`` checks the current pose.
            margin_m: Clearance below which ``within_margin`` is reported.
            end_effector_config: Optional script-scoped
                :class:`~zion_agent.robots.end_effector.EndEffectorConfig`; when it has
                tool geometry those primitives are placed at the effective TCP frame and
                collision-checked against the static environment as well.

        Returns:
            Dict with ``supported=True``, ``collision_free``, ``collisions``,
            ``self_collisions``, ``object_contacts``, ``min_clearance_m``,
            ``tool_geometry_checked`` and the checked joint configuration.  Restores
            the simulation and tool-geom state afterwards.
        """
        with self.lock:
            self._ensure_open()
            return self._collision_impl_locked(positions_deg, margin_m, end_effector_config)

    def check_cartesian_collision(
        self,
        position_m: list[float],
        quaternion_wxyz: list[float] | None = None,
        *,
        margin_m: float = 0.005,
        end_effector_config: Any = None,
        **ik_options: Any,
    ) -> dict[str, Any]:
        """Solve IK for a *default-TCP* target pose and check the resulting configuration."""
        ik = self.solve_ik(position_m, quaternion_wxyz, **ik_options)
        info = self.check_collision(ik.joint_positions_deg, margin_m=margin_m, end_effector_config=end_effector_config)
        info["ik"] = ik.to_dict()
        info["collision_free"] = bool(info.get("collision_free") and ik.converged)
        return info

    def get_info(self) -> dict[str, Any]:
        """Static engine summary for UI/logging."""
        spec = self.robot_model
        if spec.name == "rebot_b601_rs":
            from ..robots.rebot_b601_config import lerobot_config_dict, model_files_report

            model_files = model_files_report()
            lerobot_cfg = lerobot_config_dict()
        else:
            from .menagerie import model_manifest

            model_files = {
                "source": spec.source,
                "xml": str(spec.xml_path),
                "robot_dir": spec.robot_dir,
                "license": spec.license,
                "manifest": model_manifest(spec.robot_dir) if spec.robot_dir else {},
            }
            lerobot_cfg = {}
        return {
            "scene": self.scene,
            "label": self.scene_spec.label,
            "description": self.scene_spec.description,
            "xml_path": str(self.scene_spec.xml_path),
            "robot_model": spec.name,
            "robot_model_label": spec.label,
            "robot_model_source": spec.source,
            "robot_model_is_approximation": bool(spec.approximation),
            "robot_model_files": model_files,
            "lerobot_config": lerobot_cfg,
            "joint_limits_deg": {j: list(v) for j, v in self.get_joint_limits_deg().items()},
            "robot_model_notes": list(spec.notes),
            "joint_names": list(self.joint_names),
            "arm_joints": list(self.arm_joints),
            "gripper_type": spec.gripper_type,
            "gripper_actuators": list(spec.gripper_actuators),
            "actuator_types": dict(spec.actuator_types),
            "tcp_site": spec.tcp_site,
            "timestep_s": self.dt,
            "nq": int(self.model.nq),
            "nv": int(self.model.nv),
            "nbody": int(self.model.nbody),
            "cameras": self.camera_names(),
            "width": self.width,
            "height": self.height,
            "sim_time_s": round(float(self.data.time), 4),
            "robot_count": len(self._arm_order),
            "arms": list(self._arm_order),
            "arm_mounts": [
                {"name": m["name"], "pos": list(m.get("pos", [0, 0, 0])), "yaw_deg": float(m.get("yaw_deg", 0.0))}
                for m in self._mounts
            ],
            "camera_arm_map": dict(self._camera_arm_map),
            "force_limits": self._force_limits,
        }
