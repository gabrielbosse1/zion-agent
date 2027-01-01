"""Robot model registry for the simulation engine.

Supported models fall into two families:

* ``rebot_b601_rs`` – the vendored upstream ReBot Arm B601-RS URDF/MJCF/meshes
  with strict LeRobot sim==real parity (6 arm joints + gripper, torque motors).
* ``menagerie_<...>`` (flat ids such as ``franka_emika_panda``, ``ur5e``...) –
  fixed-base manipulator arms from MuJoCo Menagerie.  Their static description
  is derived automatically by :mod:`zion_agent.sim.robot_introspection` from the
  actual MJCF (kinematic chain, actuators, gripper, TCP frame, cameras, home
  pose, IK seeds), so adding another Menagerie arm requires no per-robot code.

The former ``so101_approx`` primitive-geometry placeholder remains removed and
reported as unsupported in :data:`REMOVED_ROBOT_MODELS`.

Every model is described by a :class:`RobotModelSpec` so the engine, the
simulation adapter and the tools work with the selected model's actual joint
names, limits, actuator names, TCP site and gripper curve instead of branching
on a concrete robot class.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .menagerie import (
    DEFAULT_REF,
    MENAGERIE_ROBOTS,
    MenagerieError,
    ensure_model_assets,
    get_catalog_info,
)

ASSETS_DIR = Path(__file__).resolve().parent / "assets"


@dataclass(frozen=True)
class RobotModelSpec:
    """Static description of one simulated robot model.

    Attributes:
        name: Model identifier used in robot ids (``sim://<model>/<scene>``).
        label: Human readable label for selectors / capabilities.
        description: What the model is and (if approximate) how.
        manufacturer: Upstream project / vendor.
        xml_file: MJCF file relative to ``sim/assets`` (vendored B601 model) or
            empty when ``xml_abs_path`` points at a Menagerie cache/vendored file.
        inline_in_scene: When True the XML has no external includes/meshes and
            is inlined into the scene XML string.
        joint_map: Canonical joint name -> MJCF joint name.
        arm_joints: Canonical arm joint names in kinematic order.
        gripper_name: Canonical gripper joint name (``"gripper"``) or ``None``.
        gripper_mjcf_joint: MJCF joint name of the gripper actuator/driver joint.
        actuator_map: Canonical joint name -> MJCF actuator name.
        tcp_site: MJCF site name of the tool centre point (``tcp``).
        kp_arm / kd_arm: PD gains per arm joint (same order as ``arm_joints``;
            used for torque actuators such as the B601).
        kp_gripper / kd_gripper: PD gains of a torque-driven gripper motor.
        gripper_raw_deg_max: Raw gripper joint value at 100 % opening.
        gripper_travel_m: Gripper slide travel at 100 % opening (metres).
        gripper_gap_closed_m: Clear jaw gap at 0 % opening (metres).
        gripper_gap_travel_m: Clear jaw gap increase from 0 % to 100 % (metres).
        finger_bodies: Body names whose geoms are the two gripper fingers.
        robot_bodies: All body names that belong to the robot.
        home_pose_deg / ready_pose_deg: Named safe poses in canonical degrees.
        ik_seeds_deg: Deterministic multi-start IK seeds (arm joints, degrees).
        workspace: Workspace description (bounds, reach, table height).
        safety: Default safety limits advertised in capabilities.
        approximation: True when this is a documented approximation.
        notes: Caveats shown to the LLM / UI.
        source: ``vendored`` or ``menagerie``.
        xml_abs_path / robot_dir: Absolute entry MJCF / asset directory for
            external (Menagerie) models.
        actuator_types: Canonical joint -> ``position`` | ``torque`` | ``velocity``.
        actuator_ctrl_scale / actuator_ctrl_offset: ctrl = offset + scale*q for
            position-servo actuators.
        gripper_actuators: All actuator names driving the gripper.
        gripper_closed_ctrl / gripper_open_ctrl: Position-servo ctrl endpoints.
        gripper_closed_q / gripper_open_q: Driver joint values at closed/open.
        gripper_metric_closed / gripper_metric_open: Geometric finger separation
            metric at closed/open (used for robot-agnostic opening state).
        gripper_type: ``parallel_jaw`` | ``dexterous_hand`` | ``none`` | ``unknown``.
        tcp_site_existing / tcp_body / tcp_local_pos / tcp_local_quat:
            Standardized TCP frame definition (site added by XML composition).
        wrist_camera_* / synthesize_wrist_camera: Wrist camera metadata.
        force_feedback: What force feedback the simulated robot reports, mirroring its real
            counterpart (strict sim==real): ``"sim_contact"`` (simulated contact sensor plus
            hand force, force skills run), ``"motor_torque"`` (gripper force estimated from
            the gripper motor torque only, no hand force — the physical B601), or ``"none"``
            (no force feedback at all — LeRobot-class arms).
        gripper_torque_scale_n_per_nm: ``motor_torque`` estimate conversion, newtons per
            newton-metre of gripper actuator torque, for this motor/gearbox/finger linkage.
    """

    name: str
    label: str
    description: str
    manufacturer: str = ""
    xml_file: str = ""
    inline_in_scene: bool = False
    joint_map: dict[str, str] = field(default_factory=dict)
    arm_joints: tuple[str, ...] = ()
    gripper_name: str | None = "gripper"
    gripper_mjcf_joint: str = ""
    actuator_map: dict[str, str] = field(default_factory=dict)
    tcp_site: str = "tcp"
    kp_arm: tuple[float, ...] = ()
    kd_arm: tuple[float, ...] = ()
    kp_gripper: float = 2500.0
    kd_gripper: float = 20.0
    gripper_raw_deg_max: float = 270.0
    gripper_travel_m: float = 0.05
    gripper_gap_closed_m: float = 0.0
    gripper_gap_travel_m: float = 0.100
    finger_bodies: tuple[str, ...] = ("gripper_left", "gripper_right")
    robot_bodies: tuple[str, ...] = ()
    home_pose_deg: dict[str, float] = field(default_factory=dict)
    ready_pose_deg: dict[str, float] = field(default_factory=dict)
    ik_seeds_deg: tuple[tuple[float, ...], ...] = ()
    workspace: dict[str, Any] = field(default_factory=dict)
    safety: dict[str, Any] = field(default_factory=dict)
    conservative_limits_deg: dict[str, tuple[float, float]] = field(default_factory=dict)
    approximation: bool = False
    notes: tuple[str, ...] = ()
    # --- generic / Menagerie extensions --------------------------------- #
    source: str = "vendored"
    xml_abs_path: str = ""
    robot_dir: str = ""
    menagerie_repo_dir: str = ""
    menagerie_ref: str = ""
    license: str = ""
    tags: tuple[str, ...] = ()
    actuator_types: dict[str, str] = field(default_factory=dict)
    actuator_ctrl_scale: dict[str, float] = field(default_factory=dict)
    actuator_ctrl_offset: dict[str, float] = field(default_factory=dict)
    actuator_order: tuple[str, ...] = ()
    joint_limits_deg: dict[str, tuple[float, float]] = field(default_factory=dict)
    gripper_actuators: tuple[str, ...] = ()
    gripper_closed_ctrl: dict[str, float] = field(default_factory=dict)
    gripper_open_ctrl: dict[str, float] = field(default_factory=dict)
    gripper_closed_q: float = 0.0
    gripper_open_q: float = 0.0
    gripper_metric_closed: float = 0.0
    gripper_metric_open: float = 0.0
    gripper_type: str = "parallel_jaw"
    tcp_site_existing: bool = True
    tcp_body: str = ""
    tcp_local_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    tcp_local_quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    wrist_camera_name: str = ""
    wrist_camera_body: str = ""
    wrist_camera_local_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    wrist_camera_local_quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    wrist_camera_fovy: float = 60.0
    synthesize_wrist_camera: bool = False
    home_keyframe: str = ""
    home_qpos_by_joint: dict[str, float] = field(default_factory=dict)
    base_body: str = ""
    root_body: str = ""
    ee_base_body: str = ""
    reach_m: float = 0.62
    force_feedback: str = "sim_contact"
    gripper_torque_scale_n_per_nm: float = 1.0

    @property
    def xml_path(self) -> Path:
        if self.xml_abs_path:
            return Path(self.xml_abs_path)
        return ASSETS_DIR / self.xml_file

    @property
    def all_joints(self) -> tuple[str, ...]:
        """Canonical joints in actuator order (arm joints, then gripper)."""
        return tuple(self.arm_joints) + ((self.gripper_name,) if self.gripper_name else ())

    def gap_for_percent(self, open_percent: float) -> float:
        """Clear jaw gap in metres for an opening percentage."""
        pct = min(100.0, max(0.0, float(open_percent)))
        return self.gripper_gap_closed_m + self.gripper_gap_travel_m * pct / 100.0

    def percent_for_gap(self, gap_m: float) -> float:
        """Opening percentage that gives ``gap_m`` clear jaw gap."""
        span = self.gripper_gap_travel_m or 1.0
        pct = (float(gap_m) - self.gripper_gap_closed_m) / span * 100.0
        return min(100.0, max(0.0, pct))

    def resolved(self) -> bool:
        """Whether the full kinematic description has been materialized."""
        return bool(self.arm_joints)


_B601_ARM = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_yaw",
    "wrist_roll",
)

from ..robots.rebot_b601_config import EFFECTIVE_LIMITS_DEG as _B601_EFFECTIVE_LIMITS
from ..robots.rebot_b601_config import HOME_POSE_DEG as _B601_HOME
from ..robots.rebot_b601_config import JOINT_NAMES as _B601_JOINT_NAMES
from ..robots.rebot_b601_config import MJCF_ACTUATOR_MAP as _B601_ACTUATORS
from ..robots.rebot_b601_config import MJCF_JOINT_MAP as _B601_JOINTS
from ..robots.rebot_b601_config import READY_POSE_DEG as _B601_READY
from ..robots.rebot_b601_config import WORKSPACE as _B601_WORKSPACE

REBOT_B601_MODEL = RobotModelSpec(
    name="rebot_b601_rs",
    label="ReBot Arm B601-RS",
    description=(
        "Vendored upstream Seeed reBot Arm B601-RS model: 6-DOF arm (6 RobStride actuators) "
        "+ parallel-jaw gripper, measured masses/inertias and upstream collision meshes, "
        "with LeRobot RS-profile joint names/limits/calibration parity shared with the hardware adapter."
    ),
    manufacturer="Seeed Studio / reBot-DevArm",
    xml_file="rebot_rs/mjcf/rs_arm_light.xml",
    inline_in_scene=False,
    joint_map=dict(_B601_JOINTS),
    arm_joints=_B601_ARM,
    gripper_name="gripper",
    gripper_mjcf_joint=_B601_JOINTS["gripper"],
    actuator_map=dict(_B601_ACTUATORS),
    tcp_site="tcp",
    kp_arm=(90.0, 180.0, 180.0, 70.0, 70.0, 70.0),
    kd_arm=(4.0, 12.0, 12.0, 2.2, 1.3, 0.7),
    kp_gripper=2500.0,
    kd_gripper=20.0,
    gripper_raw_deg_max=270.0,
    gripper_travel_m=0.05,
    gripper_gap_closed_m=0.0,
    gripper_gap_travel_m=0.100,
    finger_bodies=("gripper_left", "gripper_right"),
    robot_bodies=(
        "base_link",
        "link1",
        "link2",
        "link3",
        "link4",
        "link5",
        "link6",
        "gripper_end",
        "gripper_coupler",
        "gripper_left",
        "gripper_right",
    ),
    home_pose_deg={j: float(_B601_HOME[j]) for j in _B601_JOINT_NAMES},
    ready_pose_deg={j: float(_B601_READY[j]) for j in _B601_JOINT_NAMES},
    ik_seeds_deg=(
        (0.0, 45.0, 60.0, -15.0, 0.0, 0.0),
        (30.0, 60.0, 90.0, -30.0, 0.0, 0.0),
        (0.0, 90.0, 90.0, -90.0, 0.0, 0.0),
        (0.0, 100.0, 110.0, -80.0, 0.0, 0.0),
        (0.0, 75.0, 95.0, -70.0, 0.0, 0.0),
        (0.0, 110.0, 120.0, -90.0, 0.0, 0.0),
        (0.0, 60.0, 100.0, -60.0, 0.0, 0.0),
        (0.0, 100.0, 130.0, -70.0, 0.0, 0.0),
        (0.0, 130.0, 140.0, -80.0, 0.0, 0.0),
    ),
    workspace=dict(_B601_WORKSPACE),
    safety={
        "max_velocity_deg_s": 60.0,
        "max_acceleration_deg_s2": 240.0,
        "min_limit_margin_deg": 2.0,
        "max_joint_travel_deg": 270.0,
        "collision_margin_m": 0.005,
    },
    conservative_limits_deg={j: _B601_EFFECTIVE_LIMITS[j] for j in _B601_ARM},
    approximation=False,
    notes=(
        "Accurate upstream MJCF (masses/inertias, collision meshes) using the repository's real "
        "B601-RS URDF/MJCF/mesh files. LeRobot RS joint order, limits, scaling, zero/home offsets "
        "and calibration fields are shared with the physical adapter. Collisions are checked "
        "against the current scene geometry; the physical arm has no F/T sensor.",
        "Force feedback mirrors the physical B601: gripper force is a motor-torque estimate "
        "(force_source='motor_torque', no contact sensor) and there is no hand force, so force "
        "skills step by position in simulation exactly as on hardware.",
    ),
    source="vendored",
    license="CERN-OHL-W-2.0",
    tags=("6dof", "parallel_jaw", "torque_motor"),
    actuator_types={**{j: "torque" for j in _B601_ARM}, "gripper": "torque"},
    actuator_ctrl_scale={j: 1.0 for j in _B601_JOINT_NAMES},
    actuator_ctrl_offset={j: 0.0 for j in _B601_JOINT_NAMES},
    actuator_order=tuple(_B601_ACTUATORS[j] for j in _B601_JOINT_NAMES),
    joint_limits_deg={**{j: tuple(_B601_EFFECTIVE_LIMITS[j]) for j in _B601_ARM}, "gripper": (0.0, 270.0)},
    gripper_actuators=(_B601_ACTUATORS["gripper"],),
    gripper_closed_q=0.0,
    gripper_open_q=0.05,
    gripper_metric_closed=0.0,
    gripper_metric_open=0.100,
    gripper_type="parallel_jaw",
    tcp_site_existing=True,
    tcp_body="gripper_end",
    wrist_camera_name="wrist_rgb",
    wrist_camera_body="gripper_end",
    synthesize_wrist_camera=False,
    base_body="base_link",
    root_body="base_link",
    ee_base_body="gripper_end",
    reach_m=0.62,
    force_feedback="motor_torque",
    # Measured on this simulated motor: gripper actuator torque is ~1 N*m per newton of
    # squeeze (plus a ~1 N*m free-motion friction bias), so the estimate scale is 1 N per N*m.
    gripper_torque_scale_n_per_nm=1.0,
)


# Models removed under the strict sim==real / real-model-files rule.  Registry
# discovery still reports them explicitly as unsupported/removed (never as a
# selectable placeholder), and construction rejects them.
REMOVED_ROBOT_MODELS: dict[str, str] = {
    "so101_approx": (
        "removed: the SO-101 primitive-geometry placeholder is not a real robot model file "
        "and cannot satisfy strict LeRobot sim==real parity; only the vendored reBot Arm "
        "B601-RS model is supported"
    ),
}


# Simulated force feedback mirrors the real counterpart (strict sim==real): LeRobot-class arms
# report no force feedback on hardware, so they report none in simulation either. Models with
# real torque sensing (e.g. Franka) keep the simulated contact sensor + hand force.
_FORCELESS_MENAGERIE_MODELS = frozenset({"robotstudio_so101", "trossen_wx250s", "trossen_vx300s"})


def _force_feedback_for(model_id: str) -> str:
    return "none" if model_id in _FORCELESS_MENAGERIE_MODELS else "sim_contact"


def _menagerie_placeholder(model_id: str) -> RobotModelSpec:
    """Lightweight discovery record; materialized by :func:`get_robot_model`."""
    info = MENAGERIE_ROBOTS[model_id]
    return RobotModelSpec(
        name=info.model_id,
        label=info.label,
        description=info.description,
        manufacturer=info.manufacturer,
        xml_file=f"menagerie/{info.repo_dir}/{info.entry_xml}",
        gripper_name=None,
        approximation=False,
        notes=tuple(info.notes)
        + (
            f"MuJoCo Menagerie model directory {info.repo_dir!r} (pinned ref {DEFAULT_REF[:12]}); "
            "joints, actuators, gripper, TCP frame and cameras are introspected automatically from the MJCF.",
        ),
        source="menagerie",
        menagerie_repo_dir=info.repo_dir,
        menagerie_ref=DEFAULT_REF,
        license=info.license,
        tags=tuple(info.tags),
        force_feedback=_force_feedback_for(model_id),
    )


ROBOT_MODELS: dict[str, RobotModelSpec] = {
    REBOT_B601_MODEL.name: REBOT_B601_MODEL,
    **{mid: _menagerie_placeholder(mid) for mid in sorted(MENAGERIE_ROBOTS)},
}
DEFAULT_ROBOT_MODEL = REBOT_B601_MODEL.name
VENDORED_ROBOT_MODELS: tuple[str, ...] = (REBOT_B601_MODEL.name,)


def _materialize_menagerie_spec(model_id: str, *, allow_fetch: bool = True) -> RobotModelSpec:
    from .robot_introspection import introspect_robot

    info = get_catalog_info(model_id)
    model_dir = ensure_model_assets(model_id, allow_fetch=allow_fetch)
    xml_path = model_dir / info.entry_xml
    ir = introspect_robot(xml_path, model_id=model_id)
    notes = list(info.notes)
    notes.append(
        f"MuJoCo Menagerie model {info.repo_dir!r} (pinned ref {DEFAULT_REF[:12]}); "
        "joints, actuators, gripper, TCP frame and cameras were derived automatically from the MJCF."
    )
    notes.append(
        "Actuator control: position-servo actuators are commanded in joint coordinates; "
        "TCP frame is standardized with +X approach and +/-Y finger opening axes."
    )
    if _force_feedback_for(model_id) == "none":
        notes.append(
            "Force feedback mirrors the real robot: none (no gripper force, no hand force), "
            "so contact work steps by position in simulation exactly as on hardware."
        )
    finger = tuple(ir.finger_bodies) if ir.finger_bodies else (ir.ee_base_body, ir.ee_base_body)
    if len(finger) == 1:
        finger = (finger[0], ir.ee_base_body)
    return RobotModelSpec(
        name=info.model_id,
        label=info.label,
        description=info.description,
        manufacturer=info.manufacturer,
        xml_file="",
        joint_map=dict(ir.joint_map),
        arm_joints=tuple(ir.arm_joints),
        gripper_name=ir.gripper_name,
        gripper_mjcf_joint=ir.gripper_mjcf_joint,
        actuator_map=dict(ir.actuator_map),
        tcp_site=ir.tcp_site,
        kp_arm=tuple(ir.kp_arm),
        kd_arm=tuple(ir.kd_arm),
        kp_gripper=float(ir.kp_gripper),
        kd_gripper=float(ir.kd_gripper),
        gripper_raw_deg_max=float(ir.gripper_raw_deg_max),
        gripper_travel_m=float(ir.gripper_travel_m),
        gripper_gap_closed_m=0.0,
        gripper_gap_travel_m=float(ir.gripper_travel_m),
        finger_bodies=finger,
        robot_bodies=tuple(ir.robot_bodies),
        home_pose_deg=dict(ir.home_pose_deg),
        ready_pose_deg=dict(ir.ready_pose_deg),
        ik_seeds_deg=tuple(ir.ik_seeds_deg),
        workspace=dict(ir.workspace),
        safety={
            "max_velocity_deg_s": 60.0,
            "max_acceleration_deg_s2": 240.0,
            "min_limit_margin_deg": 2.0,
            "max_joint_travel_deg": 720.0,
            "collision_margin_m": 0.005,
        },
        conservative_limits_deg={},
        approximation=False,
        notes=tuple(notes),
        source="menagerie",
        xml_abs_path=str(xml_path),
        robot_dir=str(model_dir),
        menagerie_repo_dir=info.repo_dir,
        menagerie_ref=DEFAULT_REF,
        license=info.license,
        tags=tuple(info.tags),
        actuator_types=dict(ir.actuator_types),
        actuator_ctrl_scale=dict(ir.actuator_ctrl_scale),
        actuator_ctrl_offset=dict(ir.actuator_ctrl_offset),
        actuator_order=tuple(ir.actuator_order),
        joint_limits_deg=dict(ir.joint_limits_deg),
        gripper_actuators=tuple(ir.gripper_actuators),
        gripper_closed_ctrl=dict(ir.gripper_closed_ctrl),
        gripper_open_ctrl=dict(ir.gripper_open_ctrl),
        gripper_closed_q=float(ir.gripper_closed_q),
        gripper_open_q=float(ir.gripper_open_q),
        gripper_metric_closed=float(ir.gripper_metric_closed),
        gripper_metric_open=float(ir.gripper_metric_open),
        gripper_type=ir.gripper_type,
        tcp_site_existing=bool(ir.tcp_site_existing),
        tcp_body=ir.tcp_body,
        tcp_local_pos=tuple(ir.tcp_local_pos),
        tcp_local_quat=tuple(ir.tcp_local_quat),
        wrist_camera_name=ir.wrist_camera_name,
        wrist_camera_body=ir.wrist_camera_body,
        wrist_camera_local_pos=tuple(ir.wrist_camera_local_pos),
        wrist_camera_local_quat=tuple(ir.wrist_camera_local_quat),
        wrist_camera_fovy=float(ir.wrist_camera_fovy),
        synthesize_wrist_camera=bool(ir.synthesize_wrist_camera),
        home_keyframe=ir.home_keyframe,
        home_qpos_by_joint=dict(ir.home_qpos_by_joint),
        base_body=ir.base_body,
        root_body=ir.root_body,
        ee_base_body=ir.ee_base_body,
        reach_m=float(ir.reach_m),
        force_feedback=_force_feedback_for(model_id),
    )


def get_robot_model(name: str | None) -> RobotModelSpec:
    """Return the simulation robot model spec or raise ``KeyError``.

    Menagerie placeholders are materialized on first use: assets are resolved
    from the vendored copy/cache (or fetched on demand unless disabled) and the
    MJCF is introspected.  Removed/unknown models are rejected explicitly (no
    silent fallback to a different robot model).
    """
    key = (name or DEFAULT_ROBOT_MODEL).strip()
    if key in REMOVED_ROBOT_MODELS:
        raise KeyError(f"Simulation robot model {key!r} was {REMOVED_ROBOT_MODELS[key]}")
    if key not in ROBOT_MODELS:
        raise KeyError(f"Unknown simulation robot model {name!r}. Available: {sorted(ROBOT_MODELS)}")
    spec = ROBOT_MODELS[key]
    if spec.resolved():
        return spec
    if spec.source == "menagerie" and key in MENAGERIE_ROBOTS:
        try:
            resolved = _materialize_menagerie_spec(key)
        except (MenagerieError, RuntimeError, OSError) as exc:
            raise KeyError(f"Simulation robot model {key!r} could not be loaded: {exc}") from exc
        ROBOT_MODELS[key] = resolved
        return resolved
    raise KeyError(f"Simulation robot model {key!r} has no kinematic description")


def menagerie_model_available(name: str) -> tuple[bool, str]:
    """Local/fetch availability for a Menagerie catalog model (no network I/O)."""
    from .menagerie import is_model_available

    return is_model_available(name)
