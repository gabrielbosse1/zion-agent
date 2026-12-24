"""Canonical reBot Arm B601-RS configuration, model asset paths and parity checks.

This module is the single source of truth shared by the **simulation** (MuJoCo
MJCF/URDF) and **physical USB/CAN** (MotorBridge/LeRobot RS profile) adapters.
It mirrors the upstream LeRobot ``rebot_b601_follower`` ``motor_family="rs"``
profile (``joint_names``, ``joint_directions``, public joint limits, MIT gains,
motor models/CAN IDs and default calibration fields) and the vendored upstream
Seeed reBot Arm B601-RS model files under
``src/zion_agent/sim/assets/rebot_rs/``.

Frame conventions (identical in simulation and hardware adapters):

* canonical joint order: ``shoulder_pan, shoulder_lift, elbow_flex, wrist_flex,
  wrist_yaw, wrist_roll, gripper``;
* canonical arm angles are degrees in the raw/URDF/MJCF (and LeRobot *motor*)
  frame.  LeRobot's public frame applies ``joint_directions = -1`` to every
  joint: ``public_deg = direction * raw_deg`` and ``raw_deg = public_deg /
  direction``;
* gripper raw degrees are ``0`` (closed) .. ``270`` (open), exposed to tools as
  ``gripper_open_percent`` 0..100;
* effective runtime soft limits are the intersection of the LeRobot RS profile
  limits (converted to the canonical raw frame) and the mechanical envelopes in
  the vendored URDF and MJCF.  Simulation and hardware use the **same**
  effective limits (no wider simulation-only envelope).

Nothing here imports MuJoCo, LeRobot or hardware drivers: parsing the small XML
files with :mod:`xml.etree.ElementTree` keeps module import lightweight.
"""

from __future__ import annotations

import copy
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
ASSETS_DIR = Path(__file__).resolve().parents[1] / "sim" / "assets" / "rebot_rs"
URDF_PATH = ASSETS_DIR / "urdf" / "ReBot_Arm_RS.urdf"
MJCF_FULL_PATH = ASSETS_DIR / "mjcf" / "rs_arm.xml"
MJCF_LIGHT_PATH = ASSETS_DIR / "mjcf" / "rs_arm_light.xml"
MESH_DIR = ASSETS_DIR / "meshes"

ROBOT_MODEL_ID = "rebot_b601_rs"
LEROBOT_ROBOT_TYPE = "rebot_b601_follower"
LEROBOT_MOTOR_FAMILY = "rs"
LEROBOT_CAN_ADAPTER = "socketcan"
LEROBOT_FEEDBACK_ID = 0xFD

# Canonical joint order — byte-for-byte identical to LeRobot's JOINT_NAMES.
JOINT_NAMES: tuple[str, ...] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_yaw",
    "wrist_roll",
    "gripper",
)
ARM_JOINT_NAMES: tuple[str, ...] = JOINT_NAMES[:6]
GRIPPER_MOTOR = "gripper"
GRIPPER_RAW_DEG_MAX = 270.0

# LeRobot RS profile (motor_family.py): motor_models and (send_id, recv_id).
MOTOR_MODELS: dict[str, str] = {
    "shoulder_pan": "rs-06",
    "shoulder_lift": "rs-06",
    "elbow_flex": "rs-06",
    "wrist_flex": "rs-00",
    "wrist_yaw": "rs-00",
    "wrist_roll": "rs-00",
    "gripper": "rs-00",
}
MOTOR_CAN_IDS: dict[str, tuple[int, int]] = {
    joint: (i, LEROBOT_FEEDBACK_ID) for i, joint in enumerate(JOINT_NAMES, start=1)
}

# LeRobot: public_deg = joint_direction * raw_motor_deg.
JOINT_DIRECTIONS: dict[str, float] = {j: -1.0 for j in JOINT_NAMES}

# LeRobot RS profile soft limits, in LeRobot's *public* frame (degrees).
LEROBOT_PUBLIC_LIMITS_DEG: dict[str, tuple[float, float]] = {
    "shoulder_pan": (-145.0, 145.0),
    "shoulder_lift": (-170.0, 0.0),
    "elbow_flex": (-200.0, 0.0),
    "wrist_flex": (-90.0, 80.0),
    "wrist_yaw": (-90.0, 90.0),
    "wrist_roll": (-90.0, 90.0),
    "gripper": (-270.0, 0.0),
}

# LeRobot RS profile MIT gains.
MIT_KP: dict[str, float] = {
    "shoulder_pan": 50.0,
    "shoulder_lift": 150.0,
    "elbow_flex": 150.0,
    "wrist_flex": 50.0,
    "wrist_yaw": 50.0,
    "wrist_roll": 50.0,
    "gripper": 12.0,
}
MIT_KD: dict[str, float] = {
    "shoulder_pan": 3.0,
    "shoulder_lift": 10.0,
    "elbow_flex": 10.0,
    "wrist_flex": 5.0,
    "wrist_yaw": 4.0,
    "wrist_roll": 4.0,
    "gripper": 0.05,
}

# LeRobot RebotB601FollowerConfig defaults (RS profile).
CONTROL_MODE = "mit"
GRIPPER_CONTROL_MODE = "mit_impedance"
GRIPPER_TORQUE_LIMIT_NM = 3.5
GRIPPER_HOLD_TORQUE_LIMIT_NM = 1.0
POS_VEL_VELOCITY: dict[str, float] | None = None
GRIPPER_TORQUE_RATIO: float | None = None

# Shared workspace description (metres, base frame) used by sim and hardware.
WORKSPACE: dict[str, Any] = {
    "bounds_m": [-0.35, 0.62, -0.55, 0.55, 0.0, 0.72],
    "reach_m": 0.62,
    "table_z_m": 0.10,
}

# Named poses in canonical raw degrees (zero pose = all zeros, gripper closed).
HOME_POSE_DEG: dict[str, float] = {j: 0.0 for j in JOINT_NAMES}
READY_POSE_DEG: dict[str, float] = {
    "shoulder_pan": 0.0,
    "shoulder_lift": 45.0,
    "elbow_flex": 60.0,
    "wrist_flex": -15.0,
    "wrist_yaw": 0.0,
    "wrist_roll": 0.0,
    "gripper": 0.0,
}

# MJCF joint/body/actuator names for the vendored reBot model.
MJCF_JOINT_MAP: dict[str, str] = {
    **{j: f"joint{i + 1}" for i, j in enumerate(ARM_JOINT_NAMES)},
    "gripper": "joint7",
}
MJCF_ACTUATOR_MAP: dict[str, str] = {
    **{j: f"joint{i + 1}_motor" for i, j in enumerate(ARM_JOINT_NAMES)},
    "gripper": "joint7_motor",
}


def _public_to_raw_limits(limits: dict[str, tuple[float, float]]) -> dict[str, tuple[float, float]]:
    """Convert LeRobot public-frame limits to canonical raw/URDF frame limits."""
    out: dict[str, tuple[float, float]] = {}
    for j in JOINT_NAMES:
        a, b = limits[j]
        d = JOINT_DIRECTIONS[j]
        p, q = a * d, b * d
        lo, hi = min(p, q), max(p, q)
        out[j] = (0.0 if abs(lo) < 1e-9 else lo, 0.0 if abs(hi) < 1e-9 else hi)
    return out


LEROBOT_RAW_LIMITS_DEG: dict[str, tuple[float, float]] = _public_to_raw_limits(LEROBOT_PUBLIC_LIMITS_DEG)


def _urdf_arm_limits_deg() -> dict[str, tuple[float, float]]:
    root = ET.parse(str(URDF_PATH)).getroot()
    by_name = {el.get("name"): el for el in root.findall("joint")}
    out: dict[str, tuple[float, float]] = {}
    for i, joint in enumerate(ARM_JOINT_NAMES, start=1):
        el = by_name.get(f"joint{i}")
        if el is None:
            raise ValueError(f"Missing joint{i} in {URDF_PATH}")
        lim = el.find("limit")
        if lim is None:
            raise ValueError(f"joint{i} has no limit in {URDF_PATH}")
        # URDF joint limits are radians for revolute joints.
        out[joint] = (math.degrees(float(lim.get("lower", "0"))), math.degrees(float(lim.get("upper", "0"))))
    return out


def _mjcf_arm_limits_deg(path: Path = MJCF_LIGHT_PATH) -> dict[str, tuple[float, float]]:
    root = ET.parse(str(path)).getroot()
    by_name = {el.get("name"): el for el in root.iter("joint")}
    out: dict[str, tuple[float, float]] = {}
    for i, joint in enumerate(ARM_JOINT_NAMES, start=1):
        el = by_name.get(f"joint{i}")
        if el is None:
            raise ValueError(f"Missing joint{i} in {path}")
        rng = (el.get("range") or "").split()
        if len(rng) != 2:
            raise ValueError(f"joint{i} has no range in {path}")
        # MJCF compiler angle="radian" in the vendored model.
        out[joint] = (math.degrees(float(rng[0])), math.degrees(float(rng[1])))
    return out


def _effective_limits() -> dict[str, tuple[float, float]]:
    """Intersect LeRobot raw limits with URDF and MJCF mechanical envelopes."""
    raw = LEROBOT_RAW_LIMITS_DEG
    urdf = _urdf_arm_limits_deg()
    mjcf = _mjcf_arm_limits_deg()
    out: dict[str, tuple[float, float]] = {}
    for j in ARM_JOINT_NAMES:
        lo = max(raw[j][0], urdf[j][0], mjcf[j][0])
        hi = min(raw[j][1], urdf[j][1], mjcf[j][1])
        if lo > hi:
            raise ValueError(f"No overlapping joint limits for {j}: LeRobot={raw[j]} URDF={urdf[j]} MJCF={mjcf[j]}")
        lo_r = round(float(lo), 6)
        hi_r = round(float(hi), 6)
        out[j] = (0.0 if abs(lo_r) < 1e-9 else lo_r, 0.0 if abs(hi_r) < 1e-9 else hi_r)
    out["gripper"] = tuple(float(v) for v in raw["gripper"])  # type: ignore[assignment]
    return out


# Effective runtime soft limits (identical for simulation and hardware).
EFFECTIVE_LIMITS_DEG: dict[str, tuple[float, float]] = _effective_limits()

# LeRobot default calibration fields produced by RebotB601Follower.calibrate()
# for the RS profile: MotorCalibration(id=send_id, drive_mode=0, homing_offset=0,
# range_min=int(motor_limit_low), range_max=int(motor_limit_high)).
DEFAULT_CALIBRATION: dict[str, dict[str, Any]] = {
    j: {
        "id": MOTOR_CAN_IDS[j][0],
        "drive_mode": 0,
        "homing_offset": 0,
        "range_min": int(round(LEROBOT_RAW_LIMITS_DEG[j][0])),
        "range_max": int(round(LEROBOT_RAW_LIMITS_DEG[j][1])),
    }
    for j in JOINT_NAMES
}
DEFAULT_JOINT_OFFSETS_DEG: dict[str, float] = {j: 0.0 for j in JOINT_NAMES}


def lerobot_config_dict() -> dict[str, Any]:
    """Return the immutable LeRobot reBot B601 RS configuration parity record.

    The same record is reported by both simulation and hardware adapters so a
    parity check can compare them field by field.
    """
    return {
        "robot_type": LEROBOT_ROBOT_TYPE,
        "motor_family": LEROBOT_MOTOR_FAMILY,
        "can_adapter": LEROBOT_CAN_ADAPTER,
        "joint_names": list(JOINT_NAMES),
        "joint_directions": {j: float(JOINT_DIRECTIONS[j]) for j in JOINT_NAMES},
        "public_joint_limits_deg": {j: list(LEROBOT_PUBLIC_LIMITS_DEG[j]) for j in JOINT_NAMES},
        "raw_joint_limits_deg": {j: list(LEROBOT_RAW_LIMITS_DEG[j]) for j in JOINT_NAMES},
        "joint_limits_deg": {j: list(LEROBOT_RAW_LIMITS_DEG[j]) for j in JOINT_NAMES},
        "mit_kp": {j: float(MIT_KP[j]) for j in JOINT_NAMES},
        "mit_kd": {j: float(MIT_KD[j]) for j in JOINT_NAMES},
        "motor_can_ids": {j: [int(MOTOR_CAN_IDS[j][0]), int(MOTOR_CAN_IDS[j][1])] for j in JOINT_NAMES},
        "motor_models": {j: MOTOR_MODELS[j] for j in JOINT_NAMES},
        "control_mode": CONTROL_MODE,
        "gripper_control_mode": GRIPPER_CONTROL_MODE,
        "pos_vel_velocity": POS_VEL_VELOCITY,
        "gripper_torque_ratio": GRIPPER_TORQUE_RATIO,
        "gripper_torque_limit": GRIPPER_TORQUE_LIMIT_NM,
        "gripper_hold_torque_limit": GRIPPER_HOLD_TORQUE_LIMIT_NM,
        "default_calibration": {j: dict(DEFAULT_CALIBRATION[j]) for j in JOINT_NAMES},
        "joint_offsets_deg": dict(DEFAULT_JOINT_OFFSETS_DEG),
        "home_pose_deg": dict(HOME_POSE_DEG),
        "ready_pose_deg": dict(READY_POSE_DEG),
        "gripper_open_percent_to_raw_deg": GRIPPER_RAW_DEG_MAX,
        "gripper_raw_deg_0_equals": "closed",
        "frame_convention": (
            "canonical raw/URDF/MJCF degrees (LeRobot motor frame); "
            "LeRobot public frame = joint_directions (-1) * canonical"
        ),
    }


_complete_report: dict[str, dict[str, Any]] = {}


def model_files_report() -> dict[str, Any]:
    """Verify the repository's real B601 model files and referenced meshes exist.

    Once all are there it does not look again: every movement asks several times.
    """
    files = f"{URDF_PATH}|{MJCF_LIGHT_PATH}|{MJCF_FULL_PATH}"
    if files not in _complete_report:
        report = _look_for_model_files()
        if report["missing"]:
            return report
        _complete_report[files] = report
    return copy.deepcopy(_complete_report[files])


def _look_for_model_files() -> dict[str, Any]:
    missing: list[str] = []
    for p in (URDF_PATH, MJCF_LIGHT_PATH, MJCF_FULL_PATH):
        if not p.is_file():
            missing.append(str(p))
    mesh_refs: list[str] = []
    for xml_path in (MJCF_LIGHT_PATH, MJCF_FULL_PATH):
        if not xml_path.is_file():
            continue
        root = ET.parse(str(xml_path)).getroot()
        comp = root.find("compiler")
        meshdir = comp.get("meshdir") if comp is not None else None
        base = (xml_path.parent / (meshdir or ".")).resolve()
        for mesh in root.findall("./asset/mesh"):
            f = mesh.get("file")
            if not f:
                continue
            p = Path(f)
            if not p.is_absolute():
                p = (base / p).resolve()
            mesh_refs.append(str(p))
            if not p.is_file():
                missing.append(str(p))
    return {
        "assets_dir": str(ASSETS_DIR),
        "urdf": str(URDF_PATH),
        "mjcf": str(MJCF_LIGHT_PATH),
        "mjcf_full": str(MJCF_FULL_PATH),
        "missing": sorted(set(missing)),
        "mesh_refs_checked": len(set(mesh_refs)),
        "ok": not missing,
    }


def _material_chain_report() -> dict[str, Any]:
    """Compare kinematic chain (names, axes, origins) and limits of URDF vs MJCF."""
    import numpy as np

    urdf_root = ET.parse(str(URDF_PATH)).getroot()
    mjcf_root = ET.parse(str(MJCF_LIGHT_PATH)).getroot()
    urdf_joints = {el.get("name"): el for el in urdf_root.findall("joint")}
    mjcf_joints = {el.get("name"): el for el in mjcf_root.iter("joint")}
    problems: list[str] = []
    for i, canon in enumerate(ARM_JOINT_NAMES, start=1):
        uj = urdf_joints.get(f"joint{i}")
        mj = mjcf_joints.get(f"joint{i}")
        if uj is None or mj is None:
            problems.append(f"missing joint{i}")
            continue
        if uj.get("type") != "revolute" or mj.get("type") != "hinge":
            problems.append(f"joint{i} type mismatch")
        ua = [float(v) for v in (uj.find("axis").get("xyz") if uj.find("axis") is not None else "0 0 1").split()]
        ma = [float(v) for v in (mj.get("axis") or "0 0 1").split()]
        if np.linalg.norm(np.array(ua) - np.array(ma)) > 1e-3:
            problems.append(f"joint{i} axis mismatch URDF={ua} MJCF={ma}")
        # Origin xyz/rpy in URDF vs MJCF body local pos/quat: compare via matrices.
        org = uj.find("origin")
        uxyz = [float(v) for v in (org.get("xyz") if org is not None else "0 0 0").split()]
        urpy = [float(v) for v in (org.get("rpy") if org is not None else "0 0 0").split()]
        # In this model the URDF joint origin (parent -> child) is exactly the
        # child link body transform in the MJCF.
        child_link = uj.find("child").get("link")
        mb = next((b for b in mjcf_root.iter("body") if b.get("name") == child_link), None)
        if mb is None:
            problems.append(f"joint{i} child body {child_link} missing in MJCF")
            continue
        mpos = [float(v) for v in (mb.get("pos") or "0 0 0").split()]
        if np.linalg.norm(np.array(uxyz) - np.array(mpos)) > 2e-4:
            problems.append(f"joint{i} origin pos mismatch URDF={uxyz} MJCF={mpos}")
        # Rotation tolerance (vendored files round quaternions to 7 decimals).
        q = [float(v) for v in (mb.get("quat") or "1 0 0 0").split()]
        w, x, y, z = q
        qmat = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )
        r, p, yaw = urpy
        cr, sr = math.cos(r), math.sin(r)
        cp, sp = math.cos(p), math.sin(p)
        cy, sy = math.cos(yaw), math.sin(yaw)
        rmat = np.array(
            [
                [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                [-sp, cp * sr, cp * cr],
            ]
        )
        if float(np.max(np.abs(qmat - rmat))) > 2e-3:
            problems.append(f"joint{i} origin rotation mismatch URDF rpy={urpy} MJCF quat={q}")
    # Limits: URDF and MJCF mechanical envelopes must overlap; effective limits
    # are intersected with LeRobot below. Report any non-overlap explicitly.
    urdf_lim = _urdf_arm_limits_deg()
    mjcf_lim = _mjcf_arm_limits_deg()
    for j in ARM_JOINT_NAMES:
        if min(urdf_lim[j][1], mjcf_lim[j][1]) <= max(urdf_lim[j][0], mjcf_lim[j][0]):
            problems.append(f"{j} URDF/MJCF limit envelopes do not overlap")
    return {
        "ok": not problems,
        "problems": problems,
        "urdf_limits_deg": {j: list(urdf_lim[j]) for j in ARM_JOINT_NAMES},
        "mjcf_limits_deg": {j: list(mjcf_lim[j]) for j in ARM_JOINT_NAMES},
        "effective_limits_deg": {j: list(EFFECTIVE_LIMITS_DEG[j]) for j in JOINT_NAMES},
        "tolerance": {"position_m": 2e-4, "rotation_matrix": 2e-3},
    }


def parity_report() -> dict[str, Any]:
    """Run the static B601 model/LeRobot parity checks and return a JSON record."""
    files = model_files_report()
    chain = _material_chain_report()
    limits_ok = set(EFFECTIVE_LIMITS_DEG) == set(JOINT_NAMES)
    le = lerobot_config_dict()
    lerobot_checks = {
        "joint_order_matches_constant": tuple(le["joint_names"]) == JOINT_NAMES,
        "joint_directions_all_minus_one": all(v == -1.0 for v in le["joint_directions"].values()),
        "limits_cover_calibration_ranges": all(
            abs(DEFAULT_CALIBRATION[j]["range_min"] - round(LEROBOT_RAW_LIMITS_DEG[j][0])) <= 1
            and abs(DEFAULT_CALIBRATION[j]["range_max"] - round(LEROBOT_RAW_LIMITS_DEG[j][1])) <= 1
            for j in JOINT_NAMES
        ),
        "effective_within_lerobot": all(
            EFFECTIVE_LIMITS_DEG[j][0] >= LEROBOT_RAW_LIMITS_DEG[j][0] - 1e-6
            and EFFECTIVE_LIMITS_DEG[j][1] <= LEROBOT_RAW_LIMITS_DEG[j][1] + 1e-6
            for j in JOINT_NAMES
        ),
        "home_offsets_zero": all(abs(v) <= 1e-9 for v in DEFAULT_JOINT_OFFSETS_DEG.values()),
        "calibration_zero_homing": all(
            DEFAULT_CALIBRATION[j]["drive_mode"] == 0 and DEFAULT_CALIBRATION[j]["homing_offset"] == 0
            for j in JOINT_NAMES
        ),
    }
    ok = bool(files["ok"] and chain["ok"] and limits_ok and all(lerobot_checks.values()))
    return {
        "schema": "zion_agent.robot_parity.v1",
        "robot_model": ROBOT_MODEL_ID,
        "lerobot_robot_type": LEROBOT_ROBOT_TYPE,
        "ok": ok,
        "files": files,
        "kinematics": chain,
        "lerobot": le,
        "lerobot_checks": lerobot_checks,
        "removed_models": ["so101_approx"],
        "removed_lerobot_robots": [
            "so101",
            "so100",
            "koch",
            "openarm",
            "omx",
            "hope_jr_arm",
            "yam",
        ],
    }
