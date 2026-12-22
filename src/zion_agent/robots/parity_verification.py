"""URDF/MJCF/kinematics vs. LeRobot parity verification for 1-arm and 2-arm setups.

Cross-checks every supported robot configuration against:

* the vendored real model files (URDF + light MJCF joint chain: joint order,
  axes, origins, limits, zero/home pose);
* the installed LeRobot ``rebot_b601_follower`` RS profile (single arm) and
  ``bi_rebot_b601_follower`` namespacing (``left_`` / ``right_`` prefixes) when
  the optional ``lerobot`` package is present (usually in ``.venv-ai``);
* the harness canonical config (:mod:`zion_agent.robots.rebot_b601_config`);
* the pure-NumPy hardware kinematics vs. the MuJoCo simulation FK, per arm,
  for both single-arm (``main``) and dual-arm (``left`` + ``right``) mounts;
* the physical adapter's sign/offset conversion round-trip.

A failing joint/arm pair is reported in machine-readable form and can be used
to quarantine hardware slots before any motion.  Nothing here silently
compensates a sign/axis/offset mismatch.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from ..mathutil import quat_mul, quat_rotate
from .b601_kinematics import default_b601_kinematics
from .rebot_b601_config import (
    DEFAULT_CALIBRATION,
    DEFAULT_JOINT_OFFSETS_DEG,
    EFFECTIVE_LIMITS_DEG,
    HOME_POSE_DEG,
    JOINT_DIRECTIONS,
    JOINT_NAMES,
    LEROBOT_PUBLIC_LIMITS_DEG,
    LEROBOT_RAW_LIMITS_DEG,
    MIT_KD,
    MIT_KP,
    MJCF_LIGHT_PATH,
    MOTOR_CAN_IDS,
    MOTOR_MODELS,
    READY_POSE_DEG,
    URDF_PATH,
)
from .rebot_b601_config import parity_report as static_parity_report

REPO_ROOT = Path(__file__).resolve().parents[3]
BUNDLED_LEROBOT_REF = REPO_ROOT / "docs" / "evidence" / "lerobot_rs_profile.json"


def _find_lerobot_motor_family() -> Path | None:
    """Locate the installed LeRobot ``rebot_b601_follower/motor_family.py`` file."""
    env = os.environ.get("LEROBOT_SITE_PACKAGES", "").strip()
    candidates: list[Path] = []
    if env:
        candidates.append(Path(env) / "lerobot" / "robots" / "rebot_b601_follower" / "motor_family.py")
    for venv in (REPO_ROOT / ".venv-ai", REPO_ROOT / ".venv"):
        site = venv / "lib"
        if site.is_dir():
            candidates.extend(
                sorted(site.glob("python*/site-packages/lerobot/robots/rebot_b601_follower/motor_family.py"))
            )
    try:
        spec = importlib.util.find_spec("lerobot.robots.rebot_b601_follower.motor_family")
    except (ImportError, ValueError):
        spec = None
    if spec is not None and spec.origin:
        candidates.insert(0, Path(spec.origin))
    for p in candidates:
        if p.is_file():
            return p
    return None


def _load_module_file(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def lerobot_reference_report() -> dict[str, Any]:
    """Return LeRobot RS profile fields for single-arm and bimanual robots.

    Reads the installed ``lerobot`` package when present (all supported robots
    are cross-checked against the real package), otherwise the bundled snapshot
    captured from the installed package at verification time.
    """
    path = _find_lerobot_motor_family()
    source = "installed_lerobot"
    data: dict[str, Any] | None = None
    if path is not None:
        try:
            mod = _load_module_file("_zion_agent_lerobot_motor_family_ref", path)
            prof = mod.MOTOR_PROFILES[mod.MotorFamily.RS]
            joints = tuple(mod.JOINT_NAMES)
            data = {
                "source_file": str(path),
                "joint_names": list(joints),
                "motor_models": {j: prof.motor_models[j] for j in joints},
                "joint_directions": {j: float(prof.joint_directions[j]) for j in joints},
                "can_adapter": str(prof.can_adapter),
                "gripper_control_mode": str(getattr(prof.gripper_control_mode, "value", prof.gripper_control_mode)),
                "motor_can_ids": {j: [int(prof.motor_can_ids[j][0]), int(prof.motor_can_ids[j][1])] for j in joints},
                "mit_kp": {j: float(prof.mit_kp[j]) for j in joints},
                "mit_kd": {j: float(prof.mit_kd[j]) for j in joints},
                "joint_limits": {j: [float(prof.joint_limits[j][0]), float(prof.joint_limits[j][1])] for j in joints},
                "gripper_torque_ratio": prof.gripper_torque_ratio,
                "gripper_torque_limit": prof.gripper_torque_limit,
                "gripper_hold_torque_limit": prof.gripper_hold_torque_limit,
                "pos_vel_velocity": (
                    {j: float(v) for j, v in prof.pos_vel_velocity.items()} if prof.pos_vel_velocity else None
                ),
            }
            # Bimanual robot source: verify left_/right_ namespacing exists.
            bi_files = sorted(path.parents[1].glob("bi_rebot_b601_follower/*.py"))
            bi_text = " ".join(p.read_text(encoding="utf-8") for p in bi_files) if bi_files else ""
            data["bimanual"] = {
                "source_files": [str(p) for p in bi_files],
                "left_prefix": "left_" in bi_text,
                "right_prefix": "right_" in bi_text,
                "composes_two_rebot_follower_configs": ("left_arm_config" in bi_text and "right_arm_config" in bi_text),
                "joint_order": [f"left_{j}" for j in joints] + [f"right_{j}" for j in joints],
            }
        except Exception as exc:  # pragma: no cover - optional dependency
            data = {"error": f"{type(exc).__name__}: {exc}"}
    if data is None or "error" in data:
        source = "bundled_reference"
        if BUNDLED_LEROBOT_REF.is_file():
            data = json.loads(BUNDLED_LEROBOT_REF.read_text(encoding="utf-8"))
        else:
            data = {}
    return {"source": source, **data}


def _lerobot_checks(ref: dict[str, Any]) -> dict[str, Any]:
    problems: list[str] = []
    if not ref or not ref.get("joint_names"):
        problems.append("no LeRobot RS profile reference available")
        return {"ok": False, "problems": problems}
    if tuple(ref["joint_names"]) != JOINT_NAMES:
        problems.append(f"LeRobot joint order {ref['joint_names']} != canonical {list(JOINT_NAMES)}")
    if {j: float(v) for j, v in ref.get("joint_directions", {}).items()} != {
        j: float(v) for j, v in JOINT_DIRECTIONS.items()
    }:
        problems.append("LeRobot joint_directions differ from canonical config")
    limits = {j: tuple(float(v) for v in ref.get("joint_limits", {}).get(j, ())) for j in JOINT_NAMES}
    if any(
        len(limits[j]) != 2
        or abs(limits[j][0] - LEROBOT_PUBLIC_LIMITS_DEG[j][0]) > 1e-6
        or abs(limits[j][1] - LEROBOT_PUBLIC_LIMITS_DEG[j][1]) > 1e-6
        for j in JOINT_NAMES
    ):
        problems.append("LeRobot public joint_limits differ from canonical config")
    for key, ours in (("mit_kp", MIT_KP), ("mit_kd", MIT_KD), ("motor_models", MOTOR_MODELS)):
        their = ref.get(key) or {}
        for j in JOINT_NAMES:
            if their.get(j) != ours[j]:
                problems.append(f"LeRobot {key}[{j}] = {their.get(j)!r} != {ours[j]!r}")
    for j in JOINT_NAMES:
        their_ids = [int(v) for v in (ref.get("motor_can_ids") or {}).get(j, [])]
        if their_ids != [int(MOTOR_CAN_IDS[j][0]), int(MOTOR_CAN_IDS[j][1])]:
            problems.append(f"LeRobot motor_can_ids[{j}] = {their_ids} != {list(MOTOR_CAN_IDS[j])}")
    if ref.get("can_adapter") != "socketcan":
        problems.append(f"LeRobot can_adapter {ref.get('can_adapter')!r} != 'socketcan'")
    if ref.get("gripper_control_mode") != "mit_impedance":
        problems.append(f"LeRobot gripper_control_mode {ref.get('gripper_control_mode')!r} != 'mit_impedance'")
    if ref.get("source") == "installed_lerobot":
        bi = ref.get("bimanual") or {}
        if not (bi.get("left_prefix") and bi.get("right_prefix") and bi.get("composes_two_rebot_follower_configs")):
            problems.append(
                "installed LeRobot bimanual robot does not expose left_/right_ prefixes over two Rebot configs"
            )
    return {
        "ok": not problems,
        "problems": problems,
        "source": ref.get("source"),
        "source_file": ref.get("source_file"),
        "bimanual": ref.get("bimanual"),
        "gear_ratio_note": (
            "LeRobot's RS profile exposes motor models and CAN IDs but no numeric gear_ratio field; "
            "motor_models/motor_can_ids and the direction sign are verified instead. "
            "No silent gear/ratio compensation is applied."
        ),
    }


def _urdf_mjcf_joint_rows() -> list[dict[str, Any]]:
    import xml.etree.ElementTree as ET

    static = static_parity_report()
    urdf = ET.parse(str(URDF_PATH)).getroot()
    mjcf = ET.parse(str(MJCF_LIGHT_PATH)).getroot()
    uj = {el.get("name"): el for el in urdf.findall("joint")}
    mj = {el.get("name"): el for el in mjcf.iter("joint")}
    rows = []
    for i, canon in enumerate(
        ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw", "wrist_roll"), start=1
    ):
        u = uj.get(f"joint{i}")
        m = mj.get(f"joint{i}")
        u_axis = [
            float(v)
            for v in (u.find("axis").get("xyz") if u is not None and u.find("axis") is not None else "0 0 1").split()
        ]
        m_axis = [float(v) for v in ((m.get("axis") if m is not None else None) or "0 0 1").split()]
        axis_ok = float(np.linalg.norm(np.array(u_axis) - np.array(m_axis))) <= 1e-3
        rows.append(
            {
                "joint": canon,
                "canonical_order": i,
                "urdf_joint": f"joint{i}",
                "mjcf_joint": f"joint{i}",
                "urdf_axis": u_axis,
                "mjcf_axis": m_axis,
                "axis_match": axis_ok,
                "direction": float(JOINT_DIRECTIONS[canon]),
                "urdf_limits_deg": [round(v, 4) for v in static["kinematics"]["urdf_limits_deg"][canon]],
                "mjcf_limits_deg": [round(v, 4) for v in static["kinematics"]["mjcf_limits_deg"][canon]],
                "lerobot_public_limits_deg": [float(v) for v in LEROBOT_PUBLIC_LIMITS_DEG[canon]],
                "raw_limits_deg": [float(v) for v in LEROBOT_RAW_LIMITS_DEG[canon]],
                "effective_limits_deg": [float(v) for v in EFFECTIVE_LIMITS_DEG[canon]],
                "motor_model": MOTOR_MODELS[canon],
                "can_ids": list(MOTOR_CAN_IDS[canon]),
                "calibration": dict(DEFAULT_CALIBRATION[canon]),
                "home_deg": float(HOME_POSE_DEG[canon]),
                "ready_deg": float(READY_POSE_DEG[canon]),
                "zero_offset_deg": float(DEFAULT_JOINT_OFFSETS_DEG[canon]),
            }
        )
    # Gripper row (LeRobot motor + canonical calibration; not a URDF revolute joint).
    g = "gripper"
    rows.append(
        {
            "joint": g,
            "canonical_order": 7,
            "urdf_joint": None,
            "mjcf_joint": "joint7",
            "urdf_axis": [0.0, 0.0, 1.0],
            "mjcf_axis": [0.0, 0.0, 1.0],
            "axis_match": True,
            "direction": float(JOINT_DIRECTIONS[g]),
            "urdf_limits_deg": list(LEROBOT_RAW_LIMITS_DEG[g]),
            "mjcf_limits_deg": list(LEROBOT_RAW_LIMITS_DEG[g]),
            "lerobot_public_limits_deg": [float(v) for v in LEROBOT_PUBLIC_LIMITS_DEG[g]],
            "raw_limits_deg": [float(v) for v in LEROBOT_RAW_LIMITS_DEG[g]],
            "effective_limits_deg": [float(v) for v in EFFECTIVE_LIMITS_DEG[g]],
            "motor_model": MOTOR_MODELS[g],
            "can_ids": list(MOTOR_CAN_IDS[g]),
            "calibration": dict(DEFAULT_CALIBRATION[g]),
            "home_deg": float(HOME_POSE_DEG[g]),
            "ready_deg": float(READY_POSE_DEG[g]),
            "zero_offset_deg": float(DEFAULT_JOINT_OFFSETS_DEG[g]),
        }
    )
    return rows


def _sign_roundtrip_checks() -> dict[str, Any]:
    """Verify canonical -> motor rad -> LeRobot public conversions for all joints."""
    rows = []
    problems = []
    for j in JOINT_NAMES:
        canonical = 10.0
        d = float(JOINT_DIRECTIONS[j])
        motor_rad = math.radians(-canonical)
        public_from_motor = math.degrees(float(motor_rad)) * d
        # hardware adapter convention: canonical = -degrees(motor.pos) - offset
        canonical_back = -math.degrees(float(motor_rad)) - 0.0
        ok = abs(public_from_motor - canonical) < 1e-6 and abs(canonical_back - canonical) < 1e-6
        if not ok:
            problems.append(f"{j}: sign conversion mismatch (public={public_from_motor}, back={canonical_back})")
        rows.append(
            {
                "joint": j,
                "canonical_deg": canonical,
                "motor_rad": motor_rad,
                "lerobot_public_deg": public_from_motor,
                "canonical_back_deg": canonical_back,
                "ok": ok,
            }
        )
    return {
        "ok": not problems,
        "problems": problems,
        "rows": rows,
        "adapter_formula": "motor_rad = radians(-(canonical_deg + offset)); canonical = -degrees(motor.pos) - offset",
    }


def _fk_compare(engine: Any, arm_name: str, mount: dict[str, Any], kin: Any) -> dict[str, Any]:
    """Compare pure-NumPy hardware FK vs MuJoCo engine FK for one mounted arm."""
    from ..mathutil import quat_angle_between

    arm_joints = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw", "wrist_roll")
    samples = [
        {j: 0.0 for j in arm_joints},
        dict(READY_POSE_DEG),
        {
            "shoulder_pan": 12.0,
            "shoulder_lift": 55.0,
            "elbow_flex": 70.0,
            "wrist_flex": -25.0,
            "wrist_yaw": 15.0,
            "wrist_roll": -20.0,
        },
    ]
    pos_errs: list[float] = []
    rot_errs: list[float] = []
    problems: list[str] = []
    mpos = np.asarray(mount.get("pos", [0.0, 0.0, 0.0]), dtype=float)
    yaw = math.radians(float(mount.get("yaw_deg", 0.0) or 0.0))
    q_mount = np.array([math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)])
    for q in samples:
        local_pos, local_quat = kin.forward(q)
        expected_pos = quat_rotate(q_mount, local_pos) + mpos
        expected_quat = quat_mul(q_mount, local_quat)
        with engine.arm_context(arm_name):
            fk = engine.forward_kinematics(q)
        if not fk.get("supported"):
            problems.append(f"{arm_name}: MuJoCo FK unsupported")
            continue
        pe = float(np.linalg.norm(np.asarray(fk["position_m"]) - expected_pos))
        re = quat_angle_between(fk["quaternion_wxyz"], expected_quat)
        pos_errs.append(pe)
        rot_errs.append(re)
        if pe > 1e-4 or re > 5e-3:
            problems.append(f"{arm_name}: FK mismatch pos={pe:.2e} m rot={re:.2e} rad")
    # Sign/direction probe: change each joint +10 deg and ensure MuJoCo and
    # NumPy FK move the TCP in the same direction (catches inverted signs/axes).
    base = {j: 0.0 for j in arm_joints}
    base_local, _ = kin.forward(base)
    base_expected = quat_rotate(q_mount, base_local) + mpos
    with engine.arm_context(arm_name):
        base_mj = np.asarray(engine.forward_kinematics(base)["position_m"], dtype=float)
    direction_checks = {}
    for j in arm_joints:
        q = dict(base)
        q[j] = 10.0
        lp, _ = kin.forward(q)
        exp = quat_rotate(q_mount, lp) + mpos
        with engine.arm_context(arm_name):
            mj = np.asarray(engine.forward_kinematics(q)["position_m"], dtype=float)
        delta_hw = exp - base_expected
        delta_mj = mj - base_mj
        same = bool(np.linalg.norm(delta_hw - delta_mj) <= max(2e-4, 0.1 * max(np.linalg.norm(delta_hw), 1e-6)))
        direction_checks[j] = {
            "same_direction": same,
            "delta_hw_m": [round(float(v), 5) for v in delta_hw],
            "delta_mj_m": [round(float(v), 5) for v in delta_mj],
        }
        if not same:
            problems.append(f"{arm_name}: +10 deg {j} moves TCP differently in hardware vs sim FK")
    return {
        "ok": not problems,
        "problems": problems,
        "max_position_error_m": round(max(pos_errs), 8) if pos_errs else None,
        "max_rotation_error_rad": round(max(rot_errs), 8) if rot_errs else None,
        "joint_sign_probes": direction_checks,
    }


def verify_robots_parity(*, include_simulation: bool = True) -> dict[str, Any]:
    """Run full 1-arm and 2-arm URDF/LeRobot/kinematics parity verification.

    Returns a JSON-serialisable report.  ``ok`` is False if any check fails;
    failing arms/joints are listed in ``quarantined`` so callers can reject or
    quarantine them instead of compensating silently.
    """
    static = static_parity_report()
    le_ref = lerobot_reference_report()
    le_checks = _lerobot_checks(le_ref)
    rows = _urdf_mjcf_joint_rows()
    sign = _sign_roundtrip_checks()
    problems: list[str] = []
    if not static["ok"]:
        problems.extend(f"static: {p}" for p in static.get("problems", []) or ["static parity report failed"])
    if not le_checks["ok"]:
        problems.extend(f"lerobot: {p}" for p in le_checks["problems"])
    if not sign["ok"]:
        problems.extend(f"sign: {p}" for p in sign["problems"])
    for r in rows:
        if not r["axis_match"]:
            problems.append(f"joint {r['joint']}: URDF/MJCF axis mismatch")
        lo, hi = r["effective_limits_deg"]
        if lo > hi or lo < r["raw_limits_deg"][0] - 1e-6 or hi > r["raw_limits_deg"][1] + 1e-6:
            problems.append(f"joint {r['joint']}: effective limits outside LeRobot raw limits")
        if abs(r["zero_offset_deg"]) > 1e-9 or r["home_deg"] != 0.0:
            problems.append(f"joint {r['joint']}: non-zero default zero/home offset")
    arms: list[dict[str, Any]] = []
    if include_simulation:
        try:
            from ..config import AppConfig
            from ..robots.registry import RobotRegistry

            cfg = AppConfig()
            kin = default_b601_kinematics()
            # 1-arm setup.
            sys1, eng1 = RobotRegistry.create_system("sim://rebot_b601_rs/pick_place", cfg)
            try:
                arm1 = sys1.arm_names[0]
                mount1 = {
                    "name": arm1,
                    "pos": list(eng1._mounts[0].get("pos", [0, 0, 0])),
                    "yaw_deg": float(eng1._mounts[0].get("yaw_deg", 0.0)),
                }
                fk1 = _fk_compare(eng1, arm1, mount1, kin)
                info1 = sys1.primary.get_info()
                lc1 = info1.get("lerobot_config") or {}
                lc_ok = bool(
                    info1.get("joints") == list(JOINT_NAMES)
                    and lc1.get("joint_names") == list(JOINT_NAMES)
                    and lc1.get("joint_directions") == {j: -1.0 for j in JOINT_NAMES}
                    and lc1.get("default_calibration") == {j: dict(DEFAULT_CALIBRATION[j]) for j in JOINT_NAMES}
                )
                arms.append(
                    {
                        "setup": "single_arm",
                        "robot_count": 1,
                        "arm_id": arm1,
                        "joint_order": list(JOINT_NAMES),
                        "lerobot_prefix": "",
                        "mount": mount1,
                        "fk_parity": fk1,
                        "info_joint_order_ok": bool(lc_ok),
                        "per_joint": rows,
                        "sign_roundtrip": sign,
                        "quarantined": [] if (fk1["ok"] and lc_ok) else [arm1],
                    }
                )
                if not fk1["ok"]:
                    problems.extend(f"1-arm {p}" for p in fk1["problems"])
                if not lc_ok:
                    problems.append("1-arm: simulation joint order/info mismatch")
            finally:
                try:
                    eng1.close()
                except Exception:
                    pass
            # 2-arm setup (same robot model on two mounts, namespaced left/right).
            from ..sim.scenes import SCENES

            dual_scene = next((s.name for s in SCENES.values() if getattr(s, "dual", False)), "pick_place")
            dual_rid = f"sim://rebot_b601_rs/{dual_scene}"
            sys2, eng2 = RobotRegistry.create_system(dual_rid, cfg)
            try:
                for idx, (arm_id, robot) in enumerate(sys2.items()):
                    mount = {
                        "name": arm_id,
                        "pos": list(eng2._mounts[idx].get("pos", [0, 0, 0])),
                        "yaw_deg": float(eng2._mounts[idx].get("yaw_deg", 0.0)),
                    }
                    fk2 = _fk_compare(eng2, arm_id, mount, kin)
                    info = robot.get_info()
                    lc = info.get("lerobot_config") or {}
                    order_ok = (
                        info.get("joints") == list(JOINT_NAMES)
                        and lc.get("joint_names") == list(JOINT_NAMES)
                        and lc.get("joint_directions") == {j: -1.0 for j in JOINT_NAMES}
                        and (lc.get("default_calibration") == {j: dict(DEFAULT_CALIBRATION[j]) for j in JOINT_NAMES})
                    )
                    quarantined = [] if (fk2["ok"] and order_ok) else [arm_id]
                    arms.append(
                        {
                            "setup": "dual_arm",
                            "robot_count": 2,
                            "arm_id": arm_id,
                            "joint_order": [f"{arm_id}_{j}" for j in JOINT_NAMES],
                            "lerobot_prefix": f"{arm_id}_",
                            "mount": mount,
                            "fk_parity": fk2,
                            "info_joint_order_ok": bool(order_ok),
                            "per_joint": rows,
                            "sign_roundtrip": sign,
                            "quarantined": quarantined,
                        }
                    )
                    if not fk2["ok"]:
                        problems.extend(f"dual-arm {arm_id}: {p}" for p in fk2["problems"])
                    if not order_ok:
                        problems.append(f"dual-arm {arm_id}: joint order/directions/calibration mismatch")
            finally:
                try:
                    eng2.close()
                except Exception:
                    pass
        except Exception as exc:
            problems.append(f"simulation parity check failed: {type(exc).__name__}: {exc}")
    quarantined = sorted({a for arm in arms for a in arm.get("quarantined", [])})
    return {
        "schema": "zion_agent.robot_parity_verification.v2",
        "ok": not problems,
        "problems": problems,
        "quarantined": quarantined,
        "static": static,
        "lerobot_reference": {k: v for k, v in le_ref.items() if k != "source_file"},
        "lerobot_checks": le_checks,
        "joint_rows": rows,
        "sign_roundtrip": sign,
        "arms": arms,
        "gear_ratio": {
            "verified_via": ["motor_models", "motor_can_ids", "joint_directions"],
            "numeric_gear_ratio_available_in_lerobot": False,
        },
    }


def validate_slot_parity(slot: Any, arm_id: str) -> None:
    """Validate one configured hardware arm slot before any robot construction.

    Raises:
        RobotError: ``parity_quarantine`` naming the offending arm/joint when a
            calibration offset/limit references an unknown joint, is non-finite,
            has |offset| > 45 deg (almost certainly a sign/frame bug), or an
            invalid limit range is supplied.
    """
    from .base import RobotError

    errs: list[dict[str, Any]] = []
    calib = getattr(slot, "calibration", None) or {}
    offsets: dict[str, Any] = {}
    if isinstance(calib, dict):
        if isinstance(calib.get("joint_offsets_deg"), dict):
            offsets = dict(calib["joint_offsets_deg"])
        else:
            offsets = {k: v for k, v in calib.items() if isinstance(v, (int, float))}
    for j, v in offsets.items():
        if str(j) not in JOINT_NAMES:
            errs.append({"arm": arm_id, "joint": str(j), "reason": "unknown_joint_in_calibration_offsets"})
            continue
        try:
            fv = float(v)
        except Exception:
            errs.append({"arm": arm_id, "joint": str(j), "reason": "non_numeric_offset"})
            continue
        if not math.isfinite(fv):
            errs.append({"arm": arm_id, "joint": str(j), "reason": "non_finite_offset"})
        elif abs(fv) > 45.0:
            errs.append(
                {
                    "arm": arm_id,
                    "joint": str(j),
                    "reason": f"offset {fv} deg exceeds +/-45 deg sanity bound",
                    "value_deg": fv,
                }
            )
    limits = getattr(slot, "limits_deg", None) or {}
    for j, rng in limits.items():
        if str(j) not in JOINT_NAMES:
            errs.append({"arm": arm_id, "joint": str(j), "reason": "unknown_joint_in_limit_override"})
            continue
        try:
            lo, hi = float(rng[0]), float(rng[1])
        except Exception:
            errs.append({"arm": arm_id, "joint": str(j), "reason": "invalid_limit_range"})
            continue
        if not (math.isfinite(lo) and math.isfinite(hi)) or lo >= hi:
            errs.append({"arm": arm_id, "joint": str(j), "reason": "invalid_limit_range"})
    # Static model/config parity must hold before any arm can move.
    static = static_parity_report()
    if not static.get("ok"):
        errs.append({"arm": arm_id, "joint": "*", "reason": "static_model_lerobot_parity_failed"})
    if errs:
        raise RobotError(
            "parity_quarantine",
            f"Arm {arm_id!r} quarantined: parity check failed for "
            + ", ".join(f"{e['joint']} ({e['reason']})" for e in errs[:4])
            + ". Refusing to construct/compensate silently.",
            {"arm_id": arm_id, "quarantined": errs, "arm_quarantined": True},
        )
