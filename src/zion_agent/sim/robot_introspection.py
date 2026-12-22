"""Robot-agnostic MJCF introspection for MuJoCo Menagerie models.

Instead of hard-coding joint names, DOF, gripper layout or TCP frames per
robot, this module compiles the standalone robot MJCF with MuJoCo and derives a
:class:`IntrospectedRobot` record from the actual kinematic tree, actuators,
tendons/equalities and geometry:

* actuated arm joints in kinematic order from the base to the end effector,
* actuator control type (position servo vs torque vs velocity) and ctrl mapping,
* gripper joints/actuators, coupled fingers, calibrated closed/open states and
  jaw travel, detected from names, tendons, equality constraints and geometry,
* a standardized TCP frame attached to the end-effector body with **+X = approach**
  and **+Y = finger opening axis** (so the harness orientation convention works
  unchanged across robots),
* wrist camera discovery or a deterministic synthesized wrist camera,
* home/ready poses, deterministic multi-start IK seeds, joint limits and an
  estimated reach envelope.

Only the standalone robot model is compiled here (no scene); the result is
cached in memory per XML path + mtime so repeated engine creation is cheap.
"""

from __future__ import annotations

import math
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..mathutil import mat_to_quat, quat_to_mat
from .compose import c_numeric_locale

try:  # MuJoCo is optional at import time (``zion_agent[sim]``)
    import mujoco
except Exception as exc:  # pragma: no cover
    mujoco = None  # type: ignore[assignment]
    _MUJOCO_IMPORT_ERROR = exc
else:
    _MUJOCO_IMPORT_ERROR = None

_GRIPPER_NAME_RE = re.compile(r"(gripper|jaw|finger|thumb|claw|pinch)", re.IGNORECASE)
_FINGER_BODY_RE = re.compile(r"(finger|jaw|thumb|claw)", re.IGNORECASE)
_WRIST_CAM_RE = re.compile(r"(wrist|hand|gripper|ee|camera)", re.IGNORECASE)
_SITE_PRIORITY = (
    "tcp",
    "gripperframe",
    "pinch_site",
    "attachment_site",
    "link_tcp",
    "grasp_site",
    "tcp_site",
    "gripper",
    "end",
    "end_effector",
    "ee_site",
)

# MuJoCo transmission types (values are stable across 3.x/4.x).
_TRN_JOINT = 0
_TRN_TENDON = 3


@dataclass
class IntrospectedRobot:
    """Derived static description of one standalone robot MJCF."""

    model_id: str
    xml_path: str
    arm_joints: tuple[str, ...]
    joint_map: dict[str, str]
    actuator_map: dict[str, str]
    actuator_types: dict[str, str]
    actuator_ctrl_scale: dict[str, float]
    actuator_ctrl_offset: dict[str, float]
    joint_limits_deg: dict[str, tuple[float, float]]
    gripper_name: str | None = None
    gripper_mjcf_joint: str = ""
    gripper_joints: tuple[str, ...] = ()
    gripper_actuators: tuple[str, ...] = ()
    gripper_type: str = "none"
    gripper_closed_ctrl: dict[str, float] = field(default_factory=dict)
    gripper_open_ctrl: dict[str, float] = field(default_factory=dict)
    gripper_closed_q: float = 0.0
    gripper_open_q: float = 0.0
    gripper_metric_closed: float = 0.0
    gripper_metric_open: float = 0.0
    gripper_travel_m: float = 0.05
    gripper_raw_deg_max: float = 100.0
    finger_bodies: tuple[str, ...] = ()
    robot_bodies: tuple[str, ...] = ()
    base_body: str = ""
    root_body: str = ""
    ee_base_body: str = ""
    tcp_site: str = "tcp"
    tcp_site_existing: bool = False
    tcp_body: str = ""
    tcp_local_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    tcp_local_quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    tcp_approach_local: tuple[float, float, float] = (1.0, 0.0, 0.0)
    tcp_finger_axis_local: tuple[float, float, float] = (0.0, 1.0, 0.0)
    home_pose_deg: dict[str, float] = field(default_factory=dict)
    ready_pose_deg: dict[str, float] = field(default_factory=dict)
    ik_seeds_deg: tuple[tuple[float, ...], ...] = ()
    kp_arm: tuple[float, ...] = ()
    kd_arm: tuple[float, ...] = ()
    kp_gripper: float = 2500.0
    kd_gripper: float = 20.0
    workspace: dict[str, Any] = field(default_factory=dict)
    reach_m: float = 0.0
    cameras: tuple[dict[str, Any], ...] = ()
    wrist_camera_name: str = ""
    wrist_camera_body: str = ""
    wrist_camera_local_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    wrist_camera_local_quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    wrist_camera_fovy: float = 60.0
    synthesize_wrist_camera: bool = True
    home_keyframe: str = ""
    keyframe_home_qpos: tuple[float, ...] = ()
    home_qpos_by_joint: dict[str, float] = field(default_factory=dict)
    actuator_order: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    diagnostics: dict[str, Any] = field(default_factory=dict)


_CACHE: dict[tuple[str, float], IntrospectedRobot] = {}
_CACHE_LOCK = threading.RLock()


def _name(model: Any, obj: Any, idx: int) -> str:
    return mujoco.mj_id2name(model, obj, int(idx)) or ""


def _body_names_geoms(model: Any, body_id: int) -> list[int]:
    return [int(g) for g in range(int(model.ngeom)) if int(model.geom_bodyid[g]) == int(body_id)]


def _geom_centroid(model: Any, data: Any, geom_ids: list[int]) -> np.ndarray | None:
    if not geom_ids:
        return None
    pts = []
    for g in geom_ids:
        bid = int(model.geom_bodyid[g])
        R = np.asarray(data.xmat[bid], dtype=float).reshape(3, 3)
        p = np.asarray(data.xpos[bid], dtype=float) + R @ np.asarray(model.geom_pos[g], dtype=float)
        pts.append(p)
    return np.mean(np.asarray(pts, dtype=float), axis=0)


def _finger_metric(model: Any, data: Any, finger_bodies: list[str], ee_body: str) -> float:
    """Distance (m) between the two finger groups' geom centroids at current kinematics."""
    by_name = {model.body(i).name: i for i in range(int(model.nbody))}
    groups: list[list[int]] = []
    for bname in finger_bodies:
        bid = by_name.get(bname)
        if bid is not None:
            groups.append(_body_names_geoms(model, bid))
    if len(groups) >= 2:
        c1 = _geom_centroid(model, data, groups[0])
        c2 = _geom_centroid(model, data, groups[1])
        if c1 is not None and c2 is not None:
            return float(np.linalg.norm(c1 - c2))
    elif len(groups) == 1:
        c1 = _geom_centroid(model, data, groups[0])
        bid = by_name.get(ee_body)
        if bid is not None and c1 is not None:
            c2 = _geom_centroid(model, data, _body_names_geoms(model, bid))
            if c2 is not None:
                return float(np.linalg.norm(c1 - c2))
    return 0.0


def _actuator_ctrl_bounds(model: Any, aid: int, joint_id: int | None = None) -> tuple[float, float]:
    if bool(model.actuator_ctrllimited[aid]):
        lo, hi = float(model.actuator_ctrlrange[aid][0]), float(model.actuator_ctrlrange[aid][1])
        if hi > lo:
            return lo, hi
    if joint_id is not None and bool(model.jnt_limited[joint_id]):
        return float(model.jnt_range[joint_id][0]), float(model.jnt_range[joint_id][1])
    # Position-servo general actuators without an explicit ctrlrange: use joint limits if available.
    if joint_id is not None:
        return -math.pi, math.pi
    return -1.0, 1.0


def _classify_actuator(model: Any, aid: int) -> tuple[str, float, float]:
    """Return ``(control_type, ctrl_scale, ctrl_offset)`` for a joint actuator.

    For position-servo actuators ``ctrl = offset + scale * q_target``.  For
    torque actuators the engine uses its own PD controller (scale/offset unused).
    """
    dyn = int(model.actuator_dyntype[aid])
    gain_type = int(model.actuator_gaintype[aid])
    bias_type = int(model.actuator_biastype[aid])
    gain0 = float(model.actuator_gainprm[aid][0])
    bias0 = float(model.actuator_biasprm[aid][0])
    bias1 = float(model.actuator_biasprm[aid][1])
    bias2 = float(model.actuator_biasprm[aid][2])
    if dyn == 0 and gain_type == 0 and bias_type == 1 and abs(gain0) > 1e-9 and bias1 < 0:
        # f = gain0 * ctrl + bias0 + bias1*q + bias2*qd  -> equilibrium ctrl = (-bias0 - bias1*q)/gain0
        return "position", float(-bias1 / gain0), float(-bias0 / gain0)
    if dyn == 0 and gain_type == 0 and bias_type == 0 and abs(gain0) > 1e-9 and abs(bias1) < 1e-12:
        return "torque", 1.0, 0.0
    if bias_type == 1 and abs(bias2) > 1e-9 and abs(bias1) < 1e-9:
        return "velocity", 1.0, 0.0
    if dyn == 0 and gain_type == 0 and abs(bias1) > 1e-9:
        return "position", float(-bias1 / max(abs(gain0), 1e-9)), float(-bias0 / max(abs(gain0), 1e-9))
    return "torque", 1.0, 0.0


def introspect_robot(xml_path: str | Path, *, model_id: str = "") -> IntrospectedRobot:
    """Compile a standalone robot MJCF and derive its generic robot description.

    Args:
        xml_path: Path to the robot entry MJCF (includes resolved by MuJoCo).
        model_id: Optional registry id stored in the result.

    Returns:
        :class:`IntrospectedRobot` (cached per path/mtime).

    Raises:
        RuntimeError: when MuJoCo is missing or the model cannot be compiled.
    """
    if mujoco is None:  # pragma: no cover
        raise RuntimeError(f"MuJoCo is required for robot introspection: {_MUJOCO_IMPORT_ERROR}")
    path = Path(xml_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Robot MJCF not found: {path}")
    mtime = path.stat().st_mtime
    key = (str(path), mtime)
    with _CACHE_LOCK:
        if key in _CACHE:
            cached = _CACHE[key]
            if model_id and not cached.model_id:
                cached.model_id = model_id
            return cached
    try:
        with c_numeric_locale():
            model = mujoco.MjModel.from_xml_path(str(path))
    except Exception as exc:
        raise RuntimeError(f"Failed to compile robot MJCF {path}: {exc}") from exc
    mujoco.MjData(model)

    # ---- names & tree -------------------------------------------------- #
    body_names = [model.body(i).name or f"body_{i}" for i in range(int(model.nbody))]
    joint_names = [_name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or f"joint_{j}" for j in range(int(model.njnt))]
    act_names: list[str] = []
    for a in range(int(model.nu)):
        nm = _name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a)
        if not nm:
            nm = f"__act_{a}"
        act_names.append(nm)

    # Actuator -> joint/tendon mapping.
    act_joint: dict[int, int] = {}
    act_tendon: dict[int, int] = {}
    joint_act: dict[int, int] = {}
    for a in range(int(model.nu)):
        trn = int(model.actuator_trntype[a])
        tid = int(model.actuator_trnid[a][0])
        if trn == _TRN_JOINT:
            act_joint[a] = tid
            joint_act.setdefault(tid, a)
        elif trn == _TRN_TENDON:
            act_tendon[a] = tid

    # Equality-coupled joints (parallel grippers / linkage couplings).
    eq_joints: set[int] = set()
    for e in range(int(model.neq)):
        if int(model.eq_type[e]) == int(mujoco.mjtEq.mjEQ_JOINT):
            for attr in ("eq_obj1id", "eq_obj2id"):
                try:
                    jid = int(getattr(model, attr)[e])
                    if 0 <= jid < int(model.njnt):
                        eq_joints.add(jid)
                except Exception:
                    pass

    def is_gripper_joint(jid: int) -> bool:
        jn = joint_names[jid]
        if _GRIPPER_NAME_RE.search(jn):
            return True
        a = joint_act.get(jid)
        if a is not None and _GRIPPER_NAME_RE.search(act_names[a]):
            return True
        # Joints coupled by an equality to a gripper-named joint are gripper joints.
        if jid in eq_joints:
            for e in range(int(model.neq)):
                if int(model.eq_type[e]) == int(mujoco.mjtEq.mjEQ_JOINT):
                    j1 = int(model.eq_obj1id[e])
                    j2 = int(model.eq_obj2id[e])
                    if jid in (j1, j2):
                        other = j2 if jid == j1 else j1
                        if _GRIPPER_NAME_RE.search(joint_names[other]):
                            return True
                        a2 = joint_act.get(other)
                        if a2 is not None and _GRIPPER_NAME_RE.search(act_names[a2]):
                            return True
        # Slide joints on a distal branch with very small travel are usually fingers.
        if int(model.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_SLIDE) and bool(model.jnt_limited[jid]):
            span = abs(float(model.jnt_range[jid][1]) - float(model.jnt_range[jid][0]))
            if 0.0 < span <= 0.12 and jid in eq_joints:
                return True
        return False

    actuated_joints = [
        j
        for j in range(int(model.njnt))
        if int(model.jnt_type[j]) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
        and (j in joint_act or any(t == j for t in act_joint.values()))
    ]
    gripper_joint_ids = sorted({j for j in range(int(model.njnt)) if is_gripper_joint(j)})
    # Tendon actuators (e.g. Panda gripper) are gripper actuators even without a joint transmission.
    gripper_act_ids: list[int] = []
    for a in range(int(model.nu)):
        if a in act_joint:
            if is_gripper_joint(act_joint[a]):
                gripper_act_ids.append(a)
        elif a in act_tendon:
            if _GRIPPER_NAME_RE.search(act_names[a]):
                gripper_act_ids.append(a)
            else:
                # Tendon actuator that drives gripper-named joints.
                tj = _tendon_joints(model, act_tendon[a], joint_names)
                if any(j in gripper_joint_ids for j in tj):
                    gripper_act_ids.append(a)
        elif _GRIPPER_NAME_RE.search(act_names[a]):
            gripper_act_ids.append(a)
    gripper_act_ids = sorted(set(gripper_act_ids))
    # If a gripper actuator drives a joint not yet in gripper_joint_ids, add it.
    for a in gripper_act_ids:
        if a in act_joint:
            j = act_joint[a]
            if j not in gripper_joint_ids and int(model.jnt_type[j]) in (
                int(mujoco.mjtJoint.mjJNT_HINGE),
                int(mujoco.mjtJoint.mjJNT_SLIDE),
            ):
                gripper_joint_ids.append(j)
    # Equality partners of detected gripper joints.
    if gripper_joint_ids:
        for e in range(int(model.neq)):
            if int(model.eq_type[e]) == int(mujoco.mjtEq.mjEQ_JOINT):
                j1, j2 = int(model.eq_obj1id[e]), int(model.eq_obj2id[e])
                if j1 in gripper_joint_ids or j2 in gripper_joint_ids:
                    for j in (j1, j2):
                        if j not in gripper_joint_ids:
                            gripper_joint_ids.append(j)
        gripper_joint_ids = sorted(set(gripper_joint_ids))
    gripper_joint_set = set(gripper_joint_ids)
    arm_joint_ids_all = [j for j in actuated_joints if j not in gripper_joint_set]

    # ---- choose the primary kinematic chain ---------------------------- #
    body_children: dict[int, list[int]] = {}
    for b in range(1, int(model.nbody)):
        body_children.setdefault(int(model.body_parentid[b]), []).append(b)
    body_joints: dict[int, list[int]] = {}
    for j in range(int(model.njnt)):
        body_joints.setdefault(int(model.jnt_bodyid[j]), []).append(j)
    roots = [b for b in range(1, int(model.nbody)) if int(model.body_parentid[b]) == 0]

    # Root body = ancestor of the arm joints; prefer the root with the most arm joints in its subtree.
    def subtree_arm_joints(root: int) -> list[int]:
        out: list[int] = []
        stack = [root]
        while stack:
            b = stack.pop()
            out.extend(j for j in body_joints.get(b, []) if j in arm_joint_ids_all)
            stack.extend(body_children.get(b, []))
        return out

    root_body_id = max(roots, key=lambda r: (len(subtree_arm_joints(r)), -r)) if roots else 1
    # Enumerate root-to-leaf paths; pick the longest path of arm joints.
    best_path: list[int] = []
    best_body_path: list[int] = []

    def walk(b: int, jpath: list[int], bpath: list[int]) -> None:
        nonlocal best_path, best_body_path
        cur = list(jpath)
        cur.extend(j for j in body_joints.get(b, []) if j in arm_joint_ids_all)
        cb = list(bpath) + [b]
        if len(cur) > len(best_path):
            best_path, best_body_path = cur, cb
        for ch in body_children.get(b, []):
            walk(ch, cur, cb)

    walk(root_body_id, [], [])
    if not best_path:
        raise RuntimeError(f"No actuated arm joints found in robot model {path.name!r}")
    arm_joint_ids = best_path
    arm_joints = tuple(joint_names[j] for j in arm_joint_ids)
    arm_body_end = int(model.jnt_bodyid[arm_joint_ids[-1]])
    # Descend through fixed-joint bodies until a gripper joint / branching point.
    ee_base_id = arm_body_end
    while True:
        kids = body_children.get(ee_base_id, [])
        # If any child has a joint (arm or gripper), stop here.
        if any(body_joints.get(k) for k in kids):
            break
        if len(kids) == 1:
            ee_base_id = kids[0]
            continue
        break
    ee_base_body = body_names[ee_base_id]

    # ---- joint limits --------------------------------------------------- #
    def joint_limits_deg(jid: int) -> tuple[float, float]:
        if bool(model.jnt_limited[jid]):
            lo = float(model.jnt_range[jid][0])
            hi = float(model.jnt_range[jid][1])
            if hi > lo:
                return (math.degrees(lo), math.degrees(hi))
        # Continuous/unlimited joint: use a safe +/-180 deg envelope.
        return (-180.0, 180.0)

    arm_limits_deg = {joint_names[j]: joint_limits_deg(j) for j in arm_joint_ids}

    # ---- actuators for arm joints --------------------------------------- #
    actuator_map: dict[str, str] = {}
    actuator_types: dict[str, str] = {}
    ctrl_scale: dict[str, float] = {}
    ctrl_offset: dict[str, float] = {}
    for jid in arm_joint_ids:
        jn = joint_names[jid]
        aid = joint_act.get(jid)
        if aid is None:
            # Search all actuators mapping to this joint.
            aid = next((a for a, t in act_joint.items() if t == jid), None)
        if aid is None:
            raise RuntimeError(f"Actuated arm joint {jn!r} has no joint actuator in {path.name}")
        ctype, scale, offset = _classify_actuator(model, aid)
        actuator_map[jn] = act_names[aid]
        actuator_types[jn] = ctype
        ctrl_scale[jn] = scale
        ctrl_offset[jn] = offset

    # ---- gripper -------------------------------------------------------- #
    gripper_name: str | None = None
    gripper_mjcf_joint = ""
    gripper_joints: tuple[str, ...] = ()
    gripper_actuators: tuple[str, ...] = ()
    gripper_type = "none"
    gripper_closed_ctrl: dict[str, float] = {}
    gripper_open_ctrl: dict[str, float] = {}
    gripper_closed_q = 0.0
    gripper_open_q = 0.0
    gripper_metric_closed = 0.0
    gripper_metric_open = 0.0
    gripper_travel_m = 0.05
    finger_bodies: tuple[str, ...] = ()
    if gripper_act_ids:
        gripper_name = "gripper"
        gripper_joints = tuple(joint_names[j] for j in gripper_joint_ids)
        gripper_actuators = tuple(act_names[a] for a in gripper_act_ids)
        # Driver joint: prefer a joint literally named gripper/jaw/finger, else first gripper joint.
        if gripper_joint_ids:

            def _jscore(jid: int) -> tuple[int, int]:
                nm = joint_names[jid].lower()
                exact = 0 if nm in ("gripper", "jaw", "finger") else (1 if _GRIPPER_NAME_RE.search(nm) else 2)
                return (exact, jid)

            driver_jid = sorted(gripper_joint_ids, key=_jscore)[0]
            gripper_mjcf_joint = joint_names[driver_jid]
        else:
            driver_jid = None
            gripper_mjcf_joint = gripper_joints[0] if gripper_joints else ""
        # Map canonical "gripper" to driver joint/actuator in the spec.
        if gripper_mjcf_joint:
            pass
        else:
            pass
        # Finger bodies: bodies carrying gripper joints plus their descendants.
        fb_ids: list[int] = []
        for jid in gripper_joint_ids:
            b = int(model.jnt_bodyid[jid])
            stack = [b]
            while stack:
                cur = stack.pop()
                if cur not in fb_ids:
                    fb_ids.append(cur)
                stack.extend(body_children.get(cur, []))
        # Bodies whose names look like fingers/jaws even if the joint is on a parent.
        for b in range(1, int(model.nbody)):
            nm = body_names[b]
            if _FINGER_BODY_RE.search(nm) and b not in fb_ids and b != ee_base_id:
                fb_ids.append(b)
        fb_names = [body_names[b] for b in fb_ids]
        if len(fb_names) >= 2:
            # Prefer distinct bodies that are not ancestors of each other; keep first two.
            finger_bodies = tuple(fb_names[:2])
            gripper_type = "parallel_jaw"
        elif len(fb_names) == 1:
            finger_bodies = (fb_names[0], ee_base_body)
            gripper_type = "parallel_jaw"
        else:
            finger_bodies = (ee_base_body, ee_base_body)
            gripper_type = "unknown"
        # Calibrate closed/open endpoints by short physics simulation on a fresh data object.
        cal_data = mujoco.MjData(model)
        home_qpos = _initial_qpos(model, arm_joint_ids, gripper_joint_ids)
        # Home ctrl for arm actuators.
        arm_ctrl_home = {}
        for jid in arm_joint_ids:
            aid = joint_act.get(jid)
            if aid is None:
                continue
            ctype, scale, offset = _classify_actuator(model, aid)
            q = float(home_qpos[model.jnt_qposadr[jid]])
            if ctype == "position":
                arm_ctrl_home[aid] = offset + scale * q
            else:
                arm_ctrl_home[aid] = 0.0
        bounds = {a: _actuator_ctrl_bounds(model, a, act_joint.get(a)) for a in gripper_act_ids}

        def _run_endpoint(endpoint: str) -> tuple[float, float, float]:
            mujoco.mj_resetData(model, cal_data)
            cal_data.qpos[:] = home_qpos
            cal_data.qvel[:] = 0.0
            cal_data.ctrl[:] = 0.0
            for a, v in arm_ctrl_home.items():
                cal_data.ctrl[a] = v
            for a in gripper_act_ids:
                lo, hi = bounds[a]
                cal_data.ctrl[a] = hi if endpoint == "hi" else lo
            steps = max(80, min(500, int(round(0.5 / max(float(model.opt.timestep), 1e-4)))))
            for _ in range(steps):
                mujoco.mj_step(model, cal_data)
            mujoco.mj_forward(model, cal_data)
            metric = _finger_metric(model, cal_data, list(finger_bodies), ee_base_body)
            q = float(cal_data.qpos[model.jnt_qposadr[driver_jid]]) if driver_jid is not None else 0.0
            # Separation along the standardized finger axis will be refined after TCP frame;
            # centroid distance is monotonic for parallel jaws.
            return metric, q, float(cal_data.ctrl[gripper_act_ids[0]])

        metric_lo, q_lo, _ = _run_endpoint("lo")
        metric_hi, q_hi, _ = _run_endpoint("hi")
        if metric_hi >= metric_lo:
            open_ep, closed_ep = "hi", "lo"
            gripper_metric_open, gripper_metric_closed = metric_hi, metric_lo
            gripper_open_q, gripper_closed_q = q_hi, q_lo
        else:
            open_ep, closed_ep = "lo", "hi"
            gripper_metric_open, gripper_metric_closed = metric_lo, metric_hi
            gripper_open_q, gripper_closed_q = q_lo, q_hi
        for a in gripper_act_ids:
            lo, hi = bounds[a]
            gripper_open_ctrl[act_names[a]] = hi if open_ep == "hi" else lo
            gripper_closed_ctrl[act_names[a]] = lo if closed_ep == "lo" else hi
        gripper_travel_m = max(0.005, float(gripper_metric_open - gripper_metric_closed))
        # Actuator type/control mapping for gripper actuators.
        for a in gripper_act_ids:
            ctype, scale, offset = _classify_actuator(model, a)
            actuator_types["gripper"] = ctype if len(gripper_act_ids) == 1 else actuator_types.get("gripper", ctype)
            if len(gripper_act_ids) == 1:
                actuator_map["gripper"] = act_names[a]
                ctrl_scale["gripper"] = scale
                ctrl_offset["gripper"] = offset
        if len(gripper_act_ids) > 1:
            # Multi-actuator gripper: expose first actuator in actuator_map for compatibility;
            # engine drives all actuators in spec.gripper_actuators.
            actuator_map["gripper"] = act_names[gripper_act_ids[0]]
            ctype, scale, offset = _classify_actuator(model, gripper_act_ids[0])
            actuator_types["gripper"] = ctype
            ctrl_scale["gripper"] = scale
            ctrl_offset["gripper"] = offset

    # ---- joint map ------------------------------------------------------ #
    joint_map: dict[str, str] = {jn: jn for jn in arm_joints}
    if gripper_name and gripper_mjcf_joint:
        joint_map["gripper"] = gripper_mjcf_joint

    # ---- TCP frame standardization ------------------------------------- #
    # Choose a representative open-ish pose (home keyframe or zeros) for geometry.
    home_key, home_qpos_full = _find_home_keyframe(model, path)
    rep_data = mujoco.MjData(model)
    if home_qpos_full is not None:
        rep_data.qpos[:] = home_qpos_full
    mujoco.mj_forward(model, rep_data)
    tcp_info = _compute_tcp_frame(
        model,
        rep_data,
        body_names,
        body_joints,
        body_children,
        ee_base_id,
        finger_bodies,
        gripper_joint_ids,
        joint_names,
    )

    # ---- cameras -------------------------------------------------------- #
    cameras: list[dict[str, Any]] = []
    wrist_cam_name = ""
    wrist_cam_body = ""
    wrist_cam_pos = (0.0, 0.0, 0.0)
    wrist_cam_quat = (1.0, 0.0, 0.0, 0.0)
    wrist_cam_fovy = 60.0
    for c in range(int(model.ncam)):
        cname = _name(model, mujoco.mjtObj.mjOBJ_CAMERA, c) or f"camera_{c}"
        cb = body_names[int(model.cam_bodyid[c])]
        rec = {
            "name": cname,
            "body": cb,
            "pos": [float(v) for v in model.cam_pos[c]],
            "quat": [float(v) for v in model.cam_quat[c]],
            "fovy": float(model.cam_fovy[c]),
        }
        cameras.append(rec)
        if not wrist_cam_name and _WRIST_CAM_RE.search(cname):
            wrist_cam_name = cname
            wrist_cam_body = cb
            wrist_cam_pos = tuple(float(v) for v in model.cam_pos[c])
            wrist_cam_quat = tuple(float(v) for v in model.cam_quat[c])
            wrist_cam_fovy = float(model.cam_fovy[c])
    if not wrist_cam_name and len(cameras) == 1:
        rec = cameras[0]
        wrist_cam_name = rec["name"]
        wrist_cam_body = rec["body"]
        wrist_cam_pos = tuple(rec["pos"])
        wrist_cam_quat = tuple(rec["quat"])
        wrist_cam_fovy = rec["fovy"]
    synthesize_wrist = not bool(wrist_cam_name)
    if synthesize_wrist:
        # Place a wrist camera behind/above the TCP looking along the approach axis.
        tcp_body_id = next((i for i in range(int(model.nbody)) if body_names[i] == tcp_info["body"]), ee_base_id)
        R_body = np.asarray(rep_data.xmat[tcp_body_id], dtype=float).reshape(3, 3)
        p_body = np.asarray(rep_data.xpos[tcp_body_id], dtype=float)
        R_tcp_local = quat_to_mat(np.asarray(tcp_info["quat"], dtype=float))
        R_tcp_world = R_body @ R_tcp_local
        approach = R_tcp_world[:, 0]
        up = R_tcp_world[:, 2]
        p_tcp_world = p_body + R_body @ np.asarray(tcp_info["pos"], dtype=float)
        cam_world = p_tcp_world - approach * 0.11 + up * 0.055
        # Camera looks along its -Z = approach; camera Y = up.
        z_axis = -approach / (np.linalg.norm(approach) or 1.0)
        y_axis = up - z_axis * float(np.dot(up, z_axis))
        ny = np.linalg.norm(y_axis)
        if ny < 1e-6:
            y_axis = np.array([0.0, 0.0, 1.0]) - z_axis * z_axis[2]
            ny = np.linalg.norm(y_axis)
            if ny < 1e-6:
                y_axis = np.array([1.0, 0.0, 0.0])
                ny = 1.0
        y_axis /= ny
        x_axis = np.cross(y_axis, z_axis)
        x_axis /= np.linalg.norm(x_axis) or 1.0
        R_cam_world = np.column_stack([x_axis, y_axis, z_axis])
        R_cam_local = R_body.T @ R_cam_world
        pos_local = R_body.T @ (cam_world - p_body)
        wrist_cam_body = tcp_info["body"]
        wrist_cam_pos = tuple(float(v) for v in pos_local)
        wrist_cam_quat = tuple(float(v) for v in mat_to_quat(R_cam_local))
        wrist_cam_fovy = 60.0

    # ---- home / ready / seeds / workspace ------------------------------ #
    home_pose_deg: dict[str, float] = {}
    for jid in arm_joint_ids:
        jn = joint_names[jid]
        if home_qpos_full is not None:
            v = math.degrees(float(home_qpos_full[model.jnt_qposadr[jid]]))
        else:
            v = 0.0
        lo, hi = arm_limits_deg[jn]
        home_pose_deg[jn] = float(min(max(v, lo), hi))
    if gripper_name:
        if home_qpos_full is not None and gripper_joint_ids:
            # Estimate opening fraction from the home keyframe gripper pose.
            frac = 0.0
            if abs(gripper_open_q - gripper_closed_q) > 1e-9:
                q = float(home_qpos_full[model.jnt_qposadr[driver_jid]])
                frac = (q - gripper_closed_q) / (gripper_open_q - gripper_closed_q)
            frac = min(1.0, max(0.0, frac))
            home_pose_deg[gripper_name] = frac * 100.0
        else:
            home_pose_deg[gripper_name] = 0.0
    ready_pose_deg = dict(home_pose_deg)
    # If a second keyframe exists (e.g. retract), prefer it as ready when valid.
    if int(model.nkey) > 1:
        for k in range(int(model.nkey)):
            kname = _name(model, mujoco.mjtObj.mjOBJ_KEY, k)
            if kname and kname.lower() in ("ready", "retract", "rest"):
                qk = model.key_qpos[k]
                rp = {}
                ok = True
                for jid in arm_joint_ids:
                    jn = joint_names[jid]
                    lo, hi = arm_limits_deg[jn]
                    v = math.degrees(float(qk[model.jnt_qposadr[jid]]))
                    if v < lo - 1e-3 or v > hi + 1e-3:
                        ok = False
                        break
                    rp[jn] = v
                if ok:
                    if gripper_name:
                        rp[gripper_name] = home_pose_deg.get(gripper_name, 0.0)
                    ready_pose_deg = rp
                    break
    seeds: list[tuple[float, ...]] = []

    def _seed_from(pose: dict[str, float]) -> tuple[float, ...]:
        return tuple(float(pose.get(j, 0.0)) for j in arm_joints)

    seeds.append(_seed_from(home_pose_deg))
    seeds.append(_seed_from(ready_pose_deg))
    seeds.append(tuple((arm_limits_deg[j][0] + arm_limits_deg[j][1]) / 2.0 for j in arm_joints))
    rng = np.random.RandomState(20240617)
    n_random = 12 if len(arm_joints) > 3 else 8
    for _ in range(n_random):
        seeds.append(tuple(float(rng.uniform(*arm_limits_deg[j])) for j in arm_joints))
    # De-duplicate identical seeds while preserving order.
    seen: set[tuple[float, ...]] = set()
    ik_seeds: list[tuple[float, ...]] = []
    for sd in seeds:
        key_sd = tuple(round(v, 4) for v in sd)
        if key_sd not in seen:
            seen.add(key_sd)
            ik_seeds.append(sd)

    # Reach envelope from sampled FK (evaluation/geometry estimate only).
    base_pos = np.asarray(rep_data.xpos[root_body_id], dtype=float)
    reach = 0.0
    pts: list[np.ndarray] = []
    if arm_joint_ids:
        for i in range(32):
            for jid in arm_joint_ids:
                jn = joint_names[jid]
                lo, hi = arm_limits_deg[jn]
                rep_data.qpos[model.jnt_qposadr[jid]] = math.radians(lo + (hi - lo) * float(rng.uniform()))
            mujoco.mj_kinematics(model, rep_data)
            p = np.asarray(rep_data.xpos[ee_base_id], dtype=float)
            # Add TCP offset estimate.
            R = np.asarray(rep_data.xmat[ee_base_id], dtype=float).reshape(3, 3)
            p = p + R @ np.asarray(tcp_info["pos"], dtype=float)
            pts.append(p)
            reach = max(reach, float(np.linalg.norm(p - base_pos)))
    if pts:
        arr = np.asarray(pts, dtype=float)
        workspace = {
            "bounds_m": [
                round(float(arr[:, 0].min()), 4),
                round(float(arr[:, 0].max()), 4),
                round(float(arr[:, 1].min()), 4),
                round(float(arr[:, 1].max()), 4),
                round(float(arr[:, 2].min()), 4),
                round(float(arr[:, 2].max()), 4),
            ],
            "reach_m": round(float(reach), 4),
            "table_z_m": 0.0,
            "estimated": True,
        }
    else:
        workspace = {"reach_m": 0.0, "estimated": True}

    # PD gains for torque actuators (only used when actuator type is torque).
    kp_arm: list[float] = []
    kd_arm: list[float] = []
    for jid in arm_joint_ids:
        jn = joint_names[jid]
        aid = joint_act.get(jid)
        if aid is not None and actuator_types.get(jn) == "torque":
            fr = float(model.actuator_forcerange[aid][1]) if bool(model.actuator_forcelimited[aid]) else 0.0
            kp = max(20.0, min(400.0, abs(fr) * 4.0 if fr > 0 else 100.0))
            kd = max(1.0, math.sqrt(kp) * 1.2)
        else:
            kp, kd = 100.0, 8.0
        kp_arm.append(float(kp))
        kd_arm.append(float(kd))

    robot_bodies = tuple(body_names[b] for b in range(1, int(model.nbody)))
    root_name = body_names[root_body_id]
    body_names[int(model.body_parentid[root_body_id])] if False else root_name
    # Base body = the root body itself (parent is world); some models put a fixed base link there.
    base_body = root_name

    out = IntrospectedRobot(
        model_id=model_id,
        xml_path=str(path),
        arm_joints=arm_joints,
        joint_map=joint_map,
        actuator_map=actuator_map,
        actuator_types=actuator_types,
        actuator_ctrl_scale=ctrl_scale,
        actuator_ctrl_offset=ctrl_offset,
        joint_limits_deg={**arm_limits_deg, **({gripper_name: (0.0, 100.0)} if gripper_name else {})},
        gripper_name=gripper_name,
        gripper_mjcf_joint=gripper_mjcf_joint,
        gripper_joints=gripper_joints,
        gripper_actuators=gripper_actuators,
        gripper_type=gripper_type,
        gripper_closed_ctrl=gripper_closed_ctrl,
        gripper_open_ctrl=gripper_open_ctrl,
        gripper_closed_q=float(gripper_closed_q),
        gripper_open_q=float(gripper_open_q),
        gripper_metric_closed=float(gripper_metric_closed),
        gripper_metric_open=float(gripper_metric_open),
        gripper_travel_m=float(gripper_travel_m),
        gripper_raw_deg_max=100.0,
        finger_bodies=finger_bodies,
        robot_bodies=robot_bodies,
        base_body=base_body,
        root_body=root_name,
        ee_base_body=ee_base_body,
        tcp_site="tcp",
        tcp_site_existing=bool(tcp_info["existing"]),
        tcp_body=tcp_info["body"],
        tcp_local_pos=tuple(float(v) for v in tcp_info["pos"]),
        tcp_local_quat=tuple(float(v) for v in tcp_info["quat"]),
        tcp_approach_local=tuple(float(v) for v in tcp_info["approach_local"]),
        tcp_finger_axis_local=tuple(float(v) for v in tcp_info["finger_axis_local"]),
        home_pose_deg=home_pose_deg,
        ready_pose_deg=ready_pose_deg,
        ik_seeds_deg=tuple(ik_seeds),
        kp_arm=tuple(kp_arm),
        kd_arm=tuple(kd_arm),
        workspace=workspace,
        reach_m=float(reach),
        cameras=tuple(cameras),
        wrist_camera_name=wrist_cam_name,
        wrist_camera_body=wrist_cam_body,
        wrist_camera_local_pos=tuple(float(v) for v in wrist_cam_pos),
        wrist_camera_local_quat=tuple(float(v) for v in wrist_cam_quat),
        wrist_camera_fovy=float(wrist_cam_fovy),
        synthesize_wrist_camera=bool(synthesize_wrist),
        home_keyframe=home_key,
        keyframe_home_qpos=tuple(float(v) for v in (home_qpos_full if home_qpos_full is not None else [])),
        home_qpos_by_joint={
            joint_names[j]: float(
                (home_qpos_full if home_qpos_full is not None else model.qpos0)[int(model.jnt_qposadr[j])]
            )
            for j in range(int(model.njnt))
            if int(model.jnt_type[j]) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
        },
        actuator_order=tuple(act_names),
        diagnostics={
            "n_arm": len(arm_joints),
            "n_actuators": int(model.nu),
            "gripper_actuators": list(gripper_actuators),
            "gripper_metrics": [gripper_metric_closed, gripper_metric_open],
            "tcp_existing_site": bool(tcp_info["existing"]),
            "n_cameras": int(model.ncam),
        },
    )
    with _CACHE_LOCK:
        _CACHE[key] = out
    return out


def _tendon_joints(model: Any, tendon_id: int, joint_names: list[str]) -> list[int]:
    """Best-effort mapping from a tendon to the joints it wraps."""
    out: list[int] = []
    try:
        adr = int(model.tendon_adr[tendon_id])
        num = int(model.tendon_num[tendon_id])
        for k in range(num):
            wid = int(model.wrap_objid[adr + k]) if hasattr(model, "wrap_objid") else -1
            if 0 <= wid < int(model.njnt):
                out.append(wid)
    except Exception:
        pass
    if not out:
        # Fallback: any joint named like finger/thumb/jaw is a likely tendon joint.
        for j in range(int(model.njnt)):
            if _GRIPPER_NAME_RE.search(joint_names[j]):
                out.append(j)
    return out


def _find_home_keyframe(model: Any, path: Path) -> tuple[str, np.ndarray | None]:
    for k in range(int(model.nkey)):
        nm = _name(model, mujoco.mjtObj.mjOBJ_KEY, k)
        if nm and nm.lower() in ("home", "default", "zero"):
            return nm, np.asarray(model.key_qpos[k], dtype=float).copy()
    if int(model.nkey) > 0:
        nm = _name(model, mujoco.mjtObj.mjOBJ_KEY, 0) or "key0"
        return nm, np.asarray(model.key_qpos[0], dtype=float).copy()
    return "", None


def _initial_qpos(model: Any, arm_joint_ids: list[int], gripper_joint_ids: list[int]) -> np.ndarray:
    qpos = np.asarray(model.qpos0, dtype=float).copy()
    for k in range(int(model.nkey)):
        nm = _name(model, mujoco.mjtObj.mjOBJ_KEY, k)
        if nm and nm.lower() in ("home", "default"):
            qpos = np.asarray(model.key_qpos[k], dtype=float).copy()
            break
    # Clamp limited joints into range.
    for j in range(int(model.njnt)):
        if bool(model.jnt_limited[j]):
            adr = int(model.jnt_qposadr[j])
            lo, hi = float(model.jnt_range[j][0]), float(model.jnt_range[j][1])
            qpos[adr] = min(max(float(qpos[adr]), lo), hi)
    return qpos


def _compute_tcp_frame(
    model: Any,
    data: Any,
    body_names: list[str],
    body_joints: dict[int, list[int]],
    body_children: dict[int, list[int]],
    ee_base_id: int,
    finger_bodies: tuple[str, ...],
    gripper_joint_ids: list[int],
    joint_names: list[str],
) -> dict[str, Any]:
    """Compute a standardized TCP frame (+X approach, +Y finger axis) on ``ee_base_id``."""
    p_base = np.asarray(data.xpos[ee_base_id], dtype=float)
    R_base = np.asarray(data.xmat[ee_base_id], dtype=float).reshape(3, 3)
    name_to_body = {body_names[i]: i for i in range(len(body_names))}
    # Existing site priority.
    chosen_site = None
    for s in range(int(model.nsite)):
        sname = _name(model, mujoco.mjtObj.mjOBJ_SITE, s)
        if sname in _SITE_PRIORITY:
            bid = int(model.site_bodyid[s])
            # Prefer a site on the end-effector subtree.
            if bid == ee_base_id or _is_descendant(model, bid, ee_base_id):
                chosen_site = (s, sname, bid)
                break
    existing_tcp_site = False
    if chosen_site is not None:
        s, sname, sbid = chosen_site
        existing_tcp_site = sname == "tcp"
        p_tcp_world = np.asarray(data.site_xpos[s], dtype=float)
        R_site_world = np.asarray(data.site_xmat[s], dtype=float).reshape(3, 3)
        # Use the site position; derive approach from geometry if the site has no
        # explicit orientation (we still standardize the frame axes).
        approach_world = p_tcp_world - p_base
    else:
        sbid = ee_base_id
        R_site_world = None
        # Fingers geometry gives the distal direction and grasp center.
        finger_centroids = []
        for bname in finger_bodies:
            bid = name_to_body.get(bname)
            if bid is None:
                continue
            c = _geom_centroid(model, data, _body_names_geoms(model, bid))
            if c is not None:
                finger_centroids.append(c)
        if finger_centroids:
            p_tcp_world = np.mean(np.asarray(finger_centroids, dtype=float), axis=0)
            approach_world = p_tcp_world - p_base
        else:
            # No site/fingers: use the distal body origin and parent->distal direction.
            p_tcp_world = p_base.copy()
            parent = int(model.body_parentid[ee_base_id])
            p_parent = np.asarray(data.xpos[parent], dtype=float) if parent > 0 else p_base - np.array([0.0, 0.0, 0.1])
            approach_world = p_base - p_parent
    if float(np.linalg.norm(approach_world)) < 1e-5:
        approach_world = R_base @ np.array([0.0, 0.0, 1.0])
    approach_world = np.asarray(approach_world, dtype=float)
    approach_world /= np.linalg.norm(approach_world) or 1.0
    # Finger open axis from finger body centroids (or moving jaw vs fixed base).
    finger_axis_world = None
    moving_ids = [name_to_body[b] for b in finger_bodies if b in name_to_body and name_to_body[b] != ee_base_id]
    if len(moving_ids) >= 2:
        c0 = _geom_centroid(model, data, _body_names_geoms(model, moving_ids[0]))
        c1 = _geom_centroid(model, data, _body_names_geoms(model, moving_ids[1]))
        if c0 is not None and c1 is not None:
            finger_axis_world = c1 - c0
    elif len(moving_ids) == 1:
        c0 = _geom_centroid(model, data, _body_names_geoms(model, moving_ids[0]))
        c1 = _geom_centroid(model, data, _body_names_geoms(model, ee_base_id))
        if c0 is not None and c1 is not None:
            finger_axis_world = c0 - c1
    if finger_axis_world is not None:
        finger_axis_world = np.asarray(finger_axis_world, dtype=float)
        finger_axis_world = finger_axis_world - approach_world * float(np.dot(finger_axis_world, approach_world))
        if float(np.linalg.norm(finger_axis_world)) < 1e-5:
            finger_axis_world = None
    if finger_axis_world is None:
        # Fall back to the site's local X/Y/Z axis most orthogonal to approach.
        candidates = []
        if R_site_world is not None:
            candidates = [R_site_world[:, i] for i in range(3)]
        candidates += [R_base[:, i] for i in range(3)]
        best = None
        best_orth = -1.0
        for cand in candidates:
            cand = np.asarray(cand, dtype=float)
            orth = cand - approach_world * float(np.dot(cand, approach_world))
            n = float(np.linalg.norm(orth))
            if n > best_orth:
                best_orth = n
                best = orth / (n or 1.0)
        finger_axis_world = best if best is not None else np.array([0.0, 1.0, 0.0])
    finger_axis_world /= np.linalg.norm(finger_axis_world) or 1.0
    x_axis = approach_world
    y_axis = finger_axis_world
    z_axis = np.cross(x_axis, y_axis)
    nz = float(np.linalg.norm(z_axis))
    if nz < 1e-6:
        # Degenerate; choose any perpendicular.
        tmp = np.array([0.0, 0.0, 1.0]) if abs(x_axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        z_axis = np.cross(x_axis, tmp)
        nz = float(np.linalg.norm(z_axis))
    z_axis /= nz or 1.0
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis) or 1.0
    R_tcp_world = np.column_stack([x_axis, y_axis, z_axis])
    # Express TCP frame in the ee_base body frame (site must be attached to that body).
    if sbid != ee_base_id and chosen_site is not None:
        # Re-express from the site body into ee_base body frame.
        R_sb = np.asarray(data.xmat[sbid], dtype=float).reshape(3, 3)
        p_sb = np.asarray(data.xpos[sbid], dtype=float)
        pos_local = R_base.T @ (p_tcp_world - p_base)
        R_local = R_base.T @ R_tcp_world
        _ = (R_sb, p_sb)
    else:
        pos_local = R_base.T @ (p_tcp_world - p_base)
        R_local = R_base.T @ R_tcp_world
    quat_local = mat_to_quat(R_local)
    approach_local = R_local[:, 0]
    finger_local = R_local[:, 1]
    return {
        "body": body_names[ee_base_id],
        "pos": pos_local,
        "quat": quat_local,
        "approach_local": approach_local,
        "finger_axis_local": finger_local,
        "existing": bool(existing_tcp_site),
        "site_name": chosen_site[1] if chosen_site is not None else "",
    }


def _is_descendant(model: Any, body_id: int, ancestor_id: int) -> bool:
    b = int(body_id)
    while b > 0:
        if b == int(ancestor_id):
            return True
        b = int(model.body_parentid[b])
    return False
