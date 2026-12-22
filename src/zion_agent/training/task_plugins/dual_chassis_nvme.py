"""Task-local policy/verifier for dual_chassis_nvme (real PCB + real USB-C cable)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from zion_agent.mathutil import approach_quat, mat_to_quat, quat_normalize, quat_rotate, quat_to_mat
from zion_agent.training import goals_v2 as G


def _clusters(
    obs: dict[str, Any],
    color: str,
    plane: float,
    *,
    link: float = 0.018,
    z_lo: float = 0.001,
    z_hi: float = 0.08,
    min_pts: int = 4,
) -> list[np.ndarray]:
    pts = G._color_world_points(obs["image_path"], obs["depth"], color)
    if len(pts) == 0:
        return []
    pts = pts[(pts[:, 2] > plane + z_lo) & (pts[:, 2] < plane + z_hi)]
    cls = G._cluster_points(pts, link) if len(pts) else []
    return [c for c in cls if len(c) >= min_pts]


def _find_pcb(obs: dict[str, Any], plane: float) -> dict[str, Any] | None:
    best = None
    for c in _clusters(obs, "dark", plane, z_hi=0.04, min_pts=20):
        lo = c.min(axis=0)
        hi = c.max(axis=0)
        ex, ey, ez = hi - lo
        if 0.060 <= ex <= 0.125 and 0.040 <= ey <= 0.085 and ez <= 0.018:
            score = -float(c.mean(axis=0)[0])
            if best is None or score > best[0]:
                best = (score, c, lo, hi)
    if best is None:
        return None
    _, c, lo, hi = best
    return {"center": c.mean(axis=0), "lo": lo, "hi": hi, "bbox_center": 0.5 * (lo + hi), "ext": hi - lo, "points": c}


def _find_cable_usbc(obs: dict[str, Any], plane: float) -> dict[str, Any] | None:
    cable = None
    for c in _clusters(obs, "dark", plane, z_hi=0.03, min_pts=20):
        lo = c.min(axis=0)
        hi = c.max(axis=0)
        ex, ey, ez = hi - lo
        long_ext, short_ext = max(ex, ey), min(ex, ey)
        mean_z = float(c[:, 2].mean())
        if (
            long_ext >= 0.15
            and 0.005 <= short_ext <= 0.030
            and ez <= 0.015
            and mean_z < plane + 0.014
            and float(lo[2]) < plane + 0.012
        ):
            if cable is None or long_ext > cable[0]:
                cable = (long_ext, c, lo, hi)
    if cable is None:
        return None
    _, c, lo, hi = cable
    shell = None
    for gc in _clusters(obs, "grey", plane, z_hi=0.025, min_pts=4):
        glo = gc.min(axis=0)
        ghi = gc.max(axis=0)
        gex, gey, gez = ghi - glo
        if max(gex, gey) > 0.035 or gez > 0.010:
            continue
        dx = max(float(lo[0]) - float(ghi[0]), float(glo[0]) - float(hi[0]), 0.0)
        dy = max(float(lo[1]) - float(ghi[1]), float(glo[1]) - float(hi[1]), 0.0)
        dist = math.hypot(dx, dy)
        if dist > 0.018:
            continue
        cen = gc.mean(axis=0)
        if shell is None or dist < shell[0]:
            shell = (dist, gc, glo, ghi)
    if shell is None:
        return None
    _, gc, glo, ghi = shell
    cen = gc.mean(axis=0)
    ex, ey = float(hi[0] - lo[0]), float(hi[1] - lo[1])
    long_y = ey >= ex
    shell_center = np.array([float(cen[0]), float(cen[1]), float(ghi[2]) - 0.004], dtype=float)
    pts = c[:, :2] - c[:, :2].mean(axis=0)
    axis = np.array([0.0, 1.0]) if long_y else np.array([1.0, 0.0])
    if len(pts) >= 3:
        ev, evec = np.linalg.eigh(np.cov(pts.T))
        v = evec[:, int(np.argmax(ev))]
        if float(np.dot(v, axis)) < 0:
            v = -v
        axis = v / max(float(np.linalg.norm(v)), 1e-9)
    cable_center = np.array([0.5 * (float(lo[0]) + float(hi[0])), 0.5 * (float(lo[1]) + float(hi[1]))], dtype=float)
    nose_xy = shell_center[:2] - cable_center
    if float(np.linalg.norm(nose_xy)) < 1e-4:
        nose_xy = axis
    nose_xy = nose_xy / max(float(np.linalg.norm(nose_xy)), 1e-9)
    return {
        "cable_lo": lo,
        "cable_hi": hi,
        "shell_center": shell_center,
        "shell_pts": gc,
        "cable_pts": c,
        "axis_xy": axis,
        "nose_xy": nose_xy,
        "long_y": bool(long_y),
    }


def _find_nvme_port(obs: dict[str, Any], plane: float, cable_center: np.ndarray) -> dict[str, Any] | None:
    best = None
    for c in _clusters(obs, "dark", plane, z_hi=0.03, min_pts=20):
        lo = c.min(axis=0)
        hi = c.max(axis=0)
        ex, ey, ez = hi - lo
        if 0.080 <= ex <= 0.140 and 0.025 <= ey <= 0.055 and ez <= 0.020:
            cen = c.mean(axis=0)
            if float(cen[2]) > plane + 0.020:
                continue
            if best is None or len(c) > best[0]:
                best = (len(c), c, lo, hi)
    if best is None:
        return None
    _, c, lo, hi = best
    center = 0.5 * (lo + hi)
    if float(hi[0] - lo[0]) >= float(hi[1] - lo[1]):
        # port on the long-axis end nearer the cable shell
        if float(cable_center[0]) >= float(center[0]):
            normal = np.array([1.0, 0.0, 0.0])
            end_x = float(hi[0]) + 0.0020
        else:
            normal = np.array([-1.0, 0.0, 0.0])
            end_x = float(lo[0]) - 0.0020
        origin = np.array([end_x, float(center[1]), float(plane) + 0.009], dtype=float)
    else:
        if float(cable_center[1]) >= float(center[1]):
            normal = np.array([0.0, 1.0, 0.0])
            end_y = float(hi[1]) + 0.0020
        else:
            normal = np.array([0.0, -1.0, 0.0])
            end_y = float(lo[1]) - 0.0020
        origin = np.array([float(center[0]), end_y, float(plane) + 0.009], dtype=float)
    return {"origin": origin, "normal": normal, "lo": lo, "hi": hi, "center": center, "points": c}


def _exact_move(
    d: G.GoalPolicy,
    arm: str,
    xyz: np.ndarray,
    q: np.ndarray,
    *,
    tol_m: float = 0.0012,
    max_iter: int = 3,
    max_step_m: float = 0.003,
    duration_s: float = 0.6,
    text: str = "Move precisely to the observed pose.",
) -> bool:
    return G._move_linear_exact(
        d,
        arm,
        xyz,
        [float(v) for v in q],
        tol_m=tol_m,
        max_iter=max_iter,
        max_step_m=max_step_m,
        duration_s=duration_s,
        text=text,
    )


def POLICY(d: G.GoalPolicy) -> tuple[bool, str]:
    """Observe the real bench parts and hold PCB (left) while seating the real USB-C plug (right)."""
    ready = d.call(
        "move_ready",
        {"robot": "right", "duration_s": 1.2, "timeout_s": 10.0},
        text="Move the right arm clear of the workspace before observing the parts.",
    )
    if not d.ok(ready):
        return False, "right_ready_failed"
    obs = d.observe("cam_overhead")
    an = obs.get("analysis") or {}
    plane = float(an.get("plane_z_m") or 0.0)
    pcb = _find_pcb(obs, plane)
    if pcb is None:
        return False, "pcb_not_detected"
    # ---- left arm: clamp the actual PCB board across its ends ----
    cx, cy = float(pcb["bbox_center"][0]), float(pcb["bbox_center"][1])
    q_l = approach_quat(135.0, 90.0, 0.0)
    R_l = quat_to_mat(q_l)
    adir_l = R_l[:, 0]
    target_l = np.array([cx, cy, plane + 0.0005], dtype=float)
    tcp_l = np.array(
        [
            target_l[0] + G.TOOL_CONTACT_OFFSET_X_M * adir_l[0],
            target_l[1] + G.TOOL_CONTACT_OFFSET_X_M * adir_l[1],
            target_l[2],
        ],
        dtype=float,
    )
    ori_l = {"quaternion": [float(v) for v in q_l]}
    if not d.set_gripper("left", 100.0, duration_s=0.4):
        return False, "left_open_failed"
    ok_h, _ = d.plan_move(
        "left", [float(v) for v in (tcp_l + np.array([0.0, 0.0, 0.060]))], [ori_l], duration_s=1.2, timeout_s=18.0
    )
    if not ok_h:
        return False, "left_hover_unreachable"
    if not _exact_move(
        d,
        "left",
        tcp_l,
        q_l,
        tol_m=0.0012,
        max_iter=3,
        max_step_m=0.003,
        duration_s=0.6,
        text="Descend precisely to the observed PCB edge.",
    ):
        return False, "left_descend_failed"
    gr = d.call(
        "grasp_object",
        {
            **d.arm_args("left"),
            "target_force_n": 5.0,
            "step_percent": 4.0,
            "fine_step_percent": 1.0,
            "expected_width_m": 0.086,
            "timeout_s": 12.0,
        },
        text="Clamp the actual PCB board across its ends with bounded force.",
    )
    gd = gr.get("data") or {}
    if not d.ok(gr) or gd.get("state") != "force_reached":
        return False, f"left_pcb_grasp_failed:{gd.get('state')}"
    if not d.move_relative("left", dx=0.0, dy=0.0, dz=0.004, duration_s=0.45, timeout_s=10.0):
        return False, "left_lift_failed"

    # ---- right arm: pick the actual USB-C shell/boot ----
    cable = _find_cable_usbc(obs, plane)
    if cable is None:
        return False, "cable_not_detected"
    shell = np.asarray(cable["shell_center"], dtype=float)
    q_r = approach_quat(135.0, 90.0, 0.0)
    tcp_r = np.array([shell[0], shell[1] + 0.006, plane + 0.0075], dtype=float)
    ori_r = {"quaternion": [float(v) for v in q_r]}
    if not d.set_gripper("right", 100.0, duration_s=0.4):
        return False, "right_open_failed"
    ok_h, _ = d.plan_move(
        "right", [float(v) for v in (tcp_r + np.array([0.0, 0.0, 0.060]))], [ori_r], duration_s=1.2, timeout_s=18.0
    )
    if not ok_h:
        return False, "right_hover_unreachable"
    if not _exact_move(
        d,
        "right",
        tcp_r,
        q_r,
        tol_m=0.0012,
        max_iter=3,
        max_step_m=0.003,
        duration_s=0.6,
        text="Descend precisely onto the real USB-C plug housing.",
    ):
        return False, "right_descend_failed"
    gr2 = d.call(
        "grasp_object",
        {
            **d.arm_args("right"),
            "target_force_n": 8.0,
            "step_percent": 4.0,
            "fine_step_percent": 1.0,
            "expected_width_m": 0.010,
            "timeout_s": 12.0,
        },
        text="Clamp the real USB-C plug housing with bounded force.",
    )
    gd2 = gr2.get("data") or {}
    if not d.ok(gr2) or gd2.get("state") != "force_reached":
        return False, f"right_cable_grasp_failed:{gd2.get('state')}"
    tp_g = d.call(
        "get_tcp_pose", d.arm_args("right"), text="Read the right TCP pose clamping the real USB-C plug housing."
    )
    tgd = tp_g.get("data") or {}
    p_grasp = np.asarray(tgd.get("position_m") or tcp_r, dtype=float)
    q_grasp = np.asarray(tgd.get("quaternion_wxyz") or q_r, dtype=float)
    R_grasp = quat_to_mat(q_grasp)
    local_shell = R_grasp.T @ (shell - p_grasp)
    if not d.move_relative("right", dx=0.0, dy=0.0, dz=0.040, duration_s=0.6, timeout_s=10.0):
        return False, "right_lift_failed"
    nvme = _find_nvme_port(obs, plane, shell)
    if nvme is None:
        return False, "nvme_enclosure_not_detected"
    port_origin = np.asarray(nvme["origin"], dtype=float)
    port_normal = np.asarray(nvme["normal"], dtype=float)
    # Desired flat cable orientation: plug nose (observed toward USB-C shell)
    # points along -X into the real NVMe port while the cable stays upright.
    nose = np.asarray(cable["nose_xy"], dtype=float)
    nose = nose / max(float(np.linalg.norm(nose)), 1e-9)
    x_obj = np.array([-float(nose[0]), -float(nose[1]), 0.0], dtype=float)
    z_obj = np.array([0.0, 0.0, 1.0], dtype=float)
    y_obj = np.cross(z_obj, x_obj)
    R_obj_now = np.column_stack([x_obj, y_obj, z_obj])
    R_rel = R_grasp.T @ R_obj_now
    R_obj_des = np.eye(3, dtype=float)
    R_tcp_des = R_obj_des @ R_rel.T
    q_des = quat_normalize(mat_to_quat(R_tcp_des))
    insert_dir = -port_normal
    target_shell = np.array(
        [port_origin[0] + insert_dir[0] * 0.009, port_origin[1] + insert_dir[1] * 0.009, plane + 0.009], dtype=float
    )
    p_tcp_des = target_shell - R_tcp_des @ local_shell
    if float(p_tcp_des[2]) < plane + 0.0075:
        p_tcp_des[2] = plane + 0.0075
    tp_c = d.call(
        "get_tcp_pose", d.arm_args("right"), text="Read the lifted TCP pose before reorienting the held cable."
    )
    p_cur = np.asarray((tp_c.get("data") or {}).get("position_m") or p_grasp, dtype=float)
    hover = p_tcp_des + port_normal * 0.035
    high = np.array(
        [hover[0], hover[1], max(float(p_cur[2]) + 0.020, float(hover[2]) + 0.040, float(plane) + 0.075)], dtype=float
    )
    ok_hi, _ = d.plan_move(
        "right", [float(v) for v in high], [{"quaternion": [float(v) for v in q_des]}], duration_s=1.4, timeout_s=20.0
    )
    if not ok_hi:
        return False, "right_insert_transit_unreachable"
    if not d.move_linear_current(
        "right", [float(hover[0]), float(hover[1]), float(hover[2])], max_step_m=0.003, duration_s=1.0
    ):
        return False, "right_insert_hover_failed"
    if not _exact_move(
        d,
        "right",
        p_tcp_des,
        q_des,
        tol_m=0.0012,
        max_iter=4,
        max_step_m=0.0015,
        duration_s=0.7,
        text="Insert the real USB-C plug straight into the real NVMe enclosure port.",
    ):
        return False, "right_insert_failed"
    return True, ""


def VERIFIER(app: Any, task: dict[str, Any], result: Any, init_pose: dict[str, Any] | None) -> dict[str, Any]:
    """Independently verify real PCB hold contacts/drift and real cable insertion geometry."""
    import mujoco

    eng = app.engine
    model, data = eng.model, eng.data
    checks: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {}

    def _geom_pos(substr: str) -> np.ndarray | None:
        for gid in range(int(model.ngeom)):
            nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if substr in nm:
                return np.asarray(data.geom_xpos[gid], dtype=float)
        return None

    shell = _geom_pos("scene_object_03__usb_c_shell_col")
    port_origin = _geom_pos("nvme_usb_enclosure_usb_c_cavity")
    nvme_pose = G._body_final_pose(eng, "scene_object_02")
    cable_pose = G._body_final_pose(eng, "scene_object_03")
    ok_insert = False
    if shell is not None and port_origin is not None and nvme_pose is not None and cable_pose is not None:
        q_nv = nvme_pose.get("quaternion_wxyz") or [1, 0, 0, 0]
        q_cb = cable_pose.get("quaternion_wxyz") or [1, 0, 0, 0]
        normal = np.asarray(quat_rotate(q_nv, [-1.0, 0.0, 0.0]), dtype=float)
        normal = normal / max(float(np.linalg.norm(normal)), 1e-9)
        nose_axis = np.asarray(quat_rotate(q_cb, [-1.0, 0.0, 0.0]), dtype=float)
        nose_axis = nose_axis / max(float(np.linalg.norm(nose_axis)), 1e-9)
        rel = shell - port_origin
        depth = float(-np.dot(rel, normal))
        lateral = float(np.linalg.norm(rel + depth * normal))
        axis_dot = float(np.dot(nose_axis, -normal))
        ok_insert = bool(0.0005 <= depth <= 0.016 and lateral <= 0.009 and axis_dot >= 0.80)
        metrics.update(
            {
                "shell_center_m": [round(float(v), 4) for v in shell],
                "port_origin_m": [round(float(v), 4) for v in port_origin],
                "insertion_depth_m": round(depth, 4),
                "lateral_error_m": round(lateral, 4),
                "plug_axis_dot_insert_dir": round(axis_dot, 3),
            }
        )
        checks.append(
            {
                "id": "usb_c_plug_seated_in_real_nvme_port",
                "passed": ok_insert,
                "evidence": {
                    "insertion_depth_m": round(depth, 4),
                    "lateral_error_m": round(lateral, 4),
                    "plug_axis_dot_insert_dir": round(axis_dot, 3),
                    "depth_range_m": [0.0005, 0.016],
                    "max_lateral_m": 0.009,
                    "min_axis_dot": 0.80,
                },
            }
        )
    else:
        checks.append(
            {
                "id": "usb_c_plug_seated_in_real_nvme_port",
                "passed": False,
                "evidence": {
                    "reason": "shell_or_port_geometry_unavailable",
                    "shell": shell is not None,
                    "port_origin": port_origin is not None,
                    "nvme_pose": nvme_pose is not None,
                    "cable_pose": cable_pose is not None,
                },
            }
        )

    # Actual left gripper contact/drift on the real PCB body.
    pcb_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "scene_object_01"))
    cable_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "scene_object_03"))
    left_contacts = 0
    right_contacts = 0
    cable_nvme_contacts = 0
    nvme_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "scene_object_02"))
    pairs: list[tuple[str, str]] = []
    for i in range(int(data.ncon)):
        ct = data.contact[i]
        g1, g2 = int(ct.geom1), int(ct.geom2)
        b1 = int(model.geom_bodyid[g1])
        b2 = int(model.geom_bodyid[g2])
        n1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g1) or ""
        n2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g2) or ""
        if (b1 == pcb_bid and ("left__gripper" in n2 or "left__gripper" in n1)) or (
            b2 == pcb_bid and ("left__gripper" in n1 or "left__gripper" in n2)
        ):
            left_contacts += 1
            if len(pairs) < 4:
                pairs.append((n1, n2))
        if (b1 == cable_bid and "right__gripper" in n2) or (b2 == cable_bid and "right__gripper" in n1):
            right_contacts += 1
        if (b1 == cable_bid and b2 == nvme_bid) or (b2 == cable_bid and b1 == nvme_bid):
            cable_nvme_contacts += 1
    pcb_pose = G._body_final_pose(eng, "scene_object_01")
    drift = None
    if pcb_pose is not None and init_pose is not None:
        drift = math.dist(pcb_pose["position_m"], init_pose["position_m"])
    drift_ok = bool(drift is not None and drift <= 0.060)
    hold_ok = bool(left_contacts >= 1 and drift_ok and right_contacts >= 1)
    metrics.update(
        {
            "left_hold_contact_count": left_contacts,
            "right_cable_contact_count": right_contacts,
            "cable_nvme_contact_count": cable_nvme_contacts,
            "pcb_drift_m": None if drift is None else round(float(drift), 4),
        }
    )
    checks.append(
        {
            "id": "left_holds_actual_pcb_and_right_holds_cable",
            "passed": hold_ok,
            "evidence": {
                "left_gripper_pcb_contacts": left_contacts,
                "right_gripper_cable_contacts": right_contacts,
                "contact_pairs": pairs,
                "pcb_drift_m": None if drift is None else round(float(drift), 4),
                "max_pcb_drift_m": 0.060,
            },
        }
    )
    ok = bool(ok_insert and hold_ok)
    return {"ok": ok, "checks": checks, "metrics": metrics}
