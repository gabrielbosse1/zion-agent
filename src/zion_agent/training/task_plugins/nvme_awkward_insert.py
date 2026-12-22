"""Real-geometry policy/verifier fix for ``nvme_awkward_insert``.

The scene no longer carries coloured target triads, grip beads or inline
markers.  The policy observes the real grey NVMe enclosure and the real black
USB-C cable through the production RGB-D observation tools, fits the known
asset geometry (enclosure top rectangle + blue label side for the port end,
cable run principal axis + plug-side endpoint), grasps the real USB-C plug
boot/run collider, aligns the real metal shell with the enclosure's USB-C port
and inserts it.  The verifier reads only simulator body geometry/contacts
(evaluation ground truth) and never policy-private evidence.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from PIL import Image

from zion_agent.mathutil import mat_to_quat, quat_to_mat
from zion_agent.training.dataset_v2 import _connected_components

# Known real asset geometry (metres, asset-local frame).  Port metadata mirrors
# assetlib.task_affordances.TARGET_FRAMES and the actual visual/collider meshes.
_ENCL_BODY_FROM_TOP_Z = 0.01425  # top shell plane above body origin
_ENCL_TOP_CENTER_X = 0.00095  # top shell rectangle centre offset
_ENCL_PORT_LOCAL = np.array([-0.05625, 0.0, 0.009])
_ENCL_NORMAL_LOCAL = np.array([-1.0, 0.0, 0.0])
_ENCL_HALF_LENGTH = 0.056
_ENCL_HALF_WIDTH = 0.020
_CABLE_TIP_LOCAL_X = -0.15075  # USB-C cavity/tip front face
_CABLE_BACK_LOCAL_X = 0.06375  # far end of the run_b visual/collider
_CABLE_SHELL_LOCAL = np.array([-0.13625, 0.0, 0.005])
_CABLE_BOOT_LOCAL = np.array([-0.12325, 0.0, 0.006])
_CABLE_RUN_TOP_LOCAL_Z = 0.006


def _world_cloud(depth_data: dict[str, Any], image_path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Deproject the full-resolution raw depth map from model-facing tool data."""
    try:
        rgb = np.asarray(Image.open(image_path).convert("RGB"))
        H, W = rgb.shape[:2]
        npy = str(depth_data.get("npy_path") or "")
        if not npy:
            return None
        z = np.load(npy).astype(float)
        if z.ndim != 2 or z.size == 0:
            return None
        if z.shape[1] != W or z.shape[0] != H:
            z = np.asarray(Image.fromarray(z.astype(np.float32), mode="F").resize((W, H), Image.NEAREST), dtype=float)
        intr = depth_data.get("intrinsics") or {}
        pose = depth_data.get("camera_pose") or {}
        fx, fy = float(intr["fx"]), float(intr["fy"])
        cx, cy = float(intr["cx"]), float(intr["cy"])
        iw = float(intr.get("width") or W)
        ih = float(intr.get("height") or H)
        sx, sy = W / iw, H / ih
        uu, vv = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
        zz = np.where(np.isfinite(z) & (z > 0.03) & (z < 3.5), z, np.nan)
        px = (uu - cx * sx) * zz / (fx * sx)
        py = (vv - cy * sy) * zz / (fy * sy)
        p_gl = np.stack([px, -py, -zz], axis=-1)
        R = quat_to_mat(pose.get("quaternion_wxyz") or [1, 0, 0, 0])
        P = p_gl @ R.T + np.asarray(pose.get("position_m") or [0, 0, 0], dtype=float)
        valid = np.isfinite(zz) & np.all(np.isfinite(P), axis=-1)
        return P, rgb.astype(float), valid
    except Exception:
        return None


def _largest_component(mask: np.ndarray) -> np.ndarray | None:
    comps = [c for c in _connected_components(mask) if int(c.sum()) > 0]
    if not comps:
        return None
    return max(comps, key=lambda c: int(c.sum()))


def _pca_axis(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = xy.mean(axis=0)
    X = xy - c
    if len(xy) < 3:
        return c, np.array([1.0, 0.0])
    ev, evec = np.linalg.eigh(np.cov(X.T))
    a = evec[:, int(np.argmax(ev))]
    n = float(np.linalg.norm(a))
    if n < 1e-9:
        a = np.array([1.0, 0.0])
    else:
        a = a / n
    return c, a


def _detect_enclosure(P: np.ndarray, rgb: np.ndarray, valid: np.ndarray, plane_z: float) -> dict[str, Any] | None:
    """Fit the real NVMe enclosure top rectangle from the RGB-D cloud."""
    z = P[..., 2]
    roi = valid & (P[..., 0] > -0.55) & (P[..., 0] < 0.55) & (P[..., 1] > -0.55) & (P[..., 1] < 0.38)
    mask = roi & (z > plane_z + 0.030) & (z < plane_z + 0.32)
    best: dict[str, Any] | None = None
    for comp in _connected_components(mask):
        if int(comp.sum()) < 45:
            continue
        wp = P[comp]
        top_z = float(np.percentile(wp[:, 2], 98))
        if top_z < plane_z + 0.050:
            continue
        top_mask = comp & (z > top_z - 0.006)
        tc = _largest_component(top_mask)
        if tc is None or int(tc.sum()) < 45:
            continue
        pts = P[tc]
        cols = rgb[tc]
        if not np.all(np.isfinite(pts)):
            continue
        c0, ax = _pca_axis(pts[:, :2])
        b = np.array([-ax[1], ax[0]])
        # Blue label stripe sits on the local +Y side of the top shell; this
        # resolves the 180-degree ambiguity of the principal axis.
        br = cols[:, 2] - cols[:, 0]
        bg = cols[:, 2] - cols[:, 1]
        blue = (br > 15.0) & (bg > 2.0) & (cols[:, 2] > 60.0)
        if int(blue.sum()) >= 6:
            perp_blue = float(np.mean((pts[blue, :2] - c0) @ b))
            if abs(perp_blue) > 0.0015 and perp_blue < 0.0:
                ax = -ax
                b = np.array([-ax[1], ax[0]])
        along = (pts[:, :2] - c0) @ ax
        perp = (pts[:, :2] - c0) @ b
        a_lo, a_hi = np.percentile(along, [1, 99])
        p_lo, p_hi = np.percentile(perp, [1, 99])
        length = float(a_hi - a_lo)
        width = float(p_hi - p_lo)
        if not (0.075 <= length <= 0.155 and 0.025 <= width <= 0.070):
            continue
        score = abs(length - 2.0 * _ENCL_HALF_LENGTH) + abs(width - 2.0 * _ENCL_HALF_WIDTH)
        if score > 0.045:
            continue
        center_top = c0 + 0.5 * (a_lo + a_hi) * ax + 0.5 * (p_lo + p_hi) * b
        body_xy = center_top - _ENCL_TOP_CENTER_X * ax
        body_z = float(np.median(pts[:, 2])) - _ENCL_BODY_FROM_TOP_Z
        rec = {
            "axis": ax,
            "center_xy": body_xy,
            "body_z": body_z,
            "length": length,
            "width": width,
            "blue": int(blue.sum()),
            "score": float(score),
            "cam": "cam_overhead",
        }
        if best is None or rec["score"] < best["score"]:
            best = rec
    return best


def _detect_cable(
    P: np.ndarray, rgb: np.ndarray, valid: np.ndarray, plane_z: float, port_xy: np.ndarray | None
) -> dict[str, Any] | None:
    """Fit the real low-profile black cable run from the RGB-D cloud."""
    z = P[..., 2]
    roi = valid & (P[..., 0] > -0.50) & (P[..., 0] < 0.40) & (P[..., 1] > -0.38) & (P[..., 1] < 0.28)
    mask = roi & (z > plane_z + 0.0025) & (z < plane_z + 0.030)
    best: dict[str, Any] | None = None
    for comp in _connected_components(mask):
        n = int(comp.sum())
        if n < 28:
            continue
        wp = P[comp]
        cols = rgb[comp]
        c, ax = _pca_axis(wp[:, :2])
        b = np.array([-ax[1], ax[0]])
        along = (wp[:, :2] - c) @ ax
        perp = (wp[:, :2] - c) @ b
        length = float(np.ptp(along))
        width = float(np.ptp(perp))
        if length < 0.14 or length > 0.30 or width > 0.030:
            continue
        if length / max(width, 1e-4) < 5.0:
            continue
        bright = cols.mean(axis=1)
        if float(np.median(bright)) > 150.0:
            continue
        # Cable is the elongated low dark harness; require it to rise above
        # the table plane by a few millimetres (not a seam/shadow strip).
        if float(np.percentile(wp[:, 2], 90) - plane_z) < 0.006:
            continue
        # Orient local +X away from the enclosure port (plug is at local -X).
        if port_xy is not None:
            mid_xy = c + 0.5 * (along.min() + along.max()) * ax + 0.5 * (perp.min() + perp.max()) * b
            if float(np.dot(np.asarray(port_xy) - mid_xy, ax)) > 0.0:
                ax = -ax
                b = np.array([-ax[1], ax[0]])
                along = -along
                perp = -perp
        rec = {
            "comp": comp,
            "c": c,
            "axis": ax,
            "perp": b,
            "along": along,
            "perp_coord": perp,
            "length": length,
            "width": width,
            "pixels": n,
        }
        if best is None or rec["length"] > best["length"]:
            best = rec
    return best


def _seated_check(app: Any, task: dict[str, Any], result: Any, init_pose: dict[str, Any] | None) -> dict[str, Any]:
    """Independent final-state seating check using real simulator geometry."""
    eng = getattr(app, "engine", None)
    checks: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {}
    enc_pose = None
    cab_pose = None
    try:
        enc_pose = eng.body_pose("scene_object_01")
        cab_pose = eng.body_pose("scene_object_02")
    except Exception:
        pass
    contacts: list[dict[str, Any]] = []
    try:
        for i in range(int(eng.data.ncon)):
            ct = eng.data.contact[i]
            n1 = eng._geom_body_name(ct.geom1) or ""
            n2 = eng._geom_body_name(ct.geom2) or ""
            pair = n1 + "|" + n2
            if ("scene_object_01" in pair) and ("scene_object_02" in pair):
                contacts.append({"geom_a": n1, "geom_b": n2, "dist_m": round(float(ct.dist), 5)})
    except Exception:
        contacts = []
    if enc_pose and cab_pose and enc_pose.get("position_m") and cab_pose.get("position_m"):
        Re = quat_to_mat(enc_pose.get("quaternion_wxyz") or [1, 0, 0, 0])
        Rc = quat_to_mat(cab_pose.get("quaternion_wxyz") or [1, 0, 0, 0])
        pe = np.asarray(enc_pose["position_m"], dtype=float)
        pc = np.asarray(cab_pose["position_m"], dtype=float)
        port_origin = pe + Re @ _ENCL_PORT_LOCAL
        normal = Re @ _ENCL_NORMAL_LOCAL
        normal = normal / max(float(np.linalg.norm(normal)), 1e-9)
        shell_center = pc + Rc @ _CABLE_SHELL_LOCAL
        rel = shell_center - port_origin
        depth = float(-np.dot(rel, normal))
        lateral = float(np.linalg.norm(rel + depth * normal))
        cable_axis = Rc @ np.array([1.0, 0.0, 0.0])
        axis_dot = float(np.dot(cable_axis, normal))
        up_axis = Rc @ np.array([0.0, 0.0, 1.0])
        upright = float(up_axis[2])
        seated = bool(0.0010 <= depth <= 0.016 and lateral <= 0.009 and axis_dot >= 0.85 and upright >= 0.80)
        metrics.update(
            {
                "shell_center_m": [round(float(v), 4) for v in shell_center],
                "port_origin_m": [round(float(v), 4) for v in port_origin],
                "port_outward_normal": [round(float(v), 3) for v in normal],
                "insertion_depth_m": round(depth, 4),
                "lateral_error_m": round(lateral, 4),
                "plug_axis_dot_normal": round(axis_dot, 3),
                "plug_up_axis_z": round(upright, 3),
                "plug_enclosure_contact_count": len(contacts),
                "plug_enclosure_contacts": contacts[:6],
            }
        )
        checks.append(
            {
                "id": "usb_c_plug_seated_in_observed_nvme_port",
                "passed": seated,
                "evidence": {
                    "insertion_depth_m": round(depth, 4),
                    "lateral_error_m": round(lateral, 4),
                    "plug_axis_dot_normal": round(axis_dot, 3),
                    "plug_up_axis_z": round(upright, 3),
                    "min_depth_m": 0.0010,
                    "max_depth_m": 0.016,
                    "max_lateral_m": 0.009,
                    "min_axis_dot": 0.85,
                    "contact_count": len(contacts),
                },
            }
        )
        # Contact evidence is reported independently.  A clean centred seat in
        # the hollow port can exist with the shell inside the tunnel clearance;
        # contacts are not required, but no large separate-body gap is hidden.
        severe = [c for c in contacts if float(c.get("dist_m", 0.0)) < -0.002]
        checks.append(
            {
                "id": "real_plug_enclosure_contact_penetration_bounded",
                "passed": bool(seated and not severe),
                "evidence": {
                    "contact_count": len(contacts),
                    "contacts": contacts[:6],
                    "severe_contact_count": len(severe),
                    "note": "Contacts between real cable/enclosure colliders reported from MuJoCo; "
                    "a centred shell can sit inside the hollow tunnel without wall contact.",
                },
            }
        )
        return {"ok": seated, "checks": checks, "metrics": metrics}
    checks.append(
        {
            "id": "usb_c_plug_seated_in_observed_nvme_port",
            "passed": False,
            "evidence": {
                "reason": "real_body_pose_unavailable",
                "enclosure": enc_pose is not None,
                "cable": cab_pose is not None,
            },
        }
    )
    return {"ok": False, "checks": checks, "metrics": metrics}


def VERIFIER(app: Any, task: dict[str, Any], result: Any, init_pose: dict[str, Any] | None) -> dict[str, Any]:
    """Independent verifier: real plug seated in the real NVMe port."""
    return _seated_check(app, task, result, init_pose)


def POLICY(d: Any) -> tuple[bool, str]:
    """Observe real NVMe enclosure/USB-C cable in RGB-D, grasp the real plug
    boot, align the metal shell's axis with the real port and insert it."""
    obs = d.observe("cam_overhead", depth_grid=(160, 120))
    if not obs.get("image_path") or not obs.get("depth"):
        return False, "nvme_observation_failed"
    plane_z = float((obs.get("analysis") or {}).get("plane_z_m") or 0.0)
    cloud = _world_cloud(obs["depth"], obs["image_path"])
    if cloud is None:
        return False, "nvme_depth_cloud_unavailable"
    P, rgb, valid = cloud
    enc = _detect_enclosure(P, rgb, valid, plane_z)
    if enc is None:
        return False, "nvme_enclosure_not_detected"
    ax = enc["axis"]
    b = np.array([-ax[1], ax[0]])
    body_xyz = np.array([enc["center_xy"][0], enc["center_xy"][1], enc["body_z"]], dtype=float)
    R_encl = np.column_stack(
        [
            np.array([ax[0], ax[1], 0.0]),
            np.array([b[0], b[1], 0.0]),
            np.array([0.0, 0.0, 1.0]),
        ]
    )
    encl_body_xyz = body_xyz.copy()
    port_origin = body_xyz + R_encl @ _ENCL_PORT_LOCAL
    normal_out = R_encl @ _ENCL_NORMAL_LOCAL
    normal_out = normal_out / max(float(np.linalg.norm(normal_out)), 1e-9)
    cab = _detect_cable(P, rgb, valid, plane_z, port_origin[:2])
    if cab is None:
        return False, "nvme_cable_not_detected"
    a = cab["axis"]
    c = cab["c"]
    b_c = np.array([-a[1], a[0]])
    along = cab["along"]
    perp = cab["perp_coord"]
    u_lo, u_hi = float(along.min()), float(along.max())
    v_mid = 0.5 * (float(perp.min()) + float(perp.max()))
    # Re-orient once more against the final detected port position.
    if float(np.dot(port_origin[:2] - c, a)) > 0.0:
        a = -a
        b_c = np.array([-a[1], a[0]])
        u_lo, u_hi = -u_hi, -u_lo
        v_mid = -v_mid
    origin_u = 0.5 * ((u_lo + 0.15075) + (u_hi - 0.06375))
    origin_xy = c + origin_u * a + v_mid * b_c
    wp = P[cab["comp"]]
    body_z = float(np.median(wp[:, 2]) - _CABLE_RUN_TOP_LOCAL_Z)
    body_xyz = np.array([origin_xy[0], origin_xy[1], body_z], dtype=float)
    R_cable_init = np.column_stack(
        [
            np.array([a[0], a[1], 0.0]),
            np.array([b_c[0], b_c[1], 0.0]),
            np.array([0.0, 0.0, 1.0]),
        ]
    )
    shell_obs = body_xyz + R_cable_init @ _CABLE_SHELL_LOCAL
    boot_local = _CABLE_BOOT_LOCAL
    grasp_xyz = [
        float(body_xyz[0] + R_cable_init[0, 0] * boot_local[0] + R_cable_init[0, 1] * boot_local[1]),
        float(body_xyz[1] + R_cable_init[1, 0] * boot_local[0] + R_cable_init[1, 1] * boot_local[1]),
        float(body_xyz[2] + 0.006),
    ]
    cable_line_yaw = math.degrees(math.atan2(a[1], a[0]))
    # Approach from the outward/plug side along the cable axis so parallel
    # fingers straddle the real boot/plug width.
    approach_yaw = cable_line_yaw + 180.0
    while approach_yaw > 180.0:
        approach_yaw -= 360.0
    while approach_yaw <= -180.0:
        approach_yaw += 360.0
    grasp_ori = {"approach_pitch_deg": 135.0, "approach_yaw_deg": round(approach_yaw, 2), "roll_deg": 0.0}
    ok_g, det_g = d.grasp_at(
        d.arm,
        grasp_xyz,
        [grasp_ori],
        force_n=9.0,
        expected_width_m=0.010,
        hover_dz=0.075,
        lift_dz=0.0,
        compensate_offset=True,
        grasp_timeout_s=14.0,
    )
    if not ok_g:
        return False, f"nvme_plug_pick_failed:{det_g.get('stage')}"
    tcp_now = d.call("get_tcp_pose", d.arm_args(), text="Read the held TCP pose before aligning the real USB-C plug.")
    td = tcp_now.get("data") or {}
    p_now = np.asarray(td.get("position_m") or grasp_xyz, dtype=float)
    q_now = np.asarray(td.get("quaternion_wxyz") or [1, 0, 0, 0], dtype=float)
    R_now = quat_to_mat(q_now)
    local_feature = R_now.T @ (shell_obs - p_now)
    R_rel = R_now.T @ R_cable_init
    up = np.array([0.0, 0.0, 1.0], dtype=float)
    n_des = normal_out / max(float(np.linalg.norm(normal_out)), 1e-9)
    up_des = up - float(np.dot(up, n_des)) * n_des
    up_des = up_des / max(float(np.linalg.norm(up_des)), 1e-9)
    y_des = np.cross(up_des, n_des)
    y_des = y_des / max(float(np.linalg.norm(y_des)), 1e-9)
    R_cable_des = np.column_stack([n_des, y_des, up_des])
    R_place = R_cable_des @ R_rel.T
    q_place = mat_to_quat(R_place)
    insert_depth = 0.004
    target_center = port_origin - normal_out * insert_depth
    tcp_target = target_center - R_place @ local_feature
    hover = tcp_target + normal_out * 0.032
    lift_z = float(max(p_now[2] + 0.090, hover[2] + 0.040, tcp_target[2] + 0.050))
    if not d.move_linear_current(d.arm, [float(p_now[0]), float(p_now[1]), lift_z], max_step_m=0.004, duration_s=1.4):
        return False, "nvme_plug_lift_failed"
    high = [float(hover[0]), float(hover[1]), lift_z]
    ok_h, _ = d.plan_move(
        d.arm, high, [{"quaternion": [float(v) for v in q_place]}], linear=False, duration_s=1.6, timeout_s=22.0
    )
    if not ok_h:
        return False, "nvme_plug_transit_unreachable"
    if not d.move_linear_current(d.arm, [float(v) for v in hover], max_step_m=0.003, duration_s=1.2):
        return False, "nvme_plug_hover_failed"
    if not d.move_linear_current(d.arm, [float(v) for v in tcp_target], max_step_m=0.002, duration_s=1.2):
        return False, "nvme_plug_insert_failed"
    d.result.privileged["goal_evidence"] = {
        "observed_enclosure_center_m": [round(float(v), 4) for v in encl_body_xyz],
        "observed_port_origin_m": [round(float(v), 4) for v in port_origin],
        "observed_port_outward_normal": [round(float(v), 3) for v in normal_out],
        "observed_plug_shell_m": [round(float(v), 4) for v in shell_obs],
        "observed_grasp_boot_m": [round(float(v), 4) for v in grasp_xyz],
        "tcp_target_m": [round(float(v), 4) for v in tcp_target],
    }
    return True, ""


PLUGIN_META = {"task_id": "nvme_awkward_insert", "uses_removed_debug_markers": False}
