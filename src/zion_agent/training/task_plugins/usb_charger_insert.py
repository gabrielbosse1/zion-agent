"""Isolated policy/verifier plugin for the ``usb_charger_insert`` task.

The scene contains a real ``usb_cable_usbc`` asset (metal USB-C plug shell and
black boot/cable) and a real hollow ``usb_charger_brick`` fixture.  There are no
colour marker frames, grip cylinders or tip beads in this scene.

``POLICY`` observes the tabletop from the overhead RGB-D camera only, locates
the white charger brick top, infers the port-facing side from the dark port
cavities, computes the observed USB-C socket frame from the real charger
geometry, and finds the metal USB-C plug shell nearest to that socket.  It then
grasps the real plug boot/cable just behind the shell with a parallel-jaw
precision grasp, translates the observed shell into the observed socket along
the socket inward axis, releases it and retracts.

``VERIFIER`` is independent and post-attempt: it reads the final simulator
body/geom poses and contacts only, and checks that the real USB-C shell is
seated in the real hollow USB-C socket with the plug axis aligned to the
socket and supported by charger contact.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from zion_agent.mathutil import approach_quat, quat_rotate, quat_to_mat
from zion_agent.training.goals_v2 import (
    _body_final_pose,
    _color_world_points,
    _geom_world_position,
)

log = logging.getLogger("zion_agent.training.task_plugins.usb_charger_insert")

# Real asset geometry (library/objects/usb_charger_brick/object.xml and the
# generated hollow collision bricks in the task scene).  Dimensions in metres
# in the asset's body frame (metres, Z-up, bottom-centre origin).
CHARGER_TOP_Z_M = 0.026
CHARGER_USBC_LOCAL_X_M = 0.010
CHARGER_USBC_FRONT_Y_M = -0.02375
CHARGER_USBC_Z_M = 0.013
CHARGER_USBC_CAVITY_DEPTH_M = 0.018

# Real USB-C plug shell collider (scene_object_01__usb_c_shell_col): 22 mm long
# along body X, half-length 11 mm, tip at the body -X end.
SHELL_HALF_LENGTH_M = 0.011
SHELL_HALF_HEIGHT_M = 0.004
# Distance from shell centre back to the black boot/cable grip region.
BOOT_GRIP_BACK_M = 0.015
# Desired tip insertion depth into the 18 mm-deep hollow socket.
INSERT_TIP_DEPTH_M = 0.0155

# Grasp orientation chosen to keep the fingers clear of the table while opening
# mostly across the cable's width (world Y) and approaching from the robot side.
GRASP_PITCH_DEG = 168.0
GRASP_YAW_DEG = 90.0
GRASP_ROLL_DEG = -90.0
GRASP_OPEN_PERCENT = 30.0
RELEASE_OPEN_PERCENT = 60.0


def _debug(tag: str, **vals: Any) -> None:
    log.debug("%s %s", tag, vals)


def _cluster_points(points: np.ndarray, link: float, min_points: int = 3) -> list[np.ndarray]:
    """Single-linkage XY clustering of small point clouds."""
    pts = np.asarray(points, dtype=float)
    n = len(pts)
    if n == 0:
        return []
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if float(np.linalg.norm(pts[i] - pts[j])) <= link:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return [pts[idx] for idx in groups.values() if len(idx) >= int(min_points)]


def _detect_charger_and_port(obs: dict[str, Any]) -> dict[str, Any] | None:
    """Locate the charger top and infer the real USB-C socket frame from RGB-D."""
    an = obs.get("analysis") or {}
    img = obs.get("image_path") or ""
    depth = obs.get("depth") or {}
    if not an.get("ok") or not img or not depth:
        return None
    plane = float(an.get("plane_z_m") or 0.0)
    charger = None
    for comp in an.get("components") or []:
        rgb = comp.get("rgb_mean") or [0.0, 0.0, 0.0]
        bright = float(sum(rgb) / 3.0)
        sat = float(max(rgb) - min(rgb))
        h = float(comp.get("height_above_plane_m", 0.0))
        ext = float(comp.get("max_horizontal_extent_m", 0.0))
        if 0.015 <= h <= 0.038 and 0.030 <= ext <= 0.090 and bright >= 145.0 and sat <= 65.0:
            if charger is None or int(comp.get("cells", 0)) > int(charger.get("cells", 0)):
                charger = comp
    if charger is None:
        return None

    # Refine the top-face centre from the real white plastic pixels (RGB-D).
    white = _color_world_points(img, depth, "white")
    lo = np.asarray(charger.get("lo_world_m"), dtype=float)
    hi = np.asarray(charger.get("hi_world_m"), dtype=float)
    top_z_guess = float(hi[2])
    pts = np.zeros((0, 3), dtype=float)
    if len(white):
        keep = (
            (white[:, 0] >= lo[0] - 0.025)
            & (white[:, 0] <= hi[0] + 0.025)
            & (white[:, 1] >= lo[1] - 0.025)
            & (white[:, 1] <= hi[1] + 0.025)
            & (white[:, 2] >= top_z_guess - 0.004)
            & (white[:, 2] <= top_z_guess + 0.010)
        )
        pts = white[keep]
    if len(pts) >= 6:
        x0, x1 = np.percentile(pts[:, 0], [5.0, 95.0])
        y0, y1 = np.percentile(pts[:, 1], [5.0, 95.0])
        center_xy = np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1)], dtype=float)
        top_z = float(np.median(pts[:, 2]))
    else:
        cen = charger.get("top_center_m") or charger.get("bbox_center_m") or charger.get("centroid_world_m")
        center_xy = np.asarray(cen, dtype=float)[:2]
        top_z = top_z_guess

    # The port-bearing front face is the side with dark cavity pixels visible
    # from the overhead camera.  Fit the face line through those dark points and
    # orient its normal outwards from the brick centre.
    dark = _color_world_points(img, depth, "dark")
    normal_xy = None
    if len(dark):
        r2 = (dark[:, 0] - center_xy[0]) ** 2 + (dark[:, 1] - center_xy[1]) ** 2
        keep = (r2 <= 0.060**2) & (dark[:, 2] >= plane + 0.006) & (dark[:, 2] <= top_z - 0.002)
        face_pts = dark[keep]
    else:
        face_pts = np.zeros((0, 3), dtype=float)
    if len(face_pts) >= 3:
        xy = face_pts[:, :2]
        c = xy.mean(axis=0)
        cov = np.cov((xy - c).T)
        _ev, evec = np.linalg.eigh(cov)
        tangent = np.asarray(evec[:, int(np.argmax(_ev))], dtype=float)
        n0 = np.array([-tangent[1], tangent[0]], dtype=float)
        outward = c - center_xy
        if float(np.dot(n0, outward)) < 0.0:
            n0 = -n0
        ln = float(np.linalg.norm(n0))
        if ln > 1e-6:
            normal_xy = n0 / ln
    if normal_xy is None:
        # Fallback: use the observed port-cavity centroid direction.
        if len(face_pts):
            v = face_pts[:, :2].mean(axis=0) - center_xy
            ln = float(np.linalg.norm(v))
            if ln > 0.008:
                normal_xy = v / ln
    if normal_xy is None:
        return None

    n3 = np.array([normal_xy[0], normal_xy[1], 0.0], dtype=float)
    local_x = np.array([-n3[1], n3[0], 0.0], dtype=float)
    port_z = top_z - (CHARGER_TOP_Z_M - CHARGER_USBC_Z_M)
    port_front = np.array(
        [
            center_xy[0] + local_x[0] * CHARGER_USBC_LOCAL_X_M + n3[0] * (-CHARGER_USBC_FRONT_Y_M),
            center_xy[1] + local_x[1] * CHARGER_USBC_LOCAL_X_M + n3[1] * (-CHARGER_USBC_FRONT_Y_M),
            port_z,
        ],
        dtype=float,
    )
    inward = -n3
    tangent = local_x
    _debug(
        "charger",
        center_xy=np.round(center_xy, 4).tolist(),
        top_z=round(top_z, 4),
        normal=np.round(n3, 3).tolist(),
        port=np.round(port_front, 4).tolist(),
        plane=round(plane, 4),
        face_pts=int(len(face_pts)),
    )
    return {
        "plane_z": plane,
        "center_xy": center_xy,
        "top_z": top_z,
        "normal": n3,
        "local_x": local_x,
        "port_front": port_front,
        "port_z": port_z,
        "inward": inward,
        "tangent": tangent,
    }


def _detect_usb_c_plug_shell(obs: dict[str, Any], charger: dict[str, Any]) -> dict[str, Any] | None:
    """Locate the real metal USB-C plug shell nearest to the observed socket."""
    img = obs.get("image_path") or ""
    depth = obs.get("depth") or {}
    an = obs.get("analysis") or {}
    if not img or not depth or not an.get("ok"):
        return None
    plane = float(charger["plane_z"])
    center_xy = np.asarray(charger["center_xy"], dtype=float)
    port_front = np.asarray(charger["port_front"], dtype=float)

    pts_list = []
    for color in ("grey", "blue", "white"):
        p = _color_world_points(img, depth, color)
        if len(p):
            pts_list.append(p)
    if not pts_list:
        return None
    metal = np.concatenate(pts_list, axis=0)
    # Tabletop-height metal only, outside the charger's own footprint/face.
    keep = (
        (metal[:, 2] >= plane + 0.0025)
        & (metal[:, 2] <= plane + 0.017)
        & ((np.abs(metal[:, 0] - center_xy[0]) >= 0.044) | (np.abs(metal[:, 1] - center_xy[1]) >= 0.044))
    )
    metal = metal[keep]
    if len(metal) < 3:
        return None
    clusters = _cluster_points(metal, 0.012, min_points=3)
    best = None
    for cluster in clusters:
        ext = cluster.max(axis=0) - cluster.min(axis=0)
        if float(np.max(ext)) > 0.060:
            continue
        cen = np.median(cluster, axis=0)
        dist = float(np.linalg.norm(cen[:2] - port_front[:2]))
        if best is None or dist < best[0]:
            best = (dist, cluster)
    if best is None:
        return None
    _, shell_pts = best

    # Oriented XY footprint via PCA, then refine centre/top from the shell cloud.
    xy = shell_pts[:, :2]
    mean = xy.mean(axis=0)
    cov = np.cov((xy - mean).T)
    ev, evec = np.linalg.eigh(cov)
    major = np.asarray(evec[:, int(np.argmax(ev))], dtype=float)
    major = major / max(float(np.linalg.norm(major)), 1e-9)
    minor = np.array([-major[1], major[0]], dtype=float)
    s = (xy - mean) @ major
    t = (xy - mean) @ minor
    s0, s1 = np.percentile(s, [5.0, 95.0])
    t0, t1 = np.percentile(t, [5.0, 95.0])
    center_xy = mean + major * (0.5 * (s0 + s1)) + minor * (0.5 * (t0 + t1))
    top_z = float(np.percentile(shell_pts[:, 2], 95.0))
    shell_center = np.array([center_xy[0], center_xy[1], top_z - SHELL_HALF_HEIGHT_M], dtype=float)

    # Cable/boot is the dark mass attached on one side of the metal shell; the
    # USB-C tip points the opposite way.
    dark = _color_world_points(img, depth, "dark")
    tip_sign_set = False
    tip_dir = -major.copy()
    if len(dark):
        r2 = (dark[:, 0] - shell_center[0]) ** 2 + (dark[:, 1] - shell_center[1]) ** 2
        keep = (
            (r2 <= 0.068**2)
            & (dark[:, 2] >= plane + 0.002)
            & (dark[:, 2] <= plane + 0.018)
            & ~((np.abs(dark[:, 0] - center_xy[0]) < 0.044) & (np.abs(dark[:, 1] - center_xy[1]) < 0.044))
        )
        dpts = dark[keep]
    else:
        dpts = np.zeros((0, 3), dtype=float)
    if len(dpts) >= 3:
        cable_cen = np.median(dpts, axis=0)
        v = cable_cen[:2] - shell_center[:2]
        if float(np.linalg.norm(v)) > 0.008:
            if float(np.dot(major, v)) < 0.0:
                major = -major
                minor = np.array([-major[1], major[0]], dtype=float)
            tip_dir = -major
            tip_sign_set = True
    if not tip_sign_set:
        # Fallback: orient the tip toward the observed socket.
        v = port_front[:2] - shell_center[:2]
        if float(np.dot(major, v)) < 0.0:
            major = -major
            minor = np.array([-major[1], major[0]], dtype=float)
        tip_dir = -major
    tip_dir = np.array([tip_dir[0], tip_dir[1], 0.0], dtype=float)
    tip_dir = tip_dir / max(float(np.linalg.norm(tip_dir)), 1e-9)
    cable_dir = -tip_dir

    _debug(
        "shell",
        center=np.round(shell_center, 4).tolist(),
        top_z=round(top_z, 4),
        tip=np.round(tip_dir, 3).tolist(),
        pts=int(len(shell_pts)),
        dist_to_port=round(float(np.linalg.norm(shell_center[:2] - port_front[:2])), 4),
    )
    return {
        "center": shell_center,
        "top_z": top_z,
        "tip_dir": tip_dir,
        "cable_dir": cable_dir,
        "major": major,
        "minor": minor,
        "points": shell_pts,
    }


def POLICY(d: Any) -> tuple[bool, str]:
    """Perception-driven boot grasp and straight insertion of the real USB-C plug."""
    obs = d.observe("cam_overhead")
    if not obs.get("image_path") or not obs.get("depth"):
        return False, "overhead_observation_failed"
    charger = _detect_charger_and_port(obs)
    if charger is None:
        return False, "charger_or_usb_c_socket_not_detected"
    shell = _detect_usb_c_plug_shell(obs, charger)
    if shell is None:
        return False, "usb_c_plug_shell_not_detected"

    plane = float(charger["plane_z"])
    inward = np.asarray(charger["inward"], dtype=float)
    port_front = np.asarray(charger["port_front"], dtype=float)
    shell_center = np.asarray(shell["center"], dtype=float)
    tip_dir = np.asarray(shell["tip_dir"], dtype=float)
    cable_dir = np.asarray(shell["cable_dir"], dtype=float)

    # The plug axis must point into the observed socket; otherwise the straight
    # insertion attempt is refused rather than forcing a misaligned connector.
    align_dot = float(np.dot(tip_dir, inward))
    if align_dot < 0.80:
        return False, f"plug_axis_misaligned_with_socket:{align_dot:.2f}"

    # Grasp the real boot/cable just behind the metal shell.
    grip_target = shell_center + cable_dir * BOOT_GRIP_BACK_M + np.array([0.0, 0.0, 0.002])

    q_grasp = approach_quat(GRASP_PITCH_DEG, GRASP_YAW_DEG, GRASP_ROLL_DEG)
    adir = quat_rotate(q_grasp, [1.0, 0.0, 0.0])
    # Place the TCP (front fingertip plane) just above the tabletop while the
    # boot is centred between the pads along the approach direction.
    want_tip_z = plane + 0.0045
    s_back = max(0.0, float(grip_target[2] - want_tip_z) / max(-float(adir[2]), 1e-6))
    tcp_grasp = grip_target + s_back * np.asarray(adir, dtype=float)
    ori = {"approach_pitch_deg": GRASP_PITCH_DEG, "approach_yaw_deg": GRASP_YAW_DEG, "roll_deg": GRASP_ROLL_DEG}
    hover = [round(float(tcp_grasp[0]), 4), round(float(tcp_grasp[1]), 4), round(float(tcp_grasp[2] + 0.065), 4)]
    grasp_xyz = [round(float(v), 4) for v in tcp_grasp]
    ik_g = d.call(
        "solve_ik",
        {**d.arm_args(d.arm), "x": hover[0], "y": hover[1], "z": hover[2], **ori},
        text="Check IK for the collision-free hover above the real USB-C plug boot.",
    )
    ikd = ik_g.get("data") or {}
    if not d.ok(ik_g) or not ikd.get("converged"):
        return False, "usb_c_grasp_hover_ik_unreachable"
    joints_h = ikd.get("joint_positions_deg") or {}
    coll = d.call(
        "check_collision",
        {**d.arm_args(d.arm), "joint_positions_deg": joints_h},
        text="Verify the grasp hover configuration is collision-free.",
    )
    cd = coll.get("data") or {}
    if not d.ok(coll) or not (cd.get("supported", True) and cd.get("collision_free")):
        return False, "usb_c_grasp_hover_collision"
    if not d.set_gripper(d.arm, GRASP_OPEN_PERCENT, duration_s=0.45):
        return False, "usb_c_gripper_preopen_failed"
    mv_h = d.call(
        "move_to_joints",
        {**d.arm_args(d.arm), "positions": joints_h, "duration_s": 1.0, "timeout_s": 18.0},
        text="Move through the checked joint configuration to hover above the USB-C plug boot.",
    )
    if not d.ok(mv_h):
        return False, "usb_c_grasp_hover_failed"
    ok_d, _ = d._move_linear_candidates(d.arm, grasp_xyz, ori, max_step_m=0.004, duration_s=0.5)
    if not ok_d:
        return False, "usb_c_grasp_descend_failed"
    gr = d.call(
        "grasp_object",
        {
            **d.arm_args(d.arm),
            "target_force_n": 10.0,
            "step_percent": 4.0,
            "fine_step_percent": 1.0,
            "expected_width_m": 0.012,
            "timeout_s": 16.0,
        },
        text="Close the parallel fingers with force feedback around the real USB-C boot.",
    )
    gd = gr.get("data") or {}
    if not d.ok(gr) or gd.get("state") != "force_reached":
        return False, f"usb_c_boot_pick_failed:{gd.get('state')}"

    cur = d.call("get_tcp_pose", dict(d.arm_args()), text="Read the TCP pose while holding the real USB-C plug boot.")
    td = cur.get("data") or {}
    p_now = np.asarray(td.get("position_m") or tcp_grasp, dtype=float)

    # Target shell centre so the shell tip is seated inside the real socket.
    seat_shell_center = port_front + inward * (INSERT_TIP_DEPTH_M - SHELL_HALF_LENGTH_M)
    # Observed shell stays fixed in the gripper; translate TCP by the measured
    # difference between the desired and current observed shell centres.
    delta = seat_shell_center - shell_center
    tcp_insert = p_now + delta
    outward = -inward
    tcp_pre = tcp_insert + outward * 0.022
    z_transit = float(max(p_now[2], tcp_insert[2]) + 0.045)
    _debug(
        "plan",
        p_now=np.round(p_now, 4).tolist(),
        shell=np.round(shell_center, 4).tolist(),
        seat=np.round(seat_shell_center, 4).tolist(),
        tcp_insert=np.round(tcp_insert, 4).tolist(),
        tcp_pre=np.round(tcp_pre, 4).tolist(),
        align_dot=round(align_dot, 3),
    )

    def _lin(xyz: np.ndarray, step: float, dur: float, text: str) -> bool:
        return d.move_linear_current(
            d.arm, [round(float(v), 4) for v in xyz], max_step_m=float(step), duration_s=float(dur)
        )

    # Lift clear, transit above the port, descend in front of the socket, then
    # insert straight along the observed inward normal.
    if not _lin(np.array([p_now[0], p_now[1], z_transit]), 0.004, 0.8, "Lift the held USB-C plug clear of the table."):
        return False, "usb_c_clear_lift_failed"
    if not _lin(
        np.array([tcp_pre[0], tcp_pre[1], z_transit]),
        0.004,
        1.1,
        "Transit above the observed charger socket with the held plug.",
    ):
        return False, "usb_c_transit_above_port_failed"
    if not _lin(
        np.array([tcp_pre[0], tcp_pre[1], tcp_insert[2]]),
        0.003,
        0.8,
        "Lower the aligned plug to the observed socket entrance.",
    ):
        return False, "usb_c_descend_to_socket_failed"
    if not _lin(
        np.array([tcp_insert[0], tcp_insert[1], tcp_insert[2]]),
        0.0016,
        0.9,
        "Insert the real USB-C plug straight into the observed charger socket.",
    ):
        return False, "usb_c_insert_motion_failed"

    if not d.set_gripper(d.arm, RELEASE_OPEN_PERCENT, duration_s=0.65):
        return False, "usb_c_release_failed"
    if not _lin(
        np.array([tcp_insert[0] + outward[0] * 0.055, tcp_insert[1] + outward[1] * 0.055, tcp_insert[2]]),
        0.004,
        0.7,
        "Retract the open gripper clear of the seated plug.",
    ):
        return False, "usb_c_retract_failed"
    if not _lin(
        np.array([tcp_insert[0] + outward[0] * 0.055, tcp_insert[1] + outward[1] * 0.055, z_transit]),
        0.004,
        0.6,
        "Lift the open gripper clear after seating the plug.",
    ):
        return False, "usb_c_clear_after_release_failed"

    d.result.privileged["goal_evidence"] = {
        "socket_front_m": [round(float(v), 4) for v in port_front],
        "socket_inward": [round(float(v), 3) for v in inward],
        "plug_shell_observed_m": [round(float(v), 4) for v in shell_center],
        "plug_tip_observed_dir": [round(float(v), 3) for v in tip_dir],
        "plug_shell_target_m": [round(float(v), 4) for v in seat_shell_center],
        "grasp_axis_dot": round(align_dot, 3),
    }
    return True, ""


def VERIFIER(app: Any, task: dict[str, Any], result: Any, init_pose: dict[str, Any] | None) -> dict[str, Any]:
    """Independent post-attempt check of real plug seating in the real socket."""
    import mujoco

    eng = app.engine
    checks: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {}

    fixture_pose = _body_final_pose(eng, "fixture_01")
    plug_pose = _body_final_pose(eng, "scene_object_01")
    shell_center = _geom_world_position(eng, "scene_object_01__usb_c_shell_col")
    if fixture_pose is None or plug_pose is None or shell_center is None:
        checks.append(
            {
                "id": "usb_c_plug_seated_in_charger_socket",
                "passed": False,
                "evidence": {
                    "reason": "fixture_plug_or_shell_geometry_unavailable",
                    "fixture": fixture_pose is not None,
                    "plug": plug_pose is not None,
                    "shell": shell_center is not None,
                },
            }
        )
        return {"ok": False, "checks": checks, "metrics": metrics}

    f_pos = np.asarray(fixture_pose["position_m"], dtype=float)
    f_q = fixture_pose.get("quaternion_wxyz") or [1, 0, 0, 0]
    R_fix = quat_to_mat(f_q)
    # Real charger asset frame: USB-C opening centre at local (0.010, -0.02375,
    # 0.013), opening normal = local +Y (into brick), tangent = local +X.
    port_front = f_pos + R_fix @ np.array(
        [CHARGER_USBC_LOCAL_X_M, CHARGER_USBC_FRONT_Y_M, CHARGER_USBC_Z_M], dtype=float
    )
    inward = R_fix @ np.array([0.0, 1.0, 0.0], dtype=float)
    tangent = R_fix @ np.array([1.0, 0.0, 0.0], dtype=float)
    up = np.array([0.0, 0.0, 1.0], dtype=float)
    inward = inward / max(float(np.linalg.norm(inward)), 1e-9)
    tangent = tangent / max(float(np.linalg.norm(tangent)), 1e-9)

    shell = np.asarray(shell_center, dtype=float)
    plug_q = plug_pose.get("quaternion_wxyz") or [1, 0, 0, 0]
    tip_dir = np.asarray(quat_rotate(plug_q, [-1.0, 0.0, 0.0]), dtype=float)
    tip_dir = tip_dir / max(float(np.linalg.norm(tip_dir)), 1e-9)
    tip_world = shell + tip_dir * SHELL_HALF_LENGTH_M

    rel = tip_world - port_front
    tip_depth = float(np.dot(rel, inward))
    lateral_x = float(np.dot(rel, tangent))
    vertical = float(np.dot(rel, up))
    axis_dot = float(np.dot(tip_dir, inward))
    shell_depth = float(np.dot(shell - port_front, inward))

    # Real opening/cavity bounds from the hollow charger collision boxes.
    seated = bool(
        0.0050 <= tip_depth <= CHARGER_USBC_CAVITY_DEPTH_M + 0.0015
        and abs(lateral_x) <= 0.0075
        and abs(vertical) <= 0.0085
        and -0.002 <= shell_depth <= CHARGER_USBC_CAVITY_DEPTH_M
        and axis_dot >= 0.85
    )
    metrics.update(
        {
            "socket_front_m": [round(float(v), 4) for v in port_front],
            "socket_inward": [round(float(v), 3) for v in inward],
            "plug_shell_m": [round(float(v), 4) for v in shell],
            "plug_tip_m": [round(float(v), 4) for v in tip_world],
            "plug_tip_dir": [round(float(v), 3) for v in tip_dir],
            "insertion_depth_m": round(tip_depth, 4),
            "lateral_x_error_m": round(lateral_x, 4),
            "vertical_error_m": round(vertical, 4),
            "shell_depth_m": round(shell_depth, 4),
            "plug_axis_dot_inward": round(axis_dot, 3),
        }
    )
    checks.append(
        {
            "id": "usb_c_plug_seated_in_charger_socket",
            "passed": seated,
            "evidence": {
                "insertion_depth_m": round(tip_depth, 4),
                "depth_range_m": [0.0050, CHARGER_USBC_CAVITY_DEPTH_M + 0.0015],
                "lateral_x_error_m": round(lateral_x, 4),
                "vertical_error_m": round(vertical, 4),
                "shell_depth_m": round(shell_depth, 4),
                "plug_axis_dot_inward": round(axis_dot, 3),
            },
        }
    )

    # Real contact evidence between the cable/plug body and charger fixture.
    contacts = 0
    shell_contacts = 0
    for ci in range(int(eng.data.ncon)):
        ct = eng.data.contact[ci]
        b1 = eng._geom_body_name(ct.geom1) or ""
        b2 = eng._geom_body_name(ct.geom2) or ""
        g1 = mujoco.mj_id2name(eng.model, mujoco.mjtObj.mjOBJ_GEOM, int(ct.geom1)) or ""
        g2 = mujoco.mj_id2name(eng.model, mujoco.mjtObj.mjOBJ_GEOM, int(ct.geom2)) or ""
        pair = {b1, b2}
        if pair == {"scene_object_01", "fixture_01"}:
            contacts += 1
            if "usb_c_shell" in g1 or "usb_c_shell" in g2:
                shell_contacts += 1
    contact_ok = bool(contacts >= 1)
    metrics.update({"plug_charger_contacts": contacts, "plug_shell_charger_contacts": shell_contacts})
    checks.append(
        {
            "id": "plug_supported_in_charger_socket_by_contact",
            "passed": contact_ok,
            "evidence": {"plug_charger_contacts": contacts, "plug_shell_charger_contacts": shell_contacts},
        }
    )
    ok = bool(seated and contact_ok)
    return {"ok": ok, "checks": checks, "metrics": metrics}
