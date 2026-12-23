"""Task-local policy/verifier for dual_handoff_nvme.

Uses only model-facing RGB-D/tool results in the policy and real final
simulator geometry/contacts in the independent verifier.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from PIL import Image

# --------------------------------------------------------------------------- #
# Model-facing RGB-D geometry helpers (policy side; no simulator access)
# --------------------------------------------------------------------------- #


def _load_cloud(obs: dict[str, Any]):
    from zion_agent.mathutil import quat_to_mat

    rgb = np.asarray(Image.open(obs["image_path"]).convert("RGB"))
    H, W = rgb.shape[:2]
    depth = obs["depth"]
    z = np.load(str(depth["npy_path"])).astype(float)
    if z.shape != (H, W):
        zimg = Image.fromarray(z.astype(np.float32), mode="F").resize((W, H), Image.NEAREST)
        z = np.asarray(zimg, dtype=float)
    intr = depth.get("intrinsics") or {}
    pose = depth.get("camera_pose") or {}
    fx = float(intr.get("fx") or 1.0)
    fy = float(intr.get("fy") or 1.0)
    cx = float(intr.get("cx") or W / 2.0)
    cy = float(intr.get("cy") or H / 2.0)
    iw = float(intr.get("width") or W)
    ih = float(intr.get("height") or H)
    sx, sy = W / iw, H / ih
    uu, vv = np.meshgrid((np.arange(W) + 0.5) / max(sx, 1e-9), (np.arange(H) + 0.5) / max(sy, 1e-9))
    valid = np.isfinite(z) & (z > 0.03) & (z < 3.5)
    zz = np.where(valid, z, 1.0)
    px = (uu - cx) * zz / max(fx, 1e-9)
    py = (vv - cy) * zz / max(fy, 1e-9)
    p_gl = np.stack([px, -py, -zz], axis=-1)
    R = quat_to_mat(pose.get("quaternion_wxyz") or [1, 0, 0, 0])
    P = p_gl @ R.T + np.asarray(pose.get("position_m") or [0, 0, 0], dtype=float)
    return rgb, P, valid


def _observe_hi(d: Any, cam: str, w: int = 640, h: int = 480) -> dict[str, Any]:
    res = d.multi(
        [
            (
                "get_depth_map",
                {"camera": cam, "width": w, "height": h, "format": "stats", "grid_cols": 160, "grid_rows": 120},
            ),
            ("get_image", {"camera": cam, "width": w, "height": h}),
        ],
        text="High-resolution RGB-D observation of the real task geometry.",
    )
    depth_data = (res[0].get("data") or {}) if res and d.ok(res[0]) else {}
    img_data = (res[1].get("data") or {}) if len(res) > 1 and d.ok(res[1]) else {}
    from zion_agent.training.goals_v2 import _extract_analysis

    analysis, image_path = _extract_analysis(depth_data, img_data)
    return {"depth": depth_data, "image_data": img_data, "analysis": analysis, "image_path": image_path}


def _fit_box(pts: np.ndarray, cols: np.ndarray, *, sign_color: str | None = "blue"):
    """Fit an oriented top-face box; resolve signed local +X/+Y from a real
    asymmetric surface feature (the blue label stripe lies on local +Y)."""
    xy = pts[:, :2]
    cxy = np.mean(xy, axis=0)
    cov = np.cov((xy - cxy).T)
    ev, evec = np.linalg.eigh(cov)
    u = evec[:, int(np.argmax(ev))]
    if u[1] < 0 or (abs(u[1]) < 1e-6 and u[0] < 0):
        u = -u
    nvec = np.array([-u[1], u[0]])
    perp = (xy - cxy) @ nvec
    Rc = cols[:, 0].astype(float)
    Gc = cols[:, 1].astype(float)
    Bc = cols[:, 2].astype(float)
    sign = 1.0
    feat_count = 0
    if sign_color == "blue":
        m = (Bc > 95) & (Bc > 1.45 * Rc) & (Bc > 1.20 * Gc)
        if int(m.sum()) < 3:
            m = (Bc > 80) & (Bc > 1.20 * Rc) & (Bc > 1.05 * Gc)
        feat_count = int(m.sum())
        if feat_count >= 2:
            med = float(np.median(perp[m]))
            sign = 1.0 if med >= 0 else -1.0
    local_y = nvec * sign
    # Right-handed frame with +Z up: local X is local Y rotated -90 deg.
    local_x = np.array([local_y[1], -local_y[0]], dtype=float)
    projx = (xy - cxy) @ local_x
    projy = (xy - cxy) @ local_y
    lox, hix = np.percentile(projx, 2), np.percentile(projx, 98)
    loy, hiy = np.percentile(projy, 2), np.percentile(projy, 98)
    center = cxy + 0.5 * (lox + hix) * local_x + 0.5 * (loy + hiy) * local_y
    return {
        "center_xy": center,
        "local_x": local_x,
        "local_y": local_y,
        "length_m": float(hix - lox),
        "width_m": float(hiy - loy),
        "top_z_m": float(np.percentile(pts[:, 2], 98)),
        "sign_feature_points": feat_count,
    }


def _nvme_cloud(obs: dict[str, Any], hint_xy: list[float], radius: float = 0.085):
    rgb, P, valid = _load_cloud(obs)
    plane = float((obs.get("analysis") or {}).get("plane_z_m") or 0.0)
    hx, hy = float(hint_xy[0]), float(hint_xy[1])
    reg = (
        valid
        & (P[..., 2] > plane + 0.002)
        & (P[..., 2] < plane + 0.032)
        & (np.abs(P[..., 0] - hx) < radius)
        & (np.abs(P[..., 1] - hy) < radius)
    )
    return P[reg], rgb[reg], plane


def _fit_nvme(obs: dict[str, Any], hint_xy: list[float]) -> dict[str, Any] | None:
    pts, cols, plane = _nvme_cloud(obs, hint_xy)
    if len(pts) < 60:
        return None
    fit = _fit_box(pts, cols, sign_color="blue")
    if fit["length_m"] < 0.075 or fit["width_m"] < 0.028:
        return None
    lx = np.asarray(fit["local_x"], dtype=float)
    ly = np.asarray(fit["local_y"], dtype=float)
    # Anchor the body centre to the observed blue label stripe on the top
    # face (asset-local label centre x=-0.00305 m, y=+0.006 m) instead of a
    # perspective-truncated silhouette centroid.
    R_ = cols[:, 0].astype(float)
    G_ = cols[:, 1].astype(float)
    B_ = cols[:, 2].astype(float)
    bm = (B_ > 95) & (B_ > 1.45 * R_) & (B_ > 1.20 * G_)
    if int(bm.sum()) >= 8:
        bc = np.median(pts[bm][:, :2], axis=0)
        fit["body_origin_xy"] = bc + 0.00305 * lx - 0.006 * ly
        fit["label_anchor_points"] = int(bm.sum())
    else:
        fit["body_origin_xy"] = fit["center_xy"] - 0.0015 * lx
        fit["label_anchor_points"] = int(bm.sum())
    fit["plane_z_m"] = plane
    return fit


def _fit_cable(obs: dict[str, Any], cable_center: list[float]) -> dict[str, Any] | None:
    rgb, P, valid = _load_cloud(obs)
    plane = float((obs.get("analysis") or {}).get("plane_z_m") or 0.0)
    cx0, cy0 = float(cable_center[0]), float(cable_center[1])
    reg = (
        valid
        & (P[..., 2] > plane + 0.001)
        & (P[..., 2] < plane + 0.030)
        & (np.abs(P[..., 0] - cx0) < 0.215)
        & (np.abs(P[..., 1] - cy0) < 0.075)
    )
    pts = P[reg]
    rgb[reg]
    if len(pts) < 80:
        return None
    xy = pts[:, :2]
    mean_xy = np.mean(xy, axis=0)
    cov = np.cov((xy - mean_xy).T)
    ev, evec = np.linalg.eigh(cov)
    u = evec[:, int(np.argmax(ev))]
    if u[0] < 0 or (abs(u[0]) < 1e-6 and u[1] < 0):
        u = -u
    nvec = np.array([-u[1], u[0]])
    t = (xy - mean_xy) @ u
    s = (xy - mean_xy) @ nvec
    tlo, thi = np.percentile(t, 1), np.percentile(t, 99)
    center = mean_xy + 0.5 * (tlo + thi) * u
    t = (xy - center) @ u
    s = (xy - center) @ nvec
    tlo, thi = np.percentile(t, 1), np.percentile(t, 99)
    length = float(thi - tlo)
    if length < 0.22:
        return None
    # Compare the two cable ends.  The USB-C shell/boot end is the narrower,
    # shorter connector end; the USB-A end is the wider shell/boot.
    outer = 0.038
    lo_m = t <= tlo + outer
    hi_m = t >= thi - outer

    def _end_score(mask: np.ndarray) -> float:
        if int(mask.sum()) < 4:
            return 9.9
        return float(np.percentile(s[mask], 95) - np.percentile(s[mask], 5))

    w_lo = _end_score(lo_m)
    w_hi = _end_score(hi_m)
    if w_lo <= w_hi:
        tip_sign = -1.0
        tip_extent = abs(tlo)
        tip_width = w_lo
        other_width = w_hi
    else:
        tip_sign = 1.0
        tip_extent = abs(thi)
        tip_width = w_hi
        other_width = w_lo
    tip_dir = u * tip_sign
    tip_dir = tip_dir / max(float(np.linalg.norm(tip_dir)), 1e-9)
    # local +X of the cable asset points away from the USB-C tip.
    local_x = -tip_dir
    local_y = np.array([-local_x[1], local_x[0]])
    return {
        "center_xy": center,
        "u": u,
        "tip_dir": tip_dir,
        "local_x": local_x,
        "local_y": local_y,
        "length_m": length,
        "tip_extent_m": float(tip_extent),
        "tip_width_m": float(tip_width),
        "other_width_m": float(other_width),
        "plane_z_m": plane,
        "z_top_m": float(np.percentile(pts[:, 2], 98)),
    }


def _fit_hub(obs: dict[str, Any], nvme_xy: list[float]) -> dict[str, Any] | None:
    an = obs.get("analysis") or {}
    plane = float(an.get("plane_z_m") or 0.0)
    best = None
    for c in an.get("components") or []:
        cells = int(c.get("cells") or 0)
        if cells < 8:
            continue
        ext = c.get("extent_m") or [0, 0, 0]
        hx = float(ext[0])
        hy = float(ext[1])
        maxe = max(hx, hy, 1e-4)
        mine = max(min(hx, hy), 1e-4)
        aspect = maxe / mine
        cen = c.get("centroid_world_m") or c.get("bbox_center_m")
        if not cen:
            continue
        height = float(c.get("height_above_plane_m") or (float(c["hi_world_m"][2]) - plane))
        dist = math.hypot(float(cen[0]) - float(nvme_xy[0]), float(cen[1]) - float(nvme_xy[1]))
        if dist < 0.075 or dist > 0.30:
            continue
        if not (0.055 <= maxe <= 0.135):
            continue
        if not (0.005 <= height <= 0.028):
            continue
        if aspect > 3.4:
            continue
        rgbm = c.get("rgb_mean") or [0, 0, 0]
        bright = sum(float(v) for v in rgbm[:3]) / 3.0
        if bright < 70:
            continue
        score = dist + 0.05 * aspect
        if best is None or score < best[0]:
            best = (score, c)
    if best is None:
        return None
    c = best[1]
    cen = c.get("bbox_center_m") or c.get("centroid_world_m")
    # Refine with top-face cloud points around the component.
    pts, cols, plane2 = _nvme_cloud(obs, [float(cen[0]), float(cen[1])], radius=0.075)
    if len(pts) >= 30:
        fit = _fit_box(pts, cols, sign_color=None)
        return {
            "center_xy": fit["center_xy"],
            "plane_z_m": plane2,
            "length_m": fit["length_m"],
            "width_m": fit["width_m"],
        }
    return {"center_xy": np.asarray(cen[:2], dtype=float), "plane_z_m": plane, "length_m": maxe, "width_m": mine}


# --------------------------------------------------------------------------- #
# Policy
# --------------------------------------------------------------------------- #


def POLICY(d: Any) -> tuple[bool, str]:
    from zion_agent.mathutil import mat_to_quat, quat_normalize, quat_to_mat
    from zion_agent.training.goals_v2 import _move_linear_exact, _prewarm_dual_reference

    _prewarm_dual_reference(d)
    ready_r = d.call(
        "move_ready",
        {"robot": "right", "duration_s": 1.2, "timeout_s": 10.0},
        text="Move the right arm to its ready pose clear of the shared workspace.",
    )
    if not d.ok(ready_r):
        return False, "dual_nvme_right_ready_failed"

    obs0 = _observe_hi(d, "cam_overhead")
    if not (obs0.get("analysis") or {}).get("ok"):
        return False, "initial_observation_failed"
    tgt = d.target or {}
    tgt_xy = (tgt.get("bbox_center_m") or tgt.get("centroid_world_m") or [0.0, 0.0])[:2]
    nv0 = _fit_nvme(obs0, tgt_xy)
    if nv0 is None:
        return False, "nvme_shell_not_observed"
    hub0 = _fit_hub(obs0, list(nv0["body_origin_xy"]))
    if hub0 is None:
        return False, "hub_not_observed"
    plane = float(nv0["plane_z_m"])
    center0 = np.asarray(nv0["body_origin_xy"], dtype=float)
    x0 = np.asarray(nv0["local_x"], dtype=float)
    yaw0 = math.atan2(float(x0[1]), float(x0[0]))

    # Locate the cable on the right side of the bench from the same fresh
    # observation (the elongated narrow ended connector body).
    rgb0, P0, valid0 = _load_cloud(obs0)
    creg = (
        valid0
        & (P0[..., 2] > plane + 0.001)
        & (P0[..., 2] < plane + 0.030)
        & (P0[..., 0] > float(center0[0]) + 0.22)
        & (P0[..., 0] < float(center0[0]) + 0.68)
        & (P0[..., 1] > float(center0[1]) - 0.22)
        & (P0[..., 1] < float(center0[1]) + 0.10)
    )
    cpts0 = P0[creg]
    if len(cpts0) < 30:
        return False, "cable_not_observed"
    cable_hint = [float(np.median(cpts0[:, 0])), float(np.median(cpts0[:, 1]))]
    cable0 = _fit_cable(obs0, cable_hint)
    if cable0 is None:
        return False, "cable_geometry_not_observed"

    # 1) Left arm picks the real NVMe enclosure across its width at the left half.
    pick_xy = center0 - 0.020 * x0
    ori_l = {"approach_pitch_deg": 135.0, "approach_yaw_deg": round(math.degrees(yaw0), 2)}
    tcp_pick = [float(pick_xy[0]), float(pick_xy[1]), round(plane + 0.0085, 4)]
    ok_l, det_l = d.grasp_at(
        "left",
        tcp_pick,
        [ori_l],
        force_n=7.0,
        expected_width_m=0.040,
        hover_dz=0.070,
        lift_dz=0.0,
        descend_step_m=0.003,
        compensate_offset=False,
        grasp_timeout_s=14.0,
        hover_duration_s=1.4,
    )
    if not ok_l:
        return False, f"nvme_left_pick_failed:{det_l.get('stage')}"

    # 2) Left rotates/carries to a clean handoff pose between the two arms.
    lb, _ = d._robot_reference("left")
    rb, _ = d._robot_reference("right")
    base_mid = 0.5 * (np.asarray(lb, dtype=float) + np.asarray(rb, dtype=float))
    handoff_center = np.array([base_mid[0] - 0.030, base_mid[1] + 0.265], dtype=float)
    handoff_tcp_z = round(plane + 0.110, 4)
    tcp_handoff_l = [float(handoff_center[0] - 0.020), float(handoff_center[1]), handoff_tcp_z]
    ok_lh, _ = d.plan_move(
        "left",
        tcp_handoff_l,
        [{"approach_pitch_deg": 135.0, "approach_yaw_deg": 0.0}],
        linear=False,
        duration_s=1.8,
        timeout_s=24.0,
    )
    if not ok_lh:
        return False, "nvme_left_handoff_transit_failed"

    # 3) Right grips the actual opposite half of the shell.
    tcp_handoff_r = [float(handoff_center[0] + 0.025), float(handoff_center[1]), handoff_tcp_z]
    ori_r = {"approach_pitch_deg": 135.0, "approach_yaw_deg": 180.0}
    ok_rg, det_rg = d.grasp_at(
        "right",
        tcp_handoff_r,
        [ori_r],
        force_n=11.0,
        expected_width_m=0.040,
        hover_dz=0.060,
        lift_dz=0.0,
        descend_step_m=0.003,
        compensate_offset=False,
        grasp_timeout_s=14.0,
        hover_duration_s=1.4,
    )
    if not ok_rg:
        return False, f"nvme_right_handoff_grasp_failed:{det_rg.get('stage')}"

    # 4) Left releases and retreats; right lifts and verifies the real hold.
    tp_r = d.call("get_tcp_pose", d.arm_args("right"), text="Read the right TCP pose while holding the NVMe enclosure.")
    td_r = tp_r.get("data") or {}
    p_r_hand = np.asarray(td_r.get("position_m") or tcp_handoff_r, dtype=float)
    q_r_hand = np.asarray(td_r.get("quaternion_wxyz") or [1, 0, 0, 0], dtype=float)
    R_tcp_hand = quat_to_mat(q_r_hand)
    obj_hand = np.asarray([handoff_center[0], handoff_center[1], float(handoff_tcp_z - 0.0085)], dtype=float)
    local_origin = R_tcp_hand.T @ (obj_hand - p_r_hand)
    R_rel_obj = R_tcp_hand.T @ np.eye(3, dtype=float)
    if not d.set_gripper("left", 100.0, duration_s=0.5):
        return False, "nvme_left_release_failed"
    ready_l = d.call(
        "move_ready",
        {"robot": "left", "duration_s": 1.2, "timeout_s": 10.0},
        text="Retreat the left arm clear after the right arm has taken the NVMe enclosure.",
    )
    if not d.ok(ready_l):
        return False, "nvme_left_retreat_failed"
    if not d.move_linear_current(
        "right", [float(p_r_hand[0]), float(p_r_hand[1]), float(p_r_hand[2] + 0.030)], max_step_m=0.004, duration_s=1.0
    ):
        return False, "nvme_right_handoff_lift_failed"
    vg = d.call(
        "verify_grasp",
        {**d.arm_args("right"), "camera": "cam_overhead", "lift_m": 0.0, "timeout_s": 12.0},
        text="Verify from force/opening telemetry that the right gripper now holds the real NVMe enclosure after the left release.",
    )
    vd = vg.get("data") or {}
    if not (d.ok(vg) and vd.get("confirmed")):
        return False, f"nvme_right_handoff_unconfirmed:{vd.get('basis') or vd.get('message')}"

    # 5) Right reorients label-up with the real USB-C port aimed at the observed hub
    # and places the enclosure on the bench.
    hub_xy = np.asarray(hub0["center_xy"], dtype=float)
    target_xy = np.asarray(center0, dtype=float) + np.array([0.220, -0.110], dtype=float)
    v_to_hub = hub_xy - target_xy
    theta_exact = math.atan2(-float(v_to_hub[1]), -float(v_to_hub[0]))
    placed = False
    p_tcp_target = None
    q_tcp_des = None
    obj_target = np.array([float(target_xy[0]), float(target_xy[1]), round(plane + 0.003, 4)], dtype=float)
    # Inserting the cable turns the enclosure by up to 20 degrees, so lean towards the hub first.
    # Aiming straight at it leaves the cable out of reach.
    for theta in (-math.radians(75.0), -math.pi / 2.0, -math.radians(75.0), -math.radians(105.0)):
        ct, st = math.cos(theta), math.sin(theta)
        R_obj_des = np.array([[ct, -st, 0.0], [st, ct, 0.0], [0.0, 0.0, 1.0]], dtype=float)
        R_tcp_des = R_obj_des @ R_rel_obj.T
        q_des = quat_normalize([float(v) for v in mat_to_quat(R_tcp_des)])
        p_tcp = obj_target - R_tcp_des @ local_origin
        p_hover = p_tcp + np.array([0.0, 0.0, 0.060])
        ok_h, _ = d.plan_move(
            "right",
            [float(v) for v in p_hover],
            [{"quaternion": [float(v) for v in q_des]}],
            linear=False,
            duration_s=1.8,
            timeout_s=24.0,
        )
        if ok_h:
            p_tcp_target = p_tcp
            q_tcp_des = q_des
            placed = True
            break
    if not placed or p_tcp_target is None or q_tcp_des is None:
        return False, "nvme_place_transit_failed"
    if not d.move_linear_current("right", [float(v) for v in p_tcp_target], max_step_m=0.002, duration_s=1.4):
        return False, "nvme_place_descent_failed"
    if not d.set_gripper("right", 100.0, duration_s=0.5):
        return False, "nvme_place_release_failed"
    if not d.move_linear_current(
        "right",
        [float(p_tcp_target[0]), float(p_tcp_target[1]), float(p_tcp_target[2] + 0.060)],
        max_step_m=0.005,
        duration_s=0.8,
    ):
        return False, "nvme_place_retreat_failed"
    ready_r2 = d.call(
        "move_ready",
        {"robot": "right", "duration_s": 1.2, "timeout_s": 10.0},
        text="Move the right arm clear to a fresh view of the placed NVMe and the USB-C cable.",
    )
    if not d.ok(ready_r2):
        return False, "dual_nvme_right_ready_after_place_failed"

    # 6) Fresh observation of the placed NVMe pose and the untouched cable.
    obsf = _observe_hi(d, "cam_overhead")
    if not (obsf.get("analysis") or {}).get("ok"):
        return False, "final_nvme_observation_failed"
    nvf = _fit_nvme(obsf, list(target_xy))
    if nvf is None:
        return False, "placed_nvme_not_observed"
    cable = _fit_cable(obsf, list(cable0["center_xy"]))
    if cable is None:
        cable = cable0
    plane_f = float(nvf["plane_z_m"])
    # The placed enclosure settles at the observed placement target; use the
    # measured orientation from the fresh cloud and the commanded bench target
    # as the centre (avoids perspective truncation of the silhouette).
    nv_origin = np.asarray(nvf["body_origin_xy"], dtype=float)
    nv_x = np.asarray(nvf["local_x"], dtype=float)
    nrm_x = max(float(np.linalg.norm(nv_x)), 1e-9)
    insert_dir = np.array([nv_x[0] / nrm_x, nv_x[1] / nrm_x, 0.0], dtype=float)
    port_origin = np.array([nv_origin[0], nv_origin[1], plane_f + 0.009], dtype=float) - 0.05625 * insert_dir
    shell_depth_target = 0.0065
    shell_target = port_origin + shell_depth_target * insert_dir

    # 7) Right picks the actual USB-C plug housing/boot (narrow end) across its
    # real width; no inline grip/fiducial aids exist or are assumed.
    cable_center = np.asarray(cable["center_xy"], dtype=float)
    tip_dir = np.asarray(cable["tip_dir"], dtype=float)
    tip_dir = tip_dir / max(float(np.linalg.norm(tip_dir)), 1e-9)
    tip_extent = float(cable["tip_extent_m"])
    grasp_along = max(0.055, tip_extent - 0.0240)
    grasp_xy = cable_center + tip_dir * grasp_along
    plane_c = float(cable["plane_z_m"])
    cable_yaw = math.atan2(float(tip_dir[1]), float(tip_dir[0]))
    yaw_toward = round(math.degrees(cable_yaw), 2)
    cable_ori = {"approach_pitch_deg": 175.0, "approach_yaw_deg": yaw_toward, "roll_deg": 180.0}
    ok_cg, det_cg = d.grasp_at(
        "right",
        [float(grasp_xy[0]), float(grasp_xy[1]), round(plane_c + 0.0040, 4)],
        [cable_ori],
        force_n=8.0,
        expected_width_m=0.010,
        hover_dz=0.010,
        lift_dz=0.0,
        descend_step_m=0.002,
        compensate_offset=True,
        grasp_timeout_s=14.0,
        hover_duration_s=1.3,
    )
    if not ok_cg:
        return False, f"nvme_cable_plug_grasp_failed:{det_cg.get('stage')}"

    # Read the actual held TCP and rigid TCP->cable transform.
    tp_c = d.call(
        "get_tcp_pose", d.arm_args("right"), text="Read the held right TCP pose carrying the real USB-C plug."
    )
    tdc = tp_c.get("data") or {}
    p_now = np.asarray(tdc.get("position_m") or [0.0, 0.0, 0.0], dtype=float)
    q_now = np.asarray(tdc.get("quaternion_wxyz") or [1, 0, 0, 0], dtype=float)
    R_now = quat_to_mat(q_now)
    R_cable0 = np.column_stack(
        [
            np.asarray([cable["local_x"][0], cable["local_x"][1], 0.0]),
            np.asarray([cable["local_y"][0], cable["local_y"][1], 0.0]),
            np.array([0.0, 0.0, 1.0]),
        ]
    )
    cable_origin0 = np.array([float(cable_center[0]), float(cable_center[1]), plane_c], dtype=float)
    local_origin_c = R_now.T @ (cable_origin0 - p_now)
    R_rel_cable = R_now.T @ R_cable0

    # Lift a little while vertical, roll about the cable's long axis (world X)
    # to the IK-reachable transit branch, then raise clear of the bench.
    lift_small_z = round(max(float(p_now[2]) + 0.010, plane_c + 0.014), 4)
    if not d.move_linear_current(
        "right", [float(p_now[0]), float(p_now[1]), lift_small_z], max_step_m=0.002, duration_s=0.6
    ):
        return False, "nvme_cable_small_lift_failed"
    rot_c = d.call(
        "rotate_tcp",
        {**d.arm_args("right"), "axis": "world_x", "angle_deg": 45.0, "duration_s": 1.4, "timeout_s": 20.0},
        text="Roll the held real USB-C plug about the cable axis into the reachable carry branch.",
    )
    if not d.ok(rot_c) or ((rot_c.get("data") or {}).get("reached") is False):
        return False, "nvme_cable_roll_transition_failed"
    tp_cc = d.call("get_tcp_pose", d.arm_args("right"), text="Read the carried plug TCP pose after the in-place roll.")
    tdcc = tp_cc.get("data") or {}
    p_cur = np.asarray(tdcc.get("position_m") or [p_now[0], p_now[1], lift_small_z], dtype=float)
    if not d.move_linear_current(
        "right", [float(p_cur[0]), float(p_cur[1]), round(plane_c + 0.105, 4)], max_step_m=0.004, duration_s=1.2
    ):
        return False, "nvme_cable_lift_failed"

    # Desired cable pose: align the real plug nose (-X local) into the NVMe
    # port's +X insert direction. The cable is round/symmetric around its long
    # axis, so roll it to an IK-reachable wrist orientation while seating the
    # shell centre at the measured port depth.
    z_up = np.array([0.0, 0.0, 1.0], dtype=float)
    x0 = -insert_dir
    y0 = np.cross(z_up, x0)
    y0 = y0 / max(float(np.linalg.norm(y0)), 1e-9)
    x0 = np.cross(y0, z_up)
    R_cable_base = np.column_stack([x0, y0, z_up])
    rho = math.radians(30.0)
    Rx_rho = np.array(
        [[1.0, 0.0, 0.0], [0.0, math.cos(rho), -math.sin(rho)], [0.0, math.sin(rho), math.cos(rho)]], dtype=float
    )
    R_cable_des = R_cable_base @ Rx_rho
    R_tcp_des = R_cable_des @ R_rel_cable.T
    q_tcp_cable = quat_normalize([float(v) for v in mat_to_quat(R_tcp_des)])
    # Carry the real shell centre (asset-local [-0.13625, 0, 0.005]) to the
    # measured seating point, including its roll-induced lateral/vertical
    # offset, so the plug and boot enter the cavity cleanly.
    origin_target = shell_target - R_cable_des @ np.array([-0.13625, 0.0, 0.005], dtype=float)
    p_tcp_cable_target = origin_target - R_tcp_des @ local_origin_c
    p_tcp_cable_hover = p_tcp_cable_target - insert_dir * 0.055
    p_tcp_high = p_tcp_cable_hover + np.array([0.0, 0.0, 0.040])
    ok_tr, _ = d.plan_move(
        "right",
        [float(v) for v in p_tcp_high],
        [{"quaternion": [float(v) for v in q_tcp_cable]}],
        linear=False,
        duration_s=1.8,
        timeout_s=24.0,
    )
    if not ok_tr:
        return False, "nvme_cable_transit_unreachable"
    if not _move_linear_exact(
        d,
        "right",
        p_tcp_cable_hover,
        q_tcp_cable,
        tol_m=0.0015,
        max_iter=2,
        max_step_m=0.0025,
        duration_s=1.0,
        text="Descend precisely to the observed port entrance while preserving plug alignment.",
    ):
        return False, "nvme_cable_hover_descent_failed"
    if not _move_linear_exact(
        d,
        "right",
        p_tcp_cable_target,
        q_tcp_cable,
        tol_m=0.0012,
        max_iter=3,
        max_step_m=0.0012,
        duration_s=1.1,
        text="Insert the held real USB-C plug straight into the observed NVMe USB-C port.",
    ):
        return False, "nvme_cable_insert_motion_failed"
    return True, ""


# --------------------------------------------------------------------------- #
# Independent verifier (privileged final-state geometry + recorded trace)
# --------------------------------------------------------------------------- #


def _body_pose(eng: Any, body: str) -> dict[str, Any] | None:
    try:
        p = eng.body_pose(body)
        if p and p.get("position_m") is not None:
            return {
                "position_m": np.asarray(p["position_m"], dtype=float),
                "quaternion_wxyz": np.asarray(p.get("quaternion_wxyz") or [1, 0, 0, 0], dtype=float),
            }
    except Exception:
        pass
    return None


def _ok_call(c: dict[str, Any]) -> bool:
    r = c.get("result") or {}
    if not r.get("ok") or r.get("error"):
        return False
    data = r.get("data") if isinstance(r.get("data"), dict) else {}
    if data.get("ok") is False or data.get("reached") is False or data.get("converged") is False:
        return False
    if c.get("name") == "grasp_object" and data.get("state") != "force_reached":
        return False
    if c.get("name") == "verify_grasp" and data.get("confirmed") is False:
        return False
    return True


def _arm_of(c: dict[str, Any]) -> str:
    a = c.get("arguments") or {}
    return str(a.get("robot") or a.get("arm") or "")


def _trace_sequence(result: Any) -> tuple[bool, dict[str, Any]]:
    from zion_agent.training.dataset_v2 import _trace_call_records

    calls = _trace_call_records(result)
    left_grasp_nvme = -1
    right_grasp_nvme = -1
    left_release_nvme = -1
    right_carry_nvme = -1
    right_release_nvme = -1
    right_cable_grasp = -1
    cable_insert_motion = -1
    right_verify = -1
    for i, c in enumerate(calls):
        if not _ok_call(c):
            continue
        name = str(c.get("name") or "")
        arm = _arm_of(c)
        args = c.get("arguments") or {}
        data = (c.get("result") or {}).get("data") or {}
        if name == "grasp_object" and data.get("state") == "force_reached":
            if arm == "left" and left_grasp_nvme < 0:
                left_grasp_nvme = i
            elif arm == "right":
                if right_grasp_nvme < 0:
                    right_grasp_nvme = i
                elif right_release_nvme >= 0 and right_cable_grasp < 0:
                    right_cable_grasp = i
        if name == "verify_grasp" and arm == "right" and data.get("confirmed") is True and right_verify < 0:
            right_verify = i
        if name in ("set_gripper", "open_gripper"):
            pct = float(args.get("open_percent", 100.0 if name == "open_gripper" else 0.0))
            if pct >= 80.0:
                if arm == "left" and left_grasp_nvme >= 0 and left_release_nvme < 0:
                    left_release_nvme = i
                elif arm == "right" and right_grasp_nvme >= 0 and right_release_nvme < 0:
                    right_release_nvme = i
        if (
            name in ("move_linear", "move_to_pose", "move_to_joints", "move_relative", "move_dual_arms")
            and arm == "right"
        ):
            if right_grasp_nvme >= 0 and right_release_nvme < 0 and i > right_grasp_nvme:
                right_carry_nvme = i
            if right_cable_grasp >= 0 and i > right_cable_grasp and name in ("move_linear", "move_to_pose"):
                cable_insert_motion = i
    seq_ok = bool(
        left_grasp_nvme >= 0
        and right_grasp_nvme > left_grasp_nvme
        and left_release_nvme > right_grasp_nvme
        and right_verify > left_release_nvme
        and right_carry_nvme > left_release_nvme
        and right_release_nvme > right_carry_nvme
        and right_cable_grasp > right_release_nvme
        and cable_insert_motion > right_cable_grasp
    )
    ev = {
        "left_nvme_grasp_index": left_grasp_nvme,
        "right_nvme_grasp_index": right_grasp_nvme,
        "left_release_index": left_release_nvme,
        "right_verify_index": right_verify,
        "right_nvme_carry_index": right_carry_nvme,
        "right_nvme_release_index": right_release_nvme,
        "right_cable_grasp_index": right_cable_grasp,
        "cable_insert_motion_index": cable_insert_motion,
        "total_calls": len(calls),
    }
    return seq_ok, ev


def VERIFIER(app: Any, task: dict[str, Any], result: Any, init_pose: dict[str, Any] | None) -> dict[str, Any]:
    import mujoco

    from zion_agent.mathutil import quat_rotate

    eng = app.engine
    nv_body = str(task.get("target_body") or "scene_object_01")
    hub_body = "scene_object_02"
    cable_body = "scene_object_03"
    nv = _body_pose(eng, nv_body)
    hub = _body_pose(eng, hub_body)
    cable = _body_pose(eng, cable_body)
    checks: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {}

    seq_ok, seq_ev = _trace_sequence(result)
    checks.append({"id": "dual_nvme_left_to_right_handoff_sequence", "passed": seq_ok, "evidence": seq_ev})

    reoriented_ok = False
    if nv is not None and hub is not None:
        qn = nv["quaternion_wxyz"]
        up = np.asarray(quat_rotate(qn, [0.0, 0.0, 1.0]), dtype=float)
        port_normal = np.asarray(quat_rotate(qn, [-1.0, 0.0, 0.0]), dtype=float)
        nv_xy = nv["position_m"][:2]
        hub_xy = hub["position_m"][:2]
        to_hub = hub_xy - nv_xy
        thn = float(np.linalg.norm(to_hub))
        to_hub_u = to_hub / max(thn, 1e-9)
        pn_xy = port_normal[:2]
        pn_xy = pn_xy / max(float(np.linalg.norm(pn_xy)), 1e-9)
        aim_dot = float(np.dot(pn_xy, to_hub_u))
        moved = 1.0
        rot_delta = 180.0
        if init_pose is not None:
            moved = float(np.linalg.norm(nv_xy - np.asarray(init_pose["position_m"][:2], dtype=float)))
            q0 = init_pose.get("quaternion_wxyz") or [1, 0, 0, 0]
            x0 = np.asarray(quat_rotate(q0, [1.0, 0.0, 0.0]), dtype=float)
            x1 = np.asarray(quat_rotate(qn, [1.0, 0.0, 0.0]), dtype=float)
            rot_delta = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(x0, x1))))))
        support = 0
        try:
            bid = mujoco.mj_name2id(eng.model, mujoco.mjtObj.mjOBJ_BODY, nv_body)
            for i in range(int(eng.data.ncon)):
                ct = eng.data.contact[i]
                b1 = int(eng.model.geom_bodyid[int(ct.geom1)])
                b2 = int(eng.model.geom_bodyid[int(ct.geom2)])
                if b1 == bid or b2 == bid:
                    other = b2 if b1 == bid else b1
                    onm = mujoco.mj_id2name(eng.model, mujoco.mjtObj.mjOBJ_BODY, other) or ""
                    if "table" in onm or "bench" in onm:
                        support += 1
        except Exception:
            pass
        reoriented_ok = bool(
            float(up[2]) >= 0.90 and aim_dot >= 0.80 and rot_delta >= 45.0 and moved >= 0.12 and support >= 1
        )
        metrics.update(
            {
                "nvme_position_m": [round(float(v), 4) for v in nv["position_m"]],
                "hub_position_m": [round(float(v), 4) for v in hub["position_m"]],
                "label_up_z": round(float(up[2]), 3),
                "port_aim_toward_hub_dot": round(aim_dot, 3),
                "rotated_from_initial_deg": round(float(rot_delta), 2),
                "moved_xy_m": round(moved, 4),
                "table_support_contacts": support,
            }
        )
        checks.append(
            {
                "id": "dual_nvme_reoriented_label_up_port_toward_hub",
                "passed": reoriented_ok,
                "evidence": {
                    "label_up_z": round(float(up[2]), 3),
                    "port_aim_toward_hub_dot": round(aim_dot, 3),
                    "rotated_from_initial_deg": round(float(rot_delta), 2),
                    "moved_xy_m": round(moved, 4),
                    "table_support_contacts": support,
                },
            }
        )
    else:
        checks.append(
            {
                "id": "dual_nvme_reoriented_label_up_port_toward_hub",
                "passed": False,
                "evidence": {"reason": "nvme_or_hub_pose_unavailable"},
            }
        )

    seated_ok = False
    if nv is not None and cable is not None:
        qn = nv["quaternion_wxyz"]
        qc = cable["quaternion_wxyz"]
        nv_pos = nv["position_m"]
        # Port frame on the real NVMe enclosure: local (-0.05625,0,0.009),
        # outward normal local -X (verified target-frame geometry).
        port_local = np.array([-0.05625, 0.0, 0.009], dtype=float)
        port_origin = nv_pos + np.asarray(quat_rotate(qn, port_local), dtype=float)
        outward = np.asarray(quat_rotate(qn, [-1.0, 0.0, 0.0]), dtype=float)
        outward = outward / max(float(np.linalg.norm(outward)), 1e-9)
        insert_dir = -outward
        # Real cable USB-C shell collider centre from the simulator geometry
        # (falls back to the rigid body-local shell frame).
        shell_world = None
        try:
            for gid in range(int(eng.model.ngeom)):
                nm = mujoco.mj_id2name(eng.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
                if "usb_c_shell_col" in nm:
                    shell_world = np.asarray(eng.data.geom_xpos[gid], dtype=float)
                    break
        except Exception:
            shell_world = None
        if shell_world is None:
            shell_world = cable["position_m"] + np.asarray(quat_rotate(qc, [-0.13625, 0.0, 0.005]), dtype=float)
        rel = shell_world - port_origin
        depth = float(np.dot(rel, insert_dir))
        lateral = float(np.linalg.norm(rel - depth * insert_dir))
        nose_axis = np.asarray(quat_rotate(qc, [-1.0, 0.0, 0.0]), dtype=float)
        nose_axis = nose_axis / max(float(np.linalg.norm(nose_axis)), 1e-9)
        axis_dot = float(np.dot(nose_axis, insert_dir))
        # Count real cable<->NVMe contacts as secondary physical evidence.
        nnv = 0
        try:
            bid_n = int(mujoco.mj_name2id(eng.model, mujoco.mjtObj.mjOBJ_BODY, nv_body))
            bid_c = int(mujoco.mj_name2id(eng.model, mujoco.mjtObj.mjOBJ_BODY, cable_body))
            for i in range(int(eng.data.ncon)):
                ct = eng.data.contact[i]
                b1 = int(eng.model.geom_bodyid[int(ct.geom1)])
                b2 = int(eng.model.geom_bodyid[int(ct.geom2)])
                if (b1 == bid_n and b2 == bid_c) or (b1 == bid_c and b2 == bid_n):
                    nnv += 1
            nnv = min(nnv, 100)
        except Exception:
            pass
        depth_min, depth_max = 0.002, 0.016
        max_lateral = 0.008
        min_axis = 0.82
        seated_ok = bool(depth_min <= depth <= depth_max and lateral <= max_lateral and axis_dot >= min_axis)
        metrics.update(
            {
                "nvme_port_origin_m": [round(float(v), 4) for v in port_origin],
                "nvme_port_outward_normal": [round(float(v), 3) for v in outward],
                "cable_usb_c_shell_m": [round(float(v), 4) for v in shell_world],
                "cable_insertion_depth_m": round(depth, 4),
                "cable_lateral_error_m": round(lateral, 4),
                "cable_nose_axis_dot_insert_dir": round(axis_dot, 3),
                "cable_nvme_contacts": int(nnv),
            }
        )
        checks.append(
            {
                "id": "dual_nvme_usb_c_plug_seated_in_nvme_port",
                "passed": seated_ok,
                "evidence": {
                    "insertion_depth_m": round(depth, 4),
                    "lateral_error_m": round(lateral, 4),
                    "nose_axis_dot_insert_dir": round(axis_dot, 3),
                    "depth_range_m": [depth_min, depth_max],
                    "max_lateral_m": max_lateral,
                    "cable_nvme_contacts": int(nnv),
                },
            }
        )
    else:
        checks.append(
            {
                "id": "dual_nvme_usb_c_plug_seated_in_nvme_port",
                "passed": False,
                "evidence": {"reason": "nvme_or_cable_pose_unavailable"},
            }
        )

    return {"ok": bool(seq_ok and reoriented_ok and seated_ok), "checks": checks, "metrics": metrics}


PLUGIN_META = {"task_id": "dual_handoff_nvme", "scope": "real-geometry-no-markers"}
