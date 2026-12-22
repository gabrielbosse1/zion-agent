"""Task-local policy/verifier for ``upgrade_hh_pour`` (bottle pour into mug).

The scene uses the real procedural blue water bottle (``bottle_water``) and the
real ceramic mug (``ceramic_mug``) with no coloured debug blocks, grip
markers or target-frame artefacts.  The policy therefore observes the actual
bottle body/cap and mug from model-facing RGB-D observations only, grasps the
bottle barrel with the force-aware parallel gripper, carries and tilts it over
the observed mug, then returns and releases it upright at its starting spot.

The independent verifier reconstructs the held bottle pose at each recorded
``get_tcp_pose`` after the successful ``grasp_object`` using the initial bottle
pose and the bottle's real asset geometry (barrel axis, cap/mouth height,
0.234 m; barrel radius 0.032 m), then checks the final physics state.  It never
reads policy-private ``goal_evidence``.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np

BOTTLE_BODY = "scene_object_01"
MUG_BODY = "scene_object_02"
# Real asset geometry (library/objects/bottle_water/object.xml):
# barrel cylinder radius 0.032 m (z 0..0.18), neck/shoulder, cap top z=0.234 m.
BOTTLE_HEIGHT_M = 0.234
BOTTLE_RADIUS_M = 0.032
# Real asset geometry (library/objects/ceramic_mug/object.xml / body.obj):
# body radius 0.041 m, rim/mesh top z=0.092 m.
MUG_HEIGHT_M = 0.092
MUG_RIM_RADIUS_M = 0.041

MIN_TILT_DEG = 30.0
MAX_OVER_MUG_XY_M = MUG_RIM_RADIUS_M


# --------------------------------------------------------------------------- #
# Observation helpers (RGB-D only; no engine state or ground truth)
# --------------------------------------------------------------------------- #


def _component_bounds(sel: dict[str, Any], margin: float = 0.02) -> tuple[np.ndarray, np.ndarray]:
    lo = np.asarray(sel.get("lo_world_m") or [0, 0, 0], dtype=float) - margin
    hi = np.asarray(sel.get("hi_world_m") or [0, 0, 0], dtype=float) + margin
    return lo, hi


def _fit_vertical_cylinder_center(
    points: np.ndarray, initial_xy: list[float], expected_radius: float
) -> tuple[np.ndarray, float]:
    """Fit the XY axis of a vertical cylinder barrel to RGB-D world points.

    Runs a small Gauss-Newton refinement on the centre circle distance residual,
    trimming points whose radius deviates strongly from the expected barrel
    radius.  Returns ``(centre_xy, median_radius)``; falls back to the initial
    estimate when there is not enough support.
    """
    c = np.asarray(initial_xy, dtype=float)
    pts = np.asarray(points, dtype=float)
    if len(pts) < 12:
        return c, float(expected_radius)
    inl = np.ones(len(pts), dtype=bool)
    for _ in range(20):
        p = pts[inl]
        if len(p) < 8:
            break
        rel = p[:, :2] - c
        r = np.linalg.norm(rel, axis=1)
        good = r > 1e-5
        if int(good.sum()) < 8:
            break
        rel, r = rel[good], r[good]
        r_mean = float(r.mean())
        J = np.column_stack([-rel[:, 0] / r, -rel[:, 1] / r, -np.ones(len(r))])
        try:
            delta, *_ = np.linalg.lstsq(J, -(r - r_mean), rcond=None)
        except Exception:
            break
        step = np.asarray(delta[:2], dtype=float)
        if not np.all(np.isfinite(step)):
            break
        c = c + step
        all_r = np.linalg.norm(pts[:, :2] - c, axis=1)
        inl = np.abs(all_r - float(expected_radius)) <= 0.008
        if float(np.linalg.norm(step)) < 1e-5:
            break
    radii = np.linalg.norm(pts[:, :2] - c, axis=1)
    near = radii[np.abs(radii - float(expected_radius)) <= 0.010]
    median_r = float(np.median(near)) if len(near) >= 8 else float(expected_radius)
    return c, median_r


def _observe_bottle_and_mug(d: Any) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Locate the real bottle barrel/cap and ceramic mug from RGB-D views."""
    from zion_agent.training.dataset_v2 import select_target
    from zion_agent.training.goals_v2 import _color_world_points

    cameras = ["cam_overhead"]
    for cam in list(d.task.get("cameras") or []):
        if cam not in cameras:
            cameras.append(cam)

    bottle: dict[str, Any] | None = None
    mug: dict[str, Any] = {}
    for cam in cameras:
        obs = d.observe(cam, depth_grid=(160, 120))
        an = obs.get("analysis") or {}
        if not an.get("ok") or not obs.get("image_path") or not obs.get("depth"):
            continue
        if bottle is None:
            sel = select_target(
                an, {"color": "blue", "color_min": 0.10, "max_extent": 0.17, "min_cells": 4, "rank": "highest"}
            )
            if sel is not None:
                plane_z = float(an.get("plane_z_m") or 0.0)
                lo, hi = _component_bounds(sel, margin=0.025)
                pts = _color_world_points(obs["image_path"], obs["depth"], "blue")
                if len(pts):
                    pts = pts[
                        (pts[:, 0] >= lo[0])
                        & (pts[:, 0] <= hi[0])
                        & (pts[:, 1] >= lo[1])
                        & (pts[:, 1] <= hi[1])
                        & (pts[:, 2] > plane_z + 0.004)
                        & (pts[:, 2] < plane_z + 0.30)
                    ]
                if len(pts) >= 12:
                    # Barrel wall band (body cylinder is continuous from base to
                    # 0.18 m; stay well below the tapering shoulder/cap).
                    body = pts[(pts[:, 2] > plane_z + 0.045) & (pts[:, 2] < plane_z + 0.145)]
                    init_xy = sel.get("top_center_m") or sel.get("bbox_center_m") or sel.get("centroid_world_m")
                    if len(body) >= 12:
                        cxy, radius = _fit_vertical_cylinder_center(
                            body, [float(init_xy[0]), float(init_xy[1])], BOTTLE_RADIUS_M
                        )
                    else:
                        cxy = np.asarray([float(init_xy[0]), float(init_xy[1])], dtype=float)
                        radius = BOTTLE_RADIUS_M
                    if len(pts):
                        hi_z = float(np.percentile(pts[:, 2], 99.0))
                        top_pts = pts[
                            (np.abs(pts[:, 0] - cxy[0]) < 0.045)
                            & (np.abs(pts[:, 1] - cxy[1]) < 0.045)
                            & (pts[:, 2] > hi_z - 0.020)
                        ]
                        top_z = float(np.median(top_pts[:, 2])) if len(top_pts) else hi_z
                    else:
                        top_z = float(sel["hi_world_m"][2])
                    # Reject implausible observations (not a tall cylindrical bottle).
                    if top_z - plane_z >= 0.12 and 0.018 <= radius <= 0.045:
                        bottle = {
                            "camera": cam,
                            "xy": [float(cxy[0]), float(cxy[1])],
                            "plane_z": plane_z,
                            "top_z": top_z,
                            "height_m": float(top_z - plane_z),
                            "radius_m": float(radius),
                            "obs": obs,
                            "sel": sel,
                        }
        if not mug and bottle is not None:
            # The mug is the compact bright glazed-ceramic component (the tray
            # is much wider and the clear glass tumbler is darker/smaller).
            sel_mug = select_target(
                an,
                {
                    "color": "white",
                    "color_min": 0.70,
                    "max_extent": 0.16,
                    "min_cells": 8,
                    "min_height": 0.04,
                    "max_height_above_plane_m": 0.14,
                    "rank": "largest",
                },
            )
            if sel_mug is not None:
                plane_z = float(an.get("plane_z_m") or 0.0)
                lo, hi = _component_bounds(sel_mug, margin=0.012)
                wpts = _color_world_points(obs["image_path"], obs["depth"], "white")
                if len(wpts):
                    wpts = wpts[
                        (wpts[:, 0] >= lo[0])
                        & (wpts[:, 0] <= hi[0])
                        & (wpts[:, 1] >= lo[1])
                        & (wpts[:, 1] <= hi[1])
                        & (wpts[:, 2] > plane_z + 0.03)
                        & (wpts[:, 2] < plane_z + 0.16)
                    ]
                if len(wpts) >= 10:
                    hi_z = max(float(sel_mug["hi_world_m"][2]), float(np.percentile(wpts[:, 2], 99.0)))
                    # Top rim only (exclude the lower handle attachment).
                    top = wpts[wpts[:, 2] > hi_z - 0.012]
                    if len(top) < 8:
                        top = wpts
                    bx = 0.5 * (float(top[:, 0].min()) + float(top[:, 0].max()))
                    by = 0.5 * (float(top[:, 1].min()) + float(top[:, 1].max()))
                    init_xy = [bx, by]
                    cxy, _ = _fit_vertical_cylinder_center(top, init_xy, 0.038)
                    rim = float(np.median(top[:, 2]))
                    if math.dist([float(cxy[0]), float(cxy[1])], init_xy) > 0.03:
                        cxy = np.asarray(init_xy, dtype=float)
                    # Verify the ceramic body has plausible mug proportions.
                    ext = sel_mug.get("extent_m") or [0.0, 0.0, 0.0]
                    height = float(sel_mug.get("height_above_plane_m") or (hi_z - plane_z))
                    if 0.05 <= height <= 0.13 and max(float(ext[0]), float(ext[1])) <= 0.16:
                        mug = {
                            "camera": cam,
                            "xy": [float(cxy[0]), float(cxy[1])],
                            "plane_z": plane_z,
                            "rim_z": rim,
                            "obs": obs,
                            "sel": sel_mug,
                        }
        if bottle is not None and mug:
            break
    return bottle, mug


# --------------------------------------------------------------------------- #
# Policy
# --------------------------------------------------------------------------- #


def POLICY(d: Any) -> tuple[bool, str]:
    """Observe the real bottle/mug, grasp the bottle barrel, pour, return.

    Returns ``(False, reason)`` on the first failed stage; the caller records
    the tool trace and runs independent verification only after success.
    """
    from zion_agent.mathutil import quat_mul, quat_normalize, quat_to_mat
    from zion_agent.training.goals_v2 import _candidate_approach_dir

    bottle, mug = _observe_bottle_and_mug(d)
    if bottle is None:
        return False, "bottle_not_detected"
    if not mug:
        return False, "mug_not_detected"
    bxy = bottle["xy"]
    plane_z = float(bottle["plane_z"])
    bheight = float(bottle["height_m"])
    bradius = float(bottle["radius_m"])
    mxy = mug["xy"]
    mrim = float(mug["rim_z"])
    if math.dist(bxy, mxy) < 0.06:
        return False, "bottle_mug_observation_ambiguous"

    # Grasp the middle of the real bottle barrel (fingers straddle the 64 mm
    # cylindrical body; the pad centre is compensated to the measured axis).
    grasp_z = plane_z + 0.50 * bheight
    grasp_xyz = [round(float(bxy[0]), 4), round(float(bxy[1]), 4), round(grasp_z, 4)]
    ori = d.radial_orientation(grasp_xyz, pitch=120.0)
    ori["approach_pitch_deg"] = 120.0
    ok_g, det_g = d.grasp_at(
        d.arm,
        grasp_xyz,
        [ori],
        force_n=22.0,
        expected_width_m=float(2.0 * bradius),
        hover_dz=0.070,
        lift_dz=0.0,
        compensate_offset=True,
    )
    if not ok_g:
        return False, f"bottle_pick_failed:{det_g.get('stage')}"

    # Read the actual TCP pose immediately after grasping (bottle still at its
    # starting pose on the table) so the held offset is known from observations.
    tcp_g_res = d.call("get_tcp_pose", dict(d.arm_args()), text="Read the TCP pose at the measured bottle grasp point.")
    gd = tcp_g_res.get("data") or {}
    p_g = np.asarray([float(v) for v in (gd.get("position_m") or [0, 0, 0])], dtype=float)
    q_g = [float(v) for v in (gd.get("quaternion_wxyz") or [1, 0, 0, 0])]
    R_g = quat_to_mat(q_g)
    p_b0 = np.asarray([float(bxy[0]), float(bxy[1]), plane_z], dtype=float)
    # Rigid transform from the held bottle frame (upright at start) to TCP.
    R_g.T @ (p_b0 - p_g)
    v_top_tcp = R_g.T @ (p_b0 + np.asarray([0.0, 0.0, bheight], dtype=float) - p_g)

    # Lift the physically grasped bottle clear of the mug rim.
    lift_dz = 0.14
    lr = d.call(
        "move_relative",
        {**d.arm_args(), "dx": 0.0, "dy": 0.0, "dz": lift_dz, "duration_s": 0.7, "timeout_s": 12.0},
        text="Lift the grasped bottle clear of the tabletop and mug rim.",
    )
    if not d.ok(lr):
        return False, "bottle_lift_failed"

    # Tilt about a horizontal axis derived from the measured approach direction.
    adir = _candidate_approach_dir(ori)
    ax_h = np.array([float(adir[0]), float(adir[1]), 0.0], dtype=float)
    ax_h_norm = float(np.linalg.norm(ax_h))
    if ax_h_norm < 1e-4:
        ax_h = np.array([1.0, 0.0, 0.0], dtype=float)
    else:
        ax_h = ax_h / ax_h_norm
    tilt_deg = 40.0
    half = math.radians(tilt_deg) / 2.0
    q_delta = [math.cos(half), *(ax_h * math.sin(half))]
    q_tilt = [float(v) for v in quat_normalize(quat_mul(q_delta, q_g))]
    R_tilt = quat_to_mat(q_tilt)
    top_offset_tilt = R_tilt @ v_top_tcp
    # Position the TCP so the tilted bottle mouth/cap is directly over the
    # observed mug centre, keeping the tilted bottle bottom above the rim.
    mouth_target_z = max(mrim + 0.10, mrim + 0.06 + 0.0)
    p_tcp_pour = np.asarray(
        [
            float(mxy[0]) - float(top_offset_tilt[0]),
            float(mxy[1]) - float(top_offset_tilt[1]),
            float(mouth_target_z) - float(top_offset_tilt[2]),
        ],
        dtype=float,
    )
    # Never command the pour TCP lower than the upright carry height (keeps
    # the swinging bottle barrel/bottom clear of the mug and tabletop).
    p_tcp_pour[2] = max(float(p_tcp_pour[2]), float(p_g[2] + lift_dz))
    p_tcp_pour = [round(float(v), 4) for v in p_tcp_pour]

    ok_carry, _ = d.plan_move(d.arm, p_tcp_pour, [{"quaternion": q_g}], duration_s=2.0, timeout_s=20.0)
    if not ok_carry:
        return False, "bottle_transport_failed"
    ok_tilt, _ = d.plan_move(d.arm, p_tcp_pour, [{"quaternion": q_tilt}], duration_s=1.4, timeout_s=18.0)
    if not ok_tilt:
        return False, "pour_tilt_failed"
    q_read_res = d.call(
        "get_tcp_pose", dict(d.arm_args()), text="Read the TCP pose and orientation while tilted over the mug."
    )
    if not d.ok(q_read_res):
        return False, "pour_pose_read_failed"
    # Hold briefly then return the bottle upright over the same spot.
    d.call(
        "get_force_telemetry",
        dict(d.arm_args()),
        text="Check finger contact telemetry while holding the tilted bottle.",
    )
    ok_untilt, _ = d.plan_move(d.arm, p_tcp_pour, [{"quaternion": q_g}], duration_s=1.4, timeout_s=18.0)
    if not ok_untilt:
        return False, "pour_untilt_failed"

    # Carry the bottle back high above its starting spot first (a direct joint
    # move to the low release pose sweeps the held bottle into the tabletop),
    # then descend vertically in a straight line to release it upright.
    p_back_high = [round(float(p_g[0]), 4), round(float(p_g[1]), 4), round(float(p_g[2]) + lift_dz, 4)]
    ok_back, _ = d.plan_move(d.arm, p_back_high, [{"quaternion": q_g}], duration_s=2.0, timeout_s=20.0)
    if not ok_back:
        return False, "bottle_return_failed"
    p_release = [round(float(p_g[0]), 4), round(float(p_g[1]), 4), round(float(p_g[2]) + 0.015, 4)]
    mv_rel = d.move_pose(
        d.arm, p_release, {"quaternion": q_g}, duration_s=1.2, timeout_s=15.0, linear=True, max_step_m=0.006
    )
    if not d.ok(mv_rel):
        return False, "bottle_return_lower_failed"
    if not d.set_gripper(d.arm, 100.0, duration_s=0.7):
        return False, "bottle_release_failed"
    if not d.move_relative(d.arm, dx=0.0, dy=0.0, dz=0.075, duration_s=0.5, timeout_s=8.0):
        return False, "bottle_retract_failed"
    return True, ""


# --------------------------------------------------------------------------- #
# Independent verifier
# --------------------------------------------------------------------------- #


def _quat_to_pose(q: list[float], p: list[float]) -> np.ndarray:
    from zion_agent.mathutil import quat_to_mat

    T = np.eye(4, dtype=float)
    T[:3, :3] = quat_to_mat(q)
    T[:3, 3] = np.asarray(p, dtype=float)
    return T


def _recorded_tool_messages(result: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    msgs = (result.session_record or {}).get("messages") or []
    for i, m in enumerate(msgs):
        if m.get("role") != "tool":
            continue
        nm = str(m.get("name") or "")
        try:
            payload = json.loads(m.get("content") or "{}")
        except Exception:
            payload = {}
        if not nm and isinstance(payload, dict):
            nm = str(payload.get("tool") or payload.get("name") or "")
        out.append({"index": i, "name": nm, "payload": payload if isinstance(payload, dict) else {}})
    return out


def VERIFIER(app: Any, task: dict[str, Any], result: Any, init_pose: dict[str, Any] | None) -> dict[str, Any]:
    """Reconstruct the pour from recorded observations/final physics only."""
    from zion_agent.mathutil import quat_rotate
    from zion_agent.training.goals_v2 import _body_final_pose

    eng = getattr(app, "engine", None)
    bottle_final = _body_final_pose(eng, BOTTLE_BODY) if eng is not None else None
    mug_final = _body_final_pose(eng, MUG_BODY) if eng is not None else None
    checks: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {}
    tools = _recorded_tool_messages(result)

    # Locate the last successful grasp_object in the recorded model-facing trace.
    grasp_idx = -1
    for i, rec in enumerate(tools):
        if rec["name"] == "grasp_object":
            data = rec["payload"].get("data") or {}
            if rec["payload"].get("ok") and isinstance(data, dict) and data.get("state") == "force_reached":
                grasp_idx = i
    tcp_reads: list[dict[str, Any]] = []
    for rec in tools[grasp_idx + 1 :] if grasp_idx >= 0 else []:
        if rec["name"] != "get_tcp_pose":
            continue
        data = rec["payload"].get("data") or {}
        if (
            isinstance(data, dict)
            and len(data.get("position_m") or []) == 3
            and len(data.get("quaternion_wxyz") or []) == 4
        ):
            tcp_reads.append(
                {"pos": [float(v) for v in data["position_m"]], "quat": [float(v) for v in data["quaternion_wxyz"]]}
            )

    # Reconstruct the held bottle pose at each recorded TCP pose using the
    # bottle's initial pose and real cylinder/cap geometry (height 0.234 m).
    tilt_max = 0.0
    pour_candidates: list[dict[str, Any]] = []
    mug_pose_valid = bool(mug_final and mug_final.get("position_m"))
    if mug_pose_valid:
        mug_pos = [float(v) for v in mug_final["position_m"]]
        mug_up = np.asarray(quat_rotate(mug_final.get("quaternion_wxyz") or [1, 0, 0, 0], [0.0, 0.0, 1.0]), dtype=float)
        metrics["mug_final_position_m"] = [round(v, 4) for v in mug_pos]
        metrics["mug_upright_axis_z"] = round(float(mug_up[2]), 3)
        mug_ok = bool(float(mug_up[2]) >= 0.90 and abs(float(mug_pos[2]) - 0.75) <= 0.06)
    else:
        mug_ok = False
    if init_pose and init_pose.get("position_m") and tcp_reads:
        p0 = [float(v) for v in init_pose["position_m"]]
        q0 = [float(v) for v in (init_pose.get("quaternion_wxyz") or [1, 0, 0, 0])]
        T_b0 = _quat_to_pose(q0, p0)
        # The first get_tcp_pose after the grasp was recorded while the bottle
        # was still resting at its initial pose; calibrate the held transform.
        first = tcp_reads[0]
        T_tcp_g = _quat_to_pose(first["quat"], first["pos"])
        T_tcp_b = np.linalg.inv(T_tcp_g) @ T_b0
        for rd in tcp_reads:
            T_tcp = _quat_to_pose(rd["quat"], rd["pos"])
            T_b = T_tcp @ T_tcp_b
            R_b = T_b[:3, :3]
            p_b = T_b[:3, 3]
            axis = R_b @ np.asarray([0.0, 0.0, 1.0], dtype=float)
            axis_n = float(np.linalg.norm(axis)) or 1.0
            axis = axis / axis_n
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(axis[2])))))
            tilt_max = max(tilt_max, tilt)
            mouth = p_b + R_b @ np.asarray([0.0, 0.0, BOTTLE_HEIGHT_M], dtype=float)
            base_recon = p_b
            if mug_final and mug_final.get("position_m"):
                mug_pos = [float(v) for v in mug_final["position_m"]]
                mug_rim = float(mug_pos[2] + MUG_HEIGHT_M)
                xy_err = math.dist(mouth[:2], mug_pos[:2])
                mouth_above_rim = float(mouth[2] - mug_rim)
                pour_candidates.append(
                    {
                        "tilt_deg": round(tilt, 2),
                        "mouth_xy_error_m": round(xy_err, 4),
                        "mouth_above_mug_rim_m": round(mouth_above_rim, 4),
                        "reconstructed_bottle_base_m": [round(float(v), 4) for v in base_recon],
                        "reconstructed_mouth_m": [round(float(v), 4) for v in mouth],
                    }
                )
        best = min(pour_candidates, key=lambda c: c["mouth_xy_error_m"]) if pour_candidates else None
        tilted_over_mug = False
        if best is not None:
            tilted_over_mug = bool(
                best["tilt_deg"] >= MIN_TILT_DEG
                and best["mouth_xy_error_m"] <= MAX_OVER_MUG_XY_M
                and best["mouth_above_mug_rim_m"] >= 0.005
                and best["mouth_above_mug_rim_m"] <= 0.30
            )
            metrics.update(
                {
                    "max_reconstructed_bottle_tilt_deg": round(tilt_max, 2),
                    "pour_bottle_tilt_deg": best["tilt_deg"],
                    "pour_mouth_xy_error_m": best["mouth_xy_error_m"],
                    "pour_mouth_above_mug_rim_m": best["mouth_above_mug_rim_m"],
                    "pour_mouth_reconstructed_m": best["reconstructed_mouth_m"],
                    "pour_bottle_base_reconstructed_m": best["reconstructed_bottle_base_m"],
                }
            )
        checks.append(
            {
                "id": "bottle_tilted_over_real_mug",
                "passed": bool(tilted_over_mug and mug_ok),
                "evidence": {
                    "grasp_recorded": bool(grasp_idx >= 0),
                    "tcp_pose_reads_after_grasp": len(tcp_reads),
                    "min_tilt_deg": MIN_TILT_DEG,
                    "max_over_mug_xy_m": MAX_OVER_MUG_XY_M,
                    "mug_upright": mug_ok,
                    "best_pour_pose": best,
                    "recorded_tilt_readings": pour_candidates[-3:],
                },
            }
        )
    else:
        checks.append(
            {
                "id": "bottle_tilted_over_real_mug",
                "passed": False,
                "evidence": {
                    "reason": "missing_init_pose_grasp_or_tcp_readings",
                    "grasp_recorded": bool(grasp_idx >= 0),
                    "tcp_reads": len(tcp_reads),
                },
            }
        )
        tilted_over_mug = False

    returned = False
    if bottle_final and init_pose and init_pose.get("position_m"):
        p0 = [float(v) for v in init_pose["position_m"]]
        p1 = [float(v) for v in bottle_final["position_m"]]
        dxy = math.dist(p1[:2], p0[:2])
        dz = abs(float(p1[2] - p0[2]))
        up = quat_rotate(bottle_final.get("quaternion_wxyz") or [1, 0, 0, 0], [0.0, 0.0, 1.0])
        returned = bool(dxy <= 0.045 and dz <= 0.025 and float(up[2]) >= 0.88)
        metrics.update(
            {
                "bottle_return_xy_error_m": round(dxy, 4),
                "bottle_return_dz_m": round(dz, 4),
                "bottle_final_upright_axis_z": round(float(up[2]), 3),
            }
        )
        checks.append(
            {
                "id": "bottle_returned_upright_at_start",
                "passed": returned,
                "evidence": {
                    "return_xy_error_m": round(dxy, 4),
                    "max_xy_error_m": 0.045,
                    "return_dz_m": round(dz, 4),
                    "max_dz_m": 0.025,
                    "upright_axis_z": round(float(up[2]), 3),
                    "min_upright_axis_z": 0.88,
                    "final_position_m": [round(float(v), 4) for v in p1],
                },
            }
        )
    else:
        checks.append(
            {
                "id": "bottle_returned_upright_at_start",
                "passed": False,
                "evidence": {"reason": "bottle_pose_unavailable"},
            }
        )
    ok = bool(tilted_over_mug and mug_ok and returned)
    return {"ok": ok, "checks": checks, "metrics": metrics}
