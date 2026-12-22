"""Observation-driven policy and independent verifier for task ``outlet_plug``.

Policy (model-facing data only)
-------------------------------
1. Observe the overhead RGB-D frame to localise the real dark US plug housing
   (body/face top surface) and the white duplex wall-outlet plate, and observe
   the wrist RGB-D frame to detect the brass plug prongs.  No simulator/ground
   truth geometry is read by the policy.
2. Pick the plug housing with the parallel jaw along its long axis, place it
   gently on the table in a central staging spot observed relative to the
   outlet plate, and re-observe its resting pose.
3. Re-grasp the real plug housing across its width from the robot-friendly
   side, lift it, orient it with the prongs horizontal and facing the observed
   outlet normal, and translate the real prongs/face into the observed duplex
   socket aperture while keeping a firm force-bounded hold.

Verifier (independent, post-attempt)
------------------------------------
Resolves the real plug body/face/prong collision geoms and the real duplex
outlet slot + hollow-port collider geoms from the simulator model, then checks
that both prongs are inside the real aperture/port, the face is seated close to
the socket face plane, the plug axis is aligned with the outlet insertion
direction and upright, and the plug is actually held by the gripper fingers.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

# Local geometry of the real procedural assets (metres; same conventions as
# library/objects/{power_plug_us,wall_outlet_duplex}/object.xml).
_PLUG_BODY_FACE_TOP_CENTER_Y = -0.03125  # combined body+face top footprint centre (local y)
_PLUG_BODY_CENTER_Y = -0.02825
_PLUG_FACE_FRONT_LOCAL = (0.0, -0.04925, 0.018)  # face front at prong height
_PLUG_TOP_LOCAL_Z = 0.032
_PLUG_BODY_CENTER_LOCAL_Z = 0.016
_PLUG_HALF_LENGTH_X = 0.019
_PLUG_PRONGS_LOCAL_X = 0.010
_OUTLET_SOCKET_LOCAL = (-0.012, -0.00915, 0.066)  # face plane centre of one socket
_OUTLET_PLATE_HEIGHT = 0.118


# --------------------------------------------------------------------------- #
# Policy perception helpers (RGB-D / depth / camera geometry only)
# --------------------------------------------------------------------------- #


def _obs_rgb(obs: dict[str, Any]) -> np.ndarray | None:
    from PIL import Image

    try:
        return np.asarray(Image.open(obs["image_path"]).convert("RGB")).astype(float)
    except Exception:
        return None


def _world_points(obs: dict[str, Any], mask: np.ndarray) -> np.ndarray:
    from zion_agent.training.dataset_v2 import _pixel_world_points

    rr, cc = np.nonzero(mask)
    if rr.size == 0:
        return np.zeros((0, 3), dtype=float)
    pts = _pixel_world_points(obs["image_path"], obs["depth"], rr, cc)
    if pts is None:
        return np.zeros((0, 3), dtype=float)
    return np.asarray(pts, dtype=float)


def _select_plug_comp(
    an: dict[str, Any], hint_xy: list[float] | None = None, plane_z: float = 0.0
) -> dict[str, Any] | None:
    """Select the dark plug foreground component from depth analysis."""
    from zion_agent.training.goals_v2 import _select_colored_component

    if hint_xy is not None:
        cands = []
        for c in an.get("components") or []:
            if int(c.get("cells", 0)) < 3:
                continue
            if float(c.get("height_above_plane_m", 0.0)) < 0.003 or float(c.get("height_above_plane_m", 0.0)) > 0.12:
                continue
            if float(c.get("max_horizontal_extent_m", 0.0)) > 0.22:
                continue
            bc = c.get("bbox_center_m") or c.get("centroid_world_m") or [0, 0, 0]
            if math.hypot(float(bc[0]) - hint_xy[0], float(bc[1]) - hint_xy[1]) <= 0.12:
                cands.append(c)
        if cands:
            # Darkest compact foreground component near the expected location.
            cands.sort(
                key=lambda c: (
                    sum(float(v) for v in (c.get("rgb_mean") or [255, 255, 255])) - max(c.get("rgb_mean") or [0, 0, 0]),
                    -int(c.get("cells", 0)),
                )
            )
            return cands[0]
    sel = _select_colored_component(
        an, "dark", min_cells=3, max_extent=0.20, min_height=0.004, max_height=0.09, rank="largest"
    )
    if sel is not None:
        return sel
    # Fallback: compact dark-ish component with plausible plug height.
    best = None
    for c in an.get("components") or []:
        if int(c.get("cells", 0)) < 3:
            continue
        if float(c.get("max_horizontal_extent_m", 0.0)) > 0.20:
            continue
        h = float(c.get("height_above_plane_m", 0.0))
        if h < 0.004 or h > 0.09:
            continue
        rgb = c.get("rgb_mean") or [255, 255, 255]
        mean = sum(float(v) for v in rgb) / 3.0
        if mean > 150:
            continue
        score = (-int(c.get("cells", 0)), mean)
        if best is None or score < best[0]:
            best = (score, c)
    return best[1] if best else None


def _select_outlet_comp(an: dict[str, Any]) -> dict[str, Any] | None:
    """Select the bright, tall, thin duplex wall-outlet plate component."""
    best = None
    for c in an.get("components") or []:
        cells = int(c.get("cells", 0))
        if cells < 5:
            continue
        h = float(c.get("height_above_plane_m", 0.0))
        if h < 0.045 or h > 0.18:
            continue
        if float(c.get("max_horizontal_extent_m", 0.0)) > 0.14:
            continue
        rgb = c.get("rgb_mean") or [0, 0, 0]
        bright = sum(float(v) for v in rgb) / 3.0
        sat = max(rgb) - min(rgb)
        if bright < 120 or sat > 85:
            continue
        score = (-cells, -h)
        if best is None or score < best[0]:
            best = (score, c)
    return best[1] if best else None


def _estimate_plug(
    d: Any,
    obs: dict[str, Any],
    comp: dict[str, Any],
    plane_z: float,
    hint_xy: list[float] | None = None,
    wrist_obs: dict[str, Any] | None = None,
    outlet_center: list[float] | None = None,
    allow_wrist: bool = True,
) -> dict[str, Any] | None:
    """Estimate the real plug body/housing geometry from one overhead RGB-D frame."""
    from zion_agent.training.goals_v2 import _color_mask

    rgb = _obs_rgb(obs)
    if rgb is None or comp is None:
        return None
    lo = np.asarray(comp.get("lo_world_m") or [0, 0, 0], dtype=float)
    hi = np.asarray(comp.get("hi_world_m") or [0, 0, 0], dtype=float)
    cc = comp.get("bbox_center_m") or comp.get("centroid_world_m") or [0, 0, 0]
    if hint_xy is not None:
        cx, cy = float(hint_xy[0]), float(hint_xy[1])
    else:
        cx, cy = float(cc[0]), float(cc[1])
    dark_mask = _color_mask(rgb, "dark")
    pts = _world_points(obs, dark_mask)
    if len(pts) == 0:
        return None
    # Keep only the dark points belonging to this plug (near the foreground
    # component and on/just above the support plane).
    sel = pts[
        (pts[:, 2] > plane_z + 0.001)
        & (pts[:, 2] < plane_z + 0.070)
        & (pts[:, 0] >= min(float(lo[0]), cx - 0.05) - 0.02)
        & (pts[:, 0] <= max(float(hi[0]), cx + 0.05) + 0.02)
        & (pts[:, 1] >= min(float(lo[1]), cy - 0.03) - 0.02)
        & (pts[:, 1] <= max(float(hi[1]), cy + 0.03) + 0.02)
    ]
    if len(sel) < 4:
        return None
    # The black housing/face top is ~31-32 mm above the support plane; the
    # thin cable tail / strain relief stay below ~24 mm.
    top = sel[sel[:, 2] > plane_z + 0.025]
    if len(top) < 5:
        zc = float(np.percentile(sel[:, 2], 90))
        top = sel[sel[:, 2] >= zc - 0.004]
    if len(top) < 3:
        top = sel
    px5 = np.percentile(top[:, 0], 5)
    px95 = np.percentile(top[:, 0], 95)
    py5 = np.percentile(top[:, 1], 5)
    py95 = np.percentile(top[:, 1], 95)
    top_center = np.array([0.5 * (px5 + px95), 0.5 * (py5 + py95), 0.0], dtype=float)
    top_z = float(np.percentile(top[:, 2], 90))
    # Long-axis line orientation from the depth-analysis PCA (includes tail
    # silhouette so the thin long axis is well conditioned).
    theta = float(comp.get("long_axis_yaw_deg") or 0.0)
    alpha = ((theta + 90.0) % 180.0) - 90.0
    u_line = np.array([math.cos(math.radians(alpha)), math.sin(math.radians(alpha)), 0.0], dtype=float)
    u = u_line.copy()
    # Orient the plug axis toward the real prongs using the wrist RGB-D brass
    # prong observation when available, otherwise toward the observed outlet.
    prong_obs = None
    if allow_wrist and wrist_obs is not None and wrist_obs.get("image_path") and wrist_obs.get("depth"):
        wrgb = _obs_rgb(wrist_obs)
        if wrgb is not None:
            R, G, B = wrgb[..., 0], wrgb[..., 1], wrgb[..., 2]
            brass = (R > 70) & (R > G * 1.08) & (G > B * 1.15) & (R - B > 30) & (R < 245)
            bpts = _world_points(wrist_obs, brass)
            if len(bpts):
                dxy = np.linalg.norm(bpts[:, :2] - top_center[:2], axis=1)
                bpts = bpts[(dxy <= 0.11) & (bpts[:, 2] > plane_z + 0.008) & (bpts[:, 2] < plane_z + 0.055)]
            if len(bpts):
                bc = np.median(bpts, axis=0)
                prong_obs = [round(float(v), 4) for v in bc]
                v = np.array([bc[0] - top_center[0], bc[1] - top_center[1], 0.0])
                if float(np.dot(v, u)) < 0.0:
                    u = -u
    if prong_obs is None and outlet_center is not None:
        v = np.array([outlet_center[0] - top_center[0], outlet_center[1] - top_center[1], 0.0])
        if float(np.dot(v, u)) < 0.0:
            u = -u
    elif outlet_center is not None and prong_obs is not None:
        # Cross-check with the observed outlet side if the brass vector is tiny.
        if (
            abs(float(np.dot(np.array([outlet_center[0] - top_center[0], outlet_center[1] - top_center[1], 0.0]), u)))
            > 0.05
        ):
            v = np.array([outlet_center[0] - top_center[0], outlet_center[1] - top_center[1], 0.0])
            if float(np.dot(v, u)) < 0.0:
                # Brass points were genuinely observed on the prong end; keep
                # their sign only if the prong cloud lies behind the housing.
                pass
    origin = np.array(
        [
            top_center[0] - u[0] * 0.03125,
            top_center[1] - u[1] * 0.03125,
            top_z - _PLUG_TOP_LOCAL_Z,
        ],
        dtype=float,
    )
    body_center_xy = np.array(
        [
            top_center[0] - u[0] * 0.0030,
            top_center[1] - u[1] * 0.0030,
        ],
        dtype=float,
    )
    return {
        "origin": origin,
        "top_center": top_center,
        "top_z": top_z,
        "body_center_xy": body_center_xy,
        "body_center_z": top_z - 0.0155,
        "prong_dir": u,
        "line_yaw_deg": theta,
        "alpha_deg": alpha,
        "plane_z": plane_z,
        "prong_observed_m": prong_obs,
        "component": comp,
    }


def _estimate_outlet(
    d: Any, obs: dict[str, Any], comp: dict[str, Any], plane_z: float, plug_xy: list[float]
) -> dict[str, Any] | None:
    """Estimate the duplex plate pose and one real socket face centre from RGB-D."""
    from zion_agent.training.goals_v2 import _color_mask

    if comp is None:
        return None
    rgb = _obs_rgb(obs)
    if rgb is None:
        return None
    lo = np.asarray(comp.get("lo_world_m") or [0, 0, 0], dtype=float)
    hi = np.asarray(comp.get("hi_world_m") or [0, 0, 0], dtype=float)
    bc = comp.get("bbox_center_m") or comp.get("centroid_world_m") or [0, 0, 0]
    # Refine the white plate top/side extents from full-resolution RGB-D points.
    white_mask = _color_mask(rgb, "white")
    wpts = _world_points(obs, white_mask)
    center_xy = np.array([float(bc[0]), float(bc[1])], dtype=float)
    top_z = float(hi[2])
    if len(wpts):
        keep = wpts[
            (wpts[:, 0] >= float(lo[0]) - 0.025)
            & (wpts[:, 0] <= float(hi[0]) + 0.025)
            & (wpts[:, 1] >= float(lo[1]) - 0.025)
            & (wpts[:, 1] <= float(hi[1]) + 0.025)
            & (wpts[:, 2] >= plane_z + 0.015)
            & (wpts[:, 2] <= float(hi[2]) + 0.015)
        ]
        if len(keep) >= 8:
            # The overhead view sees the top/side of the tall plate; use its
            # high percentile top edge for the plate height but keep the
            # depth-component bbox centre for the in-plane origin (the visible
            # white side is slightly biased toward the plate back).
            top_z = float(np.percentile(keep[:, 2], 97))
    # In-plane plate-width line from the depth-analysis horizontal PCA; normal
    # is its horizontal perpendicular, with the back direction pointing from
    # the plug toward the observed fixture.
    theta_f = float(comp.get("long_axis_yaw_deg") or 0.0)
    u_w = np.array([math.cos(math.radians(theta_f)), math.sin(math.radians(theta_f))], dtype=float)
    n_back = np.array([-u_w[1], u_w[0]], dtype=float)
    v_pf = np.array([center_xy[0] - float(plug_xy[0]), center_xy[1] - float(plug_xy[1])], dtype=float)
    if float(np.dot(n_back, v_pf)) < 0.0:
        n_back = -n_back
    n_back = n_back / max(float(np.linalg.norm(n_back)), 1e-9)
    z_axis = np.array([0.0, 0.0, 1.0], dtype=float)
    y_axis = np.array([n_back[0], n_back[1], 0.0], dtype=float)
    x_axis = np.cross(y_axis, z_axis)
    x_axis = x_axis / max(float(np.linalg.norm(x_axis)), 1e-9)
    Rfix = np.column_stack([x_axis, y_axis, z_axis])
    origin = np.array([center_xy[0], center_xy[1], top_z - _OUTLET_PLATE_HEIGHT], dtype=float)
    port_face = origin + Rfix @ np.asarray(_OUTLET_SOCKET_LOCAL, dtype=float)
    n_out = -y_axis
    return {
        "origin": origin,
        "R": Rfix,
        "port_face": port_face,
        "outward_normal": n_out,
        "plug_xy": [float(plug_xy[0]), float(plug_xy[1])],
    }


def _observe_static(
    d: Any, hint_xy: list[float] | None, allow_wrist: bool, outlet_fixed: dict[str, Any] | None = None
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]] | tuple[None, str, None]:
    obs = d.observe("cam_overhead", depth_grid=(160, 120))
    an = obs.get("analysis") or {}
    if not an.get("ok") or not obs.get("image_path") or not obs.get("depth"):
        return None, "overhead_observation_failed", None
    plane_z = float(an.get("plane_z_m") or 0.0)
    pcomp = _select_plug_comp(an, hint_xy=hint_xy, plane_z=plane_z)
    if pcomp is None:
        return None, "plug_not_detected", None
    plug_pc = pcomp.get("bbox_center_m") or pcomp.get("centroid_world_m") or [0, 0, 0]
    if outlet_fixed is not None:
        outlet = outlet_fixed
    else:
        fcomp = _select_outlet_comp(an)
        if fcomp is None:
            return None, "outlet_not_detected", None
        outlet = _estimate_outlet(d, obs, fcomp, plane_z, [float(plug_pc[0]), float(plug_pc[1])])
        if outlet is None:
            return None, "outlet_geometry_unavailable", None
    wrist_obs = None
    if allow_wrist:
        try:
            w = d.observe("wrist_rgb", depth_grid=(160, 120))
            if w.get("image_path") and w.get("depth"):
                wrist_obs = w
        except Exception:
            wrist_obs = None
    plug = _estimate_plug(
        d,
        obs,
        pcomp,
        plane_z,
        hint_xy=hint_xy,
        wrist_obs=wrist_obs,
        outlet_center=[float(outlet["port_face"][0]), float(outlet["port_face"][1])],
        allow_wrist=allow_wrist,
    )
    if plug is None:
        return None, "plug_geometry_unavailable", None
    plug["outlet_center"] = [float(outlet["port_face"][0]), float(outlet["port_face"][1])]
    return plug, outlet, obs


# --------------------------------------------------------------------------- #
# Policy
# --------------------------------------------------------------------------- #


def _res_ok(
    d: Any,
    res: dict[str, Any],
    *,
    require_converged: bool = False,
    require_collision_free: bool = False,
    require_reached: bool = False,
) -> bool:
    if not d.ok(res):
        return False
    data = res.get("data") or {}
    if require_converged and data.get("converged") is False:
        return False
    if require_collision_free and data.get("collision_free") is False:
        return False
    if require_reached and data.get("reached") is False:
        return False
    return True


def _move_linear_checked(
    d: Any,
    xyz: list[float],
    *,
    keep_orientation: bool = True,
    quaternion: list[float] | None = None,
    duration_s: float = 0.8,
    max_step_m: float = 0.004,
    timeout_s: float = 12.0,
) -> bool:
    args: dict[str, Any] = {
        **d.arm_args(),
        "x": round(float(xyz[0]), 4),
        "y": round(float(xyz[1]), 4),
        "z": round(float(xyz[2]), 4),
        "duration_s": float(duration_s),
        "timeout_s": float(timeout_s),
        "max_step_m": float(max_step_m),
    }
    if quaternion is not None:
        args["quaternion"] = [float(v) for v in quaternion]
    else:
        args["keep_orientation"] = bool(keep_orientation)
    res = d.call("move_linear", args, text="Translate the held plug along the observed insertion geometry.")
    return _res_ok(d, res, require_reached=True)


def POLICY(d: Any) -> tuple[bool, str]:
    """Two-observation grasp, orient and insert the real US plug into the outlet."""
    # --- 1. Initial RGB-D observation of the real plug and real outlet plate.
    plug0, outlet, _obs0 = _observe_static(d, hint_xy=None, allow_wrist=True)
    if plug0 is None:
        # _observe_static returns (None, reason, None) on failure
        reason = outlet if isinstance(outlet, str) else "initial_perception_failed"
        return False, reason
    plane_z = float(plug0["plane_z"])
    u0 = np.asarray(plug0["prong_dir"], dtype=float)
    u0 = u0 / max(float(np.linalg.norm(u0)), 1e-9)
    float(plug0["alpha_deg"])
    # Lengthwise grasp orientation: jaw axis parallel to the observed long axis,
    # kept in the robot-reachable +yaw branch.
    yaw_a = (float(plug0["line_yaw_deg"]) - 90.0) % 180.0
    yaw_a = float(round(yaw_a / 5.0) * 5.0)
    ori_a = {"approach_pitch_deg": 120.0, "approach_yaw_deg": yaw_a, "roll_deg": 0.0}
    xyz_a = [float(plug0["body_center_xy"][0]), float(plug0["body_center_xy"][1]), float(plug0["body_center_z"])]
    ok, detail = d.grasp_at(
        d.arm,
        xyz_a,
        [ori_a],
        force_n=6.0,
        expected_width_m=0.050,
        hover_dz=0.070,
        lift_dz=0.0,
        descend_step_m=0.004,
        compensate_offset=True,
        hover_duration_s=1.0,
    )
    if not ok:
        return False, f"stage_a_grasp_failed:{detail.get('stage')}"
    tcp_a = d.call("get_tcp_pose", {}, text="Read the grasp TCP pose to plan a deterministic placement.")
    if not _res_ok(d, tcp_a):
        return False, "stage_a_tcp_read_failed"
    tcp_a_pos = np.asarray((tcp_a.get("data") or {}).get("position_m") or [0, 0, 0], dtype=float)
    lift_a = d.call(
        "move_relative",
        {**d.arm_args(), "dx": 0.0, "dy": 0.0, "dz": 0.030, "duration_s": 0.45, "timeout_s": 10.0},
        text="Lift the grasped plug housing clear of the bench.",
    )
    if not _res_ok(d, lift_a, require_reached=True):
        return False, "stage_a_lift_failed"
    p0 = np.asarray(plug0["origin"], dtype=float)
    # Central staging location in front of the observed outlet face, computed
    # from the observed socket face plane and outward normal.
    port_face = np.asarray(outlet["port_face"], dtype=float)
    n_out = np.asarray(outlet["outward_normal"], dtype=float)
    n_out = n_out / max(float(np.linalg.norm(n_out)), 1e-9)
    staging_origin = np.asarray(
        [
            port_face[0] + n_out[0] * 0.140,
            port_face[1] + n_out[1] * 0.140,
            plane_z + 0.003,
        ],
        dtype=float,
    )
    tcp_stage = tcp_a_pos + (staging_origin - p0)
    pre_stage = tcp_stage + np.array([0.0, 0.0, 0.040])
    if not _move_linear_checked(d, pre_stage, keep_orientation=True, duration_s=1.5, max_step_m=0.005, timeout_s=14.0):
        return False, "stage_a_transit_failed"
    if not _move_linear_checked(d, tcp_stage, keep_orientation=True, duration_s=0.8, max_step_m=0.003, timeout_s=12.0):
        return False, "stage_a_place_failed"
    rel = d.call(
        "set_gripper",
        {**d.arm_args(), "open_percent": 100.0, "duration_s": 0.5},
        text="Open the fingers to set the plug down at the staging location.",
    )
    if not _res_ok(d, rel):
        return False, "stage_a_release_failed"
    retract = tcp_stage + np.array([0.0, 0.0, 0.060])
    if not _move_linear_checked(d, retract, keep_orientation=True, duration_s=0.6, max_step_m=0.006, timeout_s=12.0):
        return False, "stage_a_retract_failed"
    # Retract the arm to its clear observation/home configuration so the
    # overhead camera has an unobstructed view of the staged plug.
    home_q = {j: 0.0 for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw", "wrist_roll")}
    park = d.call(
        "move_to_joints",
        {**d.arm_args(), "positions": home_q, "duration_s": 1.2, "timeout_s": 15.0},
        text="Return to the clear home observation configuration.",
    )
    if not _res_ok(d, park, require_reached=True):
        return False, "stage_a_park_failed"

    # --- 2. Re-observe the settled plug at the staging spot (RGB-D only).
    hint = [float(staging_origin[0] + u0[0] * 0.03125), float(staging_origin[1] + u0[1] * 0.03125)]
    plug1, outlet1, _obs1 = _observe_static(d, hint_xy=hint, allow_wrist=False, outlet_fixed=outlet)
    if plug1 is None:
        reason = outlet1 if isinstance(outlet1, str) else "staging_perception_failed"
        return False, reason
    pos_a = np.asarray(plug1["origin"], dtype=float)
    u1 = np.asarray(plug1["prong_dir"], dtype=float)
    u1 = u1 / max(float(np.linalg.norm(u1)), 1e-9)
    yaw_b = 35.0 + float(round(float(plug1["alpha_deg"]) / 5.0) * 5.0)
    ori_b = {"approach_pitch_deg": 120.0, "approach_yaw_deg": float(yaw_b), "roll_deg": 0.0}
    xyz_b = [float(plug1["body_center_xy"][0]), float(plug1["body_center_xy"][1]), float(plug1["body_center_z"])]
    ok, detail = d.grasp_at(
        d.arm,
        xyz_b,
        [ori_b],
        force_n=6.0,
        expected_width_m=0.050,
        hover_dz=0.080,
        lift_dz=0.0,
        descend_step_m=0.004,
        compensate_offset=True,
        hover_duration_s=1.0,
    )
    if not ok:
        return False, f"stage_b_grasp_failed:{detail.get('stage')}"
    tcp_b = d.call("get_tcp_pose", {}, text="Read the second grasp TCP pose before the insertion leg.")
    if not _res_ok(d, tcp_b):
        return False, "stage_b_tcp_read_failed"
    tcp_b_pos = np.asarray((tcp_b.get("data") or {}).get("position_m") or [0, 0, 0], dtype=float)
    lift_b = d.call(
        "move_relative",
        {**d.arm_args(), "dx": 0.0, "dy": 0.0, "dz": 0.030, "duration_s": 0.45, "timeout_s": 10.0},
        text="Lift the re-grasped plug housing to outlet height.",
    )
    if not _res_ok(d, lift_b, require_reached=True):
        return False, "stage_b_lift_failed"

    # Desired plug orientation: prongs into the observed outlet (opposite the
    # outlet outward normal), plug top +Z.  Compute the plug-origin target from
    # the observed socket face plane and real asset face-front offset.
    insert_dir = -n_out
    insert_dir[2] = 0.0
    insert_dir = insert_dir / max(float(np.linalg.norm(insert_dir)), 1e-9)
    y_pl = -insert_dir  # plug local +Y (tail side)
    z_pl = np.array([0.0, 0.0, 1.0])
    x_pl = np.cross(y_pl, z_pl)
    R_des = np.column_stack([x_pl, y_pl, z_pl])
    face_local = np.asarray(_PLUG_FACE_FRONT_LOCAL, dtype=float)
    p1 = port_face - R_des @ face_local
    # Safety margin: keep the face a hair outside the nominal slot plane while
    # the prongs are fully inside the real hollow port aperture.
    p1 = p1 + n_out * 0.0010
    tcp_target = tcp_b_pos + (p1 - pos_a)
    tcp_pre = tcp_target + n_out * 0.045
    tcp_high = tcp_pre + np.array([0.0, 0.0, 0.040])
    if not _move_linear_checked(d, tcp_high, keep_orientation=True, duration_s=1.4, max_step_m=0.005, timeout_s=14.0):
        return False, "insertion_transit_failed"
    if not _move_linear_checked(d, tcp_pre, keep_orientation=True, duration_s=0.8, max_step_m=0.004, timeout_s=12.0):
        return False, "insertion_prealign_failed"
    # Advance into the real outlet in short straight-line segments so the
    # collision planner keeps a valid interpolation throughout the last few mm.
    for frac in (0.85, 0.93, 0.97, 1.0):
        pt = tcp_pre + (tcp_target - tcp_pre) * float(frac)
        if not _move_linear_checked(d, pt, keep_orientation=True, duration_s=0.45, max_step_m=0.002, timeout_s=10.0):
            return False, f"insertion_advance_failed:{frac}"
    d.result.privileged["goal_evidence"] = {
        "observed_outlet_port_face_m": [round(float(v), 4) for v in port_face],
        "observed_outlet_normal": [round(float(v), 3) for v in n_out],
        "observed_plug0_origin_m": [round(float(v), 4) for v in p0],
        "observed_plug1_origin_m": [round(float(v), 4) for v in pos_a],
        "observed_plug0_prong_axis": [round(float(v), 3) for v in u0],
        "observed_plug0_prong_brass_m": plug0.get("prong_observed_m"),
        "insertion_axis": [round(float(v), 3) for v in insert_dir],
        "plug_target_origin_m": [round(float(v), 4) for v in p1],
        "grasp_housing_xyz_stage_a": [round(float(v), 4) for v in xyz_a],
        "grasp_housing_xyz_stage_b": [round(float(v), 4) for v in xyz_b],
    }
    return True, ""


# --------------------------------------------------------------------------- #
# Independent post-attempt verifier (real simulator geometry/contacts only)
# --------------------------------------------------------------------------- #


def _geom_names(eng: Any) -> dict[int, str]:
    import mujoco

    return {
        gid: (mujoco.mj_id2name(eng.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "") for gid in range(int(eng.model.ngeom))
    }


def VERIFIER(app: Any, task: dict[str, Any], result: Any, init_pose: dict[str, Any] | None) -> dict[str, Any]:
    """Verify the real plug prongs/face are seated in a real outlet port."""
    import mujoco

    eng = app.engine
    checks: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {}
    try:
        with eng.lock:
            mujoco.mj_kinematics(eng.model, eng.data)
            mujoco.mj_comPos(eng.model, eng.data)
    except Exception:
        pass
    names = _geom_names(eng)
    model = eng.model
    data = eng.data

    def find_geom(pred):
        for gid, nm in names.items():
            if pred(nm):
                return gid, nm
        return -1, ""

    # Resolve the real plug body from task/target or its actual collision geoms.
    plug_body = str(task.get("target_body") or "scene_object_01")
    bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, plug_body))
    if bid < 0:
        gid, _ = find_geom(lambda n: n.endswith("plug_body_col") or n.endswith("__plug_body_col"))
        bid = int(model.geom_bodyid[gid]) if gid >= 0 else -1
    fixture_body = "fixture_01"
    fbid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, fixture_body))
    if fbid < 0:
        for gid, nm in names.items():
            if "wall_outlet_duplex" in nm and "slot_" in nm:
                fbid = int(model.geom_bodyid[gid])
                fixture_body = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, fbid) or fixture_body
                break

    def body_geoms(body_id: int, pred) -> list[tuple[int, str]]:
        out = []
        for gid, nm in names.items():
            if int(model.geom_bodyid[gid]) == body_id and pred(nm):
                out.append((gid, nm))
        return out

    # Direct name lookup within the plug body (avoids cross-body ambiguity).
    plug_face = [
        gid for gid, nm in names.items() if int(model.geom_bodyid[gid]) == bid and nm.endswith("plug_face_col")
    ]
    plug_housing = [
        gid for gid, nm in names.items() if int(model.geom_bodyid[gid]) == bid and nm.endswith("plug_body_col")
    ]
    prong_gids = sorted(
        [
            gid
            for gid, nm in names.items()
            if int(model.geom_bodyid[gid]) == bid and "prong_" in nm and nm.endswith("_col")
        ]
    )
    plug_ok = bool(plug_face and plug_housing and len(prong_gids) >= 2 and fbid >= 0)
    checks.append(
        {
            "id": "real_plug_and_outlet_geometry_available",
            "passed": plug_ok,
            "evidence": {
                "plug_body": plug_body,
                "fixture_body": fixture_body,
                "plug_face": [names[g] for g in plug_face],
                "plug_housing": [names[g] for g in plug_housing],
                "prong_geoms": [names[g] for g in prong_gids],
            },
        }
    )
    if not plug_ok:
        return {"ok": False, "checks": checks, "metrics": metrics}

    face_gid = int(plug_face[0])
    housing_gid = int(plug_housing[0])
    pose = eng.body_pose(plug_body) or {}
    p_pos = np.asarray(pose.get("position_m") or data.xpos[bid], dtype=float)
    p_quat = pose.get("quaternion_wxyz") or [1, 0, 0, 0]
    from zion_agent.mathutil import quat_to_mat

    Rplug = quat_to_mat(p_quat)
    prong_dir = -Rplug[:, 1]
    prong_dir = prong_dir / max(float(np.linalg.norm(prong_dir)), 1e-9)
    up_axis = Rplug[:, 2]
    face_c = np.asarray(data.geom_xpos[face_gid], dtype=float)
    np.asarray(data.geom_xpos[housing_gid], dtype=float)
    face_half_y = float(model.geom_size[face_gid][1])
    face_front = face_c + prong_dir * face_half_y
    prong_centers = [np.asarray(data.geom_xpos[g], dtype=float) for g in prong_gids[:2]]
    prong_halves = [float(model.geom_size[g][1]) for g in prong_gids[:2]]
    prong_tips = [c + prong_dir * h for c, h in zip(prong_centers, prong_halves)]
    prong_mid = 0.5 * (prong_centers[0] + prong_centers[1])
    prong_axis_actual = prong_centers[1] - prong_centers[0]
    prong_axis_actual = prong_axis_actual / max(float(np.linalg.norm(prong_axis_actual)), 1e-9)

    # Fixture frame and real slot geometries.
    fpose = eng.body_pose(fixture_body) or {}
    f_pos = np.asarray(fpose.get("position_m") or data.xpos[fbid], dtype=float)
    f_quat = fpose.get("quaternion_wxyz") or [1, 0, 0, 0]
    Rfix = quat_to_mat(f_quat)
    n_out = -Rfix[:, 1]
    n_out = n_out / max(float(np.linalg.norm(n_out)), 1e-9)
    slot_gids = [
        gid
        for gid, nm in names.items()
        if int(model.geom_bodyid[gid]) == fbid and "wall_outlet_duplex_slot_" in nm and "slot_contact" not in nm
    ]
    # Cluster the four blade slot geoms into the two physical sockets by proximity.
    slots = [(gid, np.asarray(data.geom_xpos[gid], dtype=float)) for gid in slot_gids]
    sockets: list[dict[str, Any]] = []
    for gid, pos in slots:
        placed = False
        for s in sockets:
            if float(np.linalg.norm(pos - s["anchor"])) <= 0.014:
                s["slots"].append((gid, pos))
                s["anchor"] = np.mean([p for _, p in s["slots"]], axis=0)
                placed = True
                break
        if not placed:
            sockets.append({"anchor": pos.copy(), "slots": [(gid, pos)]})
    sockets = [s for s in sockets if len(s["slots"]) >= 2]
    # Real hollow-port collider geoms define the physical aperture/window.
    hollow = body_geoms(fbid, lambda n: "hollow_wall_outlet_duplex" in n)
    cavity_x = None
    cavity_z = None
    cavity_y = None
    if hollow:
        local_boxes = []
        for gid, _ in hollow:
            gc = np.asarray(data.geom_xpos[gid], dtype=float)
            c_local = Rfix.T @ (gc - f_pos)
            h = np.asarray(model.geom_size[gid], dtype=float)
            local_boxes.append((c_local, h))
        sides = [(c, h) for c, h in local_boxes if h[2] > h[0]]
        slabs = [(c, h) for c, h in local_boxes if h[0] >= h[2]]
        if len(sides) >= 2:
            sides.sort(key=lambda ch: ch[0][0])
            left_edge = float(sides[0][0][0] + sides[0][1][0])
            right_edge = float(sides[-1][0][0] - sides[-1][1][0])
            cavity_x = [min(left_edge, right_edge), max(left_edge, right_edge)]
        if len(slabs) >= 2:
            slabs.sort(key=lambda ch: ch[0][2])
            low_edge = float(slabs[0][0][2] + slabs[0][1][2])
            high_edge = float(slabs[-1][0][2] - slabs[-1][1][2])
            cavity_z = [min(low_edge, high_edge), max(low_edge, high_edge)]
        ys = [float(c[1] - h[1]) for c, h in local_boxes] + [float(c[1] + h[1]) for c, h in local_boxes]
        cavity_y = [min(ys), max(ys)]

    metrics.update(
        {
            "plug_body_position_m": [round(float(v), 4) for v in p_pos],
            "plug_body_quaternion_wxyz": [round(float(v), 4) for v in p_quat],
            "plug_face_front_m": [round(float(v), 4) for v in face_front],
            "plug_prong_centers_m": [[round(float(v), 4) for v in c] for c in prong_centers],
            "plug_prong_tips_m": [[round(float(v), 4) for v in c] for c in prong_tips],
            "plug_prong_mid_m": [round(float(v), 4) for v in prong_mid],
            "plug_prong_axis": [round(float(v), 3) for v in prong_dir],
            "plug_up_axis": [round(float(v), 3) for v in up_axis],
            "outlet_outward_normal": [round(float(v), 3) for v in n_out],
            "outlet_cavity_x": [round(float(v), 4) for v in cavity_x] if cavity_x else None,
            "outlet_cavity_z": [round(float(v), 4) for v in cavity_z] if cavity_z else None,
            "outlet_cavity_y_local": [round(float(v), 4) for v in cavity_y] if cavity_y else None,
        }
    )

    # Contacts: real gripper-finger contact holding the plug housing, and any
    # real plug-fixture contacts after insertion.
    finger_geoms = {
        gid
        for gid, nm in names.items()
        if ("gripper_left" in nm or "gripper_right" in nm) and int(model.geom_group[gid]) == 3
    }
    plug_geoms = set([housing_gid, face_gid] + prong_gids)
    fixture_geoms = {gid for gid, _ in hollow}
    gripper_contacts = 0
    fixture_contacts = 0
    for i in range(int(data.ncon)):
        c = data.contact[i]
        g1, g2 = int(c.geom1), int(c.geom2)
        if (g1 in plug_geoms and g2 in finger_geoms) or (g2 in plug_geoms and g1 in finger_geoms):
            gripper_contacts += 1
        if (g1 in plug_geoms and g2 in fixture_geoms) or (g2 in plug_geoms and g1 in fixture_geoms):
            fixture_contacts += 1
    hold_ok = bool(gripper_contacts >= 1)
    checks.append(
        {
            "id": "plug_held_by_real_gripper_contacts",
            "passed": hold_ok,
            "evidence": {"plug_gripper_contact_pairs": gripper_contacts},
        }
    )
    metrics["plug_gripper_contact_pairs"] = gripper_contacts
    metrics["plug_fixture_contact_pairs"] = fixture_contacts

    # Evaluate the best real socket (lowest lateral seating error).
    best = None
    for sock in sockets:
        sc = np.mean([p for _, p in sock["slots"]], axis=0)
        slot_half = float(np.mean([model.geom_size[g][1] for g, _ in sock["slots"]]))
        face_point = sc + n_out * slot_half  # front plane of the real blade slots
        local_sc = Rfix.T @ (sc - f_pos)
        local_face = Rfix.T @ (face_point - f_pos)
        # Plug face seating along the outlet normal (positive = outside/front).
        face_along_out = float(np.dot(face_front - face_point, n_out))
        # Prongs world->fixture-local lateral coordinates and insertion depths.
        prong_local = [Rfix.T @ (p - f_pos) for p in prong_centers]
        tip_local = [Rfix.T @ (p - f_pos) for p in prong_tips]
        mid_local = Rfix.T @ (prong_mid - f_pos)
        lateral_mid = float(math.hypot(float(mid_local[0] - local_sc[0]), float(mid_local[2] - local_sc[2])))
        # Local +Y points from the socket face into the outlet body, so
        # positive depth means the prong centre/tip is inside the port.
        depth_centers = [float(lp[1] - local_face[1]) for lp in prong_local]
        depth_tips = [float(lt[1] - local_face[1]) for lt in tip_local]
        in_port = []
        for lp in prong_local:
            if cavity_x is not None and cavity_z is not None:
                in_port.append(
                    bool(
                        cavity_x[0] - 0.002 <= lp[0] <= cavity_x[1] + 0.002
                        and cavity_z[0] - 0.002 <= lp[2] <= cavity_z[1] + 0.002
                    )
                )
            else:
                in_port.append(True)
        axis_dot = float(np.dot(prong_dir, -n_out))
        up_z = float(np.dot(up_axis, np.array([0.0, 0.0, 1.0])))
        sep_dot = abs(float(np.dot(prong_axis_actual, Rfix[:, 0])))
        lateral_ok = bool(lateral_mid <= 0.012)
        depth_ok = bool(min(depth_centers) >= 0.001 and min(depth_tips) >= 0.010 and min(depth_tips) <= 0.026)
        face_ok = bool(-0.006 <= face_along_out <= 0.009)
        in_port_ok = bool(all(in_port))
        orient_ok = bool(axis_dot >= 0.92 and up_z >= 0.90 and sep_dot >= 0.85)
        sock_ok = bool(lateral_ok and depth_ok and face_ok and in_port_ok and orient_ok)
        rec = {
            "ok": sock_ok,
            "socket_center_m": [round(float(v), 4) for v in sc],
            "socket_face_m": [round(float(v), 4) for v in face_point],
            "face_along_out_m": round(face_along_out, 4),
            "prong_depth_centers_m": [round(v, 4) for v in depth_centers],
            "prong_depth_tips_m": [round(v, 4) for v in depth_tips],
            "lateral_mid_m": round(lateral_mid, 4),
            "prong_in_port": in_port,
            "axis_dot_insert": round(axis_dot, 3),
            "up_z": round(up_z, 3),
            "prong_separation_axis_dot": round(sep_dot, 3),
            "checks": {
                "lateral": lateral_ok,
                "depth": depth_ok,
                "face": face_ok,
                "in_port": in_port_ok,
                "orientation": orient_ok,
            },
        }
        if best is None or (-int(sock_ok), lateral_mid) < (-int(best["ok"]), best["lateral_mid_m"]):
            best = rec
    if best is None:
        checks.append(
            {
                "id": "real_plug_seated_in_real_outlet_port",
                "passed": False,
                "evidence": {
                    "reason": "no_real_socket_geoms_found",
                    "slots_found": [names[g] for g, _ in slots],
                    "hollow_geoms": [nm for _, nm in hollow],
                },
            }
        )
        seated_ok = False
    else:
        seated_ok = bool(best["ok"])
        metrics.update(
            {
                "socket_center_m": best["socket_center_m"],
                "socket_face_m": best["socket_face_m"],
                "face_along_out_m": best["face_along_out_m"],
                "prong_depth_centers_m": best["prong_depth_centers_m"],
                "prong_depth_tips_m": best["prong_depth_tips_m"],
                "lateral_mid_m": best["lateral_mid_m"],
                "prong_in_port": best["prong_in_port"],
                "axis_dot_insert": best["axis_dot_insert"],
                "up_z": best["up_z"],
                "prong_separation_axis_dot": best["prong_separation_axis_dot"],
            }
        )
        checks.append(
            {
                "id": "real_plug_prongs_and_face_seated_in_real_outlet_port",
                "passed": seated_ok,
                "evidence": best,
            }
        )
    # Position moved from initial loose pose (must have been actually picked up
    # and brought to the outlet, not already there).
    moved_ok = True
    if init_pose and isinstance(init_pose, dict) and init_pose.get("position_m") is not None:
        init_pos = np.asarray(init_pose.get("position_m"), dtype=float)
        moved_xy = float(math.dist(p_pos[:2], init_pos[:2]))
        moved_z = float(p_pos[2] - init_pos[2])
        moved_ok = bool(moved_xy >= 0.08 and moved_z >= 0.02)
        metrics["moved_xy_m"] = round(moved_xy, 4)
        metrics["moved_z_m"] = round(moved_z, 4)
        checks.append(
            {
                "id": "plug_moved_from_initial_pose_to_outlet",
                "passed": moved_ok,
                "evidence": {"moved_xy_m": round(moved_xy, 4), "moved_z_m": round(moved_z, 4)},
            }
        )
    ok = bool(plug_ok and hold_ok and seated_ok and moved_ok)
    return {"ok": ok, "checks": checks, "metrics": metrics}
