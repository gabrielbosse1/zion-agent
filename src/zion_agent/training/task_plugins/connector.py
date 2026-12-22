"""Observation-only Ethernet connector insertion policy and independent verifier.

The legacy policy/verifier used coloured debug target markers that have been
removed from the scene.  This plugin observes the blue plug housing through the
overhead RGB-D camera and resolves the real RJ45 port openings on the server
front panel through the wrist RGB-D camera, then physically grasps the plug
housing and inserts its nose into the nearest observed port.
"""

from __future__ import annotations

from typing import Any

import numpy as np

PLUGIN_META = {
    "task_id": "connector",
    "uses_ground_truth": False,
    "observes": ["overhead_rgbd_blue_plug", "wrist_rgbd_server_ports"],
}

# Server port row local geometry (from scripts/assets/build_app_scenes.py
# build_connector_objects); used only by the post-attempt independent verifier.
_SERVER_PORT_YS = (-0.13, -0.07, -0.01, 0.05)
_SERVER_PORT_Z = 0.110
_SERVER_PORT_FACE_X = -0.005
_SERVER_PORT_BACK_X = 0.014


def _connected_components(mask: np.ndarray) -> list[list[tuple[int, int]]]:
    H, W = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    comps: list[list[tuple[int, int]]] = []
    for y in range(H):
        for x in range(W):
            if not mask[y, x] or seen[y, x]:
                continue
            stack = [(y, x)]
            seen[y, x] = True
            pts: list[tuple[int, int]] = []
            while stack:
                yy, xx = stack.pop()
                pts.append((yy, xx))
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        ny, nx = yy + dy, xx + dx
                        if 0 <= ny < H and 0 <= nx < W and mask[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True
                            stack.append((ny, nx))
            comps.append(pts)
    return comps


def _detect_server_ports(d: Any) -> dict[str, Any] | None:
    """Resolve the real RJ45 port row from a wrist RGB-D observation."""
    from PIL import Image

    from zion_agent.training.dataset_v2 import _pixel_world_points

    obs = d.observe("wrist", depth_grid=(160, 120))
    path = obs.get("image_path") or ""
    depth = obs.get("depth") or {}
    if not path or not depth:
        return None
    try:
        rgb = np.asarray(Image.open(path).convert("RGB")).astype(float)
    except Exception:
        return None
    R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx = np.maximum(np.maximum(R, G), B)
    mn = np.minimum(np.minimum(R, G), B)
    # Bright neutral steel bezel frames around each dark port opening.
    mask = (R > 80) & (G > 80) & (B > 80) & ((mx - mn) < 50)
    cands: list[dict[str, Any]] = []
    for pts in _connected_components(mask):
        n = len(pts)
        if n < 45 or n > 260:
            continue
        ys = np.asarray([p[0] for p in pts], dtype=int)
        xs = np.asarray([p[1] for p in pts], dtype=int)
        pw = int(xs.max() - xs.min() + 1)
        ph = int(ys.max() - ys.min() + 1)
        if pw < 11 or pw > 40 or ph < 8 or ph > 28:
            continue
        P = _pixel_world_points(path, depth, ys, xs)
        if P is None or len(P) < 30:
            continue
        P = np.asarray(P, dtype=float)
        P = P[np.all(np.isfinite(P), axis=1)]
        if len(P) < 30:
            continue
        # The bezel is a thin vertical ring ~34 mm wide x ~24 mm high.
        y_ext = float(P[:, 1].max() - P[:, 1].min())
        z_ext = float(P[:, 2].max() - P[:, 2].min())
        x_ext = float(P[:, 0].max() - P[:, 0].min())
        if not (0.020 <= y_ext <= 0.050 and 0.012 <= z_ext <= 0.036 and x_ext <= 0.025):
            continue
        lo = P.min(axis=0)
        hi = P.max(axis=0)
        front_x = float(np.percentile(P[:, 0], 20))
        cands.append(
            {
                "points": P,
                "center_y": float(0.5 * (lo[1] + hi[1])),
                "center_z": float(0.5 * (lo[2] + hi[2])),
                "front_x": front_x,
                "pixel_bbox": [int(ys.min()), int(xs.min()), int(ys.max()), int(xs.max())],
                "cells": n,
            }
        )
    if not cands:
        return None
    # Select the largest group of bezels sharing one horizontal server row.
    best_group: list[dict[str, Any]] = []
    for c in cands:
        grp = [
            o
            for o in cands
            if abs(o["center_z"] - c["center_z"]) <= 0.012
            and abs(o["front_x"] - c["front_x"]) <= 0.015
            and abs(o["center_y"] - c["center_y"]) <= 0.28
        ]
        if len(grp) > len(best_group):
            best_group = grp
    if len(best_group) < 2:
        return None
    # Refine each port centre from the front-most bezel face points only.
    ports: list[dict[str, Any]] = []
    front_pts_all: list[np.ndarray] = []
    for c in best_group:
        P = c["points"]
        front = P[P[:, 0] <= c["front_x"] + 0.0015]
        if len(front) < 10:
            front = P
        front_pts_all.append(front)
        lo = front.min(axis=0)
        hi = front.max(axis=0)
        ports.append(
            {
                "center_y": float(0.5 * (lo[1] + hi[1])),
                "center_z": float(0.5 * (lo[2] + hi[2])),
                "front_x": float(np.median(front[:, 0])),
                "points": front,
                "cells": c["cells"],
            }
        )
    # Fit the server front panel plane from the bezel front faces.
    all_pts = np.concatenate(front_pts_all, axis=0)
    mean = all_pts.mean(axis=0)
    cov = np.cov((all_pts - mean).T)
    try:
        _, evec = np.linalg.eigh(cov)
        normal = np.asarray(evec[:, 0], dtype=float)
    except Exception:
        normal = np.array([-1.0, 0.0, 0.0])
    camera = (depth.get("camera_pose") or {}).get("position_m") or [mean[0] - 0.3, mean[1], mean[2]]
    to_cam = np.asarray(camera, dtype=float) - mean
    if float(np.dot(normal, to_cam)) < 0.0:
        normal = -normal
    ln = float(np.linalg.norm(normal)) or 1.0
    normal = normal / ln
    # Keep the insertion/outward axis near horizontal (server front panel is vertical).
    if abs(float(normal[2])) > 0.25:
        normal[2] = 0.0
        hn = float(np.linalg.norm(normal)) or 1.0
        normal = normal / hn
    ports.sort(key=lambda p: p["center_y"])
    return {
        "ports": ports,
        "normal": [float(v) for v in normal],
        "insert_dir": [float(-v) for v in normal],
        "front_x": float(np.median(all_pts[:, 0])),
        "camera": "wrist",
    }


def _observe_plug(d: Any) -> dict[str, Any] | None:
    from PIL import Image

    from zion_agent.training.dataset_v2 import _pixel_world_points
    from zion_agent.training.goals_v2 import _color_mask, _select_by_task

    found = _select_by_task(
        d,
        cameras=["overhead", "wrist"],
        selector_override={"color": "blue", "color_min": 0.10, "max_extent": 0.16, "min_cells": 2, "rank": "largest"},
    )
    if found is None:
        return None
    obs, sel = found
    plane = float((obs.get("analysis") or {}).get("plane_z_m") or 0.0)
    bbox_c = [float(v) for v in (sel.get("bbox_center_m") or sel["centroid_world_m"])]
    lo = [float(v) for v in sel["lo_world_m"]]
    hi = [float(v) for v in sel["hi_world_m"]]
    top_z = float(hi[2])
    nose_x = float(hi[0])
    nose_y = float(bbox_c[1])
    center_z = float(0.5 * (lo[2] + hi[2]))
    width_y = max(0.008, float(hi[1] - lo[1]))
    try:
        rgb = np.asarray(Image.open(obs["image_path"]).convert("RGB"))
        mask = _color_mask(rgb, "blue")
        ys, xs = np.nonzero(mask)
        P = _pixel_world_points(obs["image_path"], obs["depth"], ys, xs) if len(ys) else None
        if P is not None and len(P):
            P = np.asarray(P, dtype=float)
            M = (
                (P[:, 2] > plane + 0.003)
                & (P[:, 2] < plane + 0.06)
                & (P[:, 0] >= lo[0] - 0.003)
                & (P[:, 0] <= hi[0] + 0.003)
                & (P[:, 1] >= lo[1] - 0.003)
                & (P[:, 1] <= hi[1] + 0.003)
            )
            Q = P[M]
            if len(Q) >= 20:
                top_z = float(np.percentile(Q[:, 2], 99))
                width_y = float(np.percentile(Q[:, 1], 95) - np.percentile(Q[:, 1], 5))
                width_y = max(0.012, width_y)
                # Body cross-section is approximately as tall as it is wide for
                # the RJ45 housing; use the directly observed top face to infer
                # the body centreline height (only the top/sides are visible).
                half_h = 0.45 * width_y
                center_z = float(top_z - half_h)
                x_cut = float(Q[:, 0].max() - 0.0015)
                front = Q[Q[:, 0] >= x_cut]
                if len(front) >= 3:
                    nose_x = float(np.median(front[:, 0]))
                    nose_y = float(np.median(front[:, 1]))
    except Exception:
        pass
    return {
        "obs": obs,
        "sel": sel,
        "plane_z_m": plane,
        "bbox_center": bbox_c,
        "lo": lo,
        "hi": hi,
        "top_z": top_z,
        "center_z": center_z,
        "width_y": width_y,
        "nose_point": [nose_x, nose_y, center_z],
    }


def _dbg(tag: str, **kw: Any) -> None:
    import os as _os
    import sys as _sys

    if not _os.environ.get("DEBUG_CONN"):
        return
    print("CONNDBG", tag, kw, file=_sys.stderr)


def policy_connector_insert(d: Any) -> tuple[bool, str]:
    from zion_agent.mathutil import quat_to_mat
    from zion_agent.training.goals_v2 import (
        TOOL_CONTACT_OFFSET_X_M,
        _candidate_approach_dir,
        _primary_orientation,
    )

    plug = _observe_plug(d)
    if plug is None:
        return False, "plug_not_detected"
    ports = _detect_server_ports(d)
    if ports is None or not ports.get("ports"):
        return False, "server_ports_not_detected"
    plug_y = float(plug["bbox_center"][1])
    port = min(ports["ports"], key=lambda p: abs(float(p["center_y"]) - plug_y))
    origin = np.array([float(port["front_x"]), float(port["center_y"]), float(port["center_z"])], dtype=float)
    insert_dir = np.asarray(ports["insert_dir"], dtype=float)
    insert_dir = insert_dir / max(float(np.linalg.norm(insert_dir)), 1e-9)
    if float(np.dot(insert_dir, origin - np.asarray(plug["nose_point"], dtype=float))) < 0.0:
        insert_dir = -insert_dir
    _dbg(
        "observed",
        plug={k: plug[k] for k in ("bbox_center", "nose_point", "center_z", "top_z", "width_y")},
        port=port["center_y"] and {"y": port["center_y"], "z": port["center_z"], "front_x": port["front_x"]},
        n_ports=len(ports["ports"]),
        normal=ports["normal"],
        insert_dir=insert_dir.tolist(),
    )
    d.result.privileged["goal_evidence"] = {
        "observed_plugin_nose_m": [round(float(v), 4) for v in plug["nose_point"]],
        "observed_port_m": [round(float(v), 4) for v in origin],
        "observed_insert_dir": [round(float(v), 4) for v in insert_dir],
        "observed_ports_yz": [[round(float(p["center_y"]), 4), round(float(p["center_z"]), 4)] for p in ports["ports"]],
    }

    # Grasp the actual blue plug housing (centre of the observed housing bbox).
    ori = _primary_orientation(d.task, d.plan)
    adir = np.asarray(_candidate_approach_dir(ori), dtype=float)
    grasp_xyz = [
        float(plug["bbox_center"][0]),
        float(plug["bbox_center"][1]),
        round(
            float(
                max(
                    plug["plane_z_m"] + 0.008,
                    min(plug["top_z"] - 0.002, 0.5 * (plug["plane_z_m"] + plug["top_z"]) + 0.002),
                )
            ),
            4,
        ),
    ]
    tcp_g = [
        round(grasp_xyz[0] + float(TOOL_CONTACT_OFFSET_X_M) * float(adir[0]), 4),
        round(grasp_xyz[1] + float(TOOL_CONTACT_OFFSET_X_M) * float(adir[1]), 4),
        round(grasp_xyz[2], 4),
    ]
    hover = [tcp_g[0], tcp_g[1], round(tcp_g[2] + 0.070, 4)]
    sel_o, tried = d.choose_orientation(d.arm, hover, [ori])
    d.result.privileged.setdefault("orientation_trials", []).append(
        {"target": hover, "selected": (sel_o or {}).get("candidate"), "tried": tried[:6]}
    )
    if sel_o is None:
        return False, "grasp_hover_ik_unreachable"
    d._last_selected = sel_o["candidate"]
    if not d.set_gripper(d.arm, 100.0):
        return False, "gripper_open_failed"
    mv_h = d.move_pose(
        d.arm, hover, sel_o["candidate"], hover_joints=sel_o.get("joints"), duration_s=1.0, timeout_s=15.0
    )
    if not d.ok(mv_h):
        return False, "grasp_hover_failed"
    ok_d, det_d = d._move_linear_candidates(d.arm, tcp_g, sel_o["candidate"], max_step_m=0.004, duration_s=0.5)
    if not ok_d:
        return False, "grasp_descend_failed"
    tcp0 = d.call(
        "get_tcp_pose",
        dict(d.arm_args()),
        text="Read TCP pose at the plug grasp point to relate the observed plug nose.",
    )
    td = tcp0.get("data") or {}
    p0 = [float(v) for v in (td.get("position_m") or tcp_g)]
    q0 = [float(v) for v in (td.get("quaternion_wxyz") or [1, 0, 0, 0])]
    R0 = quat_to_mat(q0)
    local_tip = R0.T @ (np.asarray(plug["nose_point"], dtype=float) - np.asarray(p0, dtype=float))
    gr = d.call(
        "grasp_object",
        {
            **d.arm_args(),
            "target_force_n": 10.0,
            "step_percent": 4.0,
            "fine_step_percent": 1.0,
            "expected_width_m": 0.021,
            "timeout_s": 6.0,
        },
        text="Close the fingers across the blue plug housing with bounded force feedback.",
    )
    gd = gr.get("data") or {}
    if not d.ok(gr) or gd.get("state") != "force_reached":
        return False, "plug_grasp_failed"
    if not d.move_relative(d.arm, dx=0.0, dy=0.0, dz=0.060, duration_s=0.5, timeout_s=10.0):
        return False, "plug_lift_failed"
    _dbg("after_grasp", p0=p0, local_tip=local_tip.tolist(), grasp=gd.get("final_width_m"))

    # Carry at fixed orientation and insert straight along the observed port axis.
    desired_tip = origin + insert_dir * 0.0125
    tcp_target = desired_tip - R0 @ local_tip
    cur = d.call(
        "get_tcp_pose", dict(d.arm_args()), text="Read current held TCP pose before the guarded insertion transit."
    )
    p_cur = [float(v) for v in ((cur.get("data") or {}).get("position_m") or p0)]
    safe_z = max(float(p_cur[2]) + 0.075, float(tcp_target[2]) + 0.090, 0.29)
    if not d.move_linear_current(d.arm, [p_cur[0], p_cur[1], safe_z], max_step_m=0.004, duration_s=1.1):
        return False, "plug_safe_lift_failed"
    pre = [
        float(tcp_target[0] - insert_dir[0] * 0.050),
        float(tcp_target[1] - insert_dir[1] * 0.050),
        float(tcp_target[2] - insert_dir[2] * 0.050),
    ]
    if not d.move_linear_current(d.arm, [pre[0], pre[1], safe_z], max_step_m=0.004, duration_s=1.4):
        return False, "plug_transit_high_failed"
    if not d.move_linear_current(d.arm, [pre[0], pre[1], pre[2]], max_step_m=0.003, duration_s=1.2):
        return False, "plug_descend_pre_failed"
    for frac, step_m, dur in ((0.45, 0.0025, 0.8), (0.85, 0.0018, 0.8), (1.0, 0.0012, 0.8)):
        px = pre[0] + (float(tcp_target[0]) - pre[0]) * frac
        py = pre[1] + (float(tcp_target[1]) - pre[1]) * frac
        pz = pre[2] + (float(tcp_target[2]) - pre[2]) * frac
        if not d.move_linear_current(d.arm, [px, py, pz], max_step_m=step_m, duration_s=dur):
            return False, "plug_insert_failed"
    if not d.set_gripper(d.arm, 100.0, duration_s=0.7):
        return False, "plug_release_failed"
    d.call("get_effort", dict(d.arm_args()), text="Read force/opening after release to confirm a clean release.")
    retract = tcp_target - insert_dir * 0.080
    if not d.move_linear_current(
        d.arm, [float(retract[0]), float(retract[1]), float(retract[2])], max_step_m=0.004, duration_s=1.0
    ):
        return False, "plug_retract_failed"
    d.result.privileged["goal_evidence"].update(
        {
            "tcp_target_m": [round(float(v), 4) for v in tcp_target],
            "desired_tip_m": [round(float(v), 4) for v in desired_tip],
        }
    )
    return True, ""


def verify_connector_insert(
    app: Any, task: dict[str, Any], result: Any, init_pose: dict[str, Any] | None
) -> dict[str, Any]:
    from zion_agent.mathutil import quat_rotate, quat_to_mat
    from zion_agent.training.goals_v2 import _body_final_pose, _extract_telemetry_values_generic

    try:
        import mujoco
    except Exception:
        mujoco = None

    eng = app.engine
    pose = _body_final_pose(eng, "ethernet_plug")
    server_pose = _body_final_pose(eng, "server") or {"position_m": [0.5, -0.04, 0.10], "quaternion_wxyz": [1, 0, 0, 0]}
    R_srv = quat_to_mat(server_pose.get("quaternion_wxyz") or [1, 0, 0, 0])
    srv_pos = np.asarray(server_pose["position_m"], dtype=float)
    insert_dir = R_srv @ np.array([1.0, 0.0, 0.0])
    checks: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {}
    tele = _extract_telemetry_values_generic(result)
    np.asarray(
        quat_rotate(pose.get("quaternion_wxyz") or [1, 0, 0, 0], [0.0, 0.0, 1.0]), dtype=float
    ) if pose else np.zeros(3)
    ok_seated = False
    if pose is not None:
        pos = np.asarray(pose["position_m"], dtype=float)
        nose_dir = np.asarray(quat_rotate(pose.get("quaternion_wxyz") or [1, 0, 0, 0], [-1.0, 0.0, 0.0]), dtype=float)
        nose_dir = nose_dir / max(float(np.linalg.norm(nose_dir)), 1e-9)
        nose_tip = pos + nose_dir * 0.022
        best: dict[str, Any] | None = None
        for idx, py in enumerate(_SERVER_PORT_YS):
            entry = srv_pos + R_srv @ np.array([_SERVER_PORT_FACE_X, float(py), _SERVER_PORT_Z])
            rel = nose_tip - entry
            along = float(np.dot(rel, insert_dir))
            lateral_vec = rel - along * insert_dir
            lateral = float(np.linalg.norm(lateral_vec))
            axis_dot = float(np.dot(nose_dir, insert_dir))
            rec = {"port_index": idx, "entry": entry, "along": along, "lateral": lateral, "axis_dot": axis_dot}
            if best is None or lateral < best["lateral"]:
                best = rec
        assert best is not None
        axis_ok = bool(best["axis_dot"] >= 0.85)
        lateral_ok = bool(best["lateral"] <= 0.008)
        depth_ok = bool(0.003 <= best["along"] <= 0.0205)
        ok_seated = bool(axis_ok and lateral_ok and depth_ok)
        metrics.update(
            {
                "plug_position_m": [round(float(v), 4) for v in pos],
                "nose_tip_m": [round(float(v), 4) for v in nose_tip],
                "inserted_port_index": int(best["port_index"]),
                "port_entry_m": [round(float(v), 4) for v in best["entry"]],
                "insert_dir": [round(float(v), 3) for v in insert_dir],
                "nose_axis_dot_insert_dir": round(float(best["axis_dot"]), 4),
                "lateral_error_m": round(float(best["lateral"]), 4),
                "insertion_depth_m": round(float(best["along"]), 4),
            }
        )
        checks.append(
            {
                "id": "ethernet_plug_seated_in_real_server_port",
                "passed": ok_seated,
                "evidence": {
                    "port_index": int(best["port_index"]),
                    "nose_axis_dot": round(float(best["axis_dot"]), 4),
                    "lateral_error_m": round(float(best["lateral"]), 4),
                    "insertion_depth_m": round(float(best["along"]), 4),
                    "min_depth_m": 0.003,
                    "max_depth_m": 0.0205,
                    "max_lateral_m": 0.008,
                },
            }
        )
    else:
        checks.append(
            {
                "id": "ethernet_plug_seated_in_real_server_port",
                "passed": False,
                "evidence": {"reason": "plug_pose_unavailable"},
            }
        )

    # Physical contact evidence with the server body at the final state.
    contact_seen = False
    if mujoco is not None:
        try:
            model = eng.model
            data = eng.data
            for ci in range(int(data.ncon)):
                con = data.contact[ci]
                g1 = int(model.geom_bodyid[int(con.geom1)])
                g2 = int(model.geom_bodyid[int(con.geom2)])
                b1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, g1) or ""
                b2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, g2) or ""
                if {b1, b2} == {"ethernet_plug", "server"}:
                    contact_seen = True
                    break
        except Exception:
            contact_seen = False
    metrics["final_server_plug_contact"] = bool(contact_seen)
    checks.append(
        {
            "id": "plug_in_contact_with_server",
            "passed": bool(contact_seen),
            "evidence": {"plug_server_contact": bool(contact_seen)},
        }
    )

    force_ok = bool(not tele["damage"] and not tele["overload"] and float(tele["peak_force_n"]) <= 30.0)
    metrics.update({"peak_force_n": tele["peak_force_n"], "damage": tele["damage"], "overload": tele["overload"]})
    checks.append(
        {
            "id": "bounded_force_no_damage",
            "passed": force_ok,
            "evidence": {
                "peak_force_n": tele["peak_force_n"],
                "max_allowed_n": 30.0,
                "damage": tele["damage"],
                "overload": tele["overload"],
            },
        }
    )
    ok = bool(ok_seated and contact_seen and force_ok)
    return {"ok": ok, "checks": checks, "metrics": metrics}


POLICY = policy_connector_insert
VERIFIER = verify_connector_insert
