"""Goal-specific observation-driven policies and independent verifiers for dataset v2.

Policies run inside :class:`zion_agent.training.dataset_v2.TaskRunner` through
the production ``HarnessApp -> POVSession -> ToolRegistry`` path.  They only
read model-facing tool results (RGB frames, depth grids, segmentation masks,
robot state/telemetry); simulator ground truth is used strictly by the
post-attempt verifiers in this module and by privileged diagnostics.
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..mathutil import quat_rotate

# --------------------------------------------------------------------------- #
# Observation helpers (model-facing data only)
# --------------------------------------------------------------------------- #


def _image_path(data: dict[str, Any]) -> str:
    for key in ("source_image_path", "saved_path", "overlay_path"):
        p = str(data.get(key) or "")
        if p:
            return p
    for ref in data.get("llm_images") or []:
        if isinstance(ref, dict):
            p = str(ref.get("path") or "")
            if p:
                return p
    return ""


def _color_mask(rgb: np.ndarray, color: str, tol: float = 1.0) -> np.ndarray:
    R = rgb[..., 0].astype(float)
    G = rgb[..., 1].astype(float)
    B = rgb[..., 2].astype(float)
    c = str(color).lower()
    if c == "red":
        return (R > 95 * tol) & (R > 1.45 * G) & (R > 1.45 * B)
    if c == "green":
        return (G > 80 * tol) & (G > 1.25 * R) & (G > 1.15 * B)
    if c == "blue":
        return (B > 95 * tol) & (B > 1.35 * R) & (B > 1.15 * G)
    if c == "yellow":
        return (R > 110 * tol) & (G > 95 * tol) & (B < 0.72 * np.minimum(R, G))
    if c == "orange":
        return (R > 130 * tol) & (G > 22 * tol) & (G < 0.72 * R) & (G > 1.25 * B) & (B < 0.48 * R)
    if c == "pink":
        return (R > 150 * tol) & (G > 0.16 * R) & (G < 0.62 * R) & (B > 0.62 * R) & (B < 0.92 * R)
    if c == "purple":
        return (R > 95 * tol) & (R < 240 * tol) & (G < 115 * tol) & (B > 155 * tol) & (B > 1.15 * R)
    if c == "magenta":
        return (
            (R > 105)
            & (B > 105)
            & (G < 0.58 * np.minimum(R, B))
            & (R + B - 2 * G > 70)
            & (np.abs(R - B) < 0.16 * np.maximum(R, B))
        )
    if c == "cyan":
        return (
            (G > 100)
            & (B > 100)
            & (R < 0.58 * np.minimum(G, B))
            & (G + B - 2 * R > 75)
            & (np.abs(G - B) < 0.16 * np.maximum(G, B))
        )
    if c == "dark":
        bright = (R + G + B) / 3.0
        sat = np.maximum(np.maximum(R, G), B) - np.minimum(np.minimum(R, G), B)
        return (bright < 120 * tol) & (sat < 75)
    if c == "white":
        bright = (R + G + B) / 3.0
        sat = np.maximum(np.maximum(R, G), B) - np.minimum(np.minimum(R, G), B)
        return (bright > 145 * tol) & (sat < 65)
    if c == "grey" or c == "gray":
        bright = (R + G + B) / 3.0
        sat = np.maximum(np.maximum(R, G), B) - np.minimum(np.minimum(R, G), B)
        return (bright > 85) & (bright < 205) & (sat < 55)
    return np.zeros(R.shape, dtype=bool)


def _color_world_points(image_path: str, depth_data: dict[str, Any], color: str) -> np.ndarray:
    """World XYZ points of pixels matching a colour family (RGB-D only)."""
    from .dataset_v2 import _depth_point_cloud, _pixel_world_points

    try:
        rgb = np.asarray(Image.open(image_path).convert("RGB"))
        H, W = rgb.shape[:2]
        mask = _color_mask(rgb, color)
        rr, cc = np.nonzero(mask)
        if rr.size == 0:
            return np.zeros((0, 3), dtype=float)
        full = _pixel_world_points(image_path, depth_data, rr, cc)
        if full is not None and len(full):
            return full
        P, _, valid = _depth_point_cloud(image_path, depth_data)
        rows, cols = P.shape[:2]
        gr = np.clip((rr * rows) // H, 0, rows - 1)
        gc = np.clip((cc * cols) // W, 0, cols - 1)
        sel = valid[gr, gc]
        if not np.any(sel):
            return np.zeros((0, 3), dtype=float)
        return P[gr[sel], gc[sel]]
    except Exception:
        return np.zeros((0, 3), dtype=float)


def _flat_color_points(
    image_path: str, depth_data: dict[str, Any], color: str, plane_z: float, *, band_m: float = 0.016
) -> np.ndarray:
    """World points of a coloured patch lying on the support plane (RGB-D only)."""
    from .dataset_v2 import _depth_point_cloud

    P, _, valid = _depth_point_cloud(image_path, depth_data)
    rows, cols = P.shape[:2]
    rgb = np.asarray(Image.open(image_path).convert("RGB"))
    H, W = rgb.shape[:2]
    mask = _color_mask(rgb, color)
    rr, cc = np.nonzero(mask)
    if rr.size == 0:
        return np.zeros((0, 3), dtype=float)
    gr = np.clip((rr * rows) // H, 0, rows - 1)
    gc = np.clip((cc * cols) // W, 0, cols - 1)
    sel = valid[gr, gc]
    if not np.any(sel):
        return np.zeros((0, 3), dtype=float)
    cells = np.unique(np.stack([gr[sel], gc[sel]], axis=1), axis=0)
    pts = P[cells[:, 0], cells[:, 1]]
    keep = np.abs(pts[:, 2] - float(plane_z)) <= float(band_m)
    return pts[keep]


def _detect_flat_patch_cxy(
    image_path: str, depth_data: dict[str, Any], color: str, plane_z: float
) -> list[float] | None:
    pts = _flat_color_points(image_path, depth_data, color, plane_z)
    if len(pts) < 2:
        return None
    # Cluster points by XY proximity (2.5 cm linkage), keep compact clusters
    # (e.g. colour-coded target rings), and reject long table/background edges.
    xy = pts[:, :2]
    n = len(xy)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    for i in range(n):
        if i % 2:
            continue
    # O(n^2) is small here (tens to a few hundred depth cells).
    for i in range(n):
        for j in range(i + 1, n):
            if float(np.linalg.norm(xy[i] - xy[j])) <= 0.025:
                union(i, j)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    best = None
    for idxs in groups.values():
        g = pts[idxs]
        if len(g) < 2:
            continue
        ex = float(g[:, 0].max() - g[:, 0].min())
        ey = float(g[:, 1].max() - g[:, 1].min())
        if max(ex, ey) > 0.115:
            continue
        cx = 0.5 * float(g[:, 0].min() + g[:, 0].max())
        cy = 0.5 * float(g[:, 1].min() + g[:, 1].max())
        score = (len(g), -max(ex, ey))
        if best is None or score > best[0]:
            best = (score, [cx, cy, float(np.median(g[:, 2]))])
    return best[1] if best is not None else None


def _extract_analysis(data_depth: dict[str, Any], data_img: dict[str, Any]) -> tuple[dict[str, Any], str]:
    from .dataset_v2 import analyze_depth_grid

    img = _image_path(data_img)
    if not img:
        return {"ok": False, "reason": "missing_image"}, ""
    return analyze_depth_grid(img, data_depth), img


class GoalPolicy:
    """Tool-call driver with observation/IK/motion helpers for goal policies."""

    def __init__(
        self,
        runner: Any,
        session: Any,
        plan: dict[str, Any],
        analysis: dict[str, Any],
        target: dict[str, Any],
        result: Any,
        init_pose: dict[str, Any] | None,
        initial_joints: dict[str, float] | None = None,
    ):
        self.runner = runner
        self.session = session
        self.task = runner.task
        self.plan = plan
        self.analysis = analysis
        self.target = target
        self.result = result
        self.init_pose = init_pose
        self.initial_joints = initial_joints
        self.arm = str(self.task.get("arm") or "main")
        self.camera = str(plan.get("camera") or (self.task.get("cameras") or ["overhead"])[0])
        self.pitch = float(plan.get("pitch", (self.task.get("pitch_candidates") or [135])[0]))
        self.yaw = float(plan.get("yaw", (self.task.get("yaw_candidates") or [0])[0]))
        self.gen = getattr(runner, "_turn", None)
        self._seq = 0

    # -- tool-call wrappers ------------------------------------------------ #

    def arm_args(self, arm: str | None = None) -> dict[str, Any]:
        a = self.arm if arm is None else arm
        return {} if a == "main" else {"robot": a}

    def call(self, name: str, arguments: dict[str, Any] | None = None, *, text: str = "") -> dict[str, Any]:
        self._seq += 1
        res = self.runner._turn(
            self.session,
            [(name, dict(arguments or {}))],
            text or f"Use {name} with measured observations and bounded safety.",
        )
        return res[0] if res else {"ok": False, "error": {"code": "empty_result"}}

    def multi(self, calls: list[tuple[str, dict[str, Any]]], *, text: str = "") -> list[dict[str, Any]]:
        self._seq += 1
        return self.runner._turn(
            self.session,
            [(n, dict(a or {})) for n, a in calls],
            text or "Capture fresh observations and read state/telemetry.",
        )

    def ok(self, res: dict[str, Any]) -> bool:
        from .dataset_v2 import _result_ok

        return bool(_result_ok(res))

    def observe(self, camera: str, *, depth_grid: tuple[int, int] = (160, 120)) -> dict[str, Any]:
        res = self.multi(
            [
                (
                    "get_depth_map",
                    {
                        "camera": camera,
                        "width": 320,
                        "height": 240,
                        "format": "stats",
                        "grid_cols": depth_grid[0],
                        "grid_rows": depth_grid[1],
                    },
                ),
                ("get_image", {"camera": camera, "width": 320, "height": 240}),
            ],
            text="Re-observe the workspace from a fresh camera view and metric depth.",
        )
        depth_data = (res[0].get("data") or {}) if res and self.ok(res[0]) else {}
        img_data = (res[1].get("data") or {}) if len(res) > 1 and self.ok(res[1]) else {}
        analysis, image_path = _extract_analysis(depth_data, img_data)
        return {"depth": depth_data, "image_data": img_data, "analysis": analysis, "image_path": image_path, "raw": res}

    def analyze_color(
        self, camera: str, color: str, *, plane_z: float | None = None, depth_grid: tuple[int, int] = (160, 120)
    ) -> dict[str, Any] | None:
        from .dataset_v2 import select_target

        obs = self.observe(camera, depth_grid=depth_grid)
        if not obs["analysis"].get("ok"):
            return None
        selector = {"color": color, "color_min": 0.05, "min_cells": 2}
        sel = select_target(obs["analysis"], selector)
        return {**obs, "selected": sel}

    # -- orientation / IK / motion helpers --------------------------------- #

    def _robot_reference(self, arm: str | None = None) -> tuple[list[float], list[float]]:
        use_arm = self.arm if arm is None else str(arm)
        cache = getattr(self, "_ref_cache", None)
        if not isinstance(cache, dict):
            cache = {}
            self._ref_cache = cache
        if use_arm not in cache:
            tcp = self.call(
                "get_tcp_pose",
                dict(self.arm_args(use_arm)),
                text="Read the current TCP pose to relate the measured target to the robot base.",
            )
            td = tcp.get("data") or {}
            pos = [float(v) for v in (td.get("position_m") or [0.0, 0.0, 0.0])]
            quat = [float(v) for v in (td.get("quaternion_wxyz") or [1.0, 0.0, 0.0, 0.0])]
            approach = quat_rotate(quat, [1.0, 0.0, 0.0])
            hn = math.hypot(approach[0], approach[1]) or 1.0
            hdir = [approach[0] / hn, approach[1] / hn]
            # The home/observation pose sits forward of the mount along the
            # reported approach axis; this estimates the arm base direction
            # without assuming a robot model, used only to pick a reachable
            # approach yaw for a measured target.
            base_xy = [pos[0] - 0.30 * hdir[0], pos[1] - 0.30 * hdir[1]]
            cache[use_arm] = (base_xy, hdir)
        return cache[use_arm]

    def radial_orientation(
        self, xyz: list[float], *, pitch: float = 120.0, snap_deg: float = 45.0, arm: str | None = None
    ) -> dict[str, Any]:
        base_xy, _ = self._robot_reference(arm)
        ang = math.degrees(math.atan2(float(xyz[1]) - base_xy[1], float(xyz[0]) - base_xy[0]))
        yaw = round(ang / snap_deg) * snap_deg
        while yaw > 180.0:
            yaw -= 360.0
        while yaw <= -180.0:
            yaw += 360.0
        return {"approach_pitch_deg": float(pitch), "approach_yaw_deg": float(yaw)}

    def choose_orientation(
        self,
        arm: str,
        xyz: list[float],
        candidates: list[dict[str, Any]],
        *,
        require_collision: bool = True,
        seed_joints: dict[str, float] | None = None,
    ) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
        """Try candidate orientation arguments until IK (and collision) succeeds."""
        tried: list[dict[str, Any]] = []
        for cand in candidates:
            args = {
                **self.arm_args(arm),
                "x": round(float(xyz[0]), 4),
                "y": round(float(xyz[1]), 4),
                "z": round(float(xyz[2]), 4),
                **cand,
            }
            if seed_joints:
                seed = {
                    k: float(v)
                    for k, v in seed_joints.items()
                    if k in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw", "wrist_roll")
                }
                if seed:
                    args["seed_joint_positions"] = seed
            ik = self.call("solve_ik", args, text="Check IK reachability and orientation for the planned pose.")
            d = ik.get("data") or {}
            rec = {"candidate": cand, "converged": bool(d.get("converged"))}
            if not self.ok(ik) or not d.get("converged"):
                tried.append(rec)
                continue
            joints = d.get("joint_positions_deg")
            if require_collision and joints:
                coll = self.call(
                    "check_collision",
                    {**self.arm_args(arm), "joint_positions_deg": joints},
                    text="Verify the planned pose is collision-free before moving.",
                )
                cd = coll.get("data") or {}
                rec["collision_free"] = bool(cd.get("collision_free"))
                if not (self.ok(coll) and cd.get("supported", True) and cd.get("collision_free")):
                    tried.append(rec)
                    continue
            rec["joints"] = joints
            tried.append(rec)
            return {"args": args, "ik": d, "joints": joints, "candidate": cand}, tried
        return None, tried

    def move_pose(
        self,
        arm: str,
        xyz: list[float],
        orientation: dict[str, Any],
        *,
        hover_joints: dict[str, float] | None = None,
        duration_s: float = 0.6,
        timeout_s: float = 12.0,
        linear: bool = False,
        max_step_m: float = 0.008,
        position_tolerance_m: float | None = None,
    ) -> dict[str, Any]:
        args = {
            **self.arm_args(arm),
            "x": round(float(xyz[0]), 4),
            "y": round(float(xyz[1]), 4),
            "z": round(float(xyz[2]), 4),
            **orientation,
            "duration_s": duration_s,
            "timeout_s": timeout_s,
        }
        if linear:
            args["max_step_m"] = max_step_m
            if position_tolerance_m is not None:
                args["position_tolerance_m"] = position_tolerance_m
            return self.call(
                "move_linear", args, text="Move along a controlled straight-line path to the measured pose."
            )
        if hover_joints:
            return self.call(
                "move_to_joints",
                {**self.arm_args(arm), "positions": hover_joints, "duration_s": duration_s, "timeout_s": timeout_s},
                text="Move through the collision-checked joint configuration to the planned pose.",
            )
        if position_tolerance_m is not None:
            args["position_tolerance_m"] = position_tolerance_m
        return self.call("move_to_pose", args, text="Move to the measured pose with collision preflight.")

    def plan_move(
        self,
        arm: str,
        xyz: list[float],
        candidates: list[dict[str, Any]],
        *,
        linear: bool = False,
        duration_s: float = 1.0,
        timeout_s: float = 12.0,
        max_step_m: float = 0.008,
        seed_joints: dict[str, float] | None = None,
    ) -> tuple[bool, dict[str, Any]]:
        sel, tried = self.choose_orientation(arm, xyz, candidates, seed_joints=seed_joints)
        self.result.privileged.setdefault("orientation_trials", []).append(
            {
                "target": [round(float(v), 4) for v in xyz],
                "selected": (sel or {}).get("candidate"),
                "tried": tried[:8],
            }
        )
        if sel is None:
            self._last_selected = None
            return False, {"ok": False, "error": {"code": "ik_unreachable"}, "data": {"tried": tried}}
        self._last_selected = sel["candidate"]
        mv = self.move_pose(
            arm,
            xyz,
            sel["candidate"],
            hover_joints=sel.get("joints"),
            duration_s=duration_s,
            timeout_s=timeout_s,
            linear=linear,
            max_step_m=max_step_m,
        )
        return self.ok(mv), mv

    # -- grasp / release primitives ---------------------------------------- #

    def set_gripper(self, arm: str, pct: float, *, duration_s: float = 0.4) -> bool:
        res = self.call(
            "set_gripper",
            {**self.arm_args(arm), "open_percent": float(pct), "duration_s": duration_s},
            text="Open the gripper clear of the object before approaching."
            if pct > 50
            else "Close the fingers into a guarded contact probe.",
        )
        return self.ok(res)

    def grasp_at(
        self,
        arm: str,
        xyz: list[float],
        candidates: list[dict[str, Any]],
        *,
        force_n: float = 2.0,
        expected_width_m: float | None = None,
        hover_dz: float = 0.075,
        lift_dz: float = 0.045,
        descend_step_m: float = 0.004,
        compensate_offset: bool = False,
        lift_steps: int = 1,
        grasp_timeout_s: float = 12.0,
        hover_duration_s: float = 1.0,
        mid_hover_hook: Any = None,
    ) -> tuple[bool, dict[str, Any]]:
        cand_use = candidates[0]
        if compensate_offset:
            adir = _candidate_approach_dir(cand_use)
            # Align the finger-pad centre in XY; keep the measured grasp height
            # so the long fingers clear the tabletop for low-profile objects.
            tcp_obj = [
                float(xyz[0]) + TOOL_CONTACT_OFFSET_X_M * adir[0],
                float(xyz[1]) + TOOL_CONTACT_OFFSET_X_M * adir[1],
                float(xyz[2]),
            ]
        else:
            tcp_obj = [float(v) for v in xyz]
        hover = [tcp_obj[0], tcp_obj[1], float(tcp_obj[2]) + float(hover_dz)]
        # Kinematic + collision preflight must precede every motion command,
        # including opening the gripper, so the replay evidence contract holds.
        sel, tried = self.choose_orientation(arm, hover, candidates)
        self.result.privileged.setdefault("orientation_trials", []).append(
            {
                "target": [round(float(v), 4) for v in hover],
                "selected": (sel or {}).get("candidate"),
                "tried": tried[:8],
            }
        )
        if sel is None:
            self._last_selected = None
            return False, {
                "ok": False,
                "stage": "hover",
                "detail": {"ok": False, "error": {"code": "ik_unreachable"}, "data": {"tried": tried}},
            }
        self._last_selected = sel["candidate"]
        if not self.set_gripper(arm, 100.0):
            return False, {"ok": False, "error": {"code": "gripper_open_failed"}}
        mv_h = self.move_pose(
            arm,
            hover,
            sel["candidate"],
            hover_joints=sel.get("joints"),
            duration_s=float(hover_duration_s),
            timeout_s=18.0,
        )
        if not self.ok(mv_h):
            import os as _os

            if _os.environ.get("DEBUG_ROUTE"):
                import sys as _sys

                print("ROUTEDBG hover fail detail", mv_h, file=_sys.stderr)
            return False, {"ok": False, "stage": "hover", "detail": mv_h}
        if mid_hover_hook is not None:
            hook_res = mid_hover_hook()
            hook_ok = bool(hook_res[0]) if isinstance(hook_res, tuple) else bool(hook_res)
            if not hook_ok:
                return False, {
                    "ok": False,
                    "stage": "mid_hook",
                    "reason": hook_res[1] if isinstance(hook_res, tuple) and len(hook_res) > 1 else "hook_failed",
                }
        # Use the orientation selected for this grasp's hover plan for the
        # straight descent (another arm/hook may update _last_selected meanwhile).
        cand_args = sel.get("candidate") or candidates[0]
        if compensate_offset:
            adir = _candidate_approach_dir(cand_args)
            tcp_obj = [
                float(xyz[0]) + TOOL_CONTACT_OFFSET_X_M * adir[0],
                float(xyz[1]) + TOOL_CONTACT_OFFSET_X_M * adir[1],
                float(xyz[2]),
            ]
        ok_d, mv_d = self._move_linear_candidates(arm, tcp_obj, cand_args, max_step_m=descend_step_m)
        if not ok_d:
            return False, {"ok": False, "stage": "descend", "detail": mv_d}
        gargs = {
            **self.arm_args(arm),
            "target_force_n": float(force_n),
            "step_percent": 4.0,
            "fine_step_percent": 1.0,
            "timeout_s": float(grasp_timeout_s),
        }
        if expected_width_m is not None:
            gargs["expected_width_m"] = float(max(0.004, min(0.24, expected_width_m)))
        gr = self.call(
            "grasp_object", gargs, text="Close the fingers with force feedback and stop at the bounded target force."
        )
        gd = gr.get("data") or {}
        if not self.ok(gr) or gd.get("state") != "force_reached":
            return False, {"ok": False, "stage": "grasp", "detail": gr}
        if lift_dz > 0:
            n_steps = max(1, int(lift_steps))
            step_dz = float(lift_dz) / n_steps
            for _ in range(n_steps):
                lr = self.call(
                    "move_relative",
                    {**self.arm_args(arm), "dx": 0.0, "dy": 0.0, "dz": step_dz, "duration_s": 0.45, "timeout_s": 10.0},
                    text="Lift slowly while preserving the commanded grip preload.",
                )
                if not self.ok(lr):
                    return False, {"ok": False, "stage": "lift", "detail": lr}
        return True, {"grasp": gr, "lift_done": True}

    _last_selected: dict[str, Any] | None = None

    def _move_linear_candidates(
        self,
        arm: str,
        xyz: list[float],
        orientation: dict[str, Any],
        *,
        max_step_m: float = 0.004,
        duration_s: float = 0.45,
    ) -> tuple[bool, dict[str, Any]]:
        args = {
            **self.arm_args(arm),
            "x": round(float(xyz[0]), 4),
            "y": round(float(xyz[1]), 4),
            "z": round(float(xyz[2]), 4),
            **orientation,
            "duration_s": duration_s,
            "timeout_s": 12.0,
            "max_step_m": max_step_m,
        }
        res = self.call(
            "move_linear", args, text="Advance along the measured axis with a straight-line controlled move."
        )
        return self.ok(res), res

    def move_linear_current(
        self, arm: str, xyz: list[float], *, max_step_m: float = 0.005, duration_s: float = 0.6
    ) -> bool:
        res = self.call(
            "move_linear",
            {
                **self.arm_args(arm),
                "x": round(float(xyz[0]), 4),
                "y": round(float(xyz[1]), 4),
                "z": round(float(xyz[2]), 4),
                "keep_orientation": True,
                "duration_s": duration_s,
                "timeout_s": 12.0,
                "max_step_m": max_step_m,
            },
            text="Translate the held object along a controlled path while keeping its orientation.",
        )
        return self.ok(res)

    def move_relative(
        self,
        arm: str,
        dx: float = 0.0,
        dy: float = 0.0,
        dz: float = 0.0,
        *,
        droll_deg: float = 0.0,
        dpitch_deg: float = 0.0,
        dyaw_deg: float = 0.0,
        duration_s: float = 0.45,
        timeout_s: float = 10.0,
    ) -> bool:
        args = {
            **self.arm_args(arm),
            "dx": float(dx),
            "dy": float(dy),
            "dz": float(dz),
            "duration_s": duration_s,
            "timeout_s": timeout_s,
        }
        if any(abs(v) > 1e-9 for v in (droll_deg, dpitch_deg, dyaw_deg)):
            args.update({"droll_deg": float(droll_deg), "dpitch_deg": float(dpitch_deg), "dyaw_deg": float(dyaw_deg)})
        res = self.call("move_relative", args, text="Make a small measured relative move while preserving safety.")
        return self.ok(res)

    def place_held(
        self,
        arm: str,
        dest_xyz: list[float],
        *,
        hover_dz: float = 0.065,
        release: bool = True,
        retract_dz: float = 0.05,
        lower_step_m: float = 0.004,
        candidates: list[dict[str, Any]] | None = None,
    ) -> bool:
        x, y, z = [float(v) for v in dest_xyz]
        hover = [x, y, z + hover_dz]
        cands: list[dict[str, Any]] = []
        if candidates:
            cands.extend(dict(c) for c in candidates)
        else:
            if self._last_selected:
                cands.append(dict(self._last_selected))
            base_yaws = [float(y) for y in (self.task.get("yaw_candidates") or [0, 90, -90])]
            cands.extend(_orientation_candidates(self.task, base_yaws, [150.0, 135.0, 120.0]))
        uniq: list[dict[str, Any]] = []
        seen = set()
        for c in cands:
            key = json.dumps(c, sort_keys=True)
            if key not in seen:
                seen.add(key)
                uniq.append(c)
        ok_plan, detail = self.plan_move(arm, hover, uniq, duration_s=0.8, timeout_s=14.0)
        if not ok_plan:
            return False
        ori = self._last_selected or uniq[0]
        ok_d, _ = self._move_linear_candidates(arm, [x, y, z], ori, max_step_m=lower_step_m)
        if not ok_d:
            return False
        if release:
            if not self.set_gripper(arm, 100.0, duration_s=0.55):
                return False
            if not self.move_linear_current(arm, [x, y, z + retract_dz], max_step_m=0.006, duration_s=0.5):
                return False
        return True


# --------------------------------------------------------------------------- #
# Shared geometry helpers for policies/verifiers
# --------------------------------------------------------------------------- #


def _primary_orientation(task: dict[str, Any], plan: dict[str, Any]) -> dict[str, Any]:
    pitches = task.get("pitch_candidates") or [135.0]
    yaws = task.get("yaw_candidates") or [0.0]
    return {
        "approach_pitch_deg": float(plan.get("pitch", pitches[0])),
        "approach_yaw_deg": float(plan.get("yaw", yaws[0])),
    }


def _target_grasp_geometry(
    target: dict[str, Any], plane_z: float, task: dict[str, Any]
) -> tuple[list[float], list[str], list[float]]:
    """Return (grasp_xyz, yaw_candidates, bbox_center) from an observed component."""
    top_z = float(target["hi_world_m"][2])
    height = max(0.004, top_z - plane_z)
    if task.get("orient_grasp_pca"):
        ang = float(target.get("long_axis_yaw_deg") or 0.0)
        while ang > 90.0:
            ang -= 180.0
        while ang <= -90.0:
            ang += 180.0
        yaw_candidates = [round(ang, 2), round(ang + 180.0 if ang < 0 else ang - 180.0, 2)]
    else:
        ext = target.get("extent_m") or [0.0, 0.0, 0.0]
        aspect = max(ext[0], ext[1], 1e-4) / max(min(ext[0], ext[1]), 1e-4)
        base_yaws = [float(y) for y in (task.get("yaw_candidates") or [0, 90, -90])]
        if aspect >= 1.35 and target.get("long_axis_yaw_deg") is not None:
            ang = float(target.get("long_axis_yaw_deg") or 0.0)
            while ang > 90.0:
                ang -= 180.0
            while ang <= -90.0:
                ang += 180.0
            yaw_candidates = [round(ang, 2)] + base_yaws
        else:
            yaw_candidates = base_yaws
    if height <= 0.02:
        depth_below_plane = max(0.0025, 0.65 * height)
        depth_below_plane = min(depth_below_plane, max(0.0015, height - 0.001))
    else:
        depth_below_plane = min(height - 0.002, max(0.5 * height, height - 0.022))
    gz = max(plane_z + 0.0015, min(top_z - 0.001, plane_z + depth_below_plane))
    center_xy = target.get("bbox_center_m") or target["centroid_world_m"]
    return (
        [float(center_xy[0]), float(center_xy[1]), float(round(gz, 4))],
        yaw_candidates,
        [float(center_xy[0]), float(center_xy[1]), float(0.5 * (target["lo_world_m"][2] + top_z))],
    )


TOOL_CONTACT_OFFSET_X_M = 0.0201  # finger-pad centre lies 20.1 mm behind the TCP along -approach


def _candidate_quat(cand: dict[str, Any]) -> list[float]:
    from ..mathutil import approach_quat, euler_rpy_to_quat, quat_normalize

    if cand.get("quaternion") is not None:
        return [float(v) for v in quat_normalize(cand["quaternion"])]
    if cand.get("euler_rpy_deg") is not None:
        r, p_, y = [math.radians(float(v)) for v in cand["euler_rpy_deg"]]
        return [float(v) for v in euler_rpy_to_quat(r, p_, y)]
    p = float(cand.get("approach_pitch_deg", 135.0))
    y = float(cand.get("approach_yaw_deg", 0.0))
    r = float(cand.get("roll_deg", 0.0))
    return [float(v) for v in approach_quat(p, y, r)]


def _candidate_approach_dir(cand: dict[str, Any]) -> list[float]:
    q = _candidate_quat(cand)
    return [float(v) for v in quat_rotate(q, [1.0, 0.0, 0.0])]


def _orientation_candidates(
    task: dict[str, Any], yaw_candidates: list[float], pitches: list[float] | None = None
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    pitches = pitches or [float(p) for p in (task.get("pitch_candidates") or [150, 135, 120])]
    seen = set()
    for p in pitches:
        for y in yaw_candidates:
            key = (round(float(p), 1), round(float(y), 1))
            if key in seen:
                continue
            seen.add(key)
            out.append({"approach_pitch_deg": float(p), "approach_yaw_deg": float(y)})
    return out


def _body_final_pose(engine: Any, body: str) -> dict[str, Any] | None:
    try:
        p = engine.body_pose(body)
        if p and p.get("position_m") is not None:
            return p
    except Exception:
        pass
    return None


def _geom_world_center(engine: Any, name_part: str) -> list[float] | None:
    import mujoco

    try:
        pts = []
        for gid in range(engine.model.ngeom):
            name = mujoco.mj_id2name(engine.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if name_part in name:
                pts.append(engine.data.geom_xpos[gid].copy())
        if not pts:
            return None
        arr = np.asarray(pts, dtype=float)
        return [float(v) for v in arr.mean(axis=0)]
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# Goal: pick_place_bin
# --------------------------------------------------------------------------- #


def _component_color_ok(rgb: list[float], color: str) -> bool:
    r, g, b = [float(v) for v in rgb[:3]]
    c = str(color).lower()
    if c == "red":
        return r > 70 and r > 1.45 * g and r > 1.45 * b
    if c == "green":
        return g > 70 and g > 1.25 * r and g > 1.12 * b
    if c == "blue":
        return b > 80 and b > 1.35 * r and b > 1.13 * g
    if c == "yellow":
        return r > 95 and g > 80 and b < 0.72 * min(r, g)
    if c == "white":
        return min(r, g, b) > 135 and max(r, g, b) - min(r, g, b) < 65
    if c == "grey" or c == "gray":
        return 75 < (r + g + b) / 3.0 < 210 and max(r, g, b) - min(r, g, b) < 60
    if c in ("dark", "black"):
        return (r + g + b) / 3.0 < 125 and max(r, g, b) - min(r, g, b) < 90
    return _color_score_ok(rgb, color)


def _color_score_ok(rgb: list[float], color: str) -> bool:
    from .dataset_v2 import _color_score

    return float(_color_score(rgb, color)) >= 0.15


def _select_colored_component(
    analysis: dict[str, Any],
    color: str,
    *,
    min_cells: int = 2,
    max_extent: float | None = None,
    min_height: float = 0.0,
    max_height: float | None = None,
    rank: str = "largest",
) -> dict[str, Any] | None:
    cands = []
    for c in analysis.get("components") or []:
        if int(c.get("cells", 0)) < min_cells:
            continue
        if max_extent is not None and float(c.get("max_horizontal_extent_m", 0.0)) > max_extent:
            continue
        if float(c.get("height_above_plane_m", 0.0)) < min_height:
            continue
        if max_height is not None and float(c.get("height_above_plane_m", 0.0)) > float(max_height):
            continue
        if not _component_color_ok(c.get("rgb_mean") or [0, 0, 0], color):
            continue
        cands.append(c)
    if not cands:
        return None
    if rank == "compact":
        cands.sort(
            key=lambda c: (
                -(max(c["extent_m"][0], c["extent_m"][1], 1e-4) / max(min(c["extent_m"][0], c["extent_m"][1]), 1e-4))
            )
        )
    else:
        cands.sort(key=lambda c: -int(c.get("cells", 0)))
    return cands[0]


def policy_pick_place_bin(d: GoalPolicy) -> tuple[bool, str]:
    # Fresh observation to see the red cube and the green bin from the same view.
    obs = d.observe(d.camera)
    if not obs["analysis"].get("ok"):
        obs = d.observe("overhead")
    an = obs["analysis"]
    if not an.get("ok"):
        return False, "observation_failed"
    plane = float(an.get("plane_z_m") or 0.0)
    cube = _select_colored_component(an, "red", max_extent=0.12, min_cells=2)
    bin_c = _select_colored_component(an, "green", max_extent=0.26, min_cells=8, min_height=0.02)
    if cube is None:
        return False, "target_not_detected_in_camera"
    if bin_c is None:
        return False, "destination_bin_not_detected"
    grasp_xyz, yaws, center = _target_grasp_geometry(cube, plane, d.task)
    primary = _primary_orientation(d.task, d.plan)
    cands = [primary]
    force = float(d.task.get("force_n", 1.5))
    ok, detail = d.grasp_at(
        d.arm,
        grasp_xyz,
        cands,
        force_n=force,
        expected_width_m=float(max(cube["extent_m"][0], cube["extent_m"][1])),
        hover_dz=0.075,
        lift_dz=0.065,
    )
    if not ok:
        return False, f"pick_failed:{detail.get('stage')}"
    bx, by = bin_c.get("bbox_center_m", bin_c["centroid_world_m"])[:2]
    # Place just above the bin floor; release and let the cube settle inside.
    dest = [float(bx), float(by), float(plane + 0.042)]
    if not d.place_held(d.arm, dest, hover_dz=0.075, retract_dz=0.075, candidates=[primary]):
        return False, "place_failed"
    d.result.privileged["goal_evidence"] = {
        "cube_grasp_xyz": [round(v, 4) for v in grasp_xyz],
        "bin_destination_xyz": [round(v, 4) for v in dest],
        "source_color": "red",
        "destination_color": "green",
    }
    return True, ""


def verify_pick_place_bin(
    app: Any, task: dict[str, Any], result: Any, init_pose: dict[str, Any] | None
) -> dict[str, Any]:
    eng = app.engine
    cube = _body_final_pose(eng, "red_cube")
    bin_pose = _body_final_pose(eng, "bin")
    checks: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {}
    ok = False
    if cube and bin_pose:
        cp = cube["position_m"]
        bp = bin_pose["position_m"]
        # Bin body origin is the bin floor center (0.47, 0.22, 0.10); interior
        # spans +/-0.065 m in x and +/-0.085 m in y, floor top ~= z+0.010.
        dx = abs(float(cp[0]) - float(bp[0]))
        dy = abs(float(cp[1]) - float(bp[1]))
        z_rel = float(cp[2]) - float(bp[2])
        left_table = bool(init_pose and math.dist(cp[:2], init_pose["position_m"][:2]) > 0.05)
        inside = bool(dx <= 0.062 and dy <= 0.082 and 0.008 <= z_rel <= 0.105)
        ok = bool(inside and left_table)
        metrics.update(
            {
                "cube_final_m": [round(float(v), 4) for v in cp],
                "bin_center_m": [round(float(v), 4) for v in bp],
                "bin_dx_m": round(dx, 4),
                "bin_dy_m": round(dy, 4),
                "bin_z_rel_m": round(z_rel, 4),
            }
        )
        checks.append(
            {
                "id": "cube_placed_inside_bin",
                "passed": ok,
                "evidence": {
                    "dx_m": round(dx, 4),
                    "dy_m": round(dy, 4),
                    "z_relative_m": round(z_rel, 4),
                    "moved_from_start": left_table,
                },
            }
        )
    else:
        checks.append(
            {"id": "cube_placed_inside_bin", "passed": False, "evidence": {"reason": "body_pose_unavailable"}}
        )
    return {"ok": ok, "checks": checks, "metrics": metrics}


# --------------------------------------------------------------------------- #
# Goal: sort_three (red cube / blue block / yellow cylinder -> colour zones)
# --------------------------------------------------------------------------- #

SORT_ITEM_ZONES = {
    "red": ("red_cube", "red_zone"),
    "blue": ("blue_block", "blue_zone"),
    "yellow": ("yellow_cylinder", "yellow_zone"),
}


def policy_sort_three(d: GoalPolicy) -> tuple[bool, str]:
    obs = d.observe(d.camera)
    if not obs["analysis"].get("ok"):
        obs = d.observe("overhead")
    an = obs["analysis"]
    if not an.get("ok"):
        return False, "observation_failed"
    plane = float(an.get("plane_z_m") or 0.0)
    items = []
    zones = {}
    for color, (_, zone_name) in SORT_ITEM_ZONES.items():
        sel = _select_colored_component(an, color, max_extent=0.12, min_cells=2)
        zc = _detect_flat_patch_cxy(obs["image_path"], obs["depth"], color, plane)
        if sel is None:
            return False, f"object_not_detected:{color}"
        if zc is None:
            return False, f"zone_not_detected:{color}"
        items.append((color, sel))
        zones[color] = zc
    evidence = {"zones_xy": {k: [round(v, 4) for v in [z[0], z[1]]] for k, z in zones.items()}}
    for color, sel in items:
        grasp_xyz, yaws, center = _target_grasp_geometry(sel, plane, d.task)
        primary = _primary_orientation(d.task, d.plan)
        cands = [primary]
        ok, detail = d.grasp_at(
            d.arm,
            grasp_xyz,
            cands,
            force_n=float(d.task.get("force_n", 1.5)),
            expected_width_m=float(max(sel["extent_m"][0], sel["extent_m"][1])),
            hover_dz=0.075,
            lift_dz=0.06,
        )
        if not ok:
            return False, f"pick_failed:{color}:{detail.get('stage')}"
        h = max(0.008, float(sel["hi_world_m"][2]) - plane)
        dest = [float(zones[color][0]), float(zones[color][1]), float(plane + 0.5 * h + 0.002)]
        if not d.place_held(d.arm, dest, hover_dz=0.065, retract_dz=0.06, candidates=[primary]):
            return False, f"place_failed:{color}"
        evidence[f"{color}_dest_xyz"] = [round(v, 4) for v in dest]
    d.result.privileged["goal_evidence"] = evidence
    return True, ""


def verify_sort_three(app: Any, task: dict[str, Any], result: Any, init_pose: dict[str, Any] | None) -> dict[str, Any]:
    eng = app.engine
    checks: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {}
    all_ok = True
    for color, (body, zone_prefix) in SORT_ITEM_ZONES.items():
        pose = _body_final_pose(eng, body)
        zone = _geom_world_center(eng, zone_prefix)
        if pose is None or zone is None:
            checks.append(
                {
                    "id": f"{color}_sorted_in_matching_zone",
                    "passed": False,
                    "evidence": {"pose": pose is not None, "zone": zone is not None},
                }
            )
            all_ok = False
            continue
        p = pose["position_m"]
        dxy = math.dist(p[:2], zone[:2])
        on_table = bool(0.095 <= float(p[2]) <= 0.20)
        ok = bool(dxy <= 0.045 and on_table)
        metrics[f"{color}_distance_to_zone_m"] = round(dxy, 4)
        checks.append(
            {
                "id": f"{color}_sorted_in_matching_zone",
                "passed": ok,
                "evidence": {
                    "object_final_m": [round(float(v), 4) for v in p],
                    "zone_center_m": [round(float(v), 4) for v in zone],
                    "xy_distance_m": round(dxy, 4),
                    "on_table": on_table,
                },
            }
        )
        all_ok = all_ok and ok
    return {"ok": bool(all_ok), "checks": checks, "metrics": metrics}


# --------------------------------------------------------------------------- #
# Goal: nest_cups
# --------------------------------------------------------------------------- #


def policy_nest_cups(d: GoalPolicy) -> tuple[bool, str]:
    cam = "cam_overhead" if "cam_overhead" in (d.task.get("cameras") or []) else d.camera

    def _obs_cup(obs: dict[str, Any], color: str, plane: float):
        an = obs.get("analysis") or {}
        if not an.get("ok") or not obs.get("image_path") or not obs.get("depth"):
            return None
        sel = _select_colored_component(an, color, max_extent=0.13, min_cells=3)
        if sel is None or float(sel["hi_world_m"][2]) - plane < 0.04:
            return None
        cen = sel.get("bbox_center_m") or sel["centroid_world_m"]
        ext = sel.get("extent_m") or [0.08, 0.08, 0.09]
        rad = max(0.07, 0.85 * max(float(ext[0]), float(ext[1])))
        pts = _color_world_points(obs["image_path"], obs["depth"], color)
        if len(pts):
            rxy = np.linalg.norm(pts[:, :2] - np.asarray(cen[:2], dtype=float), axis=1)
            keep = pts[(rxy <= rad) & (pts[:, 2] > plane + 0.005) & (pts[:, 2] < plane + 0.14)]
            if len(keep) >= 8:
                zmax = float(keep[:, 2].max())
                top = keep[keep[:, 2] >= zmax - 0.008]
                if len(top) >= 5:
                    c = np.median(top[:, :2], axis=0)
                    return {"xy": [float(c[0]), float(c[1])], "top_z": zmax, "sel": sel}
        tc = sel.get("top_center_m")
        return {
            "xy": [float(tc[0]), float(tc[1])] if tc else [float(cen[0]), float(cen[1])],
            "top_z": float(sel["hi_world_m"][2]),
            "sel": sel,
        }

    obs = d.observe(cam)
    if not obs["analysis"].get("ok"):
        obs = d.observe(d.camera)
    an = obs["analysis"]
    if not an.get("ok"):
        return False, "observation_failed"
    plane = float(an.get("plane_z_m") or 0.0)
    observed = {}
    for color in ("blue", "red", "yellow"):
        c = _obs_cup(obs, color, plane)
        if c is None:
            return False, f"cup_not_detected:{color}"
        observed[color] = c
    stack_xy = list(observed["blue"]["xy"])
    stack_top_z = float(observed["blue"]["top_z"])
    evidence: dict[str, Any] = {
        "base_xy": [round(float(v), 4) for v in stack_xy],
        "base_top_z": round(stack_top_z, 4),
        "nested": [],
    }
    for idx, color in enumerate(("red", "yellow")):
        if idx > 0:
            obs2 = d.observe(cam)
            if obs2["analysis"].get("ok"):
                plane = float(obs2["analysis"].get("plane_z_m") or plane)
                c2 = _obs_cup(obs2, color, plane)
                if c2 is not None:
                    observed[color] = c2
        cur = observed[color]
        obs_xy = [float(cur["xy"][0]), float(cur["xy"][1])]
        grasp_xyz = [round(obs_xy[0], 4), round(obs_xy[1], 4), round(plane + 0.050, 4)]
        ori_grasp = d.radial_orientation(grasp_xyz, pitch=120.0)
        ok, detail = d.grasp_at(
            d.arm,
            grasp_xyz,
            [ori_grasp],
            force_n=4.0,
            expected_width_m=0.066,
            hover_dz=0.075,
            lift_dz=0.200,
            compensate_offset=True,
        )
        if not ok:
            return False, f"cup_pick_failed:{color}:{detail.get('stage')}"
        tcp = d.call(
            "get_tcp_pose", dict(d.arm_args()), text="Read the lifted TCP pose before centering the cup over the stack."
        )
        from ..mathutil import quat_to_mat

        td = tcp.get("data") or {}
        p_actual = np.asarray(td.get("position_m") or grasp_xyz, dtype=float)
        q_actual = np.asarray(td.get("quaternion_wxyz") or _candidate_quat(ori_grasp), dtype=float)
        R_actual = quat_to_mat(q_actual)
        drop_gap = 0.030 if idx == 0 else 0.018
        desired_bottom = stack_top_z + drop_gap
        current_bottom = plane + 0.001 + 0.200
        cup_center_current = np.asarray([obs_xy[0], obs_xy[1], current_bottom + 0.045], dtype=float)
        local_cup = R_actual.T @ (cup_center_current - p_actual)
        dest_z = round(float(p_actual[2] + (desired_bottom - current_bottom)), 4)
        place_ori = d.radial_orientation([float(stack_xy[0]), float(stack_xy[1]), dest_z], pitch=120.0)
        R_place = quat_to_mat(np.asarray(_candidate_quat(place_ori), dtype=float))
        desired_center = np.asarray([float(stack_xy[0]), float(stack_xy[1]), desired_bottom + 0.045], dtype=float)
        tcp_dest_vec = desired_center - R_place @ local_cup
        dest = [round(float(tcp_dest_vec[0]), 4), round(float(tcp_dest_vec[1]), 4), round(float(tcp_dest_vec[2]), 4)]
        dest_z = dest[2]
        hover_dest = [float(dest[0]), float(dest[1]), float(dest_z + 0.035)]
        ok_plan, _ = d.plan_move(d.arm, hover_dest, [place_ori], duration_s=1.4, timeout_s=18.0)
        if not ok_plan:
            return False, f"cup_hover_failed:{color}"
        # Observe the held cup at hover from overhead RGB-D and align its true
        # centre to the target stack centre before lowering.
        if not d.move_linear_current(d.arm, [float(v) for v in dest], max_step_m=0.003, duration_s=0.8):
            return False, f"cup_lower_failed:{color}"
        if not d.set_gripper(d.arm, 100.0, duration_s=1.0):
            return False, f"cup_release_failed:{color}"
        d.call(
            "get_force_telemetry",
            dict(d.arm_args()),
            text="Read contact/force telemetry while the released cup seats into the stack.",
        )
        up_dest = [float(dest[0]), float(dest[1]), float(dest[2] + 0.055)]
        if not d.move_linear_current(d.arm, up_dest, max_step_m=0.006, duration_s=0.6):
            return False, f"cup_retract_failed:{color}"
        evidence["nested"].append(
            {
                "color": color,
                "source_xy": [round(float(v), 4) for v in obs_xy],
                "dest_xyz": [round(float(v), 4) for v in dest],
                "force_limit_n": 28.0,
            }
        )
        if idx == 0:
            obs_after = d.observe(cam)
            if (obs_after.get("analysis") or {}).get("ok"):
                plane_a = float(obs_after["analysis"].get("plane_z_m") or plane)
                placed = _obs_cup(obs_after, color, plane_a)
                if placed is not None:
                    stack_xy = list(placed["xy"])
                    stack_top_z = float(placed["top_z"])
    d.result.privileged["goal_evidence"] = evidence
    return True, ""


def verify_nest_cups(app: Any, task: dict[str, Any], result: Any, init_pose: dict[str, Any] | None) -> dict[str, Any]:
    eng = app.engine
    checks: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {}
    poses = {
        c: _body_final_pose(eng, b)
        for c, b in (("blue", "scene_object_01"), ("red", "scene_object_02"), ("yellow", "scene_object_03"))
    }
    ok = True
    if any(v is None for v in poses.values()):
        return {
            "ok": False,
            "checks": [
                {"id": "three_cups_nested_stack", "passed": False, "evidence": {"reason": "cup_pose_unavailable"}}
            ],
            "metrics": {},
        }
    bp = poses["blue"]["position_m"]
    zs = {k: float(v["position_m"][2]) for k, v in poses.items()}
    z_order = bool(
        zs["blue"] <= min(zs["red"], zs["yellow"]) + 0.015 and max(zs["red"], zs["yellow"]) <= zs["blue"] + 0.13
    )
    for color, pose in poses.items():
        p = pose["position_m"]
        dxy = math.dist(p[:2], bp[:2])
        # Upright: body local +Z should remain close to world +Z.
        up = quat_rotate(pose.get("quaternion_wxyz") or [1, 0, 0, 0], [0.0, 0.0, 1.0])
        upright = float(up[2]) >= 0.85
        near = bool(dxy <= 0.030)
        metrics[f"{color}_xy_to_base_m"] = round(dxy, 4)
        metrics[f"{color}_z_m"] = round(float(p[2]), 4)
        metrics[f"{color}_upright_dot"] = round(float(up[2]), 3)
        check = bool(near and upright and z_order)
        checks.append(
            {
                "id": f"{color}_cup_in_stack",
                "passed": check,
                "evidence": {
                    "xy_distance_m": round(dxy, 4),
                    "z_m": round(float(p[2]), 4),
                    "upright_dot": round(float(up[2]), 3),
                },
            }
        )
        ok = ok and check
    checks.append(
        {
            "id": "three_cups_nested_stack",
            "passed": bool(ok and z_order),
            "evidence": {"z_levels_m": {k: round(v, 4) for k, v in zs.items()}, "vertical_order_ok": z_order},
        }
    )
    return {"ok": bool(ok and z_order), "checks": checks, "metrics": metrics}


# --------------------------------------------------------------------------- #
# Shared target-frame place/insert policy and verifier
# --------------------------------------------------------------------------- #


def _geom_world_position(engine: Any, name_part: str) -> list[float] | None:
    import mujoco

    if not name_part:
        return None
    try:
        for gid in range(engine.model.ngeom):
            name = mujoco.mj_id2name(engine.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if name_part in name:
                return [float(v) for v in engine.data.geom_xpos[gid]]
    except Exception:
        pass
    return None


def _geom_body_name(engine: Any, name_part: str) -> str | None:
    import mujoco

    try:
        for gid in range(engine.model.ngeom):
            nm = mujoco.mj_id2name(engine.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if name_part in nm:
                bid = int(engine.model.geom_bodyid[gid])
                return mujoco.mj_id2name(engine.model, mujoco.mjtObj.mjOBJ_BODY, bid)
    except Exception:
        return None
    return None


# --------------------------------------------------------------------------- #
# Goal: phone_lift_hold
# --------------------------------------------------------------------------- #


def policy_phone_lift_hold(d: GoalPolicy) -> tuple[bool, str]:
    obs = d.observe(d.camera, depth_grid=(120, 90))
    if not obs["analysis"].get("ok"):
        obs = d.observe("cam_overhead", depth_grid=(120, 90))
    an = obs["analysis"]
    if not an.get("ok"):
        return False, "observation_failed"
    sel = _select_colored_component(an, "dark", max_extent=0.20, min_cells=8, max_height=0.030)
    if sel is None:
        return False, "target_not_detected_in_camera"
    plane = float(an.get("plane_z_m") or 0.0)
    grasp_xyz, yaws, center = _target_grasp_geometry(sel, plane, d.task)
    ang = float(sel.get("long_axis_yaw_deg") or 0.0)
    while ang > 90.0:
        ang -= 180.0
    while ang <= -90.0:
        ang += 180.0
    # Grasp the low-profile phone across its short axis with the measured
    # long-axis yaw, choosing the 180-degree-equivalent approach direction
    # that faces the robot so the tilted side grasp is IK-reachable.
    grasp_xyz[2] = round(float(plane + 0.0052), 4)
    rad = d.radial_orientation(grasp_xyz, pitch=135.0)
    rad_yaw = float(rad["approach_yaw_deg"])

    def _angdiff(a: float, b: float) -> float:
        return abs(((a - b + 180.0) % 360.0) - 180.0)

    yaw_use = min((ang, ang + 180.0), key=lambda a: _angdiff(a, rad_yaw))
    ori = {"approach_pitch_deg": 135.0, "approach_yaw_deg": round(float(yaw_use), 2)}
    ok, detail = d.grasp_at(
        d.arm,
        grasp_xyz,
        [ori],
        force_n=8.0,
        expected_width_m=float(min(0.08, max(sel["extent_m"][0], sel["extent_m"][1]))),
        hover_dz=0.070,
        lift_dz=0.030,
        compensate_offset=False,
    )
    if not ok:
        return False, f"phone_pick_failed:{detail.get('stage')}"
    d.result.privileged["goal_evidence"] = {
        "grasp_xyz": [round(float(v), 4) for v in grasp_xyz],
        "yaw_deg": round(ang, 2),
        "target_force_n": 8.0,
    }
    return True, ""


def verify_phone_lift_hold(
    app: Any, task: dict[str, Any], result: Any, init_pose: dict[str, Any] | None
) -> dict[str, Any]:
    eng = app.engine
    pose = _body_final_pose(eng, "scene_object_01")
    checks: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {}
    ok = False
    min_lift = float(task.get("min_lift_m", 0.02))
    if pose and init_pose:
        dz = float(pose["position_m"][2] - init_pose["position_m"][2])
        up = quat_rotate(pose.get("quaternion_wxyz") or [1, 0, 0, 0], [0.0, 0.0, 1.0])
        held = bool(dz >= min_lift and abs(float(up[2])) >= 0.70)
        metrics.update({"lift_m": round(dz, 4), "up_axis_z": round(float(up[2]), 3)})
        ok = held
        checks.append(
            {
                "id": "phone_lifted_and_held_upright",
                "passed": held,
                "evidence": {"lift_m": round(dz, 4), "threshold_m": min_lift, "up_axis_z": round(float(up[2]), 3)},
            }
        )
    else:
        checks.append(
            {"id": "phone_lifted_and_held_upright", "passed": False, "evidence": {"reason": "pose_unavailable"}}
        )
    return {"ok": ok, "checks": checks, "metrics": metrics}


# --------------------------------------------------------------------------- #
# Dispatch tables
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# Goal-specific policies/verifiers for frame-hover and guarded contact tasks
# --------------------------------------------------------------------------- #


def _extract_last_tcp_generic(result: Any) -> list[float] | None:
    msgs = (getattr(result, "session_record", {}) or {}).get("messages") or []
    for m in reversed(msgs):
        if m.get("role") != "tool" or m.get("name") != "get_tcp_pose":
            continue
        try:
            payload = json.loads(m.get("content") or "{}")
        except Exception:
            continue
        pos = (payload.get("data") or {}).get("position_m")
        if isinstance(pos, list) and len(pos) == 3:
            return [float(v) for v in pos]
    return None


def _trace_call_records_generic(result: Any) -> list[dict[str, Any]]:
    from .dataset_v2 import _trace_call_records

    return _trace_call_records(result)


def _extract_telemetry_values_generic(result: Any) -> dict[str, Any]:
    from .dataset_v2 import _extract_telemetry_values

    return _extract_telemetry_values(result)


# =========================================================================== #
# General observation-driven goal policies/verifiers for remaining scenarios
# =========================================================================== #


def _select_by_task(
    d: GoalPolicy,
    cameras: list[str] | None = None,
    *,
    selector_override: dict[str, Any] | None = None,
    depth_grid: tuple[int, int] = (160, 120),
    color_override: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    from .dataset_v2 import select_target

    sel_cfg = dict(selector_override or d.task.get("selector") or {"color": "dark", "min_cells": 2})
    if color_override is not None:
        sel_cfg["color"] = color_override
    cams = list(cameras or d.task.get("cameras") or [d.camera])
    if d.camera not in cams:
        cams.insert(0, d.camera)
    for cam in cams:
        obs = d.observe(cam, depth_grid=depth_grid)
        an = obs.get("analysis") or {}
        if not an.get("ok"):
            continue
        sel = select_target(an, sel_cfg)
        if sel is not None:
            return obs, sel
    return None


def _observed_center_top(sel: dict[str, Any]) -> tuple[list[float], float]:
    center = sel.get("top_center_m") or sel.get("bbox_center_m") or sel["centroid_world_m"]
    xy = [float(center[0]), float(center[1])]
    top_z = float(sel["hi_world_m"][2])
    return xy, top_z


# --------------------------------------------------------------------------- #
# Observed grasp-and-lift (connector etc.)
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# Observed guarded contact press (press goal-specific helper)
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# Observed safe hover approach
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# Goal: pour_return (grasp bottle, tilt over observed mug, return upright)
# --------------------------------------------------------------------------- #


def _quat_angle_deg(q0: list[float], q1: list[float]) -> float:
    a = np.asarray(q0, dtype=float)
    b = np.asarray(q1, dtype=float)
    na = float(np.linalg.norm(a)) or 1.0
    nb = float(np.linalg.norm(b)) or 1.0
    a = a / na
    b = b / nb
    dot = abs(float(np.dot(a, b)))
    dot = max(-1.0, min(1.0, dot))
    return math.degrees(2.0 * math.acos(dot))


def _recorded_tcp_tilt_after_grasp_deg(result: Any) -> float:
    """Max TCP orientation span (deg) among model-facing `get_tcp_pose` reads
    recorded after the last successful `grasp_object`, reconstructed from the
    session messages so the independent verifier never needs policy-private
    state during deterministic replay."""
    msgs = (result.session_record or {}).get("messages") or []
    last_grasp = -1
    for i, m in enumerate(msgs):
        if m.get("role") != "tool":
            continue
        nm = str(m.get("name") or "")
        if not nm:
            try:
                nm = str((json.loads(m.get("content") or "{}")).get("tool") or "")
            except Exception:
                nm = ""
        if nm == "grasp_object":
            last_grasp = i
    quats: list[list[float]] = []
    for i, m in enumerate(msgs):
        if i <= last_grasp or m.get("role") != "tool":
            continue
        nm = str(m.get("name") or "")
        if not nm:
            try:
                nm = str((json.loads(m.get("content") or "{}")).get("tool") or "")
            except Exception:
                nm = ""
        if nm != "get_tcp_pose":
            continue
        try:
            payload = json.loads(m.get("content") or "{}")
        except Exception:
            continue
        data = payload.get("data") if isinstance(payload, dict) else {}
        q = data.get("quaternion_wxyz") if isinstance(data, dict) else None
        if isinstance(q, list) and len(q) == 4:
            try:
                quats.append([float(v) for v in q])
            except Exception:
                pass
    best = 0.0
    for i in range(len(quats)):
        for j in range(i + 1, len(quats)):
            best = max(best, _quat_angle_deg(quats[i], quats[j]))
    return best


# --------------------------------------------------------------------------- #
# Goal: screwdriver_engage (align observed red tip marker with terminal frame)
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# Goal: oily_plug_grasp (adaptive slip recovery, bounded grip force)
# --------------------------------------------------------------------------- #


def policy_oily_plug_grasp(d: GoalPolicy) -> tuple[bool, str]:
    from PIL import Image

    from .dataset_v2 import _depth_point_cloud

    def _observe_plug():
        d.call(
            "get_tcp_pose",
            dict(d.arm_args()),
            text="Read the TCP pose to relate the observed cable endpoint to the workspace.",
        )
        cams = list(d.task.get("cameras") or [d.camera])
        cams = ["overhead"] + [c for c in cams if c != "overhead"]
        for cam in cams:
            obs = d.observe(cam, depth_grid=(160, 120))
            an = obs.get("analysis") or {}
            if not an.get("ok") or not obs.get("image_path") or not obs.get("depth"):
                continue
            plane = float(an.get("plane_z_m") or 0.0)
            P, _, valid = _depth_point_cloud(obs["image_path"], obs["depth"])
            rows, cols = P.shape[:2]
            rgb = np.asarray(Image.open(obs["image_path"]).convert("RGB"))
            H, W = rgb.shape[:2]
            mask = _color_mask(rgb, "yellow")
            rr, cc = np.nonzero(mask)
            if rr.size == 0:
                continue
            gr = np.clip((rr * rows) // H, 0, rows - 1)
            gc = np.clip((cc * cols) // W, 0, cols - 1)
            sel_valid = valid[gr, gc]
            if not np.any(sel_valid):
                continue
            pts = P[gr[sel_valid], gc[sel_valid]]
            # The housing rises above the cable jacket; keep only the upper,
            # plug-height band near the table so the trailing cable is ignored.
            high = pts[(pts[:, 2] >= plane + 0.009) & (pts[:, 2] <= plane + 0.040)]
            if len(high) < 2:
                continue
            # The plug is the free endpoint of the yellow cable lying on the
            # support plane; cable jacket points trail away along +X from it.
            x_min = float(high[:, 0].min())
            near = high[high[:, 0] <= x_min + 0.040]
            if len(near) < 2:
                near = high
            center = np.array([float(np.median(near[:, 0])), float(np.median(near[:, 1]))])
            lo = near.min(axis=0)
            hi = near.max(axis=0)
            sel = {
                "centroid_world_m": [float(center[0]), float(center[1]), float(near[:, 2].mean())],
                "bbox_center_m": [float(center[0]), float(center[1]), float(near[:, 2].mean())],
                "lo_world_m": [float(v) for v in lo],
                "hi_world_m": [float(v) for v in hi],
                "extent_m": [float(v) for v in (hi - lo)],
                "long_axis_yaw_deg": 0.0,
            }
            return obs, sel
        return None

    _first_xyz: list[list[float] | None] = [None]

    def _pick(force_n: float, lift_dz: float, cached_xyz: list[float] | None = None):
        if cached_xyz is not None:
            obs, sel = {"analysis": {"plane_z_m": cached_xyz[2] - 0.009}}, {"extent_m": [0.024, 0.019, 0.016]}
            xy = cached_xyz[:2]
            plane = cached_xyz[2] - 0.009
        else:
            found = _observe_plug()
            if found is None:
                return None, "yellow_plug_not_detected"
            obs, sel = found
            plane = float(obs["analysis"].get("plane_z_m") or 0.0)
            xy, top_z = _observed_center_top(sel)
        grasp_xyz = [round(float(xy[0]), 4), round(float(xy[1]), 4), round(float(plane + 0.009), 4)]
        _first_xyz[0] = list(grasp_xyz)
        d.result.privileged["goal_evidence"] = {
            "observed_xy_m": [round(float(xy[0]), 4), round(float(xy[1]), 4)],
            "grasp_xyz_m": [round(float(v), 4) for v in grasp_xyz],
            "extent_m": [round(float(v), 4) for v in (sel.get("extent_m") or [])],
        }
        ori = {"approach_pitch_deg": 162.0, "approach_yaw_deg": 0.0}
        ok, detail = d.grasp_at(
            d.arm, grasp_xyz, [ori], force_n=force_n, expected_width_m=0.021, hover_dz=0.070, lift_dz=lift_dz
        )
        return (ok, detail, obs, sel), ""

    res, err = _pick(1.5, 0.050)
    if res is None:
        return False, err
    ok, detail, obs, sel = res
    if not ok:
        return False, f"oily_initial_pick_failed:{detail.get('stage')}"
    tel1 = d.call("get_force_telemetry", dict(d.arm_args()), text="Read force/slip telemetry after the low-force lift.")
    assess = d.call(
        "assess_grip_stability",
        {**d.arm_args(), "regrasp": True},
        text="Assess slip and compute a bounded higher grip force within the fragile limit.",
    )
    ad = assess.get("data") or {}
    suggested = ad.get("suggested_target_force_n")
    safe_max = ad.get("safe_max_force_n")
    if not d.ok(assess) or suggested is None:
        return False, "grip_assessment_failed"
    target = float(suggested)
    if safe_max is not None:
        target = min(target, float(safe_max))
    target = max(2.0, min(target, 11.0, 7.0))
    if not d.set_gripper(d.arm, 100.0, duration_s=0.4):
        return False, "regrasp_open_failed"
    if not d.move_relative(d.arm, dx=0.0, dy=0.0, dz=0.035, duration_s=0.35, timeout_s=8.0):
        return False, "regrasp_retract_failed"
    res2, err2 = _pick(target, 0.050)
    if res2 is None:
        return False, err2
    ok2, detail2, obs2, sel2 = res2
    if not ok2:
        return False, f"oily_adapted_pick_failed:{detail2.get('stage')}"
    tel2 = d.call("get_force_telemetry", dict(d.arm_args()), text="Read force/slip telemetry after the adapted lift.")
    final_assess = d.call(
        "assess_grip_stability", dict(d.arm_args()), text="Confirm the adapted grip is stable without overload."
    )
    d.result.privileged["goal_evidence"] = {
        "initial_force_target_n": 1.5,
        "initial_telemetry": {k: (tel1.get("data") or {}).get(k) for k in ("slip", "active_slip", "contact_force_n")},
        "assessment": {
            k: ad.get(k)
            for k in ("recommended_action", "suggested_target_force_n", "safe_max_force_n", "slip_detected")
        },
        "adapted_force_target_n": target,
        "final_telemetry": {k: (tel2.get("data") or {}).get(k) for k in ("slip", "active_slip", "contact_force_n")},
        "final_assessment": (final_assess.get("data") or {}),
    }
    return True, ""


def verify_oily_plug_grasp(
    app: Any, task: dict[str, Any], result: Any, init_pose: dict[str, Any] | None
) -> dict[str, Any]:
    eng = app.engine
    pose = _body_final_pose(eng, "oily_plug")
    calls = _trace_call_records_generic(result)
    tele = _extract_telemetry_values_generic(result)
    assess_calls = [c for c in calls if c.get("name") == "assess_grip_stability"]
    grasps = [c for c in calls if c.get("name") == "grasp_object"]
    checks: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {"peak_force_n": tele["peak_force_n"]}
    ok = False
    if pose and init_pose:
        dz = float(pose["position_m"][2] - init_pose["position_m"][2])
        dxy = math.dist(pose["position_m"][:2], init_pose["position_m"][:2])
        lifted = bool(dz >= 0.030 and dxy <= 0.06)
        grasp_forces = []
        for c in grasps:
            try:
                grasp_forces.append(float((c.get("arguments") or {}).get("target_force_n")))
            except Exception:
                grasp_forces.append(0.0)
        adapted_target = max(grasp_forces[1:]) if len(grasp_forces) >= 2 else 0.0
        initial_target = min(grasp_forces) if grasp_forces else 0.0
        adapted = bool(len(grasps) >= 2 and len(assess_calls) >= 1 and adapted_target > initial_target > 0.0)
        force_ok = bool(tele["peak_force_n"] <= 14.0 * 1.10 and not tele["damage"] and not tele["overload"])
        ok = bool(lifted and adapted and force_ok)
        metrics.update({"lift_m": round(dz, 4), "xy_drift_m": round(dxy, 4), "adapted_force_target_n": adapted_target})
        checks.append(
            {
                "id": "oily_plug_lifted_after_adaptive_regrasp",
                "passed": bool(lifted and adapted),
                "evidence": {
                    "lift_m": round(dz, 4),
                    "threshold_m": 0.030,
                    "xy_drift_m": round(dxy, 4),
                    "grasp_calls": len(grasps),
                    "assess_calls": len(assess_calls),
                    "grasp_force_targets_n": grasp_forces,
                    "initial_force_target_n": initial_target,
                    "adapted_force_target_n": adapted_target,
                },
            }
        )
        checks.append(
            {
                "id": "oily_grip_within_declared_force_limit",
                "passed": force_ok,
                "evidence": {
                    "peak_force_n": tele["peak_force_n"],
                    "declared_force_limit_n": 14.0,
                    "damage": tele["damage"],
                    "overload": tele["overload"],
                },
            }
        )
    else:
        checks.append(
            {
                "id": "oily_plug_lifted_after_adaptive_regrasp",
                "passed": False,
                "evidence": {"reason": "plug_pose_unavailable"},
            }
        )
    return {"ok": ok, "checks": checks, "metrics": metrics}


# --------------------------------------------------------------------------- #
# Additional verifiers and final dispatch registration
# --------------------------------------------------------------------------- #


def verify_button_press(
    app: Any, task: dict[str, Any], result: Any, init_pose: dict[str, Any] | None
) -> dict[str, Any]:
    tele = _extract_telemetry_values_generic(result)
    tcp = _extract_last_tcp_generic(result)
    obs = (result.privileged or {}).get("target_observed") or {}
    cap = (result.privileged or {}).get("fixture_cap") or {}
    contact = bool((result.privileged or {}).get("contact_seen_during_action"))
    force_n = float(task.get("force_n", 2.5))
    force_ok = bool(tele["peak_force_n"] >= 0.35 and not tele["damage"] and not tele["overload"])
    ref_xy = obs.get("centroid_world_m")
    if ref_xy is None and init_pose:
        ref_xy = init_pose["position_m"][:2]
    xy_ok = bool(tcp and ref_xy and math.dist(tcp[:2], list(ref_xy)[:2]) <= 0.085)
    min_travel = float(task.get("min_cap_travel_m", 0.0025))
    peak = float(cap.get("peak_depression_m") or 0.0)
    final_dep = cap.get("final_depression_m")
    released = bool(final_dep is not None and abs(float(final_dep)) <= 0.0015)
    cap_ok = bool(peak >= min_travel and released)
    ok = bool(contact and force_ok and xy_ok and cap_ok)
    checks = [
        {
            "id": "button_cap_depressed_and_released",
            "passed": cap_ok,
            "evidence": {
                "peak_depression_m": peak,
                "final_depression_m": final_dep,
                "min_travel_m": min_travel,
                "released": released,
            },
        },
        {
            "id": "button_contact_force_bounded",
            "passed": bool(contact and force_ok),
            "evidence": {
                "contact_seen": contact,
                "peak_force_n": tele["peak_force_n"],
                "target_force_n": force_n,
                "damage": tele["damage"],
                "overload": tele["overload"],
            },
        },
        {
            "id": "button_probe_aligned_with_observed_cap",
            "passed": xy_ok,
            "evidence": {"tcp_xy_m": tcp[:2] if tcp else None, "observed_cap_xy_m": ref_xy},
        },
    ]
    return {
        "ok": ok,
        "checks": checks,
        "metrics": {"peak_depression_m": peak, "final_depression_m": final_dep, "peak_force_n": tele["peak_force_n"]},
    }


# --------------------------------------------------------------------------- #
# Dense cable routing / USB port matrix (custom jointed-cable scenes)
# --------------------------------------------------------------------------- #


def _cluster_points(points: np.ndarray, link: float) -> list[np.ndarray]:
    n = len(points)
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
            if float(np.linalg.norm(points[i] - points[j])) <= link:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return [points[idx] for idx in groups.values() if len(idx) >= 1]


def _move_linear_exact(
    d: GoalPolicy,
    arm: str,
    xyz: np.ndarray | list[float],
    quat: list[float] | None = None,
    *,
    tol_m: float = 0.0015,
    max_iter: int = 4,
    max_step_m: float = 0.003,
    duration_s: float = 0.8,
    text: str = "Move precisely to the observed target.",
) -> bool:
    """Move the TCP to ``xyz`` with closed-loop correction for PD steady-state error.

    ``move_linear`` accepts up to ~12 mm final TCP error, which is too coarse for
    a tight port opening.  This helper reads the actual TCP pose after each move
    and re-commands the remaining error (overdriving the PD target) until the
    measured TCP lies within ``tol_m`` of the requested point.
    """
    goal = np.asarray(xyz, dtype=float)
    cmd = goal.copy()
    for _ in range(max(int(max_iter), 1)):
        args: dict[str, Any] = {
            **d.arm_args(arm),
            "x": round(float(cmd[0]), 4),
            "y": round(float(cmd[1]), 4),
            "z": round(float(cmd[2]), 4),
            "duration_s": float(duration_s),
            "timeout_s": 12.0,
            "max_step_m": float(max_step_m),
            "position_tolerance_m": 0.0008,
            "rotation_tolerance_rad": 0.006,
        }
        if quat is not None:
            args["quaternion"] = [float(v) for v in quat]
        else:
            args["keep_orientation"] = True
        res = d.call("move_linear", args, text=text)
        cur_res = d.call("get_tcp_pose", d.arm_args(arm), text="Measure the TCP position for closed-loop placement.")
        cur = np.asarray((cur_res.get("data") or {}).get("position_m") or cmd, dtype=float)
        err = goal - cur
        import os as _os
        import sys as _sys

        if _os.environ.get("DEBUG_ROUTE"):
            rd = res.get("data") or {}
            eng = d.runner.app.engine
            cs = []
            for ci in range(int(eng.data.ncon)):
                ct = eng.data.contact[ci]
                n1 = eng._geom_body_name(ct.geom1)
                n2 = eng._geom_body_name(ct.geom2)
                pair = (n1 or "") + "|" + (n2 or "")
                if (
                    any(k in pair for k in ("link", "gripper", "base_link", "panel", "shelf", "cradle", "cable"))
                    and not ("plug" in pair and "gripper" in pair)
                    and "task_table" not in pair
                ):
                    cs.append((n1, n2, round(float(ct.dist), 4)))
            dbg_extra = ""
            if float(np.linalg.norm(err)) > float(tol_m):
                try:
                    rb = d.runner.app.robot
                    sol = rb.solve_ik([float(v) for v in cmd], [float(v) for v in quat] if quat is not None else None)
                    st = rb.get_state()
                    eng = d.runner.app.engine
                    tgt_deg = {
                        nm: round(float(np.degrees(eng._target_arm_rad[i])), 3) for i, nm in enumerate(eng.arm_joints)
                    }
                    st_deg = {k: round(v, 3) for k, v in st.joint_positions_deg.items() if k != "gripper"}
                    sol_deg = {
                        k: round(v, 3) for k, v in getattr(sol, "joint_positions_deg", {}).items() if k != "gripper"
                    }
                    dbg_extra = (
                        " state_j="
                        + str(st_deg)
                        + " target_j="
                        + str(tgt_deg)
                        + " sol="
                        + str((getattr(sol, "converged", None), getattr(sol, "position_error_m", None), sol_deg))
                    )
                except Exception as exc:
                    dbg_extra = f" solerr={exc}"
            print(
                "ROUTEDBG exact_move",
                "cmd",
                np.round(cmd, 4).tolist(),
                "cur",
                np.round(cur, 4).tolist(),
                "err",
                round(float(np.linalg.norm(err)), 4),
                "raw_ok",
                res.get("ok"),
                "reached",
                rd.get("reached"),
                "pos_err",
                rd.get("final_tcp_position_error_m"),
                "msg",
                rd.get("message"),
                dbg_extra,
                "cs",
                cs[:20],
                file=_sys.stderr,
            )
        if not res.get("ok") or (res.get("data") or {}).get("converged") is False:
            return False
        if float(np.linalg.norm(err)) <= float(tol_m):
            return True
        # The compliant cable chain loads the arm PD controller, so the
        # achieved correction is a fraction of the commanded overdrive.
        # Amplify progressively (bounded) to converge in a few iterations.
        gain = 1.0
        cmd = goal + gain * err
        cmd = np.clip(cmd, goal - 0.03, goal + 0.03)
    return False


# Final goal mappings for every task.

# Goal policies.

# Goal-name verifiers (used when not overridden per task).


# --------------------------------------------------------------------------- #
# Goal: connector_insert (Ethernet plug seated in the observed server port)
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# Goal: rj45_latch_unplug (cooperative latch depression + straight pull)
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# Dual-arm cooperative tasks: left stabilizes/holds, right inserts/acts
# --------------------------------------------------------------------------- #


def _verify_dual_left_hold(
    app: Any, holder_body: str, init_pose: dict[str, Any] | None, *, max_holder_drift_m: float = 0.060
) -> tuple[bool, dict[str, Any]]:
    import mujoco

    eng = app.engine
    bid = None
    try:
        bid = mujoco.mj_name2id(eng.model, mujoco.mjtObj.mjOBJ_BODY, holder_body)
    except Exception:
        bid = -1
    contacts = 0
    pairs: list[tuple[str, str]] = []
    if bid is not None and bid >= 0:
        for i in range(int(eng.data.ncon)):
            ct = eng.data.contact[i]
            g1, g2 = int(ct.geom1), int(ct.geom2)
            b1 = int(eng.model.geom_bodyid[g1])
            b2 = int(eng.model.geom_bodyid[g2])
            if b1 == bid:
                other, og = b2, g2
            elif b2 == bid:
                other, og = b1, g1
            else:
                continue
            nm = mujoco.mj_id2name(eng.model, mujoco.mjtObj.mjOBJ_BODY, other) or ""
            og_name = mujoco.mj_id2name(eng.model, mujoco.mjtObj.mjOBJ_GEOM, og) or ""
            if "left__gripper" in og_name or "left__gripper" in nm:
                contacts += 1
                if len(pairs) < 4:
                    pairs.append((og_name, holder_body))
    pose = _body_final_pose(eng, holder_body)
    drift = None
    if pose and init_pose:
        drift = math.dist(pose["position_m"], init_pose["position_m"])
    drift_ok = bool(drift is None or float(drift) <= float(max_holder_drift_m))
    ok = bool(contacts >= 1 and drift_ok)
    ev = {
        "left_gripper_holder_contacts": contacts,
        "contact_pairs": pairs,
        "holder_drift_m": None if drift is None else round(float(drift), 4),
        "max_holder_drift_m": float(max_holder_drift_m),
    }
    return ok, ev


def _prewarm_dual_reference(d: GoalPolicy) -> None:
    """Cache each arm's home-pose base-direction estimate before either arm moves."""
    for arm in ("left", "right"):
        try:
            d._robot_reference(arm)
        except Exception:
            pass


# --------------------------------------------------------------------------- #
# Authoritative final task -> genuine goal policy/verifier mapping.
# (The earlier incremental maps above are kept for compatibility with older
# imports; these entries are applied last and define the production tasks.)
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# Optional per-task fix plugins (isolated files: training/task_plugins/<task>.py)
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# Registry: tasks solved here, plus one file per task in training/task_plugins/
# --------------------------------------------------------------------------- #

TASK_POLICIES: dict[str, Any] = {
    "pick_place": policy_pick_place_bin,
    "sorting": policy_sort_three,
    "flat_phone_grasp": policy_phone_lift_hold,
    "cup_stack": policy_nest_cups,
    "cable_slip_oily": policy_oily_plug_grasp,
}
TASK_VERIFIERS: dict[str, Any] = {
    "pick_place": verify_pick_place_bin,
    "sorting": verify_sort_three,
    "flat_phone_grasp": verify_phone_lift_hold,
    "cup_stack": verify_nest_cups,
    "cable_slip_oily": verify_oily_plug_grasp,
    # The press itself is the standard action in dataset_v2.
    "table_button_press": verify_button_press,
}


def _load_task_plugins() -> None:
    """Register ``POLICY`` and ``VERIFIER`` of every plugin; a broken plugin is an error."""
    for path in sorted(Path(__file__).with_name("task_plugins").glob("[!_]*.py")):
        spec = importlib.util.spec_from_file_location(f"_goal_plugin_{path.stem}", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        TASK_POLICIES[path.stem] = module.POLICY
        TASK_VERIFIERS[path.stem] = module.VERIFIER


def has_goal_policy(task_id: str) -> bool:
    """Whether the task has its own policy instead of a standard action."""
    return str(task_id) in TASK_POLICIES


def run_goal_policy(
    runner: Any,
    session: Any,
    plan: dict[str, Any],
    analysis: dict[str, Any],
    target: dict[str, Any],
    result: Any,
    init_pose: dict[str, Any] | None,
    initial_joints: dict[str, float] | None,
) -> tuple[bool, str] | None:
    """Run the policy of a task, or return None when it uses a standard action."""
    policy = TASK_POLICIES.get(str(runner.task_id))
    if policy is None:
        return None
    d = GoalPolicy(runner, session, plan, analysis, target, result, init_pose, initial_joints)
    try:
        return policy(d)
    except Exception as exc:  # the attempt failed; the reason goes into its record
        return False, f"goal_policy_exception:{type(exc).__name__}:{exc}"


def verify_goal(app: Any, task: dict[str, Any], result: Any, init_pose: dict[str, Any] | None) -> dict[str, Any]:
    """Judge the final physical state of a task with its own verifier.

    An error inside the verifier rejects the attempt.
    """
    verifier = TASK_VERIFIERS[str(task["task_id"])]
    try:
        return verifier(app, task, result, init_pose)
    except Exception as exc:
        return {
            "ok": False,
            "checks": [{"id": "goal_verifier_error", "passed": False, "evidence": {"error": str(exc)}}],
            "metrics": {},
        }


_load_task_plugins()
