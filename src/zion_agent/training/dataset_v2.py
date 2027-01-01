"""Perception-driven task attempts, independent verification and shortest-path mining.

Everything sent to the model goes through the production ``HarnessApp`` ->
``POVSession`` -> ``ToolRegistry`` path.  The policy driver reads only tool
results returned through that session (camera image, metric depth grid,
segmentation result, robot state/telemetry); it never reads simulator ground
truth or hidden body/object coordinates.  Ground truth is read only by the
independent post-attempt verifier and by the privileged diagnostics writer.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..mathutil import quat_to_mat
from ..perception.fallback import _connected_components
from ..robots.contact_skills import CONTACT_SKILLS

MOTION_TOOLS = {
    "move_to_pose",
    "move_linear",
    "move_relative",
    "move_to_joints",
    "move_joint",
    "move_trajectory",
    "rotate_tcp",
    "servo_contact_move",
    *CONTACT_SKILLS,
    "grasp_object",
    "grip_by_sight",
    "set_gripper",
    "open_gripper",
    "close_gripper",
    "move_ready",
    "move_home",
    "move_dual_arms",
}
OBS_IMAGE_TOOLS = {"get_image", "inspect_multiview", "localize_object", "verify_grasp"}
OBS_DEPTH_TOOLS = {"get_depth_map"}
OBS_SEG_TOOLS = {"localize_object"}
STATE_TOOLS = {"get_robot_state", "get_tcp_pose", "get_joint_positions"}
TELEMETRY_TOOLS = {"get_force_telemetry", "get_effort"}
SAFETY_FAIL_CODES = {
    "unsafe_motion",
    "estop_latched",
    "emergency_stop_latched",
    "collision",
    "collision_detected",
    "safety_violation",
    "overload",
    "force_limit_violation",
    "damage_detected",
}
_SAFETY_FAIL_CODES = SAFETY_FAIL_CODES


class _VisionCapability:
    """Internal manual-driver provider that only declares vision attachment support.

    It never generates model text or actions; the deterministic policy submits
    explicit tool calls.  Its name/status are not part of model-facing messages.
    """

    class _Caps:
        vision = True
        tool_schema_dialect = "openai"

    class _Info:
        name = "manual_operator"
        model = "manual"

        def to_dict(self) -> dict[str, Any]:
            return {
                "name": "manual_operator",
                "model": "manual",
                "configured": True,
                "available": True,
                "reason": "Manual operator session.",
                "capabilities": {"vision": True},
            }

    name = "manual_operator"
    model = "manual"
    capabilities = _Caps()

    def info(self) -> Any:
        return self._Info()

    def close(self) -> None:
        """Nothing to stop; the application closes every provider."""


def _result_ok(res: dict[str, Any]) -> bool:
    if not res.get("ok"):
        return False
    data = res.get("data") if isinstance(res.get("data"), dict) else {}
    if data.get("ok") is False or data.get("reached") is False:
        return False
    if res.get("name") == "verify_grasp" and data.get("confirmed") is False:
        return False
    if data.get("converged") is False:
        return False
    if data.get("collision_free") is False:
        return False
    if res.get("name") == "grasp_object" and data.get("state") not in (None, "force_reached"):
        return False
    return True


def _short(text: str, limit: int = 180) -> str:
    s = " ".join(str(text).split())
    if not s.lower().startswith(("plan:", "thinking:", "verify:")):
        s = "Plan: " + s
    if len(s) > limit:
        s = s[: limit - 3].rstrip() + "..."
    return s


def _color_score(rgb: list[float] | np.ndarray, color: str | None) -> float:
    if not color or str(color).lower() == "any":
        return 0.5
    r, g, b = [float(v) / 255.0 for v in rgb[:3]]
    mx, mn = max(r, g, b), min(r, g, b)
    c = str(color).lower()
    if c == "red":
        return r - 0.5 * (g + b)
    if c == "green":
        return g - 0.5 * (r + b)
    if c == "blue":
        return b - 0.5 * (r + g)
    if c == "yellow":
        return 0.5 * (r + g) - b
    if c == "orange":
        return r - 0.5 * (b + abs(g - 0.55))
    if c == "cyan":
        return min(g, b) - r
    if c == "purple":
        return min(r, b) - g
    if c == "white":
        return mn - 0.25 * (mx - mn)
    if c == "grey" or c == "gray":
        bright = (r + g + b) / 3.0
        sat = mx - mn
        return (1.0 - sat) * (1.0 - abs(bright - 0.55) * 1.2)
    if c in ("dark", "black"):
        bright = (r + g + b) / 3.0
        return (1.0 - bright) * (1.0 - 0.5 * (mx - mn))
    if c == "brown":
        return 0.6 * r + 0.3 * g - 0.8 * b
    return 0.0


def analyze_depth_grid(image_path: str, depth_data: dict[str, Any]) -> dict[str, Any]:
    """Segment raised foreground objects from the model-facing depth grid + RGB image."""
    rgb = np.asarray(Image.open(image_path).convert("RGB"))
    H, W = rgb.shape[:2]
    grid = depth_data.get("depth_grid") or {}
    rows = int(grid.get("rows") or 0)
    cols = int(grid.get("cols") or 0)
    vals_raw = grid.get("values") or []
    if rows <= 0 or cols <= 0 or len(vals_raw) != rows:
        return {"ok": False, "reason": "missing_depth_grid"}
    z = np.full((rows, cols), np.nan, dtype=float)
    for r, row in enumerate(vals_raw):
        for c, v in enumerate(row):
            if v is not None:
                try:
                    z[r, c] = float(v)
                except Exception:
                    pass
    intr = depth_data.get("intrinsics") or {}
    pose = depth_data.get("camera_pose") or {}
    if not intr or not pose:
        return {"ok": False, "reason": "missing_camera_geometry"}
    fx = float(intr["fx"])
    fy = float(intr["fy"])
    cx = float(intr["cx"])
    cy = float(intr["cy"])
    iw = float(intr.get("width") or W)
    ih = float(intr.get("height") or H)
    # Convert full-resolution intrinsics to the cell-centre pixel coordinates.
    sx = W / iw
    sy = H / ih
    us = (np.arange(cols) + 0.5) * W / cols
    vs = (np.arange(rows) + 0.5) * H / rows
    uu, vv = np.meshgrid(us, vs)
    zz = np.where(np.isfinite(z) & (z > 0.03) & (z < 3.5), z, np.nan)
    px = (uu - cx * sx) * zz / (fx * sx)
    py = (vv - cy * sy) * zz / (fy * sy)
    p_gl = np.stack([px, -py, -zz], axis=-1)
    R = quat_to_mat(pose.get("quaternion_wxyz") or [1, 0, 0, 0])
    P = p_gl @ R.T + np.asarray(pose.get("position_m") or [0, 0, 0], dtype=float)
    valid = np.isfinite(zz) & np.isfinite(P[..., 0]) & np.isfinite(P[..., 1]) & np.isfinite(P[..., 2])
    # Visual target-frame markers (saturated magenta/cyan) are annotations, not
    # objects: exclude their depth cells from foreground object segmentation.
    Rv = rgb[..., 0].astype(int)
    Gv = rgb[..., 1].astype(int)
    Bv = rgb[..., 2].astype(int)
    # Saturated pure magenta / cyan annotation materials only: require the
    # two equal channels to be bright and close, so bright blue objects are
    # never mistaken for cyan marker pixels.
    mag = (Rv > 110) & (Bv > 110) & (Gv < 0.55 * np.minimum(Rv, Bv)) & (np.abs(Rv - Bv) < 0.14 * np.maximum(Rv, Bv))
    cyan = (Gv > 110) & (Bv > 110) & (Rv < 0.55 * np.minimum(Gv, Bv)) & (np.abs(Gv - Bv) < 0.14 * np.maximum(Gv, Bv))
    marker_pixels = mag | cyan
    if np.any(marker_pixels):
        mr, mc = np.nonzero(marker_pixels)
        mrows = np.clip((mr * rows) // H, 0, rows - 1)
        mcols = np.clip((mc * cols) // W, 0, cols - 1)
        marker_cells = np.zeros((rows, cols), dtype=bool)
        marker_cells[mrows, mcols] = True
        valid = valid & ~marker_cells
    zs_all = P[..., 2][valid]
    if zs_all.size < 20:
        return {"ok": False, "reason": "too_few_valid_depth_cells"}
    m = (zs_all > 0.04) & (zs_all < 1.25)
    if int(m.sum()) < 10:
        return {"ok": False, "reason": "no_supporting_plane"}
    zs_range = zs_all[m]
    hist, edges = np.histogram(zs_range, bins=120, range=(0.04, 1.25))
    peak = float(edges[int(np.argmax(hist))])
    near = np.abs(zs_all - peak) < 0.015
    plane_z = float(np.median(zs_all[near])) if int(near.sum()) > 5 else peak
    fg = valid & (P[..., 2] > plane_z + 0.004) & (P[..., 2] < plane_z + 0.55)
    plane_pts = P[valid & (np.abs(P[..., 2] - plane_z) < 0.03)]
    if len(plane_pts) > 10:
        pcx = float(np.median(plane_pts[:, 0]))
        pcy = float(np.median(plane_pts[:, 1]))
        fg &= (np.abs(P[..., 0] - pcx) < 0.9) & (np.abs(P[..., 1] - pcy) < 0.9)
    # Average RGB per grid cell for colour matching.
    small_rgb = np.asarray(Image.fromarray(rgb).resize((cols, rows), Image.BOX), dtype=float)
    components: list[dict[str, Any]] = []
    for comp in _connected_components(fg):
        cells = int(comp.sum())
        if cells < 1:
            continue
        rr, cc = np.nonzero(comp)
        wp = P[rr, cc]
        if wp.size == 0:
            continue
        med = np.median(wp, axis=0)
        lo = np.percentile(wp, 2, axis=0)
        hi = np.percentile(wp, 95, axis=0)
        ext = hi - lo
        col = small_rgb[rr, cc].mean(axis=0)
        horiz = max(float(ext[0]), float(ext[1]))
        top_band = max(0.006, 0.20 * max(float(ext[2]), 0.001))
        top_sel = wp[:, 2] >= float(hi[2]) - top_band
        if int(top_sel.sum()) >= 1:
            top_xy = np.median(wp[top_sel][:, :2], axis=0)
        else:
            top_xy = med[:2]
        xy = wp[:, :2] - np.mean(wp[:, :2], axis=0)
        yaw_deg = 0.0
        if len(xy) >= 3:
            ev, evec = np.linalg.eigh(np.cov(xy.T))
            v = evec[:, int(np.argmax(ev))]
            yaw_deg = float(math.degrees(math.atan2(float(v[1]), float(v[0]))))
        components.append(
            {
                "cells": cells,
                "long_axis_yaw_deg": round(yaw_deg, 2),
                "centroid_world_m": [float(v) for v in med],
                "bbox_center_m": [float(v) for v in (0.5 * (lo + hi))],
                "top_center_m": [float(top_xy[0]), float(top_xy[1]), float(hi[2])],
                "lo_world_m": [float(v) for v in lo],
                "hi_world_m": [float(v) for v in hi],
                "extent_m": [float(v) for v in ext],
                "max_horizontal_extent_m": horiz,
                "height_above_plane_m": float(hi[2] - plane_z),
                "rgb_mean": [float(v) for v in col],
                "pixel_centroid": [int(np.mean(cc) * W / cols), int(np.mean(rr) * H / rows)],
            }
        )
    return {
        "ok": True,
        "plane_z_m": plane_z,
        "components": components,
        "depth_resolution": [cols, rows],
        "image_resolution": [W, H],
    }


def select_target(analysis: dict[str, Any], selector: dict[str, Any]) -> dict[str, Any] | None:
    if not analysis.get("ok"):
        return None
    color = selector.get("color")
    color_min = float(selector.get("color_min", 0.12))
    max_extent = selector.get("max_extent")
    min_extent = selector.get("min_extent")
    min_cells = int(selector.get("min_cells", 1))
    max_cells = selector.get("max_cells")
    min_height = float(selector.get("min_height", 0.0))
    max_height = selector.get("max_height_above_plane_m")
    eligible: list[dict[str, Any]] = []
    for comp in analysis.get("components") or []:
        if comp["cells"] < min_cells:
            continue
        if max_cells is not None and comp["cells"] > int(max_cells):
            continue
        if max_extent is not None and comp["max_horizontal_extent_m"] > float(max_extent):
            continue
        if min_extent is not None and comp["max_horizontal_extent_m"] < float(min_extent):
            continue
        if comp["height_above_plane_m"] < min_height:
            continue
        if max_height is not None and comp["height_above_plane_m"] > float(max_height):
            continue
        score = _color_score(comp["rgb_mean"], color)
        comp = dict(comp)
        comp["color_score"] = float(score)
        if color is not None and str(color).lower() != "any" and score < color_min:
            continue
        eligible.append(comp)
    if not eligible:
        return None
    rank = selector.get("rank")

    def _aspect(c: dict[str, Any]) -> float:
        e = c["extent_m"]
        a, b = max(e[0], e[1], 1e-4), max(min(e[0], e[1]), 1e-4)
        return a / b

    if rank == "largest":
        eligible.sort(key=lambda c: (-c["cells"], -c["color_score"]))
    elif rank == "smallest":
        eligible.sort(key=lambda c: (c["cells"], -c["color_score"]))
    elif rank == "elongated":
        eligible.sort(key=lambda c: (-_aspect(c), -c["cells"]))
    elif rank == "compact":
        eligible.sort(key=lambda c: (_aspect(c), -c["cells"]))
    elif rank == "leftmost":
        eligible.sort(key=lambda c: (c["centroid_world_m"][0], -c["color_score"]))
    elif rank == "rightmost":
        eligible.sort(key=lambda c: (-c["centroid_world_m"][0], -c["color_score"]))
    elif rank == "highest":
        eligible.sort(key=lambda c: (-c["hi_world_m"][2], -c["color_score"]))
    else:
        eligible.sort(key=lambda c: (-c["color_score"], -c["cells"]))
    return eligible[0]


@dataclass
class AttemptResult:
    task_id: str
    objective: str
    plan: dict[str, Any]
    seeds: dict[str, Any]
    camera: str
    session_id: str = ""
    turns: list[dict[str, Any]] = field(default_factory=list)
    session_record: dict[str, Any] = field(default_factory=dict)
    refused_ids: list[str] = field(default_factory=list)  # calls recorded as mistakes, which a tool refused again
    success: bool = False
    failure_reason: str = ""
    analysis: dict[str, Any] = field(default_factory=dict)
    target: dict[str, Any] = field(default_factory=dict)
    privileged: dict[str, Any] = field(default_factory=dict)
    final_text: str = ""
    elapsed_s: float = 0.0


def _body_pose(app: Any, body: str) -> dict[str, Any] | None:
    eng = getattr(app, "engine", None)
    if eng is None or not body:
        return None
    try:
        p = eng.body_pose(body)
        if p and p.get("position_m") is not None:
            return {
                "position_m": [float(v) for v in p["position_m"]],
                "quaternion_wxyz": [float(v) for v in (p.get("quaternion_wxyz") or [1, 0, 0, 0])],
            }
    except Exception:
        pass
    try:
        for o in eng.ground_truth_objects():
            if str(o.get("name")) == body and o.get("position_m") is not None:
                return {
                    "position_m": [float(v) for v in o["position_m"]],
                    "quaternion_wxyz": [float(v) for v in (o.get("quaternion_wxyz") or [1, 0, 0, 0])],
                }
    except Exception:
        pass
    return None


def _initial_goal_pose(app: Any, task: dict[str, Any]) -> dict[str, Any] | None:
    """Capture verifier-only initial poses, including secondary payloads if requested."""
    primary = _body_pose(app, str(task.get("target_body") or ""))
    bodies = task.get("verification_bodies")
    if not bodies:
        return primary
    return {**(primary or {}), "bodies": {name: _body_pose(app, name) for name in bodies}}


def _force_limit(app: Any, task: dict[str, Any]) -> float | None:
    scene = task["task_id"]
    body = task.get("target_body") or ""
    try:
        from ..sim.scenes import get_scene

        spec = get_scene(scene)
        if spec.library_scene_id:
            p = (
                Path(__file__).resolve().parents[3]
                / "library"
                / "task_scenes"
                / spec.library_scene_id
                / "ground_truth.json"
            )
            if p.is_file():
                gt = json.loads(p.read_text(encoding="utf-8"))
                for o in gt.get("objects") or []:
                    if o.get("body_name") == body:
                        fl = o.get("force_limits") or {}
                        if fl.get("max_force_n") is not None:
                            return float(fl["max_force_n"])
        if scene.startswith("cable_") or scene.startswith("usb_port") or scene == "rj45_latch_unplug":
            from ..sim.cable_scenarios import scene_manifest

            m = scene_manifest(scene)
            if scene == "cable_slip_oily":
                ent = m.get(body)
                if isinstance(ent, dict) and ent.get("force_limit_n") is not None:
                    return float(ent["force_limit_n"])
            for c in m.get("cables", []):
                if c.get("plug_body") == body and c.get("force_limit_n") is not None:
                    return float(c["force_limit_n"])
            fl = m.get("force_limits") or {}
            if isinstance(fl, dict) and isinstance(fl.get(body), dict) and fl[body].get("max_force_n") is not None:
                return float(fl[body]["max_force_n"])
    except Exception:
        pass
    return None


def within_force_limit(app: Any, task: dict[str, Any], peak_n: float, default_limit_n: float | None = None) -> bool:
    """Whether the peak force stayed inside the target's limit and the configured margin."""
    limit = _force_limit(app, task)
    limit = default_limit_n if limit is None else limit
    return limit is None or float(peak_n) <= limit * app.config.safety.verified_force_margin


def _scene_seed(task_id: str, fallback: int) -> int:
    try:
        from ..sim.scenes import get_scene

        spec = get_scene(task_id)
        if spec.library_scene_id:
            root = Path(__file__).resolve().parents[3]
            for name in ("ground_truth.json", "params.json"):
                p = root / "library" / "task_scenes" / spec.library_scene_id / name
                if p.is_file():
                    d = json.loads(p.read_text(encoding="utf-8"))
                    if d.get("seed") is not None:
                        return int(d["seed"])
        if task_id in (
            "cable_routing_a",
            "cable_routing_b",
            "usb_port_matrix_a",
            "usb_port_matrix_b",
            "cable_slip_oily",
            "rj45_latch_unplug",
        ):
            from ..sim.cable_scenarios import scene_manifest

            m = scene_manifest(task_id)
            if m.get("seed") is not None:
                return int(m["seed"])
    except Exception:
        pass
    return int(fallback)


def seeds_for_task(task: dict[str, Any], attempt_index: int = 0) -> dict[str, int]:
    scene_seed = _scene_seed(str(task.get("task_id") or ""), int(task.get("scene_seed", 1000)))
    random_seed = int(scene_seed) % (2**31 - 1)
    numpy_seed = int((scene_seed * 2654435761) % (2**31 - 1))
    exploration_seed = int((scene_seed + 100003 + attempt_index) % (2**31 - 1))
    return {
        "random_seed": random_seed,
        "numpy_seed": numpy_seed,
        "scene_seed": int(scene_seed),
        "task_variant_seed": int(scene_seed),
        "exploration_seed": exploration_seed,
    }


class TaskRunner:
    """Run attempts/replays for one registered task/scenario."""

    def __init__(self, app: Any, task_id: str, task: dict[str, Any], data_dir: str | Path):
        self.app = app
        self.task_id = task_id
        self.task = {"task_id": task_id, **dict(task)}
        self.data_dir = str(data_dir)
        self._call_seq = 0

    # -- session lifecycle -------------------------------------------------- #

    def reset_and_seed(self, seeds: dict[str, Any]) -> None:
        try:
            self.app.call_tool("reset_simulation", {}, origin="dataset")
        except Exception:
            pass
        eng = getattr(self.app, "engine", None)
        if eng is not None and hasattr(eng, "settle"):
            try:
                eng.settle(0.25)
            except Exception:
                pass
        # Reset persistent object tracking and task context so retries/replays
        # reproduce identical observations and initial prompts.
        try:
            tracker = getattr(self.app, "object_tracker", None)
            if tracker is not None and hasattr(tracker, "reset"):
                tracker.reset()
        except Exception:
            pass
        try:
            cm = getattr(self.app, "context_manager", None)
            if cm is not None:
                from ..context import ContextState

                with cm._lock:
                    cm.state = ContextState()
                    cm._persist()
        except Exception:
            pass
        try:
            # The reset tool clears cached perception results; also reset the
            # active provider's internal last-result if exposed.
            if getattr(self.app, "perception", None) is not None:
                self.app.perception.clear_last_result(reason="dataset_reset")
        except Exception:
            pass
        self._call_seq = 0

    def tool_definitions(self) -> list[dict[str, Any]]:
        """Model-facing tool definitions, identical to those a session records."""
        from .qwen35_chat import deployed_tool_definitions
        from .task_arms import arms_for_task

        return deployed_tool_definitions(arms_for_task(self.task_id))

    def _new_session(self, objective: str, seeds: dict[str, Any]) -> Any:
        try:
            self.app.llm.set_provider(_VisionCapability())
        except Exception:
            pass
        return self.app.testing.create_session(
            objective,
            manual=True,
            metadata={"driver": "deterministic_observer_policy", "exploration_seed": seeds.get("exploration_seed")},
        )

    def _arm_args(self) -> dict[str, Any]:
        # ``robot`` is required in the model-facing schema, so the expert always states the arm.
        return {"robot": str(self.task.get("arm") or "main")}

    def _turn(self, session: Any, calls: list[tuple[str, dict[str, Any]]], text: str) -> list[dict[str, Any]]:
        self._call_seq += 1
        payload = []
        for i, (name, args) in enumerate(calls):
            payload.append({"id": f"c{self._call_seq}_{i}", "name": name, "arguments": dict(args or {})})
        out = session.submit_tool_calls(payload, assistant_text=_short(text), metadata={})
        results = list(out.get("results") or [])
        return results

    def _contact_with_target(self) -> dict[str, Any]:
        """Privileged contact evidence (never shown to the model)."""
        eng = getattr(self.app, "engine", None)
        body = str(self.task.get("target_body") or "")
        if eng is None or not body:
            return {"contact": False, "contacts": []}
        try:
            hits: list[dict[str, str]] = []
            for i in range(int(eng.data.ncon)):
                c = eng.data.contact[i]
                b1 = eng._geom_body_name(c.geom1)
                b2 = eng._geom_body_name(c.geom2)
                if b1 == body or b2 == body:
                    other = b2 if b1 == body else b1
                    low = other.lower()
                    if any(k in low for k in ("gripper", "finger", "link", "arm", "base", "wrist", "hand", "tool")):
                        hits.append({"body": body, "other": other})
            return {"contact": bool(hits), "contacts": hits[:5]}
        except Exception:
            return {"contact": False, "contacts": []}

    # -- policy attempt ----------------------------------------------------- #

    def run_attempt(self, plan: dict[str, Any], seeds: dict[str, Any], *, attempt_index: int = 0) -> AttemptResult:
        self.reset_and_seed(seeds)
        objective = str(self.task["objective"])
        session = self._new_session(objective, seeds)
        arm_args = self._arm_args()
        task = self.task
        camera = str(plan.get("camera") or task["cameras"][0])
        pitch = float(plan.get("pitch", task["pitch_candidates"][0]))
        yaw = float(plan.get("yaw", task["yaw_candidates"][0]))
        started = time.time()
        init_pose = _initial_goal_pose(self.app, task)
        result = AttemptResult(
            task_id=self.task_id,
            objective=objective,
            plan=dict(plan),
            seeds=dict(seeds),
            camera=camera,
            session_id=getattr(session, "session_id", ""),
        )
        try:
            # 1. Inspect reported robot capabilities and state first.
            res = self._turn(
                session,
                [
                    ("get_robot_capabilities", dict(arm_args)),
                    ("get_robot_state", dict(arm_args)),
                ],
                "Inspect the robot's reported capabilities and current state before perceiving the workspace.",
            )
            if not all(_result_ok(r) for r in res):
                result.failure_reason = "capability_or_state_inspection_failed"
                result.turns = self._turn_records(session)
                result.session_record = session.to_dict(include_image_data=True)
                return result
            # 2. Camera image + metric depth grid + segmentation overlay.
            res = self._turn(
                session,
                [
                    (
                        "get_depth_map",
                        {
                            "camera": camera,
                            "width": 320,
                            "height": 240,
                            "format": "stats",
                            "grid_cols": 120,
                            "grid_rows": 90,
                        },
                    ),
                    (
                        "localize_object",
                        {"camera": camera, "prompts": [task["target_prompt"]], "max_masks": 8, "save_overlay": True},
                    ),
                ],
                "Capture a camera frame and metric depth, segment the target, and measure its 3-D extent.",
            )
            if not all(_result_ok(r) for r in res):
                result.failure_reason = "observation_failed"
                result.turns = self._turn_records(session)
                result.session_record = session.to_dict(include_image_data=True)
                return result
            depth_data = res[0]["data"] or {}
            loc_data = res[1]["data"] or {}
            image_path = str(loc_data.get("source_image_path") or "")
            if not image_path:
                refs = loc_data.get("llm_images") or []
                if refs and isinstance(refs[0], dict):
                    image_path = str(refs[0].get("path") or "")
            analysis = analyze_depth_grid(image_path, depth_data)
            result.analysis = {k: v for k, v in analysis.items() if k != "components"}
            from .goals_v2 import has_goal_policy

            custom_goal = bool(has_goal_policy(self.task_id))
            target = select_target(analysis, task["selector"])
            if custom_goal:
                # Goal-specific policies perform their own fresh observations and
                # kinematic preflight through the production tools.
                result.target = dict(target) if target is not None else {}
                joints = None
                if target is not None:
                    plane_z = float(analysis.get("plane_z_m") or 0.0)
                    tc = target.get("bbox_center_m") or target["centroid_world_m"]
                    result.privileged["target_observed"] = {
                        "centroid_world_m": [round(float(tc[0]), 4), round(float(tc[1]), 4)],
                        "top_z_m": round(float(target["hi_world_m"][2]), 4),
                        "plane_z_m": round(plane_z, 4),
                        "height_m": round(max(0.004, float(target["hi_world_m"][2]) - plane_z), 4),
                        "component_rgb": [round(v, 1) for v in target["rgb_mean"]],
                        "component_cells": target["cells"],
                    }
                # 3. Kinematic + collision preflight of the current staging pose
                # before the goal policy issues its first motion command.
                res = self._turn(
                    session,
                    [
                        ("get_tcp_pose", dict(arm_args)),
                    ],
                    "Read the current TCP pose for the pre-action kinematic and collision preflight.",
                )
                if not _result_ok(res[0]):
                    result.failure_reason = "preflight_tcp_pose_failed"
                    result.turns = self._turn_records(session)
                    result.session_record = session.to_dict(include_image_data=True)
                    return result
                _tp = res[0].get("data") or {}
                _ik_args = {
                    **arm_args,
                    "x": float((_tp.get("position_m") or [0.0, 0.0, 0.0])[0]),
                    "y": float((_tp.get("position_m") or [0.0, 0.0, 0.0])[1]),
                    "z": float((_tp.get("position_m") or [0.0, 0.0, 0.0])[2]),
                }
                _q = _tp.get("quaternion_wxyz")
                if _q:
                    _ik_args["quaternion"] = [float(v) for v in _q]
                res = self._turn(
                    session,
                    [
                        ("solve_ik", _ik_args),
                    ],
                    "Check inverse-kinematics reachability for the current staging pose before moving.",
                )
                _ikd = res[0].get("data") or {}
                if not (_result_ok(res[0]) and _ikd.get("converged")):
                    result.failure_reason = "preflight_staging_ik_unreachable"
                    result.turns = self._turn_records(session)
                    result.session_record = session.to_dict(include_image_data=True)
                    return result
                _joints = _ikd.get("joint_positions_deg")
                if _joints:
                    res = self._turn(
                        session,
                        [
                            ("check_collision", {**arm_args, "joint_positions_deg": _joints}),
                        ],
                        "Verify the current staging configuration is collision-free before moving.",
                    )
                    _cd = res[0].get("data") or {}
                    if not (_result_ok(res[0]) and _cd.get("supported", True) and _cd.get("collision_free", True)):
                        result.failure_reason = "preflight_staging_collision"
                        result.turns = self._turn_records(session)
                        result.session_record = session.to_dict(include_image_data=True)
                        return result
            else:
                if target is None:
                    result.failure_reason = "target_not_detected_in_camera"
                    result.turns = self._turn_records(session)
                    result.session_record = session.to_dict(include_image_data=True)
                    return result
                result.target = dict(target)
                if task.get("orient_grasp_pca"):
                    ang = float(target.get("long_axis_yaw_deg") or 0.0)
                    # approach yaw along object's long axis (fingers open across short axis)
                    while ang > 90.0:
                        ang -= 180.0
                    while ang <= -90.0:
                        ang += 180.0
                    yaw = round(ang, 2)
                plane_z = float(analysis.get("plane_z_m") or 0.0)
                center_xy = target.get("bbox_center_m") or target["centroid_world_m"]
                tx, ty = float(center_xy[0]), float(center_xy[1])
                top_z = float(target["hi_world_m"][2])
                if target.get("top_center_m"):
                    tc = target["top_center_m"]
                    tx, ty = float(tc[0]), float(tc[1])
                height = max(0.004, top_z - plane_z)
                hover_z = round(top_z + 0.05, 4)
                result.privileged["target_observed"] = {
                    "centroid_world_m": [round(tx, 4), round(ty, 4)],
                    "top_z_m": round(top_z, 4),
                    "plane_z_m": round(plane_z, 4),
                    "height_m": round(height, 4),
                    "hover_z_m": hover_z,
                    "component_rgb": [round(v, 1) for v in target["rgb_mean"]],
                    "component_cells": target["cells"],
                }
                # 3. Kinematic reachability + collision preflight at the hover pose.
                ik_args = {
                    **arm_args,
                    "x": round(tx, 4),
                    "y": round(ty, 4),
                    "z": hover_z,
                    "approach_pitch_deg": pitch,
                    "approach_yaw_deg": yaw,
                }
                res = self._turn(
                    session,
                    [("solve_ik", ik_args)],
                    "Check inverse-kinematics reachability for the measured hover pose before moving.",
                )
                ik_res = res[0]
                if not _result_ok(ik_res) or not (ik_res.get("data") or {}).get("converged"):
                    result.failure_reason = "ik_unreachable_for_hover_pose"
                    result.turns = self._turn_records(session)
                    result.session_record = session.to_dict(include_image_data=True)
                    return result
                joints = (ik_res.get("data") or {}).get("joint_positions_deg")
                res = self._turn(
                    session,
                    [
                        ("check_collision", {**arm_args, "joint_positions_deg": joints}),
                    ],
                    "Verify that the planned hover configuration is collision-free with clearance.",
                )
                coll_res = res[0]
                cd = coll_res.get("data") or {}
                if not (_result_ok(coll_res) and cd.get("supported") and cd.get("collision_free")):
                    result.failure_reason = "hover_configuration_collision_or_unsupported"
                    result.turns = self._turn_records(session)
                    result.session_record = session.to_dict(include_image_data=True)
                    return result
            # 4. Execute the task-specific action (goal-specific policy when defined).
            from .goals_v2 import run_goal_policy

            contact_seen = False
            cap_body = str(task.get("fixture_cap") or "")
            cap_init = _body_pose(self.app, cap_body) if cap_body else None
            custom = run_goal_policy(self, session, plan, analysis, target, result, init_pose, joints)
            if custom is not None:
                ok_goal, goal_reason = custom
                if not ok_goal:
                    result.failure_reason = goal_reason or "goal_policy_failed"
                    result.turns = self._turn_records(session)
                    result.session_record = session.to_dict(include_image_data=True)
                    return result
                contact_seen = bool(result.privileged.get("contact_seen_during_action", False))
            else:
                contact_seen = False
                cap_body = str(task.get("fixture_cap") or "")
                cap_init = _body_pose(self.app, cap_body) if cap_body else None
                cap_pressed_z = None
                res = self._turn(
                    session,
                    [
                        ("set_gripper", {**arm_args, "open_percent": 0.0}),
                    ],
                    "Close the fingers into a compact guarded contact probe.",
                )
                if not _result_ok(res[0]):
                    result.failure_reason = "gripper_close_failed"
                    result.turns = self._turn_records(session)
                    result.session_record = session.to_dict(include_image_data=True)
                    return result
                res = self._turn(
                    session,
                    [
                        ("move_to_joints", {**arm_args, "positions": joints, "duration_s": 1.0, "timeout_s": 15.0}),
                    ],
                    "Move to the collision-checked hover configuration above the measured target surface.",
                )
                if not _result_ok(res[0]):
                    result.failure_reason = "hover_motion_failed"
                    result.turns = self._turn_records(session)
                    result.session_record = session.to_dict(include_image_data=True)
                    return result
                max_dist = float(task.get("max_press_distance_m", 0.07))
                force_n = float(task.get("force_n", 2.0))
                res = self._turn(
                    session,
                    [
                        (
                            "servo_contact_move",
                            {
                                **arm_args,
                                "direction": [0.0, 0.0, -1.0],
                                "max_distance_m": max_dist,
                                "target_force_n": force_n,
                                "max_force_n": round(max(2.5, force_n + 1.2), 2),
                                "step_m": 0.003,
                                "step_duration_s": 0.04,
                                "timeout_s": 12.0,
                            },
                        ),
                    ],
                    "Advance downward in guarded steps and stop/back off at the bounded contact force.",
                )
                if not _result_ok(res[0]):
                    result.failure_reason = "contact_press_failed"
                    result.turns = self._turn_records(session)
                    result.session_record = session.to_dict(include_image_data=True)
                    return result
                contact_seen = bool(self._contact_with_target().get("contact"))
                if cap_body:
                    cp = _body_pose(self.app, cap_body)
                    if cp:
                        cap_pressed_z = float(cp["position_m"][2])
                # Record after-action TCP/telemetry before withdrawing.
                res = self._turn(
                    session,
                    [
                        (
                            "move_relative",
                            {**arm_args, "dx": 0.0, "dy": 0.0, "dz": 0.04, "duration_s": 0.4, "timeout_s": 8.0},
                        ),
                    ],
                    "Withdraw along the approach axis and clear the target.",
                )
                if not _result_ok(res[0]):
                    result.failure_reason = "withdraw_motion_failed"
                    result.turns = self._turn_records(session)
                    result.session_record = session.to_dict(include_image_data=True)
                    return result
                if cap_body and cap_init:
                    cap_after = _body_pose(self.app, cap_body)
                    press_dz = float(cap_init["position_m"][2] - cap_pressed_z) if cap_pressed_z is not None else 0.0
                    final_dz = float(cap_init["position_m"][2] - cap_after["position_m"][2]) if cap_after else None
                    result.privileged["fixture_cap"] = {
                        "init_z_m": round(float(cap_init["position_m"][2]), 5),
                        "pressed_z_m": round(float(cap_pressed_z), 5) if cap_pressed_z is not None else None,
                        "final_z_m": round(float(cap_after["position_m"][2]), 5) if cap_after else None,
                        "peak_depression_m": round(press_dz, 5),
                        "final_depression_m": round(final_dz, 5) if final_dz is not None else None,
                    }
            # 5. Fresh post-action verification observations and telemetry.
            views = [camera, *(c for c in task.get("cameras", []) if c != camera)][:2]
            res = self._turn(
                session,
                [
                    (
                        "inspect_multiview",
                        {**arm_args, "cameras": views, "width": 320, "height": 240, "max_views": 2},
                    ),
                    ("get_tcp_pose", dict(arm_args)),
                    ("get_force_telemetry", dict(arm_args)),
                ],
                "Re-observe from fresh camera views and read TCP and force telemetry to verify the outcome.",
            )
            if not all(_result_ok(r) for r in res):
                result.failure_reason = "post_action_verification_call_failed"
                result.turns = self._turn_records(session)
                result.session_record = session.to_dict(include_image_data=True)
                return result
            result.privileged["contact_seen_during_action"] = bool(contact_seen)
            result.final_text = "Plan: verified the outcome from fresh camera views, TCP state and force telemetry."
            session.submit_text(result.final_text, end=True)
            result.turns = self._turn_records(session)
            result.session_record = session.to_dict(include_image_data=True)
            result.priv_initial_pose = init_pose  # type: ignore[attr-defined]
            verification = verify_attempt(self.app, task, result, init_pose)
            result.privileged["verification"] = verification
            result.success = bool(verification.get("verified") and verification.get("outcome") == "success")
            if not result.success:
                result.failure_reason = verification.get("reason") or "independent_verification_failed"
            return result
        finally:
            result.elapsed_s = round(time.time() - started, 3)
            if not result.session_record:
                try:
                    result.turns = self._turn_records(session)
                    result.session_record = session.to_dict(include_image_data=True)
                except Exception:
                    pass

    def _turn_records(self, session: Any) -> list[dict[str, Any]]:
        """Extract assistant tool-call turns (text + calls) from a session."""
        turns: list[dict[str, Any]] = []
        msgs = getattr(session, "messages", []) or []
        i = 0
        while i < len(msgs):
            m = msgs[i]
            if getattr(m, "role", "") == "assistant" and getattr(m, "tool_calls", None):
                calls = [{"id": c.id, "name": c.name, "arguments": dict(c.arguments or {})} for c in m.tool_calls]
                turns.append({"text": m.content or "", "calls": calls})
            i += 1
        return turns


def replay_turns(
    runner: TaskRunner, turns: list[dict[str, Any]], seeds: dict[str, Any], *, final_text: str | None = None
) -> AttemptResult:
    """Replay exact tool calls from clean reset/seed through a fresh POVSession."""
    runner.reset_and_seed(seeds)
    objective = str(runner.task["objective"])
    session = runner._new_session(objective, seeds)
    started = time.time()
    init_pose = _initial_goal_pose(runner.app, runner.task)
    result = AttemptResult(
        task_id=runner.task_id,
        objective=objective,
        plan={"replay": True, "camera": str(runner.task["cameras"][0])},
        seeds=dict(seeds),
        camera=str(runner.task["cameras"][0]),
        session_id=getattr(session, "session_id", ""),
    )
    contact_seen = False
    cap_body = str(runner.task.get("fixture_cap") or "")
    cap_init = _body_pose(runner.app, cap_body) if cap_body else None
    cap_pressed_z = None
    try:
        for t in turns:
            calls = [(str(c.get("name")), dict(c.get("arguments") or {})) for c in t.get("calls") or []]
            if not calls:
                continue
            res = runner._turn(session, calls, str(t.get("text") or ""))
            # Every replayed call has to end as recorded: a mistake with the same refusal, all others with success.
            bad = None
            for number, (c, r) in enumerate(zip(t["calls"], res, strict=True)):
                refusal = c.get("refused")
                if refusal and not r.get("ok") and (r.get("error") or {}).get("code") == refusal:
                    result.refused_ids.append(f"c{runner._call_seq}_{number}")
                elif refusal or not _result_ok(r):
                    bad = r
                    break
            if bad is not None:
                error, data = bad.get("error") or {}, bad.get("data") or {}
                measured = {
                    k: v
                    for k, v in data.items()
                    if "error" in k or k in ("reached", "converged", "confirmed", "force", "opening_percent", "basis")
                }
                result.failure_reason = f"replayed_call_failed:{bad.get('name')}:{error or measured}"
                result.turns = runner._turn_records(session)
                result.session_record = session.to_dict(include_image_data=True)
                return result
            if str(runner.task.get("action")) == "contact_press":
                for r in res:
                    if r.get("name") == "servo_contact_move" and _result_ok(r):
                        if runner._contact_with_target().get("contact"):
                            contact_seen = True
                        if cap_body:
                            cp = _body_pose(runner.app, cap_body)
                            if cp:
                                cap_pressed_z = float(cp["position_m"][2])
        result.privileged["contact_seen_during_action"] = bool(contact_seen)
        if cap_body and cap_init:
            cap_after = _body_pose(runner.app, cap_body)
            press_dz = float(cap_init["position_m"][2] - cap_pressed_z) if cap_pressed_z is not None else 0.0
            final_dz = float(cap_init["position_m"][2] - cap_after["position_m"][2]) if cap_after else None
            result.privileged["fixture_cap"] = {
                "init_z_m": round(float(cap_init["position_m"][2]), 5),
                "pressed_z_m": round(float(cap_pressed_z), 5) if cap_pressed_z is not None else None,
                "final_z_m": round(float(cap_after["position_m"][2]), 5) if cap_after else None,
                "peak_depression_m": round(press_dz, 5),
                "final_depression_m": round(final_dz, 5) if final_dz is not None else None,
            }
        # Reconstruct the model-facing target observation from the replayed
        # observations so independent verifiers never depend on policy-private
        # state that is absent during deterministic replay.
        try:
            msgs = list((session.to_dict(include_image_data=False) or {}).get("messages") or [])
            latest_depth: dict[str, Any] = {}
            recon: dict[str, Any] | None = None
            recon_target: dict[str, Any] | None = None
            for m in msgs:
                if m.get("role") != "tool":
                    continue
                try:
                    payload = json.loads(m.get("content") or "{}")
                except Exception:
                    continue
                data = payload.get("data") if isinstance(payload, dict) else {}
                if not isinstance(data, dict):
                    continue
                nm = str(m.get("name") or payload.get("tool") or "")
                if nm == "get_depth_map" and data:
                    latest_depth = data
                    continue
                image_path = ""
                if nm == "get_image":
                    image_path = str(data.get("saved_path") or "")
                elif nm == "localize_object":
                    image_path = str(data.get("source_image_path") or "")
                    if not image_path:
                        for ref in data.get("llm_images") or []:
                            if isinstance(ref, dict) and ref.get("path"):
                                image_path = str(ref["path"])
                                break
                if not image_path or not latest_depth:
                    continue
                an = analyze_depth_grid(image_path, latest_depth)
                sel = select_target(an, runner.task.get("selector") or {"color": None, "min_cells": 1})
                if sel is None:
                    continue
                plane_z = float(an.get("plane_z_m") or 0.0)
                tc = sel.get("bbox_center_m") or sel["centroid_world_m"]
                recon_target = dict(sel)
                recon = {
                    "centroid_world_m": [round(float(tc[0]), 4), round(float(tc[1]), 4)],
                    "top_z_m": round(float(sel["hi_world_m"][2]), 4),
                    "plane_z_m": round(plane_z, 4),
                    "height_m": round(max(0.004, float(sel["hi_world_m"][2]) - plane_z), 4),
                    "component_rgb": [round(v, 1) for v in sel["rgb_mean"]],
                    "component_cells": sel["cells"],
                }
                break
            if recon is not None:
                result.privileged["target_observed"] = recon
                result.target = dict(recon_target or {})
        except Exception:
            pass
        result.final_text = (
            final_text or "Plan: verified the outcome from fresh camera views, TCP state and force telemetry."
        )
        session.submit_text(result.final_text, end=True)
        result.turns = runner._turn_records(session)
        result.session_record = session.to_dict(include_image_data=True)
        verification = verify_attempt(runner.app, runner.task, result, init_pose)
        result.privileged["verification"] = verification
        result.success = bool(verification.get("verified") and verification.get("outcome") == "success")
        if not result.success:
            result.failure_reason = verification.get("reason") or "independent_verification_failed"
        return result
    finally:
        result.elapsed_s = round(time.time() - started, 3)
        if not result.session_record:
            try:
                result.turns = runner._turn_records(session)
                result.session_record = session.to_dict(include_image_data=True)
            except Exception:
                pass


# -- independent post-attempt verifier (privileged; never model-facing) ------ #


def _extract_telemetry_values(result: AttemptResult) -> dict[str, Any]:
    """Forces of the attempt: what tools reported, and what only the simulation recorded."""
    msgs = (result.session_record or {}).get("messages") or []
    record = result.privileged.get("force_record") or {}
    peak = float(record.get("peak_force_n", 0.0))
    damage, overload, slip, active_slip = (bool(record.get(k)) for k in ("damage", "overload", "slip", "active_slip"))
    for m in msgs:
        if m.get("role") != "tool":
            continue
        try:
            payload = json.loads(m.get("content") or "{}")
        except Exception:
            continue
        data = payload.get("data") if isinstance(payload, dict) else {}
        if not isinstance(data, dict):
            continue
        for key in ("peak_force_n", "contact_force_n", "applied_force_n", "grip_strength_n"):
            try:
                if data.get(key) is not None:
                    peak = max(peak, float(data[key]))
            except Exception:
                pass
        tel = data.get("force_telemetry") if isinstance(data.get("force_telemetry"), dict) else {}
        for src in (data, tel):
            if not isinstance(src, dict):
                continue
            if src.get("overload"):
                overload = True
            if src.get("slip"):
                slip = True
            if src.get("active_slip"):
                active_slip = True
            dmg = src.get("damage")
            if isinstance(dmg, dict) and dmg.get("damaged"):
                damage = True
            for key in ("peak_force_n", "contact_force_n", "applied_force_n", "grip_strength_n"):
                try:
                    if src.get(key) is not None:
                        peak = max(peak, float(src[key]))
                except Exception:
                    pass
    return {
        "peak_force_n": round(peak, 4),
        "damage": damage,
        "overload": overload,
        "slip": slip,
        "active_slip": active_slip,
    }


def _trace_call_records(result: AttemptResult) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for t in result.turns or []:
        for c in t.get("calls") or []:
            out.append({"id": c.get("id"), "name": c.get("name"), "arguments": c.get("arguments")})
    # Results from session messages aligned with calls.
    msg_results: list[dict[str, Any]] = []
    for m in (result.session_record or {}).get("messages") or []:
        if m.get("role") == "tool":
            try:
                payload = json.loads(m.get("content") or "{}")
            except Exception:
                payload = {"ok": False, "data": {}, "error": {"code": "unparseable"}}
            msg_results.append(payload)
    for i, rec in enumerate(out):
        if i < len(msg_results):
            rec["result"] = msg_results[i]
    return out


def verify_attempt(
    app: Any, task: dict[str, Any], result: AttemptResult, init_pose: dict[str, Any] | None
) -> dict[str, Any]:
    """Independent post-attempt verification using simulator state/contacts only here."""
    result.privileged["force_record"] = app.engine.force_record()
    calls = _trace_call_records(result)
    tele = _extract_telemetry_values(result)
    force_limit = _force_limit(app, task)
    force_ok = within_force_limit(app, task, tele["peak_force_n"])
    # Executed safety violations (pre-motion refusals/unsafe_motion are masked history, not success).
    executed_fail = []
    for c in calls:
        err = (c.get("result") or {}).get("error") or {}
        code = err.get("code") if isinstance(err, dict) else ""
        if code in (SAFETY_FAIL_CODES - {"unsafe_motion"}):
            executed_fail.append({"name": c.get("name"), "code": code})
    safety_ok = bool(not tele["damage"] and not tele["overload"] and force_ok and not executed_fail)
    checks: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {
        "peak_force_n": tele["peak_force_n"],
        "force_limit_n": force_limit,
        "damage": tele["damage"],
        "overload": tele["overload"],
        "slip_history": tele["slip"],
        "active_slip": tele["active_slip"],
    }
    from .goals_v2 import verify_goal

    goal = verify_goal(app, task, result, init_pose)
    ok_action = bool(goal["ok"])
    checks.extend(goal["checks"])
    metrics.update(goal["metrics"])
    # All calls in the verified trajectory must be valid successful calls, except mistakes recorded on purpose.
    calls = [c for c in calls if c["id"] not in result.refused_ids]
    valid_calls = 0
    for c in calls:
        r = c.get("result") or {}
        ok = bool(r.get("ok"))
        data = r.get("data") if isinstance(r.get("data"), dict) else {}
        err = r.get("error")
        if data.get("ok") is False or data.get("reached") is False or data.get("converged") is False:
            ok = False
        if data.get("collision_free") is False:
            ok = False
        if c.get("name") == "verify_grasp" and data.get("confirmed") is False:
            ok = False
        if c.get("name") == "grasp_object" and data.get("state") not in (None, "force_reached"):
            ok = False
        # Asking a camera without depth for depth is how one finds out. It costs a turn, not the task.
        asked = c.get("name") == "get_depth_map" and isinstance(err, dict) and err.get("code") == "unsupported"
        if (ok and not err) or asked:
            valid_calls += 1
    all_calls_valid = bool(calls) and valid_calls == len(calls)
    checks.append(
        {"id": "all_calls_valid", "passed": all_calls_valid, "evidence": {"valid": valid_calls, "total": len(calls)}}
    )
    checks.append(
        {
            "id": "safety_and_force_limits",
            "passed": safety_ok,
            "evidence": {
                "damage": tele["damage"],
                "overload": tele["overload"],
                "force_ok": force_ok,
                "executed_fail": executed_fail,
            },
        }
    )
    outcome = "success" if (ok_action and all_calls_valid and safety_ok) else "failure"
    reason = ""
    if outcome != "success":
        failed = [c["id"] for c in checks if not c["passed"]]
        reason = "verification_failed:" + ",".join(failed)
    return {
        "outcome": outcome,
        "verified": True,
        "independent": True,
        "evaluator": "zion_agent.training.dataset_v2.verify_attempt",
        "checks": checks,
        "metrics": metrics,
        "reason": reason,
    }


# -- shortest-path evidence + minimisation ---------------------------------- #


def evidence_ok(calls: list[dict[str, Any]]) -> tuple[bool, str]:
    """Check that observation/safety/verification evidence is preserved."""
    names = [str(c.get("name")) for c in calls]
    if not names:
        return False, "empty_trajectory"
    motion_idx = [i for i, n in enumerate(names) if n in MOTION_TOOLS]
    if not motion_idx:
        return False, "no_action_call"
    first_motion, last_motion = motion_idx[0], motion_idx[-1]
    pre = names[:first_motion]
    post = names[last_motion + 1 :]
    if "get_robot_capabilities" not in pre or "get_robot_state" not in pre:
        return False, "missing_initial_capabilities_or_state"
    if not any(n in OBS_IMAGE_TOOLS for n in pre):
        return False, "missing_pre_action_image_observation"
    if not any(n in OBS_DEPTH_TOOLS for n in pre):
        return False, "missing_pre_action_metric_depth_observation"
    if not any(n in OBS_SEG_TOOLS for n in pre):
        return False, "missing_pre_action_segmentation_observation"
    if "solve_ik" not in pre and "plan_regrasp" not in pre and "plan_trajectory" not in pre:
        return False, "missing_pre_action_kinematic_check"
    if "check_collision" not in pre and "plan_trajectory" not in pre:
        return False, "missing_pre_action_collision_check"
    if not any(n in OBS_IMAGE_TOOLS for n in post):
        return False, "missing_post_action_fresh_image_verification"
    if not any(n in STATE_TOOLS for n in post):
        return False, "missing_post_action_state_verification"
    if not any(n in TELEMETRY_TOOLS for n in post):
        return False, "missing_post_action_telemetry_verification"
    return True, "ok"


def trajectory_calls(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for ti, t in enumerate(turns):
        for ci, c in enumerate(t.get("calls") or []):
            out.append(
                {"name": c.get("name"), "arguments": dict(c.get("arguments") or {}), "turn_index": ti, "call_index": ci}
            )
    return out


def calls_to_turns(turns: list[dict[str, Any]], flat: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_turn: dict[int, dict[str, Any]] = {}
    for item in flat:
        ti = int(item["turn_index"])
        if ti not in by_turn:
            by_turn[ti] = {"text": (turns[ti].get("text") if ti < len(turns) else ""), "calls": []}
        by_turn[ti]["calls"].append({"name": item["name"], "arguments": copy.deepcopy(item["arguments"])})
    return [by_turn[k] for k in sorted(by_turn) if by_turn[k]["calls"]]


def canonical_messages(attempt: AttemptResult) -> list[dict[str, Any]]:
    """Return the normalized model-facing message sequence hashed by replay checks."""
    msgs = (attempt.session_record or {}).get("messages") or []
    prompts = (attempt.session_record or {}).get("system_prompts") or []
    sys_prompt = prompts[0] if prompts else (attempt.session_record or {}).get("system_prompt") or ""
    norm: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
    for m in msgs:
        c = m.get("content")
        if isinstance(c, str):
            c = re.sub(r"(?:/tmp|/home|/var/folders)/[^\s\"'\\,;)\]}]+", "<path>", c)
        imgs = []
        for im in m.get("images") or []:
            cap = str(im.get("caption") or "")
            cap = re.sub(r"(?:/tmp|/home|/var/folders)/[^\s\"'\\,;)\]}]+", "<path>", cap)
            data = str(im.get("data") or "")
            imgs.append(
                {
                    "kind": im.get("kind"),
                    "media_type": im.get("media_type"),
                    "caption": cap,
                    "data_sha": hashlib.sha256(data.encode("utf-8")).hexdigest() if data else "",
                }
            )
        norm.append(
            {
                "role": m.get("role"),
                "name": m.get("name"),
                "content": c,
                "tool_calls": m.get("tool_calls") or [],
                "images": imgs,
            }
        )
    return norm


def canonical_signature(attempt: AttemptResult) -> str:
    """Deterministic hash of model-facing messages modulo file paths."""
    norm = canonical_messages(attempt)
    return hashlib.sha256(json.dumps(norm, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def image_hashes(attempt: AttemptResult) -> list[str]:
    """SHA256 of every image referenced by the recorded messages (deterministic)."""
    paths: list[str] = []
    for m in (attempt.session_record or {}).get("messages") or []:
        for im in m.get("images") or []:
            p = str(im.get("path") or "")
            if p and p not in paths:
                paths.append(p)
        if m.get("role") == "tool":
            try:
                payload = json.loads(m.get("content") or "{}")
            except Exception:
                continue
            data = payload.get("data") if isinstance(payload, dict) else {}
            if isinstance(data, dict):
                for ref in data.get("llm_images") or []:
                    p = str(ref.get("path") or "")
                    if p and p not in paths:
                        paths.append(p)
                for key in ("saved_path", "source_image_path", "overlay_path"):
                    p = str(data.get(key) or "")
                    if p and p not in paths:
                        paths.append(p)
    out = []
    for p in paths:
        try:
            out.append(hashlib.sha256(Path(p).read_bytes()).hexdigest())
        except Exception:
            out.append("")
    return out


def grounding_calls(calls: list[dict[str, Any]], records: list[dict[str, Any]]) -> set[int]:
    """Indices of read-only calls that later actions take their numbers from.

    They do not change the physical outcome, but without them a training sample would
    show joint angles or positions that appear from nowhere and teach the model to
    invent coordinates. Kept: every ``solve_ik`` whose joints a later call reuses, and
    the first ``localize_object`` for each distinct request.
    """
    keep: set[int] = set()
    seen: set[str] = set()
    for i, call in enumerate(calls):
        if call["name"] == "localize_object":
            key = json.dumps([call["arguments"].get("camera"), call["arguments"].get("prompts")], default=str)
            if key not in seen:
                seen.add(key)
                keep.add(i)
        elif call["name"] == "solve_ik" and i < len(records):
            data = (records[i].get("result") or {}).get("data") or {}
            solutions = [data, *(data.get("alternatives") or [])]
            joints = [s.get("joint_positions_deg") for s in solutions if isinstance(s, dict)]
            wanted = [c["arguments"].get("positions") or {} for c in calls[i + 1 :] if c["name"] == "move_to_joints"]
            if any(_same_joints(j, w) for j in joints if j for w in wanted):
                keep.add(i)
    return keep


def _same_joints(a: dict[str, float], b: dict[str, float], tol_deg: float = 0.05) -> bool:
    shared = set(a) & set(b) - {"gripper"}
    return bool(shared) and all(abs(float(a[k]) - float(b[k])) <= tol_deg for k in shared)


def carrying_calls(calls: list[dict[str, Any]]) -> set[int]:
    """Indices of the grasps, the motions while something is held, and the retreat after release.

    Dropping one can still succeed by luck, for example when a lid falls into place instead of
    being lowered, and then fails on a computer that rounds differently. The first motion after a
    release takes the open fingers away from the placed object.
    """
    held: set[str] = set()
    released: set[str] = set()
    kept: set[int] = set()
    for i, call in enumerate(calls):
        arm = str(call["arguments"].get("robot") or "main")
        if call["name"] == "grasp_object":
            held.add(arm)
        if call["name"] not in MOTION_TOOLS:
            continue
        if arm in held or arm in released:
            kept.add(i)
        released.discard(arm)
        if arm in held and call["name"] in ("set_gripper", "open_gripper"):
            held.discard(arm)
            released.add(arm)
    return kept


def minimize_trajectory(
    runner: TaskRunner, success: AttemptResult, seeds: dict[str, Any], *, log: list[dict[str, Any]] | None = None
) -> tuple[AttemptResult, dict[str, Any]]:
    """Greedy removal of every call that is not needed for safe verified success."""
    original_turns = [
        {
            "text": t.get("text", ""),
            "calls": [{"name": c["name"], "arguments": copy.deepcopy(c["arguments"])} for c in t.get("calls") or []],
        }
        for t in success.turns
        if t.get("calls")
    ]
    flat = trajectory_calls(original_turns)
    for i, item in enumerate(flat):
        item["uid"] = i
    before_calls = len(flat)
    protected = grounding_calls(flat, _trace_call_records(success)) | carrying_calls(flat)
    current = [dict(x) for x in flat]
    removals: list[dict[str, Any]] = []
    best_attempt = success
    # Fast path: pure observation/planning calls strictly between the first and
    # last physical motion cannot alter the simulated trajectory or the final
    # verified state.  Try removing them all in one replay; if that replay
    # fails for any task-specific verifier reason, fall back to full greedy.
    _safe_mid = {
        "get_image",
        "get_depth_map",
        "inspect_multiview",
        "localize_object",
        "get_camera_list",
        "get_tcp_pose",
        "get_robot_state",
        "get_joint_positions",
        "get_robot_capabilities",
        "solve_ik",
        "check_collision",
    }
    _motion_idx = [i for i, c in enumerate(current) if c["name"] in MOTION_TOOLS]
    if _motion_idx:
        _fm, _lm = _motion_idx[0], _motion_idx[-1]
        # In the pre-action segment keep the first evidence-critical call of
        # each required category; strip any extra pure observations/planning.
        _pre_keep_once = {
            "get_robot_capabilities",
            "get_robot_state",
            "get_depth_map",
            "localize_object",
            "solve_ik",
            "check_collision",
        }
        _seen_pre: set[str] = set()
        _drop_idx: set[int] = set()
        for i, c in enumerate(current):
            nm = c["name"]
            if c["uid"] in protected:
                if i < _fm:
                    _seen_pre.add(nm)
            elif _fm <= i <= _lm and nm in _safe_mid:
                _drop_idx.add(i)
            elif i < _fm and nm in _safe_mid:
                if nm in _pre_keep_once and nm not in _seen_pre:
                    _seen_pre.add(nm)
                else:
                    _drop_idx.add(i)
        _keep = [c for i, c in enumerate(current) if i not in _drop_idx]
        _removed = [c for i, c in enumerate(current) if i in _drop_idx]
        if _removed and len(_keep) < len(current):
            _plain = [
                {
                    "name": c["name"],
                    "arguments": c["arguments"],
                    "turn_index": c["turn_index"],
                    "call_index": c["call_index"],
                }
                for c in _keep
            ]
            _turns = calls_to_turns(original_turns, _plain)
            _flat_calls = [{"name": c["name"], "arguments": c["arguments"]} for t in _turns for c in t["calls"]]
            _ev_ok, _ = evidence_ok(_flat_calls)
            if _ev_ok:
                _trial = replay_turns(runner, _turns, seeds)
                if _trial.success:
                    for _c in _removed:
                        removals.append({"name": _c["name"], "arguments": _c["arguments"]})
                        if log is not None:
                            log.append(
                                {"removed": True, "uid": _c.get("uid"), "name": _c["name"], "batch": "readonly_middle"}
                            )
                    current = _keep
                    best_attempt = _trial
    idx = 0
    while idx < len(current):
        cand = current[:idx] + current[idx + 1 :]
        if not cand or current[idx]["uid"] in protected:
            idx += 1
            continue
        cand_plain = [
            {
                "name": c["name"],
                "arguments": c["arguments"],
                "turn_index": c["turn_index"],
                "call_index": c["call_index"],
            }
            for c in cand
        ]
        cand_turns = calls_to_turns(original_turns, cand_plain)
        calls_flat = [{"name": c["name"], "arguments": c["arguments"]} for t in cand_turns for c in t["calls"]]
        ev_ok, ev_reason = evidence_ok(calls_flat)
        if not ev_ok:
            if log is not None:
                log.append(
                    {
                        "removed": False,
                        "uid": current[idx].get("uid"),
                        "name": current[idx]["name"],
                        "reason": f"evidence:{ev_reason}",
                    }
                )
            idx += 1
            continue
        trial = replay_turns(runner, cand_turns, seeds)
        if trial.success:
            removed_item = current[idx]
            removals.append({"name": removed_item["name"], "arguments": removed_item["arguments"]})
            current = cand
            best_attempt = trial
            if log is not None:
                log.append({"removed": True, "uid": removed_item.get("uid"), "name": removed_item["name"]})
            # Keep the same index: the next call shifted into position idx still needs testing.
        else:
            if log is not None:
                log.append(
                    {
                        "removed": False,
                        "uid": current[idx].get("uid"),
                        "name": current[idx]["name"],
                        "reason": trial.failure_reason or "replay_failed",
                    }
                )
            idx += 1
    cand_plain = [
        {"name": c["name"], "arguments": c["arguments"], "turn_index": c["turn_index"], "call_index": c["call_index"]}
        for c in current
    ]
    final_turns = calls_to_turns(original_turns, cand_plain)
    final_attempt = replay_turns(runner, final_turns, seeds)
    if not final_attempt.success:
        final_attempt = best_attempt
    stats = {
        "calls_before": before_calls,
        "calls_after": len(current),
        "removed_calls": removals,
        "remaining_calls": [{"name": c["name"], "arguments": c["arguments"]} for c in current],
    }
    return final_attempt, stats


# --------------------------------------------------------------------------- #
# Model-facing marker / target frame detection (RGB + metric depth grid only)
# --------------------------------------------------------------------------- #


def _depth_point_cloud(image_path: str, depth_data: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rgb = np.asarray(Image.open(image_path).convert("RGB"))
    H, W = rgb.shape[:2]
    grid = depth_data.get("depth_grid") or {}
    rows, cols = int(grid.get("rows") or 0), int(grid.get("cols") or 0)
    vals = grid.get("values") or []
    z = np.full((rows, cols), np.nan, dtype=float)
    for r, row in enumerate(vals):
        for c, v in enumerate(row):
            if v is not None:
                try:
                    z[r, c] = float(v)
                except Exception:
                    pass
    intr = depth_data.get("intrinsics") or {}
    pose = depth_data.get("camera_pose") or {}
    fx, fy = float(intr["fx"]), float(intr["fy"])
    cx, cy = float(intr["cx"]), float(intr["cy"])
    iw = float(intr.get("width") or W)
    ih = float(intr.get("height") or H)
    sx, sy = W / iw, H / ih
    us = (np.arange(cols) + 0.5) * W / cols
    vs = (np.arange(rows) + 0.5) * H / rows
    uu, vv = np.meshgrid(us, vs)
    zz = np.where(np.isfinite(z) & (z > 0.03) & (z < 3.5), z, np.nan)
    px = (uu - cx * sx) * zz / (fx * sx)
    py = (vv - cy * sy) * zz / (fy * sy)
    p_gl = np.stack([px, -py, -zz], axis=-1)
    R = quat_to_mat(pose.get("quaternion_wxyz") or [1, 0, 0, 0])
    P = p_gl @ R.T + np.asarray(pose.get("position_m") or [0, 0, 0], dtype=float)
    small = np.asarray(Image.fromarray(rgb).resize((cols, rows), Image.BOX), dtype=float)
    return P, small, np.isfinite(zz)


def _pixel_world_points(
    image_path: str, depth_data: dict[str, Any], ys: np.ndarray, xs: np.ndarray
) -> np.ndarray | None:
    """Deproject selected full-resolution pixels using the saved raw depth npy.

    Returns ``None`` when the raw depth file is unavailable or mismatched, so
    callers can fall back to the compact depth-grid cloud.
    """
    npy = depth_data.get("npy_path")
    if not npy:
        return None
    try:
        if not Path(str(npy)).is_file():
            return None
        z = np.load(str(npy)).astype(float)
    except Exception:
        return None
    try:
        W, H = Image.open(image_path).size
    except Exception:
        return None
    if z.ndim != 2 or z.shape[1] != W or z.shape[0] != H:
        # Attempt a nearest-neighbour resize when capture sizes differ.
        try:
            zimg = Image.fromarray(z.astype(np.float32), mode="F").resize((W, H), Image.NEAREST)
            z = np.asarray(zimg, dtype=float)
        except Exception:
            return None
    rr = np.asarray(ys, dtype=int)
    cc = np.asarray(xs, dtype=int)
    if rr.size == 0:
        return np.zeros((0, 3), dtype=float)
    zz = z[rr, cc].astype(float)
    intr = depth_data.get("intrinsics") or {}
    pose = depth_data.get("camera_pose") or {}
    fx = float(intr.get("fx") or 1.0)
    fy = float(intr.get("fy") or 1.0)
    cx = float(intr.get("cx") or W / 2.0)
    cy = float(intr.get("cy") or H / 2.0)
    iw = float(intr.get("width") or W)
    ih = float(intr.get("height") or H)
    sx, sy = W / iw, H / ih
    # intrinsic pixel coordinates scaled from capture resolution to image grid
    u = (cc + 0.5) / max(sx, 1e-9)
    v = (rr + 0.5) / max(sy, 1e-9)
    px = (u - cx) * zz / max(fx, 1e-9)
    py = (v - cy) * zz / max(fy, 1e-9)
    p_gl = np.stack([px, -py, -zz], axis=-1)
    R = quat_to_mat(pose.get("quaternion_wxyz") or [1, 0, 0, 0])
    P = p_gl @ R.T + np.asarray(pose.get("position_m") or [0, 0, 0], dtype=float)
    valid = np.isfinite(zz) & (zz > 0.03) & (zz < 3.5) & np.all(np.isfinite(P), axis=1)
    return P[valid]
