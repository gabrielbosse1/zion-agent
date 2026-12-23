"""Deterministic demonstration VLA backend (scripted pick-and-place; NOT SmolVLA).

Purpose: exercise the full VLA delegation lifecycle in Stage 1 (start →
progress → finish → "ready for verification") without any model weights.  The
controller only uses the same observations as every other component:

1. renders the overhead RGB-D camera,
2. asks the active segmentation provider for the object and destination,
3. computes 3-D positions from depth + camera intrinsics/extrinsics,
4. plans top-down grasps/placements with inverse kinematics and joint moves.

It understands only simple instructions of the form
``pick up <object> and place it in|on|into|to <target>``.  It is explicitly
labelled as a scripted demonstration, never as SmolVLA, and it does **not**
claim task success — the execution finishes with ``needs_verification=True``.
"""

from __future__ import annotations

import re
from typing import Any, Callable

import numpy as np

from .base import VLABackend, VLAError, VLAExecution, VLAHooks, VLARequest, VLAStatus

DEMO_MODEL_ID = "scripted pick-and-place demonstration (NOT SmolVLA)"
DEMO_WARNING = (
    "This execution used the deterministic demonstration backend (perception + IK), NOT SmolVLA. "
    "Use vla.backend='remote' or 'local' with a SmolVLA checkpoint for learned manipulation."
)


# TCP orientations tried for a "downward" grasp.  Rotating the TCP by angle t
# about world Y maps the gripper approach axis (+X in the TCP frame) to
# (cos t, 0, -sin t): t = 90 deg is exactly vertical, smaller angles tilt the
# approach towards +X.  With the B601-RS wrist limit (wrist_flex +-90 deg) a
# perfectly vertical pose is only reachable in a small region, so the
# controller tries slightly tilted grasps first and falls back to free
# (position-only) orientation as a last resort.
def _tilt_quat(deg: float) -> list[float]:
    """Quaternion for a rotation of ``deg`` degrees about the world Y axis."""
    import math

    half = math.radians(deg) / 2.0
    return [math.cos(half), 0.0, math.sin(half), 0.0]


TOP_DOWN_QUAT = _tilt_quat(90.0)
ORIENTATION_CANDIDATES: list[list[float] | None] = [
    _tilt_quat(72.0),
    _tilt_quat(64.0),
    _tilt_quat(80.0),
    _tilt_quat(56.0),
    _tilt_quat(88.0),
    None,
]

_PICK_PLACE_RE = re.compile(
    r"^\s*(?:please\s+)?pick(?:\s+up)?\s+(?:the\s+)?(?P<obj>.+?)\s+and\s+"
    r"(?:place|put|drop|move|set)(?:\s+it)?\s+(?:down\s+)?(?:in|into|inside|on|onto|to|at)\s+(?:the\s+)?(?P<dst>.+?)\s*[.!]?\s*$",
    re.IGNORECASE,
)


def parse_pick_place_task(task: str) -> tuple[str, str] | None:
    """Extract ``(object_prompt, destination_prompt)`` from a simple instruction.

    Returns ``None`` when the instruction does not match the supported form.
    """
    m = _PICK_PLACE_RE.match(task or "")
    if not m:
        return None
    obj = m.group("obj").strip(" .!").strip()
    dst = m.group("dst").strip(" .!").strip()
    if not obj or not dst:
        return None
    return obj, dst


class DemonstrationVLABackend(VLABackend):
    """Scripted perception-driven pick-and-place demonstration controller.

    Args:
        context_provider: Callable returning a dict with the current
            ``robot``, ``cameras`` and ``perception`` objects (or ``None`` when
            unavailable).  The provider is called at execution time so backend
            switches in the UI are respected.
    """

    name = "demonstration"
    kind = "demonstration"
    is_smolvla = False
    model_id = DEMO_MODEL_ID

    def __init__(self, context_provider: Callable[[], dict[str, Any]]):
        self._ctx = context_provider
        self._last_info: dict[str, Any] = {}

    def status(self) -> VLAStatus:
        ctx = self._ctx() or {}
        robot = ctx.get("robot")
        cameras = ctx.get("cameras")
        perception = ctx.get("perception")
        reasons = []
        if robot is None or not getattr(robot, "is_connected", False):
            reasons.append("no connected robot")
        elif not getattr(robot, "get_info", lambda: {})().get("supports_cartesian", False):
            reasons.append("active robot does not support Cartesian IK moves")
        if cameras is None:
            reasons.append("camera manager unavailable")
        elif perception is not None:
            pst = perception.status()
            if not pst.get("available"):
                reasons.append(f"segmentation provider unavailable ({pst.get('reason', '')[:120]})")
        return VLAStatus(
            backend=self.name,
            kind=self.kind,
            is_smolvla=False,
            available=not reasons,
            loaded=True,
            reason="; ".join(reasons)
            if reasons
            else (
                "Deterministic scripted demonstration (perception + IK), NOT SmolVLA. "
                "Handles 'pick up <object> and place it in/on <target>'."
            ),
            model_id=DEMO_MODEL_ID,
            details={"supported_instruction": "pick up <object> and place it in|on|into <target>"},
        )

    # -- helpers ------------------------------------------------------------ #

    def _move(self, robot: Any, position: list[float], duration_s: float, hooks: VLAHooks, label: str) -> None:
        """Move to a pose, trying downward orientations until IK succeeds.

        An ``ik_unreachable`` failure does not move the robot, so trying the
        next candidate orientation is safe.  Other failures abort immediately.
        """
        target = [round(float(v), 4) for v in position]
        last_error = None
        preferred = getattr(self, "_preferred_orientation", 0)
        order = [preferred] + [i for i in range(len(ORIENTATION_CANDIDATES)) if i != preferred]
        for idx in order:
            quat = ORIENTATION_CANDIDATES[idx]
            hooks.check()
            res = robot.move_cartesian(
                [float(v) for v in position],
                quat,
                duration_s=duration_s,
                timeout_s=min(12.0, max(2.0, hooks.remaining_s())),
            )
            if res.ok:
                self._preferred_orientation = idx
                hooks.log(
                    "move_to_pose",
                    "ok" if res.reached else "partial",
                    target=target,
                    orientation_index=idx,
                    tilted=quat is not None,
                    reached=res.reached,
                    message=res.message[:160],
                )
                return
            err = res.error or {}
            last_error = res.message
            code = err.get("code", "execution_failed")
            if code != "ik_unreachable":
                hooks.log("move_to_pose", "failed", target=target, code=code, message=res.message[:160])
                raise VLAError(code, f"{label} failed: {res.message}")
            hooks.log("move_to_pose_attempt", "ik_unreachable", target=target, orientation_index=idx, quaternion=quat)
        raise VLAError("ik_unreachable", f"{label} failed: no candidate orientation reached {target} ({last_error}).")

    def _gripper(self, robot: Any, percent: float, hooks: VLAHooks, label: str) -> None:
        hooks.check()
        res = robot.set_gripper(percent, timeout_s=min(6.0, max(1.0, hooks.remaining_s())))
        hooks.log(f"gripper_{label}", "ok" if res.ok else "failed", open_percent=percent, message=res.message[:160])
        if not res.ok:
            raise VLAError("execution_failed", f"Gripper {label} failed: {res.message}")

    def run(self, execution: VLAExecution, request: VLARequest, hooks: VLAHooks) -> dict[str, Any]:
        ctx = self._ctx() or {}
        robot = ctx.get("robot")
        cameras = ctx.get("cameras")
        perception = ctx.get("perception")
        if robot is None or not getattr(robot, "is_connected", False):
            raise VLAError("unavailable", "No connected robot for the demonstration backend.")
        if cameras is None or perception is None:
            raise VLAError("unavailable", "Cameras and perception are required for the demonstration backend.")
        parsed = parse_pick_place_task(request.task)
        if parsed is None:
            raise VLAError(
                "unsupported",
                "The demonstration backend only understands 'pick up <object> and place it in|on|into <target>'. "
                f"Got: {request.task!r}",
            )
        obj_prompt, dst_prompt = parsed
        camera = (request.cameras or ["overhead"])[0]
        hooks.progress(0.02, "Capturing observation")
        # --- 1. Observe & perceive ---------------------------------------- #
        pst = perception.status()
        if not pst.get("available"):
            raise VLAError("unavailable", f"Segmentation provider unavailable: {pst.get('reason')}")
        frame = cameras.capture(camera, rgb=True, depth=False, emit_event=False)
        try:
            if frame.rgb is None:
                raise VLAError("execution_failed", "No RGB frame from camera.")
            from ..perception.spatial import compute_spatial

            depth_frame = cameras.capture(camera, rgb=False, depth=True, emit_event=False)
            try:
                rgb = frame.rgb
                depth = depth_frame.depth
                intrinsics = frame.intrinsics
                pose = frame.camera_pose
                if depth is None or intrinsics is None:
                    raise VLAError("execution_failed", "Depth/intrinsics unavailable; cannot localise objects.")
                # Segment both prompts in one call sequence (fallback ignores text but returns regions).
                resp_obj = perception.segment_rgb(rgb, [obj_prompt])
                compute_spatial(resp_obj.instances, depth, intrinsics, pose)
                resp_dst = perception.segment_rgb(rgb, [dst_prompt])
                compute_spatial(resp_dst.instances, depth, intrinsics, pose)
            finally:
                depth_frame.release()
        finally:
            frame.release()
        if not resp_obj.instances or all(not (i.spatial or {}).get("valid") for i in resp_obj.instances):
            raise VLAError(
                "execution_failed",
                f"Could not localise the object {obj_prompt!r} (provider {resp_obj.provider}: "
                f"{resp_obj.instance_count} instances, no valid spatial info).",
            )
        if not resp_dst.instances or all(not (i.spatial or {}).get("valid") for i in resp_dst.instances):
            raise VLAError(
                "execution_failed",
                f"Could not localise the destination {dst_prompt!r} (provider {resp_dst.provider}: "
                f"{resp_dst.instance_count} instances, no valid spatial info).",
            )
        obj = max(resp_obj.instances, key=lambda i: i.score)
        dst = max(resp_dst.instances, key=lambda i: i.score)
        obj_w = np.asarray(obj.spatial["centroid_world_m"], dtype=float)
        dst_w = np.asarray(dst.spatial["centroid_world_m"], dtype=float)
        obj_ext = obj.spatial.get("extent_m") or [0.04, 0.04, 0.04]
        hooks.log(
            "perceive",
            "ok",
            object=obj_prompt,
            object_score=round(obj.score, 3),
            object_world_m=[round(float(v), 4) for v in obj_w],
            destination=dst_prompt,
            destination_score=round(dst.score, 3),
            destination_world_m=[round(float(v), 4) for v in dst_w],
            provider=resp_obj.provider,
            model_id=resp_obj.model_id,
        )
        hooks.progress(0.2, "Objects localised; starting motion")

        # --- 2. Motion plan ------------------------------------------------- #
        # The overhead depth map only sees the TOP surface of an object.  To
        # grasp around its middle, aim the TCP (finger-pad height) slightly
        # below the visible surface, but never below a table safety height.
        hover = 0.10
        table_safe_z = 0.118
        top_z = float(obj_w[2])
        grasp_z = max(table_safe_z, top_z - 0.022)
        above_obj = [float(obj_w[0]), float(obj_w[1]), grasp_z + hover]
        place_z = max(float(dst_w[2]) + 0.030, 0.158)
        above_dst = [float(dst_w[0]), float(dst_w[1]), place_z + hover]
        place_pos = [float(dst_w[0]), float(dst_w[1]), place_z]
        lift_pos = [float(obj_w[0]), float(obj_w[1]), grasp_z + hover]

        self._gripper(robot, 100.0, hooks, "open")
        hooks.progress(0.3, "Moving above object")
        self._move(robot, above_obj, 0.9, hooks, "approach above object")
        hooks.progress(0.45, "Descending to grasp")
        self._move(robot, [float(obj_w[0]), float(obj_w[1]), grasp_z], 0.6, hooks, "descend to grasp")
        self._gripper(robot, 0.0, hooks, "close")
        hooks.progress(0.6, "Lifting object")
        self._move(robot, lift_pos, 0.6, hooks, "lift")
        hooks.progress(0.72, "Transporting above destination")
        self._move(robot, above_dst, 0.9, hooks, "transport above destination")
        self._move(robot, place_pos, 0.6, hooks, "descend to place")
        self._gripper(robot, 100.0, hooks, "release")
        hooks.progress(0.9, "Retreating")
        self._move(robot, above_dst, 0.6, hooks, "retreat")
        hooks.progress(1.0, "Execution finished; verification required")
        return {
            "state": "succeeded",
            "message": (
                "Demonstration pick-and-place execution finished. NOT verified: inspect the scene "
                f"to confirm the {obj_prompt!r} is at/in {dst_prompt!r} before treating the task as done."
            ),
            "result": {
                "object_prompt": obj_prompt,
                "destination_prompt": dst_prompt,
                "object_world_m": [round(float(v), 4) for v in obj_w],
                "destination_world_m": [round(float(v), 4) for v in dst_w],
                "place_position_m": [round(float(v), 4) for v in place_pos],
                "grasp_position_m": [round(float(obj_w[0]), 4), round(float(obj_w[1]), 4), round(grasp_z, 4)],
                "object_extent_m": [round(float(v), 4) for v in obj_ext],
                "segmentation_provider": resp_obj.provider,
                "segmentation_model_id": resp_obj.model_id,
                "camera": camera,
            },
            "warnings": [DEMO_WARNING],
        }
