"""Pick the orange cylinder out of the narrow channel and hold it above the flanks."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from zion_agent.mathutil import approach_direction

if TYPE_CHECKING:
    from zion_agent.training.goals_v2 import GoalPolicy


# Deliberately use fingertip surfaces, not the carriage or mechanical stops.
_PAD_GEOMS = tuple(
    frozenset(f"gripper_{side}_{segment}_collision" for segment in ("front", "mid", "rear"))
    for side in ("left", "right")
)


def _vector(value: Any, length: int) -> np.ndarray | None:
    if value is None:
        return None
    try:
        vec = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    return vec if vec.shape == (length,) and np.all(np.isfinite(vec)) else None


def POLICY(d: GoalPolicy) -> tuple[bool, str]:
    """Use SAM and depth to select a narrow approach, then lift and stop with the grip closed."""
    from zion_agent.training.goals_v2 import TOOL_CONTACT_OFFSET_X_M

    status = d.call("get_perception_status", text="Check that the camera is using SAM 3.1.")
    if not d.ok(status) or not ((status.get("data") or {}).get("status") or {}).get("is_sam31"):
        return False, "sam31_required"
    prompt = d.task["target_prompt"]
    obs = d.call(
        "localize_object",
        {"camera": d.camera, "prompts": [prompt], "include_masks": False, "auto_relax_threshold": False},
        text="Measure the orange part in the opening from an overhead SAM 3.1 mask and metric depth.",
    )
    if not d.ok(obs):
        return False, "target_not_measured"
    matches = []
    for instance in (obs.get("data") or {}).get("instances", []):
        spatial = instance.get("spatial") or {}
        if instance.get("label") != prompt or not spatial.get("valid") or spatial.get("estimated"):
            continue
        lo = _vector(spatial.get("bbox_3d_min_m"), 3)
        hi = _vector(spatial.get("bbox_3d_max_m"), 3)
        if lo is None or hi is None or hi[2] < lo[2]:
            continue
        span = hi[:2] - lo[:2]
        if np.all((0.024 <= span) & (span <= 0.058)):
            matches.append((lo, hi))
    if len(matches) != 1:
        return False, "target_not_unambiguously_measured"
    lo, hi = matches[0]
    center = (lo + hi) / 2
    # Y is across the flanks; use that view of the width rather than the
    # foreshortened span along the inclined overhead camera's direction.
    width = float(hi[1] - lo[1])
    gap = width + 0.005
    caps = d.call("get_robot_capabilities", d.arm_args(), text="Read the clear jaw opening range.")
    eff = ((caps.get("data") or {}).get("capabilities") or {}).get("end_effector") or {}
    jaw = _vector([eff.get("jaw_gap_closed_m"), eff.get("jaw_gap_travel_m")], 2)
    if not d.ok(caps) or jaw is None or jaw[1] <= 0:
        return False, "jaw_geometry_unavailable"
    # The opening budget reserves clearance for both fingers, not just the
    # internal gap. Do not open fully in the slot.
    if not jaw[0] < gap <= min(jaw.sum(), float(d.task.get("max_approach_gap_m", 0.048))):
        return False, "insufficient_jaw_clearance"
    open_pct = 100 * (gap - jaw[0]) / jaw[1]

    # A steep approach keeps the wide part of the gripper above the flanks.
    pitch = float(d.task.get("clearance_approach_pitch_deg", 160.0))
    orientation = {"approach_pitch_deg": pitch, "approach_yaw_deg": 0.0}
    offset = TOOL_CONTACT_OFFSET_X_M * approach_direction(pitch, 0.0)
    pad_center = np.array([center[0], center[1], hi[2] - 0.008])
    grasp = (pad_center + offset).tolist()
    hover = [grasp[0], grasp[1], grasp[2] + 0.074]
    retreat = [hover[0] - 0.015, hover[1], hover[2]]
    selected, _ = d.choose_orientation(d.arm, hover, [orientation])
    if selected is None:
        return False, "hover_unreachable"
    for endpoint in (grasp, retreat):
        reach, _ = d.choose_orientation(
            d.arm, endpoint, [orientation], require_collision=False, seed_joints=selected.get("joints")
        )
        if reach is None:
            return False, "pickup_path_unreachable"
    if not d.ok(d.move_pose(d.arm, hover, orientation, hover_joints=selected.get("joints"), duration_s=1.2)):
        return False, "hover_failed"
    if not d.set_gripper(d.arm, float(open_pct)):
        return False, "gripper_open_failed"
    if not d.ok(d.move_pose(d.arm, grasp, orientation, duration_s=1.0, linear=True, max_step_m=0.003)):
        return False, "descent_failed"
    gripped = d.call(
        "grasp_object",
        {
            **d.arm_args(),
            "target_force_n": float(d.task["force_n"]),
            "expected_width_m": round(width, 4),
            "open_first": False,
        },
        text="Close on the measured part with bounded force without opening wider in the slot.",
    )
    grip = gripped.get("data") or {}
    held_width = grip.get("final_width_m")
    if not (
        d.ok(gripped)
        and grip.get("state") == "force_reached"
        and isinstance(held_width, (int, float))
        and 0.75 * width <= held_width <= 1.18 * width
    ):
        return False, "grasp_failed"
    if not d.move_linear_current(d.arm, hover, max_step_m=0.003, duration_s=1.3):
        return False, "lift_failed"
    if not d.move_linear_current(d.arm, retreat, max_step_m=0.004, duration_s=0.7):
        return False, "retreat_failed"
    settled = d.call("wait", {"seconds": 0.2}, text="Hold the part still above the flanks without reopening.")
    if not d.ok(settled):
        return False, "hold_failed"
    measured = d.call("verify_grasp", {**d.arm_args(), "lift_m": 0.0}, text="Check the grip force after holding still.")
    return (
        (True, "")
        if d.ok(measured) and (measured.get("data") or {}).get("confirmed")
        else (False, "hold_not_confirmed")
    )


def _z_extent(axis_z: float, size: np.ndarray) -> float:
    """Vertical support function for a finite cylinder, including tilt."""
    radius, half_length = size[:2]
    return float(half_length * abs(axis_z) + radius * math.sqrt(max(0.0, 1 - axis_z**2)))


def _loaded_pads(model: Any, data: Any, payload: int) -> tuple[list[float], float, bool]:
    import mujoco

    loads = [0.0, 0.0]
    upward_force = 0.0
    other_contact = False
    force = np.zeros(6)
    for i in range(data.ncon):
        contact = data.contact[i]
        if contact.efc_address < 0 or payload not in (contact.geom1, contact.geom2):
            continue
        mujoco.mj_contactForce(model, data, i, force)
        if force[0] <= 0:
            continue
        payload_second = contact.geom2 == payload
        other = contact.geom1 if payload_second else contact.geom2
        name = model.geom(other).name
        for side, pads in enumerate(_PAD_GEOMS):
            if name in pads:
                loads[side] += float(force[0])
                upward_force += float(force[:3] @ contact.frame.reshape(3, 3)[:, 2]) * (1 if payload_second else -1)
                break
        else:
            other_contact = True
    return loads, upward_force, other_contact


def _target_attached(model: Any, data: Any, body: int) -> bool:
    import mujoco

    attachment_types = (int(mujoco.mjtEq.mjEQ_CONNECT), int(mujoco.mjtEq.mjEQ_WELD))
    for i in range(model.neq):
        if not data.eq_active[i] or model.eq_type[i] not in attachment_types:
            continue
        endpoints = (int(model.eq_obj1id[i]), int(model.eq_obj2id[i]))
        if model.eq_objtype[i] == mujoco.mjtObj.mjOBJ_SITE:
            endpoints = tuple(int(model.site_bodyid[j]) for j in endpoints if j >= 0)
        if body in endpoints:
            return True
    return False


def VERIFIER(app: Any, task: dict[str, Any], result: Any, init_pose: dict[str, Any] | None) -> dict[str, Any]:
    """Check the full cylinder is clear, weight is on both pads alone, and it is not in flight."""
    import mujoco

    model, data = app.engine.model, app.engine.data
    body = model.body(task["target_body"]).id
    target = model.geom("scene_geom_05").id
    if model.geom_bodyid[target] != body or model.geom_type[target] != mujoco.mjtGeom.mjGEOM_CYLINDER:
        raise ValueError("the clearance target must be the scene's cylindrical collider")
    # The task has fixed, world-aligned boxes forming the pedestal and flanks.
    pedestal = model.geom("scene_geom_02").id
    support_z = data.geom_xpos[pedestal, 2] + model.geom_size[pedestal, 2]
    flanks = [model.geom(name).id for name in ("scene_geom_03", "scene_geom_04")]
    rim_z = float(max(data.geom_xpos[flanks, 2] + model.geom_size[flanks, 2]))
    size = model.geom_size[target]
    start = _vector((init_pose or {}).get("position_m"), 3)
    quat = _vector((init_pose or {}).get("quaternion_wxyz"), 4)
    started = False
    if start is not None and quat is not None and abs(np.linalg.norm(quat) - 1.0) <= 0.001:
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, quat)
        start_bottom = start[2] - _z_extent(rot[8], size)
        started = bool(
            np.linalg.norm(start[:2] - data.geom_xpos[pedestal, :2])
            <= float(task.get("start_center_tolerance_m", 0.008))
            and abs(start_bottom - support_z) <= float(task.get("start_support_tolerance_m", 0.003))
            and rot[8] >= 0.98
        )

    bottom_z = float(data.geom_xpos[target, 2] - _z_extent(data.geom_xmat[target, 8], size))
    loads, upward_force, other_contact = _loaded_pads(model, data, target)
    weight = float(-model.opt.gravity[2] * model.body_mass[body])
    velocity = np.zeros(6)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 0)
    linear, angular = float(np.linalg.norm(velocity[3:])), float(np.linalg.norm(velocity[:3]))
    min_pad_load = float(task.get("min_pad_load_n", 0.08))
    checks = [
        {"id": "started_on_pedestal", "passed": started},
        {"id": "fully_clear_of_flanks", "passed": bottom_z - rim_z >= float(task.get("min_flank_clearance_m", 0.003))},
        {"id": "held_by_both_pads", "passed": min(loads) >= min_pad_load},
        {
            "id": "weight_supported_by_pads",
            "passed": weight > 0 and upward_force >= 0.65 * weight and not other_contact,
        },
        {
            "id": "held_still",
            "passed": linear <= float(task.get("max_hold_speed_m_s", 0.025))
            and angular <= float(task.get("max_hold_spin_rad_s", 0.35)),
        },
        {"id": "target_not_attached", "passed": not _target_attached(model, data, body)},
    ]
    return {
        "ok": all(check["passed"] for check in checks),
        "checks": checks,
        "metrics": {
            "target_bottom_z_m": bottom_z,
            "flank_top_z_m": rim_z,
            "left_pad_load_n": loads[0],
            "right_pad_load_n": loads[1],
            "pad_upward_force_n": upward_force,
            "target_speed_m_s": linear,
            "target_spin_rad_s": angular,
        },
    }
