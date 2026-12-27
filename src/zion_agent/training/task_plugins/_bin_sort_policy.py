"""Sort two payloads into matching open bins using SAM 3.1 and metric depth."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, NamedTuple

from zion_agent.mathutil import approach_direction

if TYPE_CHECKING:
    from zion_agent.training.goals_v2 import GoalPolicy

# The nominal dimensions only reject detections of the wrong scale. No motion
# target uses a nominal object position, width, height, or floor offset.
_PAYLOADS = (("red cube", "red bin", 0.034, 0.034), ("blue cylinder", "blue bin", 0.036, 0.030))
_BIN_WIDTH_M = 0.116
_BIN_DEPTH_M = 0.068 - 0.007
_CARRY_CLEARANCE_M = 0.035  # Minimum height of the payload underside above either rim.
_RELEASE_CLEARANCE_M = 0.012  # A short drop avoids pushing on the bin floor.
_RELEASE_EXTRA_GAP_M = 0.012
_JAW_AND_WALL_MARGIN_M = 0.035  # Reserve for both fingers, walls and depth error.
_GRIP_FORCE_N = 2.0


class _Detection(NamedTuple):
    center_xy: tuple[float, float]
    extent_xy: tuple[float, float]
    top_z: float
    centroid_px: tuple[float, ...]
    bbox_px: tuple[float, ...]


class _Bin(NamedTuple):
    center_xy: tuple[float, float]
    floor_z: float
    rim_z: float
    max_release_gap: float


class _Payload(NamedTuple):
    center_xy: tuple[float, float]
    extent_xy: tuple[float, float]
    support_z: float
    height: float


def _vector(value: Any, length: int) -> tuple[float, ...] | None:
    if not isinstance(value, (list, tuple)) or len(value) != length:
        return None
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in value):
        return None
    return tuple(float(v) for v in value)


def _localize(d: GoalPolicy, camera: str, prompt: str, min_span: float, max_span: float) -> _Detection | None:
    phrase = {"blue cylinder": "blue circle", "red bin": "red open box"}.get(prompt, prompt)
    result = d.call(
        "localize_object",
        {"camera": camera, "prompts": [phrase], "auto_relax_threshold": False, "include_masks": False},
        text=f"Use SAM 3.1 and metric depth to locate the {prompt}.",
    )
    if not d.ok(result):
        return None
    matches: list[_Detection] = []
    for instance in (result.get("data") or {}).get("instances", []):
        spatial = instance.get("spatial") or {}
        if instance.get("label") != phrase or not spatial.get("valid") or spatial.get("estimated"):
            continue
        lo = _vector(spatial.get("bbox_3d_min_m"), 3)
        hi = _vector(spatial.get("bbox_3d_max_m"), 3)
        pixel = _vector(instance.get("centroid_px"), 2)
        box = _vector(instance.get("bbox_xyxy"), 4)
        if lo is None or hi is None or pixel is None or box is None or hi[2] < lo[2]:
            continue
        ex, ey = hi[0] - lo[0], hi[1] - lo[1]
        if min(ex, ey) >= min_span and max(ex, ey) <= max_span:
            matches.append(_Detection(((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2), (ex, ey), hi[2], pixel, box))
    # Size distinguishes a small payload from a bin even if SAM confuses shapes
    # of the same color. Do not guess between two plausible matches.
    return matches[0] if len(matches) == 1 else None


def _surface(d: GoalPolicy, camera: str, u: float, v: float, text: str) -> tuple[float, ...] | None:
    if u < 4 or v < 4:
        return None
    result = d.call("probe_geometry", {"camera": camera, "u": u, "v": v, "radius_px": 3}, text=text)
    data = result.get("data") or {}
    if (
        not d.ok(result)
        or not data.get("valid")
        or data.get("estimated")
        or data.get("surface_tilt_deg", 90.0) > 15.0
        or data.get("depth_std_m", 1.0) > 0.003
    ):
        return None
    return _vector(data.get("pixel_world_m"), 3)


def _observe_bin(d: GoalPolicy, camera: str, name: str) -> _Bin | None:
    seen = _localize(d, camera, name, 0.78 * _BIN_WIDTH_M, 0.192)
    if seen is None:
        return None
    u, v = seen.centroid_px
    floor = _surface(d, camera, u, v, f"Measure the depth of the open floor inside the {name}.")
    if floor is None or math.dist(floor[:2], seen.center_xy) > 0.025:
        return None
    if not 0.75 * _BIN_DEPTH_M <= seen.top_z - floor[2] <= 1.25 * _BIN_DEPTH_M:
        return None
    # Robot-base XY extents can overstate a rotated bin's narrow dimension.
    # Clamp that clearance budget to the nominal outside width before reserving
    # room for the fingers and walls.
    gap = min(min(seen.extent_xy), _BIN_WIDTH_M) - _JAW_AND_WALL_MARGIN_M
    return _Bin(seen.center_xy, floor[2], seen.top_z, gap)


def _observe_payload(d: GoalPolicy, camera: str, name: str, width_m: float, height_m: float) -> _Payload | None:
    seen = _localize(d, camera, name, 0.70 * width_m, 1.55 * width_m)
    if seen is None:
        return None
    u0, v0, u1, v1 = seen.bbox_px
    # An overhead mask may see only the top of the object. Measure the nearby
    # tabletop instead of treating the mask's bottom depth as its underside.
    border = max(5.0, 0.25 * min(u1 - u0, v1 - v0))
    u, v = seen.centroid_px
    for su, sv in ((u, v0 - border), (u, v1 + border), (u0 - border, v), (u1 + border, v)):
        support = _surface(d, camera, su, sv, f"Measure the tabletop immediately beside the {name}.")
        if support is not None:
            height = seen.top_z - support[2]
            if 0.72 * height_m <= height <= 1.28 * height_m:
                return _Payload(seen.center_xy, seen.extent_xy, support[2], height)
    return None


def _transfer(
    d: GoalPolicy, camera: str, name: str, payload: _Payload, bin_: _Bin, highest_rim: float, jaw: tuple[float, float]
) -> str:
    from zion_agent.training.goals_v2 import TOOL_CONTACT_OFFSET_X_M

    closed, travel = jaw
    px, py = payload.center_xy
    bx, by = bin_.center_xy
    radial_yaw = round(math.degrees(math.atan2(py, px)), 1)
    # Keep the jaws level and preserve the chosen orientation throughout the
    # carry so the payload stays upright. An unrotated cube gets a face grasp
    # first; the more radial yaw is a second reachability option.
    for yaw in dict.fromkeys((0.0, radial_yaw)):
        for pitch in (150.0, 135.0):
            orientation = {"approach_pitch_deg": pitch, "approach_yaw_deg": yaw}
            dx, dy, dz = (float(v) * TOOL_CONTACT_OFFSET_X_M for v in approach_direction(pitch, yaw))
            # Aim the pad centers in the upper part of the payload; the TCP is
            # beyond the pads down the approach axis, clear of the tabletop.
            tcp_above_bottom = 0.83 * payload.height + dz
            grasp = [px + dx, py + dy, payload.support_z + tcp_above_bottom]
            carry_z = highest_rim + _CARRY_CLEARANCE_M + tcp_above_bottom
            hover = [grasp[0], grasp[1], carry_z]
            bin_hover = [bx + dx, by + dy, carry_z]
            release = [bin_hover[0], bin_hover[1], bin_.floor_z + _RELEASE_CLEARANCE_M + tcp_above_bottom]
            selected, _ = d.choose_orientation(d.arm, hover, [orientation])
            if selected is None:
                continue
            # Screen the other endpoints for reachability before picking up the
            # payload. The guarded linear moves still check their own paths at
            # execution time, with the actual gripper opening and joint seed.
            seed = selected.get("joints")
            for waypoint in (grasp, bin_hover, release):
                endpoint, _ = d.choose_orientation(
                    d.arm, waypoint, [orientation], require_collision=False, seed_joints=seed
                )
                if endpoint is None:
                    break
                seed = endpoint.get("joints")
            else:
                break
        else:
            continue
        break
    else:
        return "sort_path_unreachable"

    ex, ey = payload.extent_xy
    angle = math.radians(yaw)
    width = abs(math.sin(angle)) * ex + abs(math.cos(angle)) * ey if name == "red cube" else (ex + ey) / 2
    if width + _RELEASE_EXTRA_GAP_M > bin_.max_release_gap or width + 0.024 > closed + travel:
        return "insufficient_jaw_clearance"
    open_pct = 100 * (width + 0.024 - closed) / travel
    opened = d.call(
        "set_gripper",
        {**d.arm_args(), "open_percent": open_pct, "duration_s": 0.4},
        text=f"Open the gripper wide enough to approach the measured {name} without brushing it.",
    )
    if not d.ok(opened):
        return "gripper_open_failed"
    above = d.move_pose(d.arm, hover, orientation, hover_joints=selected.get("joints"), duration_s=1.2)
    if not d.ok(above):
        return "pickup_hover_failed"
    if not d.ok(d.move_pose(d.arm, grasp, orientation, duration_s=1.0, linear=True, max_step_m=0.004)):
        return "pickup_descent_failed"
    result = d.call(
        "grasp_object",
        {**d.arm_args(), "target_force_n": _GRIP_FORCE_N, "expected_width_m": round(width, 4), "open_first": False},
        text=f"Grip the {name} with bounded force at the observed width.",
    )
    data = result.get("data") or {}
    actual_gap = data.get("final_width_m")
    if not d.ok(result) or data.get("state") != "force_reached":
        return "grasp_failed"
    if not isinstance(actual_gap, (int, float)) or not 0.70 * width <= actual_gap <= 1.30 * width:
        return "grasp_width_mismatch"
    result = d.call(
        "verify_grasp",
        {**d.arm_args(), "camera": camera, "object_prompt": name, "lift_m": 0.035, "lift_duration_s": 0.8},
        text=f"Lift the {name} a short distance and check that the grasp is holding before carrying it.",
    )
    data = result.get("data") or {}
    lift = data.get("lift") or {}
    visual = data.get("visual") or {}
    if not (d.ok(result) and data.get("confirmed") and lift.get("reached") and visual.get("visual_ok") is True):
        return "grasp_not_verified"

    release_gap = max(width, actual_gap) + _RELEASE_EXTRA_GAP_M
    if not closed < release_gap <= min(bin_.max_release_gap, closed + travel):
        return "insufficient_release_clearance"

    # Lift vertically, translate above both rims, then descend vertically over
    # the measured opening (never swing a suspended payload into a wall).
    if not d.move_linear_current(d.arm, hover, duration_s=0.9):
        return "carry_lift_failed"
    if not d.move_linear_current(d.arm, bin_hover, duration_s=1.5):
        return "carry_failed"
    if not d.move_linear_current(d.arm, release, max_step_m=0.004, duration_s=1.1):
        return "placement_descent_failed"
    opened = d.call(
        "set_gripper",
        {**d.arm_args(), "open_percent": 100 * (release_gap - closed) / travel, "duration_s": 0.6},
        text=f"Open only enough to release the {name} just above the bin floor without touching the walls.",
    )
    if not d.ok(opened):
        return "release_failed"
    if not d.move_linear_current(d.arm, bin_hover, duration_s=1.0):
        return "retract_failed"
    return ""


def POLICY(d: GoalPolicy) -> tuple[bool, str]:
    """Measure both bins, then grasp, transport and release each matching payload."""
    status = d.call("get_perception_status", text="Confirm that SAM 3.1 is the active perception provider.")
    if not d.ok(status) or not ((status.get("data") or {}).get("status") or {}).get("is_sam31"):
        return False, "sam31_required"
    caps = d.call("get_robot_capabilities", d.arm_args(), text="Read the measured jaw opening range.")
    ee = ((caps.get("data") or {}).get("capabilities") or {}).get("end_effector") or {}
    jaw = _vector([ee.get("jaw_gap_closed_m"), ee.get("jaw_gap_travel_m")], 2)
    if not d.ok(caps) or jaw is None or jaw[0] < 0 or jaw[1] <= 0:
        return False, "jaw_geometry_unavailable"
    camera = d.camera
    bins = {}
    for _, name, _, _ in _PAYLOADS:
        observed = _observe_bin(d, camera, name)
        if observed is None:
            return False, f"bin_not_measured:{name}"
        bins[name] = observed
    if math.dist(bins["red bin"].center_xy, bins["blue bin"].center_xy) < _BIN_WIDTH_M:
        return False, "bin_observations_overlap"
    highest_rim = max(bin_.rim_z for bin_ in bins.values())
    for name, target, width, height in _PAYLOADS:
        payload = _observe_payload(d, camera, name, width, height)
        if payload is None:
            return False, f"payload_not_measured:{name}"
        reason = _transfer(d, camera, name, payload, bins[target], highest_rim, (jaw[0], jaw[1]))
        if reason:
            return False, f"{reason}:{name}"
    return True, ""
