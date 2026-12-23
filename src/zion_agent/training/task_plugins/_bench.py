"""Shared parts of the contact bench tasks: look, approach, use one force skill, judge the result.

The policies read only tool results. The verifiers read the joint that each fixture moves on.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

from zion_agent.training.dataset_v2 import _extract_telemetry_values, _pixel_world_points, _trace_call_records

# Hue range in degrees of each fixture's paint.
HUES = {"red": (-15, 12), "orange": (13, 48), "green": (95, 165), "blue": (185, 230), "purple": (245, 295)}
FIXTURES = ("stop_button", "knob", "drawer", "cover", "plug")
# The fingertips point down and forward. This keeps the wrist inside its limits over the whole bench.
ORIENTATIONS = [{"approach_pitch_deg": p, "approach_yaw_deg": 0.0} for p in (135.0, 150.0, 125.0)]


def painted(rgb: np.ndarray, color: str) -> np.ndarray:
    """Return the pixels with a strong colour of the wanted hue."""
    c = rgb.astype(float) / 255.0
    top, low = c.max(axis=-1), c.min(axis=-1)
    span = np.maximum(top - low, 1e-6)
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    hue = np.where(top == r, (g - b) / span, np.where(top == g, 2.0 + (b - r) / span, 4.0 + (r - g) / span)) * 60.0
    hue = np.where(hue > 330.0, hue - 360.0, hue)
    lo, hi = HUES[color]
    return (hue >= lo) & (hue <= hi) & (span > 0.45 * top) & (top > 0.25)


def look(d: Any, color: str) -> dict[str, np.ndarray] | None:
    """Measure the painted part from the overhead camera: middle, lowest and highest point."""
    obs = d.observe("overhead")
    path, depth = obs.get("image_path"), obs.get("depth")
    if not path or not depth:
        return None
    ys, xs = np.nonzero(painted(np.asarray(Image.open(path).convert("RGB")), color))
    points = _pixel_world_points(path, depth, ys, xs)
    table_z = (obs.get("analysis") or {}).get("plane_z_m")
    if points is None or table_z is None:
        return None
    # The gripper above the bench and the wooden edge of the table have colours too.
    points = points[(points[:, 2] > table_z + 0.015) & (points[:, 2] < table_z + 0.08)]
    if len(points) < 8:
        return None
    top = float(np.percentile(points[:, 2], 90))
    upper = points[points[:, 2] > top - 0.006]
    low, high = np.percentile(upper, 3, axis=0), np.percentile(upper, 97, axis=0)
    return {"middle": np.array([*(0.5 * (low + high))[:2], top]), "size": high - low}


def approach(d: Any, point: np.ndarray, *, open_percent: float, above_m: float = 0.06) -> bool:
    """Go above ``point`` with the wanted opening, then straight down to it."""
    if not d.set_gripper(d.arm, open_percent):
        return False
    hover = [float(point[0]), float(point[1]), float(point[2]) + above_m]
    ok, _ = d.plan_move(d.arm, hover, ORIENTATIONS, duration_s=1.4, timeout_s=18.0)
    return ok and d.move_linear_current(d.arm, [float(v) for v in point], max_step_m=0.004, duration_s=0.9)


def grasp(d: Any, width_m: float, force_n: float) -> bool:
    """Close the fingers on a part of about ``width_m``."""
    result = d.call(
        "grasp_object",
        {**d.arm_args(), "target_force_n": force_n, "expected_width_m": round(float(width_m), 4), "timeout_s": 12.0},
        text="Close the fingers on the part with force feedback.",
    )
    return d.ok(result)


def leave(d: Any, *, up_m: float = 0.07) -> bool:
    """Open the fingers and go straight up."""
    if not d.set_gripper(d.arm, 40.0):
        return False
    return d.move_relative(d.arm, dz=up_m, duration_s=0.8)


def joint_value(app: Any, fixture: str) -> float:
    """Return how far a fixture has moved from its start, in metres or radians."""
    engine = app.engine
    return float(engine.data.qpos[engine.model.joint(f"{fixture}_joint").qposadr[0]])


def judge(app: Any, result: Any, fixture: str, low: float, high: float, *, tool: str) -> dict[str, Any]:
    """Accept when the fixture stands between ``low`` and ``high`` and the others were left alone."""
    value = joint_value(app, fixture)
    others = {f: joint_value(app, f) for f in FIXTURES if f != fixture}
    telemetry = _extract_telemetry_values(result)
    skills = [c for c in _trace_call_records(result) if c.get("name") == tool]
    worked = any(((c.get("result") or {}).get("data") or {}).get("ok") for c in skills)
    checks = [
        {"id": f"{fixture}_moved", "passed": low <= value <= high, "evidence": {"value": value, "range": [low, high]}},
        {"id": "other_fixtures_untouched", "passed": all(abs(v) < 0.002 for v in others.values()), "evidence": others},
        {"id": f"{tool}_reported_success", "passed": worked, "evidence": {"calls": len(skills)}},
        {
            "id": "nothing_overloaded",
            "passed": not telemetry["damage"] and not telemetry["overload"],
            "evidence": {"peak_force_n": telemetry["peak_force_n"]},
        },
    ]
    return {
        "ok": all(c["passed"] for c in checks),
        "checks": checks,
        "metrics": {"joint_value": round(value, 5), "peak_force_n": telemetry["peak_force_n"]},
    }


def policy_stop_button(d: Any) -> tuple[bool, str]:
    seen = look(d, "red")
    if seen is None:
        return False, "button_not_seen"
    if not approach(d, seen["middle"] + [0, 0, 0.012], open_percent=0.0):
        return False, "approach_failed"
    pressed = d.call(
        "press_part",
        {**d.arm_args(), "direction": [0.0, 0.0, -1.0], "force_n": 8.0, "max_distance_m": 0.03},
        text="Press the button down until it stops.",
    )
    if not d.ok(pressed):
        return False, "press_failed"
    return d.move_relative(d.arm, dz=0.07, duration_s=0.8), "retreat_failed"


def policy_knob(d: Any) -> tuple[bool, str]:
    seen = look(d, "purple")
    if seen is None:
        return False, "knob_not_seen"
    if not approach(d, seen["middle"] - [0, 0, 0.012], open_percent=30.0):
        return False, "approach_failed"
    if not grasp(d, seen["size"][1], 14.0):
        return False, "grasp_failed"
    turned = d.call(
        "turn_part",
        {
            **d.arm_args(),
            "axis": [0.0, 0.0, 1.0],
            "angle_deg": float(d.task["turn_deg"]),
            "point": [round(float(v), 4) for v in seen["middle"]],
        },
        text="Turn the knob about its own upright axis.",
    )
    if not d.ok(turned):
        return False, "turn_failed"
    # The turned wrist is near its limits, so the arm cannot go up as far as usual.
    return leave(d, up_m=0.04), "retreat_failed"


def policy_drawer(d: Any) -> tuple[bool, str]:
    seen = look(d, "green")
    if seen is None:
        return False, "handle_not_seen"
    if not approach(d, seen["middle"] - [0.002, 0, 0.012], open_percent=30.0):
        return False, "approach_failed"
    if not grasp(d, seen["size"][1], 12.0):
        return False, "grasp_failed"
    pulled = d.call(
        "pull_part",
        {**d.arm_args(), "direction": [-1.0, 0.0, 0.0], "distance_m": float(d.task["open_m"]), "force_n": 8.0},
        text="Pull the handle straight out of the cabinet.",
    )
    if not d.ok(pulled):
        return False, "pull_failed"
    return leave(d), "retreat_failed"


def policy_cover(d: Any) -> tuple[bool, str]:
    seen = look(d, "blue")
    if seen is None:
        return False, "cover_not_seen"
    if not approach(d, seen["middle"] + [0, 0, 0.012], open_percent=0.0):
        return False, "approach_failed"
    slid = d.call(
        "slide_contact",
        {
            **d.arm_args(),
            "move": [0.0, float(d.task["slide_m"]), 0.0],
            "normal": [0.0, 0.0, -1.0],
            "press_n": 5.0,
        },
        text="Press on the cover and slide it to the left.",
    )
    if not d.ok(slid):
        return False, "slide_failed"
    return d.move_relative(d.arm, dz=0.07, duration_s=0.8), "retreat_failed"


def policy_plug(d: Any) -> tuple[bool, str]:
    seen = look(d, "orange")
    if seen is None:
        return False, "plug_not_seen"
    if not approach(d, seen["middle"] - [0, 0, 0.012], open_percent=30.0):
        return False, "approach_failed"
    if not grasp(d, seen["size"][1], 16.0):
        return False, "grasp_failed"
    seated = d.call(
        "plug_in",
        {**d.arm_args(), "direction": [0.0, 0.0, -1.0], "distance_m": float(d.task["seat_m"]), "push_n": 7.0},
        text="Push the plug the rest of the way into its socket.",
    )
    if not d.ok(seated):
        return False, "plug_in_failed"
    held = d.call(
        "pull_test",
        {**d.arm_args(), "direction": [0.0, 0.0, 1.0], "force_n": 2.0},
        text="Tug lightly on the plug to check that the socket holds it.",
    )
    if not d.ok(held):
        return False, "plug_is_loose"
    return leave(d), "retreat_failed"
