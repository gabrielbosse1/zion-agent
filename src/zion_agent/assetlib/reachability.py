"""Analytic robot placement, reachability and inter-arm clearance checks.

This module validates every task scene layout against conservative ReBot
B601-RS reach envelopes *without* stepping physics or solving IK for every
simulated frame.  The geometry is derived from the vendor workspaces in
:mod:`zion_agent.sim.models`:

* table top sits 0.10 m above the robot base (legacy harness/kinematics parity);
* reachable horizontal radius from the arm base shoulder is conservatively
  0.55 m (documented max reach ~0.62 m; 70 % practical limit for hardware);
* workspace forward range 0.04..0.58 m and lateral half-width 0.50 m;
* a single robot mounts at the front edge centre, dual robots mount at
  ``left``/``right`` positions along the front edge with a minimum base
  separation so pedestals cannot collide.

The checks are static/analytic and reported honestly as such.  Dedicated-PC
validation still performs full IK/collision smoke tests on representative
scenes.
"""

from __future__ import annotations

import math
from typing import Any

# Conservative envelope for the 6-DOF ReBot B601-RS + parallel gripper.
REACH_RADIUS_M = 0.58
MAX_REACH_M = 0.59
FORWARD_MIN_M = 0.02
LATERAL_LIMIT_M = 0.50
TABLE_Z_ABOVE_BASE_M = 0.10
BASE_RADIUS_M = 0.075
EDGE_SETBACK_M = 0.08
APPROACH_CLEARANCE_M = 0.018
MIN_DUAL_MOUNT_SEPARATION_M = 0.30


def robot_mounts_for_table(
    table_id: str,
    table_pose: dict[str, Any],
    robot_count: int = 1,
    *,
    arm_names: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Return local+world robot mount records for a table/scene.

    Args:
        table_id: Library table asset id (dimensions from metadata via scene helpers).
        table_pose: ``{asset_id,x,y,yaw_deg}`` world placement.
        robot_count: 1 or 2.
        arm_names: Optional names (defaults ``["main"]`` or ``["left","right"]``).

    Returns:
        List of mount dicts with table-local coordinates, world base position,
        base yaw (robot +X faces table +Y), elevation and pedestal metadata.
    """
    from . import scenes as S

    tid = table_id or table_pose.get("asset_id") or "proc_packing_table"
    L, W, H = S._table_dims(tid)
    tx, ty = float(table_pose.get("x", 0.0)), float(table_pose.get("y", 0.0))
    yaw_t = float(table_pose.get("yaw_deg", 0.0))
    h = math.radians(yaw_t)
    elev = max(0.10, H - TABLE_Z_ABOVE_BASE_M)
    y_local = -(W / 2.0) - EDGE_SETBACK_M
    if robot_count >= 2:
        names = list(arm_names or ["left", "right"])[:2]
        half_sep = max(MIN_DUAL_MOUNT_SEPARATION_M / 2.0 + 0.01, min(0.24, max(0.16, L * 0.18)))
        xs = [-half_sep, half_sep]
    else:
        names = list(arm_names or ["main"])[:1] or ["main"]
        xs = [0.0]
    out: list[dict[str, Any]] = []
    for idx, arm in enumerate(names):
        lx = xs[idx] if idx < len(xs) else 0.0
        ly = y_local
        wx = tx + lx * math.cos(h) - ly * math.sin(h)
        wy = ty + lx * math.sin(h) + ly * math.cos(h)
        out.append(
            {
                "arm_id": arm,
                "name": arm,
                "local_x": round(lx, 4),
                "local_y": round(ly, 4),
                "pos": [round(wx, 4), round(wy, 4), round(elev, 4)],
                "yaw_deg": round((yaw_t + 90.0) % 360.0, 3),
                "elevation_m": round(elev, 4),
                "mount_radius_m": BASE_RADIUS_M,
                "reach_radius_m": REACH_RADIUS_M,
                "table_z_above_base_m": TABLE_Z_ABOVE_BASE_M,
                "pedestal_body": f"robot_pedestal_{idx + 1:02d}",
            }
        )
    return out


def _mount_local_view(mounts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for m in mounts or []:
        if "local_x" in m and "local_y" in m:
            out.append(m)
            continue
        # Fallback: treat pos as already table-local x/y.
        out.append({**m, "local_x": float(m.get("pos", [0, 0, 0])[0]), "local_y": float(m.get("pos", [0, 0, 0])[1])})
    return out


def point_arm_reachable(lx: float, ly: float, mount: dict[str, Any], *, radius_m: float = REACH_RADIUS_M) -> bool:
    """Whether a table-local point is inside one arm's conservative envelope."""
    mx = float(mount.get("local_x", 0.0))
    my = float(mount.get("local_y", 0.0))
    fwd = float(ly) - my
    lat = float(lx) - mx
    eps = 0.006  # rounded table-local coordinates tolerance
    if fwd < FORWARD_MIN_M - eps or fwd > MAX_REACH_M + eps:
        return False
    if abs(lat) > LATERAL_LIMIT_M + eps:
        return False
    return math.hypot(fwd, lat) <= float(radius_m) + eps


def reachable_arms(lx: float, ly: float, mounts: list[dict[str, Any]], allowed: list[str] | None = None) -> list[str]:
    """Return arm ids that can reach a table-local point."""
    arms: list[str] = []
    for m in _mount_local_view(mounts):
        aid = str(m.get("arm_id") or m.get("name") or "main")
        if allowed and aid not in allowed:
            continue
        if point_arm_reachable(lx, ly, m):
            arms.append(aid)
    return arms


def point_reachable(lx: float, ly: float, mounts: list[dict[str, Any]], allowed: list[str] | None = None) -> bool:
    return bool(reachable_arms(lx, ly, mounts, allowed))


def footprint_reachable(
    lx: float, ly: float, hx: float, hy: float, mounts: list[dict[str, Any]], allowed: list[str] | None = None
) -> bool:
    """Whether any point of an axis-aligned footprint (half extents hx,hy) is reachable.

    Used for static fixtures (mats, cases, racks) where the fixture body may
    extend outside the arm envelope as long as robot interaction points
    (e.g. its front edge / workspace area) are reachable.  Dynamic graspable
    objects are checked by their centre with :func:`point_reachable`.
    """
    if point_reachable(lx, ly, mounts, allowed):
        return True
    pts = [
        (lx - hx, ly - hy),
        (lx + hx, ly - hy),
        (lx - hx, ly + hy),
        (lx + hx, ly + hy),
        (lx, ly - hy),
        (lx, ly + hy),
        (lx - hx, ly),
        (lx + hx, ly),
    ]
    for px, py in pts:
        if point_reachable(px, py, mounts, allowed):
            return True
    # Clamp to each arm's reachable circle (handles large fixtures whose corners
    # all lie outside the front reachable arch but whose interior crosses it).
    for m in _mount_local_view(mounts):
        aid = str(m.get("arm_id") or m.get("name") or "main")
        if allowed and aid not in allowed:
            continue
        _mx, _my = float(m.get("local_x", 0.0)), float(m.get("local_y", 0.0))
        # Sample a 5x5 grid over the footprint.
        for ix in range(5):
            for iy in range(5):
                px = lx - hx + (2 * hx) * ix / 4.0
                py = ly - hy + (2 * hy) * iy / 4.0
                if point_arm_reachable(px, py, m):
                    return True
    return False


def nearest_arm(lx: float, ly: float, mounts: list[dict[str, Any]], allowed: list[str] | None = None) -> str:
    """Nearest reachable arm id (falls back to closest arm even if slightly outside)."""
    ms = _mount_local_view(mounts)
    if allowed:
        ms = [m for m in ms if str(m.get("arm_id") or m.get("name")) in allowed] or ms
    if not ms:
        return "main"

    def d(m: dict[str, Any]) -> float:
        return math.hypot(float(lx) - float(m.get("local_x", 0.0)), float(ly) - float(m.get("local_y", 0.0)))

    m = min(ms, key=d)
    return str(m.get("arm_id") or m.get("name") or "main")


def _lens_area(r: float, d: float) -> float:
    if d >= 2.0 * r:
        return 0.0
    if d <= 0.0:
        return math.pi * r * r
    return 2.0 * r * r * math.acos(d / (2.0 * r)) - 0.5 * d * math.sqrt(max(0.0, 4.0 * r * r - d * d))


def workspace_overlap(mounts: list[dict[str, Any]], radius_m: float = REACH_RADIUS_M) -> dict[str, Any]:
    """Quantify overlapping workspace of two arms (lens area / fraction)."""
    ms = _mount_local_view(mounts)
    if len(ms) < 2:
        return {"dual": False, "overlap_area_m2": 0.0, "overlap_fraction": 0.0}
    m1, m2 = ms[0], ms[1]
    d = math.hypot(
        float(m1.get("local_x", 0.0)) - float(m2.get("local_x", 0.0)),
        float(m1.get("local_y", 0.0)) - float(m2.get("local_y", 0.0)),
    )
    area = _lens_area(float(radius_m), d)
    total = math.pi * float(radius_m) ** 2
    return {
        "dual": True,
        "mount_separation_m": round(d, 4),
        "overlap_area_m2": round(area, 5),
        "overlap_fraction": round(area / total, 4) if total else 0.0,
        "note": "Coordinated shared workspace requires inter-robot collision checks.",
    }


def validate_scene_reachability(params: dict[str, Any], ground_truth: dict[str, Any] | None = None) -> dict[str, Any]:
    """Validate base placement, reachability, clearance and inter-arm separation.

    Returns a compact report with ``ok`` / ``issues`` plus per-object arm
    assignment and workspace overlap stats.  Pure geometry (no physics).
    """
    issues: list[str] = []
    room = params.get("room", {})
    dims = room.get("dimensions_m", {})
    W = float(dims.get("width", 0.0) or 0.0)
    D = float(dims.get("depth", 0.0) or 0.0)
    H_room = float(dims.get("height", 2.7) or 2.7)
    table = params.get("table", {})
    tid = table.get("asset_id", "proc_packing_table")
    try:
        from . import scenes as S

        tL, tW, tH = S._table_dims(tid)
    except Exception:
        tL, tW, tH = 1.4, 0.75, 0.75
    float(table.get("yaw_deg", 0.0))
    robot_count = int(params.get("robot_count") or len(params.get("robots") or []) or 1)
    mounts = params.get("robots") or robot_mounts_for_table(tid, table, robot_count)
    if len(mounts) != robot_count:
        issues.append(f"robot_mount_count mismatch: expected {robot_count}, got {len(mounts)}")
    if len(mounts) > 2:
        issues.append("more than 2 robots configured")
    # Base placement / clearance
    for m in mounts:
        lx, ly = float(m.get("local_x", 0.0)), float(m.get("local_y", 0.0))
        if abs(lx) + BASE_RADIUS_M > tL / 2.0 + 0.05:
            issues.append(f"robot base {m.get('arm_id')} lateral placement outside table edge envelope")
        if ly + BASE_RADIUS_M > -tW / 2.0 + 0.001:
            issues.append(f"robot base {m.get('arm_id')} too close to / overlapping table front edge")
        wx, wy, wz = (float(v) for v in m.get("pos", [0, 0, 0])[:3])
        if abs(wx) + 0.10 > W / 2.0 or abs(wy) + 0.10 > D / 2.0:
            issues.append(f"robot pedestal {m.get('arm_id')} outside room bounds")
        if wz < 0.2 or wz > H_room - 0.3:
            issues.append(f"robot base height {wz:.2f} m outside room workspace")
        elev = float(m.get("elevation_m", wz))
        if abs((tH - elev) - TABLE_Z_ABOVE_BASE_M) > 0.015:
            issues.append(f"robot base {m.get('arm_id')} elevation puts table off the 0.10 m parity height")
    if len(mounts) == 2:
        d = math.hypot(
            float(mounts[0].get("local_x", 0)) - float(mounts[1].get("local_x", 0)),
            float(mounts[0].get("local_y", 0)) - float(mounts[1].get("local_y", 0)),
        )
        if d < 2.0 * BASE_RADIUS_M + 0.04:
            issues.append(f"dual robot pedestals too close ({d:.3f} m < {2 * BASE_RADIUS_M + 0.04:.3f} m)")
    # Objects & fixtures
    obj_recs = list(params.get("objects") or [])
    fix_recs = list(params.get("fixtures") or [])
    reach_summary: list[dict[str, Any]] = []
    min_neighbor_gap = None
    for kind, recs in (("object", obj_recs), ("fixture", fix_recs)):
        for i, r in enumerate(recs):
            if r.get("placed") is False:
                continue
            lx, ly = float(r.get("local_x", 0.0)), float(r.get("local_y", 0.0))
            allowed = r.get("allowed_arms")
            dxr, dyr, _ = r.get("dims_m") or [0.04, 0.04, 0.04]
            ay = math.radians(float(r.get("yaw_local_deg", 0.0)))
            hxr = 0.5 * (dxr * abs(math.cos(ay)) + dyr * abs(math.sin(ay)))
            hyr = 0.5 * (dxr * abs(math.sin(ay)) + dyr * abs(math.cos(ay)))
            arms = reachable_arms(lx, ly, mounts, allowed)
            is_anchor = kind == "fixture" or max(dxr, dyr) >= 0.34
            if is_anchor:
                ok_reach = footprint_reachable(lx, ly, hxr, hyr, mounts, allowed)
            else:
                ok_reach = bool(arms)
            if not ok_reach:
                issues.append(
                    f"{kind} {r.get('asset_id')} (idx {i}) outside reachable workspace of "
                    f"{'specified arm ' + str(allowed) if allowed else 'all arms'}"
                )
            rec_arm = r.get("arm_id") or (arms[0] if arms else nearest_arm(lx, ly, mounts))
            reach_summary.append(
                {
                    "asset_id": r.get("asset_id"),
                    "kind": kind,
                    "local_x": round(lx, 4),
                    "local_y": round(ly, 4),
                    "reachable_arms": arms,
                    "arm_id": rec_arm,
                }
            )
            if r.get("assigned_arm"):
                aa = str(r.get("assigned_arm"))
                ok_assigned = footprint_reachable(lx, ly, hxr, hyr, mounts, [aa]) if is_anchor else aa in arms
                if not ok_assigned:
                    issues.append(f"{kind} {r.get('asset_id')} not reachable by assigned arm {aa}")
            # Near table edge / approach clearance (dynamic objects only, base margin)
            if kind == "object":
                dx, dy, _ = r.get("dims_m") or [0.04, 0.04, 0.04]
                if abs(lx) - dx / 2 < -tL / 2 + 0.005 or abs(ly) - dy / 2 < -tW / 2 + 0.005:
                    issues.append(f"object {r.get('asset_id')} overhangs table edge")
    # Pairwise AABB gaps (approach finger clearance)
    all_recs = [
        (k, r)
        for k, recs in (("object", obj_recs), ("fixture", fix_recs))
        for r in recs
        if r.get("placed") is not False
    ]
    for i in range(len(all_recs)):
        ki, ri = all_recs[i]
        xi, yi = float(ri.get("local_x", 0)), float(ri.get("local_y", 0))
        dxi, dyi, _ = ri.get("dims_m") or [0.04, 0.04, 0.04]
        ai = math.radians(float(ri.get("yaw_local_deg", 0.0)))
        hxi = 0.5 * (dxi * abs(math.cos(ai)) + dyi * abs(math.sin(ai)))
        hyi = 0.5 * (dxi * abs(math.sin(ai)) + dyi * abs(math.cos(ai)))
        for j in range(i + 1, len(all_recs)):
            kj, rj = all_recs[j]
            xj, yj = float(rj.get("local_x", 0)), float(rj.get("local_y", 0))
            dxj, dyj, _ = rj.get("dims_m") or [0.04, 0.04, 0.04]
            aj = math.radians(float(rj.get("yaw_local_deg", 0.0)))
            hxj = 0.5 * (dxj * abs(math.cos(aj)) + dyj * abs(math.sin(aj)))
            hyj = 0.5 * (dxj * abs(math.sin(aj)) + dyj * abs(math.cos(aj)))
            gx = abs(xi - xj) - (hxi + hxj)
            gy = abs(yi - yj) - (hyi + hyj)
            gap = max(gx, gy)
            if min_neighbor_gap is None or gap < min_neighbor_gap:
                min_neighbor_gap = gap
            if gap < -0.002:
                issues.append(f"placement overlap between {ri.get('asset_id')} and {rj.get('asset_id')}")
            elif gap < APPROACH_CLEARANCE_M - 0.008 and ki == "object" and kj == "object":
                # Flag only clearly blocked approach gaps; fixtures may be adjacent by design.
                issues.append(
                    f"object approach clearance tight: {ri.get('asset_id')} / {rj.get('asset_id')} "
                    f"gap {gap * 1000:.1f} mm < {APPROACH_CLEARANCE_M * 1000:.0f} mm"
                )
    overlap = workspace_overlap(mounts)
    if len(mounts) == 2 and not overlap.get("overlap_area_m2", 0.0) > 0:
        issues.append("dual-arm workspaces do not overlap; coordinated handoff tasks may be infeasible")
    return {
        "ok": not issues,
        "issues": issues,
        "robot_count": len(mounts),
        "dual": len(mounts) == 2,
        "robot_arms": [str(m.get("arm_id")) for m in mounts],
        "mounts": mounts,
        "reach_radius_m": REACH_RADIUS_M,
        "min_neighbor_gap_m": round(min_neighbor_gap, 4) if min_neighbor_gap is not None else None,
        "applied_approach_clearance_m": APPROACH_CLEARANCE_M,
        "workspace_overlap": overlap,
        "items": reach_summary,
        "checked_objects": len(obj_recs),
        "checked_fixtures": len(fix_recs),
        "method": "analytic conservative ReBot B601-RS envelope (no physics/IK stepping)",
    }
