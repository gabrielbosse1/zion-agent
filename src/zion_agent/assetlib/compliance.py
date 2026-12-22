"""Per-asset force/torque compliance limits for damage telemetry.

Thresholds are engineering estimates used by the simulation's
:class:`~zion_agent.sim.force_monitor.ForceMonitor`.  They are exported into
each task scene XML as MuJoCo custom numerics
(``force_limit_N__<body>``, ``force_fragile_N__<body>``,
``force_torque_limit_Nm__<body>``) and copied into ground truth/params so
evaluators can compare observations against the same limits.
"""

from __future__ import annotations

from typing import Any


# (max_force_n, break_force_n, max_torque_nm)
def _limits_for_asset(asset_id: str, tags: list[str], category: str | None, role: str | None) -> dict[str, float]:
    aid = (asset_id or "").lower()
    tset = {str(t).lower() for t in (tags or [])}

    def pick(max_f: float, break_f: float, max_t: float) -> dict[str, float]:
        return {"max_force_n": float(max_f), "fragile_force_n": float(break_f), "max_torque_nm": float(max_t)}

    if (
        any(
            k in aid
            for k in ("glass", "phone", "smartphone", "vial", "mug", "ceramic", "bowl", "plate", "goblet", "screen")
        )
        or "fragile" in tset
        or "glass" in tset
    ):
        return pick(10.0, 15.0, 0.5)
    if any(k in aid for k in ("snap", "lid", "case", "enclosure", "clip")) or "snap-fit" in tset:
        return pick(22.0, 32.0, 1.2)
    if (
        any(
            k in aid
            for k in ("pcb", "board", "cpu", "ram", "ssd", "nvme", "m2", "chip", "motherboard", "card", "hdd", "psu")
        )
        or "electronics" in tset
    ):
        return pick(25.0, 36.0, 1.5)
    if any(
        k in aid
        for k in (
            "usb",
            "charger",
            "plug",
            "jack",
            "connector",
            "cable",
            "hub",
            "headphone",
            "audio",
            "barrel",
            "rj45",
            "ethernet",
            "keystone",
            "terminal",
            "screw",
            "standoff",
        )
    ) or tset & {"connector", "plug", "usb", "audio", "precision"}:
        return pick(30.0, 42.0, 2.5)
    if any(k in aid for k in ("button", "switch", "breaker", "relay")) or "button" in tset:
        return pick(25.0, 38.0, 3.0)
    if any(k in aid for k in ("cup", "tumbler", "bottle", "pitcher", "container", "bin")):
        return pick(28.0, 42.0, 1.5)
    if category == "fixture" or role == "fixture":
        return pick(80.0, 120.0, 8.0)
    if "mechanical" in tset or any(
        k in aid for k in ("flange", "valve", "pipe", "gear", "bearing", "shaft", "bracket", "clamp", "vise")
    ):
        return pick(60.0, 90.0, 8.0)
    if "soft" in tset or "cloth" in aid or "towel" in aid or "pillow" in aid:
        return pick(20.0, 30.0, 1.0)
    return pick(45.0, 65.0, 4.0)


def force_limits_for_scene(params: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Map consecutive ``scene_object_NN`` / ``fixture_NN`` body names to limits.

    Uses the same asset ordering as :func:`zion_agent.assetlib.task_scenes.build_task_scene`
    (objects are numbered from 1 among placed objects; fixtures similarly).
    """
    from . import catalog

    out: dict[str, dict[str, float]] = {}
    oi = 0
    for rec in params.get("objects") or []:
        oi += 1
        if rec.get("placed") is False:
            continue
        aid = str(rec.get("asset_id"))
        try:
            e = catalog.get_object(aid)
            tags, cat = list(e.tags), e.data.get("category")
        except Exception:
            tags, cat = [], None
        lim = _limits_for_asset(aid, tags, cat, rec.get("role"))
        # Snap-fit clips / fragile tasks can be tightened via task/object tags.
        lim["source"] = "estimated_engineering_limit"
        out[f"scene_object_{oi:02d}"] = lim
    fi = 0
    for rec in params.get("fixtures") or []:
        fi += 1
        if rec.get("placed") is False:
            continue
        aid = str(rec.get("asset_id"))
        try:
            e = catalog.get_object(aid)
            tags, cat = list(e.tags), e.data.get("category")
        except Exception:
            tags, cat = [], None
        lim = _limits_for_asset(aid, tags, cat, "fixture")
        lim["source"] = "estimated_engineering_limit"
        out[f"fixture_{fi:02d}"] = lim
    return out
