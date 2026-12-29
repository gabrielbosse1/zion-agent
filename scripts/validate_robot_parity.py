#!/usr/bin/env python3
"""Verify simulator == real robot model/config parity for every supported robot.

Checks (JSON output, non-zero exit on failure):

* the supported simulation model uses the repository's real URDF/MJCF/mesh
  files (no placeholders/fallbacks);
* URDF and MJCF kinematic chains/axes/origins agree within the vendored
  rounding tolerance; effective limits are the shared LeRobot RS profile limits
  intersected with the real mechanical envelope;
* LeRobot reBot B601 RS fields (joint order, directions, public/raw limits,
  MIT gains, motor CAN IDs/models, control/gripper modes, zero/home offsets,
  default MotorCalibration fields) are identical in a real MuJoCo simulation
  engine/adapter and the physical CAN adapter;
* removed placeholder/generic LeRobot/mock robots are reported explicitly as
  unsupported/removed and construction rejects them.

Run from repo root::

    PYTHONPATH=src .venv/bin/python scripts/validate_robot_parity.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _normalize(obj: Any) -> Any:
    """Normalise tuples/lists and rounded floats for JSON comparison."""
    if isinstance(obj, dict):
        return {str(k): _normalize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_normalize(v) for v in obj]
    if isinstance(obj, float):
        return round(obj, 6)
    return obj


def check_parity() -> dict[str, Any]:
    from zion_agent.config import AppConfig
    from zion_agent.robots.rebot_b601 import ReBotB601Config, ReBotB601RSAdapter
    from zion_agent.robots.rebot_b601_config import parity_report
    from zion_agent.robots.registry import RobotRegistry
    from zion_agent.sim.models import REMOVED_ROBOT_MODELS, ROBOT_MODELS

    static = parity_report()
    problems: list[str] = []
    if not static["ok"]:
        problems.append("static B601 model/LeRobot parity report failed")
    required_models = {
        "rebot_b601_rs",
        "franka_emika_panda",
        "universal_robots_ur5e",
        "robotstudio_so101",
        "trs_so_arm100",
        "dynamixel_2r",
    }
    if not required_models <= set(ROBOT_MODELS) or "so101_approx" not in REMOVED_ROBOT_MODELS:
        problems.append(f"unexpected supported simulation models: {sorted(ROBOT_MODELS)}")
    if Path("src/zion_agent/sim/assets/so101/so101_approx.xml").exists():
        problems.append("removed so101 placeholder asset still exists")

    # Hardware adapter (no connection/hardware needed for configuration parity).
    hw = ReBotB601RSAdapter(ReBotB601Config(port="can0"))
    hw_info = _normalize(hw.get_info())
    hw_limits = _normalize(hw.get_joint_limits())
    hw_caps = _normalize(hw.get_capabilities().to_dict())

    sim_info: dict[str, Any] = {}
    sim_limits: dict[str, Any] = {}
    sim_caps: dict[str, Any] = {}
    engine_loaded = False
    try:
        from zion_agent.robots.simulation import SimRobot
        from zion_agent.sim.engine import MuJoCoEngine

        engine = MuJoCoEngine("pick_place", width=160, height=120)
        try:
            engine_loaded = True
            sim = SimRobot(engine, "sim://rebot_b601_rs/pick_place")
            sim_info = _normalize(sim.get_info())
            sim_limits = _normalize(sim.get_joint_limits())
            sim_caps = _normalize(sim.get_capabilities().to_dict())
        finally:
            engine.close()
    except Exception as exc:  # pragma: no cover - optional MuJoCo
        problems.append(f"simulation parity check could not load MuJoCo: {type(exc).__name__}: {exc}")

    if engine_loaded:
        for key in (
            "model",
            "model_label",
            "manufacturer",
            "joints",
            "arm_joints",
            "dof",
            "arm_dof",
            "joint_frame",
            "lerobot_config",
            "home_pose_deg",
            "ready_pose_deg",
            "calibration",
            "workspace",
            "approximation",
        ):
            if _normalize(sim_info.get(key)) != _normalize(hw_info.get(key)):
                problems.append(f"sim/hardware get_info mismatch for {key!r}")
        if sim_limits != hw_limits:
            problems.append(f"sim/hardware joint limits mismatch: sim={sim_limits} hw={hw_limits}")
        if _normalize(sim_caps.get("joint_names")) != _normalize(hw_caps.get("joint_names")):
            problems.append("sim/hardware capability joint_names mismatch")
        if _normalize(sim_caps.get("joints")) != _normalize(hw_caps.get("joints")):
            problems.append("sim/hardware capability joint limits mismatch")
        if _normalize(sim_caps.get("arm_joint_names")) != _normalize(hw_caps.get("arm_joint_names")):
            problems.append("sim/hardware capability arm_joint_names mismatch")
        if _normalize(sim_caps.get("end_effector")) != _normalize(hw_caps.get("end_effector")):
            problems.append("sim/hardware end-effector parity mismatch")
        # Limits must equal the shared effective limits.
        if hw_limits != _normalize({j: list(v) for j, v in static["kinematics"]["effective_limits_deg"].items()}):
            problems.append("hardware limits differ from shared effective limits")

    # Removed/unsupported registry handling.
    registry = RobotRegistry.parity_report()
    if not registry.get("ok"):
        problems.append("registry parity report not ok")
    discover = RobotRegistry.discover(AppConfig())
    by_id = {d.robot_id: d for d in discover}
    for removed_id in ("sim://so101_approx/pick_place", "mock://rebot_b601_rs"):
        d = by_id.get(removed_id)
        if d is None:
            problems.append(f"removed robot id {removed_id} missing from discovery status")
        elif d.available or "removed" not in (d.label + " " + d.reason).lower():
            problems.append(f"removed robot {removed_id} is still available/labelled unsupported incorrectly")
    for rid in ("sim://so101_approx/pick_place", "mock://rebot_b601_rs"):
        try:
            RobotRegistry.create_system(rid, AppConfig())
            problems.append(f"removed robot {rid} was still constructible")
        except Exception:
            pass
    # LeRobot config fields are present and exact in both adapters.
    lc_hw = hw_info.get("lerobot_config") or {}
    expected_dirs = {j: -1.0 for j in static["lerobot"]["joint_names"]}
    if lc_hw.get("joint_directions") != expected_dirs:
        problems.append("LeRobot joint_directions mismatch")
    if lc_hw.get("default_calibration") != static["lerobot"]["default_calibration"]:
        problems.append("LeRobot default calibration fields mismatch")
    # Full URDF/MJCF/LeRobot + 1-arm/2-arm kinematics parity report.
    from zion_agent.robots.parity_verification import verify_robots_parity

    try:
        arms_parity = verify_robots_parity(include_simulation=True)
    except Exception as exc:  # pragma: no cover
        arms_parity = {"ok": False, "problems": [f"{type(exc).__name__}: {exc}"], "arms": [], "quarantined": []}
    if not arms_parity.get("ok"):
        problems.extend(f"arms_parity: {p}" for p in arms_parity.get("problems", [])[:8])
    if arms_parity.get("quarantined"):
        problems.append(f"quarantined arms: {arms_parity['quarantined']}")
    return {
        "schema": "zion_agent.robot_parity_verification.v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "ok": not problems,
        "problems": problems,
        "arms_parity": arms_parity,
        "supported": registry.get("supported", []),
        "removed": registry.get("removed", []),
        "sim_loaded": engine_loaded,
        "static": static,
        "hardware": {"limits_deg": hw_limits, "lerobot_config": lc_hw, "calibration": hw_info.get("calibration")},
        "simulation": {
            "limits_deg": sim_limits,
            "lerobot_config": sim_info.get("lerobot_config"),
            "calibration": sim_info.get("calibration"),
        }
        if engine_loaded
        else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="", help="Optional JSON output path")
    args = ap.parse_args()
    report = check_parity()
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "ok": report["ok"],
                "problems": report["problems"],
                "supported": [s["model"] for s in report["supported"]],
                "removed_count": len(report["removed"]),
                "sim_loaded": report["sim_loaded"],
            },
            indent=2,
        )
    )
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
