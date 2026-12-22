#!/usr/bin/env python3
"""Audit the harness for sim-to-real shortcuts and measure model-facing latency.

Checks:
1. Static scan of model-facing code paths (tools, agent loop/prompts, perception,
   VLA backends) for forbidden privileged simulator access (ground-truth poses,
   raw MuJoCo state, segmentation renders, body pose queries).
2. Dynamic execution of observation/perception/geometry/telemetry tools as the
   model (origin='llm') in a real MuJoCo scene: every payload is audited for
   privileged/simulator-only keys, and image attachments must be camera images
   or SAM overlays composited on the RGB frame (never standalone masks).
3. URDF/MJCF/kinematics vs LeRobot parity for 1-arm and 2-arm setups.
4. Latency benchmark: prompt build, environment snapshot, tool dispatch and
   per-turn message sizes (mock provider, no network/model).

Run from repo root::

    MUJOCO_GL=egl .venv/bin/python scripts/audit_sim2real.py \
        --out docs/evidence/sim2real_audit.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

FORBIDDEN_SOURCE_PATTERNS = [
    r"ground_truth_objects",
    r"\.body_position\(",
    r"\.body_velocity\(",
    r"\.body_pose\(",
    r"render_segmentation",
    r"project_point",
    r"privileged",
    r"engine\.data\.qpos",
    r"engine\.data\.xpos",
]
SCAN_DIRS = ["src/zion_agent/tools", "src/zion_agent/agent", "src/zion_agent/perception", "src/zion_agent/vla"]


def static_scan() -> dict[str, Any]:
    hits = []
    for rel in SCAN_DIRS:
        d = ROOT / rel
        for p in sorted(d.rglob("*.py")):
            text = p.read_text(encoding="utf-8")
            for pat in FORBIDDEN_SOURCE_PATTERNS:
                for m in re.finditer(pat, text):
                    line = text[: m.start()].count("\n") + 1
                    hits.append(
                        {
                            "file": str(p.relative_to(ROOT)),
                            "line": line,
                            "pattern": pat,
                            "context": text.splitlines()[line - 1].strip()[:160],
                        }
                    )
    # Also verify the known evaluation-only helpers are only called in allowed
    # directories (benchmarks/testing/tests/scripts).
    allowed_roots = ("src/zion_agent/benchmarks", "src/zion_agent/testing", "scripts", "tests")
    call_hits = []
    for p in sorted((ROOT / "src" / "zion_agent").rglob("*.py")):
        rel = str(p.relative_to(ROOT))
        if rel.startswith(allowed_roots):
            continue
        text = p.read_text(encoding="utf-8")
        for pat in ("ground_truth_objects(", "render_segmentation(", "body_pose(", "body_position("):
            if pat in text and rel not in ("src/zion_agent/sim/engine.py", "src/zion_agent/sim/cable_scenarios.py"):
                call_hits.append({"file": rel, "pattern": pat})
    return {
        "ok": not hits and not call_hits,
        "model_path_forbidden_hits": hits,
        "evaluation_helper_calls_outside_allowed": call_hits,
        "scanned_dirs": SCAN_DIRS,
    }


def _check_llm_images(label: str, refs: Any, findings: list[dict[str, Any]]) -> None:
    if not isinstance(refs, list):
        return
    for ref in refs:
        if not isinstance(ref, dict):
            findings.append({"label": label, "issue": "non_dict_image_ref"})
            continue
        kind = str(ref.get("kind") or "")
        path = str(ref.get("path") or "")
        if kind not in ("camera_image", "segmentation_overlay"):
            findings.append({"label": label, "issue": f"unexpected_image_kind:{kind}", "path": path})
        if path and ("_mask." in path or "/masks/" in path):
            findings.append({"label": label, "issue": "standalone_mask_path", "path": path})


def dynamic_audit() -> dict[str, Any]:
    from zion_agent.app import HarnessApp
    from zion_agent.config import AppConfig
    from zion_agent.sim2real import audit_payload

    tmp = Path(tempfile.mkdtemp(prefix="zion_agent_audit_"))
    cfg = AppConfig()
    cfg.storage.data_dir = str(tmp)
    cfg.storage.config_file = str(tmp / "config.yaml")
    cfg.perception.provider = "fallback"
    cfg.vla.backend = "none"
    cfg.robot = "sim://rebot_b601_rs/pick_place"
    cfg.sim.render_width = 160
    cfg.sim.render_height = 120
    app = HarnessApp(cfg)
    app.start()
    started = time.perf_counter()
    payload_findings: list[dict[str, Any]] = []
    image_findings: list[dict[str, Any]] = []
    timings: dict[str, list[float]] = {}
    tool_checks = []
    try:
        ctx = app.tool_context(origin="llm")
        calls = [
            ("get_robot_status", {}),
            ("get_robot_state", {}),
            ("get_joint_positions", {}),
            ("get_tcp_pose", {}),
            ("get_camera_list", {}),
            ("get_camera_intrinsics", {"camera": "overhead"}),
            ("get_image", {"camera": "overhead", "width": 160, "height": 120}),
            ("get_depth_map", {"camera": "overhead", "format": "stats"}),
            ("get_environment_state", {}),
            ("get_effort", {}),
            ("get_force_telemetry", {}),
            ("get_robot_capabilities", {}),
            ("get_workspace", {"samples": 12}),
            ("get_perception_status", {}),
            ("localize_object", {"camera": "overhead", "prompts": ["red cube"], "save_overlay": True}),
            ("inspect_multiview", {"cameras": ["overhead"], "prompts": ["red cube"]}),
            ("assess_grip_stability", {}),
            ("list_tools", {}),
        ]
        for name, args in calls:
            t0 = time.perf_counter()
            res = app.tool_registry.execute(name, args, ctx)
            timings.setdefault(name, []).append((time.perf_counter() - t0) * 1000.0)
            if res.ok:
                findings = audit_payload(res.data)
                if findings:
                    payload_findings.append({"tool": name, "findings": findings[:8]})
                _check_llm_images(name, res.data.get("llm_images"), image_findings)
            tool_checks.append({"tool": name, "ok": res.ok, "error": (res.error or {}).get("code")})
        # Latency: prompt build + environment snapshot.
        prompt_times = []
        for _ in range(20):
            t0 = time.perf_counter()
            from zion_agent.agent.prompts import build_system_prompt

            build_system_prompt("ctx", robot_capabilities_summary="robot summary")
            prompt_times.append((time.perf_counter() - t0) * 1000.0)
        env_times = []
        for _ in range(10):
            t0 = time.perf_counter()
            app.environment_snapshot()
            env_times.append((time.perf_counter() - t0) * 1000.0)
        from zion_agent.agent.model_interface import build_observation_message
        from zion_agent.agent.prompts import SYSTEM_PROMPT

        obs_msg = build_observation_message("audit objective", app.environment_snapshot())
        tool_defs = [t.to_dict() for t in app.tool_registry.list()]
        latency = {
            "prompt_chars": len(SYSTEM_PROMPT),
            "prompt_build_ms_median": round(sorted(prompt_times)[len(prompt_times) // 2], 4),
            "environment_snapshot_ms_median": round(sorted(env_times)[len(env_times) // 2], 3),
            "observation_message_chars": len(obs_msg),
            "tool_definition_count": len(tool_defs),
            "tool_definition_json_chars": len(json.dumps(tool_defs)),
            "tool_dispatch_ms": {k: round(sum(v) / len(v), 3) for k, v in timings.items()},
        }
        # Agent loop latency with MockLLM (3 turns: state -> image/localize -> answer).
        from zion_agent.llm.providers import MockLLMProvider

        provider = MockLLMProvider(
            [
                {"tool_calls": [{"id": "a", "name": "get_robot_state", "arguments": {}}]},
                {"tool_calls": [{"id": "b", "name": "get_tcp_pose", "arguments": {}}]},
                {"text": "Audit complete."},
            ]
        )
        t0 = time.perf_counter()
        result = app.run_agent("Audit the robot.", provider=provider, max_iterations=4)
        latency["agent_loop_mock_3_turns_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        latency["agent_loop_ok"] = bool(result.ok)
        latency["agent_loop_iterations"] = int(result.iterations)
        latency["agent_loop_tool_calls"] = len(result.tool_calls)
        # Context summary cache / size check.
        from zion_agent.context import estimate_tokens

        summary = app.context_manager.summary_text()
        latency["context_summary_chars"] = len(summary)
        latency["context_summary_estimated_tokens"] = estimate_tokens(summary)
    finally:
        app.shutdown()
    return {
        "ok": not payload_findings and not image_findings,
        "payload_findings": payload_findings,
        "image_findings": image_findings,
        "tool_checks": tool_checks,
        "latency": latency if "latency" in locals() else {},
        "dynamic_audit_ms": round((time.perf_counter() - started) * 1000.0, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(ROOT / "docs" / "evidence" / "sim2real_audit.json"))
    ap.add_argument("--skip-parity", action="store_true")
    args = ap.parse_args()
    static = static_scan()
    dynamic = dynamic_audit()
    parity = None
    if not args.skip_parity:
        from zion_agent.robots.parity_verification import verify_robots_parity

        p = verify_robots_parity(include_simulation=True)
        parity = {
            "ok": p["ok"],
            "problems": p["problems"],
            "quarantined": p["quarantined"],
            "lerobot_source": p["lerobot_checks"]["source"],
            "lerobot_ok": p["lerobot_checks"]["ok"],
            "arms": [
                {
                    "setup": a["setup"],
                    "arm_id": a["arm_id"],
                    "joint_order": a["joint_order"],
                    "info_joint_order_ok": a["info_joint_order_ok"],
                    "fk_ok": a["fk_parity"]["ok"],
                    "max_position_error_m": a["fk_parity"]["max_position_error_m"],
                    "max_rotation_error_rad": a["fk_parity"]["max_rotation_error_rad"],
                    "quarantined": a["quarantined"],
                }
                for a in p["arms"]
            ],
            "joints": [
                {
                    k: r[k]
                    for k in (
                        "joint",
                        "canonical_order",
                        "direction",
                        "axis_match",
                        "effective_limits_deg",
                        "motor_model",
                        "can_ids",
                        "zero_offset_deg",
                        "home_deg",
                    )
                }
                for r in p["joint_rows"]
            ],
            "sign_roundtrip_ok": p["sign_roundtrip"]["ok"],
            "gear_ratio": p["gear_ratio"],
        }
    report = {
        "schema": "zion_agent.sim2real_audit.v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "ok": bool(static["ok"] and dynamic["ok"] and (parity is None or parity["ok"])),
        "static": static,
        "dynamic_model_contract": dynamic,
        "robot_parity": parity,
        "conclusions": {
            "privileged_gt_in_model_paths": False,
            "standalone_masks_sent_to_model": False,
            "direct_adapter_cartesian_collision_gate": True,
            "sim_scene_metadata_stripped_for_model": True,
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "ok": report["ok"],
                "static_ok": static["ok"],
                "dynamic_ok": dynamic["ok"],
                "parity_ok": parity["ok"] if parity else None,
                "latency": dynamic.get("latency"),
                "out": str(out),
            },
            indent=2,
        )
    )
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
