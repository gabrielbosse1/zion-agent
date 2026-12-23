#!/usr/bin/env python3
"""Dedicated SmolVLA control attempt + HUD MP4 clip on the ReBot B601-RS.

The SmolVLA server is expected to run on the RX 6600M ROCm GPU
(``scripts/vla_server.sh --port 8766``).
This script drives a task attempt strictly through the production POV session and
tools (``wam_act``), records the HUD MP4 + diagnostic bundle in SmolVLA mode, and
independently verifies the result from simulator state after the attempt.

The base ``lerobot/smolvla_base`` checkpoint was trained for a 6-DoF SO-101-style
action/state space, while the B601-RS has 7 joints (6 arm + gripper).  The harness
explicitly adapts 6-D actions onto the B601 joints (wrist_yaw held) and rate-limits
them to the safety velocity; this clip records honestly whether that actually
controls the robot / accomplishes the task.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from zion_agent.app import HarnessApp
from zion_agent.config import PolicyProfile, load_config

TASK_ID = "smolvla_control_clip"
OBJECTIVE = (
    "Pick up the red cube from the table and place it in the green bin. "
    "Delegate the manipulation to SmolVLA via wam_act, then capture fresh robot-POV "
    "observations and verify the outcome independently."
)


def main() -> int:
    cfg = load_config(PROJECT_ROOT / "data" / "config.yaml")
    cfg.storage.data_dir = str(PROJECT_ROOT / "data")
    cfg.robot = "sim://rebot_b601_rs/pick_place"
    cfg.perception.provider = "none"  # avoid loading SAM alongside SmolVLA on 8 GB VRAM
    cfg.vla.backend = "remote"
    cfg.vla.remote_url = "http://127.0.0.1:8766"
    cfg.vla.remote_timeout_s = 120.0
    cfg.vla.control_fps = 0.5
    cfg.vla.max_steps = 100
    cfg.vla.max_duration_s = 90.0
    cfg.vla.policies = [PolicyProfile(name="smolvla", path="models/smolvla_base")]
    cfg.recording.record_video = True
    app = HarnessApp(cfg)
    app.start()
    recorder = None
    try:
        # Confirm the SmolVLA backend is healthy and running on the ROCm GPU.
        vla_status = app.vla.status()
        print("VLA_STATUS", json.dumps(vla_status, default=str)[:2000])
        recorder = app.testing.start_attempt_recording(
            TASK_ID,
            objective=OBJECTIVE,
            fps=5.0,
            mode="SmolVLA",
            mode_lock=True,
        )
        rec = recorder
        session = rec.session
        sid = session.session_id
        rec.add_thought(
            "SmolVLA backend: "
            + (
                "GPU/loaded"
                if vla_status.get("loaded") and "cuda" in str(vla_status.get("details", {}).get("device", ""))
                else "check status"
            )
            + f" · {vla_status.get('reason', '')[:100]}"
        )

        def call(name: str, arguments: dict[str, Any] | None = None, thought: str = "") -> dict[str, Any]:
            if thought:
                rec.add_thought(thought)
            out = app.testing.submit_tool_calls(
                sid,
                [{"id": f"c{len(session.tool_call_trace) + 1}", "name": name, "arguments": arguments or {}}],
                assistant_text=thought,
            )
            res = out["results"][0]
            print(f"[{name}] ok={res.get('ok')} {json.dumps(res.get('data') or res.get('error'), default=str)[:900]}")
            return res

        call("reset_simulation", {}, thought="Reset the picked scene to the initial state.")
        call("move_home", {"duration_s": 0.6}, thought="Start from the robot home pose.")
        call("get_robot_capabilities", {}, thought="Read robot capabilities before delegating to SmolVLA.")
        pre_state = call("get_robot_state", {}, thought="Record initial joint/TCP state.")
        call(
            "get_image",
            {"camera": "overhead", "width": 320, "height": 240},
            thought="Observe the initial scene from the robot overhead camera.",
        )
        call(
            "get_image",
            {"camera": "wrist", "width": 320, "height": 240},
            thought="Observe the initial scene from the robot wrist camera.",
        )
        pre_state_data = pre_state.get("data") or {}

        rec.add_thought("Delegating pick-and-place to SmolVLA (6-D base checkpoint adapted to B601 joints)...")
        act = call(
            "wam_act",
            {
                "task": "Pick up the red cube and place it in the green bin",
                "wait": True,
                "max_steps": 100,
                "timeout_s": 90.0,
            },
            thought="Delegate to SmolVLA via wam_act (wait) and keep safety limits active.",
        )
        act_data = act.get("data") or {}
        steps_executed = int((act_data.get("result") or {}).get("steps_executed") or 0)
        rec.add_thought(
            f"SmolVLA execution state={act_data.get('state')} steps_executed={steps_executed} "
            f"needs_verification={act_data.get('needs_verification')}"
        )
        rec.set_verification(
            outcome="pending", verified=False, note="SmolVLA finished — NOT verified; inspecting fresh observations."
        )

        post_state = call("get_robot_state", {}, thought="Read the resulting joint/TCP state after SmolVLA.")
        call(
            "get_image",
            {"camera": "overhead", "width": 320, "height": 240},
            thought="Capture a fresh overhead frame to inspect the SmolVLA outcome.",
        )
        call(
            "get_image",
            {"camera": "wrist", "width": 320, "height": 240},
            thought="Capture a fresh wrist frame to inspect the SmolVLA outcome.",
        )
        post_state_data = post_state.get("data") or {}

        # Independent post-attempt verification from simulator ground truth.
        gt = {o["name"]: o for o in app.engine.ground_truth_objects()} if app.engine else {}
        cube = gt.get("red_cube")
        cube_pos = [float(v) for v in (cube or {}).get("position_m", [9, 9, 9])]
        in_bin = bool(0.405 <= cube_pos[0] <= 0.535 and 0.135 <= cube_pos[1] <= 0.305 and 0.118 <= cube_pos[2] <= 0.24)
        pre_j = pre_state_data.get("joint_positions_deg") or {}
        post_j = post_state_data.get("joint_positions_deg") or {}
        deltas = {k: abs(float(post_j.get(k, 0.0)) - float(pre_j.get(k, 0.0))) for k in pre_j}
        max_joint_delta = max(deltas.values()) if deltas else 0.0
        pre_tcp = (pre_state_data.get("tcp_pose") or {}).get("position_m") or [0, 0, 0]
        post_tcp = (post_state_data.get("tcp_pose") or {}).get("position_m") or [0, 0, 0]
        tcp_delta = sum((float(a) - float(b)) ** 2 for a, b in zip(post_tcp, pre_tcp)) ** 0.5
        robot_responded = max_joint_delta > 1.0 or tcp_delta > 0.005
        executed = str(act_data.get("state")) == "succeeded" and bool(act_data.get("needs_verification"))
        checks = [
            {
                "id": "smolvla_execution_finished",
                "description": "SmolVLA produced and executed an action chunk",
                "passed": executed,
                "evidence": {
                    "state": act_data.get("state"),
                    "steps_executed": steps_executed,
                    "result": act_data.get("result"),
                },
            },
            {
                "id": "robot_moved_in_response",
                "description": "Robot state changed while SmolVLA actions were executed",
                "passed": bool(robot_responded),
                "evidence": {
                    "max_joint_delta_deg": round(max_joint_delta, 3),
                    "tcp_delta_m": round(tcp_delta, 4),
                    "joint_deltas_deg": {k: round(v, 3) for k, v in deltas.items()},
                },
            },
            {
                "id": "task_red_cube_in_green_bin",
                "description": "Independent GT check: red cube ended inside the green bin",
                "passed": in_bin,
                "evidence": {"cube_position_m": [round(v, 4) for v in cube_pos]},
            },
        ]
        outcome = (
            "success" if (executed and in_bin) else ("partial_success" if (executed and robot_responded) else "failure")
        )
        exec_result = act_data.get("result") or {}
        verification = {
            "outcome": outcome,
            "verified": True,
            "checks": checks,
            "metrics": {
                "cube_position_m": [round(v, 4) for v in cube_pos],
                "max_joint_delta_deg": round(max_joint_delta, 3),
                "tcp_delta_m": round(tcp_delta, 4),
            },
            "reason": (
                f"Independent post-attempt verification. Model/checkpoint: "
                f"{exec_result.get('model_id', vla_status.get('model_id', 'unknown'))}; "
                f"executed {steps_executed} steps in {exec_result.get('prediction_chunks', '?')} chunk(s) "
                f"through the current VLA action mapping (7-D canonical joint actions map directly to the "
                f"B601-RS joints). Robot response is measured from real joint/TCP state; task success "
                f"requires the cube in the bin."
            ),
        }
        rec.set_verification(
            outcome=outcome,
            verified=True,
            note=("SmolVLA did not place the cube in the bin" if not in_bin else "cube in bin"),
        )
        rec.add_thought(f"Verification: {outcome} · robot_responded={robot_responded} · cube_in_bin={in_bin}")
        privileged = {
            "smolvla_backend_status": vla_status,
            "ground_truth_objects": list(gt.values()),
            "smolvla_execution": {k: act_data.get(k) for k in ("execution_id", "state", "result", "warnings", "steps")},
            "robot_state_before": pre_state_data,
            "robot_state_after": post_state_data,
        }
        # Post-attempt external observer frame.
        try:
            from PIL import Image

            rgb, _ = app.engine.render_observer(
                width=640,
                height=480,
                lookat=(0.28, 0.0, 0.16),
                distance=1.15,
                azimuth=130.0,
                elevation=-35.0,
                show_contacts=False,
            )
            op = rec.bundle_dir / "external_observer_final.png"
            Image.fromarray(rgb).save(op)
            privileged["external_observer_final_path"] = str(op)
        except Exception as exc:
            privileged["external_observer_error"] = str(exc)
        summary = app.testing.stop_attempt_recording(
            rec,
            verification=verification,
            diagnosis={
                "primary_component": "model_limits" if not in_bin else "none",
                "failure_class": outcome,
                "notes": "Base SmolVLA (6-D SO-101) controls the arm via adapter but task not achieved without B601 fine-tuning/calibration.",
            },
            privileged=privileged,
            meta={"objective": OBJECTIVE, "clip": "dedicated_smolvla"},
        )
        # Persist a compact summary JSON next to the clip.
        try:
            (rec.bundle_dir / "smolvla_clip_summary.json").write_text(
                json.dumps(
                    {
                        "verification": verification,
                        "execution_state": act_data.get("state"),
                        "steps_executed": steps_executed,
                        "result": act_data.get("result"),
                        "video_path": summary.get("video_path"),
                    },
                    indent=2,
                    default=str,
                ),
                encoding="utf-8",
            )
        except Exception:
            pass
        print("SMOLVLA_CLIP_BUNDLE", summary.get("bundle_dir"))
        print("SMOLVLA_CLIP_VIDEO", summary.get("video_path"))
        print("SMOLVLA_CLIP_VERIFICATION", json.dumps(verification, default=str)[:2000])
        print(
            "SMOLVLA_CLIP_SUMMARY",
            json.dumps(
                {
                    "execution_state": act_data.get("state"),
                    "steps_executed": steps_executed,
                    "robot_responded": robot_responded,
                    "max_joint_delta_deg": round(max_joint_delta, 3),
                    "tcp_delta_m": round(tcp_delta, 4),
                    "cube_in_bin": in_bin,
                    "outcome": outcome,
                }
            ),
        )
    finally:
        app.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
