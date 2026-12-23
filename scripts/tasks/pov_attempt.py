#!/usr/bin/env python3
"""Reusable driver for recorded robot-POV task attempts.

The driver plays the role of the model: it only reads tool results returned
through a production ``POVSession`` (``ToolRegistry.execute`` validation/safety
path) and never uses simulator ground truth, scene XML body coordinates or
privileged engine state while the attempt is running.  Privileged evidence is
collected only after the attempt for independent verification and diagnosis.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from zion_agent.app import HarnessApp
from zion_agent.config import load_config


def _safe(obj: Any) -> Any:
    return json.loads(json.dumps(obj, default=str))


class POVAttempt:
    """One recorded task attempt driven through the model-facing POV session."""

    def __init__(
        self,
        task_id: str,
        objective: str,
        *,
        config_path: str = "data/config.yaml",
        attempt: int | None = None,
        mode: str = "Idle",
        mode_lock: bool = False,
        fps: float = 5.0,
    ):
        self.task_id = task_id
        self.objective = objective
        self.config_path = PROJECT_ROOT / config_path if not os.path.isabs(config_path) else Path(config_path)
        cfg = load_config(self.config_path) if self.config_path.exists() else load_config(None)
        # Run with the repository data dir unless explicitly overridden.
        os.chdir(PROJECT_ROOT)
        self.app = HarnessApp(cfg)
        self.app.start()
        self.recorder = self.app.testing.start_attempt_recording(
            task_id,
            attempt=attempt,
            objective=objective,
            fps=fps,
            mode=mode,
            mode_lock=mode_lock,
        )
        self.session = self.recorder.session
        self.sid = self.session.session_id
        self._call_counter = 0
        self.results: list[dict[str, Any]] = []
        self.print(f"session={self.sid} bundle={self.recorder.bundle_dir}")
        try:
            self.print(
                f"robot={self.app.robot.robot_id if self.app.robot else '?'} "
                f"connected={bool(self.app.robot and self.app.robot.is_connected)}"
            )
        except Exception:
            pass

    def print(self, *args: Any) -> None:
        print(*args, flush=True)

    def thought(self, text: str) -> None:
        self.recorder.add_thought(text)

    def _next_id(self, prefix: str = "c") -> str:
        self._call_counter += 1
        return f"{prefix}{self._call_counter}"

    def call(
        self, name: str, arguments: dict[str, Any] | None = None, *, thought: str = "", show: bool = True
    ) -> dict[str, Any]:
        if thought:
            self.thought(thought)
        out = self.app.testing.submit_tool_calls(
            self.sid,
            [{"id": self._next_id("c"), "name": name, "arguments": arguments or {}}],
            assistant_text=thought,
        )
        res = out["results"][0]
        self.results.append(res)
        if show:
            data = res.get("data") or {}
            summary = self._summarize(name, data, res.get("ok"), res.get("error"))
            self.print(f"[{name}] ok={res.get('ok')} {summary}")
        return res

    def multi(
        self, calls: list[tuple[str, dict[str, Any]]], *, thought: str = "", show: bool = True
    ) -> list[dict[str, Any]]:
        if thought:
            self.thought(thought)
        payload = [{"id": self._next_id("c"), "name": n, "arguments": a} for n, a in calls]
        out = self.app.testing.submit_tool_calls(self.sid, payload, assistant_text=thought)
        results = out["results"]
        self.results.extend(results)
        if show:
            for res in results:
                self.print(
                    f"[{res.get('name')}] ok={res.get('ok')} "
                    f"{self._summarize(res.get('name'), res.get('data') or {}, res.get('ok'), res.get('error'))}"
                )
        return results

    def code(self, code: str, *, thought: str = "", timeout_s: float = 60.0, show: bool = True) -> dict[str, Any]:
        res = self.call("execute_python", {"code": code, "timeout_s": float(timeout_s)}, thought=thought, show=False)
        if show:
            data = res.get("data") or {}
            self.print(
                f"[execute_python] ok={res.get('ok')} timed_out={data.get('timed_out')} "
                f"error={data.get('error') or res.get('error')}"
            )
            if data.get("stdout"):
                self.print(str(data.get("stdout"))[:4000])
            if data.get("return_value") is not None:
                self.print("return_value:", str(data.get("return_value"))[:2000])
            if data.get("result") is not None:
                self.print("result:", str(data.get("result"))[:3000])
            if data.get("error") and data.get("traceback"):
                self.print(str(data.get("traceback"))[-1200:])
        return res

    @staticmethod
    def _summarize(name: str, data: dict[str, Any], ok: bool | None, error: Any) -> str:
        if not ok:
            return f"error={json.dumps(error, default=str)[:500]}"
        if name == "localize_object":
            insts = []
            for i in data.get("instances") or []:
                sp = i.get("spatial") or {}
                insts.append(
                    {
                        "id": i.get("id"),
                        "label": i.get("label"),
                        "score": round(float(i.get("score", 0)), 3),
                        "centroid_px": i.get("centroid_px"),
                        "area_px": i.get("area_px"),
                        "world_m": sp.get("centroid_world_m") or sp.get("world_m"),
                        "median_depth_m": sp.get("median_depth_m"),
                        "pose": i.get("pose"),
                        "grasp_suggestion": i.get("grasp_suggestion"),
                        "track_id": i.get("track_id"),
                    }
                )
            return json.dumps(
                {
                    "provider": data.get("provider"),
                    "backend": data.get("backend_kind"),
                    "latency_ms": data.get("latency_ms"),
                    "instance_count": data.get("instance_count"),
                    "camera": data.get("camera_name"),
                    "overlay": data.get("overlay_path"),
                    "instances": insts,
                },
                default=str,
            )[:6000]
        if name == "get_image":
            return json.dumps({k: data.get(k) for k in ("camera", "width", "height", "saved_path", "intrinsics")})[:600]
        if name in ("move_to_pose", "move_linear", "move_relative", "move_to_joints", "solve_ik"):
            keep = {
                k: data.get(k)
                for k in (
                    "reached",
                    "from_deg",
                    "target_deg_container",
                    "target_deg",
                    "position_error_m",
                    "orientation_error_rad",
                    "final_tcp_position_error_m",
                    "final_tcp_orientation_error_rad",
                    "steps",
                    "iterations",
                    "residual_m",
                    "residual_rad",
                    "within_limits",
                    "message",
                    "target_tcp_pose_m",
                    "target_quaternion_wxyz",
                    "final_tcp_pose",
                    "collision_free",
                    "feasible",
                    "error_position_m",
                    "error_orientation_rad",
                    "solutions",
                )
                if k in data
            }
            return json.dumps(keep, default=str)[:1500]
        return json.dumps(data, default=str)[:800]

    # ------------------------------------------------------------------ #
    # Post-attempt independent diagnostics / verification helpers
    # ------------------------------------------------------------------ #

    def robot_state(self) -> dict[str, Any]:
        try:
            return self.app.robot.get_state().to_dict()
        except Exception as exc:
            return {"error": f"{type(exc).__name__}: {exc}"}

    def capture_post_attempt_pov(self) -> dict[str, str]:
        """Save fresh robot-camera frames (post-attempt verification observation)."""
        out: dict[str, str] = {}
        bundle = self.recorder.bundle_dir / "observations"
        bundle.mkdir(parents=True, exist_ok=True)
        try:
            cams = self.app.cameras.list_cameras()
        except Exception:
            cams = []
        for meta in cams[:4]:
            cid = meta.get("camera_id")
            try:
                frame = self.app.cameras.capture(str(cid), width=320, height=240, depth=True, emit_event=False)
                try:
                    if frame.rgb is not None:
                        from PIL import Image

                        p = bundle / f"post_attempt_pov_{str(cid).replace(':', '_')}.jpg"
                        Image.fromarray(frame.rgb).save(p, quality=92)
                        out[str(cid)] = str(p)
                finally:
                    frame.release()
            except Exception:
                continue
        return out

    def post_attempt_privileged(self) -> dict[str, Any]:
        """Collect privileged observer/debug data AFTER the attempt only."""
        from PIL import Image

        bundle = self.recorder.bundle_dir
        out: dict[str, Any] = {"captured_at": time.time()}
        engine = self.app.engine
        if engine is not None:
            try:
                rgb, _ = engine.render_observer(
                    width=640,
                    height=480,
                    lookat=(0.28, 0.0, 0.16),
                    distance=1.15,
                    azimuth=130.0,
                    elevation=-35.0,
                    show_contacts=False,
                )
                p = bundle / "external_observer_final.png"
                Image.fromarray(rgb).save(p)
                out["external_observer_final_path"] = str(p)
            except Exception as exc:
                out["external_observer_error"] = f"{type(exc).__name__}: {exc}"
            try:
                out["ground_truth_objects"] = engine.ground_truth_objects()
            except Exception as exc:
                out["ground_truth_error"] = f"{type(exc).__name__}: {exc}"
            try:
                out["contact_count"] = int(engine.data.ncon)
                out["sim_time"] = float(engine.data.time)
                out["tcp_pose_world"] = engine.get_tcp_pose()
            except Exception as exc:
                out["engine_state_error"] = f"{type(exc).__name__}: {exc}"
        try:
            out["robot_state"] = self.robot_state()
        except Exception:
            pass
        try:
            out["perception_last"] = self.app.perception.last_result()
        except Exception:
            pass
        out["post_attempt_pov_frames"] = self.capture_post_attempt_pov()
        return _safe(out)

    def stop(
        self, verification: dict[str, Any], *, diagnosis: dict[str, Any] | None = None, notes: str = ""
    ) -> dict[str, Any]:
        privileged = self.post_attempt_privileged()
        privileged["operator_notes"] = notes
        summary = self.app.testing.stop_attempt_recording(
            self.recorder,
            verification=verification,
            diagnosis=diagnosis,
            privileged=privileged,
            meta={"objective": self.objective, "operator_notes": notes},
        )
        self.print(f"BUNDLE {summary.get('bundle_dir')}")
        self.print(f"VIDEO {summary.get('video_path')}")
        self.print(f"VERIFICATION {json.dumps(verification, default=str)[:1500]}")
        return summary

    def close(self) -> None:
        try:
            self.app.shutdown()
        except Exception as exc:
            self.print("shutdown error:", exc)

    def __enter__(self) -> "POVAttempt":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is not None:
            try:
                self.stop(
                    {"outcome": "failure", "verified": False, "reason": f"{exc_type.__name__}: {exc}"},
                    notes="driver exception",
                )
            except Exception:
                pass
        self.close()
        return False
