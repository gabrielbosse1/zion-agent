"""TestingManager: the reusable POV inspection, evaluation and dataset subsystem.

Owned by :class:`~zion_agent.app.HarnessApp` as ``app.testing``.  It provides:

* manual model-POV sessions (:class:`POVSession`) with the exact production
  prompt/tool/tool-execution interface,
* multimodal observation inspection (:class:`ObservationInspector`),
* autonomous evaluation and failure diagnosis (:class:`AutonomousTester`,
  :class:`IterativeEvaluationLoop`), and
* the confirmed-success training dataset (:class:`TrainingDataset`).

The optional HTTP API for OpenCode wraps these same methods.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from ..events import json_dumps
from .attempt_recorder import AttemptRecorder
from .evaluation import AutonomousTester, IterativeEvaluationLoop
from .interaction import POVError, POVSession, load_session_record, replay_transcript
from .observations import ObservationInspector
from .scenarios import list_scenarios, register_scenario
from .training_data import TrainingDataset


class TestingManager:
    """Owns testing sessions, observations, evaluation runs and training samples."""

    def __init__(self, app: Any):
        self.app = app
        self.root = Path(app.data_dir) / "testing"
        self.sessions_dir = self.root / "sessions"
        self.evaluations_dir = self.root / "evaluations"
        self.exports_dir = self.root / "exports"
        self.attempts_dir = self.root / "attempts"
        for d in (self.sessions_dir, self.evaluations_dir, self.exports_dir, self.attempts_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.observations = ObservationInspector(app.data_dir, app.events)
        self.dataset = TrainingDataset(Path(app.data_dir) / "training_dataset.db", app.data_dir, app.events)
        self.execution_lock = threading.RLock()
        self._sessions: dict[str, POVSession] = {}
        self._lock = threading.RLock()
        self.tester = AutonomousTester(
            app,
            sessions_dir=self.sessions_dir,
            evaluations_dir=self.evaluations_dir,
            execution_lock=self.execution_lock,
            on_record=self._on_eval_record,
        )
        self.loop = IterativeEvaluationLoop(self.tester, app, evaluations_dir=self.evaluations_dir)
        self._api_server: Any = None
        self.last_evaluation: dict[str, Any] | None = None
        self._attempt_recorders: dict[int, AttemptRecorder] = {}
        self._attempt_lock = threading.RLock()

    # ------------------------------------------------------------------ #
    # Per-attempt MP4/video + diagnostic bundle recording
    # ------------------------------------------------------------------ #

    def start_attempt_recording(
        self,
        task_id: str,
        *,
        attempt: int | None = None,
        session_id: str | None = None,
        session: POVSession | None = None,
        objective: str | None = None,
        fps: float | None = None,
        mode: str = "Idle",
        mode_lock: bool = False,
        output_root: str | Path | None = None,
        observer_camera: dict[str, Any] | None = None,
    ) -> AttemptRecorder:
        """Start recording an attempt (HUD MP4 + diagnostic bundle).

        If neither ``session`` nor ``session_id`` is given and ``objective`` is
        provided, a manual POV session is created and started so the recorded
        interaction uses the same model-facing prompt/tools as production.
        Returns the live :class:`AttemptRecorder` (call ``recorder.stop(...)``
        or :meth:`stop_attempt_recording`).
        """
        if session is None and session_id:
            session = self.get_live_session(session_id)
        if session is None and objective:
            session = self.create_session(str(objective), manual=True, metadata={"attempt_task_id": str(task_id)})
        recorder = AttemptRecorder(
            self.app,
            task_id,
            attempt=attempt,
            session=session,
            output_root=output_root,
            fps=fps,
            mode=mode,
            mode_lock=mode_lock,
            observer_camera=observer_camera,
            auto_start=True,
        )
        with self._attempt_lock:
            self._attempt_recorders[id(recorder)] = recorder
        self.app.events.publish(
            self.app.make_event(
                "attempt.recording_started",
                {
                    "task_id": str(task_id),
                    "attempt": recorder.attempt,
                    "bundle_dir": str(recorder.bundle_dir),
                    "session_id": getattr(session, "session_id", ""),
                    "mode": recorder.mode,
                },
                "testing",
            )
        )
        return recorder

    def stop_attempt_recording(
        self,
        recorder: AttemptRecorder | None = None,
        *,
        task_id: str | None = None,
        verification: dict[str, Any] | None = None,
        diagnosis: dict[str, Any] | None = None,
        privileged: dict[str, Any] | None = None,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Stop the given/latest matching recorder and finalise its bundle."""
        target = recorder
        with self._attempt_lock:
            if target is None:
                candidates = list(self._attempt_recorders.values())
                if task_id:
                    candidates = [r for r in candidates if r.task_id == task_id]
                target = candidates[-1] if candidates else None
            if target is None:
                raise POVError("not_found", f"No active attempt recorder for task {task_id!r}.")
            self._attempt_recorders.pop(id(target), None)
        summary = target.stop(verification=verification, diagnosis=diagnosis, privileged=privileged, meta=meta)
        self.app.events.publish(
            self.app.make_event(
                "attempt.recording_finished",
                {
                    "task_id": target.task_id,
                    "attempt": target.attempt,
                    "bundle_dir": summary.get("bundle_dir"),
                    "video_path": summary.get("video_path"),
                    "verification": summary.get("verification"),
                },
                "testing",
            )
        )
        return summary

    def active_attempt_recorders(self) -> list[AttemptRecorder]:
        """Currently active attempt recorders."""
        with self._attempt_lock:
            return [r for r in self._attempt_recorders.values() if r.is_recording]

    def list_attempts(self, task_id: str | None = None) -> list[dict[str, Any]]:
        """List persisted attempt bundles (most recent first)."""
        roots = [self.attempts_dir / task_id] if task_id else sorted(self.attempts_dir.glob("*"))
        out: list[dict[str, Any]] = []
        for root in roots:
            if not root.is_dir():
                continue
            for bundle in sorted(root.glob("attempt_*")):
                meta_path = bundle / "meta.json"
                if not meta_path.exists():
                    continue
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                except Exception:
                    continue
                out.append(
                    {
                        "task_id": meta.get("task_id", root.name),
                        "attempt": meta.get("attempt"),
                        "bundle_dir": str(bundle),
                        "video_path": meta.get("video_path", ""),
                        "started_at": meta.get("started_at"),
                        "duration_s": meta.get("duration_s"),
                        "mode": meta.get("mode"),
                        "frames_captured": meta.get("frames_captured"),
                        "verification": meta.get("hud_verification"),
                    }
                )
        out.sort(key=lambda d: float(d.get("started_at") or 0.0))
        return out

    # ------------------------------------------------------------------ #
    # POV sessions
    # ------------------------------------------------------------------ #

    def create_session(
        self,
        objective: str = "",
        *,
        take_over: bool = False,
        session_id: str | None = None,
        manual: bool = True,
        metadata: dict[str, Any] | None = None,
        start: bool = True,
        include_environment: bool = True,
    ) -> POVSession:
        """Create (and by default start) a manual POV session isolated by id/lock."""
        sid = session_id or ("pov_" if manual else "auto_") + uuid.uuid4().hex[:12]
        meta = {"manual": bool(manual), **(metadata or {})}
        with self._lock:
            if sid in self._sessions:
                raise POVError("already_exists", f"Session {sid!r} already exists.")
            session = POVSession(
                self.app,
                session_id=sid,
                execution_lock=self.execution_lock,
                origin="llm",
                metadata=meta,
            )
            self._sessions[sid] = session
            if start:
                if not objective and not take_over:
                    # Register but leave new; caller can start later.
                    session.status = "new"
                else:
                    session.start(objective, take_over=take_over, include_environment=include_environment)
            return session

    def forget_session(self, session_id: str) -> None:
        """Drop a finished session from memory and disk. Training runs thousands of them."""
        with self._lock:
            session = self._sessions.pop(session_id, None)
        if session is not None:
            (self.sessions_dir / f"{session.session_id}.json").unlink(missing_ok=True)

    def get_live_session(self, session_id: str) -> POVSession:
        with self._lock:
            s = self._sessions.get(session_id)
        if s is None:
            raise POVError(
                "not_found", f"No live testing session {session_id!r}.", {"live_sessions": sorted(self._sessions)}
            )
        return s

    def get_session_record(self, session_id: str) -> dict[str, Any]:
        """Live session export or a session record loaded from disk."""
        try:
            s = self.get_live_session(session_id)
            return s.to_dict(include_image_data=True)
        except POVError:
            p = self.sessions_dir / f"{session_id}.json"
            if p.exists():
                return load_session_record(p)
            raise

    def snapshot(self, session_id: str) -> dict[str, Any]:
        """Exact model-facing context + clearly separated inspection-only data."""
        try:
            s = self.get_live_session(session_id)
            return s.model_snapshot()
        except POVError:
            record = self.get_session_record(session_id)
            return self._record_to_snapshot(record)

    def _record_to_snapshot(self, record: dict[str, Any]) -> dict[str, Any]:
        messages = record.get("messages") or []
        system_prompt = record.get("system_prompt") or (
            (record.get("system_prompts") or [""])[-1] if record.get("system_prompts") else ""
        )
        tools = record.get("tools") or []
        from ..context import estimate_tokens

        ctx_est = estimate_tokens({"system": system_prompt, "messages": messages, "tools": tools})
        usage = record.get("usage") or {}
        return {
            "session_id": record.get("session_id"),
            "objective": record.get("objective", ""),
            "status": record.get("status"),
            "stop_reason": record.get("stop_reason", ""),
            "final_text": record.get("final_text", ""),
            "turn_index": len(record.get("turn_requests") or []),
            "started_at": record.get("started_at"),
            "created_at": record.get("created_at"),
            "updated_at": record.get("updated_at"),
            "ended_at": record.get("ended_at"),
            "loaded_from_disk": True,
            "model_facing": {
                "provider": {
                    "name": "recorded",
                    "model": "",
                    "available": False,
                    "reason": "Loaded historical session record; provider not attached.",
                },
                "system_prompt": system_prompt,
                "messages": messages,
                "tools": tools,
                "tools_provider_dialect": tools,
                "wire_request": {"dialect": "recorded", "note": "See historical messages/tools above."},
                "context": {
                    "context_window": 0,
                    "context_estimated_tokens": int(ctx_est),
                    "context_estimated": True,
                    "context_utilization_estimated": None,
                    "reported_usage": usage,
                    "reported_usage_available": bool(usage.get("available")),
                    "note": "Historical record; token counts are estimates unless provider usage was recorded.",
                },
            },
            "inspection_only": {
                "note": "Inspection data loaded from a recorded session and NOT sent as separate fields.",
                "context_payload": record.get("context_payload") or {},
                "version": record.get("tool_schema_version") or {},
                "tool_call_trace": record.get("tool_calls") or [],
                "policies": self._policies_from_record(record),
                "turn_requests": record.get("turn_requests") or [],
                "usage_records": record.get("usage_records") or [],
                "resets": record.get("resets") or [],
                "metadata": record.get("metadata") or {},
                "environment_initial": record.get("environment_initial"),
                "readable_transcript": _readable_from_record(record),
            },
        }

    @staticmethod
    def _policies_from_record(record: dict[str, Any]) -> list[dict[str, Any]]:
        out = []
        for tr in record.get("tool_calls") or []:
            if tr.get("name") in ("execute_python", "run_script"):
                data = (tr.get("result") or {}).get("data") or {}
                if isinstance(data, dict):
                    out.append(
                        {
                            "tool": tr.get("name"),
                            "tool_call_id": tr.get("id"),
                            "script": data.get("script"),
                            "code": data.get("code") or (tr.get("arguments") or {}).get("code"),
                            "result": data,
                        }
                    )
        return out

    def submit_response(self, session_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Submit a manual model response (text or structured tool calls)."""
        return self.get_live_session(session_id).submit_response(payload)

    def submit_tool_calls(
        self, session_id: str, calls: list[dict[str, Any]], assistant_text: str = ""
    ) -> dict[str, Any]:
        return self.get_live_session(session_id).submit_tool_calls(calls, assistant_text=assistant_text)

    def execute_tool(self, session_id: str, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Issue one manual tool call through the session (production registry path)."""
        out = self.get_live_session(session_id).submit_tool_calls(
            [{"id": f"manual_{uuid.uuid4().hex[:8]}", "name": name, "arguments": arguments or {}}]
        )
        result = out["results"][0]
        return {**result, "session_id": session_id, "status": out["status"]}

    def interrupt(self, session_id: str, reason: str = "operator_interrupt") -> dict[str, Any]:
        return self.get_live_session(session_id).interrupt(reason)

    def reset_session(self, session_id: str, objective: str | None = None, take_over: bool = False) -> dict[str, Any]:
        return self.get_live_session(session_id).reset(objective, take_over=take_over)

    def tools(self, session_id: str | None = None) -> dict[str, Any]:
        """Tool definitions and schemas (same registry used by production)."""
        if session_id:
            try:
                s = self.get_live_session(session_id)
                tools = s.current_tools()
                return {
                    "session_id": session_id,
                    "count": len(tools),
                    "tools": tools,
                    "provider_dialect": s.model_request()["tools_provider_dialect"],
                }
            except POVError:
                rec = self.get_session_record(session_id)
                tools = rec.get("tools") or []
                return {"session_id": session_id, "count": len(tools), "tools": tools, "provider_dialect": tools}
        tools = [t.to_dict() for t in self.app.tool_registry.list()]
        metadata = [
            {
                "name": t.name,
                "category": t.category,
                "side_effects": t.side_effects,
                "returns": t.returns,
                "destructive": t.destructive,
                "exposed_to_sandbox": t.exposed_to_sandbox,
            }
            for t in self.app.tool_registry.list()
        ]
        return {"session_id": None, "count": len(tools), "tools": tools, "metadata": metadata}

    def list_sessions(self) -> list[dict[str, Any]]:
        live = []
        with self._lock:
            for sid, s in self._sessions.items():
                live.append(
                    {
                        "session_id": sid,
                        "objective": s.objective,
                        "status": s.status,
                        "kind": "manual" if s.metadata.get("manual") else "automated",
                        "live": True,
                        "updated_at": s.updated_at,
                        "tool_calls": len(s.tool_call_trace),
                    }
                )
        on_disk = []
        if self.sessions_dir.exists():
            for p in sorted(self.sessions_dir.glob("*.json")):
                sid = p.stem
                if any(l["session_id"] == sid for l in live):
                    continue
                try:
                    rec = json.loads(p.read_text(encoding="utf-8"))
                    on_disk.append(
                        {
                            "session_id": rec.get("session_id", sid),
                            "objective": rec.get("objective", ""),
                            "status": rec.get("status", ""),
                            "kind": rec.get("kind", "recorded"),
                            "live": False,
                            "updated_at": rec.get("updated_at"),
                            "tool_calls": len(rec.get("tool_calls") or []),
                        }
                    )
                except Exception:
                    continue
        return live + on_disk

    def export_session(self, session_id: str, out_path: str | Path | None = None) -> dict[str, Any]:
        record = self.get_session_record(session_id)
        if out_path is None:
            out_path = self.exports_dir / f"{session_id}.json"
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
        return {
            "session_id": session_id,
            "path": str(p),
            "format": record.get("format"),
            "messages": len(record.get("messages") or []),
        }

    def replay(
        self, session_id_or_record: str | dict[str, Any], *, execute_tools: bool = False, reset_environment: bool = True
    ) -> dict[str, Any]:
        """Replay a recorded session transcript or re-execute its tool calls live."""
        if isinstance(session_id_or_record, dict):
            record = session_id_or_record
        else:
            record = self.get_session_record(session_id_or_record)
        transcript = replay_transcript(record)
        if not execute_tools:
            return {
                "mode": "transcript",
                "session_id": record.get("session_id"),
                "transcript": transcript,
                "reproducible": transcript["valid"],
            }
        prep = self.reset_environment() if reset_environment else {"ok": True, "method": "skipped"}
        session = self.create_session(
            record.get("objective", ""),
            manual=True,
            metadata={"replay_of": record.get("session_id"), "manual": True},
        )
        comparisons: list[dict[str, Any]] = []
        try:
            msgs = record.get("messages") or []
            for i, m in enumerate(msgs):
                if m.get("role") == "assistant":
                    calls = m.get("tool_calls") or []
                    if calls:
                        out = session.submit_tool_calls(
                            calls,
                            assistant_text=str(m.get("content", "")),
                        )
                        old_results = []
                        # Pair recorded tool messages following this assistant message.
                        for j in range(i + 1, len(msgs)):
                            if msgs[j].get("role") != "tool":
                                break
                            old_results.append(msgs[j])
                            if len(old_results) >= len(calls):
                                break
                        for k, new_res in enumerate(out["results"]):
                            if k < len(old_results):
                                try:
                                    old_payload = json.loads(old_results[k].get("content", "{}"))
                                except Exception:
                                    old_payload = {"raw": old_results[k].get("content")}
                                cmp = compare_tool_results(old_payload, new_res.get("raw") or new_res)
                                cmp.update({"call_index": k, "tool": new_res.get("name")})
                                comparisons.append(cmp)
                    elif m.get("content") and i == len(msgs) - 1:
                        session.submit_text(str(m.get("content", "")))
            return {
                "mode": "live",
                "source_session_id": record.get("session_id"),
                "replay_session_id": session.session_id,
                "initial_reset": prep,
                "transcript": transcript,
                "comparisons": comparisons,
                "all_results_match": all(c.get("match") for c in comparisons),
                "reproducible": bool(transcript["valid"] and all(c.get("match") for c in comparisons)),
                "status": session.status,
            }
        except Exception as exc:
            try:
                session.interrupt(f"replay_error:{exc}")
            except Exception:
                pass
            return {
                "mode": "live",
                "source_session_id": record.get("session_id"),
                "replay_session_id": session.session_id,
                "error": f"{type(exc).__name__}: {exc}",
                "reproducible": False,
                "comparisons": comparisons,
            }

    # ------------------------------------------------------------------ #
    # Environment reset (safe)
    # ------------------------------------------------------------------ #

    def reset_environment(self) -> dict[str, Any]:
        """Reset the environment where safe; refuses automatic physical resets."""
        robot = getattr(self.app, "robot", None)
        if robot is None:
            return {"ok": False, "code": "robot_unavailable", "reason": "No robot or simulation selected."}
        kind = getattr(robot, "kind", "")
        if kind == "simulation" and getattr(self.app, "engine", None) is not None:
            res = self.app.call_tool("reset_simulation", {}, origin="testing")
            return {
                "ok": res.ok,
                "method": "simulation_reset",
                "error": res.error,
                "state": res.data.get("state") if isinstance(res.data, dict) else None,
            }
        return {
            "ok": False,
            "code": "unsupported" if kind == "mock" else "unsafe_reset_refused",
            "kind": kind,
            "reason": (
                "Automatic reset is only implemented for the MuJoCo simulation; physical/mock robots "
                "require explicit human procedures so safety limits/e-stops are never bypassed."
            ),
        }

    # ------------------------------------------------------------------ #
    # Evaluation
    # ------------------------------------------------------------------ #

    def _on_eval_record(self, record: dict[str, Any]) -> None:
        self.last_evaluation = record
        try:
            if record.get("session") is not None:
                self.dataset.add_from_evaluation(record)
        except Exception:  # pragma: no cover - dataset failures must not hide evaluation results
            pass

    def list_scenarios(self) -> list[dict[str, Any]]:
        return list_scenarios()

    def register_scenario(self, scenario: Any, *, replace: bool = False) -> dict[str, Any]:
        register_scenario(scenario, replace=replace)
        return scenario.to_dict()

    def evaluate_scenario(
        self,
        scenario_id: str,
        *,
        provider: Any = None,
        max_iterations: int | None = None,
        record_episode: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run one autonomous attempt at a scenario and record/import the result."""
        return self.tester.run_attempt(
            scenario_id,
            provider=provider,
            max_iterations=max_iterations,
            record_episode=record_episode,
            metadata=metadata,
        )

    def run_evaluation_loop(self, scenario_id: str, **kwargs: Any) -> dict[str, Any]:
        """Run the iterative evaluate/diagnose/fix/reset/repeat loop."""
        return self.loop.run(scenario_id, **kwargs)

    def list_evaluations(self, limit: int = 50) -> list[dict[str, Any]]:
        out = []
        for p in sorted(self.evaluations_dir.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
            if p.name.endswith(".tmp"):
                continue
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                if d.get("format") == "zion_agent.evaluation_run.v1":
                    out.append(
                        {
                            "run_id": d.get("run_id"),
                            "scenario_id": (d.get("scenario") or {}).get("id"),
                            "classification": d.get("classification"),
                            "status": d.get("status"),
                            "started_at": d.get("started_at"),
                            "verified": (d.get("verification") or {}).get("verified"),
                            "outcome": (d.get("verification") or {}).get("outcome"),
                            "diagnosis_component": (d.get("diagnosis") or {}).get("primary_component"),
                        }
                    )
            except Exception:
                continue
            if len(out) >= limit:
                break
        return out

    def get_evaluation(self, run_id: str) -> dict[str, Any]:
        for d in (self.evaluations_dir,):
            p = d / f"{run_id}.json"
            if p.exists():
                return json.loads(p.read_text(encoding="utf-8"))
            p = d / f"{run_id}.json"
            if p.exists():
                return json.loads(p.read_text(encoding="utf-8"))
        # loops
        for p in self.evaluations_dir.glob(f"{run_id}.json"):
            return json.loads(p.read_text(encoding="utf-8"))
        raise POVError("not_found", f"No evaluation record {run_id!r}.")

    # ------------------------------------------------------------------ #
    # Dataset convenience
    # ------------------------------------------------------------------ #

    def add_training_sample(
        self,
        session_id: str,
        *,
        verification: dict[str, Any] | None = None,
        classification: str | None = None,
        episode_id: str | None = None,
    ) -> dict[str, Any]:
        record = self.get_session_record(session_id)
        return self.dataset.add_sample(
            record,
            verification=verification,
            classification=classification,
            episode_id=episode_id,
            source="manual_export",
        )

    def export_dataset(self, out_dir: str | Path | None = None) -> dict[str, Any]:
        target = Path(out_dir) if out_dir else self.exports_dir / time.strftime("dataset_%Y%m%d_%H%M%S")
        manifest = self.dataset.export_all(target, recorder=getattr(self.app, "recorder", None))
        self.app.events.publish(
            self.app.make_event(
                "dataset.exported",
                {
                    "out_dir": str(target),
                    "total": (manifest.get("counts") or {}).get("total"),
                    "suitable_for_training": (manifest.get("counts") or {}).get("suitable_for_training"),
                    "format": manifest.get("format"),
                },
                "dataset",
            )
        )
        return manifest

    # ------------------------------------------------------------------ #
    # Logs / source inspection (read-only, bounded)
    # ------------------------------------------------------------------ #

    def logs(
        self, session_id: str | None = None, *, limit: int = 200, kind_prefix: str | None = None
    ) -> dict[str, Any]:
        events = []
        try:
            for ev in self.app.events.history():
                if kind_prefix and not ev.kind.startswith(kind_prefix):
                    continue
                events.append(
                    {"ts": ev.ts, "kind": ev.kind, "source": ev.source, "session_id": ev.session_id, "data": ev.data}
                )
        except Exception:
            pass
        events = events[-int(limit) :]
        session_trace = None
        if session_id:
            try:
                rec = self.get_session_record(session_id)
                session_trace = {
                    "session_id": session_id,
                    "status": rec.get("status"),
                    "objective": rec.get("objective"),
                    "tool_calls": [
                        {
                            "turn_index": t.get("turn_index"),
                            "id": t.get("id"),
                            "name": t.get("name"),
                            "arguments": t.get("arguments"),
                            "ok": t.get("ok"),
                            "error": t.get("error"),
                            "duration_ms": t.get("duration_ms"),
                        }
                        for t in rec.get("tool_calls") or []
                    ],
                }
            except Exception as exc:
                session_trace = {"error": str(exc)}
        return {
            "events": events,
            "session_trace": session_trace,
            "event_store_path": str(Path(self.app.data_dir) / "zion_agent.db"),
        }

    def read_project_file(self, relative_path: str, *, max_bytes: int = 200_000) -> dict[str, Any]:
        """Read-only project source/config inspection for OpenCode (path traversal blocked)."""
        root = Path(__file__).resolve().parents[3]
        rel = str(relative_path or "").strip()
        if not rel or rel.startswith("/") or ".." in Path(rel).parts:
            raise POVError("invalid_path", "Path must be a relative path inside the project (no .. or absolute).")
        target = (root / rel).resolve()
        try:
            target.relative_to(root.resolve())
        except ValueError:
            raise POVError("invalid_path", "Path escapes the project root.")
        allowed_prefixes = ("src/", "docs/", "scripts/", "tests/", "config/")
        if not (rel.startswith(allowed_prefixes) or rel in ("README.md", "AGENTS.md", "pyproject.toml")):
            raise POVError("forbidden_path", "Only project source/docs/config/test files are readable here.")
        if not target.is_file():
            raise POVError("not_found", f"File {rel!r} does not exist.")
        raw = target.read_bytes()
        truncated = len(raw) > max_bytes
        text = raw[:max_bytes].decode("utf-8", errors="replace")
        # Never expose credential values; config stores env var names only, but redact common patterns.
        return {"path": rel, "size_bytes": len(raw), "truncated": truncated, "content": _redact_text(text)}

    def search_source(self, query: str, *, roots: list[str] | None = None, limit: int = 50) -> dict[str, Any]:
        """Read-only text search across project source/docs for harness investigation."""
        root = Path(__file__).resolve().parents[3]
        q = str(query or "").strip()
        if len(q) < 2:
            raise POVError("invalid_arguments", "query must be at least 2 characters.")
        search_roots = roots or ["src/zion_agent", "docs", "tests", "scripts"]
        allowed_prefixes = ("src/", "docs/", "scripts/", "tests/", "config/")
        for rel in search_roots:
            if str(rel).startswith("/") or ".." in Path(rel).parts:
                raise POVError("invalid_path", f"Search root {rel!r} must be a relative project path.")
            if not (str(rel).startswith(allowed_prefixes) or rel in ("README.md", "AGENTS.md")):
                raise POVError("forbidden_path", f"Search root {rel!r} is not an allowed source/docs/test path.")
        hits: list[dict[str, Any]] = []
        for rel in search_roots:
            target = (root / rel).resolve()
            try:
                target.relative_to(root.resolve())
            except ValueError:
                continue
            files = (
                [target]
                if target.is_file()
                else (sorted(target.rglob("*.py")) + sorted(target.rglob("*.md")) if target.exists() else [])
            )
            for fp in files:
                if len(hits) >= limit:
                    break
                try:
                    lines = fp.read_text(encoding="utf-8", errors="ignore").splitlines()
                except Exception:
                    continue
                for i, line in enumerate(lines, 1):
                    if q.lower() in line.lower():
                        hits.append(
                            {"file": str(fp.relative_to(root)), "line": i, "text": _redact_text(line.strip()[:300])}
                        )
                        if len(hits) >= limit:
                            break
        return {"query": q, "roots": search_roots, "count": len(hits), "hits": hits}

    # ------------------------------------------------------------------ #
    # OpenCode HTTP API lifecycle
    # ------------------------------------------------------------------ #

    def start_api(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 8770,
        token: str | None = None,
        token_env: str = "ZION_AGENT_TESTING_TOKEN",
    ) -> dict[str, Any]:
        from .opencode_api import OpenCodeAPIServer

        if self._api_server is not None:
            return self._api_server.status()
        self._api_server = OpenCodeAPIServer(self, host=host, port=port, token=token, token_env=token_env)
        self._api_server.start()
        return self._api_server.status()

    def stop_api(self) -> dict[str, Any]:
        if self._api_server is None:
            return {"running": False}
        st = self._api_server.stop()
        self._api_server = None
        return st

    def api_status(self) -> dict[str, Any]:
        if self._api_server is None:
            return {"running": False}
        return self._api_server.status()

    def close(self) -> None:
        try:
            self.stop_api()
        except Exception:  # pragma: no cover
            pass
        try:
            self.observations.close()
        except Exception:  # pragma: no cover
            pass
        try:
            self.dataset.close()
        except Exception:  # pragma: no cover
            pass


def compare_tool_results(old: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    """Compare recorded and replayed tool result payloads ignoring volatile fields."""
    volatile = {
        "duration_ms",
        "started_at",
        "finished_at",
        "ts",
        "timestamp",
        "frame_id",
        "saved_path",
        "overlay_path",
        "source_image_path",
        "npy_path",
        "request_id",
        "camera_frame_id",
        "latency_ms",
        "duration_s",
        "elapsed_s",
        "time",
    }

    def norm(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: norm(v) for k, v in sorted(obj.items()) if k not in volatile}
        if isinstance(obj, list):
            return [norm(v) for v in obj]
        return obj

    old_ok = old.get("ok")
    new_ok = new.get("ok")
    old_err = (old.get("error") or {}).get("code") if isinstance(old.get("error"), dict) else old.get("error")
    new_err = (new.get("error") or {}).get("code") if isinstance(new.get("error"), dict) else new.get("error")
    a = norm(old.get("data"))
    b = norm(new.get("data"))
    matching = (old_ok == new_ok) and (old_err == new_err) and (a == b)
    return {
        "match": bool(matching),
        "old_ok": old_ok,
        "new_ok": new_ok,
        "old_error_code": old_err,
        "new_error_code": new_err,
        "data_equal_excluding_volatile_fields": a == b,
        "mismatch_summary": "" if matching else _diff_keys(a, b),
    }


def _diff_keys(a: Any, b: Any) -> str:
    if isinstance(a, dict) and isinstance(b, dict):
        keys = sorted(set(a) | set(b))
        diffs = [k for k in keys if a.get(k) != b.get(k)]
        return f"data keys differ: {diffs[:12]}"
    return "data payload differs"


def _readable_from_record(record: dict[str, Any]) -> str:
    lines: list[str] = []
    for i, m in enumerate(record.get("messages") or []):
        lines.append(f"===== message[{i}] role={m.get('role')} =====")
        if m.get("name"):
            lines.append(f"name: {m['name']}")
        if m.get("tool_call_id"):
            lines.append(f"tool_call_id: {m['tool_call_id']}")
        lines.append(str(m.get("content", "")))
        for c in m.get("tool_calls") or []:
            lines.append(f"tool_call id={c.get('id')} name={c.get('name')} arguments={json_dumps(c.get('arguments'))}")
        for im in m.get("images") or []:
            lines.append(
                f"[image media_type={im.get('media_type')} kind={im.get('kind', '')} path={im.get('path', '')}]"
            )
    return "\n".join(lines)


def _redact_text(text: str) -> str:
    import os
    import re

    out = text
    # Redact explicit env var values (never config, which stores names only).
    for env_name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "PICOVOICE_ACCESS_KEY", "ZION_AGENT_TESTING_TOKEN"):
        val = os.environ.get(env_name)
        if val and len(val) >= 6:
            out = out.replace(val, "<redacted>")
    out = re.sub(r"(sk-[A-Za-z0-9_\-]{8,})", "<redacted>", out)
    out = re.sub(r"(?i)(api[_-]?key\s*[=:]\s*['\"]?)([^'\"\s,}]+)", r"\1<redacted>", out)
    return out
