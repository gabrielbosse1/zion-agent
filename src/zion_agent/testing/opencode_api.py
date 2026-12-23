"""Local HTTP API exposing the testing/inspection environment to OpenCode.

Security & scope:
    * binds ``127.0.0.1`` by default,
    * optional bearer-token authentication (``token`` or environment variable),
    * tool execution only through the POV session -> production ToolRegistry
      (validation, safety gates, e-stops, workspace/velocity/collision limits),
    * no direct robot/motor commands, no ground-truth coordinates/poses,
      no config mutation, no arbitrary file writes; source access is read-only
      and confined to project source/docs/config/tests with credential redaction.

Endpoints are documented in ``docs/testing_pov.md``.
"""

from __future__ import annotations

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from .interaction import POVError
from .observations import ObservationError
from .training_data import TrainingDatasetError


class OpenCodeAPIServer:
    """Threaded local HTTP server wrapping :class:`TestingManager`."""

    def __init__(
        self,
        manager: Any,
        *,
        host: str = "127.0.0.1",
        port: int = 8770,
        token: str | None = None,
        token_env: str = "ZION_AGENT_TESTING_TOKEN",
    ):
        self.manager = manager
        self.host = host or "127.0.0.1"
        self.requested_port = int(port)
        self.port = int(port)
        self.token = token if token is not None else os.environ.get(token_env, "")
        self.token_env = token_env
        self._httpd: Any = None
        self._thread: threading.Thread | None = None
        self._lock = threading.RLock()
        self.started_at = 0.0

    def start(self) -> dict[str, Any]:
        with self._lock:
            if self._httpd is not None:
                return self.status()
            server_self = self

            class Handler(_APIHandler):
                manager_ref = server_self.manager
                token_ref = server_self.token

            try:
                self._httpd = ThreadingHTTPServer((self.host, self.requested_port), Handler)
            except OSError as exc:
                raise POVError("api_bind_failed", f"Could not bind {self.host}:{self.requested_port}: {exc}") from exc
            self.port = int(self._httpd.server_address[1])
            self.started_at = __import__("time").time()
            self._thread = threading.Thread(
                target=self._httpd.serve_forever,
                kwargs={"poll_interval": 0.1},
                name="zion_agent-testing-api",
                daemon=True,
            )
            self._thread.start()
            return self.status()

    def stop(self) -> dict[str, Any]:
        with self._lock:
            httpd = self._httpd
            self._httpd = None
        if httpd is not None:
            try:
                httpd.shutdown()
                httpd.server_close()
            except Exception:  # pragma: no cover
                pass
        return {"running": False, "host": self.host, "port": self.port}

    def status(self) -> dict[str, Any]:
        return {
            "running": self._httpd is not None,
            "host": self.host,
            "port": self.port,
            "base_url": f"http://{self.host}:{self.port}",
            "token_required": bool(self.token),
            "token_env": self.token_env,
            "scope": "testing/inspection only; tool execution uses production validation/safety; no ground truth",
        }


class _APIHandler(BaseHTTPRequestHandler):
    manager_ref: Any = None
    token_ref: str = ""
    protocol_version = "HTTP/1.1"

    # -- plumbing ----------------------------------------------------------- #

    def log_message(self, fmt: str, *args: Any) -> None:  # keep logs quiet
        return

    def _authorized(self) -> bool:
        if not self.token_ref:
            return True
        auth = self.headers.get("Authorization", "")
        return auth == f"Bearer {self.token_ref}"

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload, default=str, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(self, status: int, data: bytes, media_type: str, meta: dict[str, Any] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", media_type)
        self.send_header("Content-Length", str(len(data)))
        if meta:
            self.send_header("X-Zion-Agent-Meta", json.dumps(meta, default=str)[:1500])
        self.end_headers()
        self.wfile.write(data)

    def _error(self, status: int, code: str, message: str, details: dict[str, Any] | None = None) -> None:
        self._send_json(status, {"ok": False, "error": {"code": code, "message": message, "details": details or {}}})

    def _body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        if length > 4 * 1024 * 1024:
            raise POVError("payload_too_large", "Request body exceeds 4 MiB.")
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise POVError("invalid_json", f"Request body is not valid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise POVError("invalid_arguments", "Request body must be a JSON object.")
        return data

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Allow", "GET, POST, OPTIONS")
        self.end_headers()

    def do_GET(self) -> None:
        self._dispatch("GET")

    def do_POST(self) -> None:
        self._dispatch("POST")

    def _dispatch(self, method: str) -> None:
        try:
            if not self._authorized():
                self._error(401, "unauthorized", "Missing or invalid bearer token.")
                return
            self._route(method)
        except POVError as exc:
            status = (
                404
                if exc.code in ("not_found", "unknown_tool")
                else (
                    400
                    if exc.code
                    in (
                        "invalid_arguments",
                        "invalid_json",
                        "invalid_path",
                        "invalid_objective",
                        "session_active",
                        "session_not_started",
                        "payload_too_large",
                        "forbidden_path",
                    )
                    else 409
                )
            )
            self._error(status, exc.code, exc.message, exc.details)
        except ObservationError as exc:
            status = 404 if exc.code in ("not_found", "unavailable") else 400
            self._error(status, exc.code, exc.message, exc.details)
        except TrainingDatasetError as exc:
            status = 404 if exc.code == "not_found" else 400
            self._error(status, exc.code, exc.message, exc.details)
        except KeyError as exc:
            self._error(404, "not_found", str(exc))
        except Exception as exc:  # pragma: no cover - defensive structured error
            import logging

            logging.getLogger(__name__).exception("Testing API error")
            self._error(500, "internal_error", f"{type(exc).__name__}: {exc}")

    # -- routes ------------------------------------------------------------- #

    def _route(self, method: str) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        q = {k: v[-1] for k, v in parse_qs(parsed.query).items()}
        mgr = self.manager_ref
        parts = [p for p in path.split("/") if p]

        if method == "GET" and path == "/":
            self._send_json(
                200,
                {
                    "ok": True,
                    "service": "zion_agent-testing-api",
                    "version": 1,
                    "note": "Testing/inspection API. Model-facing context, tool execution via production pipeline, "
                    "no simulated ground truth, no safety bypass.",
                    "endpoints": [
                        "GET /status",
                        "GET /simulation",
                        "GET /tools",
                        "GET /scenarios",
                        "GET /sessions",
                        "POST /sessions",
                        "GET /sessions/{id}",
                        "GET /sessions/{id}/context",
                        "GET /sessions/{id}/messages",
                        "GET /sessions/{id}/tools",
                        "GET /sessions/{id}/observations",
                        "GET /sessions/{id}/policies",
                        "GET /sessions/{id}/logs",
                        "GET /sessions/{id}/export",
                        "POST /sessions/{id}/response",
                        "POST /sessions/{id}/tool_calls",
                        "POST /sessions/{id}/tools/execute",
                        "POST /sessions/{id}/interrupt",
                        "POST /sessions/{id}/reset",
                        "POST /sessions/{id}/replay",
                        "POST /environment/reset",
                        "GET /observations",
                        "GET /observations/{id}",
                        "GET /observations/{id}/asset/{kind}",
                        "GET /observations/{id}/pointcloud",
                        "POST /evaluate",
                        "POST /evaluate/loop",
                        "GET /evaluations",
                        "GET /evaluations/{run_id}",
                        "GET /dataset/samples",
                        "GET /dataset/samples/{id}",
                        "POST /dataset/samples",
                        "POST /dataset/samples/{id}/review",
                        "GET /dataset/samples/{id}/reviews",
                        "POST /dataset/export",
                        "GET /attempts",
                        "POST /attempts/start",
                        "POST /attempts/stop",
                        "GET /logs",
                        "GET /source",
                        "GET /source/search",
                    ],
                },
            )
            return

        if method == "GET" and path == "/status":
            self._send_json(
                200,
                {
                    "ok": True,
                    "harness": mgr.app.environment_snapshot(),
                    "testing_sessions": len(mgr.list_sessions()),
                    "scenarios": len(mgr.list_scenarios()),
                    "api": mgr.api_status(),
                    "simulation": {
                        **(
                            {
                                k: v
                                for k, v in mgr.app.simulation_snapshot().items()
                                if k in ("generation", "kind", "source", "connected", "scene", "robot_id")
                            }
                            if hasattr(mgr.app, "simulation_snapshot")
                            else {}
                        ),
                    },
                    "safety": {
                        "check_collisions": bool(mgr.app.config.safety.check_collisions),
                        "require_collision_model_for_cartesian": bool(
                            mgr.app.config.safety.require_collision_model_for_cartesian
                        ),
                    },
                    "note": "No simulator ground-truth object coordinates are exposed by this testing API.",
                },
            )
            return

        if method == "GET" and path == "/simulation":
            snap = mgr.app.simulation_snapshot() if hasattr(mgr.app, "simulation_snapshot") else {}
            self._send_json(
                200,
                {
                    "ok": True,
                    "simulation": snap,
                    "viewer_sync": {
                        "single_instance": True,
                        "observer_and_pov_source": "app.engine (same instance used by robot/tools)",
                        "drive_via": [
                            "POST /sessions",
                            "POST /sessions/{id}/tools/execute",
                            "POST /sessions/{id}/tool_calls",
                            "POST /environment/reset",
                        ],
                    },
                    "note": "Read-only non-privileged simulation/viewer state. Driving uses the production POV/tool pipeline.",
                },
            )
            return
        if method == "GET" and path == "/tools":
            self._send_json(200, {"ok": True, **mgr.tools(q.get("session_id"))})
            return
        if method == "GET" and path == "/scenarios":
            self._send_json(200, {"ok": True, "scenarios": mgr.list_scenarios()})
            return

        if method == "GET" and path == "/sessions":
            self._send_json(200, {"ok": True, "sessions": mgr.list_sessions()})
            return
        if method == "POST" and path == "/sessions":
            body = self._body()
            objective = str(body.get("objective", ""))
            take_over = bool(body.get("take_over", False))
            session = mgr.create_session(
                objective,
                take_over=take_over,
                session_id=body.get("session_id"),
                manual=bool(body.get("manual", True)),
                metadata=body.get("metadata") if isinstance(body.get("metadata"), dict) else None,
            )
            self._send_json(
                201,
                {
                    "ok": True,
                    "session_id": session.session_id,
                    "status": session.status,
                    "objective": session.objective,
                    "context": mgr.snapshot(session.session_id),
                },
            )
            return
        if len(parts) >= 2 and parts[0] == "sessions":
            sid = parts[1]
            if method == "GET" and len(parts) == 2:
                self._send_json(200, {"ok": True, "context": mgr.snapshot(sid)})
                return
            if method == "GET" and len(parts) == 3 and parts[2] == "context":
                snap = mgr.snapshot(sid)
                if q.get("model_only") in ("1", "true"):
                    self._send_json(200, {"ok": True, "model_facing": snap["model_facing"]})
                else:
                    self._send_json(200, {"ok": True, **snap})
                return
            if method == "GET" and len(parts) == 3 and parts[2] == "messages":
                rec = mgr.get_session_record(sid)
                snap = mgr.snapshot(sid)
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "session_id": sid,
                        "messages": rec.get("messages") or [],
                        "system_prompts": rec.get("system_prompts") or [],
                        "readable_transcript": snap["inspection_only"].get("readable_transcript"),
                    },
                )
                return
            if method == "GET" and len(parts) == 3 and parts[2] == "tools":
                self._send_json(200, {"ok": True, **mgr.tools(sid)})
                return
            if method == "GET" and len(parts) == 3 and parts[2] == "observations":
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "observations": mgr.observations.list(sid),
                        "timeline": mgr.observations.timeline(sid),
                    },
                )
                return
            if method == "GET" and len(parts) == 3 and parts[2] == "policies":
                snap = mgr.snapshot(sid)
                self._send_json(200, {"ok": True, "policies": snap["inspection_only"].get("policies") or []})
                return
            if method == "GET" and len(parts) == 3 and parts[2] == "logs":
                self._send_json(
                    200, {"ok": True, **mgr.logs(sid, limit=int(q.get("limit", 200)), kind_prefix=q.get("kind_prefix"))}
                )
                return
            if method == "GET" and len(parts) == 3 and parts[2] == "export":
                rec = mgr.get_session_record(sid)
                self._send_json(200, {"ok": True, "session": rec})
                return
            if method == "POST" and len(parts) == 3 and parts[2] == "response":
                out = mgr.submit_response(sid, self._body())
                self._send_json(200, {"ok": True, "result": out, "context": mgr.snapshot(sid)})
                return
            if method == "POST" and len(parts) == 3 and parts[2] == "tool_calls":
                body = self._body()
                calls = body.get("calls", body.get("tool_calls"))
                if not isinstance(calls, list):
                    raise POVError("invalid_arguments", "Body must contain a 'tool_calls'/'calls' list.")
                out = mgr.submit_tool_calls(sid, calls, assistant_text=str(body.get("text", "")))
                self._send_json(200, {"ok": True, "result": out, "context": mgr.snapshot(sid)})
                return
            if method == "POST" and len(parts) == 4 and parts[2] == "tools" and parts[3] == "execute":
                body = self._body()
                out = mgr.execute_tool(
                    sid,
                    str(body.get("name", "")),
                    body.get("arguments") if isinstance(body.get("arguments"), dict) else {},
                )
                self._send_json(200, {"ok": True, "tool_result": out})
                return
            if method == "POST" and len(parts) == 3 and parts[2] == "interrupt":
                body = self._body()
                self._send_json(200, {"ok": True, **mgr.interrupt(sid, str(body.get("reason", "operator_interrupt")))})
                return
            if method == "POST" and len(parts) == 3 and parts[2] == "reset":
                body = self._body()
                self._send_json(
                    200,
                    {
                        "ok": True,
                        **mgr.reset_session(sid, body.get("objective"), take_over=bool(body.get("take_over", False))),
                    },
                )
                return
            if method == "POST" and len(parts) == 3 and parts[2] == "replay":
                body = self._body()
                out = mgr.replay(
                    sid,
                    execute_tools=bool(body.get("execute_tools", False)),
                    reset_environment=bool(body.get("reset_environment", True)),
                )
                self._send_json(200, {"ok": True, **out})
                return

        if method == "POST" and path == "/environment/reset":
            out = mgr.reset_environment()
            self._send_json(200 if out.get("ok") else 409, {"ok": bool(out.get("ok")), **out})
            return

        if method == "GET" and path == "/observations":
            self._send_json(
                200,
                {
                    "ok": True,
                    "observations": mgr.observations.list(
                        q.get("session_id"),
                        camera=q.get("camera"),
                        tool=q.get("tool"),
                        include_raw=q.get("raw") in ("1", "true"),
                    ),
                },
            )
            return
        if len(parts) >= 2 and parts[0] == "observations":
            oid = parts[1]
            if method == "GET" and len(parts) == 2:
                self._send_json(200, {"ok": True, "observation": mgr.observations.get(oid)})
                return
            if method == "GET" and len(parts) == 4 and parts[2] == "asset":
                kind = parts[3]
                mask_index = (
                    int(q["mask"])
                    if q.get("mask") is not None
                    else (int(q["mask_index"]) if q.get("mask_index") is not None else None)
                )
                selected = None
                if q.get("masks"):
                    selected = [int(x) for x in q["masks"].split(",") if x.strip() != ""]
                data, media, meta = mgr.observations.asset_bytes(
                    oid, kind, mask_index=mask_index, selected_masks=selected
                )
                self._send_bytes(200, data, media, meta)
                return
            if method == "GET" and len(parts) == 3 and parts[2] == "pointcloud":
                out = mgr.observations.pointcloud(
                    oid, max_points=int(q.get("max_points", 5000)), stride=int(q.get("stride", 1))
                )
                self._send_json(200, {"ok": True, **out})
                return

        if method == "POST" and path == "/evaluate":
            body = self._body()
            if not body.get("scenario_id"):
                raise POVError("invalid_arguments", "scenario_id is required.")
            res = mgr.evaluate_scenario(
                str(body["scenario_id"]),
                max_iterations=body.get("max_iterations"),
                record_episode=bool(body.get("record_episode", False)),
                metadata={
                    "via": "opencode_api",
                    **(body.get("metadata") if isinstance(body.get("metadata"), dict) else {}),
                },
            )
            self._send_json(200, {"ok": True, "evaluation": res})
            return
        if method == "POST" and path == "/evaluate/loop":
            body = self._body()
            if not body.get("scenario_id"):
                raise POVError("invalid_arguments", "scenario_id is required.")
            res = mgr.run_evaluation_loop(
                str(body["scenario_id"]),
                max_attempts=int(body.get("max_attempts", 2)),
                max_iterations=body.get("max_iterations"),
                record_episode=bool(body.get("record_episode", False)),
                authorize_fix=False,
                fix_handler=None,
            )
            self._send_json(200, {"ok": True, "loop": res})
            return
        if method == "GET" and path == "/evaluations":
            self._send_json(200, {"ok": True, "evaluations": mgr.list_evaluations(limit=int(q.get("limit", 50)))})
            return
        if method == "GET" and len(parts) == 2 and parts[0] == "evaluations":
            self._send_json(200, {"ok": True, "evaluation": mgr.get_evaluation(parts[1])})
            return

        if method == "GET" and path == "/attempts":
            self._send_json(
                200,
                {
                    "ok": True,
                    "attempts": mgr.list_attempts(q.get("task_id")),
                    "active": [r.summary() for r in mgr.active_attempt_recorders()],
                },
            )
            return
        if method == "POST" and path == "/attempts/start":
            body = self._body()
            task_id = str(body.get("task_id") or "").strip()
            if not task_id:
                raise POVError("invalid_arguments", "task_id is required.")
            rec = mgr.start_attempt_recording(
                task_id,
                attempt=body.get("attempt"),
                session_id=body.get("session_id"),
                objective=body.get("objective"),
                fps=float(body["fps"]) if body.get("fps") else None,
                mode=str(body.get("mode", "Idle")),
                mode_lock=bool(body.get("mode_lock", False)),
            )
            self._send_json(200, {"ok": True, "recorder": rec.summary()})
            return
        if method == "POST" and path == "/attempts/stop":
            body = self._body()
            summary = mgr.stop_attempt_recording(
                task_id=body.get("task_id"),
                verification=body.get("verification") if isinstance(body.get("verification"), dict) else None,
                diagnosis=body.get("diagnosis") if isinstance(body.get("diagnosis"), dict) else None,
                privileged=body.get("privileged") if isinstance(body.get("privileged"), dict) else None,
            )
            self._send_json(200, {"ok": True, "attempt": summary})
            return
        if method == "GET" and path == "/dataset/samples":
            filt = {}
            if q.get("confirmation_status"):
                filt["confirmation_status"] = q["confirmation_status"]
            if q.get("suitable") is not None:
                filt["suitable"] = q["suitable"] in ("1", "true")
            self._send_json(200, {"ok": True, "samples": mgr.dataset.list_samples(**filt)})
            return
        if method == "POST" and path == "/dataset/samples":
            body = self._body()
            if not body.get("session_id"):
                raise POVError("invalid_arguments", "session_id is required.")
            sample = mgr.add_training_sample(
                str(body["session_id"]),
                verification=body.get("verification") if isinstance(body.get("verification"), dict) else None,
                classification=body.get("classification"),
                episode_id=body.get("episode_id"),
            )
            self._send_json(201, {"ok": True, "sample": sample})
            return
        if len(parts) >= 3 and parts[0] == "dataset" and parts[1] == "samples":
            sample_id = parts[2]
            if method == "GET" and len(parts) == 3:
                s = mgr.dataset.get_sample(sample_id)
                if s is None:
                    raise POVError("not_found", f"Unknown sample {sample_id!r}.")
                self._send_json(200, {"ok": True, "sample": s})
                return
            if method == "GET" and len(parts) == 4 and parts[3] == "reviews":
                self._send_json(200, {"ok": True, "reviews": mgr.dataset.get_reviews(sample_id)})
                return
            if method == "POST" and len(parts) == 4 and parts[3] == "review":
                body = self._body()
                out = mgr.dataset.review(
                    sample_id,
                    reviewer=str(body.get("reviewer", "")),
                    decision=str(body.get("decision", "")),
                    notes=str(body.get("notes", "")),
                    labels=body.get("labels") if isinstance(body.get("labels"), list) else None,
                    corrections=body.get("corrections") if isinstance(body.get("corrections"), dict) else None,
                )
                self._send_json(200, {"ok": True, "sample": out})
                return
        if method == "POST" and path == "/dataset/export":
            body = self._body()
            out = mgr.export_dataset(body.get("out_dir"))
            self._send_json(200, {"ok": True, "export": out})
            return

        if method == "GET" and path == "/logs":
            self._send_json(
                200,
                {
                    "ok": True,
                    **mgr.logs(q.get("session_id"), limit=int(q.get("limit", 200)), kind_prefix=q.get("kind_prefix")),
                },
            )
            return
        if method == "GET" and path == "/source":
            if not q.get("path"):
                raise POVError("invalid_arguments", "path query parameter is required.")
            self._send_json(200, {"ok": True, **mgr.read_project_file(q["path"])})
            return
        if method == "GET" and path == "/source/search":
            out = mgr.search_source(
                q.get("q", ""),
                roots=[r for r in q.get("roots", "").split(",") if r] or None,
                limit=int(q.get("limit", 50)),
            )
            self._send_json(200, {"ok": True, **out})
            return

        self._error(404, "not_found", f"No route for {method} {path}.")
