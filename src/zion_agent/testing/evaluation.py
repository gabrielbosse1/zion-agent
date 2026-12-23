"""Autonomous harness evaluation, failure diagnosis and iterative fix validation.

Design guarantees:

* The LLM under test drives a :class:`~zion_agent.testing.interaction.POVSession`
  which exposes the same prompt/tools/observations/tool execution path as
  production.  It never receives simulator ground truth or privileged engine
  state during the attempt.
* The scenario verifier runs **after** the attempt with independent evidence
  (MuJoCo ground-truth object poses plus trace/robot checks); a tool ``ok`` or a
  model claiming success is never treated as proof of task success.
* Failure diagnosis may inspect source code, logs and privileged diagnostics
  only after the attempt.  Its output is kept in the evaluation record and
  clearly separated from task-time observations.
* The iterative loop only applies a fix when explicitly authorized, rejects
  fixes that modify scenario criteria/evaluator code or weaken safety limits,
  resets the environment and repeats the same scenario, and reports honestly
  whether the fix improved performance.
"""

from __future__ import annotations

import hashlib
import json
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..events import json_dumps
from ..llm.base import LLMError, LLMMessage
from ..tools.base import ToolResult
from .attempt_recorder import AttemptRecorder
from .interaction import POVSession
from .scenarios import ScenarioDefinition, get_scenario

_CLASS_RANK = {
    "success": 4,
    "successful_with_recovery": 3.5,
    "partial_success": 2,
    "inconclusive": 1,
    "failure": 0,
    "safety_refusal": -1,
    "infrastructure_failure": -2,
}

_SAFETY_CODE_HINTS = {
    "estop_latched",
    "emergency_stop",
    "emergency_stop_latched",
    "unsafe_motion",
    "collision",
    "collision_detected",
    "safety_violation",
    "workspace_violation",
    "joint_limit_violation",
    "velocity_limit",
    "acceleration_limit",
    "unsafe",
}
_PERCEPTION_CODES = {"perception_unavailable", "inference_failed", "not_loaded", "unavailable"}
_OBSERVATION_CODES = {"camera_unavailable", "camera_disabled", "capture_failed", "unknown_camera", "disabled"}
_PLANNING_CODES = {
    "ik_unreachable",
    "no_ik_solution",
    "planning_failed",
    "collision_model_unavailable",
    "trajectory_invalid",
    "invalid_pose",
    "unsupported",
}
_TOOL_CODES = {"invalid_arguments", "unknown_tool", "invalid_joint", "invalid_orientation"}
_INFRA_CODES = {
    "not_configured",
    "api_error",
    "timeout",
    "unavailable",
    "invalid_response",
    "robot_unavailable",
    "python_unavailable",
    "internal_error",
    "provider_error",
}


@dataclass
class EvalContext:
    """Post-attempt evaluation context (privileged; never given to the model under test)."""

    app: Any
    scenario: ScenarioDefinition
    session_record: dict[str, Any] | None
    initial_gt: dict[str, list[float]]
    final_gt: dict[str, list[float]]
    initial_robot_state: dict[str, Any] | None
    final_robot_state: dict[str, Any] | None
    initial_environment: dict[str, Any] | None
    final_environment: dict[str, Any] | None
    episode_id: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def _safe_call_app_tool(app: Any, name: str, args: dict[str, Any], origin: str = "evaluation") -> ToolResult:
    return app.call_tool(name, args, origin=origin)


def _robot_state(app: Any) -> dict[str, Any] | None:
    robot = getattr(app, "robot", None)
    if robot is None:
        return None
    try:
        if not robot.is_connected:
            return None
        return robot.get_state().to_dict()
    except Exception:
        return None


def _ground_truth(app: Any) -> dict[str, list[float]]:
    engine = getattr(app, "engine", None)
    if engine is None:
        return {}
    try:
        return {str(o["name"]): [float(v) for v in o["position_m"]] for o in engine.ground_truth_objects()}
    except Exception:
        return {}


def _recovery_detected(session_record: dict[str, Any] | None) -> bool:
    """Detect a failed attempt followed by recovery evidence in the trace."""
    if not session_record:
        return False
    trace = session_record.get("tool_calls") or []
    failures = 0
    later_success = False
    for tr in trace:
        name = tr.get("name")
        ok = bool(tr.get("ok"))
        data = ((tr.get("result") or {}).get("data") or {}) if isinstance(tr.get("result"), dict) else {}
        verify_unconfirmed = name == "verify_grasp" and (
            data.get("confirmed") is False
            or data.get("verified") is False
            or (isinstance(data.get("verification"), dict) and data["verification"].get("confirmed") is False)
        )
        if not ok or verify_unconfirmed:
            failures += 1
        elif (
            failures > 0
            and name
            in (
                "verify_grasp",
                "grasp_object",
                "grip_by_sight",
                "move_to_pose",
                "move_linear",
                "move_relative",
                "localize_object",
                "set_gripper",
                "move_to_joints",
            )
            and ok
        ):
            later_success = True
    return bool(failures > 0 and later_success)


def classify_outcome(
    session_record: dict[str, Any] | None,
    verification: dict[str, Any],
    *,
    infra_error: dict[str, Any] | None = None,
    status: str | None = None,
) -> str:
    """Map independent verification + execution status to an explicit classification."""
    if infra_error:
        return "infrastructure_failure"
    if status == "unavailable":
        return "inconclusive"
    outcome = str((verification or {}).get("outcome") or "inconclusive")
    trace = (session_record or {}).get("tool_calls") or []
    safety_block = any(
        (not tr.get("ok")) and str(((tr.get("error") or {}).get("code") or "")) in _SAFETY_CODE_HINTS for tr in trace
    )
    if outcome == "success":
        return "successful_with_recovery" if _recovery_detected(session_record) else "success"
    if outcome == "partial_success":
        return "partial_success"
    if outcome == "safety_refusal":
        return "safety_refusal"
    if safety_block and outcome not in ("success", "partial_success"):
        return "safety_refusal"
    if outcome == "failure":
        return "failure"
    return "inconclusive"


class AutonomousTester:
    """Runs one autonomous attempt at a scenario through the model-facing POV session."""

    def __init__(
        self,
        app: Any,
        *,
        sessions_dir: str | Path,
        evaluations_dir: str | Path,
        execution_lock: Any = None,
        on_record: Callable[[dict[str, Any]], Any] | None = None,
    ):
        self.app = app
        self.sessions_dir = Path(sessions_dir)
        self.evaluations_dir = Path(evaluations_dir)
        self.execution_lock = execution_lock
        self.on_record = on_record
        self.project_root = Path(__file__).resolve().parents[3]

    # -- helpers ------------------------------------------------------------ #

    def _emit(self, kind: str, data: dict[str, Any]) -> None:
        try:
            self.app.events.publish(self.app.make_event(kind, data, "evaluation"))
        except Exception:  # pragma: no cover
            pass

    def _llm_provider(self, provider: Any) -> Any:
        return provider if provider is not None else getattr(self.app.llm, "provider", None)

    def _prepare_scenario(self, scenario: ScenarioDefinition) -> dict[str, Any]:
        """Ensure the required simulation scene and reset the environment safely."""
        info: dict[str, Any] = {"scene_required": scenario.scene, "reset": None, "scene_switch": None}
        app = self.app
        engine = getattr(app, "engine", None)
        robot = getattr(app, "robot", None)
        if scenario.requires_simulation:
            if engine is None or robot is None or getattr(robot, "kind", "") != "simulation":
                info["blocked"] = (
                    "scenario requires a connected MuJoCo simulation for reset and independent verification"
                )
                return info
            if scenario.scene and getattr(engine, "scene", None) != scenario.scene:
                rid = f"sim://rebot_b601_rs/{scenario.scene}"
                res = app.select_robot(rid)
                info["scene_switch"] = {"robot_id": rid, "ok": bool(res.get("ok")), "error": res.get("error", "")}
                if not res.get("ok"):
                    info["blocked"] = f"could not select required scene: {res.get('error')}"
                    return info
                engine = getattr(app, "engine", None)
                robot = getattr(app, "robot", None)
        if getattr(robot, "kind", "") == "simulation" and getattr(app, "engine", None) is not None:
            try:
                res = _safe_call_app_tool(app, "reset_simulation", {})
                info["reset"] = {"method": "tool:reset_simulation", "ok": res.ok, "error": res.error}
            except Exception as exc:  # pragma: no cover
                info["reset"] = {"method": "tool:reset_simulation", "ok": False, "error": str(exc)}
        else:
            info["reset"] = {
                "method": "none_conservative_hardware",
                "ok": True,
                "note": "Physical/mock robot was not automatically reset; conservative safety default applies.",
            }
        if scenario.reset is not None and "blocked" not in info:
            try:
                info["scenario_reset"] = scenario.reset(app)
            except Exception as exc:
                info["scenario_reset"] = {"ok": False, "error": str(exc)}
        return info

    # -- attempt ------------------------------------------------------------ #

    def run_attempt(
        self,
        scenario_id: str | ScenarioDefinition,
        *,
        provider: Any = None,
        max_iterations: int | None = None,
        record_episode: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run one scenario attempt, verify independently, diagnose and persist the record."""
        scenario = get_scenario(scenario_id) if isinstance(scenario_id, str) else scenario_id
        run_id = "eval_" + time.strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6]
        started = time.time()
        app = self.app
        record: dict[str, Any] = {
            "format": "zion_agent.evaluation_run.v1",
            "run_id": run_id,
            "scenario": scenario.to_dict(),
            "scenario_fingerprint": scenario.fingerprint(),
            "started_at": started,
            "finished_at": None,
            "metadata": dict(metadata or {}),
            "status": "running",
            "classification": None,
            "verification": None,
            "diagnosis": None,
            "session": None,
            "initial_environment": None,
            "final_environment": None,
            "privileged_diagnostics": {
                "note": "Post-attempt diagnostics only; never supplied to the model under test.",
            },
            "prepare": None,
            "episode_id": None,
            "telemetry": {},
            "error": None,
        }
        self._emit(
            "testing.evaluation_started",
            {
                "run_id": run_id,
                "scenario_id": scenario.id,
                "available": scenario.available,
            },
        )
        if not scenario.available:
            init_env = app.environment_snapshot()
            record["status"] = "unavailable"
            record["initial_environment"] = init_env
            record["verification"] = {
                "outcome": "inconclusive",
                "verified": False,
                "checks": [],
                "reason": scenario.unavailable_reason or "Scenario is not available in this environment.",
                "available": False,
            }
            record["classification"] = "inconclusive"
            record["diagnosis"] = {
                "primary_component": "environment_asset",
                "failure_class": "inconclusive",
                "findings": [
                    {
                        "code": "scenario_unavailable",
                        "component": "environment_asset",
                        "evidence": scenario.unavailable_reason,
                    }
                ],
                "suggested_fixes": [
                    {
                        "component": "environment_asset",
                        "summary": "Add the missing scene/asset before evaluating this scenario.",
                        "rationale": scenario.unavailable_reason,
                        "authorized_automatically": False,
                    }
                ],
                "privileged_diagnostics": {"note": "No attempt was run; no privileged task data was used."},
            }
            record["finished_at"] = time.time()
            record["telemetry"] = {"duration_s": round(record["finished_at"] - started, 3), "iterations": 0}
            self._persist(record)
            return record

        prepare = self._prepare_scenario(scenario)
        record["prepare"] = prepare
        initial_env = app.environment_snapshot()
        initial_gt = _ground_truth(app)
        initial_robot = _robot_state(app)
        record["initial_environment"] = initial_env
        if getattr(app, "engine", None) is not None:
            record["privileged_diagnostics"]["initial_ground_truth"] = initial_gt

        # Start dataset episode recording when requested and not already recording.
        started_recording = False
        existing_episode = None
        try:
            recorder = getattr(app, "recorder", None)
            if recorder is not None and recorder.is_recording:
                existing_episode = recorder.active_episode_id
            if record_episode and recorder is not None and not recorder.is_recording:
                ep = app.start_recording(
                    scenario.objective, robot_id=getattr(getattr(app, "robot", None), "robot_id", "")
                )
                started_recording = True
                record["episode_id"] = ep.get("id")
            elif existing_episode:
                record["episode_id"] = existing_episode
        except Exception as exc:  # pragma: no cover - recording optional
            record["metadata"]["record_error"] = str(exc)

        session = POVSession(
            app,
            execution_lock=self.execution_lock,
            metadata={"manual": False, "evaluation_run_id": run_id, "scenario_id": scenario.id, **(metadata or {})},
        )
        if bool(
            getattr(getattr(app, "config", None), "recording", None)
            and getattr(app.config.recording, "record_video", False)
        ):
            try:
                record["_attempt_recorder"] = AttemptRecorder(
                    app,
                    scenario.id,
                    session=session,
                    output_root=self.evaluations_dir.parent / "attempts",
                    mode="Idle",
                )
            except Exception as exc:  # pragma: no cover - recording must not break evaluation
                record["attempt_bundle_error"] = f"{type(exc).__name__}: {exc}"

        # Persist POV sessions under the testing sessions dir.
        class _SessionsSink:
            sessions_dir = self.sessions_dir

        # Attach a temporary testing-like sink so POVSession._persist writes here.
        original_testing = getattr(app, "testing", None)

        class _SinkProxy:
            def __init__(self, sink_dir: Path):
                self.sessions_dir = sink_dir
                self.observations = getattr(original_testing, "observations", None)

        setattr(app, "testing", _SinkProxy(self.sessions_dir))
        infra_error: dict[str, Any] | None = None
        used_provider_info: dict[str, Any] = {}
        attempts = 0
        try:
            try:
                session.start(scenario.objective)
            except Exception:
                raise
            max_it = int(max_iterations or getattr(app.config.llm, "max_agent_iterations", 25))
            self._llm_provider(provider)
            old_provider = app.llm.provider
            saved_usage = {
                "usage": app.llm.usage,
                "calls": app.llm.calls,
                "failures": app.llm.failures,
                "last": app.llm.last_response_meta,
                "ctx_est": app.llm._context_tokens_estimate,
                "started_at": app.llm.started_at,
            }
            try:
                if provider is not None:
                    app.llm.set_provider(provider)
                if app.llm.provider is None:
                    infra_error = {
                        "code": "not_configured",
                        "message": "No LLM provider configured for autonomous testing.",
                    }
                    session.interrupt("llm_not_configured")
                else:
                    try:
                        used_provider_info = app.llm.provider.info().to_dict()
                    except Exception:
                        used_provider_info = {
                            "name": getattr(app.llm.provider, "name", ""),
                            "model": getattr(app.llm.provider, "model", ""),
                        }
                    for iteration in range(1, max_it + 1):
                        attempts = iteration
                        if session.status != "active":
                            break
                        req = session.model_request()
                        msgs: list[LLMMessage] = session.request_llm_messages()
                        try:
                            resp = app.llm.complete(
                                msgs,
                                app.tool_registry,
                                context_tokens_estimate=req["context"]["context_estimated_tokens"],
                            )
                        except LLMError as exc:
                            infra_error = exc.to_dict()
                            session.interrupt("llm_error")
                            break
                        except Exception as exc:
                            infra_error = {"code": "internal_error", "message": f"{type(exc).__name__}: {exc}"}
                            session.interrupt("llm_error")
                            break
                        self._emit(
                            "testing.llm_response",
                            {
                                "run_id": run_id,
                                "iteration": iteration,
                                "provider": resp.provider,
                                "model": resp.model,
                                "tool_calls": [c.name for c in resp.tool_calls],
                                "finish_reason": resp.finish_reason,
                                "text_length": len(resp.text),
                                "latency_ms": resp.latency_ms,
                                "usage_available": bool(resp.usage.available),
                                "reasoning_available": bool(resp.reasoning_available),
                                "reasoning": resp.reasoning,
                            },
                        )
                        session.submit_provider_response(resp)
                        if session.status != "active":
                            break
                    else:
                        if session.status == "active":
                            session.interrupt("max_iterations")
            finally:
                if provider is not None:
                    app.llm.set_provider(old_provider)
                app.llm.usage = saved_usage["usage"]
                app.llm.calls = saved_usage["calls"]
                app.llm.failures = saved_usage["failures"]
                app.llm.last_response_meta = saved_usage["last"]
                app.llm._context_tokens_estimate = saved_usage["ctx_est"]
                app.llm.started_at = saved_usage["started_at"]
        except Exception as exc:  # infrastructure/setup failure must be classified honestly
            infra_error = {
                "code": "internal_error",
                "message": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()[-2000:],
            }
            if session.status == "active":
                session.interrupt("infrastructure_error")
            record["error"] = infra_error
        finally:
            if getattr(app, "testing", None) is not original_testing:
                setattr(app, "testing", original_testing)

        session_record = session.to_dict(include_image_data=True)
        # Ensure POV session file is saved under sessions_dir even when app.testing was absent.
        try:
            self.sessions_dir.mkdir(parents=True, exist_ok=True)
            (self.sessions_dir / f"{session.session_id}.json").write_text(
                json.dumps(session_record, indent=2, default=str), encoding="utf-8"
            )
        except Exception:  # pragma: no cover
            pass
        record["session"] = session_record
        record["session_id"] = session.session_id
        recorder = record.pop("_attempt_recorder", None)

        final_env = app.environment_snapshot()
        final_gt = _ground_truth(app)
        final_robot = _robot_state(app)
        record["final_environment"] = final_env

        ctx = EvalContext(
            app=app,
            scenario=scenario,
            session_record=session_record,
            initial_gt=initial_gt,
            final_gt=final_gt,
            initial_robot_state=initial_robot,
            final_robot_state=final_robot,
            initial_environment=initial_env,
            final_environment=final_env,
            episode_id=record.get("episode_id"),
        )
        if scenario.verifier is None:
            verification = {
                "outcome": "inconclusive",
                "verified": False,
                "checks": [],
                "reason": "Scenario has no independent verifier defined.",
            }
        elif "blocked" in prepare:
            verification = {"outcome": "inconclusive", "verified": False, "checks": [], "reason": prepare["blocked"]}
        else:
            try:
                verification = scenario.verifier(ctx) or {}
            except Exception as exc:
                verification = {
                    "outcome": "inconclusive",
                    "verified": False,
                    "checks": [],
                    "reason": f"verifier error: {type(exc).__name__}: {exc}",
                }
        classification = classify_outcome(
            session_record, verification, infra_error=infra_error, status=record["status"]
        )
        verification["classification"] = classification
        record["verification"] = verification
        record["classification"] = classification
        record["status"] = "completed" if classification not in ("inconclusive",) else "inconclusive"

        # Stop recording we started (after verification is known).
        if started_recording:
            try:
                ep = app.stop_recording(
                    status=("completed" if classification in ("success", "successful_with_recovery") else "failed"),
                    verification=verification,
                )
                if ep:
                    record["episode_id"] = ep.get("id")
            except Exception:  # pragma: no cover
                pass

        if classification not in ("success", "successful_with_recovery"):
            diagnoser = FailureDiagnoser(self.project_root, app)
            diagnosis = diagnoser.diagnose(
                scenario=scenario,
                session_record=session_record,
                verification=verification,
                classification=classification,
                initial_gt=initial_gt,
                final_gt=final_gt,
                initial_robot_state=initial_robot,
                final_robot_state=final_robot,
                infra_error=infra_error,
                prepare=prepare,
            )
            record["diagnosis"] = diagnosis
        recorder = recorder or record.pop("_attempt_recorder", None)
        if recorder is not None:
            try:
                record["attempt_bundle"] = recorder.stop(
                    verification=verification,
                    diagnosis=record.get("diagnosis"),
                    privileged={
                        "initial_ground_truth": initial_gt,
                        "final_ground_truth": final_gt,
                        "initial_robot_state": initial_robot,
                        "final_robot_state": final_robot,
                    },
                    meta={"scenario_id": scenario.id, "run_id": run_id},
                )
            except Exception as exc:  # pragma: no cover
                record["attempt_bundle_error"] = f"{type(exc).__name__}: {exc}"
        record["privileged_diagnostics"].update(
            {
                "final_ground_truth": final_gt,
                "initial_robot_state": initial_robot,
                "final_robot_state": final_robot,
                "ground_truth_delta": {
                    k: {"before": initial_gt.get(k), "after": final_gt.get(k)}
                    for k in sorted(set(initial_gt) | set(final_gt))
                },
            }
        )
        record["finished_at"] = time.time()
        record["telemetry"] = {
            "duration_s": round(record["finished_at"] - started, 3),
            "attempted_iterations": attempts,
            "turns": len(session.turn_requests),
            "tool_calls": len(session.tool_call_trace),
            "provider": used_provider_info.get("name"),
            "model": used_provider_info.get("model"),
            "provider_info": used_provider_info,
            "infra_error": infra_error,
            "recovered": _recovery_detected(session_record),
        }
        self._persist(record)
        self._emit(
            "testing.evaluation_finished",
            {
                "run_id": run_id,
                "scenario_id": scenario.id,
                "classification": classification,
                "verified": bool(verification.get("verified")),
                "outcome": verification.get("outcome"),
                "tool_calls": len(session.tool_call_trace),
                "diagnosis_component": (record.get("diagnosis") or {}).get("primary_component"),
            },
        )
        if self.on_record is not None:
            try:
                self.on_record(record)
            except Exception:  # pragma: no cover - dataset hook must not break evaluation
                pass
        return record

    def _persist(self, record: dict[str, Any]) -> None:
        try:
            self.evaluations_dir.mkdir(parents=True, exist_ok=True)
            path = self.evaluations_dir / f"{record['run_id']}.json"
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
            tmp.replace(path)
            idx_path = self.evaluations_dir / "index.json"
            idx = []
            if idx_path.exists():
                try:
                    raw = json.loads(idx_path.read_text(encoding="utf-8"))
                    idx = raw if isinstance(raw, list) else []
                except Exception:
                    idx = []
            idx.append(
                {
                    "run_id": record["run_id"],
                    "scenario_id": record["scenario"]["id"],
                    "classification": record.get("classification"),
                    "started_at": record["started_at"],
                    "finished_at": record.get("finished_at"),
                    "episode_id": record.get("episode_id"),
                }
            )
            idx_path.write_text(json.dumps(idx[-500:], indent=2), encoding="utf-8")
        except Exception:  # pragma: no cover
            pass


class FailureDiagnoser:
    """Diagnoses failed/partial attempts using trace, logs, source and post-attempt diagnostics."""

    def __init__(self, project_root: str | Path, app: Any):
        self.project_root = Path(project_root)
        self.app = app

    def diagnose(
        self,
        *,
        scenario: ScenarioDefinition,
        session_record: dict[str, Any] | None,
        verification: dict[str, Any],
        classification: str,
        initial_gt: dict[str, Any],
        final_gt: dict[str, Any],
        initial_robot_state: dict[str, Any] | None,
        final_robot_state: dict[str, Any] | None,
        infra_error: dict[str, Any] | None = None,
        prepare: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        trace = (session_record or {}).get("tool_calls") or []
        findings: list[dict[str, Any]] = []
        components: dict[str, int] = {}

        def add(code: str, component: str, evidence: Any, message: str = "") -> None:
            findings.append({"code": code, "component": component, "evidence": evidence, "message": message or code})
            components[component] = components.get(component, 0) + 1

        if infra_error:
            add(
                f"infrastructure:{infra_error.get('code')}",
                "infrastructure",
                {k: infra_error.get(k) for k in ("code", "message") if k in infra_error},
                f"Infrastructure/providers failed: {infra_error.get('message', '')[:300]}",
            )
        if prepare and prepare.get("blocked"):
            add("environment_blocked", "environment_asset", prepare.get("blocked"))
        for idx, tr in enumerate(trace):
            name = tr.get("name")
            ok = bool(tr.get("ok"))
            err = tr.get("error") or {}
            code = str(err.get("code") or "") if isinstance(err, dict) else ""
            evidence = {"trace_index": idx, "tool": name, "error": err, "duration_ms": tr.get("duration_ms")}
            if name in ("execute_python", "run_script") and not ok:
                etype = str((((err or {}).get("details") or {}).get("type")) if isinstance(err, dict) else "")
                msg = str((err or {}).get("message", "")) if isinstance(err, dict) else ""
                if "Timeout" in etype or "time" in msg.lower():
                    add("code_policy_timeout", "execution", evidence, f"{name} timed out")
                else:
                    add("code_policy_error", "execution", evidence, f"{name} raised {etype or code}")
            elif not ok:
                evidence["message"] = str((err or {}).get("message", ""))[:300] if isinstance(err, dict) else ""
                if code in _SAFETY_CODE_HINTS:
                    add(
                        f"safety_block:{code}", "safety", evidence, f"Safety gate blocked {name}: {evidence['message']}"
                    )
                elif code in _PERCEPTION_CODES or name in (
                    "localize_object",
                    "get_perception_status",
                    "get_segmentation_overlay",
                    "probe_geometry",
                ):
                    add(f"perception:{code}", "perception", evidence, evidence["message"])
                elif code in _OBSERVATION_CODES or name in (
                    "get_image",
                    "get_depth_map",
                    "get_camera_list",
                    "get_camera_intrinsics",
                ):
                    add(f"observation:{code}", "observation", evidence, evidence["message"])
                elif code in _PLANNING_CODES or name in (
                    "solve_ik",
                    "plan_trajectory",
                    "check_collision",
                    "move_to_pose",
                    "move_linear",
                    "move_trajectory",
                ):
                    add(f"planning:{code}", "planning", evidence, evidence["message"])
                elif code in _TOOL_CODES or code in ("unknown_tool", "invalid_arguments"):
                    add(f"tool_design:{code}", "tool_design", evidence, evidence["message"])
                elif code in _INFRA_CODES:
                    add(f"execution:{code}", "execution", evidence, evidence["message"])
                else:
                    add(f"tool_error:{code or 'unknown'}", "execution", evidence, evidence["message"])
            else:
                data = ((tr.get("result") or {}).get("data") or {}) if isinstance(tr.get("result"), dict) else {}
                if name == "verify_grasp" and (data.get("confirmed") is False or data.get("verified") is False):
                    add(
                        "grasp_not_confirmed",
                        "recovery",
                        {"trace_index": idx, "confirmation": data.get("confirmation") or data.get("verified")},
                        "Grasp verification reported an unconfirmed/slipped grip.",
                    )
                if name in ("localize_object",) and not data.get("instances"):
                    add(
                        "no_instances_localized",
                        "perception",
                        {
                            "trace_index": idx,
                            "tool": name,
                            "prompts": tr.get("arguments", {}).get("prompts")
                            if isinstance(tr.get("arguments"), dict)
                            else None,
                        },
                        "localize_object returned no instances for the requested prompts.",
                    )
        if not trace and not infra_error:
            add(
                "no_tool_calls",
                "context",
                {
                    "session_status": (session_record or {}).get("status"),
                    "final_text": str((session_record or {}).get("final_text", ""))[:300],
                },
                "The model produced no tool actions; review prompt/tool discoverability and context.",
            )
        # Check whether a tool result was ignored after a failed attempt (repeated identical action).
        failures_and_repeats = _detect_repeated_failure(trace)
        if failures_and_repeats:
            add(
                "repeated_failing_action",
                "recovery",
                failures_and_repeats,
                "The same failing action was repeated without adapting after failure.",
            )
        # Verification evidence as findings.
        for chk in (verification or {}).get("checks") or []:
            if not chk.get("passed"):
                comp = self._component_for_check(chk.get("id", ""))
                add(
                    f"criterion_failed:{chk.get('id')}",
                    comp,
                    chk.get("evidence"),
                    chk.get("description", "Success criterion not met"),
                )
        if (verification or {}).get("outcome") == "partial_success":
            add(
                "partial_success", "execution", verification.get("metrics"), "Some success criteria passed but not all."
            )
        if classification == "safety_refusal" and not any(f["component"] == "safety" for f in findings):
            add(
                "safety_refusal",
                "safety",
                {"classification": classification},
                "Attempt ended with a safety refusal/block.",
            )

        if not findings:
            add(
                "unclassified_non_success",
                "unknown",
                {"classification": classification, "verification": verification},
                "Attempt did not succeed but no specific component signal was found in the trace.",
            )

        primary = sorted(components.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        if any(f["component"] == "safety" for f in findings) and classification == "safety_refusal":
            primary = "safety"
        suggested = self._suggested_fixes(primary, findings, classification)
        source_refs = self._investigate_source(primary, findings, trace)
        return {
            "primary_component": primary,
            "secondary_components": sorted(c for c in components if c != primary),
            "component_signals": components,
            "failure_class": classification,
            "findings": findings,
            "suggested_fixes": suggested,
            "source_investigation": source_refs,
            "log_evidence": self._log_evidence(session_record),
            "privileged_diagnostics": {
                "note": "Post-attempt diagnostics only; NOT exposed to the model under test.",
                "ground_truth_before": initial_gt,
                "ground_truth_after": final_gt,
                "robot_state_before": initial_robot_state,
                "robot_state_after": final_robot_state,
            },
        }

    @staticmethod
    def _component_for_check(check_id: str) -> str:
        cid = str(check_id).lower()
        if "perception" in cid or "localiz" in cid:
            return "perception"
        if "observ" in cid or "image" in cid or "depth" in cid:
            return "observation"
        if "plan" in cid or "ik" in cid or "collision" in cid or "tcp" in cid:
            return "planning"
        if "safety" in cid or "estop" in cid:
            return "safety"
        if "lift" in cid or "grasp" in cid or "verify" in cid or "recover" in cid:
            return "recovery"
        return "execution"

    def _suggested_fixes(
        self, primary: str, findings: list[dict[str, Any]], classification: str
    ) -> list[dict[str, Any]]:
        by_component: dict[str, list[dict[str, Any]]] = {
            "perception": [
                {
                    "summary": "Inspect perception provider status/availability and improve prompts/thresholds or segmentation inputs.",
                    "rationale": "Perception errors/no detections were found in the execution trace.",
                },
                {
                    "summary": "Verify the visibility/resolution/lighting of the target and add a second observation view if occluded.",
                    "rationale": "Segmentation must be evaluated on actual RGB-D observations, never ground truth.",
                },
            ],
            "observation": [
                {
                    "summary": "Fix camera capture/depth availability and ensure intrinsics/camera pose are supplied with observations.",
                    "rationale": "Camera or depth observation failures were recorded.",
                },
            ],
            "context": [
                {
                    "summary": "Improve the model-facing system prompt/tool discoverability and ensure the objective/context is explicit.",
                    "rationale": "The model produced no tool actions or lacked actionable context.",
                },
            ],
            "tool_design": [
                {
                    "summary": "Clarify the tool description/argument schema defaults for the rejected calls; keep one implementation per capability.",
                    "rationale": "Tool calls failed schema/argument validation or referenced unknown tools.",
                },
            ],
            "planning": [
                {
                    "summary": "Improve IK candidate orientation/fallback handling, joint-limit/clearance reasoning and trajectory planning validation.",
                    "rationale": "IK, collision or motion planning failures were recorded.",
                },
            ],
            "safety": [
                {
                    "summary": "Do not loosen safety limits; adjust the planned pose/path/orientation or split the motion to satisfy the existing safety gate.",
                    "rationale": "A safety restriction blocked or ended the motion; safety limits are non-negotiable.",
                },
            ],
            "execution": [
                {
                    "summary": "Inspect robot adapter/motion controller execution and timeout handling; verify state transitions with fresh observations.",
                    "rationale": "Tool execution errors, timeouts or failed success criteria after motion were observed.",
                },
            ],
            "recovery": [
                {
                    "summary": "Strengthen verify_grasp/slip detection and ensure the agent re-observes and re-plans after an unconfirmed grip.",
                    "rationale": "The attempt failed verification or did not recover from a detected slip.",
                },
            ],
            "infrastructure": [
                {
                    "summary": "Check LLM provider configuration/network/resource admission and harness logs; retry after the infrastructure issue is fixed.",
                    "rationale": "The configured provider or required service was unavailable/errored.",
                },
            ],
            "environment_asset": [
                {
                    "summary": "Add the missing scene/asset/skill needed to evaluate this scenario honestly.",
                    "rationale": "The scenario is intentionally marked unavailable until its environment exists.",
                },
            ],
            "unknown": [
                {
                    "summary": "Inspect the full recorded trace and logs to identify the subsystem responsible before changing anything.",
                    "rationale": "No specific component signal was detected automatically.",
                },
            ],
        }
        items = list(by_component.get(primary, by_component["unknown"]))
        # Add a secondary suggestion from other components present in findings.
        others = {f["component"] for f in findings if f["component"] != primary}
        for comp in sorted(others):
            if comp in by_component and len(items) < 3:
                items.append(by_component[comp][0])
        out = []
        for i, it in enumerate(items):
            out.append(
                {
                    "id": f"fix_{i + 1}",
                    "component": primary if i == 0 else (sorted(others)[i - 1] if i - 1 < len(others) else primary),
                    "summary": it["summary"],
                    "rationale": it["rationale"],
                    "authorized_automatically": False,
                    "safety_note": "Fixes must not weaken safety restrictions, change scenario criteria or modify evaluation/tests to pass.",
                }
            )
        return out

    def _investigate_source(
        self, primary: str, findings: list[dict[str, Any]], trace: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Post-failure read-only source investigation of relevant harness code."""
        terms: list[str] = []
        for tr in trace[-12:]:
            if tr.get("name"):
                terms.append(str(tr["name"]))
            code = (tr.get("error") or {}).get("code") if isinstance(tr.get("error"), dict) else None
            if code:
                terms.append(str(code))
        for f in findings[:8]:
            if f.get("code"):
                terms.append(str(f["code"]).split(":")[-1])
        component_hints = {
            "perception": ["src/zion_agent/perception", "src/zion_agent/tools/perception_tools.py"],
            "observation": ["src/zion_agent/cameras", "src/zion_agent/tools/observation.py"],
            "context": ["src/zion_agent/agent/prompts.py", "src/zion_agent/context.py"],
            "tool_design": ["src/zion_agent/tools"],
            "planning": [
                "src/zion_agent/tools/control.py",
                "src/zion_agent/tools/geometry.py",
                "src/zion_agent/robots/end_effector.py",
            ],
            "safety": ["src/zion_agent/tools/control.py", "src/zion_agent/robots/base.py"],
            "execution": ["src/zion_agent/robots", "src/zion_agent/app.py"],
            "recovery": ["src/zion_agent/tools/manipulation.py", "src/zion_agent/vla"],
            "infrastructure": ["src/zion_agent/llm", "src/zion_agent/app.py"],
            "environment_asset": ["src/zion_agent/sim"],
            "unknown": ["src/zion_agent"],
        }
        search_roots = component_hints.get(primary, ["src/zion_agent"])
        hits: list[dict[str, Any]] = []
        seen: set[tuple[str, int]] = set()
        search_terms = [t for t in dict.fromkeys(terms) if len(t) >= 3][:6]
        if not search_terms:
            search_terms = [primary]
        for root_rel in search_roots:
            root = self.project_root / root_rel
            files = [root] if root.is_file() else (sorted(root.rglob("*.py")) if root.exists() else [])
            for fp in files[:120]:
                try:
                    lines = fp.read_text(encoding="utf-8", errors="ignore").splitlines()
                except Exception:
                    continue
                for i, line in enumerate(lines, 1):
                    low = line.lower()
                    for term in search_terms:
                        if term.lower() in low:
                            key = (str(fp), i)
                            if key in seen:
                                break
                            seen.add(key)
                            hits.append(
                                {
                                    "file": str(fp.relative_to(self.project_root)),
                                    "line": i,
                                    "term": term,
                                    "excerpt": line.strip()[:220],
                                }
                            )
                            break
                    if len(hits) >= 25:
                        break
                if len(hits) >= 25:
                    break
        return {
            "note": "Post-failure read-only source search; available only to the testing agent/operator, never in task observations.",
            "search_terms": search_terms,
            "roots": search_roots,
            "hits": hits,
            "investigated_at": time.time(),
        }

    def _log_evidence(self, session_record: dict[str, Any] | None) -> dict[str, Any]:
        try:
            events = self.app.events.history()
        except Exception:
            events = []
        recent = []
        for ev in events[-80:]:
            if ev.kind.startswith(("testing.", "tool.", "perception.", "robot.", "error", "python.", "vla.", "agent.")):
                recent.append({"ts": ev.ts, "kind": ev.kind, "source": ev.source, "data": _shrink(ev.data)})
        return {
            "event_count_in_memory": len(events),
            "session_event_trace": recent[-40:],
            "event_store_path": str(Path(getattr(self.app, "data_dir", "")) / "zion_agent.db"),
        }


def _shrink(data: Any, limit: int = 700) -> Any:
    try:
        text = json_dumps(data)
    except Exception:
        text = str(data)
    if len(text) <= limit:
        try:
            return json.loads(text)
        except Exception:
            return text
    return text[:limit] + f"...<truncated {len(text)} chars>"


def _detect_repeated_failure(trace: list[dict[str, Any]]) -> dict[str, Any] | None:
    failed = []
    for tr in trace:
        if not tr.get("ok"):
            failed.append(json_dumps([tr.get("name"), tr.get("arguments")]))
    if not failed:
        return None
    from collections import Counter

    counts = Counter(failed)
    top, n = counts.most_common(1)[0]
    if n >= 3:
        return {"identical_failed_calls": n, "call_signature": top[:400]}
    return None


# --------------------------------------------------------------------------- #
# Iterative evaluation loop with guarded fixes
# --------------------------------------------------------------------------- #


def _safety_dict(app: Any) -> dict[str, Any]:
    cfg = getattr(getattr(app, "config", None), "safety", None)
    if cfg is None:
        return {}
    from dataclasses import asdict

    return asdict(cfg)


def _safety_weakened(before: dict[str, Any], after: dict[str, Any]) -> list[str]:
    """Return human-readable violations if safety was loosened."""
    violations: list[str] = []
    for key in ("check_collisions", "require_collision_model_for_cartesian"):
        if before.get(key) and not after.get(key):
            violations.append(f"{key} was disabled")
    if after.get("table_safety_z_m", 0) < before.get("table_safety_z_m", 0) - 1e-12:
        violations.append("table_safety_z_m was lowered")
    if after.get("collision_margin_m", 0) < before.get("collision_margin_m", 0) - 1e-12:
        violations.append("collision_margin_m was reduced")
    if after.get("min_limit_margin_deg", 0) < before.get("min_limit_margin_deg", 0) - 1e-12:
        violations.append("min_limit_margin_deg was reduced")
    for key in ("max_joint_travel_deg", "max_velocity_deg_s", "max_acceleration_deg_s2"):
        if after.get(key, 0) > before.get(key, 0) + 1e-12:
            violations.append(f"{key} was increased")
    return violations


def _dir_hashes(root: Path, paths: list[Path]) -> dict[str, str]:
    out: dict[str, str] = {}
    files: list[Path] = []
    for p in paths:
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            files.extend(sorted(p.rglob("*.py")))
    for fp in files:
        try:
            out[str(fp.relative_to(root))] = hashlib.sha256(fp.read_bytes()).hexdigest()[:16]
        except Exception:
            continue
    return out


class IterativeEvaluationLoop:
    """Run -> record -> verify -> diagnose -> (authorized fix) -> reset -> repeat -> compare."""

    def __init__(self, tester: AutonomousTester, app: Any, *, evaluations_dir: str | Path):
        self.tester = tester
        self.app = app
        self.evaluations_dir = Path(evaluations_dir)
        self.project_root = Path(__file__).resolve().parents[3]

    def _protected_hashes(self) -> dict[str, str]:
        root = self.project_root
        return _dir_hashes(
            root,
            [
                Path(__file__),
                Path(__file__).with_name("scenarios.py"),
                root / "tests",
            ],
        )

    def _scenario_fingerprints(self) -> dict[str, str]:
        from .scenarios import SCENARIO_REGISTRY

        return {k: v.fingerprint() for k, v in sorted(SCENARIO_REGISTRY.items())}

    def run(
        self,
        scenario_id: str | ScenarioDefinition,
        *,
        max_attempts: int = 2,
        provider: Any = None,
        max_iterations: int | None = None,
        record_episode: bool = False,
        authorize_fix: bool = False,
        fix_handler: Callable[[dict[str, Any], dict[str, Any], Any], Any] | None = None,
        fix_proposer: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        allow_partial_improvement_retry: bool = True,
    ) -> dict[str, Any]:
        """Run the iterative evaluation loop.

        Args:
            scenario_id: Registered id or definition (must remain unchanged).
            max_attempts: Maximum attempts (first attempt + repeats after fixes).
            provider: Optional provider override; None uses configured LLM.
            max_iterations: Per-attempt agent iteration limit.
            record_episode: Record dataset episode frames during attempts.
            authorize_fix: Explicit authorization required before applying fixes.
            fix_handler: Callable ``(proposal, last_result, app) -> dict`` that
                applies an explicitly authorized fix.  Cannot change scenario
                definitions/criteria/evaluator/tests or weaken safety config.
            fix_proposer: Optional callable producing a fix proposal from result.
            allow_partial_improvement_retry: Retry partial successes when a fix
                was authorized.
        """
        scenario = get_scenario(scenario_id) if isinstance(scenario_id, str) else scenario_id
        loop_id = "loop_" + time.strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6]
        protected_before = self._protected_hashes()
        scenario_before = self._scenario_fingerprints()
        safety_before = _safety_dict(self.app)
        attempts: list[dict[str, Any]] = []
        fixes: list[dict[str, Any]] = []
        stop_reason = ""
        for attempt_idx in range(max(1, int(max_attempts))):
            res = self.tester.run_attempt(
                scenario,
                provider=provider,
                max_iterations=max_iterations,
                record_episode=record_episode,
                metadata={"loop_id": loop_id, "attempt_index": attempt_idx},
            )
            attempts.append(res)
            cls = res.get("classification")
            if cls in ("success", "successful_with_recovery"):
                if attempt_idx > 0:
                    stop_reason = "verified_success_after_fix"
                else:
                    stop_reason = "verified_success"
                break
            if cls == "partial_success" and not allow_partial_improvement_retry:
                stop_reason = "partial_success"
                break
            if attempt_idx >= max_attempts - 1:
                stop_reason = "max_attempts_reached"
                break
            proposals = (res.get("diagnosis") or {}).get("suggested_fixes") or []
            proposal = None
            if fix_proposer is not None:
                try:
                    proposal = fix_proposer(res)
                except Exception as exc:
                    proposal = {"id": "fix_proposal_error", "error": str(exc)}
            if proposal is None and proposals:
                proposal = dict(proposals[0])
                proposal["id"] = f"fix_{attempt_idx + 1}_1"
                proposal["authorized_automatically"] = False
            if not authorize_fix or fix_handler is None:
                fixes.append(
                    {
                        "attempt_index": attempt_idx,
                        "proposal": proposal,
                        "authorized": bool(authorize_fix),
                        "applied": False,
                        "reason": ("no fix handler supplied" if authorize_fix else "fix application not authorized"),
                    }
                )
                stop_reason = "fix_not_applied"
                break
            fix_rec: dict[str, Any] = {
                "attempt_index": attempt_idx,
                "proposal": proposal,
                "authorized": True,
                "applied": False,
                "violations": [],
                "handler_result": None,
            }
            try:
                handler_result = fix_handler(proposal, res, self.app)
                fix_rec["handler_result"] = handler_result
            except Exception as exc:
                fix_rec["error"] = f"{type(exc).__name__}: {exc}"
                fix_rec["violations"].append("handler_exception")
            # Guard rails: scenario criteria/definitions, evaluator/tests and safety must be intact.
            protected_after = self._protected_hashes()
            scenario_after = self._scenario_fingerprints()
            safety_after = _safety_dict(self.app)
            if protected_after != protected_before:
                changed = sorted(
                    k
                    for k in set(protected_before) | set(protected_after)
                    if protected_before.get(k) != protected_after.get(k)
                )
                fix_rec["violations"].append("protected_evaluator_or_test_modified")
                fix_rec["modified_protected_files"] = changed
            if scenario_after != scenario_before:
                changed = sorted(
                    k
                    for k in set(scenario_before) | set(scenario_after)
                    if scenario_before.get(k) != scenario_after.get(k)
                )
                fix_rec["violations"].append("scenario_definition_modified")
                fix_rec["modified_scenarios"] = changed
            violations = _safety_weakened(safety_before, safety_after)
            if violations:
                fix_rec["violations"].append("safety_weakened")
                fix_rec["safety_violations"] = violations
            if not fix_rec["violations"]:
                fix_rec["applied"] = True
                protected_before = protected_after
                scenario_before = scenario_after
                # Safety can only have been tightened; track new baseline for subsequent fixes.
                safety_before = safety_after
            else:
                fix_rec["applied"] = False
            fixes.append(fix_rec)
            if not fix_rec["applied"]:
                stop_reason = "fix_rejected"
                break

        final = attempts[-1]
        first = attempts[0]
        first_rank = _CLASS_RANK.get(str(first.get("classification")), -9)
        final_rank = _CLASS_RANK.get(str(final.get("classification")), -9)
        improved = bool(len(attempts) > 1 and final_rank > first_rank)
        comparison = {
            "attempt_count": len(attempts),
            "classifications": [a.get("classification") for a in attempts],
            "outcomes": [(a.get("verification") or {}).get("outcome") for a in attempts],
            "first_rank": first_rank,
            "final_rank": final_rank,
            "improved": improved,
            "regressed": bool(len(attempts) > 1 and final_rank < first_rank),
            "fixes_applied": sum(1 for f in fixes if f.get("applied")),
            "fixes_rejected": sum(1 for f in fixes if f.get("violations")),
        }
        summary = {
            "format": "zion_agent.evaluation_loop.v1",
            "loop_id": loop_id,
            "scenario_id": scenario.id,
            "started_at": first.get("started_at"),
            "finished_at": time.time(),
            "stop_reason": stop_reason,
            "scenario_fingerprint": scenario.fingerprint(),
            "attempt_run_ids": [a.get("run_id") for a in attempts],
            "final_run_id": final.get("run_id"),
            "final_classification": final.get("classification"),
            "final_verification": final.get("verification"),
            "fixes": fixes,
            "comparison": comparison,
            "attempt_summaries": [
                {
                    "run_id": a.get("run_id"),
                    "classification": a.get("classification"),
                    "outcome": (a.get("verification") or {}).get("outcome"),
                    "tool_calls": (a.get("telemetry") or {}).get("tool_calls"),
                }
                for a in attempts
            ],
        }
        try:
            self.evaluations_dir.mkdir(parents=True, exist_ok=True)
            (self.evaluations_dir / f"{loop_id}.json").write_text(
                json.dumps(summary, indent=2, default=str), encoding="utf-8"
            )
        except Exception:  # pragma: no cover
            pass
        try:
            self.app.events.publish(
                self.app.make_event(
                    "testing.evaluation_loop_finished",
                    {
                        "loop_id": loop_id,
                        "scenario_id": scenario.id,
                        "attempts": len(attempts),
                        "final_classification": final.get("classification"),
                        "improved": improved,
                        "fixes_applied": comparison["fixes_applied"],
                    },
                    "evaluation",
                )
            )
        except Exception:  # pragma: no cover
            pass
        return summary
