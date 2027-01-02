"""HarnessApp: the central application object wiring every subsystem together.

Create one instance per process::

    app = HarnessApp(config)
    app.start()          # connects the configured robot/simulation, no LLM needed
    result = app.call_tool("get_robot_state", {})
    ...
    app.shutdown()

The UI, tests, benchmarks and the future agent loop all use this facade.  The
application is fully usable without any AI provider, camera hardware or LLM.
"""

from __future__ import annotations

import copy
import logging
import threading
import time
import traceback
import uuid
from dataclasses import asdict, replace
from dataclasses import fields as dc_fields
from pathlib import Path
from typing import Any

from .agent.loop import AgentRunResult, AgentSession
from .cameras.manager import CameraManager
from .config import AppConfig, save_config
from .context import ContextManager
from .dataset import DatasetRecorder
from .events import Event, EventBus, EventLogPipeline, EventStore
from .lerobot_bridge.benchmarks import BenchmarkRunner
from .lerobot_bridge.client import close_shared_workers, shared_worker
from .lerobot_bridge.datasets import DatasetBrowser
from .llm.base import LLMError
from .llm.manager import LLMManager
from .perception.manager import PerceptionManager
from .perception.tracker import ObjectTracker
from .resources import MemoryMonitor, detect_capabilities
from .robots.base import RobotError
from .robots.calibration import B601_KIND, CalibrationManager, lerobot_type
from .robots.lerobot_adapter import needs_port
from .robots.registry import RobotRegistry
from .robots.system import RobotSystem
from .rocm import configure_rocm_env
from .sandbox import PythonSandbox
from .script_library import ScriptLibrary
from .todo import TodoManager
from .tools import Services, ToolContext, ToolRegistry, ToolResult, register_builtin_tools
from .vla.manager import VLAManager
from .voice.controller import VoiceController

logger = logging.getLogger(__name__)

# Events that are frequent/noisy and not worth folding into context state.
_CONTEXT_SKIP_KINDS = {"camera.captured", "robot.state", "vla.progress", "memory.sample", "voice.transcript"}


class HarnessApp:
    """Central facade owning all harness subsystems.

    Args:
        config: Application configuration (defaults to ``AppConfig()``).
        data_dir: Optional override of ``config.storage.data_dir`` (tests/benchmarks).
        session_id: Optional session id (generated when omitted).
        connect: When False, :meth:`start` does not connect the configured robot.
        realsense_module: Optional injected ``pyrealsense2``-like module for tests.
    """

    def __init__(
        self,
        config: AppConfig | None = None,
        *,
        data_dir: str | Path | None = None,
        session_id: str | None = None,
        connect: bool = True,
        realsense_module: Any = None,
    ):
        configure_rocm_env()
        self.config = config or AppConfig()
        if data_dir is not None:
            self.config.storage.data_dir = str(data_dir)
        self.data_dir = Path(self.config.storage.data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        for sub in ("logs", "observations", "episodes", "exports", "scripts"):
            (self.data_dir / sub).mkdir(parents=True, exist_ok=True)
        self.session_id = session_id or "ses_" + uuid.uuid4().hex[:12]
        self._connect_on_start = connect
        self._rs_module = realsense_module
        self._lock = threading.RLock()
        self._started = False
        self._shutdown_done = False
        # Monotonic id of the active backend/simulation instance and state epoch.
        # Every robot/scene switch or simulation reset bumps it so UI/perception
        # caches can discard stale frames instead of showing another simulation.
        self._simulation_generation = 0
        self._simulation_reason = "startup"
        self._simulation_started_at = 0.0
        self._simulation_lock = threading.RLock()

        # --- core infrastructure -------------------------------------------
        self.events = EventBus(maxlen=max(100, int(self.config.recording.max_events_in_memory)))
        self.monitor = MemoryMonitor()
        self.capabilities = detect_capabilities()
        self.event_store = EventStore(self.data_dir / "zion_agent.db")
        self.log_pipeline = EventLogPipeline(
            self.events, self.event_store, self.data_dir / "logs" / "events.jsonl", self.session_id
        )
        self.log_pipeline.start()
        self.todo_manager = TodoManager(self.data_dir / "tasks.db")
        self.context_manager = ContextManager(self.todo_manager, self.config.context, self.session_id)
        self._unsub_context = self.events.subscribe(self._on_event_context)
        self.recorder = DatasetRecorder(self.data_dir / "dataset.db", self.data_dir, self.config.recording)
        self.recorder.attach(self.events)

        # --- tools & services ------------------------------------------------
        self.tool_registry = ToolRegistry()
        register_builtin_tools(self.tool_registry)
        self.services = Services(
            app=self,
            config=self.config,
            events=self.events,
            monitor=self.monitor,
            robot_provider=lambda selector=None: self.get_robot(selector),
            todos=self.todo_manager,
            context=self.context_manager,
            recorder=self.recorder,
            data_dir=self.data_dir,
            registry=self.tool_registry,
        )

        # --- robot / simulation / cameras -------------------------------------
        self.robot: Any = None  # primary arm (backwards compatible)
        self.robot_system: Any = None  # RobotSystem of named arms
        self.calibrations = CalibrationManager(self.config, lambda: self.robots)
        self.lerobot_datasets = DatasetBrowser(self.config)
        self.lerobot_benchmarks = BenchmarkRunner(self.config)
        self.robots: dict[str, Any] = {}  # arm_id -> RobotInterface
        self.engine: Any = None
        self.robot_error: str = ""
        self.robot_error_traceback: str = ""
        self._agent_session: AgentSession | None = None
        self._agent_lock = threading.Lock()  # held while an agent runs: two would fight over the robot
        self.cameras = CameraManager(self.config, self.events, self.session_id)
        self.cameras.hand_pose = self._hand_pose
        self.services.cameras = self.cameras

        # --- AI subsystems (lazy; nothing is loaded at start-up) -------------
        self.perception = PerceptionManager(self.config, self.monitor, self.events, self.session_id, self.data_dir)
        self.services.perception = self.perception
        self.vla = VLAManager(
            self.config,
            self.events,
            self.session_id,
            context_provider=self.vla_context,
            monitor=self.monitor,
            data_dir=self.data_dir,
        )
        self.services.vla = self.vla
        self.tool_registry.show_category_when("vla", lambda: self.vla.enabled)
        self.tool_registry.robot_names = lambda: tuple(self.robot_system.arm_names) if self.robot_system else ()
        self.object_tracker = ObjectTracker(
            self.config.perception.track_distance_m, self.config.perception.track_memory_s
        )
        self.services.tracker = self.object_tracker
        self.script_library = ScriptLibrary(self.data_dir)
        self.services.scripts = self.script_library
        self.sandbox = PythonSandbox(
            self.tool_registry,
            max_output_chars=self.config.execution.python_max_output_chars,
            ask_model_handler=self.ask_model_from_policy,
        )
        self.services.sandbox = self.sandbox
        self.llm = LLMManager(self.config, self.events, self.session_id)
        self.services.llm = self.llm
        from .testing.manager import TestingManager

        self.voice = VoiceController(
            self.config.voice,
            on_command=self._on_voice_command,
            event_bus=self.events,
            session_id=self.session_id,
        )
        # Testing/inspection/evaluation/dataset subsystem (owns POV sessions, observations,
        # autonomous evaluator and the reviewed training dataset).
        self.testing = TestingManager(self)
        self.robot_change_event = threading.Event()

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #

    def start(self) -> None:
        """Start background sampling, resume persisted context and connect the robot."""
        if self._started:
            return
        self.monitor.start_sampling(interval_s=1.0)
        resumed = self.context_manager.resume()
        self._started = True
        self.events.publish(
            self.make_event(
                "app.started",
                {
                    "mode": self.config.mode,
                    "capabilities": self.capabilities,
                    "resumed_objective": resumed.get("objective", ""),
                    "robot_setting": self.config.robot,
                },
                "app",
            )
        )
        if self._connect_on_start:
            setup = self.config.source_setup
            if setup.source == "usb" and setup.usb_cameras and str(self.config.robot).startswith("hardware://"):
                threading.Thread(
                    target=self.cameras.configure_usb_cameras,
                    args=(setup.usb_cameras,),
                    kwargs={"rs_module": self._rs_module},
                    name="open-cameras",
                    daemon=True,
                ).start()
            try:
                self.select_robot(self.config.robot)
            except Exception as exc:  # never let a robot failure prevent the UI from starting
                self.robot_error_traceback = traceback.format_exc()
                logger.exception("Robot selection failed during start")
                self.robot_error = getattr(exc, "message", None) or f"{type(exc).__name__}: {exc}"
                self.events.publish(
                    self.make_event("robot.error", {"robot_id": self.config.robot, "error": self.robot_error}, "app")
                )

    def shutdown(self) -> None:
        """Stop all subsystems and release robot, camera and model resources (idempotent)."""
        if self._shutdown_done:
            return
        self._shutdown_done = True
        try:
            self.events.publish(self.make_event("app.stopping", {}, "app"))
        except Exception:  # pragma: no cover
            pass
        for step in (
            self._shutdown_voice,
            self.llm.close,
            self._shutdown_vla,
            self._shutdown_perception,
            self._shutdown_robot,
            self.calibrations.close,
            self.lerobot_benchmarks.close,
            close_shared_workers,
            self._shutdown_managers,
        ):
            try:
                step()
            except Exception:  # pragma: no cover - shutdown must be best-effort
                logger.exception("Error during shutdown step %s", getattr(step, "__name__", step))
        self.monitor.stop_sampling()
        try:
            self.testing.close()
        except Exception:  # pragma: no cover
            pass
        try:
            self.context_manager._persist()
        except Exception:  # pragma: no cover
            pass
        try:
            self.log_pipeline.stop()
            self.event_store.close()
        except Exception:  # pragma: no cover
            pass

    def _shutdown_voice(self) -> None:
        self.voice.stop_listening()

    def _shutdown_vla(self) -> None:
        self.vla.close()

    def _shutdown_perception(self) -> None:
        self.perception.close()

    def _shutdown_robot(self) -> None:
        if self.robot_system is not None:
            try:
                self.robot_system.disconnect_all()
            except Exception:  # pragma: no cover
                pass
        elif self.robot is not None:
            try:
                if self.robot.is_connected:
                    self.robot.disconnect()
            except Exception:  # pragma: no cover
                pass
        self.robot_system = None
        self.robots = {}
        self.robot = None
        if self.engine is not None:
            try:
                self.engine.close()
            except Exception:  # pragma: no cover
                pass
            self.engine = None
        self.cameras.close_all()
        self._bump_simulation_generation("shutdown", clear_perception=False)

    def _shutdown_managers(self) -> None:
        self._unsub_context()
        self.recorder.close()
        try:
            self.todo_manager.close()
        except Exception:  # pragma: no cover
            pass

    # ------------------------------------------------------------------ #
    # Events & context
    # ------------------------------------------------------------------ #

    def make_event(self, kind: str, data: dict[str, Any] | None = None, source: str = "app") -> Event:
        """Build an :class:`Event` stamped with this session id."""
        return Event(kind=kind, data=data or {}, source=source, session_id=self.session_id)

    def _on_event_context(self, event: Event) -> None:
        if event.kind in _CONTEXT_SKIP_KINDS:
            return
        try:
            self.context_manager.ingest(event)
        except Exception:  # pragma: no cover - context maintenance must never break tools
            logger.exception("Context ingest failed for %s", event.kind)

    def tool_context(self, origin: str = "ui") -> ToolContext:
        """Create a :class:`ToolContext` for direct tool executions."""
        return ToolContext(self.services, session_id=self.session_id, origin=origin)

    def ask_model_from_policy(
        self, question: str, schema: dict[str, Any] | None = None, context: dict[str, Any] | None = None
    ) -> Any:
        """Answer a JSON-formatted question from inside a code-as-policy script.

        Called by the sandbox when code invokes ``ask_model(question, schema=...,
        context=...)``.  The configured reasoning LLM receives the question plus optional
        JSON context and must answer with a JSON value validating against ``schema``
        (a plain JSON object when ``schema`` is omitted).  One validation retry is made
        when the model returns invalid JSON.

        Returns:
            The parsed JSON answer.

        Raises:
            LLMError: ``not_configured``, provider error, or ``invalid_response`` when
                no valid JSON answer is obtained.
        """
        import json as _json

        from .llm.base import LLMMessage
        from .llm.normalize import extract_json, parse_structured_output

        effective_schema = schema if isinstance(schema, dict) and schema else {"type": "object"}
        question = str(question or "").strip()
        if not question:
            raise LLMError("invalid_arguments", "ask_model: question must not be empty.")
        ctx_text = ""
        if context:
            try:
                ctx_text = "\n\nJSON context:\n" + _json.dumps(context, default=str)[:6000]
            except Exception:  # pragma: no cover - defensive
                ctx_text = f"\n\nContext: {context!r}"[:6000]
        system = (
            "You are the reasoning consultant for a robot code-as-policy program. Answer the "
            "question directly and conservatively using only the supplied evidence. Respond with "
            "ONLY a single JSON value that validates against this JSON Schema "
            "(no prose, no code fences): " + _json.dumps(effective_schema, separators=(",", ":"))
        )
        messages = [LLMMessage(role="system", content=system), LLMMessage(role="user", content=question + ctx_text)]
        response_format = {
            "type": "json_schema",
            "json_schema": {"name": "policy_answer", "schema": effective_schema, "strict": True},
        }
        last_errors: list[str] = []
        t0 = time.time()
        for attempt in range(2):
            resp = self.llm.complete(messages, tools=None, response_format=response_format)
            if schema:
                value, errors = parse_structured_output(resp.text, effective_schema)
            else:
                try:
                    value = extract_json(resp.text)
                    errors = [] if isinstance(value, dict) else ["output: expected a JSON object"]
                except ValueError as exc:
                    value, errors = None, [f"extract_error: {exc}"]
            if not errors:
                self.events.publish(
                    self.make_event(
                        "python.ask_model",
                        {
                            "question": question[:500],
                            "schema_keys": sorted((effective_schema.get("properties") or {}).keys()),
                            "answer": value,
                            "provider": resp.provider,
                            "model": resp.model,
                            "attempts": attempt + 1,
                            "latency_ms": round((time.time() - t0) * 1000.0, 1),
                        },
                        "sandbox",
                    )
                )
                return value
            last_errors = errors
            messages = messages + [
                LLMMessage(role="assistant", content=resp.text),
                LLMMessage(
                    role="user",
                    content="Your answer did not validate against the JSON schema: "
                    + "; ".join(errors)
                    + ". Respond again with ONLY valid JSON.",
                ),
            ]
        raise LLMError("invalid_response", "ask_model did not receive a valid JSON answer: " + "; ".join(last_errors))

    @property
    def llm_manager(self) -> LLMManager:
        """Alias of :attr:`llm` used by :class:`~zion_agent.agent.loop.AgentSession`."""
        return self.llm

    # ------------------------------------------------------------------ #
    # Robot / simulation selection & single-source simulation state
    # ------------------------------------------------------------------ #

    @property
    def simulation_generation(self) -> int:
        """Monotonic generation of the single active simulation/robot state."""
        return int(self._simulation_generation)

    def _bump_simulation_generation(self, reason: str, *, clear_perception: bool = True) -> int:
        """Advance the single simulation state generation and invalidate caches."""
        with self._simulation_lock:
            self._simulation_generation += 1
            self._simulation_reason = str(reason)
            self._simulation_started_at = time.time()
            if self.engine is not None:
                try:
                    self.engine.generation = self._simulation_generation
                except Exception:  # pragma: no cover - engine attribute is best-effort
                    pass
            if clear_perception:
                try:
                    self.perception.clear_last_result(reason=reason)
                except Exception:  # pragma: no cover - cache invalidation must not break selection
                    pass
            gen = self._simulation_generation
        try:
            self.events.publish(
                self.make_event(
                    "simulation.changed",
                    {
                        **self.simulation_snapshot(),
                        "reason": str(reason),
                    },
                    "app",
                )
            )
        except Exception:  # pragma: no cover - event bus must not break control
            pass
        return gen

    def note_simulation_reset(self) -> dict[str, Any]:
        """Record that the active simulation was reset (invalidates stale UI/overlays)."""
        self._bump_simulation_generation("reset")
        return self.simulation_snapshot()

    def simulation_snapshot(self) -> dict[str, Any]:
        """Single source of truth describing the active backend/simulation state.

        Used by the Observer tab, live feeds, the Cameras screen, the agent
        context and the OpenCode API.  Contains no simulator ground-truth objects
        or privileged coordinates.
        """
        robot = self.robot
        engine = self.engine
        arms = self.list_arms()
        slots_meta = []
        if self.robot_system is not None:
            try:
                slots_meta = list(self.robot_system.hardware_slots or [])
            except Exception:
                slots_meta = []
        if not slots_meta and self.config.hardware.usb_robots:
            slots_meta = [sl.to_dict() for sl in self.config.hardware.usb_robots]
        kind = getattr(robot, "kind", "") if robot is not None else ""
        if len(arms) > 1 and kind in ("simulation", "hardware"):
            kind = f"multi_{kind}"
        scene = getattr(engine, "scene", "") if engine is not None else ""
        scene_label = ""
        if engine is not None:
            try:
                scene_label = engine.scene_spec.label
            except Exception:
                scene_label = scene
        model_name = ""
        sim_time = None
        if engine is not None:
            model_name = str(getattr(engine, "robot_model_name", ""))
            try:
                sim_time = round(float(engine.data.time), 4)
            except Exception:
                sim_time = None
        if robot is not None and len(arms) > 1:
            connected = all(bool(a.get("connected")) for a in arms)
        elif robot is not None:
            connected = bool(getattr(robot, "is_connected", False))
        else:
            connected = False
        system_id = getattr(self.robot_system, "robot_id", "") if self.robot_system is not None else ""
        if len(arms) > 1 and kind.startswith("multi_"):
            source = "usb" if kind == "multi_hardware" else kind[len("multi_") :]
        elif kind == "simulation":
            source = "simulation"
        elif kind == "hardware":
            source = "usb"
        else:
            source = kind or "none"
        # Enrich arms with configured port/device_id/camera mapping from slots.
        slot_by_arm = {str(sl.get("arm_id", "")): sl for sl in slots_meta if isinstance(sl, dict)}
        arm_entries = []
        for a in arms:
            item = dict(a)
            sl = slot_by_arm.get(str(item.get("arm_id", "")))
            if sl:
                item["port"] = sl.get("port", "")
                item["device_id"] = sl.get("device_id", "")
                item["camera_ids"] = list(sl.get("camera_ids") or [])
                item["slot_kind"] = sl.get("kind", "")
                item["slot_name"] = sl.get("name", "")
            if not item.get("connected"):
                item["error"] = self.robot_error
            arm_entries.append(item)
        return {
            "generation": int(self._simulation_generation),
            "started_at": float(self._simulation_started_at),
            "reason": str(self._simulation_reason),
            "kind": kind,
            "source": source,
            "robot_id": system_id or (getattr(robot, "robot_id", "") if robot is not None else str(self.config.robot)),
            "robot_name": getattr(robot, "name", "") if robot is not None else "",
            "primary_robot_id": getattr(robot, "robot_id", "") if robot is not None else "",
            "connected": connected,
            "connected_count": sum(1 for a in arm_entries if a.get("connected")),
            "robot_count": len(arm_entries) or (1 if robot is not None else 0),
            "dual": len(arm_entries) == 2,
            "arms": arm_entries,
            "slots": slots_meta,
            "scene": scene,
            "scene_label": scene_label,
            "robot_model": model_name,
            "sim_time": sim_time,
            "cameras": self.cameras.list_cameras() if self.cameras is not None else [],
            "error": self.robot_error,
            "single_instance": True,
        }

    def apply_source_setup(
        self,
        source: str,
        *,
        simulation_id: str | None = None,
        usb_robot_id: str | None = None,
        usb_robots: list[Any] | None = None,
        usb_cameras: list[Any] | None = None,
        save: bool = True,
        connect: bool = True,
    ) -> dict[str, Any]:
        """Apply the choice between a simulation and physical robots.

        Args:
            source: ``"simulation"`` or ``"usb"``.
            simulation_id: Unified ``sim://...`` id for the Simulation path.
            usb_robot_id: Base hardware URI for the USB path.
            usb_robots: Robot slot rows/dataclasses with ``arm_id``/robot id,
                ``port``, optional ``name``, ``device_id``, ``kind``.  Stored in
                the shared ``hardware.usb_robots`` schema used by the
                simulation-realism branch.
            usb_cameras: Camera rows with ``name``, ``camera_id``, optional
                ``serial``, ``depth``, ``robot_id`` (arm id or canonical robot id).
            save: Persist the updated configuration to ``<data_dir>/config.yaml``.
            connect: Connect the physical robots too, which powers their motors.

        Returns:
            Structured result with ``ok``, ``source``, ``robot``, ``robots``,
            ``cameras``, ``warnings`` and ``saved_to``.  Missing hardware/driver
            is reported as warnings and still persisted so the normal UI stays
            usable.
        """
        from .config import RobotSlotConfig, save_config

        src = str(source or "").strip().lower()
        if src not in ("simulation", "usb"):
            return {"ok": False, "source": src, "error": "source must be 'simulation' or 'usb'"}
        warnings: list[str] = []
        setup = self.config.source_setup
        if src == "simulation":
            rid = str(simulation_id or setup.simulation_id or "sim://rebot_b601_rs/pick_place").strip()
            if not rid.startswith("sim://"):
                return {"ok": False, "source": src, "error": f"Simulation source must be a sim:// id, got {rid!r}."}
            from .sim.models import REMOVED_ROBOT_MODELS, ROBOT_MODELS

            model_part = rid[len("sim://") :].split("/", 1)[0].split("?", 1)[0]
            if model_part in REMOVED_ROBOT_MODELS:
                return {
                    "ok": False,
                    "source": src,
                    "error": f"Simulation model {model_part!r} was {REMOVED_ROBOT_MODELS[model_part]}.",
                }
            if model_part not in ROBOT_MODELS:
                return {
                    "ok": False,
                    "source": src,
                    "error": f"Unsupported simulation robot model {model_part!r}; supported: {sorted(ROBOT_MODELS)}.",
                }
            setup.source = src
            setup.simulation_id = rid
            setup.configured = True
            self.config.robot = rid
            robot_res = self.select_robot(rid, reuse_if_current=True)
            if not robot_res.get("ok") and robot_res.get("error"):
                warnings.append(str(robot_res.get("error")))
            cam_res: dict[str, Any] = {"ok": True, "cameras": [c["camera_id"] for c in self.cameras.list_cameras()]}
            slots_out: list[dict[str, Any]] = []
        else:
            base_rid = str(usb_robot_id or setup.usb_robot_id or "hardware://rebot_b601_rs").strip()
            if base_rid.startswith("hardware://rebot_b601_rs?") or base_rid.startswith("hardware://lerobot/"):
                base_rid = "hardware://rebot_b601_rs"
            if not base_rid.startswith("hardware://"):
                return {"ok": False, "source": src, "error": f"USB robot must be a hardware:// id, got {base_rid!r}."}
            existing_by_arm = {str(sl.arm_id): sl for sl in (self.config.hardware.usb_robots or [])}
            raw_slots: list[Any]
            if usb_robots is not None:
                raw_slots = list(usb_robots)
            elif self.config.hardware.usb_robots:
                raw_slots = list(self.config.hardware.usb_robots)
            else:
                raw_slots = [
                    {
                        "arm_id": "main",
                        "name": "Main robot",
                        "port": str(getattr(self.config.hardware, "rebot_port", "can0") or "can0"),
                        "device_id": "",
                        "kind": "rebot_b601_rs",
                    }
                ]
            limit = self.config.hardware.max_robots
            if not raw_slots or len(raw_slots) > limit:
                return {
                    "ok": False,
                    "source": src,
                    "error": f"Set up between 1 and {limit} robots; got {len(raw_slots)}.",
                }
            slots: list[RobotSlotConfig] = []
            seen_arms: set[str] = set()
            seen_ports: set[str] = set()
            for i, raw in enumerate(raw_slots):
                if isinstance(raw, RobotSlotConfig):
                    data = raw.to_dict()
                elif isinstance(raw, dict):
                    data = dict(raw)
                else:
                    data = {"arm_id": str(raw)}
                arm_id = str(data.get("arm_id") or data.get("robot_id") or data.get("id") or "").strip()
                port = str(data.get("port") or data.get("can_port") or "").strip()
                if not arm_id:
                    return {"ok": False, "source": src, "error": f"Robot row {i + 1} is missing an ID."}
                if arm_id in seen_arms:
                    return {"ok": False, "source": src, "error": f"Duplicate robot ID {arm_id!r}."}
                if port and port in seen_ports:
                    return {"ok": False, "source": src, "error": f"Duplicate robot port {port!r}."}
                seen_arms.add(arm_id)
                seen_ports.add(port)
                prev = existing_by_arm.get(arm_id)
                slot_kind = str(data.get("kind") or (prev.kind if prev else "rebot_b601_rs") or "rebot_b601_rs")
                if slot_kind != B601_KIND and not lerobot_type(slot_kind):
                    return {"ok": False, "source": src, "error": f"Unknown robot kind {slot_kind!r}."}
                if not port and (slot_kind == B601_KIND or needs_port(lerobot_type(slot_kind))):
                    return {"ok": False, "source": src, "error": f"Robot {arm_id!r} is missing a port."}
                # Fields the caller leaves out keep their configured value.
                known = {f.name for f in dc_fields(RobotSlotConfig)}
                merged = {**(prev.to_dict() if prev else {}), **{k: v for k, v in data.items() if k in known}}
                merged.update(
                    arm_id=arm_id, kind=slot_kind, port=port, camera_ids=[], name=str(merged.get("name") or arm_id)
                )
                if prev is not None and prev.kind != slot_kind:
                    # Limits, calibration and model belong to the previous kind of robot.
                    for name in ("calibration", "limits_deg", "options", "urdf_path", "urdf_tip", "model_confirmed"):
                        if not data.get(name):
                            merged.pop(name, None)
                slots.append(RobotSlotConfig(**merged))
            raw_cams = usb_cameras
            if raw_cams is None:
                raw_cams = [{**asdict(e), "robot_id": self._camera_arm(e, seen_arms)} for e in setup.usb_cameras]
            try:
                entries = self._camera_entries(raw_cams, slots)
            except ValueError as exc:
                return {"ok": False, "source": src, "error": str(exc)}
            setup.source = src
            setup.usb_robot_id = base_rid
            setup.usb_cameras = entries
            setup.configured = True
            self.config.hardware.usb_robots = slots
            if len(slots) == 1:
                self.config.hardware.main_camera_ids = list(slots[0].camera_ids)
                if slots[0].port:
                    self.config.hardware.rebot_port = slots[0].port
            else:
                self.config.hardware.main_camera_ids = []
            self.config.robot = base_rid
            robot_res = self.select_robots(base_rid, connect=connect)
            if connect and not robot_res.get("ok"):
                msg = str(robot_res.get("error") or "robot system not connected")
                warnings.append(f"{base_rid}: {msg}")
            cam_res = self.cameras.configure_usb_cameras(entries, rs_module=self._rs_module)
            for err in cam_res.get("errors", []):
                warnings.append(str(err))
            slots_out = [sl.to_dict() for sl in slots]
        saved_to = ""
        if save:
            try:
                saved_to = str(save_config(self.config))
            except Exception as exc:
                return {
                    "ok": False,
                    "source": src,
                    "error": f"Could not persist setup: {exc}",
                    "robot": robot_res,
                    "cameras": cam_res,
                    "warnings": warnings,
                }
        self.events.publish(
            self.make_event(
                "app.source_setup_saved",
                {
                    "source": src,
                    "robot_id": self.config.robot,
                    "robot_count": len(slots_out) if src == "usb" else len(self.cameras.list_cameras()),
                    "camera_count": len(setup.usb_cameras) if src == "usb" else len(self.cameras.list_cameras()),
                    "warnings": warnings,
                },
                "app",
            )
        )
        return {
            "ok": True,
            "source": src,
            "configured": True,
            "robot": robot_res,
            "robots": slots_out,
            "cameras": cam_res,
            "warnings": warnings,
            "saved_to": saved_to,
            "simulation": self.simulation_snapshot(),
        }

    @staticmethod
    def _camera_entries(rows: list[Any], slots: list[Any]) -> list[Any]:
        """Check camera rows and note each camera in the robot it belongs to.

        Raises:
            ValueError: A row is incomplete, doubled or names an unknown robot.
        """
        from .config import CameraSetupEntry

        by_name: dict[str, Any] = {}
        for slot in slots:
            robot_id = RobotRegistry._slot_robot_id(slot, multi=len(slots) > 1)
            slot.camera_ids = []
            for key in (str(slot.name), robot_id, slot.arm_id):
                by_name[key.lower()] = (slot, robot_id)
        entries: list[Any] = []
        ids: set[str] = set()
        names: set[str] = set()
        for i, raw in enumerate(rows):
            data = asdict(raw) if isinstance(raw, CameraSetupEntry) else dict(raw)
            camera_id = str(data.get("camera_id") or data.get("id") or "").strip()
            name = str(data.get("name") or camera_id).strip()
            if not camera_id:
                raise ValueError(f"Camera row {i + 1} is missing an ID.")
            if camera_id in ids:
                raise ValueError(f"Duplicate camera ID {camera_id!r}.")
            if name.lower() in names:
                raise ValueError(f"Duplicate camera name {name!r}.")
            ids.add(camera_id)
            names.add(name.lower())
            arm = str(data.get("assigned_arm_id") or data.get("arm_id") or data.get("robot_id") or "").strip()
            slot, robot_id = (
                by_name.get(arm.lower(), (None, "")) if arm or not slots else by_name[slots[0].arm_id.lower()]
            )
            if slot is None and arm:
                raise ValueError(f"Camera {name!r} is assigned to unknown robot {arm!r}.")
            if slot is not None:
                slot.camera_ids.append(camera_id)
            entries.append(
                CameraSetupEntry(
                    name=name,
                    camera_id=camera_id,
                    serial=str(data.get("serial") or "").strip(),
                    robot_id=robot_id,
                    type=str(data.get("type") or "realsense"),
                    options=dict(data.get("options") or {}),
                    enabled=bool(data.get("enabled", True)),
                    depth=bool(data.get("depth", True)),
                    width=int(data.get("width") or 0),
                    height=int(data.get("height") or 0),
                    fps=float(data.get("fps") or 0.0),
                )
            )
        return entries

    def save_cameras(self, rows: list[Any]) -> dict[str, Any]:
        """Replace the physical cameras and open each once. Robots keep running.

        Returns:
            ``ok``, ``error`` when the rows were refused, and ``warnings`` for cameras that did not open.
        """
        from .config import save_config

        slots = copy.deepcopy(self.config.hardware.usb_robots)
        try:
            entries = self._camera_entries(rows, slots)
        except ValueError as exc:
            return {"ok": False, "error": str(exc), "warnings": []}
        before = {c: s.arm_id for s in self.config.hardware.usb_robots for c in s.camera_ids}
        for slot, checked in zip(self.config.hardware.usb_robots, slots):
            slot.camera_ids = checked.camera_ids
            for camera in checked.camera_ids:
                override = self.config.cameras.overrides.get(camera)
                if override is not None and before.get(camera, slot.arm_id) != slot.arm_id:
                    override.placement = {}  # its place was measured from another robot
        self.config.hardware.main_camera_ids = list(slots[0].camera_ids) if len(slots) == 1 else []
        self.config.source_setup.usb_cameras = entries
        result = self.cameras.configure_usb_cameras(entries, rs_module=self._rs_module)
        save_config(self.config)
        self.events.publish(
            self.make_event(
                "app.source_setup_saved", {"camera_count": len(entries), "warnings": result["errors"]}, "app"
            )
        )
        return {"ok": True, "error": "", "warnings": list(result["errors"])}

    def _hand_pose(self, camera_id: str) -> dict[str, Any] | None:
        """Pose of the hand that carries a camera. None when it is not known or only assumed."""
        arm = next((s.arm_id for s in self.config.hardware.usb_robots if camera_id in s.camera_ids), "")
        robot = self.robots.get(arm) if arm else self.robot if len(self.robots) == 1 else None
        if robot is None or robot.kind != "hardware" or not robot.is_connected:
            return None  # physical cameras stay open while a simulation runs
        try:
            state = robot.get_state()
        except RobotError:
            return None
        if state.tcp_pose is None or state.extra.get("unmeasured_joints"):
            return None
        return state.tcp_pose.to_dict()

    def place_camera(
        self, camera: str, points: list[dict[str, Any]], size: tuple[int, int], *, on_arm: bool = False
    ) -> dict[str, Any]:
        """Work out and save where a camera stands. No points forget it. See :func:`cameras.placement.place_camera`."""
        from .config import save_config

        placement = self.cameras.set_placement(camera, points, size, on_arm=on_arm)
        save_config(self.config)
        return placement

    def lerobot_camera_types(self) -> dict[str, Any]:
        """Every camera type of the installed LeRobot, with its options. Starts LeRobot when needed."""
        return shared_worker(self.config).call("camera_types", timeout_s=60.0)["types"]

    def save_policies(self, policies: list[dict[str, Any]], *, selected: str, backend: str, remote_url: str) -> None:
        """Replace the learned policies and where they run. A policy loads when it is used.

        Raises:
            ValueError: A policy is not complete, two share a name, or one is running.
        """
        from .config import PolicyProfile, save_config

        changes: dict[str, Any] = {"backend": backend, "policy": selected, "remote_url": remote_url}
        if self.vla.status()["running_execution_id"]:
            raise ValueError("A policy is running. Stop it first.")
        for row in policies:
            if not row.get("name") or not row.get("path"):
                raise ValueError("Every policy needs a name and a path.")
        checked = replace(self.config.vla, policies=[PolicyProfile(**row) for row in policies], **changes)
        for name in ("policies", *changes):
            setattr(self.config.vla, name, getattr(checked, name))
        self.vla.apply_config()
        save_config(self.config)
        self.events.publish(self.make_event("app.config_changed", {"section": "vla"}, "app"))

    def search_policies(self, text: str) -> list[dict[str, Any]]:
        """LeRobot policies on the Hub that match a text, most downloaded first."""
        return shared_worker(self.config, role="data").call("policy_search", timeout_s=60.0, query=text)

    def _camera_arm(self, entry: Any, arms: set[str]) -> str:
        """The robot a saved camera belongs to, or an empty text when that robot was removed.

        Robot ids contain the port and change with the number of robots, so the id saved with the
        camera is looked up in the robots of the previous setup.
        """
        for slot in self.config.hardware.usb_robots:
            ids = {slot.arm_id, *(RobotRegistry._slot_robot_id(slot, multi=multi) for multi in (True, False))}
            if entry.camera_id in slot.camera_ids or entry.robot_id in ids:
                return slot.arm_id if slot.arm_id in arms else ""
        return ""

    def connect_robots(self) -> dict[str, Any]:
        """Connect the physical robots of the setup. Refused while one of them is not calibrated."""
        return self.select_robots(self.config.robot)

    def disconnect_robots(self) -> None:
        """Disconnect every robot. A physical arm loses power and can fall."""
        with self._lock:
            if self.robot_system is not None:
                self.robot_system.disconnect_all()
            self.robot_error = ""
        self.events.publish(self.make_event("robot.disconnected", {"robot_id": self.config.robot}, "app"))

    def lerobot_robot_types(self) -> dict[str, Any]:
        """Every robot type of the installed LeRobot, with its options. Starts LeRobot when needed."""
        return shared_worker(self.config).call("robot_types", timeout_s=60.0)["types"]

    def list_robots(self) -> list[dict[str, Any]]:
        """Selectable robots and simulations (unified selector data)."""
        return [d.to_dict() for d in RobotRegistry.discover()]

    def get_robot(self, selector: str | None = None) -> Any:
        """Resolve a robot/arm selector (``None`` = primary) to an adapter."""
        if selector is None or str(selector).strip() == "":
            if self.robot_system is not None:
                return self.robot_system.resolve(None)
            return self.robot
        if self.robot_system is not None:
            return self.robot_system.resolve(str(selector))
        if self.robot is not None and str(selector).lower() in (
            str(getattr(self.robot, "arm_id", "main")).lower(),
            str(getattr(self.robot, "robot_id", "")).lower(),
        ):
            return self.robot
        raise RobotError(
            "unknown_arm",
            f"Unknown robot/arm selector {selector!r}.",
            {"available_arms": [getattr(self.robot, "arm_id", "main")] if self.robot else []},
        )

    def list_arms(self) -> list[dict[str, Any]]:
        """Return the active robot system description (arms, ids, connection state)."""
        if self.robot_system is not None:
            try:
                return list(self.robot_system.describe()["arms"])
            except Exception:
                return [
                    {
                        "arm_id": aid,
                        "robot_id": getattr(r, "robot_id", ""),
                        "name": getattr(r, "name", ""),
                        "kind": getattr(r, "kind", ""),
                        "connected": bool(getattr(r, "is_connected", False)),
                    }
                    for aid, r in self.robots.items()
                ]
        if self.robot is not None:
            return [
                {
                    "arm_id": getattr(self.robot, "arm_id", "main"),
                    "robot_id": getattr(self.robot, "robot_id", ""),
                    "name": getattr(self.robot, "name", ""),
                    "kind": getattr(self.robot, "kind", ""),
                    "connected": bool(getattr(self.robot, "is_connected", False)),
                }
            ]
        return []

    def _configure_camera_bindings(self) -> None:
        """Bind simulation/physical cameras to the robot/arm they belong to."""
        bindings: dict[str, str] = {}
        try:
            if self.robot_system is not None and self.engine is not None:
                cam_arm = dict(getattr(self.engine, "get_info", lambda: {})().get("camera_arm_map", {}))
                scene = getattr(self.engine, "scene", "")
                for cam_name, arm in cam_arm.items():
                    robot = self.robot_system.resolve(arm)
                    bindings[f"sim:{scene}:{cam_name}"] = robot.robot_id
            if self.robot_system is not None:
                for b in self.robot_system.camera_bindings():
                    rid = b["robot_id"]
                    for cid in b.get("camera_ids", []):
                        bindings[cid] = rid
            if bindings and hasattr(self.cameras, "bind_camera_robots"):
                self.cameras.bind_camera_robots(bindings)
        except Exception:  # pragma: no cover - camera binding must never block selection
            logger.exception("Failed to configure camera/robot bindings")

    @staticmethod
    def _compose_robot_list(robot_ids: str | list[str] | tuple[str, ...]) -> list[str]:
        if isinstance(robot_ids, (list, tuple)):
            return [str(r) for r in robot_ids if str(r).strip()]
        s = str(robot_ids).strip()
        if "," in s and "://" in s:
            return [p.strip() for p in s.split(",") if p.strip()]
        return [s]

    def select_robots(self, robot_ids: str | list[str], *, connect: bool = True) -> dict[str, Any]:
        """Build one or more robots and connect them unless ``connect`` is off.

        Args:
            robot_ids: A single URI (``sim://rebot_b601_rs/...``,
                ``hardware://rebot_b601_rs``) or a list/comma-separated pair of
                hardware URIs with distinct arm selectors/ports. Removed
                mock/placeholder/LeRobot IDs are rejected explicitly.
                Configured USB/CAN rosters (``config.hardware.usb_robots``) are
                built when selecting ``hardware://rebot_b601_rs``.
        """
        ids = self._compose_robot_list(robot_ids)
        if not ids:
            raise RobotError("invalid_robot_count", "No robot id supplied.")
        limit = self.config.hardware.max_robots
        if len(ids) > limit:
            raise RobotError("invalid_robot_count", f"At most {limit} robots are allowed, got {len(ids)}.")
        with self._lock:
            old_system = self.robot_system
            old_robot = self.robot
            if old_system is not None:
                old_system.disconnect_all()
            elif old_robot is not None:
                try:
                    if old_robot.is_connected:
                        old_robot.disconnect()
                except Exception:  # pragma: no cover
                    pass
            if old_system is None and old_robot is not None:
                self.events.publish(self.make_event("robot.disconnected", {"robot_id": old_robot.robot_id}, "app"))
            elif old_system is not None:
                for arm_id, r in old_system.items():
                    self.events.publish(
                        self.make_event("robot.disconnected", {"robot_id": r.robot_id, "arm_id": arm_id}, "app")
                    )
            if self.engine is not None:
                try:
                    self.engine.close()
                except Exception:  # pragma: no cover
                    pass
                self.engine = None
            self.robot_system = None
            self.robots = {}
            self.robot = None
            self.robot_error = ""
            self.robot_error_traceback = ""
            primary_uri = ids[0]
            self.config.robot = primary_uri if len(ids) == 1 else ",".join(ids)
            if ids == ["none"]:  # chosen, so not an error
                self.cameras.attach_robot(None, None)
                self._bump_simulation_generation("no_robot")
                return {
                    "ok": True,
                    "robot_id": "none",
                    "connected": False,
                    "error": "",
                    "arm_names": [],
                    "robot_count": 0,
                    "dual": False,
                    "robots": [],
                }
            try:
                if len(ids) == 1:
                    system, engine = RobotRegistry.create_system(ids[0], self.config)
                else:
                    from collections import OrderedDict

                    arms: "OrderedDict[str, Any]" = OrderedDict()
                    slots_meta = []
                    for uri in ids:
                        info = RobotRegistry.parse(uri)
                        if info.get("kind") == "simulation":
                            raise RobotError(
                                "invalid_robot_count",
                                "Simulated arms must share one scene; they cannot be combined with other robots.",
                            )
                        sub, _sub_engine = RobotRegistry.create_system(uri, self.config)
                        aid = sub.primary_name
                        if aid in arms:
                            raise RobotError(
                                "duplicate_arm", f"Two robots resolved to arm id {aid!r}; use distinct port/arm names."
                            )
                        arms[aid] = sub.primary
                        slots_meta.extend(sub.hardware_slots)
                    system = RobotSystem(
                        arms,
                        engine=None,
                        robot_id=",".join(ids),
                        label=f"{len(arms)} connected robots",
                        hardware_slots=slots_meta,
                    )
                    engine = None
            except Exception as exc:
                self.robot_error_traceback = traceback.format_exc()
                logger.exception("Failed to create robot %s", primary_uri)
                self.robot_error = getattr(exc, "message", None) or f"{type(exc).__name__}: {exc}"
                self.cameras.attach_robot(None, None)
                self.events.publish(
                    self.make_event("robot.error", {"robot_id": primary_uri, "error": self.robot_error}, "app")
                )
                self._bump_simulation_generation(f"robot_error:{primary_uri}")
                return {
                    "ok": False,
                    "robot_id": primary_uri,
                    "connected": False,
                    "error": self.robot_error,
                    "arm_names": [],
                    "robot_count": 0,
                    "dual": False,
                    "robots": [],
                }
            self.robot_system = system
            self.robots = system.robots
            self.robot = system.primary
            self.engine = engine
            if engine is not None and getattr(self.robot, "engine", None) is not engine:
                raise RuntimeError("Simulation robot and application engine are not the same instance.")
            if engine is not None:
                self.cameras.attach_robot(self.robot, engine)
            else:
                self.cameras.attach_robot(self.robot, None)
            connected = False
            try:
                if connect and self.config.robot != "none":
                    system.connect_all()
                    connected = bool(system.is_connected)
            except RobotError as exc:
                self.robot_error = exc.message
                connected = False
                self.events.publish(
                    self.make_event("robot.error", {"robot_id": primary_uri, "error": exc.to_dict()}, "app")
                )
            except Exception as exc:
                self.robot_error = getattr(exc, "message", None) or f"{type(exc).__name__}: {exc}"
                connected = False
                self.events.publish(
                    self.make_event("robot.error", {"robot_id": primary_uri, "error": self.robot_error}, "app")
                )
            self._configure_camera_bindings()
            arm_entries = []
            for aid, r in system.items():
                entry = {
                    "arm_id": aid,
                    "robot_id": r.robot_id,
                    "name": r.name,
                    "kind": r.kind,
                    "connected": bool(getattr(r, "is_connected", False)),
                }
                try:
                    st = r.get_state()
                    entry["joint_positions_deg"] = st.joint_positions_deg
                    entry["force_telemetry"] = r.get_force_telemetry()
                except Exception:
                    pass
                arm_entries.append(entry)
            self._bump_simulation_generation(f"select_robots:{self.config.robot}")
            summary = {
                "robot_id": system.robot_id,
                "name": system.name,
                "kind": system.kind,
                "connected": connected,
                "error": self.robot_error,
                "cameras": [c["camera_id"] for c in self.cameras.list_cameras()],
                "arm_names": list(system.arm_names),
                "robot_count": len(system),
                "dual": bool(system.is_dual),
                "robots": arm_entries,
                "primary_robot_id": self.robot.robot_id,
            }
            self.events.publish(
                self.make_event("robot.connected" if connected else "robot.disconnected", summary, "app")
            )
            self.robot_change_event.set()
            self.robot_change_event.clear()
            return {"ok": connected, **summary}

    def select_robot(self, robot_id: str, *, reuse_if_current: bool = False) -> dict[str, Any]:
        """Disconnect current robot(s), build and (optionally) connect ``robot_id``.

        Backwards-compatible single-selector facade; ``reuse_if_current`` keeps
        the one running simulation instance when the same scene is selected.
        """
        old = self.robot
        if (
            reuse_if_current
            and old is not None
            and self.engine is not None
            and len(self.robots) <= 1
            and getattr(old, "robot_id", "") == robot_id
            and getattr(old, "is_connected", False)
            and getattr(old, "engine", None) is self.engine
        ):
            self.config.robot = robot_id
            summary = {
                "robot_id": old.robot_id,
                "name": old.name,
                "kind": old.kind,
                "connected": True,
                "reused": True,
                "error": "",
                "arm_names": list(self.robots.keys()) or ["main"],
                "robot_count": len(self.robots) or 1,
                "dual": False,
                "robots": self.list_arms(),
                "cameras": [c["camera_id"] for c in self.cameras.list_cameras()],
            }
            self.events.publish(self.make_event("robot.connected", summary, "app"))
            return {"ok": True, **summary}
        return self.select_robots(robot_id)

    def vla_context(self) -> dict[str, Any]:
        """Context used by VLA backends (current robot, cameras, perception)."""
        return {
            "robot": self.robot,
            "robots": self.robots,
            "robot_system": self.robot_system,
            "cameras": self.cameras,
            "perception": self.perception,
            "engine": self.engine,
        }

    # ------------------------------------------------------------------ #
    # Tools & Python
    # ------------------------------------------------------------------ #

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None, *, origin: str = "ui") -> ToolResult:
        """Execute a registered tool through the unified registry."""
        return self.tool_registry.execute(name, arguments or {}, self.tool_context(origin))

    def run_python(self, code: str, *, timeout_s: float | None = None, origin: str = "ui") -> ToolResult:
        """Execute sandboxed Python (same path as the ``execute_python`` tool)."""
        args: dict[str, Any] = {"code": code}
        if timeout_s is not None:
            args["timeout_s"] = float(timeout_s)
        return self.call_tool("execute_python", args, origin=origin)

    def set_objective(self, objective: str) -> ToolResult:
        """Persist the session objective via the TODO tool (emits ``todo.objective_set``)."""
        return self.call_tool("todo_set_objective", {"objective": objective}, origin="ui")

    def segment(self, camera: str, prompts: list[str] | str, **kwargs: Any) -> dict[str, Any]:
        """Run segmentation on a camera via the perception manager (raises on failure).

        When an episode is being recorded, the source image is stored in the episode.
        """
        result = self.perception.segment(self.cameras, camera, prompts, **kwargs)
        if isinstance(result, dict):
            result.setdefault("sim_generation", self.simulation_generation)
            result.setdefault("sim_scene", getattr(self.engine, "scene", "") if self.engine is not None else "")
        if self.recorder.is_recording and result.get("source_image_path"):
            try:
                import numpy as np
                from PIL import Image

                rgb = np.asarray(Image.open(result["source_image_path"]).convert("RGB"), dtype=np.uint8)
                state = None
                if self.robot is not None and self.robot.is_connected:
                    state = self.robot.get_state().to_dict()
                self.recorder.record_frame(
                    result.get("camera", camera),
                    rgb=rgb,
                    robot_state=state,
                    meta={
                        "source": "segment",
                        "request_id": result.get("request_id"),
                        "provider": result.get("provider"),
                        "instance_count": result.get("instance_count"),
                    },
                )
            except Exception:  # pragma: no cover - recording must never break segmentation
                logger.exception("Failed to record segmentation frame")
        return result

    # ------------------------------------------------------------------ #
    # Recording & datasets
    # ------------------------------------------------------------------ #

    def start_recording(self, objective: str | None = None, robot_id: str | None = None) -> dict[str, Any]:
        """Start a dataset episode; returns the episode record."""
        obj = objective if objective is not None else self.todo_manager.get_objective()
        rid = robot_id or (self.robot.robot_id if self.robot is not None else "")
        ep_id = self.recorder.start_episode(
            obj or "(no objective)",
            robot_id=rid,
            metadata={
                "mode": self.config.mode,
                "session_id": self.session_id,
                "scene": self.config.robot,
                "robot_system_id": getattr(self.robot_system, "robot_id", rid),
                "arms": list(self.robots.keys()) if self.robots else ["main"],
                "robot_count": len(self.robots) if self.robots else 1,
            },
        )
        self.events.publish(
            self.make_event("recording.started", {"episode_id": ep_id, "objective": obj, "robot_id": rid}, "recording")
        )
        # Store initial observations (RGB and, when enabled, depth) as the episode baseline.
        try:
            self.record_observation(depth=bool(self.config.recording.record_depth))
        except Exception:  # pragma: no cover - camera failure must not abort recording
            logger.exception("Failed to store initial observations")
        return self.recorder.get_episode(ep_id) or {"id": ep_id}

    def stop_recording(
        self, status: str = "completed", verification: dict[str, Any] | None = None
    ) -> dict[str, Any] | None:
        """Finalise the active dataset episode."""
        ep = self.recorder.end_episode(status, verification)
        if ep is not None:
            self.events.publish(
                self.make_event(
                    "recording.stopped",
                    {
                        "episode_id": ep["id"],
                        "status": status,
                        "frames": ep.get("frame_count"),
                        "events": ep.get("event_count"),
                    },
                    "recording",
                )
            )
        return ep

    def record_observation(self, camera: str | None = None, *, depth: bool = True) -> list[dict[str, Any]]:
        """Capture camera frame(s) and store them in the active episode (no-op if not recording)."""
        if not self.recorder.is_recording:
            return []
        names = [camera] if camera else [m["camera_id"] for m in self.cameras.list_cameras() if m.get("enabled", True)]
        out: list[dict[str, Any]] = []
        state = None
        if self.robot is not None and self.robot.is_connected:
            try:
                state = self.robot.get_state().to_dict()
            except Exception:
                state = None
        for name in names:
            try:
                frame = self.cameras.capture(name, rgb=True, depth=depth, emit_event=False)
            except Exception as exc:
                out.append({"camera": name, "error": str(exc)})
                continue
            try:
                rec = self.recorder.record_observation(
                    frame.camera, frame, robot_state=state, record_depth=bool(depth) if depth else None
                )
                if rec:
                    out.append(rec)
            finally:
                frame.release()
        return out

    def export_dataset(self, out_dir: str | Path | None = None) -> dict[str, Any]:
        """Export all recorded episodes to ``data/exports/export_<timestamp>`` (or ``out_dir``)."""
        target = Path(out_dir) if out_dir else self.data_dir / "exports" / time.strftime("export_%Y%m%d_%H%M%S")
        manifest = self.recorder.export_all(target)
        self.events.publish(
            self.make_event(
                "dataset.exported",
                {
                    "out_dir": str(target),
                    "episodes": len(manifest.get("episodes", [])),
                    "lerobot_format": manifest["lerobot"]["format"],
                },
                "dataset",
            )
        )
        return manifest

    # ------------------------------------------------------------------ #
    # Configuration
    # ------------------------------------------------------------------ #

    def set_mode(self, mode: str) -> dict[str, Any]:
        """Switch operating mode (lightweight/normal/remote) and apply presets."""
        from .config import get_mode_preset

        get_mode_preset(mode)  # validates
        self.config.mode = mode
        self.config.apply_mode_defaults()
        self.cameras.apply_config_settings()
        preset = self.config.preset
        self.events.publish(self.make_event("app.mode_changed", {"mode": mode, "preset": preset.__dict__}, "app"))
        return {"mode": mode, "preset": preset.__dict__}

    def replace_config(self, new_cfg: AppConfig, *, save: bool = True) -> dict[str, Any]:
        """Apply an edited configuration in place (managers keep their references).

        Rebuilds providers whose selection changed (perception, VLA, LLM),
        updates camera settings, saves the config file when ``save`` is True.
        """
        mode_before = self.config.mode
        for f in dc_fields(AppConfig):
            setattr(self.config, f.name, copy.deepcopy(getattr(new_cfg, f.name)))
        if self.config.mode != mode_before:
            self.config.apply_mode_defaults()
        self.services.config = self.config
        self.cameras.config = self.config
        self.cameras.apply_config_settings()
        errors: list[str] = []
        try:
            self.perception.config = self.config
            self.perception.cfg = self.config.perception
            self.object_tracker.gate_m = self.config.perception.track_distance_m
            self.object_tracker.max_age_s = self.config.perception.track_memory_s
            self.perception.set_provider(self.config.perception.provider)
        except Exception as exc:
            errors.append(f"perception: {exc}")
        try:
            self.vla.config = self.config
            self.vla.apply_config()
        except Exception as exc:
            errors.append(f"vla: {exc}")
        try:
            self.llm.reconfigure()
        except Exception as exc:
            errors.append(f"llm: {exc}")
        try:
            self.voice.config = self.config.voice
            self.voice.normalizer.wake_word = self.config.voice.wake_word
            self.voice.normalizer.wake_aliases = list(self.config.voice.wake_aliases)
        except Exception as exc:
            errors.append(f"voice: {exc}")
        self.recorder.config = self.config.recording
        self.context_manager.config = self.config.context
        saved_to = ""
        if save:
            try:
                saved_to = str(save_config(self.config))
            except Exception as exc:
                errors.append(f"save: {exc}")
        self.events.publish(self.make_event("app.config_changed", {"mode": self.config.mode, "errors": errors}, "app"))
        return {"ok": not errors, "errors": errors, "saved_to": saved_to}

    # ------------------------------------------------------------------ #
    # Status snapshots
    # ------------------------------------------------------------------ #

    def memory_snapshot(self, sample: bool = True) -> dict[str, Any]:
        """Current memory/CPU snapshot plus peak RSS and a short history."""
        snap = self.monitor.snapshot() if sample else self.monitor.latest()
        d = snap.to_dict()
        d["peak_rss_mb"] = self.monitor.peak_rss_mb
        d["baseline_rss_mb"] = self.monitor.baseline_rss_mb
        return d

    def environment_snapshot(self) -> dict[str, Any]:
        """Compact environment summary used for prompts and UI (no side effects)."""
        out: dict[str, Any] = {
            "mode": self.config.mode,
            "robot": None,
            "robots": [],
            "robot_system": None,
            "cameras": [],
            "tasks": None,
        }
        robot = self.robot
        arms = self.list_arms()
        if arms:
            out["robots"] = [
                {
                    "arm_id": a.get("arm_id", "main"),
                    "robot_id": a.get("robot_id", ""),
                    "name": a.get("name", ""),
                    "kind": a.get("kind", ""),
                    "connected": bool(a.get("connected", False)),
                }
                for a in arms
            ]
        if self.robot_system is not None:
            try:
                out["robot_system"] = self.robot_system.describe()
            except Exception:  # pragma: no cover
                out["robot_system"] = {"arm_names": list(self.robots.keys()), "robot_count": len(self.robots)}
        if robot is not None:
            entry: dict[str, Any] = {
                "robot_id": robot.robot_id,
                "name": robot.name,
                "kind": robot.kind,
                "connected": bool(robot.is_connected),
                "estop_latched": bool(getattr(robot, "estop_latched", False)),
            }
            try:
                caps = robot.get_capabilities()
                entry["capabilities_summary"] = caps.summary()
                entry["capabilities"] = {
                    "arm_dof": caps.arm_dof,
                    "joint_names": caps.joint_names,
                    "gripper_joint": caps.gripper_joint,
                    "control_modes": caps.control_modes,
                    "supports_cartesian": caps.supports_cartesian,
                    "supports_collision_checking": caps.supports_collision_checking,
                    "force_source": caps.force_source,
                    "position_feedback": caps.position_feedback,
                    "unmeasured_joints": caps.unmeasured_joints,
                    "workspace": caps.workspace,
                    "end_effector": caps.end_effector,
                    "approximation": caps.approximation,
                }
            except Exception:  # pragma: no cover
                pass
            if robot.is_connected:
                try:
                    st = robot.get_state()
                    entry["joint_positions_deg"] = {k: round(float(v), 2) for k, v in st.joint_positions_deg.items()}
                    entry["gripper_open_percent"] = round(float(st.gripper_open_percent), 1)
                    entry["tcp_pose"] = st.tcp_pose.to_dict() if st.tcp_pose else None
                    tel = robot.get_force_telemetry()
                    entry["force_telemetry"] = {
                        k: tel.get(k)
                        for k in (
                            "force_source",
                            "applied_force_n",
                            "grip_strength_n",
                            "contact_impulses_ns",
                            "torque_nm",
                            "overload",
                            "slip",
                            "damage",
                            "limits",
                        )
                    }
                except Exception as exc:
                    entry["state_error"] = str(exc)
            out["robot"] = entry
        else:
            out["robot"] = {"connected": False, "error": self.robot_error}
        try:
            out["cameras"] = [
                {
                    "camera_id": c["camera_id"],
                    "alias": c.get("alias", ""),
                    "kind": c.get("kind"),
                    "connected": c.get("connected"),
                    "enabled": c.get("enabled"),
                }
                for c in self.cameras.list_cameras()
            ]
        except Exception:  # pragma: no cover
            pass
        try:
            out["tasks"] = {
                "objective": self.todo_manager.get_objective(),
                "counts": self.todo_manager.counts(),
                "next_actionable": [
                    {"id": t["id"], "title": t["title"]} for t in self.todo_manager.next_actionable()[:5]
                ],
            }
        except Exception:  # pragma: no cover
            pass
        return out

    # ------------------------------------------------------------------ #
    # Agent (future LLM loop; optional)
    # ------------------------------------------------------------------ #

    def run_agent(
        self,
        objective: str,
        *,
        provider: Any = None,
        response_schema: dict[str, Any] | None = None,
        max_iterations: int | None = None,
        look_only: bool = False,
    ) -> AgentRunResult:
        """Run the tool-calling agent loop with the configured (or injected) LLM provider.

        ``look_only`` gives the model cameras, perception and robot state, and nothing that moves the robot.
        """
        if not self._agent_lock.acquire(blocking=False):
            message = "The agent is already working. Stop it or wait until it is done."
            error = {"code": "busy", "message": message}
            return AgentRunResult(ok=False, objective=objective, stop_reason="busy", error=error)
        old = self.llm.provider
        if provider is not None:
            self.llm.set_provider(provider)
        try:
            session = AgentSession(self, session_id=self.session_id, max_iterations=max_iterations, look_only=look_only)
            self._agent_session = session
            return session.run(objective, response_schema=response_schema)
        finally:
            self._agent_session = None
            self._agent_lock.release()
            if provider is not None:
                self.llm.set_provider(old)

    def stop_agent(self) -> None:
        """Stop the running agent, its policy and the motion in progress. The robot holds its pose."""
        session = self._agent_session
        if session is None:
            return
        session.request_stop()
        if not session.look_only:
            self.call_tool("stop_motion")

    @property
    def estop_latched(self) -> bool:
        """True while the emergency stop of any robot is latched."""
        return bool(getattr(self.robot_system or self.robot, "estop_latched", False))

    def _on_voice_command(self, command: str, meta: dict[str, Any]) -> None:
        """Voice command callback: records the request as an event for the operator/LLM."""
        self.events.publish(self.make_event("voice.command_received", {"command": command, **meta}, "voice"))


def create_app(config_path: str | Path | None = None, **kwargs: Any) -> HarnessApp:
    """Load config from disk (or defaults) and construct a :class:`HarnessApp`."""
    from .config import load_config

    cfg = load_config(config_path) if config_path else AppConfig()
    return HarnessApp(cfg, **kwargs)
