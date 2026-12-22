"""Real MuJoCo environment wrapper for online GRPO rollouts and smoke tests.

Each rollout uses the production :class:`~zion_agent.app.HarnessApp` and the
exact model-facing :class:`~zion_agent.testing.interaction.POVSession`
(system prompt, tools, ToolRegistry execution and sim-to-real sanitization).
Post-attempt verification is independent (simulator ground truth / scenario
verifier); ground truth never enters the session messages.  ``mujoco`` and the
app are imported lazily so importing this module is lightweight.
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any

from ..context import estimate_tokens
from ..sim2real import audit_payload, sanitize_model_payload


class MuJoCoGRPOEnv:
    """Reset/step/verify wrapper around one HarnessApp simulation.

    Args:
        scene: Simulation scene id (e.g. ``pick_place``).
        scenario_id: Built-in scenario id used for independent verification.
        data_dir: Optional persistent data dir; a temp dir is used when omitted.
        render_width / render_height: Camera render size (small desktop default).
        perception_provider: Explicit provider (``fallback`` for CPU/no AI smoke).
    """

    def __init__(self, *, scene: str = "pick_place", scenario_id: str | None = None,
                 data_dir: str | Path | None = None, render_width: int = 160,
                 render_height: int = 120, perception_provider: str = "fallback",
                 vla_backend: str = "none", robot_model: str = "rebot_b601_rs"):
        self.scene = str(scene)
        self.robot_model = str(robot_model)
        self.scenario_id = scenario_id or ("grasp_cube" if scene == "pick_place" else "")
        self.data_dir = str(data_dir) if data_dir is not None else tempfile.mkdtemp(prefix="zion_agent_grpo_")
        self.render_width = int(render_width)
        self.render_height = int(render_height)
        self.perception_provider = perception_provider
        self.vla_backend = vla_backend
        self.app: Any = None
        self.session: Any = None
        self.initial_gt: dict[str, list[float]] = {}
        self.initial_robot_state: dict[str, Any] | None = None
        self.initial_environment: dict[str, Any] | None = None

    # -- lifecycle ---------------------------------------------------------- #

    def _ensure_app(self) -> Any:
        if self.app is not None:
            return self.app
        try:
            import mujoco  # noqa: F401
        except Exception as exc:
            raise RuntimeError("MuJoCo is required for MuJoCoGRPOEnv (pip install mujoco).") from exc
        from ..app import HarnessApp
        from ..config import AppConfig

        cfg = AppConfig()
        cfg.robot = f"sim://{self.robot_model}/{self.scene}"
        cfg.storage.data_dir = self.data_dir
        cfg.storage.config_file = str(Path(self.data_dir) / "config.yaml")
        cfg.sim.render_width = self.render_width
        cfg.sim.render_height = self.render_height
        cfg.perception.provider = self.perception_provider
        cfg.vla.backend = self.vla_backend
        self.app = HarnessApp(cfg)
        self.app.start()
        if self.app.engine is None:
            raise RuntimeError(f"Could not start simulation scene {self.scene!r}: {getattr(self.app, 'robot_error', '')}")
        return self.app

    def reset(self, *, objective: str | None = None, scene: str | None = None,
              scenario_id: str | None = None) -> dict[str, Any]:
        """Reset the simulation and start a fresh POV session; returns prompt info."""
        if scene is not None and scene != self.scene:
            self.close(keep_dir=True)
            self.scene = str(scene)
        if scenario_id is not None:
            self.scenario_id = str(scenario_id)
        app = self._ensure_app()
        if scene is not None:
            rid = f"sim://{self.robot_model}/{self.scene}"
            res = app.select_robot(rid)
            if not res.get("ok"):
                raise RuntimeError(f"select_robot failed: {res}")
        # Reset simulation (tool path) and settle.
        app.call_tool("reset_simulation", {}, origin="grpo")
        eng = app.engine
        if eng is not None and hasattr(eng, "settle"):
            try:
                eng.settle(0.25)
            except Exception:
                pass
        self.initial_gt = self._gt()
        try:
            self.initial_robot_state = app.robot.get_state().to_dict() if app.robot is not None else None
        except Exception:
            self.initial_robot_state = None
        self.initial_environment = sanitize_model_payload(app.environment_snapshot())
        obj = objective
        if not obj and self.scenario_id:
            from ..testing.scenarios import get_scenario
            obj = get_scenario(self.scenario_id).objective
        obj = obj or "Inspect the robot and scene safely."
        self.session = app.testing.create_session(
            obj, manual=True, metadata={"kind": "grpo_rollout", "scene": self.scene})
        snap = self.session.model_snapshot()
        mf = snap["model_facing"]
        model_payload = {"system_prompt": mf["system_prompt"], "messages": mf["messages"],
                         "tools": mf["tools"]}
        return {
            "scene": self.scene,
            "scenario_id": self.scenario_id,
            "objective": obj,
            "session_id": self.session.session_id,
            "system_prompt": mf["system_prompt"],
            "messages": mf["messages"],
            "tools": mf["tools"],
            "context_estimated_tokens": mf["context"]["context_estimated_tokens"],
            "audit_violations": audit_payload(model_payload),
        }

    # -- step / verify ------------------------------------------------------ #

    def step(self, tool_calls: list[dict[str, Any]], *, assistant_text: str = "",
             metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        """Execute one assistant turn (tool calls) through the production registry."""
        if self.session is None:
            raise RuntimeError("Call reset() before step().")
        out = self.session.submit_tool_calls(tool_calls, assistant_text=assistant_text, metadata=metadata)
        return {
            "status": out.get("status"),
            "results": out.get("results", []),
            "turn_index": out.get("turn_index"),
        }

    def submit_text(self, text: str, *, end: bool = True) -> dict[str, Any]:
        if self.session is None:
            raise RuntimeError("Call reset() before submit_text().")
        return self.session.submit_text(text, end=end)

    def _gt(self) -> dict[str, list[float]]:
        eng = getattr(self.app, "engine", None)
        if eng is None:
            return {}
        try:
            return {str(o["name"]): [float(v) for v in o["position_m"]]
                    for o in eng.ground_truth_objects()}
        except Exception:
            return {}

    def verify(self, *, scenario_id: str | None = None) -> dict[str, Any]:
        """Independent post-attempt verification and classification."""
        app = self.app
        sid = scenario_id or self.scenario_id
        record = self.session.to_dict(include_image_data=False) if self.session is not None else None
        final_gt = self._gt()
        try:
            final_robot = app.robot.get_state().to_dict() if app.robot is not None else None
        except Exception:
            final_robot = None
        final_env = sanitize_model_payload(app.environment_snapshot())
        if sid:
            from ..testing.evaluation import EvalContext, classify_outcome
            from ..testing.scenarios import get_scenario

            scenario = get_scenario(sid)
            if scenario.verifier is None:
                verification = {"outcome": "inconclusive", "verified": False,
                                "checks": [], "reason": "Scenario has no verifier."}
                classification = "inconclusive"
            else:
                ctx = EvalContext(
                    app=app, scenario=scenario, session_record=record,
                    initial_gt=self.initial_gt, final_gt=final_gt,
                    initial_robot_state=self.initial_robot_state, final_robot_state=final_robot,
                    initial_environment=self.initial_environment, final_environment=final_env,
                )
                verification = scenario.verifier(ctx)
                verification["independent"] = True
                verification["scenario_id"] = sid
                verification["evaluator"] = "scenario_verifier"
                classification = classify_outcome(record, verification)
            return {
                "scenario_id": sid,
                "scene": self.scene,
                "verification": verification,
                "classification": classification,
                "verified_success": bool(verification.get("verified")
                                         and str(verification.get("outcome")).lower() == "success"),
                "session_record": record,
                "final_gt": final_gt,
            }
        return {
            "scenario_id": None,
            "scene": self.scene,
            "verification": {"outcome": "inconclusive", "verified": False,
                             "reason": "No scenario verifier configured."},
            "classification": "inconclusive",
            "verified_success": False,
            "session_record": record,
            "final_gt": final_gt,
        }

    def close(self, *, keep_dir: bool = False) -> None:
        if self.app is not None:
            try:
                self.app.shutdown()
            except Exception:
                pass
            self.app = None
        self.session = None
        if not keep_dir:
            try:
                import shutil
                shutil.rmtree(self.data_dir, ignore_errors=True)
            except Exception:
                pass

    def __enter__(self) -> "MuJoCoGRPOEnv":
        self._ensure_app()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
