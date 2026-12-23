"""Tool-based task environment for Stage 2 GRPO (no scripted policy).

Wraps the production ``HarnessApp -> POVSession -> ToolRegistry`` path for a
``TASKS_V2`` task.  The environment only resets/seeds the simulation, supplies
the model-facing prompt/tools, executes the policy's own tool calls, captures
privileged post-attempt evidence and calls the independent verifier.  It never
runs the scripted dataset-generation policy.
"""

from __future__ import annotations

import ctypes
import gc
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from ..perception.base import SegmentationProvider
from .dataset_v2 import (
    AttemptResult,
    TaskRunner,
    _body_pose,
    verify_attempt,
)
from .goals_v2 import verify_goal
from .prompt_variation import PromptVariant, PromptVariationStore
from .tasks_v2 import TASKS_V2
from .variation import SceneVariation, Variation, VariationSettings, draw, set_cameras


def _release_memory() -> None:
    """Give the memory of a closed simulation back to the system.

    A simulation is a web of objects that point at each other, and the C library keeps what they
    free. Without this, changing the scene for every GRPO step held over 1 GB more.
    """
    gc.collect()
    if sys.platform == "linux":
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except (OSError, AttributeError):  # another C library
            pass


def _turns_from_session(session_record: dict[str, Any]) -> list[dict[str, Any]]:
    """Reconstruct call/result turns from recorded session messages."""
    turns: list[dict[str, Any]] = []
    messages = session_record.get("messages") or []
    results_by_id: dict[str, dict[str, Any]] = {}
    for m in messages:
        if str(m.get("role")) == "tool":
            try:
                payload = json.loads(str(m.get("content") or "{}"))
            except Exception:
                payload = {"ok": False, "data": {}, "error": {"code": "unparseable"}}
            if m.get("tool_call_id") is not None:
                results_by_id[str(m.get("tool_call_id"))] = payload
    for m in messages:
        if str(m.get("role")) != "assistant":
            continue
        calls = m.get("tool_calls") or []
        if not calls:
            continue
        turn_calls = []
        for c in calls:
            cid = str(c.get("id") or "")
            turn_calls.append(
                {
                    "id": cid,
                    "name": c.get("name"),
                    "arguments": c.get("arguments") or {},
                    "result": results_by_id.get(cid, {"ok": False, "data": {}, "error": {"code": "missing_result"}}),
                }
            )
        turns.append({"calls": turn_calls, "text": m.get("content") or ""})
    return turns


class ToolTaskEnvironment:
    """Reset/step/verify wrapper around one ``TASKS_V2`` task/scene.

    Args:
        task_id: Task/scene id in :data:`zion_agent.training.tasks_v2.TASKS_V2`.
        robot_model: Simulation robot model id (default ``rebot_b601_rs``).
        variation_store: Optional bilingual prompt variation store.
        data_dir: Optional persistent app data directory.
        render_width / render_height: Camera render size.
        sam: SAM 3.1 provider for ``localize_object``. Without it the colour segmenter
            answers, which is only acceptable in tests.
        vla_backend: Disabled by default.
    """

    def __init__(
        self,
        task_id: str = "pick_place",
        robot_model: str = "rebot_b601_rs",
        *,
        variation_store: PromptVariationStore | None = None,
        data_dir: str | Path | None = None,
        render_width: int = 160,
        render_height: int = 120,
        sam: SegmentationProvider | None = None,
        vla_backend: str = "none",
    ):
        if task_id not in TASKS_V2:
            raise KeyError(f"Unknown task {task_id!r}; available: {sorted(TASKS_V2)}")
        self.task_id = str(task_id)
        self.robot_model = str(robot_model)
        self.variation_store = variation_store
        self.data_dir = str(data_dir) if data_dir is not None else tempfile.mkdtemp(prefix="zion_agent_tool_env_")
        self.render_width = int(render_width)
        self.render_height = int(render_height)
        self.sam = sam
        self.vla_backend = str(vla_backend)
        self.app: Any = None
        self.runner: TaskRunner | None = None
        self.session: Any = None
        self.task: dict[str, Any] = {"task_id": self.task_id, **dict(TASKS_V2[self.task_id])}
        self.init_pose: dict[str, Any] | None = None
        self.seeds: dict[str, Any] = {}
        self._contact_seen = False
        self._cap_peak: dict[str, float] = {}
        self._passed_at_start: set[str] = set()
        self._objective = str(self.task.get("objective") or "")
        self.language = "en"
        self.variant_id = ""
        self.turn_index = 0
        self._robot_time_s = 0.0
        self._started = time.time()
        self._scene: SceneVariation | None = None
        self.variation: Variation | None = None

    def _ensure_app(self) -> Any:
        if self.app is not None:
            return self.app
        from ..app import HarnessApp
        from ..config import AppConfig

        cfg = AppConfig()
        cfg.robot = f"sim://{self.robot_model}/{self.task_id}"
        cfg.storage.data_dir = self.data_dir
        cfg.storage.config_file = str(Path(self.data_dir) / "config.yaml")
        cfg.sim.render_width = self.render_width
        cfg.sim.render_height = self.render_height
        cfg.perception.provider = "fallback"
        cfg.vla.backend = self.vla_backend
        self.app = HarnessApp(cfg)
        self.app.start()
        if self.sam is not None:
            self.app.perception.use_provider(self.sam)
        if self.app.engine is None:
            raise RuntimeError(
                f"Could not start scene {self.task_id!r} with robot {self.robot_model!r}: "
                f"{getattr(self.app, 'robot_error', '')}"
            )
        self._scene = SceneVariation(self.app.engine)
        self.runner = TaskRunner(self.app, self.task_id, dict(TASKS_V2[self.task_id]), self.data_dir)
        return self.app

    def _select_variant(self, language: str, structure: str | None, variation_index: int) -> PromptVariant | None:
        if self.variation_store is None:
            return None
        try:
            variants = self.variation_store.variants_for(self.task_id, language=language, split="train")
            if not variants:
                variants = self.variation_store.variants_for(self.task_id, language=language)
            if structure:
                filtered = [v for v in variants if v.structure == structure]
                if filtered:
                    variants = filtered
            if not variants:
                return None
            return variants[int(variation_index) % len(variants)]
        except Exception:
            return None

    def _forget_last_attempt(self) -> None:
        """Drop the last attempt's messages and pictures. Thousands of them would fill memory and disk."""
        if self.session is None:
            return
        self.app.testing.forget_session(self.session.session_id)
        self.session = None
        for file in (Path(self.data_dir) / "observations").glob("*"):
            if file.is_file() and file.stat().st_mtime >= self._started - 1.0:
                file.unlink(missing_ok=True)

    def reset(
        self,
        *,
        seed: int | None = None,
        language: str = "en",
        variation_index: int = 0,
        structure: str | None = None,
        objective: str | None = None,
        randomize_objects: bool = False,
        randomization_m: float = 0.015,
        task_id: str | None = None,
        robot_model: str | None = None,
        **variation: float,
    ) -> dict[str, Any]:
        """Reset the task/session and return the model-facing prompt package.

        ``variation`` takes the fields of :class:`~zion_agent.training.variation.VariationSettings`.
        ``randomize_objects`` moves the target by up to ``randomization_m`` and is its ``move_m``.
        """
        settings = VariationSettings(move_m=randomization_m if randomize_objects else 0.0, **variation)
        if task_id is not None and str(task_id) != self.task_id:
            self.close()
            self.__init__(
                str(task_id),
                robot_model or self.robot_model,
                variation_store=self.variation_store,
                data_dir=self.data_dir,
                render_width=self.render_width,
                render_height=self.render_height,
                sam=self.sam,
                vla_backend=self.vla_backend,
            )
        elif robot_model is not None and str(robot_model) != self.robot_model:
            self.close()
            self.__init__(
                self.task_id,
                str(robot_model),
                variation_store=self.variation_store,
                data_dir=self.data_dir,
                render_width=self.render_width,
                render_height=self.render_height,
                sam=self.sam,
                vla_backend=self.vla_backend,
            )
        app = self._ensure_app()
        runner, scene = self.runner, self._scene
        assert runner is not None and scene is not None
        self._forget_last_attempt()
        scene.restore()
        s = int(seed if seed is not None else 1000)
        self.seeds = {
            "scene_seed": s,
            "random_seed": s % (2**31 - 1),
            "numpy_seed": (s * 2654435761) % (2**31 - 1),
            "exploration_seed": (s + 100003) % (2**31 - 1),
        }
        runner.reset_and_seed(self.seeds)
        self.language = str(language)
        variant = self._select_variant(language, structure, variation_index)
        if objective:
            obj = str(objective)
            self.variant_id = "explicit"
        elif variant is not None:
            obj = variant.text
            self.variant_id = variant.variant_id
        else:
            variations = (
                self.task.get("prompt_variations_pt_br") if language == "pt-BR" else self.task.get("prompt_variations")
            ) or []
            obj = str(
                variations[int(variation_index) % len(variations)] if variations else self.task.get("objective") or ""
            )
            self.variant_id = f"{self.task_id}__{language}__fallback_{variation_index}"
        self._objective = obj
        self._contact_seen = False
        self._cap_peak = {}
        cameras = [c["camera_id"] for c in app.cameras.list_cameras()]
        self.variation = draw(int(self.seeds["random_seed"]), cameras, settings)
        if settings != VariationSettings():
            target = str(self.task.get("target_body") or "")
            if not self.task.get("starts_in_place") and not scene.move(target, self.variation):
                # It did not come to rest near its place, for example a plug fell off the table.
                scene.restore()
                runner.reset_and_seed(self.seeds)
            scene.move_arms(self.variation)
            app.engine.settle(0.1)
        set_cameras(app, self.variation if settings != VariationSettings() else None)
        # After the movement: the verifier measures from here.
        self.init_pose = _body_pose(app, str(self.task.get("target_body") or ""))
        cap = _body_pose(app, str(self.task.get("fixture_cap") or ""))
        if cap:
            z = float(cap["position_m"][2])
            self._cap_peak = {"init_z": z, "peak_z": z, "final_z": z}
        self.session = runner._new_session(obj, self.seeds)
        self.turn_index = 0
        self._robot_time_s = 0.0
        # What holds before the first call, such as "nothing overloaded", is not progress.
        start = verify_goal(app, self.task, self._attempt(), self.init_pose)
        self._passed_at_start = {c["id"] for c in start["checks"] if c["passed"]}
        snap = self.session.model_snapshot()
        mf = snap["model_facing"]
        return {
            "task_id": self.task_id,
            "scene": self.task_id,
            "robot_model": self.robot_model,
            "objective": obj,
            "language": self.language,
            "variant_id": self.variant_id,
            "session_id": self.session.session_id,
            "system_prompt": mf["system_prompt"],
            "messages": mf["messages"],
            "tools": mf["tools"],
            "seeds": dict(self.seeds),
        }

    def step(
        self, tool_calls: list[dict[str, Any]], *, assistant_text: str = "", metadata: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Execute model-generated tool calls through the production registry."""
        if self.session is None:
            raise RuntimeError("Call reset() before step().")
        if not tool_calls:
            # Allow ending/empty turn without invoking the registry.
            return {"status": "active", "results": [], "turn_index": self.turn_index}
        before = float(self.app.engine.data.time)
        out = self.session.submit_tool_calls(tool_calls, assistant_text=assistant_text, metadata=metadata or {})
        after = float(self.app.engine.data.time)
        # The clock restarts when the scene is reset; the time already spent still counts.
        self._robot_time_s += after - before if after >= before else after
        self.turn_index += 1
        try:
            contact = self.runner._contact_with_target() if self.runner is not None else {}
            if contact.get("contact"):
                self._contact_seen = True
        except Exception:
            pass
        # The verifier must know about damage also when the policy never asked for the force.
        engine = self.app.engine
        engine.note_force_read(float(engine.get_force_telemetry().get("peak_force_n") or 0.0))
        # Track fixture cap depression if configured.
        cap_body = str(self.task.get("fixture_cap") or "")
        pose = _body_pose(self.app, cap_body) if self._cap_peak else None
        if pose:
            z = float(pose["position_m"][2])
            self._cap_peak["peak_z"] = min(self._cap_peak["peak_z"], z)
            self._cap_peak["final_z"] = z
        return {
            "status": out.get("status"),
            "results": out.get("results", []),
            "turn_index": out.get("turn_index", self.turn_index),
        }

    def _attempt(self) -> AttemptResult:
        """The calls so far, in the form that the verifiers read."""
        assert self.session is not None
        record = self.session.to_dict(include_image_data=False)
        turns = _turns_from_session(record)
        privileged: dict[str, Any] = {
            "contact_seen_during_action": bool(self._contact_seen),
        }
        cap_body = str(self.task.get("fixture_cap") or "")
        if cap_body and self._cap_peak:
            cap = self._cap_peak
            privileged["fixture_cap"] = {
                "init_z_m": round(cap["init_z"], 5),
                "peak_depression_m": round(cap["init_z"] - cap["peak_z"], 5),
                "final_depression_m": round(cap["init_z"] - cap["final_z"], 5),
            }
        return AttemptResult(
            task_id=self.task_id,
            objective=self._objective,
            plan={},
            seeds=dict(self.seeds),
            camera=str((self.task.get("cameras") or ["overhead"])[0]),
            session_id=getattr(self.session, "session_id", ""),
            turns=turns,
            session_record=record,
            privileged=privileged,
        )

    def _progress(self, checks: list[dict[str, Any]]) -> float:
        """How much of the task is done, from 0 to 1: the target touched, and the checks that now pass."""
        open_checks = [c for c in checks if c["id"] not in self._passed_at_start]
        share = sum(bool(c["passed"]) for c in open_checks) / len(open_checks) if open_checks else 0.0
        if self.task.get("hands_off"):
            return round(share, 4)
        return round(0.5 * self._contact_seen + 0.5 * share, 4)

    def verify(self) -> dict[str, Any]:
        """Independent post-attempt verification (privileged, never model-facing).

        A finished task counts although a call failed on the way: recovering is what the policy has
        to learn. Only recordings, which are examples to copy, must be free of failed calls. That
        check stays in the result, marked as not required.
        """
        if self.session is None or self.runner is None:
            raise RuntimeError("Call reset() before verify().")
        result = self._attempt()
        record = result.session_record
        ver = verify_attempt(self.app, self.task, result, self.init_pose)
        goal = verify_goal(self.app, self.task, result, self.init_pose)
        for check in ver["checks"]:
            if check["id"] == "all_calls_valid":
                check["required"] = False
        failed = [c["id"] for c in ver["checks"] if not c["passed"] and c.get("required", True)]
        done = bool(goal["ok"] and result.turns and not failed)
        ver["outcome"] = "success" if done else "failure"
        ver["reason"] = "" if done else "verification_failed:" + ",".join(failed or ["goal"])
        outcome = ver["outcome"]
        verified = bool(ver.get("verified"))
        success = bool(verified and done)
        # From the simulation, not from a tool: a reward may know more than the policy.
        telemetry = self.app.engine.get_force_telemetry()
        telemetry["overload"] = bool(telemetry.get("overload")) or self.app.engine.force_record()["overload"]
        return {
            "task_id": self.task_id,
            "verification": ver,
            "outcome": outcome,
            "verified": verified,
            "success": success,
            "progress": 1.0 if success else self._progress(goal["checks"]),
            "classification": "success"
            if success
            else ("partial_success" if outcome == "partial_success" else "failure"),
            "session_record": record,
            "telemetry": telemetry,
            "robot_time_s": round(self._robot_time_s, 4),
            "language": self.language,
            "variant_id": self.variant_id,
            "variation": self.variation.summary() if self.variation else {},
        }

    def close(self) -> None:
        if self.app is not None:
            try:
                self.app.shutdown()
            except Exception:
                pass
            self.app = None
        self.runner = None
        self.session = None
        self._scene = None
        _release_memory()

    def __enter__(self) -> "ToolTaskEnvironment":
        self._ensure_app()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
