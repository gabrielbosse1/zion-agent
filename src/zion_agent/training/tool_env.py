"""Tool-based task environment for Stage 2 GRPO (no scripted policy).

Wraps the production ``HarnessApp -> POVSession -> ToolRegistry`` path for a
``TASKS_V2`` task.  The environment only resets/seeds the simulation, supplies
the model-facing prompt/tools, executes the policy's own tool calls, captures
privileged post-attempt evidence and calls the independent verifier.  It never
runs the scripted dataset-generation policy.
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..perception.base import PerceptionError, SegmentationProvider, is_sam31_provider
from ..resources import release_memory
from .dataset_v2 import (
    AttemptResult,
    TaskRunner,
    _body_pose,
    _initial_goal_pose,
    verify_attempt,
)
from .goals_v2 import verify_goal
from .prompt_variation import PromptVariant, PromptVariationStore
from .tasks_v2 import TASKS_V2
from .variation import SceneVariation, Variation, VariationSettings, draw, set_cameras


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


# The gripper has to stop about this far above the middle of a target that must not be touched.
HANDS_OFF_HEIGHT_M = 0.08
# Tasks with this prefix, such as "varied_lift", are the skills of training/varied.py in changing scenes.
VARIED = "varied_"
# Tasks with this prefix, such as "targeted_one_bin", are the scenarios of training/targeted. Each seed is a scene.
TARGETED = "targeted_"
FOUND_WITHIN_M = 0.03


def _degree(check: dict[str, Any]) -> float:
    """How far a check of the verifier has come: 1 when it passes, part of it when it measures a movement."""
    if check["passed"]:
        return 1.0
    seen = check.get("evidence") or {}
    done, wanted = seen.get("peak_depression_m"), seen.get("min_travel_m")
    if "range" in seen:
        done, wanted = seen.get("value"), seen["range"][0]
    if done is None or not wanted or wanted <= 0:
        return 0.0
    return 0.8 * min(max(float(done) / float(wanted), 0.0), 1.0)


class ToolTaskEnvironment:
    """Reset/step/verify wrapper around one ``TASKS_V2`` task/scene.

    Args:
        task_id: Task/scene id in :data:`zion_agent.training.tasks_v2.TASKS_V2`.
        robot_model: Simulation robot model id (default ``rebot_b601_rs``).
        variation_store: Optional bilingual prompt variation store.
        data_dir: Optional persistent app data directory.
        render_width / render_height: Camera render size.
        sam: SAM 3.1 provider for ``localize_object``. The colour fallback is test-only and
            requires the explicit ``allow_test_provider=True`` escape hatch.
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
        allow_test_provider: bool = False,
    ):
        if not is_sam31_provider(sam) and not allow_test_provider:
            raise PerceptionError(
                "perception_requires_sam31",
                "ToolTaskEnvironment requires a SAM 3.1 provider; the colour fallback is test-only. "
                "Pass sam=..., or allow_test_provider=True explicitly for tests.",
            )
        if str(task_id).startswith(VARIED):  # any of its scenes will do until reset() brings the seed
            from .varied import SKILLS

            task_id = SKILLS[str(task_id).removeprefix(VARIED)].scenes[0]
        if str(task_id).startswith(TARGETED):
            task_id = "pick_place"  # until reset() builds the scene of the seed
        if task_id not in TASKS_V2 and not str(task_id).startswith("cell_"):
            raise KeyError(f"Unknown task {task_id!r}; available: {sorted(TASKS_V2)}")
        self.task_id = str(task_id)
        self.robot_model = str(robot_model)
        self.variation_store = variation_store
        self.data_dir = str(data_dir) if data_dir is not None else tempfile.mkdtemp(prefix="zion_agent_tool_env_")
        self.render_width = int(render_width)
        self.render_height = int(render_height)
        self.sam = sam
        self.allow_test_provider = bool(allow_test_provider)
        self.vla_backend = str(vla_backend)
        self.app: Any = None
        self.runner: TaskRunner | None = None
        self.session: Any = None
        self.task: dict[str, Any] = {"task_id": self.task_id, **dict(TASKS_V2.get(self.task_id, {}))}
        self.init_pose: dict[str, Any] | None = None
        self.seeds: dict[str, Any] = {}
        self._contact_seen = False
        self._cap_peak: dict[str, float] = {}
        self._passed_at_start: set[str] = set()
        self._start_distance = self._closest = 0.0  # from the gripper to the target
        self._found = False
        self._objective = str(self.task.get("objective") or "")
        self.language = "en"
        self.variant_id = ""
        self.turn_index = 0
        self._robot_time_s = 0.0
        self._started = time.time()
        self._scene: SceneVariation | None = None
        self._stage: Any = None  # the scene of varied cases, while one is loaded
        self._case: Any = None  # the targeted case, while one is loaded
        self._story: list[dict[str, Any]] = []  # its true state before the first turn and after each one
        self.variation: Variation | None = None
        self._wrapped: list[tuple[Any, str]] = []  # robot methods hidden by degraded-capability episodes

    def _unwrap_robots(self) -> None:
        """Undo degraded-capability wrappers on the robots (instance attributes shadow the classes)."""
        for robot, name in self._wrapped:
            robot.__dict__.pop(name, None)
        self._wrapped = []

    def _degraded_robots(self, app: Any) -> list[Any]:
        self._unwrap_robots()
        robots = list((getattr(app, "robots", {}) or {}).values())
        if not robots and getattr(app, "robot", None) is not None:
            robots = [app.robot]
        var = self.variation
        if var is None or (
            not var.no_force and not var.no_collision and not var.force_offset_n and not var.force_noise_n
        ):
            return robots
        from dataclasses import replace as _replace

        from ..rng import generator

        noise_rng = generator(int(self.seeds.get("random_seed") or 0), "env", "force_noise")
        for robot in robots:
            if var.no_collision:

                def capabilities(_orig=robot.get_capabilities):
                    return _replace(_orig(), supports_collision_checking=False)

                robot.get_capabilities = capabilities  # type: ignore[method-assign]
                self._wrapped.append((robot, "get_capabilities"))
            if var.no_force:

                def effort_none(_orig=robot.get_effort):
                    eff = _orig()
                    return {
                        **eff,
                        "force_source": "none",
                        "contact_force_n": None,
                        "left_force_n": None,
                        "right_force_n": None,
                    }

                robot.get_effort = effort_none  # type: ignore[method-assign]
                self._wrapped.append((robot, "get_effort"))
                robot.get_hand_force = lambda: None  # type: ignore[method-assign]
                self._wrapped.append((robot, "get_hand_force"))
            elif var.force_offset_n or var.force_noise_n:

                def effort_degraded(
                    _orig=robot.get_effort, _off=var.force_offset_n, _sig=var.force_noise_n, _rng=noise_rng
                ):
                    eff = dict(_orig())
                    if eff.get("contact_force_n") is not None:
                        eff["contact_force_n"] = max(
                            0.0, float(eff["contact_force_n"]) + _off + float(_rng.normal(0.0, _sig))
                        )
                    return eff

                robot.get_effort = effort_degraded  # type: ignore[method-assign]
                self._wrapped.append((robot, "get_effort"))
        return robots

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
        self.runner = TaskRunner(self.app, self.task_id, dict(TASKS_V2.get(self.task_id, {})), self.data_dir)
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
        if str(task_id).startswith(VARIED):
            return self._reset_varied(
                str(task_id).removeprefix(VARIED),
                int(seed or 0),
                robot_model=robot_model,
                settings=VariationSettings(move_m=randomization_m if randomize_objects else 0.0, **variation),
            )
        if str(task_id).startswith(TARGETED):
            return self._reset_targeted(
                str(task_id).removeprefix(TARGETED),
                int(seed or 0),
                robot_model=robot_model,
                settings=VariationSettings(move_m=randomization_m if randomize_objects else 0.0, **variation),
            )
        settings = VariationSettings(move_m=randomization_m if randomize_objects else 0.0, **variation)
        self._load(str(task_id or self.task_id), str(robot_model or self.robot_model))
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
        # Degraded-capability episodes: the tools see less than the reward side knows.
        self._degraded_robots(app)
        return self._begin(obj)

    def _load(self, scene: str, robot_model: str, varied: bool = False) -> None:
        """Another scene, or the same one without the changes of a varied case, needs a new simulation."""
        if (scene, robot_model, varied) != (self.task_id, self.robot_model, self._stage is not None):
            self.close()
            self.__init__(  # type: ignore[misc]
                scene,
                robot_model,
                variation_store=self.variation_store,
                data_dir=self.data_dir,
                render_width=self.render_width,
                render_height=self.render_height,
                sam=self.sam,
                vla_backend=self.vla_backend,
                allow_test_provider=self.allow_test_provider,
            )

    def _apply_variation(self, settings: VariationSettings, seed_int: int) -> None:
        """Camera/depth/force variation for scenes that build themselves (varied/targeted).

        Those scenes already randomize object placement from their seed, so ``move_m`` is not
        applied again; what carries over is the part the layout cannot give: shifted/turned
        cameras, simulated depth error, no-depth shares and degraded force/collision episodes.
        """
        app = self.app
        assert app is not None
        cameras = [c["camera_id"] for c in app.cameras.list_cameras()]
        self.variation = draw(int(seed_int), cameras, settings)
        if settings != VariationSettings():
            SceneVariation(app.engine).move_arms(self.variation)
            app.engine.settle(0.1)
        set_cameras(app, self.variation if settings != VariationSettings() else None)
        self._degraded_robots(app)

    def _reset_varied(
        self, skill: str, seed: int, *, robot_model: str | None = None, settings: VariationSettings | None = None
    ) -> dict[str, Any]:
        """Start a changed scene of :mod:`zion_agent.training.varied`. The seed decides everything, also the language.

        Seeds for tests are used as they are. All others become one between 5000 and 9999, which are neither tests
        nor, unless somebody makes that many, examples.
        """
        from .varied import FIRST_TEST_SEED, Stage, scene_of, seeds_of, set_up

        if not FIRST_TEST_SEED <= seed < 2 * FIRST_TEST_SEED:
            seed = FIRST_TEST_SEED // 2 + seed % (FIRST_TEST_SEED // 2)
        self._load(scene_of(skill, seed), str(robot_model or self.robot_model), varied=True)
        self._ensure_app()
        assert self.runner is not None
        self._forget_last_attempt()
        self._stage = self._stage or Stage(self.runner)
        case = set_up(self._stage, skill, seed)
        self.task = {**self.runner.task, "hands_off": skill == "reach"}
        self.seeds, self.language, self.variant_id = seeds_of(seed), case.language, f"{VARIED}{skill}_{seed:05d}"
        self._apply_variation(settings or VariationSettings(), int(self.seeds["random_seed"]))
        return self._begin(case.objective)

    def _reset_targeted(
        self, scenario: str, seed: int, *, robot_model: str | None = None, settings: VariationSettings | None = None
    ) -> dict[str, Any]:
        """Build the scene of a seed of :mod:`zion_agent.training.targeted`.

        Seeds for practice and for tests are used as they are, and all others become one for practice.
        """
        from .targeted.cases import register, set_up
        from .targeted.failures import snapshot
        from .targeted.layouts import FIRST_MINING_SEED, FIRST_TEST_SEED, layout
        from .varied import seeds_of

        if not FIRST_MINING_SEED <= seed < 2 * FIRST_TEST_SEED:
            seed = FIRST_MINING_SEED + seed % (FIRST_TEST_SEED - FIRST_MINING_SEED)
        plan = layout(scenario, seed)
        self.close()  # also when it is the same scene: what the tools learned about its cameras must not stay
        self._load(register(plan), str(robot_model or self.robot_model))
        self._ensure_app()
        assert self.runner is not None
        self._case = set_up(self.runner, plan)
        self.task = self.runner.task
        self.seeds, self.language, self.variant_id = seeds_of(seed), plan.language, f"{TARGETED}{scenario}_{seed:05d}"
        self._apply_variation(settings or VariationSettings(), int(self.seeds["random_seed"]))
        start = self._begin(plan.objective)
        self._story = [snapshot(self._case)]
        return start

    def diagnose(self, trace: list[dict[str, Any]], ended_by_answer: bool) -> dict[str, Any] | None:
        """The first wrong decision of a failed attempt at a targeted task. For scoring only."""
        if self._case is None:
            return None
        from .targeted.failures import first_mistake

        return first_mistake(self._case, trace, self._story, ended_by_answer)

    def _begin(self, objective: str) -> dict[str, Any]:
        """Open the session of an attempt in the scene as it is now."""
        app, runner = self.app, self.runner
        assert runner is not None
        self._objective = objective
        self._contact_seen = False
        self._cap_peak = {}
        # After the movement: the verifier measures from here.
        self.init_pose = _initial_goal_pose(app, self.task)
        cap = _body_pose(app, str(self.task.get("fixture_cap") or ""))
        if cap:
            z = float(cap["position_m"][2])
            self._cap_peak = {"init_z": z, "peak_z": z, "final_z": z}
        self.session = runner._new_session(objective, self.seeds)
        self.turn_index = 0
        self._robot_time_s = 0.0
        # What holds before the first call, such as "nothing overloaded", is not progress.
        start = verify_goal(app, self.task, self._attempt(), self.init_pose)
        self._passed_at_start = {c["id"] for c in start["checks"] if c["passed"]}
        self._found = False
        self._start_distance = self._closest = min(map(self._distance, self._grippers()))
        snap = self.session.model_snapshot()
        mf = snap["model_facing"]
        return {
            "task_id": self.task_id,
            "scene": self.task_id,
            "robot_model": self.robot_model,
            "objective": objective,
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
        if self._case is not None:
            from .targeted.failures import snapshot

            self._case.after_call(str(tool_calls[-1].get("name")))
            self._story.append(snapshot(self._case))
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
        self._closest = min(self._closest, *map(self._distance, self._grippers()))
        self._found = self._found or any(map(self._points_at_target, out.get("results", [])))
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

    def _grippers(self) -> list[np.ndarray]:
        """Where the gripper of each arm is."""
        engine = self.app.engine
        engine.get_tcp_pose()  # brings the positions up to date
        return [np.array(engine.data.site_xpos[arm.tcp_site]) for arm in engine._arms.values()]

    def _distance(self, point: Any) -> float:
        """Metres from a point to the surface of the target, or to the place above one that must not be touched."""
        model, data = self.app.engine.model, self.app.engine.data
        names = [model.body(i).name for i in range(model.nbody)]
        target = str(self.task.get("target_body") or "")
        if target not in names:
            return 0.0
        body = names.index(target)
        point = np.asarray(point, dtype=float)
        if self.task.get("hands_off"):
            return float(np.linalg.norm(point - data.xpos[body] - [0.0, 0.0, HANDS_OFF_HEIGHT_M]))
        parts = [g for g in range(model.ngeom) if model.geom_bodyid[g] == body]
        parts = [g for g in parts if "handle" in model.geom(g).name] or parts
        away = []
        for g in parts:
            middle, half = model.geom_aabb[g][:3], model.geom_aabb[g][3:]
            inside = data.geom_xmat[g].reshape(3, 3).T @ (point - data.geom_xpos[g]) - middle
            away.append(float(np.linalg.norm(np.maximum(np.abs(inside) - half, 0.0))))
        return min(away, default=0.0)

    def _points_at_target(self, result: dict[str, Any]) -> bool:
        """Whether the policy asked where the target is and got the right place."""
        if result.get("name") != "localize_object" or not result.get("ok"):
            return False
        pose = _body_pose(self.app, str(self.task.get("target_body") or ""))
        seen = [
            (instance.get("spatial") or {}).get("centroid_world_m")
            for instance in (result.get("data") or {}).get("instances") or []
        ]
        reach = HANDS_OFF_HEIGHT_M if self.task.get("hands_off") else 0.0
        return pose is not None and any(
            self._distance(np.add(p, [0.0, 0.0, reach])) <= FOUND_WITHIN_M for p in seen if p
        )

    def _nearness(self) -> float:
        """How much of the way to the target is done, from 0 to 1. The last centimetres count most."""
        start = self._start_distance
        if start < 0.01:
            return 0.0

        def closeness(distance: float) -> float:
            return 0.5 * (1.0 - distance / start) + 0.5 * 0.05 / (0.05 + distance)

        # Over a target that must not be touched the gripper has to stay. Otherwise it may leave again.
        now = min(map(self._distance, self._grippers())) if self.task.get("hands_off") else self._closest
        return max(0.0, (closeness(now) - closeness(start)) / (1.0 - closeness(start)))

    def _progress(self, checks: list[dict[str, Any]]) -> float:
        """How much of the task is done, up to 1. Below 0 when the attempt only broke what was right at the start.

        Attempts that solve nothing still differ: the target found by the camera, the gripper nearer to it, the
        target touched, and how far each check of the verifier has come.
        """
        open_checks = [c for c in checks if c["id"] not in self._passed_at_start]
        done = sum(map(_degree, open_checks)) / len(open_checks) if open_checks else 0.0
        broken = sum(1 for c in checks if c["id"] in self._passed_at_start and not c["passed"])
        hands_off = bool(self.task.get("hands_off"))
        progress = 0.1 * self._found + (0.4 if hands_off else 0.3) * self._nearness() - 0.3 * broken
        progress += 0.5 * done if hands_off else 0.15 * self._contact_seen + 0.45 * done
        return round(max(-0.5, progress), 4)

    def progress(self) -> float:
        """How much of the task is done now, from 0 to 1. Only the simulation knows this, never the model."""
        return self._progress(verify_goal(self.app, self.task, self._attempt(), self.init_pose)["checks"])

    def force_excess(self) -> float:
        """Excess-force penalty of everything pressed so far, 0 (within limits) to 1 (twice a limit).

        From the simulator's own per-body peaks — the true forces, also in degraded episodes where
        the tools cannot feel them. Turn-level RL charges each turn the increase it caused.
        """
        if self.app is None or getattr(self.app, "engine", None) is None:
            return 0.0
        from .rewards import excess_force_penalty

        return excess_force_penalty(float(self.app.engine.force_record().get("peak_ratio") or 0.0))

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
        record = self.app.engine.force_record()
        telemetry["overload"] = bool(telemetry.get("overload")) or record["overload"]
        telemetry["peak_ratio"] = record.get("peak_ratio", telemetry.get("peak_ratio"))
        telemetry["body_peaks"] = record.get("body_peaks", telemetry.get("body_peaks"))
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
        self._unwrap_robots()
        if self.app is not None:
            try:
                self.app.shutdown()
            except Exception:
                pass
            self.app = None
        if self._case is not None:
            from ..sim.scenes import SCENES

            SCENES.pop(self.task_id, None)
            self._case = None
        self.runner = None
        self.session = None
        self._scene = self._stage = None
        release_memory()

    def __enter__(self) -> "ToolTaskEnvironment":
        self._ensure_app()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
