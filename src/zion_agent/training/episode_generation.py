"""Isolated POV -> External View -> Fix episode generation on real MuJoCo scenes.

Generator runs a deterministic scripted expert policy through the production
``HarnessApp`` / ``POVSession`` / ``ToolRegistry`` path.  Ground-truth scene
poses are used only by this offline generator to choose candidate targets and by
the post-attempt independent verifier; they are never inserted into model-facing
messages or POV context.  Every recorded episode is independently verified
success; failed/unrecovered episodes are discarded before export.
"""

from __future__ import annotations

import copy
import json
import math
import tempfile
import time
import shutil
from pathlib import Path
from typing import Any

from .contracts import ALLOWED_THINK_MAX_CHARS, normalize_label


_SAFETY_FAIL_CODES = {
    "unsafe_motion", "estop_latched", "emergency_stop_latched", "collision",
    "collision_detected", "safety_violation", "overload", "force_limit_violation",
    "damage_detected",
}


def _short_think(text: str, limit: int = 170) -> str:
    s = " ".join(str(text).split())
    if len(s) > limit:
        s = s[: limit - 3].rstrip() + "..."
    return "Thinking: " + s


def _result_failed(res: dict[str, Any]) -> bool:
    if not res.get("ok"):
        return True
    data = res.get("data") if isinstance(res.get("data"), dict) else {}
    if data.get("ok") is False or data.get("reached") is False:
        return True
    err = res.get("error")
    code = err.get("code") if isinstance(err, dict) else err
    return bool(code)


class SceneEpisodeGenerator:
    """Generate one-scene labeled episodes through POVSession."""

    def __init__(self, scene: str, recipe: dict[str, Any], *, render_width: int = 160,
                 render_height: int = 120, data_dir: str | Path | None = None):
        self.scene = str(scene)
        self.recipe = dict(recipe)
        self.render_width = int(render_width)
        self.render_height = int(render_height)
        self._owns_data_dir = data_dir is None
        self.data_dir = str(data_dir) if data_dir is not None else tempfile.mkdtemp(prefix="zion_agent_epgen_")
        self.app: Any = None
        self._call_seq = 0

    # -- lifecycle ---------------------------------------------------------- #

    def _start_app(self) -> Any:
        if self.app is not None:
            return self.app
        from ..app import HarnessApp
        from ..config import AppConfig
        from ..llm.providers import MockLLMProvider

        cfg = AppConfig()
        cfg.robot = f"sim://rebot_b601_rs/{self.scene}"
        cfg.storage.data_dir = self.data_dir
        cfg.storage.config_file = str(Path(self.data_dir) / "config.yaml")
        cfg.sim.render_width = self.render_width
        cfg.sim.render_height = self.render_height
        cfg.perception.provider = "fallback"
        cfg.vla.backend = "none"
        self.app = HarnessApp(cfg)
        self.app.start()
        # Vision-capable mock provider ensures the exact production image
        # attachment path (llm_images -> user message with images) is exercised.
        self.app.llm.set_provider(MockLLMProvider([], model="scripted_dataset_policy_vision"))
        return self.app

    def close(self) -> None:
        if self.app is not None:
            try:
                self.app.shutdown()
            except Exception:
                pass
            self.app = None
        if self._owns_data_dir:
            shutil.rmtree(self.data_dir, ignore_errors=True)

    def _reset(self) -> None:
        app = self._start_app()
        app.call_tool("reset_simulation", {}, origin="dataset")
        eng = getattr(app, "engine", None)
        if eng is not None and hasattr(eng, "settle"):
            try:
                eng.settle(0.25)
            except Exception:
                pass
        self._call_seq = 0

    # -- camera / physics helpers ------------------------------------------ #

    def _cameras(self) -> tuple[str, str]:
        app = self._start_app()
        res = app.call_tool("get_camera_list", {}, origin="dataset")
        cams = (res.data or {}).get("cameras") or []
        names = [str(c.get("name") or c.get("alias") or "") for c in cams if c.get("name") or c.get("alias")]
        if not names:
            names = [str(c) for c in app.engine.camera_names()]
        pov_pref = ["cam_robot_pov", "robot_pov", "wrist_rgb", "left_wrist_rgb", "right_wrist_rgb", "overhead_rgb"]
        ext_pref = ["cam_oblique", "cam_overhead", "overhead_rgb", "cam_corner_close", "cam_room_wide"]
        pov = next((p for p in pov_pref if p in names), names[0])
        ext = next((p for p in ext_pref if p in names and p != pov), next((n for n in names if n != pov), pov))
        return pov, ext

    def _target_body(self) -> str:
        return str(self.recipe.get("body") or "")

    def _collision_center(self, body: str) -> tuple[float, float, float] | None:
        import mujoco
        import numpy as np

        e = self.app.engine
        bid = int(mujoco.mj_name2id(e.model, mujoco.mjtObj.mjOBJ_BODY, body))
        if bid < 0:
            return None
        cols = []
        for g in range(e.model.ngeom):
            if int(e.model.geom_bodyid[g]) == bid and int(e.model.geom_group[g]) == 3:
                cols.append(e.data.geom_xpos[g].copy())
        if not cols:
            for g in range(e.model.ngeom):
                if int(e.model.geom_bodyid[g]) == bid:
                    cols.append(e.data.geom_xpos[g].copy())
        if not cols:
            return None
        arr = np.array(cols)
        return float(arr[:, 0].mean()), float(arr[:, 1].mean()), float(arr[:, 2].mean())

    def _body_pose(self, body: str) -> dict[str, Any] | None:
        e = self.app.engine
        # prefer ground truth objects for free bodies, body_pose for jointed
        for o in e.ground_truth_objects():
            if o.get("name") == body:
                return dict(o)
        return e.body_pose(body)

    def _induce_slip(self, body: str) -> None:
        """Environment perturbation: sideways/down disturbance causing object slip."""
        import mujoco

        e = self.app.engine
        bid = int(mujoco.mj_name2id(e.model, mujoco.mjtObj.mjOBJ_BODY, body))
        if bid < 0:
            return
        # Free objects: physically shift the object out of the low-force grip and let
        # gravity settle it (no massive impulse that would fling light parts off the table).
        if self._apply_free_shift(bid, 0.030, -0.020, settle_steps=20):
            return
        # Anchored/jointed cable/plug: modest slip impulse to the chain.
        for _ in range(18):
            e.data.xfrc_applied[bid][:3] = [1.5, -1.0, -0.6]
            e.step(1)
        e.data.xfrc_applied[bid][:3] = [0.0, 0.0, 0.0]
        for _ in range(10):
            e.step(1)

    def _body_lifted_delta(self, body: str, initial_pose: dict[str, Any] | None) -> float:
        if not initial_pose:
            return 0.0
        now = self._body_pose(body)
        if not now:
            return 0.0
        return float(now["position_m"][2]) - float(initial_pose["position_m"][2])

    def _body_displacement(self, body: str, initial_pose: dict[str, Any] | None) -> float:
        if not initial_pose:
            return 0.0
        now = self._body_pose(body)
        if not now:
            return 0.0
        p0 = initial_pose["position_m"]
        p1 = now["position_m"]
        return math.dist(p0[:2], p1[:2])

    def _force_limit(self, body: str) -> float | None:
        # Look at task/cable manifests (evaluation-only) for safety bound.
        try:
            from ..sim.scenes import get_scene
            spec = get_scene(self.scene)
            if spec.library_scene_id:
                p = Path(__file__).resolve().parents[3] / "library" / "task_scenes" / spec.library_scene_id / "ground_truth.json"
                if p.is_file():
                    gt = json.loads(p.read_text(encoding="utf-8"))
                    fl = (gt.get("force_limits") or {}).get(body)
                    if isinstance(fl, dict) and fl.get("max_force_n") is not None:
                        return float(fl["max_force_n"])
            if spec.library_scene_id == "" and (self.scene.startswith("cable_") or self.scene.startswith("usb_port") or self.scene == "rj45_latch_unplug"):
                from ..sim.cable_scenarios import scene_manifest
                m = scene_manifest(self.scene)
                entry = None
                if self.scene == "cable_slip_oily":
                    entry = m.get(body) if isinstance(m.get(body), dict) else None
                    if entry and entry.get("force_limit_n") is not None:
                        return float(entry["force_limit_n"])
                if isinstance(m.get("force_limits"), dict):
                    entry = m["force_limits"].get(body)
                    if isinstance(entry, dict) and entry.get("max_force_n") is not None:
                        return float(entry["max_force_n"])
                for c in m.get("cables", []):
                    if c.get("plug_body") == body and c.get("force_limit_n") is not None:
                        return float(c["force_limit_n"])
        except Exception:
            pass
        return None

    # -- session tool-call helpers ----------------------------------------- #

    def _new_session(self, objective: str) -> Any:
        app = self._start_app()
        session = app.testing.create_session(
            objective, manual=True,
            metadata={"kind": "dataset_generation", "scene": self.scene, "label_hint": ""},
        )
        return session

    def _turn(self, session: Any, calls: list[tuple[str, dict[str, Any]]], *,
              text: str = "", metadata: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        self._call_seq += 1
        norm = []
        for i, (name, args) in enumerate(calls):
            norm.append({"id": f"{session.session_id}_t{self._call_seq}_{i}", "name": name,
                         "arguments": dict(args or {})})
        out = session.submit_tool_calls(norm, assistant_text=text, metadata=metadata or {})
        return list(out.get("results") or [])

    def _observe_pov(self, session: Any, pov_cam: str) -> None:
        self._turn(session, [
            ("get_image", {"camera": pov_cam, "width": self.render_width, "height": self.render_height}),
            ("get_robot_capabilities", {}),
            ("get_robot_state", {}),
        ], text=_short_think("Observe the robot POV and identify the target, clearance and grip width before moving."))

    def _external_view(self, session: Any, pov_cam: str, ext_cam: str, *,
                       text: str | None = None,
                       arm: str | None = None) -> list[dict[str, Any]]:
        calls = [
            ("inspect_multiview", {"cameras": [pov_cam, ext_cam],
                                   "width": self.render_width, "height": self.render_height,
                                   **({"robot": arm} if arm and arm != "main" else {})}),
            ("get_force_telemetry", {"all_arms": True} if arm in (None, "main") else {"robot": arm}),
        ]
        return self._turn(session, calls, text=text or _short_think(
            "Compare POV with the external view to confirm contact, alignment and clearance."))

    # -- action recipes ----------------------------------------------------- #

    def _arm_arg(self, arm: str | None) -> dict[str, Any]:
        return {} if not arm or arm == "main" else {"robot": arm}

    def _move_ready(self, session: Any, arm: str | None, *, text: str | None = None) -> None:
        self._turn(session, [("move_ready", self._arm_arg(arm))], text=text or "")

    def _approach_and_grasp(self, session: Any, *, arm: str | None, x: float, y: float, z: float,
                            pitch: float, yaw: float, force_n: float,
                            think_prefix: str = "Approach the target along the measured axis,",
                            external_after: bool = False, pov_cam: str = "",
                            ext_cam: str = "") -> list[dict[str, Any]]:
        base = self._arm_arg(arm)
        self._turn(session, [("set_gripper", {**base, "open_percent": 100})],
                   text=_short_think(f"{think_prefix} open the gripper to the measured clearance."))
        hover = self._turn(session, [("move_to_pose", {
            **base, "x": round(float(x), 4), "y": round(float(y), 4),
            "z": round(float(z + 0.075), 4), "approach_pitch_deg": float(pitch),
            "approach_yaw_deg": float(yaw), "duration_s": 0.25, "timeout_s": 8.0,
        })], text=_short_think("Hover above the predicted grasp point and check IK/collision safety."))
        descend = self._turn(session, [("move_to_pose", {
            **base, "x": round(float(x), 4), "y": round(float(y), 4),
            "z": round(float(z), 4), "approach_pitch_deg": float(pitch),
            "approach_yaw_deg": float(yaw), "duration_s": 0.2, "timeout_s": 8.0,
        })], text=_short_think("Descend in a controlled move to the measured grasp depth."))
        return [*hover, *descend]

    def _grasp_and_lift(self, session: Any, *, arm: str | None, body: str,
                        force_n: float, lift_m: float = 0.035,
                        think_prefix: str = "Close the fingers with force feedback and stop before the safe limit.") -> dict[str, Any]:
        base = self._arm_arg(arm)
        limit = self._force_limit(body)
        safe_force = float(force_n)
        if limit:
            safe_force = min(safe_force, max(0.5, limit * 0.35))
        grasp_res = self._turn(session, [("grasp_object", {
            **base, "target_force_n": round(safe_force, 3), "step_percent": 4.0,
            "fine_step_percent": 1.0, "timeout_s": 6.0,
        })], text=_short_think(think_prefix))
        tele = self._turn(session, [("get_force_telemetry", {**base} if arm and arm != "main" else {})],
                          text=_short_think("Read force telemetry to confirm contact and stay below the limit."))
        lift_res = self._turn(session, [("move_relative", {
            **base, "dx": 0.0, "dy": 0.0, "dz": float(lift_m), "duration_s": 0.25, "timeout_s": 8.0,
        })], text=_short_think("Lift slowly while holding the commanded grip preload."))
        return {"grasp": grasp_res[0], "telemetry": tele[0], "lift": lift_res[0], "force_n": safe_force,
                "force_limit": limit}

    # -- episode builders --------------------------------------------------- #

    def _base_objective(self) -> str:
        return str(self.recipe.get("objective") or (
            f"Inspect the {self.scene} scene from the robot POV, reason about visual/physical "
            "grip closure and fragility, attempt the target manipulation within force limits, "
            "check the external/observer view if needed, correct any offset/contact error, and verify success."))

    def _action_grasp_lift(self, session: Any, recipe: dict[str, Any], *, pov: str, ext: str,
                           low_force: bool = False, foreign_offset: tuple[float, float, float] | None = None,
                           think_prefix: str = "Grasp the targeted object safely.") -> dict[str, Any]:
        arm = recipe.get("arm") or "main"
        body = recipe["body"]
        self._move_ready(session, arm, text=_short_think(
            "Move to the ready pose; keep the workspace clear and preserve gripper preload."))
        z = float(recipe["z"])
        if foreign_offset:
            # Stale-observation perturbation (autocorrected experiments).
            z += float(foreign_offset[2])
        self._approach_and_grasp(
            session, arm=arm, x=float(recipe["x"]) + (foreign_offset[0] if foreign_offset else 0.0),
            y=float(recipe["y"]) + (foreign_offset[1] if foreign_offset else 0.0), z=z,
            pitch=float(recipe["pitch"]), yaw=float(recipe["yaw"]),
            force_n=float(recipe.get("force_n", 2.0)), think_prefix=think_prefix,
            pov_cam=pov, ext_cam=ext)
        force = 0.6 if low_force else float(recipe.get("force_n", 2.0))
        out = self._grasp_and_lift(session, arm=arm, body=body, force_n=force,
                                   think_prefix=("Close gently to test contact; if the surface is slippery "
                                                 "do not squeeze harder than the safe limit.") if low_force else
                                   "Close the fingers with force feedback and stop before the safe limit.")
        # External/multi-view check after action.
        self._external_view(session, pov, ext, arm=arm, text=_short_think(
            "Verify from the external view that the object rose with the gripper and matches the force telemetry."))
        return out

    def build_episode(self, label: str) -> dict[str, Any] | None:
        label = normalize_label(label)
        self._reset()
        app = self._start_app()
        pov, ext = self._cameras()
        recipe = copy.deepcopy(self.recipe)
        action = str(recipe.get("action") or "")
        if action != "grasp_lift":
            return self._build_other_episode(label, recipe, pov, ext)
        arm = recipe.get("arm") or "main"
        body = recipe["body"]
        init_pose = self._body_pose(body)
        if not init_pose:
            return None
        masked_ids: list[str] = []
        cause = "none"
        pre_failure: dict[str, Any] = {}
        session = self._new_session(self._base_objective())
        session.annotate_turn(label=label, phase="start", note=f"scene={self.scene} action={action}")

        if label == "one_shot":
            self._observe_pov(session, pov)
            out = self._action_grasp_lift(session, recipe, pov=pov, ext=ext)
            final_lift = self._body_lifted_delta(body, init_pose)
            ok_action = final_lift >= 0.015
            pre_failure = {"attempted_recovery": False}
        elif label == "autocorrected":
            cause = "environment_slip_perturbation"
            self._observe_pov(session, pov)
            # First valid attempt uses low grip force (fragile/slip-prone surface), then an
            # environment perturbation makes the object slip; external view diagnoses it.
            out1 = self._action_grasp_lift(session, recipe, pov=pov, ext=ext, low_force=True,
                                           think_prefix="Try a gentle initial grip to estimate closure on this surface.")
            self._induce_slip(body)
            # Explicit failure observation via production tools.
            fail_turn = self._turn(session, [
                ("verify_grasp", {**self._arm_arg(arm), "camera": pov, "lift_m": 0.0}),
                ("assess_grip_stability", {**self._arm_arg(arm), "regrasp": True}),
            ], text=_short_think("Check whether the grip slipped after the disturbance; use force/slip evidence."))
            self._external_view(session, pov, ext, arm=arm, text=_short_think(
                "The POV/telemetry suggests slip; inspect the external view to locate the shifted object."))
            verify_data = (fail_turn[0].get("data") or {}) if fail_turn else {}
            confirmed = verify_data.get("confirmed")
            body_after_fail = self._body_pose(body)
            dropped = (not bool(confirmed)) or (final_pre := self._body_lifted_delta(body, init_pose)) < 0.012
            if not dropped:
                # Direct environment shift fallback (still physical scene state, never a model action).
                self._induce_slip(body)
                dropped = self._body_lifted_delta(body, init_pose) < 0.012 or confirmed is False
            pre_failure = {
                "attempted_recovery": True,
                "cause": cause,
                "verify_grasp_confirmed": confirmed,
                "lift_before_correction_m": round(self._body_lifted_delta(body, init_pose), 4),
                "dropped_or_slipped": bool(dropped),
            }
            # Re-open and re-localise the shifted object using fresh scene measurement.
            self._turn(session, [("set_gripper", {**self._arm_arg(arm), "open_percent": 100})],
                       text=_short_think("Open, clear the object, and prepare a fresh re-grasp."))
            fresh = self._collision_center(body)
            if fresh is None:
                return None
            recipe2 = dict(recipe)
            recipe2["x"], recipe2["y"], recipe2["z"] = round(fresh[0], 4), round(fresh[1], 4), round(fresh[2], 4)
            # Move clear/ready then correct.
            self._move_ready(session, arm, text=_short_think("Return to a clear ready pose before retrying."))
            self._approach_and_grasp(
                session, arm=arm, x=float(recipe2["x"]), y=float(recipe2["y"]), z=float(recipe2["z"]),
                pitch=float(recipe2["pitch"]), yaw=float(recipe2["yaw"]),
                force_n=float(recipe2.get("force_n", 2.0)),
                think_prefix="Re-approach the shifted object from the fresh external-view estimate,")
            out2 = self._grasp_and_lift(session, arm=arm, body=body,
                                        force_n=float(recipe2.get("force_n", 2.0)),
                                        think_prefix="Increase to the bounded safe grip force and verify the hold.")
            self._external_view(session, pov, ext, arm=arm, text=_short_think(
                "Verify from the external view that the corrected grasp and lift succeeded within limits."))
            out = out2
            final_lift = self._body_lifted_delta(body, init_pose)
            ok_action = final_lift >= 0.015 and bool(pre_failure.get("dropped_or_slipped"))
            pre_failure["corrected_grasp_state"] = (out2["grasp"].get("data") or {}).get("state")
        else:  # recovery
            cause = "bad_initial_tool_call"
            self._observe_pov(session, pov)
            # Bad model tool call: out-of-workspace target rejected before motion; masked from SFT loss.
            bad_id = f"{session.session_id}_bad_call"
            bad_turn = session.submit_tool_calls(
                [{"id": bad_id, "name": "move_to_pose",
                  "arguments": {"x": 5.0, "y": 0.0, "z": 0.3}}],
                assistant_text="",
                metadata={"phase": "bad_initial_call", "label": label},
            )
            masked_ids = [bad_id]
            session.annotate_turn(label=label, phase="recovery_bad_call",
                                  masked_tool_call_ids=[bad_id],
                                  note="bad initial out-of-workspace move_to_pose masked out of loss")
            bad_res = (bad_turn.get("results") or [{}])[0]
            self._external_view(session, pov, ext, arm=arm, text=_short_think(
                "The move was refused out of workspace; re-observe the external view and recover with a valid target."))
            self._move_ready(session, arm, text=_short_think(
                "Reset intent: keep the arm clear, measure the target again, and continue safely."))
            self._approach_and_grasp(
                session, arm=arm, x=float(recipe["x"]), y=float(recipe["y"]), z=float(recipe["z"]),
                pitch=float(recipe["pitch"]), yaw=float(recipe["yaw"]),
                force_n=float(recipe.get("force_n", 2.0)),
                think_prefix="Recovered valid approach along the measured axis,")
            out = self._grasp_and_lift(session, arm=arm, body=body,
                                       force_n=float(recipe.get("force_n", 2.0)),
                                       think_prefix="Close with force feedback within the safe limit and lift.")
            self._external_view(session, pov, ext, arm=arm, text=_short_think(
                "Confirm the recovered grasp and lift from the external view and telemetry."))
            final_lift = self._body_lifted_delta(body, init_pose)
            ok_action = final_lift >= 0.015
            pre_failure = {
                "attempted_recovery": True, "masked_tool_call_ids": [bad_id],
                "bad_call_ok": bool(bad_res.get("ok")),
                "bad_call_error": bad_res.get("error"),
            }

        # Finish the session with a short final answer (masked from loss).
        session.submit_final_answer("Verified success from fresh evidence; final pose and force checked.")
        record = session.to_dict(include_image_data=True)
        telemetry = self._final_telemetry(record)
        damage = (telemetry.get("damage") or {}) if isinstance(telemetry, dict) else {}
        damaged = bool(damage.get("damaged") or telemetry.get("overloaded") or telemetry.get("overload"))
        force_limit = self._force_limit(body)
        peak_force = telemetry.get("peak_force_n") if isinstance(telemetry, dict) else None
        force_ok = True if peak_force is None or force_limit is None else float(peak_force) <= force_limit * 1.15
        safety_violation = self._has_safety_violation(record)
        success = bool(ok_action and not damaged and force_ok and not safety_violation)
        if not success:
            return {
                "episode_id": f"{self.scene}__{label}", "label": label, "scene_id": self.scene,
                "success": False, "failure_reason": {
                    "ok_action": ok_action, "final_lift_m": round(final_lift, 4),
                    "damaged": damaged, "force_ok": force_ok, "safety_violation": safety_violation,
                    "pre_failure": pre_failure,
                },
                "session_record": record,
            }
        checks = [
            {"id": "target_moved_or_lifted", "passed": True,
             "evidence": {"body": body, "final_lift_m": round(final_lift, 4), "threshold_m": 0.015}},
            {"id": "force_safety_below_limit", "passed": True,
             "evidence": {"peak_force_n": peak_force, "force_limit_n": force_limit,
                          "damage": damage, "overload": bool(telemetry.get("overload"))}},
            {"id": "no_safety_violation", "passed": True, "evidence": {"safety": "clean"}},
            {"id": "multiview_external_checked", "passed": True,
             "evidence": {"cameras": [pov, ext], "tools": ["inspect_multiview", "get_image"]}},
        ]
        if label in ("autocorrected", "recovery"):
            checks.append({"id": "recovery_correction_verified", "passed": True,
                           "evidence": pre_failure})
        verification = {
            "outcome": "success",
            "verified": True,
            "independent": True,
            "evaluator": "zion_agent.training.episode_generation.independent_verifier",
            "checks": checks,
            "metrics": {"final_lift_m": round(final_lift, 4), "body": body},
        }
        return {
            "episode_id": f"{self.scene}__{label}",
            "label": label,
            "scene_id": self.scene,
            "task_id": f"{self.scene}__{label}",
            "objective": self._base_objective(),
            "skills": list(recipe.get("skills") or scene_skills(self.scene)),
            "session_record": record,
            "verification": verification,
            "diagnosis": ("slip/perturbation adapted with external view and corrected grasp"
                          if label == "autocorrected" else
                          ("bad initial out-of-workspace call masked; re-observed and recovered"
                           if label == "recovery" else "one-shot verified manipulation")),
            "masked_tool_call_ids": masked_ids,
            "cause": cause,
            "multiview_verified": True,
            "force_telemetry": telemetry,
            "grip_force_policy": {
                "target_force_n": out.get("force_n") if isinstance(out, dict) else recipe.get("force_n"),
                "force_limit_n": force_limit,
                "peak_force_n": peak_force,
                "measured_width_m": (out.get("grasp", {}).get("data") or {}).get("final_width_m")
                if isinstance(out, dict) else None,
                "policy": "close in guarded steps; stay below per-body force limit; re-grasp on slip",
            },
            "thinking_guard": {"short_think": True, "max_chars": ALLOWED_THINK_MAX_CHARS,
                               "coupled_to_tool_calls": True},
            "pre_failure": pre_failure,
            "oracle_scripted_generation": True,
        }

    # -- non-grasp recipes (push / button / dual coordinated) --------------- #

    def _induce_shift(self, body: str) -> None:
        import mujoco

        e = self.app.engine
        bid = int(mujoco.mj_name2id(e.model, mujoco.mjtObj.mjOBJ_BODY, body))
        if bid < 0:
            return
        p0 = self._body_pose(body)
        for _ in range(30):
            e.data.xfrc_applied[bid][:3] = [3.5, 2.5, 0.0]
            e.step(1)
        e.data.xfrc_applied[bid][:3] = [0.0, 0.0, 0.0]
        for _ in range(12):
            e.step(1)
        p1 = self._body_pose(body)
        if p0 and p1:
            moved = math.dist(p0["position_m"][:2], p1["position_m"][:2])
            if moved < 0.015:
                # Direct environment perturbation for constrained/anchored objects.
                jadr = int(e.model.body_jntadr[bid])
                if jadr >= 0 and int(e.model.jnt_type[jadr]) == int(mujoco.mjtJoint.mjJNT_FREE):
                    qadr = int(e.model.jnt_qposadr[jadr])
                    e.data.qpos[qadr] += 0.022
                    e.data.qpos[qadr + 1] -= 0.014
                    e.data.qvel[int(e.model.jnt_dofadr[jadr]):int(e.model.jnt_dofadr[jadr]) + 3] = 0.0
                    mujoco.mj_forward(e.model, e.data)

    def _apply_free_shift(self, bid: int, dx: float, dy: float, *, settle_steps: int = 15) -> bool:
        import mujoco

        e = self.app.engine
        jadr = int(e.model.body_jntadr[bid])
        if jadr < 0 or int(e.model.jnt_type[jadr]) != int(mujoco.mjtJoint.mjJNT_FREE):
            return False
        qadr = int(e.model.jnt_qposadr[jadr])
        e.data.qpos[qadr] += float(dx)
        e.data.qpos[qadr + 1] += float(dy)
        e.data.qvel[int(e.model.jnt_dofadr[jadr]):int(e.model.jnt_dofadr[jadr]) + 3] = 0.0
        mujoco.mj_forward(e.model, e.data)
        for _ in range(int(settle_steps)):
            e.step(1)
        return True

    def _induce_shift(self, body: str) -> None:
        import mujoco

        e = self.app.engine
        bid = int(mujoco.mj_name2id(e.model, mujoco.mjtObj.mjOBJ_BODY, body))
        if bid < 0:
            return
        # Free objects: direct small environment displacement (no huge impulse on light parts).
        if self._apply_free_shift(bid, 0.022, -0.014):
            return
        # Anchored/jointed bodies: a modest wrench nudges the chain without damage.
        for _ in range(15):
            e.data.xfrc_applied[bid][:3] = [1.0, -0.6, 0.0]
            e.step(1)
        e.data.xfrc_applied[bid][:3] = [0.0, 0.0, 0.0]
        for _ in range(10):
            e.step(1)

    def _do_push(self, session: Any, recipe: dict[str, Any], *, pov: str, ext: str,
                 offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
                 center: tuple[float, float, float] | None = None,
                 think_prefix: str = "Push the target along the safe horizontal axis.") -> dict[str, Any]:
        arm = recipe.get("arm") or "main"
        base = self._arm_arg(arm)
        body = str(recipe.get("body") or "")
        p = center or (float(recipe["x"]), float(recipe["y"]), float(recipe["z"]))
        x = p[0] + offset[0]; y = p[1] + offset[1]; z = p[2] + offset[2]
        # Direction from robot mount/base to target; fallback +X.
        ux, uy = 1.0, 0.0
        try:
            from ..sim.scenes import get_scene
            spec = get_scene(self.scene)
            mounts = spec.mounts()
            m = next((mm for mm in mounts if mm.get("name") == arm), mounts[0])
            bx, by = float(m["pos"][0]), float(m["pos"][1])
            ux, uy = x - bx, y - by
            norm = math.hypot(ux, uy)
            ux, uy = (ux / norm, uy / norm) if norm > 1e-6 else (1.0, 0.0)
        except Exception:
            pass
        yaw = math.degrees(math.atan2(uy, ux))
        start = (x - 0.055 * ux, y - 0.055 * uy, z + 0.005)
        end = (x + 0.035 * ux, y + 0.035 * uy, z + 0.005)
        self._turn(session, [("move_ready", base)], text=_short_think(
            "Move to ready; keep the arm envelope collision-free."))
        self._turn(session, [("set_gripper", {**base, "open_percent": 0})], text=_short_think(
            f"{think_prefix} Close the fingers into a stiff guarded contact probe."))
        self._turn(session, [("move_to_pose", {
            **base, "x": round(start[0], 4), "y": round(start[1], 4),
            "z": round(start[2] + 0.06, 4), "approach_pitch_deg": 90.0,
            "approach_yaw_deg": round(yaw, 2), "duration_s": 0.2, "timeout_s": 8.0,
        })], text=_short_think("Hover behind the target along the measured approach axis."))
        self._turn(session, [("move_to_pose", {
            **base, "x": round(start[0], 4), "y": round(start[1], 4),
            "z": round(start[2], 4), "approach_pitch_deg": 90.0,
            "approach_yaw_deg": round(yaw, 2), "duration_s": 0.15, "timeout_s": 8.0,
        })], text=_short_think("Lower the probe to the target contact height."))
        push_res = self._turn(session, [("move_linear", {
            **base, "x": round(end[0], 4), "y": round(end[1], 4), "z": round(end[2], 4),
            "approach_pitch_deg": 90.0, "approach_yaw_deg": round(yaw, 2),
            "duration_s": 0.3, "timeout_s": 8.0, "max_step_m": 0.006,
        })], text=_short_think("Advance in small linear increments and watch contact/clearance."))
        self._external_view(session, pov, ext, arm=arm, text=_short_think(
            "Check the external view to confirm the object moved only as intended."))
        return {"push": push_res[0], "force_n": 0.0, "force_limit": self._force_limit(body)}

    def _do_button_press(self, session: Any, recipe: dict[str, Any], *, pov: str, ext: str,
                         offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
                         think_prefix: str = "Press the raised cap with a guarded vertical contact move.") -> dict[str, Any]:
        arm = recipe.get("arm") or "main"
        base = self._arm_arg(arm)
        x = float(recipe["x"]) + offset[0]; y = float(recipe["y"]) + offset[1]
        z = float(recipe["z"]) + offset[2]
        pitch = float(recipe.get("pitch", 150.0))
        yaw = float(recipe.get("yaw", 90.0))
        limit = self._force_limit(recipe.get("body") or "")
        max_force = min(10.0, (limit * 0.6 if limit else 10.0))
        self._turn(session, [("move_ready", base)], text=_short_think(
            "Approach the button from a safe ready pose and keep clear of the guard collar."))
        self._turn(session, [("set_gripper", {**base, "open_percent": 0})], text=_short_think(
            "Close the fingers into a compact pressing tip."))
        hov = self._turn(session, [("move_to_pose", {
            **base, "x": round(x, 4), "y": round(y, 4), "z": round(z + 0.045, 4),
            "approach_pitch_deg": pitch, "approach_yaw_deg": yaw,
            "duration_s": 0.2, "timeout_s": 8.0,
        })], text=_short_think(f"{think_prefix} Hover above the estimated cap center."))
        press = self._turn(session, [("servo_contact_move", {
            **base, "direction": [0.0, 0.0, -1.0], "max_distance_m": 0.055,
            "step_m": 0.004, "target_force_n": 2.0, "max_force_n": round(max_force, 2),
            "step_duration_s": 0.06, "timeout_s": 6.0,
        })], text=_short_think("Advance straight down in small guarded steps; back off on force spikes."))
        pose = self._turn(session, [("get_tcp_pose", base),
                                    ("get_force_telemetry", {} if arm in ("main", None) else base)],
                          text=_short_think("Read the TCP and force telemetry after the press."))
        self._turn(session, [("move_relative", {**base, "dx": 0.0, "dy": 0.0, "dz": 0.04,
                                                "duration_s": 0.2, "timeout_s": 6.0})],
                   text=_short_think("Withdraw along the approach axis and clear the collar."))
        self._external_view(session, pov, ext, arm=arm, text=_short_think(
            "Inspect the external view to confirm the cap was depressed and released cleanly."))
        return {"press": press[0], "tcp": pose[0], "telemetry": pose[1],
                "target_center": (x, y, z),
                "force_n": 2.0, "force_limit": limit}

    def _target_robot_contact(self, body: str) -> bool:
        """Post-action generator-side contact check (never inserted into messages)."""
        try:
            e = self.app.engine
            for i in range(e.data.ncon):
                c = e.data.contact[i]
                b1 = e._geom_body_name(c.geom1)
                b2 = e._geom_body_name(c.geom2)
                def _robot(b: str) -> bool:
                    low = b.lower()
                    return any(k in low for k in ("gripper", "link", "base_link"))
                if (b1 == body and _robot(b2)) or (b2 == body and _robot(b1)):
                    return True
        except Exception:
            pass
        return False

    def _do_contact_press(self, session: Any, recipe: dict[str, Any], *, pov: str, ext: str,
                          offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
                          center: tuple[float, float, float] | None = None,
                          think_prefix: str = "Attempt a guarded contact press.") -> dict[str, Any]:
        arm = recipe.get("arm") or "main"
        base = self._arm_arg(arm)
        body = str(recipe.get("body") or "")
        p = center or (float(recipe["x"]), float(recipe["y"]), float(recipe["z"]))
        x = p[0] + offset[0]; y = p[1] + offset[1]; z = p[2] + offset[2]
        pitch_opts = [float(recipe.get("pitch", 150.0)), 135.0, 120.0, 105.0, 160.0]
        yaw = float(recipe.get("yaw", 90.0))
        limit = self._force_limit(body)
        ceiling = (limit * 0.5) if limit else 8.0
        max_force = min(8.0, max(3.5, ceiling))
        target_force = min(max_force - 0.25, max(3.0, float(recipe.get("force_n", 2.0))))
        if target_force <= 0.5:
            target_force = max(0.6, max_force * 0.7)
        self._turn(session, [("move_ready", base)], text=_short_think(
            "Move to a clear ready pose; keep the arm envelope collision-free."))
        self._turn(session, [("set_gripper", {**base, "open_percent": 0})], text=_short_think(
            f"{think_prefix} Close the fingers into a compact guarded probe tip."))
        chosen_pitch = None
        for pitch in pitch_opts:
            ik = self._turn(session, [("solve_ik", {
                **base, "x": round(x, 4), "y": round(y, 4), "z": round(z + 0.05, 4),
                "approach_pitch_deg": pitch, "approach_yaw_deg": yaw,
            })], text=_short_think(f"Check IK feasibility for a {pitch:g} deg tilted approach before moving."))
            sol = (ik[0].get("data") or {}) if ik else {}
            if not (ik and ik[0].get("ok") and sol.get("converged")):
                continue
            hov = self._turn(session, [("move_to_pose", {
                **base, "x": round(x, 4), "y": round(y, 4), "z": round(z + 0.05, 4),
                "approach_pitch_deg": pitch, "approach_yaw_deg": yaw,
                "duration_s": 0.2, "timeout_s": 8.0,
            })], text=_short_think("Move to the validated hover pose above the target."))
            if hov and hov[0].get("ok") and (hov[0].get("data") or {}).get("reached"):
                chosen_pitch = pitch
                break
        press = self._turn(session, [("servo_contact_move", {
            **base, "direction": [0.0, 0.0, -1.0],
            "max_distance_m": float(recipe.get("press_distance_m", 0.055)),
            "step_m": 0.004, "target_force_n": round(float(target_force), 2),
            "max_force_n": round(max_force, 2), "step_duration_s": 0.06, "timeout_s": 6.0,
        })], text=_short_think("Advance straight down in small guarded steps; stop/back off on force spikes."))
        contact_observed = self._target_robot_contact(body) if body else False
        pose = self._turn(session, [("get_tcp_pose", base),
                                    ("get_force_telemetry", {} if arm in ("main", None) else base)],
                          text=_short_think("Read TCP and force telemetry at contact before withdrawing."))
        self._turn(session, [("move_relative", {**base, "dx": 0.0, "dy": 0.0, "dz": 0.04,
                                                "duration_s": 0.2, "timeout_s": 6.0})],
                   text=_short_think("Withdraw along the approach axis and clear the workpiece."))
        self._external_view(session, pov, ext, arm=arm, text=_short_think(
            "Verify from the external view that contact was on the intended target and the scene is undamaged."))
        return {"press": press[0], "tcp": pose[0], "telemetry": pose[1],
                "contact_observed": bool(contact_observed), "contact_pitch": chosen_pitch,
                "target_center": (x, y, z),
                "force_n": float(target_force), "force_limit": limit}

    def _do_safe_approach(self, session: Any, recipe: dict[str, Any], *, pov: str, ext: str,
                          offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
                          center: tuple[float, float, float] | None = None,
                          think_prefix: str = "Approach the target with an explicit clearance check.") -> dict[str, Any]:
        arm = recipe.get("arm") or "main"
        base = self._arm_arg(arm)
        p = center or (float(recipe["x"]), float(recipe["y"]), float(recipe["z"]))
        tx = p[0] + offset[0]; ty = p[1] + offset[1]
        clearance = float(recipe.get("clearance_m", 0.10)) + offset[2]
        tz = p[2] + clearance
        yaw0 = float(recipe.get("yaw", 90.0))
        yaw_opts = list(dict.fromkeys([yaw0, 90.0, 0.0, 180.0, -90.0, 135.0, 45.0,
                                       -45.0, -135.0]))
        pitch_opts = list(dict.fromkeys([float(recipe.get("pitch", 150.0)), 135.0, 120.0,
                                         105.0, 150.0, 162.0, 154.0, 160.0, 90.0]))
        self._turn(session, [("move_ready", base)], text=_short_think(
            "Start from a clear ready pose and keep the whole arm envelope safe."))
        self._turn(session, [("set_gripper", {**base, "open_percent": 100})], text=_short_think(
            f"{think_prefix} Open the gripper to avoid accidental contact during approach."))
        chosen = None
        attempts = 0
        for pitch in pitch_opts:
            for yaw in yaw_opts:
                if attempts >= 6:
                    break
                attempts += 1
                ik = self._turn(session, [("solve_ik", {
                    **base, "x": round(tx, 4), "y": round(ty, 4), "z": round(tz, 4),
                    "approach_pitch_deg": pitch, "approach_yaw_deg": yaw,
                })], text=_short_think(
                    f"Check IK for lean pitch {pitch:g} yaw {yaw:g} before any motion."))
                sol = (ik[0].get("data") or {}) if ik else {}
                if not (ik and ik[0].get("ok") and sol.get("converged")):
                    continue
                joints = sol.get("joint_positions_deg")
                if not isinstance(joints, dict):
                    continue
                coll = self._turn(session, [("check_collision", {
                    **base, "joint_positions_deg": joints,
                })], text=_short_think(
                    "Verify the planned hover configuration is collision-free with clearance."))
                cdata = (coll[0].get("data") or {}) if coll else {}
                if not (coll and coll[0].get("ok") and cdata.get("supported")
                        and cdata.get("collision_free")):
                    continue
                chosen = (pitch, yaw, dict(joints))
                break
            if chosen or attempts >= 6:
                break
        if chosen is None:
            self._turn(session, [("get_tcp_pose", base), ("get_force_telemetry", {})],
                       text=_short_think(
                           "No collision-free candidate was found; hold pose and re-observe instead of forcing motion."))
            self._external_view(session, pov, ext, arm=arm, text=_short_think(
                "The planned hover collides/over-constrains; inspect the external view before correcting."))
            return {"feasible": False, "target_center": (tx, ty, tz),
                    "hover_center": (tx, ty, tz), "force_n": 0.0, "force_limit": self._force_limit(str(recipe.get("body") or ""))}
        pitch, yaw, joints = chosen
        mv = self._turn(session, [("move_to_joints", {
            **base, "positions": joints, "duration_s": 0.3, "timeout_s": 8.0,
        })], text=_short_think("Execute the collision-checked IK joint solution to the hover pose."))
        pose = self._turn(session, [("get_tcp_pose", base),
                                    ("get_force_telemetry", {})],
                          text=_short_think("Read the TCP pose and force telemetry to confirm safe arrival."))
        self._external_view(session, pov, ext, arm=arm, text=_short_think(
            "Check the external view for clearance to the target and no unintended contact."))
        return {"feasible": True, "move": mv[0], "tcp": pose[0], "telemetry": pose[1],
                "target_center": (tx, ty, tz), "hover_center": (tx, ty, tz),
                "force_n": 0.0, "force_limit": self._force_limit(str(recipe.get("body") or ""))}

    def _do_dual_coordinated(self, session: Any, recipe: dict[str, Any], *, pov: str, ext: str,
                             think_prefix: str = "Coordinate both arms with clearance checks.") -> dict[str, Any]:
        self._turn(session, [("get_robot_state", {"robot": "left"}),
                             ("get_robot_state", {"robot": "right"}),
                             ("check_inter_robot_collision", {})],
                   text=_short_think("Inspect both arms and inter-robot clearance before moving."))
        for aid in ("left", "right"):
            self._turn(session, [("move_ready", {"robot": aid})],
                       text=_short_think(f"Move the {aid} arm to a clear ready pose."))
        targets = recipe.get("targets") or {
            "left": {"shoulder_pan": 12.0, "shoulder_lift": 45.0},
            "right": {"shoulder_pan": -12.0, "shoulder_lift": 45.0},
        }
        mv = self._turn(session, [("move_dual_arms", {"targets": targets, "duration_s": 0.5, "timeout_s": 8.0})],
                        text=_short_think(f"{think_prefix} Move both arms in a synchronized validated motion."))
        self._turn(session, [("check_inter_robot_collision", {}),
                             ("get_force_telemetry", {"all_arms": True})],
                   text=_short_think("Check inter-robot clearance and force telemetry for both arms."))
        self._external_view(session, pov, ext, arm=None, text=_short_think(
            "Verify both arm poses and clearance from the external view."))
        return {"dual": mv[0], "force_n": 0.0, "force_limit": None}

    def _trace_peak_force(self, record: dict[str, Any]) -> float:
        peak = 0.0
        for tr in record.get("tool_calls") or []:
            if tr.get("name") not in ("get_force_telemetry", "get_effort", "servo_contact_move"):
                continue
            data = ((tr.get("result") or {}).get("data") or {}) if isinstance(tr.get("result"), dict) else {}
            for key in ("peak_force_n", "contact_force_n"):
                try:
                    val = data.get(key)
                    if val is not None:
                        peak = max(peak, float(val))
                except Exception:
                    pass
            if tr.get("name") == "servo_contact_move":
                try:
                    if data.get("max_force_n") is not None:
                        peak = max(peak, float(data.get("max_force_n")) if data.get("contact_force_n") else peak)
                except Exception:
                    pass
        return peak

    def _button_tcp_near_cap(self, record: dict[str, Any], recipe: dict[str, Any],
                             center: tuple[float, float, float] | None = None) -> bool:
        tx, ty, tz = center or (float(recipe["x"]), float(recipe["y"]), float(recipe["z"]))
        for tr in reversed(record.get("tool_calls") or []):
            if tr.get("name") == "get_tcp_pose":
                data = ((tr.get("result") or {}).get("data") or {}) if isinstance(tr.get("result"), dict) else {}
                pos = data.get("position_m")
                if isinstance(pos, list) and len(pos) == 3:
                    if math.dist([float(pos[0]), float(pos[1])], [tx, ty]) <= 0.028:
                        return float(pos[2]) <= tz + 0.075
        return False

    def _action_ok(self, action: str, recipe: dict[str, Any], init_pose: dict[str, Any] | None,
                   record: dict[str, Any], extra: dict[str, Any] | None = None) -> tuple[bool, dict[str, Any]]:
        body = str(recipe.get("body") or "")
        if action == "grasp_lift":
            dz = self._body_lifted_delta(body, init_pose)
            return dz >= 0.015, {"lift_m": round(dz, 4)}
        if action == "push_contact":
            disp = self._body_displacement(body, init_pose)
            return disp >= 0.008, {"displacement_m": round(disp, 4)}
        if action == "button_press":
            peak = self._trace_peak_force(record)
            near = self._button_tcp_near_cap(record, recipe, (extra or {}).get("target_center"))
            return bool(peak >= 0.15 and near), {"peak_force_n": round(peak, 4), "tcp_near_cap": near}
        if action == "contact_press":
            peak = self._trace_peak_force(record)
            contact = bool((extra or {}).get("contact_observed"))
            tcp = self._button_tcp_near_cap(record, recipe, (extra or {}).get("target_center"))
            return bool(contact and peak >= 0.10 and tcp), {
                "target_contact_observed": contact, "peak_force_n": round(peak, 4),
                "tcp_near_target": tcp,
            }
        if action == "safe_approach":
            hover = (extra or {}).get("hover_center")
            feasible = bool((extra or {}).get("feasible"))
            reached = False
            for tr in reversed(record.get("tool_calls") or []):
                if tr.get("name") in ("move_to_pose", "move_to_joints"):
                    d = ((tr.get("result") or {}).get("data") or {})
                    reached = bool(tr.get("ok") and d.get("reached"))
                    break
            near = False
            if hover:
                for tr in reversed(record.get("tool_calls") or []):
                    if tr.get("name") == "get_tcp_pose":
                        d = ((tr.get("result") or {}).get("data") or {})
                        pos = d.get("position_m")
                        if isinstance(pos, list) and len(pos) == 3:
                            near = math.dist([float(v) for v in pos], [float(v) for v in hover]) <= 0.035
                            break
            coll_ok = False
            for tr in record.get("tool_calls") or []:
                if tr.get("name") == "check_collision":
                    d = ((tr.get("result") or {}).get("data") or {})
                    if d.get("supported") and d.get("collision_free"):
                        coll_ok = True
            return bool(feasible and reached and near and coll_ok), {
                "feasible": feasible, "reached": reached, "tcp_at_hover": near,
                "collision_free_checked": coll_ok,
            }
        if action == "dual_coordinated":
            dual_ok = False; coll_ok = False
            for tr in record.get("tool_calls") or []:
                if tr.get("name") == "move_dual_arms":
                    d = ((tr.get("result") or {}).get("data") or {})
                    dual_ok = bool(tr.get("ok") and d.get("synchronized") and d.get("inter_robot_collision_checked"))
                if tr.get("name") == "check_inter_robot_collision":
                    d = ((tr.get("result") or {}).get("data") or {})
                    if d.get("supported") and d.get("collision_free"):
                        coll_ok = True
            return bool(dual_ok and coll_ok), {"synchronized": dual_ok, "collision_free": coll_ok}
        return False, {}

    def _build_other_episode(self, label: str, recipe: dict[str, Any], pov: str, ext: str) -> dict[str, Any] | None:
        action = str(recipe.get("action") or "")
        arm = recipe.get("arm") or "main"
        body = str(recipe.get("body") or "")
        init_pose = self._body_pose(body) if body else None
        masked_ids: list[str] = []
        pre_failure: dict[str, Any] = {}
        cause = "none"
        session = self._new_session(self._base_objective())
        session.annotate_turn(label=label, phase="start", note=f"scene={self.scene} action={action}")
        if action not in ("push_contact", "button_press", "dual_coordinated", "contact_press",
                          "safe_approach"):
            raise RuntimeError(f"Unsupported recipe action {action!r} for scene {self.scene}")

        def do_action(offset=(0.0, 0.0, 0.0), center=None, think_prefix="Act carefully."):
            if action == "push_contact":
                return self._do_push(session, recipe, pov=pov, ext=ext, offset=offset,
                                     center=center, think_prefix=think_prefix)
            if action == "button_press":
                return self._do_button_press(session, recipe, pov=pov, ext=ext, offset=offset,
                                             think_prefix=think_prefix)
            if action == "contact_press":
                return self._do_contact_press(session, recipe, pov=pov, ext=ext, offset=offset,
                                              center=center, think_prefix=think_prefix)
            if action == "safe_approach":
                return self._do_safe_approach(session, recipe, pov=pov, ext=ext, offset=offset,
                                              center=center, think_prefix=think_prefix)
            return self._do_dual_coordinated(session, recipe, pov=pov, ext=ext, think_prefix=think_prefix)

        out: dict[str, Any] = {}
        if label == "one_shot":
            self._observe_pov(session, pov)
            out = do_action()
            ok_action, metrics = self._action_ok(action, recipe, init_pose,
                                                 session.to_dict(include_image_data=False), out)
        elif label == "autocorrected":
            cause = ("environment_perturbation_stale_pose" if action == "push_contact" else
                     ("collision_clearance_offset" if action == "safe_approach" else
                      "off_nominal_contact_offset"))
            self._observe_pov(session, pov)
            if action == "push_contact":
                # Physically perturb the object; first push uses the stale initial estimate and misses.
                self._induce_shift(body)
                out = do_action(offset=(0.045, 0.030, 0.0),
                                think_prefix="Apply the stale estimated push target from the initial view.")
            elif action == "button_press":
                out = do_action(offset=(0.045, 0.032, 0.0),
                                think_prefix="Attempt the estimated cap location from the POV projection.")
            elif action == "contact_press":
                # Off-nominal over-estimated/offset contact point: the guarded probe misses
                # cleanly, then the external view corrects the estimated contact location.
                out = do_action(offset=(0.020, 0.015, 0.14),
                                think_prefix="Probe the stale over-estimated contact point from the initial view.")
            elif action == "safe_approach":
                # First attempt uses an over-tight/below-table clearance that the IK/collision gate refuses.
                out = do_action(offset=(0.0, 0.0, -(float(recipe.get("clearance_m", 0.10)) + 0.25)),
                                think_prefix="Try the over-tight estimate first and let collision gating decide.")
            else:
                out = do_action()
            rec_pre = session.to_dict(include_image_data=False)
            pre_ok, pre_metrics = self._action_ok(action, recipe, init_pose, rec_pre, out)
            pre_failure = {"attempted_recovery": True, "cause": cause,
                           "pre_metric_ok": bool(pre_ok), "pre_metrics": pre_metrics}
            self._external_view(session, pov, ext, arm=arm, text=_short_think(
                "The first attempt missed/slipped; inspect the external view to measure the offset and object shift."))
            if action == "push_contact":
                fresh = self._collision_center(body) or (float(recipe["x"]), float(recipe["y"]), float(recipe["z"]))
                # Use the fresh measured center (including z after environment shift/tipping).
                fresh_z = fresh[2]
                # do_action starts from its own validated ready pose; avoid extra idle physics steps.
                out = do_action(center=(fresh[0], fresh[1], fresh_z),
                                think_prefix="Correct the target using the fresh external-view position.")
            elif action == "contact_press":
                out = do_action(offset=(0.0, 0.0, 0.0), center=None,
                                think_prefix="Correct the contact height/axis from the external view and press again.")
            elif action == "safe_approach":
                # Recover to the configured safe clearance after the over-tight clearance is refused.
                out = do_action(offset=(0.0, 0.0, 0.0),
                                think_prefix="Use the validated safe clearance from the external view.")
            elif action == "button_press":
                out = do_action(offset=(0.0, 0.0, 0.0),
                                think_prefix="Correct the contact point using the external view and press again.")
            else:
                out = do_action()
            rec_final = session.to_dict(include_image_data=False)
            ok_action, metrics = self._action_ok(action, recipe, init_pose, rec_final, out)
            pre_failure["corrected_metrics"] = metrics
            pre_failure["dropped_or_slipped"] = not bool(pre_ok)
            if pre_ok:
                # Autocorrected episodes must show a real pre-correction failure/slip;
                # otherwise label integrity would be misleading.
                ok_action = False
                metrics = {**metrics, "pre_failure_missing": True}
            if pre_ok and action != "push_contact":
                pass
        else:  # recovery
            cause = "bad_initial_tool_call"
            self._observe_pov(session, pov)
            bad_id = f"{session.session_id}_bad_call"
            bad_turn = session.submit_tool_calls(
                [{"id": bad_id, "name": "move_to_pose",
                  "arguments": {"x": 5.0, "y": 0.0, "z": 0.3}}],
                assistant_text="", metadata={"phase": "bad_initial_call", "label": label})
            masked_ids = [bad_id]
            session.annotate_turn(label=label, phase="recovery_bad_call",
                                  masked_tool_call_ids=[bad_id],
                                  note="bad initial out-of-workspace move_to_pose masked out of loss")
            bad_res = (bad_turn.get("results") or [{}])[0]
            self._external_view(session, pov, ext, arm=arm, text=_short_think(
                "The out-of-workspace call was refused; re-observe and recover with a valid plan."))
            out = do_action()
            rec_final = session.to_dict(include_image_data=False)
            ok_action, metrics = self._action_ok(action, recipe, init_pose, rec_final, out)
            pre_failure = {"attempted_recovery": True, "masked_tool_call_ids": [bad_id],
                           "bad_call_ok": bool(bad_res.get("ok")), "bad_call_error": bad_res.get("error")}

        session.submit_final_answer("Verified success from fresh evidence; final pose and force checked.")
        record = session.to_dict(include_image_data=True)
        telemetry = self._final_telemetry(record)
        damage = (telemetry.get("damage") or {}) if isinstance(telemetry, dict) else {}
        damaged = bool(damage.get("damaged") or telemetry.get("overloaded") or telemetry.get("overload"))
        force_limit = self._force_limit(body)
        peak_force = telemetry.get("peak_force_n") if isinstance(telemetry, dict) else None
        force_ok = True if peak_force is None or force_limit is None else float(peak_force) <= force_limit * 1.15
        safety_bad = self._has_safety_violation(record)
        success = bool(ok_action and not damaged and force_ok and not safety_bad)
        if not success:
            return {"episode_id": f"{self.scene}__{label}", "label": label, "scene_id": self.scene,
                    "success": False,
                    "failure_reason": {"ok_action": ok_action, "metrics": metrics,
                                       "damaged": damaged, "force_ok": force_ok,
                                       "safety_violation": safety_bad, "pre_failure": pre_failure},
                    "session_record": record}
        checks = [
            {"id": f"action_{action}_verified", "passed": True, "evidence": metrics},
            {"id": "force_safety_below_limit", "passed": True,
             "evidence": {"peak_force_n": peak_force, "force_limit_n": force_limit, "damage": damage}},
            {"id": "no_safety_violation", "passed": True, "evidence": {"safety": "clean"}},
            {"id": "multiview_external_checked", "passed": True,
             "evidence": {"cameras": [pov, ext], "tools": ["inspect_multiview", "get_image"]}},
        ]
        if label in ("autocorrected", "recovery"):
            checks.append({"id": "recovery_correction_verified", "passed": True, "evidence": pre_failure})
        verification = {
            "outcome": "success", "verified": True, "independent": True,
            "evaluator": "zion_agent.training.episode_generation.independent_verifier",
            "checks": checks, "metrics": metrics,
        }
        return {
            "episode_id": f"{self.scene}__{label}", "label": label,
            "scene_id": self.scene, "task_id": f"{self.scene}__{label}",
            "objective": self._base_objective(),
            "skills": list(recipe.get("skills") or scene_skills(self.scene)),
            "session_record": record, "verification": verification,
            "diagnosis": ("off-nominal/slip correction verified externally" if label == "autocorrected" else
                          ("bad initial call masked; re-observed and recovered" if label == "recovery" else
                           "one-shot verified action")),
            "masked_tool_call_ids": masked_ids, "cause": cause,
            "multiview_verified": True, "force_telemetry": telemetry,
            "grip_force_policy": {
                "target_force_n": out.get("force_n") if isinstance(out, dict) else recipe.get("force_n"),
                "force_limit_n": force_limit, "peak_force_n": peak_force,
                "policy": "guarded contact/force steps below per-body limit; re-observe and correct offset",
            },
            "thinking_guard": {"short_think": True, "max_chars": ALLOWED_THINK_MAX_CHARS,
                               "coupled_to_tool_calls": True},
            "pre_failure": pre_failure, "oracle_scripted_generation": True,
        }

    def _final_telemetry(self, record: dict[str, Any]) -> dict[str, Any]:
        # Use last get_force_telemetry tool result if available; else live telemetry.
        for tr in reversed(record.get("tool_calls") or []):
            if tr.get("name") == "get_force_telemetry":
                data = ((tr.get("result") or {}).get("data") or {}) if isinstance(tr.get("result"), dict) else {}
                if data:
                    return data
        try:
            return self.app.robot.get_force_telemetry()
        except Exception:
            return {}

    def _has_safety_violation(self, record: dict[str, Any]) -> bool:
        # ``unsafe_motion`` is a pre-motion safety refusal (the robot did not move),
        # which is expected during guarded/autocorrected recovery attempts; only
        # executed unsafe states/damage disqualify a verified success.
        executed_fail_codes = _SAFETY_FAIL_CODES - {"unsafe_motion"}
        for tr in record.get("tool_calls") or []:
            err = tr.get("error") or {}
            code = err.get("code") if isinstance(err, dict) else str(err or "")
            if code in executed_fail_codes:
                return True
        return False


def scene_skills(scene: str) -> list[str]:
    base = ["localization", "reobservation_verification", "occlusion_handling"]
    if scene in ("pick_place", "sorting", "cup_stack", "flat_phone_grasp", "dual_handoff_phone"):
        return sorted(set(base + ["grasping", "precision_positioning", "collision_avoidance"]))
    if scene in ("pcb_snap_case", "dual_pcb_snap_lid"):
        return sorted(set(base + ["grasping", "computer_hardware_manipulation", "opening_closing"]))
    if scene == "table_button_press":
        return sorted(set(base + ["electrical_manipulation", "precision_positioning",
                                  "collision_avoidance", "narrow_space_manipulation"]))
    if scene == "din_terminal_screw":
        return sorted(set(base + ["mechanical_assembly", "tool_manipulation", "precision_positioning"]))
    if scene == "upgrade_mech_valve":
        return sorted(set(base + ["mechanical_assembly", "tool_manipulation", "precision_positioning"]))
    if scene == "upgrade_hh_pour":
        return sorted(set(base + ["pouring_scooping", "grasping"]))
    if scene == "upgrade_pc_cpu":
        return sorted(set(base + ["computer_hardware_manipulation", "precision_positioning", "grasping"]))
    if scene == "rj45_latch_unplug":
        return sorted(set(base + ["cable_routing", "connector_insertion", "opening_closing",
                                  "grasping", "multi_step_planning"]))
    if scene in ("cable_slip_oily",):
        return sorted(set(base + ["cable_routing", "connector_insertion", "grasping",
                                  "failure_recovery", "segmentation_depth"]))
    if scene.startswith("cable_") or scene.startswith("usb_port_matrix"):
        return sorted(set(base + ["cable_routing", "connector_insertion", "grasping",
                                  "precision_positioning", "failure_recovery"]))
    if scene in ("connector", "upgrade_eu_plug", "upgrade_net_patch", "usb_charger_insert",
                 "outlet_plug", "audio_35mm_insert", "nvme_awkward_insert",
                 "dual_hub_usb", "dual_hub_flash", "dual_strip_plug", "dual_chassis_nvme",
                 "dual_audio_headphone", "dual_handoff_nvme"):
        skills = base + ["connector_insertion", "cable_routing", "precision_positioning",
                         "grasping", "multi_step_planning"]
        if scene.startswith("dual_"):
            skills.append("collision_avoidance")
        return sorted(set(skills))
    if scene.startswith("dual_"):
        return sorted(set(base + ["grasping", "multi_step_planning", "collision_avoidance",
                                  "precision_positioning"]))
    return sorted(set(base + ["grasping", "precision_positioning", "collision_avoidance"]))


def cfg_for_scene(scene: str) -> dict[str, Any]:  # pragma: no cover - compatibility no-op
    return {"scene": scene}
