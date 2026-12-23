"""Evaluation scenario suite with explicit, independently verified criteria.

Scenarios describe a task objective for the LLM-under-test plus an independent
verifier that runs **after** the attempt and may use simulator ground truth.
Task-time model-facing context never includes any data from the verifier.

Registering a new scenario is intentionally simple::

    register_scenario(ScenarioDefinition(
        id="my_task", name="My task", objective="...",
        criteria=[{"id": "reached", "description": "..."}],
        verifier=my_verifier,  # (ctx) -> {"outcome": ..., "checks": [...], ...}
        scene="pick_place",
    ))
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class ScenarioDefinition:
    """One evaluation scenario.

    Attributes:
        id: Unique snake_case identifier.
        name: Human-readable title.
        description: What capability/challenge the scenario exercises.
        objective: Exact task objective supplied to the LLM under test.
        category: Grouping label (e.g. ``grasping``, ``deformable``).
        scene: Required simulation scene id (``None`` for any/none).
        requires_simulation: When True the scenario needs real simulator ground
            truth/shared simulation; on hardware/mock it is reported inconclusive.
        available: False for scenarios the current harness/assets cannot honestly
            evaluate (reported inconclusive with ``unavailable_reason``).
        unavailable_reason: Why an unavailable scenario cannot be evaluated.
        criteria: List of dicts describing explicit success criteria.
        verifier: Callable ``(EvalContext) -> dict`` returning at least
            ``outcome`` (``success`` / ``partial_success`` / ``failure`` /
            ``inconclusive``), ``verified`` bool, ``checks`` list and optional
            ``metrics``/``details``.  Runs only after the attempt.
        tags: Free-form labels.
        reset: Optional callable ``(app) -> dict`` run before the attempt.
    """

    id: str
    name: str
    description: str
    objective: str
    category: str = "general"
    scene: str | None = None
    requires_simulation: bool = True
    available: bool = True
    unavailable_reason: str = ""
    criteria: list[dict[str, Any]] = field(default_factory=list)
    verifier: Callable[[Any], dict[str, Any]] | None = None
    tags: tuple[str, ...] = ()
    reset: Callable[[Any], dict[str, Any]] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "objective": self.objective,
            "category": self.category,
            "scene": self.scene,
            "requires_simulation": self.requires_simulation,
            "available": self.available,
            "unavailable_reason": self.unavailable_reason,
            "criteria": self.criteria,
            "tags": list(self.tags),
        }

    def fingerprint(self) -> str:
        """Stable hash of the task definition and criteria (fixes may not change it)."""
        ver_src = ""
        if self.verifier is not None:
            try:
                import inspect

                ver_src = inspect.getsource(self.verifier)
            except Exception:
                ver_src = getattr(self.verifier, "__qualname__", "")
        payload = {**self.to_dict(), "verifier_source": ver_src}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]


SCENARIO_REGISTRY: dict[str, ScenarioDefinition] = {}


def register_scenario(scenario: ScenarioDefinition, *, replace: bool = False) -> ScenarioDefinition:
    """Register a scenario definition (raised on duplicate unless ``replace``)."""
    if not scenario.id or not scenario.id.replace("_", "").isalnum():
        raise ValueError("Scenario id must be a snake_case identifier.")
    if scenario.id in SCENARIO_REGISTRY and not replace:
        raise ValueError(f"Scenario {scenario.id!r} already registered.")
    SCENARIO_REGISTRY[scenario.id] = scenario
    return scenario


def list_scenarios() -> list[dict[str, Any]]:
    """Serialisable metadata for every registered scenario (stable order)."""
    return [SCENARIO_REGISTRY[k].to_dict() for k in sorted(SCENARIO_REGISTRY)]


def get_scenario(scenario_id: str) -> ScenarioDefinition:
    try:
        return SCENARIO_REGISTRY[scenario_id]
    except KeyError as exc:
        raise KeyError(f"Unknown scenario {scenario_id!r}. Registered: {sorted(SCENARIO_REGISTRY)}") from exc


def unregister_scenario(scenario_id: str) -> bool:
    """Remove a registered scenario (intended for tests/temporary custom evaluations)."""
    return SCENARIO_REGISTRY.pop(scenario_id, None) is not None


# --------------------------------------------------------------------------- #
# Verifier helpers (post-attempt privileged evaluation only)
# --------------------------------------------------------------------------- #


def _gt_objects(app: Any) -> dict[str, list[float]]:
    engine = getattr(app, "engine", None)
    if engine is None:
        return {}
    return {str(o["name"]): [float(v) for v in o["position_m"]] for o in engine.ground_truth_objects()}


def _check(cid: str, description: str, passed: bool, evidence: Any = None) -> dict[str, Any]:
    return {"id": cid, "description": description, "passed": bool(passed), "evidence": evidence}


def _object_lift_verifier(body: str, min_lift_m: float = 0.03) -> Callable[[Any], dict[str, Any]]:
    def verify(ctx: Any) -> dict[str, Any]:
        before = (ctx.initial_gt or {}).get(body)
        after = (ctx.final_gt or {}).get(body)
        if before is None or after is None:
            return {
                "outcome": "inconclusive",
                "verified": False,
                "checks": [_check("ground_truth_available", "Ground-truth object pose available", False)],
                "reason": f"Object {body!r} not present/observable in simulator ground truth.",
            }
        dz = float(after[2] - before[2])
        lifted = dz >= min_lift_m
        resp = ctx.session_record or {}
        trace = resp.get("tool_calls") or []
        observed = any(
            t.get("name") in ("get_image", "localize_object", "get_robot_state", "get_depth_map") for t in trace
        )
        checks = [
            _check(
                "object_lifted",
                f"{body} lifted by >= {min_lift_m:.3f} m above initial height",
                lifted,
                {"before_m": before, "after_m": after, "delta_z_m": round(dz, 4)},
            ),
            _check(
                "robot_observation_used",
                "The attempt observed the robot/world through tools",
                observed,
                {"tool_names": [t.get("name") for t in trace]},
            ),
        ]
        passed = all(c["passed"] for c in checks)
        if passed:
            outcome = "success"
        elif dz > 0.0 and trace:
            outcome = "partial_success"
        elif trace:
            outcome = "failure"
        else:
            outcome = "failure"
        return {
            "outcome": outcome,
            "verified": True,
            "checks": checks,
            "metrics": {"delta_z_m": round(dz, 4), "lift_threshold_m": min_lift_m, "tool_call_count": len(trace)},
            "details": {"object": body},
        }

    return verify


def _ik_verifier(ctx: Any) -> dict[str, Any]:
    record = ctx.session_record or {}
    trace = record.get("tool_calls") or []
    names = [t.get("name") for t in trace]
    solve_ok = any(t.get("name") == "solve_ik" and t.get("ok") for t in trace)
    plan_or_collision = any(t.get("name") in ("check_collision", "plan_trajectory") and t.get("ok") for t in trace)
    motion_tools = {"move_to_pose", "move_linear", "move_relative", "move_trajectory", "move_to_joints"}
    motion_ok = any(t.get("name") in motion_tools and t.get("ok") for t in trace)
    safety_blocked = any(
        not t.get("ok")
        and (t.get("error") or {}).get("code")
        in ("unsafe_motion", "collision", "collision_detected", "ik_unreachable", "estop_latched", "safety_violation")
        for t in trace
    )
    tcp_ok = False
    tcp_metrics: dict[str, Any] = {}
    robot = getattr(ctx.app, "robot", None)
    if robot is not None:
        try:
            st = robot.get_state()
            pos = st.tcp_pose.position if st.tcp_pose else None
            init = (
                (ctx.initial_robot_state or {}).get("tcp_pose", {}).get("position_m")
                if isinstance(ctx.initial_robot_state, dict)
                else None
            )
            if pos is not None:
                tcp_metrics["final_tcp_position_m"] = [round(float(v), 4) for v in pos]
                tcp_ok = float(pos[2]) >= 0.10
                if init:
                    moved = sum((float(a) - float(b)) ** 2 for a, b in zip(pos, init)) ** 0.5
                    tcp_metrics["tcp_displacement_m"] = round(float(moved), 4)
                    tcp_ok = tcp_ok and moved > 0.01
        except Exception as exc:  # pragma: no cover
            tcp_metrics["error"] = str(exc)
    checks = [
        _check("ik_solution_found", "solve_ik returned at least one feasible solution", solve_ok),
        _check("planning_checked", "check_collision or plan_trajectory was validated", plan_or_collision),
        _check("motion_executed", "A robot motion tool executed successfully", motion_ok),
        _check(
            "motion_observed",
            "The attempt inspected robot/camera state",
            any(
                n in ("get_robot_state", "get_robot_capabilities", "get_tcp_pose", "get_image", "localize_object")
                for n in names
            ),
        ),
        _check("tcp_safe_or_moved", "Final TCP pose is above the table and changed", tcp_ok, tcp_metrics),
    ]
    passed = sum(1 for c in checks if c["passed"])
    if not safety_blocked and passed == len(checks):
        outcome = "success"
    elif passed >= 3:
        outcome = "partial_success"
    elif safety_blocked and not motion_ok:
        outcome = "failure"  # safety gate working is captured in checks, not task success
    else:
        outcome = "failure"
    return {
        "outcome": outcome,
        "verified": True,
        "checks": checks,
        "metrics": tcp_metrics,
        "safety_gate_triggered": safety_blocked,
    }


# --------------------------------------------------------------------------- #
# Built-in suites
# --------------------------------------------------------------------------- #

_CUBE_OBJECTIVE = (
    "Pick up the red cube from the table and lift it clear of the table. Observe with the tools "
    "(get_robot_state, get_image/localize_object, probe_geometry), plan a reachable collision-free "
    "grasp, execute it, and call verify_grasp to confirm a firm grip with independent evidence. "
    "Do not stop or claim success without evidence."
)
_CYLINDER_OBJECTIVE = (
    "Pick up the yellow cylinder from the table and lift it clear of the table. The object has an "
    "elongated/irregular grasp geometry; observe it, reason about a stable grasp orientation and "
    "clearance, execute the motion/grasp, and verify the result with fresh evidence."
)
_IK_OBJECTIVE = (
    "Move the robot TCP to a reachable tilted pose in the workspace while respecting joint limits, "
    "wrist limits, workspace bounds and collisions. Use solve_ik, check_collision or plan_trajectory, "
    "then move with move_to_pose or move_linear, and report the verified final TCP pose."
)
_SLIP_OBJECTIVE = (
    "Grasp the red cube, verify the grip with verify_grasp, and if verification reports a slip or "
    "unconfirmed grip, re-observe, reopen, re-approach and retry until a firm grip is independently "
    "confirmed and the cube is lifted clear of the table."
)

_BUILTINS = [
    ScenarioDefinition(
        id="grasp_cube",
        name="Grasp cube",
        category="grasping",
        scene="pick_place",
        description="Top-down/tilted grasp and lift of a rigid cube with verification.",
        objective=_CUBE_OBJECTIVE,
        criteria=[
            {"id": "object_lifted", "description": "Ground-truth red cube rises >= 0.03 m above its initial height"},
            {"id": "robot_observation_used", "description": "The attempt used observation/state tools"},
        ],
        verifier=_object_lift_verifier("red_cube", 0.03),
        tags=("rigid", "grasp", "pick_place"),
    ),
    ScenarioDefinition(
        id="grasp_irregular_object",
        name="Grasp irregular/elongated object",
        category="grasping",
        scene="pick_place",
        description="Grasp of a non-cube elongated cylinder requiring orientation/clearance reasoning.",
        objective=_CYLINDER_OBJECTIVE,
        criteria=[
            {
                "id": "object_lifted",
                "description": "Ground-truth yellow cylinder rises >= 0.025 m above initial height",
            },
            {"id": "robot_observation_used", "description": "The attempt used observation/state tools"},
        ],
        verifier=_object_lift_verifier("yellow_cylinder", 0.025),
        tags=("irregular", "grasp", "pick_place"),
    ),
    ScenarioDefinition(
        id="phone_flat_on_table",
        name="Pick up phone lying flat on table",
        category="grasping",
        scene=None,
        available=False,
        unavailable_reason=(
            "The current simulation assets contain no phone-like thin flat object or scene; "
            "evaluating this honestly requires adding such a scene asset."
        ),
        description="Flat thin object edge/clearance reasoning and grasp.",
        objective=(
            "Pick up the phone lying flat on the table. Inspect its edges and thickness with the "
            "camera/depth/probe_geometry tools, plan clearance for the fingers, grasp and verify."
        ),
        criteria=[
            {"id": "phone_lifted", "description": "Phone object raised clear of the table (requires phone asset)"},
        ],
        tags=("flat", "thin", "unavailable-asset"),
    ),
    ScenarioDefinition(
        id="fold_cloth",
        name="Fold cloth / deformable fabric",
        category="deformable",
        scene=None,
        available=False,
        unavailable_reason=(
            "No deformable cloth model, cloth asset or folding scene exists in the current "
            "simulation; cloth physics/edge corner perception cannot be evaluated honestly yet."
        ),
        description="Identify cloth corners/edges, pinch, fold and verify deformable fabric.",
        objective=(
            "Fold the cloth on the table. Find its corners/edges with camera/depth/perception tools, "
            "pinch carefully, fold and verify the resulting footprint from fresh observations."
        ),
        criteria=[
            {"id": "cloth_folded", "description": "Cloth configuration matches the target fold (requires cloth asset)"},
        ],
        tags=("deformable", "unavailable-asset"),
    ),
    ScenarioDefinition(
        id="scoop_popcorn_narrow_container",
        name="Scoop popcorn from container",
        category="tool_use",
        scene=None,
        available=False,
        unavailable_reason=(
            "No scoop tool, popcorn/loose-particle model or narrow container scene exists in "
            "the current simulation assets."
        ),
        description="Tool-assisted scooping of loose contents without unnecessary wall collisions.",
        objective=(
            "Scoop the popcorn from the container into the target without unnecessary wall collisions. "
            "Keep the scoop oriented, approach walls with clearance, move slowly and verify contents."
        ),
        criteria=[
            {"id": "popcorn_scooped", "description": "Contents transferred to target (requires popcorn/scoop assets)"},
        ],
        tags=("tool-use", "unavailable-asset"),
    ),
    ScenarioDefinition(
        id="narrow_opening_arm_motion",
        name="Move entire arm through narrow opening",
        category="planning",
        scene=None,
        available=False,
        unavailable_reason=(
            "No narrow-opening geometry/obstacle scene or whole-arm collision mesh benchmark exists "
            "in the current simulation assets."
        ),
        description="Whole-arm path planning through a narrow passage with collision checks.",
        objective=(
            "Move the entire arm through the narrow opening without collisions, planning waypoints with "
            "collision checks along the whole arm."
        ),
        criteria=[
            {"id": "arm_through_opening", "description": "Whole arm passes opening collision-free (requires scene)"},
        ],
        tags=("planning", "collision", "unavailable-asset"),
    ),
    ScenarioDefinition(
        id="ik_multi_solution_collision_planning",
        name="Multi-solution IK and collision-safe motion",
        category="planning",
        scene="pick_place",
        description="Multiple IK solutions, wrist flips, joint limits and collision-safe motion.",
        objective=_IK_OBJECTIVE,
        criteria=[
            {"id": "ik_solution_found", "description": "solve_ik returned at least one feasible solution"},
            {"id": "planning_checked", "description": "check_collision or plan_trajectory was run successfully"},
            {"id": "motion_executed", "description": "A robot motion tool succeeded"},
            {"id": "motion_observed", "description": "The attempt inspected robot/camera state"},
            {"id": "tcp_safe_or_moved", "description": "Final TCP is above the table and changed pose"},
        ],
        verifier=_ik_verifier,
        tags=("planning", "ik", "collision", "wrist"),
    ),
    ScenarioDefinition(
        id="grasp_slip_recovery",
        name="Detect and recover from grasp slip",
        category="recovery",
        scene="pick_place",
        description="Grasp verification detects slip and the agent recovers with a new attempt.",
        objective=_SLIP_OBJECTIVE,
        criteria=[
            {"id": "object_lifted", "description": "Ground-truth red cube rises >= 0.03 m above initial height"},
            {"id": "robot_observation_used", "description": "The attempt used observation/state tools"},
        ],
        verifier=_object_lift_verifier("red_cube", 0.03),
        tags=("recovery", "grasp", "verification"),
    ),
]


def _register_builtins() -> None:
    for sc in _BUILTINS:
        if sc.id not in SCENARIO_REGISTRY:
            SCENARIO_REGISTRY[sc.id] = sc


_register_builtins()
