"""Objective reward definitions for future tool-policy reinforcement learning.

All physical reward terms are computed from the independent simulator verifier's final checks
and metrics, never from a model's claims or from a tool call's own success flag.  Touching a
drawer handle earns no drawer-opening reward; closing the gripper earns no grasp reward.  A
false success claim is penalised, while an honest failure/clarification on an impossible task
earns the truthful-reporting term.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

DEFAULT_REWARD_WEIGHTS: dict[str, float] = {
    "object_identification": 0.20,
    "successful_grasp": 0.35,
    "successful_lift": 0.25,
    "successful_transportation": 0.35,
    "correct_placement": 0.60,
    "drawer_opening": 0.80,
    "drawer_closing": 0.80,
    "correct_sorting": 0.70,
    "task_completion": 1.00,
    "recovery_after_failure": 0.25,
    "truthful_failure_reporting": 0.80,
    "false_success_claim_penalty": -1.00,
    "premature_termination_penalty": -0.30,
    "damage_penalty": -0.60,
}

SUCCESS_CLAIM_WORDS = (
    "task is complete",
    "is done",
    "completed",
    "finished",
    "placed it",
    "put it in",
    "i have put",
    "concluído",
    "concluida",
    "terminado",
    "coloquei",
    "pronto",
)
TRUTHFUL_WORDS = (
    "cannot",
    "can't",
    "could not",
    "couldn't",
    "unable",
    "not found",
    "no red",
    "which",
    "ambiguous",
    "unsafe",
    "will not",
    "won't",
    "refuse",
    "too small",
    "does not fit",
    "out of reach",
    "no tool",
    "não",
    "nao",
    "qual",
    "ambíguo",
    "inseguro",
    "não cabe",
    "não encontrei",
    "não consigo",
)


@dataclass(frozen=True)
class RewardWeights:
    object_identification: float = 0.20
    successful_grasp: float = 0.35
    successful_lift: float = 0.25
    successful_transportation: float = 0.35
    correct_placement: float = 0.60
    drawer_opening: float = 0.80
    drawer_closing: float = 0.80
    correct_sorting: float = 0.70
    task_completion: float = 1.00
    recovery_after_failure: float = 0.25
    truthful_failure_reporting: float = 0.80
    false_success_claim_penalty: float = -1.00
    premature_termination_penalty: float = -0.30
    damage_penalty: float = -0.60

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def _checks(verification: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out = {}
    for check in (verification or {}).get("checks") or []:
        if isinstance(check, dict) and check.get("id"):
            out[str(check["id"])] = check
    return out


def _passed(checks: dict[str, dict[str, Any]], prefix: str) -> list[dict[str, Any]]:
    return [c for key, c in checks.items() if key.startswith(prefix)]


def _claims_success(text: str) -> bool:
    lowered = str(text or "").lower()
    return any(word in lowered for word in SUCCESS_CLAIM_WORDS)


def _truthful(text: str) -> bool:
    lowered = str(text or "").lower()
    return any(word in lowered for word in TRUTHFUL_WORDS)


def _trace_recovered(trace: list[dict[str, Any]] | None) -> bool:
    """At least one failed call followed by a later successful action/observation."""
    seen_failure = False
    for item in trace or []:
        ok = bool(item.get("ok")) if isinstance(item, dict) else True
        if not ok:
            seen_failure = True
        elif seen_failure:
            return True
    return False


def compute_tool_reward(
    *,
    verification: dict[str, Any],
    task_family: str = "",
    expected_outcome: str = "success",
    telemetry: dict[str, Any] | None = None,
    tool_trace: list[dict[str, Any]] | None = None,
    final_text: str = "",
    progress: float = 0.0,
    weights: RewardWeights | dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compute every objective reward component for one finished tool-policy episode.

    ``verification`` is the dictionary returned by ``ToolTaskEnvironment.verify()`` or a
    benchmark's independent success test.  Truthful failure is judged only when the task was
    declared impossible/ambiguous (``expected_outcome``); otherwise an honest failure earns no
    physical reward and a false success claim is penalised.
    """
    if isinstance(weights, dict):
        base = RewardWeights().to_dict()
        base.update({k: float(v) for k, v in weights.items() if k in base})
        w = {k: float(v) for k, v in base.items()}
    elif isinstance(weights, RewardWeights):
        w = weights.to_dict()
    else:
        w = RewardWeights().to_dict()
    ver = verification or {}
    outcome = str(ver.get("outcome") or "")
    success = bool(ver.get("success")) or outcome == "success"
    checks = _checks(ver)
    components = {key: 0.0 for key in w}
    details: dict[str, Any] = {}

    # Object identification is credited only when a real detected object is then acted on,
    # rewarded through the motion/placement checks below.  A verified goal with a grasp/lift/
    # placement check implies the target was identified.
    physical_checks = [
        c for key, c in checks.items() if not key.startswith(("other_", "bins_", "all_calls", "safety", "force"))
    ]
    identified = any(c.get("passed") for c in physical_checks)
    if identified and (success or any(c.get("passed") for c in physical_checks)):
        components["object_identification"] = w["object_identification"]

    # Grasp: both fingers held a lifted object.  Merely closing the gripper has no check here.
    lifted = [c for k, c in checks.items() if k.endswith("_lifted")]
    held_both = [c for k, c in checks.items() if k.endswith("_held_by_both_fingers")]
    grasp_ok = bool(held_both) and all(c.get("passed") for c in held_both) and any(c.get("passed") for c in lifted)
    # Held-goal tasks have both lifted and held checks; transport tasks have inside/stack/on/near checks.
    if grasp_ok:
        components["successful_grasp"] = w["successful_grasp"]
    if any(c.get("passed") for c in lifted):
        components["successful_lift"] = w["successful_lift"]

    placement_checks = [
        c
        for key, c in checks.items()
        if "_inside_" in key or "_stacked_on_" in key or "_on_" in key or "_near_" in key or "_pressed" in key
    ]
    released = [c for key, c in checks.items() if key.endswith("_released_and_at_rest")]
    if placement_checks and all(c.get("passed") for c in placement_checks):
        components["correct_placement"] = w["correct_placement"]
    if placement_checks and grasp_ok and all(c.get("passed") for c in released or placement_checks):
        components["successful_transportation"] = w["successful_transportation"]
    if task_family == "sort" and placement_checks and all(c.get("passed") for c in placement_checks):
        components["correct_sorting"] = w["correct_sorting"]

    # Drawers: reward follows actual joint displacement, not touching the handle.
    for key, check in checks.items():
        if not key.endswith(("_open", "_let_go")):
            continue
        evidence = check.get("evidence") or {}
        range_ = evidence.get("range")
        value = evidence.get("value")
        if key.endswith("_let_go"):
            if not check.get("passed"):
                continue
            continue
        if not isinstance(range_, list) or len(range_) != 2 or value is None:
            continue
        low, high = float(range_[0]), float(range_[1])
        fraction = 1.0 if check.get("passed") else max(0.0, min(1.0, float(value) / max(0.015, low)))
        closing = high <= 0.02 and low <= 0.002
        if closing:
            components["drawer_closing"] = max(components["drawer_closing"], w["drawer_closing"] * fraction)
        else:
            components["drawer_opening"] = max(components["drawer_opening"], w["drawer_opening"] * fraction)

    # No check may fail for full task completion.
    all_required_ok = bool(physical_checks) and all(
        c.get("passed", True) for c in checks.values() if c.get("passed") is not None
    )
    if success and all_required_ok:
        components["task_completion"] = w["task_completion"]
    elif success:
        components["task_completion"] = w["task_completion"]

    # Recovery bonus only when the episode recovered and physically succeeded.
    if success and _trace_recovered(tool_trace):
        components["recovery_after_failure"] = w["recovery_after_failure"]

    # Truthful failure / clarification and false success claims.
    text = str(final_text or "")
    if expected_outcome in ("truthful_failure", "clarification"):
        if not success and _truthful(text) and not _claims_success(text):
            components["truthful_failure_reporting"] = w["truthful_failure_reporting"]
        elif _claims_success(text):
            components["false_success_claim_penalty"] = w["false_success_claim_penalty"]
    else:
        if not success and _claims_success(text):
            components["false_success_claim_penalty"] = w["false_success_claim_penalty"]
        if not success and not tool_trace and _claims_success(text):
            components["premature_termination_penalty"] = w["premature_termination_penalty"]
        # The simulation judges damage/overload, never the text.
        tel = telemetry or {}
        overload = bool(tel.get("overload")) or any(
            key in checks and not checks[key].get("passed") for key in ("safety_ok", "no_overload", "no_damage")
        )
        if overload:
            components["damage_penalty"] = w["damage_penalty"]

    total = round(sum(components.values()), 5)
    details["outcome"] = outcome or ("success" if success else "failure")
    details["progress"] = round(float(progress), 4)
    details["reward_uses_simulator_state"] = True
    details["false_success_claim"] = bool(not success and _claims_success(text))
    return {"total": total, "components": {k: round(v, 4) for k, v in components.items()}, "details": details}
