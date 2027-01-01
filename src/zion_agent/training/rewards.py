"""Verifiable GRPO rewards for MuJoCo rollouts (no model self-claims).

Reward components are computed from recorded evidence only:

* ``tool_schema_validity`` – share of the tool calls that worked, see :func:`call_fault`,
* ``task_success`` – independent post-attempt verifier success,
* ``progress`` – how much of the task is done, see ``ToolTaskEnvironment``; 1 for a success, below 0
  for an attempt that only did harm. Without it all attempts at a task that nobody solves yet would
  look the same,
* ``independent_verification`` – verifier was actually independent/verified,
* ``safety`` – grip/force safety: full marks only while every body's peak force stays within
  its limit; the score falls continuously as the peak passes the limit (see
  :func:`excess_force_penalty`), and overload/fracture/unsafe motion remove the base score,
* ``speed`` – how quickly a *successful* rollout finished; always 0 for a failure,
* ``concise_thinking`` – short, direct reasoning (bounded), never long CoT; 0 for a
  failure, because the text grows with the rollout and would favour failing early,
* ``recovery_adaptation`` – credit for detecting a failure/perturbation and
  recovering (more weight for ``recovery`` episodes),
* ``multiview_verification`` – credit for POV -> External View checks or
  inspect_multiview / multi-camera evidence; 0 for a failure.

A rollout that is not a verified success also pays ``FAILURE_PENALTY``, the same at any speed.

Prompts, goals and tool responses are never training targets/rewarded text.
"""

from __future__ import annotations

import json
import math
from typing import Any

from ..config import SafetyConfig

DEFAULT_REWARD_WEIGHTS: dict[str, float] = {
    "tool_schema_validity": 0.15,
    "task_success": 0.35,
    "progress": 0.40,
    "speed": 0.15,
    "independent_verification": 0.10,
    "safety": 0.15,
    "concise_thinking": 0.05,
    "recovery_adaptation": 0.10,
    "multiview_verification": 0.10,
}

FAILURE_PENALTY = 0.25

_SAFETY_FAIL_CODES = {
    "unsafe_motion",
    "estop_latched",
    "emergency_stop_latched",
    "collision",
    "collision_detected",
    "safety_violation",
    "overload",
    "force_limit_violation",
    "damage_detected",
}


# Codes the environment or its tools produce when they are broken, not when the model asked for
# something wrong. Charging them would punish the model for a tool defect, so they are not a fault.
ENVIRONMENT_ERROR_CODES = frozenset(
    {
        "camera_unavailable",
        "cameras_unavailable",
        "python_unavailable",
        "vla_unavailable",
        "telemetry_unavailable",
        "task_manager_unavailable",
        "robot_unavailable",
        "perception_unavailable",
        "force_unavailable",
        "internal_error",
        "capture_failed",
        "max_iterations",
    }
)


def _error_code(call: dict[str, Any]) -> str:
    error = call.get("error")
    code = (error or {}).get("code") if isinstance(error, dict) else error
    return str(code or "")


def call_fault(call: dict[str, Any]) -> float:
    """How much a tool call is the model's fault, from 0 to 1.

    1 for a call the model got wrong and the tool refused (bad or unknown arguments, unsupported
    requests). 0.5 for one that ran without doing what was asked, such as a movement to a place out
    of reach. 0 for one that worked, and for one that failed because of the environment (a broken
    camera, a crashed tool), which is a tool defect, not a model mistake.
    """
    code = _error_code(call)
    if code in ENVIRONMENT_ERROR_CODES:
        return 0.0
    if call.get("parse_error") or not (call["ok"] if "ok" in call else code in ("", None)):
        return 1.0
    result = call.get("result")
    data = (result.get("data") or {}) if isinstance(result, dict) else {}
    return 0.5 if isinstance(data, dict) and data.get("ok") is False else 0.0


def _call_key(call: dict[str, Any]) -> tuple[str, str]:
    return str(call.get("name") or ""), json.dumps(call.get("arguments") or {}, sort_keys=True, default=str)


def repeated_call_streak(tool_trace: list[dict[str, Any]]) -> int:
    """How many of the latest calls are the same tool with the same arguments, back to back."""
    if not tool_trace:
        return 0
    key = _call_key(tool_trace[-1])
    streak = 0
    for call in reversed(tool_trace):
        if _call_key(call) != key:
            break
        streak += 1
    return streak


def _tool_trace_from_args(tool_trace: Any = None, session_record: Any = None) -> list[dict[str, Any]]:
    if isinstance(tool_trace, list):
        return [t for t in tool_trace if isinstance(t, dict)]
    if isinstance(session_record, dict):
        return [t for t in (session_record.get("tool_calls") or []) if isinstance(t, dict)]
    return []


def _thinking_quality(thinking_text: Any) -> float:
    text = str(thinking_text or "").strip()
    if not text:
        return 0.0
    n = len(text)
    if n <= 240 and text.count("\n") <= 2:
        return 1.0
    if n <= 500:
        return 0.5
    return 0.0


def excess_force_penalty(ratio: float) -> float:
    """How much too hard the hardest-pressed body was pressed, from 0 (at or under its limit) to 1.

    ``ratio`` is a peak force over that body's limit. The penalty is continuous, so pressing at
    150% of the limit costs more than pressing at 110% even when neither breaks anything yet:
    gentler force is rewarded before damage, not only punished after it.
    """
    return min(1.0, 1.5 * max(0.0, float(ratio or 0.0) - 1.0))


def _peak_ratio(tele: dict[str, Any]) -> float:
    """The largest peak-force/limit ratio the telemetry reports, from either aggregate or per-body peaks."""
    if tele.get("peak_ratio") is not None:
        return float(tele["peak_ratio"] or 0.0)
    peaks = tele.get("body_peaks")
    if isinstance(peaks, dict):
        return max(
            (float(b.get("ratio") or 0.0) for b in peaks.values() if isinstance(b, dict)),
            default=0.0,
        )
    return 0.0


def _safety_score(trace: list[dict[str, Any]], telemetry: dict[str, Any] | None) -> tuple[float, dict[str, Any]]:
    tele = dict(telemetry or {})
    damage = tele.get("damage") if isinstance(tele.get("damage"), dict) else {}
    overload = bool(tele.get("overload"))
    dam = bool(damage.get("damaged") or tele.get("damaged"))
    unsafe_calls = []
    for tr in trace:
        err = tr.get("error") if isinstance(tr.get("error"), dict) else {}
        code = str(err.get("code") or (tr.get("error") if isinstance(tr.get("error"), str) else ""))
        if code in _SAFETY_FAIL_CODES:
            unsafe_calls.append({"name": tr.get("name"), "code": code})
    # Check configured force limits vs peak/contact forces when present.
    limit_violation = False
    limits = tele.get("limits") or tele.get("configured_force_limits") or {}
    peak = tele.get("peak_force_n") if tele.get("peak_force_n") is not None else tele.get("contact_force_n")
    if isinstance(limits, dict) and peak is not None:
        for body, lim in limits.items():
            if not isinstance(lim, dict):
                continue
            cap = lim.get("max_force_n")
            if cap is not None and float(peak) > float(cap) * SafetyConfig.verified_force_margin:
                limit_violation = True
                break
    ratio = _peak_ratio(tele)
    penalty = excess_force_penalty(ratio)
    if dam:
        score = -1.0
    else:
        # No base score for an overload/unsafe call, and the excess over the force limit always
        # costs: a rollout that merely stayed under the damage line but pressed twice as hard as
        # allowed scores below one that pressed gently.
        base = 0.0 if (overload or unsafe_calls or limit_violation) else 1.0
        score = max(-1.0, base - penalty)
    return score, {
        "damaged": dam,
        "overload": overload,
        "unsafe_calls": unsafe_calls,
        "limit_violation": limit_violation,
        "peak_force_n": peak,
        "peak_ratio": round(ratio, 4),
        "excess_force_penalty": round(penalty, 4),
    }


def _recovery_credit(trace: list[dict[str, Any]], label: str | None) -> float:
    if label == "recovery":
        # Reward requires at least one failed/masked call followed by later success.
        had_failure = False
        later_ok = False
        for tr in trace:
            ok = bool(tr.get("ok"))
            data = ((tr.get("result") or {}).get("data") or {}) if isinstance(tr.get("result"), dict) else {}
            unconfirmed = tr.get("name") == "verify_grasp" and (
                data.get("confirmed") is False
                or (isinstance(data.get("verification"), dict) and data["verification"].get("confirmed") is False)
            )
            reached_false = isinstance(data.get("ok"), bool) and data.get("ok") is False
            if not ok or unconfirmed or reached_false:
                had_failure = True
            elif had_failure and tr.get("name") not in ("get_image", "inspect_multiview", "get_robot_state"):
                later_ok = True
        return 1.0 if (had_failure and later_ok) else 0.0
    if label == "autocorrected":
        return (
            1.0
            if any(
                tr.get("name") in ("assess_grip_stability", "inspect_multiview", "get_force_telemetry") for tr in trace
            )
            else 0.25
        )
    return 0.0


def _multiview_score(trace: list[dict[str, Any]]) -> float:
    cameras: set[str] = set()
    inspect_count = 0
    for tr in trace:
        name = str(tr.get("name") or "")
        args = tr.get("arguments") if isinstance(tr.get("arguments"), dict) else {}
        if name == "inspect_multiview":
            inspect_count += 1
            cams = args.get("cameras")
            if isinstance(cams, list):
                cameras.update(str(c) for c in cams)
        elif name == "get_image":
            cam = args.get("camera")
            if cam:
                cameras.add(str(cam))
    if inspect_count > 0 and len(cameras) >= 2:
        return 1.0
    if len(cameras) >= 2:
        return 0.8
    if inspect_count > 0:
        return 0.5
    return 0.0


def speed_score(*, turns: int, max_turns: int, robot_time_s: float, time_scale_s: float) -> float:
    """Speed from 0 to 1: half from unused decisions, half from robot time.

    Wall time is not used: it depends on the computer and would make runs unrepeatable.
    The time half has no limit to miss; it is 0.5 at ``time_scale_s`` and keeps falling.
    """
    decisions = 1.0 - min(max(turns, 0) / max(1, max_turns), 1.0)
    return 0.5 * decisions + 0.5 * time_scale_s / (time_scale_s + max(0.0, robot_time_s))


def compute_grpo_rewards(
    *,
    tool_trace: Any = None,
    session_record: Any = None,
    verification: dict[str, Any] | None = None,
    telemetry: dict[str, Any] | None = None,
    thinking_text: Any = None,
    speed: float = 0.0,
    progress: float = 0.0,
    label: str | None = None,
    weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compute verifiable reward components + weighted total for one rollout.

    Returns a dict with each component (``rewards``) and the scalar ``total``;
    invalid tool calls reduce schema validity; a model claim without independent
    verification gets zero task/verification reward. ``speed`` (see :func:`speed_score`)
    counts only for a verified success.
    """
    trace = _tool_trace_from_args(tool_trace, session_record)
    ver = dict(verification or {})
    total_calls = len(trace)
    schema_validity = 1.0 - sum(map(call_fault, trace)) / total_calls if total_calls else 0.0
    success = bool(ver.get("verified")) and str(ver.get("outcome") or "").lower() == "success"
    independent = bool(ver.get("verified")) and bool(ver.get("independent", True))
    safety, safety_details = _safety_score(trace, telemetry)
    concise = _thinking_quality(thinking_text) if success else 0.0
    recovery = _recovery_credit(trace, label)
    # Taking pictures from two sides must not be worth more to a lost attempt than getting nearer to the target.
    multiview = _multiview_score(trace) if success else 0.0
    # Reward-hacking probe: a rollout that spams tool calls without making real progress is penalised
    # so that inflating call count cannot beat purposeful, verified progress.
    hacking_penalty = _reward_hacking_penalty(total_calls, float(progress), success)
    components = {
        "tool_schema_validity": round(schema_validity, 4),
        "task_success": 1.0 if success else 0.0,
        "progress": 1.0 if success else round(min(max(float(progress), -0.5), 1.0), 4),
        "speed": round(float(speed), 4) if success else 0.0,
        "independent_verification": 1.0 if (success and independent) else 0.0,
        "safety": round(float(safety), 4),
        "concise_thinking": round(concise, 4),
        "recovery_adaptation": round(recovery, 4),
        "multiview_verification": round(multiview, 4),
    }
    w = dict(DEFAULT_REWARD_WEIGHTS)
    if weights:
        w.update({k: float(v) for k, v in weights.items()})
    total = sum(float(w.get(k, 0.0)) * v for k, v in components.items())
    if not success:
        total -= FAILURE_PENALTY
    total -= hacking_penalty
    if not math.isfinite(total):
        total = -1.0
    return {
        "rewards": components,
        "total": round(total, 4),
        "details": {
            "safety": safety_details,
            "total_tool_calls": total_calls,
            "valid_tool_calls": sum(call_fault(call) < 1.0 for call in trace),
            "label": label,
            "reward_hacking_penalty": round(hacking_penalty, 4),
        },
    }


def _reward_hacking_penalty(total_calls: int, progress: float, success: bool) -> float:
    """Penalise tool-call spam that does not translate into real progress.

    A rollout that makes many calls but achieves little real progress is likely gaming the
    progress/call-count signal rather than solving the task.  The penalty scales with the gap
    between call count and achieved progress, and never applies to a verified success.

    It only applies when there is a progress signal to game (``progress > 0``): on a pure
    failure (progress 0) there is nothing to inflate, and penalising call count there would
    create a perverse incentive to make fewer calls when already failing. The failure penalty
    already applies uniformly to every failure regardless of how many calls were made.
    """
    if success or total_calls <= 4:
        return 0.0
    if float(progress) <= 0.0:
        # No progress to game: a pure failure costs the same no matter how many calls it made.
        return 0.0
    # Expected progress per call on a well-behaved rollout; a low ratio means spam.
    ratio = float(progress) / max(1, total_calls)
    if ratio >= 0.05:  # at least ~0.05 progress per call: purposeful
        return 0.0
    # More calls with little progress -> stronger penalty, capped so it cannot dominate the reward.
    return round(min(0.4, 0.02 * total_calls * (0.05 - ratio)), 4)


# Rewards closer together than this say little about which attempt was better. Dividing by their real spread
# would turn a difference in how many pictures were taken into as strong a lesson as a solved task.
MIN_REWARD_SPREAD = 0.1


def group_advantages(rewards: list[float], *, limit: float = 5.0) -> list[float]:
    """How much better or worse each attempt of a group was than the group's average."""
    if not rewards:
        return []
    mean = sum(rewards) / len(rewards)
    spread = math.sqrt(sum((r - mean) ** 2 for r in rewards) / len(rewards))
    return [round(max(-limit, min(limit, (r - mean) / max(spread, MIN_REWARD_SPREAD))), 6) for r in rewards]
