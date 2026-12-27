"""Test the model on whole tasks: it calls the tools, the independent verifier decides.

The held-out questions of :mod:`zion_agent.training.evaluation` show whether single answers got
better. This shows whether the robot gets the job done, which can stay at zero while those improve.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..rng import derive_seed
from ..testing.attempt_recorder import AttemptRecorder
from .settings import GRPOConfig
from .tool_env import TARGETED, VARIED, ToolTaskEnvironment
from .varied import FIRST_TEST_SEED


class FilmedEnvironment(ToolTaskEnvironment):
    """The same environment with one recorded video per attempt. Set ``film`` to choose its folder."""

    film: Path | None = None
    recorder: AttemptRecorder | None = None

    def reset(self, **options: Any) -> dict[str, Any]:
        """Start the scene and, when ``film`` is set, the camera."""
        info = super().reset(**options)
        if self.film is not None:
            self.recorder = AttemptRecorder(self.app, self.task_id, 1, session=self.session, output_root=self.film)
        return info

    def verify(self) -> dict[str, Any]:
        """Check the result and write it at the end of the video."""
        result = super().verify()
        self.stop_filming(result["verification"])
        return result

    def stop_filming(self, verification: dict[str, Any] | None = None) -> None:
        """Finish the video, also after an attempt that broke off."""
        recorder, self.recorder = self.recorder, None
        if recorder is not None:
            recorder.stop(verification=verification)


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Success and the most common problems, over all attempts and per task."""

    def totals(some: list[dict[str, Any]]) -> dict[str, Any]:
        calls = sum(r["calls"] for r in some)
        errors = Counter({k: 0 for r in some for k in r["errors"]})
        for r in some:
            errors.update(r["errors"])
        return {
            "attempts": len(some),
            "successes": sum(r["success"] for r in some),
            "success_rate": round(sum(r["success"] for r in some) / len(some), 4) if some else 0.0,
            "touched_the_object": sum(r["contact"] for r in some),
            "calls": calls,
            "calls_ok": round(sum(r["calls_ok"] for r in some) / calls, 4) if calls else 0.0,
            "mean_turns": round(sum(r["turns"] for r in some) / len(some), 2) if some else 0.0,
            "mean_reward": round(sum(r["reward"] for r in some) / len(some), 4) if some else 0.0,
            "errors": dict(errors.most_common(8)),
            "stopped_too_early": sum(bool(r.get("stopped_too_early")) for r in some),
            "ended_by_turn_limit": sum(r.get("ended") == "turn_limit" for r in some),
            "first_mistakes": dict(Counter(r["first_mistake"]["category"] for r in some if r.get("first_mistake"))),
        }

    tasks = list(dict.fromkeys(r["task"] for r in rows))
    return {**totals(rows), "tasks": {t: totals([r for r in rows if r["task"] == t]) for t in tasks}}


def evaluate_tasks(
    env: Any,
    loaded: Any,
    config: GRPOConfig,
    out: Path,
    *,
    tasks: list[str],
    attempts: int = 2,
    film: bool = False,
    rollout: Callable[..., dict[str, Any]] | None = None,
    seeds: Callable[[str, int], int] | None = None,
    first_seed: int = FIRST_TEST_SEED,
) -> dict[str, Any]:
    """Let the model try every task ``attempts`` times and write ``results.json`` and the traces.

    The model always takes its likeliest answer. The start scenes depend only on the task and the
    attempt, so two models can be compared, and none of them is used by GRPO. Attempts that are
    already in ``out`` are not repeated, so an interrupted test continues. ``seeds`` chooses the
    start scene from task and attempt, for a benchmark that prescribes it. ``first_seed`` is that of the first
    attempt at a varied or targeted task; those below the seeds for tests are for finding mistakes to learn from.
    """
    from .stage_grpo import collect_grpo_rollout

    attempt_task = rollout or collect_grpo_rollout
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for attempt in range(attempts):
        for task in tasks:
            folder = out / task / f"try_{attempt + 1}"
            saved = folder / "attempt.json"
            if saved.is_file():
                rows.append(json.loads(saved.read_text(encoding="utf-8"))["row"])
                continue
            folder.mkdir(parents=True, exist_ok=True)
            env.film = folder if film else None
            if seeds:
                seed = seeds(task, attempt)
            elif task.startswith((VARIED, TARGETED)):
                seed = first_seed + attempt
            else:
                seed = derive_seed(int(config.seed), "task_eval", task, attempt)
            try:
                result = attempt_task(
                    env,
                    loaded,
                    task_id=task,
                    seed=seed,
                    language=config.languages[attempt % len(config.languages)],
                    max_turns=config.max_turns,
                    max_new_tokens=config.max_new_tokens,
                    max_prompt_tokens=config.max_prompt_tokens,
                    temperature=0.0,
                    enable_thinking=config.enable_thinking,
                    scene_options={
                        "randomize_objects": config.randomize_objects,
                        "randomization_m": config.randomization_m,
                    },
                )
            finally:
                env.stop_filming()
            trace = result["tool_trace"]
            errors = [str((t["error"] or {}).get("code") or "error") for t in trace if not t["ok"]]
            row = {
                "task": task,
                "attempt": attempt + 1,
                "seed": seed,
                "language": result["language"],
                "success": bool(result["verification_bundle"]["success"]),
                "outcome": result["verification_bundle"]["outcome"],
                "reason": str(result["verification"].get("reason") or ""),
                "contact": bool(env._contact_seen),
                "turns": len(result["segments"]),
                "calls": len(trace),
                "calls_ok": sum(bool(t["ok"]) for t in trace),
                "errors": dict(Counter(errors)),
                "reward": result["reward"],
                "robot_time_s": result["robot_time_s"],
            }
            answers = [s["completion_text"] for s in result["segments"]]
            answered = bool(answers) and "<tool_call>" not in answers[-1]
            row["ended"] = "answer" if answered else "turn_limit"
            row["stopped_too_early"] = answered and not row["success"]
            row["had_to_recover"] = row["calls_ok"] < row["calls"] or bool(
                getattr(env, "_case", None) and env._case.happened
            )
            if not row["success"] and hasattr(env, "diagnose"):
                row["first_mistake"] = env.diagnose(trace, answered)
            saved.write_text(
                json.dumps({"row": row, "answers": answers, "trace": trace}, indent=1, default=str), encoding="utf-8"
            )
            print(json.dumps(row, ensure_ascii=False), flush=True)
            rows.append(row)
            (out / "results.json").write_text(
                json.dumps({"summary": summarize(rows), "rows": rows}, indent=1), encoding="utf-8"
            )
    summary = summarize(rows)
    (out / "results.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1), encoding="utf-8")
    return summary
