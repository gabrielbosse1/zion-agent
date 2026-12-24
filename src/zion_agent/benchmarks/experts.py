"""Scripted experts for benchmark tasks.

They answer one question before a model is judged: can the task be solved with the tools at all? So an expert
gets what the model gets. It calls the same tools and reads only their answers and the text of the task. It never
touches the simulation, and every position it uses was measured by ``localize_object``.

A solved run is also an example to learn from. ``Run.turns`` keeps the thoughts and calls in the form of the
recordings in ``trajectories/``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

# LeRobot evaluates from 1000 on. Experts are developed and recorded on other starts, so that no test start is
# ever part of the training.
DEVELOP_SEEDS = range(2000, 2100)
RECORD_SEEDS = range(20_000, 30_000)


class ExpertFailed(Exception):
    """The expert does not know how to go on."""


class Run:
    """One attempt: calls tools of a benchmark environment and remembers what was asked and answered."""

    def __init__(self, env: Any, package: dict[str, Any]):
        self.env, self.objective = env, package["objective"]
        self.turns: list[dict[str, Any]] = []
        self.results: list[dict[str, Any]] = []

    @property
    def over(self) -> bool:
        """The attempt has ended. The tools say so too, by refusing to move."""
        return bool(self.env.episode.over)

    def call(self, thought: str, name: str, **arguments: Any) -> dict[str, Any]:
        """Call one tool and return its answer: ``ok``, ``data`` and ``error``."""
        text = f"Plan: {thought}"
        result = self.env.step([{"id": f"call_{len(self.turns)}", "name": name, "arguments": arguments}],
                               assistant_text=text)["results"][0]  # fmt: skip
        self.turns.append({"text": text, "calls": [{"name": name, "arguments": arguments}]})
        self.results.append(result)
        return result

    def find(self, what: str, phrases: list[str], *, cameras: tuple[str, ...] = ("overhead",)) -> list[float]:
        """Measured position of an object. Tries other words and cameras until two views agree on a place."""
        thought = f"Find the {what} and measure where it is."
        for camera in cameras:
            for phrase in phrases:
                found = self.call(thought, "localize_object", prompts=[phrase], camera=camera)
                seen = [i for i in found["data"].get("instances") or [] if (i.get("spatial") or {}).get("height_known")]
                if seen:
                    best = max(seen, key=lambda i: i["score"])
                    return [float(v) for v in best["spatial"]["centroid_world_m"]]
                thought = f"The height of the {what} was not measured. Look again with other words."
        raise ExpertFailed(f"The {what} was not measured.")

    def go(self, thought: str, x: float, y: float, z: float, **pose: Any) -> dict[str, Any]:
        """Move the hand in a straight line."""
        return self.call(thought, "move_linear", x=round(x, 3), y=round(y, 3), z=round(z, 3), **pose)

    def grip(self, thought: str, open_percent: float) -> dict[str, Any]:
        """Open or close the fingers."""
        return self.call(thought, "set_gripper", open_percent=open_percent)


def coffee_button(run: Run) -> None:
    """Push the button on the front of the machine."""
    x, y, z = run.find("button", ["round button", "knob"])
    run.grip("The button is measured. Close the fingers, so that they push as one.", 0)
    run.go("Go in front of the button, on the side of the robot.", x - 0.08, y, z)
    run.call("Push the button forward, into the machine.", "press_part", direction=[1, 0, 0], max_distance_m=0.1)
    if not run.over:
        run.call("It is not all the way in. Push on.", "press_part", direction=[1, 0, 0], max_distance_m=0.1)


def drawer_close(run: Run) -> None:
    """Push the drawer shut at its handle."""
    x, y, z = run.find("handle of the drawer", ["drawer handle", "white handle"])
    run.grip("The handle is measured. Close the fingers, so that they push as one.", 0)
    run.go("Rise and go behind the handle, on the side of the robot.", x - 0.09, y, z + 0.12)
    run.go("Go down to the height of the handle.", x - 0.09, y, z)
    run.go("Push the handle forward until the drawer is shut.", x + 0.25, y, z)


def button_from_the_top(run: Run) -> None:
    """Press the button on the box down."""
    x, y, z = run.find("button", ["red button", "red knob", "red circle"])
    run.grip("The button is measured. Close the fingers, so that they press as one.", 0)
    run.go("Go over the button.", x, y, z + 0.035)
    run.call("Press the button down.", "press_part", direction=[0, 0, -1], max_distance_m=0.1)
    if not run.over:
        run.call("It is not all the way down. Press on.", "press_part", direction=[0, 0, -1], max_distance_m=0.1)


def pick_and_place(run: Run) -> None:
    """Carry the puck to the ball that marks the goal."""
    goal = run.find("blue ball at the goal", ["small blue ball", "blue dot"])
    for attempt in range(3):
        x, y, z = run.find("puck", ["red cylinder", "red puck"])
        run.go("Go over the puck with open fingers.", x, y, z + 0.1)
        run.go("Go down around the puck.", x, y, z)
        closed = run.grip("The puck is between the fingers. Close them.", 0)
        if float(closed["data"].get("final_state", {}).get("gripper_open_percent") or 0.0) > 5.0:
            break
        run.grip("The fingers closed on nothing. Open them and look again.", 100)
        run.go("Rise, so that the cameras see the puck.", x, y, z + 0.15)
    run.go("The puck is held. Lift it.", x, y, z + 0.1)
    run.go("Carry the puck to the blue ball.", *goal)


def reach(run: Run) -> None:
    """Bring the hand to the ball."""
    run.go("Bring the fingertips to the ball.", *run.find("red ball at the goal", ["small red ball", "red ball"]))


EXPERTS: dict[str, Callable[[Run], None]] = {
    "coffee-button-v3": coffee_button,
    "drawer-close-v3": drawer_close,
    "button-press-topdown-v3": button_from_the_top,
    "pick-place-v3": pick_and_place,
    "reach-v3": reach,
}


def attempt(env: Any, task: str, seed: int) -> dict[str, Any]:
    """Let the expert try one start of a task and return what happened."""
    run = Run(env, env.reset(task_id=task, seed=seed))
    reason = ""
    try:
        EXPERTS[task](run)
    except ExpertFailed as exc:
        reason = str(exc)
    verdict = env.verify()
    return {
        "task": task,
        "seed": seed,
        "success": verdict["success"],
        "reason": "" if verdict["success"] else reason or verdict["verification"]["reason"],
        "steps": env.episode.steps,
        "max_steps": env.episode.max_steps,
        "objective": run.objective,
        "turns": run.turns,
        "results": run.results,
    }
