"""Many short examples of the same skills in changed scenes, made by a scripted expert.

The recordings in ``trajectories/`` show one scene each, so a policy could learn their coordinates by heart.
Here every seed gives another scene: other places, colours, layouts, starting poses, wordings and languages. The
expert reads only what the model reads, the compact tool results, so each coordinate it sends comes from an
answer that stands in the same conversation. Nothing is stored in Git but this code: a case is its skill and its
seed, and SAM 3.1 answers while the row is made.

Seeds from :data:`FIRST_TEST_SEED` up are for tests and refuse to become training rows.
"""

from __future__ import annotations

import copy
import json
import math
import shutil
import tempfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..perception.base import SegmentationProvider
from ..rng import generator
from ..sim.bench_layouts import LAYOUTS, placements
from . import trajectories as store
from .dataset_v2 import AttemptResult, TaskRunner, _body_pose, canonical_signature, image_hashes, verify_attempt
from .exporter_v2 import DatasetV2Error, export_dataset_v2
from .goals_v2 import TASK_VERIFIERS
from .reconstruct import PART_SCHEMA, grounding
from .recording import task_runner
from .sft_formatting import compact_tool_result
from .tasks_v2 import TASKS_V2
from .variation import SceneVariation, VariationSettings, draw, set_cameras

FIRST_TEST_SEED = 10_000
CAMERA = "overhead"
# The tips point down and forward. The first one fits nearly everywhere on the table.
PITCHES = (135.0, 150.0, 120.0)
CLEARANCE_M = 0.107  # the hand's height over a bin floor or a frame when it lets go of a held object
VARIATION = VariationSettings(start_noise_deg=8.0, camera_shift_m=0.02, camera_turn_deg=2.0)

COLOURS = {
    "red": (0.86, 0.07, 0.05),
    "blue": (0.03, 0.4, 0.9),
    "yellow": (0.98, 0.7, 0.04),
    "green": (0.1, 0.55, 0.2),
    "purple": (0.45, 0.15, 0.7),
}
# Body in the simulation: its name for SAM, what it looks like from above if that name finds nothing, and in Portuguese.
SHAPES = {
    "red_cube": ("cube", "square", "cubo"),
    "blue_block": ("block", "rectangle", "bloco"),
    "yellow_cylinder": ("cylinder", "circle", "cilindro"),
}
ZONES = ("red_zone", "blue_zone", "yellow_zone")
PT_MALE = {"red": "vermelho", "blue": "azul", "yellow": "amarelo", "green": "verde", "purple": "roxo"}
PT_FEMALE = {**PT_MALE, "red": "vermelha", "yellow": "amarela", "purple": "roxa"}


class CaseError(Exception):
    """This seed gave no verified example. Another one will."""


@dataclass
class Case:
    """One seed of one skill, after its scene is set up."""

    skill: str
    seed: int
    language: str
    rng: np.random.Generator
    objective: str = ""
    names: dict[str, tuple[str, str]] = field(default_factory=dict)  # body or zone: (phrase, plainer phrase)
    target: str = ""
    place: str = ""
    amount: float = 0.0


def seeds_of(seed: int) -> dict[str, int]:
    """The seeds in the form that the recordings use."""
    return {
        "scene_seed": seed,
        "random_seed": seed,
        "numpy_seed": seed,
        "exploration_seed": seed,
        "task_variant_seed": seed,
    }


# -- scenes ------------------------------------------------------------------ #


class Stage:
    """Changes one loaded scene from case to case, and takes every change back first."""

    def __init__(self, runner: TaskRunner):
        self.runner, self.engine = runner, runner.app.engine
        if self.engine is None:
            raise RuntimeError(
                f"simulation did not start: {getattr(runner.app, 'robot_error', None) or 'no engine/robot system'}"
            )
        self.variation = SceneVariation(self.engine)
        self.case: Case | None = None
        model = self.engine.model
        self._kept = {k: getattr(model, k).copy() for k in ("body_pos", "geom_pos", "geom_matid", "mat_rgba")}

    def reset(self, seed: int) -> None:
        """The scene as its file has it, with everything at rest."""
        for name, values in self._kept.items():
            getattr(self.engine.model, name)[:] = values
        self.variation.restore()
        self.runner.reset_and_seed(seeds_of(seed))

    def paint(self, geoms: list[int], colour: str) -> None:
        """Give geoms, which share a material with nothing else, another colour."""
        for material in {int(self.engine.model.geom_matid[g]) for g in geoms}:
            self.engine.model.mat_rgba[material, :3] = COLOURS[colour]

    def geoms(self, body: str) -> list[int]:
        """The geoms of a body."""
        model = self.engine.model
        return [g for g in range(model.ngeom) if model.geom_bodyid[g] == model.body(body).id]

    def zone(self, name: str) -> list[int]:
        """The strips that frame a zone."""
        model = self.engine.model
        return [g for g in range(model.ngeom) if model.geom(g).name.startswith(name)]

    def put(self, body: str, xy: np.ndarray, turn: float) -> None:
        """Lay a loose object somewhere else on the table."""
        model, data = self.engine.model, self.engine.data
        at = int(model.jnt_qposadr[model.body_jntadr[model.body(body).id]])
        data.qpos[at : at + 2] = xy
        data.qpos[at + 3 : at + 7] = [math.cos(turn / 2), 0.0, 0.0, math.sin(turn / 2)]

    def finish(self, seed: int) -> None:
        """Move the arm and the cameras a little, and wait until nothing moves."""
        import mujoco

        mujoco.mj_forward(self.engine.model, self.engine.data)
        cameras = [c["camera_id"] for c in self.runner.app.cameras.list_cameras()]
        change = draw(seed, cameras, VARIATION)
        self.variation.move_arms(change)
        self.engine.settle(0.4)
        set_cameras(self.runner.app, change)


def _spread(rng: np.random.Generator, areas: list[tuple[float, float, float, float, float]]) -> list[np.ndarray]:
    """A place in each area (x from, x to, y from, y to, radius), so that no two touch."""
    for _ in range(500):
        spots = [np.array([rng.uniform(a, b), rng.uniform(c, d)]) for a, b, c, d, _ in areas]
        apart = all(
            np.linalg.norm(p - q) >= areas[i][4] + areas[j][4]
            for i, p in enumerate(spots)
            for j, q in enumerate(spots)
            if i < j
        )
        if apart:
            return spots
    raise CaseError("the objects do not fit")


_LOOSE = (0.24, 0.42, -0.25, 0.25, 0.05)


def _dress_objects(stage: Stage, case: Case, colours: list[str]) -> None:
    for body, colour in zip(SHAPES, colours, strict=True):
        stage.paint(stage.geoms(body), colour)
        noun, plain, _ = SHAPES[body]
        case.names[body] = (f"{colour} {noun}", f"{colour} {plain}")


def _loose_scene(stage: Stage, case: Case) -> None:
    """Three objects and a bin."""
    rng = case.rng
    colours = [str(c) for c in rng.permutation(list(COLOURS))]
    _dress_objects(stage, case, colours[:3])
    stage.paint(stage.geoms("bin"), colours[3])
    case.names["bin"] = (f"{colours[3]} box", f"{colours[3]} tray")
    side = 1 if rng.random() < 0.5 else -1
    y = sorted((side * 0.14, side * 0.22))
    spots = _spread(rng, [(0.42, 0.49, y[0], y[1], 0.12), _LOOSE, _LOOSE, _LOOSE])
    model = stage.engine.model
    model.body_pos[model.body("bin").id][:2] = spots[0]
    for body, spot in zip(SHAPES, spots[1:], strict=True):
        stage.put(body, spot, rng.uniform(-math.pi / 4, math.pi / 4))
    case.target, case.place = str(rng.choice(list(SHAPES))), "bin"


def _zone_scene(stage: Stage, case: Case) -> None:
    """Three objects and three frames, each frame in the colour of one object."""
    rng = case.rng
    colours = [str(c) for c in rng.permutation(list(COLOURS))][:3]
    _dress_objects(stage, case, colours)
    areas = [(0.44, 0.50, y - 0.02, y + 0.02, 0.055) for y in rng.permutation([-0.16, 0.0, 0.16])]
    spots = _spread(rng, [*areas, *[(0.22, 0.36, -0.25, 0.25, 0.05)] * 3])
    model = stage.engine.model
    for zone, colour, spot in zip(ZONES, colours, spots[:3], strict=True):
        strips = stage.zone(zone)
        middle = model.geom_pos[strips, :2].mean(axis=0)
        model.geom_pos[strips, :2] += spot - middle
        stage.paint(strips, colour)
        case.names[zone] = (f"{colour} square frame", f"{colour} square")
    for body, spot in zip(SHAPES, spots[3:], strict=True):
        stage.put(body, spot, rng.uniform(-math.pi / 4, math.pi / 4))
    case.target, case.place = str(rng.choice(list(SHAPES))), str(rng.choice(ZONES))


def _bench_scene(stage: Stage, case: Case) -> None:
    """The five fixtures in an order and at distances that no numbered layout has."""
    model = stage.engine.model
    for body, xy in placements(max(LAYOUTS) + 1000 + case.seed).items():
        model.body_pos[model.body(body).id][:2] = xy


def _table_button_scene(stage: Stage, case: Case) -> None:
    model = stage.engine.model
    model.body_pos[model.body("fixture_01").id][:2] += case.rng.uniform(-0.05, 0.05, 2)


# -- the expert -------------------------------------------------------------- #


class Expert:
    """Acts through a normal session and reads only what the model reads."""

    def __init__(self, runner: TaskRunner, case: Case, session: Any):
        self.runner, self.case, self.session = runner, case, session
        self.mistakes: list[str] = []
        self.contact = False
        self.camera = str(runner.task.get("cameras", [CAMERA])[0])

    def call(self, name: str, arguments: dict[str, Any], plan: str, *, may_fail: bool = False) -> dict[str, Any]:
        """One tool call and its compact answer. ``may_fail`` returns a failed one as a mistake to recover from."""
        self.runner._turn(self.session, [(name, arguments)], f"Plan: {plan}")
        message = self.session.to_dict(include_image_data=False)["messages"]
        message = [m for m in message if m.get("role") == "tool"][-1]
        answer = json.loads(compact_tool_result(message["content"]))
        self.contact |= bool(self.runner._contact_with_target().get("contact"))
        data = answer.get("data") or {}
        wrong = [k for k in ("reached", "converged", "held", "ok") if data.get(k) is False]
        if not answer.get("ok") or wrong or (name == "localize_object" and not data.get("instances")):
            self.mistakes.append(str(message["tool_call_id"]))
            if not may_fail:
                raise CaseError(f"{name} failed: {json.dumps(answer)[:300]}")
            data = {**data, "failed": True}
        return data

    def find(self, *things: str) -> dict[str, dict[str, Any]]:
        """Look for things from above. What is not found is searched once more under a plainer name."""
        names, found = self.case.names, {}
        looks = [(self.camera, 0), (self.camera, 1)]
        if self.case.rng.random() < 0.15:
            looks.insert(0, ("wrist", 0))  # mostly it does not see the table from where the arm starts
        plan = f"Find the {' and the '.join(names[t][0] for t in things)}."
        for camera, version in looks:
            missing = [t for t in things if t not in found]
            words = [names[t][version] for t in missing]
            last = (camera, version) == looks[-1]
            data = self.call("localize_object", {"camera": camera, "prompts": words}, plan, may_fail=not last)
            for thing, word in zip(missing, words, strict=True):
                seen = [i for i in data.get("instances") or [] if i.get("label") == word]
                seen = [i for i in seen if (i.get("spatial") or {}).get("centroid_world_m")]
                if seen:
                    found[thing] = max(seen, key=lambda i: i["score"])
            if len(found) == len(things):
                return found
            lost = " and the ".join(names[t][0] for t in things if t not in found)
            if camera == "wrist":
                plan = f"The wrist camera does not see the {lost} from here. Look from above."
            else:
                plan = f"The {lost} was not found. Name the shape as it looks from above."
        raise CaseError(f"not found: {lost}")

    def go(self, x: float, y: float, z: float, plan: str, *, yaw: float = 0.0) -> None:
        """Move the tool point there, with another tilt if the arm cannot reach it with the usual one."""
        for number, pitch in enumerate(PITCHES):
            pose = {"x": round(x, 4), "y": round(y, 4), "z": round(z, 4)}
            pose.update(approach_pitch_deg=pitch, approach_yaw_deg=yaw)
            last = number == len(PITCHES) - 1
            if not self.call("move_to_pose", pose, plan, may_fail=not last).get("failed"):
                return
            plan = "The arm cannot reach that pose. Try another tilt at the same place."

    def grip(self, thing: str) -> None:
        """Pick an object up by sight, and try once more if it was not held."""
        phrase = self.case.names[thing][0]
        plan = f"Pick up the {phrase}."
        for attempt in (0, 1):
            data = self.call("grip_by_sight", {"object_prompt": phrase}, plan, may_fail=attempt == 0)
            if data.get("held"):
                return
            plan = f"The {phrase} is not held. Pick it up again."
        raise CaseError("not held")

    def drop_over(self, spot: dict[str, Any], held: str, place: str) -> None:
        """Carry the held object over a place that was measured before, and let go."""
        x, y, z = spot["spatial"]["centroid_world_m"]
        self.go(x, y, z + CLEARANCE_M, f"The {held} is held. Move it over the {place}.")
        self.call("set_gripper", {"open_percent": 100.0}, f"Open the gripper to let go of the {held}.")

    def step_back(self) -> None:
        """Free the view of the camera above on what was just put down."""
        self.call("move_relative", {"dx": -0.12, "dy": 0.0, "dz": 0.08}, "Move up and back, out of the camera's view.")

    def check_at(self, thing: str, spot: dict[str, Any], place: str) -> None:
        """Look again, and compare the object's new place with the place it had to go to."""
        phrase = self.case.names[thing][0]
        self.step_back()
        data = self.call(
            "localize_object",
            {"camera": self.camera, "prompts": [phrase]},
            f"Check that the {phrase} is at the {place}.",
        )
        now = max(data["instances"], key=lambda i: i["score"])["spatial"].get("centroid_world_m")
        if not now or math.dist(now[:2], spot["spatial"]["centroid_world_m"][:2]) > 0.08:
            raise CaseError("the check does not show the object at its place")


def _reach(x: Expert) -> str:
    phrase = x.case.names[x.case.target][0]
    seen = x.find(x.case.target)[x.case.target]["spatial"]["centroid_world_m"]
    x.go(seen[0], seen[1], seen[2] + x.case.amount, f"Move to {round(x.case.amount * 100)} cm above the {phrase}.")
    x.call("get_tcp_pose", {}, "Check where the gripper stands.")
    return f"The gripper is {round(x.case.amount * 100)} cm above the {phrase}."


def _go_to(x: Expert) -> str:
    phrase = x.case.names[x.case.target][0]
    seen = x.find(x.case.target)[x.case.target]["spatial"]["centroid_world_m"]
    x.call("set_gripper", {"open_percent": 100.0}, f"Open the gripper so that the {phrase} fits between the fingers.")
    x.go(seen[0], seen[1], seen[2] + 0.08, f"Move above the {phrase}.")
    down = {"x": round(seen[0], 4), "y": round(seen[1], 4), "z": round(seen[2], 4)}
    x.call("move_linear", down, f"Go down to the place where the {phrase} was measured.")
    x.call("get_tcp_pose", {}, f"Compare the gripper's position with that of the {phrase}.")
    return f"The gripper is at the {phrase}."


def _lift(x: Expert) -> str:
    phrase = x.case.names[x.case.target][0]
    x.find(x.case.target)
    x.grip(x.case.target)
    x.call("move_relative", {"dx": 0.0, "dy": 0.0, "dz": 0.05}, f"Lift the {phrase} higher.")
    x.call("get_force_telemetry", {}, f"Check that the fingers still hold the {phrase}.")
    return f"The {phrase} is picked up and held."


def _place(x: Expert) -> str:
    target, place = x.case.target, x.case.place
    phrase, where = x.case.names[target][0], x.case.names[place][0]
    spot = x.find(target, place)[place]
    x.grip(target)
    x.drop_over(spot, phrase, where)
    x.check_at(target, spot, where)
    return f"The {phrase} is {'in' if place == 'bin' else 'on'} the {where}."


def _sort(x: Expert) -> str:
    spots = x.find(*ZONES)
    for zone, body in zip(ZONES, SHAPES, strict=True):
        x.grip(body)
        x.drop_over(spots[zone], x.case.names[body][0], x.case.names[zone][0])
    phrases = [x.case.names[b][0] for b in SHAPES]
    x.step_back()
    x.call("localize_object", {"camera": x.camera, "prompts": phrases}, "Check where the three objects lie.")
    return "Each object is in the frame of its colour."


def _approach(x: Expert, thing: str, depth: float, *, open_percent: float) -> tuple[list[float], dict[str, Any]]:
    seen = x.find(thing)[thing]
    at = seen["spatial"]["centroid_world_m"]
    x.call("set_gripper", {"open_percent": open_percent}, "Set the fingers before going down.")
    x.go(at[0], at[1], at[2] + 0.07, f"Move above the {x.case.names[thing][0]}.")
    down = {"x": round(at[0], 4), "y": round(at[1], 4), "z": round(at[2] + depth, 4), "keep_orientation": True}
    x.call("move_linear", down, "Go straight down to it.")
    return at, seen


def _leave(x: Expert, up: float = 0.06) -> None:
    x.call("set_gripper", {"open_percent": 40.0}, "Open the fingers to let go.")
    x.call("move_relative", {"dx": 0.0, "dy": 0.0, "dz": up}, "Move up, out of the way.")


def _grasp(x: Expert, seen: dict[str, Any], force: float) -> None:
    width = float((seen.get("grasp_suggestion") or {}).get("expected_width_m") or 0.015)
    arguments = {"expected_width_m": round(min(width, 0.02), 4), "target_force_n": force}
    if x.call("grasp_object", arguments, "Close the fingers on it.").get("state") not in (None, "force_reached"):
        raise CaseError("the fingers closed on nothing")


def _stop_button(x: Expert) -> str:
    _approach(x, "stop_button", 0.012, open_percent=0.0)
    press = {"direction": [0.0, 0.0, -1.0], "force_n": 8.0, "max_distance_m": 0.03}
    x.call("press_part", press, "Press the button down until it stops.")
    x.call("move_relative", {"dx": 0.0, "dy": 0.0, "dz": 0.06}, "Move up, out of the way.")
    return "The stop button is pressed down."


def _drawer(x: Expert) -> str:
    _, seen = _approach(x, "drawer", -0.012, open_percent=30.0)
    _grasp(x, seen, 12.0)
    pull = {"direction": [-1.0, 0.0, 0.0], "distance_m": x.case.amount, "force_n": 8.0}
    x.call("pull_part", pull, "Pull the handle straight out.")
    _leave(x)
    return f"The drawer is open by {round(x.case.amount * 100)} cm."


def _knob(x: Expert) -> str:
    at, seen = _approach(x, "knob", -0.012, open_percent=30.0)
    _grasp(x, seen, 14.0)
    turn = {"axis": [0.0, 0.0, 1.0], "angle_deg": x.case.amount, "point": [round(v, 4) for v in at]}
    x.call("turn_part", turn, "Turn the knob about its upright axis.")
    _leave(x, 0.04)
    return f"The knob is turned by {round(abs(x.case.amount))} degrees."


def _cover(x: Expert) -> str:
    _approach(x, "cover", 0.012, open_percent=0.0)
    slide = {"move": [0.0, x.case.amount, 0.0], "normal": [0.0, 0.0, -1.0], "press_n": 5.0}
    x.call("slide_contact", slide, "Press on the cover and slide it to the left.")
    x.call("move_relative", {"dx": 0.0, "dy": 0.0, "dz": 0.06}, "Move up, out of the way.")
    return f"The cover is moved {round(x.case.amount * 100)} cm to the left."


def _plug(x: Expert) -> str:
    _, seen = _approach(x, "plug", -0.012, open_percent=30.0)
    _grasp(x, seen, 16.0)
    push = {"direction": [0.0, 0.0, -1.0], "distance_m": 0.012, "push_n": 7.0}
    x.call("plug_in", push, "Push the plug the rest of the way in.")
    x.call("pull_test", {"direction": [0.0, 0.0, 1.0], "force_n": 2.0}, "Tug lightly to check that it holds.")
    _leave(x)
    return "The plug is all the way in and holds."


def _table_button(x: Expert) -> str:
    at = x.find("fixture_01_button_cap")["fixture_01_button_cap"]["spatial"]["centroid_world_m"]
    x.call("set_gripper", {"open_percent": 0.0}, "Close the fingers to press with them.")
    x.go(at[0], at[1], at[2] + 0.06, "Move above the green button.", yaw=180.0)
    down = {"direction": [0.0, 0.0, -1.0], "max_distance_m": 0.082, "max_force_n": 3.7, "target_force_n": 2.5}
    down |= {"step_m": 0.003, "step_duration_s": 0.04}
    x.call("servo_contact_move", down, "Go down until the button is pressed.")
    x.call("move_relative", {"dx": 0.0, "dy": 0.0, "dz": 0.04}, "Let the button come up again.")
    x.call("get_tcp_pose", {}, "Check that the gripper is above the button again.")
    return "The green button was pressed and is released."


# -- verifiers ---------------------------------------------------------------- #


def _check(name: str, passed: Any, **evidence: Any) -> dict[str, Any]:
    return {"id": name, "passed": bool(passed), "evidence": evidence}


def _judge(app: Any, task: dict[str, Any], result: Any, init_pose: dict[str, Any] | None) -> dict[str, Any]:
    """Judge the loose-object skills by where everything lies in the end."""
    skill, start, amount = task["skill"], task["start"], task["amount"]
    engine, target = app.engine, task["target_body"]
    now = {body: engine.data.xpos[engine.model.body(body).id].copy() for body in start}
    moved = {body: float(np.linalg.norm(now[body] - start[body])) for body in start}
    tool = np.asarray(engine.get_tcp_pose()["position"])
    checks, goals = [], []
    if skill == "reach":
        aside = float(np.linalg.norm(tool[:2] - now[target][:2]))
        height = float(tool[2] - now[target][2] - task["half_height"])
        checks.append(_check("over_the_object", aside <= 0.025, aside_m=round(aside, 4)))
        checks.append(_check("at_the_height", abs(height - amount) <= 0.02, height_m=round(height, 4)))
        touched = result.privileged.get("contact_seen_during_action")
        checks.append(_check("nothing_touched", max(moved.values()) <= 0.005 and not touched))
    elif skill == "go_to":
        aside = float(np.linalg.norm(tool[:2] - now[target][:2]))
        height = float(tool[2] - now[target][2] - task["half_height"])  # from its top
        checks.append(_check("at_the_object", aside <= 0.02 and abs(height) <= 0.015, aside_m=round(aside, 4)))
    elif skill == "lift":
        up = float(now[target][2] - start[target][2])
        near = float(np.linalg.norm(tool - now[target]))
        checks.append(_check("held_up", up >= 0.05 and near <= 0.05, up_m=round(up, 4), from_tool_m=round(near, 4)))
        goals = [target]
    else:
        for body, place in task["places"].items():
            aside = np.abs(now[body][:2] - place[:2])
            limit = (0.062, 0.082) if skill == "bin" else (0.045, 0.045)
            low = 0.0 <= now[body][2] - start[body][2] + 0.02 <= 0.08
            apart = float(np.linalg.norm(now[body][:2] - tool[:2])) > 0.05 or tool[2] - now[body][2] > 0.05
            inside = bool((aside <= limit).all() and low and apart)
            checks.append(_check(f"{body}_at_its_place", inside, aside_m=[round(float(a), 4) for a in aside]))
            goals.append(body)
    if skill != "reach":
        others = {b: round(m, 4) for b, m in moved.items() if b not in goals}
        checks.append(_check("others_untouched", all(m <= 0.02 for m in others.values()), moved_m=others))
    return {"ok": all(c["passed"] for c in checks), "checks": checks, "metrics": {}}


TASK_VERIFIERS["varied"] = _judge


# -- skills ------------------------------------------------------------------- #


@dataclass(frozen=True)
class Skill:
    """What a family of cases shares. ``scenes`` are task ids, ``wordings`` its objective in both languages."""

    scenes: tuple[str, ...]
    stage: Callable[[Stage, Case], None]
    act: Callable[[Expert], str]
    wordings: dict[str, tuple[str, ...]]
    share: int  # how often it comes, compared with the others
    fixture: str = ""
    phrase: tuple[str, str] = ("", "")
    amounts: tuple[float, ...] = (0.0,)  # metres, or degrees from 1 up
    goal: tuple[str, str, float] | None = None  # the task's fields for the amount and for the least that counts


SKILLS = {
    "reach": Skill(
        ("pick_place", "sorting"),
        lambda s, c: (_loose_scene if s.runner.task_id == "pick_place" else _zone_scene)(s, c),
        _reach,
        {
            "en": (
                "hold the gripper about {n} cm above the {thing} without touching it",
                "move the gripper to {n} cm above the {thing}",
                "hover {n} cm over the {thing} and stop there",
            ),
            "pt-BR": (
                "deixa a garra uns {n} cm acima do {thing} sem encostar nele",
                "leva a garra para {n} cm acima do {thing}",
                "para a garra {n} cm em cima do {thing}",
            ),
        },
        18,
        amounts=(0.05, 0.06, 0.07, 0.08),
    ),
    "go_to": Skill(
        ("pick_place", "sorting"),
        lambda s, c: (_loose_scene if s.runner.task_id == "pick_place" else _zone_scene)(s, c),
        _go_to,
        {
            "en": (
                "move the gripper to the {thing}",
                "go to the {thing} with the open gripper",
                "bring the gripper to the position of the {thing}",
            ),
            "pt-BR": (
                "leva a garra até o {thing}",
                "vai até o {thing} com a garra aberta",
                "coloca a garra na posição do {thing}",
            ),
        },
        12,
    ),
    "lift": Skill(
        ("pick_place", "sorting"),
        lambda s, c: (_loose_scene if s.runner.task_id == "pick_place" else _zone_scene)(s, c),
        _lift,
        {
            "en": ("pick up the {thing}", "pick up the {thing} and hold it", "grab the {thing} and lift it"),
            "pt-BR": ("pega o {thing}", "pega o {thing} e segura", "agarra o {thing} e levanta"),
        },
        18,
    ),
    "bin": Skill(
        ("pick_place",),
        _loose_scene,
        _place,
        {
            "en": (
                "pick up the {thing} and put it in the {place}",
                "put the {thing} in the {place}",
                "drop the {thing} into the {place}",
            ),
            "pt-BR": (
                "pega o {thing} e coloca na {place}",
                "coloca o {thing} dentro da {place}",
                "põe o {thing} na {place}",
            ),
        },
        20,
    ),
    "zone": Skill(
        ("sorting",),
        _zone_scene,
        _place,
        {
            "en": ("put the {thing} on the {place}", "move the {thing} into the {place}"),
            "pt-BR": ("coloca o {thing} no {place}", "leva o {thing} para o {place}"),
        },
        10,
    ),
    "sort": Skill(
        ("sorting",),
        _zone_scene,
        _sort,
        {
            "en": (
                "sort the three objects into the frames of their colours",
                "put each object in the frame of its colour",
            ),
            "pt-BR": (
                "separa os três objetos nos quadrados da cor de cada um",
                "coloca cada objeto no quadrado da sua cor",
            ),
        },
        6,
    ),
    "stop_button": Skill(
        ("bench_stop_button",),
        _bench_scene,
        _stop_button,
        {
            "en": ("press the red stop button until it stays down", "push the red button down"),
            "pt-BR": ("aperta o botão vermelho até ele ficar embaixo", "aperta o botão vermelho de parada"),
        },
        8,
        "stop_button",
        ("red button", "red circle"),
    ),
    "drawer": Skill(
        ("bench_drawer",),
        _bench_scene,
        _drawer,
        {
            "en": ("pull the drawer with the green handle open by about {n} cm", "open the drawer about {n} cm"),
            "pt-BR": ("abre a gaveta do puxador verde uns {n} cm", "puxa a gaveta uns {n} cm para fora"),
        },
        8,
        "drawer",
        ("green handle", "green rectangle"),
        (0.04, 0.05, 0.06),
        ("open_m", "min_open_m", 0.008),
    ),
    "knob": Skill(
        ("bench_knob",),
        _bench_scene,
        _knob,
        {
            "en": (
                "turn the purple knob about {n} degrees counterclockwise",
                "turn the purple knob left by {n} degrees",
            ),
            "pt-BR": (
                "gira o botão roxo uns {n} graus no sentido anti-horário",
                "gira o botão roxo {n} graus para a esquerda",
            ),
        },
        6,
        "knob",
        ("purple bar", "purple rectangle"),
        (25.0, 30.0, 35.0, 40.0, 45.0),
        ("turn_deg", "min_turn_deg", 7.0),
    ),
    "cover": Skill(
        ("bench_cover",),
        _bench_scene,
        _cover,
        {
            "en": (
                "press on the blue cover and slide it about {n} cm to the left",
                "slide the blue cover {n} cm to the left",
            ),
            "pt-BR": (
                "aperta a tampa azul e desliza uns {n} cm para a esquerda",
                "desliza a tampa azul {n} cm para a esquerda",
            ),
        },
        6,
        "cover",
        ("blue cover", "blue rectangle"),
        (0.02, 0.03, 0.04),
        ("slide_m", "min_slide_m", 0.01),
    ),
    "plug": Skill(
        ("bench_plug",),
        _bench_scene,
        _plug,
        {
            "en": (
                "push the loose orange plug all the way in and tug it to check that it holds",
                "seat the orange plug and check that it holds",
            ),
            "pt-BR": (
                "empurra o plugue laranja até o fundo e puxa de leve para ver se está firme",
                "encaixa o plugue laranja até o fim e confere se ficou preso",
            ),
        },
        6,
        "plug",
        ("small orange block", "orange square"),
    ),
    "table_button": Skill(
        ("table_button_press",),
        _table_button_scene,
        _table_button,
        {
            "en": (
                "press the green table button all the way down and let it pop back up",
                "press the green button once",
            ),
            "pt-BR": ("aperta o botão verde da mesa até o fundo e solta", "aperta o botão verde uma vez"),
        },
        12,
        "fixture_01_button_cap",
        ("green button", "green circle"),
    ),
}


def _word(case: Case, skill: Skill) -> str:
    """The objective in the language of the case."""
    pt = case.language == "pt-BR"

    def name(key: str) -> str:
        phrase = case.names.get(key, ("", ""))[0]
        if not pt or not phrase:
            return phrase
        colour = phrase.split()[0]
        if key == "bin":
            return f"caixa {PT_FEMALE[colour]}"
        noun = "quadrado" if key in ZONES else SHAPES[key][2]
        return f"{noun} {PT_MALE[colour]}"

    known = {} if skill.fixture else {"thing": name(case.target), "place": name(case.place)}
    text = str(case.rng.choice(skill.wordings[case.language]))
    return text.format(n=round(case.amount * (1 if case.amount >= 1 else 100)), **known)


def plan_cases(count: int, first_seed: int = 0, only: Iterable[str] = ()) -> list[tuple[str, int]]:
    """``count`` skills in their shares, evenly mixed, each with its own seed."""
    skills = {name: skill for name, skill in SKILLS.items() if not only or name in only}
    due = dict.fromkeys(skills, 0.0)
    out = []
    for seed in range(first_seed, first_seed + count):
        for name, skill in skills.items():
            due[name] += skill.share
        name = max(due, key=lambda k: due[k])
        due[name] -= sum(s.share for s in skills.values())
        out.append((name, seed))
    return out


def scene_of(name: str, seed: int) -> str:
    """The scene in which a case plays."""
    scenes = SKILLS[name].scenes
    return scenes[int(generator(seed, "varied", "scene").integers(len(scenes)))]


# -- one case ----------------------------------------------------------------- #


def set_up(stage: Stage, name: str, seed: int) -> Case:
    """Bring the scene and the runner's task into the state of one case."""
    skill, runner = SKILLS[name], stage.runner
    rng = generator(seed, "varied", name)
    case = Case(name, seed, str(rng.choice(["en", "pt-BR"])), rng, amount=float(rng.choice(skill.amounts)))
    stage.reset(seed)
    stage.case = case
    skill.stage(stage, case)
    if skill.fixture:
        case.target, case.names = skill.fixture, {skill.fixture: skill.phrase}
        runner.task = {"task_id": runner.task_id, **copy.deepcopy(TASKS_V2[runner.task_id])}
        if skill.goal:
            wanted, least, below = skill.goal
            runner.task.update({wanted: case.amount, least: case.amount - below})
    else:
        runner.task = {"task_id": "varied", "skill": name, "target_body": case.target, "amount": case.amount}
    stage.finish(seed)
    engine = stage.engine
    if not skill.fixture:
        start = {body: engine.data.xpos[engine.model.body(body).id].copy() for body in SHAPES}
        half = float(engine.model.geom_size[stage.geoms(case.target)[0]][1 if case.target == "yellow_cylinder" else 2])
        runner.task.update(start=start, half_height=half)
        if name in ("bin", "zone"):
            runner.task["places"] = {case.target: _middle(stage, case.place)}
        elif name == "sort":
            runner.task["places"] = {b: _middle(stage, z) for b, z in zip(SHAPES, ZONES, strict=True)}
    case.objective = _word(case, skill)
    return case


def play(stage: Stage, name: str, seed: int) -> tuple[Case, AttemptResult]:
    """Set up one case, let the expert solve it, and return it with a verified attempt.

    Raises:
        CaseError: the expert failed, or the verifier rejected the result.
    """
    skill, runner = SKILLS[name], stage.runner
    case = set_up(stage, name, seed)
    cap = _body_pose(runner.app, str(runner.task.get("fixture_cap") or ""))
    init_pose = _body_pose(runner.app, case.target)
    session = runner._new_session(case.objective, seeds_of(seed))
    result = AttemptResult(name, case.objective, {}, seeds_of(seed), CAMERA, session.session_id)
    result.privileged["contact_seen_during_action"] = False
    if _verified(runner, result, init_pose, session, cap, None)["ok"]:
        raise CaseError("already solved before the first call")
    expert = Expert(runner, case, session)
    lowest = [cap["position_m"][2]] if cap else []
    if cap:  # the verifier wants to know how far the cap went down while it was pressed
        turn = runner._turn

        def watched(*args: Any) -> Any:
            answer = turn(*args)
            lowest.append(_height(runner))
            return answer

        runner._turn = watched  # type: ignore[assignment, method-assign]
    try:
        result.final_text = skill.act(expert)
    finally:
        runner.__dict__.pop("_turn", None)
    session.submit_text(result.final_text, end=True)
    result.refused_ids = list(expert.mistakes)
    result.privileged["contact_seen_during_action"] = expert.contact
    judged = _verified(runner, result, init_pose, session, cap, min(lowest, default=None))
    if not judged["ok"]:
        raise CaseError(
            f"rejected: {judged['verification']['reason']} {json.dumps(judged['failed'], default=str)[:300]}"
        )
    result.privileged["verification"] = judged["verification"]
    result.success = True
    return case, result


def _height(runner: TaskRunner) -> float:
    """How high the part stands that a press pushes down."""
    pose = _body_pose(runner.app, str(runner.task["fixture_cap"]))
    if pose is None:
        raise CaseError("the scene has no such part")
    return float(pose["position_m"][2])


def _middle(stage: Stage, place: str) -> np.ndarray:
    data, model = stage.engine.data, stage.engine.model
    if place == "bin":
        return data.xpos[model.body("bin").id].copy()
    return data.geom_xpos[stage.zone(place)].mean(axis=0)


def _verified(
    runner: TaskRunner, result: AttemptResult, init_pose: Any, session: Any, cap: Any, lowest: float | None
) -> dict[str, Any]:
    result.session_record = session.to_dict(include_image_data=True)
    result.turns = runner._turn_records(session)
    if cap:
        start = float(cap["position_m"][2])
        now = _height(runner)
        pressed = start if lowest is None else lowest
        result.privileged["fixture_cap"] = {
            "init_z_m": round(start, 5),
            "pressed_z_m": round(pressed, 5),
            "final_z_m": round(now, 5),
            "peak_depression_m": round(start - pressed, 5),
            "final_depression_m": round(start - now, 5),
        }
    verification = verify_attempt(runner.app, runner.task, result, init_pose)
    failed = [c for c in verification["checks"] if not c["passed"]]
    return {"ok": verification["outcome"] == "success", "verification": verification, "failed": failed}


def write_part(stage: Stage, case: Case, result: AttemptResult, parts: str | Path) -> dict[str, Any]:
    """Publish one verified case as ``<parts>/varied_<skill>_<seed>``, which ``merge`` adds to the recordings."""
    app, name = stage.runner.app, f"varied_{case.skill}_{case.seed:05d}"
    calls = [c for t in result.turns for c in t["calls"]]
    status, verification = app.perception.status(), result.privileged["verification"]
    task = {k: v for k, v in stage.runner.task.items() if k not in ("start", "places")}
    task["task_id"] = stage.runner.task_id
    label = "recovery" if result.refused_ids else "one_shot"
    episode = {
        "sample_id": f"{name}__{label}",
        "task_id": f"varied_{case.skill}",
        "label": label,
        "masked_tool_call_ids": result.refused_ids,
        "objective": case.objective,
        "final_session_record": result.session_record,
        "seeds": result.seeds,
        "replay_check": {
            "success": True,
            "canonical_signature": canonical_signature(result),
            "media_sha256": image_hashes(result),
        },
        "verification_clean": {
            "outcome": "success",
            "verified": True,
            "independent": True,
            "checks": [{"id": c["id"], "passed": True} for c in verification["checks"]],
        },
        "reviewer": "independent_verifier",
        "approval_source": "solved from the tool results and verified",
    }
    part = Path(parts) / name
    part.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".varied_", dir=part.parent) as work:
        staging = Path(work) / "part"
        export_dataset_v2([episode], staging / "dataset")
        about: dict[str, Any] = {
            "schema": PART_SCHEMA,
            "task_id": name,
            "trajectory_id": name,
            "trajectory_digest": store.digest([[c["name"], c["arguments"]] for c in calls]),
            "seeds": result.seeds,
            "fingerprints": store.current_fingerprints(
                app, task, stage.runner.tool_definitions(), {c["name"] for c in calls}
            ),
            "sam": store.sam_fingerprint(app.config.perception, status),
            "versions": store.software_versions(),
            "perception": {"grounding": grounding(result.session_record["messages"])},
            "verification": {"outcome": "success", "metrics": verification["metrics"]},
        }
        (staging / "provenance.json").write_text(json.dumps(about, indent=1, default=str) + "\n", encoding="utf-8")
        shutil.rmtree(part, ignore_errors=True)
        shutil.move(str(staging), str(part))
    return {
        "case": name,
        "status": "made",
        "calls": len(calls),
        "mistakes": len(result.refused_ids),
        "language": case.language,
        "objective": case.objective,
        **about["perception"]["grounding"],
    }


def make_cases(
    cases: list[tuple[str, int]],
    parts: str | Path,
    *,
    sam: SegmentationProvider | None = None,
    prepare: Callable[[Stage], None] | None = None,
    log: Callable[[dict[str, Any]], None] = lambda row: None,
) -> dict[str, int]:
    """Make every case that is not there yet, scene by scene, and leave out those that fail.

    Without ``sam`` the caller must be a test. ``prepare`` lets it install its own segmenter.
    """
    if any(seed >= FIRST_TEST_SEED for _, seed in cases):
        raise ValueError(f"seeds from {FIRST_TEST_SEED} up are for tests, not for training")
    counts = {"made": 0, "there": 0, "failed": 0}
    todo: dict[str, list[tuple[str, int]]] = {}
    for name, seed in cases:
        if (Path(parts) / f"varied_{name}_{seed:05d}" / "provenance.json").is_file():
            counts["there"] += 1
        else:
            todo.setdefault(scene_of(name, seed), []).append((name, seed))
    for scene, jobs in todo.items():
        try:
            with (
                tempfile.TemporaryDirectory(prefix="zion_varied_") as work,
                task_runner(scene, work, sam=sam) as runner,
            ):
                if sam is None and prepare is None:
                    raise ValueError("training rows need SAM 3.1")
                stage = Stage(runner)
                if prepare is not None:
                    prepare(stage)
                for name, seed in jobs:
                    try:
                        row = write_part(stage, *play(stage, name, seed), parts)
                        counts["made"] += 1
                    except (CaseError, DatasetV2Error) as exc:
                        row = {"case": f"varied_{name}_{seed:05d}", "status": "failed", "reason": str(exc)}
                        counts["failed"] += 1
                    log(row)
        except ValueError:
            raise
        except Exception as exc:  # the scene itself would not start: fail its cases, keep going
            for name, seed in jobs:
                counts["failed"] += 1
                log(
                    {
                        "case": f"varied_{name}_{seed:05d}",
                        "status": "failed",
                        "reason": f"{type(exc).__name__}: {exc}"[:700],
                    }
                )
    return counts
