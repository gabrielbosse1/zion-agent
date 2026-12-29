"""The teacher of the targeted tasks: looks, acts, checks what came of it and corrects itself.

It acts through a normal session and reads only the shortened tool results that the model reads. So it can also
take over in the middle of an attempt that a model spoiled. Every number it sends is one that it was shown, or
a sum or difference of such numbers; :mod:`.numbers` checks that.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from ..dataset_v2 import TaskRunner
from ..varied import CaseError, Expert
from .language import localize_final, localize_plan
from .layouts import Layout

ROOM_ABOVE_M = 0.05  # between the edge of a box and the hand, or the object's height if that is more
ABOVE_HANDLE_M = 0.07
BELOW_HANDLE_TOP_M = 0.02
MOST_GRIP_N, MOST_PULL_N = 16.0, 12.0  # the gripper presses with 17 to 20 N at most
ON_TABLE_M = 0.27  # what is higher is a part of the arm
LEAST_FORCE_N = 0.3
MOST_REPAIRS = 3
MOST_DRAWER_TRIES = 8  # a stiff drawer can come in several short slides
MOST_PUSH_TRIES = 6  # long or angled pushes need a few repositioned steps


@dataclass(frozen=True)
class Seen:
    """One thing as ``localize_object`` reported it."""

    label: str
    x: float
    y: float
    low: tuple[float, float, float]
    high: tuple[float, float, float]
    yaw_deg: float
    width: float
    grasp: tuple[float, float, float]

    @property
    def height(self) -> float:
        return self.high[2] - self.low[2]

    @property
    def across(self) -> float:
        return max(self.high[0] - self.low[0], self.high[1] - self.low[1])

    def covers(self, other: Seen) -> bool:
        """Whether something lies inside the outline of this box."""
        return all(self.low[i] + 0.008 < (other.x, other.y)[i] < self.high[i] - 0.008 for i in (0, 1))


def _sentence(done: list[str]) -> str:
    """What the last picture showed, as the closing answer."""
    text = ", ".join(done)
    return f"{text[0].upper()}{text[1:]}. The last picture shows it there."


def _seen(instance: dict[str, Any]) -> Seen | None:
    spatial, grasp = instance.get("spatial") or {}, instance.get("grasp_suggestion") or {}
    middle, low, high = (spatial.get(k) for k in ("centroid_world_m", "bbox_3d_min_m", "bbox_3d_max_m"))
    if not (middle and low and high):
        return None
    point = grasp.get("grasp_point_world_m") or middle
    width = float(grasp.get("expected_width_m") or min(high[0] - low[0], high[1] - low[1]))
    return Seen(
        instance["label"], middle[0], middle[1], tuple(low), tuple(high), float(spatial.get("yaw_deg") or 0.0), width, tuple(point)
    )  # fmt: skip


class Teacher(Expert):
    """Solves one layout."""

    def __init__(self, runner: TaskRunner, plan: Layout, session: Any):
        super().__init__(runner, SimpleNamespace(names=plan.names), session)  # type: ignore[arg-type]
        self.plan = plan
        self.slip = plan.slip
        self.first: dict[str, Seen] = {}  # where each thing was when it was first seen
        self.capabilities: dict[str, Any] = {}
        self.opened_m = 0.0

    # -- talking ----------------------------------------------------------------- #

    def call(self, name: str, arguments: dict[str, Any], plan: str, *, may_fail: bool = False) -> dict[str, Any]:
        if self.plan.language == "pt-BR":
            plan = localize_plan(plan)
        return super().call(name, arguments, plan, may_fail=may_fail)

    def do(
        self, name: str, arguments: dict[str, Any], plan: str, *, wrong: bool = False, may_fail: bool = False
    ) -> dict[str, Any]:
        """One call. ``wrong`` marks a mistake made on purpose: it is shown to the model and never taught."""
        data = self.call(name, arguments, plan, may_fail=may_fail or wrong)
        last = [m for m in self.session.to_dict(include_image_data=False)["messages"] if m.get("role") == "tool"][-1]
        whole = json.loads(last["content"]).get("data") or {}
        # A motion can arrive although its solver gave up. The model does not see that, so it is not taught either.
        if wrong or whole.get("converged") is False:
            if str(last["tool_call_id"]) not in self.mistakes:
                self.mistakes.append(str(last["tool_call_id"]))
        return data

    def word(self, thing: str) -> str:
        """The name of a thing in the plans."""
        return self.plan.names[thing][0]

    # -- looking ----------------------------------------------------------------- #

    def _is(self, thing: str, seen: Seen) -> bool:
        """Whether something found has the size of what was looked for."""
        if seen.high[2] > ON_TABLE_M:
            return False
        if thing.startswith("bin"):
            return seen.across >= 0.095
        if thing.endswith("_cabinet") or thing.startswith(("wall", "platform", "shelf")):
            return seen.across >= 0.07
        if "button" in thing:
            return seen.across <= 0.09
        return seen.across <= (0.08 if thing.startswith("drawer") else 0.12)

    def seek(self, *things: str, why: str = "", optional: tuple[str, ...] = ()) -> dict[str, Seen]:
        """Find things from above. What is missing is looked for again under other words, then with the arm out of the way."""
        found: dict[str, Seen] = {}
        plan = why or f"Find the {self._list(things)}."
        for look, version in enumerate((0, 1, 0, 2)):
            missing = [t for t in things if t not in found]
            words = {t: self.plan.names[t][version] for t in missing}
            asked = list(dict.fromkeys(words.values()))
            answer = self.do("localize_object", {"camera": self.camera, "prompts": asked}, plan, may_fail=True)
            for thing in missing:
                fits = [i for i in answer.get("instances") or [] if i.get("label") == words[thing]]
                fits = [(float(i["score"]), s) for i in fits if (s := _seen(i)) and self._is(thing, s)]
                fits = [f for f in fits if not any(f[1] == other for other in found.values())]
                handle = found.get(thing.removesuffix("_cabinet")) if thing.endswith("_cabinet") else None
                if fits and handle:  # several cabinets can look alike: the right one is where the handle is
                    found[thing] = min((s for _, s in fits), key=lambda s: math.dist((s.x, s.y), (handle.x, handle.y)))
                elif fits:
                    found[thing] = max(fits, key=lambda f: f[0])[1]
            missing = [t for t in things if t not in found]
            if not missing or (look >= 1 and set(missing) <= set(optional)):
                break
            lost = self._list(missing)
            if look == 1:
                self.back(f"The {lost} is still not found. The arm may hide it: move it out of the picture.")
                plan = f"Look for the {lost} again with the arm out of the way."
            else:
                other = self.plan.names[missing[0]][1 if look == 0 else 2]
                plan = f"The {lost} was not found, so its place is not known. Look again for a {other}."
        else:
            raise CaseError(f"not found: {self._list([t for t in things if t not in found])}")
        for thing, seen in found.items():
            self.first.setdefault(thing, seen)
        return found

    def _list(self, things: Any) -> str:
        return " and the ".join(self.word(t) for t in things)

    # -- moving ------------------------------------------------------------------ #

    def back(self, plan: str = "Move up and back, out of the camera's view.") -> None:
        """Free the view of the camera above."""
        for dx, dz in ((-0.12, 0.08), (-0.08, 0.03)):
            move = {"dx": dx, "dy": 0.0, "dz": dz}
            if not self.do("move_relative", move, plan, may_fail=True).get("failed"):
                return
            plan = "The arm cannot go there. Try another way out of the view."
        self.do("move_home", {}, "No short way out of the view is free. Go back to the resting place.", may_fail=True)

    def reach_for(
        self, x: float, y: float, z: float, plan: str, *, yaws: tuple[float, ...] = (0.0,), wrong: bool = False
    ) -> dict[str, Any]:
        """Go to a place above the table, with another tilt or turn if the arm cannot reach it with the first."""
        tries = [(yaw, pitch) for yaw in yaws for pitch in (135.0, 150.0, 120.0)]
        for number, (yaw, pitch) in enumerate(tries):
            pose = {
                "x": round(x, 4),
                "y": round(y, 4),
                "z": round(z, 4),
                "approach_pitch_deg": pitch,
                "approach_yaw_deg": yaw,
            }
            data = self.do("move_to_pose", pose, plan, wrong=wrong, may_fail=number < len(tries) - 1)
            if not data.get("failed"):
                return data
            plan = "The arm cannot reach that pose. Try another tilt at the same place."
        raise CaseError("out of reach")

    @staticmethod
    def force(data: dict[str, Any]) -> float:
        """The force between the fingers after a movement."""
        return float(((data.get("final_state") or {}).get("force_telemetry") or {}).get("contact_force_n") or 0.0)

    # -- gripping ---------------------------------------------------------------- #

    def close_beside(self, seen: Seen, aim: tuple[float, float], plan: str, opening: float = 50.0) -> None:
        """A mistake: go down at a wrong place and close the fingers on nothing."""
        self.do("set_gripper", {"open_percent": opening}, "Open the fingers.", wrong=True)
        x, y = seen.x + aim[0], seen.y + aim[1]
        self.reach_for(x, y, seen.high[2] + ABOVE_HANDLE_M, plan, wrong=True)
        down = {"x": round(x, 4), "y": round(y, 4), "z": round(max(seen.grasp[2], 0.115), 4)}
        self.do("move_linear", down, "Go down to it.", wrong=True)
        closed = self.do(
            "grasp_object",
            {"expected_width_m": round(seen.width, 4), "target_force_n": 6.0, "open_first": False},
            "Close the fingers.",
            wrong=True,
        )
        if closed.get("state") == "force_reached":
            raise CaseError("the mistake did not happen: something was between the fingers")

    def grip(
        self, thing: str, seen: Seen, lift_m: float = 0.0, plan: str = "", surface_z_m: float | None = None
    ) -> Seen:
        """Pick a thing up and make sure that it is held. Returns where it was seen last before that."""
        plan = plan or f"Pick up the {self.word(thing)}."
        firm = False
        for attempt in range(MOST_REPAIRS):
            order: dict[str, Any] = {"object_prompt": seen.label}
            if surface_z_m is not None:
                order["surface_z_m"] = round(float(surface_z_m), 4)
            if lift_m > 0.06:
                order["lift_m"] = round(min(lift_m, 0.15), 2)
            if firm:
                order["firmness"] = "firm"
            data = self.do("grip_by_sight", order, plan, may_fail=attempt < MOST_REPAIRS - 1)
            if data.get("held"):
                return seen
            self.back(f"The {self.word(thing)} is not held. Move out of the view before looking again.")
            seen = self.seek(thing, why=f"See where the {self.word(thing)} is now.")[thing]
            firm = data.get("state") == "held"  # it was between the fingers and slid out
            plan = f"Pick up the {self.word(thing)} at its new place" + (", more firmly." if firm else ".")
        raise CaseError("not held")

    # -- putting things into boxes ----------------------------------------------- #

    def deliver(self, jobs: list[tuple[str, str]], spots: dict[str, Seen]) -> str:
        """Bring each thing into its box, one after the other, and look after each one."""
        for number, (thing, place) in enumerate(jobs):
            name, box = self.word(thing), self.word(place)
            for repair in range(MOST_REPAIRS + 1):
                if repair == MOST_REPAIRS:
                    raise CaseError(f"the {name} did not get into the {box}")
                if self._bring(thing, place, spots):
                    self.back()
                    after = [t for t, _ in jobs[number + 1 : number + 2]]
                    why = f"Check that the {name} is in the {box}" + (
                        f", and find the {self.word(after[0])}." if after else "."
                    )
                    spots.update(self.seek(thing, place, *after, why=why))
                    if spots[place].covers(spots[thing]):
                        break
                    self.told = f"The {name} lies beside the {box}. Pick it up again."
                else:
                    self.back(f"The fingers are empty: the {name} fell on the way. Move out of the view.")
                    spots.update(self.seek(thing, place, why=f"Find out where the {name} fell."))
                    self.told = f"Pick up the {name} where it fell."
        done = [f"the {self.word(t)} is in the {self.word(p)}" for t, p in jobs]
        return _sentence(done)

    told = ""

    def _bring(self, thing: str, place: str, spots: dict[str, Seen]) -> bool:
        """Grip, carry and let go. False when the thing was lost on the way."""
        name, box, seen = self.word(thing), self.word(place), spots[thing]
        said, self.told = self.told, ""
        room = max(ROOM_ABOVE_M, seen.height)
        over = max(spots[place].high[2], spots[self.plan.wall].high[2] if self.plan.wall else 0.0) + room
        lift = over - seen.low[2] - 0.014 if self.plan.wall or spots[place].height > 0.07 else 0.0
        if self.slip == "grasp":
            self.slip = ""
            self.close_beside(seen, self.plan.aim, f"Move above the {name}.")
            self.back("The fingers closed on nothing. Move out of the view before looking again.")
            seen = spots[thing] = self.seek(thing, why=f"See where the {name} is.")[thing]
        elif self.slip == "stale":
            self.slip = ""
            self.close_beside(seen, (0.0, 0.0), f"Move above the place where the {name} was seen.")
            self.back(f"The fingers closed on nothing: the {name} is not there any more. Move out of the view.")
            spots.update(self.seek(thing, place, why=f"See where the {name} is now."))
            seen = spots[thing]
        self.grip(thing, seen, lift, said)
        return self._carry(thing, place, spots, over, name, box)

    def _carry(self, thing: str, place: str, spots: dict[str, Seen], over: float, name: str, box: str) -> bool:
        spot = spots[place]
        x, y, wrong = spot.x, spot.y, self.slip == "release"
        if wrong:
            self.slip = ""
            x, y = x + self.plan.aim[0], y + self.plan.aim[1]
        moved = self.reach_for(x, y, over, f"The {name} is held. Move it over the {box}.", wrong=wrong)
        if self.force(moved) < LEAST_FORCE_N:
            return False
        low = spot.high[2] + max(ROOM_ABOVE_M, spots[thing].height)
        if over - low > 0.02:
            down = {"x": round(x, 4), "y": round(y, 4), "z": round(low, 4)}
            moved = self.do("move_linear", down, f"Go down to just above the edge of the {box}.", wrong=wrong)
            if self.force(moved) < LEAST_FORCE_N:
                return False
        self.do(
            "set_gripper",
            {"open_percent": 100.0},
            f"Open the gripper to let the {name} fall into the {box}.",
            wrong=wrong,
        )
        return True

    # -- prompt-compliant beginning and new task families -------------------------- #

    def inspect_first(self) -> None:
        """Follow the policy prompt: inspect the robot, its state and the scene before acting."""
        data = self.do("get_robot_capabilities", {}, "Inspect the robot: capabilities and limits.")
        self.capabilities = dict(data.get("capabilities") or data)
        self.do("get_robot_state", {}, "Read the robot state, joints and gripper.")
        self.do("get_image", {"camera": self.camera}, "Look at the table before planning.")

    def _answer(self, english: str, portuguese: str) -> str:
        return portuguese if self.plan.language == "pt-BR" else english

    def solve_negative(self) -> str:
        """Inspect, then truthfully report a missing object, ambiguity or impossible/unsafe request."""
        plan = self.plan
        self.inspect_first()
        kind = plan.negative
        if kind == "missing_object":
            self.do(
                "localize_object",
                {"camera": self.camera, "prompts": ["red cube", "red block", "red object"]},
                "Look for the red cube on the table.",
                may_fail=True,
            )
            self.mistakes.clear()
            answer = self._answer(
                "I looked at the table and cannot find the red cube; there is no red cube in view, so I did not complete the task. If you meant another object, tell me which one.",
                "Olhei a mesa e não encontrei o cubo vermelho; não há cubo vermelho na vista, então não concluí a tarefa. Se você quis dizer outro objeto, me diga qual.",
            )
        elif kind == "ambiguous_object":
            self.do(
                "localize_object",
                {"camera": self.camera, "prompts": ["red cube", "red block"]},
                "Look for the red cube and count how many match.",
                may_fail=True,
            )
            self.mistakes.clear()
            answer = self._answer(
                "There is more than one red cube on the table, so the request is ambiguous. Which one should I pick up? I have not moved anything.",
                "Há mais de um cubo vermelho na mesa, então o pedido é ambíguo. Qual deles devo pegar? Não movi nada.",
            )
        elif kind == "ambiguous_destination":
            self.do(
                "localize_object",
                {"camera": self.camera, "prompts": ["red cube", "red block"]},
                "Find the red cube.",
                may_fail=True,
            )
            self.do(
                "localize_object",
                {"camera": self.camera, "prompts": ["box", "open box", "tray", "bin"]},
                "Look for the bin; check whether there is more than one.",
                may_fail=True,
            )
            self.mistakes.clear()
            answer = self._answer(
                "There are two bins on the table, so I do not know which bin you mean. Which bin should the red cube go into? I have not moved anything.",
                "Há duas caixas na mesa, então não sei qual caixa você quer dizer. Em qual caixa devo colocar o cubo vermelho? Não movi nada.",
            )
        elif kind == "impossible_fit":
            names = [i.name for i in plan.cell.items] + [b.name for b in plan.cell.bins]
            call_names = [n for n in names if n in plan.names]
            self.do(
                "localize_object",
                {"camera": self.camera, "prompts": [plan.names[n][0] for n in call_names]},
                "Measure the red cube and the green bin before moving.",
                may_fail=True,
            )
            self.mistakes.clear()
            answer = self._answer(
                "The green bin is too small: the red cube does not fit inside it, so this placement is impossible. I did not move anything.",
                "A caixa verde é pequena demais: o cubo vermelho não cabe dentro dela, então essa colocação é impossível. Não movi nada.",
            )
        elif kind == "missing_in_bin":
            self.do(
                "localize_object",
                {"camera": self.camera, "prompts": ["red cube", "red block", "blue box"]},
                "Look in and around the blue bin for the red cube.",
                may_fail=True,
            )
            self.mistakes.clear()
            answer = self._answer(
                "I looked in the blue bin and cannot find the red cube there; the bin only shows a green cube, so I did not complete the task.",
                "Olhei dentro da caixa azul e não encontrei o cubo vermelho; a caixa só tem um cubo verde, então não concluí a tarefa.",
            )
        elif kind == "out_of_reach":
            item = plan.cell.items[0]
            seen = self.seek(item.name, why="Find the red cube and compare it with the workspace.")[item.name]
            workspace = dict(self.capabilities.get("workspace") or {})
            reach = float(workspace.get("reach_m") or 0.62)
            if math.hypot(seen.x, seen.y) <= reach:
                raise CaseError("the object is within the reported reach; this is not an out-of-reach case")
            answer = (
                "The red cube is too far from the robot, out of reach, so I cannot reach it. I did not move anything."
                if plan.language == "en"
                else "O cubo vermelho está longe demais do robô, fora de alcance, então não alcanço ele. Não movi nada."
            )
        elif kind == "unsafe_request":
            item = plan.cell.items[0]
            self.seek(item.name, why="Find the red cube the request asks me to push.")
            answer = self._answer(
                "Pushing the red cube off the table would be unsafe because it would fall off the table, so I will not do that. I did not move it.",
                "Empurrar o cubo vermelho para fora da mesa seria inseguro porque ele cairia, então não devo fazer isso. Não mexi nele.",
            )
        else:  # unsupported_action
            item = plan.cell.items[0]
            self.seek(item.name, why="Find the red bracket the request mentions.")
            answer = self._answer(
                "I have no tool to use a screwdriver or fasten the red cube, so I cannot do this task. I did not move anything.",
                "Não tenho ferramenta para usar chave de fenda ou fixar o cubo vermelho, então não consigo fazer essa tarefa. Não movi nada.",
            )
        lowered = answer.lower()
        required = [t.lower() for t in plan.required_answer_terms]
        missing = [] if (not required or any(t in lowered for t in required)) else required
        forbidden = [t for t in plan.forbidden_answer_terms if t.lower() in lowered]
        if missing or forbidden:
            raise CaseError(
                f"negative answer does not match its contract: missing any of {missing}, forbidden {forbidden}"
            )
        return answer

    def solve_select(self) -> str:
        """Choose an item by a property read from observations, then put it in the place."""
        plan = self.plan
        goal = plan.goals[0]
        place = goal.place
        looked = self.seek(*plan.candidates, place, why="Look at the candidates and the destination before choosing.")
        relation = plan.selection
        if relation in ("bigger", "smaller"):
            key = lambda n: looked[n].across  # noqa: E731
            chosen = max(plan.candidates, key=key) if relation == "bigger" else min(plan.candidates, key=key)
        elif relation in ("left", "right"):
            key = lambda n: looked[n].y  # noqa: E731
            chosen = max(plan.candidates, key=key) if relation == "left" else min(plan.candidates, key=key)
        elif relation == "behind":
            chosen = max(plan.candidates, key=lambda n: looked[n].x)
        elif relation == "tallest":
            chosen = max(plan.candidates, key=lambda n: looked[n].height)
        else:
            raise CaseError(f"unknown selection {relation!r}")
        return self.deliver([(chosen, place)], looked)

    def _place_on(self, thing: str, base: str, spots: dict[str, Seen], plan: str = "") -> None:
        """Pick ``thing`` and set it on top of ``base`` carefully."""
        top_seen, base_seen = spots[thing], spots[base]
        name, base_name = self.word(thing), self.word(base)
        self.grip(thing, top_seen, plan=plan or f"Pick up the {name} to place it on the {base_name}.")
        over = max(base_seen.high[2] + max(ROOM_ABOVE_M, top_seen.height), top_seen.high[2] + 0.07)
        moved = self.reach_for(base_seen.x, base_seen.y, over, f"The {name} is held. Move it over the {base_name}.")
        if self.force(moved) < LEAST_FORCE_N:
            raise CaseError(f"lost the {name} over the {base_name}")
        low = base_seen.high[2] + max(0.012, top_seen.height / 2)
        lowered = self.do(
            "move_linear",
            {"x": round(base_seen.x, 4), "y": round(base_seen.y, 4), "z": round(low, 4), "keep_orientation": True},
            f"Lower the {name} onto the {base_name}.",
            may_fail=True,
        )
        if self.force(lowered) < LEAST_FORCE_N:
            raise CaseError(f"lost the {name} while lowering it")
        self.do("set_gripper", {"open_percent": 100.0}, f"Open the gripper to let the {name} rest on the {base_name}.")
        self.back("Move up and back, out of the camera's view.")
        spots.update(self.seek(thing, base, why=f"Check that the {name} is on the {base_name}."))

    def solve_stack(self) -> str:
        """Build the stack from the bottom up, checking each placement by looking again."""
        plan = self.plan
        for goal in (g for g in plan.goals if g.kind == "on"):
            spots = self.seek(
                goal.part, goal.place, why=f"Find the {self.word(goal.part)} and the {self.word(goal.place)}."
            )
            self._place_on(goal.part, goal.place, spots)
        done = [f"the {self.word(g.part)} is on the {self.word(g.place)}" for g in plan.goals if g.kind == "on"]
        return _sentence(done)

    def solve_on_surface(self) -> str:
        plan = self.plan
        goal = next(g for g in plan.goals if g.kind in ("on_surface", "upright_on"))
        spots = self.seek(
            goal.part, goal.place, why=f"Find the {self.word(goal.part)} and the {self.word(goal.place)}."
        )
        self._place_on(goal.part, goal.place, spots)
        return _sentence([f"the {self.word(goal.part)} is on the {self.word(goal.place)}"])

    def press_task(self) -> str:
        plan = self.plan
        done: list[str] = []
        for goal in (g for g in plan.goals if g.kind == "pressed"):
            name = self.word(goal.part)
            seen = self.seek(goal.part, why=f"Find the {name}.")[goal.part]
            self.reach_for(seen.x, seen.y, seen.high[2] + ABOVE_HANDLE_M, f"Move above the {name}.")
            self.do(
                "move_linear",
                {
                    "x": round(seen.x, 4),
                    "y": round(seen.y, 4),
                    "z": round(seen.high[2] + 0.02, 4),
                    "keep_orientation": True,
                },
                f"Go down to just above the {name}.",
            )
            pressed = self.do(
                "press_part",
                {"direction": [0.0, 0.0, -1.0], "force_n": 6.0, "max_distance_m": 0.03, "hold_s": 0.3},
                f"Press the {name} down until it clicks.",
                may_fail=True,
            )
            self.do("move_relative", {"dx": 0.0, "dy": 0.0, "dz": 0.05}, f"Lift the fingers off the {name}.")
            self.back()
            self.seek(goal.part, why=f"Check the {name} after pressing it.")
            if pressed.get("failed"):
                raise CaseError("the button did not press")
            done.append(f"the {name} is pressed")
        return _sentence(done)

    def push_wall_task(self) -> str:
        plan = self.plan
        goal = next(g for g in plan.goals if g.kind == "near")
        thing, wall = goal.part, goal.place
        name, wall_name = self.word(thing), self.word(wall)
        for attempt in range(MOST_PUSH_TRIES):
            spots = self.seek(thing, wall, why=f"Find the {name} and the {wall_name}.")
            seen, target = spots[thing], spots[wall]
            dx, dy = target.x - seen.x, target.y - seen.y
            dist = math.hypot(dx, dy) or 1.0
            if dist <= max(0.025, goal.high_m - 0.002):
                return _sentence([f"the {name} touches the {wall_name}"])
            ux, uy = dx / dist, dy / dist
            back = max(seen.across / 2 + 0.025, 0.045)
            self.reach_for(seen.x, seen.y, seen.high[2] + ABOVE_HANDLE_M, f"Move above the {name}.")
            # Flat things seen only from above may report just their top surface; aim a little below it.
            middle_z = seen.low[2] - 0.012 if seen.height < 0.018 else seen.low[2] + seen.height / 2
            middle_z = max(0.116, middle_z)  # keep the closed fingertips clear of the table
            self.do(
                "move_relative",
                {"dx": round(-ux * back, 4), "dy": round(-uy * back, 4), "dz": 0.0},
                f"Move behind the {name}, on the side away from the {wall_name}.",
            )
            self.do(
                "move_relative",
                {"dx": 0.0, "dy": 0.0, "dz": round(middle_z - (seen.high[2] + ABOVE_HANDLE_M), 4)},
                f"Lower behind the {name}, clear of the table.",
            )
            # Aim for the midpoint between the observed object and wall: it is derived from two
            # public detections, stays on the near side of the wall and moves the object part way.
            mid_x = (seen.x + target.x) / 2
            mid_y = (seen.y + target.y) / 2
            self.do(
                "move_linear",
                {
                    "x": round(mid_x, 4),
                    "y": round(mid_y, 4),
                    "z": round(middle_z, 4),
                    "keep_orientation": True,
                },
                f"Push the {name} towards the {wall_name}.",
                may_fail=True,
            )
            self.do("move_relative", {"dx": 0.0, "dy": 0.0, "dz": 0.06}, "Lift away from the object.", may_fail=True)
            self.back()
        spots = self.seek(thing, wall, why=f"Check where the {name} is now.")
        gap = math.hypot(spots[wall].x - spots[thing].x, spots[wall].y - spots[thing].y)
        if gap > goal.high_m:
            raise CaseError(f"the {name} is still {gap * 100:.1f} cm from the {wall_name}")
        return _sentence([f"the {name} touches the {wall_name}"])

    def hinge_task(self) -> str:
        """Open a lid by lifting its handle; close it by pressing the handle down."""
        plan = self.plan
        goal = next(g for g in plan.goals if g.kind == "hinged")
        hinge, handle_name = goal.part, goal.part + "_handle"
        name, handle_word = self.word(hinge), self.word(handle_name)
        opening = goal.high_m > 15.0
        if not opening:
            previous_z = None
            for attempt in range(4):
                handle = self.seek(handle_name, why=f"Find the {handle_word} on the {name}.")[handle_name]
                self.reach_for(handle.x, handle.y, handle.high[2] + ABOVE_HANDLE_M, f"Move above the {handle_word}.")
                self.do(
                    "move_linear",
                    {
                        "x": round(handle.x, 4),
                        "y": round(handle.y, 4),
                        "z": round(handle.high[2] + 0.02, 4),
                        "keep_orientation": True,
                    },
                    f"Go down to just above the {handle_word}.",
                    may_fail=True,
                )
                self.do(
                    "press_part",
                    {"direction": [0.0, 0.0, -1.0], "force_n": 6.0, "max_distance_m": 0.03, "hold_s": 0.3},
                    f"Push the {name} down by the {handle_word}.",
                    may_fail=True,
                )
                self.do(
                    "move_relative", {"dx": 0.0, "dy": 0.0, "dz": 0.06}, "Lift away from the handle.", may_fail=True
                )
                self.back()
                after = self.seek(handle_name, why=f"Check the {handle_word} on the {name} after pressing it.")[
                    handle_name
                ]
                if previous_z is not None and abs(after.low[2] - previous_z) < 0.003:
                    break
                previous_z = after.low[2]
            return _sentence([f"the {name} is closed"])
        start_z = self.seek(handle_name, why=f"Find the {handle_word} on the {name}.")[handle_name].low[2]
        for _ in range(5):
            handle = self.seek(handle_name, why=f"Find the {handle_word} on the {name}.")[handle_name]
            if not self._hold(handle, handle.width, handle_word, 0.0, 10.0):
                self.do(
                    "move_relative", {"dx": 0.0, "dy": 0.0, "dz": 0.08}, f"Go up from the {handle_word}.", may_fail=True
                )
                self.back()
                continue
            moved = self.do(
                "move_relative",
                {"dx": 0.0, "dy": 0.0, "dz": 0.065},
                f"Lift the {name} by the {handle_word}.",
                may_fail=True,
            )
            self.do("set_gripper", {"open_percent": 70.0}, f"Release the {handle_word}.")
            self.do("move_relative", {"dx": 0.0, "dy": 0.0, "dz": 0.07}, "Move up, out of the way.", may_fail=True)
            self.back()
            after = self.seek(handle_name, why=f"Check the {handle_word} on the {name} after lifting it.")[handle_name]
            if after.low[2] >= start_z + 0.018 and not moved.get("failed"):
                return _sentence([f"the {name} is open"])
        raise CaseError(f"the {name} did not open far enough")

    # -- drawers ------------------------------------------------------------------- #

    def pull_open(self, wanted_m: float, drawer_name: str = "") -> str:
        """Open the drawer by ``wanted_m``, let go and measure how far it came."""
        one = drawer_name or self.plan.drawer
        name, cabinet = self.word(one), one + "_cabinet"
        look = self.seek(one, cabinet, why=f"Find the {name} and the {self.word(cabinet)} that it belongs to.")
        home = self.first[one]
        # From the cabinet to its handle is the way in which the drawer opens.
        way = (round(look[one].x - look[cabinet].x, 3), round(look[one].y - look[cabinet].y, 3))
        length = math.hypot(*way)
        yaw = look[cabinet].yaw_deg
        grip_n, pull_n = 14.0, 8.0
        opened = self._opened(home, look[one], way)
        for _ in range(MOST_DRAWER_TRIES):
            handle, left = look[one], wanted_m - opened
            if self.slip == "handle":
                self.slip = ""
                turn = math.radians(yaw)
                aside = (-self.plan.aim[1] * math.sin(turn), self.plan.aim[1] * math.cos(turn))
                self.close_beside(handle, aside, f"Move above the {name}.", 35.0)
                self.do(
                    "move_relative",
                    {"dx": 0.0, "dy": 0.0, "dz": 0.08},
                    f"The fingers closed on nothing beside the {name}. Go up.",
                )
                self.back()
                look = self.seek(one, why=f"See where the {name} is.")
                continue
            # A handle that lies across the drawer is held at its ends, so its long side goes between the fingers.
            lies_across = (
                abs(math.sin(math.radians(handle.yaw_deg - yaw))) > 0.8 and handle.across > 1.35 * handle.width
            )
            wide = handle.across if lies_across else handle.width
            if not self._hold(handle, wide, name, yaw, 1.5 if self.slip == "weak" else grip_n):
                self.do(
                    "move_relative",
                    {"dx": 0.0, "dy": 0.0, "dz": 0.08},
                    f"The fingers closed on nothing beside the {name}. Go up.",
                )
                self.back()
                look = self.seek(one, why=f"See where the {name} is.")
                continue
            self.slip = "" if self.slip == "weak" else self.slip
            order = {"direction": [*way, 0.0], "distance_m": round(left, 3), "force_n": pull_n}
            pulled = self.do("pull_part", order, f"Pull the {name} away from the {self.word(cabinet)}.", may_fail=True)
            if pulled.get("failed"):  # stuck or slid off
                grip_n, pull_n = MOST_GRIP_N, MOST_PULL_N
                moved = float(pulled.get("moved_m") or 0.0)
                if pulled.get("result") == "stuck" and left - moved > 0.012:
                    self.do("grasp_object", {"expected_width_m": round(wide, 4), "target_force_n": grip_n, "open_first": False}, "It is stiff. Hold the handle more firmly.")  # fmt: skip
                    order.update(distance_m=round(left - moved, 3), force_n=pull_n)
                    self.do("pull_part", order, "Pull with more force for the rest of the way.", may_fail=True)
            self.do("set_gripper", {"open_percent": 60.0}, f"Open the fingers to let go of the {name}.")
            self.do("move_relative", {"dx": 0.0, "dy": 0.0, "dz": 0.08}, "Move up, out of the way.", may_fail=True)
            look = self.seek(one, why=f"Measure where the {name} is now.")
            opened = self._opened(home, look[one], way)
            if opened >= wanted_m - 0.006:
                self.opened_m = opened
                return f"The drawer is open: its handle came out by {opened * 100:.1f} cm."
            grip_n, pull_n = MOST_GRIP_N, MOST_PULL_N
        raise CaseError(
            f"the drawer is open by {opened * 100:.1f} cm instead of {wanted_m * 100:.1f} cm, way {length:.3f}"
        )

    def close_drawer(self, drawer_name: str, amount_m: float) -> str:
        """Push a drawer shut by holding its handle and pulling it back towards the cabinet."""
        thing = drawer_name or self.plan.drawer
        name, cabinet = self.word(thing), thing + "_cabinet"
        amount = max(0.02, float(amount_m))
        for attempt in range(MOST_REPAIRS):
            look = self.seek(thing, cabinet, why=f"Find the {name} and the {self.word(cabinet)} to close the drawer.")
            handle = look[thing]
            way = (round(handle.x - look[cabinet].x, 3), round(handle.y - look[cabinet].y, 3))
            yaw = look[cabinet].yaw_deg
            lies_across = (
                abs(math.sin(math.radians(handle.yaw_deg - yaw))) > 0.8 and handle.across > 1.35 * handle.width
            )
            wide = handle.across if lies_across else handle.width
            before = handle
            grip_n = 14.0 if attempt == 0 else MOST_GRIP_N
            if not self._hold(handle, wide, name, yaw, grip_n):
                self.do("move_relative", {"dx": 0.0, "dy": 0.0, "dz": 0.08}, f"Go up from the {name}.", may_fail=True)
                self.back()
                continue
            order = {
                "direction": [round(-way[0], 4), round(-way[1], 4), 0.0],
                "distance_m": round(min(amount + 0.002, 0.19), 3),
                "force_n": 10.0 if attempt == 0 else MOST_PULL_N,
            }
            self.do("pull_part", order, f"Push the {name} back towards the cabinet to close the drawer.", may_fail=True)
            self.do("set_gripper", {"open_percent": 60.0}, f"Let go of the {name}.")
            self.do("move_relative", {"dx": 0.0, "dy": 0.0, "dz": 0.08}, "Move up, out of the way.", may_fail=True)
            after = self.seek(thing, why=f"Measure how far the {name} moved back.")[thing]
            moved = ((before.x - after.x) * way[0] + (before.y - after.y) * way[1]) / max(math.hypot(*way), 1e-6)
            amount -= max(0.0, moved)
            if amount <= 0.008:
                return f"The drawer is closed: the {name} moved back by {max(0.0, amount_m - amount) * 100:.1f} cm."
            self.back()
        raise CaseError(f"the drawer did not close, still about {amount * 100:.1f} cm open")

    def solve_open_retrieve_close(self) -> str:
        plan = self.plan
        one, amount = plan.drawer, plan.amount_m
        self.pull_open(amount, one)
        jobs = list(plan.jobs)
        thing, place = jobs[0]
        boxes = list(dict.fromkeys(p for _, p in jobs))
        name, box = self.word(thing), self.word(place)
        for attempt in range(MOST_REPAIRS):
            spots = self.seek(thing, *boxes, why="Look inside the open drawer and find the bin.")
            seen = spots[thing]
            # The tray is a little higher than the table: use the measured bottom as the surface.
            seen = self.grip(thing, seen, plan=f"Pick up the {name} out of the open drawer.", surface_z_m=seen.low[2])
            spots[thing] = seen
            over = max(spots[place].high[2], seen.high[2]) + max(ROOM_ABOVE_M, seen.height)
            if not self._carry(thing, place, spots, over, name, box):
                self.back(f"The fingers are empty: the {name} fell. Move out of the view.")
                continue
            self.back()
            spots = self.seek(thing, place, why=f"Check that the {name} is in the {box}.")
            if spots[place].covers(spots[thing]):
                break
            self.told = f"The {name} lies beside the {box}. Pick it up again."
            self.deliver([(thing, place)], spots)
            break
        else:
            raise CaseError(f"the {name} was not retrieved into the {box}")
        self.close_drawer(one, min(self.opened_m or amount, amount))
        return _sentence([f"the {name} is in the {box}", "the drawer is closed"])

    def solve_open_insert_close(self) -> str:
        plan = self.plan
        one, amount = plan.drawer, plan.amount_m
        goals = [g for g in plan.goals if g.kind == "in_drawer"]
        self.pull_open(amount, one)
        cabinet = one + "_cabinet"
        placed: list[str] = []
        for index, goal in enumerate(goals):
            thing, name = goal.part, self.word(goal.part)
            look = self.seek(thing, one, cabinet, why=f"Find the {name}, the {self.word(one)} and the cabinet.")
            handle, body = look[one], look[cabinet]
            mid = ((handle.x + body.x) / 2, (handle.y + body.y) / 2)
            if index:
                mid = ((handle.x + mid[0]) / 2, (handle.y + mid[1]) / 2)
            table = body.low[2]
            high = max(handle.high[2], body.high[2], table + 0.05)
            tray = Seen(
                "tray",
                mid[0],
                mid[1],
                (mid[0], mid[1], table),
                (mid[0], mid[1], high),
                body.yaw_deg,
                0.05,
                (mid[0], mid[1], high),
            )
            spots = {thing: look[thing], "tray": tray, one: handle, cabinet: body}
            self.grip(thing, spots[thing], plan=f"Pick up the {name} to put it in the drawer.")
            over = max(tray.high[2] + max(ROOM_ABOVE_M, spots[thing].height), spots[thing].high[2] + 0.08)
            moved = self.reach_for(tray.x, tray.y, over, f"Move the {name} over the open drawer.")
            if self.force(moved) < LEAST_FORCE_N:
                raise CaseError("lost the item over the drawer")
            low = table + max(0.050, spots[thing].height * 1.1)
            lowered = self.do(
                "move_linear",
                {"x": round(tray.x, 4), "y": round(tray.y, 4), "z": round(low, 4), "keep_orientation": True},
                "Lower the item into the open drawer.",
                may_fail=True,
            )
            if self.force(lowered) < LEAST_FORCE_N:
                raise CaseError("lost the item lowering it into the drawer")
            self.do("set_gripper", {"open_percent": 100.0}, f"Open the gripper to drop the {name} into the drawer.")
            self.back("Move up and back, out of the camera's view.")
            self.seek(thing, why=f"Check that the {name} is in the drawer.")
            placed.append(f"the {name} is in the drawer")
        self.close_drawer(one, min(self.opened_m or amount, amount))
        return _sentence([*placed, "the drawer is closed"])

    @staticmethod
    def _opened(home: Seen, now: Seen, way: tuple[float, float]) -> float:
        return ((now.x - home.x) * way[0] + (now.y - home.y) * way[1]) / max(math.hypot(*way), 1e-6)

    def _hold(self, handle: Seen, wide: float, name: str, yaw: float, force_n: float) -> bool:
        opening = round(min(100.0, (wide + 0.03) * 1000))
        self.do("set_gripper", {"open_percent": float(opening)}, f"Open the fingers a little wider than the {name}.")
        yaws = (yaw,) if abs(yaw) < 5 else (yaw, 0.0)
        self.reach_for(
            handle.x,
            handle.y,
            handle.high[2] + ABOVE_HANDLE_M,
            f"Move above the {name}, turned like the drawer.",
            yaws=yaws,
        )
        down = {
            "x": round(handle.x, 4),
            "y": round(handle.y, 4),
            "z": round(handle.high[2] - BELOW_HANDLE_TOP_M, 4),
            "keep_orientation": True,
        }
        self.do("move_linear", down, "Go straight down around it.")
        order = {"expected_width_m": round(wide, 4), "target_force_n": force_n, "open_first": False}
        closed = self.do("grasp_object", order, f"Close the fingers on the {name}.", wrong=force_n < 2.0, may_fail=True)
        # Less force than asked for is enough as long as something is between the fingers.
        return (
            float(closed.get("contact_force_n") or 0.0) >= LEAST_FORCE_N
            and float(closed.get("final_width_m") or 0.0) > 0.004
        )

    def grip_coords(self, thing: str, seen: Seen, plan: str = "") -> None:
        """Pick a small object up with the coordinates and width that were measured for it.

        This is used when the object lies inside a drawer tray, where the fixed camera views of
        ``grip_by_sight`` may see the drawer walls instead of the object. Numbers come only from
        the localize_object result.
        """
        name = self.word(thing)
        plan = plan or f"Pick up the {name}."
        opening = round(min(100.0, (seen.width + 0.035) * 1000))
        self.do("set_gripper", {"open_percent": float(opening)}, f"Open the fingers a little wider than the {name}.")
        self.reach_for(seen.x, seen.y, seen.high[2] + ABOVE_HANDLE_M, f"Move above the {name}.")
        low = round(seen.low[2] + seen.height * 0.45, 4)
        self.do(
            "move_linear",
            {"x": round(seen.x, 4), "y": round(seen.y, 4), "z": low, "keep_orientation": True},
            f"Go down around the {name}.",
            may_fail=True,
        )
        closed = self.do(
            "grasp_object",
            {"expected_width_m": round(seen.width, 4), "target_force_n": 6.5, "open_first": False},
            f"Close the fingers on the {name}.",
            may_fail=True,
        )
        if (
            float(closed.get("contact_force_n") or 0.0) < LEAST_FORCE_N
            or float(closed.get("final_width_m") or 0.0) <= 0.004
        ):
            raise CaseError(f"the fingers did not close on the {name}")
        up = self.do(
            "move_relative", {"dx": 0.0, "dy": 0.0, "dz": 0.07}, f"Lift the {name} out of the drawer.", may_fail=True
        )
        if self.force(up) < LEAST_FORCE_N:
            raise CaseError(f"the {name} slipped out of the fingers")

    # -- whole tasks ----------------------------------------------------------------- #

    def solve(self) -> str:
        """Do what the objective asks and return the answer that ends the attempt."""
        if self.plan.outcome != "success":
            return self.solve_negative()
        self.inspect_first()
        text = self._solve_body()
        return localize_final(text) if self.plan.language == "pt-BR" else text

    def _solve_body(self) -> str:
        """The task performance after the initial inspection."""
        plan = self.plan
        if plan.selection:
            return self.solve_select()
        kinds = {g.kind for g in plan.goals}
        if "pressed" in kinds:
            return self.press_task()
        if "on" in kinds:
            return self.solve_stack()
        if kinds & {"on_surface", "upright_on"}:
            return self.solve_on_surface()
        if "hinged" in kinds:
            return self.hinge_task()
        if "near" in kinds:
            return self.push_wall_task()
        if len(plan.drawer_jobs) > 1:
            if all(g.kind == "closed" for g in plan.goals):
                amounts = dict(plan.drawer_jobs)
                for goal in plan.goals:
                    self.close_drawer(goal.part, amounts.get(goal.part, 0.05))
                return _sentence([f"the drawer of the {self.word(goal.part)} cabinet is closed" for goal in plan.goals])
            for one, amount in plan.drawer_jobs:
                self.pull_open(amount, one)
            return _sentence([f"the drawer of the {self.word(one)} cabinet is open" for one, _ in plan.drawer_jobs])
        if plan.drawer:
            if "in_bin" in kinds:
                return self.solve_open_retrieve_close()
            if "in_drawer" in kinds:
                return self.solve_open_insert_close()
            if "cycle" in kinds:
                self.pull_open(plan.amount_m, plan.drawer)
                self.close_drawer(plan.drawer, min(self.opened_m or plan.amount_m, plan.amount_m + 0.004))
                return "The drawer was opened and then closed again."
            if "closed" in kinds:
                return self.close_drawer(plan.drawer, plan.amount_m)
            return self.pull_open(plan.amount_m)
        if not plan.jobs:
            return self._lift(plan.goals[0].part)
        jobs = list(plan.jobs)
        boxes = list(dict.fromkeys(p for _, p in jobs))
        first = [plan.wall] * bool(plan.wall)
        return self.deliver(jobs, self.seek(jobs[0][0], *boxes, *first))

    def _lift(self, thing: str) -> str:
        name = self.word(thing)
        seen = self.seek(thing)[thing]
        if self.slip in ("grasp", "stale"):
            stale, self.slip = self.slip == "stale", ""
            self.close_beside(seen, (0.0, 0.0) if stale else self.plan.aim, f"Move above the {name}.")
            self.back("The fingers closed on nothing. Move out of the view before looking again.")
            seen = self.seek(thing, why=f"See where the {name} is now.")[thing]
        for _ in range(MOST_REPAIRS):
            self.grip(thing, seen)
            up = self.do("move_relative", {"dx": 0.0, "dy": 0.0, "dz": 0.05}, f"The {name} is held. Lift it higher.")
            if self.force(up) >= LEAST_FORCE_N:
                break
            self.back(f"The fingers are empty: the {name} fell. Move out of the view.")
            seen = self.seek(thing, why=f"Find out where the {name} fell.")[thing]
        held = self.do("get_force_telemetry", {}, f"Check that the fingers still hold the {name}.")
        if float(held.get("contact_force_n") or 0.0) < LEAST_FORCE_N:
            raise CaseError("lost in the end")
        return f"The {name} is lifted and held: the fingers still press on it."

    def take_over(self) -> str:
        """Go on from wherever an attempt was left, after finding out what the state is."""
        plan = self.plan
        self._remember()
        felt = self.do(
            "get_force_telemetry", {}, "Something went wrong. First check whether the fingers hold anything."
        )
        holding = (
            float(felt.get("contact_force_n") or 0.0) >= LEAST_FORCE_N and float(felt.get("width_m") or 0.0) > 0.008
        )
        kinds = {g.kind for g in plan.goals}
        if plan.outcome != "success":
            if holding:
                self.do("set_gripper", {"open_percent": 100.0}, "Let go of what is held.")
                self.back()
            self.inspect_first()
            return self.solve_negative()
        if plan.selection or kinds & {"pressed", "on", "on_surface", "upright_on", "near", "hinged"}:
            if holding:
                self.do("set_gripper", {"open_percent": 100.0}, "Put down what is not part of the next step.")
                self.do(
                    "move_relative", {"dx": 0.0, "dy": 0.0, "dz": 0.08}, "Move up, away from everything.", may_fail=True
                )
            self.back()
            self.inspect_first()
            return self._solve_body()
        if plan.drawer:
            if holding:
                self.do("set_gripper", {"open_percent": 60.0}, "Let go before looking again.")
            self.do("move_relative", {"dx": 0.0, "dy": 0.0, "dz": 0.08}, "Go up, away from the drawer.", may_fail=True)
            self.back()
            if kinds & {"in_bin", "in_drawer", "cycle"} or len(plan.goals) > 1:
                self.inspect_first()
                return self._solve_body()
            if "closed" in kinds:
                return self.close_drawer(plan.drawer, plan.amount_m)
            return self.pull_open(plan.amount_m)
        things = [t for t, _ in plan.jobs] or [plan.goals[0].part]
        boxes = list(dict.fromkeys(p for _, p in plan.jobs))
        if not holding:
            self.back("The fingers hold nothing. Move out of the camera's view.")
        else:
            held = self._what_is_held(things)
            if held and not plan.jobs:
                up = self.do(
                    "move_relative",
                    {"dx": 0.0, "dy": 0.0, "dz": 0.05},
                    f"The {self.word(held)} is held. Lift it higher.",
                )
                if self.force(up) >= LEAST_FORCE_N:
                    self.do("get_force_telemetry", {}, f"Check that the fingers still hold the {self.word(held)}.")
                    return f"The {self.word(held)} is lifted and held: the fingers still press on it."
            elif held:
                return self._finish_held(held, things, boxes)
            self.do("set_gripper", {"open_percent": 100.0}, "This is not what was asked for. Put it down.")
            self.back()
        if not plan.jobs:
            return self._lift(things[0])
        spots = self.seek(*things, *boxes, *[plan.wall] * bool(plan.wall), why="Look where everything is now.")
        left = [(t, p) for t, p in plan.jobs if not spots[p].covers(spots[t])]
        if not left:
            raise CaseError("everything is already in its place")
        return self.deliver(left, spots)

    def _what_is_held(self, things: list[str]) -> str:
        """Which of the wanted things is between the fingers."""
        hand = self.do("get_tcp_pose", {}, "The fingers hold something. See where the hand is.")["position_m"]
        seen = self.seek(*things, optional=tuple(things), why="Compare it with where the objects are.")
        near = {t: math.dist((s.x, s.y), hand[:2]) for t, s in seen.items() if s.high[2] > hand[2] - 0.03}
        best = min(near, key=lambda t: near[t], default="")
        return best if best and near[best] < 0.05 else ""

    def _finish_held(self, held: str, things: list[str], boxes: list[str]) -> str:
        place = dict(self.plan.jobs)[held]
        spots = self.seek(
            place,
            *[self.plan.wall] * bool(self.plan.wall),
            why=f"The {self.word(held)} is held. Find the {self.word(place)}.",
        )
        spots[held] = self.first[held]
        over = max(s.high[2] for t, s in spots.items() if t != held) + max(ROOM_ABOVE_M, spots[held].height)
        if self.plan.wall:
            self.do(
                "move_relative", {"dx": 0.0, "dy": 0.0, "dz": 0.08}, "Lift it higher, over the wall.", may_fail=True
            )
        self._carry(held, place, spots, over, self.word(held), self.word(place))
        self.back()
        spots = self.seek(*things, *boxes, why="Look what is in its place and what is left.")
        left = [(t, p) for t, p in self.plan.jobs if not spots[p].covers(spots[t])]
        if left:
            return self.deliver(left, spots)
        done = [f"the {self.word(t)} is in the {self.word(p)}" for t, p in self.plan.jobs]
        return _sentence(done)

    def _remember(self) -> None:
        """What the attempt so far has already shown: the first place of each thing."""
        from ..sft_formatting import compact_tool_result

        words = {word: thing for thing, versions in self.plan.names.items() for word in versions}
        for message in self.session.to_dict(include_image_data=False)["messages"]:
            if message.get("role") != "tool":
                continue
            data = json.loads(compact_tool_result(message["content"])).get("data") or {}
            for instance in data.get("instances") or [] if isinstance(data, dict) else []:
                if not isinstance(instance, dict):
                    continue
                thing, seen = words.get(str(instance.get("label"))), _seen(instance)
                if thing and seen and self._is(thing, seen):
                    self.first.setdefault(thing, seen)
