"""Checks that a taught call contains nothing the model could not know.

The policy reads text only. So a coordinate, width, angle or colour in a call it should learn must stand in an
earlier tool result or in the objective, or be the difference of two shown places.
"""

from __future__ import annotations

import itertools
import json
import math
import re
from typing import Any

from ..sft_formatting import compact_tool_result
from .layouts import PT

SAME_M = 0.0012
SAME_DEG = 0.02
_SPAN_M = 0.22  # how far over a measured height the hand goes at most


class _Shown:
    """The numbers in the tool results so far."""

    def __init__(self) -> None:
        self.places: list[tuple[float, float, float]] = []
        self.widths: list[float] = []
        self.angles: list[float] = [0.0]

    def read(self, value: Any, key: str = "") -> None:
        if isinstance(value, dict):
            for k, v in value.items():
                self.read(v, str(k))
        elif isinstance(value, list):
            if len(value) == 3 and key == "extent_m":
                self.widths += [float(v) for v in value]
            elif len(value) == 3 and key.endswith(("world_m", "position_m", "_min_m", "_max_m")):
                self.places.append(tuple(float(v) for v in value))  # type: ignore[arg-type]
            else:
                for v in value:
                    self.read(v, key)
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            if key in ("expected_width_m", "final_width_m", "width_m"):
                self.widths.append(float(value))
            elif key == "yaw_deg":
                self.angles.append(float(value))

    def at(self, x: float, y: float) -> bool:
        if any(math.dist((x, y), p[:2]) <= SAME_M for p in self.places):
            return True
        # A point interpolated between two shown places is arithmetic the model can do from its readings.
        fractions = (0.25, 1.0 / 3.0, 0.5, 2.0 / 3.0, 0.75)
        for i, one in enumerate(self.places):
            for other in self.places[i + 1 :]:
                for fraction in fractions:
                    middle = (one[0] + (other[0] - one[0]) * fraction, one[1] + (other[1] - one[1]) * fraction)
                    if math.dist((x, y), middle) <= SAME_M:
                        return True
        return False

    def height(self, z: float) -> bool:
        return any(-0.03 <= z - p[2] <= _SPAN_M for p in self.places)

    def span(self) -> float:
        most = 0.0
        for i, one in enumerate(self.places):
            for other in self.places[i + 1 :]:
                most = max(most, math.dist(one[:2], other[:2]))
        return most

    def way(self, x: float, y: float) -> bool:
        pairs = itertools.permutations(self.places, 2)
        return any(abs(a[0] - b[0] - x) <= SAME_M and abs(a[1] - b[1] - y) <= SAME_M for a, b in pairs)


def _colours(objective: str) -> set[str]:
    words = set(re.findall(r"[^\W\d_]+", objective.lower()))
    return {english for english, others in PT.items() if words & {english, *others}}


def _strange(name: str, given: dict[str, Any], shown: _Shown, colours: set[str], most_m: float) -> list[str]:
    out = []
    if name in ("move_to_pose", "move_linear", "solve_ik") and "x" in given:
        if not shown.at(given["x"], given["y"]):
            out.append(f"{name} goes to {given['x']}, {given['y']}")
        if not shown.height(given["z"]):
            out.append(f"{name} goes to height {given['z']}")
    if given.get("surface_z_m") is not None and not shown.height(float(given["surface_z_m"])):
        out.append(f"{name} uses surface height {given['surface_z_m']}")
    if given.get("approach_yaw_deg") is not None and not any(
        abs(given["approach_yaw_deg"] - a) <= SAME_DEG for a in shown.angles
    ):
        out.append(f"{name} turns to {given['approach_yaw_deg']}")
    if given.get("expected_width_m") is not None and not any(
        abs(given["expected_width_m"] - w) <= SAME_M for w in shown.widths
    ):
        out.append(f"{name} expects {given['expected_width_m']} m")
    if name in ("pull_part", "press_part"):
        direction = given.get("direction") or [0.0, 0.0, 0.0]
        unit_axis = sum(abs(float(v)) for v in direction) <= 1.001 and sum(abs(float(v)) for v in direction) >= 0.999
        if not shown.way(*direction[:2]) and not unit_axis:
            out.append(f"{name} pushes along {direction}")
    if name == "pull_part" and given["distance_m"] > most_m + 0.006:
        out.append(f"{name} pulls {given['distance_m']} m")
    if name == "press_part" and float(given.get("max_distance_m", 0.0)) > max(most_m, shown.span()) + 0.006:
        out.append(f"{name} pushes {given.get('max_distance_m')} m")
    for word in [*(given.get("prompts") or []), given.get("object_prompt") or ""]:
        said = {c for c in PT if c in str(word).split()}
        if not said <= colours:
            out.append(f"{name} looks for {word!r}")
    return out


def unexplained(messages: list[dict[str, Any]], masked: set[str], objective: str) -> list[str]:
    """Everything in the taught calls that has no source. ``masked`` calls are never taught and are skipped."""
    shown, colours, out = _Shown(), _colours(objective), []
    most_m = max((int(n) / 100 for n in re.findall(r"\d+", objective)), default=0.0)
    for message in messages:
        for call in message.get("tool_calls") or []:
            if call.get("id") not in masked:
                out += _strange(str(call["name"]), call.get("arguments") or {}, shown, colours, most_m)
        if message.get("role") == "tool":
            shown.read(json.loads(compact_tool_result(message.get("content") or "{}")))
    return out
