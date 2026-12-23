"""Other arrangements of the contact bench, so that a skill is not learned at one position.

Layout 1 is the scene file itself. A higher number puts the same fixtures in another order and
at other distances. They are never rotated: the robot tools do not report the direction of a
part, so a policy could only guess the direction in which a drawer opens.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

from ..rng import python_random

# Training sees the first group. The second is for evaluation: no trajectory may use it.
TRAINING_LAYOUTS = (2, 3, 4, 5)
HELD_OUT_LAYOUTS = (6, 7)
LAYOUTS = TRAINING_LAYOUTS + HELD_OUT_LAYOUTS

# Extent of each fixture along the table (y, metres) from its own origin, and its usual x.
_FIXTURES = {
    "stop_button_base": (-0.028, 0.028, 0.29),
    "knob_base": (-0.032, 0.032, 0.32),
    "cabinet": (-0.050, 0.050, 0.46),
    "cover_box": (-0.042, 0.082, 0.29),
    "socket": (-0.029, 0.029, 0.30),
}
_TABLE_Y = (-0.29, 0.275)
_MIN_GAP = 0.025
_X_SHIFT = 0.02
# At rest the fingers hide a strip in the middle of the overhead picture.
_HIDDEN_Y, _VISIBLE_X = 0.07, 0.35


def placements(layout: int) -> dict[str, tuple[float, float]]:
    """Return x and y of every fixture body in a layout from 2 up."""
    rng = python_random(layout, "contact_bench")
    order = list(_FIXTURES)
    rng.shuffle(order)
    used = sum(high - low for low, high, _ in _FIXTURES.values())
    spare = _TABLE_Y[1] - _TABLE_Y[0] - used - _MIN_GAP * (len(order) - 1)
    cuts = sorted(rng.uniform(0.0, spare) for _ in order)
    out, edge, before = {}, _TABLE_Y[0], 0.0
    for body, cut in zip(order, cuts, strict=True):
        low, high, x = _FIXTURES[body]
        edge += cut - before
        before = cut
        y = edge - low
        x += rng.uniform(-_X_SHIFT, _X_SHIFT)
        if body != "cabinet" and abs(y + 0.5 * (low + high)) < _HIDDEN_Y:
            x = max(x, _VISIBLE_X)
        out[body] = (round(x, 4), round(y, 4))
        edge += high - low + _MIN_GAP
    return out


def place(root: ET.Element, layout: int) -> None:
    """Move the fixtures of a parsed bench scene to a layout."""
    bodies = {b.get("name"): b for b in root.iter("body")}
    for name, (x, y) in placements(layout).items():
        body = bodies[name]
        z = str(body.get("pos")).split()[2]
        body.set("pos", f"{x:g} {y:g} {z}")
