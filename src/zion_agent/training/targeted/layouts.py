"""What stands where in a targeted task, what it asks for and what goes wrong on the way.

Every seed of a scenario gives its own room, object shapes, sizes, places, light, camera and wording. The
positions are used to build the simulation and by the verifier. The teacher and the model never see them.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np

from ...rng import generator
from ...sim.workcell import HANDLES, ROOMS, TABLE_Z, Bin, Block, Cell, Drawer, Item, Look

# Seeds below MINING are for examples, those up to FIRST_TEST for finding what a model gets wrong, the rest for tests.
FIRST_MINING_SEED, FIRST_TEST_SEED = 5_000, 10_000

# How SAM 3.1 finds each kind from above, best first (measured in the three rooms), and its name in both languages.
KIND_WORDS: dict[str, tuple[tuple[str, ...], str, str]] = {
    "cube": (("cube", "block"), "cube", "o cubo"),
    "block": (("block", "rectangle"), "block", "o bloco"),
    "slab": (("flat block", "rectangle"), "flat block", "o bloco baixo"),
    "box": (("block", "box"), "tall block", "o bloco alto"),
    "cylinder": (("cylinder", "round object"), "cylinder", "o cilindro"),
    "hexagon": (("hexagon", "hexagonal block"), "hexagon", "o hexágono"),
    "bar": (("bar", "stick"), "bar", "a barra"),
    "bottle": (("bottle", "round object"), "bottle", "a garrafa"),
    "cup": (("cup", "circle"), "cup", "o copo"),
    "bracket": (("L-shaped block", "object"), "L-shaped block", "a peça em L"),
}
PT = {
    "red": ("vermelho", "vermelha"), "blue": ("azul", "azul"), "yellow": ("amarelo", "amarela"),
    "green": ("verde", "verde"), "purple": ("roxo", "roxa"), "orange": ("laranja", "laranja"),
    "black": ("preto", "preta"), "white": ("branco", "branca"), "grey": ("cinza", "cinza"), "brown": ("marrom", "marrom"),
}  # fmt: skip
PAINTS = ("red", "blue", "yellow", "green", "purple", "orange")
PLAIN = ("cube", "block", "slab", "cylinder", "hexagon")  # stand firmly and slide when they are pushed
ODD = ("bottle", "cup", "bracket", "bar", "hexagon")
_TABLE_TINT = {"workshop": (0.62, 0.63, 0.66), "kitchen": (0.90, 0.90, 0.90), "storeroom": (0.42, 0.45, 0.50)}
_MOST_TRIES = 400


class LayoutError(Exception):
    """The parts of this seed do not fit on the table."""


@dataclass(frozen=True)
class Goal:
    """One thing that must be true in the end. ``kind`` is held, in_bin or opened."""

    kind: str
    part: str
    place: str = ""
    low_m: float = 0.0
    high_m: float = 0.0


@dataclass(frozen=True)
class Event:
    """Something that happens to a part, as in real life. It never helps the robot.

    ``knock`` pushes it over the table right after the first look; ``snag`` tears it out of the fingers while it is
    carried. Both are forces or speeds in the simulation; nothing is put anywhere.
    """

    kind: str
    part: str
    direction: tuple[float, float] = (0.0, 0.0)
    distance_m: float = 0.0


@dataclass(frozen=True)
class Layout:
    """One seed of one scenario."""

    scenario: str
    seed: int
    room: str
    cell: Cell
    goals: tuple[Goal, ...]
    language: str
    objective: str
    names: dict[str, tuple[str, ...]]
    jobs: tuple[tuple[str, str], ...] = ()  # which item goes into which bin
    drawer: str = ""
    amount_m: float = 0.0
    wall: str = ""  # an obstacle that the objective names
    event: Event | None = None
    slip: str = ""  # a mistake that the teacher makes once, to show the way out
    aim: tuple[float, float] = (0.0, 0.0)  # how far that mistake misses
    reach: tuple[float, float] | None = None  # where the arm stands at the beginning instead of its usual pose

    @property
    def target(self) -> str:
        """The part to deal with first."""
        return self.drawer or (self.jobs[0][0] if self.jobs else self.goals[0].part)


# -- drawing a scene ----------------------------------------------------------- #


@dataclass
class _Table:
    """Finds free places. ``taken`` holds x, y and the radius of what stands there."""

    rng: np.random.Generator
    taken: list[tuple[float, float, float]] = field(default_factory=list)

    def free(self, x: float, y: float, radius: float, gap: float) -> bool:
        return all(math.hypot(x - a, y - b) >= radius + r + gap for a, b, r in self.taken)

    def place(
        self, radius: float, x: tuple[float, float], y: tuple[float, float], *, side: int = 0, gap: float = 0.03
    ) -> tuple[float, float]:
        """A place whose distance from the middle line is in ``y``. ``side`` 1 is left, -1 right, 0 either."""
        for _ in range(_MOST_TRIES):
            sign = side or (1 if self.rng.random() < 0.5 else -1)
            px, py = float(self.rng.uniform(*x)), sign * float(self.rng.uniform(*y))
            if self.free(px, py, radius, gap):
                self.taken.append((px, py, radius))
                return round(px, 4), round(py, 4)
        raise LayoutError("no free place")


def _size(rng: np.random.Generator, kind: str) -> tuple[float, float, float]:
    """Length, width and height of an item that fits between the fingers (they open 100 mm)."""
    u = rng.uniform
    if kind == "cube":
        a = u(0.030, 0.052)
        size = (a, a, a)
    elif kind == "block":
        size = (u(0.052, 0.085), u(0.024, 0.042), u(0.026, 0.044))
    elif kind == "slab":
        size = (u(0.055, 0.075), u(0.038, 0.054), u(0.025, 0.032))
    elif kind == "box":
        size = (u(0.032, 0.046), u(0.030, 0.042), u(0.062, 0.090))
    elif kind == "cylinder":
        d = u(0.030, 0.052)
        size = (d, d, u(0.030, 0.060))
    elif kind == "hexagon":
        d = u(0.036, 0.052)
        size = (d, d, u(0.024, 0.040))
    elif kind == "bar":
        a = u(0.018, 0.028)
        size = (u(0.070, 0.105), a, a)
    elif kind == "bottle":
        d = u(0.040, 0.050)
        size = (d, d, u(0.080, 0.110))
    elif kind == "cup":
        d = u(0.054, 0.068)
        size = (d, d, u(0.045, 0.065))
    else:
        size = (u(0.052, 0.068), u(0.042, 0.054), u(0.022, 0.032))
    return tuple(round(float(v), 4) for v in size)  # type: ignore[return-value]


def _mass(rng: np.random.Generator, kind: str, size: tuple[float, float, float]) -> float:
    full = {"cup": 0.35, "bottle": 0.6, "bracket": 0.6}.get(kind, 1.0) * size[0] * size[1] * size[2]
    return round(float(np.clip(full * rng.uniform(450.0, 1050.0), 0.018, 0.16)), 4)


class _Draw:
    """Draws the parts of one layout."""

    def __init__(self, scenario: str, seed: int):
        self.rng = generator(seed, "targeted", scenario)
        self.scenario, self.seed = scenario, seed
        self.room = str(self.rng.choice(ROOMS))
        self.table = _Table(self.rng)
        self.paints = [str(c) for c in self.rng.permutation(PAINTS)]
        # What the arm itself has the colour of is hard to tell from it, so it comes later and less often.
        self.paints.sort(key=lambda c: c == "yellow")
        dark = {
            "workshop": ("black", "blue", "green"),
            "kitchen": ("white", "black", "blue"),
            "storeroom": ("white", "black", "red"),
        }
        self.bin_paints = [str(c) for c in self.rng.permutation(dark[self.room])]
        self.items: list[Item] = []
        self.bins: list[Bin] = []
        self.drawers: list[Drawer] = []
        self.blocks: list[Block] = []
        self.names: dict[str, tuple[str, ...]] = {}

    def u(self, low: float, high: float) -> float:
        return round(float(self.rng.uniform(low, high)), 4)

    def side(self) -> int:
        return 1 if self.rng.random() < 0.5 else -1

    def kind(self, among: tuple[str, ...]) -> str:
        return str(self.rng.choice(among))

    def item(
        self, kinds: tuple[str, ...], *, xy: tuple[float, float] | None = None, side: int = 0, z: float = TABLE_Z,
        gap: float = 0.03, colour: str = "", x: tuple[float, float] = (0.22, 0.44), y: tuple[float, float] = (0.10, 0.28),
    ) -> Item:  # fmt: skip
        kind = self.kind(kinds)
        size = _size(self.rng, kind)
        radius = math.hypot(size[0], size[1]) / 2
        where = xy or self.table.place(radius, x, y, side=side, gap=gap)
        if xy:
            self.table.taken.append((*xy, radius))
        colour = colour or next(c for c in self.paints if c not in self.bin_paints)
        self.paints = [c for c in self.paints if c != colour]
        made = Item(
            f"item_{len(self.items) + 1}", kind, colour, size, where, self.u(-90, 90), z,
            _mass(self.rng, kind, size), self.u(0.6, 1.0),
        )  # fmt: skip
        self.items.append(made)
        self.names[made.name] = tuple(f"{colour} {word}" for word in (*KIND_WORDS[kind][0], "object"))
        return made

    def bin(
        self, *, side: int = 0, height: tuple[float, float] = (0.035, 0.075), length: tuple[float, float] = (0.13, 0.18),
        width: tuple[float, float] = (0.115, 0.15), colour: str = "", z: float = TABLE_Z, xy: tuple[float, float] | None = None,
        x: tuple[float, float] = (0.36, 0.48), y: tuple[float, float] = (0.11, 0.26),
    ) -> Bin:  # fmt: skip
        size = (self.u(*length), self.u(*width), self.u(*height))
        radius = math.hypot(size[0], size[1]) / 2
        where = xy or self.table.place(radius, x, y, side=side, gap=0.02)
        if xy:
            self.table.taken.append((*xy, radius))
        colour, lining = colour or self.bin_paints.pop(0), "white" if colour else ""
        if colour in self.paints:  # nothing else gets the colour of a bin by chance
            self.paints.remove(colour)
        made = Bin(f"bin_{len(self.bins) + 1}", colour, size, where, self.u(-45, 45), z, self.u(0.25, 0.55), lining)
        self.bins.append(made)
        self.names[made.name] = (f"{colour} open box", f"{colour} box", f"{colour} tray")
        return made

    def drawer(
        self, *, side: int = 0, yaw: tuple[float, float] | None = None, friction: tuple[float, float] = (1.5, 5.0),
        start: float = 0.0, travel: float = 0.0, x: tuple[float, float] = (0.36, 0.46), y: tuple[float, float] = (0.06, 0.26),
        handles: tuple[str, ...] = HANDLES,
    ) -> Drawer:  # fmt: skip
        length, width, height = self.u(0.120, 0.150), self.u(0.080, 0.100), self.u(0.050, 0.085)
        base = TABLE_Z
        if self.rng.random() < 0.3:  # on a plinth
            base += self.u(0.012, 0.035)
        handle = self.kind(handles)
        size = {
            "fin": (self.u(0.026, 0.034), self.u(0.012, 0.018), self.u(0.024, 0.034)),
            "knob": (self.u(0.028, 0.034), self.u(0.020, 0.028), 0.0),
            "bar": (self.u(0.030, 0.036), self.u(0.040, 0.060), self.u(0.010, 0.014)),
            "post": (self.u(0.030, 0.038), self.u(0.014, 0.020), self.u(0.024, 0.034)),
        }[handle]
        for _ in range(_MOST_TRIES):
            sign = side or self.side()
            px, py = self.u(*x), sign * self.u(*y)
            turn = math.degrees(math.atan2(py, px)) * self.u(0.0, 1.3) if yaw is None else sign * self.u(*yaw)
            c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
            middle = (px + length / 2 * c, py + length / 2 * s)
            if (
                middle[0] < 0.55
                and self.table.free(*middle, 0.09, 0.03)
                and self.table.free(px - 0.07 * c, py - 0.07 * s, 0.05, 0.02)
            ):
                break
        else:
            raise LayoutError("no free place for a cabinet")
        self.table.taken += [(*middle, 0.09), (px - 0.07 * c, py - 0.07 * s, 0.05)]
        body = str(self.rng.choice(("brown", "grey") if self.room != "kitchen" else ("grey", "white")))
        made = Drawer(
            f"drawer_{len(self.drawers) + 1}", self.paints.pop(0), handle, size, (length, width, height), (px, round(py, 4)),
            round(turn, 2), base, travel or self.u(0.080, 0.100), self.u(*friction), start, body,
        )  # fmt: skip
        self.drawers.append(made)
        if base > TABLE_Z:
            self.blocks.append(
                Block(f"plinth_{made.name}", "grey", (length, width, round(base - TABLE_Z, 4)), (round(middle[0], 4), round(middle[1], 4)), made.yaw_deg)
            )  # fmt: skip
        self.names[made.name] = (f"{made.colour} handle", f"{made.colour} knob", f"{made.colour} object")
        self.names[made.name + "_cabinet"] = (f"{body} box", f"{body} block", f"{body} cabinet")
        return made

    def block(
        self, name: str, size: tuple[float, float, float], xy: tuple[float, float], yaw: float, colour: str = "grey"
    ) -> Block:
        made = Block(name, colour, size, (round(xy[0], 4), round(xy[1], 4)), round(yaw, 2))
        self.blocks.append(made)
        return made

    def others(self, count: int, *, side: int = 0, gap: float = 0.045) -> None:
        """Things that must stay where they are."""
        for _ in range(count):
            if set(self.paints) - set(self.bin_paints):
                self.item((*PLAIN, "box"), side=side, gap=gap, x=(0.22, 0.50), y=(0.10, 0.32))

    def look(self) -> Look:
        """Light, table and the place of the camera."""
        tint = np.array(_TABLE_TINT[self.room]) * self.rng.uniform(0.85, 1.1)
        eye = (self.u(0.27, 0.45), self.u(-0.11, 0.11), self.u(0.76, 0.93))
        return Look(
            light=self.u(0.6, 1.15), warmth=self.u(-1, 1), lamp_xy=(self.u(0.1, 0.7), self.u(-0.5, 0.5)),
            table=tuple(round(float(min(v, 1.0)), 3) for v in tint),  # type: ignore[arg-type]
            eye=eye, at=(self.u(0.33, 0.39), self.u(-0.03, 0.03), TABLE_Z), roll_deg=self.u(-9, 9), fovy_deg=self.u(50, 58),
        )  # fmt: skip

    def done(
        self, goals: list[Goal], wordings: dict[str, tuple[str, ...]], words: dict[str, str], **more: object
    ) -> Layout:
        """The finished layout with its objective."""
        language = str(self.rng.choice(["en", "pt-BR"]))
        text = str(self.rng.choice(wordings[language]))
        spoken = {k: self._say(v, language) if v in self.names or v[0] == "*" else v for k, v in words.items()}
        cell = Cell(tuple(self.items), tuple(self.bins), tuple(self.drawers), tuple(self.blocks), self.look())
        return Layout(
            self.scenario, self.seed, self.room, cell, tuple(goals), language, text.format(**spoken), self.names, **more,  # type: ignore[arg-type]
        )  # fmt: skip

    def _say(self, part: str, language: str) -> str:
        """What a person calls a part or a ``*colour``. People say "bin" and "cabinet", whatever SAM finds."""
        if part.startswith("*"):
            return part[1:] if language == "en" else PT[part[1:]][0]
        item = next((i for i in self.items if i.name == part), None)
        if item is not None:
            _, english, portuguese = KIND_WORDS[item.kind]
            if language == "en":
                return f"{item.colour} {english}"
            article, noun = portuguese.split(" ", 1)
            return f"{article} {noun} {PT[item.colour][article == 'a']}"
        one = next((b for b in self.bins if b.name == part), None)
        if one is not None:
            return f"{one.colour} bin" if language == "en" else f"caixa {PT[one.colour][1]}"
        drawer = next(d for d in self.drawers if d.name == part)
        return f"{drawer.colour} handle" if language == "en" else f"puxador {PT[drawer.colour][0]}"


# -- wordings -------------------------------------------------------------------- #

LIFT = {
    "en": (
        "pick up the {thing}",
        "pick up the {thing} and hold it",
        "lift the {thing} off the table and keep holding it",
    ),
    "pt-BR": ("pega {thing}", "pega {thing} e segura", "levanta {thing} da mesa e continua segurando"),
}
PLACE = {
    "en": ("put the {thing} in the {place}", "pick up the {thing} and put it in the {place}", "the {thing} belongs in the {place}, put it there"),
    "pt-BR": ("coloca {thing} na {place}", "pega {thing} e coloca na {place}", "guarda {thing} na {place}"),
}  # fmt: skip
PLACE_OVER = {
    "en": (
        "put the {thing} in the {place} behind the grey wall",
        "lift the {thing} over the grey wall and put it in the {place}",
    ),
    "pt-BR": (
        "coloca {thing} na {place} atrás do muro cinza",
        "passa {thing} por cima do muro cinza e coloca na {place}",
    ),
}
PLACE_TWO = {
    "en": ("put the {thing} and the {other} in the {place}", "clear up: the {thing} and the {other} go in the {place}"),
    "pt-BR": ("coloca {thing} e {other} na {place}", "arruma a mesa: {thing} e {other} vão na {place}"),
}
PULL = {
    "en": (
        "open the drawer of the {body} cabinet by its {thing}, about {n} cm",
        "pull the {thing} of the {body} cabinet until the drawer is {n} cm open, then let go of it",
    ),
    "pt-BR": (
        "abre a gaveta do armário {body} pelo {thing}, uns {n} cm",
        "puxa o {thing} do armário {body} até a gaveta abrir {n} cm e solta",
    ),
}
PULL_MORE = {
    "en": (
        "the drawer of the {body} cabinet with the {thing} is a little open, pull it out {n} cm more",
        "open the drawer of the {body} cabinet {n} cm further by its {thing}",
    ),
    "pt-BR": (
        "a gaveta do armário {body} com {thing} está um pouco aberta, puxa mais {n} cm",
        "abre a gaveta do armário {body} mais {n} cm pelo {thing}",
    ),
}


# -- scenarios --------------------------------------------------------------------- #


def _lift(draw: _Draw, item: Item, **more: object) -> Layout:
    return draw.done([Goal("held", item.name)], LIFT, {"thing": item.name}, **more)


def _carry(draw: _Draw, item: Item, place: Bin, wordings: dict[str, tuple[str, ...]] = PLACE, **more: object) -> Layout:
    goal = Goal("in_bin", item.name, place.name)
    return draw.done(
        [goal], wordings, {"thing": item.name, "place": place.name}, jobs=((item.name, place.name),), **more
    )


def _pull(
    draw: _Draw, one: Drawer, amount: float, wordings: dict[str, tuple[str, ...]] = PULL, **more: object
) -> Layout:
    goal = Goal(
        "opened", one.name, low_m=round(one.start_m + amount - 0.008, 4), high_m=round(one.start_m + amount + 0.015, 4)
    )
    words = {"thing": one.name, "n": f"{amount * 100:.0f}", "body": f"*{one.body_colour}"}
    return draw.done([goal], wordings, words, drawer=one.name, amount_m=amount, **more)


def _cm(draw: _Draw, low: int, high: int) -> float:
    return int(draw.rng.integers(low, high + 1)) / 100


def open_table(draw: _Draw) -> Layout:
    item = draw.item((*PLAIN, "box"))
    draw.others(int(draw.rng.integers(0, 4)))
    return _lift(draw, item)


def by_wall(draw: _Draw) -> Layout:
    item = draw.item((*PLAIN, "box"), x=(0.24, 0.40), y=(0.12, 0.26))
    away = max(item.size[:2]) / 2 + draw.u(0.022, 0.045)
    size = (0.016, draw.u(0.12, 0.20), draw.u(0.05, 0.09))
    draw.block("wall_1", size, (item.xy[0] + away + 0.008, item.xy[1]), draw.u(-8, 8))
    draw.table.taken.append((item.xy[0] + away, item.xy[1], 0.08))
    draw.others(int(draw.rng.integers(0, 3)))
    return _lift(draw, item)


def in_corner(draw: _Draw) -> Layout:
    side = draw.side()
    item = draw.item((*PLAIN, "box"), x=(0.26, 0.38), y=(0.12, 0.22), side=side)
    half, high = max(item.size[:2]) / 2, draw.u(0.045, 0.08)
    behind, beside = half + draw.u(0.022, 0.045), half + draw.u(0.050, 0.075)
    draw.block("wall_1", (0.016, 0.20, high), (item.xy[0] + behind + 0.008, item.xy[1]), 0.0)
    draw.block("wall_2", (0.16, 0.016, high), (item.xy[0], item.xy[1] + side * (beside + 0.008)), 0.0)
    draw.table.taken += [(item.xy[0] + behind, item.xy[1], 0.10), (item.xy[0], item.xy[1] + side * beside, 0.09)]
    draw.others(int(draw.rng.integers(0, 2)), side=-side)
    return _lift(draw, item)


def _platform(
    draw: _Draw, name: str, side: int, height: tuple[float, float], size: tuple[float, float], x: tuple[float, float]
) -> Block:
    xy = draw.table.place(math.hypot(*size) / 2, x, (0.13, 0.25), side=side)
    return draw.block(name, (*size, draw.u(*height)), xy, draw.u(-30, 30))


def on_platform(draw: _Draw) -> Layout:
    stand = _platform(draw, "platform_1", 0, (0.018, 0.055), (0.16, 0.14), (0.27, 0.40))
    item = draw.item(
        (*PLAIN, "box"),
        xy=(stand.xy[0] + draw.u(-0.02, 0.02), stand.xy[1] + draw.u(-0.02, 0.02)),
        z=TABLE_Z + stand.size[2],
    )
    draw.others(int(draw.rng.integers(0, 3)))
    return _lift(draw, item)


def in_clutter(draw: _Draw) -> Layout:
    item = draw.item(PLAIN, x=(0.27, 0.38), y=(0.14, 0.24))
    start = draw.u(0, 360)
    for n in range(int(draw.rng.integers(2, 4))):
        turn = math.radians(start + 120 * n + draw.u(-20, 20))
        far = math.hypot(*item.size[:2]) / 2 + 0.032 + draw.u(0.024, 0.045)
        draw.item(
            ("cube", "cylinder", "hexagon"),
            xy=(round(item.xy[0] + far * math.cos(turn), 4), round(item.xy[1] + far * math.sin(turn), 4)),
        )
    return _lift(draw, item)


def odd_shape(draw: _Draw) -> Layout:
    item = draw.item(ODD)
    draw.others(int(draw.rng.integers(0, 3)))
    return _lift(draw, item)


def one_bin(draw: _Draw) -> Layout:
    place = draw.bin()
    item = draw.item((*PLAIN, "box", "bar"))
    draw.others(int(draw.rng.integers(0, 3)))
    return _carry(draw, item, place)


def tall_bin(draw: _Draw) -> Layout:
    place = draw.bin(height=(0.080, 0.110), length=(0.115, 0.140), width=(0.105, 0.125), x=(0.36, 0.45))
    item = draw.item((*PLAIN, "bar"), x=(0.22, 0.36))
    draw.others(int(draw.rng.integers(0, 2)))
    return _carry(draw, item, place)


def over_wall(draw: _Draw) -> Layout:
    side = draw.side()
    place = draw.bin(side=side, height=(0.035, 0.060), x=(0.37, 0.44), y=(0.17, 0.24))
    item = draw.item((*PLAIN, "bar"), side=-side, x=(0.26, 0.40), y=(0.10, 0.22))
    wall = draw.block(
        "wall_1", (draw.u(0.20, 0.28), 0.016, draw.u(0.07, 0.10)), (0.40, side * draw.u(0.045, 0.060)), draw.u(-12, 12)
    )
    draw.names[wall.name] = ("grey wall", "grey block", "grey bar")
    return _carry(draw, item, place, PLACE_OVER, wall=wall.name)


def from_platform(draw: _Draw) -> Layout:
    side = draw.side()
    stand = _platform(draw, "platform_1", side, (0.020, 0.050), (0.15, 0.13), (0.26, 0.36))
    item = draw.item((*PLAIN, "bar"), xy=stand.xy, z=TABLE_Z + stand.size[2])
    place = draw.bin(side=-side)
    return _carry(draw, item, place)


def raised_bin(draw: _Draw) -> Layout:
    side = draw.side()
    stand = _platform(draw, "platform_1", side, (0.020, 0.045), (0.20, 0.18), (0.36, 0.42))
    place = draw.bin(
        xy=stand.xy, z=TABLE_Z + stand.size[2], height=(0.035, 0.055), length=(0.13, 0.15), width=(0.115, 0.13)
    )
    item = draw.item((*PLAIN, "bar"), side=-side)
    return _carry(draw, item, place)


def _two(draw: _Draw, first: Item, second: Item, place: Bin) -> Layout:
    goals = [Goal("in_bin", i.name, place.name) for i in (first, second)]
    words = {"thing": first.name, "other": second.name, "place": place.name}
    return draw.done(goals, PLACE_TWO, words, jobs=((first.name, place.name), (second.name, place.name)))


def two_objects(draw: _Draw) -> Layout:
    place = draw.bin(length=(0.16, 0.19), width=(0.14, 0.16), height=(0.055, 0.075))
    first, second = draw.item(PLAIN), draw.item(PLAIN)
    draw.others(int(draw.rng.integers(0, 2)))
    return _two(draw, first, second, place)


def choose_bin(draw: _Draw) -> Layout:
    side = draw.side()
    place = draw.bin(side=side, length=(0.13, 0.155))
    draw.bin(side=-side, length=(0.13, 0.155))
    item = draw.item((*PLAIN, "box"), x=(0.21, 0.32))
    draw.others(int(draw.rng.integers(0, 2)))
    return _carry(draw, item, place)


def straight_drawer(draw: _Draw) -> Layout:
    return _pull(draw, draw.drawer(yaw=(0.0, 6.0)), _cm(draw, 3, 7))


def angled_drawer(draw: _Draw) -> Layout:
    one = draw.drawer(yaw=(18.0, 50.0), y=(0.10, 0.26))
    draw.others(int(draw.rng.integers(0, 2)))
    return _pull(draw, one, _cm(draw, 3, 7))


def stiff_drawer(draw: _Draw) -> Layout:
    return _pull(draw, draw.drawer(friction=(6.0, 7.2), handles=("fin", "knob", "post")), _cm(draw, 3, 6))


def part_open(draw: _Draw) -> Layout:
    one = draw.drawer(start=draw.u(0.012, 0.030), travel=draw.u(0.095, 0.110))
    return _pull(draw, one, _cm(draw, 3, 6), PULL_MORE)


def choose_drawer(draw: _Draw) -> Layout:
    side = draw.side()
    one = draw.drawer(side=side, y=(0.10, 0.24))
    draw.drawer(side=-side, y=(0.10, 0.24))
    return _pull(draw, one, _cm(draw, 3, 7))


def long_pull(draw: _Draw) -> Layout:
    one = draw.drawer(travel=draw.u(0.122, 0.135), x=(0.40, 0.46))
    return _pull(draw, one, _cm(draw, 9, 11))


def missed_grasp(draw: _Draw) -> Layout:
    """The fingers close beside the object."""
    item = draw.item((*PLAIN, "box"))
    away = max(item.size[:2]) / 2 + draw.u(0.045, 0.060)
    aim = (draw.u(-0.01, 0.01), draw.side() * round(away, 4))
    if draw.rng.random() < 0.5:
        return _carry(draw, item, draw.bin(), slip="grasp", aim=aim)
    return _lift(draw, item, slip="grasp", aim=aim)


def _knock(draw: _Draw, part: Item | Bin) -> Event:
    """A push towards the middle of the table, away from everything else."""
    for _ in range(_MOST_TRIES):
        turn, far = draw.u(0, 2 * math.pi), draw.u(0.065, 0.095)
        way = (math.cos(turn), math.sin(turn))
        x, y = part.xy[0] + far * way[0], part.xy[1] + far * way[1]
        radius = math.hypot(*part.size[:2]) / 2
        rest = [t for t in draw.table.taken if math.hypot(t[0] - part.xy[0], t[1] - part.xy[1]) > 1e-3]
        free = all(math.hypot(x - a, y - b) >= radius + r + 0.02 for a, b, r in rest)
        if 0.22 <= x <= 0.47 and 0.09 <= abs(y) <= 0.27 and free:
            return Event("knock", part.name, (round(way[0], 4), round(way[1], 4)), far)
    raise LayoutError("nowhere to be pushed to")


def moved_object(draw: _Draw) -> Layout:
    """The object is pushed away after it was seen."""
    item = draw.item(PLAIN)
    if draw.rng.random() < 0.6:
        place = draw.bin()
        return _carry(draw, item, place, event=_knock(draw, item), slip="stale")
    return _lift(draw, item, event=_knock(draw, item), slip="stale")


def moved_bin(draw: _Draw) -> Layout:
    """The bin is pushed away after it was seen, so the object falls beside it."""
    place = draw.bin(height=(0.035, 0.060), length=(0.13, 0.15), width=(0.115, 0.13))
    item = draw.item(PLAIN)
    event = _knock(draw, place)
    return _carry(draw, item, place, event=replace(event, distance_m=max(event.distance_m, 0.07)))


def snagged(draw: _Draw) -> Layout:
    """The object is torn out of the fingers on the way."""
    item = draw.item(PLAIN)
    return _carry(draw, item, draw.bin(), event=Event("snag", item.name))


def missed_bin(draw: _Draw) -> Layout:
    """The object is let go beside the bin."""
    place = draw.bin(x=(0.40, 0.48))
    item = draw.item(PLAIN)
    away = math.hypot(*place.size[:2]) / 2 + draw.u(0.045, 0.065)
    return _carry(draw, item, place, slip="release", aim=(-round(away, 4), draw.u(-0.02, 0.02)))


def missed_handle(draw: _Draw) -> Layout:
    """The fingers close beside the handle."""
    one = draw.drawer(handles=("fin", "knob", "post"))
    return _pull(draw, one, _cm(draw, 3, 6), slip="handle", aim=(0.0, draw.side() * draw.u(0.036, 0.046)))


def slipped_handle(draw: _Draw) -> Layout:
    """The fingers hold the handle too weakly and slide off."""
    return _pull(draw, draw.drawer(friction=(5.0, 8.0), handles=("fin", "knob", "post")), _cm(draw, 3, 6), slip="weak")


def hidden(draw: _Draw) -> Layout:
    """The arm stands over the object, so the camera cannot see it."""
    item = draw.item(PLAIN, x=(0.30, 0.40), y=(0.05, 0.16))
    reach = (round(item.xy[0] + 0.03, 4), item.xy[1])
    if draw.rng.random() < 0.5:
        return _carry(draw, item, draw.bin(side=1 if item.xy[1] < 0 else -1), reach=reach)
    return _lift(draw, item, reach=reach)


def _sorting(
    draw: _Draw, pairs: list[tuple[Item, Bin]], wordings: dict[str, tuple[str, ...]], words: dict[str, str]
) -> Layout:
    goals = [Goal("in_bin", item.name, place.name) for item, place in pairs]
    return draw.done(goals, wordings, words, jobs=tuple((item.name, place.name) for item, place in pairs))


BY_COLOUR = {
    "en": ("sort the objects into the bins of their colours", "put every object in the bin that has its colour"),
    "pt-BR": ("separa os objetos nas caixas da cor de cada um", "coloca cada objeto na caixa da mesma cor"),
}


def _by_colour(draw: _Draw, count: int) -> Layout:
    small = {"length": (0.125, 0.145), "width": (0.115, 0.125), "height": (0.035, 0.055)}
    paints = [c for c in draw.paints if c != "yellow"][:count]
    spots: list[tuple[int, dict[str, object]]] = [(1, {}), (-1, {})]
    if count == 3:
        spots = [(1, {"y": (0.15, 0.24)}), (-1, {"y": (0.15, 0.24)}), (1, {"y": (0.0, 0.02), "x": (0.47, 0.49)})]
    bins = [draw.bin(side=side, colour=c, **small, **where) for c, (side, where) in zip(paints, spots, strict=True)]  # type: ignore[arg-type]
    items = [draw.item(("cube", "cylinder", "hexagon"), colour=c, x=(0.20, 0.33), y=(0.09, 0.28)) for c in paints]
    pairs = list(zip(items, bins, strict=True))
    listed = [items[i].name for i in draw.rng.permutation(count)]
    text = {
        lang: tuple(f"{w}: {{a}}" + ", {b}" * (count == 3) + (" and {z}" if lang == "en" else " e {z}") for w in ws)
        for lang, ws in BY_COLOUR.items()
    }
    if count == 2:
        words = {"a": listed[0], "z": listed[1]}
    else:
        words = {"a": listed[0], "b": listed[1], "z": listed[2]}
    return _sorting(draw, pairs, text, words)


def two_colours(draw: _Draw) -> Layout:
    return _by_colour(draw, 2)


def three_colours(draw: _Draw) -> Layout:
    return _by_colour(draw, 3)


BY_KIND = {
    "en": (
        "sort these by shape. The {a} and the {b} go in the {here}, the {c} goes in the {there}",
        "put the {a} and the {b} in the {here} and the {c} in the {there}",
    ),
    "pt-BR": (
        "separa por forma: {a} e {b} vão na {here}, {c} vai na {there}",
        "coloca {a} e {b} na {here} e {c} na {there}",
    ),
}


def _by_kind(draw: _Draw, close: bool) -> Layout:
    kinds = [str(k) for k in draw.rng.permutation(["cube", "cylinder", "hexagon"])][:2]
    side = draw.side()
    size = {"length": (0.15, 0.17), "width": (0.13, 0.15), "height": (0.055, 0.075)}
    here, there = draw.bin(side=side, **size), draw.bin(side=-side, **size)  # type: ignore[arg-type]
    if close:  # the three objects stand in one group
        middle = (draw.u(0.25, 0.29), draw.side() * draw.u(0.12, 0.20))
        turn = draw.u(0, 360)
        spots = [
            (
                middle[0] + 0.047 * math.cos(math.radians(turn + 120 * n)),
                middle[1] + 0.047 * math.sin(math.radians(turn + 120 * n)),
            )
            for n in range(3)
        ]
        items = [
            draw.item((k,), xy=(round(x, 4), round(y, 4)))
            for k, (x, y) in zip((kinds[0], kinds[0], kinds[1]), spots, strict=True)
        ]
    else:
        items = [draw.item((k,), x=(0.20, 0.34), y=(0.09, 0.29)) for k in (kinds[0], kinds[0], kinds[1])]
    pairs = [(items[0], here), (items[1], here), (items[2], there)]
    words = {"a": items[0].name, "b": items[1].name, "c": items[2].name, "here": here.name, "there": there.name}
    return _sorting(draw, pairs, BY_KIND, words)


def by_shape(draw: _Draw) -> Layout:
    return _by_kind(draw, close=False)


def close_together(draw: _Draw) -> Layout:
    return _by_kind(draw, close=True)


FAMILIES: dict[str, tuple[Callable[[_Draw], Layout], ...]] = {
    "grasp": (open_table, by_wall, in_corner, on_platform, in_clutter, odd_shape),
    "bin": (one_bin, tall_bin, over_wall, from_platform, raised_bin, two_objects, choose_bin),
    "drawer": (straight_drawer, angled_drawer, stiff_drawer, part_open, choose_drawer, long_pull),
    "recover": (missed_grasp, moved_object, moved_bin, snagged, missed_bin, missed_handle, slipped_handle, hidden),
    "sort": (two_colours, three_colours, by_shape, close_together),
}
SCENARIOS = {make.__name__: make for makes in FAMILIES.values() for make in makes}
FAMILY_OF = {make.__name__: family for family, makes in FAMILIES.items() for make in makes}


def layout(scenario: str, seed: int) -> Layout:
    """The layout of a seed. The same seed always gives the same one."""
    if scenario not in SCENARIOS:
        raise KeyError(f"unknown scenario {scenario!r}, choose from {sorted(SCENARIOS)}")
    for attempt in range(20):  # some draws do not fit on the table
        try:
            return SCENARIOS[scenario](_Draw(scenario, seed + 1_000_000 * attempt))
        except LayoutError:
            continue
    raise LayoutError(f"{scenario} {seed} does not fit on the table")
