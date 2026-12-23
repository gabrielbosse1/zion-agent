"""The picture of an attempt video: the scene, the cameras and, below them, what the agent does.

The text has its own band, so it never covers a picture. Nothing here reads the simulation or the
robot: :func:`draw_frame` gets everything it shows.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

WIDTHS = (960, 1280, 1920)  # 16:9, and every part keeps an even size, which the video format needs
MOST_CAMERAS = 3

_BACK, _LINE = (24, 24, 23), (69, 69, 66)
_TEXT, _MUTED = (238, 238, 236), (176, 176, 171)
_OK, _WARN, _BAD = (127, 207, 152), (240, 180, 90), (255, 143, 133)

# How the recorder's modes read. A mode that is not here is shown as it is.
_DOING = {
    "SAM 3.1": "Looking for objects",
    "Code as Policy": "Running a script",
    "Action policy": "An action policy moves the robot",
    "Verification": "Checking",
    "Tool Control": "Using the robot's tools",
    "Idle": "Waiting",
}
_RESULTS = {
    "success": ("done", "Checked: done", _OK),
    "successful_with_recovery": ("done", "Checked: done after a recovery", _OK),
    "partial_success": ("open", "Checked: partly done", _WARN),
    "failure": ("failed", "Checked: not done", _BAD),
    "inconclusive": ("open", "Checked: not clear", _WARN),
}


@dataclass
class HudStep:
    text: str
    ok: bool | None = None  # None while it runs
    seconds: float | None = None


@dataclass
class HudState:
    """What the band says."""

    task: str = ""
    mode: str = "Idle"
    seconds: float = 0.0
    steps: list[HudStep] = field(default_factory=list)
    said: str = ""
    note: str = ""
    outcome: str = "pending"
    reason: str = ""


def camera_title(name: str) -> str:
    return name.removesuffix("_rgb").replace("_", " ").strip().capitalize() + " camera"


@lru_cache(maxsize=32)
def _font(size: int, bold: bool = False) -> Any:
    for name in ("DejaVuSans-Bold.ttf", "arialbd.ttf") if bold else ("DejaVuSans.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def fit(text: str, font: Any, width: float) -> str:
    """``text`` on one line, cut with an ellipsis where it gets wider than ``width``."""
    text = " ".join(text.split())
    if font.getlength(text) <= width:
        return text
    low, high = 0, len(text)
    while low < high:
        middle = (low + high + 1) // 2
        if font.getlength(text[:middle] + "…") <= width:
            low = middle
        else:
            high = middle - 1
    return text[:low].rstrip() + "…"


def wrap(text: str, font: Any, width: float, lines: int) -> list[str]:
    """``text`` in at most ``lines`` lines. The last one ends with an ellipsis when some is left."""
    words, out = text.split(), []
    while words and len(out) < lines - 1:
        count = 1
        while count < len(words) and font.getlength(" ".join(words[: count + 1])) <= width:
            count += 1
        out.append(fit(" ".join(words[:count]), font, width))
        words = words[count:]
    return [*out, fit(" ".join(words), font, width)] if words else out


def _mark(image: Image.Image, kind: str, x: int, y: int, size: int, colour: tuple[int, int, int]) -> None:
    """A tick, a cross, a ring (not decided) or a dot (running), drawn large and scaled for smooth edges."""
    big = Image.new("L", (size * 4, size * 4), 0)
    draw, s, line = ImageDraw.Draw(big), size * 4, max(4, size // 2)
    if kind == "done":
        draw.line([(s * 0.12, s * 0.55), (s * 0.4, s * 0.82), (s * 0.9, s * 0.2)], fill=255, width=line, joint="curve")
    elif kind == "failed":
        draw.line([(s * 0.18, s * 0.18), (s * 0.82, s * 0.82)], fill=255, width=line)
        draw.line([(s * 0.82, s * 0.18), (s * 0.18, s * 0.82)], fill=255, width=line)
    elif kind == "open":
        draw.ellipse([s * 0.12, s * 0.12, s * 0.88, s * 0.88], outline=255, width=line)
    else:
        draw.ellipse([s * 0.3, s * 0.3, s * 0.7, s * 0.7], fill=255)
    image.paste(colour, (x, y), big.resize((size, size), Image.Resampling.LANCZOS))


def _place(image: Image.Image, picture: np.ndarray | None, box: tuple[int, int, int, int], font: Any) -> None:
    """Fit a picture into ``box`` (left, top, width, height) without changing its shape."""
    left, top, width, height = box
    if picture is None:
        text = "No picture"
        ImageDraw.Draw(image).text(
            (left + (width - font.getlength(text)) / 2, top + height / 2 - font.size), text, fill=_MUTED, font=font
        )
        return
    source = Image.fromarray(np.ascontiguousarray(picture, dtype=np.uint8))
    scale = min(width / source.width, height / source.height)
    size = (max(1, round(source.width * scale)), max(1, round(source.height * scale)))
    if size != source.size:
        source = source.resize(size, Image.Resampling.BILINEAR)
    image.paste(source, (left + (width - size[0]) // 2, top + (height - size[1]) // 2))


def layout(width: int, cameras: int) -> tuple[tuple[int, int], list[tuple[int, int]]]:
    """Sizes to draw the main picture and each camera at, so that no pixel is drawn for nothing."""
    s = width / 1280
    main = (round(960 * s) if cameras else width, round(510 * s))
    if not cameras:
        return main, []
    height = min(round(240 * s), round(540 * s) // cameras - round(30 * s))
    return main, [(round(height * 4 / 3), height)] * cameras


def draw_frame(
    state: HudState,
    main: tuple[str, np.ndarray | None],
    cameras: list[tuple[str, np.ndarray | None]],
    width: int = 1280,
) -> np.ndarray:
    """One picture of the video, ``width`` by ``width * 9 / 16``. A picture is (caption, RGB or None)."""
    s = width / 1280

    def px(value: float) -> int:
        return round(value * s)

    image = Image.new("RGB", (width, width * 9 // 16), _BACK)
    draw = ImageDraw.Draw(image)
    small, body, bold = _font(px(14)), _font(px(17)), _font(px(20), bold=True)

    # Pictures, each with its name below it.
    main_size, tiles = layout(width, len(cameras))
    _place(image, main[1], (0, 0, *main_size), body)
    draw.text((px(16), main_size[1] + px(6)), fit(main[0], small, main_size[0] - px(32)), fill=_MUTED, font=small)
    top = 0
    for (name, picture), (_, tile_height) in zip(cameras, tiles, strict=True):
        _place(image, picture, (main_size[0], top, width - main_size[0], tile_height), body)
        draw.text((main_size[0] + px(8), top + tile_height + px(6)), fit(name, small, px(304)), fill=_MUTED, font=small)
        top += tile_height + px(30)

    # The band: the task and the result, then the steps on the left and the agent's words on the right.
    left, right, line = px(16), width - px(16), px(26)
    y = px(552)
    draw.line([(0, px(540)), (width, px(540))], fill=_LINE, width=max(1, px(1)))
    clock = f"{int(state.seconds) // 60}:{int(state.seconds) % 60:02d}"
    kind, result, colour = _RESULTS.get(state.outcome, ("open", "Not checked yet", _MUTED))
    clock_x = right - small.getlength(clock)
    result_x = clock_x - px(20) - body.getlength(result)
    draw.text((clock_x, y + px(4)), clock, fill=_MUTED, font=small)
    draw.text((result_x, y + px(2)), result, fill=colour, font=body)
    _mark(image, kind, round(result_x) - px(24), y + px(4), px(16), colour)
    draw.text((left, y), fit(state.task, bold, result_x - px(48) - left), fill=_TEXT, font=bold)

    y += px(36)
    column = px(620)
    for step in state.steps[-4:]:
        kind, colour = {None: ("running", _TEXT), True: ("done", _OK), False: ("failed", _BAD)}[step.ok]
        _mark(image, kind, left, y + px(3), px(16), colour)
        took = f"{step.seconds:.1f} s" if step.seconds is not None and step.seconds >= 0.1 else ""
        room = column - px(24) - (small.getlength(took) + px(16) if took else 0)
        draw.text((left + px(24), y), fit(step.text, body, room), fill=_TEXT, font=body)
        if took:
            draw.text((left + column - small.getlength(took), y + px(2)), took, fill=_MUTED, font=small)
        y += line

    x, y = left + column + px(32), px(588)
    room = right - x
    doing = state.note or _DOING.get(state.mode, state.mode)
    draw.text((x, y), fit(doing, body, room), fill=_MUTED, font=body)
    said = state.said if state.outcome not in _RESULTS or not state.reason else state.reason
    for text in wrap(said, body, room, 3):
        y += line
        draw.text((x, y), text, fill=_TEXT, font=body)
    return np.asarray(image, dtype=np.uint8)
