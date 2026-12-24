"""Let SAM 3.1 and the vision model watch the gripper together while it closes.

SAM 3.1 outlines the object, so the vision model is asked about that one and not another. The model answers
one short question about the newest picture, again and again, beside the motion. The motion never waits
for an answer: on a slow computer answers come late or not at all, and the gripper still stops by itself.
"""

from __future__ import annotations

import base64
import io
import logging
import re
import statistics
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from ..llm.base import LLMMessage

logger = logging.getLogger(__name__)

ANSWER_TOKENS = 8
QUESTIONS = {
    "closing": (
        "A robot gripper is closing on the outlined {name}. Look at the two fingers. Answer with one word: "
        "OPEN if there is still a gap between a finger and it, TOUCHING if both fingers touch it, "
        "MISSED if it is not between the fingers."
    ),
    "held": "A robot arm lifted its gripper. Is the {name} held between the fingers? Answer YES or NO.",
    "which": "Objects are marked with numbers. Which number is the {name}? Answer with the number only.",
}


class VisionModel:
    """Short questions about a picture for the configured language model."""

    def __init__(self, llm: Any, timeout_s: float = 10.0):
        self.llm, self.timeout_s = llm, timeout_s
        provider = getattr(llm, "provider", None)
        answers = callable(getattr(provider, "complete", None))  # recordings only say that they can see
        self.available = bool(answers and provider.capabilities.vision)

    def ask(self, question: str, name: str, rgb: np.ndarray) -> str:
        """The answer in capitals, or an empty string when the model does not answer."""
        from PIL import Image

        if not self.available:
            return ""
        buffer = io.BytesIO()
        Image.fromarray(rgb).save(buffer, format="JPEG", quality=90)
        image = {"data": base64.b64encode(buffer.getvalue()).decode(), "media_type": "image/jpeg"}
        message = LLMMessage(role="user", content=QUESTIONS[question].format(name=name), images=[image])
        try:
            reply = self.llm.complete([message], max_tokens=ANSWER_TOKENS, timeout_s=self.timeout_s)
        except Exception as exc:  # a missing answer must never stop or fail a motion
            logger.warning("The vision model did not answer: %s", exc)
            return ""
        return str(reply.text).strip().upper()

    def pick(self, question: str, name: str, rgb: np.ndarray, words: tuple[str, ...]) -> str | None:
        """The one word of ``words`` that the answer contains, or None when it is not clear."""
        found = {w for w in re.findall(r"[A-Z]+|\d+", self.ask(question, name, rgb)) if w in words}
        return found.pop() if len(found) == 1 else None


def close_up(rgb: np.ndarray, centre_px: Any, size_px: float, outline: np.ndarray | None = None) -> np.ndarray:
    """A square part of the picture, enlarged for the vision model, with the object outlined."""
    import cv2

    half = max(24, round(size_px / 2))
    picture = np.pad(rgb, ((half, half), (half, half), (0, 0)), mode="edge")
    x, y = (round(float(v)) for v in centre_px)
    x, y = min(max(x, 0), rgb.shape[1] - 1), min(max(y, 0), rgb.shape[0] - 1)
    part = cv2.resize(picture[y : y + 2 * half, x : x + 2 * half], (448, 448), interpolation=cv2.INTER_CUBIC)
    if outline is not None and outline.any():
        mask = np.pad(outline.astype(np.uint8), half)[y : y + 2 * half, x : x + 2 * half]
        edges, _ = cv2.findContours(
            cv2.resize(mask, (448, 448), interpolation=cv2.INTER_NEAREST), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(part, edges, -1, (255, 0, 255), 2)
    return part


class GripWatch:
    """Looks at the newest picture in the background until closed. Use as a context manager."""

    def __init__(
        self,
        model: VisionModel,
        name: str,
        capture: Callable[[], np.ndarray],
        outline: Callable[[np.ndarray], np.ndarray | None],
        centre_px: Any,
        size_px: float,
    ):
        self.model, self.name, self.capture, self.outline = model, name, capture, outline
        self.centre_px, self.size_px = centre_px, size_px
        self.answers: list[str | None] = []
        self.delays: list[float] = []
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._run, name="grip-watch", daemon=True)

    def __enter__(self) -> GripWatch:
        if self.model.available:
            self._thread.start()
        return self

    def __exit__(self, *_: Any) -> None:
        # An answer still on its way is ignored. The motion is over and must not wait for it.
        self._done.set()

    def _run(self) -> None:
        while not self._done.is_set():
            began = time.monotonic()
            try:
                rgb = self.capture()
                part = close_up(rgb, self.centre_px, self.size_px, self.outline(rgb))
            except Exception as exc:
                logger.warning("The grip could not be watched: %s", exc)
                return
            answer = self.model.pick("closing", self.name, part, ("OPEN", "TOUCHING", "MISSED"))
            if self._done.is_set():
                return
            self.answers.append(answer)
            self.delays.append(time.monotonic() - began)

    def verdict(self) -> str | None:
        """``touching``, ``missed`` (said twice in a row) or None, at once."""
        last = self.answers[-2:]
        if last and last[-1] == "TOUCHING":
            return "touching"
        return "missed" if last == ["MISSED", "MISSED"] else None

    def summary(self) -> dict[str, Any]:
        """What the model said and how old a picture was when its answer came."""
        delays = list(self.delays)
        return {
            "watching": self.model.available,
            "looks": len(delays),
            "last_answer": (self.answers[-1] or "unclear").lower() if self.answers else None,
            "answer_delay_s": round(statistics.median(delays), 2) if delays else None,
        }
