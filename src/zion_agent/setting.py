"""How a setting is described: its words, its unit and the values it accepts.

The description sits next to the default, so the settings screen, the check of a configuration file
and the documentation cannot disagree.
"""

from __future__ import annotations

import copy
from dataclasses import field, fields
from typing import Any

_WORDS = {
    "lora": "LoRA",
    "kl": "KL",
    "hf": "Hugging Face",
    "id": "ID",
    "eps": "epsilon",
    "coef": "weight",
    "env": "variable",
}


def setting(
    default: Any,
    label: str = "",
    help: str = "",
    *,
    low: float | None = None,
    high: float | None = None,
    unit: str = "",
    choices: dict[Any, str] | None = None,
    level: str = "user",
) -> Any:
    """A settings field.

    Args:
        default: Its value when nothing else is configured.
        label: Its name on the settings screen; empty makes one from the field name.
        help: One or two sentences for the person who changes it.
        low: Smallest value accepted.
        high: Largest value accepted.
        unit: Shown after a number.
        choices: The accepted values, each with the words that describe it.
        level: ``user``, ``developer`` (shown on request) or ``internal`` (not on the settings screen).
    """
    about = {"label": label, "help": help, "low": low, "high": high, "unit": unit, "choices": choices, "level": level}
    if isinstance(default, (list, dict)):
        return field(default_factory=lambda: copy.deepcopy(default), metadata=about)
    return field(default=default, metadata=about)


def check_settings(section: Any, where: str) -> None:
    """Compare every described field of ``section`` with the values it accepts.

    Raises:
        ValueError: A value is outside its range or not one of the choices. The message names the setting.
    """
    for f in fields(section):
        problem = problem_with(f.metadata, getattr(section, f.name))
        if problem:
            raise ValueError(f"{where}.{f.name} {problem}")


def problem_with(about: Any, value: Any) -> str:
    """What is wrong with ``value``, as the end of a sentence that starts with the setting's name."""
    choices, low, high = about.get("choices"), about.get("low"), about.get("high")
    if choices and value not in choices:
        return f"must be one of {', '.join(str(c) for c in choices)}"
    if low is not None and value < low:
        return f"must be at least {low:g}"
    if high is not None and value > high:
        return f"must be at most {high:g}"
    return ""


def setting_label(f: Any) -> str:
    """The words for a field: its label, or its name when it has none."""
    if f.metadata.get("label"):
        return str(f.metadata["label"])
    words = [_WORDS.get(word, word) for word in f.name.split("_")]
    return " ".join([words[0][0].upper() + words[0][1:], *words[1:]])
