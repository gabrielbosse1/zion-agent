"""How tools and their arguments read to a person, in the window and in videos."""

from __future__ import annotations

from typing import Any


def tool_title(name: str, arguments: dict[str, Any] | None = None) -> str:
    """``move_to_pose`` with its arguments as a person reads them: ``Move to pose: x 0.3, y 0``."""
    values = []
    for key, value in (arguments or {}).items():
        if value in (None, "", [], {}):
            continue
        if isinstance(value, list):
            value = ", ".join(str(v) for v in value)
        elif isinstance(value, float):
            value = f"{value:g}"
        text = " ".join(str(value).split())
        values.append(f"{key.replace('_', ' ')} {text if len(text) <= 60 else text[:59] + '…'}")
    title = name.replace("_", " ").capitalize()
    if name.startswith("todo_"):
        title = f"Plan, {name[5:].replace('_', ' ')}"
    return title + (": " + ", ".join(values[:6]) if values else "")
