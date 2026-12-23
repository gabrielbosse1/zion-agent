"""A form for the options LeRobot declares for a robot, camera or simulation type."""

from __future__ import annotations

import json
import re
from typing import Any

from PyQt6.QtWidgets import QCheckBox, QLineEdit, QWidget

from .widgets import form_layout


def _text(value: Any) -> str:
    if value is None:
        return ""
    return value if isinstance(value, str) else json.dumps(value)


def read_value(text: str, kind: str) -> Any:
    """The value a person typed, in the type LeRobot declares.

    Raises:
        ValueError: The text does not fit the type.
    """
    text = text.strip()
    if not text:
        return None
    kind = re.sub(r"^(?:typing\.)?Optional\[(.*)\]$", r"\1", kind.strip())
    names = {n.strip().rsplit(".", 1)[-1].lower() for n in re.sub(r"\[.*?\]", "", kind).split("|")}
    if names & {"int", "float"}:
        try:
            number = float(text)
        except ValueError:
            if not names - {"int", "float", "none"}:
                raise ValueError("needs a number") from None
        else:
            if "float" in names:
                return number
            if number == int(number):
                return int(number)
            raise ValueError("needs a whole number")
    if names & {"dict", "list", "tuple", "sequence"} and text[0] in "[{":
        return json.loads(text)
    return text


class OptionForm(QWidget):
    """One row per option. Only the values that differ from LeRobot's own are returned."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.form = form_layout(self)
        self.form.setContentsMargins(0, 0, 0, 0)
        self._rows: dict[str, tuple[dict[str, Any], QWidget]] = {}

    def set_options(self, options: list[dict[str, Any]], values: dict[str, Any], skip: tuple[str, ...] = ()) -> None:
        while self.form.rowCount():
            self.form.removeRow(0)
        self._rows.clear()
        for option in options:
            name, default = option["name"], option["default"]
            if name in skip:
                continue
            value = values.get(name, default)
            field: QWidget
            if isinstance(default, bool):
                field = QCheckBox()
                field.setChecked(bool(value))
            else:
                field = QLineEdit(_text(value))
                field.setPlaceholderText("Required" if option["required"] else "")
            field.setToolTip(option["type"])
            self.form.addRow(name.replace("_", " ").capitalize(), field)
            self._rows[name] = (option, field)

    def values(self) -> dict[str, Any]:
        """The options to save.

        Raises:
            ValueError: A required option is empty or a value does not fit. The message names the option.
        """
        out = {}
        for name, (option, field) in self._rows.items():
            if isinstance(field, QCheckBox):
                value: Any = field.isChecked()
            else:
                assert isinstance(field, QLineEdit)
                try:
                    value = read_value(field.text(), option["type"])
                except ValueError as exc:
                    raise ValueError(f"{name.replace('_', ' ').capitalize()}: {exc}") from exc
                if value is None and option["required"]:
                    raise ValueError(f"{name.replace('_', ' ').capitalize()} is required.")
            if value is not None and value != option["default"]:
                out[name] = value
        return out
