"""The settings screen, built from the descriptions next to the settings themselves.

A setting added to the configuration appears here without further work. Robots, cameras and
policies are set up on their own screens.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, fields, is_dataclass
from typing import Any

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ..config import AppConfig, setting_level
from ..llm.base import LLMError
from ..llm.providers import create_provider
from ..setting import problem_with, setting_label
from .widgets import TaskRunner, muted, section_title

# Page: (heading, path in the configuration, sentence below the heading).
PAGES: dict[str, list[tuple[str, str, str]]] = {
    "General": [("Performance", "mode", ""), ("Window", "ui", "")],
    "Language model": [
        ("Language model", "llm", ""),
        ("Memory of long tasks", "context", "Older events are summarised, so a long task fits into the model."),
    ],
    "Finding objects": [("SAM 3.1", "perception", "")],
    "Policies": [("Limits for every policy", "vla", "The policies themselves are on the Policies screen.")],
    "LeRobot": [("LeRobot", "lerobot", "LeRobot runs beside the application, in its own Python environment.")],
    "Robots and safety": [
        ("Limits for every motion", "safety", ""),
        (
            "Physical robots",
            "hardware",
            "Used the next time a robot connects. Ports, calibration and the limits of one arm are on the Robots "
            "screen.",
        ),
        ("Scripts and time limits", "execution", ""),
    ],
    "Cameras": [("Cameras", "cameras", "Each camera also has settings of its own on the Cameras screen.")],
    "Simulation": [("Simulation", "sim", "Used the next time a simulation starts.")],
    "Recording": [("Episodes and videos", "recording", ""), ("Files", "storage", "")],
    "Testing": [("Testing models", "testing", "")],
    "Voice": [("Voice", "voice", "")],
    "Training": [
        ("Training run", "training", "Used by the notebook and the next training run."),
        ("Model", "training.model", ""),
        ("Data", "training.data", ""),
        ("Supervised training", "training.sft", ""),
        ("Reasoning and tool preferences (RTPO)", "training.rtpo", ""),
        ("Legacy online GRPO", "training.grpo", ""),
        ("Reinforcement learning in Menagerie (PPO)", "training.rl", ""),
        ("Tool-calling RL (PPO)", "training.rl_tool", ""),
        ("Evaluation", "training.eval", ""),
        ("Checkpoints", "training.checkpoint", ""),
    ],
}


def get_path(config: Any, path: str) -> Any:
    for part in path.split("."):
        config = getattr(config, part)
    return config


def set_path(config: Any, path: str, value: Any) -> None:
    parent, _, name = path.rpartition(".")
    setattr(get_path(config, parent) if parent else config, name, value)


def _text(value: Any) -> str:
    if isinstance(value, list):
        return ", ".join(str(v) for v in value)
    return str(value).removesuffix(".0") if isinstance(value, float) else str(value)


class _Choices(QComboBox):
    """A list that the mouse wheel does not change while a person scrolls the page."""

    def wheelEvent(self, event: Any) -> None:
        event.ignore()


class Row:
    """One setting: its label, its field, its unit and, below them, the explanation or what is wrong."""

    def __init__(self, path: str, field: Any, default: Any, changed: Callable[[], None]):
        self.path, self.default, self.about = path, default, field.metadata
        self.level = str(self.about.get("level") or "user")
        self.label = setting_label(field)
        self.words = f"{self.label} {self.about.get('help') or ''} {path}".replace("_", " ").lower()
        self.kind = type(default)
        self.field: QWidget
        if self.about.get("choices"):
            combo = _Choices()
            for value, words in self.about["choices"].items():
                combo.addItem(words, value)
            combo.currentIndexChanged.connect(changed)
            self.field = combo
        elif self.kind is bool:
            box = QCheckBox(self.label)
            box.toggled.connect(changed)
            self.field = box
        else:
            line = QLineEdit()
            line.textChanged.connect(changed)
            if self.kind in (int, float):
                line.setMaximumWidth(140)
            self.field = line
        self.field.setAccessibleName(self.label)
        self.unit = QLabel(str(self.about.get("unit") or ""))
        self.unit.setObjectName("muted")
        self.unit.setContentsMargins(6, 0, 0, 0)
        self.name = QLabel("" if self.kind is bool else self.label)
        self.name.setWordWrap(True)
        self.name.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.name.setContentsMargins(0, 6, 0, 0)
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setContentsMargins(0, 0, 0, 8)
        self.shown: Any = default

    def add_to(self, grid: QGridLayout) -> None:
        row = grid.rowCount()
        line = QHBoxLayout()
        line.addWidget(self.field, 0 if self.kind in (int, float, bool) else 1)
        line.addWidget(self.unit)
        if self.kind in (int, float, bool):
            line.addStretch(1)
        grid.addWidget(self.name, row, 0)
        grid.addLayout(line, row, 1)
        grid.addWidget(self.note, row + 1, 1)

    def set_visible(self, visible: bool) -> None:
        for widget in (self.name, self.field):
            widget.setVisible(visible)
        self.unit.setVisible(visible and bool(self.unit.text()))
        self.note.setVisible(visible and bool(self.note.text()))

    def show(self, value: Any) -> None:
        self.shown = value
        if isinstance(self.field, QComboBox):
            index = self.field.findData(value)
            if index < 0:  # a value the file may hold but the list does not offer
                self.field.addItem(str(value), value)
                index = self.field.count() - 1
            self.field.setCurrentIndex(index)
        elif isinstance(self.field, QCheckBox):
            self.field.setChecked(bool(value))
        elif isinstance(self.field, QLineEdit):
            self.field.setText(_text(value))
            self.field.setCursorPosition(0)

    def read(self) -> Any:
        """The value a person chose.

        Raises:
            ValueError: It does not fit. The message is the end of a sentence that starts with the label.
        """
        value: Any
        if isinstance(self.field, QComboBox):
            return self.field.currentData()
        if isinstance(self.field, QCheckBox):
            return self.field.isChecked()
        assert isinstance(self.field, QLineEdit)
        text = self.field.text().strip()
        if self.kind is list:
            return [part.strip() for part in text.split(",") if part.strip()]
        if self.kind is str:
            return text
        try:
            value = self.kind(text)
        except ValueError:
            raise ValueError("needs a whole number" if self.kind is int else "needs a number") from None
        if self.kind is float and not math.isfinite(value):
            raise ValueError("needs a number")
        problem = problem_with(self.about, value)
        if problem:
            raise ValueError(problem)
        return value

    def explain(self) -> str:
        """Show what is wrong, or the explanation with the default when it was changed. Returns the problem."""
        problem = ""
        try:
            differs = self.read() != self.default
        except ValueError as exc:
            problem, differs = str(exc), False
        text = str(self.about.get("help") or "")
        if differs:
            text = f"{text} Default: {self._words(self.default)}.".strip()
        self.note.setObjectName("bad" if problem else "muted")
        self.note.setText(f"This {problem}." if problem else text)
        self.note.style().polish(self.note)
        self.note.setVisible(bool(self.note.text()) and not self.field.isHidden())
        return problem

    def _words(self, value: Any) -> str:
        choices = self.about.get("choices")
        if choices:
            return str(choices[value])
        if isinstance(value, bool):
            return "on" if value else "off"
        if isinstance(value, list):
            return _text(value) or "empty"
        return " ".join(p for p in (_text(value) or "empty", str(self.about.get("unit") or "")) if p)


@dataclass
class Group:
    page: str
    box: QWidget
    rows: list[Row]


class SettingsView(QWidget):
    """Every setting of the application, with a search over all of them."""

    def __init__(self, app: Any, runner: TaskRunner, parent: QWidget | None = None):
        super().__init__(parent)
        self.app, self.runner = app, runner
        self.rows: dict[str, Row] = {}
        self.groups: list[Group] = []
        self._loading = self._saving = False
        self._page = next(iter(PAGES))
        self._build()
        self.load_from_config()
        self._choose(0)

    # -- layout -------------------------------------------------------------- #

    def _build(self) -> None:
        outer = QHBoxLayout(self)
        outer.setContentsMargins(16, 16, 16, 12)
        outer.setSpacing(24)
        side = QVBoxLayout()
        side.addWidget(section_title("Settings"))
        self.search = QLineEdit()
        self.search.setPlaceholderText("Find a setting")
        self.search.setAccessibleName("Find a setting")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._filter)
        side.addWidget(self.search)
        self.pages = QListWidget()
        self.pages.setAccessibleName("Groups of settings")
        self.pages.addItems(list(PAGES))
        self.pages.currentRowChanged.connect(self._choose)
        side.addWidget(self.pages, 1)
        self.developer = QCheckBox("Show developer settings")
        self.developer.toggled.connect(self._filter)
        side.addWidget(self.developer)
        frame = QWidget()
        frame.setLayout(side)
        side.setContentsMargins(0, 0, 0, 0)
        frame.setFixedWidth(232)
        outer.addWidget(frame)

        right = QVBoxLayout()
        outer.addLayout(right, 1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll = scroll
        right.addWidget(scroll, 1)
        content = QWidget()
        content.setMaximumWidth(760)
        scroll.setWidget(content)
        column = QVBoxLayout(content)
        column.setContentsMargins(0, 0, 12, 0)
        column.setSpacing(24)
        for page, groups in PAGES.items():
            for heading, path, sentence in groups:
                column.addWidget(self._group(page, heading, path, sentence))
        self.nothing = muted("No setting matches. Some settings are only shown to developers.")
        column.addWidget(self.nothing)
        column.addStretch(1)

        foot = QHBoxLayout()
        self.message = muted("")
        foot.addWidget(self.message, 1)
        self.undo_button = QPushButton("Undo changes")
        self.undo_button.clicked.connect(self.load_from_config)
        foot.addWidget(self.undo_button)
        self.save_button = QPushButton("Save")
        self.save_button.setObjectName("primary")
        self.save_button.clicked.connect(self.save)
        foot.addWidget(self.save_button)
        right.addLayout(foot)

    def _group(self, page: str, heading: str, path: str, sentence: str) -> QWidget:
        box = QWidget()
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        lay.addWidget(section_title(heading))
        if sentence:
            lay.addWidget(muted(sentence))
        if path == "llm":
            line = QHBoxLayout()
            self.llm_state = muted("")
            line.addWidget(self.llm_state, 1)
            self.llm_button = QPushButton("Check connection")
            self.llm_button.setToolTip("Asks the service below for its models. Nothing is saved")
            self.llm_button.clicked.connect(self.check_llm)
            line.addWidget(self.llm_button, 0, Qt.AlignmentFlag.AlignTop)
            lay.addLayout(line)
            self.llm_models = _Choices()
            self.llm_models.setAccessibleName("Models of this service")
            self.llm_models.activated.connect(self._use_model)
            self.llm_models.hide()
            lay.addWidget(self.llm_models)
        elif path == "voice":
            self.voice_state = muted("")
            lay.addWidget(self.voice_state)
        elif path == "perception":
            line = QHBoxLayout()
            self.sam_state = muted("")
            line.addWidget(self.sam_state, 1)
            self.sam_button = QPushButton("Load now")
            self.sam_button.clicked.connect(self.toggle_sam)
            line.addWidget(self.sam_button, 0, Qt.AlignmentFlag.AlignTop)
            lay.addLayout(line)
        grid = QGridLayout()
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(4)
        grid.setColumnMinimumWidth(0, 240)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 2)
        lay.addLayout(grid)
        defaults = AppConfig()
        section = get_path(defaults, path)
        parent, prefix = (section, f"{path}.") if is_dataclass(section) else (defaults, "")
        rows = []
        for f in fields(parent):
            value = getattr(parent, f.name)
            if not prefix and f.name != path or setting_level(parent, f.name) == "internal":
                continue
            if isinstance(value, dict) or is_dataclass(value):
                continue  # sections have their own group; mappings are edited in the file
            if isinstance(value, list) and any(not isinstance(v, str) for v in value):
                continue
            row = Row(prefix + f.name, f, value, self._changed)
            row.add_to(grid)
            self.rows[row.path] = row
            rows.append(row)
        self.groups.append(Group(page, box, rows))
        return box

    # -- what is shown --------------------------------------------------------- #

    def _choose(self, index: int) -> None:
        if index < 0:
            return
        self.search.blockSignals(True)
        self.search.clear()
        self.search.blockSignals(False)
        self._page = list(PAGES)[index]
        if self.pages.currentRow() != index:
            self.pages.setCurrentRow(index)
        self._filter()
        self.scroll.verticalScrollBar().setValue(0)

    def open_page(self, name: str) -> None:
        self._choose(list(PAGES).index(name))

    def _filter(self, *_: Any) -> None:
        words = self.search.text().lower().split()
        if words:
            self.pages.setCurrentRow(-1)  # the matches come from every page
        elif self.pages.currentRow() < 0:
            self.pages.setCurrentRow(list(PAGES).index(self._page))
            return
        page = self._page
        found = 0
        for group in self.groups:
            shown = 0
            for row in group.rows:
                visible = (row.level != "developer" or self.developer.isChecked()) and (
                    all(w in f"{group.page.lower()} {row.words}" for w in words) if words else group.page == page
                )
                row.set_visible(visible)
                shown += visible
            group.box.setVisible(bool(shown))
            found += shown
        self.nothing.setVisible(not found)

    # -- values ------------------------------------------------------------------ #

    def refresh(self) -> None:
        """The screen was opened: read the configuration again unless a person is editing."""
        if not self.changes()[0] and not self._saving:
            self.load_from_config()
        self.refresh_status()

    def load_from_config(self) -> None:
        self._loading = True
        for path, row in self.rows.items():
            row.show(get_path(self.app.config, path))
        self._loading = False
        self._changed()

    def changes(self) -> tuple[dict[str, Any], list[str]]:
        """The edited values, and the labels of the fields that hold something unusable."""
        edited, wrong = {}, []
        for path, row in self.rows.items():
            try:
                value = row.read()
            except ValueError:
                wrong.append(row.label)
                continue
            if value != row.shown:
                edited[path] = value
        return edited, wrong

    def _changed(self, *_: Any) -> None:
        if self._loading:
            return
        for row in self.rows.values():
            row.explain()
        edited, wrong = self.changes()
        if wrong:
            self.message.setText(f"Check {', '.join(wrong[:3])}{' and others' if len(wrong) > 3 else ''}.")
        elif edited:
            self.message.setText("1 change is not saved." if len(edited) == 1 else f"{len(edited)} changes not saved.")
        else:
            self.message.setText("")
        self.save_button.setEnabled(bool(edited) and not wrong and not self._saving)
        self.undo_button.setEnabled(bool(edited or wrong) and not self._saving)

    def build_config(self) -> AppConfig:
        """The configuration in use with the edited values.

        Only edited fields are written, so a robot or camera added meanwhile on another screen stays.
        """
        config = self.app.config.copy()
        for path, value in self.changes()[0].items():
            set_path(config, path, value)
        return AppConfig.from_dict(config.to_dict())  # the same checks as for the file

    def save(self) -> None:
        try:
            config = self.build_config()
        except Exception as exc:
            self.message.setText(f"Not saved: {exc}")
            return
        self._saving = True
        self.save_button.setEnabled(False)
        self.undo_button.setEnabled(False)
        self.message.setText("Saving")

        def done(result: dict[str, Any]) -> None:
            self._saving = False
            self.load_from_config()
            problems = result.get("errors") or []
            self.message.setText(f"Saved, with a problem: {'; '.join(problems)}" if problems else "Saved.")
            self.refresh_status()

        def failed(message: str) -> None:
            self._saving = False
            self._changed()
            self.message.setText(f"Not saved: {message}")

        self.runner.submit(lambda: self.app.replace_config(config, save=True), done, failed)

    # -- models --------------------------------------------------------------------- #

    def refresh_status(self) -> None:
        """Ask in the background: a server that does not answer takes seconds."""
        app = self.app

        def read() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
            return app.perception.status(), app.llm.status().get("provider", {}), app.voice.status()

        self.runner.submit(read, self._show_status, lambda message: self.sam_state.setText(f"Unknown. {message}"))

    def _show_status(self, states: tuple[dict[str, Any], dict[str, Any], dict[str, Any]]) -> None:
        sam, llm, voice = states
        self._sam_loaded = bool(sam.get("loaded"))
        words = (
            "Loaded." if self._sam_loaded else "Ready, not loaded yet." if sam.get("available") else "Not available."
        )
        if sam.get("available") and not sam.get("is_sam31"):
            words = f"{words} This is not SAM 3.1."
        reason = "" if sam.get("available") else str(sam.get("reason") or "")[:300]
        self.sam_state.setText(f"{words} {reason}".strip())
        self.sam_button.setText("Unload" if self._sam_loaded else "Load now")
        self.sam_button.setEnabled(bool(sam.get("available")))
        self.llm_state.setText(
            "Ready to use." if llm.get("configured") else str(llm.get("reason") or "No language model is set up.")
        )
        self.voice_state.setText("Ready." if voice.get("available") else f"Off. {voice.get('reason') or ''}".strip())

    def check_llm(self) -> None:
        """Ask the service in the form for its models, before anything is saved."""
        try:
            config = self.build_config().llm
        except Exception as exc:
            self.llm_state.setText(f"Not checked: {exc}")
            return
        self.llm_button.setEnabled(False)
        self.llm_state.setText("Asking the service")

        def ask() -> list[str]:
            provider = create_provider(config)
            if provider is None:
                raise LLMError("not_configured", "Choose a service first.")
            try:
                return provider.models()
            finally:
                provider.close()

        def done(models: list[str]) -> None:
            self.llm_button.setEnabled(True)
            self.llm_models.clear()
            self.llm_models.addItem("Choose a model")
            self.llm_models.addItems(models)
            self.llm_models.setCurrentIndex(max(0, self.llm_models.findText(config.model)))
            self.llm_models.setVisible(bool(models))
            count = "1 model" if len(models) == 1 else f"{len(models)} models"
            known = not config.model or config.model in models
            self.llm_state.setText(
                f"The service answers and offers {count}." + ("" if known else f" {config.model} is not one of them.")
            )

        def failed(message: str) -> None:
            self.llm_button.setEnabled(True)
            self.llm_models.hide()
            self.llm_state.setText(message.split(": ", 1)[-1])

        self.runner.submit(ask, done, failed)

    def _use_model(self, index: int) -> None:
        field = self.rows["llm.model"].field
        if index > 0 and isinstance(field, QLineEdit):
            field.setText(self.llm_models.itemText(index))

    def toggle_sam(self) -> None:
        perception, loaded = self.app.perception, self.sam_button.text() == "Unload"
        self.sam_button.setEnabled(False)
        self.sam_state.setText("Unloading" if loaded else "Loading. The first time can take minutes.")

        def failed(message: str) -> None:
            self.sam_button.setEnabled(True)
            self.sam_state.setText(f"{'Unloading' if loaded else 'Loading'} failed. {message}")

        self.runner.submit(
            perception.unload if loaded else perception.load, lambda _result: self.refresh_status(), failed
        )
