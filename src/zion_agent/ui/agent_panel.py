"""Ask the model, see what it looked at and follow each step it takes."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtGui import QIcon, QImageReader, QPixmap
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QStackedLayout,
    QVBoxLayout,
    QWidget,
)

from . import theme
from .icons import icon
from .widgets import TaskRunner, elide, fmt_ts, muted, section_title

_WHO = {"ui": "You", "llm": "Agent", "python": "Script", "sandbox": "Script", "api": "Test program"}


@dataclass
class Step:
    """One line of the list: what happened, how it went and the pictures it produced."""

    state: str  # running | done | failed | person | answer | note | warning
    text: str
    detail: str = ""
    pictures: tuple[tuple[str, str], ...] = ()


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
        values.append(f"{key.replace('_', ' ')} {elide(' '.join(str(value).split()), 60)}")
    title = name.replace("_", " ").capitalize()
    return title + (": " + ", ".join(values[:6]) if values else "")


def result_pictures(data: dict[str, Any]) -> tuple[tuple[str, str], ...]:
    """The pictures a tool gave to the model, as (file, caption)."""
    summary = data.get("data_summary")
    if not isinstance(summary, dict):
        return ()
    refs, out = summary.get("llm_images"), []
    for ref in refs if isinstance(refs, list) else []:
        if isinstance(ref, dict) and ref.get("path"):
            camera = str(summary.get("camera_name") or summary.get("camera") or "")
            kind = "Objects found" if "overlay" in str(ref.get("kind")) else "Camera"
            out.append((str(ref["path"]), f"{kind}, {camera}" if camera else kind))
    return tuple(out)


def describe(event: Any) -> Step | None:
    """The step an event stands for, or nothing when it is not worth a line."""
    kind, data = event.kind, event.data or {}
    if kind == "agent.start":
        return Step("person", str(data.get("objective", "")))
    if kind == "agent.llm_response":
        reasoning = str(data.get("reasoning") or "")
        text = str(data.get("text") or "").strip()
        # The last answer has no tool calls and arrives again when the agent finishes.
        return Step("note", text, reasoning) if text and data.get("tool_calls") else None
    if kind == "agent.finish":
        text = str(data.get("final_text") or "").strip()
        reason = str(data.get("stop_reason") or "")
        if data.get("ok"):
            return Step("answer", text or "Finished without an answer.")
        if reason == "stop_requested":
            return Step("warning", "Stopped.")
        words = {"max_iterations": "Stopped at the step limit before finishing.", "llm_error": "The model failed."}
        return Step("failed", " ".join(filter(None, [words.get(reason, f"Ended: {reason}."), text])))
    if kind == "llm.error":
        return Step("failed", str((data.get("error") or {}).get("message") or "The model failed."))
    if kind in ("vla.finished", "vla.failed", "vla.timed_out", "vla.cancelled"):
        words = {
            "vla.finished": "The policy ended. The result is not verified yet.",
            "vla.failed": "The policy failed.",
            "vla.timed_out": "The policy ran out of time.",
            "vla.cancelled": "The policy was stopped.",
        }
        message = data.get("error") or data.get("message") or ""
        if isinstance(message, dict):
            message = message.get("message") or ""
        return Step("note" if kind == "vla.finished" else "warning", words[kind], str(message))
    if kind == "robot.emergency_stop":
        return Step("warning", f"Emergency stop: {data.get('arm_id') or 'robot'}")
    return None


class AskEdit(QPlainTextEdit):
    """Two lines of text. Enter sends, Shift and Enter starts a new line."""

    submitted = pyqtSignal()

    def keyPressEvent(self, event: Any) -> None:
        enter = event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
        if enter and not event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            self.submitted.emit()
        else:
            super().keyPressEvent(event)


class AgentPanel(QWidget):
    """The bottom of the main screen: the agent's pictures, its steps and the box to ask it something."""

    pictureChosen = pyqtSignal(str, str)
    settingsRequested = pyqtSignal()

    def __init__(self, app: Any, runner: TaskRunner, parent: QWidget | None = None):
        super().__init__(parent)
        self.app, self.runner = app, runner
        self.running = False
        self._stopping = False
        self._waiting: deque[tuple[str, QListWidgetItem, float]] = deque()  # tool calls without a result yet
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(0)
        split = QSplitter(Qt.Orientation.Horizontal)
        split.setChildrenCollapsible(False)
        split.setHandleWidth(12)
        split.addWidget(self._build_pictures())
        split.addWidget(self._build_steps())
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 1)
        split.setContentsMargins(12, 8, 12, 8)
        box.addWidget(split, 1)
        box.addWidget(self._build_ask())
        self.refresh()

    @staticmethod
    def _titled(title: str, message: str, view: QListWidget) -> tuple[QWidget, QStackedLayout]:
        """A list under its title, with a sentence in its place while it is empty."""
        panel = QWidget()
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        lay.addWidget(section_title(title))
        holder = QWidget()
        stack = QStackedLayout(holder)
        text = muted(message)
        text.setAlignment(Qt.AlignmentFlag.AlignTop)
        stack.addWidget(text)
        stack.addWidget(view)
        lay.addWidget(holder, 1)
        return panel, stack

    def _build_pictures(self) -> QWidget:
        self.pictures = QListWidget()
        self.pictures.setObjectName("pictures")
        self.pictures.setAccessibleName("Pictures the agent looked at")
        self.pictures.setViewMode(QListWidget.ViewMode.IconMode)
        self.pictures.setMovement(QListWidget.Movement.Static)
        self.pictures.setFlow(QListWidget.Flow.LeftToRight)
        self.pictures.setWrapping(False)
        self.pictures.setUniformItemSizes(True)
        self.pictures.setIconSize(QSize(148, 111))
        self.pictures.setGridSize(QSize(160, 136))
        self.pictures.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.pictures.itemActivated.connect(self._choose_picture)
        self.pictures.itemClicked.connect(self._choose_picture)
        panel, self._pictures_stack = self._titled(
            "What the agent saw",
            "Each picture the agent takes appears here, newest first. Select one to see it large.",
            self.pictures,
        )
        return panel

    def _build_steps(self) -> QWidget:
        self.steps = QListWidget()
        self.steps.setObjectName("steps")
        self.steps.setAccessibleName("Steps of the agent")
        self.steps.setWordWrap(True)
        self.steps.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.steps.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.steps.itemActivated.connect(self._choose_step)
        self.steps.itemClicked.connect(self._choose_step)
        panel, self._steps_stack = self._titled(
            "What the agent did",
            "Ask something below, for example: What is on the table? "
            "Answers and every tool the agent uses are listed here.",
            self.steps,
        )
        return panel

    def _build_ask(self) -> QWidget:
        bar = QFrame()
        bar.setObjectName("askbar")
        lay = QVBoxLayout(bar)
        lay.setContentsMargins(12, 8, 12, 8)
        lay.setSpacing(6)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.ask = AskEdit()
        self.ask.setObjectName("ask")
        self.ask.setAccessibleName("Ask the agent, or tell it what to do")
        self.ask.setPlaceholderText("Ask about what the robot sees, or describe a task")
        self.ask.setTabChangesFocus(True)
        self.ask.setFixedHeight(48)
        self.ask.submitted.connect(self.send)
        self.ask.textChanged.connect(self._update_buttons)
        row.addWidget(self.ask, 1)
        self.send_button = QPushButton("Ask")
        self.send_button.setObjectName("primary")
        self.send_button.setMinimumWidth(96)
        self.send_button.setMinimumHeight(36)
        self.send_button.clicked.connect(self.send)
        row.addWidget(self.send_button)
        self.stop_button = QPushButton("Stop agent")
        self.stop_button.setToolTip("Stop the agent and the motion. The robot holds its pose.")
        self.stop_button.setMinimumHeight(36)
        self.stop_button.clicked.connect(self.stop)
        self.stop_button.hide()
        row.addWidget(self.stop_button)
        lay.addLayout(row)
        options = QHBoxLayout()
        options.setSpacing(16)
        self.may_move = QCheckBox("Let the agent move the robot")
        self.may_move.setToolTip("Off: the agent can only look and answer.")
        self.may_move.toggled.connect(self._update_buttons)
        options.addWidget(self.may_move)
        self.policy_label = QLabel("Policy")
        self.policy = QComboBox()
        self.policy.setAccessibleName("Learned policy the agent may use")
        self.policy.setToolTip("The learned policy the agent uses when it hands over a movement.")
        self.policy.activated.connect(self._choose_policy)
        policy_row = QHBoxLayout()
        policy_row.setSpacing(6)
        policy_row.addWidget(self.policy_label)
        policy_row.addWidget(self.policy)
        options.addLayout(policy_row)
        options.addStretch(1)
        self.status = muted("", wrap=False)
        options.addWidget(self.status)
        self.settings_button = QPushButton("Choose a model")
        self.settings_button.clicked.connect(self.settingsRequested)
        options.addWidget(self.settings_button)
        lay.addLayout(options)
        return bar

    # -- state ------------------------------------------------------------ #

    def refresh(self) -> None:
        """Show the configured model and policies. Called when settings or the robot change."""
        provider = self.app.llm.status().get("provider") or {}
        self.has_model = bool(self.app.llm.provider is not None)
        self.settings_button.setVisible(not self.has_model)
        self._model = str(provider.get("model") or provider.get("name") or "")
        status = self.app.vla.status()
        policies = status.get("policies") or []
        self.policy.blockSignals(True)
        self.policy.clear()
        for entry in policies:
            self.policy.addItem(entry["name"], entry["name"])
            if entry.get("selected"):
                self.policy.setCurrentIndex(self.policy.count() - 1)
        self.policy.blockSignals(False)
        shown = bool(policies) and status.get("configured_backend") in ("lerobot", "remote")
        self.policy.setVisible(shown)
        self.policy_label.setVisible(shown)
        self._update_buttons()

    def robot_changed(self) -> None:
        """Moving is on for a simulation. For a real robot a person switches it on each time."""
        self.may_move.setChecked(getattr(self.app.robot, "kind", "") == "simulation")
        self.refresh()

    def _update_buttons(self) -> None:
        moving = self.may_move.isChecked()
        self.send_button.setText("Start" if moving else "Ask")
        self.send_button.setVisible(not self.running)
        self.send_button.setEnabled(self.has_model and bool(self.ask.toPlainText().strip()))
        self.stop_button.setVisible(self.running)
        self.stop_button.setEnabled(not self._stopping)
        self.may_move.setEnabled(not self.running)
        self.policy.setEnabled(not self.running)
        if not self.has_model:
            text = "No language model is set, so the agent cannot answer."
        elif self._stopping:
            text = "Stopping after the current step"
        elif self.running:
            text = f"{self._model} is working"
        else:
            text = self._model
        self.status.setText(text)

    def _choose_policy(self, index: int) -> None:
        try:
            self.app.vla.select_policy(str(self.policy.itemData(index)))
        except Exception as exc:
            self.add_step(Step("failed", f"The policy was not changed. {exc}"))
        self.refresh()

    # -- asking ----------------------------------------------------------- #

    def send(self) -> None:
        text = self.ask.toPlainText().strip()
        if not text or self.running or not self.has_model:
            return
        self.running, self._stopping = True, False
        look_only = not self.may_move.isChecked()
        self.ask.clear()
        self._update_buttons()

        def ended(result: Any) -> None:
            self.running = self._stopping = False
            self._update_buttons()
            if getattr(result, "stop_reason", "") in ("busy", "invalid_objective"):
                self.add_step(Step("failed", str((result.error or {}).get("message", ""))))
                self.ask.setPlainText(text)

        def failed(message: str) -> None:
            self.running = self._stopping = False
            self._update_buttons()
            self.add_step(Step("failed", message))
            self.ask.setPlainText(text)

        self.runner.submit(lambda: self.app.run_agent(text, look_only=look_only), ended, failed)

    def stop(self) -> None:
        self._stopping = True
        self._update_buttons()
        self.runner.submit(
            self.app.stop_agent, None, lambda message: self.add_step(Step("failed", f"Stop failed. {message}"))
        )

    # -- events ----------------------------------------------------------- #

    def on_event(self, event: Any) -> None:
        data = event.data or {}
        if event.kind == "tool.call":
            origin = str(data.get("origin") or "")
            who = _WHO.get(origin, origin.replace("_", " ").capitalize())
            title = tool_title(str(data.get("tool")), data.get("arguments"))
            text = title if origin == "llm" else f"{who}: {title}"
            item = self.add_step(Step("running", text))
            self._waiting.append((str(data.get("tool")), item, event.ts))
            while len(self._waiting) > 50:
                self._waiting.popleft()
        elif event.kind == "tool.result":
            self._finish_tool(data)
        else:
            step = describe(event)
            if step is not None:
                self.add_step(step, event.ts)

    def _finish_tool(self, data: dict[str, Any]) -> None:
        match = next((w for w in self._waiting if w[0] == data.get("tool")), None)
        pictures = result_pictures(data)
        if match is not None:
            self._waiting.remove(match)
            item = match[1]
            ok = bool(data.get("ok"))
            error = "" if ok else str((data.get("error") or {}).get("message") or "It failed.")
            text = str(item.data(Qt.ItemDataRole.UserRole + 1))
            self._fill(item, Step("done" if ok else "failed", f"{text}. {error}" if error else text, "", pictures))
            seconds = float(data.get("duration_ms") or 0) / 1000
            item.setToolTip(f"{fmt_ts(match[2])}, took {seconds:.1f} s")
        for path, caption in pictures:
            self.add_picture(path, caption)

    @staticmethod
    def _fill(item: QListWidgetItem, step: Step) -> None:
        colours = {"failed": theme.DANGER, "warning": theme.WARN, "done": theme.OK, "running": theme.MUTED}
        item.setIcon(icon(step.state, colours.get(step.state, theme.TEXT)))
        words = {"running": " (running)", "failed": " (failed)"}
        item.setText(step.text)
        item.setData(Qt.ItemDataRole.AccessibleTextRole, step.text + words.get(step.state, ""))
        item.setData(Qt.ItemDataRole.UserRole, step.pictures)
        item.setData(Qt.ItemDataRole.UserRole + 1, step.text)
        if step.state in ("person", "answer"):
            font = item.font()
            font.setBold(True)
            item.setFont(font)

    def add_step(self, step: Step, ts: float | None = None) -> QListWidgetItem:
        bar = self.steps.verticalScrollBar()
        at_end = bar is None or bar.value() >= bar.maximum() - 4  # do not pull a reader away from an older step
        item = QListWidgetItem()
        self._fill(item, step)
        item.setToolTip(f"{fmt_ts(ts or time.time())}" + (f"\n{step.detail}" if step.detail else ""))
        self.steps.addItem(item)
        while self.steps.count() > self.app.config.ui.step_history:
            old = self.steps.takeItem(0)
            self._waiting = deque(w for w in self._waiting if w[1] is not old)
        self._steps_stack.setCurrentIndex(1)
        if at_end:
            self.steps.scrollToBottom()
        return item

    def add_picture(self, path: str, caption: str) -> None:
        if not Path(path).is_file():
            return
        reader = QImageReader(path)
        size = reader.size()
        if size.isValid():  # decode small: the full picture is read only when someone opens it
            reader.setScaledSize(size.scaled(QSize(296, 222), Qt.AspectRatioMode.KeepAspectRatio))
        image = reader.read()
        if image.isNull():
            return
        item = QListWidgetItem(QIcon(QPixmap.fromImage(image)), caption)
        item.setData(Qt.ItemDataRole.UserRole, path)
        item.setToolTip(f"{caption}\n{fmt_ts(time.time())}")
        self.pictures.insertItem(0, item)
        while self.pictures.count() > self.app.config.ui.picture_history:
            self.pictures.takeItem(self.pictures.count() - 1)
        self._pictures_stack.setCurrentIndex(1)

    def clear_pictures(self) -> None:
        """After a reset or a new scene the old pictures show something that is not there any more."""
        self.pictures.clear()
        self._pictures_stack.setCurrentIndex(0)

    def _choose_picture(self, item: QListWidgetItem) -> None:
        self.pictureChosen.emit(str(item.data(Qt.ItemDataRole.UserRole)), item.text())

    def _choose_step(self, item: QListWidgetItem) -> None:
        for path, caption in item.data(Qt.ItemDataRole.UserRole) or ():
            self.pictureChosen.emit(path, caption)
            break
