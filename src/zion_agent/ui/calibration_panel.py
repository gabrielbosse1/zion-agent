"""Calibration of one robot, step by step. The steps come from the robot's own procedure."""

from __future__ import annotations

import re
import time
from typing import Any

from PyQt6.QtCore import QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .widgets import TaskRunner, left_headers, muted, section_title

HOLD_THE_ARM = "Hold the arm before you start. Calibration turns its motors off, and an arm that is not held falls."


def in_window_words(prompt: str) -> str:
    """LeRobot's prompts are written for a terminal: name the button instead of the key."""
    return re.sub(r"\bpress enter\b[. ]*", "press Continue. ", prompt.strip(), flags=re.IGNORECASE).strip()


class CalibrationPanel(QWidget):
    """Runs ``app.calibrations`` for the robot that is shown."""

    finished = pyqtSignal(str)

    def __init__(self, app: Any, runner: TaskRunner, parent: QWidget | None = None):
        super().__init__(parent)
        self.app, self.runner = app, runner
        self.arm = ""
        self.name = ""
        self.running = False
        self._prompt_id = -1
        self._asking = False  # one request at a time: the robot answers them in order anyway
        self._build()
        self.timer = QTimer(self)
        self.timer.setInterval(200)
        self.timer.timeout.connect(self._poll)

    def _build(self) -> None:
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 12, 0, 0)
        box.setSpacing(12)
        self.title = section_title("")
        box.addWidget(self.title)
        self.text = QLabel()
        self.text.setWordWrap(True)
        self.text.setMaximumWidth(640)
        box.addWidget(self.text)
        self.reply = QLineEdit()
        self.reply.setMaximumWidth(320)
        self.reply.setAccessibleName("Answer")
        self.reply.returnPressed.connect(self.go_on)
        box.addWidget(self.reply)
        self.table = QTableWidget(0, 4)
        self.table.setAccessibleName("Positions of the joints")
        self.table.setHorizontalHeaderLabels(["Joint", "Lowest", "Now", "Highest"])
        self.table.verticalHeader().setVisible(False)
        left_headers(self.table)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setMaximumWidth(640)
        self.table.setMinimumHeight(240)
        box.addWidget(self.table)
        buttons = QHBoxLayout()
        self.main_button = QPushButton()
        self.main_button.setObjectName("primary")
        self.main_button.clicked.connect(self.go_on)
        buttons.addWidget(self.main_button)
        self.restore_button = QPushButton("Write the saved calibration to the motors")
        self.restore_button.setToolTip("For an arm whose motors were reset. The saved calibration does not change.")
        self.restore_button.clicked.connect(lambda: self.start(restore=True))
        buttons.addWidget(self.restore_button)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.cancel)
        buttons.addWidget(self.cancel_button)
        buttons.addStretch(1)
        box.addLayout(buttons)
        self.messages = muted("")
        self.messages.setMaximumWidth(640)
        box.addWidget(self.messages)
        box.addStretch(1)

    # -- what is shown ------------------------------------------------------ #

    def show_robot(self, arm: str, name: str, status: dict[str, Any], *, connected: bool, lerobot: bool) -> None:
        """Show a robot. A calibration that is running keeps its place on the screen."""
        if self.running and arm == self.arm:
            return
        self.arm, self.name, self.running = arm, name, False
        self.timer.stop()
        done = status["state"] == "ok"
        self.title.setText(f"{name} is calibrated" if done else f"Calibrate {name}")
        when = time.strftime("%d %B %Y, %H:%M", time.localtime(status["calibrated_at"] or 0))
        lines = [f"Last calibrated on {when}."] if done else [status["message"]]
        lines.append("Disconnect the robots to calibrate again." if connected else HOLD_THE_ARM)
        self.text.setText("\n\n".join(lines))
        self._show_controls("Calibrate again" if done else "Start calibration", running=False)
        self.main_button.setEnabled(not connected)
        self.restore_button.setVisible(done and lerobot and not connected)
        self.messages.setText("")
        self._resume()

    def _resume(self) -> None:
        """A calibration that was left running, by opening another robot, continues where it was."""
        arm = self.arm

        def done(state: dict[str, Any]) -> None:
            if arm == self.arm and state["status"] == "running":
                self._show_state(state)

        self.runner.submit(lambda: self.app.calibrations.state(arm), done, lambda _msg: None)

    def _show_controls(self, main: str, *, running: bool) -> None:
        self.main_button.setText(main)
        self.main_button.setEnabled(True)
        self.main_button.show()
        self.cancel_button.setVisible(running)
        self.restore_button.hide()
        self.reply.hide()
        self.table.hide()

    # -- steps -------------------------------------------------------------- #

    def start(self, *, restore: bool = False) -> None:
        arm = self.arm
        self.main_button.setEnabled(False)
        self.restore_button.setEnabled(False)
        self.text.setText("Starting. Keep holding the arm.")
        self._ask(lambda: self.app.calibrations.start(arm, restore=restore))

    def go_on(self) -> None:
        """The main button: start, answer the step on the screen, or finish recording."""
        if not self.running:
            self.start()
            return
        arm, prompt_id, text = self.arm, self._prompt_id, self.reply.text()
        self.main_button.setEnabled(False)
        self._ask(lambda: self.app.calibrations.answer(arm, prompt_id, text))

    def cancel(self) -> None:
        arm = self.arm
        self.cancel_button.setEnabled(False)
        self._ask(lambda: self.app.calibrations.cancel(arm))

    def _poll(self) -> None:
        if not self._asking:
            arm = self.arm
            self._ask(lambda: self.app.calibrations.state(arm))

    def _ask(self, call: Any) -> None:
        arm = self.arm
        self._asking = True

        def done(state: dict[str, Any]) -> None:
            self._asking = False
            if arm == self.arm:
                self._show_state(state)

        def failed(message: str) -> None:
            self._asking = False
            if arm == self.arm:
                self._stop("Not calibrated", message.split(": ", 1)[-1])

        self.runner.submit(call, done, failed)

    def _show_state(self, state: dict[str, Any]) -> None:
        if state["status"] != "running":
            if state["status"] == "done":
                note = " LeRobot has no calibration procedure for this robot." if state["procedure"] == "none" else ""
                self._stop(f"{self.name} is calibrated", f"You can let go of the arm once it rests.{note}")
                self.finished.emit(self.arm)
            elif state["status"] == "cancelled":
                self._stop("Cancelled", "Nothing was saved.")
            else:
                self._stop("Not calibrated", state["error"])
            return
        if not self.running or state["prompt_id"] != self._prompt_id:
            self._prompt_id, self.running = state["prompt_id"], True
            self.title.setText(f"Calibrating {self.name}")
            self._show_controls("Continue", running=True)
            self.reply.clear()
            self.reply.setVisible("type" in state["prompt"].lower())
            self.cancel_button.setEnabled(True)
            self.timer.start()
        if state["recording"]:
            self.text.setText("Move every joint through its whole range, slowly. Then choose Done.")
            self.main_button.setText("Done")
            self._show_table(state["table"])
        else:
            self.text.setText(in_window_words(state["prompt"]) or "Working. Keep holding the arm.")
            self.main_button.setVisible(bool(state["prompt"]))
        self.messages.setText("\n".join(state["messages"][-4:]))

    def _show_table(self, table: dict[str, list[float]]) -> None:
        self.table.setVisible(bool(table))
        self.table.setRowCount(len(table))
        for row, (joint, values) in enumerate(table.items()):
            for column, text in enumerate([joint.replace("_", " "), *(f"{v:.0f}" for v in values)]):
                self.table.setItem(row, column, QTableWidgetItem(text))

    def _stop(self, title: str, text: str) -> None:
        self.running = False
        self.timer.stop()
        self.title.setText(title)
        self.text.setText(text)
        self._show_controls("Start again", running=False)
        self.restore_button.setEnabled(True)
