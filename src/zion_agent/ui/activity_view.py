"""What happened and what is planned: the agent's steps, the log of every event and the task summary."""

from __future__ import annotations

import time
from typing import Any

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..events import Event
from ..todo import TodoError
from ..wording import tool_title
from . import theme
from .agent_panel import describe, who
from .widgets import TaskRunner, code_view, elide, fmt_ts, json_pretty, left_headers, muted, section_title

ROWS = 300  # events in the table
# Filter: the start of the event's kind; "!" keeps only problems.
FILTERS = {
    "Everything": "",
    "Tools": "tool.",
    "Robots": "robot.",
    "Policies": "vla.",
    "Objects found": "perception.",
    "Plan": "todo.",
    "Scripts": "python.",
    "Problems": "!",
}
_STATES = {
    "pending": "Open",
    "in_progress": "Working",
    "failed": "Failed",
    "blocked": "Blocked",
    "cancelled": "Cancelled",
}


def step_state(task: dict[str, Any]) -> str:
    """The state of a step in words. A finished step says whether somebody checked it."""
    if task["status"] != "completed":
        return _STATES.get(task["status"], task["status"])
    return {"verified": "Done, checked", "failed": "Done, check failed", "not_required": "Done"}.get(
        task["verification_status"], "Done, not checked"
    )


def is_problem(event: dict[str, Any]) -> bool:
    data, kind = event.get("data") or {}, event["kind"]
    return data.get("ok") is False or kind.endswith((".error", ".failed", ".timed_out", ".emergency_stop"))


_WORDS = {"ui.ready": "The window opened", "simulation.changed": "The simulation or robot changed"}


def event_text(event: dict[str, Any]) -> str:
    """One event as a sentence."""
    kind, data = event["kind"], event.get("data") or {}
    if kind == "tool.call":
        return f"{who(str(data.get('origin') or ''))}: {tool_title(str(data.get('tool')), data.get('arguments'))}"
    if kind == "tool.result":
        name = tool_title(str(data.get("tool")))
        if data.get("ok"):
            return f"{name} finished in {float(data.get('duration_ms') or 0) / 1000:.1f} s"
        return f"{name} failed. {(data.get('error') or {}).get('message') or ''}"
    step = describe(Event(kind=kind, data=data, source=str(event.get("source") or "")))
    if step is not None:
        return step.text
    task = data.get("task")
    detail = task.get("title") if isinstance(task, dict) else task
    error = data.get("error")
    detail = detail or data.get("message") or (error.get("message") if isinstance(error, dict) else error)
    detail = detail or data.get("objective") or data.get("robot_id") or ""
    title = _WORDS.get(kind) or kind.replace(".", " ").replace("_", " ").capitalize()
    return f"{title}{f': {detail}' if detail else ''}"


class ActivityView(QWidget):
    def __init__(self, app: Any, runner: TaskRunner, parent: QWidget | None = None):
        super().__init__(parent)
        self.app, self.runner = app, runner
        self._events: list[dict[str, Any]] = []
        self._new = True
        self._reading = False
        self._build()
        self.refresh_plan()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(500)

    # -- layout ---------------------------------------------------------------- #

    def _build(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 12)
        split = QSplitter(Qt.Orientation.Horizontal)
        split.setChildrenCollapsible(False)
        root.addWidget(split)

        plan = QWidget()
        left = QVBoxLayout(plan)
        left.setContentsMargins(0, 0, 12, 0)
        left.setSpacing(8)
        left.addWidget(section_title("Plan"))
        self.objective = muted("")
        left.addWidget(self.objective)
        self.tree = QTreeWidget()
        self.tree.setAccessibleName("Steps of the plan")
        self.tree.setHeaderLabels(["Step", "State"])
        self.tree.header().setStretchLastSection(False)
        self.tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.tree.header().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.tree.itemSelectionChanged.connect(self._selected)
        left.addWidget(self.tree, 1)
        self.step_note = muted("")
        left.addWidget(self.step_note)
        row = QHBoxLayout()
        self.new_step = QLineEdit()
        self.new_step.setPlaceholderText("New step")
        self.new_step.setAccessibleName("New step")
        self.new_step.returnPressed.connect(self.add_step)
        row.addWidget(self.new_step, 1)
        self.add_button = QPushButton("Add")
        self.add_button.clicked.connect(self.add_step)
        row.addWidget(self.add_button)
        self.change_button = QPushButton("Change step")
        menu = QMenu(self.change_button)
        for text, action in (
            ("Start", "start"),
            ("Done, and I checked it", "checked"),
            ("Done, not checked", "done"),
            ("Failed", "fail"),
            ("Open again", "reopen"),
            ("Move up", "up"),
            ("Move down", "down"),
            ("Delete", "delete"),
        ):
            menu.addAction(text, lambda a=action: self.change_step(a))
        self.change_button.setMenu(menu)
        row.addWidget(self.change_button)
        left.addLayout(row)
        split.addWidget(plan)

        self.tabs = QTabWidget()
        log = QWidget()
        lay = QVBoxLayout(log)
        lay.setContentsMargins(0, 12, 0, 0)
        lay.setSpacing(8)
        row = QHBoxLayout()
        self.filter = QComboBox()
        self.filter.setAccessibleName("Kind of event")
        self.filter.addItems(list(FILTERS))
        self.filter.currentIndexChanged.connect(self.read_log)
        row.addWidget(self.filter)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Find in the log")
        self.search.setAccessibleName("Find in the log")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self.read_log)
        row.addWidget(self.search, 1)
        lay.addLayout(row)
        middle = QSplitter(Qt.Orientation.Vertical)
        middle.setChildrenCollapsible(False)
        self.table = QTableWidget(0, 2)
        self.table.setAccessibleName("Log")
        self.table.setHorizontalHeaderLabels(["Time", "What happened"])
        self.table.verticalHeader().hide()
        self.table.setShowGrid(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        left_headers(self.table)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.itemSelectionChanged.connect(self._show_event)
        middle.addWidget(self.table)
        self.detail = code_view(min_height=80)
        self.detail.setAccessibleName("The whole event")
        self.detail.setPlaceholderText("Choose an event to see all of it.")
        middle.addWidget(self.detail)
        middle.setSizes([420, 160])
        lay.addWidget(middle, 1)
        self.log_note = muted("")
        lay.addWidget(self.log_note)
        self.tabs.addTab(log, "Log")

        memory = QWidget()
        lay = QVBoxLayout(memory)
        lay.setContentsMargins(0, 12, 0, 0)
        lay.setSpacing(8)
        lay.addWidget(muted("In a long task the model gets this summary instead of every event."))
        self.summary = code_view()
        self.summary.setAccessibleName("Summary for the model")
        lay.addWidget(self.summary, 1)
        row = QHBoxLayout()
        self.summary_note = muted("")
        row.addWidget(self.summary_note, 1)
        self.compact_button = QPushButton("Summarise older events now")
        self.compact_button.clicked.connect(self.compact)
        row.addWidget(self.compact_button)
        lay.addLayout(row)
        self.tabs.addTab(memory, "What the model remembers")
        self.tabs.currentChanged.connect(lambda _index: self.refresh_summary())
        split.addWidget(self.tabs)
        split.setSizes([360, 680])

    # -- refresh ------------------------------------------------------------------ #

    def refresh(self) -> None:
        self.refresh_plan()
        self.refresh_summary()
        self.read_log()

    def on_event(self, event: Any) -> None:
        """Remember that the log has something new. The table is read again at most twice a second."""
        self._new = True
        if event.kind.startswith("todo."):
            self.refresh_plan()

    def _tick(self) -> None:
        if self._new and self.isVisible() and not self.table.selectedItems():
            self.read_log()

    # -- plan ------------------------------------------------------------------------ #

    def refresh_plan(self) -> None:
        todos = self.app.todo_manager
        objective, chosen = todos.get_objective(), self.chosen_step()
        self.objective.setText(objective or "No task yet. Ask the agent on the Operate screen.")
        self.tree.blockSignals(True)
        self.tree.clear()

        def add(tasks: list[dict[str, Any]], parent: Any) -> None:
            for task in tasks:
                item = QTreeWidgetItem(parent, [task["title"], step_state(task)])
                item.setData(0, Qt.ItemDataRole.UserRole, task)
                item.setToolTip(0, "\n".join(filter(None, [task["title"], task.get("description")])))
                if task["status"] == "failed":
                    item.setForeground(1, QColor(theme.DANGER))
                add(task.get("children", []), item)
                if chosen and task["id"] == chosen["id"]:
                    self.tree.setCurrentItem(item)

        add(todos.tree(include_completed=True), self.tree)
        self.tree.expandAll()
        self.tree.blockSignals(False)
        self._selected()

    def chosen_step(self) -> dict[str, Any] | None:
        item = self.tree.currentItem()
        return item.data(0, Qt.ItemDataRole.UserRole) if item is not None and item.isSelected() else None

    def _selected(self) -> None:
        step = self.chosen_step()
        self.change_button.setEnabled(step is not None)
        error = str((step or {}).get("last_error") or "")
        self.step_note.setText(f"Last problem: {error}" if error else "")
        self.step_note.setVisible(bool(error))

    def add_step(self) -> None:
        """Add a step, inside the chosen one if there is one."""
        title, parent = self.new_step.text().strip(), self.chosen_step()
        if not title:
            self.new_step.setFocus()
            return
        self._change("added", lambda: self.app.todo_manager.add_task(title, parent_id=parent["id"] if parent else None))
        self.new_step.clear()

    def change_step(self, action: str) -> None:
        step, todos = self.chosen_step(), self.app.todo_manager
        if step is None:
            return
        tid = step["id"]
        if action == "delete":
            text = f"Delete “{elide(step['title'], 80)}” and the steps inside it?"
            if QMessageBox.question(self, "Delete step", text) != QMessageBox.StandardButton.Yes:
                return
        note = "By a person in the window"
        done = {
            "start": ("started", lambda: todos.start_task(tid)),
            "checked": ("completed", lambda: todos.complete_task(tid, verified=True, verification_note=note)),
            "done": ("completed", lambda: todos.complete_task(tid, verified=False, verification_note=note)),
            "fail": ("failed", lambda: todos.fail_task(tid, "Marked as failed by a person")),
            "reopen": ("reopened", lambda: todos.reopen_task(tid, "Opened again by a person")),
            "up": ("moved", lambda: todos.move(tid, "up")),
            "down": ("moved", lambda: todos.move(tid, "down")),
            "delete": ("deleted", lambda: todos.delete_task(tid, recursive=True)),
        }
        self._change(*done[action], fallback=step)

    def _change(self, word: str, act: Any, fallback: dict[str, Any] | None = None) -> None:
        try:
            result = act()
        except TodoError as exc:
            self.step_note.setText(exc.message)
            self.step_note.show()
            return
        task = result if isinstance(result, dict) and "title" in result else fallback
        self.app.events.publish(
            Event(
                kind=f"todo.{word}",
                data={"action": word, "task": task},
                source="todo",
                session_id=self.app.session_id,
            )
        )
        self.refresh_plan()

    # -- log ---------------------------------------------------------------------------- #

    def read_log(self, *_: Any) -> None:
        if self._reading:
            self._new = True
            return
        self._reading, self._new = True, False
        prefix, search = FILTERS[self.filter.currentText()], self.search.text().strip()
        store = self.app.event_store

        def read() -> list[dict[str, Any]]:
            if prefix != "!":
                return list(store.query(kind_prefix=prefix or None, search=search or None, limit=ROWS, ascending=False))
            events = store.query(search=search or None, limit=ROWS * 20, ascending=False)
            return [e for e in events if is_problem(e)][:ROWS]

        def done(events: list[dict[str, Any]]) -> None:
            self._reading = False
            if (prefix, search) != (FILTERS[self.filter.currentText()], self.search.text().strip()):
                self.read_log()
                return
            self._show_log(events)

        def failed(message: str) -> None:
            self._reading = False
            self.log_note.setText(f"The log cannot be read. {message}")

        self.runner.submit(read, done, failed)

    def _show_log(self, events: list[dict[str, Any]]) -> None:
        chosen = self._chosen_event()
        self._events = events
        self.table.blockSignals(True)
        self.table.clearSelection()
        self.table.setRowCount(len(events))
        for row, event in enumerate(events):
            text = " ".join(event_text(event).split())
            for column, value in enumerate((fmt_ts(event["ts"]), elide(text, 300))):
                item = QTableWidgetItem(value)
                if is_problem(event):
                    item.setForeground(QColor(theme.DANGER))
                self.table.setItem(row, column, item)
            if chosen and chosen["seq"] == event["seq"]:
                self.table.selectRow(row)
        self.table.blockSignals(False)
        if not events:
            narrowed = self.search.text().strip() or self.filter.currentIndex() > 0
            self.log_note.setText("Nothing matches." if narrowed else "Nothing has happened yet.")
        else:
            self.log_note.setText(f"The newest {ROWS} are shown." if len(events) == ROWS else "")

    def _chosen_event(self) -> dict[str, Any] | None:
        rows = self.table.selectionModel().selectedRows()
        return self._events[rows[0].row()] if rows and rows[0].row() < len(self._events) else None

    def _show_event(self) -> None:
        event = self._chosen_event()
        self.detail.setPlainText(json_pretty(event, limit=30_000) if event else "")

    # -- summary -------------------------------------------------------------------------- #

    def refresh_summary(self) -> None:
        if self.tabs.currentIndex() != 1:
            return
        manager = self.app.context_manager
        self.summary.setPlainText(manager.summary_text())
        self.summary_note.setText(f"About {manager.estimated_tokens()} tokens, estimated from its length.")

    def compact(self) -> None:
        self.compact_button.setEnabled(False)
        started = time.monotonic()

        def done(record: dict[str, Any]) -> None:
            self.compact_button.setEnabled(True)
            keys = ("events_compacted", "tokens_before", "tokens_after")
            data = {"compaction_id": record["id"], "trigger": "manual", **{k: record[k] for k in keys}}
            data["duration_s"] = round(time.monotonic() - started, 3)
            self.app.events.publish(
                Event(kind="context.compacted", data=data, source="context", session_id=self.app.session_id)
            )
            self.refresh_summary()

        def failed(message: str) -> None:
            self.compact_button.setEnabled(True)
            self.summary_note.setText(f"The summary failed. {message}")

        self.runner.submit(lambda: self.app.context_manager.compact("manual"), done, failed)
