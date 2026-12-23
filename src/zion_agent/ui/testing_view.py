"""Testing models: run a task and check it, do the model's work by hand, review samples, connect a program."""

from __future__ import annotations

import time
from typing import Any

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .model_view import ModelView
from .widgets import TaskRunner, code_view, elide, facts, fmt_duration, json_pretty, muted, section_title

RESULTS = {
    "success": "Done",
    "successful_with_recovery": "Done, after a mistake it corrected",
    "partial_success": "Partly done",
    "failure": "Not done",
    "safety_refusal": "Stopped by a safety limit",
    "infrastructure_failure": "The test could not run",
    "inconclusive": "Not clear",
}
CONFIRMED = {
    "confirmed_successful": "Done",
    "successful_with_recovery": "Done, after a mistake",
    "partial_success": "Partly done",
    "partially_successful": "Partly done",
    "failed": "Not done",
    "unsafe": "Unsafe",
    "inconclusive": "Not clear",
}
REVIEWS = {"unreviewed": "Not yet", "approved": "Approved", "rejected": "Rejected", "corrected": "Corrected"}


def result_text(record: dict[str, Any]) -> str:
    """The result of a test in sentences: each check, then what went wrong first."""
    check = record.get("verification") or {}
    lines = [
        f"{'Passed' if c.get('passed') else 'Not passed'}: {c.get('description') or c.get('id')}"
        for c in check.get("checks") or []
    ]
    error = record.get("error")
    reason = check.get("reason") or (error.get("message") if isinstance(error, dict) else error)
    if reason:
        lines.append(str(reason))
    findings = (record.get("diagnosis") or {}).get("findings") or []
    if findings and record.get("classification") not in ("success", "successful_with_recovery"):
        lines.append(f"First problem: {findings[0].get('message')}")
    return "\n".join(lines)


class TestingView(QWidget):
    __test__ = False

    def __init__(self, app: Any, runner: TaskRunner, parent: QWidget | None = None):
        super().__init__(parent)
        self.app, self.runner, self.manager = app, runner, app.testing
        self._running = False
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 12)
        root.setSpacing(8)
        root.addWidget(section_title("Testing"))
        self.tabs = QTabWidget()
        self.model = ModelView(app, runner)
        self.tabs.addTab(self._tasks_tab(), "Test the model")
        self.tabs.addTab(self.model, "Be the model")
        self.tabs.addTab(self._samples_tab(), "Training samples")
        self.tabs.addTab(self._program_tab(), "Test program")
        self.tabs.currentChanged.connect(lambda _i: self.refresh())
        root.addWidget(self.tabs, 1)
        self.refresh()

    def refresh(self) -> None:
        self.refresh_tasks()
        self.refresh_samples()
        self._show_program(self.manager.api_status())
        if self.tabs.currentWidget() is self.model:
            self.model.refresh()

    # -- test the model ----------------------------------------------------------- #

    def _tasks_tab(self) -> QWidget:
        split = QSplitter(Qt.Orientation.Horizontal)
        split.setChildrenCollapsible(False)
        side = QWidget()
        left = QVBoxLayout(side)
        left.setContentsMargins(0, 12, 12, 0)
        left.setSpacing(8)
        self.tasks = QListWidget()
        self.tasks.setAccessibleName("Tasks")
        self.tasks.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.tasks.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.tasks.currentItemChanged.connect(lambda *_: self._show_task())
        left.addWidget(self.tasks, 1)
        split.addWidget(side)
        main = QWidget()
        lay = QVBoxLayout(main)
        lay.setContentsMargins(0, 12, 0, 0)
        lay.setSpacing(8)
        self.task_title = section_title("")
        self.task_title.setWordWrap(True)
        lay.addWidget(self.task_title)
        self.task_text = muted("")
        lay.addWidget(self.task_text)
        self.task_checks = muted("")
        lay.addWidget(self.task_checks)
        row = QHBoxLayout()
        row.addWidget(muted("Steps", wrap=False))
        self.steps = QSpinBox()
        self.steps.setAccessibleName("Steps the model may take")
        self.steps.setRange(1, 1000)
        self.steps.setValue(self.app.config.testing.max_steps)
        row.addWidget(self.steps)
        row.addWidget(muted("Attempts", wrap=False))
        self.attempts = QSpinBox()
        self.attempts.setAccessibleName("Attempts")
        self.attempts.setRange(1, 5)
        self.attempts.setToolTip("Tries again after a failure, from the start of the simulation.")
        row.addWidget(self.attempts)
        self.record = QCheckBox("Record an episode")
        row.addWidget(self.record)
        row.addStretch(1)
        self.run_button = QPushButton("Run test")
        self.run_button.setObjectName("primary")
        self.run_button.clicked.connect(self.run_test)
        row.addWidget(self.run_button)
        lay.addLayout(row)
        self.provider = muted("")
        lay.addWidget(self.provider)
        self.result = section_title("")
        lay.addWidget(self.result)
        self.result_note = muted("")
        lay.addWidget(self.result_note)
        self.result_detail = code_view()
        self.result_detail.setAccessibleName("The whole result")
        self.result_detail.hide()
        lay.addWidget(self.result_detail, 1)
        self.detail_button = QPushButton("Show the whole result")
        self.detail_button.setCheckable(True)
        self.detail_button.toggled.connect(self.result_detail.setVisible)
        self.detail_button.hide()
        lay.addWidget(self.detail_button, 0, Qt.AlignmentFlag.AlignLeft)
        lay.addStretch(0)
        lay.setAlignment(Qt.AlignmentFlag.AlignTop)
        split.addWidget(main)
        split.setSizes([300, 740])
        return split

    def refresh_tasks(self) -> None:
        old = self.task()
        tasks = sorted(self.manager.list_scenarios(), key=lambda t: (not t["available"], t["name"]))
        self.tasks.blockSignals(True)
        self.tasks.clear()
        for task in tasks:
            item = QListWidgetItem(task["name"] + ("" if task["available"] else "\nNot possible yet"))
            item.setData(Qt.ItemDataRole.UserRole, task)
            self.tasks.addItem(item)
            if old and old["id"] == task["id"]:
                self.tasks.setCurrentItem(item)
        if self.tasks.currentRow() < 0:
            self.tasks.setCurrentRow(0)
        self.tasks.blockSignals(False)
        self._show_task()

    def task(self) -> dict[str, Any] | None:
        item = self.tasks.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item is not None else None

    def choose_task(self, task_id: str) -> None:
        for row in range(self.tasks.count()):
            item = self.tasks.item(row)
            if item is not None and item.data(Qt.ItemDataRole.UserRole)["id"] == task_id:
                self.tasks.setCurrentItem(item)

    def _show_task(self) -> None:
        task, provider = self.task(), self.app.llm.provider
        if task is None:
            return
        self.task_title.setText(task["name"])
        self.task_text.setText(task["objective"] if task["available"] else task["unavailable_reason"])
        checks = "\n".join(f"{c['description']}" for c in task.get("criteria") or [])
        self.task_checks.setText(f"It counts as done when:\n{checks}" if checks and task["available"] else "")
        self.task_checks.setVisible(bool(self.task_checks.text()))
        if provider is None:
            self.provider.setText("No language model is connected. Choose one in Settings.")
        else:
            self.provider.setText(f"Tests {provider.name}. The simulation starts again before the test.")
        self.run_button.setEnabled(bool(task["available"]) and provider is not None and not self._running)

    def run_test(self) -> None:
        task = self.task()
        if task is None:
            return
        steps, attempts, record = self.steps.value(), self.attempts.value(), self.record.isChecked()
        self._running = True
        self.run_button.setEnabled(False)
        self.result.setText("Running")
        self.result_note.setText("The steps appear on the Operate and Activity screens.")
        started = time.monotonic()

        def run() -> dict[str, Any]:
            if attempts == 1:
                return dict(self.manager.evaluate_scenario(task["id"], max_iterations=steps, record_episode=record))
            return dict(
                self.manager.run_evaluation_loop(
                    task["id"], max_attempts=attempts, max_iterations=steps, record_episode=record
                )
            )

        def done(result: dict[str, Any]) -> None:
            self._running = False
            tries = result.get("attempts") if isinstance(result.get("attempts"), list) else None
            last = tries[-1] if tries else result
            kind = str(result.get("final_classification") or last.get("classification"))
            words = f"{RESULTS.get(kind, kind)}: {task['name']}"
            self.result.setText(words + (f", after {len(tries)} attempts" if tries else ""))
            took = f"Took {fmt_duration(time.monotonic() - started)}."
            self.result_note.setText("\n".join(filter(None, [result_text(last), took])))
            self.result_detail.setPlainText(json_pretty(result, limit=200_000))
            self.detail_button.show()
            self.refresh()

        def failed(message: str) -> None:
            self._running = False
            self.result.setText("The test could not run")
            self.result_note.setText(message)
            self._show_task()

        self.runner.submit(run, done, failed)

    # -- training samples ------------------------------------------------------------- #

    def _samples_tab(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 12, 0, 0)
        lay.setSpacing(8)
        lay.addWidget(muted("Every test is kept. Only tests that were done, and that you approve, are used to train."))
        self.samples = QTableWidget(0, 4)
        self.samples.setAccessibleName("Training samples")
        self.samples.setHorizontalHeaderLabels(["Task", "Result", "Review", "Recorded"])
        self.samples.verticalHeader().hide()
        self.samples.setShowGrid(False)
        self.samples.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.samples.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.samples.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        header = self.samples.horizontalHeader()
        header.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.samples.itemSelectionChanged.connect(self._sample_chosen)
        lay.addWidget(self.samples, 1)
        self.sample_note = muted("")
        lay.addWidget(self.sample_note)
        row = QHBoxLayout()
        self.reviewer = QLineEdit()
        self.reviewer.setPlaceholderText("Your name")
        self.reviewer.setAccessibleName("Your name")
        self.reviewer.setMaximumWidth(180)
        row.addWidget(self.reviewer)
        self.notes = QLineEdit()
        self.notes.setPlaceholderText("Note (optional)")
        self.notes.setAccessibleName("Note")
        row.addWidget(self.notes, 1)
        self.approve_button = QPushButton("Approve")
        self.approve_button.clicked.connect(lambda: self.review("approve"))
        row.addWidget(self.approve_button)
        self.reject_button = QPushButton("Reject")
        self.reject_button.clicked.connect(lambda: self.review("reject"))
        row.addWidget(self.reject_button)
        self.export_button = QPushButton("Export for training")
        self.export_button.clicked.connect(self.export)
        row.addWidget(self.export_button)
        lay.addLayout(row)
        return page

    def refresh_samples(self) -> None:
        chosen = self.sample()
        samples = self.manager.dataset.list_samples()[::-1]
        self.samples.blockSignals(True)
        self.samples.clearSelection()
        self.samples.setRowCount(len(samples))
        for row, sample in enumerate(samples):
            result = CONFIRMED.get(sample["confirmation_status"], sample["confirmation_status"])
            review = REVIEWS.get(sample["review_status"], sample["review_status"])
            recorded = time.strftime("%Y-%m-%d %H:%M", time.localtime(sample["created_at"]))
            for column, text in enumerate((elide(sample["objective"], 200), result, review, recorded)):
                item = QTableWidgetItem(text)
                item.setData(Qt.ItemDataRole.UserRole, sample)
                self.samples.setItem(row, column, item)
            if chosen and chosen["id"] == sample["id"]:
                self.samples.selectRow(row)
        self.samples.blockSignals(False)
        ready = sum(bool(s["suitable_for_training"]) for s in samples)
        self.sample_note.setText(
            f"{ready} of {len(samples)} are approved for training." if samples else "No samples yet. Run a test first."
        )
        self.export_button.setEnabled(ready > 0)
        self._sample_chosen()

    def sample(self) -> dict[str, Any] | None:
        rows = self.samples.selectionModel().selectedRows()
        item = self.samples.item(rows[0].row(), 0) if rows else None
        return item.data(Qt.ItemDataRole.UserRole) if item is not None else None

    def _sample_chosen(self) -> None:
        sample = self.sample()
        done = sample is not None and sample["confirmation_status"] in (
            "confirmed_successful",
            "successful_with_recovery",
        )
        self.approve_button.setEnabled(done)
        self.approve_button.setToolTip("" if done or sample is None else "Only tests that were done can be approved.")
        self.reject_button.setEnabled(sample is not None)

    def review(self, decision: str) -> None:
        sample, name = self.sample(), self.reviewer.text().strip()
        if sample is None:
            return
        if not name:
            self.sample_note.setText("Enter your name. It is saved with the review.")
            self.reviewer.setFocus()
            return
        try:
            self.manager.dataset.review(sample["id"], reviewer=name, decision=decision, notes=self.notes.text())
        except Exception as exc:
            self.sample_note.setText(f"Not saved. {getattr(exc, 'message', exc)}")
            return
        self.notes.clear()
        self.refresh_samples()

    def export(self) -> None:
        self.export_button.setEnabled(False)
        self.sample_note.setText("Exporting")

        def done(manifest: dict[str, Any]) -> None:
            self.refresh_samples()
            out = manifest.get("qwen_sft") or {}
            self.sample_note.setText(f"{out.get('rows')} samples written to {out.get('file')}.")

        def failed(message: str) -> None:
            self.refresh_samples()
            self.sample_note.setText(f"The export failed. {message}")

        self.runner.submit(self.manager.export_dataset, done, failed)

    # -- test program ------------------------------------------------------------------- #

    def _program_tab(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 12, 0, 0)
        lay.setSpacing(12)
        lay.addWidget(
            muted(
                "Lets a program on this computer, such as a coding agent, read what the model reads and run tests "
                "through a local web address. The calls are described in docs/testing_pov.md."
            )
        )
        self.address = muted("")
        self.password = muted("")
        lay.addWidget(facts([("Address", self.address), ("Access", self.password)]))
        self.program_button = QPushButton("Allow test programs")
        self.program_button.clicked.connect(self.toggle_program)
        lay.addWidget(self.program_button, 0, Qt.AlignmentFlag.AlignLeft)
        self.program_note = muted("")
        lay.addWidget(self.program_note)
        lay.addStretch(1)
        return page

    def _show_program(self, status: dict[str, Any]) -> None:
        self._program_on = bool(status.get("running"))
        self.program_button.setText("Stop" if self._program_on else "Allow test programs")
        port = self.app.config.testing.api_port
        self.address.setText(str(status.get("base_url")) if self._program_on else f"Off. It will use port {port}.")
        env = "ZION_AGENT_TESTING_TOKEN"
        if not self._program_on:
            self.password.setText(f"With the password in the environment variable {env}, if there is one")
        elif status.get("token_required"):
            self.password.setText(f"Needs the password in {env}")
        else:
            self.password.setText(f"Every program on this computer. Set {env} to need a password.")

    def toggle_program(self) -> None:
        self.program_button.setEnabled(False)
        port = self.app.config.testing.api_port
        action = self.manager.stop_api if self._program_on else lambda: self.manager.start_api(port=port)

        def ended(note: str) -> None:
            self.program_button.setEnabled(True)
            self._show_program(self.manager.api_status())
            self.program_note.setText(note)

        self.runner.submit(action, lambda _s: ended(""), lambda message: ended(f"That failed. {message}"))
