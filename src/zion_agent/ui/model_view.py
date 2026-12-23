"""Take the model's place: read exactly what it reads, and answer or call tools instead of it."""

from __future__ import annotations

import json
from typing import Any

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QImage
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..wording import tool_title
from .viewer import Picture
from .widgets import TaskRunner, code_view, fmt_ts, json_pretty, muted

READS = ("Conversation", "Instructions", "Tools", "Whole request", "Pictures", "Scripts", "Not sent to the model")
MODES = {"With objects": "combined", "As taken": "original", "Depth": "depth"}


class ModelView(QWidget):
    def __init__(self, app: Any, runner: TaskRunner, parent: QWidget | None = None):
        super().__init__(parent)
        self.app, self.runner, self.manager = app, runner, app.testing
        self.session_id: str | None = None
        self.snapshot: dict[str, Any] | None = None
        self._build()
        self._show_session()

    # -- layout ------------------------------------------------------------------ #

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 12, 0, 0)
        root.setSpacing(8)
        row = QHBoxLayout()
        self.task = QLineEdit()
        self.task.setPlaceholderText("Task, such as: pick up the red cube")
        self.task.setAccessibleName("Task")
        self.task.returnPressed.connect(self.start)
        row.addWidget(self.task, 1)
        self.start_button = QPushButton("Start")
        self.start_button.setObjectName("primary")
        self.start_button.clicked.connect(self.start)
        row.addWidget(self.start_button)
        self.more_button = QPushButton("More")
        menu = QMenu(self.more_button)
        menu.addAction("Continue the agent's current task", lambda: self.start(take_over=True))
        self.end_action = menu.addAction("Stop this conversation", self.interrupt)
        menu.addSeparator()
        menu.addAction("Put the simulation back to its start", self.reset_simulation)
        self.more_button.setMenu(menu)
        row.addWidget(self.more_button)
        root.addLayout(row)
        self.status = muted("")
        root.addWidget(self.status)

        split = QSplitter(Qt.Orientation.Horizontal)
        split.setChildrenCollapsible(False)
        root.addWidget(split, 1)
        self.reads = QListWidget()
        self.reads.setAccessibleName("What to show")
        self.reads.addItems(READS)
        split.addWidget(self.reads)
        self.stack = QStackedWidget()
        self.texts: dict[str, QPlainTextEdit] = {}
        for name in READS:
            if name == "Pictures":
                self.stack.addWidget(self._pictures())
            elif name == "Scripts":
                self.stack.addWidget(self._scripts())
            else:
                text = self.texts[name] = code_view()
                text.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
                text.setAccessibleName(name)
                self.stack.addWidget(text)
        self.reads.currentRowChanged.connect(self.stack.setCurrentIndex)
        self.reads.setCurrentRow(0)
        split.addWidget(self.stack)
        split.setSizes([190, 850])

        self.answer_box = QWidget()
        box = QVBoxLayout(self.answer_box)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(8)
        row = QHBoxLayout()
        self.kind = QComboBox()
        self.kind.setAccessibleName("What the model does next")
        self.kind.addItem("Call a tool", "tool")
        self.kind.addItem("Call several tools", "tools")
        self.kind.addItem("Say something and go on", "say")
        self.kind.addItem("Answer and finish", "finish")
        self.kind.currentIndexChanged.connect(self._kind_changed)
        row.addWidget(self.kind)
        self.tool = QComboBox()
        self.tool.setAccessibleName("Tool")
        self.tool.addItems(sorted(t.name for t in self.app.tool_registry.list()))
        self.tool.setCurrentText("get_robot_state")
        self.tool.currentIndexChanged.connect(self._kind_changed)
        row.addWidget(self.tool)
        row.addStretch(1)
        self.send_button = QPushButton("Send")
        self.send_button.clicked.connect(self.send)
        row.addWidget(self.send_button)
        box.addLayout(row)
        self.answer = code_view(read_only=False, min_height=64)
        self.answer.setMaximumHeight(110)
        self.answer.setAccessibleName("Text or arguments")
        box.addWidget(self.answer)
        root.addWidget(self.answer_box)
        self._kind_changed()

    def _pictures(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        row = QHBoxLayout()
        self.picture_list = QComboBox()
        self.picture_list.setAccessibleName("Picture")
        self.picture_list.currentIndexChanged.connect(self._show_observation)
        row.addWidget(self.picture_list, 1)
        self.mode = QComboBox()
        self.mode.setAccessibleName("How to show it")
        for text, value in MODES.items():
            self.mode.addItem(text, value)
        self.mode.currentIndexChanged.connect(self._draw)
        row.addWidget(self.mode)
        self.details = QCheckBox("Show details")
        self.details.toggled.connect(lambda on: self.picture_text.setVisible(on))
        row.addWidget(self.details)
        lay.addLayout(row)
        middle = QHBoxLayout()
        self.picture = Picture(message="No pictures yet")
        middle.addWidget(self.picture, 1)
        self.masks = QListWidget()
        self.masks.setAccessibleName("Objects in the picture")
        self.masks.setFixedWidth(190)
        self.masks.itemChanged.connect(self._draw)
        middle.addWidget(self.masks)
        lay.addLayout(middle, 1)
        self.picture_text = code_view()
        self.picture_text.setAccessibleName("Details of the picture")
        self.picture_text.hide()
        lay.addWidget(self.picture_text, 1)
        return page

    def _scripts(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        self.script_list = QComboBox()
        self.script_list.setAccessibleName("Script")
        self.script_list.currentIndexChanged.connect(self._show_script)
        lay.addWidget(self.script_list)
        split = QSplitter(Qt.Orientation.Horizontal)
        self.code, self.trace = code_view(), code_view()
        self.code.setAccessibleName("Code")
        self.trace.setAccessibleName("What the script did")
        split.addWidget(self.code)
        split.addWidget(self.trace)
        lay.addWidget(split, 1)
        return page

    # -- actions ------------------------------------------------------------------- #

    def _run(self, action: Any, said: Any) -> None:
        """Do something in the background and show the conversation after it."""
        self.start_button.setEnabled(False)
        self.send_button.setEnabled(False)

        def ended(text: str) -> None:
            self.start_button.setEnabled(True)
            self.send_button.setEnabled(True)
            self.refresh()
            self.status.setText(text)

        self.runner.submit(action, lambda result: ended(said(result)), lambda message: ended(f"That failed. {message}"))

    def start(self, take_over: bool = False) -> None:
        task = self.task.text().strip()
        if not task and not take_over:
            self.status.setText("Enter a task first.")
            self.task.setFocus()
            return

        def said(session: Any) -> str:
            self.session_id = session.session_id
            self.refresh()
            return "You are the model now. Read the conversation, then choose what it does next."

        self._run(lambda: self.manager.create_session(task, take_over=bool(take_over), manual=True), said)

    def interrupt(self) -> None:
        sid = self.session_id
        if sid:
            self._run(lambda: self.manager.interrupt(sid), lambda _r: "Stopped.")

    def reset_simulation(self) -> None:
        def said(result: dict[str, Any]) -> str:
            error = result.get("error") or {}
            why = result.get("reason") or (error.get("message") if isinstance(error, dict) else error)
            return "The simulation is back at its start." if result.get("ok") else f"Not possible. {why or ''}"

        self._run(self.manager.reset_environment, said)

    def _kind_changed(self, *_: Any) -> None:
        kind = self.kind.currentData()
        self.tool.setVisible(kind == "tool")
        if kind == "tool":
            from .console_view import example_arguments

            tool = self.app.tool_registry.get(self.tool.currentText())
            self.answer.setPlainText(json.dumps(example_arguments(tool.input_schema)) if tool else "{}")
        elif kind == "tools":
            self.answer.setPlainText('[{"name": "get_robot_state", "arguments": {}}]')
        else:
            self.answer.clear()

    def send(self) -> None:
        sid, kind, text = self.session_id, self.kind.currentData(), self.answer.toPlainText().strip()
        if sid is None:
            return
        if kind in ("say", "finish"):
            if not text:
                self.status.setText("Write the text first.")
                return
            finish = {"end": True, "stop_reason": "final_answer"} if kind == "finish" else {"end": False}
            self._run(
                lambda: self.manager.submit_response(sid, {"text": text, **finish}),
                lambda _r: "Finished." if kind == "finish" else "Added. The conversation goes on.",
            )
            self.answer.clear()
            return
        try:
            value = json.loads(text or "{}")
        except ValueError as exc:
            self.status.setText(f"This is not valid JSON: {exc}")
            return
        if kind == "tool":
            if not isinstance(value, dict):
                self.status.setText('The arguments must be an object, such as {"joint": "elbow_flex"}.')
                return
            name = self.tool.currentText()
            self._run(lambda: [self.manager.execute_tool(sid, name, value)], self._said_results)
            return
        if not isinstance(value, list) or not value or not all(isinstance(c, dict) and c.get("name") for c in value):
            self.status.setText("Enter a list of tools, each with a name and its arguments.")
            return
        calls = [{"id": f"by_hand_{i}", "arguments": {}, **call} for i, call in enumerate(value)]
        self._run(lambda: self.manager.submit_tool_calls(sid, calls)["results"], self._said_results)

    @staticmethod
    def _said_results(results: list[dict[str, Any]]) -> str:
        said = []
        for result in results:
            error = result.get("error") or {}
            why = error.get("message") if isinstance(error, dict) else error
            name = tool_title(str(result.get("name") or "tool"))
            said.append(f"{name} finished." if result.get("ok") else f"{name} failed. {why or ''}")
        return " ".join(said)

    # -- show ------------------------------------------------------------------------- #

    def refresh(self) -> None:
        if self.session_id is None:
            return
        try:
            self.snapshot = self.manager.snapshot(self.session_id)
        except Exception as exc:
            self.status.setText(f"The conversation cannot be read. {exc}")
            return
        self._show_session()

    def _show_session(self) -> None:
        snap = self.snapshot
        open_now = snap is not None and snap.get("status") not in ("ended", "interrupted")
        self.answer_box.setVisible(open_now)
        self.end_action.setEnabled(open_now)
        if snap is None:
            self.status.setText("See exactly what a model gets, and do its next step yourself.")
            for text in self.texts.values():
                text.setPlaceholderText("Start with a task.")
            return
        sent, extra = snap["model_facing"], snap["inspection_only"]
        shown = {
            "Conversation": extra.get("readable_transcript") or json_pretty(sent.get("messages") or []),
            "Instructions": sent.get("system_prompt") or "",
            "Tools": json_pretty(sent.get("tools_provider_dialect") or sent.get("tools")),
            "Whole request": json_pretty({"request": sent.get("wire_request"), "size": sent.get("context")}),
            "Not sent to the model": json_pretty({k: v for k, v in extra.items() if k != "readable_transcript"}),
        }
        for name, text in shown.items():
            self.texts[name].setPlainText(text)
        bar = self.texts["Conversation"].verticalScrollBar()
        bar.setValue(bar.maximum())
        self._fill_scripts(extra.get("policies") or [])
        self._fill_pictures()

    def _fill_scripts(self, scripts: list[dict[str, Any]]) -> None:
        old = self.script_list.currentIndex()
        self.script_list.blockSignals(True)
        self.script_list.clear()
        for number, script in enumerate(scripts, 1):
            ok = (script.get("result") or {}).get("ok")
            self.script_list.addItem(f"{number}. {script.get('script') or 'Script'}{'' if ok else ', failed'}", script)
        self.script_list.setCurrentIndex(old if 0 <= old < len(scripts) else len(scripts) - 1)
        self.script_list.blockSignals(False)
        self._show_script()

    def _show_script(self, *_: Any) -> None:
        script = self.script_list.currentData()
        self.script_list.setEnabled(script is not None)
        if not script:
            self.code.setPlainText("")
            self.code.setPlaceholderText("No script has run in this conversation.")
            self.trace.setPlainText("")
            return
        result = script.get("result") or {}
        self.code.setPlainText(str(script.get("code") or result.get("code") or ""))
        self.trace.setPlainText(json_pretty({k: v for k, v in result.items() if k not in ("code", "source_code")}))

    def _fill_pictures(self) -> None:
        records = self.manager.observations.list(session_id=self.session_id)
        old = self.picture_list.currentData()
        self.picture_list.blockSignals(True)
        self.picture_list.clear()
        for r in records:
            text = f"{fmt_ts(r['timestamp'])}  {r.get('camera') or 'No camera'}, {tool_title(r['tool'])}"
            self.picture_list.addItem(text, r["observation_id"])
        place = self.picture_list.findData(old)
        self.picture_list.setCurrentIndex(place if place >= 0 else len(records) - 1)
        self.picture_list.blockSignals(False)
        self.picture_list.setEnabled(bool(records))
        self._show_observation()

    def _show_observation(self, *_: Any) -> None:
        oid = self.picture_list.currentData()
        self.masks.blockSignals(True)
        self.masks.clear()
        if oid:
            record = self.manager.observations.get(oid)
            for mask in record.get("masks") or []:
                score = mask.get("score")
                sure = f" {score * 100:.0f} %" if isinstance(score, (int, float)) else ""
                item = QListWidgetItem(f"{mask.get('label') or 'Object'}{sure}")
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(Qt.CheckState.Checked)
                item.setData(Qt.ItemDataRole.UserRole, mask.get("mask_index"))
                self.masks.addItem(item)
            self.picture_text.setPlainText(json_pretty(record, limit=30_000))
        self.masks.blockSignals(False)
        self.masks.setVisible(self.masks.count() > 0)
        self._draw()

    def _draw(self, *_: Any) -> None:
        oid, kind = self.picture_list.currentData(), self.mode.currentData()
        if not oid:
            self.picture.show_message("No pictures yet")
            return
        items = [self.masks.item(i) for i in range(self.masks.count())]
        chosen = [
            int(item.data(Qt.ItemDataRole.UserRole))
            for item in items
            if item is not None and item.checkState() == Qt.CheckState.Checked
        ]
        if kind == "combined" and not chosen:
            kind = "original"
        try:
            data, _type, _meta = self.manager.observations.asset_bytes(
                oid, kind, selected_masks=chosen if kind == "combined" else None
            )
        except Exception as exc:
            self.picture.show_message(getattr(exc, "message", str(exc)))
            return
        image = QImage.fromData(data)
        if image.isNull():
            self.picture.show_message("This picture cannot be opened.")
        else:
            self.picture.show_image(image)
