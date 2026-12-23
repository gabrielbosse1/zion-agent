"""Run one tool, or a script that uses the tools, by hand."""

from __future__ import annotations

import json
from typing import Any

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QComboBox,
    QCompleter,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .widgets import TaskRunner, code_view, json_pretty, muted, section_title

_SCRIPT = """# Every tool is a function. The last line is the result.
state = get_robot_state()
print("Joints:", state["joint_positions_deg"])
state["gripper_open_percent"]
"""
_EXAMPLES: dict[str, Any] = {
    "positions": {"shoulder_lift": 45, "elbow_flex": 60, "wrist_flex": -15},
    "prompts": ["red cube", "green bin"],
    "code": "get_robot_state()['joint_positions_deg']",
    "task": "pick up the red cube and place it in the green bin",
}


def example_arguments(schema: dict[str, Any]) -> dict[str, Any]:
    """Arguments to start from: the required ones, and those with a default."""
    properties, required = schema.get("properties") or {}, set(schema.get("required") or [])
    out: dict[str, Any] = {}
    for name, about in properties.items():
        if "default" in about:
            out[name] = about["default"]
        elif name in required:
            out[name] = _EXAMPLES[name] if name in _EXAMPLES else _example(about)
    if {"x", "y", "z", "approach_pitch_deg"} <= set(properties):  # a pose the arms can reach
        out |= {"x": 0.30, "y": -0.08, "z": 0.22, "approach_pitch_deg": 135, "approach_yaw_deg": 0}
    return out


def _example(about: dict[str, Any]) -> Any:
    if about.get("enum"):
        return about["enum"][0]
    kind = about.get("type")
    if isinstance(kind, list):
        kind = next((k for k in kind if k != "null"), "string")
    low = about.get("minimum", 0)
    return {"integer": int(low), "number": float(low), "boolean": False, "array": [], "object": {}}.get(str(kind), "")


class ConsoleView(QWidget):
    def __init__(self, app: Any, runner: TaskRunner, parent: QWidget | None = None):
        super().__init__(parent)
        self.app, self.runner = app, runner
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 12)
        root.setSpacing(8)
        root.addWidget(section_title("Console"))
        root.addWidget(
            muted("For trying things out. Tools run exactly as when the agent calls them, and can move the robot.")
        )
        tabs = QTabWidget()
        tabs.addTab(self._tool_tab(), "One tool")
        tabs.addTab(self._script_tab(), "Script")
        root.addWidget(tabs, 1)
        self.choose_tool("get_robot_state")
        self._choose()

    @staticmethod
    def _page(write: QVBoxLayout, read: QVBoxLayout) -> QWidget:
        split = QSplitter(Qt.Orientation.Horizontal)
        split.setChildrenCollapsible(False)
        for layout, margins in ((write, (0, 12, 12, 0)), (read, (0, 12, 0, 0))):
            box = QWidget()
            layout.setContentsMargins(*margins)
            layout.setSpacing(8)
            box.setLayout(layout)
            split.addWidget(box)
        split.setSizes([500, 540])
        return split

    @staticmethod
    def _result(title: str) -> tuple[QVBoxLayout, QLabel, QPlainTextEdit]:
        lay, state, text = QVBoxLayout(), muted(""), code_view()
        lay.addWidget(section_title("Result"))
        lay.addWidget(state)
        text.setAccessibleName(title)
        lay.addWidget(text, 1)
        return lay, state, text

    # -- one tool --------------------------------------------------------------- #

    def _tool_tab(self) -> QWidget:
        lay = QVBoxLayout()
        self.tool = QComboBox()
        self.tool.setAccessibleName("Tool")
        self.tool.setEditable(True)
        self.tool.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.tool.addItems(sorted(name for names in self.app.tool_registry.categories().values() for name in names))
        completer = self.tool.completer() or QCompleter(self)
        completer.setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
        completer.setFilterMode(Qt.MatchFlag.MatchContains)
        self.tool.currentIndexChanged.connect(self._choose)
        lay.addWidget(self.tool)
        self.about = muted("")
        lay.addWidget(self.about)
        lay.addWidget(QLabel("Arguments (JSON)"))
        self.arguments = code_view(read_only=False)
        self.arguments.setAccessibleName("Arguments")
        lay.addWidget(self.arguments, 1)
        self.run_button = QPushButton("Run tool")
        self.run_button.setObjectName("primary")
        self.run_button.clicked.connect(self.run_tool)
        lay.addWidget(self.run_button, 0, Qt.AlignmentFlag.AlignLeft)
        result, self.tool_state, self.tool_result = self._result("Result of the tool")
        return self._page(lay, result)

    def choose_tool(self, name: str) -> None:
        self.tool.setCurrentIndex(self.tool.findText(name))

    def _choose(self, *_: Any) -> None:
        tool = self.app.tool_registry.get(self.tool.currentText())
        if tool is None:
            return
        self.about.setText(" ".join(filter(None, [tool.description, f"Effect: {tool.side_effects or 'none'}"])))
        self.arguments.setPlainText(json_pretty(example_arguments(tool.input_schema)))
        self.tool_result.clear()
        self.tool_state.setText("")

    def run_tool(self) -> None:
        name = self.tool.currentText()
        if self.app.tool_registry.get(name) is None:
            self.tool_state.setText(f"There is no tool called {name}.")
            return
        try:
            arguments = json.loads(self.arguments.toPlainText() or "{}")
        except ValueError as exc:
            self.tool_state.setText(f"The arguments are not valid JSON: {exc}")
            return
        if not isinstance(arguments, dict):
            self.tool_state.setText('The arguments must be an object, such as {"joint": "elbow_flex"}.')
            return
        self.run_button.setEnabled(False)
        self.tool_state.setText("Running")
        self.tool_result.clear()

        def done(result: Any) -> None:
            self.run_button.setEnabled(True)
            seconds = f"{result.duration_ms / 1000:.2f} s"
            why = "" if result.ok else f": {(result.error or {}).get('message') or ''}"
            self.tool_state.setText(f"Finished in {seconds}" if result.ok else f"Failed after {seconds}{why}")
            self.tool_result.setPlainText(json_pretty(result.to_dict(), limit=60_000))

        def failed(message: str) -> None:
            self.run_button.setEnabled(True)
            self.tool_state.setText(f"Failed. {message}")

        self.runner.submit(lambda: self.app.call_tool(name, arguments, origin="ui"), done, failed)

    # -- script ------------------------------------------------------------------- #

    def _script_tab(self) -> QWidget:
        lay = QVBoxLayout()
        lay.addWidget(muted("Python in a separate process, without files or network. Its time limit is in Settings."))
        self.script = code_view(read_only=False)
        self.script.setAccessibleName("Script")
        self.script.setPlainText(_SCRIPT)
        lay.addWidget(self.script, 1)
        self.script_button = QPushButton("Run script")
        self.script_button.setObjectName("primary")
        self.script_button.clicked.connect(self.run_script)
        lay.addWidget(self.script_button, 0, Qt.AlignmentFlag.AlignLeft)
        result, self.script_state, self.script_result = self._result("Output of the script")
        return self._page(lay, result)

    def run_script(self) -> None:
        code = self.script.toPlainText()
        self.script_button.setEnabled(False)
        self.script_state.setText("Running")
        self.script_result.clear()

        def done(result: Any) -> None:
            self.script_button.setEnabled(True)
            data = result.data if result.ok else {}
            error = data.get("error") or result.error or {}
            ok = bool(result.ok and data.get("ok"))
            seconds = f"{float(data.get('duration_ms') or result.duration_ms or 0) / 1000:.2f} s"
            if data.get("timed_out"):
                self.script_state.setText(f"Stopped after {seconds}: it took too long.")
            else:
                self.script_state.setText(f"Finished in {seconds}" if ok else f"Failed: {error.get('message')}")
            parts = [str(data.get("stdout") or "").rstrip()]
            if data.get("result") is not None:
                parts.append(f"Result:\n{json_pretty(data['result'])}")
            parts.append(str(error.get("traceback") or ""))
            self.script_result.setPlainText("\n\n".join(p for p in parts if p) or "No output.")

        def failed(message: str) -> None:
            self.script_button.setEnabled(True)
            self.script_state.setText(f"Failed. {message}")

        self.runner.submit(lambda: self.app.run_python(code, origin="ui"), done, failed)
