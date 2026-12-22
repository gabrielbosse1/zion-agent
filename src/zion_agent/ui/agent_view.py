"""Agent view: objective, persistent TODO plan, execution trace, tool runner, Python runner and context."""

from __future__ import annotations

from typing import Any

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QTextCursor
from PyQt6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..events import Event
from ..todo import TodoError
from . import theme
from .widgets import (
    TaskRunner,
    card,
    code_view,
    event_color,
    format_event_line,
    json_pretty,
    muted,
    pill,
    section_title,
    set_pill,
)

_STATUS_MARK = {"pending": "○", "in_progress": "◐", "completed": "●", "failed": "✕", "blocked": "⊘", "cancelled": "–"}
_STATUS_COLOR = {
    "pending": theme.MUTED,
    "in_progress": theme.ACCENT,
    "completed": theme.OK,
    "failed": theme.DANGER,
    "blocked": theme.WARN,
    "cancelled": theme.MUTED,
}
_TRACE_FILTERS = {
    "All events": lambda k: True,
    "Tool calls": lambda k: k.startswith("tool."),
    "Robot / control": lambda k: k.startswith("robot."),
    "VLA": lambda k: k.startswith("vla."),
    "Perception": lambda k: k.startswith("perception."),
    "TODO": lambda k: k.startswith("todo."),
    "Python": lambda k: k == "python.executed",
    "Errors / failures": lambda k: (
        k in ("error", "vla.failed", "vla.timed_out", "vla.cancelled") or k.endswith(".error") or "failed" in k
    ),
}


def _example_value(prop: dict[str, Any]) -> Any:
    """Build a JSON example value for a property schema."""
    if "default" in prop:
        return prop["default"]
    if "oneOf" in prop:
        return "red cube, green bin"
    t = prop.get("type")
    if isinstance(t, list):
        t = next((x for x in t if x != "null"), "string")
    if "enum" in prop:
        return prop["enum"][0]
    if t == "string":
        return ""
    if t == "integer":
        return int(prop.get("minimum", 0))
    if t == "number":
        return float(prop.get("minimum", 0.0))
    if t == "boolean":
        return False
    if t == "array":
        return []
    if t == "object":
        return {}
    return None


def tool_arguments_template(schema: dict[str, Any]) -> dict[str, Any]:
    """Create sensible starting arguments for a tool from its JSON schema."""
    props = schema.get("properties") or {}
    required = set(schema.get("required") or [])
    out: dict[str, Any] = {}
    for name, prop in props.items():
        if name in required or "default" in prop:
            out[name] = _example_value(prop)
    # Friendly concrete examples for the common deep-object arguments.
    if "positions" in out and isinstance(out["positions"], dict) and not out["positions"]:
        out["positions"] = {"shoulder_lift": 45, "elbow_flex": 60, "wrist_flex": -15}
    if "prompts" in out:
        out["prompts"] = ["red cube", "green bin"]
    if "code" in out and not out["code"]:
        out["code"] = "state = get_robot_state()\nstate['joint_positions_deg']"
    if "task" in out and not out["task"]:
        out["task"] = "pick up the red cube and place it in the green bin"
    # End-effector tools: suggest a reachable pose and a tilted grasp (pitch measured from straight up).
    if all(k in props for k in ("x", "y", "z")) and "approach_pitch_deg" in props:
        out.setdefault("x", 0.30)
        out.setdefault("y", -0.08)
        out.setdefault("z", 0.20 if props["z"].get("minimum", 0) < 0.2 else 0.22)
        if "approach_pitch_deg" not in out and "keep_orientation" not in out:
            out["approach_pitch_deg"] = 135
            out["approach_yaw_deg"] = 0
            out["roll_deg"] = 0
    return out


class AgentView(QWidget):
    """Objective, TODOs, trace, unified tool runner, sandboxed Python and context summary."""

    def __init__(self, app: Any, runner: TaskRunner, parent: QWidget | None = None):
        super().__init__(parent)
        self.app = app
        self.runner = runner
        self._trace_filter = "All events"
        self._build()
        self.refresh()

    # ------------------------------------------------------------------ #
    # Layout
    # ------------------------------------------------------------------ #

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        # Objective bar
        obj_card, obj_lay = card()
        row = QHBoxLayout()
        row.addWidget(QLabel("Objective"))
        self.objective_edit = QLineEdit()
        self.objective_edit.setPlaceholderText("e.g. Put the red cube into the green bin")
        row.addWidget(self.objective_edit, 1)
        self.objective_btn = QPushButton("Set objective")
        self.objective_btn.setObjectName("primary")
        self.objective_btn.clicked.connect(self.set_objective)
        self.objective_edit.returnPressed.connect(self.set_objective)
        row.addWidget(self.objective_btn)
        obj_lay.addLayout(row)
        self.objective_label = muted("Current objective: (none set)")
        obj_lay.addWidget(self.objective_label)
        root.addWidget(obj_card)

        # Optional reasoning-LLM loop (Stage 2 preview): enabled only when a provider is configured.
        agent_card, al = card()
        arow = QHBoxLayout()
        self.llm_pill = pill("LLM: not configured — Stage 1 requires no LLM")
        arow.addWidget(self.llm_pill)
        arow.addStretch(1)
        arow.addWidget(QLabel("Max iterations"))
        self.agent_iterations = QDoubleSpinBox()
        self.agent_iterations.setDecimals(0)
        self.agent_iterations.setRange(1, 60)
        self.agent_iterations.setValue(float(self.app.config.llm.max_agent_iterations))
        arow.addWidget(self.agent_iterations)
        self.agent_run_btn = QPushButton("Run agent loop on objective")
        self.agent_run_btn.setObjectName("primary")
        self.agent_run_btn.setEnabled(False)
        self.agent_run_btn.setToolTip(
            "Optional: configure a reasoning LLM provider in Configuration first. The agent loop then receives the same "
            "tools as this UI (including solve_ik / move_to_pose / move_linear), updates this TODO list and must verify its own results."
        )
        self.agent_run_btn.clicked.connect(self.run_agent_loop)
        arow.addWidget(self.agent_run_btn)
        self.agent_status = muted("No LLM provider configured. The harness is fully usable without one.", wrap=True)
        al.addLayout(arow)
        al.addWidget(self.agent_status)
        self.agent_output = code_view(min_height=70)
        self.agent_output.setMaximumHeight(120)
        self.agent_output.setVisible(False)
        al.addWidget(self.agent_output)
        root.addWidget(agent_card)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(splitter, 1)

        # --- TODO panel ---------------------------------------------------- #
        todo_panel = QWidget()
        todo_lay = QVBoxLayout(todo_panel)
        todo_lay.setContentsMargins(0, 0, 0, 0)
        todo_lay.addWidget(section_title("TODO plan (persistent)"))
        bar = QGridLayout()
        bar.setHorizontalSpacing(6)
        bar.setVerticalSpacing(4)
        actions = (
            ("+ Add", self.add_task, "Add a task or subtask"),
            ("Start", lambda: self._task_action("start"), "Mark selected task in progress"),
            ("Complete", lambda: self._task_action("complete"), "Complete selected task (asks about verification)"),
            ("Fail", lambda: self._task_action("fail"), "Mark selected task failed with an error"),
            ("Reopen", lambda: self._task_action("reopen"), "Reopen the selected task"),
            ("Verify", lambda: self._task_action("verify"), "Record a verification outcome"),
            ("Move up", lambda: self._task_action("up"), "Move up"),
            ("Move down", lambda: self._task_action("down"), "Move down"),
            ("Delete", lambda: self._task_action("delete"), "Delete selected task"),
        )
        for i, (text, slot, tip) in enumerate(actions):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(slot)
            b.setMinimumHeight(28)
            bar.addWidget(b, i // 5, i % 5)
        todo_lay.addLayout(bar)
        self.todo_tree = QTreeWidget()
        self.todo_tree.setColumnCount(5)
        self.todo_tree.setHeaderLabels(["Task", "Status", "Verify", "ID", "Fail"])
        self.todo_tree.setRootIsDecorated(True)
        self.todo_tree.setColumnWidth(0, 230)
        self.todo_tree.setColumnWidth(1, 84)
        self.todo_tree.setColumnWidth(2, 84)
        self.todo_tree.setColumnWidth(3, 110)
        self.todo_tree.itemDoubleClicked.connect(lambda *_: self._task_action("start"))
        todo_lay.addWidget(self.todo_tree, 1)
        self.todo_counts_label = muted("")
        todo_lay.addWidget(self.todo_counts_label)
        splitter.addWidget(todo_panel)

        # --- Trace panel --------------------------------------------------- #
        trace_panel = QWidget()
        trace_lay = QVBoxLayout(trace_panel)
        trace_lay.setContentsMargins(0, 0, 0, 0)
        trow = QHBoxLayout()
        trow.addWidget(section_title("Execution trace"))
        trow.addStretch(1)
        self.trace_filter = QComboBox()
        self.trace_filter.addItems(list(_TRACE_FILTERS.keys()))
        self.trace_filter.currentTextChanged.connect(self._on_trace_filter)
        trow.addWidget(self.trace_filter)
        clear_btn = QPushButton("Clear view")
        clear_btn.clicked.connect(lambda: self.trace_view.clear())
        trow.addWidget(clear_btn)
        trace_lay.addLayout(trow)
        self.trace_view = code_view(min_height=300)
        self.trace_view.setMaximumBlockCount(600)
        trace_lay.addWidget(self.trace_view, 1)
        splitter.addWidget(trace_panel)

        # --- Right tabs ---------------------------------------------------- #
        tabs = QTabWidget()
        tabs.addTab(self._build_tool_tab(), "Tools")
        tabs.addTab(self._build_python_tab(), "Python")
        tabs.addTab(self._build_context_tab(), "Context")
        splitter.addWidget(tabs)
        splitter.setSizes([400, 440, 460])

    def _build_tool_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(8, 8, 8, 8)
        self.tool_combo = QComboBox()
        cats = self.app.tool_registry.categories()
        self._tool_names: list[str] = []
        for cat in ("observation", "control", "perception", "vla", "task", "code", "meta"):
            for name in cats.get(cat, []):
                self._tool_names.append(name)
                self.tool_combo.addItem(f"{cat} / {name}")
        self.tool_combo.currentIndexChanged.connect(self._on_tool_selected)
        lay.addWidget(self.tool_combo)
        self.tool_desc = muted("", wrap=True)
        lay.addWidget(self.tool_desc)
        self.tool_side = muted("", wrap=True)
        lay.addWidget(self.tool_side)
        lay.addWidget(QLabel("Arguments (JSON)"))
        self.tool_args = code_view(read_only=False, min_height=110)
        lay.addWidget(self.tool_args)
        brow = QHBoxLayout()
        self.tool_run_btn = QPushButton("Run tool")
        self.tool_run_btn.setObjectName("primary")
        self.tool_run_btn.clicked.connect(self.run_tool)
        brow.addWidget(self.tool_run_btn)
        self.tool_status = muted("idle")
        brow.addWidget(self.tool_status, 1)
        lay.addLayout(brow)
        lay.addWidget(QLabel("Result"))
        self.tool_result = code_view(min_height=150)
        lay.addWidget(self.tool_result, 1)
        if self._tool_names:
            self._on_tool_selected(0)
        return w

    def _build_python_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.addWidget(
            muted(
                "Sandboxed Python (separate process, restricted builtins, no file/OS access). Every tool is available "
                "as a function, e.g. get_robot_state(), move_to_joints(positions={...}), localize_object(prompts=[...])."
            )
        )
        self.python_edit = code_view(read_only=False, min_height=170)
        self.python_edit.setPlainText(
            "# Example: read state, move, and return a value\n"
            "state = get_robot_state()\n"
            "before = state['joint_positions_deg']['shoulder_lift']\n"
            "move_to_joints(positions={'shoulder_lift': 40.0}, duration_s=0.6)\n"
            "after = get_robot_state()['joint_positions_deg']['shoulder_lift']\n"
            "print('shoulder_lift', round(before, 2), '->', round(after, 2))\n"
            "{'before': before, 'after': after}\n"
        )
        lay.addWidget(self.python_edit, 2)
        row = QHBoxLayout()
        self.python_run_btn = QPushButton("Run code")
        self.python_run_btn.setObjectName("primary")
        self.python_run_btn.clicked.connect(self.run_python)
        row.addWidget(self.python_run_btn)
        row.addWidget(QLabel("Timeout (s)"))
        self.python_timeout = QDoubleSpinBox()
        self.python_timeout.setRange(0.1, 300.0)
        self.python_timeout.setValue(float(self.app.config.execution.python_timeout_s))
        row.addWidget(self.python_timeout)
        self.python_status = muted("idle")
        row.addWidget(self.python_status, 1)
        lay.addLayout(row)
        lay.addWidget(QLabel("Output"))
        self.python_output = code_view(min_height=160)
        lay.addWidget(self.python_output, 1)
        return w

    def _build_context_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(8, 8, 8, 8)
        self.context_stats = muted("", wrap=True)
        lay.addWidget(self.context_stats)
        row = QHBoxLayout()
        b1 = QPushButton("Compact now")
        b1.setObjectName("primary")
        b1.clicked.connect(self.compact_context)
        b2 = QPushButton("Refresh")
        b2.clicked.connect(self.refresh_context)
        row.addWidget(b1)
        row.addWidget(b2)
        row.addStretch(1)
        lay.addLayout(row)
        lay.addWidget(
            muted(
                "Deterministic structured compaction (no LLM required): old events are folded into a digest while the "
                "objective, tasks, observations, environment state, tool outputs, failures and decisions are preserved."
            )
        )
        self.context_view = code_view(read_only=True)
        lay.addWidget(self.context_view, 1)
        return w

    # ------------------------------------------------------------------ #
    # Refresh / events
    # ------------------------------------------------------------------ #

    def refresh(self) -> None:
        self.refresh_objective()
        self.refresh_todos()
        self.refresh_context()
        self.refresh_llm_status()

    def refresh_llm_status(self) -> None:
        """Enable the optional 'Run agent loop' control only when an LLM provider is configured."""
        try:
            st = self.app.llm.status()
            prov = st.get("provider", {})
            if st.get("connected"):
                set_pill(self.llm_pill, f"LLM connected: {prov.get('name')} · {prov.get('model')}", "okPill")
                self.agent_run_btn.setEnabled(True)
                self.agent_status.setText(
                    "The agent loop calls the same tools as this UI (observation, solve_ik/move_to_pose/move_linear, VLA, TODO) "
                    "and must verify outcomes itself. Reasoning text is shown only if the provider returns it."
                )
            else:
                set_pill(self.llm_pill, "LLM: not configured — Stage 1 requires no LLM", "pill")
                self.agent_run_btn.setEnabled(False)
                self.agent_status.setText(
                    f"{prov.get('reason', 'No LLM provider configured')} Configure one in Configuration → Reasoning LLM to enable the agent loop."
                )
        except Exception as exc:  # pragma: no cover
            self.agent_status.setText(f"LLM status unavailable: {exc}")

    def run_agent_loop(self) -> None:
        objective = self.objective_edit.text().strip() or self.app.todo_manager.get_objective()
        if not objective:
            self.agent_status.setText("Enter an objective first.")
            return
        self.agent_run_btn.setEnabled(False)
        self.agent_output.setVisible(True)
        self.agent_output.setPlainText(
            f"Running agent loop on: {objective}\n(provider: {self.app.config.llm.provider} / {self.app.config.llm.model}) …"
        )
        self.agent_status.setText("Agent loop running — watch the execution trace and TODO plan update live.")
        iterations = int(self.agent_iterations.value())

        def done(result: Any) -> None:
            # Refresh panels first; the result status is written last so refresh_llm_status() cannot overwrite it.
            self.refresh_objective()
            self.refresh_todos()
            self.refresh_context()
            self.refresh_llm_status()
            if self.app.llm.provider is not None:
                self.agent_run_btn.setEnabled(True)
            lines = []
            if result.final_text:
                lines.append("Final answer:\n" + result.final_text)
            if result.tool_calls:
                lines.append(
                    "Tool calls:\n"
                    + "\n".join(
                        f"  [{i + 1}] iter {tc.get('iteration')} {tc.get('tool')}({json_pretty(tc.get('arguments', {}))[:160]}) -> {'ok' if tc.get('ok') else 'FAILED'}"
                        for i, tc in enumerate(result.tool_calls[:30])
                    )
                )
            self.agent_output.setPlainText("\n\n".join(lines) or "(no output)")
            self.agent_status.setText(
                f"Agent loop finished: ok={result.ok} · stop_reason={result.stop_reason} · iterations={result.iterations} · "
                f"tool calls={len(result.tool_calls)} · {result.duration_s:.1f} s"
                + (f" · error={result.error.get('message')}" if result.error else "")
            )

        def fail(msg: str) -> None:
            self.agent_run_btn.setEnabled(self.app.llm.provider is not None)
            self.agent_status.setText(f"Agent loop error: {msg}")

        self.runner.submit(lambda: self.app.run_agent(objective, max_iterations=iterations), done, fail)

    def refresh_objective(self) -> None:
        obj = self.app.todo_manager.get_objective()
        self.objective_label.setText(f"Current objective: {obj}" if obj else "Current objective: (none set)")
        if obj and not self.objective_edit.text().strip():
            self.objective_edit.setText(obj)
        self._update_context_stats()

    def _update_context_stats(self) -> None:
        cm = self.app.context_manager
        st = cm.state
        counts = self.app.todo_manager.counts()
        self.context_stats.setText(
            f"Estimated context tokens (heuristic): <b>{cm.estimated_tokens()}</b> · "
            f"events in recent window: {len(st.recent_events)} · compacted events: {st.compacted_events} · "
            f"compactions: {st.compactions} · budget: {cm.config.max_events_before_compaction} events · "
            f"TODO: {counts['completed']}/{counts['total']} completed, {counts['verification_pending']} awaiting verification"
        )

    def set_objective(self) -> None:
        text = self.objective_edit.text().strip()
        if not text:
            return
        res = self.app.set_objective(text)
        if res.ok:
            self.refresh_objective()
            self.refresh_context()
        else:
            QMessageBox.warning(self, "Objective", f"Could not set objective: {res.error}")

    def refresh_todos(self) -> None:
        tree = self.app.todo_manager.tree(include_completed=True)
        self.todo_tree.clear()
        selected = self.selected_task_id()

        def add_nodes(nodes: list[dict[str, Any]], parent: QTreeWidgetItem | None, depth: int) -> None:
            for t in nodes:
                item = QTreeWidgetItem(
                    [
                        t["title"],
                        _STATUS_MARK.get(t["status"], "?") + " " + t["status"].replace("_", " "),
                        t["verification_status"].replace("_", " "),
                        t["id"],
                        str(t["failure_count"]) or "0",
                    ]
                )
                item.setData(0, Qt.ItemDataRole.UserRole, t["id"])
                item.setToolTip(
                    0, f"{t['title']}\n{t.get('description', '')}\nlast error: {t.get('last_error', '') or '-'}"
                )
                color = QColor(_STATUS_COLOR.get(t["status"], theme.TEXT))
                item.setForeground(1, color)
                if parent is None:
                    self.todo_tree.addTopLevelItem(item)
                else:
                    parent.addChild(item)
                add_nodes(t.get("children", []), item, depth + 1)
                if selected and t["id"] == selected:
                    self.todo_tree.setCurrentItem(item)

        add_nodes(tree, None, 0)
        self.todo_tree.expandAll()
        c = self.app.todo_manager.counts()
        self.todo_counts_label.setText(
            f"{c['completed']}/{c['total']} completed · {c['in_progress']} in progress · {c['pending']} pending · "
            f"{c['failed']} failed · {c['blocked']} blocked · {c['verification_pending']} awaiting verification"
        )
        self._update_context_stats()

    def selected_task_id(self) -> str | None:
        item = self.todo_tree.currentItem()
        return item.data(0, Qt.ItemDataRole.UserRole) if item is not None else None

    def _require_selected(self) -> str | None:
        tid = self.selected_task_id()
        if not tid:
            QMessageBox.information(self, "TODO", "Select a task first.")
        return tid

    def add_task(self) -> None:
        title, ok = QInputDialog.getText(self, "Add task", "Task title:")
        if not ok or not title.strip():
            return
        parent_id = None
        if self.selected_task_id() is not None:
            ans = QMessageBox.question(
                self, "Add task", "Add as a subtask of the selected task?\nYes = subtask, No = top-level task."
            )
            if ans == QMessageBox.StandardButton.Yes:
                parent_id = self.selected_task_id()
        try:
            self.app.todo_manager.add_task(title.strip(), parent_id=parent_id)
        except TodoError as exc:
            QMessageBox.warning(self, "TODO", exc.message)
        self.refresh_todos()

    def _task_action(self, action: str) -> None:
        tid = self._require_selected()
        if not tid:
            return
        todos = self.app.todo_manager
        try:
            if action == "start":
                result = todos.start_task(tid)
                self.app.events.publish(
                    Event(
                        kind="todo.started",
                        data={"action": "started", "task": result},
                        source="todo",
                        session_id=self.app.session_id,
                    )
                )
            elif action == "complete":
                ans = QMessageBox.question(
                    self,
                    "Complete task",
                    "Have you verified with fresh evidence that this task's goal is actually achieved?\n\n"
                    "Yes = mark verified · No = complete as UNVERIFIED · Cancel = abort",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No | QMessageBox.StandardButton.Cancel,
                )
                if ans == QMessageBox.StandardButton.Cancel:
                    return
                note, ok = QInputDialog.getText(self, "Complete task", "Verification note / evidence:")
                if not ok:
                    return
                result = todos.complete_task(
                    tid, verified=(ans == QMessageBox.StandardButton.Yes), verification_note=note
                )
                self.app.events.publish(
                    Event(
                        kind="todo.completed",
                        data={"action": "completed", "task": result},
                        source="todo",
                        session_id=self.app.session_id,
                    )
                )
            elif action == "fail":
                err, ok = QInputDialog.getText(self, "Fail task", "Error description:")
                if not ok or not err.strip():
                    return
                result = todos.fail_task(tid, err.strip())
                self.app.events.publish(
                    Event(
                        kind="todo.failed",
                        data={"action": "failed", "task": result},
                        source="todo",
                        session_id=self.app.session_id,
                    )
                )
            elif action == "reopen":
                result = todos.reopen_task(tid, "reopened from UI")
                self.app.events.publish(
                    Event(
                        kind="todo.reopened",
                        data={"action": "reopened", "task": result},
                        source="todo",
                        session_id=self.app.session_id,
                    )
                )
            elif action == "verify":
                passed = (
                    QMessageBox.question(self, "Verify task", "Did verification pass?")
                    == QMessageBox.StandardButton.Yes
                )
                note, ok = QInputDialog.getText(self, "Verify task", "Verification note:")
                if not ok:
                    return
                result = todos.verify_task(tid, passed, note)
                self.app.events.publish(
                    Event(
                        kind="todo.verified",
                        data={"action": "verified", "task": result},
                        source="todo",
                        session_id=self.app.session_id,
                    )
                )
            elif action in ("up", "down"):
                todos.move(tid, action)
            elif action == "delete":
                if (
                    QMessageBox.question(self, "Delete task", "Delete the selected task (and subtasks)?")
                    != QMessageBox.StandardButton.Yes
                ):
                    return
                todos.delete_task(tid, recursive=True)
                self.app.events.publish(
                    Event(
                        kind="todo.deleted",
                        data={"action": "deleted", "task": {"id": tid}},
                        source="todo",
                        session_id=self.app.session_id,
                    )
                )
        except TodoError as exc:
            QMessageBox.warning(self, "TODO", exc.message)
        self.refresh_todos()
        self.refresh_context()

    def _on_trace_filter(self, text: str) -> None:
        self._trace_filter = text

    def append_event(self, event: Any) -> None:
        kind = event.kind if hasattr(event, "kind") else event.get("kind", "")
        if not _TRACE_FILTERS.get(self._trace_filter, lambda k: True)(kind):
            return
        line = format_event_line(event)
        color = event_color(kind)
        sb = self.trace_view.verticalScrollBar()
        at_bottom = sb.value() >= sb.maximum() - 4
        cursor = self.trace_view.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.insertHtml(f'<span style="color:{color};">{_html_escape(line)}</span><br>')
        if at_bottom:
            sb.setValue(sb.maximum())

    # ------------------------------------------------------------------ #
    # Tool runner
    # ------------------------------------------------------------------ #

    def _on_tool_selected(self, index: int) -> None:
        if index < 0 or index >= len(self._tool_names):
            return
        tool = self.app.tool_registry.get(self._tool_names[index])
        if tool is None:
            return
        self.tool_desc.setText(f"<b>{tool.name}</b> — {tool.description}")
        self.tool_side.setText(f"Side effects: {tool.side_effects or 'none'}")
        self.tool_args.setPlainText(json_pretty(tool_arguments_template(tool.input_schema)))
        self.tool_result.clear()

    def select_tool(self, name: str) -> None:
        if name in self._tool_names:
            self.tool_combo.setCurrentIndex(self._tool_names.index(name))

    def run_tool(self) -> None:
        index = self.tool_combo.currentIndex()
        if index < 0:
            return
        name = self._tool_names[index]
        import json

        try:
            args = json.loads(self.tool_args.toPlainText() or "{}")
        except Exception as exc:
            self.tool_result.setPlainText(f"Invalid JSON arguments: {exc}")
            return
        if not isinstance(args, dict):
            self.tool_result.setPlainText("Arguments must be a JSON object.")
            return
        self.tool_run_btn.setEnabled(False)
        self.tool_status.setText(f"running {name}…")
        self.tool_result.setPlainText(f"→ {name}({json.dumps(args)})")

        def done(res: Any) -> None:
            self.tool_run_btn.setEnabled(True)
            self.tool_status.setText(f"{'ok' if res.ok else 'FAILED'} · {res.duration_ms:.1f} ms")
            self.tool_result.setPlainText(json_pretty(res.to_dict(), limit=60000))
            self.refresh_context()

        def fail(msg: str) -> None:
            self.tool_run_btn.setEnabled(True)
            self.tool_status.setText("error")
            self.tool_result.setPlainText(f"Unexpected error: {msg}")

        self.runner.submit(lambda: self.app.call_tool(name, args, origin="ui"), done, fail)

    # ------------------------------------------------------------------ #
    # Python runner
    # ------------------------------------------------------------------ #

    def run_python(self) -> None:
        code = self.python_edit.toPlainText()
        timeout = float(self.python_timeout.value())
        self.python_run_btn.setEnabled(False)
        self.python_status.setText("running…")
        self.python_output.setPlainText("")

        def done(res: Any) -> None:
            self.python_run_btn.setEnabled(True)
            d = res.data if res.ok else {}
            ok = bool(res.ok and d.get("ok"))
            self.python_status.setText(
                f"{'ok' if ok else 'FAILED'} · {d.get('duration_ms', res.duration_ms):.0f} ms · tools: {d.get('tool_calls') or []}"
            )
            lines = []
            if res.ok:
                if d.get("stdout"):
                    lines.append("── stdout ──\n" + d["stdout"].rstrip())
                if d.get("result") is not None or d.get("result_repr"):
                    lines.append(
                        "── result ──\n"
                        + json_pretty(d.get("result"))
                        + (f"\nrepr: {d.get('result_repr')}" if d.get("result_repr") else "")
                    )
                if d.get("error"):
                    err = d["error"]
                    lines.append(f"── error [{err.get('type')}] ──\n{err.get('message')}\n{err.get('traceback', '')}")
                if d.get("timed_out"):
                    lines.append("(execution was killed after the timeout)")
            else:
                lines.append(f"Tool error: {json_pretty(res.error)}")
            self.python_output.setPlainText("\n\n".join(lines) or "(no output)")
            self.refresh_context()

        def fail(msg: str) -> None:
            self.python_run_btn.setEnabled(True)
            self.python_status.setText("error")
            self.python_output.setPlainText(f"Unexpected error: {msg}")

        self.runner.submit(lambda: self.app.run_python(code, timeout_s=timeout, origin="ui"), done, fail)

    # ------------------------------------------------------------------ #
    # Context
    # ------------------------------------------------------------------ #

    def refresh_context(self) -> None:
        try:
            self.context_view.setPlainText(self.app.context_manager.summary_text())
        except Exception as exc:  # pragma: no cover
            self.context_view.setPlainText(f"Context summary unavailable: {exc}")
        self._update_context_stats()

    def compact_context(self) -> None:
        try:
            rec = self.app.context_manager.compact("manual")
            self.app.events.publish(
                Event(
                    kind="context.compacted",
                    data={
                        "compaction_id": rec["id"],
                        "events_compacted": rec["events_compacted"],
                        "tokens_before": rec["tokens_before"],
                        "tokens_after": rec["tokens_after"],
                        "trigger": "manual",
                    },
                    source="context",
                    session_id=self.app.session_id,
                )
            )
            self.refresh_context()
        except Exception as exc:
            QMessageBox.warning(self, "Compaction", f"Compaction failed: {exc}")


def _html_escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
