"""Testing POV view: operate the harness as its LLM, inspect multimodal observations,
review Code-as-Policy traces, run autonomous evaluations and review training samples.

The view never bypasses the production tool registry: manual tool calls are
submitted to :class:`~zion_agent.testing.interaction.POVSession`, which uses the
exact model-facing prompt/tool/execution pipeline.  Long operations run through
:class:`~zion_agent.ui.widgets.TaskRunner` (worker threads -> Qt main thread).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .widgets import card, code_view, json_pretty, muted, pill, section_title


class ZoomableImageView(QGraphicsView):
    """Pan/zoom image view (mouse wheel zoom, drag pan)."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._item: QGraphicsPixmapItem | None = None
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setMinimumHeight(220)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._zoom = 1.0

    def set_image_bytes(self, data: bytes) -> bool:
        pix = QPixmap()
        if not pix.loadFromData(data):
            self.clear_image("Image could not be decoded")
            return False
        self._scene.clear()
        self._item = self._scene.addPixmap(pix)
        self._scene.setSceneRect(self._item.boundingRect())
        self._zoom = 1.0
        self.fit()

    def fit(self) -> None:
        if self._item is not None:
            self.resetTransform()
            self.fitInView(self._item, Qt.AspectRatioMode.KeepAspectRatio)
            self._zoom = 1.0

    def clear_image(self, message: str = "") -> None:
        self._scene.clear()
        self._item = None
        if message:
            text = self._scene.addText(message)
            text.setDefaultTextColor(Qt.GlobalColor.gray)
            self._scene.setSceneRect(text.boundingRect())

    def wheelEvent(self, event) -> None:
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.15 if delta > 0 else 1 / 1.15
        self._zoom = max(0.1, min(20.0, self._zoom * factor))
        self.scale(factor, factor)


class TestingView(QWidget):
    """Human-in-the-loop LLM-POV inspection, manual tool calls and evaluation UI."""

    def __init__(self, app: Any, runner: Any, parent: QWidget | None = None):
        super().__init__(parent)
        self.app = app
        self.runner = runner
        self.manager = app.testing
        self.current_session_id: str | None = None
        self.last_snapshot: dict[str, Any] | None = None
        self._obs_records: list[dict[str, Any]] = []
        self._build_ui()
        self.refresh_scenarios()
        self.refresh_dataset()

    # ------------------------------------------------------------------ #
    # Layout
    # ------------------------------------------------------------------ #

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(6)

        head = QHBoxLayout()
        head.addWidget(section_title("Testing — operate as the LLM / inspect / evaluate"))
        self.session_label = pill("no POV session")
        head.addWidget(self.session_label)
        head.addStretch(1)
        root.addLayout(head)

        ctrl_frame, cl = card()
        root.addWidget(ctrl_frame)
        row1 = QHBoxLayout()
        self.objective_edit = QLineEdit()
        self.objective_edit.setPlaceholderText(
            "Objective for a fresh POV session (or leave empty to take over the current task)"
        )
        row1.addWidget(self.objective_edit, 1)
        self.start_btn = QPushButton("Start fresh POV")
        self.start_btn.clicked.connect(self.start_fresh)
        row1.addWidget(self.start_btn)
        self.takeover_btn = QPushButton("Take over current task")
        self.takeover_btn.clicked.connect(self.start_takeover)
        row1.addWidget(self.takeover_btn)
        cl.addLayout(row1)
        row2 = QHBoxLayout()
        self.reset_btn = QPushButton("Reset interaction")
        self.reset_btn.clicked.connect(self.reset_interaction)
        row2.addWidget(self.reset_btn)
        self.interrupt_btn = QPushButton("Interrupt")
        self.interrupt_btn.clicked.connect(self.interrupt_session)
        row2.addWidget(self.interrupt_btn)
        self.env_reset_btn = QPushButton("Reset environment (sim only)")
        self.env_reset_btn.clicked.connect(self.reset_environment)
        row2.addWidget(self.env_reset_btn)
        row2.addStretch(1)
        cl.addLayout(row2)
        self.status_label = muted("Start or take over a task to inspect the exact context supplied to the model.")
        cl.addWidget(self.status_label)
        self.context_stats = muted("")
        cl.addWidget(self.context_stats)

        self.tabs = QTabWidget()
        root.addWidget(self.tabs, 1)
        self._build_pov_tab()
        self._build_tool_tab()
        self._build_observation_tab()
        self._build_policy_tab()
        self._build_evaluation_tab()
        self._build_api_tab()

    def _build_pov_tab(self) -> None:
        w = QWidget()
        lay = QVBoxLayout(w)
        top = QHBoxLayout()
        self.readable_check = QCheckBox("Readable presentation of conversation (raw JSON when unchecked)")
        self.readable_check.setChecked(True)
        self.readable_check.stateChanged.connect(lambda *_: self._render_snapshot())
        top.addWidget(self.readable_check)
        top.addStretch(1)
        top.addWidget(muted("MODEL-FACING vs INSPECTION-ONLY tabs are labelled explicitly.", wrap=False))
        lay.addLayout(top)

        split = QSplitter(Qt.Orientation.Vertical)
        self.pov_tabs = QTabWidget()
        self.system_view = code_view()
        self.messages_view = code_view()
        self.tools_view = code_view()
        self.context_view = code_view()
        self.request_view = code_view()
        self.pov_tabs.addTab(self.system_view, "System prompt (model-facing)")
        self.pov_tabs.addTab(self.messages_view, "Conversation (model-facing)")
        self.pov_tabs.addTab(self.tools_view, "Tools & schemas (model-facing + inspection metadata)")
        self.pov_tabs.addTab(self.request_view, "Request / usage (model-facing)")
        self.pov_tabs.addTab(self.context_view, "Context state (INSPECTION-ONLY)")
        split.addWidget(self.pov_tabs)

        bottom = QWidget()
        bl = QVBoxLayout(bottom)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.addWidget(QLabel("Manual assistant response (normal final text):"))
        self.response_edit = QPlainTextEdit()
        self.response_edit.setMaximumHeight(90)
        self.response_edit.setPlaceholderText("Type the assistant's final/ordinary text response …")
        bl.addWidget(self.response_edit)
        brow = QHBoxLayout()
        self.send_text_btn = QPushButton("Submit text (final / EOS)")
        self.send_text_btn.clicked.connect(self.submit_text)
        brow.addWidget(self.send_text_btn)
        self.send_commentary_btn = QPushButton("Add commentary only (continue)")
        self.send_commentary_btn.clicked.connect(self.submit_commentary)
        brow.addWidget(self.send_commentary_btn)
        brow.addStretch(1)
        self.response_status = muted("")
        brow.addWidget(self.response_status)
        bl.addLayout(brow)
        split.addWidget(bottom)
        lay.addWidget(split)
        self.tabs.addTab(w, "LLM POV")

    def _build_tool_tab(self) -> None:
        w = QWidget()
        lay = QVBoxLayout(w)
        row = QHBoxLayout()
        row.addWidget(QLabel("Tool:"))
        self.tool_combo = QComboBox()
        self.tool_combo.setMinimumWidth(260)
        for t in self.app.tool_registry.list():
            self.tool_combo.addItem(t.name, t.name)
            self.tool_combo.setItemData(
                self.tool_combo.count() - 1,
                f"{t.description}\nSide effects: {t.side_effects}",
                Qt.ItemDataRole.ToolTipRole,
            )
        self.tool_combo.currentIndexChanged.connect(self._on_tool_selected)
        row.addWidget(self.tool_combo)
        self.execute_tool_btn = QPushButton("Execute tool through production registry")
        self.execute_tool_btn.clicked.connect(self.execute_manual_tool)
        row.addWidget(self.execute_tool_btn)
        row.addStretch(1)
        lay.addLayout(row)
        self.tool_schema_view = code_view(min_height=100)
        lay.addWidget(QLabel("Schema / available arguments:"))
        lay.addWidget(self.tool_schema_view)

        lay.addWidget(QLabel("JSON arguments (exact arguments sent to the tool):"))
        self.tool_args_edit = QPlainTextEdit()
        self.tool_args_edit.setMaximumHeight(110)
        self.tool_args_edit.setPlainText("{}")
        lay.addWidget(self.tool_args_edit)
        self.tool_result_label = muted("No tool result yet.")
        lay.addWidget(self.tool_result_label)
        self.tool_result_view = code_view()
        lay.addWidget(self.tool_result_view, 2)

        lay.addWidget(QLabel('Multiple tool calls in one assistant turn (JSON list or {"tool_calls": [...]}):'))
        self.multi_calls_edit = QPlainTextEdit()
        self.multi_calls_edit.setMaximumHeight(100)
        self.multi_calls_edit.setPlaceholderText('[{"id":"c1","name":"get_robot_state","arguments":{}}, ...]')
        lay.addWidget(self.multi_calls_edit)
        self.execute_multi_btn = QPushButton("Execute tool calls")
        self.execute_multi_btn.clicked.connect(self.execute_multi_calls)
        lay.addWidget(self.execute_multi_btn)
        self._on_tool_selected()
        self.tabs.addTab(w, "Manual Tool Calls")

    def _build_observation_tab(self) -> None:
        w = QWidget()
        lay = QVBoxLayout(w)
        row = QHBoxLayout()
        row.addWidget(QLabel("Observation:"))
        self.obs_combo = QComboBox()
        self.obs_combo.setMinimumWidth(360)
        self.obs_combo.currentIndexChanged.connect(self._on_observation_selected)
        row.addWidget(self.obs_combo)
        self.obs_refresh_btn = QPushButton("Refresh observations")
        self.obs_refresh_btn.clicked.connect(self.refresh_observations)
        row.addWidget(self.obs_refresh_btn)
        row.addWidget(QLabel("View:"))
        self.view_mode_combo = QComboBox()
        self.view_mode_combo.addItems(["combined", "original", "overlay", "depth"])
        self.view_mode_combo.currentIndexChanged.connect(lambda *_: self._render_observation())
        row.addWidget(self.view_mode_combo)
        row.addWidget(QLabel("Compare with:"))
        self.compare_combo = QComboBox()
        self.compare_combo.currentIndexChanged.connect(lambda *_: self._render_observation())
        row.addWidget(self.compare_combo)
        self.fit_btn = QPushButton("Fit zoom")
        self.fit_btn.clicked.connect(lambda: (self.obs_view.fit(), self.obs_compare_view.fit()))
        row.addWidget(self.fit_btn)
        lay.addLayout(row)

        self.obs_note = muted(
            "Observations shown here are the actual outputs/paths recorded from model-facing tool results; only composited overlays are shown (no standalone B&W mask images)."
        )
        lay.addWidget(self.obs_note)
        split = QSplitter(Qt.Orientation.Horizontal)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        img_row = QHBoxLayout()
        self.obs_view = ZoomableImageView()
        self.obs_compare_view = ZoomableImageView()
        img_row.addWidget(self.obs_view, 1)
        img_row.addWidget(self.obs_compare_view, 1)
        ll.addLayout(img_row)
        ll.addWidget(QLabel("Latest model-supplied observation per camera (simultaneous):"))
        self.camera_grid_host = QWidget()
        self.camera_grid = QGridLayout(self.camera_grid_host)
        self.camera_grid.setContentsMargins(0, 0, 0, 0)
        ll.addWidget(self.camera_grid_host)
        split.addWidget(left)
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.addWidget(QLabel("Segmentation instances (toggle masks in the combined overlay):"))
        self.mask_list = QListWidget()
        self.mask_list.setMaximumWidth(300)
        self.mask_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.mask_list.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.mask_list.itemChanged.connect(lambda *_: self._render_observation())
        rl.addWidget(self.mask_list)
        rl.addWidget(QLabel("Evidence / metadata (depth scale, validity, alignment, instance metadata, origins):"))
        self.obs_meta_view = code_view()
        rl.addWidget(self.obs_meta_view, 1)
        split.addWidget(right)
        split.setSizes([700, 360])
        lay.addWidget(split, 1)
        self.tabs.addTab(w, "Observations / Multimodal")

    def _build_policy_tab(self) -> None:
        w = QWidget()
        lay = QVBoxLayout(w)
        row = QHBoxLayout()
        row.addWidget(QLabel("Code-as-Policy execution:"))
        self.policy_combo = QComboBox()
        self.policy_combo.currentIndexChanged.connect(self._render_policy)
        row.addWidget(self.policy_combo)
        row.addStretch(1)
        lay.addLayout(row)
        lay.addWidget(QLabel("Generated source code:"))
        self.policy_code_view = code_view()
        lay.addWidget(self.policy_code_view, 1)
        lay.addWidget(
            QLabel(
                "Execution environment, intermediate tool calls/results, script-scoped config changes, robot state, logs/errors:"
            )
        )
        self.policy_trace_view = code_view()
        lay.addWidget(self.policy_trace_view, 2)
        self.tabs.addTab(w, "Code as Policy")

    def _build_evaluation_tab(self) -> None:
        w = QWidget()
        lay = QVBoxLayout(w)
        row = QHBoxLayout()
        row.addWidget(QLabel("Scenario:"))
        self.scenario_combo = QComboBox()
        self.scenario_combo.setMinimumWidth(300)
        row.addWidget(self.scenario_combo)
        self.eval_iters = QSpinBox()
        self.eval_iters.setRange(1, 60)
        self.eval_iters.setValue(8)
        row.addWidget(QLabel("Max iterations:"))
        row.addWidget(self.eval_iters)
        self.eval_record_check = QCheckBox("Record dataset episode")
        row.addWidget(self.eval_record_check)
        self.eval_attempts = QSpinBox()
        self.eval_attempts.setRange(1, 5)
        self.eval_attempts.setValue(1)
        row.addWidget(QLabel("Loop attempts:"))
        row.addWidget(self.eval_attempts)
        row.addStretch(1)
        lay.addLayout(row)
        row2 = QHBoxLayout()
        row2.addWidget(QLabel("Provider:"))
        self.provider_label = muted("")
        row2.addWidget(self.provider_label, 1)
        self.eval_run_btn = QPushButton("Run evaluation")
        self.eval_run_btn.setToolTip("Autonomous attempt using the same LLM interface")
        self.eval_run_btn.clicked.connect(self.run_evaluation)
        row2.addWidget(self.eval_run_btn)
        self.eval_loop_btn = QPushButton("Run evaluation loop")
        self.eval_loop_btn.clicked.connect(self.run_evaluation_loop)
        row2.addWidget(self.eval_loop_btn)
        lay.addLayout(row2)
        self.eval_status = muted(
            "Evaluation results include independent verification, classification and post-attempt failure diagnosis. Unavailable scenarios are reported honestly."
        )
        lay.addWidget(self.eval_status)
        split = QSplitter(Qt.Orientation.Vertical)
        self.eval_result_view = code_view()
        split.addWidget(self.eval_result_view)

        ds = QWidget()
        dl = QVBoxLayout(ds)
        dl.setContentsMargins(0, 0, 0, 0)
        dl.addWidget(
            QLabel(
                "Training dataset (review confirmed-success trajectories; failures preserved but excluded from training)"
            )
        )
        drow = QHBoxLayout()
        self.refresh_ds_btn = QPushButton("Refresh samples")
        self.refresh_ds_btn.clicked.connect(self.refresh_dataset)
        drow.addWidget(self.refresh_ds_btn)
        self.reviewer_edit = QLineEdit("ui_operator")
        self.reviewer_edit.setMaximumWidth(120)
        drow.addWidget(QLabel("Reviewer:"))
        drow.addWidget(self.reviewer_edit)
        self.approve_btn = QPushButton("Approve (suitable for training)")
        self.approve_btn.clicked.connect(lambda: self._review_selected("approve"))
        drow.addWidget(self.approve_btn)
        self.reject_btn = QPushButton("Reject / exclude")
        self.reject_btn.clicked.connect(lambda: self._review_selected("reject"))
        drow.addWidget(self.reject_btn)
        self.export_sft_btn = QPushButton("Export Qwen SFT + all")
        self.export_sft_btn.clicked.connect(self.export_dataset)
        drow.addWidget(self.export_sft_btn)
        dl.addLayout(drow)
        self.ds_table = QTableWidget(0, 6)
        self.ds_table.setHorizontalHeaderLabels(
            ["sample_id", "objective", "confirmation", "review", "suitable", "labels"]
        )
        self.ds_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.ds_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.ds_table.setMaximumHeight(180)
        dl.addWidget(self.ds_table)
        self.review_notes = QLineEdit()
        self.review_notes.setPlaceholderText("Review notes (optional)")
        dl.addWidget(self.review_notes)
        self.ds_status = muted("")
        dl.addWidget(self.ds_status)
        split.addWidget(ds)
        split.setSizes([420, 240])
        lay.addWidget(split, 1)
        self.tabs.addTab(w, "Evaluation & Dataset")

    def _build_api_tab(self) -> None:
        w = QWidget()
        lay = QVBoxLayout(w)
        row = QHBoxLayout()
        row.addWidget(QLabel("Host:"))
        self.api_host = QLineEdit("127.0.0.1")
        self.api_host.setMaximumWidth(140)
        row.addWidget(self.api_host)
        row.addWidget(QLabel("Port:"))
        self.api_port = QSpinBox()
        self.api_port.setRange(1, 65535)
        self.api_port.setValue(8770)
        row.addWidget(self.api_port)
        self.api_start_btn = QPushButton("Start OpenCode API")
        self.api_start_btn.clicked.connect(self.start_api)
        row.addWidget(self.api_start_btn)
        self.api_stop_btn = QPushButton("Stop API")
        self.api_stop_btn.clicked.connect(self.stop_api)
        row.addWidget(self.api_stop_btn)
        row.addStretch(1)
        lay.addLayout(row)
        self.api_status_label = muted("OpenCode API is stopped. Start it to expose the documented localhost JSON API.")
        lay.addWidget(self.api_status_label)
        self.api_info_view = code_view()
        lay.addWidget(self.api_info_view, 1)
        self.tabs.addTab(w, "OpenCode API")

    # ------------------------------------------------------------------ #
    # Session actions
    # ------------------------------------------------------------------ #

    def _require_session(self) -> str | None:
        if not self.current_session_id:
            self.status_label.setText("No active POV session yet — start one or take over the task.")
            return None
        return self.current_session_id

    def start_fresh(self) -> None:
        objective = self.objective_edit.text().strip()
        if not objective:
            self.status_label.setText("Enter an objective to start a fresh POV session.")
            return
        self.status_label.setText("Starting POV session …")
        self.runner.submit(
            lambda: self.manager.create_session(objective, manual=True),
            lambda s: self._on_session_created(s),
            lambda msg: self.status_label.setText(f"Could not start POV session: {msg}"),
        )

    def start_takeover(self) -> None:
        objective = self.objective_edit.text().strip()
        self.status_label.setText("Taking over current task …")
        self.runner.submit(
            lambda: self.manager.create_session(objective, take_over=True, manual=True),
            lambda s: self._on_session_created(s),
            lambda msg: self.status_label.setText(f"Could not take over task: {msg}"),
        )

    def _on_session_created(self, session: Any) -> None:
        self.current_session_id = session.session_id
        self._after_action(f"Session {session.session_id} active — objective: {session.objective[:120]}")

    def reset_interaction(self) -> None:
        sid = self._require_session()
        if not sid:
            return
        objective = self.objective_edit.text().strip() or None
        self.status_label.setText("Resetting interaction (environment unchanged unless Reset environment is used) …")
        self.runner.submit(
            lambda: self.manager.reset_session(sid, objective),
            lambda res: self._after_action(
                f"Interaction reset: status={res.get('status')} objective={str(res.get('objective'))[:100]}"
            ),
            lambda msg: self.status_label.setText(f"Reset failed: {msg}"),
        )

    def interrupt_session(self) -> None:
        sid = self._require_session()
        if not sid:
            return
        try:
            res = self.manager.interrupt(sid)
            self._after_action(f"Session interrupted: {res.get('reason')}")
        except Exception as exc:
            self.status_label.setText(f"Interrupt failed: {exc}")

    def reset_environment(self) -> None:
        self.status_label.setText("Resetting environment (simulation only; physical reset is refused) …")
        self.runner.submit(
            lambda: self.manager.reset_environment(),
            lambda res: self._after_action(f"Environment reset: {json.dumps(res)}"),
            lambda msg: self.status_label.setText(f"Environment reset failed: {msg}"),
        )

    def submit_text(self) -> None:
        sid = self._require_session()
        if not sid:
            return
        text = self.response_edit.toPlainText()
        self.response_status.setText("Submitting text …")
        self.runner.submit(
            lambda: self.manager.submit_response(sid, {"text": text, "end": True, "stop_reason": "final_answer"}),
            lambda res: self._on_response_done(res, "Text submitted (final)."),
            lambda msg: self.response_status.setText(f"Submit failed: {msg}"),
        )

    def submit_commentary(self) -> None:
        sid = self._require_session()
        if not sid:
            return
        text = self.response_edit.toPlainText()
        self.response_status.setText("Adding commentary (continuing) …")
        self.runner.submit(
            lambda: self.manager.submit_response(sid, {"text": text, "end": False}),
            lambda res: self._on_response_done(res, "Commentary added; interaction still open."),
            lambda msg: self.response_status.setText(f"Submit failed: {msg}"),
        )

    def _on_response_done(self, res: dict[str, Any], note: str) -> None:
        self.response_status.setText(note)
        self.response_edit.clear()
        self.status_label.setText(f"{note} Status: {res.get('status')} / {res.get('stop_reason', '')}")
        self._refresh_all()

    # ------------------------------------------------------------------ #
    # Manual tool calls
    # ------------------------------------------------------------------ #

    def _on_tool_selected(self) -> None:
        name = self.tool_combo.currentData()
        tool = self.app.tool_registry.get(name) if name else None
        if tool is None:
            self.tool_schema_view.setPlainText("")
            return
        self.tool_schema_view.setPlainText(
            json_pretty(
                {
                    "name": tool.name,
                    "description": tool.description,
                    "category": tool.category,
                    "input_schema": tool.input_schema,
                    "side_effects": tool.side_effects,
                    "returns": tool.returns,
                    "destructive": tool.destructive,
                }
            )
        )

    @staticmethod
    def _parse_json_object(text: str) -> dict[str, Any] | None:
        try:
            val = json.loads(text or "{}")
        except Exception:
            return None
        return val if isinstance(val, dict) else None

    def execute_manual_tool(self) -> None:
        sid = self._require_session()
        if not sid:
            return
        name = self.tool_combo.currentData()
        args = self._parse_json_object(self.tool_args_edit.toPlainText())
        if args is None:
            self.tool_result_label.setText("Arguments must be a valid JSON object.")
            return
        self.tool_result_label.setText(f"Executing {name} through ToolRegistry …")
        self.runner.submit(
            lambda: self.manager.execute_tool(sid, name, args),
            self._on_tool_result,
            lambda msg: self.tool_result_label.setText(f"Tool execution error: {msg}"),
        )

    def execute_multi_calls(self) -> None:
        sid = self._require_session()
        if not sid:
            return
        try:
            raw = json.loads(self.multi_calls_edit.toPlainText() or "[]")
        except Exception as exc:
            self.tool_result_label.setText(f"Invalid JSON: {exc}")
            return
        calls = raw.get("tool_calls") if isinstance(raw, dict) else raw
        if not isinstance(calls, list) or not calls:
            self.tool_result_label.setText("Provide a non-empty JSON list of tool calls.")
            return
        self.tool_result_label.setText(f"Executing {len(calls)} tool calls in one assistant turn …")
        self.runner.submit(
            lambda: self.manager.submit_tool_calls(sid, calls),
            lambda out: self._on_multi_result(out),
            lambda msg: self.tool_result_label.setText(f"Tool call turn error: {msg}"),
        )

    def _on_tool_result(self, result: dict[str, Any]) -> None:
        ok = bool(result.get("ok"))
        err = (result.get("error") or {}).get("code") if isinstance(result.get("error"), dict) else ""
        self.tool_result_label.setText(
            f"{result.get('name', 'tool')}: ok={ok} · duration_ms={result.get('duration_ms')} · status={result.get('status')}"
            + (f" · error={err}" if err else "")
        )
        self.tool_result_view.setPlainText(
            json_pretty(
                {k: v for k, v in result.items() if k != "raw"} if isinstance(result.get("raw"), dict) else result
            )
        )
        self._refresh_all()

    def _on_multi_result(self, out: dict[str, Any]) -> None:
        results = out.get("results") or []
        self.tool_result_label.setText(
            f"Executed {len(results)} call(s); status={out.get('status')}; ok={[r.get('ok') for r in results]}"
        )
        self.tool_result_view.setPlainText(json_pretty(results))
        self._refresh_all()

    # ------------------------------------------------------------------ #
    # Snapshot rendering
    # ------------------------------------------------------------------ #

    def _after_action(self, message: str) -> None:
        self.status_label.setText(message)
        self._refresh_all()

    def _refresh_all(self) -> None:
        try:
            self.refresh_snapshot()
        except Exception as exc:  # pragma: no cover
            self.status_label.setText(f"Snapshot refresh failed: {exc}")
        try:
            self.refresh_observations()
        except Exception:  # pragma: no cover
            pass
        try:
            self.refresh_scenarios()
            self.refresh_dataset()
        except Exception:  # pragma: no cover
            pass
        try:
            provider = self.app.llm.provider
            self.provider_label.setText(provider.name if provider is not None else "none (configure in Configuration)")
        except Exception:
            self.provider_label.setText("unknown")

    def refresh(self) -> None:
        self._refresh_all()

    def refresh_snapshot(self) -> None:
        sid = self.current_session_id
        if not sid:
            return
        try:
            snap = self.manager.snapshot(sid)
        except Exception as exc:
            self.status_label.setText(f"Could not read snapshot: {exc}")
            return
        self.last_snapshot = snap
        self.session_label.setText(f"{sid} · {snap.get('status')}")
        mf = snap["model_facing"]
        ctx = mf["context"]
        reported = (
            "reported " + str(ctx.get("reported_total_tokens"))
            if ctx.get("reported_usage_available")
            else "Unavailable (provider-reported)"
        )
        self.context_stats.setText(
            f"Provider: {(mf.get('provider') or {}).get('name')} / {(mf.get('provider') or {}).get('model')} · "
            f"Context window: {ctx.get('context_window') or 'unknown'} · "
            f"Estimated context tokens: {ctx.get('context_estimated_tokens')} (estimated) · "
            f"Provider usage: {reported} · Objective: {str(snap.get('objective', ''))[:100]}"
        )
        self._render_snapshot()

    def _render_snapshot(self) -> None:
        snap = self.last_snapshot
        if not snap:
            return
        mf = snap["model_facing"]
        insp = snap["inspection_only"]
        self.system_view.setPlainText(mf.get("system_prompt", ""))
        if self.readable_check.isChecked():
            self.messages_view.setPlainText(insp.get("readable_transcript") or "")
            self.messages_view.setToolTip(
                "Human-readable rendering of the exact model-facing messages; uncheck for raw JSON."
            )
        else:
            self.messages_view.setPlainText(json_pretty(mf.get("messages") or []))
        self.tools_view.setPlainText(
            json_pretty(
                {
                    "MODEL-FACING provider-dialect tools (sent to the model)": mf.get("tools_provider_dialect"),
                    "MODEL-FACING canonical tool definitions": mf.get("tools"),
                    "INSPECTION-ONLY tool metadata (not sent as separate fields)": insp.get("tools_metadata"),
                }
            )
        )
        self.request_view.setPlainText(
            json_pretty(
                {
                    "MODEL-FACING wire request (no auth headers)": mf.get("wire_request"),
                    "MODEL-FACING context window/usage": mf.get("context"),
                    "INSPECTION-ONLY llm manager status": insp.get("llm_manager_status"),
                }
            )
        )
        self.context_view.setPlainText(
            "INSPECTION-ONLY: not sent as separate fields; the structured context is rendered into the system prompt.\n\n"
            + json_pretty(
                {
                    "context_payload": insp.get("context_payload"),
                    "version": insp.get("version"),
                    "environment_initial": insp.get("environment_initial"),
                    "turn_requests": insp.get("turn_requests"),
                    "resets": insp.get("resets"),
                }
            )
        )
        self._refresh_policies(insp.get("policies") or [])

    def _refresh_policies(self, policies: list[dict[str, Any]]) -> None:
        self._policies = policies
        current = self.policy_combo.currentIndex()
        self.policy_combo.blockSignals(True)
        self.policy_combo.clear()
        for i, p in enumerate(policies):
            data = p.get("result") or {}
            label = f"{i}: {p.get('tool')} — {p.get('script') or p.get('tool_call_id')} — ok={data.get('ok') if isinstance(data, dict) else '?'}"
            self.policy_combo.addItem(label, i)
        if policies and current >= 0:
            self.policy_combo.setCurrentIndex(min(current, len(policies) - 1))
        self.policy_combo.blockSignals(False)
        self._render_policy()

    def _render_policy(self) -> None:
        policies = getattr(self, "_policies", [])
        idx = self.policy_combo.currentIndex()
        if idx < 0 or idx >= len(policies):
            self.policy_code_view.setPlainText("No Code-as-Policy execution recorded in this session yet.")
            self.policy_trace_view.setPlainText("")
            return
        p = policies[idx]
        result = p.get("result") if isinstance(p.get("result"), dict) else {}
        code = p.get("code") or result.get("code") or (result.get("script") or {}).get("code") or ""
        self.policy_code_view.setPlainText(code)
        trace = {
            "execution_environment": result.get("execution_environment"),
            "script_metadata": result.get("script"),
            "tool_exchanges": result.get("tool_exchanges"),
            "script_config_history": result.get("script_config_history"),
            "robot_state_before": result.get("robot_state_before"),
            "robot_state_after": result.get("robot_state_after"),
            "stdout": result.get("stdout"),
            "result": result.get("result"),
            "error": result.get("error"),
            "timed_out": result.get("timed_out"),
            "duration_ms": result.get("duration_ms"),
            "model_queries": result.get("model_queries"),
        }
        self.policy_trace_view.setPlainText(json_pretty(trace))

    # ------------------------------------------------------------------ #
    # Observations
    # ------------------------------------------------------------------ #

    def refresh_observations(self) -> None:
        sid = self.current_session_id
        records = self.manager.observations.list(session_id=sid) if sid else []
        self._obs_records = records
        current_id = self.obs_combo.currentData()
        self.obs_combo.blockSignals(True)
        self.obs_combo.clear()
        for r in records:
            label = (
                f"{r['tool']} · cam={r.get('camera') or '-'} · masks={r['mask_count']} · "
                f"depth={'yes' if r.get('depth_available') else 'no'} · {r['observation_id']}"
            )
            self.obs_combo.addItem(label, r["observation_id"])
        if current_id:
            idx = self.obs_combo.findData(current_id)
            if idx >= 0:
                self.obs_combo.setCurrentIndex(idx)
        self.obs_combo.blockSignals(False)
        self._refresh_camera_grid(records)
        self._on_observation_selected()

    def _refresh_camera_grid(self, records: list[dict[str, Any]]) -> None:
        while self.camera_grid.count():
            item = self.camera_grid.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        latest: dict[str, dict[str, Any]] = {}
        for r in records:
            if r.get("original_image_path") or r.get("overlay_path"):
                latest[str(r.get("camera") or "unknown")] = r
        for i, (cam, r) in enumerate(sorted(latest.items())[:4]):
            lbl = QLabel(f"{cam} · {r.get('tool')} · {r.get('observation_id')}")
            lbl.setObjectName("muted")
            img = QLabel()
            img.setMinimumSize(140, 100)
            img.setMaximumHeight(140)
            img.setAlignment(Qt.AlignmentFlag.AlignCenter)
            # Prefer the composited SAM overlay (original frame + tinted masks);
            # never render a standalone black-and-white mask image.
            overlay = r.get("overlay_path")
            source = overlay if overlay and Path(str(overlay)).exists() else r.get("original_image_path")
            try:
                if source:
                    p = Path(str(source))
                    if p.exists():
                        pix = QPixmap(str(p))
                        if not pix.isNull():
                            img.setPixmap(
                                pix.scaled(
                                    220,
                                    130,
                                    Qt.AspectRatioMode.KeepAspectRatio,
                                    Qt.TransformationMode.SmoothTransformation,
                                )
                            )
            except Exception:
                pass
            col, row = i % 2, i // 2
            self.camera_grid.addWidget(lbl, row * 2, col)
            self.camera_grid.addWidget(img, row * 2 + 1, col)

    def _selected_obs_id(self) -> str | None:
        oid = self.obs_combo.currentData()
        return str(oid) if oid else None

    def _on_observation_selected(self) -> None:
        oid = self._selected_obs_id()
        self.mask_list.blockSignals(True)
        self.mask_list.clear()
        if not oid:
            self.mask_list.blockSignals(False)
            self.obs_view.clear_image("No observations recorded in this session yet.")
            self.obs_compare_view.clear_image("Compare view")
            self.obs_meta_view.setPlainText("")
            return
        try:
            obs = self.manager.observations.get(oid)
        except Exception as exc:
            self.mask_list.blockSignals(False)
            self.obs_meta_view.setPlainText(str(exc))
            return
        for m in obs.get("masks") or []:
            score = m.get("score")
            score_s = f"{float(score):.2f}" if isinstance(score, (int, float)) else str(score or "-")
            item = QListWidgetItem(f"#{m.get('mask_index')} {m.get('label')} · {score_s}")
            item.setToolTip(f"bbox={m.get('bbox_xyxy')} · area={m.get('area_px')} px · centroid={m.get('centroid_px')}")
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked)
            item.setData(Qt.ItemDataRole.UserRole, m.get("mask_index"))
            self.mask_list.addItem(item)
        self.mask_list.blockSignals(False)
        # Compare combo lists observations of the same camera.
        self.compare_combo.blockSignals(True)
        self.compare_combo.clear()
        self.compare_combo.addItem("(none)", None)
        cam = obs.get("camera")
        for r in self._obs_records:
            if r["observation_id"] != oid and (not cam or r.get("camera") == cam):
                self.compare_combo.addItem(f"{r['tool']} · {r['observation_id']}", r["observation_id"])
        self.compare_combo.blockSignals(False)
        meta = {k: v for k, v in obs.items() if k != "exact_tool_result_data"}
        meta["depth"] = obs.get("depth")
        meta["inspection_assets"] = obs.get("inspection_assets")
        self.obs_meta_view.setPlainText(
            "INSPECTION-ONLY metadata (actual recorded output; derived previews are labelled):\n" + json_pretty(meta)
        )
        self._render_observation()

    def _selected_mask_indexes(self) -> list[int]:
        out = []
        for i in range(self.mask_list.count()):
            it = self.mask_list.item(i)
            if it.checkState() == Qt.CheckState.Checked:
                val = it.data(Qt.ItemDataRole.UserRole)
                if val is not None:
                    out.append(int(val))
        return out

    def _load_asset_into(self, view: ZoomableImageView, oid: str, mode: str) -> str:
        try:
            selected = self._selected_mask_indexes() if mode == "combined" else None
            if mode == "combined" and not selected:
                # If no masks checked, show original when available.
                data, media, meta = self.manager.observations.asset_bytes(oid, "original")
            else:
                data, media, meta = self.manager.observations.asset_bytes(oid, mode, selected_masks=selected)
            view.set_image_bytes(data)
            return f"{mode}: {meta.get('source', '')}"
        except Exception as exc:
            msg = getattr(exc, "message", str(exc))
            view.clear_image(f"{mode} unavailable\n{msg}")
            return f"{mode}: unavailable ({msg})"

    def _render_observation(self) -> None:
        oid = self._selected_obs_id()
        if not oid:
            return
        mode = self.view_mode_combo.currentText()
        note = self._load_asset_into(self.obs_view, oid, mode)
        cmp_id = self.compare_combo.currentData()
        if cmp_id:
            self._load_asset_into(self.obs_compare_view, str(cmp_id), mode)
        else:
            self.obs_compare_view.clear_image("Select 'Compare with' to inspect another observation/time")
        self.obs_note.setText(
            "Observations are actual recorded tool outputs; derived previews/mask composites are labelled. " + note
        )

    # ------------------------------------------------------------------ #
    # Evaluation & dataset
    # ------------------------------------------------------------------ #

    def refresh_scenarios(self) -> None:
        current = self.scenario_combo.currentData()
        self.scenario_combo.blockSignals(True)
        self.scenario_combo.clear()
        for sc in self.manager.list_scenarios():
            label = sc["name"] + (
                "" if sc.get("available") else "  [UNAVAILABLE: " + str(sc.get("unavailable_reason", ""))[:60] + "]"
            )
            self.scenario_combo.addItem(label, sc["id"])
        if current:
            idx = self.scenario_combo.findData(current)
            if idx >= 0:
                self.scenario_combo.setCurrentIndex(idx)
        self.scenario_combo.blockSignals(False)
        provider = self.app.llm.provider
        self.provider_label.setText(provider.name if provider is not None else "none (configure a provider)")

    def run_evaluation(self) -> None:
        sid = self.scenario_combo.currentData()
        if not sid:
            return
        self.eval_status.setText("Running autonomous evaluation attempt through the model-facing POV interface …")
        self.runner.submit(
            lambda: self.manager.evaluate_scenario(
                sid,
                max_iterations=int(self.eval_iters.value()),
                record_episode=self.eval_record_check.isChecked(),
            ),
            self._on_evaluation_done,
            lambda msg: self.eval_status.setText(f"Evaluation error: {msg}"),
        )

    def run_evaluation_loop(self) -> None:
        sid = self.scenario_combo.currentData()
        if not sid:
            return
        self.eval_status.setText("Running evaluation loop (diagnose, reset, repeat; authorized fixes only) …")
        self.runner.submit(
            lambda: self.manager.run_evaluation_loop(
                sid,
                max_attempts=int(self.eval_attempts.value()),
                max_iterations=int(self.eval_iters.value()),
                record_episode=self.eval_record_check.isChecked(),
            ),
            self._on_loop_done,
            lambda msg: self.eval_status.setText(f"Evaluation loop error: {msg}"),
        )

    def _format_evaluation(self, res: dict[str, Any]) -> dict[str, Any]:
        keep = {
            k: res.get(k)
            for k in (
                "run_id",
                "scenario",
                "status",
                "classification",
                "verification",
                "diagnosis",
                "telemetry",
                "episode_id",
                "initial_environment",
                "final_environment",
                "error",
                "scenario_fingerprint",
            )
        }
        sess = res.get("session") or {}
        keep["session_summary"] = {
            "session_id": sess.get("session_id"),
            "status": sess.get("status"),
            "stop_reason": sess.get("stop_reason"),
            "final_text": sess.get("final_text"),
            "messages": len(sess.get("messages") or []),
            "tool_calls": [
                {"name": t.get("name"), "ok": t.get("ok"), "error": t.get("error")}
                for t in sess.get("tool_calls") or []
            ],
        }
        return keep

    def _on_evaluation_done(self, res: dict[str, Any]) -> None:
        v = res.get("verification") or {}
        self.eval_status.setText(
            f"Evaluation {res.get('run_id')}: classification={res.get('classification')} · "
            f"outcome={v.get('outcome')} · verified={v.get('verified')} · "
            f"diagnosis={(res.get('diagnosis') or {}).get('primary_component', '-')}"
        )
        self.eval_result_view.setPlainText(json_pretty(self._format_evaluation(res)))
        self.refresh_dataset()

    def _on_loop_done(self, res: dict[str, Any]) -> None:
        comp = res.get("comparison") or {}
        self.eval_status.setText(
            f"Loop {res.get('loop_id')}: attempts={comp.get('attempt_count')} · "
            f"final={res.get('final_classification')} · improved={comp.get('improved')} · "
            f"fixes applied={comp.get('fixes_applied')} rejected={comp.get('fixes_rejected')}"
        )
        self.eval_result_view.setPlainText(json_pretty(res))
        self.refresh_dataset()

    def refresh_dataset(self) -> None:
        try:
            samples = self.manager.dataset.list_samples()
        except Exception as exc:
            self.ds_status.setText(f"Dataset unavailable: {exc}")
            return
        self.ds_table.setRowCount(len(samples))
        for r, s in enumerate(samples):
            cols = [
                s["id"],
                str(s.get("objective", ""))[:80],
                s["confirmation_status"],
                s["review_status"],
                "yes" if s["suitable_for_training"] else "no",
                ", ".join(s.get("quality_labels") or []),
            ]
            for c, val in enumerate(cols):
                self.ds_table.setItem(r, c, QTableWidgetItem(str(val)))
            self.ds_table.item(r, 0).setData(Qt.ItemDataRole.UserRole, s["id"])
        if samples:
            self.ds_status.setText(
                f"{len(samples)} sample(s): {sum(1 for s in samples if s['suitable_for_training'])} approved for training; "
                "failures preserved but excluded until reviewed."
            )
        else:
            self.ds_status.setText("No training samples yet. Run an evaluation or add a POV session.")

    def _selected_sample_id(self) -> str | None:
        row = self.ds_table.currentRow()
        if row < 0:
            return None
        item = self.ds_table.item(row, 0)
        return item.data(Qt.ItemDataRole.UserRole) if item is not None else (item.text() if item else None)

    def _review_selected(self, decision: str) -> None:
        sid = self._selected_sample_id()
        if not sid:
            self.ds_status.setText("Select a sample row first.")
            return
        reviewer = self.reviewer_edit.text().strip() or "ui_operator"
        notes = self.review_notes.text()
        msg = ""
        try:
            s = self.manager.dataset.review(sid, reviewer=reviewer, decision=decision, notes=notes)
            msg = f"{sid}: {s['review_status']} · suitable={s['suitable_for_training']} · labels={s['quality_labels']}"
        except Exception as exc:
            msg = f"Review failed: {getattr(exc, 'message', exc)}"
        # Refresh table first, then write the outcome text last so it is not overwritten.
        self.refresh_dataset()
        self.ds_status.setText(msg)

    def export_dataset(self) -> None:
        self.ds_status.setText("Exporting training dataset (Qwen SFT + excluded records + LeRobot links) …")
        self.runner.submit(
            lambda: self.manager.export_dataset(),
            lambda m: self.ds_status.setText(
                f"Exported to {(m.get('qwen_sft') or {}).get('file')} · rows={(m.get('qwen_sft') or {}).get('rows')} "
                f"· excluded={(m.get('qwen_sft') or {}).get('excluded_rows')}"
            ),
            lambda msg: self.ds_status.setText(f"Export failed: {msg}"),
        )

    # ------------------------------------------------------------------ #
    # OpenCode API
    # ------------------------------------------------------------------ #

    def start_api(self) -> None:
        self.api_status_label.setText("Starting OpenCode API …")
        host = self.api_host.text().strip() or "127.0.0.1"
        port = int(self.api_port.value())
        self.runner.submit(
            lambda: self.manager.start_api(host=host, port=port),
            self._on_api_status,
            lambda msg: self.api_status_label.setText(f"API start failed: {msg}"),
        )

    def stop_api(self) -> None:
        self.runner.submit(
            lambda: self.manager.stop_api(),
            self._on_api_status,
            lambda msg: self.api_status_label.setText(f"API stop failed: {msg}"),
        )

    def _on_api_status(self, st: dict[str, Any]) -> None:
        self.api_status_label.setText(json.dumps(st))
        self.api_info_view.setPlainText(
            json_pretty(
                {
                    "status": st,
                    "auth": "Send Authorization: Bearer <token> when token_required is true (token env default ZION_AGENT_TESTING_TOKEN).",
                    "endpoints": [
                        "GET /status",
                        "GET /tools",
                        "GET /scenarios",
                        "POST /sessions {objective, take_over}",
                        "GET /sessions/{id}/context?model_only=1",
                        "GET /sessions/{id}/messages",
                        "GET /sessions/{id}/tools",
                        "GET /sessions/{id}/observations",
                        "GET /sessions/{id}/policies",
                        "GET /sessions/{id}/logs",
                        "POST /sessions/{id}/response {text|tool_calls}",
                        "POST /sessions/{id}/tool_calls",
                        "POST /sessions/{id}/tools/execute {name, arguments}",
                        "POST /sessions/{id}/interrupt",
                        "POST /sessions/{id}/reset",
                        "POST /sessions/{id}/replay {execute_tools}",
                        "POST /environment/reset",
                        "GET /observations/{id}",
                        "GET /observations/{id}/asset/{original|overlay|depth|depth_npy|combined}",
                        "GET /observations/{id}/pointcloud",
                        "POST /evaluate {scenario_id}",
                        "POST /evaluate/loop",
                        "GET /evaluations/{run_id}",
                        "GET /dataset/samples",
                        "POST /dataset/samples/{id}/review",
                        "POST /dataset/export",
                        "GET /logs",
                        "GET /source?path=...",
                        "GET /source/search?q=...",
                    ],
                }
            )
        )
