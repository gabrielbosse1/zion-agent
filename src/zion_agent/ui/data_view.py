"""Data view: dataset episodes, recording controls, dataset export and the structured event log browser."""

from __future__ import annotations

import json
from typing import Any

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .widgets import TaskRunner, code_view, fmt_duration, fmt_ts, json_pretty, muted, section_title

_EPISODE_HEADERS = ["Episode", "Objective", "Status", "Started", "Duration", "Events", "Frames", "Verified"]


class DataView(QWidget):
    """Episode recorder/export panel on top, SQLite event browser below."""

    def __init__(self, app: Any, runner: TaskRunner, parent: QWidget | None = None):
        super().__init__(parent)
        self.app = app
        self.runner = runner
        self._events: list[dict[str, Any]] = []
        self._build()
        self.refresh()

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)
        splitter = QSplitter(Qt.Orientation.Vertical)
        root.addWidget(splitter, 1)

        # ---------------- Episodes + export ------------------------------- #
        top = QWidget()
        tl = QVBoxLayout(top)
        tl.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        row.addWidget(section_title("Dataset episodes"))
        self.record_edit = QLineEdit()
        self.record_edit.setPlaceholderText("Objective for the new episode (defaults to the current objective)")
        row.addWidget(self.record_edit, 1)
        self.start_btn = QPushButton("Start recording")
        self.start_btn.setObjectName("primary")
        self.start_btn.clicked.connect(self.start_recording)
        row.addWidget(self.start_btn)
        self.stop_btn = QPushButton("Stop recording (completed)")
        self.stop_btn.clicked.connect(lambda: self.stop_recording("completed"))
        row.addWidget(self.stop_btn)
        self.abort_btn = QPushButton("Stop (failed)")
        self.abort_btn.clicked.connect(lambda: self.stop_recording("failed"))
        row.addWidget(self.abort_btn)
        tl.addLayout(row)
        self.recording_label = muted("Not recording.")
        tl.addWidget(self.recording_label)
        self.episodes_table = QTableWidget(0, len(_EPISODE_HEADERS))
        self.episodes_table.setHorizontalHeaderLabels(_EPISODE_HEADERS)
        self.episodes_table.verticalHeader().setVisible(False)
        self.episodes_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.episodes_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.episodes_table.setMinimumHeight(130)
        tl.addWidget(self.episodes_table)
        erow = QHBoxLayout()
        for text, slot in (
            ("Refresh", self.refresh_episodes),
            ("Delete selected", self.delete_selected_episode),
            ("Export all (LeRobot-style + derived datasets)", self.export_all),
        ):
            b = QPushButton(text)
            if text.startswith("Export"):
                b.setObjectName("primary")
            b.clicked.connect(slot)
            erow.addWidget(b)
        erow.addStretch(1)
        tl.addLayout(erow)
        self.export_label = muted("", wrap=True)
        tl.addWidget(self.export_label)
        splitter.addWidget(top)

        # ---------------- Event browser ----------------------------------- #
        bottom = QWidget()
        bl = QVBoxLayout(bottom)
        bl.setContentsMargins(0, 0, 0, 0)
        hrow = QHBoxLayout()
        hrow.addWidget(section_title("Structured execution log (SQLite)"))
        hrow.addWidget(QLabel("Kind prefix"))
        self.kind_filter = QLineEdit()
        self.kind_filter.setPlaceholderText("e.g. tool., robot., vla., perception.")
        self.kind_filter.setMaximumWidth(220)
        self.kind_filter.returnPressed.connect(self.refresh_events)
        hrow.addWidget(self.kind_filter)
        hrow.addWidget(QLabel("Search"))
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("text in payload")
        self.search_edit.setMaximumWidth(200)
        self.search_edit.returnPressed.connect(self.refresh_events)
        hrow.addWidget(self.search_edit)
        hrow.addWidget(QLabel("Limit"))
        self.limit_spin = QSpinBox()
        self.limit_spin.setRange(10, 1000)
        self.limit_spin.setValue(200)
        hrow.addWidget(self.limit_spin)
        b_ref = QPushButton("Query")
        b_ref.setObjectName("primary")
        b_ref.clicked.connect(self.refresh_events)
        hrow.addWidget(b_ref)
        hrow.addStretch(1)
        bl.addLayout(hrow)
        esplit = QSplitter(Qt.Orientation.Horizontal)
        self.events_table = QTableWidget(0, 5)
        self.events_table.setHorizontalHeaderLabels(["Seq", "Time", "Kind", "Source", "Summary"])
        self.events_table.verticalHeader().setVisible(False)
        self.events_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.events_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.events_table.setColumnWidth(0, 60)
        self.events_table.setColumnWidth(1, 80)
        self.events_table.setColumnWidth(2, 190)
        self.events_table.setColumnWidth(3, 90)
        self.events_table.setColumnWidth(4, 420)
        self.events_table.itemSelectionChanged.connect(self._show_selected_event)
        esplit.addWidget(self.events_table)
        self.event_detail = code_view(min_height=160)
        esplit.addWidget(self.event_detail)
        esplit.setSizes([720, 420])
        bl.addWidget(esplit, 1)
        splitter.addWidget(bottom)
        splitter.setSizes([330, 430])

    # ------------------------------------------------------------------ #
    # Episodes
    # ------------------------------------------------------------------ #

    def refresh(self) -> None:
        self.refresh_episodes()
        self.refresh_events()

    def refresh_episodes(self) -> None:
        eps = self.app.recorder.list_episodes(limit=100)
        self.episodes_table.setRowCount(len(eps))
        for r, ep in enumerate(eps):
            dur = (ep.get("ended_at") or 0) - ep.get("started_at", 0) if ep.get("ended_at") else 0
            ver = ep.get("verification") or {}
            verified = ("yes" if ver.get("verified") else "no") if ver else "-"
            values = [
                ep["id"],
                ep.get("objective", ""),
                ep.get("status", ""),
                fmt_ts(ep.get("started_at")),
                fmt_duration(dur) if dur else "-",
                str(ep.get("event_count", 0)),
                str(ep.get("frame_count", 0)),
                verified,
            ]
            for c, v in enumerate(values):
                item = QTableWidgetItem(str(v))
                if c == 0:
                    item.setData(Qt.ItemDataRole.UserRole, ep["id"])
                self.episodes_table.setItem(r, c, item)
        if self.app.recorder.is_recording:
            self.recording_label.setText(
                f"● Recording episode {self.app.recorder.active_episode_id} — camera frames are stored when captured via "
                "tools, segmentation or 'Capture to dataset'; depth recording is "
                f"{'ON' if self.app.config.recording.record_depth else 'OFF'} (mode preset: {self.app.config.mode})."
            )
        else:
            self.recording_label.setText(
                "Not recording. Start an episode to capture frames, depth, robot states and events."
            )

    def start_recording(self) -> None:
        objective = self.record_edit.text().strip() or None
        try:
            ep = self.app.start_recording(objective)
        except Exception as exc:
            QMessageBox.warning(self, "Recording", f"Could not start recording: {exc}")
            return
        self.export_label.setText(f"Started episode {ep['id']}.")
        self.refresh_episodes()

    def stop_recording(self, status: str) -> None:
        ep = self.app.stop_recording(status)
        if ep is None:
            self.export_label.setText("No episode is being recorded.")
        else:
            self.export_label.setText(
                f"Episode {ep['id']} closed with status '{status}': {ep.get('frame_count', 0)} frames, {ep.get('event_count', 0)} events."
            )
        self.refresh_episodes()

    def _selected_episode(self) -> str | None:
        rows = self.episodes_table.selectionModel().selectedRows()
        if not rows:
            return None
        item = self.episodes_table.item(rows[0].row(), 0)
        return item.data(Qt.ItemDataRole.UserRole) if item else None

    def delete_selected_episode(self) -> None:
        eid = self._selected_episode()
        if not eid:
            self.export_label.setText("Select an episode row first.")
            return
        if (
            QMessageBox.question(self, "Delete episode", f"Delete episode {eid} and its frames?")
            != QMessageBox.StandardButton.Yes
        ):
            return
        try:
            self.app.recorder.delete_episode(eid)
            self.export_label.setText(f"Deleted episode {eid}.")
        except Exception as exc:
            self.export_label.setText(f"Delete failed: {exc}")
        self.refresh_episodes()

    def export_all(self) -> None:
        self.export_label.setText("Exporting episodes …")
        self.runner.submit(
            lambda: self.app.export_dataset(),
            self._export_done,
            lambda msg: self.export_label.setText(f"Export failed: {msg}"),
        )

    def _export_done(self, manifest: dict[str, Any]) -> None:
        out = str(self.app.data_dir / "exports")
        lr = manifest.get("lerobot", {})
        self.export_label.setText(
            f"Export complete → {out} · episodes {len(manifest.get('episodes', []))} · "
            f"LeRobot-style format: {lr.get('format')} ({lr.get('frames')} frames) · "
            f"tool_use rows {manifest.get('tool_use', {}).get('rows')} · failures {manifest.get('failures', {}).get('rows')}. "
            "Note: the LeRobot-style export has not been validated against the LeRobot dataset loader."
        )

    # ------------------------------------------------------------------ #
    # Events
    # ------------------------------------------------------------------ #

    def refresh_events(self) -> None:
        prefix = self.kind_filter.text().strip() or None
        search = self.search_edit.text().strip() or None
        try:
            rows = self.app.event_store.query(
                kind_prefix=prefix, search=search, limit=int(self.limit_spin.value()), ascending=False
            )
        except Exception as exc:
            self.event_detail.setPlainText(f"Event query failed: {exc}")
            return
        self._events = rows
        self.events_table.setRowCount(len(rows))
        for r, ev in enumerate(rows):
            summary = json.dumps(ev.get("data"), default=str)[:300]
            vals = [str(ev["seq"]), fmt_ts(ev["ts"]), ev["kind"], ev["source"], summary]
            for c, v in enumerate(vals):
                self.events_table.setItem(r, c, QTableWidgetItem(v))
        self.events_table.resizeColumnToContents(4)
        self.event_detail.setPlainText(
            f"{len(rows)} event(s) loaded (newest first). Select a row for the full payload."
        )

    def _show_selected_event(self) -> None:
        rows = self.events_table.selectionModel().selectedRows()
        if not rows:
            return
        idx = rows[0].row()
        if 0 <= idx < len(self._events):
            self.event_detail.setPlainText(json_pretty(self._events[idx], limit=30000))
