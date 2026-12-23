"""What Zion Agent recorded itself: episodes for datasets, and the videos of attempts."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from PyQt6.QtCore import Qt, QUrl
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from .player import VideoPlayer
from .widgets import TaskRunner, elide, facts, fmt_duration, muted, section_title

_RESULTS = {
    "success": "Checked: done",
    "successful_with_recovery": "Checked: done after a recovery",
    "partial_success": "Checked: partly done",
    "failure": "Checked: not done",
    "inconclusive": "Checked: not clear",
}
_STATES = {"recording": "Recording now", "completed": "Finished", "failed": "Failed", "aborted": "Stopped"}


def find_videos(folder: Path, limit: int = 200) -> list[dict[str, Any]]:
    """The attempt videos below ``folder``, newest first."""
    files = sorted(folder.glob("*/attempt_*/attempt.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
    out = []
    for path in files[:limit]:
        meta: dict[str, Any] = {}
        try:
            meta = json.loads((path.parent / "meta.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass  # still being recorded, or stopped without an end
        out.append({"path": str(path), "task": path.parent.parent.name, "at": path.stat().st_mtime, "meta": meta})
    return out


def when(at: float | None) -> str:
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(at)) if at else "Unknown"


class RecordingsView(QWidget):
    def __init__(self, app: Any, runner: TaskRunner, parent: QWidget | None = None):
        super().__init__(parent)
        self.app, self.runner = app, runner
        self._build()

    def _build(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 12)
        split = QSplitter(Qt.Orientation.Horizontal)
        split.setChildrenCollapsible(False)
        root.addWidget(split)
        side = QWidget()
        left = QVBoxLayout(side)
        left.setContentsMargins(0, 0, 12, 0)
        left.setSpacing(8)
        left.addWidget(section_title("Recordings"))
        self.list = QListWidget()
        self.list.setAccessibleName("Recordings")
        self.list.currentItemChanged.connect(lambda *_: self._show())
        left.addWidget(self.list, 1)
        self.empty = muted("Nothing recorded yet. Record an episode here, or a video on the Operate screen.")
        left.addWidget(self.empty)
        self.export_button = QPushButton("Export all episodes")
        self.export_button.setToolTip("Writes them as a dataset in LeRobot's layout.")
        self.export_button.clicked.connect(self.export)
        left.addWidget(self.export_button)
        split.addWidget(side)

        main = QWidget()
        right = QVBoxLayout(main)
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(12)
        row = QHBoxLayout()
        self.task = QLineEdit()
        self.task.setPlaceholderText("Task of the new episode")
        self.task.setAccessibleName("Task of the new episode")
        row.addWidget(self.task, 1)
        self.record_button = QPushButton("Record an episode")
        self.record_button.setObjectName("primary")
        self.record_button.clicked.connect(self.toggle_recording)
        row.addWidget(self.record_button)
        self.failed_button = QPushButton("Stop, the task failed")
        self.failed_button.clicked.connect(lambda: self.stop_recording("failed"))
        row.addWidget(self.failed_button)
        right.addLayout(row)
        self.note = muted("")
        right.addWidget(self.note)
        self.title = section_title("")
        self.title.setWordWrap(True)
        right.addWidget(self.title)
        self.values = {name: QLabel() for name in ("State", "Recorded", "Length", "Contents")}
        self.facts = facts(list(self.values.items()))
        right.addWidget(self.facts)
        self.player = VideoPlayer()
        right.addWidget(self.player, 1)
        row = QHBoxLayout()
        self.folder_button = QPushButton("Open its folder")
        self.folder_button.clicked.connect(self._open_folder)
        row.addWidget(self.folder_button)
        self.delete_button = QPushButton("Delete episode")
        self.delete_button.clicked.connect(self.delete)
        row.addWidget(self.delete_button)
        row.addStretch(1)
        right.addLayout(row)
        right.addStretch(0)
        split.addWidget(main)
        split.setSizes([300, 740])
        self._show()
        self.update_recording()

    # -- list ---------------------------------------------------------------------- #

    def refresh(self) -> None:
        self.update_recording()
        recorder, folder = self.app.recorder, Path(self.app.data_dir) / "testing" / "attempts"

        def read() -> list[dict[str, Any]]:
            episodes = [{"episode": e, "at": e.get("started_at") or 0} for e in recorder.list_episodes(limit=200)]
            return sorted([*episodes, *find_videos(folder)], key=lambda r: float(r["at"]), reverse=True)

        self.runner.submit(read, self._fill, lambda message: self.note.setText(f"Cannot read them. {message}"))

    def _fill(self, records: list[dict[str, Any]]) -> None:
        old = self.record()
        chosen = self._key(old) if old else None
        self.list.blockSignals(True)
        self.list.clear()
        for record in records:
            episode = record.get("episode")
            name = (episode.get("objective") or "Episode") if episode else record["task"].replace("_", " ").capitalize()
            item = QListWidgetItem(f"{elide(name, 60)}\n{'Episode' if episode else 'Video'}, {when(record['at'])}")
            item.setData(Qt.ItemDataRole.UserRole, record)
            self.list.addItem(item)
            if self._key(record) == chosen:
                self.list.setCurrentItem(item)
        self.list.blockSignals(False)
        self.empty.setVisible(not records)
        self.export_button.setEnabled(any("episode" in r for r in records))
        self._show()

    @staticmethod
    def _key(record: dict[str, Any]) -> str:
        return str(record["episode"]["id"] if "episode" in record else record["path"])

    def record(self) -> dict[str, Any] | None:
        item = self.list.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item is not None else None

    def _show(self) -> None:
        record = self.record()
        episode, video = (record or {}).get("episode"), record if record and "path" in record else None
        self.title.setVisible(record is not None)
        self.facts.setVisible(record is not None)
        self.player.setVisible(video is not None)
        self.folder_button.setVisible(video is not None)
        self.delete_button.setVisible(episode is not None)
        if video is None:
            self.player.close_video()
        if episode:
            self.title.setText(episode.get("objective") or "Episode without a task")
            start, end = episode.get("started_at"), episode.get("ended_at")
            check = episode.get("verification") or {}
            state = _STATES.get(episode["status"], episode["status"])
            if check:
                state += ", checked" if check.get("verified") else ", the check failed"
            self.values["State"].setText(state)
            self.values["Recorded"].setText(when(start))
            self.values["Length"].setText(fmt_duration(end - start) if start and end else "Not finished")
            pictures, events = episode.get("frame_count", 0), episode.get("event_count", 0)
            self.values["Contents"].setText(f"{pictures} pictures, {events} events")
            self.delete_button.setEnabled(episode["status"] != "recording")
        elif video:
            meta = video["meta"]
            outcome = str((meta.get("hud_verification") or {}).get("outcome") or "")
            self.title.setText(video["task"].replace("_", " ").capitalize())
            self.values["State"].setText(_RESULTS.get(outcome, "Not checked") if meta else "Not finished")
            self.values["Recorded"].setText(when(video["at"]))
            length = meta.get("duration_s")
            self.values["Length"].setText(fmt_duration(length) if length else "See the video")
            self.values["Contents"].setText("Video, tool calls and state of the robot")
            if meta:
                self.player.open(video["path"])
            else:
                self.player.close_video()

    # -- actions -------------------------------------------------------------------- #

    def update_recording(self) -> None:
        recording = self.app.recorder.is_recording
        self.record_button.setText("Stop recording" if recording else "Record an episode")
        self.failed_button.setVisible(recording)
        self.task.setEnabled(not recording)

    def toggle_recording(self) -> None:
        if self.app.recorder.is_recording:
            self.stop_recording("completed")
            return
        task = self.task.text().strip() or None
        self._act(lambda: self.app.start_recording(task), lambda _e: "Recording. Pictures, robot states and tools.")

    def stop_recording(self, status: str) -> None:
        def said(episode: Any) -> str:
            return f"Saved with {episode.get('frame_count', 0)} pictures." if episode else "Nothing was recorded."

        self._act(lambda: self.app.stop_recording(status), said)

    def _act(self, action: Any, said: Any) -> None:
        self.record_button.setEnabled(False)
        self.failed_button.setEnabled(False)

        def ended(text: str) -> None:
            self.record_button.setEnabled(True)
            self.failed_button.setEnabled(True)
            self.note.setText(text)
            self.refresh()

        self.runner.submit(action, lambda result: ended(said(result)), lambda message: ended(f"That failed. {message}"))

    def delete(self) -> None:
        record = self.record()
        if not record or "episode" not in record:
            return
        episode = record["episode"]
        text = (
            f"Delete “{elide(episode.get('objective') or 'this episode', 80)}” and its pictures? This cannot be undone."
        )
        if QMessageBox.question(self, "Delete episode", text) != QMessageBox.StandardButton.Yes:
            return
        self._act(lambda: self.app.recorder.delete_episode(episode["id"]), lambda _r: "Deleted.")

    def export(self) -> None:
        self.export_button.setEnabled(False)
        self.note.setText("Exporting")

        def done(manifest: dict[str, Any]) -> None:
            self.export_button.setEnabled(True)
            self.note.setText(
                f"{len(manifest.get('episodes', []))} episodes exported to {self.app.data_dir / 'exports'}. "
                "The files follow LeRobot's layout but were not tested with its loader."
            )

        def failed(message: str) -> None:
            self.export_button.setEnabled(True)
            self.note.setText(f"The export failed. {message}")

        self.runner.submit(self.app.export_dataset, done, failed)

    def _open_folder(self) -> None:
        record = self.record()
        if record and "path" in record:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(record["path"]).parent)))
