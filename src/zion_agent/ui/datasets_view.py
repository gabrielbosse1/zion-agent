"""LeRobot datasets: find one, watch its episodes and repeat one on the robot."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .player import EpisodePlayer
from .policies_view import STATES, UNITS
from .widgets import TaskRunner, muted, section_title

PAGE = 1000  # episodes described at once
CAMERAS_AT_FIRST = 2


class DatasetsView(QWidget):
    """Datasets on the left, the chosen episode on the right."""

    def __init__(self, app: Any, runner: TaskRunner, parent: QWidget | None = None):
        super().__init__(parent)
        self.app, self.runner = app, runner
        self.info: dict[str, Any] = {}
        self.path = ""
        self.execution = ""
        self._local: set[str] = set()
        self._listed = False
        self._turn = 0
        self._page: dict[int, dict[str, Any]] = {}
        self._build()
        self.timer = QTimer(self)
        self.timer.setInterval(300)
        self.timer.timeout.connect(self._poll)
        self._show_info()

    # -- layout ------------------------------------------------------------------ #

    def _build(self) -> None:
        row = QHBoxLayout(self)
        row.setContentsMargins(16, 16, 16, 12)
        row.setSpacing(24)
        left = QWidget()
        left.setFixedWidth(272)
        side = QVBoxLayout(left)
        side.setContentsMargins(0, 0, 0, 0)
        side.setSpacing(8)
        side.addWidget(section_title("Datasets"))
        line = QHBoxLayout()
        self.search_text = QLineEdit()
        self.search_text.setAccessibleName("Dataset")
        self.search_text.setPlaceholderText("Search the Hub, or a folder")
        self.search_text.setClearButtonEnabled(True)
        self.search_text.returnPressed.connect(self.search)
        line.addWidget(self.search_text, 1)
        self.search_button = QPushButton("Search")
        self.search_button.clicked.connect(self.search)
        line.addWidget(self.search_button)
        side.addLayout(line)
        self.heading = muted("On this computer")
        side.addWidget(self.heading)
        self.list = QListWidget()
        self.list.setAccessibleName("Datasets")
        self.list.currentItemChanged.connect(lambda item, _old: item and self.open(item.data(Qt.ItemDataRole.UserRole)))
        side.addWidget(self.list, 1)
        self.local_button = QPushButton("Show those on this computer")
        self.local_button.clicked.connect(self.list_local)
        side.addWidget(self.local_button)
        side.addStretch(0)
        row.addWidget(left)

        right = QVBoxLayout()
        right.setSpacing(8)
        row.addLayout(right, 1)
        self.title = section_title("")
        right.addWidget(self.title)
        self.subtitle = muted("")
        right.addWidget(self.subtitle)
        self.body = QWidget()
        right.addWidget(self.body, 1)
        right.addStretch(0)
        body = QVBoxLayout(self.body)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(8)
        line = QHBoxLayout()
        line.addWidget(QLabel("Episode"))
        self.episode = QSpinBox()
        self.episode.setAccessibleName("Episode")
        self.episode.setKeyboardTracking(False)
        self.episode.valueChanged.connect(self._episode_changed)
        line.addWidget(self.episode)
        self.task = QLabel("")
        self.task.setWordWrap(True)
        line.addWidget(self.task, 1)
        self.load_button = QPushButton("Load episode")
        self.load_button.setObjectName("primary")
        self.load_button.clicked.connect(self.load_episode)
        line.addWidget(self.load_button)
        body.addLayout(line)
        self.camera_row = QHBoxLayout()
        self.camera_boxes: dict[str, QCheckBox] = {}
        body.addLayout(self.camera_row)
        self.player = EpisodePlayer(self.runner)
        body.addWidget(self.player, 1)
        line = QHBoxLayout()
        self.arm = QComboBox()
        self.arm.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.units = QComboBox()
        self.units.setToolTip("The units of the recording. The wrong ones move the robot to wrong places.")
        for key, text in UNITS.items():
            self.units.addItem(text, key)
        self.speed = QDoubleSpinBox()
        self.speed.setRange(5, 100)
        self.speed.setDecimals(0)
        self.speed.setSuffix(" %")
        self.speed.setValue(50)
        self.speed.setToolTip("100 % is the speed of the recording")
        for text, field in (("Arm", self.arm), ("Units", self.units), ("Speed", self.speed)):
            line.addWidget(QLabel(text))
            field.setAccessibleName(text)
            line.addWidget(field)
        self.replay_button = QPushButton("Repeat on the robot")
        self.replay_button.setToolTip("Moves the robot through the recorded motion. Objects are not put back.")
        self.replay_button.clicked.connect(self.replay)
        line.addWidget(self.replay_button)
        self.stop_button = QPushButton("Stop")
        self.stop_button.clicked.connect(self.stop)
        self.stop_button.hide()
        line.addWidget(self.stop_button)
        line.addStretch(1)
        body.addLayout(line)
        self.replay_text = muted("")
        body.addWidget(self.replay_text)

    # -- finding -------------------------------------------------------------------- #

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        if not self._listed:
            self._listed = True
            self.list_local()

    def refresh(self) -> None:
        """Read the arms again. The list of datasets is only read when a person asks."""
        chosen = self.arm.currentData()
        self.arm.clear()
        self.arm.addItem("From the recording", "")
        for arm in self.app.robots:
            self.arm.addItem(arm, arm)
        self.arm.setCurrentIndex(max(0, self.arm.findData(chosen)))
        connected = any(r.is_connected for r in self.app.robots.values())
        self.replay_button.setEnabled(connected and not self.execution)

    def _fill(self, entries: list[tuple[str, str]], heading: str) -> None:
        self.search_button.setEnabled(True)
        self.heading.setText(heading)
        self.list.blockSignals(True)
        self.list.clear()
        for path, text in entries:
            item = QListWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, path)
            item.setToolTip(path)
            self.list.addItem(item)
        self.list.setCurrentRow(-1)
        self.list.setVisible(bool(entries))
        self.list.blockSignals(False)

    def _failed(self, message: str) -> None:
        self._fill([], message.split(": ", 1)[-1])

    def list_local(self) -> None:
        self.local_button.hide()
        self.heading.setText("Looking on this computer")

        def done(folders: list[str]) -> None:
            self._local = set(folders)
            entries = [(f, "/".join(Path(f).parts[-2:])) for f in folders]
            self._fill(entries, "On this computer" if folders else "No dataset on this computer yet.")

        self.runner.submit(self.app.lerobot_datasets.on_this_computer, done, self._failed)

    def search(self) -> None:
        text = self.search_text.text().strip()
        if not text:
            self.list_local()
            return
        if text.startswith(("/", "~")):
            folder = str(Path(text).expanduser())
            self._local.add(folder)
            self.open(folder)
            return
        self.search_button.setEnabled(False)
        self.heading.setText("Searching")
        self.local_button.show()

        def done(found: list[dict[str, Any]]) -> None:
            entries = [(d["path"], f"{d['path']}\n{d['downloads']} downloads") for d in found]
            self._fill(entries, "On the Hugging Face Hub" if found else "Nothing found.")

        self.runner.submit(lambda: self.app.lerobot_datasets.search(text), done, self._failed)

    # -- one dataset -------------------------------------------------------------------- #

    def open(self, path: str) -> None:
        self._turn += 1
        turn = self._turn
        self.path, self.info, self._page = path, {}, {}
        self._show_info("Reading what is in it")

        def done(info: dict[str, Any]) -> None:
            if turn != self._turn:
                return
            self.info = info
            self._remember(info)
            self._show_info()

        def failed(message: str) -> None:
            if turn == self._turn:
                self._show_info(message.split(": ", 1)[-1])

        self.runner.submit(lambda: self.app.lerobot_datasets.describe(path, limit=PAGE), done, failed)

    def _remember(self, info: dict[str, Any]) -> None:
        self._page = {e["index"]: e for e in info["episodes"]}

    def _show_info(self, message: str = "") -> None:
        info = self.info
        self.body.setVisible(bool(info))
        self.title.setText("/".join(Path(self.path).parts[-2:]) if self.path else "No dataset chosen")
        if not info:
            self.subtitle.setText(
                message or "Choose a dataset to see its episodes, with the cameras and the joints of every moment."
            )
            return
        self.subtitle.setText(
            f"{info['robot_type'].replace('_', ' ') or 'Unknown robot'}. {info['total_episodes']} episodes, "
            f"{info['total_frames']} moments at {info['fps']:g} per second."
        )
        for box in self.camera_boxes.values():
            self.camera_row.removeWidget(box)
            box.deleteLater()
        while self.camera_row.count():
            self.camera_row.takeAt(0)
        self.camera_boxes = {}
        for i, camera in enumerate(info["cameras"]):
            box = QCheckBox(camera.removeprefix("observation.images."))
            box.setChecked(i < CAMERAS_AT_FIRST)
            box.toggled.connect(lambda _on: self.player.count and self.player.show_cameras(self._cameras()))
            self.camera_row.addWidget(box)
            self.camera_boxes[camera] = box
        self.camera_row.addStretch(1)
        self.episode.blockSignals(True)
        self.episode.setRange(0, max(0, info["total_episodes"] - 1))
        self.episode.setValue(0)
        self.episode.blockSignals(False)
        self.refresh()
        self._episode_changed()

    def _cameras(self) -> list[str]:
        return [c for c, box in self.camera_boxes.items() if box.isChecked()]

    def _episode_changed(self, *_args: Any) -> None:
        self._turn += 1
        self._show_task()
        self.load_button.setEnabled(True)
        if self.path in self._local or self.player.count:
            self.load_episode()
        else:
            # A person decides about a download, which can be large.
            self.load_button.show()
            self.player.clear("Load the episode to watch it. The first time downloads its files.")

    def _show_task(self) -> None:
        number = self.episode.value()
        entry = self._page.get(number)
        self.task.setText("; ".join(entry["tasks"]) if entry else "")
        if entry is None and self.info:
            path, offset = self.path, number // PAGE * PAGE

            def done(info: dict[str, Any]) -> None:
                if path == self.path:
                    self._remember(info)
                    if self.episode.value() in self._page:
                        self._show_task()

            self.runner.submit(
                lambda: self.app.lerobot_datasets.describe(path, offset=offset, limit=PAGE),
                done,
                lambda msg: self.task.setText(msg.split(": ", 1)[-1]),
            )

    def load_episode(self) -> None:
        self._turn += 1
        turn, path, number, info = self._turn, self.path, self.episode.value(), self.info
        datasets = self.app.lerobot_datasets
        self.load_button.hide()
        self.player.clear("Loading. A large dataset can take minutes the first time.")

        def read(first: int, count: int, cameras: list[str]) -> Any:
            width = self.app.config.ui.dataset_width
            return datasets.frames(path, number, first, cameras, count=count, width=width)

        def done(data: Any) -> None:
            if turn == self._turn:
                names = info["action_names"] or info["state_names"]
                self.player.open(data, info["fps"], self._cameras(), names, read)

        def failed(message: str) -> None:
            if turn == self._turn:
                self.load_button.show()
                self.player.clear(message.split(": ", 1)[-1])

        self.runner.submit(lambda: datasets.episode(path, number), done, failed)

    # -- on the robot ------------------------------------------------------------------------ #

    def replay(self) -> None:
        if any(r.kind != "simulation" for r in self.app.robots.values()):
            answer = QMessageBox.warning(
                self,
                "Repeat on the robot",
                "The real robot will move as in the recording, which knows nothing about what is around it now. "
                "Keep people and objects clear and stay at the emergency stop.",
                QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if answer != QMessageBox.StandardButton.Ok:
                return
        args = {
            "dataset": self.path,
            "episode": self.episode.value(),
            "arm": self.arm.currentData() or "",
            "units": self.units.currentData(),
            "speed": self.speed.value() / 100,
        }
        self.replay_button.setEnabled(False)
        self.replay_text.setText("Starting")

        def done(result: Any) -> None:
            if not result.ok:
                self.replay_text.setText((result.error or {}).get("message", "The robot did not start."))
                self.refresh()
                return
            self.execution = result.data["execution_id"]
            self.stop_button.show()
            self.timer.start()

        def failed(message: str) -> None:
            self.replay_text.setText(message)
            self.refresh()

        self.runner.submit(lambda: self.app.call_tool("replay_episode", args, origin="ui"), done, failed)

    def _poll(self) -> None:
        state = self.app.vla.get_execution(self.execution)
        text = "The motion is complete." if state["state"] == "succeeded" else STATES.get(state["state"], "")
        error = (state.get("error") or {}).get("message", "")
        self.replay_text.setText(f"{text} {error or ('' if state['finished'] else state['message'])}".strip())
        if state["finished"]:
            self.timer.stop()
            self.execution = ""
            self.stop_button.hide()
            self.refresh()

    def stop(self) -> None:
        execution = self.execution
        self.runner.submit(lambda: self.app.vla.cancel(execution), None, self.replay_text.setText)
