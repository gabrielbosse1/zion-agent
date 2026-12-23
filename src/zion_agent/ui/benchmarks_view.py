"""LeRobot benchmarks: start one, follow it, and look at the result and its videos."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from PyQt6.QtCore import Qt, QTimer, QUrl
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from . import theme
from .icons import icon
from .option_form import OptionForm
from .player import VideoPlayer
from .widgets import TaskRunner, form_layout, muted, pill, section_title

LOOKS = {
    "running": ("Running", "note", "MUTED"),
    "finished": ("Finished", "done", "OK"),
    "failed": ("Failed", "warning", "DANGER"),
    "stopped": ("Stopped", "note", "MUTED"),
}


def result_text(run: dict[str, Any]) -> str:
    """The result of a run with its uncertainty, which is large after a few episodes."""
    percent = run.get("success_percent")
    if percent is None:
        return str(run.get("message") or "")
    text = f"{percent:.0f} % of {run.get('episodes_run') or run['episodes']} episodes succeeded"
    interval = run.get("success_interval")
    if interval:
        text += f" (the true rate is probably between {interval[0]:.0f} and {interval[1]:.0f} %)"
    return text + "."


def _progress_text(run: dict[str, Any]) -> str:
    done, total = run["progress"]
    task = run.get("task_number", 1)
    return (f"Task {task}: episode" if task > 1 else "Episode") + f" {done} of {total} is done."


def read_cameras(text: str) -> dict[str, str]:
    """Camera names a person typed, in LeRobot's own notation.

    Raises:
        ValueError: The text is not an object of names.
    """
    try:
        names = json.loads(text) if text.strip() else {}
    except ValueError:
        names = None
    if not isinstance(names, dict) or not all(isinstance(v, str) for v in names.values()):
        raise ValueError('Camera names: write them as {"name in the simulation": "name in the policy"}.')
    return names


class BenchmarksView(QWidget):
    """Runs on the left, the chosen one or the form for a new one on the right."""

    def __init__(self, app: Any, runner: TaskRunner, parent: QWidget | None = None):
        super().__init__(parent)
        self.app, self.runner = app, runner
        self._types: dict[str, Any] = {}
        self._running = False
        self._asked = False
        self._reading = False
        self._runs: dict[str, dict[str, Any]] = {}
        self._build()
        self.timer = QTimer(self)
        self.timer.setInterval(1500)
        self.timer.timeout.connect(self.refresh)
        self.new()

    # -- layout -------------------------------------------------------------------- #

    def _build(self) -> None:
        row = QHBoxLayout(self)
        row.setContentsMargins(16, 16, 16, 12)
        row.setSpacing(24)
        left = QWidget()
        left.setFixedWidth(272)
        side = QVBoxLayout(left)
        side.setContentsMargins(0, 0, 0, 0)
        side.setSpacing(8)
        side.addWidget(section_title("Benchmarks"))
        self.list = QListWidget()
        self.list.setAccessibleName("Benchmark runs")
        self.list.currentItemChanged.connect(lambda item, _old: item and self._show_run())
        side.addWidget(self.list, 1)
        self.new_button = QPushButton("New benchmark")
        self.new_button.clicked.connect(self.new)
        side.addWidget(self.new_button)
        side.addStretch(0)
        row.addWidget(left)
        self.pages = QStackedWidget()
        row.addWidget(self.pages, 1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self._build_form())
        self.pages.addWidget(scroll)
        self.pages.addWidget(self._build_run())

    def _build_form(self) -> QWidget:
        page = QWidget()
        box = QVBoxLayout(page)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(8)
        box.addWidget(section_title("New benchmark"))
        about = muted(
            "LeRobot runs a policy in one of its simulations and counts how often it succeeds. This needs much "
            "memory and can take hours without a graphics card. The robots here do not move."
        )
        about.setMaximumWidth(640)
        box.addWidget(about)
        fields = QWidget()
        fields.setMaximumWidth(640)
        box.addWidget(fields)
        form = form_layout(fields)
        form.setContentsMargins(0, 8, 0, 0)
        self.policy = QComboBox()
        self.policy.setEditable(True)
        self.policy.setAccessibleName("Policy")
        self._policy_line().setPlaceholderText("owner/name on the Hub, or a folder")
        form.addRow("Policy", self.policy)
        self.environment = QComboBox()
        self.environment.setPlaceholderText("Asking LeRobot")
        self.environment.currentIndexChanged.connect(self._show_options)
        form.addRow("Simulation", self.environment)
        self.episodes = QSpinBox()
        self.episodes.setRange(1, 10000)
        self.episodes.setValue(10)
        self.episodes.setToolTip("For each task of the simulation. More episodes give a more certain result")
        form.addRow("Episodes", self.episodes)
        self.seed = QSpinBox()
        self.seed.setRange(0, 2**31 - 1)
        self.seed.setValue(1000)
        self.seed.setToolTip("Runs with the same number start from the same situations")
        form.addRow("Random number", self.seed)
        self.device = QComboBox()
        for key, text in (("", "Automatic"), ("cuda", "Graphics card"), ("cpu", "Processor")):
            self.device.addItem(text, key)
        form.addRow("Runs on", self.device)
        self.max_steps = QSpinBox()
        self.max_steps.setRange(0, 100000)
        self.max_steps.setSpecialValueText("The simulation decides")
        self.max_steps.setToolTip("A few steps show quickly whether a benchmark runs. Its result then means nothing")
        form.addRow("Longest episode in steps", self.max_steps)
        self.cameras = QLineEdit()
        self.cameras.setPlaceholderText('{"observation.image": "observation.images.camera1"}')
        self.cameras.setToolTip(
            "Needed when the policy was trained with other camera names: the simulation's name, then the policy's. "
            "LeRobot's own smolvla policies need nothing here"
        )
        form.addRow("Camera names", self.cameras)
        self.server = QLineEdit()
        self.server.setPlaceholderText("Empty runs it in LeRobot's environment")
        self.server.setToolTip("Address of lerobot-env-server, such as tcp/127.0.0.1:7448")
        form.addRow("Simulation server", self.server)
        self.options_title = section_title("Options of the simulation")
        self.options_title.hide()
        box.addWidget(self.options_title)
        self.options = OptionForm()
        self.options.setMaximumWidth(640)
        box.addWidget(self.options)
        self.problem = pill("", "dangerPill")
        self.problem.setWordWrap(True)
        self.problem.hide()
        box.addWidget(self.problem)
        row = QHBoxLayout()
        self.start_button = QPushButton("Start benchmark")
        self.start_button.setObjectName("primary")
        self.start_button.clicked.connect(self.start)
        row.addWidget(self.start_button)
        row.addStretch(1)
        box.addLayout(row)
        box.addStretch(1)
        return page

    def _policy_line(self) -> Any:
        line = self.policy.lineEdit()
        assert line is not None
        return line

    def _build_run(self) -> QWidget:
        page = QWidget()
        box = QVBoxLayout(page)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(8)
        self.title = section_title("")
        box.addWidget(self.title)
        self.subtitle = muted("")
        box.addWidget(self.subtitle)
        self.result = QLabel("")
        self.result.setWordWrap(True)
        self.result.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        box.addWidget(self.result)
        self.progress = QProgressBar()
        self.progress.setMaximumWidth(520)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(6)
        box.addWidget(self.progress)
        row = QHBoxLayout()
        self.stop_button = QPushButton("Stop benchmark")
        self.stop_button.clicked.connect(self.stop)
        row.addWidget(self.stop_button)
        self.video = QComboBox()
        self.video.setAccessibleName("Video")
        self.video.activated.connect(lambda _i: self._open_video())
        row.addWidget(self.video)
        self.folder_button = QPushButton("Open its folder")
        self.folder_button.setToolTip("Videos, results and the log")
        self.folder_button.clicked.connect(self._open_folder)
        row.addWidget(self.folder_button)
        row.addStretch(1)
        box.addLayout(row)
        self.player = VideoPlayer()
        box.addWidget(self.player, 1)
        box.addStretch(0)
        return page

    # -- content ------------------------------------------------------------------------- #

    @property
    def run_id(self) -> str:
        item = self.list.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item is not None else ""

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        self.refresh()
        if not self._asked:
            self._ask_types()

    def hideEvent(self, event: Any) -> None:
        super().hideEvent(event)
        self.timer.stop()

    def refresh(self) -> None:
        """Read the runs again, off the UI thread because each has a folder of files."""
        if not self._reading:
            self._reading = True
            self.runner.submit(self.app.lerobot_benchmarks.list, self._show_list, self._list_failed)

    def _list_failed(self, message: str) -> None:
        self._reading = False
        self.timer.stop()
        self._show_problem(message)

    def _show_list(self, runs: list[dict[str, Any]]) -> None:
        self._reading = False
        chosen = self.run_id
        self._runs = {r["id"]: r for r in runs}
        self.list.blockSignals(True)
        self.list.clear()
        for run in runs:
            words, shape, colour = LOOKS[run["state"]]
            if run.get("success_percent") is not None:
                words = f"{run['success_percent']:.0f} % success"
            name = run["policy"].rstrip("/").rsplit("/", 1)[-1]
            item = QListWidgetItem(icon(shape, getattr(theme, colour)), f"{name} in {run['environment']}\n{words}")
            item.setData(Qt.ItemDataRole.UserRole, run["id"])
            self.list.addItem(item)
            if run["id"] == chosen:
                self.list.setCurrentItem(item)
        if not chosen:
            self.list.setCurrentRow(-1)
        self.list.setVisible(bool(runs))
        self.list.blockSignals(False)
        running = any(r["state"] == "running" for r in runs)
        self._running = running
        self._update_start()
        if running and self.isVisible():
            self.timer.start()
        else:
            self.timer.stop()
        if chosen:
            self._show_run()

    def _show_run(self) -> None:
        run = self._runs.get(self.run_id)
        if run is None:
            return
        self.pages.setCurrentIndex(1)
        self.title.setText(f"{run['policy']} in {run['environment']}")
        started = time.strftime("%Y-%m-%d %H:%M", time.localtime(run["started_at"]))
        options = "".join(f", {k} {v}" for k, v in run["options"].items())
        self.subtitle.setText(f"{LOOKS[run['state']][0]}. Started {started}, random number {run['seed']}{options}.")
        running, progress = run["state"] == "running", run.get("progress")
        self.result.setText(
            (_progress_text(run) if progress else "Loading the policy and simulation.") if running else result_text(run)
        )
        self.progress.setVisible(running and bool(progress))
        if progress:
            self.progress.setRange(0, progress[1])
            self.progress.setValue(progress[0])
        self.stop_button.setVisible(running)
        videos = run.get("videos", []) if not running else []  # a video of a running episode is not complete
        if videos != [self.video.itemData(i) for i in range(self.video.count())]:
            self.video.clear()
            for i, path in enumerate(videos):
                self.video.addItem(f"Video {i + 1}", path)
        self.video.setVisible(len(videos) > 1)
        self.player.setVisible(bool(videos))
        if videos:
            self._open_video()
        else:
            self.player.close_video()

    def _open_video(self) -> None:
        self.player.open(self.video.currentData())

    def _open_folder(self) -> None:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(self.app.lerobot_benchmarks.folder) / self.run_id)))

    # -- a new run --------------------------------------------------------------------------- #

    def new(self) -> None:
        self.list.setCurrentRow(-1)
        self.player.close_video()
        self.pages.setCurrentIndex(0)
        typed = self.policy.currentText()
        self.policy.clear()
        for path in dict.fromkeys(p.path for p in self.app.config.vla.policies):
            self.policy.addItem(path)
        self.policy.setEditText(typed or (self.policy.itemText(0) if self.policy.count() else ""))

    def _ask_types(self) -> None:
        self._asked = True

        def done(result: dict[str, Any]) -> None:
            self._types = result["types"]
            for name in sorted(self._types):
                self.environment.addItem(name, name)
            self.environment.setCurrentIndex(max(0, self.environment.findData("pusht")))
            self._update_start()

        def failed(message: str) -> None:
            self._asked = False  # the next visit asks again
            self.environment.setPlaceholderText("Not available")
            self._show_problem(message.split(": ", 1)[-1])

        self.runner.submit(self.app.lerobot_benchmarks.environments, done, failed)

    def _update_start(self) -> None:
        """Allow a start only when it can work, and say why not."""
        why = "Another benchmark is running" if self._running else ""
        why = why or ("" if self._types else "LeRobot has not listed its simulations")
        self.start_button.setEnabled(not why)
        self.start_button.setToolTip(why)

    def _show_options(self, *_args: Any) -> None:
        options = self._types.get(self.environment.currentData() or "", {}).get("options", [])
        # The server has a field of its own, because its address is one of several values under one option.
        self.options.set_options(options, {}, skip=("server",))
        self.options_title.setVisible(bool(options))

    def start(self) -> None:
        policy, environment = self.policy.currentText().strip(), self.environment.currentData()
        self.problem.hide()
        try:
            if not policy:
                raise ValueError("Enter the policy to test.")
            if not environment:
                raise ValueError("Choose a simulation.")
            options = self.options.values()
            cameras = read_cameras(self.cameras.text())
        except ValueError as exc:
            self._show_problem(str(exc))
            return
        if self.server.text().strip():
            options["server.endpoint"] = self.server.text().strip()
        revision = next((p.revision for p in self.app.config.vla.policies if p.path == policy), "")
        settings = {
            "revision": revision,
            "device": self.device.currentData(),
            "episodes": self.episodes.value(),
            "seed": self.seed.value(),
            "options": options,
            "cameras": cameras,
            "max_steps": self.max_steps.value(),
        }
        self.start_button.setEnabled(False)

        def done(run: dict[str, Any]) -> None:
            item = QListWidgetItem(run["id"])
            item.setData(Qt.ItemDataRole.UserRole, run["id"])
            self._runs[run["id"]] = run
            self.list.insertItem(0, item)
            self.list.setCurrentItem(item)
            self.refresh()

        def failed(message: str) -> None:
            self._update_start()
            self._show_problem(message.split(": ", 1)[-1])

        self.runner.submit(lambda: self.app.lerobot_benchmarks.start(policy, environment, **settings), done, failed)

    def stop(self) -> None:
        self.stop_button.setEnabled(False)

        def done(_result: Any) -> None:
            self.stop_button.setEnabled(True)
            self.refresh()

        self.runner.submit(self.app.lerobot_benchmarks.stop, done, lambda msg: (done(None), self.result.setText(msg)))

    def _show_problem(self, text: str) -> None:
        self.problem.setText(text)
        self.problem.show()
