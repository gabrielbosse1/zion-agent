"""The main screen: the simulation in the middle, cameras on the right, the agent along the bottom."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QImage
from PyQt6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QMenu,
    QPushButton,
    QSplitter,
    QStackedLayout,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .agent_panel import AgentPanel
from .camera_wall import CameraWall, read_preview
from .viewer import VIEWS, Picture, SceneView, to_image
from .widgets import TaskRunner, muted, section_title


class OperateView(QWidget):
    """Watch the robot, ask the agent and follow what it does."""

    notice = pyqtSignal(str)
    settingsRequested = pyqtSignal()
    robotsRequested = pyqtSignal()

    def __init__(self, app: Any, runner: TaskRunner, parent: QWidget | None = None):
        super().__init__(parent)
        self.app, self.runner = app, runner
        self.shown: tuple[str, str] = ("scene", "")  # scene | camera | picture, and which one
        self._reading = False
        self._next_read = 0.0
        self._turn = 0  # raised when the view changes, so that a late picture of the old one is dropped
        self._recording_busy = False
        self._build()
        self.wall.chosen.connect(self.show_camera)
        self.agent.pictureChosen.connect(self.show_picture)
        self.agent.settingsRequested.connect(self.settingsRequested)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(20)
        self.robot_changed()
        self.agent.ask.setFocus()

    def _build(self) -> None:
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(0)
        self.rows = QSplitter(Qt.Orientation.Vertical)
        self.rows.setChildrenCollapsible(False)
        box.addWidget(self.rows)

        self.columns = QSplitter(Qt.Orientation.Horizontal)
        self.columns.setChildrenCollapsible(False)
        self.columns.setHandleWidth(12)
        self.columns.setContentsMargins(16, 12, 16, 4)
        self.columns.addWidget(self._build_center())
        self.wall = CameraWall(self.app, self.runner)
        self.wall.setMinimumWidth(220)
        self.columns.addWidget(self.wall)
        self.columns.setStretchFactor(0, 1)
        self.columns.setStretchFactor(1, 0)
        self.columns.setSizes([900, 280])
        self.rows.addWidget(self.columns)

        self.agent = AgentPanel(self.app, self.runner)
        self.agent.setMinimumHeight(250)
        self.rows.addWidget(self.agent)
        self.rows.setStretchFactor(0, 1)
        self.rows.setStretchFactor(1, 0)
        self.rows.setSizes([560, 280])

    def _build_center(self) -> QWidget:
        center = QWidget()
        lay = QVBoxLayout(center)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        head = QHBoxLayout()
        head.setSpacing(8)
        self.title = section_title("")
        head.addWidget(self.title)
        head.addStretch(1)
        self.robots_button = QPushButton("Choose a robot")
        self.robots_button.setObjectName("primary")
        self.robots_button.setToolTip("Start a simulation or connect a robot")
        self.robots_button.clicked.connect(self.robotsRequested)
        head.addWidget(self.robots_button)
        self.back_button = QPushButton("Back to simulation")
        self.back_button.clicked.connect(self.show_scene)
        head.addWidget(self.back_button)
        self.depth = QCheckBox("Depth")
        self.depth.setToolTip("Show distance instead of colour")
        self.depth.toggled.connect(lambda _: self._view_changed())
        head.addWidget(self.depth)
        self.view_button = QToolButton()
        self.view_button.setText("View")
        self.view_button.setToolTip("Choose where to look from. Drag the picture to turn it, scroll to zoom.")
        self.view_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        head.addWidget(self.view_button)
        self.reset_button = QPushButton("Reset simulation")
        self.reset_button.setToolTip("Put the robot and all objects back where they started")
        self.reset_button.clicked.connect(self.reset)
        head.addWidget(self.reset_button)
        self.record_button = QPushButton("Record video")
        self.record_button.clicked.connect(self.toggle_recording)
        head.addWidget(self.record_button)
        lay.addLayout(head)

        holder = QWidget()
        self.stack = QStackedLayout(holder)
        self.scene = SceneView()
        self.scene.cameraChanged.connect(lambda: setattr(self, "_next_read", 0.0))
        self.still = Picture()
        self.stack.addWidget(self.scene)
        self.stack.addWidget(self.still)
        lay.addWidget(holder, 1)
        self.problem = muted("")
        self.problem.hide()
        lay.addWidget(self.problem)

        menu = QMenu(self.view_button)
        for name in VIEWS:
            menu.addAction(name, lambda n=name: self.scene.set_view(n))
        menu.addSeparator()
        self.orbit = menu.addAction("Turn slowly")
        self.contacts = menu.addAction("Show contact points")
        for action in (self.orbit, self.contacts):
            action.setCheckable(True)
        self.view_button.setMenu(menu)
        return center

    # -- what the middle shows --------------------------------------------- #

    def show_scene(self) -> None:
        """Back to the simulation, or to the first camera when the robots are real."""
        if self.app.engine is not None:
            self._show(("scene", ""))
        else:
            cameras = self.wall.shown()
            self._show(("camera", cameras[0]) if cameras else ("none", ""))

    def show_camera(self, camera: str) -> None:
        self._show(("camera", camera))

    def show_picture(self, path: str, caption: str) -> None:
        self._show(("picture", path))
        self.title.setText(caption)
        image = QImage(path) if Path(path).is_file() else QImage()
        if image.isNull():
            self.still.show_message("This picture is no longer on the disk.")
        else:
            self.still.show_image(image)

    def _show(self, what: tuple[str, str]) -> None:
        self.shown = what
        kind, which = what
        engine = self.app.engine
        self.stack.setCurrentWidget(self.scene if kind == "scene" else self.still)
        if kind == "scene":
            self.title.setText(f"Simulation: {engine.scene_spec.label}")
        elif kind == "camera":
            tile = self.wall.tiles.get(which)
            self.title.setText(f"Camera: {tile.name if tile else which}")
            self.still.show_message("Waiting for the first picture")
        elif kind == "none":
            self.title.setText("No picture")
            self.still.show_message(
                "No simulation is open and no camera is connected.\nStart a simulation or connect a robot "
                "on the Robots screen."
            )
        has_depth = False
        if kind == "camera":
            meta = next((c for c in self.app.cameras.list_cameras() if c["camera_id"] == which), {})
            has_depth = bool(meta.get("supports_depth"))
        self.depth.setVisible(has_depth)
        self.view_button.setVisible(kind == "scene")
        self.robots_button.setVisible(kind == "none")
        self.back_button.setVisible(kind == "picture" or (kind == "camera" and engine is not None))
        self.back_button.setText("Back to simulation" if engine is not None else "Back to camera")
        self.reset_button.setVisible(engine is not None)
        self._view_changed()

    def _view_changed(self) -> None:
        self._turn += 1
        self._reading = False
        self._next_read = 0.0
        self.problem.hide()

    # -- pictures ---------------------------------------------------------- #

    def tick(self) -> None:
        """Ask for the next picture of the middle view when it is on the screen and its time has come."""
        kind, which = self.shown
        now = time.monotonic()
        if self._reading or now < self._next_read or kind not in ("scene", "camera") or not self.isVisible():
            return
        if self.window().isMinimized():
            return
        ui, engine, turn = self.app.config.ui, self.app.engine, self._turn
        if kind == "scene":
            if engine is None:
                self.robot_changed()
                return
            if self.orbit.isChecked():
                self.scene.set_camera(azimuth=self.scene.camera["azimuth"] + 0.8)
            camera, contacts, width = dict(self.scene.camera), self.contacts.isChecked(), ui.viewer_width

            def read() -> QImage:
                rgb, _ = engine.render_observer(width=width, height=width * 5 // 8, show_contacts=contacts, **camera)
                return to_image(rgb)

            fps = ui.viewer_fps
        else:
            width = self.app.config.camera_settings(which)["width"]
            depth = self.depth.isChecked() and not self.depth.isHidden()
            cameras = self.app.cameras

            def read() -> QImage:
                return read_preview(cameras, which, width, depth=depth)

            fps = min(ui.viewer_fps, 15.0)

        def done(image: QImage) -> None:
            if turn != self._turn:
                return
            ended = time.monotonic()
            self._reading = False
            # Leave at least two thirds of the time to the robot and the cameras when drawing is slow.
            self._next_read = max(now + 1.0 / fps, ended + 2 * (ended - now))
            (self.scene if kind == "scene" else self.still).show_image(image)
            self.problem.hide()

        def failed(message: str) -> None:
            if turn != self._turn:
                return
            self._reading = False
            self._next_read = time.monotonic() + 2.0
            self.problem.setText(f"The picture is not live. {message.split(': ', 1)[-1]} Trying again.")
            self.problem.show()

        self._reading = True
        self.runner.submit(read, done, failed)

    # -- changes from outside ----------------------------------------------- #

    def refresh(self) -> None:
        self.wall.refresh()
        self.agent.refresh()

    def robot_changed(self) -> None:
        """Another simulation, robot or a reset: nothing from before may stay on the screen."""
        self.wall.refresh()
        self.agent.robot_changed()
        self.agent.clear_pictures()
        self.scene.show_message("Starting the simulation view")
        self.show_scene()

    def on_event(self, event: Any) -> None:
        self.agent.on_event(event)
        if event.kind == "simulation.changed":
            if (event.data or {}).get("reason") == "reset":
                self.agent.clear_pictures()
                if self.shown[0] == "picture":
                    self.show_scene()
            else:
                self.robot_changed()
        elif event.kind in ("robot.connected", "robot.disconnected", "app.source_setup_saved"):
            self.robot_changed()
        elif event.kind == "app.config_changed":
            self.refresh()

    # -- actions ------------------------------------------------------------ #

    def reset(self) -> None:
        self.reset_button.setEnabled(False)

        def done(result: Any) -> None:
            self.reset_button.setEnabled(True)
            message = "Simulation reset" if result.ok else f"Reset failed. {(result.error or {}).get('message', '')}"
            self.notice.emit(message)

        def failed(message: str) -> None:
            self.reset_button.setEnabled(True)
            self.notice.emit(f"Reset failed. {message}")

        self.runner.submit(lambda: self.app.call_tool("reset_simulation"), done, failed)

    def update_recording(self) -> None:
        """Show whether a video is being recorded, also when something else started it."""
        self.recording = bool(self.app.testing.active_attempt_recorders())
        self.record_button.setText("Stop recording" if self.recording else "Record video")
        self.record_button.setEnabled(not self._recording_busy)

    def toggle_recording(self) -> None:
        testing, stop = self.app.testing, bool(self.app.testing.active_attempt_recorders())
        objective = self.app.todo_manager.get_objective() or "Recording from the main screen"
        self._recording_busy = True
        self.update_recording()

        def work() -> str:
            if not stop:
                testing.start_attempt_recording("live_attempt", objective=objective)
                return "Recording a video"
            pending = {"outcome": "pending", "verified": None, "reason": "Stopped by a person, not verified"}
            saved = testing.stop_attempt_recording(verification=pending)
            if saved.get("video_path"):
                return f"Video saved to {saved['video_path']}"
            return f"The video was not saved. {saved.get('video_error') or 'No reason was given.'}"

        def done(message: str) -> None:
            self._recording_busy = False
            self.update_recording()
            self.notice.emit(message)

        self.runner.submit(work, done, lambda message: done(f"Recording failed. {message}"))

    def close_view(self) -> None:
        self.timer.stop()
        self.wall.timer.stop()
