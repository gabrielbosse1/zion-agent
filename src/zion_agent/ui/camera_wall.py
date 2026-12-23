"""All cameras beside the simulation view. Only the ones on the screen are read, a few at a time."""

from __future__ import annotations

import time
from typing import Any, Callable

from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import QComboBox, QGridLayout, QHBoxLayout, QLabel, QScrollArea, QVBoxLayout, QWidget

from .viewer import Picture, to_image
from .widgets import TaskRunner, muted, section_title

WAIT_AFTER_FAILURE_S = (1.0, 2.0, 5.0, 10.0, 30.0)
OLD_PICTURE_S = 3.0


class PreviewSchedule:
    """Decides which cameras to read next, so that many cameras share the computer fairly.

    A camera that fails waits longer each time. One that never answers holds one place, not all of them.
    """

    def __init__(self, fps: float, parallel: int):
        self.fps, self.parallel = fps, parallel
        self.reading: dict[str, float] = {}
        self._next: dict[str, float] = {}
        self._failures: dict[str, int] = {}

    def due(self, visible: list[str], now: float) -> list[str]:
        """Cameras to start reading now, the one that has waited longest first."""
        free = self.parallel - len(self.reading)
        ready = [c for c in visible if c not in self.reading and self._next.get(c, 0.0) <= now]
        chosen = sorted(ready, key=lambda c: self._next.get(c, 0.0))[: max(0, free)]
        self.reading.update(dict.fromkeys(chosen, now))
        return chosen

    def finished(self, camera: str, ok: bool, now: float) -> None:
        started = self.reading.pop(camera, now)
        if ok:
            self._failures.pop(camera, None)
            # Never spend more than half of the time on one camera.
            self._next[camera] = max(started + 1.0 / self.fps, now + (now - started))
        else:
            count = self._failures[camera] = self._failures.get(camera, 0) + 1
            self._next[camera] = now + WAIT_AFTER_FAILURE_S[min(count, len(WAIT_AFTER_FAILURE_S)) - 1]


def arm_of(meta: dict[str, Any]) -> str:
    """The robot a camera belongs to, or an empty text."""
    robot = str(meta.get("robot_id") or "")
    return robot.split("arm=", 1)[1].split("&", 1)[0] if "arm=" in robot else ""


def read_preview(cameras: Any, camera: str, width: int, *, depth: bool = False) -> Any:
    """One picture as an image, ``width`` pixels wide in the camera's own shape."""
    settings = cameras.config.camera_settings(cameras.resolve(camera))
    height = round(width * (settings["height"] or 3) / (settings["width"] or 4))
    frame = cameras.capture(
        camera, width=width, height=height, rgb=not depth, depth=depth, emit_event=False, include_pose=False
    )
    try:
        if depth:
            from ..perception.overlay import depth_to_preview

            if frame.depth is None:
                raise RuntimeError("This camera has no depth.")
            return to_image(depth_to_preview(frame.depth))
        if frame.rgb is None:
            raise RuntimeError("The camera sent no picture.")
        return to_image(frame.rgb)
    finally:
        frame.release()


class CameraTile(QWidget):
    """One camera: its picture, its name and, only when something is wrong, what."""

    chosen = pyqtSignal(str)

    def __init__(self, camera: str, name: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.camera, self.name = camera, name
        self.taken_at = 0.0
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(4)
        self.picture = Picture(message="Waiting for the first picture")
        self.picture.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.picture.setCursor(Qt.CursorShape.PointingHandCursor)
        self.picture.setAccessibleName(f"Camera {name}. Press Enter to show it large.")
        self.picture.setToolTip("Show large")
        self.picture.clicked.connect(lambda: self.chosen.emit(self.camera))
        self.picture.keyPressEvent = self._key  # type: ignore[method-assign]
        box.addWidget(self.picture)
        self.label = QLabel(name)
        self.label.setToolTip(camera)
        box.addWidget(self.label)
        self.problem = muted("")
        self.problem.hide()
        box.addWidget(self.problem)

    def _key(self, event: Any) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.chosen.emit(self.camera)
        else:
            QWidget.keyPressEvent(self.picture, event)

    def set_width(self, width: int) -> None:
        self.setFixedWidth(width)
        self.picture.setFixedHeight(width * 3 // 4)

    def show_image(self, image: Any) -> None:
        self.taken_at = time.monotonic()
        self.picture.show_image(image)
        self.problem.hide()

    def show_problem(self, text: str) -> None:
        """An old picture stays only with its age, so that nobody takes it for a live one."""
        age = time.monotonic() - self.taken_at
        if self.picture.image is not None and age < 60:
            self.problem.setText(f"Picture is {age:.0f} s old. {text}")
        else:
            self.picture.show_message("No picture")
            self.problem.setText(text)
        self.problem.show()


class CameraWall(QWidget):
    """Every connected camera in a scrolling column that becomes a grid when there is room or need."""

    chosen = pyqtSignal(str)

    def __init__(self, app: Any, runner: TaskRunner, parent: QWidget | None = None):
        super().__init__(parent)
        self.app, self.runner = app, runner
        ui = app.config.ui
        self.schedule = PreviewSchedule(ui.camera_fps, ui.camera_parallel)
        self.tiles: dict[str, CameraTile] = {}
        self._arms: dict[str, str] = {}
        self._layout_key: tuple[Any, ...] = ()

        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(8)
        head = QHBoxLayout()
        self.title = section_title("Cameras")
        self.title.setMinimumHeight(30)
        head.addWidget(self.title)
        head.addStretch(1)
        self.arm_filter = QComboBox()
        self.arm_filter.setAccessibleName("Show the cameras of")
        self.arm_filter.currentIndexChanged.connect(lambda _: self._arrange())
        head.addWidget(self.arm_filter)
        box.addLayout(head)
        self.empty = muted("No cameras are connected. Add one on the Cameras screen.")
        box.addWidget(self.empty)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.content = QWidget()
        self.grid = QGridLayout(self.content)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(12)
        self.grid.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.scroll.setWidget(self.content)
        box.addWidget(self.scroll, 1)
        box.addStretch(0)  # keeps the heading at the top while there are no cameras

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(50)
        self.refresh()

    def refresh(self) -> None:
        """Match the tiles to the connected cameras and keep the pictures of those that stay."""
        cameras = [c for c in self.app.cameras.list_cameras() if c.get("enabled", True)]
        wanted = {}
        for meta in cameras:
            arm = arm_of(meta)
            name = str(meta.get("alias") or meta.get("name") or meta["camera_id"])
            wanted[str(meta["camera_id"])] = (f"{arm}: {name}" if arm else name, arm)
        for camera in [c for c, tile in self.tiles.items() if c not in wanted or tile.name != wanted[c][0]]:
            self.tiles.pop(camera).deleteLater()
        for camera, (name, _) in wanted.items():
            if camera not in self.tiles:
                tile = self.tiles[camera] = CameraTile(camera, name, self.content)
                tile.chosen.connect(self.chosen)
        self._arms = {camera: arm for camera, (_, arm) in wanted.items()}
        arms = sorted(set(self._arms.values()) - {""})
        current = self.arm_filter.currentData()
        self.arm_filter.blockSignals(True)
        self.arm_filter.clear()
        self.arm_filter.addItem("All robots", "")
        for arm in arms:
            self.arm_filter.addItem(arm, arm)
        self.arm_filter.setCurrentIndex(max(0, self.arm_filter.findData(current)))
        self.arm_filter.blockSignals(False)
        self.arm_filter.setVisible(len(arms) > 1)
        self.title.setText(f"Cameras ({len(wanted)})" if len(wanted) > 3 else "Cameras")
        self.empty.setVisible(not wanted)
        self.scroll.setVisible(bool(wanted))
        self._arrange()

    def shown(self) -> list[str]:
        """The cameras left after the robot filter, in a steady order."""
        arm = self.arm_filter.currentData() or ""
        return sorted((c for c in self.tiles if not arm or self._arms[c] == arm), key=lambda c: self.tiles[c].name)

    def _arrange(self) -> None:
        shown = self.shown()
        room = self.scroll.width() - 14  # beside the scroll bar
        # Up to three cameras are large. More become small, so that several fit without scrolling.
        columns = max(1, room // (240 if len(shown) <= 3 else 120))
        width = max(100, (room - 12 * (columns - 1)) // columns)
        key = (tuple(shown), tuple(self.tiles), columns, width)
        if key == self._layout_key:
            return
        self._layout_key = key
        for camera, tile in self.tiles.items():
            self.grid.removeWidget(tile)
            tile.setVisible(camera in shown)
        for i, camera in enumerate(shown):
            self.tiles[camera].set_width(width)
            self.grid.addWidget(self.tiles[camera], i // columns, i % columns, Qt.AlignmentFlag.AlignTop)

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        QTimer.singleShot(0, self._arrange)

    def tick(self) -> None:
        now = time.monotonic()
        visible = [c for c, tile in self.tiles.items() if not tile.visibleRegion().isEmpty()]
        for camera, started in self.schedule.reading.items():
            if camera in self.tiles and now - started > OLD_PICTURE_S:
                self.tiles[camera].show_problem("The camera is not answering.")
        for camera in self.schedule.due(visible, now):
            self.runner.submit(self._reader(camera), self._shower(camera), self._failer(camera))

    def _reader(self, camera: str) -> Callable[[], Any]:
        cameras, width = self.app.cameras, self.app.config.ui.camera_width
        return lambda: read_preview(cameras, camera, width)

    def _shower(self, camera: str) -> Callable[[Any], None]:
        generation = self.app.simulation_generation

        def show(image: Any) -> None:
            self.schedule.finished(camera, True, time.monotonic())
            if camera in self.tiles and generation == self.app.simulation_generation:
                self.tiles[camera].show_image(image)

        return show

    def _failer(self, camera: str) -> Callable[[str], None]:
        def fail(message: str) -> None:
            self.schedule.finished(camera, False, time.monotonic())
            if camera in self.tiles:
                self.tiles[camera].show_problem(message.split(": ", 1)[-1])

        return fail
