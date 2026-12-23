"""Playing recorded things: a video file, or an episode of a dataset with its cameras and joints."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer, QUrl, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from . import theme
from .viewer import Picture, to_image
from .widgets import TaskRunner

SPEEDS = (0.25, 0.5, 1.0, 2.0)
PART = 16  # pictures read at once
PARTS_KEPT = 4  # about 30 MB for each camera


def _joint(name: str) -> str:
    """``shoulder_pan.pos`` as a person reads it."""
    return name.removesuffix(".pos").replace("_", " ").replace(".", " ").capitalize()


def _clock(seconds: float) -> str:
    return f"{int(seconds) // 60}:{seconds % 60:04.1f}"


class Transport(QWidget):
    """Play, a place in time, and the speed."""

    playToggled = pyqtSignal(bool)
    moved = pyqtSignal(int)  # a person chose a place

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.playing = False
        self._length = 0.0
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        self.button = QPushButton("Play")
        self.button.setMinimumWidth(72)
        self.button.clicked.connect(lambda: self.set_playing(not self.playing))
        row.addWidget(self.button)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setAccessibleName("Place in the recording")
        self.slider.valueChanged.connect(self._changed)
        row.addWidget(self.slider, 1)
        self.time = QLabel("")
        self.time.setObjectName("mono")
        row.addWidget(self.time)
        self.speed = QComboBox()
        self.speed.setAccessibleName("Speed")
        for one in SPEEDS:
            self.speed.addItem(f"{one:g}x", one)
        self.speed.setCurrentIndex(SPEEDS.index(1.0))
        row.addWidget(self.speed)

    def set_length(self, steps: int, seconds: float) -> None:
        self._length = seconds
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(0, steps - 1))
        self.slider.blockSignals(False)
        self.show_place(0)

    def show_place(self, step: int) -> None:
        """Move the slider without reporting it."""
        self.slider.blockSignals(True)
        self.slider.setValue(step)
        self.slider.blockSignals(False)
        self._write()

    def _write(self) -> None:
        share = self.slider.value() / max(1, self.slider.maximum())
        self.time.setText(f"{_clock(share * self._length)} / {_clock(self._length)}")

    def _changed(self, step: int) -> None:
        self._write()
        self.moved.emit(step)

    def set_playing(self, playing: bool) -> None:
        if playing != self.playing:
            self.playing = playing
            self.button.setText("Pause" if playing else "Play")
            self.playToggled.emit(playing)


class VideoPlayer(QWidget):
    """Plays a video file. Nothing is loaded before :meth:`open`."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.path = ""
        self._player: Any = None
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(8)
        self.picture = Picture(message="No video")
        self.picture.setMinimumHeight(180)
        box.addWidget(self.picture, 1)
        self.transport = Transport()
        self.transport.playToggled.connect(self._play)
        self.transport.moved.connect(lambda ms: self._player and self._player.setPosition(ms))
        self.transport.speed.currentIndexChanged.connect(self._set_speed)
        self.transport.setEnabled(False)
        box.addWidget(self.transport)

    def open(self, path: str) -> None:
        """Show the first picture of a video."""
        if path == self.path:
            return
        self.close_video()
        self.path = path
        if not Path(path).is_file():
            self.picture.show_message("The video file is gone.")
            return
        try:
            from PyQt6.QtMultimedia import QMediaPlayer, QVideoSink
        except ImportError as exc:  # Qt needs system libraries for videos, such as libva and libpulse
            self.picture.show_message(f"Videos cannot be played on this computer. {exc}")
            return

        self.picture.show_message("Opening the video")
        self._sink = QVideoSink(self)
        self._sink.videoFrameChanged.connect(self._frame)
        self._player = player = QMediaPlayer(self)
        player.setVideoSink(self._sink)
        player.durationChanged.connect(lambda ms: self.transport.set_length(ms + 1, ms / 1000))
        player.positionChanged.connect(self.transport.show_place)
        player.errorOccurred.connect(self._failed)
        player.mediaStatusChanged.connect(self._status)
        player.setSource(QUrl.fromLocalFile(path))
        self._set_speed()
        player.pause()  # shows the first picture
        self.transport.setEnabled(True)

    def close_video(self) -> None:
        """Release the file and the decoder."""
        self.path = ""
        self.transport.set_playing(False)
        self.transport.setEnabled(False)
        if self._player is not None:
            player, self._player = self._player, None
            player.stop()
            player.setVideoSink(None)
            player.deleteLater()
            self._sink.deleteLater()
        self.picture.show_message("No video")

    def _frame(self, frame: Any) -> None:
        image = frame.toImage()
        if self._player is not None and not image.isNull():
            self.picture.show_image(image)

    def _status(self, status: Any) -> None:
        if self._player is not None and status == self._player.MediaStatus.EndOfMedia:
            self.transport.set_playing(False)

    def _failed(self, _error: Any, text: str) -> None:
        self.transport.set_playing(False)
        self.transport.setEnabled(False)
        self.picture.show_message(f"The video cannot be played. {text}")

    def _set_speed(self, *_args: Any) -> None:
        if self._player is not None:
            self._player.setPlaybackRate(self.transport.speed.currentData())

    def _play(self, playing: bool) -> None:
        if self._player is not None:
            if playing:
                self._player.play()
            else:
                self._player.pause()

    def hideEvent(self, event: Any) -> None:
        super().hideEvent(event)
        self.transport.set_playing(False)


class Curves(QWidget):
    """What one joint was told to do and what it did, over an episode."""

    chosen = pyqtSignal(int)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.lines: dict[str, np.ndarray] = {}
        self.step = 0
        self.setFixedHeight(120)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setAccessibleName("Joint over time")

    def show_lines(self, lines: dict[str, np.ndarray]) -> None:
        self.lines = {k: v for k, v in lines.items() if len(v)}
        self.update()

    def show_step(self, step: int) -> None:
        self.step = step
        self.update()

    def _area(self) -> QRectF:
        return QRectF(56, 22, max(1, self.width() - 64), max(1, self.height() - 30))

    def paintEvent(self, event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        area = self._area()
        p.fillRect(self.rect(), QColor(theme.PANEL))
        if self.lines:
            values = np.concatenate(list(self.lines.values()))
            low, high = float(np.nanmin(values)), float(np.nanmax(values))
            if high - low < 1e-6:
                low, high = low - 1, high + 1
            count = max(len(v) for v in self.lines.values())
            p.setPen(QColor(theme.MUTED))
            right = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            p.drawText(QRectF(0, area.top() - 8, 50, 16), right, f"{high:.1f}")
            p.drawText(QRectF(0, area.bottom() - 8, 50, 16), right, f"{low:.1f}")
            x = area.left()
            for name, line in self.lines.items():
                # The recorded position is a solid line and the target a dashed one, so colour is not needed.
                pen = QPen(QColor(theme.TEXT if name == "Position" else theme.FOCUS), 1.5)
                if name != "Position":
                    pen.setStyle(Qt.PenStyle.DashLine)
                p.setPen(pen)
                # More points than pixels only cost time.
                index = np.unique(np.linspace(0, len(line) - 1, min(len(line), int(area.width()))).astype(int))
                xs = area.left() + index / max(1, count - 1) * area.width()
                ys = area.bottom() - (line[index] - low) / (high - low) * area.height()
                p.drawPolyline(QPolygonF([QPointF(float(a), float(b)) for a, b in zip(xs, ys) if np.isfinite(b)]))
                p.drawLine(QPointF(x, 10), QPointF(x + 20, 10))
                label = f"{name} {line[min(self.step, len(line) - 1)]:.1f}"
                p.drawText(QPointF(x + 26, 14), label)
                x += 44 + p.fontMetrics().horizontalAdvance(label) + 12
            p.setPen(QPen(QColor(theme.MUTED), 1))
            at = area.left() + self.step / max(1, count - 1) * area.width()
            p.drawLine(QPointF(at, area.top()), QPointF(at, area.bottom()))
        p.end()

    def mousePressEvent(self, event: Any) -> None:
        if self.lines:
            area = self._area()
            share = min(1.0, max(0.0, (event.position().x() - area.left()) / area.width()))
            self.chosen.emit(round(share * (max(len(v) for v in self.lines.values()) - 1)))


Reader = Callable[[int, int, list[str]], dict[str, np.ndarray]]


class EpisodePlayer(QWidget):
    """Plays the cameras of an episode side by side.

    Pictures are read a few at a time while playing and only the ones around the present place are kept,
    so a long episode needs no more memory than a short one.
    """

    def __init__(self, runner: TaskRunner, parent: QWidget | None = None):
        super().__init__(parent)
        self.runner = runner
        self.cameras: list[str] = []
        self.pictures: dict[str, Picture] = {}
        self.count, self.fps, self.step = 0, 30.0, 0
        self._read: Reader | None = None
        self._parts: dict[int, dict[str, list[QImage]]] = {}
        self._reading = False
        self._turn = 0
        self._started = (0.0, 0)  # when and where playing began
        self._data: dict[str, np.ndarray] = {}
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(8)
        self.row = QHBoxLayout()
        self.row.setSpacing(8)
        box.addLayout(self.row, 1)
        self.empty = Picture(message="")
        self.empty.setMinimumHeight(180)
        self.row.addWidget(self.empty)
        self.transport = Transport()
        self.transport.playToggled.connect(self._play)
        self.transport.moved.connect(self.go_to)
        self.transport.speed.currentIndexChanged.connect(lambda _i: self._restart_clock())
        box.addWidget(self.transport)
        line = QHBoxLayout()
        self.joint_label = QLabel("Joint")
        line.addWidget(self.joint_label)
        self.joint = QComboBox()
        self.joint.setAccessibleName("Joint")
        self.joint.currentIndexChanged.connect(self._show_joint)
        line.addWidget(self.joint)
        line.addStretch(1)
        box.addLayout(line)
        self.curves = Curves()
        self.curves.chosen.connect(self.go_to)
        box.addWidget(self.curves)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.clear("")

    def clear(self, message: str) -> None:
        """Show a sentence instead of an episode."""
        self._turn += 1
        self._read = None
        self._parts.clear()
        self._reading = False
        self.transport.set_playing(False)
        self.transport.set_length(1, 0.0)
        self.count = self.step = 0
        self._set_cameras([])
        self.empty.show_message(message)
        for widget in (self.transport, self.joint, self.joint_label, self.curves):
            widget.setVisible(False)

    def open(self, data: dict[str, np.ndarray], fps: float, cameras: list[str], names: list[str], read: Reader) -> None:
        """Show an episode.

        Args:
            data: ``timestamps`` and, when recorded, ``actions`` and ``states``.
            names: Names of the joints, in the order of ``actions``.
            read: Returns pictures for (first, count, cameras). It runs on a worker thread.
        """
        self.clear("This recording has no camera pictures")
        self._data, self._read, self.fps = data, read, max(0.1, fps)
        self.count = len(data["timestamps"])
        self._set_cameras(cameras)
        self.transport.setVisible(True)
        self.transport.set_length(self.count, self.count / self.fps)
        lines = data.get("actions", data.get("states"))
        self.joint.blockSignals(True)
        self.joint.clear()
        if lines is not None:
            width = lines.shape[1]
            self.joint.addItems(
                [_joint(n) for n in names] if len(names) == width else [f"Value {i + 1}" for i in range(width)]
            )
        self.joint.blockSignals(False)
        for widget in (self.joint, self.joint_label, self.curves):
            widget.setVisible(lines is not None)
        self._show_joint()
        self.go_to(0)

    def _set_cameras(self, cameras: list[str]) -> None:
        for picture in self.pictures.values():
            self.row.removeWidget(picture)
            picture.deleteLater()
        self.cameras = list(cameras)
        self.pictures = {}
        for camera in cameras:
            picture = Picture(message="Loading")
            picture.setMinimumSize(120, 160)
            picture.setToolTip(camera)
            self.row.addWidget(picture, 1)
            self.pictures[camera] = picture
        self.empty.setVisible(not cameras)

    def show_cameras(self, cameras: list[str]) -> None:
        """Show only these cameras. Fewer play more smoothly."""
        self._turn += 1
        self._reading = False
        self._parts.clear()
        self._set_cameras(cameras)
        self._show_step()

    def _show_joint(self, *_args: Any) -> None:
        i, lines = self.joint.currentIndex(), {}
        for name, key in (("Position", "states"), ("Target", "actions")):
            values = self._data.get(key)
            if values is not None and 0 <= i < values.shape[1]:
                lines[name] = values[:, i]
        self.curves.show_lines(lines)

    # -- playing ------------------------------------------------------------------- #

    def go_to(self, step: int) -> None:
        self.step = min(max(0, step), max(0, self.count - 1))
        self._restart_clock()
        self._show_step()

    def _restart_clock(self) -> None:
        self._started = (time.monotonic(), self.step)

    def _play(self, playing: bool) -> None:
        if playing and self.step >= self.count - 1:
            self.step = 0
        self._restart_clock()
        if playing:
            self.timer.start(max(10, round(1000 / min(self.fps, 30.0))))
        else:
            self.timer.stop()
        self._show_step()

    def _tick(self) -> None:
        if self.step // PART not in self._parts and self.cameras:
            self._restart_clock()  # waiting for pictures must not skip any
            self._fetch()
            return
        began, first = self._started
        step = first + int((time.monotonic() - began) * self.fps * self.transport.speed.currentData())
        if self.cameras and step // PART > self.step // PART and step // PART not in self._parts:
            step = (self.step // PART + 1) * PART
        self.step = min(step, self.count - 1)
        self._show_step()
        if self.step >= self.count - 1:
            self.transport.set_playing(False)

    def _show_step(self) -> None:
        self.transport.show_place(self.step)
        self.curves.show_step(self.step)
        part = self._parts.get(self.step // PART)
        if part is not None:
            for camera, picture in self.pictures.items():
                images = part.get(camera, [])
                if self.step % PART < len(images):
                    picture.show_image(images[self.step % PART])
        self._fetch()

    def _fetch(self) -> None:
        """Read the part that is shown, then the ones that follow."""
        if self._reading or self._read is None or not self.cameras:
            return
        here, last = self.step // PART, (self.count - 1) // PART
        ahead = PARTS_KEPT - 2 if self.transport.playing else 0
        part = next((i for i in range(here, min(last, here + ahead) + 1) if i not in self._parts), None)
        if part is None:
            return
        turn, read, cameras = self._turn, self._read, list(self.cameras)
        self._reading = True

        def work() -> dict[str, list[QImage]]:
            return {c: [to_image(a) for a in frames] for c, frames in read(part * PART, PART, cameras).items()}

        def done(images: dict[str, list[QImage]]) -> None:
            if turn != self._turn:
                return
            self._reading = False
            self._parts[part] = images
            now = self.step // PART
            while len(self._parts) > PARTS_KEPT:
                del self._parts[max(self._parts, key=lambda i: (i < now, abs(i - now)))]
            if part == now:
                self._show_step()
            else:
                self._fetch()

        def failed(message: str) -> None:
            if turn != self._turn:
                return
            self._reading = False
            self._read = None  # asking again would fail again; opening the episode tries anew
            self.transport.set_playing(False)
            for picture in self.pictures.values():
                picture.show_message(message.split(": ", 1)[-1])

        self.runner.submit(work, done, failed)

    def hideEvent(self, event: Any) -> None:
        super().hideEvent(event)
        self.transport.set_playing(False)
