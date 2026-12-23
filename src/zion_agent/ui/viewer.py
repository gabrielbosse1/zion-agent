"""Pictures on the screen: one that keeps its shape, and the simulation view a person can turn."""

from __future__ import annotations

from typing import Any

import numpy as np
from PyQt6.QtCore import QPoint, QRect, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter, QPen
from PyQt6.QtWidgets import QSizePolicy, QWidget

from . import theme

VIEWS: dict[str, dict[str, Any]] = {
    "Overview": {"lookat": [0.28, 0.0, 0.16], "distance": 1.15, "azimuth": 130.0, "elevation": -35.0},
    "Front": {"lookat": [0.36, 0.0, 0.16], "distance": 0.72, "azimuth": 180.0, "elevation": -12.0},
    "Side": {"lookat": [0.34, 0.0, 0.16], "distance": 0.85, "azimuth": 90.0, "elevation": -12.0},
    "Top": {"lookat": [0.34, 0.0, 0.15], "distance": 0.78, "azimuth": 90.0, "elevation": -88.0},
}


def to_image(rgb: Any) -> QImage:
    """Copy an RGB uint8 array into an image that owns its memory."""
    array = np.ascontiguousarray(rgb, dtype=np.uint8)
    height, width, channels = array.shape
    return QImage(array.data, width, height, channels * width, QImage.Format.Format_RGB888).copy()


class Picture(QWidget):
    """Shows an image without stretching it, or a sentence saying why there is none."""

    clicked = pyqtSignal()
    pointed = pyqtSignal(float, float)  # where in the image, each from 0 to 1

    def __init__(self, parent: QWidget | None = None, *, message: str = "", fill: bool = False):
        super().__init__(parent)
        self.image: QImage | None = None
        self.message = message
        self.mark: tuple[float, float] | None = None  # a cross over the image, each from 0 to 1
        self.fill = fill  # cut the edges off instead of leaving bars
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def show_image(self, image: QImage) -> None:
        self.image = image
        self.update()

    def show_message(self, message: str) -> None:
        self.image, self.message = None, message
        self.update()

    def image_rect(self) -> QRect:
        """Where the image is drawn."""
        if self.image is None:
            return QRect()
        mode = Qt.AspectRatioMode.KeepAspectRatioByExpanding if self.fill else Qt.AspectRatioMode.KeepAspectRatio
        size = self.image.size().scaled(self.size(), mode)
        return QRect(QPoint((self.width() - size.width()) // 2, (self.height() - size.height()) // 2), size)

    def paintEvent(self, event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.fillRect(self.rect(), QColor(theme.WELL))
        if self.image is not None:
            p.drawImage(self.image_rect(), self.image)
            self._draw_mark(p)
        elif self.message:
            p.setPen(QColor(theme.MUTED))
            flags = Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap
            p.drawText(self.rect().adjusted(12, 8, -12, -8), flags, self.message)
        if self.hasFocus():
            p.setPen(QPen(QColor(theme.FOCUS), 2))
            p.drawRect(self.rect().adjusted(1, 1, -1, -1))
        p.end()

    def mouseReleaseEvent(self, event: Any) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit()
            area = self.image_rect()
            if area.contains(event.position().toPoint()):
                at = event.position() - area.topLeft().toPointF()
                self.pointed.emit(at.x() / area.width(), at.y() / area.height())

    def _draw_mark(self, p: QPainter) -> None:
        if self.mark is None:
            return
        area = self.image_rect()
        x = area.left() + round(self.mark[0] * area.width())
        y = area.top() + round(self.mark[1] * area.height())
        for colour, width in ((theme.WELL, 4), (theme.FOCUS, 2)):
            p.setPen(QPen(QColor(colour), width))
            p.drawLine(x - 12, y, x + 12, y)
            p.drawLine(x, y - 12, x, y + 12)

    def sizeHint(self) -> QSize:
        return QSize(320, 240)


class SceneView(Picture):
    """The simulation from a free camera. It is for people: no model ever sees this picture.

    Drag turns it, right drag or Shift moves it, the wheel zooms. Arrow keys turn, Shift and arrow keys
    move, plus and minus zoom.
    """

    cameraChanged = pyqtSignal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent, message="Starting the simulation view", fill=True)
        self.camera: dict[str, Any] = {}
        self._button: Qt.MouseButton | None = None
        self._last = QPoint()
        self.interactive = True
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumSize(320, 220)
        self.setAccessibleName("Simulation view")
        self.set_view("Overview")

    def set_view(self, name: str) -> None:
        self.set_camera(**VIEWS[name])

    def set_camera(self, **values: Any) -> None:
        for key, value in values.items():
            self.camera[key] = [float(v) for v in value] if key == "lookat" else float(value)
        self.camera["elevation"] = float(np.clip(self.camera["elevation"], -89.0, 89.0))
        self.camera["distance"] = float(np.clip(self.camera["distance"], 0.15, 6.0))
        self.cameraChanged.emit()

    def turn(self, right: float, up: float) -> None:
        self.set_camera(azimuth=self.camera["azimuth"] - right, elevation=self.camera["elevation"] - up)

    def zoom(self, factor: float) -> None:
        self.set_camera(distance=self.camera["distance"] * factor)

    def move_by(self, dx: float, dy: float) -> None:
        """Move the point looked at, in screen pixels."""
        azimuth, elevation = np.radians(self.camera["azimuth"]), np.radians(self.camera["elevation"])
        # MuJoCo's free camera looks along this direction.
        forward = np.array(
            [np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)]
        )
        right = np.array([np.sin(azimuth), -np.cos(azimuth), 0.0])
        up = np.cross(right, forward)
        target = np.asarray(self.camera["lookat"]) + (up * dy - right * dx) * self.camera["distance"] * 0.0018
        self.set_camera(lookat=target.tolist())

    def mousePressEvent(self, event: Any) -> None:
        self._button, self._last = event.button(), event.position().toPoint()

    def mouseMoveEvent(self, event: Any) -> None:
        if self._button is None or not self.interactive:
            return
        position = event.position().toPoint()
        step, self._last = position - self._last, position
        shift = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        if shift or self._button != Qt.MouseButton.LeftButton:
            self.move_by(step.x(), step.y())
        else:
            self.turn(step.x() * 0.45, step.y() * 0.35)

    def mouseReleaseEvent(self, event: Any) -> None:
        self._button = None

    def wheelEvent(self, event: Any) -> None:
        if self.interactive and event.angleDelta().y():
            self.zoom(0.9 if event.angleDelta().y() > 0 else 1.1)

    def keyPressEvent(self, event: Any) -> None:
        arrows = {
            Qt.Key.Key_Left: (-1, 0),
            Qt.Key.Key_Right: (1, 0),
            Qt.Key.Key_Up: (0, -1),
            Qt.Key.Key_Down: (0, 1),
        }
        if self.interactive and event.key() in arrows:
            x, y = arrows[event.key()]
            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                self.move_by(-20 * x, -20 * y)
            else:
                self.turn(6 * x, 6 * y)
        elif self.interactive and event.key() in (Qt.Key.Key_Plus, Qt.Key.Key_Equal, Qt.Key.Key_Minus):
            self.zoom(1.1 if event.key() == Qt.Key.Key_Minus else 0.9)
        else:
            super().keyPressEvent(event)
