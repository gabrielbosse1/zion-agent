"""The few icons of the interface, drawn as strokes in the text colour so that they fit both themes."""

from __future__ import annotations

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap

# Lines through points on a 16 x 16 grid; a circle is (x, y, radius).
_LINES: dict[str, list[list[tuple[float, float]]]] = {
    "done": [[(3, 8.5), (6.5, 12), (13, 4.5)]],
    "failed": [[(4, 4), (12, 12)], [(12, 4), (4, 12)]],
    "running": [[(8, 4.5), (8, 8), (10.5, 9.5)]],
    "person": [[(3, 14), (3.5, 11), (6, 9.8), (10, 9.8), (12.5, 11), (13, 14)]],
    "answer": [[(2.5, 3), (13.5, 3), (13.5, 11), (7, 11), (4, 14), (4, 11), (2.5, 11), (2.5, 3)]],
    "note": [[(3, 5), (13, 5)], [(3, 8), (13, 8)], [(3, 11), (9, 11)]],
    "warning": [[(8, 2.5), (14.5, 13.5), (1.5, 13.5), (8, 2.5)], [(8, 6.5), (8, 9.5)], [(8, 11.4), (8, 11.6)]],
}
_CIRCLES: dict[str, tuple[float, float, float]] = {"running": (8, 8, 6), "person": (8, 5, 2.8)}


def icon(name: str, colour: str, size: int = 16) -> QIcon:
    """One icon in one colour, sharp on screens with twice the pixels."""
    pixmap = QPixmap(size * 2, size * 2)
    pixmap.fill(Qt.GlobalColor.transparent)
    p = QPainter(pixmap)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.scale(size / 8, size / 8)
    p.setPen(QPen(QColor(colour), 1.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    for line in _LINES[name]:
        p.drawPolyline([QPointF(x, y) for x, y in line])
    if name in _CIRCLES:
        x, y, r = _CIRCLES[name]
        p.drawEllipse(QRectF(x - r, y - r, 2 * r, 2 * r))
    p.end()
    pixmap.setDevicePixelRatio(2.0)
    return QIcon(pixmap)
