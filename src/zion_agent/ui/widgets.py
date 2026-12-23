"""Shared UI helpers: background task runner, cards and small formatting utilities.

All long-running harness calls (robot motion, rendering, segmentation, model
loading, exports) are executed on worker threads through :class:`TaskRunner`,
and their results are delivered back on the Qt main thread through queued
signals.  The UI thread therefore never blocks on robot I/O or model inference.
"""

from __future__ import annotations

import json
import threading
import time
from typing import Any, Callable

from PyQt6.QtCore import QObject, Qt, pyqtSignal
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QFormLayout,
    QGridLayout,
    QLabel,
    QPlainTextEdit,
    QTableWidget,
    QWidget,
)


class TaskRunner(QObject):
    """Runs callables on daemon worker threads and invokes callbacks on the UI thread."""

    _done = pyqtSignal(int, object)
    _error = pyqtSignal(int, str)

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self._next = 0
        self._callbacks: dict[int, tuple[Callable[[Any], None] | None, Callable[[str], None] | None]] = {}
        self._lock = threading.Lock()
        self._done.connect(self._on_done)
        self._error.connect(self._on_error)

    def submit(
        self,
        fn: Callable[[], Any],
        on_done: Callable[[Any], None] | None = None,
        on_error: Callable[[str], None] | None = None,
    ) -> int:
        """Execute ``fn`` on a worker thread; callbacks run on the UI thread."""
        with self._lock:
            self._next += 1
            tid = self._next
            self._callbacks[tid] = (on_done, on_error)

        def _run() -> None:
            try:
                result = fn()
            except Exception as exc:  # deliver error text to the UI
                tb = f"{type(exc).__name__}: {exc}"
                outcome, value = self._error, tb
            else:
                outcome, value = self._done, result
            # Emitted from this thread, so Qt queues the call for the UI thread.
            outcome.emit(tid, value)

        threading.Thread(target=_run, name=f"ui-task-{tid}", daemon=True).start()
        return tid

    def forget(self) -> None:
        """Report nothing more: the window that asked is closing."""
        with self._lock:
            self._callbacks.clear()

    def _on_done(self, tid: int, result: Any) -> None:
        with self._lock:
            cb = self._callbacks.pop(tid, (None, None))
        if cb[0] is not None:
            try:
                cb[0](result)
            except Exception:  # pragma: no cover - UI callback bug should not crash the app
                import logging

                logging.getLogger(__name__).exception("UI task callback failed")

    def _on_error(self, tid: int, message: str) -> None:
        with self._lock:
            cb = self._callbacks.pop(tid, (None, None))
        if cb[1] is not None:
            try:
                cb[1](message)
            except Exception:  # pragma: no cover
                import logging

                logging.getLogger(__name__).exception("UI error callback failed")


def section_title(text: str, parent: QWidget | None = None) -> QLabel:
    lbl = QLabel(text, parent)
    lbl.setObjectName("sectionTitle")
    return lbl


def muted(text: str = "", parent: QWidget | None = None, *, wrap: bool = True) -> QLabel:
    lbl = QLabel(text, parent)
    lbl.setObjectName("muted")
    lbl.setWordWrap(wrap)
    return lbl


def pill(text: str = "", kind: str = "pill", parent: QWidget | None = None) -> QLabel:
    """Small rounded status label; kind in {'pill','okPill','warnPill','dangerPill'}."""
    lbl = QLabel(text, parent)
    lbl.setObjectName(kind)
    lbl.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
    return lbl


def set_pill(label: QLabel, text: str, kind: str = "pill") -> None:
    label.setText(text)
    label.setObjectName(kind)
    label.style().unpolish(label)
    label.style().polish(label)


def code_view(parent: QWidget | None = None, *, min_height: int = 120, read_only: bool = True) -> QPlainTextEdit:
    view = QPlainTextEdit(parent)
    view.setReadOnly(read_only)
    view.setMinimumHeight(min_height)
    view.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap if read_only else QPlainTextEdit.LineWrapMode.WidgetWidth)
    font = QFont("DejaVu Sans Mono")
    font.setStyleHint(QFont.StyleHint.Monospace)
    font.setPointSize(9)
    view.setFont(font)
    return view


def json_pretty(obj: Any, limit: int | None = None) -> str:
    text = json.dumps(obj, indent=2, default=str, ensure_ascii=False)
    if limit and len(text) > limit:
        text = text[:limit] + f"\n... <truncated, {len(text)} chars total>"
    return text


def fmt_ts(ts: float | None) -> str:
    if not ts:
        return "-"
    return time.strftime("%H:%M:%S", time.localtime(ts))


def fmt_duration(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    if seconds < 60:
        return f"{seconds:.1f}s"
    m, s = divmod(int(seconds), 60)
    if m < 60:
        return f"{m}m {s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m"


def form_layout(parent: QWidget | None = None) -> QFormLayout:
    """A form whose fields start at the same place as in every other form."""
    form = _Form(parent) if parent is not None else _Form()
    form.setContentsMargins(0, 0, 0, 0)
    return form


class _Form(QFormLayout):
    def addRow(self, *args: Any) -> None:
        super().addRow(*args)
        item = self.itemAt(self.rowCount() - 1, QFormLayout.ItemRole.LabelRole)
        label = item.widget() if item is not None else None
        if label is not None:
            label.setMinimumWidth(140)


def left_headers(table: QTableWidget) -> None:
    """Put the column titles above the start of the values."""
    header = table.horizontalHeader()
    assert header is not None
    header.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)


def elide(text: str, n: int) -> str:
    text = str(text)
    return text if len(text) <= n else text[: n - 1] + "…"


def facts(rows: list[tuple[str, QLabel]]) -> QWidget:
    """Names on the left and values on the right."""
    box = QWidget()
    grid = QGridLayout(box)
    grid.setContentsMargins(0, 0, 0, 0)
    grid.setHorizontalSpacing(16)
    grid.setVerticalSpacing(8)
    grid.setColumnMinimumWidth(0, 200)
    grid.setColumnStretch(1, 1)
    for row, (name, value) in enumerate(rows):
        label = muted(name, wrap=False)
        grid.addWidget(label, row, 0, Qt.AlignmentFlag.AlignTop)
        value.setWordWrap(True)
        value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        value.setAccessibleName(name)
        grid.addWidget(value, row, 1)
    return box
