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
from PyQt6.QtGui import QFont, QImage, QPixmap
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QVBoxLayout,
    QWidget,
)

from ..events import json_dumps
from . import theme


class _Relay(QObject):
    """Internal signal relay; emitted from worker threads, received on the UI thread."""

    finished = pyqtSignal(object)
    failed = pyqtSignal(str)


class TaskRunner(QObject):
    """Runs callables on daemon worker threads and invokes callbacks on the UI thread."""

    _done = pyqtSignal(int, object)
    _error = pyqtSignal(int, str)

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self._next = 0
        self._callbacks: dict[int, tuple[Callable[[Any], None] | None, Callable[[str], None] | None]] = {}
        self._relays: dict[int, _Relay] = {}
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
            relay = _Relay()
            self._relays[tid] = relay
        relay.finished.connect(lambda res, t=tid: self._done.emit(t, res))
        relay.failed.connect(lambda msg, t=tid: self._error.emit(t, msg))

        def _run() -> None:
            try:
                result = fn()
            except Exception as exc:  # deliver error text to the UI
                tb = f"{type(exc).__name__}: {exc}"
                relay.failed.emit(tb)
            else:
                relay.finished.emit(result)

        threading.Thread(target=_run, name=f"ui-task-{tid}", daemon=True).start()
        return tid

    def _on_done(self, tid: int, result: Any) -> None:
        with self._lock:
            cb = self._callbacks.pop(tid, (None, None))
            self._relays.pop(tid, None)
        if cb[0] is not None:
            try:
                cb[0](result)
            except Exception:  # pragma: no cover - UI callback bug should not crash the app
                import logging

                logging.getLogger(__name__).exception("UI task callback failed")

    def _on_error(self, tid: int, message: str) -> None:
        with self._lock:
            cb = self._callbacks.pop(tid, (None, None))
            self._relays.pop(tid, None)
        if cb[1] is not None:
            try:
                cb[1](message)
            except Exception:  # pragma: no cover
                import logging

                logging.getLogger(__name__).exception("UI error callback failed")


def card(parent: QWidget | None = None) -> tuple[QFrame, QVBoxLayout]:
    """Create a styled card frame with a vertical layout."""
    frame = QFrame(parent)
    frame.setObjectName("card")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(12, 10, 12, 10)
    layout.setSpacing(6)
    return frame, layout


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


def frame_to_pixmap(rgb: Any, max_width: int | None = None) -> QPixmap:
    """Convert an RGB uint8 numpy array to QPixmap (copies; caller can release the array)."""
    import numpy as np

    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w, ch = arr.shape
    image = QImage(arr.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
    pix = QPixmap.fromImage(image)
    if max_width and pix.width() > max_width:
        pix = pix.scaledToWidth(max_width, Qt.TransformationMode.SmoothTransformation)
    return pix


def event_color(kind: str) -> str:
    """Colour hint for an event kind in the execution trace."""
    if (
        kind in ("tool.result",)
        or kind.endswith(".error")
        or "failed" in kind
        or kind in ("vla.failed", "vla.timed_out", "robot.emergency_stop")
    ):
        return theme.DANGER
    if kind in ("tool.call", "agent.llm_response", "python.executed"):
        return theme.ACCENT
    if kind.startswith("vla."):
        return theme.WARN
    if kind.startswith("todo."):
        return theme.OK
    return theme.MUTED


def format_event_line(event: Any) -> str:
    """One-line human readable representation of an event for the trace view."""
    d = event.data if hasattr(event, "data") else event.get("data") or {}
    kind = event.kind if hasattr(event, "kind") else event.get("kind", "")
    ts = event.ts if hasattr(event, "ts") else event.get("ts")
    text = ""
    if kind == "tool.call":
        text = f"{d.get('tool')}({json.dumps(d.get('arguments', {}), default=str)[:220]})  [{d.get('origin', '')}]"
    elif kind == "tool.result":
        if d.get("ok"):
            text = f"{d.get('tool')} ok ({d.get('duration_ms', 0):.0f} ms)"
        else:
            err = d.get("error") or {}
            text = f"{d.get('tool')} FAILED [{err.get('code')}]: {err.get('message')}"
    elif kind == "python.executed":
        text = (
            f"python {'ok' if d.get('ok') else 'FAILED'} ({d.get('duration_ms', 0):.0f} ms) tools={d.get('tool_calls')}"
        )
    elif kind.startswith("robot."):
        text = json.dumps(
            {k: v for k, v in d.items() if k in ("tool", "ok", "reached", "message", "error", "targets", "warning")},
            default=str,
        )[:260]
    elif kind.startswith("perception."):
        text = json.dumps(
            {
                k: v
                for k, v in d.items()
                if k in ("prompts", "provider", "model_id", "instance_count", "latency_ms", "error", "reason")
            },
            default=str,
        )[:260]
    elif kind.startswith("vla."):
        text = json.dumps(
            {
                k: v
                for k, v in d.items()
                if k in ("execution_id", "task", "state", "needs_verification", "message", "error", "backend")
            },
            default=str,
        )[:260]
    elif kind.startswith("todo."):
        task = d.get("task") if isinstance(d.get("task"), dict) else {}
        text = f"{d.get('action', '')} {task.get('id', '')} {task.get('title', d.get('objective', ''))}".strip()
    else:
        text = json.dumps(d, default=str)[:240]
    return f"{fmt_ts(ts)}  {kind:<26} {text}"


def elide(text: str, n: int) -> str:
    text = str(text)
    return text if len(text) <= n else text[: n - 1] + "…"


def label_row(text: str, parent: QWidget | None = None) -> tuple[QWidget, QLabel, QHBoxLayout]:
    """Horizontal 'name: value' row returning (widget, value_label, layout)."""
    w = QWidget(parent)
    lay = QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    name = QLabel(text, w)
    name.setObjectName("muted")
    name.setMinimumWidth(150)
    value = QLabel("-", w)
    value.setObjectName("mono")
    value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    value.setWordWrap(True)
    lay.addWidget(name)
    lay.addWidget(value, 1)
    return w, value, lay


def copyable_text(text: str) -> str:
    return json_dumps({"text": text})
