"""The computer and the models: memory, processor, tokens, and what is loaded."""

from __future__ import annotations

import os
from typing import Any

from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QFrame, QLabel, QScrollArea, QVBoxLayout, QWidget

from .widgets import TaskRunner, facts, fmt_duration, muted, section_title

_COMPUTER = ("Memory of the application", "Most memory it used", "Free memory of the computer", "Processor", "Events")
_LANGUAGE = ("Model", "Tokens read", "Tokens written", "Requests", "Memory of the model in use")
_MODELS = ("SAM 3.1", "Policy", "Voice")


def size(megabytes: float) -> str:
    return f"{megabytes / 1024:.1f} GB" if megabytes >= 1024 else f"{megabytes:.0f} MB"


def model_state(status: dict[str, Any]) -> str:
    """Loaded, ready or why not."""
    if status.get("loaded"):
        return "Loaded"
    if status.get("available"):
        return "Ready, not loaded"
    return f"Not available. {status.get('reason') or ''}".strip()


class SystemView(QWidget):
    def __init__(self, app: Any, runner: TaskRunner, parent: QWidget | None = None):
        super().__init__(parent)
        self.app, self.runner = app, runner
        self._reading = False
        self.values = {name: QLabel("Not read yet") for name in (*_COMPUTER, *_LANGUAGE, *_MODELS)}
        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 16, 16, 12)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        outer.addWidget(scroll)
        content = QWidget()
        content.setMaximumWidth(860)
        scroll.setWidget(content)
        column = QVBoxLayout(content)
        column.setContentsMargins(0, 0, 12, 0)
        column.setSpacing(12)
        for title, names in (("Computer", _COMPUTER), ("Language model", _LANGUAGE), ("Other models", _MODELS)):
            column.addWidget(section_title(title))
            column.addWidget(facts([(name, self.values[name]) for name in names]))
            column.addSpacing(16)
        self.note = muted("")
        column.addWidget(self.note)
        column.addStretch(1)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(2000)

    def _tick(self) -> None:
        if self.isVisible():
            self.refresh()

    def refresh(self) -> None:
        """Read in the background: asking a server for its state can take seconds."""
        if self._reading:
            return
        self._reading = True
        app = self.app

        def read() -> dict[str, Any]:
            return {
                "computer": app.monitor.snapshot(),
                "stored": app.event_store.count(),
                "llm": app.llm.status(),
                "sam": app.perception.status(),
                "policy": app.vla.status(),
                "voice": app.voice.status(),
            }

        def failed(message: str) -> None:
            self._reading = False
            self.note.setText(f"These values are not current. {message}")

        self.runner.submit(read, self._show, failed)

    def _show(self, state: dict[str, Any]) -> None:
        self._reading = False
        self.note.setText("")
        app = self.app
        computer, llm, sam, policy = state["computer"], state["llm"], state["sam"], state["policy"]
        provider, tokens = llm.get("provider") or {}, llm.get("tokens") or {}
        counted = bool(tokens.get("available"))
        use, window = llm.get("context_utilization"), int(llm.get("context_window") or 0)
        if use is None:
            in_use = "Unknown. Enter the memory of the model in Settings." if not window else "Nothing sent yet"
        else:
            source = "" if llm.get("context_used_reported") is not None else ", estimated"
            in_use = f"{use * 100:.0f} % of {window} tokens{source}"
        shown = {
            "Memory of the application": size(computer.process_rss_mb),
            "Most memory it used": size(self.app.monitor.peak_rss_mb),
            "Free memory of the computer": f"{size(computer.system_available_mb)} of {size(computer.system_total_mb)}",
            "Processor": f"{computer.process_cpu_percent / (os.cpu_count() or 1):.0f} % by the application, "
            f"{computer.system_cpu_percent:.0f} % of the computer in all",
            "Events": f"{state['stored']} in the log",
            "Model": f"{provider.get('model')} ({provider.get('name')})"
            if llm.get("connected")
            else str(provider.get("reason") or "None"),
            "Tokens read": str(tokens.get("input")) if counted else "The service did not report any",
            "Tokens written": str(tokens.get("output")) if counted else "The service did not report any",
            "Requests": f"{llm.get('calls', 0)}, {llm.get('failures', 0)} of them failed, "
            f"in {fmt_duration(llm.get('session_duration_s', 0.0))}",
            "Memory of the model in use": in_use,
            "SAM 3.1": model_state(sam)
            if sam.get("is_sam31") or not sam.get("available")
            else f"Replaced by {sam.get('provider')}, which is only for tests",
            "Policy": "Off" if policy.get("backend") == "none" else model_state(policy),
            "Voice": "Off"
            if not app.config.voice.enabled
            else "Ready"
            if state["voice"].get("available")
            else f"Not available. {state['voice'].get('reason') or ''}",
        }
        for name, text in shown.items():
            self.values[name].setText(text)
