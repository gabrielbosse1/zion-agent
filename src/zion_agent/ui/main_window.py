"""Main window: the state of the robots and the emergency stop on top, one screen below.

Every screen works on the same :class:`~zion_agent.app.HarnessApp`.
"""

from __future__ import annotations

import time
from typing import Any

from PyQt6.QtCore import QObject, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QCloseEvent
from PyQt6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QPushButton,
    QStackedWidget,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from ..version_info import VERSION
from . import theme
from .agent_view import AgentView
from .benchmarks_view import BenchmarksView
from .cameras_view import CamerasView
from .config_view import ConfigView
from .data_view import DataView
from .datasets_view import DatasetsView
from .icons import icon
from .operate_view import OperateView
from .policies_view import PoliciesView
from .robots_view import RobotsView
from .testing_view import TestingView
from .usage_view import UsageView
from .widgets import TaskRunner, elide, muted, pill, set_pill

NOTICE_SECONDS = 6.0  # how long the result of an action stays in the status bar
_PAGES = [
    "Operate",
    "Robots",
    "Cameras",
    "Policies",
    "Datasets",
    "Benchmarks",
    "Agent",
    "Data",
    "Testing",
    "Usage",
    "Configuration",
]


class _EventBridge(QObject):
    """Marshals harness events (possibly emitted from worker threads) onto the Qt main thread."""

    event = pyqtSignal(object)


class MainWindow(QMainWindow):
    """Top-level window wiring the harness facade (:class:`~zion_agent.app.HarnessApp`) to the views."""

    def __init__(self, app: Any, parent: QWidget | None = None, *, start_in_setup: bool = False):
        super().__init__(parent)
        self.app = app
        self.runner = TaskRunner(self)
        self._bridge = _EventBridge(self)
        self._bridge.event.connect(self._on_event, Qt.ConnectionType.QueuedConnection)
        self._unsub = app.events.subscribe(lambda ev: self._bridge.event.emit(ev))
        self._pending_events = 0
        self._notice_until = 0.0
        self.setWindowTitle("Zion Agent")
        self.resize(int(app.config.ui.window_width), int(app.config.ui.window_height))
        self.setMinimumSize(1180, 760)

        self.workspace = QWidget()
        self.workspace.setObjectName("root")
        rl = QVBoxLayout(self.workspace)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(0)
        rl.addWidget(self._build_topbar())

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        rl.addLayout(body, 1)
        self.sidebar = QListWidget()
        self.sidebar.setObjectName("sidebar")
        self.sidebar.addItems(_PAGES)
        self.sidebar.setFixedWidth(136)
        self.sidebar.setAccessibleName("Screens")
        self.sidebar.setCurrentRow(0)
        self.sidebar.currentRowChanged.connect(self._on_page_changed)
        body.addWidget(self.sidebar)
        self.stack = QStackedWidget()
        body.addWidget(self.stack, 1)
        self.setCentralWidget(self.workspace)

        self.operate_view = OperateView(app, self.runner)
        self.operate_view.notice.connect(self._show_notice)
        self.operate_view.settingsRequested.connect(lambda: self.select_page("Configuration"))
        self.agent_view = AgentView(app, self.runner)
        self.robots_view = RobotsView(app, self.runner)
        self.robots_view.notice.connect(self._show_notice)
        self.robots_view.setupApplied.connect(self._on_setup_applied)
        self.cameras_view = CamerasView(app, self.runner)
        self.cameras_view.notice.connect(self._show_notice)
        self.policies_view = PoliciesView(app, self.runner)
        self.datasets_view = DatasetsView(app, self.runner)
        self.benchmarks_view = BenchmarksView(app, self.runner)
        self.usage_view = UsageView(app)
        self.config_view = ConfigView(app, self.runner)
        self.data_view = DataView(app, self.runner)
        self.testing_view = TestingView(app, self.runner)
        self.views = {
            "Operate": self.operate_view,
            "Agent": self.agent_view,
            "Robots": self.robots_view,
            "Cameras": self.cameras_view,
            "Policies": self.policies_view,
            "Datasets": self.datasets_view,
            "Benchmarks": self.benchmarks_view,
            "Usage": self.usage_view,
            "Configuration": self.config_view,
            "Data": self.data_view,
            "Testing": self.testing_view,
        }
        for name in _PAGES:
            self.stack.addWidget(self.views[name])

        self.setStatusBar(QStatusBar())
        self._build_statusbar()
        self.statusBar().showMessage(self._status_text())

        self._sync_mode_combo()
        self._refresh_memory_label()
        self._refresh_connection_pill()
        if start_in_setup:
            self.select_page("Robots")
        self._refresh_safety()

        self._mem_timer = QTimer(self)
        self._mem_timer.timeout.connect(self._refresh_memory_label)
        self._mem_timer.start(1000)
        self._usage_timer = QTimer(self)
        self._usage_timer.timeout.connect(self._periodic_refresh)
        self._usage_timer.start(2500)
        self._safety_timer = QTimer(self)
        self._safety_timer.timeout.connect(self._refresh_safety)
        self._safety_timer.start(250)
        app.events.publish(app.make_event("ui.ready", {"version": VERSION}, "ui"))

    def _on_setup_applied(self, result: dict[str, Any]) -> None:
        """A simulation started, or the robots were saved or connected."""
        self._refresh_connection_pill()
        self.refresh_views()
        warnings = result.get("warnings") or []
        if warnings:
            self._show_notice(" ".join(str(w) for w in warnings))

    def refresh_views(self) -> None:
        """Show the robots, cameras and models in use now on every screen that lists them."""
        for view in (
            self.operate_view,
            self.robots_view,
            self.cameras_view,
            self.policies_view,
            self.datasets_view,
            self.agent_view,
        ):
            view.refresh()

    # ------------------------------------------------------------------ #
    # Top bar
    # ------------------------------------------------------------------ #

    def _build_topbar(self) -> QWidget:
        bar = QFrame()
        bar.setObjectName("topbar")
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(14, 8, 14, 8)
        lay.setSpacing(8)
        self.connection_icon = QLabel()
        lay.addWidget(self.connection_icon)
        self.connection_pill = pill("Starting")
        lay.addWidget(self.connection_pill)
        lay.addStretch(1)
        self.recording_pill = pill("")
        lay.addWidget(self.recording_pill)
        # Releasing is a second button: pressing the stop twice in a hurry must not undo it.
        self.release_button = QPushButton("Release emergency stop")
        self.release_button.setToolTip("Lets the robots move again. Check that nobody is near them first.")
        self.release_button.clicked.connect(lambda: self._safety_action("release_emergency_stop"))
        self.release_button.hide()
        lay.addWidget(self.release_button)
        self.stop_button = QPushButton("Emergency stop")
        self.stop_button.setObjectName("danger")
        self.stop_button.setMinimumHeight(34)
        self.stop_button.setShortcut("Ctrl+Shift+Space")
        self.stop_button.setToolTip(
            "Stops every robot at once (Ctrl+Shift+Space).\nThe motors lose power, so a real arm can fall."
        )
        self.stop_button.clicked.connect(self.emergency_stop)
        lay.addWidget(self.stop_button)
        return bar

    def _build_statusbar(self) -> None:
        self.memory_label = muted("", wrap=False)
        self.statusBar().addPermanentWidget(self.memory_label)
        self.mode_combo = QComboBox()
        self.mode_combo.setAccessibleName("Performance mode")
        self.mode_combo.addItems(["lightweight", "normal", "remote"])
        self.mode_combo.setToolTip("Performance mode: camera sizes and rates, and where the models run")
        self.mode_combo.activated.connect(self._on_mode_selected)
        self.statusBar().addPermanentWidget(self.mode_combo)

    # ------------------------------------------------------------------ #
    # Emergency stop
    # ------------------------------------------------------------------ #

    def emergency_stop(self) -> None:
        """Stop the robots first, then tell the agent to end."""
        self._safety_action("emergency_stop")
        self.runner.submit(self.app.stop_agent)

    def _safety_action(self, tool: str) -> None:
        what = "Emergency stop" if tool == "emergency_stop" else "Release"

        def done(result: Any) -> None:
            self._refresh_safety()
            if not result.ok:
                self._show_notice(f"{what} failed. {(result.error or {}).get('message', '')}")

        self.runner.submit(
            lambda: self.app.call_tool(tool), done, lambda msg: self._show_notice(f"{what} failed. {msg}")
        )

    def _refresh_safety(self) -> None:
        latched = self.app.estop_latched
        self.release_button.setVisible(latched)
        self.stop_button.setEnabled(self.app.robot is not None)
        if latched != getattr(self, "_shown_latched", None):
            self._shown_latched = latched
            self._refresh_connection_pill()

    def _sync_mode_combo(self) -> None:
        self.mode_combo.blockSignals(True)
        idx = self.mode_combo.findText(self.app.config.mode)
        if idx >= 0:
            self.mode_combo.setCurrentIndex(idx)
        self.mode_combo.blockSignals(False)

    def _refresh_connection_pill(self) -> None:
        try:
            snap = self.app.simulation_snapshot()
            kind = snap.get("kind", "")
            connected = bool(snap.get("connected"))
            arms = snap.get("arms") or []
            count, online = len(arms), sum(1 for a in arms if a.get("connected"))
            if self.app.estop_latched:
                label, css = "Emergency stop is on. The robots cannot move.", "dangerPill"
            elif kind == "simulation":
                label = f"Simulation: {snap.get('scene_label') or snap.get('scene')}"
                css = "okPill" if connected else "dangerPill"
            elif not count:
                label, css = "No robot", "warnPill"
            else:
                robots = "robot" if count == 1 else "robots"
                label = f"{count} {robots} connected" if online == count else f"{online} of {count} {robots} connected"
                css = "okPill" if online == count else ("warnPill" if online else "dangerPill")
            names = {"okPill": ("done", theme.OK), "warnPill": ("warning", theme.WARN)}
            shape, colour = names.get(css, ("warning", theme.DANGER))
            self.connection_icon.setPixmap(icon(shape, colour).pixmap(16, 16))
            set_pill(self.connection_pill, elide(label, 60), css)
            arm_lines = []
            for a in arms:
                extra = f" port={a.get('port')}" if a.get("port") else ""
                arm_lines.append(
                    f"  {a.get('arm_id', 'main')}: {a.get('robot_id', '')}{extra} — "
                    f"{'online' if a.get('connected') else 'offline'}"
                    + (f" ({a.get('error')})" if a.get("error") and not a.get("connected") else "")
                )
            self.connection_pill.setToolTip(
                f"Robot: {snap.get('robot_name') or snap.get('robot_id')}\n"
                f"Kind: {kind or 'none'} · connected: {connected} ({online}/{count} arms online)\n"
                f"Scene: {snap.get('scene') or '-'} · generation {snap.get('generation')}\n"
                + ("Arms:\n" + "\n".join(arm_lines) + "\n" if arm_lines else "")
                + f"Cameras: {', '.join(c.get('camera_id', '') for c in snap.get('cameras') or []) or 'none'}"
                + (f"\nError: {snap.get('error')}" if snap.get("error") else "")
            )
        except Exception:  # pragma: no cover
            pass

    def _refresh_memory_label(self) -> None:
        try:
            snap = self.app.monitor.latest()
            self.memory_label.setText(f"Memory {snap.process_rss_mb:.0f} MB")
            self.memory_label.setToolTip(
                f"Process RSS {snap.process_rss_mb:.1f} MiB, peak {self.app.monitor.peak_rss_mb:.1f} MiB, "
                f"baseline {self.app.monitor.baseline_rss_mb:.1f} MiB\n"
                f"System RAM: {snap.system_available_mb:.0f} MiB available of {snap.system_total_mb:.0f} MiB "
                f"({snap.system_used_percent:.1f}% used)\n"
                f"CPU: process {snap.process_cpu_percent:.1f}% · system {snap.system_cpu_percent:.1f}%"
            )
            if self.app.recorder.is_recording:
                set_pill(self.recording_pill, "Recording an episode", "dangerPill")
            else:
                set_pill(self.recording_pill, "", "pill")
            self.operate_view.update_recording()
        except Exception:  # pragma: no cover
            pass

    def _status_text(self) -> str:
        """What the status bar shows while there is nothing to report."""
        return self.app.robot_error

    # ------------------------------------------------------------------ #
    # Actions
    # ------------------------------------------------------------------ #

    def _on_page_changed(self, row: int) -> None:
        if row < 0:
            return
        name = _PAGES[row]
        self.stack.setCurrentIndex(row)
        view = self.views[name]
        if name == "Configuration":
            view.load_from_config()
        elif name != "Usage":
            view.refresh()

    def select_page(self, name: str) -> None:
        if name in _PAGES:
            self.sidebar.setCurrentRow(_PAGES.index(name))

    def _on_mode_selected(self, index: int) -> None:
        mode = self.mode_combo.itemText(index)
        if mode == self.app.config.mode:
            return
        self.statusBar().showMessage(f"Switching operating mode to {mode}")

        def done(res: dict[str, Any]) -> None:
            from ..config import save_config

            try:
                save_config(self.app.config)
            except Exception:  # pragma: no cover
                pass
            self._sync_mode_combo()
            self.refresh_views()
            self.config_view.load_from_config()
            self._show_notice(self.app.config.preset.description)

        self.runner.submit(
            lambda: self.app.set_mode(mode),
            done,
            lambda msg: self._show_notice(f"Mode switch failed: {msg}"),
        )

    # ------------------------------------------------------------------ #
    # Event handling (UI thread)
    # ------------------------------------------------------------------ #

    def _on_event(self, event: Any) -> None:
        self._pending_events += 1
        try:
            self.agent_view.append_event(event)
        except Exception:  # pragma: no cover
            pass
        kind = event.kind
        try:
            self.operate_view.on_event(event)
        except Exception:  # pragma: no cover
            pass
        if kind.startswith("todo.") or kind == "agent.finish":
            try:
                self.agent_view.refresh_todos()
                self.agent_view.refresh_objective()
            except Exception:  # pragma: no cover
                pass
        elif kind in (
            "vla.finished",
            "vla.failed",
            "vla.timed_out",
            "vla.cancelled",
            "vla.backend_changed",
            "vla.started",
        ):
            try:
                self.policies_view.refresh()
            except Exception:  # pragma: no cover
                pass
        elif kind in (
            "app.config_changed",
            "robot.connected",
            "robot.disconnected",
            "robot.error",
            "simulation.changed",
            "app.source_setup_saved",
        ):
            self._show_status()
            self._refresh_connection_pill()
            self.robots_view.refresh()
            self.cameras_view.refresh()
        elif kind in ("recording.started", "recording.stopped"):
            self._refresh_memory_label()
            try:
                self.data_view.refresh_episodes()
            except Exception:  # pragma: no cover
                pass
        elif kind == "todo.objective_set":
            try:
                self.agent_view.refresh_objective()
            except Exception:  # pragma: no cover
                pass
        if self._pending_events % 25 == 0:
            self._show_status()

    def _show_notice(self, text: str) -> None:
        """Show the result of an action and keep routine updates from replacing it at once."""
        self._notice_until = time.monotonic() + NOTICE_SECONDS
        self.statusBar().showMessage(text)

    def _show_status(self) -> None:
        if time.monotonic() >= self._notice_until:
            self.statusBar().showMessage(self._status_text())

    def _periodic_refresh(self) -> None:
        self._show_status()
        self._refresh_connection_pill()

    # ------------------------------------------------------------------ #
    # Shutdown
    # ------------------------------------------------------------------ #

    def closeEvent(self, event: QCloseEvent) -> None:
        self.runner.forget()
        try:
            self._mem_timer.stop()
            self._usage_timer.stop()
            self.policies_view.timer.stop()
            self.datasets_view.timer.stop()
            self.datasets_view.player.timer.stop()
            self.benchmarks_view.timer.stop()
            self.benchmarks_view.player.close_video()
            self.cameras_view.timer.stop()
            self.robots_view.control.timer.stop()
            self.robots_view.calibration.timer.stop()
            self.operate_view.close_view()
            self._safety_timer.stop()
            self.usage_view._timer.stop()
            if self._unsub is not None:
                self._unsub()
        except Exception:  # pragma: no cover
            pass
        try:
            self.app.shutdown()
        except Exception:  # pragma: no cover
            pass
        event.accept()
