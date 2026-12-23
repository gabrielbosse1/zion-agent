"""Main window: the state of the robots and the emergency stop on top, one screen below.

Every screen works on the same :class:`~zion_agent.app.HarnessApp`. Source setup opens beside the
screen, so the robot stays in view while it is set up.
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
    QMessageBox,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from ..version_info import VERSION
from . import theme
from .agent_view import AgentView
from .config_view import ConfigView
from .data_view import DataView
from .environment_view import EnvironmentView
from .icons import icon
from .operate_view import OperateView
from .source_setup import SourceSetupView
from .testing_view import TestingView
from .usage_view import UsageView
from .widgets import TaskRunner, elide, muted, pill, set_pill

NOTICE_SECONDS = 6.0  # how long the result of an action stays in the status bar
_PAGES = ["Operate", "Agent", "Environment", "Data", "Testing", "Usage", "Configuration"]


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
        self._robot_switch_in_progress = False
        self._setting_robot_combo = False
        self._pending_events = 0
        self._notice_until = 0.0
        self.setWindowTitle("Zion Agent")
        self.resize(int(app.config.ui.window_width), int(app.config.ui.window_height))
        self.setMinimumSize(1180, 760)

        self.root_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.root_splitter.setObjectName("mainSplitter")
        self.root_splitter.setChildrenCollapsible(False)
        self.setCentralWidget(self.root_splitter)

        self.shell = QStackedWidget()
        self.shell.setObjectName("root")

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
        self.shell.addWidget(self.workspace)
        self.root_splitter.addWidget(self.shell)

        self.setup_panel = QFrame()
        self.setup_panel.setObjectName("setupPanel")
        spl = QVBoxLayout(self.setup_panel)
        spl.setContentsMargins(0, 0, 0, 0)
        spl.setSpacing(0)
        self.setup_view = SourceSetupView(app, self.runner, self.setup_panel)
        self.setup_view.setupApplied.connect(self._on_setup_applied)
        self.setup_view.backRequested.connect(self.collapse_setup)
        spl.addWidget(self.setup_view)
        self.root_splitter.addWidget(self.setup_panel)
        self.root_splitter.setStretchFactor(0, 1)
        self.root_splitter.setStretchFactor(1, 0)
        self.root_splitter.setSizes([900, 580])
        self._setup_open = True

        # Compatibility programmatic selector (not shown in the operating UI).
        # The visible source choice lives exclusively in SourceSetupView; this
        # object preserves the unified registry list for API/legacy callers.
        self.robot_combo = QComboBox(self)
        self.robot_combo.setVisible(False)
        self.robot_combo.activated.connect(self._on_robot_combo_activated)

        self.operate_view = OperateView(app, self.runner)
        self.operate_view.notice.connect(self._show_notice)
        self.operate_view.settingsRequested.connect(lambda: self.select_page("Configuration"))
        self.agent_view = AgentView(app, self.runner)
        self.environment_view = EnvironmentView(app, self.runner)
        self.usage_view = UsageView(app)
        self.config_view = ConfigView(app, self.runner)
        self.data_view = DataView(app, self.runner)
        self.testing_view = TestingView(app, self.runner)
        self.views = {
            "Operate": self.operate_view,
            "Agent": self.agent_view,
            "Environment": self.environment_view,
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

        self._populate_robots()
        self._sync_mode_combo()
        self._refresh_memory_label()
        self._refresh_connection_pill()
        self.set_setup_panel_open(start_in_setup)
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

    # ------------------------------------------------------------------ #
    # Source setup / workspace switching
    # ------------------------------------------------------------------ #

    def set_setup_panel_open(self, open_panel: bool) -> None:
        """Show/hide the embedded Setup panel without hiding the workspace."""
        open_panel = bool(open_panel)
        self._setup_open = open_panel
        self.setup_panel.setVisible(open_panel)
        if open_panel:
            self.root_splitter.setSizes([max(700, self.width() - 580), 580])
        if hasattr(self, "setup_btn"):
            self.setup_btn.blockSignals(True)
            self.setup_btn.setChecked(open_panel)
            self.setup_btn.blockSignals(False)

    def toggle_setup_panel(self) -> None:
        """Toggle the embedded Source Setup panel (never blocks the workspace)."""
        if not self._setup_open:
            self.show_setup(can_go_back=True)
        else:
            self.collapse_setup()

    def collapse_setup(self) -> None:
        """Collapse the setup panel; the workspace stays visible and active."""
        self.set_setup_panel_open(False)
        self._refresh_connection_pill()
        try:
            self.environment_view.refresh_cameras()
            self.environment_view.refresh_robot()
            self.config_view.refresh_cameras_form()
            self.operate_view.refresh()
        except Exception:  # pragma: no cover - UI refresh best effort
            pass

    def show_setup(self, *, can_go_back: bool | None = None) -> None:
        """Open/expand the embedded Source Setup panel alongside the workspace."""
        self.setup_view.load_from_config()
        self.setup_view.set_can_go_back(True if can_go_back is None else bool(can_go_back))
        self.set_setup_panel_open(True)

    def show_workspace(self) -> None:
        """Compatibility alias: ensure the workspace is active (collapse panel)."""
        self.collapse_setup()

    def _on_setup_applied(self, result: dict[str, Any]) -> None:
        self._populate_robots()
        self._sync_mode_combo()
        self.environment_view.refresh_all()
        self.config_view.refresh_cameras_form()
        self.config_view.refresh_status()
        self.agent_view.refresh()
        self.operate_view.refresh()
        warnings = result.get("warnings") or []
        if warnings:
            self._show_notice("Setup saved. " + " ".join(str(w) for w in warnings))
            self.statusBar().setToolTip("; ".join(str(w) for w in warnings))
        else:
            self.statusBar().setToolTip("")
            self._show_notice("Setup saved")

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
        self.setup_btn = QPushButton("Source setup")
        self.setup_btn.setCheckable(True)
        self.setup_btn.setToolTip("Choose a simulation, robots and cameras")
        self.setup_btn.clicked.connect(self.toggle_setup_panel)
        lay.addWidget(self.setup_btn)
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

    def _populate_robots(self) -> None:
        self._setting_robot_combo = True
        self.robot_combo.clear()
        robots = self.app.list_robots()
        current = getattr(self.app.robot, "robot_id", None) or self.app.config.robot
        selected = 0
        for i, r in enumerate(robots):
            label = r["label"]
            if not r["available"]:
                label += "  (unavailable)"
            self.robot_combo.addItem(label, r["robot_id"])
            self.robot_combo.setItemData(i, r.get("reason") or r.get("description", ""), Qt.ItemDataRole.ToolTipRole)
            if r["robot_id"] == current:
                selected = i
        if self.robot_combo.count():
            self.robot_combo.setCurrentIndex(selected)
        self._setting_robot_combo = False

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
        if name in ("Operate", "Agent"):
            view.refresh()
        elif name == "Environment":
            view.refresh_all()
        elif name == "Configuration":
            view.load_from_config()
        elif name == "Data":
            view.refresh()
        elif name == "Testing":
            view.refresh()

    def select_page(self, name: str) -> None:
        if name in _PAGES:
            self.sidebar.setCurrentRow(_PAGES.index(name))

    def _on_robot_combo_activated(self, index: int) -> None:
        if self._setting_robot_combo or self._robot_switch_in_progress:
            return
        robot_id = self.robot_combo.itemData(index)
        if not robot_id:
            return
        self._robot_switch_in_progress = True
        self.robot_combo.setEnabled(False)
        self.statusBar().showMessage(f"Connecting {robot_id}")

        def done(result: dict[str, Any]) -> None:
            self._robot_switch_in_progress = False
            self.robot_combo.setEnabled(True)
            self._populate_robots()
            self._sync_mode_combo()
            self._refresh_connection_pill()
            self.statusBar().showMessage(self._status_text())
            self.environment_view.refresh_all()
            self.config_view.refresh_cameras_form()
            self.config_view.refresh_status()
            self.agent_view.refresh()
            self.operate_view.refresh()
            if not result.get("ok"):
                err = result.get("error") or "unknown error"
                self._show_notice(f"Robot {robot_id} could not be connected: {err}")
                QMessageBox.warning(
                    self,
                    "Robot selection",
                    f"Could not connect to {robot_id}:\n\n{err}\n\nThe harness stays usable; other tools and views still work. "
                    "See Source setup / Configuration for hardware/camera settings.",
                )

        self.runner.submit(
            lambda: self.app.select_robot(robot_id),
            done,
            lambda msg: (
                setattr(self, "_robot_switch_in_progress", False),
                self.robot_combo.setEnabled(True),
                self._show_notice(f"Robot switch error: {msg}"),
            ),
        )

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
            self.environment_view.refresh_all()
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
                self.environment_view.refresh_wam_status()
            except Exception:  # pragma: no cover
                pass
        elif kind in ("perception.provider_changed", "perception.result", "perception.error"):
            try:
                self.environment_view.refresh_perception_status()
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
            self._populate_robots()
            self._refresh_connection_pill()
            try:
                self.environment_view.refresh_cameras()
            except Exception:  # pragma: no cover
                pass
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
        if self.stack.currentIndex() == _PAGES.index("Data"):
            pass  # the Data view is refreshed manually / on recording events to avoid resetting selections
        # Keep the environment robot status in sync with connection changes.
        if self.stack.currentIndex() == _PAGES.index("Environment"):
            self.environment_view.refresh_perception_status()
            self.environment_view.refresh_wam_status()

    # ------------------------------------------------------------------ #
    # Shutdown
    # ------------------------------------------------------------------ #

    def closeEvent(self, event: QCloseEvent) -> None:
        try:
            self._mem_timer.stop()
            self._usage_timer.stop()
            self.environment_view._preview_timer.stop()
            self.environment_view._state_timer.stop()
            self.environment_view._vla_timer.stop()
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
