"""Main application window: operating workspace with an embedded Source Setup panel.

The workspace is **always visible** — there is no blocking/modal setup gate.
Source/robot/camera provisioning lives in a non-blocking collapsible panel
(:class:`SourceSetupView`) docked alongside the workspace, so users can keep
watching the live viewport while switching between Simulation and Connected
Robot (USB, 1 or 2 arms), mapping camera names/IDs and saving.  The sidebar
navigation and analysis views (Agent, Live Sim, Environment, Usage,
Configuration, Data, Testing) all operate on the same
:class:`~zion_agent.app.HarnessApp` and its single simulation instance.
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

from ..version_info import STAGE, VERSION
from .agent_view import AgentView
from .config_view import ConfigView
from .data_view import DataView
from .environment_view import EnvironmentView
from .live_view import LiveSimView
from .source_setup import SourceSetupView
from .testing_view import TestingView
from .usage_view import UsageView
from .widgets import TaskRunner, elide, pill, set_pill

NOTICE_SECONDS = 6.0  # how long the result of an action stays in the status bar
_PAGES = ["Agent", "Live Sim", "Environment", "Usage", "Configuration", "Data", "Testing"]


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
        self.setWindowTitle(f"Zion Agent — Agentic Robotics Harness  v{VERSION}  ({STAGE})")
        self.resize(int(app.config.ui.window_width), int(app.config.ui.window_height))
        self.setMinimumSize(1180, 760)

        # Root splitter: always-visible workspace on the left, non-blocking
        # Setup panel on the right (collapsible, never replaces the workspace).
        self.root_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.root_splitter.setObjectName("mainSplitter")
        self.root_splitter.setChildrenCollapsible(False)
        self.setCentralWidget(self.root_splitter)

        # Legacy shell now contains ONLY the workspace (never the setup page),
        # so shell.currentWidget() is always the operating workspace.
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
        self.sidebar.setFixedWidth(168)
        self.sidebar.setCurrentRow(0)
        self.sidebar.currentRowChanged.connect(self._on_page_changed)
        body.addWidget(self.sidebar)
        self.stack = QStackedWidget()
        body.addWidget(self.stack, 1)
        self.shell.addWidget(self.workspace)
        self.root_splitter.addWidget(self.shell)

        # Embedded non-blocking setup panel alongside the workspace.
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

        self.agent_view = AgentView(app, self.runner)
        self.live_view = LiveSimView(app, self.runner)
        self.environment_view = EnvironmentView(app, self.runner)
        self.usage_view = UsageView(app)
        self.config_view = ConfigView(app, self.runner)
        self.data_view = DataView(app, self.runner)
        self.testing_view = TestingView(app, self.runner)
        self.views = {
            "Agent": self.agent_view,
            "Live Sim": self.live_view,
            "Environment": self.environment_view,
            "Usage": self.usage_view,
            "Configuration": self.config_view,
            "Data": self.data_view,
            "Testing": self.testing_view,
        }
        for name in _PAGES:
            self.stack.addWidget(self.views[name])

        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage(self._status_text())

        self._populate_robots()
        self._sync_mode_combo()
        self._refresh_memory_label()
        self._refresh_connection_pill()
        # The panel is open by default so setup is immediately discoverable;
        # the workspace remains live and interactive alongside it.
        self.set_setup_panel_open(True)

        self._mem_timer = QTimer(self)
        self._mem_timer.timeout.connect(self._refresh_memory_label)
        self._mem_timer.start(1000)
        self._usage_timer = QTimer(self)
        self._usage_timer.timeout.connect(self._periodic_refresh)
        self._usage_timer.start(2500)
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
            self.setup_btn.setText("Source setup")
            self.setup_btn.setToolTip(
                ("Hide" if open_panel else "Show")
                + " the non-blocking Source Setup panel (Simulation or Connected Robot USB). "
                "The workspace stays visible and live either way."
            )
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
            self.live_view.refresh_all()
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
        self.live_view.refresh_all()
        warnings = result.get("warnings") or []
        if warnings:
            msg = f"Setup saved ({result.get('source')}) with {len(warnings)} notice(s)"
            self._show_notice(msg)
            self.statusBar().setToolTip("; ".join(str(w) for w in warnings))
        else:
            self.statusBar().setToolTip("")
            self._show_notice(f"Setup saved ({result.get('source')}) · " + self._status_text())

    # ------------------------------------------------------------------ #
    # Top bar
    # ------------------------------------------------------------------ #

    def _build_topbar(self) -> QWidget:
        bar = QFrame()
        bar.setObjectName("topbar")
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(14, 8, 14, 8)
        lay.setSpacing(8)
        title = QLabel("◈ Zion Agent")
        title.setObjectName("appTitle")
        lay.addWidget(title)
        self.objective_pill = pill("No objective set")
        self.objective_pill.setMaximumWidth(260)
        lay.addWidget(self.objective_pill)
        lay.addStretch(1)
        self.connection_pill = pill("Source: starting…")
        self.connection_pill.setMaximumWidth(280)
        lay.addWidget(self.connection_pill)
        self.setup_btn = QPushButton("Source setup")
        self.setup_btn.setCheckable(True)
        self.setup_btn.setChecked(True)
        self.setup_btn.setToolTip(
            "Toggle the non-blocking Source Setup panel (Simulation or Connected Robot USB). "
            "The workspace stays visible and live."
        )
        self.setup_btn.clicked.connect(self.toggle_setup_panel)
        lay.addWidget(self.setup_btn)
        lay.addWidget(QLabel("Mode"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["lightweight", "normal", "remote"])
        self.mode_combo.setToolTip("Operating mode: presets for camera resolution/FPS/queues and default AI backends.")
        self.mode_combo.activated.connect(self._on_mode_selected)
        lay.addWidget(self.mode_combo)
        self.memory_label = pill("RAM –")
        self.memory_label.setToolTip("Process RSS / peak and system memory; full details in the Usage view.")
        lay.addWidget(self.memory_label)
        self.recording_pill = pill("not recording")
        lay.addWidget(self.recording_pill)
        return bar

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
            count = len(arms)
            online = sum(1 for a in arms if a.get("connected"))
            if kind.startswith("multi_"):
                base_kind = kind[len("multi_") :]
                if base_kind == "hardware":
                    if connected:
                        label = f"Connected Robot (USB) · {count} robots"
                    else:
                        label = f"Connected Robot (USB) · {online}/{count} online"
                else:
                    label = f"{count} robots · {online}/{count} online"
                kind_css = "okPill" if connected else ("warnPill" if online else "dangerPill")
            elif kind == "simulation":
                label = f"Simulation · {snap.get('scene_label') or snap.get('scene') or 'scene'}"
                kind_css = "okPill" if connected else "warnPill"
            elif kind == "hardware":
                label = "Connected Robot (USB)" + ("" if connected else " · offline")
                kind_css = "okPill" if connected else "dangerPill"
            else:
                label = f"Source: {snap.get('robot_id') or 'none'}"
                kind_css = "warnPill" if not connected else "pill"
            set_pill(self.connection_pill, elide(label, 38), kind_css)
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
            self.memory_label.setText(f"RAM {snap.process_rss_mb:.0f} MB")
            self.memory_label.setToolTip(
                f"Process RSS {snap.process_rss_mb:.1f} MiB, peak {self.app.monitor.peak_rss_mb:.1f} MiB, "
                f"baseline {self.app.monitor.baseline_rss_mb:.1f} MiB\n"
                f"System RAM: {snap.system_available_mb:.0f} MiB available of {snap.system_total_mb:.0f} MiB "
                f"({snap.system_used_percent:.1f}% used)\n"
                f"CPU: process {snap.process_cpu_percent:.1f}% · system {snap.system_cpu_percent:.1f}%"
            )
            if self.app.recorder.is_recording:
                set_pill(self.recording_pill, f"● REC {self.app.recorder.active_episode_id}", "dangerPill")
            else:
                set_pill(self.recording_pill, "not recording", "pill")
        except Exception:  # pragma: no cover
            pass

    def _status_text(self) -> str:
        robot = self.app.robot
        arms = self.app.list_arms() if hasattr(self.app, "list_arms") else []
        if len(arms) > 1:
            rname = f"{len(arms)}-robot system " + ", ".join(
                f"{a.get('arm_id')}:{'connected' if a.get('connected') else 'offline'}" for a in arms
            )
        else:
            rname = (
                f"{robot.name} ({'connected' if robot.is_connected else 'disconnected'})"
                if robot is not None
                else "no robot"
            )
        return (
            f"Session {self.app.session_id} · {rname} · mode {self.app.config.mode} · "
            f"events {self.app.events.published_count} · no LLM required (Stage 1)"
        )

    # ------------------------------------------------------------------ #
    # Actions
    # ------------------------------------------------------------------ #

    def _on_page_changed(self, row: int) -> None:
        if row < 0:
            return
        name = _PAGES[row]
        self.stack.setCurrentIndex(row)
        view = self.views[name]
        if name == "Agent":
            view.refresh()
        elif name == "Live Sim":
            view.refresh_all()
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
        self.statusBar().showMessage(f"Connecting {robot_id} …")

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
            self.live_view.refresh_all()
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
        self.statusBar().showMessage(f"Switching operating mode to {mode} …")

        def done(res: dict[str, Any]) -> None:
            from ..config import save_config

            try:
                save_config(self.app.config)
            except Exception:  # pragma: no cover
                pass
            self._sync_mode_combo()
            self.environment_view.refresh_all()
            self.config_view.load_from_config()
            self._show_notice(self._status_text() + f" · preset: {self.app.config.preset.description[:80]}")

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
            self.live_view.on_event(event)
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
                self.live_view.refresh_cameras()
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
        obj = self.app.todo_manager.get_objective()

        self.objective_pill.setText(elide(f"◎ {obj}", 36) if obj else "No objective set")
        self.objective_pill.setToolTip(obj or "Set an objective in the Agent view")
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
            self.live_view._feed_timer.stop()
            self.live_view._details_timer.stop()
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
