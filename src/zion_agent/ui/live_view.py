"""Live simulation visualizer: external observer camera, robot POV and interaction visibility.

This view is the human-facing window into the running MuJoCo scene.  It shows:

* **External observer POV** – an orbit/pan/zoom free camera rendered from the
  real physics state by :meth:`MuJoCoEngine.render_observer` on the engine's
  dedicated render thread.  It is for the operator and post-attempt debugging
  only and is never attached to model-facing observations.
* **Robot POV** – the actual camera feeds/observations supplied to the model
  (live RGB, live depth preview, the latest model observation image, or the
  latest SAM 3.1 overlay), labelled explicitly with its source.
* **Live interaction visibility** – current objective, latest model-facing
  messages, tool calls with exact arguments and responses, generated
  Code-as-Policy source, SAM perception requests/results, robot state,
  errors and timestamps.

All rendering/capture runs on worker threads through :class:`TaskRunner`; only
pixmap conversion and widget updates happen on the Qt main thread.
"""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
from PyQt6.QtCore import QPoint, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QIcon, QImage, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..perception.overlay import depth_to_preview
from . import theme
from .widgets import (
    TaskRunner,
    card,
    code_view,
    fmt_ts,
    json_pretty,
    muted,
    pill,
    section_title,
    set_pill,
)

# Default external observer framing (overhead-ish 3/4 view of the workspace).
_DEFAULT_CAM = {
    "lookat": [0.28, 0.0, 0.16],
    "distance": 1.15,
    "azimuth": 130.0,
    "elevation": -35.0,
}

_PRESETS = {
    "Overview": {"lookat": [0.28, 0.0, 0.16], "distance": 1.15, "azimuth": 130.0, "elevation": -35.0},
    "Front": {"lookat": [0.36, 0.0, 0.16], "distance": 0.72, "azimuth": 180.0, "elevation": -12.0},
    "Top": {"lookat": [0.34, 0.0, 0.15], "distance": 0.78, "azimuth": 90.0, "elevation": -88.0},
    "Wide": {"lookat": [0.28, 0.0, 0.16], "distance": 1.15, "azimuth": 130.0, "elevation": -35.0},
}


class ObserverCanvas(QWidget):
    """Interactive MuJoCo free-camera viewport (drag orbit, right-drag pan, wheel zoom)."""

    cameraChanged = pyqtSignal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._image: QImage | None = None
        self.cam: dict[str, Any] = {k: (list(v) if isinstance(v, list) else v) for k, v in _DEFAULT_CAM.items()}
        self._drag_btn: Qt.MouseButton | None = None
        self._last_pos = QPoint()
        self._caption = "EXTERNAL OBSERVER — operator/debug only (never sent to the model)"
        self._status_text = ""
        self._placeholder = "Waiting for MuJoCo observer render…\n(drag = orbit, right-drag = pan, wheel = zoom)"
        self.setMinimumSize(520, 360)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setStyleSheet(f"background:#05070a; border:1px solid {theme.BORDER}; border-radius:8px;")

    # -- camera API ------------------------------------------------------ #
    def set_camera(self, **kwargs: Any) -> None:
        for k, v in kwargs.items():
            if k == "lookat":
                self.cam["lookat"] = [float(x) for x in v]
            elif k in self.cam:
                self.cam[k] = float(v)
        self.cameraChanged.emit()
        self.update()

    def reset_view(self) -> None:
        self.set_camera(**_DEFAULT_CAM)

    def set_image(self, rgb: np.ndarray) -> None:
        arr = np.ascontiguousarray(rgb, dtype=np.uint8)
        if arr.ndim != 3 or arr.shape[2] != 3:
            return
        h, w, ch = arr.shape
        self._image = QImage(arr.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
        self.update()

    def clear(self, caption: str | None = None, placeholder: str | None = None) -> None:
        """Clear the rendered frame and return to the waiting state."""
        self._image = None
        if caption is not None:
            self._status_text = caption
        self._placeholder = placeholder or (
            "Waiting for MuJoCo observer render…\n(drag = orbit, right-drag = pan, wheel = zoom)"
        )
        self.update()

    def set_status(self, text: str) -> None:
        self._status_text = text
        self.update()

    # -- painting -------------------------------------------------------- #
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#05070a"))
        top_h, bottom_h = 28, 28
        image_area = self.rect().adjusted(1, top_h, -1, -bottom_h)
        # Dedicated caption/footer bands keep text off the image pixels.
        p.fillRect(0, 0, self.width(), top_h, QColor("#0c1117"))
        p.fillRect(0, self.height() - bottom_h, self.width(), bottom_h, QColor("#0c1117"))
        if self._image is not None and image_area.width() > 4 and image_area.height() > 4:
            img = self._image.scaled(
                image_area.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            x = image_area.x() + (image_area.width() - img.width()) // 2
            y = image_area.y() + (image_area.height() - img.height()) // 2
            p.drawImage(x, y, img)
        else:
            p.setPen(QColor(theme.MUTED))
            p.drawText(image_area, Qt.AlignmentFlag.AlignCenter, self._placeholder)
        p.setPen(QPen(QColor("#7fe3ff")))
        p.drawText(10, 19, self._caption)
        p.setPen(QPen(QColor(theme.MUTED)))
        footer = (
            f"az {self.cam['azimuth']:.0f}° · el {self.cam['elevation']:.0f}° · dist {self.cam['distance']:.2f} m · "
            f"lookat ({self.cam['lookat'][0]:.2f}, {self.cam['lookat'][1]:.2f}, {self.cam['lookat'][2]:.2f})"
            + (f"   {self._status_text}" if self._status_text else "")
        )
        p.drawText(10, self.height() - 9, footer)
        p.end()

    # -- interaction ----------------------------------------------------- #
    def _pan(self, dx: float, dy: float) -> None:
        az = np.radians(float(self.cam["azimuth"]))
        el = np.radians(float(self.cam["elevation"]))
        # Direction from lookat toward camera in MuJoCo free-camera convention.
        dir_to_cam = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        right = np.cross(np.array([0.0, 0.0, 1.0]), dir_to_cam)
        norm = np.linalg.norm(right)
        if norm < 1e-6:
            right = np.array([1.0, 0.0, 0.0])
        else:
            right = right / norm
        up = np.cross(dir_to_cam, right)
        scale = float(self.cam["distance"]) * 0.0018
        la = np.asarray(self.cam["lookat"], dtype=float)
        la = la - right * dx * scale + up * dy * scale
        la[2] = float(np.clip(la[2], 0.0, 1.2))
        self.set_camera(lookat=la.tolist())

    def mousePressEvent(self, event) -> None:
        self._drag_btn = event.button()
        self._last_pos = event.position().toPoint()

    def mouseMoveEvent(self, event) -> None:
        if self._drag_btn is None:
            return
        pos = event.position().toPoint()
        dx = pos.x() - self._last_pos.x()
        dy = pos.y() - self._last_pos.y()
        self._last_pos = pos
        if self._drag_btn == Qt.MouseButton.RightButton or (
            self._drag_btn == Qt.MouseButton.LeftButton and event.modifiers() & Qt.KeyboardModifier.ShiftModifier
        ):
            self._pan(dx, dy)
        else:
            az = float(self.cam["azimuth"]) - dx * 0.45
            el = float(np.clip(float(self.cam["elevation"]) - dy * 0.35, -89.0, 89.0))
            self.set_camera(azimuth=az, elevation=el)

    def mouseReleaseEvent(self, event) -> None:
        self._drag_btn = None

    def wheelEvent(self, event) -> None:
        delta = event.angleDelta().y()
        if not delta:
            return
        factor = 0.9 if delta > 0 else 1.1
        dist = float(np.clip(float(self.cam["distance"]) * factor, 0.15, 3.5))
        self.set_camera(distance=dist)


class LiveSimView(QWidget):
    """Integrated live observer + robot POV + interaction visibility view."""

    def __init__(self, app: Any, runner: TaskRunner, parent: QWidget | None = None):
        super().__init__(parent)
        self.app = app
        self.runner = runner
        self._observer_in_flight = False
        self._robot_pov_in_flight = False
        self._details_in_flight = False
        self._last_reset_ts = 0.0
        self._last_tool_call_ts = 0.0
        self._last_tool_result_ts = 0.0
        self._tool_call_pending = 0
        self._last_pov_meta = ""
        self._last_details_text = ""
        self._pov_latest_path = ""
        self._pov_latest_kind = "live_rgb"
        self._pov_seq = 0
        self._last_generation = int(getattr(app, "simulation_generation", 0))
        self._last_scene = self._current_scene()
        self._build_ui()
        self.refresh_cameras()

        self._feed_timer = QTimer(self)
        self._feed_timer.timeout.connect(self._feed_tick)
        self._feed_timer.start(110)
        self._details_timer = QTimer(self)
        self._details_timer.timeout.connect(self._details_tick)
        self._details_timer.start(1500)

    # ------------------------------------------------------------------ #
    # Layout
    # ------------------------------------------------------------------ #

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        header = QHBoxLayout()
        header.setSpacing(8)
        header.addWidget(section_title("Live Simulation — Observer, Robot POV & Interaction"))
        self.sim_status_pill = pill("SIM —", "pill")
        header.addWidget(self.sim_status_pill)
        self.state_pill = pill("IDLE", "pill")
        header.addWidget(self.state_pill)
        header.addStretch(1)
        self.live_check = QCheckBox("Live visualizer")
        self.live_check.setChecked(True)
        self.live_check.setToolTip("Stop/restart the live observer + robot POV feeds. Simulation state is not changed.")
        self.live_check.toggled.connect(self._on_live_toggled)
        header.addWidget(self.live_check)
        self.contacts_check = QCheckBox("Contact glyphs")
        self.contacts_check.setChecked(False)
        self.contacts_check.setToolTip(
            "Overlay MuJoCo contact-point debug glyphs in the external observer view (off by default; "
            "the glyph can be large and obscure the scene)."
        )
        header.addWidget(self.contacts_check)
        root.addLayout(header)

        toolbar = QHBoxLayout()
        toolbar.setSpacing(8)
        self.scene_label = muted("", wrap=False)
        toolbar.addWidget(self.scene_label, 1)
        self.reset_sim_btn = QPushButton("Reset simulation")
        self.reset_sim_btn.setToolTip("Call reset_simulation through the production tool registry (simulation only).")
        self.reset_sim_btn.clicked.connect(self.reset_simulation)
        toolbar.addWidget(self.reset_sim_btn)
        self.rec_pill = pill("not recording", "pill")
        toolbar.addWidget(self.rec_pill)
        self.record_btn = QPushButton("Record attempt")
        self.record_btn.setToolTip(
            "Start a headless MP4 + diagnostic bundle for the next attempt (observer POV + robot POV + top-left HUD)."
        )
        self.record_btn.clicked.connect(self.start_attempt_recording)
        toolbar.addWidget(self.record_btn)
        self.stop_rec_btn = QPushButton("Stop recording")
        self.stop_rec_btn.setEnabled(False)
        self.stop_rec_btn.clicked.connect(self.stop_attempt_recording)
        toolbar.addWidget(self.stop_rec_btn)
        root.addLayout(toolbar)

        split = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(split, 1)

        # ---------------- Left: external observer ------------------------- #
        left_card, ll = card()
        lhead = QHBoxLayout()
        lhead.addWidget(section_title("External observer POV"))
        lhead.addStretch(1)
        self.obs_fps_label = muted("waiting…", wrap=False)
        lhead.addWidget(self.obs_fps_label)
        ll.addLayout(lhead)
        ll.addWidget(
            muted(
                "Interactive MuJoCo free camera (drag = orbit · Shift/right-drag = pan · wheel = zoom). "
                "Rendered from the same single simulation instance used by the robot/tools; never part of model context.",
                wrap=True,
            )
        )
        self.observer = ObserverCanvas()
        self.observer.setMinimumSize(440, 300)
        ll.addWidget(self.observer, 1)

        preset_row = QHBoxLayout()
        preset_row.setSpacing(6)
        for name in _PRESETS:
            b = QPushButton(name)
            b.clicked.connect(lambda _=False, n=name: self.observer.set_camera(**_PRESETS[n]))
            preset_row.addWidget(b)
        b_reset = QPushButton("Reset view")
        b_reset.clicked.connect(self.observer.reset_view)
        preset_row.addWidget(b_reset)
        self.auto_orbit_check = QCheckBox("Auto-orbit")
        preset_row.addWidget(self.auto_orbit_check)
        preset_row.addStretch(1)
        ll.addLayout(preset_row)

        from PyQt6.QtWidgets import QGridLayout

        ctl = QGridLayout()
        ctl.setHorizontalSpacing(6)
        ctl.setVerticalSpacing(4)
        self._cam_spins: dict[str, QDoubleSpinBox] = {}
        specs = [
            ("az", "azimuth", -360.0, 360.0, 5.0),
            ("el", "elevation", -89.0, 89.0, 5.0),
            ("dist", "distance", 0.15, 3.5, 0.05),
            ("x", "lookat_x", -0.5, 1.2, 0.02),
            ("y", "lookat_y", -0.8, 0.8, 0.02),
            ("z", "lookat_z", 0.0, 0.9, 0.02),
        ]
        for i, (label, key, lo, hi, step) in enumerate(specs):
            r, c = divmod(i, 3)
            ctl.addWidget(QLabel(label), r, c * 2)
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setSingleStep(step)
            sp.setDecimals(3 if key.startswith("lookat") or key == "distance" else 1)
            sp.setMinimumWidth(82)
            sp.valueChanged.connect(lambda val, k=key: self._on_cam_spin(k, val))
            self._cam_spins[key] = sp
            ctl.addWidget(sp, r, c * 2 + 1)
        ll.addLayout(ctl)
        self.observer.cameraChanged.connect(self._sync_cam_spins)
        self._sync_cam_spins()
        split.addWidget(left_card)

        # ---------------- Right: robot POV + interaction ------------------ #
        right = QSplitter(Qt.Orientation.Vertical)
        pov_card, pl = card()
        phead = QHBoxLayout()
        phead.addWidget(section_title("Robot POV (model-facing observations)"))
        phead.addStretch(1)
        self.pov_capture_label = muted("", wrap=False)
        phead.addWidget(self.pov_capture_label)
        pl.addLayout(phead)
        phead2 = QHBoxLayout()
        phead2.setSpacing(8)
        phead2.addWidget(QLabel("Camera"))
        self.pov_camera_combo = QComboBox()
        self.pov_camera_combo.setMinimumWidth(140)
        self.pov_camera_combo.currentIndexChanged.connect(self._on_pov_camera_changed)
        phead2.addWidget(self.pov_camera_combo, 1)
        phead2.addWidget(QLabel("View"))
        self.pov_view_combo = QComboBox()
        self.pov_view_combo.addItems(
            [
                "Live RGB (robot camera)",
                "Live Depth preview",
                "Latest model observation",
                "Latest SAM 3.1 overlay",
            ]
        )
        self.pov_view_combo.currentIndexChanged.connect(self._on_pov_view_changed)
        phead2.addWidget(self.pov_view_combo, 1)
        pl.addLayout(phead2)
        self.pov_label = QLabel("No robot camera feed yet")
        self.pov_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.pov_label.setMinimumSize(340, 190)
        self.pov_label.setStyleSheet(
            f"background:#07090c; border:1px solid {theme.BORDER}; border-radius:8px; color:{theme.MUTED};"
        )
        # Tabs: live/selected robot POV vs. an image gallery of current-generation
        # observations and composited SAM 3.1 overlays (no standalone B&W masks).
        self.image_tabs = QTabWidget()
        live_tab = QWidget()
        live_lay = QVBoxLayout(live_tab)
        live_lay.setContentsMargins(0, 6, 0, 0)
        live_lay.addWidget(self.pov_label, 1)
        self.image_tabs.addTab(live_tab, "Live / selected POV")
        gallery_tab = QWidget()
        gal_lay = QVBoxLayout(gallery_tab)
        gal_lay.setContentsMargins(0, 6, 0, 0)
        gal_head = QHBoxLayout()
        gal_head.addWidget(
            muted("Current simulation RGB frames & composited SAM 3.1 overlays — click to enlarge", wrap=False), 1
        )
        self.gallery_refresh_btn = QPushButton("Refresh")
        self.gallery_refresh_btn.clicked.connect(lambda *_: self._refresh_image_gallery(force=True))
        gal_head.addWidget(self.gallery_refresh_btn)
        gal_lay.addLayout(gal_head)
        self.image_list = QListWidget()
        self.image_list.setViewMode(QListWidget.ViewMode.IconMode)
        self.image_list.setFlow(QListWidget.Flow.LeftToRight)
        self.image_list.setWrapping(False)
        self.image_list.setIconSize(QSize(104, 78))
        self.image_list.setGridSize(QSize(118, 102))
        self.image_list.setFixedHeight(140)
        self.image_list.setMovement(QListWidget.Movement.Static)
        self.image_list.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.image_list.currentItemChanged.connect(self._on_gallery_item_changed)
        gal_lay.addWidget(self.image_list)
        self.image_preview = QLabel("Select an observation image above to inspect it.")
        self.image_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_preview.setMinimumSize(320, 150)
        self.image_preview.setStyleSheet(
            f"background:#07090c; border:1px solid {theme.BORDER}; border-radius:8px; color:{theme.MUTED};"
        )
        gal_lay.addWidget(self.image_preview, 1)
        self.gallery_caption = muted("", wrap=True)
        gal_lay.addWidget(self.gallery_caption)
        self.image_tabs.addTab(gallery_tab, "Images & overlays (0)")
        pl.addWidget(self.image_tabs, 1)
        self._gallery_paths: tuple[str, ...] = ()
        self._gallery_preview_path = ""
        self.pov_info = muted("", wrap=True)
        pl.addWidget(self.pov_info)
        right.addWidget(pov_card)

        inter_card, il = card()
        ihead = QHBoxLayout()
        ihead.addWidget(section_title("Model interaction, Code-as-Policy & perception trace"))
        ihead.addStretch(1)
        self.interaction_pill = pill("no live POV session", "pill")
        ihead.addWidget(self.interaction_pill)
        il.addLayout(ihead)
        self.interaction_view = code_view(min_height=150)
        il.addWidget(self.interaction_view, 1)
        right.addWidget(inter_card)
        right.setSizes([430, 300])
        split.addWidget(right)
        split.setSizes([700, 600])

    # ------------------------------------------------------------------ #
    # Camera parameter controls
    # ------------------------------------------------------------------ #

    def _sync_cam_spins(self) -> None:
        c = self.observer.cam
        vals = {
            "azimuth": c["azimuth"],
            "elevation": c["elevation"],
            "distance": c["distance"],
            "lookat_x": c["lookat"][0],
            "lookat_y": c["lookat"][1],
            "lookat_z": c["lookat"][2],
        }
        for key, sp in self._cam_spins.items():
            sp.blockSignals(True)
            sp.setValue(float(vals[key]))
            sp.blockSignals(False)

    def _on_cam_spin(self, key: str, val: float) -> None:
        if key.startswith("lookat_"):
            axis = "xyz".index(key[-1])
            la = list(self.observer.cam["lookat"])
            la[axis] = float(val)
            self.observer.set_camera(lookat=la)
        elif key == "distance":
            self.observer.set_camera(distance=float(val))
        elif key in ("azimuth", "elevation"):
            self.observer.set_camera(**{key: float(val)})

    # ------------------------------------------------------------------ #
    # Feeds
    # ------------------------------------------------------------------ #

    def refresh_cameras(self) -> None:
        current = self.pov_camera_combo.currentData()
        self.pov_camera_combo.blockSignals(True)
        self.pov_camera_combo.clear()
        try:
            cams = self.app.cameras.list_cameras()
        except Exception:
            cams = []
        for c in cams:
            rid = str(c.get("robot_id") or "")
            tag = ""
            if "arm=" in rid:
                tag = rid.split("arm=", 1)[1].split("&", 1)[0] + " · "
            label = f"{tag}{c.get('alias') or c.get('name') or c.get('camera_id')}"
            self.pov_camera_combo.addItem(label, c.get("camera_id"))
            self.pov_camera_combo.setItemData(
                self.pov_camera_combo.count() - 1,
                f"{label} · {c.get('camera_id', '')} · robot {rid or '-'}",
                Qt.ItemDataRole.ToolTipRole,
            )
        idx = self.pov_camera_combo.findData(current)
        if idx < 0 and self.pov_camera_combo.count():
            idx = 0
        if idx >= 0:
            self.pov_camera_combo.setCurrentIndex(idx)
        self.pov_camera_combo.blockSignals(False)

    def refresh_all(self) -> None:
        self.refresh_cameras()
        if self._simulation_changed():
            self._on_simulation_changed()
        else:
            self._refresh_pov_view()
        self._details_tick()

    def _current_scene(self) -> str:
        engine = getattr(self.app, "engine", None)
        return str(getattr(engine, "scene", "") or "")

    def _current_generation(self) -> int:
        return int(getattr(self.app, "simulation_generation", 0))

    def _simulation_changed(self) -> bool:
        return self._current_generation() != self._last_generation or self._current_scene() != self._last_scene

    def _on_pov_camera_changed(self, *_args: Any) -> None:
        self._robot_pov_in_flight = False
        self._pov_seq += 1
        mode = self.pov_view_combo.currentIndex()
        if mode in (0, 1):
            self.pov_label.setPixmap(QPixmap())
            self.pov_label.setText("Waiting for live robot camera…")
            self.pov_info.setText("")
        else:
            self._refresh_pov_view()

    def _on_pov_view_changed(self, *_args: Any) -> None:
        self._pov_seq += 1
        self._robot_pov_in_flight = False
        self._refresh_pov_view()

    def _on_simulation_changed(self) -> None:
        """Clear all stale frames/assets when the simulation instance or state changes."""
        self._last_generation = self._current_generation()
        self._last_scene = self._current_scene()
        self._observer_in_flight = False
        self._robot_pov_in_flight = False
        self._pov_seq += 1
        self.observer.clear("waiting for the active simulation…")
        self.obs_fps_label.setText("waiting…")
        self.pov_label.setPixmap(QPixmap())
        self.pov_label.setText("Waiting for live robot camera…")
        self.pov_info.setText("Simulation state changed — refreshing from the single active instance.")
        self._last_pov_meta = ""
        self._gallery_paths = ()
        self._gallery_preview_path = ""
        self.image_list.blockSignals(True)
        self.image_list.clear()
        self.image_list.blockSignals(False)
        self.image_preview.setPixmap(QPixmap())
        self.image_preview.setText("Select an observation image above to inspect it.")
        self.gallery_caption.setText("")
        self.image_tabs.setTabText(1, "Images & overlays (0)")
        self.refresh_cameras()
        self._refresh_pov_view()

    def _on_live_toggled(self, checked: bool) -> None:
        if not checked:
            set_pill(self.state_pill, "VISUALIZER PAUSED", "warnPill")
        else:
            set_pill(self.state_pill, "LIVE", "okPill")
        self._feed_tick()

    def _feed_tick(self) -> None:
        if not self.live_check.isChecked():
            return
        engine = getattr(self.app, "engine", None)
        robot = getattr(self.app, "robot", None)
        arms = self.app.list_arms() if hasattr(self.app, "list_arms") else []
        snap = self.app.simulation_snapshot() if hasattr(self.app, "simulation_snapshot") else {}
        any(a.get("connected") for a in arms) or bool(getattr(robot, "is_connected", False))
        if robot is None and not arms:
            set_pill(self.sim_status_pill, "NO ROBOT", "warnPill")
            self.scene_label.setText("")
            if self.observer._image is not None:
                self.observer.clear("source disconnected")
                self.pov_label.setPixmap(QPixmap())
                self.pov_label.setText("No live robot/simulation source.")
            return
        if self._simulation_changed():
            self._on_simulation_changed()
            if engine is not getattr(self.app, "engine", None) or robot is not getattr(self.app, "robot", None):
                return
        gen = self._current_generation()
        self._refresh_sim_pills(robot, engine, snap)
        self.reset_sim_btn.setEnabled(engine is not None)
        self.contacts_check.setEnabled(engine is not None)
        if engine is None:
            # Physical/mock robots have no MuJoCo observer; keep POV camera feeds usable.
            self.observer.clear(
                "no simulation observer (physical robots)",
                placeholder=(
                    "External observer requires the MuJoCo simulation.\n"
                    "Physical robot camera feeds are shown in Robot POV on the right."
                ),
            )
            self.obs_fps_label.setText("observer n/a (no MuJoCo engine)")
        elif self.auto_orbit_check.isChecked():
            self.observer.set_camera(azimuth=float(self.observer.cam["azimuth"]) + 0.8)
        # Observer capture (non-blocking; at most one in flight). Results from a
        # previous simulation generation/camera are discarded.
        if engine is not None and not self._observer_in_flight:
            cam = {k: (list(v) if isinstance(v, list) else v) for k, v in self.observer.cam.items()}
            contact = bool(self.contacts_check.isChecked())

            def _grab_obs() -> dict[str, Any]:
                t0 = time.perf_counter()
                rgb, _ = engine.render_observer(
                    width=640,
                    height=430,
                    lookat=cam["lookat"],
                    distance=cam["distance"],
                    azimuth=cam["azimuth"],
                    elevation=cam["elevation"],
                    show_contacts=contact,
                )
                return {"rgb": rgb, "ms": (time.perf_counter() - t0) * 1000.0, "generation": gen}

            def _done_obs(res: dict[str, Any]) -> None:
                self._observer_in_flight = False
                if res.get("generation") != self._current_generation():
                    return
                self.observer.set_image(res["rgb"])
                self.obs_fps_label.setText(f"observer {res['ms']:.0f} ms · 640×430")

            def _err_obs(msg: str) -> None:
                self._observer_in_flight = False
                self.obs_fps_label.setText(f"observer error: {msg[:80]}")

            self._observer_in_flight = True
            self.runner.submit(_grab_obs, _done_obs, _err_obs)

        # Robot POV capture
        mode = self.pov_view_combo.currentIndex()
        if mode in (2, 3):
            # Latest recorded model observation / overlay: updated via details poll.
            return
        if not self._robot_pov_in_flight and self.pov_camera_combo.count() > 0:
            camera = self.pov_camera_combo.currentData()
            want_depth = mode == 1

            seq = self._pov_seq

            def _grab_pov() -> dict[str, Any]:
                frame = self.app.cameras.capture(str(camera), width=320, depth=want_depth, emit_event=False)
                try:
                    base = {
                        "generation": frame.extra.get("sim_generation", gen),
                        "camera": camera,
                        "mode": mode,
                        "seq": seq,
                    }
                    if want_depth:
                        if frame.depth is None:
                            return {**base, "error": "depth unavailable for this camera"}
                        rgb = depth_to_preview(frame.depth)
                        info = f"{camera} · live depth preview (derived from metric depth) · 320×240"
                    else:
                        if frame.rgb is None:
                            return {**base, "error": "camera returned no RGB"}
                        rgb = frame.rgb
                        info = (
                            f"{camera} · live RGB · 320×240 · frame {frame.frame_id} · "
                            f"render {frame.extra.get('render_ms', '?')} ms"
                        )
                    return {**base, "rgb": np.ascontiguousarray(rgb, dtype=np.uint8), "info": info}
                finally:
                    frame.release()

            def _done_pov(res: dict[str, Any]) -> None:
                self._robot_pov_in_flight = False
                if (
                    res.get("generation") != self._current_generation()
                    or res.get("seq") != self._pov_seq
                    or res.get("mode") != self.pov_view_combo.currentIndex()
                    or self.pov_camera_combo.currentData() != res.get("camera")
                ):
                    return
                if "error" in res:
                    self.pov_label.setPixmap(QPixmap())
                    self.pov_label.setText(f"Robot POV unavailable:\n{res['error']}")
                    self.pov_info.setText(f"Robot POV: {res['error']}")
                    return
                self._set_pov_pixmap(_rgb_to_pixmap(res["rgb"]))
                self._last_pov_meta = res["info"]
                self.pov_capture_label.setText("live")
                self.pov_info.setText(
                    f"{res['info']} — actual robot camera framing (model-facing camera tool uses the same camera)."
                )

            def _err_pov(msg: str) -> None:
                self._robot_pov_in_flight = False
                self.pov_info.setText(f"Robot POV capture error: {msg[:120]}")

            self._robot_pov_in_flight = True
            self.runner.submit(_grab_pov, _done_pov, _err_pov)

    def _set_pov_pixmap(self, pix: QPixmap) -> None:
        scaled = pix.scaled(
            self.pov_label.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
        self.pov_label.setPixmap(scaled)

    def _refresh_pov_view(self) -> None:
        mode = self.pov_view_combo.currentIndex()
        if mode in (0, 1):
            self.pov_label.setPixmap(QPixmap())
            self.pov_label.setText("Waiting for live robot camera…")
            self.pov_info.setText("")
            return
        path = self._latest_model_asset(mode == 3)
        if not path:
            self.pov_label.setPixmap(QPixmap())
            self.pov_label.setText(
                "No current-generation model observation yet.\nRun get_image / localize_object in a POV session."
                if mode == 2
                else "No current-generation SAM 3.1 overlay yet.\nRun localize_object in a POV session."
            )
            self.pov_info.setText("No saved asset path for the active simulation; nothing is fabricated.")
            return
        pix = QPixmap(path)
        if pix.isNull():
            self.pov_label.setText(f"Could not load image: {path}")
            return
        self._set_pov_pixmap(pix)
        last = self.app.perception.last_result() or {}
        same_asset = str(last.get("overlay_path") or "") == str(path)
        caption = str(last.get("note") or "") if same_asset else ""
        kind = (
            "SAM 3.1 overlay (composited on original image)" if mode == 3 else "latest model-supplied RGB observation"
        )
        self.pov_info.setText(f"{kind} · {path}" + (f" · {caption[:120]}" if caption else ""))

    def _record_is_current(self, rec: dict[str, Any]) -> bool:
        gen = self._current_generation()
        rgen = rec.get("sim_generation")
        if rgen is None:
            return True
        try:
            return int(rgen) == gen
        except Exception:
            return False

    def _latest_model_asset(self, want_overlay: bool) -> str | None:
        try:
            records = self.app.testing.observations.list()
        except Exception:
            records = []
        for rec in reversed(records):
            if not self._record_is_current(rec):
                continue
            if want_overlay:
                p = rec.get("overlay_path") or (
                    (rec.get("images") or [{}])[1].get("path") if len(rec.get("images") or []) > 1 else None
                )
                if p and __import__("os").path.exists(str(p)):
                    return str(p)
            else:
                p = rec.get("original_image_path")
                if p and __import__("os").path.exists(str(p)):
                    return str(p)
        if want_overlay:
            last = self.app.perception.last_result() or {}
            lgen = last.get("sim_generation")
            if lgen is None or int(lgen) == self._current_generation():
                p = last.get("overlay_path")
                if p and __import__("os").path.exists(str(p)):
                    return str(p)
        return None

    # ------------------------------------------------------------------ #
    # Image gallery (current-simulation RGB + composited SAM 3.1 overlays)
    # ------------------------------------------------------------------ #

    def _gallery_sources(self) -> list[tuple[str, str]]:
        """Return (path, label) pairs from the current simulation generation only.

        Old on-disk attempt bundles, saved B&W mask PNGs and observations from a
        previous scene/reset are deliberately excluded: they belong to a
        different simulation instance/state and would desync the Observer tab.
        """
        from pathlib import Path

        entries: list[tuple[float, str, str]] = []
        seen: set[str] = set()

        def add(path: Any, label: str, ts: float = 0.0) -> None:
            try:
                if not path:
                    return
                p = Path(str(path))
                if not p.is_file() or p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
                    return
                key = str(p.resolve())
                if key in seen:
                    return
                seen.add(key)
                low = key.lower()
                if "/perception/masks/" in low or low.endswith("_mask.png"):
                    return
                entries.append((float(ts or p.stat().st_mtime), key, label))
            except Exception:
                return

        try:
            recs = self.app.testing.observations.list()
        except Exception:
            recs = []
        for rec in recs[-36:]:
            if not self._record_is_current(rec):
                continue
            tag = f"{rec.get('tool', 'obs')} · {rec.get('camera') or ''}".strip()
            ts = float(rec.get("timestamp") or 0.0)
            add(rec.get("overlay_path"), f"SAM 3.1 overlay · {tag}", ts)
            add(rec.get("original_image_path"), f"RGB · {tag}", ts)
        try:
            last = self.app.perception.last_result() or {}
            lgen = last.get("sim_generation")
            if lgen is None or int(lgen) == self._current_generation():
                ts = float(last.get("timestamp") or 0.0)
                add(last.get("overlay_path"), "latest SAM 3.1 overlay", ts)
                add(last.get("source_image_path"), "latest RGB input", ts)
        except Exception:
            pass
        entries.sort(key=lambda t: -t[0])
        return [(path, label) for _, path, label in entries[:36]]

    def _refresh_image_gallery(self, force: bool = False) -> None:
        try:
            sources = self._gallery_sources()
        except Exception:
            return
        paths = tuple(p for p, _ in sources)
        if not force and paths == self._gallery_paths:
            self.image_tabs.setTabText(1, f"Images & overlays ({len(paths)})")
            return
        self._gallery_paths = paths
        current = self._gallery_preview_path
        self.image_list.blockSignals(True)
        self.image_list.clear()
        for path, label in sources:
            pix = QPixmap(path)
            if pix.isNull():
                continue
            item = QListWidgetItem(
                QIcon(
                    pix.scaled(
                        QSize(104, 78), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
                    )
                ),
                label[:26],
            )
            item.setToolTip(f"{label}\n{path}")
            item.setData(Qt.ItemDataRole.UserRole, path)
            self.image_list.addItem(item)
            if path == current:
                self.image_list.setCurrentItem(item)
        self.image_list.blockSignals(False)
        self.image_tabs.setTabText(1, f"Images & overlays ({len(paths)})")
        if current and current in paths:
            self._show_gallery_preview(current, force=True)
        elif paths:
            self.image_list.setCurrentRow(0)
            self._on_gallery_item_changed(self.image_list.currentItem(), None)
        else:
            self.image_preview.setPixmap(QPixmap())
            self.image_preview.setText("No current-simulation observations yet.\nRun get_image or localize_object.")
            self.gallery_caption.setText("")

    def _on_gallery_item_changed(self, current: Any, previous: Any) -> None:
        if current is None:
            return
        path = str(current.data(Qt.ItemDataRole.UserRole) or "")
        if path:
            self._show_gallery_preview(path)

    def _show_gallery_preview(self, path: str, force: bool = False) -> None:
        if not force and path == self._gallery_preview_path:
            return
        self._gallery_preview_path = path
        pix = QPixmap(path)
        if pix.isNull():
            self.image_preview.setText(f"Could not load image: {path}")
            return
        size = self.image_preview.size()
        if size.width() < 50 or size.height() < 50:
            size = QSize(420, 240)
        self.image_preview.setPixmap(
            pix.scaled(size, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        )
        name = __import__("os").path.basename(path)
        self.gallery_caption.setText(f"{name} · {pix.width()}×{pix.height()} px · {path}")

    def _refresh_sim_pills(self, robot: Any, engine: Any, snap: dict[str, Any] | None = None) -> None:
        snap = snap or (self.app.simulation_snapshot() if hasattr(self.app, "simulation_snapshot") else {})
        arms = snap.get("arms") or (self.app.list_arms() if hasattr(self.app, "list_arms") else [])
        gen = int(getattr(self.app, "simulation_generation", 0))
        if engine is not None:
            scene = getattr(engine, "scene", "?")
            try:
                label = engine.scene_spec.label
            except Exception:
                label = scene
            set_pill(self.sim_status_pill, f"SIM LIVE · {label}", "okPill")
            self.scene_label.setText(
                f"single instance #{gen} · scene={scene} · robot={getattr(robot, 'robot_id', '?')} · "
                f"sim time {float(getattr(getattr(engine, 'data', None), 'time', 0.0)):.2f} s"
            )
        else:
            online = sum(1 for a in arms if a.get("connected"))
            n = len(arms) or 1
            source = str(snap.get("source") or "hardware").upper()
            css = "okPill" if online == n else ("warnPill" if online else "dangerPill")
            set_pill(self.sim_status_pill, f"{source} · {n} robot(s) · {online}/{n} online", css)
            arm_text = " · ".join(
                f"{a.get('arm_id', 'main')}"
                + (f"@{a.get('port')}" if a.get("port") else "")
                + f"={('online' if a.get('connected') else 'offline')}"
                for a in arms
            )
            self.scene_label.setText(
                f"runtime #{gen} · {snap.get('kind') or 'hardware'} · {arm_text or getattr(robot, 'robot_id', '?')}"
            )
        estop = False
        if self.app.robot_system is not None:
            estop = bool(getattr(self.app.robot_system, "estop_latched", False))
        else:
            estop = bool(
                getattr(robot, "estop_latched", False)
                or (getattr(robot, "_estop", None) is not None and robot._estop.is_set())
            )
        if estop:
            set_pill(self.state_pill, "EMERGENCY STOP LATCHED", "dangerPill")
            return
        if self._tool_call_pending > 0:
            set_pill(self.state_pill, f"RUNNING ({self._tool_call_pending} tool call)", "warnPill")
        elif time.time() - self._last_reset_ts < 2.5:
            set_pill(self.state_pill, "RESET", "pill")
        elif engine is not None:
            set_pill(self.state_pill, "LIVE / step-driven physics", "okPill")
        else:
            any_connected = any(a.get("connected") for a in arms)
            set_pill(
                self.state_pill,
                "LIVE / connected" if any_connected else "OFFLINE",
                "okPill" if any_connected else "dangerPill",
            )
        ts = max(self._last_tool_call_ts, self._last_reset_ts)
        if engine is not None:
            self.observer.set_status(f"last action {fmt_ts(ts) if ts else '-'}")
        else:
            self.observer.set_status("no simulation observer (physical robots)")

    # ------------------------------------------------------------------ #
    # Events from the main window (UI thread)
    # ------------------------------------------------------------------ #

    def on_event(self, event: Any) -> None:
        kind = getattr(event, "kind", "")
        data = getattr(event, "data", {}) or {}
        if kind == "tool.call":
            self._tool_call_pending += 1
            self._last_tool_call_ts = float(getattr(event, "ts", time.time()))
            if data.get("tool") == "reset_simulation":
                self._pov_latest_path = ""
        elif kind == "tool.result":
            self._tool_call_pending = max(0, self._tool_call_pending - 1)
            self._last_tool_result_ts = float(getattr(event, "ts", time.time()))
            if data.get("tool") == "reset_simulation":
                self._last_reset_ts = time.time()
                self.observer.clear("simulation reset — waiting for fresh frame")
        elif kind in ("robot.connected", "robot.disconnected", "robot.error", "simulation.changed"):
            self._on_simulation_changed()
        elif kind.startswith("perception."):
            if self.pov_view_combo.currentIndex() in (2, 3):
                self._refresh_pov_view()
            self._refresh_image_gallery()
        elif kind.startswith("testing."):
            if self.pov_view_combo.currentIndex() in (2, 3):
                self._refresh_pov_view()
            if kind in ("testing.observation", "testing.session_ended", "testing.session_reset"):
                self._refresh_image_gallery()

    # ------------------------------------------------------------------ #
    # Interaction visibility poll
    # ------------------------------------------------------------------ #

    def _details_tick(self) -> None:
        if self._details_in_flight:
            return
        self._details_in_flight = True

        def _collect() -> dict[str, Any]:
            return self._collect_details()

        def _done(res: dict[str, Any]) -> None:
            self._details_in_flight = False
            self._refresh_image_gallery()
            text = res.get("text") or ""
            if text != self._last_details_text:
                self._last_details_text = text
                self.interaction_view.setPlainText(text)
            set_pill(
                self.interaction_pill,
                res.get("pill_text", "no live POV session"),
                res.get("pill_kind", "pill"),
            )
            try:
                active = self.app.testing.active_attempt_recorders()
            except Exception:
                active = []
            if active:
                self._update_recording_controls(True, f"● REC attempt {active[-1].attempt:02d}")
            elif self.stop_rec_btn.isEnabled():
                self._update_recording_controls(False, "not recording")

        def _err(msg: str) -> None:
            self._details_in_flight = False
            self.interaction_pill.setText(f"details error: {msg[:60]}")

        self.runner.submit(_collect, _done, _err)

    def _collect_details(self) -> dict[str, Any]:
        app = self.app
        lines: list[str] = []
        ts_now = time.time()
        lines.append(f"timestamp: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(ts_now))}")
        objective = ""
        try:
            objective = app.todo_manager.get_objective() or ""
        except Exception:
            pass
        pill_text, pill_kind = "no live POV session", "pill"
        live_sid = None
        live_sess = None
        try:
            sessions = [s for s in app.testing.list_sessions() if s.get("live")]
            if sessions:
                # Prefer the most recently updated live session.
                rec = max(sessions, key=lambda s: float(s.get("updated_at") or 0))
                live_sid = rec["session_id"]
                live_sess = app.testing.get_live_session(live_sid)
        except Exception:
            live_sess = None

        if live_sess is not None:
            try:
                with live_sess._lock:
                    objective = live_sess.objective or objective
                    status = live_sess.status
                    n_tools = len(live_sess.tool_call_trace)
                    n_msgs = len(live_sess.messages)
                    last_models = []
                    for m in live_sess.messages[-6:]:
                        content = m.content
                        if isinstance(content, list):
                            content = " ".join(
                                str(c.get("text") or c.get("type") or "") for c in content if isinstance(c, dict)
                            )
                        content_text = str(content or "")
                        if len(content_text) > 700:
                            content_text = content_text[:700] + f"… <{len(content_text)} chars>"
                        tc = []
                        for call in m.tool_calls or []:
                            tc.append({"id": call.id, "name": call.name, "arguments": call.arguments})
                        last_models.append(
                            {
                                "role": m.role,
                                "content": content_text,
                                **({"tool_call_id": m.tool_call_id} if m.tool_call_id else {}),
                                **({"tool_calls": tc} if tc else {}),
                                **({"image_count": len(m.images)} if m.images else {}),
                            }
                        )
                    trace = []
                    for t in live_sess.tool_call_trace[-8:]:
                        res_raw = t.get("result") or {}
                        res_data = res_raw.get("data") if isinstance(res_raw, dict) else {}
                        summary_data = {}
                        if isinstance(res_data, dict):
                            for k in (
                                "provider",
                                "model_id",
                                "backend_kind",
                                "instance_count",
                                "latency_ms",
                                "note",
                                "reached",
                                "message",
                                "confirmed",
                                "awaiting_verification",
                                "camera",
                                "saved_path",
                                "overlay_path",
                                "source_image_path",
                                "code",
                                "stdout",
                                "error",
                                "timed_out",
                                "return_value",
                            ):
                                if k in res_data:
                                    v = res_data[k]
                                    if isinstance(v, str) and len(v) > 500:
                                        v = v[:500] + f"… <{len(v)} chars>"
                                    summary_data[k] = v
                        trace.append(
                            {
                                "id": t.get("id"),
                                "name": t.get("name"),
                                "arguments": t.get("arguments"),
                                "ok": t.get("ok"),
                                "error": t.get("error"),
                                "duration_ms": t.get("duration_ms"),
                                "started_at": fmt_ts(t.get("started_at")),
                                "finished_at": fmt_ts(t.get("finished_at")),
                                "result_summary": summary_data,
                            }
                        )
                    policies = []
                    for t in live_sess.tool_call_trace:
                        if t.get("name") in ("execute_python", "run_script"):
                            data = (
                                ((t.get("result") or {}).get("data") or {}) if isinstance(t.get("result"), dict) else {}
                            )
                            policies.append(
                                {
                                    "tool": t.get("name"),
                                    "ok": t.get("ok"),
                                    "code": data.get("code") or (t.get("arguments") or {}).get("code"),
                                    "result": {
                                        k: data.get(k)
                                        for k in (
                                            "ok",
                                            "stdout",
                                            "result",
                                            "return_value",
                                            "error",
                                            "timed_out",
                                            "duration_ms",
                                            "tool_exchanges",
                                            "script_config_history",
                                            "robot_state_after",
                                        )
                                        if k in data
                                    },
                                }
                            )
                pill_text = f"POV {live_sid} · {status}"
                pill_kind = "okPill" if status == "active" else "pill"
                lines.append("")
                lines.append("=== CURRENT OBJECTIVE ===")
                lines.append(objective or "(none set)")
                lines.append("")
                lines.append(f"=== MODEL-FACING MESSAGES (last {len(last_models)} of {n_msgs}) ===")
                for m in last_models:
                    lines.append(json.dumps(m, indent=2, default=str))
                lines.append("")
                lines.append(f"=== TOOL CALLS & RESPONSES (last {len(trace)} of {n_tools}; exact arguments) ===")
                for t in trace:
                    lines.append(json.dumps(t, indent=2, default=str))
                lines.append("")
                lines.append(f"=== CODE-AS-POLICY SOURCE / EXECUTION (count={len(policies)}) ===")
                for i, p in enumerate(policies[-3:]):
                    lines.append(
                        f"--- policy {len(policies) - min(3, len(policies)) + i} ({p.get('tool')}, ok={p.get('ok')}) ---"
                    )
                    if p.get("code"):
                        lines.append(str(p["code"])[:8000])
                    lines.append("result: " + json.dumps(p.get("result"), indent=2, default=str)[:6000])
            except Exception as exc:
                lines.append(f"(could not inspect live session: {type(exc).__name__}: {exc})")
        else:
            lines.append("")
            lines.append("=== CURRENT OBJECTIVE ===")
            lines.append(objective or "(none set)")
            lines.append("")
            lines.append("No live POV session yet. Start a session in the Testing view (or via the Testing API);")
            lines.append("the same model-facing prompts, tool calls, Code-as-Policy scripts and results will be")
            lines.append(
                "streamed here. Observer and robot POV both render from the same single simulation instance; "
                "old scenes/attempt bundles and standalone masks are not shown in the gallery."
            )

        lines.append("")
        lines.append("=== LATEST SAM 3.1 / PERCEPTION STATUS ===")
        try:
            st = app.perception.status()
            lines.append(
                json_pretty(
                    {
                        k: st.get(k)
                        for k in (
                            "provider",
                            "configured_provider",
                            "model_id",
                            "backend_kind",
                            "available",
                            "loaded",
                            "is_sam31",
                            "reason",
                            "last_latency_ms",
                        )
                    },
                    1600,
                )
            )
            last = app.perception.last_result()
            if last:
                lines.append(
                    "last_result: "
                    + json_pretty(
                        {
                            k: last.get(k)
                            for k in (
                                "request_id",
                                "provider",
                                "model_id",
                                "backend_kind",
                                "prompts",
                                "latency_ms",
                                "camera",
                                "instance_count",
                                "spatial_available",
                                "depth_available",
                                "overlay_path",
                                "source_image_path",
                                "note",
                            )
                        },
                        2400,
                    )
                )
        except Exception as exc:
            lines.append(f"perception status unavailable: {exc}")

        lines.append("")
        lines.append("=== ATTEMPT RECORDINGS (HUD MP4 + diagnostics) ===")
        try:
            active_recs = app.testing.active_attempt_recorders()
            if active_recs:
                for r in active_recs:
                    lines.append(
                        f"● RECORDING {r.task_id} attempt {r.attempt:02d} · mode={r.mode} · "
                        f"frames={r.summary().get('frames_captured')} · bundle={r.bundle_dir}"
                    )
            else:
                lines.append(
                    "not recording (use 'Record attempt' in Live Sim; recorder writes data/testing/attempts/<task>/attempt_NN/)"
                )
            recent = app.testing.list_attempts()[-3:]
            for a in recent:
                lines.append(
                    f"saved: {a['task_id']} attempt {a['attempt']:02d} · "
                    f"video={'yes' if a.get('video_path') else 'no'} · {a.get('bundle_dir')}"
                )
        except Exception as exc:
            lines.append(f"attempt listing unavailable: {exc}")

        lines.append("")
        lines.append("=== SIMULATION STATE (single source of truth) ===")
        try:
            if hasattr(app, "simulation_snapshot"):
                snap = app.simulation_snapshot()
                lines.append(
                    json_pretty(
                        {
                            k: snap.get(k)
                            for k in (
                                "generation",
                                "source",
                                "kind",
                                "robot_id",
                                "primary_robot_id",
                                "connected",
                                "connected_count",
                                "robot_count",
                                "dual",
                                "scene",
                                "robot_model",
                                "sim_time",
                                "single_instance",
                                "arms",
                                "error",
                            )
                        },
                        3000,
                    )
                )
        except Exception as exc:
            lines.append(f"simulation snapshot unavailable: {exc}")

        lines.append("")
        lines.append("=== ROBOT STATE ===")
        all_arms = app.list_arms() if hasattr(app, "list_arms") else []
        if len(all_arms) > 1:
            entries = []
            for a in all_arms:
                aid = a.get("arm_id", "main")
                try:
                    r = app.get_robot(aid)
                    state = r.get_state() if getattr(r, "is_connected", False) else None
                    entries.append(
                        {
                            "arm_id": aid,
                            "robot_id": getattr(r, "robot_id", a.get("robot_id", "")),
                            "port": a.get("port", ""),
                            "connected": bool(getattr(r, "is_connected", False)),
                            "estop_latched": bool(getattr(r, "estop_latched", False)),
                            "joint_positions_deg": (
                                {k: round(float(v), 2) for k, v in state.joint_positions_deg.items()}
                                if state is not None
                                else None
                            ),
                            "gripper_open_percent": round(float(state.gripper_open_percent), 2)
                            if state is not None
                            else None,
                            "tcp_pose": state.tcp_pose.to_dict() if state is not None and state.tcp_pose else None,
                            "error": None if state is not None else "not connected/state unavailable",
                        }
                    )
                except Exception as exc:
                    entries.append({"arm_id": aid, "error": str(exc)})
            lines.append(json_pretty(entries, 4000))
        else:
            robot = getattr(app, "robot", None)
            if robot is not None:
                try:
                    state = robot.get_state()
                    lines.append(
                        json_pretty(
                            {
                                "robot_id": robot.robot_id,
                                "kind": robot.kind,
                                "connected": bool(robot.is_connected),
                                "estop_latched": bool(getattr(robot, "estop_latched", False)),
                                "joint_positions_deg": {
                                    k: round(float(v), 2) for k, v in state.joint_positions_deg.items()
                                },
                                "gripper_open_percent": round(float(state.gripper_open_percent), 2),
                                "tcp_pose": state.tcp_pose.to_dict() if state.tcp_pose else None,
                                "ts": state.ts,
                            },
                            2200,
                        )
                    )
                except Exception as exc:
                    lines.append(f"robot state unavailable: {exc}")
            else:
                lines.append("robot unavailable")

        lines.append("")
        lines.append("=== RECENT VISUALIZER/TOOL TIMESTAMPS ===")
        lines.append(
            json_pretty(
                {
                    "last_tool_call": fmt_ts(self._last_tool_call_ts),
                    "last_tool_result": fmt_ts(self._last_tool_result_ts),
                    "last_reset": fmt_ts(self._last_reset_ts),
                    "visualizer_live": bool(self.live_check.isChecked()),
                    "note": "External observer and model-facing observations are shown in separate panels; "
                    "the observer view is never supplied to the model.",
                },
                800,
            )
        )
        return {"text": "\n".join(lines), "pill_text": pill_text, "pill_kind": pill_kind}

    # ------------------------------------------------------------------ #
    # Simulation reset via production registry
    # ------------------------------------------------------------------ #

    def reset_simulation(self) -> None:
        self._last_reset_ts = time.time()
        set_pill(self.state_pill, "RESETTING…", "warnPill")
        self.runner.submit(
            lambda: self.app.call_tool("reset_simulation", {}, origin="ui"),
            lambda res: self._after_reset(res),
            lambda msg: set_pill(self.state_pill, f"RESET ERROR: {msg[:50]}", "dangerPill"),
        )

    def _after_reset(self, res: Any) -> None:
        if getattr(res, "ok", False):
            self._last_reset_ts = time.time()
            set_pill(self.state_pill, "RESET COMPLETE", "pill")
            self.refresh_cameras()
            self._details_tick()
        else:
            err = getattr(res, "error", None) or {}
            set_pill(self.state_pill, f"RESET FAILED: {err.get('code', 'error')}", "dangerPill")

    # ------------------------------------------------------------------ #
    # Attempt MP4/bundle recording controls
    # ------------------------------------------------------------------ #

    def _update_recording_controls(self, active: bool = False, label: str = "") -> None:
        self.stop_rec_btn.setEnabled(bool(active))
        self.record_btn.setEnabled(not bool(active))
        if active:
            set_pill(self.rec_pill, label or "● REC attempt", "dangerPill")
        else:
            set_pill(self.rec_pill, label or "not recording", "pill")

    def start_attempt_recording(self) -> None:
        try:
            active = self.app.testing.active_attempt_recorders() if hasattr(self.app, "testing") else []
        except Exception:
            active = []
        if active:
            self._update_recording_controls(True, f"● REC attempt {active[-1].attempt:02d}")
            return
        objective = ""
        try:
            objective = self.app.todo_manager.get_objective() or ""
        except Exception:
            pass
        if not objective:
            objective = "Inspect the simulation from the robot POV and perform the current task."
        task_id = ""
        try:
            if getattr(self.app, "testing", None) is not None:
                sessions = [s for s in self.app.testing.list_sessions() if s.get("live")]
                if sessions:
                    current = max(sessions, key=lambda s: float(s.get("updated_at") or 0))
                    task_id = str(current.get("objective") or "")[:40]
        except Exception:
            pass
        task_id = task_id or "live_attempt"
        try:
            rec = self.app.testing.start_attempt_recording(task_id, objective=objective, fps=5.0)
            self._update_recording_controls(True, f"● REC attempt {rec.attempt:02d}")
            self._details_tick()
        except Exception as exc:
            self._update_recording_controls(False, f"REC error: {type(exc).__name__}")
            self.interaction_pill.setText(f"recording error: {str(exc)[:80]}")

    def stop_attempt_recording(self) -> None:
        self.stop_rec_btn.setEnabled(False)
        set_pill(self.rec_pill, "finalising MP4…", "warnPill")

        def _stop() -> dict[str, Any]:
            return self.app.testing.stop_attempt_recording(
                verification={
                    "outcome": "pending",
                    "verified": None,
                    "reason": "operator stopped live recording; verify outcome independently",
                }
            )

        def _done(res: dict[str, Any]) -> None:
            label = "saved MP4" if res.get("video_path") else f"saved (video: {res.get('video_error') or 'n/a'})"
            self._update_recording_controls(False, label)
            self._details_tick()

        def _err(msg: str) -> None:
            self._update_recording_controls(False, "not recording")
            self.interaction_pill.setText(f"recording stop error: {msg[:80]}")

        self.runner.submit(_stop, _done, _err)


def _rgb_to_pixmap(rgb: np.ndarray) -> QPixmap:
    import numpy as np

    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w, ch = arr.shape
    img = QImage(arr.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(img)
