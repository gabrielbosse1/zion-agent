"""Environment view: live camera feeds (RGB/depth/overlay), SAM segmentation, robot controls and VLA delegation."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..perception.overlay import depth_to_preview, results_table_rows
from ..robots.base import ARM_JOINT_NAMES
from . import theme
from .widgets import TaskRunner, card, code_view, json_pretty, muted, pill, section_title, set_pill


class EnvironmentView(QWidget):
    """Camera/segmentation panel on the left, robot control + VLA delegation on the right."""

    def __init__(self, app: Any, runner: TaskRunner, parent: QWidget | None = None):
        super().__init__(parent)
        self.app = app
        self.runner = runner
        self._preview_in_flight = False
        self._preview_timer = QTimer(self)
        self._preview_timer.timeout.connect(self._preview_tick)
        self._state_timer = QTimer(self)
        self._state_timer.timeout.connect(self.refresh_state)
        self._vla_timer = QTimer(self)
        self._vla_timer.timeout.connect(self._poll_vla)
        self._vla_execution_id: str | None = None
        self._last_seg_result: dict[str, Any] | None = None
        self._sliders: dict[str, QSlider] = {}
        self._slider_labels: dict[str, QLabel] = {}
        self._limits: dict[str, tuple[float, float]] = {}
        self._last_preview_image: QImage | None = None
        self._preview_seq = 0
        self._preview_key: tuple[Any, ...] | None = None
        self._last_source_generation = int(getattr(app, "simulation_generation", 0))
        self._build()
        self.refresh_all()
        self._state_timer.start(1500)

    # ------------------------------------------------------------------ #
    # Layout
    # ------------------------------------------------------------------ #

    def _build(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(10)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(splitter)

        # ---------------- Left: cameras + segmentation -------------------- #
        left = QSplitter(Qt.Orientation.Vertical)
        left.setChildrenCollapsible(False)
        ll = QVBoxLayout()
        ll.setContentsMargins(0, 0, 0, 0)

        cam_card, cl = card()
        row = QHBoxLayout()
        row.addWidget(section_title("Camera"))
        self.camera_combo = QComboBox()
        self.camera_combo.currentIndexChanged.connect(self._on_camera_changed)
        row.addWidget(self.camera_combo, 1)
        row.addWidget(QLabel("View"))
        self.view_mode = QComboBox()
        self.view_mode.addItems(["RGB", "Depth", "Segmentation overlay"])
        self.view_mode.currentTextChanged.connect(lambda *_: self._request_preview())
        row.addWidget(self.view_mode)
        cl.addLayout(row)
        prow = QHBoxLayout()
        self.live_check = QCheckBox("Live preview")
        self.live_check.setChecked(True)
        self.live_check.toggled.connect(self._on_live_toggled)
        prow.addWidget(self.live_check)
        b1 = QPushButton("Capture")
        b1.clicked.connect(lambda: self._request_preview(force=True))
        prow.addWidget(b1)
        b2 = QPushButton("Capture to dataset")
        b2.clicked.connect(self._capture_to_dataset)
        prow.addWidget(b2)
        self.preview_info = muted("", wrap=False)
        prow.addWidget(self.preview_info, 1)
        cl.addLayout(prow)
        self.preview_label = QLabel("No camera feed yet")
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setMinimumSize(420, 280)
        self.preview_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.preview_label.setStyleSheet(
            f"background:#07090c; border:1px solid {theme.BORDER}; border-radius:8px; color:{theme.MUTED};"
        )
        cl.addWidget(self.preview_label)
        self.camera_hint = muted("", wrap=True)
        cl.addWidget(self.camera_hint)
        ll.addWidget(cam_card)
        left.addWidget(cam_card)

        seg_card, sl = card()
        sl.addWidget(section_title("SAM 3.1 segmentation"))
        prow2 = QHBoxLayout()
        self.prompt_edit = QLineEdit("red cube, green bin")
        self.prompt_edit.setPlaceholderText("Comma-separated text prompts, e.g. red cube, green bin")
        self.prompt_edit.returnPressed.connect(self.run_segmentation)
        prow2.addWidget(self.prompt_edit, 1)
        self.segment_btn = QPushButton("Segment")
        self.segment_btn.setObjectName("primary")
        self.segment_btn.clicked.connect(self.run_segmentation)
        prow2.addWidget(self.segment_btn)
        sl.addLayout(prow2)
        prow3 = QHBoxLayout()
        prow3.addWidget(QLabel("Box"))
        self.box_thr = QDoubleSpinBox()
        self.box_thr.setRange(0.0, 1.0)
        self.box_thr.setSingleStep(0.05)
        self.box_thr.setValue(float(self.app.config.perception.box_threshold))
        prow3.addWidget(self.box_thr)
        prow3.addWidget(QLabel("Mask"))
        self.mask_thr = QDoubleSpinBox()
        self.mask_thr.setRange(0.0, 1.0)
        self.mask_thr.setSingleStep(0.05)
        self.mask_thr.setValue(float(self.app.config.perception.mask_threshold))
        prow3.addWidget(self.mask_thr)
        prow3.addWidget(QLabel("Max"))
        self.max_masks = QSpinBox()
        self.max_masks.setRange(1, 32)
        self.max_masks.setValue(int(self.app.config.perception.max_masks))
        prow3.addWidget(self.max_masks)
        prow3.addStretch(1)
        sl.addLayout(prow3)
        self.perception_status = muted("", wrap=True)
        sl.addWidget(self.perception_status)
        self.seg_status = muted("idle", wrap=True)
        sl.addWidget(self.seg_status)
        self.seg_table = QTableWidget(0, 7)
        self.seg_table.setHorizontalHeaderLabels(
            ["Label", "Score", "BBox (px)", "Depth (m)", "Centroid camera (m)", "Centroid world (m)", "#"]
        )
        self.seg_table.verticalHeader().setVisible(False)
        self.seg_table.horizontalHeader().setStretchLastSection(True)
        self.seg_table.setMinimumHeight(120)
        self.seg_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        sl.addWidget(self.seg_table, 1)
        left.addWidget(seg_card)
        left.setSizes([430, 300])
        splitter.addWidget(left)

        # ---------------- Right: robot + VLA ------------------------------ #
        right_tabs = QTabWidget()
        right_tabs.addTab(self._build_robot_tab(), "Robot control")
        right_tabs.addTab(self._build_vla_tab(), "VLA delegation")
        splitter.addWidget(right_tabs)
        splitter.setSizes([740, 420])

    def _build_robot_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(8, 8, 8, 8)
        arm_row = QHBoxLayout()
        self.arm_combo_label = QLabel("Robot arm")
        arm_row.addWidget(self.arm_combo_label)
        self.arm_combo = QComboBox()
        self.arm_combo.setMinimumWidth(180)
        self.arm_combo.setToolTip("Select which configured robot/arm the controls and state below target.")
        self.arm_combo.currentIndexChanged.connect(self._on_arm_changed)
        arm_row.addWidget(self.arm_combo, 1)
        lay.addLayout(arm_row)
        self.robot_title = section_title("Robot")
        lay.addWidget(self.robot_title)
        self.robot_status = muted("", wrap=True)
        lay.addWidget(self.robot_status)
        self.tcp_label = muted("TCP: -", wrap=True)
        self.gripper_label = muted("Gripper: -", wrap=True)
        lay.addWidget(self.tcp_label)
        lay.addWidget(self.gripper_label)

        lay.addWidget(QLabel("Joint targets (drag sliders, then Apply)"))
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        for i, joint in enumerate(ARM_JOINT_NAMES):
            grid.addWidget(QLabel(joint), i, 0)
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(-1800, 1800)
            slider.setSingleStep(10)
            lbl = QLabel("0.0°")
            lbl.setMinimumWidth(64)
            lbl.setObjectName("mono")
            slider.valueChanged.connect(lambda v, j=joint: self._slider_changed(j, v))
            self._sliders[joint] = slider
            self._slider_labels[joint] = lbl
            grid.addWidget(slider, i, 1)
            grid.addWidget(lbl, i, 2)
        grid.addWidget(QLabel("gripper"), 6, 0)
        gs = QSlider(Qt.Orientation.Horizontal)
        gs.setRange(0, 100)
        gs.setValue(0)
        gl = QLabel("0 %")
        gl.setMinimumWidth(64)
        gl.setObjectName("mono")
        gs.valueChanged.connect(lambda v: gl.setText(f"{v} %"))
        self._sliders["gripper"] = gs
        self._slider_labels["gripper"] = gl
        grid.addWidget(gs, 6, 1)
        grid.addWidget(gl, 6, 2)
        lay.addLayout(grid)

        row = QHBoxLayout()
        row.addWidget(QLabel("Duration (s)"))
        self.move_duration = QDoubleSpinBox()
        self.move_duration.setRange(0.1, 20.0)
        self.move_duration.setSingleStep(0.1)
        self.move_duration.setValue(1.2)
        row.addWidget(self.move_duration)
        self.apply_joints_btn = QPushButton("Apply joint targets")
        self.apply_joints_btn.setObjectName("primary")
        self.apply_joints_btn.clicked.connect(self.apply_joint_targets)
        row.addWidget(self.apply_joints_btn, 1)
        b_sync = QPushButton("Sync sliders")
        b_sync.setToolTip("Copy the current robot joint positions into the sliders.")
        b_sync.clicked.connect(self.sync_sliders_to_robot)
        row.addWidget(b_sync)
        lay.addLayout(row)

        presets = QHBoxLayout()
        presets.setSpacing(6)
        for text, tool, tip in (
            ("Home", "move_home", "Fold the arm to the home pose"),
            ("Ready", "move_ready", "Vendor ready pose [0, 45, 60, -15, 0, 0]"),
            ("Open gripper", "open_gripper", "Open gripper fully"),
            ("Close gripper", "close_gripper", "Close gripper fully"),
        ):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, t=tool: self._run_control_tool(t, {}))
            presets.addWidget(b)
        lay.addLayout(presets)
        presets2 = QHBoxLayout()
        b_reset_sim = QPushButton("Reset sim")
        b_reset_sim.setToolTip("Reset scene to initial state (simulation only)")
        b_reset_sim.clicked.connect(lambda: self._run_control_tool("reset_simulation", {}))
        presets2.addWidget(b_reset_sim)
        presets2.addStretch(1)
        lay.addLayout(presets2)

        estop_row = QHBoxLayout()
        self.estop_btn = QPushButton("EMERGENCY STOP")
        self.estop_btn.setObjectName("danger")
        self.estop_btn.setMinimumHeight(36)
        self.estop_btn.clicked.connect(lambda: self._run_control_tool("emergency_stop", {}))
        estop_row.addWidget(self.estop_btn, 1)
        self.release_btn = QPushButton("Release e-stop")
        self.release_btn.clicked.connect(lambda: self._run_control_tool("release_emergency_stop", {}))
        estop_row.addWidget(self.release_btn)
        lay.addLayout(estop_row)
        self.motion_status = muted("Ready.", wrap=True)
        lay.addWidget(self.motion_status)

        pose_box = QGroupBox("End-effector control (TCP, metres, base frame: X forward, Y left, Z up)")
        pv = QVBoxLayout(pose_box)
        pf = QHBoxLayout()
        pf.setSpacing(6)
        self.pose_spins: dict[str, QDoubleSpinBox] = {}
        for name, lo, hi, val in (("x", -1.0, 1.5, 0.30), ("y", -1.5, 1.5, 0.0), ("z", 0.10, 1.2, 0.30)):
            pf.addWidget(QLabel(name))
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(3)
            sp.setSingleStep(0.01)
            sp.setValue(val)
            sp.setMinimumWidth(72)
            self.pose_spins[name] = sp
            pf.addWidget(sp, 1)
        pv.addLayout(pf)
        pf2 = QHBoxLayout()
        pf2.addWidget(QLabel("Duration (s)"))
        self.ee_duration = QDoubleSpinBox()
        self.ee_duration.setRange(0.1, 30.0)
        self.ee_duration.setSingleStep(0.1)
        self.ee_duration.setValue(0.8)
        self.ee_duration.setMinimumWidth(72)
        pf2.addWidget(self.ee_duration)
        pf2.addStretch(1)
        pv.addLayout(pf2)

        # Orientation (grasp angle) controls
        self.ori_combo = QComboBox()
        self.ori_combo.addItems(
            [
                "Grasp pitch (0=up, 90=horizontal, 135=45° below, 180=down)",
                "Keep current orientation",
                "Free (position only)",
                "Custom quaternion [w, x, y, z]",
                "Custom Euler RPY [roll, pitch, yaw] deg",
            ]
        )
        self.ori_combo.currentIndexChanged.connect(self._on_orientation_mode_changed)
        pv.addWidget(self.ori_combo)
        orow = QHBoxLayout()
        orow.addWidget(QLabel("pitch°"))
        self.pitch_spin = QDoubleSpinBox()
        self.pitch_spin.setRange(0.0, 180.0)
        self.pitch_spin.setSingleStep(5.0)
        self.pitch_spin.setValue(135.0)
        self.pitch_spin.setMinimumWidth(68)
        self.pitch_spin.setToolTip(
            "Angle of the gripper approach axis from straight UP: 0 = up, 90 = horizontal, 135 = 45° below horizontal, 180 = straight down."
        )
        orow.addWidget(self.pitch_spin)
        orow.addWidget(QLabel("yaw°"))
        self.yaw_spin = QDoubleSpinBox()
        self.yaw_spin.setRange(-180.0, 180.0)
        self.yaw_spin.setSingleStep(15.0)
        self.yaw_spin.setValue(0.0)
        self.yaw_spin.setMinimumWidth(68)
        self.yaw_spin.setToolTip(
            "Horizontal lean direction: 0 = +X forward, 90 = +Y left, 180 = -X back, -90 = -Y right."
        )
        orow.addWidget(self.yaw_spin)
        orow.addWidget(QLabel("roll°"))
        self.roll_spin = QDoubleSpinBox()
        self.roll_spin.setRange(-180.0, 180.0)
        self.roll_spin.setSingleStep(15.0)
        self.roll_spin.setValue(0.0)
        self.roll_spin.setMinimumWidth(68)
        self.roll_spin.setToolTip("Spin about the approach axis; 0 keeps the fingers opening horizontally.")
        orow.addWidget(self.roll_spin)
        pv.addLayout(orow)
        self.ori_custom = QLineEdit("0, 0, 0")
        self.ori_custom.setPlaceholderText("quaternion w, x, y, z  or  roll, pitch, yaw (degrees)")
        self.ori_custom.setVisible(False)
        pv.addWidget(self.ori_custom)
        self.ori_hint = muted("", wrap=True)
        pv.addWidget(self.ori_hint)

        brow = QHBoxLayout()
        self.ik_preview_btn = QPushButton("Preview IK (no motion)")
        self.ik_preview_btn.clicked.connect(self.preview_ik)
        brow.addWidget(self.ik_preview_btn)
        self.move_tcp_btn = QPushButton("Move TCP (IK)")
        self.move_tcp_btn.setObjectName("primary")
        self.move_tcp_btn.clicked.connect(self.move_tcp)
        brow.addWidget(self.move_tcp_btn)
        self.move_linear_btn = QPushButton("Move linear")
        self.move_linear_btn.setToolTip(
            "Straight-line TCP motion with orientation interpolation (IK at every waypoint)."
        )
        self.move_linear_btn.clicked.connect(self.move_linear)
        brow.addWidget(self.move_linear_btn)
        pv.addLayout(brow)
        self.ik_label = muted("IK: –", wrap=True)
        pv.addWidget(self.ik_label)
        lay.addWidget(pose_box)
        lay.addStretch(1)
        self._on_orientation_mode_changed(0)
        # Scrollable so the taller control panel stays fully usable on small screens.
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(w)
        return scroll

    # -- end-effector helpers ---------------------------------------------- #

    def _on_orientation_mode_changed(self, index: int) -> None:
        grasp = index == 0
        for w in (self.pitch_spin, self.yaw_spin, self.roll_spin):
            w.setEnabled(grasp)
        self.ori_custom.setVisible(index in (3, 4))
        if index == 0:
            self.ori_custom.setText("0, 0, 0")
            self.ori_hint.setText(
                "pitch = angle from straight UP: 0° up · 90° horizontal · 135° = 45° below horizontal · 180° straight down. "
                "yaw = lean direction in the XY plane: 0° +X forward · 90° +Y left · 180° −X back · −90° −Y right. "
                "roll spins the gripper about its approach axis (0 = fingers open horizontally)."
            )
        elif index == 3:
            self.ori_custom.setText("1, 0, 0, 0")
            self.ori_hint.setText("Quaternion [w, x, y, z] of the TCP frame in the base frame.")
        elif index == 4:
            self.ori_custom.setText("0, 90, 0")
            self.ori_hint.setText("Euler [roll, pitch, yaw] in degrees, intrinsic XYZ world frame (R = Rz·Ry·Rx).")
        elif index == 1:
            self.ori_hint.setText("Keeps the current TCP orientation while moving (slerped for Move linear).")
        elif index == 2:
            self.ori_hint.setText(
                "Position-only IK: orientation is unconstrained (solver picks a feasible one; Move linear keeps start orientation)."
            )

    def cartesian_args(self, *, for_linear: bool = False) -> dict[str, Any]:
        """Build tool arguments from the end-effector panel (shared by preview / move / move linear)."""
        args: dict[str, Any] = {k: float(sp.value()) for k, sp in self.pose_spins.items()}
        args["duration_s"] = float(self.ee_duration.value())
        mode = self.ori_combo.currentIndex()
        if mode == 0:
            args["approach_pitch_deg"] = float(self.pitch_spin.value())
            args["approach_yaw_deg"] = float(self.yaw_spin.value())
            args["roll_deg"] = float(self.roll_spin.value())
        elif mode == 1:
            args["keep_orientation"] = True
        elif mode == 2:
            args["keep_orientation"] = True if for_linear else False
        else:
            try:
                vals = [
                    float(v)
                    for v in self.ori_custom.text().replace("[", " ").replace("]", " ").replace(",", " ").split()
                ]
            except ValueError:
                vals = []
            if mode == 3 and len(vals) == 4:
                args["quaternion"] = vals
            elif mode == 4 and len(vals) == 3:
                args["euler_rpy_deg"] = vals
            else:
                raise ValueError("Expected 4 values (w, x, y, z) or 3 values (roll, pitch, yaw).")
        return args

    def _build_vla_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.addWidget(section_title("VLA delegation"))
        self.wam_status = muted("", wrap=True)
        lay.addWidget(self.wam_status)
        lay.addWidget(
            muted(
                "The VLA backend executes manipulation and reports when it has finished. Finishing is NOT success: "
                "inspect fresh observations (camera / segmentation) to verify the objective before completing tasks."
            )
        )
        lay.addWidget(QLabel("Task instruction"))
        self.vla_task = QLineEdit("pick up the red cube and place it in the green bin")
        lay.addWidget(self.vla_task)
        row = QHBoxLayout()
        row.addWidget(QLabel("Timeout (s)"))
        self.vla_timeout = QDoubleSpinBox()
        self.vla_timeout.setRange(1.0, 1800.0)
        self.vla_timeout.setValue(float(self.app.config.vla.max_duration_s))
        row.addWidget(self.vla_timeout)
        self.wam_act_btn = QPushButton("Execute")
        self.wam_act_btn.setObjectName("primary")
        self.wam_act_btn.clicked.connect(self.wam_act)
        row.addWidget(self.wam_act_btn)
        self.stop_wam_btn = QPushButton("Cancel")
        self.stop_wam_btn.setEnabled(False)
        self.stop_wam_btn.clicked.connect(self.stop_wam)
        row.addWidget(self.stop_wam_btn)
        lay.addLayout(row)
        self.vla_state_label = pill("idle", "pill")
        self.vla_state_label.setWordWrap(True)
        lay.addWidget(self.vla_state_label)
        self.vla_notice = muted("", wrap=True)
        lay.addWidget(self.vla_notice)
        lay.addWidget(QLabel("Execution record"))
        self.vla_output = code_view(min_height=200)
        lay.addWidget(self.vla_output, 1)
        return w

    # ------------------------------------------------------------------ #
    # Camera + segmentation
    # ------------------------------------------------------------------ #

    def refresh_all(self) -> None:
        self.refresh_cameras()
        self.refresh_perception_status()
        self.refresh_robot()
        self.refresh_wam_status()
        self.refresh_state()
        self._on_live_toggled(self.live_check.isChecked())

    def refresh_cameras(self) -> None:
        current = self.camera_combo.currentData()
        gen = int(getattr(self.app, "simulation_generation", 0))
        source_changed = gen != self._last_source_generation
        if source_changed:
            self._last_source_generation = gen
            self._preview_seq += 1
            self._preview_in_flight = False
            self._last_preview_image = None
            self.preview_label.setPixmap(QPixmap())
            self.preview_label.setText("Source changed — waiting for fresh frame…")
            self.preview_info.setText("")
            self.seg_table.setRowCount(0)
        self.camera_combo.blockSignals(True)
        self.camera_combo.clear()
        cams = self.app.cameras.list_cameras()
        for c in cams:
            rid = str(c.get("robot_id") or "")
            arm_tag = ""
            if "arm=" in rid:
                arm_tag = rid.split("arm=", 1)[1].split("&", 1)[0] + " · "
            elif rid and not rid.startswith("sim:"):
                arm_tag = rid.rsplit("/", 1)[-1] + " · "
            label = f"{c.get('alias') or c.get('display_name') or c['camera_id']}  ·  {arm_tag}{c.get('kind')}  ·  {c.get('width')}×{c.get('height')}"
            if not c.get("connected", False):
                label += "  (not connected)"
            self.camera_combo.addItem(label, c["camera_id"])
        if current is not None:
            idx = self.camera_combo.findData(current)
            if idx >= 0:
                self.camera_combo.setCurrentIndex(idx)
        self.camera_combo.blockSignals(False)
        if not cams:
            self.preview_label.setText(
                "No cameras available for the current robot.\nSelect a simulation robot or configure a USB camera in Source setup."
            )
            self.camera_hint.setText("")
        else:
            self.camera_hint.setText(
                "Camera names and IDs are configured in Source setup (or Configuration → Cameras)."
            )
        self._request_preview(force=True)

    def refresh_perception_status(self) -> None:
        st = self.app.perception.status()
        is_sam = bool(st.get("is_sam31"))
        model = st.get("model_id") or "?"
        if st.get("available") and is_sam:
            kind = "okPill"
            text = f"SAM 3.1 ready · {st.get('backend_kind')} · {'loaded' if st.get('loaded') else 'loads on first request'}"
            if st.get("last_latency_ms"):
                text += f" · last {st['last_latency_ms']} ms"
        elif st.get("available") and not is_sam:
            kind = "warnPill"
            text = f"Fallback / non-SAM provider active: {st.get('provider')} — {model}"
        else:
            kind = "dangerPill"
            text = f"Segmentation unavailable: {str(st.get('reason', ''))[:160]}"
        set_pill(self.perception_status, text, kind)
        self.seg_status.setText(
            f"Provider: {st.get('provider')} · model: {model} · configured: {st.get('configured_provider')}"
        )

    def _preview_camera(self) -> str | None:
        return self.camera_combo.currentData()

    def _on_live_toggled(self, checked: bool) -> None:
        if checked and self.camera_combo.count() > 0:
            interval = int(1000.0 / max(0.5, float(self.app.config.preset.ui_preview_fps)))
            self._preview_timer.start(max(80, interval))
            self._request_preview()
        else:
            self._preview_timer.stop()

    def _preview_tick(self) -> None:
        if self._preview_in_flight:
            return
        self._request_preview()

    def _on_camera_changed(self, *_args: Any) -> None:
        self._preview_key = None
        self._request_preview(force=True)

    def _request_preview(self, force: bool = False) -> None:
        if self.camera_combo.count() == 0:
            return
        if not force and not self.live_check.isChecked():
            return
        if self._preview_in_flight and not force:
            return
        camera = self._preview_camera()
        if camera is None:
            return
        mode = self.view_mode.currentText()
        gen = int(getattr(self.app, "simulation_generation", 0))
        key = (camera, mode, gen)
        if force and key != self._preview_key and not self._preview_in_flight:
            self.preview_label.setPixmap(QPixmap())
            self.preview_label.setText("Refreshing preview…")
        self._preview_key = key
        preview_w = int(self.app.config.preset.ui_preview_width)
        self._preview_seq += 1
        seq = self._preview_seq
        self._preview_in_flight = True

        def work() -> Any:
            if mode == "Depth":
                frame = self.app.cameras.capture(
                    camera, width=preview_w, depth=True, emit_event=False, include_pose=False
                )
                try:
                    if frame.depth is None:
                        return None, {"error": "depth not available for this camera (or disabled)"}
                    prev = depth_to_preview(frame.depth)
                    img = QImage(
                        np.ascontiguousarray(prev).data,
                        prev.shape[1],
                        prev.shape[0],
                        3 * prev.shape[1],
                        QImage.Format.Format_RGB888,
                    ).copy()
                    return img, {
                        "info": f"{camera} · depth {frame.depth.shape[1]}×{frame.depth.shape[0]} · {frame.metadata().get('depth_stats')}",
                        "key": (camera, mode, gen),
                    }
                finally:
                    frame.release()
            if mode == "Segmentation overlay":
                last = self.app.perception.last_result() or {}
                overlay = self.app.perception.last_overlay_path
                lgen = last.get("sim_generation")
                same_cam = str(last.get("camera") or "") in ("", str(camera)) or str(
                    last.get("camera_name") or ""
                ) == str(camera)
                if overlay and same_cam and (lgen is None or int(lgen) == gen):
                    img = QImage(overlay)
                    if not img.isNull():
                        return img, {
                            "info": f"composited SAM 3.1 overlay from current simulation · {overlay}",
                            "key": (camera, mode, gen),
                        }
                frame = self.app.cameras.capture(
                    camera, width=preview_w, depth=False, emit_event=False, include_pose=False
                )
                try:
                    prev = frame.rgb
                    img = QImage(
                        np.ascontiguousarray(prev).data,
                        prev.shape[1],
                        prev.shape[0],
                        3 * prev.shape[1],
                        QImage.Format.Format_RGB888,
                    ).copy()
                    return img, {
                        "info": f"{camera} · RGB {frame.width}×{frame.height} · run Segment for a composited overlay",
                        "key": (camera, mode, gen),
                    }
                finally:
                    frame.release()
            frame = self.app.cameras.capture(camera, width=preview_w, depth=False, emit_event=False, include_pose=False)
            try:
                rgb = frame.rgb
                img = QImage(
                    np.ascontiguousarray(rgb).data,
                    rgb.shape[1],
                    rgb.shape[0],
                    3 * rgb.shape[1],
                    QImage.Format.Format_RGB888,
                ).copy()
                return img, {
                    "info": f"{camera} · RGB {frame.width}×{frame.height} · render {frame.extra.get('render_ms', '?')} ms",
                    "key": (camera, mode, gen),
                }
            finally:
                frame.release()

        def done(result: Any) -> None:
            if seq != self._preview_seq:
                return
            self._preview_in_flight = False
            img, meta = result
            if meta.get("key") is None:
                meta["key"] = key
            if meta.get("error"):
                self.preview_info.setText(meta["error"])
                return
            if meta["key"] != (
                self._preview_camera(),
                self.view_mode.currentText(),
                int(getattr(self.app, "simulation_generation", 0)),
            ):
                return
            self._last_preview_image = img
            self.preview_label.setPixmap(
                QPixmap.fromImage(img).scaled(
                    self.preview_label.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
            self.preview_info.setText(str(meta.get("info", ""))[:160])

        def failed(msg: str) -> None:
            if seq != self._preview_seq:
                return
            self._preview_in_flight = False
            self.preview_info.setText(f"preview error: {msg[:100]}")

        self.runner.submit(work, done, failed)

    def _capture_to_dataset(self) -> None:
        camera = self._preview_camera()
        if not self.app.recorder.is_recording:
            self.seg_status.setText("Not recording an episode. Start recording in the Data view first.")
            return
        depth = bool(self.app.config.recording.record_depth)
        self.runner.submit(
            lambda: self.app.record_observation(camera, depth=depth),
            lambda res: self.seg_status.setText(f"Stored in episode {self.app.recorder.active_episode_id}: {res}"),
            lambda msg: self.seg_status.setText(f"Capture to dataset failed: {msg}"),
        )

    def run_segmentation(self) -> None:
        camera = self._preview_camera()
        if camera is None:
            self.seg_status.setText("No camera selected.")
            return
        prompts = [p.strip() for p in self.prompt_edit.text().split(",") if p.strip()]
        if not prompts:
            self.seg_status.setText("Enter at least one text prompt.")
            return
        self.segment_btn.setEnabled(False)
        self.seg_status.setText(f"Running {self.app.perception.provider_name} segmentation for {prompts} …")
        args = dict(
            camera=camera,
            prompts=prompts,
            box_threshold=float(self.box_thr.value()),
            mask_threshold=float(self.mask_thr.value()),
            max_masks=int(self.max_masks.value()),
            save_overlay=True,
            save_source=True,
            include_rle=False,
        )

        def done(res: dict[str, Any]) -> None:
            self.segment_btn.setEnabled(True)
            self._last_seg_result = res
            self.seg_status.setText(
                f"{res.get('provider')} · {res.get('model_id')} · {res.get('instance_count')} instance(s) · "
                f"{res.get('latency_ms', 0):.0f} ms · spatial: {'yes' if res.get('spatial_available') else 'no'}"
                + (f"\n{res.get('note')}" if res.get("note") else "")
            )
            self._fill_seg_table(res.get("instances", []))
            if res.get("overlay_path") and self.view_mode.currentText() == "Segmentation overlay":
                self._request_preview(force=True)
            self.refresh_perception_status()

        def failed(msg: str) -> None:
            self.segment_btn.setEnabled(True)
            self.seg_status.setText(f"Segmentation failed: {msg}")
            self.refresh_perception_status()

        self.runner.submit(lambda: self.app.segment(**args), done, failed)

    def _fill_seg_table(self, instances: list[dict[str, Any]]) -> None:
        rows = results_table_rows(instances)
        headers = ["Label", "Score", "BBox (px)", "Depth (m)", "Centroid camera (m)", "Centroid world (m)", "#"]
        vals = []
        for inst, row in zip(instances, rows):
            # results_table_rows order: id, label, score, bbox, depth, cam, world
            vals.append([row[1], row[2], row[3], row[4], row[5], row[6], row[0]])
        self.seg_table.setColumnCount(len(headers))
        self.seg_table.setHorizontalHeaderLabels(headers)
        self.seg_table.setRowCount(len(vals))
        for r, row in enumerate(vals):
            for c, v in enumerate(row):
                self.seg_table.setItem(r, c, QTableWidgetItem(str(v)))
        self.seg_table.resizeColumnsToContents()

    # ------------------------------------------------------------------ #
    # Robot panel
    # ------------------------------------------------------------------ #

    def _active_arm_id(self) -> str | None:
        data = self.arm_combo.currentData() if hasattr(self, "arm_combo") else None
        if data:
            return str(data)
        arms = self.app.list_arms() if hasattr(self.app, "list_arms") else []
        return str(arms[0]["arm_id"]) if arms else None

    def _active_robot(self) -> Any:
        arm = self._active_arm_id()
        if arm and hasattr(self.app, "get_robot"):
            try:
                return self.app.get_robot(arm)
            except Exception:
                pass
        return self.app.robot

    def _arm_arg(self, arm_id: str | None = None) -> dict[str, Any]:
        aid = arm_id or self._active_arm_id()
        return {"robot": aid} if aid else {}

    def refresh_arm_combo(self) -> None:
        current = self.arm_combo.currentData()
        snap = self.app.simulation_snapshot() if hasattr(self.app, "simulation_snapshot") else {}
        arms = snap.get("arms") or (self.app.list_arms() if hasattr(self.app, "list_arms") else [])
        self.arm_combo.blockSignals(True)
        self.arm_combo.clear()
        selected = 0
        for i, a in enumerate(arms):
            aid = str(a.get("arm_id", "main"))
            port = str(a.get("port") or "")
            name = str(a.get("slot_name") or "")
            state = "online" if a.get("connected") else "offline"
            label = f"{aid}" + (f" · {name}" if name else "") + (f" · {port}" if port else "") + f" · {state}"
            self.arm_combo.addItem(label, aid)
            self.arm_combo.setItemData(
                i,
                f"arm {aid}\nrobot_id: {a.get('robot_id', '')}\nport: {port or '-'}\n"
                f"device_id: {a.get('device_id', '') or '-'}",
                Qt.ItemDataRole.ToolTipRole,
            )
            if current is not None and aid == str(current):
                selected = i
        if arms:
            self.arm_combo.setCurrentIndex(selected)
        self.arm_combo.blockSignals(False)
        multi = len(arms) > 1
        self.arm_combo.setVisible(multi)
        self.arm_combo_label.setVisible(multi)

    def _on_arm_changed(self, *_args: Any) -> None:
        self.refresh_robot()
        self.refresh_state()

    def refresh_robot(self) -> None:
        self.refresh_arm_combo()
        robot = self._active_robot()
        if robot is None:
            self.robot_title.setText("No robot selected")
            self.robot_status.setText(
                self.app.robot_error or "Use Source setup to configure Simulation or Connected Robot (USB)."
            )
            return
        arms = self.app.list_arms() if hasattr(self.app, "list_arms") else []
        active_id = self._active_arm_id() or getattr(robot, "arm_id", "main")
        self.robot_title.setText(f"{robot.name}" + (f"  ·  arm {active_id}" if len(arms) > 1 else ""))
        info = robot.get_info()
        try:
            health = robot.health_check()
            health_msg = health.message
        except Exception as exc:
            health_msg = f"health unavailable: {exc}"
        estop = bool(getattr(robot, "estop_latched", False))
        self._limits = robot.get_joint_limits()
        for joint in ARM_JOINT_NAMES:
            lo, hi = self._limits.get(joint, (-180.0, 180.0))
            sl = self._sliders[joint]
            sl.blockSignals(True)
            sl.setRange(int(round(lo * 10)), int(round(hi * 10)))
            sl.blockSignals(False)
        transport = info.get("transport", "")
        status = (
            f"{'connected' if robot.is_connected else 'DISCONNECTED'} · health: {health_msg} · {transport}"
            f"{' · E-STOP LATCHED' if estop else ''}"
        )
        if len(arms) > 1:
            status += "\nRobot system: " + " · ".join(
                f"{a.get('arm_id')} ({'online' if a.get('connected') else 'offline'})" for a in arms
            )
        port = info.get("port") or ""
        if port:
            status += f"\nPort: {port}" + (f" · device {info.get('device_id')}" if info.get("device_id") else "")
        if info.get("kind") == "simulation":
            status += f"\nSimulation scene: {info.get('scene')} · physics dt {info.get('physics_timestep_s')} s · cameras: {', '.join(info.get('cameras', []))}"
        elif info.get("kind") == "hardware":
            status += "\n⚠ Physical arm: it falls when motors are disabled. Keep the workspace clear."
        self.robot_status.setText(status)
        if info.get("kind") == "hardware":
            self.robot_status.setStyleSheet(f"color: {theme.WARN};")
        else:
            self.robot_status.setStyleSheet("")
        self.sync_sliders_to_robot()

    def sync_sliders_to_robot(self) -> None:
        robot = self._active_robot()
        if robot is None or not robot.is_connected:
            return
        try:
            st = robot.get_state()
        except Exception:
            return
        for joint in ARM_JOINT_NAMES:
            v = int(round(st.joint_positions_deg.get(joint, 0.0) * 10))
            sl = self._sliders[joint]
            sl.blockSignals(True)
            sl.setValue(v)
            sl.blockSignals(False)
            self._slider_labels[joint].setText(f"{v / 10.0:.1f}°")
        g = self._sliders["gripper"]
        g.blockSignals(True)
        g.setValue(int(round(st.gripper_open_percent)))
        g.blockSignals(False)
        self._slider_labels["gripper"].setText(f"{g.value()} %")

    def _slider_changed(self, joint: str, value: int) -> None:
        self._slider_labels[joint].setText(f"{value / 10.0:.1f}°")

    def refresh_state(self) -> None:
        robot = self._active_robot()
        if robot is None or not robot.is_connected:
            self.tcp_label.setText("TCP: -")
            self.gripper_label.setText("Gripper: -")
            return
        try:
            st = robot.get_state()
        except Exception as exc:
            self.tcp_label.setText(f"State error: {exc}")
            return
        if st.tcp_pose is not None:
            p = st.tcp_pose.position
            self.tcp_label.setText(
                f"TCP: x {p[0]:.3f}  y {p[1]:.3f}  z {p[2]:.3f} m  ·  sim time {f'{st.sim_time:.2f}' if st.sim_time is not None else '-'} s"
            )
        else:
            self.tcp_label.setText(
                f"TCP: not reported · sim time {f'{st.sim_time:.2f}' if st.sim_time is not None else '-'} s"
            )
        self.gripper_label.setText(f"Gripper: {st.gripper_open_percent:.1f} %{' · E-STOP' if st.estop_latched else ''}")
        if self._sliders:
            for joint in ARM_JOINT_NAMES:
                lo, hi = self._limits.get(joint, (-180.0, 180.0))
                tip = f"current {st.joint_positions_deg.get(joint, 0.0):.2f}° (limits {lo:.1f}…{hi:.1f}°)"
                self._sliders[joint].setToolTip(tip)

    def apply_joint_targets(self) -> None:
        arm = self._active_arm_id()
        if self._active_robot() is None:
            return
        arm_arg = self._arm_arg(arm)
        positions = {j: self._sliders[j].value() / 10.0 for j in ARM_JOINT_NAMES}
        duration = float(self.move_duration.value())
        gripper = self._sliders["gripper"].value()
        self.motion_status.setText(f"Moving joints over {duration:.1f} s …")
        self.apply_joints_btn.setEnabled(False)

        def work() -> Any:
            res = self.app.call_tool(
                "move_to_joints",
                {**arm_arg, "positions": positions, "duration_s": duration, "timeout_s": max(20.0, duration + 10.0)},
                origin="ui",
            )
            if res.ok:
                gres = self.app.call_tool("set_gripper", {**arm_arg, "open_percent": float(gripper)}, origin="ui")
                return res, gres
            return res, None

        def done(result: Any) -> None:
            self.apply_joints_btn.setEnabled(True)
            res, gres = result
            if res.ok:
                d = res.data
                text = f"Joint move: {'reached' if d.get('reached') else 'partial'} — {d.get('message', '')}"
                if gres is not None:
                    text += f" · gripper: {gres.data.get('message', 'ok') if gres.ok else 'failed'}"
                self.motion_status.setText(text)
            else:
                self.motion_status.setText(f"Motion failed: {res.error}")
            self.refresh_state()

        def fail(msg: str) -> None:
            self.apply_joints_btn.setEnabled(True)
            self.motion_status.setText(f"Motion error: {msg}")

        self.runner.submit(work, done, fail)

    def _run_control_tool(self, name: str, args: dict[str, Any]) -> None:
        arm = self._active_arm_id()
        arms = self.app.list_arms() if hasattr(self.app, "list_arms") else []
        all_arms_safety = name in ("emergency_stop", "release_emergency_stop") and len(arms) > 1
        self.motion_status.setText(f"Running {name}{' on all robots' if all_arms_safety else ''} …")

        def work() -> Any:
            if all_arms_safety:
                results = []
                for a in arms:
                    aid = str(a.get("arm_id", "main"))
                    results.append((aid, self.app.call_tool(name, {**args, "robot": aid}, origin="ui")))
                return results
            return [(arm or "main", self.app.call_tool(name, {**self._arm_arg(arm), **args}, origin="ui"))]

        def done(results: Any) -> None:
            ok = all(r.ok for _, r in results)
            if ok:
                if all_arms_safety:
                    self.motion_status.setText(f"{name}: applied to all {len(results)} robots")
                else:
                    r = results[0][1]
                    extra = ""
                    if name == "emergency_stop":
                        extra = " ⚠ On hardware configured arms lose torque and may fall."
                    self.motion_status.setText(f"{name}: {r.data.get('message', 'ok')}{extra}")
            else:
                failed = [f"{aid}: {r.error}" for aid, r in results if not r.ok]
                self.motion_status.setText(f"{name} failed: " + "; ".join(failed))
            self.refresh_robot()
            self.refresh_state()

        def fail(msg: str) -> None:
            self.motion_status.setText(f"{name} error: {msg}")

        self.runner.submit(work, done, fail)

    def preview_ik(self) -> None:
        try:
            args = self.cartesian_args()
        except ValueError as exc:
            self.ik_label.setText(f"IK preview: {exc}")
            return
        args.pop("duration_s", None)
        args = {**self._arm_arg(), **args}
        self.ik_label.setText("Solving IK …")

        def done(res: Any) -> None:
            if not res.ok:
                self.ik_label.setText(f"IK preview failed: {res.error}")
                return
            d = res.data
            ori = d.get("orientation") or {}
            joints = ", ".join(f"{k.split('_')[0]}={v:.1f}" for k, v in (d.get("joint_positions_deg") or {}).items())
            self.ik_label.setText(
                f"IK preview (robot NOT moved): {'CONVERGED' if d.get('converged') else 'NOT CONVERGED'} · "
                f"pos err {d.get('position_error_m', 0) * 1000:.1f} mm · rot err {math.degrees(d.get('rotation_error_rad', 0)):.2f}° · "
                f"{d.get('iterations')} iterations\norientation: {ori.get('mode')} · approach dir {ori.get('approach_direction_world')} · "
                f"pitch {ori.get('approach_pitch_deg')}° yaw {ori.get('approach_yaw_deg')}°\njoints(deg): {joints}"
            )

        self.runner.submit(
            lambda: self.app.call_tool("solve_ik", args, origin="ui"),
            done,
            lambda msg: self.ik_label.setText(f"IK preview error: {msg}"),
        )

    def _ee_tool_done(self, label: str, res: Any) -> None:
        if res.ok:
            d = res.data
            ori = d.get("orientation") or {}
            extra = ""
            if "final_tcp_position_error_m" in d:
                extra += f" · TCP error {d.get('final_tcp_position_error_m', 0) * 1000:.1f} mm"
            if "waypoints" in d:
                extra += f" · {d.get('waypoints')} waypoints"
            self.motion_status.setText(
                f"{label}: {'reached' if d.get('reached') else 'NOT reached / incomplete'} — {d.get('message', '')}{extra} · "
                f"grasp pitch {ori.get('approach_pitch_deg')}° yaw {ori.get('approach_yaw_deg')}° dir {ori.get('approach_direction_world')}"
            )
            self.ik_label.setText(
                f"Target orientation: {ori.get('mode')} · approach direction {ori.get('approach_direction_world')} · quaternion {d.get('target_quaternion_wxyz')}"
            )
        else:
            self.motion_status.setText(
                f"{label} failed [{res.error.get('code') if isinstance(res.error, dict) else ''}]: {res.error}"
            )
        self.refresh_state()

    def move_tcp(self) -> None:
        try:
            args = self.cartesian_args()
        except ValueError as exc:
            self.motion_status.setText(f"Invalid orientation input: {exc}")
            return
        args = {**self._arm_arg(), **args}
        args["timeout_s"] = max(20.0, float(args.get("duration_s", 1.0)) + 10.0)
        self.motion_status.setText("Moving TCP via IK …")
        for b in (self.move_tcp_btn, self.move_linear_btn, self.ik_preview_btn):
            b.setEnabled(False)

        def done(res: Any) -> None:
            for b in (self.move_tcp_btn, self.move_linear_btn, self.ik_preview_btn):
                b.setEnabled(True)
            self._ee_tool_done("TCP move", res)

        def fail(msg: str) -> None:
            for b in (self.move_tcp_btn, self.move_linear_btn, self.ik_preview_btn):
                b.setEnabled(True)
            self.motion_status.setText(f"TCP move error: {msg}")

        self.runner.submit(lambda: self.app.call_tool("move_to_pose", args, origin="ui"), done, fail)

    def move_linear(self) -> None:
        try:
            args = self.cartesian_args(for_linear=True)
        except ValueError as exc:
            self.motion_status.setText(f"Invalid orientation input: {exc}")
            return
        args = {**self._arm_arg(), **args}
        args["timeout_s"] = max(20.0, float(args.get("duration_s", 1.0)) + 15.0)
        self.motion_status.setText("Planning and executing straight-line TCP motion …")
        for b in (self.move_tcp_btn, self.move_linear_btn, self.ik_preview_btn):
            b.setEnabled(False)

        def done(res: Any) -> None:
            for b in (self.move_tcp_btn, self.move_linear_btn, self.ik_preview_btn):
                b.setEnabled(True)
            self._ee_tool_done("Linear move", res)

        def fail(msg: str) -> None:
            for b in (self.move_tcp_btn, self.move_linear_btn, self.ik_preview_btn):
                b.setEnabled(True)
            self.motion_status.setText(f"Linear move error: {msg}")

        self.runner.submit(lambda: self.app.call_tool("move_linear", args, origin="ui"), done, fail)

    # ------------------------------------------------------------------ #
    # VLA panel
    # ------------------------------------------------------------------ #

    def refresh_wam_status(self) -> None:
        st = self.app.vla.status()
        is_smol = bool(st.get("is_smolvla"))
        if st.get("available"):
            kind = "okPill" if is_smol else "warnPill"
            label = "SmolVLA" if is_smol else f"{st.get('backend')} (NOT SmolVLA)"
            text = f"{label} · {st.get('kind')} · {'loaded' if st.get('loaded') else 'ready'}"
        else:
            kind = "dangerPill"
            text = f"VLA unavailable: {str(st.get('reason', ''))[:160]}"
        set_pill(self.wam_status, text, kind)
        self.wam_status.setToolTip(str(st.get("reason", "")))
        self.wam_act_btn.setEnabled(bool(st.get("available")) and self._vla_execution_id is None)

    def wam_act(self) -> None:
        task = self.vla_task.text().strip()
        if not task:
            self.vla_notice.setText("Enter a task instruction.")
            return
        timeout = float(self.vla_timeout.value())
        self.wam_act_btn.setEnabled(False)
        self.vla_notice.setText("Starting VLA execution …")

        def done(res: Any) -> None:
            if not res.ok:
                self.vla_notice.setText(f"Could not start: {res.error}")
                self.wam_act_btn.setEnabled(True)
                return
            self._vla_execution_id = res.data["execution_id"]
            self.stop_wam_btn.setEnabled(True)
            self._show_vla(res.data)
            self._vla_timer.start(300)

        self.runner.submit(
            lambda: self.app.call_tool("wam_act", {"task": task, "timeout_s": timeout, "wait": False}, origin="ui"),
            done,
            lambda msg: (self.vla_notice.setText(f"VLA error: {msg}"), self.wam_act_btn.setEnabled(True)),
        )

    def _poll_vla(self) -> None:
        if not self._vla_execution_id:
            self._vla_timer.stop()
            return
        try:
            ex = self.app.vla.get_execution(self._vla_execution_id)
        except Exception:
            self._vla_timer.stop()
            return
        self._show_vla(ex)
        if ex.get("finished"):
            self._vla_timer.stop()
            self._vla_execution_id = None
            self.stop_wam_btn.setEnabled(False)
            self.refresh_wam_status()

    def _show_vla(self, ex: dict[str, Any]) -> None:
        state = ex.get("state", "?")
        kind = (
            "okPill"
            if state == "succeeded"
            else ("dangerPill" if state in ("failed", "timed_out", "cancelled") else "warnPill")
        )
        progress = ex.get("progress", 0.0)
        set_pill(self.vla_state_label, f"{state} · progress {progress * 100:.0f}% · {ex.get('execution_id')}", kind)
        if ex.get("finished"):
            if ex.get("needs_verification"):
                self.vla_notice.setText(
                    "NOT VERIFIED YET — the backend finished, but success is not assumed. Capture a fresh camera image / "
                    "run segmentation to verify the objective before completing the task."
                )
            else:
                self.vla_notice.setText(f"Finished without success: {ex.get('message', '')}")
        else:
            self.vla_notice.setText(ex.get("message", "running …"))
        self.vla_output.setPlainText(json_pretty(ex, limit=40000))

    def stop_wam(self) -> None:
        if not self._vla_execution_id:
            return
        eid = self._vla_execution_id
        self.runner.submit(
            lambda: self.app.vla.cancel(eid),
            lambda ex: self._show_vla(ex),
            lambda msg: self.vla_notice.setText(f"Cancel error: {msg}"),
        )
