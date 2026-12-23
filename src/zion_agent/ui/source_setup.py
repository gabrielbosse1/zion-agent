"""Embedded non-blocking Source Setup panel: Simulation or Connected Robot (USB).

The panel is docked alongside the always-visible workspace (it never replaces
or locks the main UI); users can keep watching the live viewport while editing
source/robot/camera configuration.  It offers exactly two paths:

* **Simulation** – no camera/arm setup; the always-visible workspace stays
  bound to the one shared simulation instance.
* **Connected Robot (USB)** – configure **1 or 2 real ReBot B601-RS robots**
  with distinct IDs (arm namespaces) and ports (CAN interfaces), plus
  per-robot cameras with custom names and IDs.  **Save Setup** persists the
  roster in the shared ``hardware.usb_robots`` schema while the workspace
  stays visible/live.

All edits go through :meth:`HarnessApp.apply_source_setup` so persistence and
the shared multi-robot runtime (RobotSystem / per-arm selector) stay in sync.
The panel is embedded alongside the always-visible workspace and can be
collapsed/reopened; it never replaces or blocks the main UI.
"""

from __future__ import annotations

from typing import Any

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..config import RobotSlotConfig
from . import theme
from .widgets import TaskRunner, muted, section_title

_ROBOT_KIND = "rebot_b601_rs"


def _canonical_slot_id(arm_id: str, port: str, kind: str = _ROBOT_KIND) -> str:
    """Canonical per-robot adapter id (matches RobotRegistry._slot_robot_id)."""
    if str(kind or "").startswith("lerobot/"):
        rtype = str(kind).split("/", 1)[1]
        return f"hardware://lerobot/{rtype}?arm={arm_id}&port={port}"
    return f"hardware://rebot_b601_rs?arm={arm_id}&port={port}"


class SourceSetupView(QWidget):
    """Embedded setup panel for the two supported hardware/simulation sources."""

    setupApplied = pyqtSignal(dict)
    backRequested = pyqtSignal()

    def __init__(self, app: Any, runner: TaskRunner | None = None, parent: QWidget | None = None):
        super().__init__(parent)
        self.app = app
        self.runner = runner or TaskRunner(self)
        self.setObjectName("setupPage")
        self._busy = False
        self._can_go_back = False
        self._slot_kinds: dict[int, str] = {}
        self._build_ui()
        self.load_from_config()

    # ------------------------------------------------------------------ #
    # Layout
    # ------------------------------------------------------------------ #

    def _build_ui(self) -> None:
        self.setMinimumWidth(420)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 10, 14, 10)
        outer.setSpacing(8)

        head = QHBoxLayout()
        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        title = QLabel("Source Setup")
        title.setObjectName("panelTitle")
        title_col.addWidget(title)
        subtitle = muted(
            "Non-blocking setup panel: the workspace stays live alongside it so you can watch the "
            "viewport while you choose Simulation or Connected Robot (USB).",
            wrap=True,
        )
        title_col.addWidget(subtitle)
        head.addLayout(title_col, 1)
        self.back_btn = QPushButton("Collapse setup")
        self.back_btn.setObjectName("quiet")
        self.back_btn.setToolTip("Collapse the setup panel; the workspace stays visible.")
        self.back_btn.clicked.connect(self.backRequested.emit)
        self.back_btn.setVisible(True)
        self.collapse_btn = self.back_btn
        head.addWidget(self.back_btn, 0, Qt.AlignmentFlag.AlignTop)
        outer.addLayout(head)

        # Binary choice cards ------------------------------------------------
        choices = QHBoxLayout()
        choices.setSpacing(12)
        self.choice_usb = QPushButton("Connected Robot (USB)")
        self.choice_usb.setObjectName("setupChoice")
        self.choice_usb.setCheckable(True)
        self.choice_usb.setMinimumHeight(46)
        self.choice_usb.setToolTip("Physical ReBot B601-RS over USB-CAN; configure 1-2 robots and per-robot cameras.")
        self.choice_simulation = QPushButton("Simulation")
        self.choice_simulation.setObjectName("setupChoice")
        self.choice_simulation.setCheckable(True)
        self.choice_simulation.setMinimumHeight(46)
        self.choice_simulation.setToolTip(
            "Built-in MuJoCo simulation; skips camera/arm setup and uses the single shared simulation."
        )
        self._choice_group = QButtonGroup(self)
        self._choice_group.setExclusive(True)
        self._choice_group.addButton(self.choice_usb, 0)
        self._choice_group.addButton(self.choice_simulation, 1)
        self.choice_usb.clicked.connect(lambda: self._select_mode("usb"))
        self.choice_simulation.clicked.connect(lambda: self._select_mode("simulation"))
        choices.addWidget(self.choice_usb, 1)
        choices.addWidget(self.choice_simulation, 1)
        outer.addLayout(choices)

        self.choice_caption = muted("", wrap=True)
        outer.addWidget(self.choice_caption)

        self.mode_stack = QStackedWidget()
        outer.addWidget(self.mode_stack, 1)
        self.sim_page = self._build_simulation_page()
        self.usb_page = self._build_usb_page()
        self.mode_stack.addWidget(self.sim_page)
        self.mode_stack.addWidget(self.usb_page)

        self.status_label = muted("", wrap=True)
        self.status_label.setMinimumHeight(18)
        outer.addWidget(self.status_label)

    def _build_simulation_page(self) -> QWidget:
        card, lay = self._card()
        card.setMaximumHeight(300)
        lay.addWidget(section_title("Simulation"))
        lay.addWidget(
            muted(
                "No camera or arm setup is required. Zion Agent opens the normal workspace bound to "
                "the single running MuJoCo simulation instance shared by the robot tools, agent loop, "
                "Observer tab and viewer feeds.",
                wrap=True,
            )
        )
        row = QHBoxLayout()
        row.setSpacing(10)
        row.addWidget(QLabel("Scene"))
        self.sim_combo = QComboBox()
        self.sim_combo.setMinimumWidth(360)
        self.sim_combo.setToolTip("Simulation scene (one engine instance; switching replaces the active scene).")
        self.sim_combo.currentIndexChanged.connect(self._update_sim_detail)
        row.addWidget(self.sim_combo, 1)
        lay.addLayout(row)
        self.sim_detail = muted("", wrap=True)
        lay.addWidget(self.sim_detail)
        lay.addStretch(1)
        foot = QHBoxLayout()
        foot.addStretch(1)
        self.sim_open_btn = QPushButton("Open simulation")
        self.sim_open_btn.setObjectName("primary")
        self.sim_open_btn.setMinimumHeight(38)
        self.sim_open_btn.clicked.connect(self.open_simulation)
        foot.addWidget(self.sim_open_btn)
        lay.addLayout(foot)
        return self._wrap_scroll(card)

    def _build_usb_page(self) -> QWidget:
        card, lay = self._card()
        lay.addWidget(section_title("Connected Robot (USB)"))
        lay.addWidget(
            muted(
                "Configure 1 or 2 physical ReBot B601-RS robots (USB-CAN) with distinct IDs/ports and per-robot "
                "cameras (custom names + IDs). Save Setup persists the roster/mappings and opens the workspace.",
                wrap=True,
            )
        )
        warn = QLabel(
            "⚠ Physical arms: the B601-RS falls when motors are disabled or power is lost. "
            "Emergency stop removes torque on every configured robot. Keep the workspace clear."
        )
        warn.setWordWrap(True)
        warn.setStyleSheet(
            f"color: {theme.WARN}; padding: 5px 8px; border: 1px solid #6f5223; "
            "border-radius: 7px; background: #231d12;"
        )
        lay.addWidget(warn)

        rhead = QHBoxLayout()
        rhead.setSpacing(8)
        rhead.addWidget(section_title("Robots"))
        rhead.addStretch(1)
        rhead.addWidget(QLabel("Count"))
        self.robot_count_combo = QComboBox()
        self.robot_count_combo.addItem("1 robot", 1)
        self.robot_count_combo.addItem("2 robots", 2)
        self.robot_count_combo.setMinimumWidth(110)
        self.robot_count_combo.currentIndexChanged.connect(self._on_robot_count_changed)
        rhead.addWidget(self.robot_count_combo)
        lay.addLayout(rhead)

        self.robot_table = QTableWidget(0, 4)
        self.robot_table.setHorizontalHeaderLabels(
            ["Robot ID (arm)", "Display name", "Port / CAN interface", "Device ID (optional)"]
        )
        self.robot_table.verticalHeader().setVisible(False)
        self.robot_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.robot_table.setMinimumHeight(82)
        self.robot_table.setMaximumHeight(86)
        self.robot_table.verticalHeader().setDefaultSectionSize(26)
        self.robot_table.setMinimumWidth(0)
        self.robot_table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        rh = self.robot_table.horizontalHeader()
        rh.setMinimumSectionSize(42)
        rh.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        rh.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        rh.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        rh.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.robot_table.itemChanged.connect(self._on_robot_table_changed)
        lay.addWidget(self.robot_table)
        self.robot_hint = muted(
            "Unique robot IDs and distinct ports (1–2 robots; e.g. can0/can1 or /dev/serial/by-id/…).",
            wrap=True,
        )
        lay.addWidget(self.robot_hint)

        lay.addWidget(section_title("Cameras (assigned per robot)"))
        table_head = QHBoxLayout()
        table_head.setSpacing(6)
        self.add_camera_btn = QPushButton("Add camera")
        self.add_camera_btn.clicked.connect(lambda: self.add_camera_row())
        table_head.addWidget(self.add_camera_btn)
        self.remove_camera_btn = QPushButton("Remove")
        self.remove_camera_btn.setToolTip("Remove the selected camera row (or the last row if none is selected).")
        self.remove_camera_btn.clicked.connect(self.remove_selected_camera)
        table_head.addWidget(self.remove_camera_btn)
        self.discover_btn = QPushButton("Search for cameras")
        self.discover_btn.clicked.connect(self.discover_cameras)
        table_head.addWidget(self.discover_btn)
        table_head.addStretch(1)
        lay.addLayout(table_head)

        self.camera_table = QTableWidget(0, 5)
        self.camera_table.setHorizontalHeaderLabels(["Name", "Camera ID", "Serial (optional)", "Depth", "Robot"])
        self.camera_table.verticalHeader().setVisible(False)
        self.camera_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.camera_table.setMinimumHeight(140)
        self.camera_table.setMaximumHeight(152)
        self.camera_table.verticalHeader().setDefaultSectionSize(26)
        self.camera_table.setMinimumWidth(0)
        self.camera_table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        header = self.camera_table.horizontalHeader()
        header.setMinimumSectionSize(42)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        lay.addWidget(self.camera_table, 1)
        self.camera_hint = muted(
            "Inline edit; assign each camera to a robot. Camera names/IDs must be unique globally. USB 3.x preferred "
            "(USB 2.0 negotiates safe modes).",
            wrap=True,
        )
        lay.addWidget(self.camera_hint)
        lay.addStretch(1)
        foot = QHBoxLayout()
        self.usb_status = muted("", wrap=True)
        foot.addWidget(self.usb_status, 1)
        self.save_btn = QPushButton("Save Setup")
        self.save_btn.setToolTip(
            "Persist the robot roster, camera names/IDs and per-robot mappings. The workspace stays visible."
        )
        self.save_btn.setObjectName("primary")
        self.save_btn.setMinimumHeight(38)
        self.save_btn.clicked.connect(self.save_usb_setup)
        foot.addWidget(self.save_btn)
        lay.addLayout(foot)
        return self._wrap_scroll(card)

    @staticmethod
    def _card() -> tuple[QFrame, QVBoxLayout]:
        frame = QFrame()
        frame.setObjectName("setupCard")
        lay = QVBoxLayout(frame)
        lay.setContentsMargins(16, 12, 16, 12)
        lay.setSpacing(7)
        return frame, lay

    @staticmethod
    def _wrap_scroll(widget: QWidget) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        widget.setMinimumWidth(0)
        widget.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        scroll.setWidget(widget)
        return scroll

    # ------------------------------------------------------------------ #
    # State / config
    # ------------------------------------------------------------------ #

    def load_from_config(self) -> None:
        """Populate both paths from current config/registry without changing it."""
        self.status_label.setText("")
        self.usb_status.setText("")
        cfg = self.app.config
        setup = getattr(cfg, "source_setup", None)
        current_sim = ""
        if setup is not None and str(setup.simulation_id).startswith("sim://"):
            current_sim = setup.simulation_id
        elif str(cfg.robot).startswith("sim://"):
            current_sim = cfg.robot
        self.sim_combo.blockSignals(True)
        self.sim_combo.clear()
        for desc in self.app.list_robots():
            if desc.get("kind") == "simulation" and desc.get("available", True):
                self.sim_combo.addItem(desc.get("label", desc.get("robot_id")), desc.get("robot_id"))
        if current_sim:
            idx = self.sim_combo.findData(current_sim)
            if idx >= 0:
                self.sim_combo.setCurrentIndex(idx)
        else:
            idx = self.sim_combo.findData("sim://rebot_b601_rs/pick_place")
            if idx >= 0:
                self.sim_combo.setCurrentIndex(idx)
        self.sim_combo.blockSignals(False)
        self._update_sim_detail()

        # Robot roster (1 or 2 slots from canonical hardware.usb_robots).
        slots: list[RobotSlotConfig] = list(getattr(cfg.hardware, "usb_robots", []) or [])
        if not slots:
            slots = [
                RobotSlotConfig(
                    arm_id="main",
                    name="Main robot",
                    port=str(getattr(cfg.hardware, "rebot_port", "can0") or "can0"),
                    device_id="",
                    kind=_ROBOT_KIND,
                )
            ]
        slots = slots[:2]
        self.robot_table.blockSignals(True)
        self.robot_table.setRowCount(0)
        self._slot_kinds = {}
        for row, slot in enumerate(slots):
            self._insert_robot_row(
                row,
                arm_id=slot.arm_id,
                name=slot.name or slot.arm_id,
                port=slot.port,
                device_id=slot.device_id,
                kind=slot.kind or _ROBOT_KIND,
            )
        self.robot_table.blockSignals(False)
        self.robot_count_combo.blockSignals(True)
        self.robot_count_combo.setCurrentIndex(1 if len(slots) >= 2 else 0)
        self.robot_count_combo.blockSignals(False)

        by_canonical = {_canonical_slot_id(sl.arm_id, sl.port, sl.kind or _ROBOT_KIND): sl.arm_id for sl in slots}
        first_arm = slots[0].arm_id if slots else "main"
        self.camera_table.setRowCount(0)
        saved_rows = (
            [
                {
                    "name": e.name,
                    "camera_id": e.camera_id,
                    "serial": e.serial,
                    "type": e.type,
                    "options": e.options,
                    "depth": e.depth,
                    "arm_id": by_canonical.get(str(e.robot_id), str(e.robot_id) or first_arm),
                }
                for e in (getattr(setup, "usb_cameras", []) or [])
            ]
            if setup is not None
            else []
        )
        if not saved_rows:
            if len(slots) == 1:
                saved_rows = [
                    {
                        "name": "overhead",
                        "camera_id": "realsense:overhead",
                        "serial": "",
                        "depth": True,
                        "arm_id": first_arm,
                    },
                    {"name": "wrist", "camera_id": "realsense:wrist", "serial": "", "depth": True, "arm_id": first_arm},
                ]
            else:
                for sl in slots:
                    saved_rows.append(
                        {
                            "name": f"{sl.arm_id}_overhead",
                            "camera_id": f"realsense:{sl.arm_id}_overhead",
                            "serial": "",
                            "depth": True,
                            "arm_id": sl.arm_id,
                        }
                    )
                    saved_rows.append(
                        {
                            "name": f"{sl.arm_id}_wrist",
                            "camera_id": f"realsense:{sl.arm_id}_wrist",
                            "serial": "",
                            "depth": True,
                            "arm_id": sl.arm_id,
                        }
                    )
        for row in saved_rows:
            self._insert_camera_row(row)
        self._refresh_camera_robot_choices()

        mode = getattr(setup, "source", "simulation") if setup is not None else "simulation"
        if str(cfg.robot).startswith("hardware://") or mode == "usb":
            mode = "usb" if (setup is not None and setup.configured and setup.source == "usb") else "simulation"
        self._select_mode(mode)

    def _update_sim_detail(self) -> None:
        rid = self.sim_combo.currentData()
        if not rid:
            self.sim_detail.setText("No simulation scene is available.")
            return
        self.sim_detail.setText(
            f"Selected: {self.sim_combo.currentText()}\n"
            f"Source ID: {rid} — one shared MuJoCo engine/state for robot tools, agent loop, "
            "Observer tab and POV/OpenCode viewer."
        )

    def _select_mode(self, mode: str) -> None:
        usb = mode == "usb"
        self.choice_usb.setChecked(usb)
        self.choice_simulation.setChecked(not usb)
        self.mode_stack.setCurrentIndex(1 if usb else 0)
        self.choice_caption.setText(
            "Connected Robot (USB): configure 1-2 real ReBot B601-RS robots (distinct IDs/ports) and per-robot camera names/IDs, then Save Setup. The live workspace stays visible."
            if usb
            else "Simulation: no camera/arm setup — the workspace stays bound to the single shared MuJoCo simulation instance."
        )

    def set_can_go_back(self, allowed: bool) -> None:
        """Compatibility setter; the embedded panel's Collapse button is always available."""
        self._can_go_back = bool(allowed)
        self.back_btn.setVisible(True)

    # ------------------------------------------------------------------ #
    # Robot table
    # ------------------------------------------------------------------ #

    def _insert_robot_row(
        self, row: int, *, arm_id: str, name: str, port: str, device_id: str = "", kind: str = _ROBOT_KIND
    ) -> None:
        if self.robot_table.rowCount() <= row:
            self.robot_table.insertRow(row)
        values = [arm_id, name, port, device_id]
        for col, val in enumerate(values):
            self.robot_table.setItem(row, col, QTableWidgetItem(str(val)))
        self._slot_kinds[row] = kind

    def robot_rows(self) -> list[dict[str, Any]]:
        """Return editable robot slots (arm id, name, port, device id, kind, canonical id)."""
        rows: list[dict[str, Any]] = []
        for r in range(self.robot_table.rowCount()):

            def _text(c: int) -> str:
                it = self.robot_table.item(r, c)  # noqa: B023
                return it.text().strip() if it is not None else ""

            arm_id = _text(0)
            name = _text(1) or arm_id
            port = _text(2)
            device_id = _text(3)
            kind = self._slot_kinds.get(r, _ROBOT_KIND)
            rows.append(
                {
                    "arm_id": arm_id,
                    "name": name,
                    "port": port,
                    "device_id": device_id,
                    "kind": kind,
                    "robot_id": _canonical_slot_id(arm_id, port, kind) if arm_id and port else "",
                }
            )
        return rows

    def _on_robot_table_changed(self, *_args: Any) -> None:
        # Robot ids/ports changed: keep camera assignment combos and slot kinds aligned.
        if self.robot_table.signalsBlocked():
            return
        # Move kinds with row order if rows were not structurally changed.
        self._refresh_camera_robot_choices()

    def _on_robot_count_changed(self, index: int) -> None:
        count = 2 if index == 1 else 1
        self.set_robot_count(count)

    def set_robot_count(self, count: int) -> None:
        """Set the USB robot roster to 1 or 2 robots with distinct defaults."""
        count = 2 if int(count) >= 2 else 1
        self.robot_count_combo.blockSignals(True)
        self.robot_count_combo.setCurrentIndex(1 if count == 2 else 0)
        self.robot_count_combo.blockSignals(False)
        existing = self.robot_rows()
        self.robot_table.blockSignals(True)
        self.robot_table.setRowCount(0)
        self._slot_kinds = {}
        first = existing[0] if existing else {}
        if count == 2:
            arm1 = str(first.get("arm_id") or "left")
            if arm1 == "main":
                arm1 = "left"
            port1 = str(first.get("port") or "can0")
            self._insert_robot_row(
                0,
                arm_id=arm1,
                name=str(first.get("name") or "Left robot"),
                port=port1,
                device_id=str(first.get("device_id") or ""),
                kind=str(first.get("kind") or _ROBOT_KIND),
            )
            arm2 = str(existing[1]["arm_id"]) if len(existing) > 1 else "right"
            if arm2 == arm1:
                arm2 = "right" if arm1 != "right" else "left"
            port2 = str(existing[1]["port"]) if len(existing) > 1 else ("can1" if port1 != "can1" else "can2")
            if port2 == port1:
                port2 = "can1" if port1 != "can1" else "can2"
            self._insert_robot_row(
                1,
                arm_id=arm2,
                name=str(existing[1]["name"]) if len(existing) > 1 else "Right robot",
                port=port2,
                device_id=str(existing[1]["device_id"]) if len(existing) > 1 else "",
                kind=str(existing[1]["kind"]) if len(existing) > 1 else _ROBOT_KIND,
            )
            arm_ids = {arm1, arm2}
        else:
            arm1 = str(first.get("arm_id") or "main")
            if arm1 in ("left", "right"):
                arm1 = "main"
            self._insert_robot_row(
                0,
                arm_id=arm1,
                name=str(first.get("name") or "Main robot"),
                port=str(first.get("port") or "can0"),
                device_id=str(first.get("device_id") or ""),
                kind=str(first.get("kind") or _ROBOT_KIND),
            )
            arm_ids = {arm1}
        self.robot_table.blockSignals(False)
        # Remove camera rows assigned to robots no longer in the roster; then keep/refresh assignments.
        for r in range(self.camera_table.rowCount() - 1, -1, -1):
            combo = self.camera_table.cellWidget(r, 4)
            if isinstance(combo, QComboBox):
                cur = str(combo.currentData() or "")
                if cur and cur not in arm_ids:
                    self.camera_table.removeRow(r)
        self._refresh_camera_robot_choices()
        # When expanding to 2 robots, ensure the new robot has example camera rows.
        if count == 2 and len(arm_ids) == 2:
            for arm in sorted(arm_ids):
                if not any(r["arm_id"] == arm for r in self.camera_rows()):
                    self.add_camera_row(
                        name=f"{arm}_overhead", camera_id=f"realsense:{arm}_overhead", serial="", depth=True, arm_id=arm
                    )
                    self.add_camera_row(
                        name=f"{arm}_wrist", camera_id=f"realsense:{arm}_wrist", serial="", depth=True, arm_id=arm
                    )
        self._refresh_camera_robot_choices()

    # ------------------------------------------------------------------ #
    # Camera rows
    # ------------------------------------------------------------------ #

    def _insert_camera_row(self, data: dict[str, Any]) -> int:
        row = self.camera_table.rowCount()
        self.camera_table.insertRow(row)
        self.camera_table.setItem(row, 0, QTableWidgetItem(str(data.get("name") or "")))
        id_item = QTableWidgetItem(str(data.get("camera_id") or ""))
        id_item.setData(Qt.ItemDataRole.UserRole, {"type": data.get("type"), "options": data.get("options")})
        self.camera_table.setItem(row, 1, id_item)
        self.camera_table.setItem(row, 2, QTableWidgetItem(str(data.get("serial") or "")))
        chk = QCheckBox()
        chk.setChecked(bool(data.get("depth", True)))
        wrap = QWidget()
        hl = QHBoxLayout(wrap)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hl.addWidget(chk)
        self.camera_table.setCellWidget(row, 3, wrap)
        combo = QComboBox()
        combo.setMinimumWidth(96)
        combo.currentIndexChanged.connect(lambda *_, c=combo: c.setProperty("desired_arm_id", c.currentData()))
        self.camera_table.setCellWidget(row, 4, combo)
        arm = str(data.get("arm_id") or "")
        if not arm:
            robots = self.robot_rows()
            arm = robots[0]["arm_id"] if robots else ""
        combo.setProperty("desired_arm_id", arm)
        return row

    def add_camera_row(
        self,
        name: str = "",
        camera_id: str = "",
        serial: str = "",
        depth: bool = True,
        robot_id: str | None = None,
        arm_id: str | None = None,
        device_type: str = "realsense",
        options: dict[str, Any] | None = None,
        **_kwargs: Any,
    ) -> int:
        """Append an editable camera row and return its index (assigned to a robot)."""
        desired = arm_id or robot_id
        row = self._insert_camera_row(
            {
                "name": name,
                "camera_id": camera_id,
                "serial": serial,
                "depth": depth,
                "arm_id": desired or "",
                "type": device_type,
                "options": options or {},
            }
        )
        self._refresh_camera_robot_choices()
        return row

    def _refresh_camera_robot_choices(self) -> None:
        robots = self.robot_rows()
        ids = [r["arm_id"] for r in robots if r["arm_id"]]
        labels = {r["arm_id"]: f"{r['arm_id']} ({r['port']})" if r.get("port") else r["arm_id"] for r in robots}
        for row in range(self.camera_table.rowCount()):
            combo = self.camera_table.cellWidget(row, 4)
            if not isinstance(combo, QComboBox):
                continue
            desired = str(combo.currentData() or combo.property("desired_arm_id") or "")
            combo.blockSignals(True)
            combo.clear()
            for aid in ids:
                combo.addItem(labels.get(aid, aid), aid)
            if desired in ids:
                combo.setCurrentIndex(ids.index(desired))
            elif ids:
                combo.setCurrentIndex(0)
            combo.blockSignals(False)

    def remove_selected_camera(self) -> None:
        rows = sorted({i.row() for i in self.camera_table.selectionModel().selectedRows()}, reverse=True)
        if not rows and self.camera_table.rowCount():
            rows = [self.camera_table.rowCount() - 1]
        for r in rows:
            self.camera_table.removeRow(r)

    def camera_rows(self) -> list[dict[str, Any]]:
        """Return editable camera rows including per-robot assignment."""
        robots = {r["arm_id"]: r for r in self.robot_rows()}
        rows: list[dict[str, Any]] = []
        for r in range(self.camera_table.rowCount()):

            def _text(col: int) -> str:
                item = self.camera_table.item(r, col)  # noqa: B023
                return item.text().strip() if item is not None else ""

            wrap = self.camera_table.cellWidget(r, 3)
            depth = True
            if wrap is not None:
                chk = wrap.findChild(QCheckBox)
                depth = bool(chk.isChecked()) if chk is not None else True
            combo = self.camera_table.cellWidget(r, 4)
            arm_id = str(combo.currentData() or "") if isinstance(combo, QComboBox) else ""
            if not arm_id and len(robots) == 1:
                arm_id = next(iter(robots))
            slot = robots.get(arm_id, {})
            id_item = self.camera_table.item(r, 1)
            device = (id_item.data(Qt.ItemDataRole.UserRole) if id_item is not None else None) or {}
            rows.append(
                {
                    "type": device.get("type") or "realsense",
                    "options": device.get("options") or {},
                    "name": _text(0),
                    "camera_id": _text(1),
                    "serial": _text(2),
                    "depth": depth,
                    "enabled": True,
                    "arm_id": arm_id,
                    "assigned_arm_id": arm_id,
                    "robot_id": slot.get("robot_id", ""),
                }
            )
        return rows

    def discover_cameras(self) -> None:
        """Search for cameras of every type and add a row for each new one."""
        self.usb_status.setText("Searching for cameras…")

        def work() -> dict[str, Any]:
            return self.app.cameras.discover(rs_module=getattr(self.app, "_rs_module", None))

        def done(res: dict[str, Any]) -> None:
            existing = {r["camera_id"] for r in self.camera_rows()}
            robots = self.robot_rows()
            default_arm = robots[0]["arm_id"] if robots else ""
            for cam in res["cameras"]:
                if cam["camera_id"] in existing:
                    continue
                prefix = f"{default_arm}_" if default_arm else ""
                name = f"{prefix}camera_{self.camera_table.rowCount() + 1}"
                self.add_camera_row(**{**cam, "name": name, "arm_id": default_arm, "device_type": cam["type"]})
            names = ", ".join(c["name"] for c in res["cameras"])
            text = f"Found {len(res['cameras'])}: {names}." if names else "No camera found."
            self.usb_status.setText(" ".join([text, *res["problems"]]))

        self.runner.submit(work, done, lambda msg: self.usb_status.setText(f"Discovery failed: {msg}"))

    # ------------------------------------------------------------------ #
    # Apply / save
    # ------------------------------------------------------------------ #

    def _set_busy(self, busy: bool, text: str = "") -> None:
        self._busy = busy
        self.sim_open_btn.setEnabled(not busy)
        self.save_btn.setEnabled(not busy)
        if text:
            self.status_label.setText(text)

    def open_simulation(self) -> None:
        """Skip camera/arm setup and enter the workspace bound to the single simulation."""
        if self._busy:
            return
        rid = self.sim_combo.currentData() or "sim://rebot_b601_rs/pick_place"
        self._set_busy(True, f"Starting simulation {rid} …")

        def done(result: dict[str, Any]) -> None:
            self._set_busy(False)
            if not result.get("ok"):
                self.status_label.setText(f"Could not start simulation: {result.get('error')}")
                return
            self.status_label.setText("Simulation ready — workspace stays live.")
            self.setupApplied.emit(result)

        def failed(msg: str) -> None:
            self._set_busy(False, f"Simulation setup error: {msg}")

        self.runner.submit(
            lambda: self.app.apply_source_setup("simulation", simulation_id=rid, save=True),
            done,
            failed,
        )

    def save_usb_setup(self) -> None:
        """Validate robot roster + per-robot camera names/IDs, persist and exit editing mode."""
        if self._busy:
            return
        self._refresh_camera_robot_choices()
        robots = self.robot_rows()
        if not robots or len(robots) > 2:
            self.usb_status.setText("Configure 1 or 2 robots before saving.")
            return
        arm_ids = [r["arm_id"] for r in robots]
        ports = [r["port"] for r in robots]
        if any(not a for a in arm_ids) or any(not p for p in ports):
            self.usb_status.setText("Every robot needs an ID and a port/CAN interface.")
            return
        if len(set(arm_ids)) != len(arm_ids):
            self.usb_status.setText("Robot IDs must be unique.")
            return
        if len(set(ports)) != len(ports):
            self.usb_status.setText("Robot ports must be distinct.")
            return
        rows = [r for r in self.camera_rows() if r["name"] or r["camera_id"] or r["serial"]]
        if not rows:
            self.usb_status.setText("Add at least one camera with a name and ID before saving.")
            return
        ids = [r["camera_id"] for r in rows]
        names = [r["name"].lower() for r in rows]
        if any(not r["camera_id"] for r in rows) or any(not r["name"] for r in rows):
            self.usb_status.setText("Every camera needs both a name and an ID.")
            return
        if any(not r["arm_id"] for r in rows):
            self.usb_status.setText("Assign every camera to one of the configured robot IDs.")
            return
        if len(set(ids)) != len(ids):
            self.usb_status.setText("Camera IDs must be unique.")
            return
        if len(set(names)) != len(names):
            self.usb_status.setText("Camera names must be unique.")
            return
        self._set_busy(True, "Saving setup and applying cameras …")
        self.usb_status.setText("Connecting configured robots/cameras and saving …")

        def done(result: dict[str, Any]) -> None:
            self._set_busy(False)
            if not result.get("ok"):
                msg = str(result.get("error") or "could not save setup")
                self.usb_status.setText(msg)
                self.status_label.setText(f"Setup not saved: {msg}")
                return
            warnings = result.get("warnings") or []
            note = f"Setup saved ({len(result.get('robots') or robots)} robot(s))."
            if warnings:
                note += " Warnings: " + "; ".join(str(w) for w in warnings[:3])
            self.usb_status.setText(note)
            self.status_label.setText(note)
            self.setupApplied.emit(result)

        def failed(msg: str) -> None:
            self._set_busy(False)
            self.usb_status.setText(f"Save failed: {msg}")

        self.runner.submit(
            lambda: self.app.apply_source_setup(
                "usb",
                usb_robot_id="hardware://rebot_b601_rs",
                usb_robots=robots,
                usb_cameras=rows,
                save=True,
            ),
            done,
            failed,
        )
