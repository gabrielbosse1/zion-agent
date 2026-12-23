"""Settings of one physical robot: its type, port, limits and model."""

from __future__ import annotations

import math
from typing import Any

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLineEdit,
    QPushButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..robots.calibration import B601_KIND, LEROBOT_KIND, lerobot_type
from ..robots.lerobot_adapter import LEROBOT_ROBOTS, needs_port
from ..robots.registry import discover_usb_devices
from ..robots.urdf_catalog import ARM_MODELS
from .option_form import OptionForm
from .widgets import TaskRunner, form_layout, muted, pill, section_title

KNOWN_NAMES = {
    B601_KIND: "reBot B601 (CAN)",
    "lerobot/so100_follower": "SO-100",
    "lerobot/so101_follower": "SO-101",
    "lerobot/koch_follower": "Koch",
    "lerobot/omx_follower": "OMX",
    "lerobot/openarm_follower": "OpenArm",
    "lerobot/yam_follower": "YAM",
    "lerobot/metal_follower": "Metal",
}
# LeRobot types that are two arms in one. Here each arm is its own robot, with its own calibration.
TWO_ARMS = "bi_"


def pose_text(pose: dict[str, float]) -> str:
    """``{"elbow_flex": 90.0}`` as a person types it: ``elbow_flex 90``."""
    return ", ".join(f"{joint} {value:g}" for joint, value in pose.items())


def parse_pose(text: str) -> dict[str, float]:
    """The reverse of :func:`pose_text`. Raises ``ValueError`` with an explanation."""
    pose = {}
    for part in filter(None, (p.strip() for p in text.split(","))):
        name, _, number = part.replace("=", " ").rpartition(" ")
        try:
            pose[name.strip()] = float(number)
        except ValueError:
            name = ""
        if not name.strip() or not math.isfinite(pose[name.strip()]):
            raise ValueError(f"Write the start pose as joint names with angles, such as elbow_flex 90. Not: {part}")
    return pose


def kind_name(kind: str) -> str:
    """What a person calls a robot kind."""
    kind = f"{LEROBOT_KIND}{lerobot_type(kind)}" if lerobot_type(kind) else kind
    spec = LEROBOT_ROBOTS.get(lerobot_type(kind))
    return KNOWN_NAMES.get(kind) or (spec.label if spec else "") or kind.removeprefix(LEROBOT_KIND).replace("_", " ")


class RobotSetup(QWidget):
    """Edits one row of ``hardware.usb_robots``."""

    saveRequested = pyqtSignal(dict)
    removeRequested = pyqtSignal(str)

    def __init__(self, app: Any, runner: TaskRunner, parent: QWidget | None = None):
        super().__init__(parent)
        self.app, self.runner = app, runner
        self.arm = ""  # empty while a new robot is added
        self._types: dict[str, Any] = {}
        self._options: dict[str, Any] = {}
        self._shown: tuple[Any, ...] = ()
        self._build()

    def _build(self) -> None:
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 12, 0, 0)
        box.setSpacing(12)
        self.locked = muted("Disconnect the robots to change their setup.")
        box.addWidget(self.locked)
        self.fields = QWidget()
        self.fields.setMaximumWidth(640)
        box.addWidget(self.fields)
        inner = QVBoxLayout(self.fields)
        inner.setContentsMargins(0, 0, 0, 0)
        inner.setSpacing(8)
        self.form = form = form_layout()
        inner.addLayout(form)
        self.arm_edit = QLineEdit()
        self.arm_edit.setPlaceholderText("left")
        self.arm_edit.setToolTip(
            "A short name that the agent uses, such as left. It cannot change later: the calibration belongs to it."
        )
        form.addRow("Name for the agent", self.arm_edit)
        self.name_edit = QLineEdit()
        form.addRow("Label", self.name_edit)
        self.kind = QComboBox()
        self.kind.currentIndexChanged.connect(self._kind_changed)
        form.addRow("Type", self.kind)
        self.port_row = row = QHBoxLayout()
        self.port = QComboBox()
        self.port.setAccessibleName("Port")
        self.port.setEditable(True)
        self.port.setMinimumWidth(280)
        self.port.setToolTip(
            "Choose the port by its device name where there is one: it stays the same after replugging."
        )
        row.addWidget(self.port, 1)
        search = QPushButton("Search again")
        search.clicked.connect(self.search_ports)
        row.addWidget(search)
        form.addRow("Port", row)
        self.port_hint = muted("")
        form.addRow("", self.port_hint)

        inner.addWidget(section_title("Limits"))
        form = form_layout()
        inner.addLayout(form)
        self.speed = QDoubleSpinBox()
        self.speed.setRange(0.0, 360.0)
        self.speed.setSuffix(" °/s")
        self.speed.setSpecialValueText("Same as every robot")
        self.speed.setToolTip("Can only be lower than the limit for every robot in the settings")
        form.addRow("Highest speed", self.speed)
        self.gripper_width = QDoubleSpinBox()
        self.gripper_width.setRange(0.0, 0.5)
        self.gripper_width.setDecimals(3)
        self.gripper_width.setSingleStep(0.005)
        self.gripper_width.setSuffix(" m")
        self.gripper_width.setSpecialValueText("Unknown")
        form.addRow("Gripper opening", self.gripper_width)

        # Only shown when this robot needs something from the person to move its tool point.
        self.model_hint = muted("")
        inner.addWidget(self.model_hint)
        self.confirmed = QCheckBox("I moved each joint and the model matches this arm")
        self.confirmed.setToolTip(
            "Moving the tool point uses the model. Where nobody documents that it matches the arm, a person has to "
            "check: move each joint a little and compare the direction and the angle."
        )
        inner.addWidget(self.confirmed)

        self.options_title = section_title("LeRobot options")
        inner.addWidget(self.options_title)
        self.options_hint = muted("")
        inner.addWidget(self.options_hint)
        self.options = OptionForm()
        inner.addWidget(self.options)

        self.advanced_button = QToolButton()
        self.advanced_button.setText("Advanced")
        self.advanced_button.setCheckable(True)
        self.advanced_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.advanced_button.toggled.connect(self._show_advanced)
        inner.addWidget(self.advanced_button)
        self.advanced = QWidget()
        inner.addWidget(self.advanced)
        form = form_layout()
        self.advanced.setLayout(form)
        self.start_pose = QLineEdit()
        self.start_pose.setPlaceholderText("Only for robots that report no position")
        self.start_pose.setToolTip(
            "Some motors cannot say where they are. Enter the angles of a pose, such as shoulder_pan 0, elbow_flex 90, "
            "and put the arm in that pose every time before you connect it."
        )
        form.addRow("Start pose", self.start_pose)
        row = QHBoxLayout()
        self.urdf = QLineEdit()
        self.urdf.setAccessibleName("URDF file")
        self.urdf.setPlaceholderText("Replaces the robot's own model")
        row.addWidget(self.urdf, 1)
        choose = QPushButton("Choose file")
        choose.clicked.connect(self._choose_urdf)
        row.addWidget(choose)
        form.addRow("URDF file", row)
        self.tip = QLineEdit()
        self.tip.setPlaceholderText("Name of the last link")
        form.addRow("Tool link", self.tip)
        row = QHBoxLayout()
        self.offset = []
        for text in ("X", "Y", "Z"):
            spin = QDoubleSpinBox()
            spin.setRange(-1.0, 1.0)
            spin.setDecimals(4)
            spin.setSingleStep(0.005)
            spin.setPrefix(f"{text} ")
            spin.setAccessibleName(f"Tool offset {text}")
            spin.setSuffix(" m")
            self.offset.append(spin)
            row.addWidget(spin)
        form.addRow("Tool offset", row)
        self._show_advanced(False)
        # A confirmation belongs to one model of one robot.
        self.kind.activated.connect(self._model_changed)
        self.urdf.textChanged.connect(self._model_changed)
        self.tip.textChanged.connect(self._model_changed)

        self.problem = pill("", "dangerPill")
        self.problem.setWordWrap(True)
        self.problem.hide()
        inner.addWidget(self.problem)
        row = QHBoxLayout()
        self.save_button = QPushButton("Save robot")
        self.save_button.setObjectName("primary")
        self.save_button.clicked.connect(self.save)
        row.addWidget(self.save_button)
        self.remove_button = QPushButton("Remove robot")
        self.remove_button.setToolTip("The calibration stays on this computer, for when you add the robot again.")
        self.remove_button.clicked.connect(lambda: self.removeRequested.emit(self.arm))
        row.addWidget(self.remove_button)
        row.addStretch(1)
        inner.addLayout(row)
        box.addStretch(1)

    def _show_advanced(self, shown: bool) -> None:
        self.advanced.setVisible(shown)
        self.advanced_button.setArrowType(Qt.ArrowType.DownArrow if shown else Qt.ArrowType.RightArrow)

    def _model_changed(self, *_args: Any) -> None:
        self.confirmed.setChecked(False)
        self._kind_changed()

    def _choose_urdf(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Choose the URDF of this robot", "", "Robot models (*.urdf *.xml)")
        if path:
            self.urdf.setText(path)

    # -- showing a robot ------------------------------------------------------- #

    def show_robot(self, slot: Any, *, connected: bool) -> None:
        """Show a configured robot. What was typed stays while the robot has not changed."""
        self.locked.setVisible(connected)
        self.fields.setEnabled(not connected)
        shown = (slot.arm_id, repr(slot))
        if shown == self._shown:
            return
        self._shown = shown
        self._fill(slot)
        self.arm = slot.arm_id
        self.arm_edit.setEnabled(False)
        self.remove_button.show()

    def show_new(self, slot: Any) -> None:
        """An empty form for a robot that is not in the setup yet."""
        self._shown = ()
        self.locked.hide()
        self.fields.setEnabled(True)
        self._fill(slot)
        self.arm = ""
        self.arm_edit.setEnabled(True)
        self.remove_button.hide()
        self.arm_edit.setFocus()

    def _fill(self, slot: Any) -> None:
        self.show_problem("")
        self.arm_edit.setText(slot.arm_id)
        self.name_edit.setText(slot.name if slot.name != slot.arm_id else "")
        self._options = dict(slot.options)
        self._fill_kinds(slot.kind)
        self.search_ports(chosen=slot.port, device=slot.device_id)
        self.speed.setValue(float(slot.safety.get("max_velocity_deg_s", 0.0) or 0.0))
        self.gripper_width.setValue(slot.gripper_max_width_m)
        self.urdf.setText(slot.urdf_path)
        self.tip.setText(slot.urdf_tip)
        for spin, value in zip(self.offset, slot.tool_offset_m):
            spin.setValue(value)
        self.confirmed.setChecked(slot.model_confirmed)
        self.start_pose.setText(pose_text(slot.start_pose_deg))
        self.advanced_button.setChecked(bool(slot.urdf_path or slot.start_pose_deg or any(slot.tool_offset_m)))

    def _fill_kinds(self, chosen: str) -> None:
        name = lerobot_type(chosen)
        chosen = f"{LEROBOT_KIND}{name}" if name else chosen
        kinds = dict(KNOWN_NAMES)
        for other in self._types:
            spec = LEROBOT_ROBOTS.get(other)
            if not other.startswith(TWO_ARMS) and (spec is None or spec.supported):
                kinds.setdefault(f"{LEROBOT_KIND}{other}", spec.label if spec else other.replace("_", " "))
        kinds.setdefault(chosen, kind_name(chosen))
        self.kind.blockSignals(True)
        self.kind.clear()
        for kind, text in kinds.items():
            self.kind.addItem(text, kind)
        self.kind.setCurrentIndex(self.kind.findData(chosen))
        self.kind.blockSignals(False)
        self._kind_changed()

    def _kind_changed(self, *_args: Any) -> None:
        kind = self.kind.currentData() or ""
        name = lerobot_type(kind)
        for widget in (self.options_title, self.options_hint, self.options):
            widget.setVisible(bool(name))
        model = ARM_MODELS.get(name) or ARM_MODELS.get(f"{name}/left")
        own_file = bool(self.urdf.text().strip())
        built_in = not name or name == "rebot_b601_follower"
        on_port = self._on_port(name)
        self.form.setRowVisible(self.port_row, on_port)
        self.form.setRowVisible(self.port_hint, on_port)
        if own_file:
            text = "Compare your URDF with the arm before the robot may move to positions."
        elif built_in or (model is not None and model.confirmed):
            text = ""
        elif model is None:
            text = "This robot moves joint by joint. To move it to positions, add its URDF under Advanced."
        else:
            text = "Nobody documents that the angles of this robot's model match. Compare it with your arm. "
            text += model.note
        self.model_hint.setText(text.strip())
        self.model_hint.setVisible(bool(text))
        self.confirmed.setVisible(bool(name) and bool(text) and (own_file or model is not None))
        if name:
            self._show_options(name)

    def _on_port(self, name: str) -> bool:
        """Whether this type has a port at all. Robots on the network have an address among their options."""
        if name in self._types:
            return any(o["name"] == "port" for o in self._types[name]["options"])
        return not name or name not in LEROBOT_ROBOTS or needs_port(name)

    def _show_options(self, name: str) -> None:
        if name in self._types:
            spec = LEROBOT_ROBOTS.get(name)
            note = f"{spec.note} " if spec and spec.note else ""
            self.options_hint.setText(f"{note}Empty fields use LeRobot's own values.")
            self.options.set_options(self._types[name]["options"], self._options, skip=("port",))
            return
        if self._types:
            self.options_hint.setText(f"The installed LeRobot does not have {name}. Its driver may be missing.")
            self.options.set_options([], {})
            return
        self.options.set_options([], {})
        self.options_hint.setText("Asking LeRobot for its robots")

        def done(types: dict[str, Any]) -> None:
            self._types = types
            self._fill_kinds(self.kind.currentData())

        def failed(message: str) -> None:
            self.options_hint.setText(f"LeRobot could not list its options. {message.split(': ', 1)[-1]}")

        self.runner.submit(self.app.lerobot_robot_types, done, failed)

    def search_ports(self, _checked: bool = False, *, chosen: str = "", device: str = "") -> None:
        """List the serial and CAN ports of this computer. No port is opened."""
        current = chosen or self.port.currentText()
        found = discover_usb_devices(self.app.config.hardware.usb_discovery_paths)
        self.port.clear()
        for one in found:
            text = one.path if one.kind == "can" or one.device_id in ("", one.path.rsplit("/", 1)[-1]) else ""
            self.port.addItem(text or f"{one.path} ({one.device_id})", one)
            if (device and one.device_id == device) or (not device and one.path == current):
                current = self.port.itemText(self.port.count() - 1)
        self.port.setCurrentText(current)
        self.port_hint.setText("" if found else "No serial or CAN port found. Check the cable, or type the port.")

    # -- saving ----------------------------------------------------------------- #

    def values(self) -> dict[str, Any]:
        """The robot in the form, as a row of ``hardware.usb_robots``.

        Raises:
            ValueError: Something is missing. The message says what.
        """
        arm = self.arm or self.arm_edit.text().strip()
        if not arm:
            raise ValueError("Give the robot a name, such as left.")
        port, device = self.port.currentText().strip(), ""
        index = self.port.findText(port)
        if index >= 0:
            one = self.port.itemData(index)
            port, device = one.path, one.device_id if one.kind == "serial" else ""
        kind = self.kind.currentData()
        if not self._on_port(lerobot_type(kind)):
            port, device = "", ""
        elif not port:
            raise ValueError("Choose the port the robot is connected to.")
        before = next((s for s in self.app.config.hardware.usb_robots if s.arm_id == arm), None)
        if before is not None and lerobot_type(before.kind) == lerobot_type(kind) != "":
            kind = before.kind  # a short name such as lerobot/so101 is the same robot
        if index < 0 and before is not None and before.port == port:
            device = before.device_id  # unplugged now, but the same port as before
        safety = dict(before.safety) if before is not None else {}
        safety.pop("max_velocity_deg_s", None)
        if self.speed.value():
            safety["max_velocity_deg_s"] = self.speed.value()
        name = lerobot_type(kind)
        options = {} if not name else (self.options.values() if name in self._types else self._options)
        if self.urdf.text().strip() and not self.tip.text().strip():
            raise ValueError("Enter the name of the tool link in your URDF file, under Advanced.")
        return {
            "arm_id": arm,
            "name": self.name_edit.text().strip(),
            "kind": kind,
            "port": port,
            "device_id": device,
            "safety": safety,
            "gripper_max_width_m": self.gripper_width.value(),
            "urdf_path": self.urdf.text().strip(),
            "urdf_tip": self.tip.text().strip(),
            "tool_offset_m": [round(s.value(), 4) for s in self.offset],
            "model_confirmed": self.confirmed.isChecked(),
            "start_pose_deg": parse_pose(self.start_pose.text()),
            "options": options,
        }

    def save(self) -> None:
        try:
            values = self.values()
        except ValueError as exc:
            self.show_problem(str(exc))
            return
        self.show_problem("")
        self.saveRequested.emit(values)

    def show_problem(self, text: str) -> None:
        self.problem.setText(text)
        self.problem.setVisible(bool(text))
