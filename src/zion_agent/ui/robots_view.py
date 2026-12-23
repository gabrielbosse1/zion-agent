"""Every robot of the setup: which there are, their calibration, and moving them by hand."""

from __future__ import annotations

from typing import Any

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..config import RobotSlotConfig
from ..robots.calibration import lerobot_type
from . import theme
from .calibration_panel import CalibrationPanel
from .icons import icon
from .robot_control import RobotControl
from .robot_setup import RobotSetup, kind_name
from .widgets import TaskRunner, muted, section_title

FIRST_HARDWARE = "hardware://rebot_b601_rs"  # selects every robot in hardware.usb_robots


def simulations(descriptors: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Robot models with their scenes, from the flat list of the registry.

    Returns:
        ``{model: {"label", "scenes": {robot_id: label}}}``.
    """
    models: dict[str, dict[str, Any]] = {}
    for d in descriptors:
        if d["kind"] != "simulation" or not d.get("available", True):
            continue
        robot_id = d["robot_id"]
        model = robot_id.removeprefix("sim://").split("/", 1)[0]
        label, _, scene = d["label"].partition(" — ")
        scene = scene.split(": ", 1)[-1].split(" [", 1)[0]
        two = "robots=2" in robot_id or "[dual-arm" in d["label"]
        entry = models.setdefault(model, {"label": label, "scenes": {}})
        entry["scenes"][robot_id] = f"{scene}, two arms" if two else scene
    return models


def _page(widget: QWidget) -> QScrollArea:
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QFrame.Shape.NoFrame)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
    area.setWidget(widget)
    return area


class RobotsView(QWidget):
    """Robots on the left, the chosen one on the right."""

    notice = pyqtSignal(str)
    setupApplied = pyqtSignal(dict)

    def __init__(self, app: Any, runner: TaskRunner, parent: QWidget | None = None):
        super().__init__(parent)
        self.app, self.runner = app, runner
        self.busy = False
        self._adding = False
        self._build()
        self.calibration.finished.connect(self._calibrated)
        self.setup.saveRequested.connect(self.save_robot)
        self.setup.removeRequested.connect(self.remove_robot)
        self.load()

    # -- layout ------------------------------------------------------------------ #

    def _build(self) -> None:
        row = QHBoxLayout(self)
        row.setContentsMargins(16, 16, 16, 12)
        row.setSpacing(24)

        left = QWidget()
        left.setFixedWidth(272)
        side = QVBoxLayout(left)
        side.setContentsMargins(0, 0, 0, 0)
        side.setSpacing(8)
        side.addWidget(section_title("Robots"))
        self.use_simulation = QRadioButton("Simulation")
        self.use_real = QRadioButton("Real robots")
        group = QButtonGroup(self)
        for button in (self.use_simulation, self.use_real):
            group.addButton(button)
            side.addWidget(button)
        self.use_simulation.toggled.connect(self._source_changed)

        self.source = QStackedWidget()
        side.addWidget(self.source, 1)
        page = QWidget()
        sim = QVBoxLayout(page)
        sim.setContentsMargins(0, 8, 0, 0)
        sim.setSpacing(8)
        sim.addWidget(QLabel("Robot"))
        self.model = QComboBox()
        self.model.setAccessibleName("Simulated robot")
        self.model.currentIndexChanged.connect(self._fill_scenes)
        sim.addWidget(self.model)
        sim.addWidget(QLabel("Scene"))
        self.scene = QComboBox()
        self.scene.setAccessibleName("Scene")
        sim.addWidget(self.scene)
        self.start_button = QPushButton("Start simulation")
        self.start_button.setObjectName("primary")
        self.start_button.clicked.connect(self.start_simulation)
        sim.addWidget(self.start_button)
        sim.addSpacing(8)
        self.sim_arms = QListWidget()
        self.sim_arms.setAccessibleName("Arms in the simulation")
        self.sim_arms.currentRowChanged.connect(self._chosen)
        sim.addWidget(self.sim_arms, 1)
        sim.addStretch(0)
        self.source.addWidget(page)

        page = QWidget()
        real = QVBoxLayout(page)
        real.setContentsMargins(0, 8, 0, 0)
        real.setSpacing(8)
        self.real_arms = QListWidget()
        self.real_arms.setAccessibleName("Real robots")
        self.real_arms.currentRowChanged.connect(self._chosen)
        real.addWidget(self.real_arms, 1)
        self.add_button = QPushButton("Add robot")
        self.add_button.clicked.connect(self.add_robot)
        real.addWidget(self.add_button)
        self.connect_button = QPushButton("Connect robots")
        self.connect_button.setObjectName("primary")
        self.connect_button.setToolTip("Turns the motors on. Every robot has to be calibrated first.")
        self.connect_button.clicked.connect(self.connect_robots)
        real.addWidget(self.connect_button)
        self.disconnect_button = QPushButton("Disconnect robots")
        self.disconnect_button.setToolTip("The motors lose power, so an arm that is not resting can fall.")
        self.disconnect_button.clicked.connect(self.disconnect_robots)
        real.addWidget(self.disconnect_button)
        real.addStretch(0)
        self.source.addWidget(page)
        self.problem = muted("")
        side.addWidget(self.problem)
        row.addWidget(left)

        right = QVBoxLayout()
        right.setSpacing(4)
        row.addLayout(right, 1)
        self.title = section_title("")
        right.addWidget(self.title)
        self.subtitle = muted("")
        right.addWidget(self.subtitle)
        self.tabs = QTabWidget()
        self.control = RobotControl(self.app, self.runner)
        self.calibration = CalibrationPanel(self.app, self.runner)
        self.setup = RobotSetup(self.app, self.runner)
        self.tabs.addTab(_page(self.control), "Move")
        self.tabs.addTab(_page(self.calibration), "Calibration")
        self.tabs.addTab(_page(self.setup), "Setup")
        right.addWidget(self.tabs, 1)
        right.addStretch(0)  # keeps the title on top while there are no tabs
        self.empty = QLabel(
            "Add the first robot: choose its type and port. Then this page calibrates it, step by step, before its "
            "motors are turned on for the first time."
        )
        self.empty.setWordWrap(True)
        self.empty.setMaximumWidth(520)
        self.empty.setAlignment(Qt.AlignmentFlag.AlignTop)
        right.addWidget(self.empty, 1)

    # -- content -------------------------------------------------------------------- #

    @property
    def real(self) -> bool:
        return self.use_real.isChecked()

    @property
    def arm(self) -> str:
        """The robot that is chosen, or an empty text."""
        item = self._list().currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item is not None else ""

    def _list(self) -> QListWidget:
        return self.real_arms if self.real else self.sim_arms

    def _running_kind(self) -> str:
        return getattr(self.app.robot, "kind", "")

    def _connected(self) -> dict[str, bool]:
        return {arm: bool(r.is_connected) for arm, r in self.app.robots.items()}

    def load(self) -> None:
        """Show the saved choice."""
        config = self.app.config
        real = str(config.robot).startswith("hardware://")
        (self.use_real if real else self.use_simulation).setChecked(True)
        self.source.setCurrentIndex(int(real))
        self._models = simulations(self.app.list_robots())
        self.model.blockSignals(True)
        self.model.clear()
        for model, entry in self._models.items():
            self.model.addItem(entry["label"], model)
        current = str(config.robot if not real else config.source_setup.simulation_id)
        self.model.setCurrentIndex(max(0, self.model.findData(current.removeprefix("sim://").split("/", 1)[0])))
        self.model.blockSignals(False)
        self._fill_scenes()
        self.scene.setCurrentIndex(max(0, self.scene.findData(current)))
        self.refresh()

    def _fill_scenes(self, *_args: Any) -> None:
        self.scene.clear()
        for robot_id, label in self._models.get(self.model.currentData(), {"scenes": {}})["scenes"].items():
            self.scene.addItem(label, robot_id)

    def _source_changed(self, *_args: Any) -> None:
        self._adding = False
        self.source.setCurrentIndex(int(self.real))
        self.refresh()

    def _arm_state(self, slot: RobotSlotConfig, status: dict[str, Any], connected: bool) -> tuple[str, str, str]:
        """Words, icon and colour for one robot."""
        if connected:
            return "Connected", "done", theme.OK
        if status["state"] == "missing":
            return "Needs calibration", "warning", theme.WARN
        if status["state"] == "other_device":
            return "Calibrated on another device", "warning", theme.WARN
        return "Not connected", "note", theme.MUTED

    def refresh(self) -> None:
        """Read the state of every robot again and keep the choice."""
        chosen, connected = self.arm, self._connected()
        simulated = self._running_kind() == "simulation"
        for one in (self.sim_arms, self.real_arms):
            one.blockSignals(True)
            one.clear()
        if simulated:
            for arm, on in connected.items():
                item = QListWidgetItem(arm)
                item.setData(Qt.ItemDataRole.UserRole, arm)
                item.setIcon(icon("done" if on else "warning", theme.OK if on else theme.WARN))
                self.sim_arms.addItem(item)
        self._status = self.app.calibrations.status()
        for slot in self.app.config.hardware.usb_robots:
            on = not simulated and connected.get(slot.arm_id, False)
            words, shape, colour = self._arm_state(slot, self._status[slot.arm_id], on)
            item = QListWidgetItem(icon(shape, colour), f"{slot.name or slot.arm_id}\n{words}")
            item.setData(Qt.ItemDataRole.UserRole, slot.arm_id)
            item.setToolTip(f"{kind_name(slot.kind)} on {slot.port or 'the network'}")
            self.real_arms.addItem(item)
        for one in (self.sim_arms, self.real_arms):
            one.setCurrentRow(0)
            for row in range(one.count()):
                if one.item(row).data(Qt.ItemDataRole.UserRole) == chosen:
                    one.setCurrentRow(row)
            one.setVisible(one.count() > 0)
            one.blockSignals(False)
        if self._adding:
            self.real_arms.blockSignals(True)
            self.real_arms.setCurrentRow(-1)
            self.real_arms.blockSignals(False)
        any_on = not simulated and any(connected.values())
        self.connect_button.setVisible(bool(self.real_arms.count()) and not any_on)
        self.disconnect_button.setVisible(any_on)
        full = self.real_arms.count() >= self.app.config.hardware.max_robots
        self.add_button.setEnabled(not any_on and not full and not self.busy)
        self.add_button.setToolTip(
            "Disconnect the robots first" if any_on else "The settings allow no more robots" if full else ""
        )
        for button in (self.connect_button, self.disconnect_button, self.start_button):
            button.setEnabled(not self.busy)
        self.problem.setText(self.app.robot_error if self.real == (not simulated) else "")
        self._show_arm()

    def _chosen(self, *_args: Any) -> None:
        self._adding = False
        self._show_arm()

    def _show_arm(self) -> None:
        arm = self.arm
        simulated = self._running_kind() == "simulation"
        self.tabs.setVisible(bool(arm) or self._adding)
        self.empty.setVisible(self.real and not arm and not self._adding)
        self.tabs.setTabVisible(0, not self._adding)
        self.tabs.setTabVisible(1, self.real and not self._adding)
        self.tabs.setTabVisible(2, self.real)
        if self._adding:
            self.title.setText("New robot")
            self.subtitle.setText("")
            return
        if not arm:
            self.title.setText("No robot yet" if self.real else "No simulation yet")
            self.subtitle.setText("" if self.real else "Start a simulation to move its robot.")
            return
        if not self.real:
            robot = self.app.robots.get(arm)
            self.title.setText(getattr(robot, "name", arm))
            self.subtitle.setText(f"Simulated arm {arm}")
            self.control.show_robot(arm)
            return
        slot = next(s for s in self.app.config.hardware.usb_robots if s.arm_id == arm)
        on = not simulated and self._connected().get(arm, False)
        self.title.setText(slot.name or arm)
        self.subtitle.setText(
            f"{kind_name(slot.kind)} on {slot.port or 'the network'}. {self._arm_state(slot, self._status[arm], on)[0]}."
        )
        self.control.show_robot(arm if on else "")
        self.calibration.show_robot(
            arm, slot.name or arm, self._status[arm], connected=on, lerobot=bool(lerobot_type(slot.kind))
        )
        self.setup.show_robot(slot, connected=on)

    def open_tab(self, name: str) -> None:
        self.tabs.setCurrentIndex(["Move", "Calibration", "Setup"].index(name))

    # -- actions --------------------------------------------------------------------- #

    def _run(self, text: str, call: Any, done: Any) -> None:
        self.busy = True
        self.refresh()
        self.problem.setText(text)

        def finished(result: Any) -> None:
            self.busy = False
            done(result)

        def failed(message: str) -> None:
            self.busy = False
            self.refresh()
            self.problem.setText(message.split(": ", 1)[-1])

        self.runner.submit(call, finished, failed)

    def _confirm_power_off(self, what: str) -> bool:
        """Ask before motors that hold an arm up lose power."""
        if self._running_kind() != "hardware" or not any(self._connected().values()):
            return True
        answer = QMessageBox.warning(
            self,
            what,
            "The motors lose power and an arm that is not resting falls. Hold the arms, or move them to their rest "
            "pose first.",
            QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        return answer == QMessageBox.StandardButton.Ok

    def start_simulation(self) -> None:
        robot_id = self.scene.currentData()
        if not robot_id or not self._confirm_power_off("Start the simulation"):
            return

        def done(result: dict[str, Any]) -> None:
            self.refresh()
            if result.get("ok"):
                self.setupApplied.emit(result)
            else:
                self.problem.setText(str(result.get("error")))

        self._run(
            "Starting the simulation",
            lambda: self.app.apply_source_setup("simulation", simulation_id=robot_id),
            done,
        )

    def add_robot(self) -> None:
        used = {s.arm_id for s in self.app.config.hardware.usb_robots}
        free = next((n for n in ("main", "left", "right") if n not in used), "")
        if used and free == "main":
            free = "right" if "left" in used else "left"
        self._adding = True
        kinds = [s.kind for s in self.app.config.hardware.usb_robots]
        kind = kinds[-1] if kinds else "lerobot/so101_follower"
        # Focus moves while the page changes, and a list that receives it chooses a row by itself.
        self.real_arms.blockSignals(True)
        self._show_arm()
        self.open_tab("Setup")
        self.setup.show_new(RobotSlotConfig(arm_id=free, port="", kind=kind))
        self.real_arms.setCurrentRow(-1)
        self.real_arms.blockSignals(False)

    def save_robot(self, values: dict[str, Any]) -> None:
        """Save one robot. Nothing is connected: a new robot is calibrated first."""
        slots = [s.to_dict() for s in self.app.config.hardware.usb_robots]
        arms = [s["arm_id"] for s in slots]
        if self._adding and values["arm_id"] in arms:
            self.setup.show_problem(f"There already is a robot named {values['arm_id']}.")
            return
        if values["arm_id"] in arms:
            slots[arms.index(values["arm_id"])] = values
        else:
            slots.append(values)
        self._save(slots, values["arm_id"])

    def remove_robot(self, arm: str) -> None:
        slots = [s.to_dict() for s in self.app.config.hardware.usb_robots if s.arm_id != arm]
        if not slots:
            self.setup.show_problem("This is the only robot. Add another one first, or change this one.")
            return
        self._save(slots, "")

    def _save(self, slots: list[dict[str, Any]], arm: str) -> None:
        if not self._confirm_power_off("Save the robots"):
            return

        def done(result: dict[str, Any]) -> None:
            if not result.get("ok"):
                self.refresh()
                self.setup.show_problem(str(result.get("error")))
                return
            self._adding = False
            self.refresh()
            self._choose(arm)
            if arm and self._status[arm]["state"] != "ok":
                self.open_tab("Calibration")
            self.setupApplied.emit(result)

        self._run(
            "Saving",
            lambda: self.app.apply_source_setup("usb", usb_robots=slots, connect=False),
            done,
        )

    def _choose(self, arm: str) -> None:
        for row in range(self.real_arms.count()):
            if self.real_arms.item(row).data(Qt.ItemDataRole.UserRole) == arm:
                self.real_arms.setCurrentRow(row)
        self._show_arm()

    def connect_robots(self) -> None:
        """Connect every robot, or open the calibration of the first one that needs it."""
        for slot in self.app.config.hardware.usb_robots:
            if self._status[slot.arm_id]["state"] != "ok":
                self._choose(slot.arm_id)
                self.open_tab("Calibration")
                self.problem.setText(self._status[slot.arm_id]["message"])
                return

        def done(result: dict[str, Any]) -> None:
            self.refresh()
            if result.get("ok"):
                self.open_tab("Move")
                self.setupApplied.emit(result)
            else:
                self.problem.setText(str(result.get("error")))

        # Also leaves a running simulation: the robots of the setup become the current ones.
        self._run("Connecting", lambda: self.app.select_robots(FIRST_HARDWARE), done)

    def disconnect_robots(self) -> None:
        if not self._confirm_power_off("Disconnect the robots"):
            return
        self._run("Disconnecting", self.app.disconnect_robots, lambda _result: self.refresh())

    def _calibrated(self, arm: str) -> None:
        self.refresh()
        self.notice.emit(f"{arm} is calibrated. Connect the robots when nobody is near them.")
