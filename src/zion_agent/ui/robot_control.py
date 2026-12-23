"""Move one robot by hand. The joints and limits come from the robot, whatever its make."""

from __future__ import annotations

from typing import Any

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from .widgets import TaskRunner, muted, section_title

ORIENTATIONS = {
    "angles": "Point the gripper",
    "keep": "Keep the current direction",
    "free": "Any direction",
    "quaternion": "Quaternion w, x, y, z",
    "euler": "Roll, pitch, yaw in degrees",
}
_HINTS = {
    "angles": "Tilt: 0° up, 90° level, 180° down. Turn: 0° forward, 90° left.",
    "keep": "",
    "free": "The robot picks a direction that it can reach.",
    "quaternion": "Of the gripper, in the frame of the robot base.",
    "euler": "Of the gripper, in the frame of the robot base.",
}


def _spin(low: float, high: float, value: float, step: float, decimals: int, suffix: str = "") -> QDoubleSpinBox:
    box = QDoubleSpinBox()
    box.setRange(low, high)
    box.setDecimals(decimals)
    box.setSingleStep(step)
    box.setValue(value)
    box.setSuffix(suffix)
    return box


class RobotControl(QWidget):
    """Joint, gripper and tool point targets for the robot that is shown."""

    def __init__(self, app: Any, runner: TaskRunner, parent: QWidget | None = None):
        super().__init__(parent)
        self.app, self.runner = app, runner
        self.arm = ""
        self.gripper = ""
        self.sliders: dict[str, QSlider] = {}
        self._targets: dict[str, QLabel] = {}
        self._now: dict[str, QLabel] = {}
        self._joints: tuple[Any, ...] = ()
        self._reading = False
        self._busy = False
        self._placed = False  # the targets start where the robot is; until that is known, joints stay locked
        self._build()
        self.timer = QTimer(self)
        self.timer.setInterval(500)
        self.timer.timeout.connect(self.read_state)

    # -- layout --------------------------------------------------------------- #

    def _build(self) -> None:
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 12, 0, 0)
        box.setSpacing(12)
        self.unavailable = muted("")
        self.unavailable.setMaximumWidth(640)
        box.addWidget(self.unavailable)
        self.body = QWidget()
        box.addWidget(self.body)
        body = QVBoxLayout(self.body)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(12)

        row = QHBoxLayout()
        self.preset_buttons: list[QPushButton] = []
        for text, tool in (
            ("Home", "move_home"),
            ("Ready", "move_ready"),
            ("Open gripper", "open_gripper"),
            ("Close gripper", "close_gripper"),
        ):
            button = QPushButton(text)
            button.clicked.connect(lambda _=False, t=tool, what=text: self.run(what, [(t, {})]))
            self.preset_buttons.append(button)
            row.addWidget(button)
        row.addStretch(1)
        self.stop_button = QPushButton("Stop moving")
        self.stop_button.setToolTip("Ends the motion. The robot holds its place with its motors on.")
        self.stop_button.clicked.connect(self.stop)
        row.addWidget(self.stop_button)
        body.addLayout(row)
        self.result = QLabel("")
        self.result.setWordWrap(True)
        self.result.setMinimumHeight(20)
        body.addWidget(self.result)

        head = QHBoxLayout()
        head.addWidget(section_title("Joints"))
        head.addStretch(1)
        head.addWidget(QLabel("Time"))
        self.joint_time = _spin(0.1, 60.0, 2.0, 0.5, 1, " s")
        self.joint_time.setAccessibleName("Time for the joints")
        head.addWidget(self.joint_time)
        self.copy_button = QPushButton("Reset to current")
        self.copy_button.setToolTip("Sets every target to where the robot is now")
        self.copy_button.clicked.connect(self.copy_current)
        head.addWidget(self.copy_button)
        self.move_joints_button = QPushButton("Move joints")
        self.move_joints_button.setObjectName("primary")
        self.move_joints_button.clicked.connect(self.move_joints)
        head.addWidget(self.move_joints_button)
        body.addLayout(head)
        self.grid = QGridLayout()
        self.grid.setHorizontalSpacing(12)
        self.grid.setColumnStretch(1, 1)
        body.addLayout(self.grid)

        self.tool_box = QWidget()
        body.addWidget(self.tool_box)
        tool = QVBoxLayout(self.tool_box)
        tool.setContentsMargins(0, 12, 0, 0)
        tool.setSpacing(8)
        head = QHBoxLayout()
        head.addWidget(section_title("Tool point"))
        self.tool_now = muted("", wrap=False)
        head.addWidget(self.tool_now)
        head.addStretch(1)
        tool.addLayout(head)
        row = QHBoxLayout()
        self.position = {
            axis: _spin(-3.0, 3.0, value, 0.01, 3, " m") for axis, value in (("x", 0.3), ("y", 0.0), ("z", 0.3))
        }
        for axis, text in (("x", "Forward"), ("y", "Left"), ("z", "Up")):
            row.addWidget(QLabel(text))
            self.position[axis].setAccessibleName(f"{text}, metres")
            row.addWidget(self.position[axis])
        row.addWidget(QLabel("Time"))
        self.tool_time = _spin(0.1, 60.0, 2.0, 0.5, 1, " s")
        self.tool_time.setAccessibleName("Time for the tool point")
        row.addWidget(self.tool_time)
        row.addStretch(1)
        tool.addLayout(row)
        row = QHBoxLayout()
        self.orientation = QComboBox()
        self.orientation.setAccessibleName("Gripper direction")
        for key, text in ORIENTATIONS.items():
            self.orientation.addItem(text, key)
        self.orientation.currentIndexChanged.connect(self._orientation_changed)
        row.addWidget(self.orientation)
        self.angles = QWidget()
        angles = QHBoxLayout(self.angles)
        angles.setContentsMargins(0, 0, 0, 0)
        self.tilt, self.turn, self.roll = (
            _spin(0.0, 180.0, 135.0, 5.0, 1, "°"),
            _spin(-180.0, 180.0, 0.0, 15.0, 1, "°"),
            _spin(-180.0, 180.0, 0.0, 15.0, 1, "°"),
        )
        for text, spin in (("Tilt", self.tilt), ("Turn", self.turn), ("Roll", self.roll)):
            angles.addWidget(QLabel(text))
            spin.setAccessibleName(f"{text}, degrees")
            angles.addWidget(spin)
        row.addWidget(self.angles)
        self.numbers = QLineEdit()
        self.numbers.setAccessibleName("Direction values")
        row.addWidget(self.numbers)
        row.addStretch(1)
        tool.addLayout(row)
        self.hint = muted("")
        tool.addWidget(self.hint)
        row = QHBoxLayout()
        self.move_tool_button = QPushButton("Move tool point")
        self.move_tool_button.setObjectName("primary")
        self.move_tool_button.clicked.connect(lambda: self.move_tool("move_to_pose"))
        row.addWidget(self.move_tool_button)
        self.line_button = QPushButton("Move in a straight line")
        self.line_button.clicked.connect(lambda: self.move_tool("move_linear"))
        row.addWidget(self.line_button)
        self.check_button = QPushButton("Check without moving")
        self.check_button.clicked.connect(self.check)
        row.addWidget(self.check_button)
        row.addStretch(1)
        tool.addLayout(row)
        self.no_tool = muted("")
        self.no_tool.setMaximumWidth(640)
        body.addWidget(self.no_tool)
        box.addStretch(1)
        self._orientation_changed()

    def _orientation_changed(self, *_args: Any) -> None:
        mode = self.orientation.currentData()
        self.angles.setVisible(mode == "angles")
        self.numbers.setVisible(mode in ("quaternion", "euler"))
        self.numbers.setText({"quaternion": "1, 0, 0, 0", "euler": "0, 90, 0"}.get(mode, ""))
        self.hint.setText(_HINTS[mode])

    # -- the robot that is shown ------------------------------------------------ #

    def _robot(self) -> Any:
        return self.app.robots.get(self.arm)

    def show_robot(self, arm: str) -> None:
        self.arm = arm
        robot = self._robot()
        connected = bool(robot is not None and robot.is_connected)
        self.body.setVisible(connected)
        self.unavailable.setVisible(not connected)
        self.unavailable.setText("Connect the robot to move it.")
        if not connected:
            self._joints = ()
            return
        caps = robot.get_capabilities()
        limits = {j: v for j, v in robot.get_joint_limits().items() if j in caps.arm_joint_names}
        if caps.gripper_joint:
            limits[caps.gripper_joint] = (0.0, 100.0)
        joints = (arm, id(robot), tuple(limits.items()))
        if joints != self._joints:
            self._joints = joints
            self.gripper = caps.gripper_joint or ""
            self._build_joints(limits)
            self.result.setText("")
            self._placed = False
            self.copy_current()
        info = robot.get_info()
        has = (info.get("home_pose_deg"), info.get("ready_pose_deg"), self.gripper, self.gripper)
        for button, available in zip(self.preset_buttons, has):
            button.setVisible(bool(available))
        self.tool_box.setVisible(caps.supports_cartesian)
        self.no_tool.setVisible(not caps.supports_cartesian)
        reason = info.get("cartesian_reason") or "The robot has no model."
        self.no_tool.setText(f"Moving the tool point is not available. {reason}")
        self._set_enabled()

    def _build_joints(self, limits: dict[str, tuple[float, float]]) -> None:
        while self.grid.count():
            item = self.grid.takeAt(0)
            widget = item.widget() if item is not None else None
            if widget is not None:
                widget.deleteLater()
        self.sliders.clear()
        self._targets.clear()
        self._now.clear()
        for column, text in enumerate(("Joint", "", "Target", "Now")):
            self.grid.addWidget(muted(text, wrap=False), 0, column)
        for row, (joint, (low, high)) in enumerate(limits.items(), start=1):
            name = QLabel(joint.replace("_", " ").capitalize())
            unit = " %" if joint == self.gripper else "°"
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(round(low * 10), round(high * 10))
            slider.setSingleStep(10)
            slider.setPageStep(50)
            slider.setMinimumWidth(200)
            slider.setAccessibleName(f"{name.text()} target")
            slider.setToolTip(f"{low:.0f}{unit} to {high:.0f}{unit}")
            target, now = QLabel(), QLabel("")
            for label in (target, now):
                label.setObjectName("mono")
                label.setMinimumWidth(72)
                label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            slider.valueChanged.connect(lambda v, label=target, u=unit: label.setText(f"{v / 10:.1f}{u}"))
            target.setText(f"{slider.value() / 10:.1f}{unit}")
            for column, widget in enumerate((name, slider, target, now)):
                self.grid.addWidget(widget, row, column)
            self.sliders[joint], self._targets[joint], self._now[joint] = slider, target, now

    # -- state ------------------------------------------------------------------ #

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        self.timer.start()

    def hideEvent(self, event: Any) -> None:
        super().hideEvent(event)
        self.timer.stop()

    def read_state(self, then: Any = None) -> None:
        """Read the robot away from the window: a robot on a cable can take a while to answer."""
        robot, arm = self._robot(), self.arm
        if self._reading or robot is None or not robot.is_connected:
            return
        self._reading = True

        def done(state: Any) -> None:
            self._reading = False
            if arm != self.arm:
                return
            values = {**state.joint_positions_deg, self.gripper: state.gripper_open_percent}
            for joint, label in self._now.items():
                if joint in values:
                    label.setText(f"{values[joint]:.1f}{' %' if joint == self.gripper else '°'}")
            pose = state.tcp_pose
            self.tool_now.setText(
                "" if pose is None else "Now at " + ", ".join(f"{v:.3f}" for v in pose.position) + " m"
            )
            if then is not None:
                then(values)

        def failed(message: str) -> None:
            self._reading = False
            if arm == self.arm:
                for label in self._now.values():
                    label.setText("?")
                self.result.setText(f"The robot does not answer. {message}")

        self.runner.submit(robot.get_state, done, failed)

    def copy_current(self) -> None:
        def copy(values: dict[str, float]) -> None:
            for joint, slider in self.sliders.items():
                if joint in values:
                    slider.setValue(round(values[joint] * 10))
            self._placed = True
            self._set_enabled()

        self._reading = False
        self.read_state(copy)

    # -- motion ------------------------------------------------------------------ #

    def _set_enabled(self) -> None:
        for button in (
            *self.preset_buttons,
            self.move_tool_button,
            self.line_button,
            self.check_button,
        ):
            button.setEnabled(not self._busy)
        self.move_joints_button.setEnabled(self._placed and not self._busy)

    def run(self, what: str, calls: list[tuple[str, dict[str, Any]]]) -> None:
        """Call tools one after the other and stop at the first that fails."""
        arm = self.arm
        self._busy = True
        self._set_enabled()
        self.result.setText(f"{what}: working")

        def work() -> Any:
            result = None
            for tool, args in calls:
                result = self.app.call_tool(tool, {"robot": arm, **args}, origin="ui")
                if not result.ok:
                    break
            return result

        def done(result: Any) -> None:
            self._busy = False
            self._set_enabled()
            if not result.ok:
                self.result.setText(f"{what} failed. {(result.error or {}).get('message', '')}")
            elif result.data.get("reached") is False:
                self.result.setText(f"{what}: the robot stopped before the target. {result.data.get('message', '')}")
            else:
                self.result.setText(f"{what}: done")
            self.read_state()

        def failed(message: str) -> None:
            self._busy = False
            self._set_enabled()
            self.result.setText(f"{what} failed. {message}")

        self.runner.submit(work, done, failed)

    def stop(self) -> None:
        arm = self.arm
        self.runner.submit(lambda: self.app.call_tool("stop_motion", {"robot": arm}, origin="ui"))

    def move_joints(self) -> None:
        targets = {j: s.value() / 10 for j, s in self.sliders.items()}
        gripper = targets.pop(self.gripper, None)
        seconds = self.joint_time.value()
        calls = [("move_to_joints", {"positions": targets, "duration_s": seconds, "timeout_s": seconds + 20.0})]
        if gripper is not None:
            calls.append(("set_gripper", {"open_percent": gripper}))
        self.run("Move joints", calls)

    def tool_target(self, *, line: bool = False) -> dict[str, Any]:
        """Tool arguments for the pose in the form.

        Raises:
            ValueError: The typed direction is not complete.
        """
        args: dict[str, Any] = {axis: spin.value() for axis, spin in self.position.items()}
        mode = self.orientation.currentData()
        if mode == "angles":
            return args | {
                "approach_pitch_deg": self.tilt.value(),
                "approach_yaw_deg": self.turn.value(),
                "roll_deg": self.roll.value(),
            }
        if mode in ("keep", "free"):
            return args | {"keep_orientation": mode == "keep" or line}
        count, name = (4, "quaternion") if mode == "quaternion" else (3, "euler_rpy_deg")
        try:
            values = [float(v) for v in self.numbers.text().replace(",", " ").split()]
        except ValueError:
            values = []
        if len(values) != count:
            raise ValueError(f"Enter {count} numbers for the direction.")
        return args | {name: values}

    def move_tool(self, tool: str) -> None:
        try:
            args = self.tool_target(line=tool == "move_linear")
        except ValueError as exc:
            self.result.setText(str(exc))
            return
        seconds = self.tool_time.value()
        what = "Straight line" if tool == "move_linear" else "Move tool point"
        self.run(what, [(tool, args | {"duration_s": seconds, "timeout_s": seconds + 20.0})])

    def check(self) -> None:
        """Solve the pose and say whether the robot can reach it. Nothing moves."""
        try:
            args = self.tool_target() | {"robot": self.arm}
        except ValueError as exc:
            self.result.setText(str(exc))
            return

        def done(result: Any) -> None:
            if not result.ok:
                self.result.setText(f"The robot cannot do this. {(result.error or {}).get('message', '')}")
            elif result.data.get("converged"):
                error = result.data.get("position_error_m", 0.0) * 1000
                self.result.setText(f"The robot can reach this, within {error:.1f} mm. Nothing moved.")
            else:
                self.result.setText("The robot cannot reach this. Nothing moved.")

        self.runner.submit(
            lambda: self.app.call_tool("solve_ik", args, origin="ui"), done, lambda msg: self.result.setText(msg)
        )
