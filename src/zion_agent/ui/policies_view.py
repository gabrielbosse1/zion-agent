"""Learned policies: which there are, how each fits this setup, and running one."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..config import PolicyProfile
from . import theme
from .icons import icon
from .widgets import TaskRunner, muted, pill, section_title, set_pill

PLACES = {
    "none": "Off",
    "lerobot": "On this computer",
    "remote": "On another computer",
    "demonstration": "Scripted demonstration, not learned",
}
UNITS = {
    "robot": "Degrees",
    "gripper_percent": "Degrees, gripper 0 to 100",
    "normalized": "LeRobot's -100 to 100",
}
STATES = {
    "queued": "Waiting",
    "running": "Running",
    "succeeded": "Finished. Check the scene: a policy cannot tell whether the task was done.",
    "failed": "Failed",
    "timed_out": "Stopped at the time limit",
    "cancelled": "Stopped",
}


def read_pairs(text: str) -> dict[str, str]:
    """``top: overhead, wrist: left wrist`` as a mapping.

    Raises:
        ValueError: A part has no colon.
    """
    pairs = {}
    for part in (p.strip() for p in text.split(",")):
        if part:
            key, colon, value = part.partition(":")
            if not (colon and key.strip() and value.strip()):
                raise ValueError(f"Write each camera as policy name: camera name. This one is not: {part}")
            pairs[key.strip()] = value.strip()
    return pairs


class PoliciesView(QWidget):
    """Policies on the left, the chosen one on the right."""

    def __init__(self, app: Any, runner: TaskRunner, parent: QWidget | None = None):
        super().__init__(parent)
        self.app, self.runner = app, runner
        self.execution = ""
        self._adding = False
        self._form_for = ""
        self._build()
        self.timer = QTimer(self)
        self.timer.setInterval(300)
        self.timer.timeout.connect(self._poll)
        self.refresh()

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
        side.addWidget(section_title("Policies"))
        side.addWidget(QLabel("Run policies"))
        self.place = QComboBox()
        self.place.setAccessibleName("Where policies run")
        for key, text in PLACES.items():
            self.place.addItem(text, key)
        self.place.activated.connect(lambda _i: self._place_changed())
        side.addWidget(self.place)
        self.address = QLineEdit()
        self.address.setPlaceholderText("http://192.0.2.10:8766")
        self.address.setAccessibleName("Address of the policy server")
        self.address.editingFinished.connect(self._place_changed)
        side.addWidget(self.address)
        self.list = QListWidget()
        self.list.setAccessibleName("Policies")
        self.list.currentItemChanged.connect(self._chosen)
        side.addWidget(self.list, 1)
        self.add_button = QPushButton("Add policy")
        self.add_button.clicked.connect(lambda: self.add())
        side.addWidget(self.add_button)
        self.message = muted("")
        side.addWidget(self.message)
        side.addStretch(0)
        row.addWidget(left)

        right = QVBoxLayout()
        right.setSpacing(4)
        row.addLayout(right, 1)
        self.title = section_title("")
        right.addWidget(self.title)
        self.subtitle = muted("")
        right.addWidget(self.subtitle)
        self.tabs = QTabWidget()
        right.addWidget(self.tabs, 1)
        right.addStretch(0)  # keeps the title on top while there are no tabs
        self.tabs.addTab(self._build_run(), "Run")
        self.tabs.addTab(self._build_setup(), "Setup")

    def _build_run(self) -> QWidget:
        page = QWidget()
        box = QVBoxLayout(page)
        box.setContentsMargins(0, 12, 0, 0)
        box.setSpacing(12)
        form = QFormLayout()
        box.addLayout(form)
        self.task = QLineEdit()
        self.task.setPlaceholderText("Pick up the red cube")
        self.task.setMaximumWidth(520)
        self.task.setToolTip("Policies that follow language read this. Others ignore it.")
        self.task.returnPressed.connect(self.run)
        form.addRow("Task", self.task)
        self.seconds = QDoubleSpinBox()
        self.seconds.setRange(1.0, 3600.0)
        self.seconds.setDecimals(0)
        self.seconds.setSuffix(" s")
        self.seconds.setValue(self.app.config.vla.max_duration_s)
        self.seconds.setMaximumWidth(160)
        form.addRow("Time limit", self.seconds)
        self.steps = QSpinBox()
        self.steps.setRange(1, 10000)
        self.steps.setValue(self.app.config.vla.max_steps)
        self.steps.setMaximumWidth(160)
        form.addRow("Most actions", self.steps)
        row = QHBoxLayout()
        self.run_button = QPushButton("Run policy")
        self.run_button.setObjectName("primary")
        self.run_button.clicked.connect(self.run)
        row.addWidget(self.run_button)
        self.stop_button = QPushButton("Stop policy")
        self.stop_button.clicked.connect(self.stop)
        row.addWidget(self.stop_button)
        row.addStretch(1)
        box.addLayout(row)
        self.unload_button = QPushButton("Free its memory")
        self.unload_button.setToolTip("Unloads the policy. It loads again when it is used.")
        self.unload_button.clicked.connect(self.unload)
        row.insertWidget(2, self.unload_button)
        self.why_not = muted("")
        box.addWidget(self.why_not)
        self.state = pill("")
        self.state.setWordWrap(True)
        box.addWidget(self.state)
        self.progress = QProgressBar()
        self.progress.setMaximumWidth(520)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(6)
        self.progress.hide()
        box.addWidget(self.progress)
        self.details = QLabel("")
        self.details.setWordWrap(True)
        self.details.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        box.addWidget(self.details)
        box.addStretch(1)
        return page

    def _build_setup(self) -> QWidget:
        page = QWidget()
        box = QVBoxLayout(page)
        box.setContentsMargins(0, 12, 0, 0)
        box.setSpacing(8)
        self.search_box = QWidget()
        search = QVBoxLayout(self.search_box)
        search.setContentsMargins(0, 0, 0, 8)
        row = QHBoxLayout()
        self.search_text = QLineEdit()
        self.search_text.setAccessibleName("Search for policies")
        self.search_text.setPlaceholderText("Search the Hugging Face Hub, such as so101 pick")
        self.search_text.returnPressed.connect(self.search)
        row.addWidget(self.search_text, 1)
        self.search_button = QPushButton("Search")
        self.search_button.clicked.connect(self.search)
        row.addWidget(self.search_button)
        search.addLayout(row)
        self.results = QListWidget()
        self.results.setAccessibleName("Policies found")
        self.results.setMaximumHeight(150)
        self.results.itemClicked.connect(self._take)
        self.results.itemActivated.connect(self._take)
        self.results.hide()
        search.addWidget(self.results)
        self.search_hint = muted("")
        search.addWidget(self.search_hint)
        self.search_box.setMaximumWidth(640)
        box.addWidget(self.search_box)
        self.fields = QWidget()
        self.fields.setMaximumWidth(640)
        box.addWidget(self.fields)
        form = QFormLayout(self.fields)
        form.setContentsMargins(0, 0, 0, 0)
        self.name = QLineEdit()
        form.addRow("Name", self.name)
        self.path = QLineEdit()
        self.path.setPlaceholderText("owner/name on the Hub, or a folder")
        form.addRow("Policy", self.path)
        self.revision = QLineEdit()
        self.revision.setPlaceholderText("Newest")
        self.revision.setToolTip("A commit of the policy. With one, the policy cannot change without you.")
        form.addRow("Commit", self.revision)
        self.about = QLineEdit()
        self.about.setPlaceholderText("Picks up a small cube in front of the left arm")
        self.about.setToolTip("The language model reads this to decide when to use the policy")
        form.addRow("What it does", self.about)
        self.device = QComboBox()
        for key, text in (("auto", "Automatic"), ("cuda", "Graphics card"), ("cpu", "Processor")):
            self.device.addItem(text, key)
        form.addRow("Runs on", self.device)
        self.arm = QComboBox()
        form.addRow("Arm", self.arm)
        self.joints = QLineEdit()
        self.joints.setPlaceholderText("From the policy")
        self.joints.setToolTip(
            "Only when the names in the policy do not fit: the joints in the order of its values, such as "
            "left.shoulder_pan, -left.elbow_flex. A minus reverses a joint."
        )
        form.addRow("Joints", self.joints)
        self.cameras = QLineEdit()
        self.cameras.setPlaceholderText("Matched by name, or top: overhead, wrist: left wrist")
        form.addRow("Cameras", self.cameras)
        self.units = QComboBox()
        for key, text in UNITS.items():
            self.units.addItem(text, key)
        self.units.setToolTip("The units of the training data. The wrong ones move the robot to wrong places.")
        form.addRow("Units", self.units)
        self.fps = QDoubleSpinBox()
        self.fps.setRange(0.0, 240.0)
        self.fps.setSpecialValueText("As trained")
        form.addRow("Actions per second", self.fps)
        self.problem = pill("", "dangerPill")
        self.problem.setWordWrap(True)
        self.problem.hide()
        box.addWidget(self.problem)
        row = QHBoxLayout()
        self.save_button = QPushButton("Save policy")
        self.save_button.setObjectName("primary")
        self.save_button.clicked.connect(self.save)
        row.addWidget(self.save_button)
        self.remove_button = QPushButton("Remove policy")
        self.remove_button.clicked.connect(self.remove)
        row.addWidget(self.remove_button)
        row.addStretch(1)
        box.addLayout(row)
        box.addStretch(1)
        return page

    # -- content ----------------------------------------------------------------------- #

    @property
    def policy(self) -> str:
        item = self.list.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item is not None else ""

    def refresh(self) -> None:
        """Read the policies and the running one again."""
        config, status = self.app.config.vla, self.app.vla.status()
        chosen = self.policy or config.active_policy().name
        self.place.setCurrentIndex(max(0, self.place.findData(config.backend)))
        if not self.address.hasFocus():
            self.address.setText(config.remote_url)
        self.address.setVisible(config.backend == "remote")
        self.list.blockSignals(True)
        self.list.clear()
        for one in config.policies:
            selected = one.name == config.active_policy().name
            loaded = selected and status.get("loaded")
            words = "Loaded" if loaded else "Chosen for the agent" if selected else one.path
            shape, colour = ("done", theme.OK) if loaded else ("note", theme.MUTED)
            item = QListWidgetItem(icon(shape, colour), f"{one.name}\n{words}")
            item.setData(Qt.ItemDataRole.UserRole, one.name)
            item.setToolTip(one.path)
            self.list.addItem(item)
            if one.name == chosen and not self._adding:
                self.list.setCurrentItem(item)
        self.list.setVisible(self.list.count() > 0)
        self.list.blockSignals(False)
        running = status.get("running_execution_id")
        if running and running != self.execution:
            self.execution = running  # started by the agent
            self.timer.start()
        self._show(status)

    def _show(self, status: dict[str, Any]) -> None:
        config = self.app.config.vla
        profile = next((p for p in config.policies if p.name == self.policy), None)
        scripted = config.backend == "demonstration"
        self.tabs.setTabVisible(0, not self._adding and (profile is not None or scripted))
        self.tabs.setTabVisible(1, self._adding or profile is not None)
        self.tabs.setVisible(self._adding or profile is not None or scripted)
        if self._adding:
            self.title.setText("New policy")
            self.subtitle.setText("")
        elif profile is not None:
            self.title.setText(profile.name)
            self.subtitle.setText(
                profile.description or "Say in the setup what it does, so that the agent can choose it."
            )
            if self._form_for != repr(profile):
                self._form_for = repr(profile)
                self._fill(profile)
        else:
            self.title.setText("No policy yet" if not scripted else "Scripted demonstration")
            self.subtitle.setText(
                "A scripted pick and place, for trying the application without a learned policy."
                if scripted
                else "A learned policy looks at the cameras and moves the robot by itself. Add one from the Hugging "
                "Face Hub or from a folder. The agent can then use it as well."
            )
        reason = ""
        if config.backend == "none":
            reason = "Policies are off. Choose on the left where they run."
        elif not status.get("available"):
            reason = str(status.get("reason", ""))
        self.why_not.setText(reason)
        self.why_not.setVisible(bool(reason))
        self.run_button.setEnabled(not reason and not self.execution)
        self.stop_button.setEnabled(bool(self.execution))
        self.unload_button.setVisible(bool(status.get("loaded")) and config.backend == "lerobot")
        self.unload_button.setEnabled(not self.execution)
        self.save_button.setEnabled(not self.execution)
        self.remove_button.setVisible(not self._adding)
        self.remove_button.setEnabled(not self.execution)
        self.place.setEnabled(not self.execution)

    def _chosen(self, *_args: Any) -> None:
        self._adding = False
        self._form_for = ""
        self.refresh()

    # -- running -------------------------------------------------------------------------- #

    def run(self) -> None:
        task = self.task.text().strip()
        if not task:
            set_pill(self.state, "Describe the task first.", "warnPill")
            return
        if not self.run_button.isEnabled():
            return
        self.run_button.setEnabled(False)
        set_pill(self.state, "Starting. The first run loads the policy, which can include a download.")
        self.details.setText("")
        scripted = self.app.config.vla.backend == "demonstration"
        args = {"task": task, "timeout_s": self.seconds.value(), "max_steps": self.steps.value(), "wait": False}
        if self.policy and not scripted:
            args["policy"] = self.policy

        def done(result: Any) -> None:
            if not result.ok:
                set_pill(self.state, (result.error or {}).get("message", "The policy did not start."), "dangerPill")
                self.refresh()
                return
            self.execution = result.data["execution_id"]
            self.timer.start()
            self.refresh()

        def failed(message: str) -> None:
            set_pill(self.state, message, "dangerPill")
            self.refresh()

        self.runner.submit(lambda: self.app.call_tool("wam_act", args, origin="ui"), done, failed)

    def _poll(self) -> None:
        try:
            state = self.app.vla.get_execution(self.execution)
        except Exception:  # the record was dropped
            self.timer.stop()
            self.execution = ""
            self.refresh()
            return
        kind = "dangerPill" if state["state"] == "failed" else "pill"
        set_pill(self.state, STATES.get(state["state"], state["state"]), kind)
        self.progress.setVisible(not state["finished"])
        self.progress.setValue(round(state["progress"] * 100))
        lines = [state["message"], (state.get("error") or {}).get("message", ""), *state.get("warnings", [])]
        self.details.setText("\n".join(dict.fromkeys(line for line in lines if line)))
        if state["finished"]:
            self.timer.stop()
            self.execution = ""
            self.refresh()

    def stop(self) -> None:
        execution = self.execution
        self.stop_button.setEnabled(False)
        self.runner.submit(
            lambda: self.app.vla.cancel(execution), lambda _r: None, lambda msg: self.message.setText(msg)
        )

    def unload(self) -> None:
        self.runner.submit(self.app.vla.unload, lambda _r: self.refresh(), lambda msg: self.message.setText(msg))

    # -- setup ------------------------------------------------------------------------------ #

    def add(self, path: str = "") -> None:
        self._adding = True
        self._form_for = ""
        # Focus moves while the page changes, and a list that receives it chooses a row by itself.
        self.list.blockSignals(True)
        self._show(self.app.vla.status())
        self._fill(PolicyProfile(name=path.rsplit("/", 1)[-1], path=path))
        self.tabs.setCurrentIndex(1)
        self.search_text.setFocus()
        self.list.setCurrentRow(-1)
        self.list.blockSignals(False)

    def _fill(self, profile: PolicyProfile) -> None:
        self.problem.hide()
        self.search_box.setVisible(self._adding)
        self.name.setText(profile.name)
        self.path.setText(profile.path)
        self.revision.setText(profile.revision)
        self.about.setText(profile.description)
        self.device.setCurrentIndex(max(0, self.device.findData(profile.device)))
        self.arm.clear()
        self.arm.addItem("From the policy", "")
        arms = dict.fromkeys([*self.app.robots, *(s.arm_id for s in self.app.config.hardware.usb_robots), profile.arm])
        for arm in arms:
            if arm:
                self.arm.addItem(arm, arm)
        self.arm.setCurrentIndex(self.arm.findData(profile.arm))
        self.joints.setText(", ".join(profile.joints))
        self.cameras.setText(", ".join(f"{k}: {v}" for k, v in profile.cameras.items()))
        self.units.setCurrentIndex(self.units.findData(profile.units))
        self.fps.setValue(profile.control_fps)

    def search(self) -> None:
        text = self.search_text.text().strip()
        self.search_button.setEnabled(False)
        self.search_hint.setText("Searching")

        def done(found: list[dict[str, Any]]) -> None:
            self.search_button.setEnabled(True)
            self.results.clear()
            for one in found:
                item = QListWidgetItem(f"{one['path']}   {one['downloads']} downloads")
                item.setData(Qt.ItemDataRole.UserRole, one["path"])
                self.results.addItem(item)
            self.results.setVisible(bool(found))
            self.search_hint.setText("Choose one to fill in the form." if found else "Nothing found.")

        def failed(message: str) -> None:
            self.search_button.setEnabled(True)
            self.search_hint.setText(message.split(": ", 1)[-1])

        self.runner.submit(lambda: self.app.search_policies(text), done, failed)

    def _take(self, item: QListWidgetItem) -> None:
        path = item.data(Qt.ItemDataRole.UserRole)
        self.path.setText(path)
        self.name.setText(path.rsplit("/", 1)[-1])

    def values(self) -> dict[str, Any]:
        """The policy in the form.

        Raises:
            ValueError: Something is missing. The message says what.
        """
        name, path = self.name.text().strip(), self.path.text().strip()
        if not path:
            raise ValueError("Enter the policy: its name on the Hub, or its folder.")
        if not name:
            raise ValueError("Give the policy a name.")
        return {
            "name": name,
            "path": path,
            "revision": self.revision.text().strip(),
            "description": self.about.text().strip(),
            "device": self.device.currentData(),
            "arm": self.arm.currentData() or "",
            "joints": [j.strip() for j in self.joints.text().split(",") if j.strip()],
            "cameras": read_pairs(self.cameras.text()),
            "units": self.units.currentData(),
            "control_fps": self.fps.value(),
        }

    def save(self) -> None:
        try:
            values = self.values()
        except ValueError as exc:
            self._show_problem(str(exc))
            return
        rows = [asdict(p) for p in self.app.config.vla.policies]
        if self._adding:
            rows.append(values)
        else:
            rows[[r["name"] for r in rows].index(self.policy)] = values
        # The first policy also turns policies on: adding one and finding them off would be a surprise.
        backend = self.app.config.vla.backend
        if self._store(rows, values["name"], "lerobot" if backend == "none" and len(rows) == 1 else backend):
            self._adding = False
            self._form_for = ""
            self.refresh()
            for i in range(self.list.count()):
                if self.list.item(i).data(Qt.ItemDataRole.UserRole) == values["name"]:
                    self.list.setCurrentRow(i)

    def remove(self) -> None:
        rows = [asdict(p) for p in self.app.config.vla.policies if p.name != self.policy]
        if self._store(rows, rows[0]["name"] if rows else "", self.app.config.vla.backend):
            self._form_for = ""
            self.refresh()

    def _place_changed(self) -> None:
        config = self.app.config.vla
        place, address = self.place.currentData(), self.address.text().strip()
        if place != config.backend or address != config.remote_url:
            self._store([asdict(p) for p in config.policies], config.policy, place)
        self.refresh()

    def _store(self, rows: list[dict[str, Any]], selected: str, backend: str) -> bool:
        address = self.address.text().strip() or self.app.config.vla.remote_url
        try:
            self.app.save_policies(rows, selected=selected, backend=backend, remote_url=address)
        except Exception as exc:
            self._show_problem(getattr(exc, "message", str(exc)))
            self.message.setText(getattr(exc, "message", str(exc)))
            return False
        self.problem.hide()
        self.message.setText("")
        return True

    def _show_problem(self, text: str) -> None:
        self.problem.setText(text)
        self.problem.show()
