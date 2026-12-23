"""Every camera: its live picture, what SAM 3.1 finds in it, and its setup."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Callable

from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QImage
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..cameras.placement import MIN_POINTS, from_hand
from ..cameras.video import VIDEO_TYPES
from . import theme
from .camera_wall import WAIT_AFTER_FAILURE_S, arm_of, read_preview
from .icons import icon
from .option_form import OptionForm
from .viewer import Picture
from .widgets import TaskRunner, form_layout, left_headers, muted, pill, section_title

TYPE_NAMES = {
    "usb": "USB camera",
    "stream": "Network camera",
    "realsense": "RealSense",
    "opencv": "USB camera through LeRobot",
    "zmq": "Network camera through LeRobot",
    "intelrealsense": "RealSense through LeRobot",
}


def _where(instance: dict[str, Any]) -> tuple[str, str]:
    """Distance and position of a found object, or empty texts when the camera cannot tell."""
    spatial = instance.get("spatial") or {}
    depth, world = spatial.get("median_depth_m"), spatial.get("centroid_world_m")
    place = ", ".join(f"{float(v):.3f}" for v in world) if world else ""
    if place and spatial.get("estimated"):
        place += f" (within {max(spatial['position_error_m']) * 100:.0f} cm)"
    return f"{depth:.3f} m" if depth is not None else "", place


# Options of LeRobot types that have their own field above the options.
_OWN_FIELDS = ("width", "height", "fps", "use_depth", "use_rgb")


class CamerasView(QWidget):
    """Cameras on the left, the chosen one on the right."""

    notice = pyqtSignal(str)

    def __init__(self, app: Any, runner: TaskRunner, parent: QWidget | None = None):
        super().__init__(parent)
        self.app, self.runner = app, runner
        self.busy = False
        self._adding: dict[str, Any] | None = None
        self._types: dict[str, Any] = {}
        self._found: dict[str, Any] = {}  # cameras that a search found and nobody added yet
        self._reading = False
        self._turn = 0
        self._wait = 0
        self._failures = 0
        self._overlay = False  # the picture shows found objects until the live view is asked for again
        self._form_for = ""
        self._points: dict[str, list[dict[str, Any]]] = {}  # marks of each camera, until its place is saved
        self._touched: dict[str, list[float]] = {}  # the mark that a camera on the arm looks at
        self._build()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.refresh()

    # -- layout ---------------------------------------------------------------- #

    def _build(self) -> None:
        row = QHBoxLayout(self)
        row.setContentsMargins(16, 16, 16, 12)
        row.setSpacing(24)
        left = QWidget()
        left.setFixedWidth(272)
        side = QVBoxLayout(left)
        side.setContentsMargins(0, 0, 0, 0)
        side.setSpacing(8)
        side.addWidget(section_title("Cameras"))
        self.list = QListWidget()
        self.list.setAccessibleName("Cameras")
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)  # long names are shortened
        self.list.currentItemChanged.connect(self._chosen)
        side.addWidget(self.list, 1)
        self.search_button = QPushButton("Search for cameras")
        self.search_button.setToolTip("Looks for RealSense, USB and other cameras that are connected")
        self.search_button.clicked.connect(self.search)
        side.addWidget(self.search_button)
        self.add_button = QPushButton("Add a network camera")
        self.add_button.clicked.connect(lambda: self.add({"type": "stream"}))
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
        self.tabs.addTab(self._build_picture(), "Picture")
        self.tabs.addTab(self._build_setup(), "Setup")
        self.tabs.addTab(self._build_place(), "Place")
        self.empty = muted(
            "Search for connected cameras, or start a simulation: its cameras appear here by themselves."
        )
        self.empty.setAlignment(Qt.AlignmentFlag.AlignTop)
        right.addWidget(self.empty, 1)

    def _build_picture(self) -> QWidget:
        page = QWidget()
        box = QVBoxLayout(page)
        box.setContentsMargins(0, 12, 0, 0)
        box.setSpacing(8)
        row = QHBoxLayout()
        self.depth = QCheckBox("Show depth")
        self.depth.toggled.connect(self.show_live)
        row.addWidget(self.depth)
        self.live_button = QPushButton("Back to the live picture")
        self.live_button.clicked.connect(self.show_live)
        self.live_button.hide()
        row.addWidget(self.live_button)
        row.addStretch(1)
        self.record_button = QPushButton("Add picture to the recording")
        self.record_button.clicked.connect(self._record)
        row.addWidget(self.record_button)
        box.addLayout(row)
        self.picture = Picture(message="Waiting for the first picture")
        self.picture.setMinimumHeight(240)
        box.addWidget(self.picture, 1)
        row = QHBoxLayout()
        row.addWidget(QLabel("Find objects"))
        self.phrases = QLineEdit()
        self.phrases.setAccessibleName("Objects to find")
        self.phrases.setPlaceholderText("red cube, green bin")
        self.phrases.returnPressed.connect(self.find)
        row.addWidget(self.phrases, 1)
        self.find_button = QPushButton("Find")
        self.find_button.setObjectName("primary")
        self.find_button.clicked.connect(self.find)
        row.addWidget(self.find_button)
        box.addLayout(row)
        self.find_text = muted("")
        box.addWidget(self.find_text)
        self.table = QTableWidget(0, 4)
        self.table.setAccessibleName("Objects found")
        self.table.setHorizontalHeaderLabels(["Object", "Certainty", "Distance", "Position x, y, z (m)"])
        self.table.verticalHeader().setVisible(False)
        left_headers(self.table)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setFixedHeight(140)
        self.table.hide()
        box.addWidget(self.table)
        return page

    def _build_setup(self) -> QWidget:
        page = QWidget()
        box = QVBoxLayout(page)
        box.setContentsMargins(0, 12, 0, 0)
        box.setSpacing(12)
        self.fields = QWidget()
        self.fields.setMaximumWidth(640)
        box.addWidget(self.fields)
        inner = QVBoxLayout(self.fields)
        inner.setContentsMargins(0, 0, 0, 0)
        form = form_layout()
        inner.addLayout(form)
        self.name = QLineEdit()
        self.name.setToolTip("The agent uses this name too, so say what the camera sees: overhead, left wrist")
        form.addRow("Name", self.name)
        self.robot = QComboBox()
        form.addRow("Robot", self.robot)
        self.kind = QComboBox()
        self.kind.activated.connect(lambda _i: self._show_options({}))
        form.addRow("Type", self.kind)
        self.enabled = QCheckBox("The agent may use this camera")
        form.addRow("", self.enabled)
        self.use_depth = QCheckBox("Read depth")
        form.addRow("", self.use_depth)
        row = QHBoxLayout()
        self.size = []
        for text in ("Width", "Height"):
            spin = QSpinBox()
            spin.setRange(0, 7680)
            spin.setSpecialValueText("Automatic")
            spin.setAccessibleName(text)
            self.size.append(spin)
            row.addWidget(spin)
        form.addRow("Picture size", row)
        self.fps = QDoubleSpinBox()
        self.fps.setRange(0.0, 240.0)
        self.fps.setSpecialValueText("Automatic")
        form.addRow("Pictures per second", self.fps)
        self.options_hint = muted("")
        inner.addWidget(self.options_hint)
        self.options = OptionForm()
        inner.addWidget(self.options)
        self.problem = pill("", "dangerPill")
        self.problem.setWordWrap(True)
        self.problem.hide()
        inner.addWidget(self.problem)
        row = QHBoxLayout()
        self.save_button = QPushButton("Save camera")
        self.save_button.setObjectName("primary")
        self.save_button.clicked.connect(self.save)
        row.addWidget(self.save_button)
        self.remove_button = QPushButton("Remove camera")
        self.remove_button.clicked.connect(self.remove)
        row.addWidget(self.remove_button)
        row.addStretch(1)
        inner.addLayout(row)
        box.addStretch(1)
        return page

    def _build_place(self) -> QWidget:
        page = QWidget()
        box = QVBoxLayout(page)
        box.setContentsMargins(0, 12, 0, 0)
        box.setSpacing(8)
        self.on_arm = QCheckBox("This camera is mounted on the arm")
        self.on_arm.clicked.connect(self._mount_changed)
        box.addWidget(self.on_arm)
        self.place_help = muted("")
        box.addWidget(self.place_help)
        self.place_text = QLabel("")
        self.place_text.setWordWrap(True)
        box.addWidget(self.place_text)
        self.place_picture = Picture(message="Waiting for the first picture")
        self.place_picture.setMinimumHeight(240)
        self.place_picture.setAccessibleName("Camera picture for marking the fingertips")
        self.place_picture.pointed.connect(self._point_at)
        box.addWidget(self.place_picture, 1)
        self.touch_button = QPushButton("The fingertips touch the mark")
        self.touch_button.clicked.connect(self.touch)
        row = QHBoxLayout()
        row.addWidget(self.touch_button)
        row.addStretch(1)
        box.addLayout(row)
        row = QHBoxLayout()
        self.point_label = QLabel("Fingertips")
        row.addWidget(self.point_label)
        self.point = []
        for name in ("From the left", "From the top"):
            spin = QDoubleSpinBox()
            spin.setRange(0.0, 100.0)
            spin.setSuffix(" %")
            spin.setDecimals(1)
            spin.setSingleStep(0.2)
            spin.setAccessibleName(name)
            spin.setToolTip(f"{name} of the picture")
            spin.valueChanged.connect(self._show_mark)
            self.point.append(spin)
            row.addWidget(spin)
        self.point_button = QPushButton("Add point")
        self.point_button.clicked.connect(self.add_point)
        row.addWidget(self.point_button)
        self.undo_button = QPushButton("Remove last point")
        self.undo_button.clicked.connect(self._remove_point)
        row.addWidget(self.undo_button)
        row.addStretch(1)
        self.place_button = QPushButton("Work out the place")
        self.place_button.setObjectName("primary")
        self.place_button.clicked.connect(self.place)
        row.addWidget(self.place_button)
        self.forget_button = QPushButton("Forget the place")
        self.forget_button.clicked.connect(self.forget_place)
        row.addWidget(self.forget_button)
        box.addLayout(row)
        return page

    # -- content ----------------------------------------------------------------- #

    @property
    def camera(self) -> str:
        item = self.list.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item is not None else ""

    def _rows(self) -> list[dict[str, Any]]:
        return [asdict(e) for e in self.app.config.source_setup.usb_cameras]

    def refresh(self) -> None:
        """Read the list of cameras again and keep the choice."""
        chosen = self.camera
        self._cameras = {c["camera_id"]: c for c in self.app.cameras.list_cameras()}
        self._found = {k: v for k, v in self._found.items() if k not in self._cameras}
        self.list.blockSignals(True)
        self.list.clear()
        for camera, meta in self._cameras.items():
            name = meta.get("alias") or meta.get("display_name") or meta.get("name") or camera
            if not meta.get("enabled", True):
                words, shape, colour = "Turned off", "note", theme.MUTED
            elif meta.get("last_error") and not meta.get("connected"):
                words, shape, colour = "No connection", "warning", theme.WARN
            elif meta.get("connected"):
                words, shape, colour = "Connected", "done", theme.OK
            else:
                words, shape, colour = "Opens when needed", "note", theme.MUTED
            self._add_item(camera, f"{name}\n{words}", shape, colour)
        for camera, found in self._found.items():
            self._add_item(camera, f"{found['name']}\nFound, not added yet", "note", theme.MUTED)
        rows = [self.list.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.list.count())]
        self.list.setCurrentRow(-1 if self._adding is not None else rows.index(chosen) if chosen in rows else 0)
        self.list.setVisible(self.list.count() > 0)
        self.list.blockSignals(False)
        self.search_button.setEnabled(not self.busy)
        self._show_camera()

    def _add_item(self, camera: str, text: str, shape: str, colour: str) -> None:
        item = QListWidgetItem(icon(shape, colour), text)
        item.setData(Qt.ItemDataRole.UserRole, camera)
        item.setToolTip(f"{text.partition(chr(10))[0]}\n{camera}")
        self.list.addItem(item)

    def _chosen(self, *_args: Any) -> None:
        self._adding = None
        camera = self.camera
        if camera in self._found:
            self.add(self._found[camera])
            return
        self.table.hide()
        self.find_text.setText("")
        for picture in (self.picture, self.place_picture):
            picture.show_message("Waiting for the first picture")
        self.place_picture.mark = None
        mount = self.app.config.camera_settings(camera)["placement"].get("mount")
        self.on_arm.setChecked(camera in self._touched or mount == "arm")
        self._show_camera()
        self.show_live()

    def _show_camera(self) -> None:
        camera, adding = self.camera, self._adding is not None
        meta = self._cameras.get(camera, {})
        self.tabs.setVisible(adding or bool(meta))
        self.empty.setVisible(not adding and not meta)
        self.subtitle.setVisible(adding or bool(meta))
        physical = meta.get("kind") != "simulation"
        self.tabs.setTabVisible(0, not adding)
        self.tabs.setTabVisible(1, adding or physical)
        self.tabs.setTabVisible(2, not adding and physical)
        if adding:
            self.title.setText("New camera")
            self.subtitle.setText("")
            return
        if not meta:
            self.title.setText("No cameras yet")
            self.subtitle.setText("")
            return
        self.title.setText(meta.get("alias") or meta.get("display_name") or camera)
        size = f"{meta.get('width')} x {meta.get('height')}" if meta.get("width") else ""
        kind = "Simulated camera" if not physical else TYPE_NAMES.get(str(meta.get("type") or meta["kind"]), "Camera")
        self.subtitle.setText(". ".join(t for t in (kind, size, arm_of(meta)) if t))
        self.depth.setVisible(bool(meta.get("supports_depth")))
        self.record_button.setVisible(bool(self.app.recorder.is_recording))
        row = next((r for r in self._rows() if r["camera_id"] == camera), None)
        self.tabs.setTabVisible(1, row is not None)
        self.tabs.setTabVisible(2, row is not None)
        self._show_place()
        if row is not None and self._form_for != repr(row):
            self._form_for = repr(row)
            self._fill(row)
            self.remove_button.show()

    # -- live picture --------------------------------------------------------------- #

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        self.timer.start(max(50, round(1000 / self.app.config.ui.camera_fps)))

    def hideEvent(self, event: Any) -> None:
        super().hideEvent(event)
        self.timer.stop()

    def show_live(self, *_args: Any) -> None:
        self._overlay = False
        self._wait, self._failures = 0, 0
        self._turn += 1
        self.live_button.hide()

    def _tick(self) -> None:
        if self._wait > 0:
            self._wait -= 1
        elif not (self._reading or self._overlay or self._adding is not None or self.tabs.currentIndex() == 1):
            self._read()

    def _read(self) -> None:
        camera, turn = self.camera, self._turn
        meta = self._cameras.get(camera)
        if meta is None or not meta.get("enabled", True):
            self.picture.show_message("This camera is turned off" if meta else "")
            return
        depth = self.depth.isChecked() and bool(meta.get("supports_depth"))
        self._reading = True

        def done(image: QImage) -> None:
            self._reading = False
            if turn == self._turn:
                self._failures = 0
                self._live_picture().show_image(image)

        def failed(message: str) -> None:
            self._reading = False
            if turn == self._turn:
                seconds = WAIT_AFTER_FAILURE_S[min(self._failures, len(WAIT_AFTER_FAILURE_S) - 1)]
                self._failures += 1
                self._wait = round(seconds * self.app.config.ui.camera_fps)
                self._live_picture().show_message(f"No picture. {message.split(': ', 1)[-1]}")

        width = self.app.config.camera_settings(camera)["width"]
        self.runner.submit(lambda: read_preview(self.app.cameras, camera, width, depth=depth), done, failed)

    def _live_picture(self) -> Picture:
        return self.place_picture if self.tabs.currentIndex() == 2 else self.picture

    def _record(self) -> None:
        camera, depth = self.camera, bool(self.app.config.recording.record_depth)
        self.runner.submit(
            lambda: self.app.record_observation(camera, depth=depth),
            lambda _r: self.notice.emit("Picture added to the recording"),
            lambda msg: self.notice.emit(f"The picture was not added. {msg}"),
        )

    # -- objects ---------------------------------------------------------------------- #

    def find(self) -> None:
        phrases = [p.strip() for p in self.phrases.text().split(",") if p.strip()]
        if not phrases:
            self.find_text.setText("Name what to look for, such as red cube.")
            return
        camera = self.camera
        self.find_button.setEnabled(False)
        self.find_text.setText("Looking. On a computer without a graphics card this can take minutes.")

        def done(result: dict[str, Any]) -> None:
            self.find_button.setEnabled(True)
            if camera != self.camera:
                return
            found = result.get("instances", [])
            self.table.setRowCount(len(found))
            for r, one in enumerate(found):
                for c, text in enumerate((str(one.get("label", "")), f"{one.get('score', 0):.0%}", *_where(one))):
                    self.table.setItem(r, c, QTableWidgetItem(text))
            self.table.setVisible(bool(found))
            seconds = result.get("latency_ms", 0) / 1000
            count = f"{len(found)} found" if found else "Nothing found"
            self.find_text.setText(
                f"{count} by {result.get('model_id')} in {seconds:.1f} s. {result.get('note') or ''}"
            )
            image = QImage(result.get("overlay_path") or "")
            if not image.isNull():
                self._overlay = True
                self._turn += 1
                self.live_button.show()
                self.picture.show_image(image)

        def failed(message: str) -> None:
            self.find_button.setEnabled(True)
            self.find_text.setText(message.split(": ", 1)[-1])

        self.runner.submit(
            lambda: self.app.segment(camera, phrases, save_overlay=True, save_source=True, include_rle=False),
            done,
            failed,
        )

    # -- place -------------------------------------------------------------------------- #

    def _point_at(self, x: float, y: float) -> None:
        for spin, value in zip(self.point, (x, y)):
            spin.setValue(100 * value)
        self._show_mark()  # the numbers stay the same when the same spot is clicked again

    def _show_mark(self, *_args: Any) -> None:
        self.place_picture.mark = (self.point[0].value() / 100, self.point[1].value() / 100)
        self.place_picture.update()

    def _mount_changed(self, *_args: Any) -> None:
        # Points of a camera that stands still say nothing about one that moves.
        self._points.pop(self.camera, None)
        self._touched.pop(self.camera, None)
        self._show_place()

    def _show_place(self, problem: str = "") -> None:
        arm = self.on_arm.isChecked()
        self.touch_button.setVisible(arm)
        self.point_label.setText("Mark" if arm else "Fingertips")
        self.point_button.setEnabled(not arm or self.camera in self._touched)
        self.place_help.setText(
            "The robot needs to know how this camera sits on the hand to turn a picture into positions. Put a small "
            "mark on the table and touch it with the closed fingertips. Then move the arm so that the camera sees the "
            f"mark, click it and add the point. Repeat from {MIN_POINTS + 2} or more places: higher, lower, from other "
            "sides and at other angles. The mark must stay where it is."
            if arm
            else "The robot needs to know where this camera stands to turn a picture into positions. Close the gripper, "
            "move it to a spot the camera sees, click where the fingertips meet and add the point. Repeat at "
            f"{MIN_POINTS + 2} or more spots all over the table, some of them 10 cm higher. The camera must not "
            "move afterwards."
        )
        count = len(self._points.get(self.camera, []))
        placement = self.app.config.camera_settings(self.camera)["placement"]
        self.undo_button.setEnabled(count > 0)
        self.place_button.setEnabled(count >= MIN_POINTS)
        self.forget_button.setVisible(bool(placement))
        texts = [problem] if problem else []
        if placement:
            texts.append(f"The place is known to about {max(1, round(placement['error_m'] * 1000))} mm.")
        else:
            texts.append("The place is not known yet.")
        if arm and self.camera in self._touched:
            texts.append("The robot knows where the mark is.")
        if count:
            texts.append(f"{count} points marked." if count > 1 else "1 point marked.")
        self.place_text.setText(" ".join(texts))

    def add_point(self) -> None:
        """Pair the mark in the picture with where the robot says its fingertips are."""
        camera, image = self.camera, self.place_picture.image
        if image is None or self.place_picture.mark is None:
            what = "the mark" if self.on_arm.isChecked() else "where the fingertips meet"
            self._show_place(f"Click {what} in the picture first.")
            return
        # A share of the picture, because its size can change between two marks.
        share, touched = self.place_picture.mark, self._touched.get(camera)

        def add(hand: dict[str, Any]) -> None:
            position = hand["position_m"]
            if touched is not None:
                # The camera sits on the robot's own tool point, whatever tool a script describes.
                position = from_hand(touched, hand.get("default_tcp_pose") or hand)
            self._points.setdefault(camera, []).append({"share": share, "position_m": position})
            self.place_picture.mark = None
            self.place_picture.update()

        self._read_hand(add, "The point was not added.")

    def touch(self) -> None:
        """Remember where the mark is that the fingertips touch now."""
        camera = self.camera

        def keep(hand: dict[str, Any]) -> None:
            self._touched[camera] = hand["position_m"]
            self._points.pop(camera, None)  # they belong to the mark before

        self._read_hand(keep, "The mark was not saved.")

    def _read_hand(self, use: Callable[[dict[str, Any]], None], problem: str) -> None:
        """Ask the robot of this camera where its fingertips are."""
        arms = {c: s.arm_id for s in self.app.config.hardware.usb_robots for c in s.camera_ids}
        arguments = {"robot": arms[self.camera]} if self.camera in arms else {}
        for button in (self.point_button, self.touch_button):
            button.setEnabled(False)

        def done(result: Any) -> None:
            self.touch_button.setEnabled(True)
            if result.ok:
                use(result.data)
            self._show_place("" if result.ok else f"{problem} {result.error['message']}")

        def failed(message: str) -> None:
            self.touch_button.setEnabled(True)
            self._show_place(f"{problem} {message.split(': ', 1)[-1]}")

        self.runner.submit(lambda: self.app.call_tool("get_tcp_pose", arguments, origin="ui"), done, failed)

    def _remove_point(self) -> None:
        self._points[self.camera].pop()
        self._show_place()

    def place(self) -> None:
        """Work out where the camera stands from the marked points, and save it."""
        image = self.place_picture.image
        if image is None:
            self._show_place("Wait for a picture first.")
            return
        size = (image.width(), image.height())
        points = [
            {"pixel": [p["share"][0] * size[0], p["share"][1] * size[1]], "position_m": p["position_m"]}
            for p in self._points[self.camera]
        ]
        self._set_place(points, size)

    def forget_place(self) -> None:
        self._set_place([], (1, 1))

    def _set_place(self, points: list[dict[str, Any]], size: tuple[int, int]) -> None:
        camera, on_arm = self.camera, self.on_arm.isChecked()
        self.place_button.setEnabled(False)

        def done(_placement: dict[str, Any]) -> None:
            self._points.pop(camera, None)
            self._touched.pop(camera, None)
            self._show_place()

        self.runner.submit(
            lambda: self.app.place_camera(camera, points, size, on_arm=on_arm),
            done,
            lambda message: self._show_place(message.split(": ", 1)[-1]),
        )

    # -- setup -------------------------------------------------------------------------- #

    def search(self) -> None:
        self.busy = True
        self.search_button.setEnabled(False)
        self.message.setText("Searching")

        def done(result: dict[str, Any]) -> None:
            self.busy = False
            self._found = {c["camera_id"]: c for c in result["cameras"] if c["camera_id"] not in self._cameras}
            count = len(self._found)
            text = "No new camera found." if not count else f"{count} new. Choose one to add it."
            self.message.setText(" ".join([text, *result["problems"]]))
            self.refresh()

        def failed(message: str) -> None:
            self.busy = False
            self.search_button.setEnabled(True)
            self.message.setText(message.split(": ", 1)[-1])

        rs_module = getattr(self.app, "_rs_module", None)
        self.runner.submit(lambda: self.app.cameras.discover(rs_module=rs_module), done, failed)

    def add(self, found: dict[str, Any]) -> None:
        """Open an empty setup, or the one of a camera that a search found."""
        self._adding = dict(found)
        self._form_for = ""
        # Focus moves while the page changes, and a list that receives it chooses a row by itself.
        self.list.blockSignals(True)
        self._show_camera()
        self._fill({"enabled": True, "depth": False, "options": {}} | found | {"name": ""})
        self.remove_button.hide()
        self.name.setFocus()
        if not found.get("camera_id"):
            self.list.setCurrentRow(-1)
        self.list.blockSignals(False)

    def _fill(self, row: dict[str, Any]) -> None:
        self.problem.hide()
        self.name.setText(row.get("name", ""))
        self.robot.clear()
        slots = self.app.config.hardware.usb_robots
        for slot in slots:
            self.robot.addItem(slot.name or slot.arm_id, slot.arm_id)
            if row.get("camera_id") in slot.camera_ids:
                self.robot.setCurrentIndex(self.robot.count() - 1)
        self.robot.setEnabled(bool(slots))
        self.robot.setPlaceholderText("No real robot is set up")
        self._fill_kinds(row.get("type", "usb"))
        self.kind.setEnabled(not row.get("camera_id"))  # a found camera is what it is
        self.enabled.setChecked(row["enabled"])
        self.use_depth.setChecked(row["depth"])
        for spin, key in zip(self.size, ("width", "height")):
            spin.setValue(int(row.get(key) or 0))
        self.fps.setValue(float(row.get("fps") or 0.0))
        self._show_options(dict(row.get("options") or {}))

    def _fill_kinds(self, chosen: str) -> None:
        kinds = {**TYPE_NAMES, **{k: k.replace("_", " ") for k in self._types if k not in TYPE_NAMES}}
        kinds.setdefault(chosen, chosen)
        self.kind.clear()
        for kind, text in kinds.items():
            self.kind.addItem(text, kind)
        self.kind.setCurrentIndex(self.kind.findData(chosen))

    def _has_depth(self, kind: str) -> bool:
        """Whether this type can measure distance. Types that nobody described yet might."""
        if kind in self._types:
            return any(o["name"] == "use_depth" for o in self._types[kind]["options"])
        return kind not in VIDEO_TYPES

    def _show_options(self, values: dict[str, Any]) -> None:
        self._values = values
        kind = self.kind.currentData()
        self.use_depth.setVisible(self._has_depth(kind))
        self.options.set_options([], {})
        self.options_hint.setText("")
        if kind == "realsense":
            return
        if kind in VIDEO_TYPES:
            self.options_hint.setText(VIDEO_TYPES[kind]["help"])
            self.options.set_options(VIDEO_TYPES[kind]["options"], values)
            return
        if kind in self._types:
            self.options.set_options(self._types[kind]["options"], values, skip=_OWN_FIELDS)
            return
        if self._types:
            self.options_hint.setText(f"The installed LeRobot has no camera type {kind}.")
            return
        self.options_hint.setText("Asking LeRobot for the options of this camera")

        def done(types: dict[str, Any]) -> None:
            self._types = types
            self._fill_kinds(self.kind.currentData())
            self._show_options(self._values)

        def failed(message: str) -> None:
            self.options_hint.setText(f"LeRobot could not list its options. {message.split(': ', 1)[-1]}")

        self.runner.submit(self.app.lerobot_camera_types, done, failed)

    def values(self) -> dict[str, Any]:
        """The camera in the form.

        Raises:
            ValueError: Something is missing. The message says what.
        """
        name = self.name.text().strip()
        if not name:
            raise ValueError("Give the camera a name that says what it sees, such as overhead.")
        kind, old = self.kind.currentData(), self._adding
        if old is None:
            old = next(r for r in self._rows() if r["camera_id"] == self.camera)
        options = self.options.values() if kind in self._types or kind in VIDEO_TYPES else self._values
        depth = self.use_depth.isChecked() and self._has_depth(kind)
        if kind in self._types and self._has_depth(kind):
            options = {**options, "use_depth": depth}
        return {
            "camera_id": old.get("camera_id") or f"{kind}:{name.lower().replace(' ', '_')}",
            "name": name,
            "type": kind,
            "serial": old.get("serial", ""),
            "robot_id": self.robot.currentData() or "",
            "options": options,
            "enabled": self.enabled.isChecked(),
            "depth": depth,
            "width": self.size[0].value(),
            "height": self.size[1].value(),
            "fps": self.fps.value(),
        }

    def save(self) -> None:
        try:
            values = self.values()
        except ValueError as exc:
            self._show_problem(str(exc))
            return
        rows = [r for r in self._with_arms() if self._adding is not None or r["camera_id"] != values["camera_id"]]
        self._save([*rows, values], values["camera_id"])

    def remove(self) -> None:
        self._save([r for r in self._with_arms() if r["camera_id"] != self.camera], "")

    def _with_arms(self) -> list[dict[str, Any]]:
        """The saved cameras, each with the name of its robot instead of an id that contains the port."""
        arms = {c: s.arm_id for s in self.app.config.hardware.usb_robots for c in s.camera_ids}
        return [{**r, "robot_id": arms.get(r["camera_id"], "")} for r in self._rows()]

    def _save(self, rows: list[dict[str, Any]], choose: str) -> None:
        self.save_button.setEnabled(False)
        self.remove_button.setEnabled(False)

        def finish() -> None:
            self.save_button.setEnabled(True)
            self.remove_button.setEnabled(True)

        def done(result: dict[str, Any]) -> None:
            finish()
            if not result["ok"]:
                self._show_problem(result["error"])
                return
            self._adding, self._form_for = None, ""
            self.refresh()
            for i in range(self.list.count()):
                if self.list.item(i).data(Qt.ItemDataRole.UserRole) == choose:
                    self.list.setCurrentRow(i)
            self.message.setText(" ".join(result["warnings"]))
            self.tabs.setCurrentIndex(0)
            self.show_live()

        def failed(message: str) -> None:
            finish()
            self._show_problem(message.split(": ", 1)[-1])

        self.runner.submit(lambda: self.app.save_cameras(rows), done, failed)

    def _show_problem(self, text: str) -> None:
        self.problem.setText(text)
        self.problem.show()
