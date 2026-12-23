"""The main screen with a stand-in application: no simulator, no model and little memory."""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pytestqt")

from PyQt6.QtCore import Qt

from zion_agent.config import AppConfig
from zion_agent.events import Event
from zion_agent.ui.camera_wall import PreviewSchedule
from zion_agent.ui.widgets import TaskRunner

pytestmark = [pytest.mark.ui]


class Cameras:
    """Camera pictures in one colour each; those in ``broken`` fail."""

    def __init__(self, config, cameras):
        self.config, self.cameras, self.broken, self.read = config, cameras, set(), []

    def list_cameras(self):
        return list(self.cameras)

    def resolve(self, camera):
        return camera

    def capture(self, camera, *, width, height, **_):
        self.read.append(camera)
        if camera in self.broken:
            raise RuntimeError("The cable is unplugged.")
        rgb = np.full((height, width, 3), 120, np.uint8)
        return SimpleNamespace(rgb=rgb, depth=None, release=lambda: None)


class App:
    """The parts of the application that the main screen uses."""

    def __init__(self, cameras=2, engine=True, model=True, policies=()):
        self.config = AppConfig()
        listed = [{"camera_id": f"cam{i}", "name": f"camera {i}", "supports_depth": i == 0} for i in range(cameras)]
        self.cameras = Cameras(self.config, listed)
        self.rendered: list[dict] = []
        self.engine = SimpleNamespace(scene_spec=SimpleNamespace(label="Pick & Place"), render_observer=self._render)
        if not engine:
            self.engine = None
        self.robot = SimpleNamespace(kind="simulation" if engine else "hardware")
        self.simulation_generation = 1
        self.llm = SimpleNamespace(
            provider=object() if model else None, status=lambda: {"provider": {"model": "test-model"}}
        )
        self.selected: list[str] = []
        listing = [{"name": p, "selected": i == 0} for i, p in enumerate(policies)]
        self.vla = SimpleNamespace(
            status=lambda: {"policies": listing, "configured_backend": "lerobot" if policies else "none"},
            select_policy=self.selected.append,
        )
        self.recorders: list[object] = []
        self.testing = SimpleNamespace(active_attempt_recorders=lambda: self.recorders)
        self.todo_manager = SimpleNamespace(get_objective=lambda: "")
        self.asked: list[tuple[str, bool]] = []
        self.release_agent = False
        self.stopped = 0

    def _render(self, *, width, height, **camera):
        self.rendered.append(camera)
        return np.full((height, width, 3), 90, np.uint8), None

    def run_agent(self, text, *, look_only):
        self.asked.append((text, look_only))
        while not self.release_agent:
            time.sleep(0.01)
        return SimpleNamespace(ok=True, stop_reason="final_answer", error=None)

    def stop_agent(self):
        self.stopped += 1
        self.release_agent = True


@pytest.fixture
def screen(qtbot):
    from zion_agent.ui.operate_view import OperateView

    views = []

    def make(app, size=(1180, 700)):
        view = OperateView(app, TaskRunner())
        qtbot.addWidget(view)
        view.resize(*size)
        view.show()
        views.append(view)
        return view

    yield make
    for view in views:
        view.close_view()


def test_many_cameras_are_read_in_turn_and_a_broken_one_waits():
    schedule = PreviewSchedule(fps=4.0, parallel=2)
    names = [f"c{i}" for i in range(6)]
    first = schedule.due(names, 0.0)
    assert len(first) == 2 and schedule.due(names, 0.0) == []  # never more than two at once
    seen, now = set(first), 0.0
    for _ in range(3):
        for camera in list(schedule.reading):
            schedule.finished(camera, True, now + 0.01)
        now += 0.02
        seen |= set(schedule.due(names, now))
    assert seen == set(names)  # nobody is starved

    broken = PreviewSchedule(fps=4.0, parallel=1)
    now, waits = 0.0, []
    for _ in range(4):
        assert broken.due(["x"], now) == ["x"]
        broken.finished("x", False, now)
        start = now
        while not broken.due(["x"], now):
            now += 0.5
        broken.reading.clear()
        waits.append(now - start)
    assert waits == [1.0, 2.0, 5.0, 10.0]


def test_simulation_is_in_the_middle_and_every_camera_beside_it(screen, qtbot):
    app = App(cameras=2)
    view = screen(app)
    qtbot.waitUntil(lambda: view.scene.image is not None, timeout=5000)
    qtbot.waitUntil(lambda: all(t.picture.image is not None for t in view.wall.tiles.values()), timeout=5000)
    assert view.title.text() == "Simulation: Pick & Place"
    before = dict(view.scene.camera)
    qtbot.keyClick(view.scene, Qt.Key.Key_Right)
    assert view.scene.camera["azimuth"] != before["azimuth"]
    # A camera opens large with the keyboard, and the simulation is one press away.
    qtbot.keyClick(view.wall.tiles["cam0"].picture, Qt.Key.Key_Return)
    assert view.title.text() == "Camera: camera 0" and view.depth.isVisible()
    qtbot.waitUntil(lambda: view.still.image is not None, timeout=5000)
    view.back_button.click()
    assert view.stack.currentWidget() is view.scene


def test_a_broken_camera_says_so_and_does_not_hold_up_the_others(screen, qtbot):
    app = App(cameras=6)
    app.cameras.broken.add("cam1")
    view = screen(app)
    tile = view.wall.tiles["cam1"]
    qtbot.waitUntil(lambda: tile.problem.isVisibleTo(tile), timeout=5000)
    assert "unplugged" in tile.problem.text() and tile.picture.image is None
    qtbot.waitUntil(lambda: view.wall.tiles["cam2"].picture.image is not None, timeout=5000)


def test_only_cameras_on_the_screen_are_read(screen, qtbot):
    app = App(cameras=40)
    view = screen(app)
    qtbot.waitUntil(lambda: len(set(app.cameras.read)) >= 4, timeout=5000)
    qtbot.wait(500)
    assert len(set(app.cameras.read)) < 25
    assert view.wall.title.text() == "Cameras (40)"


def test_real_robots_show_a_camera_and_keep_moving_off_until_a_person_allows_it(screen, qtbot):
    view = screen(App(cameras=1, engine=False))
    assert view.title.text() == "Camera: camera 0"
    assert not view.agent.may_move.isChecked() and view.agent.send_button.text() == "Ask"
    assert not view.reset_button.isVisible() and not view.view_button.isVisible()


def test_without_any_source_the_screen_says_what_to_do(screen):
    view = screen(App(cameras=0, engine=False))
    assert "on the Robots screen" in view.still.message


def test_ask_and_stop(screen, qtbot):
    app = App(policies=("grasp", "pour"))
    panel = screen(app).agent
    assert not panel.send_button.isEnabled()
    panel.may_move.setChecked(False)
    panel.ask.setPlainText("What is on the table?")
    qtbot.keyClick(panel.ask, Qt.Key.Key_Return)
    qtbot.waitUntil(lambda: app.asked == [("What is on the table?", True)], timeout=3000)
    assert panel.stop_button.isVisibleTo(panel) and not panel.send_button.isVisibleTo(panel)
    panel.stop_button.click()
    qtbot.waitUntil(lambda: not panel.running, timeout=3000)
    assert app.stopped == 1 and panel.send_button.isVisibleTo(panel)
    panel.policy.setCurrentIndex(1)
    panel.policy.activated.emit(1)
    assert app.selected == ["pour"]


def test_without_a_model_the_box_explains_itself(screen, qtbot):
    view = screen(App(model=False))
    view.agent.ask.setPlainText("Hello")
    assert not view.agent.send_button.isEnabled()
    assert "No language model" in view.agent.status.text()
    with qtbot.waitSignal(view.settingsRequested):
        view.agent.settings_button.click()


def test_steps_and_pictures_follow_the_agent(screen, qtbot, tmp_path):
    from PIL import Image

    path = tmp_path / "seen.jpg"
    Image.new("RGB", (640, 480), (200, 30, 30)).save(path)
    app = App()
    view = screen(app)
    panel = view.agent

    def send(kind, **data):
        view.on_event(Event(kind=kind, data=data, session_id="s", source="test"))

    send("agent.start", objective="Find the red cube")
    send("tool.call", tool="get_image", arguments={"camera": "wrist"}, origin="llm")
    assert panel.steps.item(1).data(Qt.ItemDataRole.AccessibleTextRole).endswith("(running)")
    summary = {"camera_name": "wrist", "llm_images": [{"path": str(path), "kind": "camera_image"}]}
    send("tool.result", tool="get_image", ok=True, duration_ms=120, data_summary=summary)
    send("tool.call", tool="move_to_pose", arguments={"x": 0.3}, origin="llm")
    send("tool.result", tool="move_to_pose", ok=False, duration_ms=5, error={"message": "Out of reach."})
    send("agent.finish", ok=True, final_text="It is on the left.", stop_reason="final_answer")
    texts = [panel.steps.item(i).text() for i in range(panel.steps.count())]
    assert texts == [
        "Find the red cube",
        "Get image: camera wrist",
        "Move to pose: x 0.3. Out of reach.",
        "It is on the left.",
    ]
    assert panel.pictures.count() == 1 and panel.pictures.item(0).text() == "Camera, wrist"
    panel._choose_picture(panel.pictures.item(0))
    assert view.shown == ("picture", str(path)) and view.still.image is not None
    # After a reset the old pictures no longer show what is there.
    send("simulation.changed", reason="reset")
    assert panel.pictures.count() == 0 and view.shown[0] == "scene"


def test_long_histories_stay_bounded(screen):
    app = App()
    app.config.ui.step_history = 20
    panel = screen(app).agent
    for i in range(100):
        panel.on_event(Event(kind="tool.call", data={"tool": f"t{i}", "origin": "llm"}, session_id="s", source="t"))
    assert panel.steps.count() == 20 and len(panel._waiting) == 20


def test_both_themes_dress_the_application(qtbot, qapp):
    from zion_agent.ui import theme

    # The style sheet stays: Qt crashes when one is removed and set again later in the same process.
    theme.apply(qapp, "light")
    light = theme.BG
    theme.apply(qapp, "dark")
    assert theme.BG != light and theme.BG in qapp.styleSheet()
