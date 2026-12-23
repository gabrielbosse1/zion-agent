"""The datasets and benchmarks screens and their players, with stand-ins for LeRobot."""

from __future__ import annotations

import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pytestqt")

from zion_agent.config import AppConfig, PolicyProfile
from zion_agent.lerobot_bridge.client import WorkerError
from zion_agent.ui.benchmarks_view import BenchmarksView, _progress_text, result_text
from zion_agent.ui.datasets_view import DatasetsView
from zion_agent.ui.player import PART, PARTS_KEPT, VideoPlayer
from zion_agent.ui.widgets import TaskRunner

pytestmark = [pytest.mark.ui]
FRAMES = 200
CAMERAS = ["observation.images.top", "observation.images.wrist", "observation.images.side"]


class Datasets:
    def __init__(self):
        self.reads: list[tuple[int, tuple[str, ...]]] = []
        self.loaded: list[int] = []
        self.broken = False

    def on_this_computer(self):
        return ["/data/lerobot/me/pick"]

    def search(self, query):
        return [{"path": f"someone/{query}", "downloads": 5}]

    def describe(self, path, offset=0, limit=1000):
        episodes = [{"index": i, "length": FRAMES, "tasks": [f"task {i}"]} for i in range(1500)]
        return {
            "robot_type": "so101_follower",
            "fps": 100.0,
            "total_episodes": 1500,
            "total_frames": 1500 * FRAMES,
            "cameras": CAMERAS,
            "action_names": ["shoulder_pan.pos", "gripper.pos"],
            "state_names": [],
            "episodes": episodes[offset : offset + limit],
        }

    def episode(self, path, episode):
        self.loaded.append(episode)
        ramp = np.linspace(0, 50, FRAMES, dtype=np.float32)
        return {
            "timestamps": np.arange(FRAMES) / 100.0,
            "actions": np.stack([ramp, ramp * 2], 1),
            "states": np.stack([ramp - 1, ramp], 1),
        }

    def frames(self, path, episode, start, cameras, *, count, width):
        if self.broken:
            raise WorkerError("video_error", "The video is damaged.")
        self.reads.append((start, tuple(cameras)))
        n = min(count, FRAMES - start)
        shades = np.arange(start, start + n, dtype=np.uint8)[:, None, None, None]
        return {c: np.broadcast_to(shades, (n, 6, 8, 3)) for c in cameras}


class Benchmarks:
    folder = "/data/lerobot_eval"

    def __init__(self):
        self.runs: list[dict] = []
        self.asked: dict = {}

    def environments(self):
        task = {"name": "task", "type": "str", "required": False, "default": "PushT-v0"}
        server = {"name": "server", "type": "EnvClientConfig | None", "required": False, "default": None}
        return {"types": {"aloha": {"options": []}, "pusht": {"options": [task, server]}}}

    def list(self):
        return [dict(r) for r in self.runs]

    def start(self, policy, env_type, **settings):
        if policy == "too/large":
            raise WorkerError("low_memory", "A benchmark needs more memory.")
        self.asked = settings
        run = {"id": f"r{len(self.runs)}", "policy": policy, "environment": env_type, "started_at": 0.0}
        self.runs.insert(
            0, run | {"state": "running", "episodes": 10, "seed": 1000, "options": {}, "progress": [3, 10]}
        )
        return dict(self.runs[0])

    def stop(self):
        self.runs[0].update(state="stopped")


class App:
    def __init__(self):
        self.config = AppConfig()
        self.robots = {"left": SimpleNamespace(kind="simulation", is_connected=True)}
        self.lerobot_datasets, self.lerobot_benchmarks = Datasets(), Benchmarks()
        self.calls: list[tuple[str, dict]] = []
        self.record = {"state": "running", "finished": False, "message": "Step 1"}
        self.vla = SimpleNamespace(
            get_execution=lambda _id: self.record,
            cancel=lambda _id: self.record.update(state="cancelled", finished=True),
        )

    def call_tool(self, name, args, origin):
        self.calls.append((name, args))
        return SimpleNamespace(ok=True, data={"execution_id": "e1"}, error=None)


def show(qtbot, view):
    qtbot.addWidget(view)
    view.resize(1044, 700)
    view.show()
    return view


def shade(picture):
    return picture.image.pixelColor(0, 0).red() if picture.image is not None else -1


def test_an_episode_plays_to_its_end_in_bounded_memory(qtbot):
    app = App()
    view = show(qtbot, DatasetsView(app, TaskRunner()))
    qtbot.waitUntil(lambda: view.list.count() == 1, timeout=3000)
    view.list.setCurrentRow(0)
    player = view.player
    qtbot.waitUntil(lambda: player.count == FRAMES, timeout=3000)  # on this computer, so it loads by itself
    assert "so101 follower. 1500 episodes" in view.subtitle.text() and view.task.text() == "task 0"
    assert list(player.pictures) == CAMERAS[:2]  # the third waits for a person
    top = player.pictures[CAMERAS[0]]
    qtbot.waitUntil(lambda: shade(top) == 0, timeout=3000)
    assert [player.joint.itemText(i) for i in range(2)] == ["Shoulder pan", "Gripper"]
    assert set(player.curves.lines) == {"Position", "Target"}

    player.go_to(130)
    qtbot.waitUntil(lambda: shade(top) == 130, timeout=3000)
    most = 0

    def ended():
        nonlocal most
        most = max(most, len(player._parts))
        return player.step == FRAMES - 1 and not player.transport.playing

    player.go_to(0)
    player.transport.button.click()
    qtbot.waitUntil(ended, timeout=10000)
    assert most <= PARTS_KEPT and shade(top) == FRAMES - 1
    assert {s for s, _ in app.lerobot_datasets.reads} == set(range(0, FRAMES, PART))  # nothing was skipped
    view.camera_boxes[CAMERAS[1]].setChecked(False)
    assert list(player.pictures) == CAMERAS[:1]
    # Episodes beyond the first page have their task too.
    view.episode.setValue(1200)
    qtbot.waitUntil(lambda: view.task.text() == "task 1200" and app.lerobot_datasets.loaded[-1] == 1200, timeout=3000)


def test_a_dataset_on_the_hub_is_downloaded_only_when_asked(qtbot):
    app = App()
    view = show(qtbot, DatasetsView(app, TaskRunner()))
    qtbot.waitUntil(lambda: view.list.count() == 1, timeout=3000)
    view.search_text.setText("pick")
    view.search()
    qtbot.waitUntil(lambda: "Hub" in view.heading.text(), timeout=3000)
    view.list.setCurrentRow(0)
    qtbot.waitUntil(lambda: view.load_button.isVisible(), timeout=3000)
    qtbot.wait(100)
    assert not app.lerobot_datasets.loaded and "downloads" in view.player.empty.message
    app.lerobot_datasets.broken = True
    view.load_button.click()
    qtbot.waitUntil(lambda: any("damaged" in p.message for p in view.player.pictures.values()), timeout=3000)


def test_an_episode_is_repeated_through_the_tool(qtbot):
    app = App()
    view = show(qtbot, DatasetsView(app, TaskRunner()))
    view.search_text.setText("/data/lerobot/me/pick")
    view.search()
    qtbot.waitUntil(lambda: view.player.count == FRAMES, timeout=3000)
    view.replay_button.click()
    qtbot.waitUntil(lambda: view.stop_button.isVisible(), timeout=3000)
    name, args = app.calls[0]
    assert name == "replay_episode" and args["speed"] == 0.5 and args["episode"] == 0
    view.stop_button.click()
    qtbot.waitUntil(lambda: view.replay_text.text() == "Stopped" and view.replay_button.isEnabled(), timeout=3000)


def test_a_benchmark_is_started_followed_and_stopped(qtbot):
    app = App()
    app.config.vla.policies = [PolicyProfile(name="p", path="me/act", revision="abc")]
    view = show(qtbot, BenchmarksView(app, TaskRunner()))
    qtbot.waitUntil(lambda: view.environment.currentData() == "pusht", timeout=3000)
    assert view.policy.currentText() == "me/act"
    view.policy.setEditText("too/large")
    view.start()
    qtbot.waitUntil(lambda: "more memory" in view.problem.text(), timeout=3000)
    view.policy.setEditText("me/act")
    view.start()
    qtbot.waitUntil(lambda: view.result.text() == "Episode 3 of 10 is done.", timeout=3000)
    asked = app.lerobot_benchmarks.asked
    assert asked["revision"] == "abc" and asked["options"] == {} and asked["cameras"] == {} and asked["max_steps"] == 0
    qtbot.waitUntil(lambda: view.timer.isActive() and not view.start_button.isEnabled(), timeout=3000)
    view.stop_button.click()
    qtbot.waitUntil(lambda: view.subtitle.text().startswith("Stopped"), timeout=3000)
    assert not view.timer.isActive()


def test_a_benchmark_on_a_simulation_server_with_other_camera_names(qtbot):
    app = App()
    view = show(qtbot, BenchmarksView(app, TaskRunner()))
    qtbot.waitUntil(lambda: view.environment.currentData() == "pusht", timeout=3000)
    assert "server" not in view.options._rows and "task" in view.options._rows
    view.policy.setEditText("me/act")
    view.server.setText(" tcp/127.0.0.1:7448 ")
    view.max_steps.setValue(5)
    view.cameras.setText("camera1")
    view.start()
    assert "Camera names" in view.problem.text() and not app.lerobot_benchmarks.asked
    view.cameras.setText('{"observation.image": "observation.images.camera1"}')
    view.start()
    qtbot.waitUntil(lambda: bool(app.lerobot_benchmarks.asked), timeout=3000)
    asked = app.lerobot_benchmarks.asked
    assert asked["options"] == {"server.endpoint": "tcp/127.0.0.1:7448"} and asked["max_steps"] == 5
    assert asked["cameras"] == {"observation.image": "observation.images.camera1"}


def test_progress_names_the_task_once_there_are_several():
    assert _progress_text({"progress": [1, 10], "task_number": 1}) == "Episode 1 of 10 is done."
    assert _progress_text({"progress": [1, 10], "task_number": 3}) == "Task 3: episode 1 of 10 is done."


def test_a_result_says_how_uncertain_it_is():
    run = {"episodes": 10, "success_percent": 60.0, "success_interval": [31.0, 83.0]}
    assert result_text(run) == "60 % of 10 episodes succeeded (the true rate is probably between 31 and 83 %)."
    assert result_text({"episodes": 10, "message": "Out of memory"}) == "Out of memory"


def test_a_computer_without_the_video_libraries_says_so(qtbot, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "PyQt6.QtMultimedia", None)
    (tmp_path / "v.mp4").write_bytes(b"")
    player = show(qtbot, VideoPlayer())
    player.open(str(tmp_path / "v.mp4"))
    assert "cannot be played on this computer" in player.picture.message and not player.transport.isEnabled()
    player.close_video()


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg to make a video")
def test_a_video_file_plays(qtbot, tmp_path):
    path = tmp_path / "v.mp4"
    source = "testsrc=duration=1:size=160x120:rate=10"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", source, "-pix_fmt", "yuv420p", str(path)], check=True)
    player = show(qtbot, VideoPlayer())
    player.open(str(path))
    qtbot.waitUntil(lambda: player.picture.image is not None, timeout=8000)
    seen: list[int] = []
    player._player.positionChanged.connect(seen.append)
    player.transport.button.click()
    qtbot.waitUntil(lambda: not player.transport.playing, timeout=8000)
    assert max(seen) >= 900  # it ran to the end, ready to be played again
    player.open(str(tmp_path / "gone.mp4"))
    assert "gone" in player.picture.message and not player.transport.isEnabled()
    player.close_video()
