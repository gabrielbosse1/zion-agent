"""The policies screen with a stand-in application: no LeRobot, no model and no robot."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pytestqt")

from zion_agent.config import AppConfig
from zion_agent.ui.policies_view import PoliciesView, read_pairs
from zion_agent.ui.widgets import TaskRunner

pytestmark = [pytest.mark.ui]


class VLA:
    def __init__(self, config):
        self.config = config
        self.record: dict = {}

    def status(self):
        on = self.config.vla.backend != "none"
        running = self.record and not self.record["finished"]
        return {"available": on, "loaded": False, "running_execution_id": "e1" if running else None}

    def get_execution(self, _id):
        return self.record

    def cancel(self, _id):
        self.record.update(state="cancelled", finished=True)


class App:
    def __init__(self):
        from zion_agent.app import HarnessApp

        self.config = AppConfig()
        self.robots = {"left": None, "right": None}
        self.vla = VLA(self.config)
        self.vla.apply_config = lambda: None
        self.events = SimpleNamespace(publish=lambda _e: None)
        self.make_event = lambda *_a: None
        self.calls: list[dict] = []
        self.save_policies = HarnessApp.save_policies.__get__(self)

    def search_policies(self, text):
        return [{"path": f"someone/act_{text}", "downloads": 12, "tags": []}]

    def call_tool(self, name, args, origin):
        self.calls.append(args)
        self.vla.record = {
            "state": "running",
            "finished": False,
            "progress": 0.4,
            "message": "Step 4 of 10",
            "warnings": ["Camera top was only taken in order"],
        }
        return SimpleNamespace(ok=True, data={"execution_id": "e1"}, error=None)


@pytest.fixture
def view(qtbot, monkeypatch):
    monkeypatch.setattr("zion_agent.config.save_config", lambda _config: None)
    view = PoliciesView(App(), TaskRunner())
    qtbot.addWidget(view)
    view.resize(1040, 700)
    view.show()
    yield view
    view.timer.stop()


def test_a_policy_is_found_added_run_and_stopped(view, qtbot):
    assert view.title.text() == "No policy yet"
    view.add()
    view.save()
    assert "Enter the policy" in view.problem.text()
    view.search_text.setText("pick")
    view.search()
    qtbot.waitUntil(lambda: view.results.count() == 1, timeout=3000)
    view._take(view.results.item(0))
    view.about.setText("Picks up a cube")
    view.arm.setCurrentIndex(view.arm.findData("right"))
    view.cameras.setText("top")
    view.save()
    assert "policy name: camera name" in view.problem.text()
    view.cameras.setText("top: overhead")
    view.joints.setText("right.shoulder_pan, -right.elbow_flex")
    view.save()
    (policy,) = view.app.config.vla.policies
    assert (policy.name, policy.path, policy.arm) == ("act_pick", "someone/act_pick", "right")
    assert policy.cameras == {"top": "overhead"} and policy.joints == ["right.shoulder_pan", "-right.elbow_flex"]
    assert view.app.config.vla.backend == "lerobot"  # the first policy turns policies on
    assert view.subtitle.text() == "Picks up a cube"

    view.tabs.setCurrentIndex(0)
    view.task.setText("Pick up the cube")
    view.run()
    qtbot.waitUntil(lambda: view.state.text() == "Running", timeout=3000)
    assert view.app.calls[0]["policy"] == "act_pick"
    assert "Step 4 of 10" in view.details.text() and "only taken in order" in view.details.text()
    assert not view.run_button.isEnabled() and not view.save_button.isEnabled()
    view.stop_button.click()
    qtbot.waitUntil(lambda: view.state.text() == "Stopped" and view.run_button.isEnabled(), timeout=3000)
    view.remove()
    assert not view.app.config.vla.policies and view.title.text() == "No policy yet"


def test_two_policies_cannot_share_a_name_and_off_says_so(view):
    rows = [{"name": "a", "path": "x/a"}, {"name": "b", "path": "x/b"}]
    view.app.save_policies(rows, selected="b", backend="none", remote_url="http://127.0.0.1:1")
    view.refresh()
    assert view.list.count() == 2 and view.policy == "b"
    assert "Policies are off" in view.why_not.text() and not view.run_button.isEnabled()
    view.name.setText("a")
    view.save()
    assert "same name" in view.problem.text()
    assert [p.name for p in view.app.config.vla.policies] == ["a", "b"]


def test_camera_pairs():
    assert read_pairs("top: overhead, wrist : left wrist,") == {"top": "overhead", "wrist": "left wrist"}
    with pytest.raises(ValueError):
        read_pairs("top:")
