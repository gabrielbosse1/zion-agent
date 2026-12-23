"""The Activity, Recordings, Console, System and Testing screens, without a robot or MuJoCo."""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("PyQt6")
pytest.importorskip("pytestqt")

from PyQt6.QtWidgets import QMessageBox

from zion_agent.events import Event
from zion_agent.llm.providers import MockLLMProvider
from zion_agent.perception.base import rle_encode

pytestmark = pytest.mark.ui


@pytest.fixture
def window(make_config, qtbot):
    from zion_agent.app import HarnessApp
    from zion_agent.ui.main_window import MainWindow

    config = make_config(robot="none")
    config.perception.provider = "none"
    config.vla.backend = "none"
    app = HarnessApp(config)
    app.start()
    win = MainWindow(app)
    win.resize(1180, 760)
    win.show()
    yield app, win
    win.close()


def rows(table, column=1):
    return [table.item(r, column).text() for r in range(table.rowCount())]


def test_every_screen_fits_a_small_window(window, qtbot):
    _, win = window
    for page in win.views:
        win.select_page(page)
        assert win.stack.currentWidget() is win.views[page]
    assert win.minimumSizeHint().width() <= 1180 and win.minimumSizeHint().height() <= 760


def test_a_screen_reader_can_name_every_field(window):
    from PyQt6.QtWidgets import QAbstractSpinBox, QComboBox, QLabel, QLineEdit, QPlainTextEdit, QTableWidget

    kinds = (QLineEdit, QAbstractSpinBox, QComboBox, QPlainTextEdit, QTableWidget)
    nameless = []
    for page, view in window[1].views.items():
        named = {label.buddy() for label in view.findChildren(QLabel) if label.buddy() is not None}
        for field in (f for kind in kinds for f in view.findChildren(kind)):
            inside = isinstance(field.parent(), (QComboBox, QAbstractSpinBox))
            if not inside and not field.accessibleName() and field not in named:
                nameless.append((page, type(field).__name__, field.toolTip()))
    assert nameless == []


def test_the_space_bar_does_not_stop_the_robots_at_the_start(window):
    win = window[1]
    assert win.focusWidget() is win.operate_view.agent.ask


def test_the_main_screen_opens_the_settings_of_the_language_model(window):
    win = window[1]
    win.operate_view.agent.settings_button.click()
    assert win.sidebar.currentItem().text() == "Settings"
    assert win.settings_view.pages.currentItem().text() == "Language model"


def test_without_a_robot_the_main_screen_leads_to_the_robots(window):
    win = window[1]
    assert not win.operate_view.robots_button.isHidden()
    win.operate_view.robots_button.click()
    assert win.sidebar.currentItem().text() == "Robots"


def test_a_benchmark_cannot_start_before_lerobot_answers(window):
    view = window[1].benchmarks_view
    view._types = {}
    view._show_list([])
    assert not view.start_button.isEnabled() and "LeRobot" in view.start_button.toolTip()
    view._types = {"pusht": {"options": []}}
    view._show_list([])
    assert view.start_button.isEnabled()


def test_the_arrow_keys_reach_every_screen(window, qtbot):
    from PyQt6.QtCore import Qt

    win, seen = window[1], []
    win.select_page("Operate")
    for _ in win.views:
        seen.append(win.sidebar.currentItem().text())
        assert win.stack.currentWidget() is win.views[seen[-1]]
        qtbot.keyClick(win.sidebar, Qt.Key.Key_Down)
    assert sorted(seen) == sorted(win.views)


def test_the_log_tells_what_happened(window, qtbot):
    app, win = window
    view = win.activity_view
    win.select_page("Activity")
    app.call_tool("todo_list", {}, origin="llm")
    app.call_tool("move_joint", {"joint": "elbow_flex", "position": 5}, origin="ui")
    qtbot.waitUntil(lambda: any("failed" in t for t in rows(view.table)), timeout=5000)
    assert any(t.startswith("Agent: ") for t in rows(view.table))
    view.filter.setCurrentText("Problems")
    qtbot.waitUntil(lambda: 0 < view.table.rowCount() and all("failed" in t for t in rows(view.table)), timeout=5000)
    view.table.selectRow(0)
    assert json.loads(view.detail.toPlainText())["data"]["ok"] is False
    # A chosen event stays while new ones arrive.
    seq = view._chosen_event()["seq"]
    app.call_tool("move_joint", {"joint": "elbow_flex", "position": 6}, origin="ui")
    view.read_log()
    qtbot.waitUntil(lambda: view.table.rowCount() == 2, timeout=5000)
    assert view._chosen_event()["seq"] == seq
    view.search.setText("no such thing")
    qtbot.waitUntil(lambda: view.log_note.text() == "Nothing matches.", timeout=5000)


def test_a_person_changes_the_plan(window, qtbot, monkeypatch):
    app, win = window
    view = win.activity_view
    app.set_objective("Clear the table")
    app.todo_manager.add_task("Find the cube", verification_required=True)
    view.refresh_plan()
    assert view.objective.text() == "Clear the table"
    assert not view.change_button.isEnabled()
    view.tree.setCurrentItem(view.tree.topLevelItem(0))
    view.new_step.setText("Look from above")
    view.add_step()  # inside the chosen step
    assert view.tree.topLevelItemCount() == 1 and view.tree.topLevelItem(0).childCount() == 1
    view.tree.setCurrentItem(view.tree.topLevelItem(0).child(0))
    view.change_step("done")
    assert view.tree.topLevelItem(0).child(0).text(1) in ("Done", "Done, not checked")
    view.tree.setCurrentItem(view.tree.topLevelItem(0))
    view.change_step("checked")
    assert view.tree.topLevelItem(0).text(1) == "Done, checked"
    monkeypatch.setattr(QMessageBox, "question", lambda *_a: QMessageBox.StandardButton.No)
    view.change_step("delete")
    assert view.tree.topLevelItemCount() == 1
    monkeypatch.setattr(QMessageBox, "question", lambda *_a: QMessageBox.StandardButton.Yes)
    view.change_step("delete")
    assert view.tree.topLevelItemCount() == 0


def test_the_summary_for_the_model(window, qtbot):
    app, win = window
    view = win.activity_view
    app.set_objective("Clear the table")
    view.tabs.setCurrentIndex(1)
    assert "Clear the table" in view.summary.toPlainText()
    view.compact()
    qtbot.waitUntil(view.compact_button.isEnabled, timeout=5000)
    assert "Execution History Digest" in view.summary.toPlainText()


def test_the_console_runs_a_tool_and_a_script(window, qtbot):
    _, win = window
    view = win.console_view
    view.choose_tool("todo_list")
    view.run_tool()
    qtbot.waitUntil(lambda: view.tool_state.text().startswith("Finished"), timeout=5000)
    assert json.loads(view.tool_result.toPlainText())["ok"] is True
    view.arguments.setPlainText("{not json")
    view.run_tool()
    assert "not valid JSON" in view.tool_state.text()
    view.script.setPlainText("print('hello')\n1 + 1")
    view.run_script()
    qtbot.waitUntil(view.script_button.isEnabled, timeout=15000)
    assert "hello" in view.script_result.toPlainText() and "2" in view.script_result.toPlainText()
    view.script.setPlainText("1 / 0")
    view.run_script()
    qtbot.waitUntil(view.script_button.isEnabled, timeout=15000)
    assert view.script_state.text().startswith("Failed") and "zero" in view.script_state.text()


def test_the_system_screen_reports_only_what_is_known(window, qtbot):
    _, win = window
    view = win.system_view
    view.refresh()
    qtbot.waitUntil(lambda: view.values["Processor"].text() != "Not read yet", timeout=5000)
    values = {name: label.text() for name, label in view.values.items()}
    assert "MB" in values["Memory of the application"] or "GB" in values["Memory of the application"]
    assert values["Tokens read"] == "The service did not report any"
    assert values["SAM 3.1"].startswith("Not available")
    assert values["Policy"] == "Off"


def test_recordings_lists_episodes_and_videos(window, qtbot, monkeypatch):
    app, win = window
    view = win.recordings_view
    folder = app.data_dir / "testing" / "attempts" / "grasp_cube" / "attempt_001"
    folder.mkdir(parents=True)
    (folder / "attempt.mp4").write_bytes(b"not a video")
    meta = {"duration_s": 4.0, "hud_verification": {"outcome": "success"}}
    (folder / "meta.json").write_text(json.dumps(meta))
    win.select_page("Recordings")
    qtbot.waitUntil(lambda: view.list.count() == 1, timeout=5000)
    view.list.setCurrentRow(0)
    assert view.values["State"].text() == "Checked: done" and view.values["Length"].text() == "4.0s"
    view.task.setText("Stack two cubes")
    view.toggle_recording()
    qtbot.waitUntil(lambda: view.record_button.text() == "Stop recording", timeout=5000)
    assert view.failed_button.isVisible()
    view.toggle_recording()
    qtbot.waitUntil(lambda: view.record_button.text() == "Record an episode", timeout=5000)
    view.list.setCurrentRow(0)
    qtbot.waitUntil(lambda: view.values["State"].text() == "Finished", timeout=5000)
    assert view.title.text() == "Stack two cubes" and view.values["State"].text() == "Finished"
    assert not view.player.isVisible() and view.delete_button.isVisible()
    monkeypatch.setattr(QMessageBox, "question", lambda *_a: QMessageBox.StandardButton.Yes)
    view.delete()
    qtbot.waitUntil(lambda: view.list.count() == 1, timeout=5000)


def test_a_person_does_the_work_of_the_model(window, qtbot, tmp_path):
    app, win = window
    win.select_page("Testing")
    win.testing_view.tabs.setCurrentWidget(win.testing_view.model)
    view = win.testing_view.model
    assert not view.answer_box.isVisible()
    view.start()
    assert view.status.text() == "Enter a task first."
    view.task.setText("Look around")
    view.start()
    qtbot.waitUntil(lambda: view.answer_box.isVisible() and view.send_button.isEnabled(), timeout=5000)
    assert "Look around" in view.texts["Conversation"].toPlainText()
    assert "todo_list" in view.texts["Tools"].toPlainText()
    view.tool.setCurrentText("todo_list")
    view.send()
    qtbot.waitUntil(view.send_button.isEnabled, timeout=5000)
    assert view.status.text().endswith("finished.")

    rgb = np.zeros((40, 60, 3), dtype=np.uint8)
    rgb[:, :, 1] = 220
    path = tmp_path / "seen.png"
    Image.fromarray(rgb).save(path)
    mask = np.zeros((40, 60), dtype=bool)
    mask[10:25, 20:45] = True
    instance = {
        "id": 0,
        "label": "green patch",
        "score": 0.9,
        "bbox_xyxy": [20, 10, 45, 25],
        "mask_rle": rle_encode(mask),
    }
    found = {"camera": "overhead", "source_image_path": str(path), "instances": [instance]}
    record = {"observation_id": "seen", "tool": "localize_object", "kind": "segmentation_overlay", "result_data": found}
    app.testing.observations.register(view.session_id, record)
    view.refresh()
    view.reads.setCurrentRow(4)
    assert view.masks.count() == 1 and view.masks.item(0).text() == "green patch 90 %"
    assert view.picture.image is not None
    view.mode.setCurrentText("Depth")
    assert view.picture.image is None and "epth" in view.picture.message  # says that there is none

    view.kind.setCurrentIndex(view.kind.findData("finish"))
    view.answer.setPlainText("There is a green patch.")
    view.send()
    qtbot.waitUntil(lambda: not view.answer_box.isVisible(), timeout=5000)
    assert "There is a green patch." in view.texts["Conversation"].toPlainText()


def test_testing_a_model_shows_the_result_and_keeps_a_sample(window, qtbot, monkeypatch):
    app, win = window
    view = win.testing_view
    win.select_page("Testing")
    view.choose_task("grasp_cube")
    assert not view.run_button.isEnabled() and "No language model" in view.provider.text()
    view.choose_task("fold_cloth")
    assert "cloth" in view.task_text.text() and not view.run_button.isEnabled()
    app.llm.set_provider(MockLLMProvider([]))
    record = {
        "classification": "failure",
        "verification": {"checks": [{"description": "The cube is lifted", "passed": False}]},
        "diagnosis": {"findings": [{"message": "The gripper closed beside the cube"}]},
    }
    monkeypatch.setattr(app.testing, "evaluate_scenario", lambda *_a, **_k: record)
    view.choose_task("grasp_cube")
    assert view.run_button.isEnabled()
    view.run_test()
    qtbot.waitUntil(lambda: view.result.text() == "Not done: Grasp cube", timeout=5000)
    assert "Not passed: The cube is lifted" in view.result_note.text()
    assert "beside the cube" in view.result_note.text()
    app.llm.set_provider(None)

    session = {"session_id": "s1", "objective": "Lift the cube", "messages": [], "tool_calls": []}
    app.testing.dataset.add_from_evaluation({**record, "run_id": "r1", "session": session})
    view.refresh_samples()
    view.samples.selectRow(0)
    assert not view.approve_button.isEnabled()  # it was not done
    view.review("reject")
    assert "name" in view.sample_note.text()
    view.reviewer.setText("Tester")
    view.review("reject")
    assert view.samples.item(0, 2).text() == "Rejected"


def test_events_become_sentences():
    from zion_agent.ui.activity_view import event_text

    failed = {"kind": "tool.result", "data": {"tool": "move_joint", "ok": False, "error": {"message": "No robot"}}}
    assert event_text(failed).endswith("failed. No robot")
    assert event_text({"kind": "policy.saved", "data": {"message": "x"}}) == "Policy saved: x"
    assert event_text(Event(kind="ui.ready", data={}).__dict__) == "The window opened"
