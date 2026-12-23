"""The Testing screen with the simulation."""

from __future__ import annotations

import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pytestqt")

pytestmark = [pytest.mark.ui]


@pytest.fixture
def testing_ui(make_config, qtbot):
    from PyQt6.QtWidgets import QApplication

    from zion_agent.app import HarnessApp
    from zion_agent.ui.main_window import MainWindow
    from zion_agent.ui.theme import STYLESHEET

    cfg = make_config(robot="sim://rebot_b601_rs/pick_place")
    cfg.sim.render_width = 160
    cfg.sim.render_height = 120
    cfg.perception.provider = "mock"
    cfg.vla.backend = "none"
    app = HarnessApp(cfg)
    app.start()
    QApplication.instance().setStyleSheet(STYLESHEET)
    win = MainWindow(app)
    win.show()
    qtbot.wait(100)
    yield app, win
    try:
        win.close()
    finally:
        app.shutdown()


def test_a_model_that_only_talks_does_not_pass(testing_ui, qtbot):
    from zion_agent.llm.providers import MockLLMProvider

    app, win = testing_ui
    win.select_page("Testing")
    view = win.testing_view
    app.llm.set_provider(MockLLMProvider([{"text": "I lifted the cube."}]))
    view.choose_task("grasp_cube")
    view.steps.setValue(2)
    assert view.run_button.isEnabled()
    view.run_button.click()
    qtbot.waitUntil(lambda: view.result.text() not in ("", "Running"), timeout=30000)
    assert view.result.text() == "Not done: Grasp cube", view.result_note.text()
    assert "Not passed" in view.result_note.text()  # the simulation decides, not the model's claim
    view.tabs.setCurrentIndex(2)
    assert view.samples.rowCount() == 1
    view.samples.selectRow(0)
    assert not view.approve_button.isEnabled()


def test_a_person_moves_the_simulated_robot_as_the_model(testing_ui, qtbot):
    app, win = testing_ui
    win.select_page("Testing")
    win.testing_view.tabs.setCurrentWidget(win.testing_view.model)
    view = win.testing_view.model
    view.task.setText("Move the elbow")
    view.start()
    qtbot.waitUntil(lambda: view.session_id is not None and view.send_button.isEnabled(), timeout=5000)
    view.tool.setCurrentText("move_to_joints")
    view.answer.setPlainText('{"positions": {"shoulder_pan": "fast"}}')
    view.send()
    qtbot.waitUntil(view.send_button.isEnabled, timeout=5000)
    assert "failed" in view.status.text()  # the same check as for a model
    view.tool.setCurrentText("get_robot_state")
    view.send()
    qtbot.waitUntil(view.send_button.isEnabled, timeout=5000)
    assert "finished" in view.status.text()
    assert "joint_positions_deg" in view.texts["Conversation"].toPlainText()
