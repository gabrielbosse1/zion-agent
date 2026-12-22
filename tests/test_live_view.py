"""Live simulation visualizer tests: observer camera rendering and offscreen UI panel."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pytestqt")

pytestmark = [pytest.mark.ui]


def test_observer_render_method_is_free_camera_and_not_a_tool():
    from zion_agent.sim.engine import MuJoCoEngine

    engine = MuJoCoEngine("connector", width=160, height=120)
    try:
        rgb1, depth = engine.render_observer(width=160, height=120, depth=True,
                                             lookat=(0.4, 0.0, 0.15), distance=0.7, azimuth=140.0, elevation=-25.0)
        rgb2, _ = engine.render_observer(width=160, height=120, lookat=(0.4, 0.0, 0.15),
                                         distance=0.7, azimuth=220.0, elevation=-25.0)
        assert rgb1.shape == (120, 160, 3) and rgb1.dtype == np.uint8
        assert depth is not None and depth.shape == (120, 160) and float(np.nanmin(depth)) > 0.0
        assert not np.array_equal(rgb1, rgb2)
        # Observer camera rendering is human/debug only: no tool exposes it.
        names = [t.name for t in __import__("zion_agent.tools", fromlist=["register_builtin_tools"]).ToolRegistry().list()]
        assert not any("observer" in n or "visualizer" in n for n in names)
    finally:
        engine.close()


def test_robot_capabilities_notes_are_not_split_into_characters():
    from zion_agent.sim.models import ROBOT_MODELS

    for model in ROBOT_MODELS.values():
        assert isinstance(model.notes, tuple) and all(isinstance(n, str) and len(n) > 20 for n in model.notes)
        assert not any(len(n) <= 2 for n in model.notes)


def test_live_sim_view_shows_observer_robot_pov_and_interaction(make_config, qtbot):
    from PyQt6.QtWidgets import QApplication

    from zion_agent.app import HarnessApp
    from zion_agent.ui.main_window import MainWindow
    from zion_agent.ui.theme import STYLESHEET

    cfg = make_config(robot="sim://rebot_b601_rs/connector")
    cfg.perception.provider = "mock"
    app = HarnessApp(cfg)
    app.start()
    QApplication.instance().setStyleSheet(STYLESHEET)
    win = MainWindow(app)
    win.show()
    try:
        win.select_page("Live Sim")
        lv = win.live_view
        assert win.stack.currentWidget() is lv
        # External observer renders a live frame and updates with camera controls.
        qtbot.waitUntil(lambda: lv.observer._image is not None, timeout=10000)
        before = lv.observer._image.copy()
        lv._cam_spins["azimuth"].setValue(float(lv._cam_spins["azimuth"].value()) + 60.0)
        qtbot.waitUntil(lambda: lv.observer._image != before, timeout=10000)
        # Robot POV (actual camera feed) is shown separately and labelled.
        qtbot.waitUntil(lambda: lv.pov_label.pixmap() is not None and not lv.pov_label.pixmap().isNull(), timeout=10000)
        # Start a POV session and issue a tool call; the live interaction panel shows it.
        session = app.testing.create_session("Inspect the connector scene from the robot POV")
        sid = session.session_id
        app.testing.execute_tool(sid, "get_robot_state", {})
        qtbot.waitUntil(lambda: sid in lv.interaction_pill.text(), timeout=6000)
        qtbot.waitUntil(lambda: "TOOL CALLS & RESPONSES" in lv.interaction_view.toPlainText(), timeout=6000)
        text = lv.interaction_view.toPlainText()
        assert "get_robot_state" in text and "CURRENT OBJECTIVE" in text
        # Pausing the visualizer is explicit and simulation state is unaffected.
        lv.live_check.setChecked(False)
        assert "PAUSED" in lv.state_pill.text()
        # Reset via production tool works and updates state.
        lv.reset_simulation()
        qtbot.waitUntil(lambda: "RESET" in lv.state_pill.text(), timeout=6000)
    finally:
        win.close()
        app.shutdown()
