"""Live simulation visualizer tests: observer camera rendering and offscreen UI panel."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pytestqt")

pytestmark = [pytest.mark.ui]


def test_observer_render_method_is_free_camera_and_not_a_tool():
    from zion_agent.sim.engine import MuJoCoEngine

    engine = MuJoCoEngine("connector", width=160, height=120)
    try:
        rgb1, depth = engine.render_observer(
            width=160, height=120, depth=True, lookat=(0.4, 0.0, 0.15), distance=0.7, azimuth=140.0, elevation=-25.0
        )
        rgb2, _ = engine.render_observer(
            width=160, height=120, lookat=(0.4, 0.0, 0.15), distance=0.7, azimuth=220.0, elevation=-25.0
        )
        assert rgb1.shape == (120, 160, 3) and rgb1.dtype == np.uint8
        assert depth is not None and depth.shape == (120, 160) and float(np.nanmin(depth)) > 0.0
        assert not np.array_equal(rgb1, rgb2)
        # Observer camera rendering is human/debug only: no tool exposes it.
        names = [
            t.name for t in __import__("zion_agent.tools", fromlist=["register_builtin_tools"]).ToolRegistry().list()
        ]
        assert not any("observer" in n or "visualizer" in n for n in names)
    finally:
        engine.close()


def test_robot_capabilities_notes_are_not_split_into_characters():
    from zion_agent.sim.models import ROBOT_MODELS

    for model in ROBOT_MODELS.values():
        assert isinstance(model.notes, tuple) and all(isinstance(n, str) and len(n) > 20 for n in model.notes)
        assert not any(len(n) <= 2 for n in model.notes)


def test_main_screen_shows_the_simulation_cameras_and_recording(make_config, qtbot):
    from PyQt6.QtWidgets import QApplication

    from zion_agent.app import HarnessApp
    from zion_agent.ui import theme
    from zion_agent.ui.main_window import MainWindow

    app = HarnessApp(make_config(robot="sim://rebot_b601_rs/connector", **{"perception.provider": "mock"}))
    app.start()
    theme.apply(QApplication.instance(), "light")
    win = MainWindow(app)
    win.show()
    try:
        view = win.operate_view
        qtbot.waitUntil(lambda: view.scene.image is not None, timeout=10000)
        assert view.scene.image.width() == app.config.ui.viewer_width  # larger than the cameras may be
        before = view.scene.image.copy()
        view.scene.turn(60, 0)
        qtbot.waitUntil(lambda: view.scene.image != before, timeout=10000)
        qtbot.waitUntil(lambda: all(t.picture.image is not None for t in view.wall.tiles.values()), timeout=10000)
        assert len(view.wall.tiles) == 2
        # A picture the agent takes appears below, and a reset removes it.
        app.call_tool("get_image", {"camera": "overhead"}, origin="llm")
        qtbot.waitUntil(lambda: view.agent.pictures.count() == 1, timeout=6000)
        folder = os.environ.get("ZION_SCREENSHOTS")
        if folder:
            Path(folder).mkdir(parents=True, exist_ok=True)
            win.grab().save(str(Path(folder) / "operate.png"))
        view.reset()
        qtbot.waitUntil(lambda: view.agent.pictures.count() == 0 and view.reset_button.isEnabled(), timeout=10000)
        # Changing the scene shows the new one.
        assert app.select_robot("sim://rebot_b601_rs/sorting")["ok"]
        qtbot.waitUntil(lambda: "Sorting" in view.title.text(), timeout=6000)
        qtbot.waitUntil(lambda: all(c.startswith("sim:sorting") for c in view.wall.tiles), timeout=6000)
    finally:
        win.close()
        app.shutdown()
