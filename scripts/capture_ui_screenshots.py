#!/usr/bin/env python3
"""Capture deterministic offscreen screenshots of the desktop UI (single + dual robot).

Writes the PNGs referenced from ``docs/ui.md`` into ``docs/screenshots`` using an
isolated temporary data directory, the real MuJoCo pick_place simulation, fake
RealSense/CAN drivers (for USB setups) and Qt's ``offscreen`` platform.

Run::

    QT_QPA_PLATFORM=offscreen MUJOCO_GL=egl .venv/bin/python scripts/capture_ui_screenshots.py
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from PyQt6.QtWidgets import QApplication, QScrollArea  # noqa: E402

from zion_agent.app import HarnessApp  # noqa: E402
from zion_agent.config import AppConfig  # noqa: E402
from zion_agent.robots.rebot_b601 import ReBotB601RSAdapter  # noqa: E402
from zion_agent.ui.main_window import MainWindow  # noqa: E402
from zion_agent.ui.theme import STYLESHEET  # noqa: E402
from test_cameras import make_fake_rs  # noqa: E402
from test_rebot_adapter import FakeController, FakeMode  # noqa: E402

OUT = ROOT / "docs" / "screenshots"
OUT.mkdir(parents=True, exist_ok=True)


def pump(qapp: QApplication, seconds: float = 0.35) -> None:
    end = time.time() + seconds
    while time.time() < end:
        qapp.processEvents()
        time.sleep(0.01)


def grab(win: MainWindow, qapp: QApplication, name: str) -> None:
    pump(qapp, 0.45)
    win.repaint()
    pump(qapp, 0.15)
    pix = win.grab()
    pix.save(str(OUT / name))
    print("saved", name, pix.width(), pix.height(), flush=True)


def scroll_vertical(view: object, fraction: float) -> bool:
    areas = view.findChildren(QScrollArea) if hasattr(view, "findChildren") else []
    best = None
    best_h = -1
    for a in areas:
        sb = a.verticalScrollBar()
        if sb is not None and sb.maximum() > 0:
            if sb.maximum() > best_h:
                best, best_h = a, sb.maximum()
    if best is None:
        return False
    sb = best.verticalScrollBar()
    sb.setValue(int(sb.maximum() * max(0.0, min(1.0, fraction))))
    return True


def main() -> int:
    data_dir = Path("/tmp/opencode/zion_agent_ui_screenshots_data")
    shutil.rmtree(data_dir, ignore_errors=True)
    cfg = AppConfig()
    cfg.storage.data_dir = str(data_dir)
    cfg.robot = "sim://rebot_b601_rs/pick_place"
    cfg.perception.provider = "fallback"
    cfg.vla.backend = "none"
    cfg.sim.render_width = 320
    cfg.sim.render_height = 240
    cfg.source_setup.configured = False
    cfg.source_setup.source = "simulation"
    cfg.source_setup.simulation_id = "sim://rebot_b601_rs/pick_place"
    # Use fake hardware drivers for screenshot provisioning paths (no physical hardware).
    ReBotB601RSAdapter._resolve_driver = lambda self: (FakeController, FakeMode)
    FakeController.instances.clear()
    qapp = QApplication.instance() or QApplication([])
    qapp.setStyleSheet(STYLESHEET)
    app = HarnessApp(cfg)
    app.start()
    app._rs_module = make_fake_rs()

    win = MainWindow(app, start_in_setup=True)
    win.resize(1480, 920)
    win.show()
    pump(qapp, 0.6)

    # ---- Integrated main UI: workspace live + non-blocking Setup panel open
    win.select_page("Live Sim")
    win.live_view.refresh_all()
    pump(qapp, 0.8)
    grab(win, qapp, "main_ui_setup_open.png")

    # Panel scrolled views (USB 2-robot roster/cameras) while live viewport stays visible.
    win.show_setup(can_go_back=True)
    win.setup_view.choice_usb.click()
    win.setup_view.set_robot_count(2)
    pump(qapp, 0.35)
    grab(win, qapp, "main_ui_setup_open_usb_two_robots.png")
    pump(qapp, 0.25)
    scroll_vertical(win.setup_view, 1.0)
    pump(qapp, 0.25)
    grab(win, qapp, "main_ui_setup_open_scrolled.png")
    scroll_vertical(win.setup_view, 0.0)
    pump(qapp, 0.2)
    win.setup_view.choice_simulation.click()
    pump(qapp, 0.35)
    grab(win, qapp, "source_setup_simulation.png")

    # Save Simulation path (single shared engine), then collapse the panel.
    res_sim = app.apply_source_setup("simulation", simulation_id="sim://rebot_b601_rs/pick_place", save=True)
    win._on_setup_applied(res_sim)
    pump(qapp, 0.6)
    win.collapse_setup()
    pump(qapp, 0.5)
    win.select_page("Live Sim")
    win.live_view.refresh_all()
    pump(qapp, 0.8)
    grab(win, qapp, "main_ui_setup_collapsed.png")

    # ---- Simulation workspace tabs (panel collapsed, full-width workspace)
    win.select_page("Agent")
    grab(win, qapp, "agent.png")
    win.select_page("Live Sim")
    win.live_view.refresh_all()
    pump(qapp, 0.8)
    grab(win, qapp, "live_sim.png")
    win.select_page("Environment")
    win.environment_view.refresh_all()
    grab(win, qapp, "environment.png")
    if scroll_vertical(win.environment_view, 0.9):
        grab(win, qapp, "environment_scrolled.png")
        scroll_vertical(win.environment_view, 0.0)

    # composited fallback segmentation overlay on the Environment preview
    try:
        app.segment("overhead", ["red cube", "green bin"])
        win.environment_view.view_mode.setCurrentText("Segmentation overlay")
        win.environment_view._request_preview(force=True)
        pump(qapp, 1.2)
        grab(win, qapp, "environment_segmented.png")
        win.environment_view.view_mode.setCurrentText("RGB")
        win.environment_view._request_preview(force=True)
        pump(qapp, 0.5)
    except Exception as exc:  # pragma: no cover - screenshot fallback
        print("segmentation screenshot warning:", exc)

    win.select_page("Usage")
    grab(win, qapp, "usage.png")
    win.select_page("Configuration")
    win.config_view.load_from_config()
    grab(win, qapp, "configuration.png")
    scroll_vertical(win.config_view, 0.45)
    grab(win, qapp, "configuration_mid.png")
    scroll_vertical(win.config_view, 1.0)
    grab(win, qapp, "configuration_bottom.png")
    scroll_vertical(win.config_view, 0.0)
    win.select_page("Data")
    grab(win, qapp, "data.png")
    if scroll_vertical(win.data_view, 0.8):
        grab(win, qapp, "data_scrolled.png")
        scroll_vertical(win.data_view, 0.0)

    # ---- Testing view with one POV session / observation
    sid = app.testing.create_session("UI screenshot verification").session_id
    try:
        app.testing.execute_tool(sid, "get_image", {"camera": "overhead", "width": 320, "height": 240})
        app.testing.execute_tool(sid, "localize_object", {"camera": "overhead", "prompts": ["red cube", "green bin"]})
    except Exception as exc:  # pragma: no cover
        print("testing observations warning:", exc)
    win.select_page("Testing")
    win.testing_view.refresh()
    # LLM POV tab
    win.testing_view.tabs.setCurrentIndex(0)
    grab(win, qapp, "testing_pov.png")
    win.testing_view.tabs.setCurrentIndex(2)
    try:
        win.testing_view.refresh_observations()
    except Exception:
        pass
    pump(qapp, 0.5)
    grab(win, qapp, "testing_observations.png")
    win.testing_view.tabs.setCurrentIndex(4)
    grab(win, qapp, "testing.png")
    win.testing_view.tabs.setCurrentIndex(2)
    grab(win, qapp, "testing_evaluation.png")
    win.testing_view.tabs.setCurrentIndex(0)

    # ---- Live Sim gallery / overlay POV (current generation assets)
    try:
        win.select_page("Live Sim")
        win.live_view.refresh_all()
        win.live_view._refresh_image_gallery(force=True)
        win.live_view.image_tabs.setCurrentIndex(1)
        pump(qapp, 0.5)
        grab(win, qapp, "live_sim_gallery.png")
        win.live_view.image_tabs.setCurrentIndex(0)
        idx = win.live_view.pov_view_combo.findText("Latest SAM 3.1 overlay")
        if idx >= 0:
            win.live_view.pov_view_combo.setCurrentIndex(idx)
        pump(qapp, 0.8)
        grab(win, qapp, "live_sim_overlay_pov.png")
    except Exception as exc:  # pragma: no cover
        print("live gallery warning:", exc)

    # ---- Re-opened Setup panel (Collapse button visible, workspace stays live)
    win.show_setup(can_go_back=True)
    grab(win, qapp, "source_setup_reentered.png")

    # ---- Source Setup USB: 1 robot and 2 robots
    win.setup_view.choice_usb.click()
    win.setup_view.set_robot_count(1)
    pump(qapp, 0.35)
    grab(win, qapp, "source_setup_usb_one_robot.png")
    grab(win, qapp, "source_setup_usb.png")
    scroll_vertical(win.setup_view, 1.0)
    grab(win, qapp, "source_setup_usb_bottom.png")
    scroll_vertical(win.setup_view, 0.0)
    win.setup_view.set_robot_count(2)
    pump(qapp, 0.35)
    grab(win, qapp, "source_setup_usb_two_robots.png")
    scroll_vertical(win.setup_view, 1.0)
    grab(win, qapp, "source_setup_usb_two_robots_bottom.png")
    scroll_vertical(win.setup_view, 0.0)

    # ---- Apply two-robot USB setup (fake drivers) -> workspace two-robot states
    FakeController.instances.clear()
    res_usb = app.apply_source_setup(
        "usb",
        usb_robots=[
            {"arm_id": "left", "name": "Left bench arm", "port": "can0", "device_id": "usb-can-0"},
            {"arm_id": "right", "name": "Right bench arm", "port": "can1", "device_id": "usb-can-1"},
        ],
        usb_cameras=[
            {"name": "left overhead", "camera_id": "cam_left", "serial": "123456", "depth": True, "robot_id": "left"},
            {"name": "right wrist", "camera_id": "cam_right", "serial": "123456", "depth": False, "robot_id": "right"},
        ],
        save=True,
    )
    print("two-robot usb setup:", res_usb.get("ok"), res_usb.get("error"), res_usb.get("warnings"))
    win._on_setup_applied(res_usb)
    pump(qapp, 0.7)
    win.collapse_setup()
    pump(qapp, 0.4)

    win.select_page("Environment")
    win.environment_view.refresh_all()
    grab(win, qapp, "workspace_after_usb_setup.png")
    grab(win, qapp, "environment_two_robots.png")
    if scroll_vertical(win.environment_view, 0.9):
        grab(win, qapp, "environment_two_robots_scrolled.png")
        scroll_vertical(win.environment_view, 0.0)
    win.select_page("Agent")
    grab(win, qapp, "agent_two_robots.png")
    win.select_page("Live Sim")
    win.live_view.refresh_all()
    pump(qapp, 0.6)
    grab(win, qapp, "live_sim_two_robots.png")
    win.select_page("Usage")
    grab(win, qapp, "usage_two_robots.png")
    win.select_page("Configuration")
    win.config_view.load_from_config()
    grab(win, qapp, "configuration_two_robots.png")
    scroll_vertical(win.config_view, 1.0)
    grab(win, qapp, "configuration_two_robots_bottom.png")
    scroll_vertical(win.config_view, 0.0)
    win.select_page("Data")
    grab(win, qapp, "data_two_robots.png")
    win.select_page("Testing")
    win.testing_view.refresh()
    win.testing_view.tabs.setCurrentIndex(0)
    grab(win, qapp, "testing_two_robots.png")

    win.close()
    app.shutdown()
    print("DONE screenshots ->", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
