"""Graphical UI smoke and interaction tests (offscreen Qt platform, real HarnessApp + MuJoCo simulation)."""

from __future__ import annotations

import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pytestqt")

from helpers import GroundTruthSegmentationProvider

pytestmark = [pytest.mark.ui, pytest.mark.integration]


@pytest.fixture
def ui(make_config, qtbot):
    """Create a started HarnessApp + MainWindow on the offscreen platform."""
    from zion_agent.app import HarnessApp
    from zion_agent.ui.main_window import MainWindow
    from zion_agent.ui.theme import STYLESHEET

    cfg = make_config()
    cfg.perception.provider = "mock"
    app = HarnessApp(cfg)
    app.start()
    QApplication = __import__("PyQt6.QtWidgets", fromlist=["QApplication"]).QApplication
    QApplication.instance().setStyleSheet(STYLESHEET)
    win = MainWindow(app)
    win.show()
    qtbot.wait(150)
    yield app, win
    try:
        win.close()
    finally:
        app.shutdown()


def test_every_screen_opens(ui, qtbot):
    app, win = ui
    assert win.windowTitle() == "Zion Agent"
    assert win.stack.currentWidget() is win.operate_view
    assert win.connection_pill.text() == "Simulation: Pick & Place"
    for page in win.views:
        win.select_page(page)
        qtbot.wait(60)
        assert win.stack.currentWidget() is win.views[page]


def test_a_script_moves_the_robot_and_the_log_shows_it(ui, qtbot):
    app, win = ui
    console = win.console_view
    console.choose_tool("get_robot_state")
    console.run_tool()
    qtbot.waitUntil(lambda: console.tool_state.text().startswith("Finished"), timeout=5000)
    assert "joint_positions_deg" in console.tool_result.toPlainText()
    console.choose_tool("move_joint")
    console.arguments.setPlainText('{"joint": "nope", "position": 5}')
    console.run_tool()
    qtbot.waitUntil(lambda: "invalid_joint" in console.tool_result.toPlainText(), timeout=5000)
    console.script.setPlainText("s = get_robot_state()\n{'joints': len(s['joint_positions_deg'])}")
    console.run_script()
    qtbot.waitUntil(console.script_button.isEnabled, timeout=8000)
    assert '"joints": 7' in console.script_result.toPlainText()
    win.select_page("Activity")
    table = win.activity_view.table

    def said():
        return [table.item(r, 1).text() for r in range(table.rowCount())]

    qtbot.waitUntil(lambda: any(t.startswith("Move joint failed") for t in said()), timeout=5000)
    assert any(t.startswith("Script: Get robot state") for t in said())


def test_a_simulated_camera_shows_its_picture_and_finds_objects(ui, qtbot):
    app, win = ui
    win.select_page("Cameras")
    view = win.cameras_view
    assert view.list.count() == 2 and view.camera == "sim:pick_place:overhead_rgb"
    qtbot.waitUntil(lambda: view.picture.image is not None, timeout=6000)
    view.phrases.setText("red cube, green bin")
    view.find_button.click()
    qtbot.waitUntil(lambda: view.table.rowCount() == 2, timeout=12000)
    assert "mock" in view.find_text.text()  # says which model looked
    assert view.table.item(0, 0).text() == "red cube"
    assert view.table.item(0, 2).text() and view.table.item(0, 3).text()  # this camera has depth and a place
    assert not view.live_button.isHidden()


def test_joints_and_presets_from_the_robots_screen(ui, qtbot):
    app, win = ui
    win.select_page("Robots")
    control = win.robots_view.control
    qtbot.waitUntil(control.move_joints_button.isEnabled, timeout=5000)
    # 10 degrees keeps the gripper safely above the table (30 deg would collide with it and is refused).
    control.sliders["shoulder_lift"].setValue(100)
    control.joint_time.setValue(0.3)
    control.move_joints_button.click()
    qtbot.waitUntil(lambda: abs(app.robot.get_state().joint_positions_deg["shoulder_lift"] - 10.0) < 2.0, timeout=12000)
    qtbot.waitUntil(lambda: not control._busy, timeout=12000)
    control.preset_buttons[0].click()
    qtbot.waitUntil(lambda: abs(app.robot.get_state().joint_positions_deg["shoulder_lift"]) < 2.0, timeout=12000)


def test_a_policy_run_from_its_screen_moves_the_robot_and_asks_for_a_check(ui, qtbot):
    app, win = ui
    # Use the ideal test double so the demonstration backend localises real objects.
    app.perception._provider = GroundTruthSegmentationProvider(app.engine, "overhead_rgb")
    app.call_tool("move_ready", {})
    win.select_page("Policies")
    view = win.policies_view
    assert app.config.vla.backend == "demonstration" and view.title.text() == "Scripted demonstration"
    view.task.setText("pick up the red cube and place it in the green bin")
    view.seconds.setValue(60.0)
    view.run_button.click()
    qtbot.waitUntil(lambda: view.state.text().startswith("Finished"), timeout=30000)
    assert "Check the scene" in view.state.text()
    cube = next(o for o in app.engine.ground_truth_objects() if o["name"] == "red_cube")
    x, y, z = cube["position_m"]
    assert 0.405 <= x <= 0.535 and 0.135 <= y <= 0.305  # really moved into the bin by the UI-triggered run


def test_mode_and_simulation_can_be_changed(ui, qtbot):
    app, win = ui
    win.select_page("Settings")
    mode = win.settings_view.rows["mode"].field
    mode.setCurrentIndex(mode.findData("normal"))
    win.settings_view.save_button.click()
    qtbot.waitUntil(lambda: app.config.mode == "normal", timeout=5000)
    qtbot.waitUntil(lambda: app.cameras.get_meta("overhead")["configured"]["width"] == 640, timeout=5000)
    win.select_page("Robots")
    robots = win.robots_view
    row = robots.scene.findData("sim://rebot_b601_rs/sorting")
    assert row >= 0
    robots.scene.setCurrentIndex(row)
    robots.start_simulation()
    qtbot.waitUntil(lambda: app.engine is not None and app.engine.scene == "sorting", timeout=12000)
    cameras = ["sim:sorting:overhead_rgb", "sim:sorting:wrist_rgb"]
    qtbot.waitUntil(lambda: sorted(win.cameras_view._cameras) == cameras, timeout=4000)
    qtbot.waitUntil(lambda: "Sorting" in win.connection_pill.text(), timeout=4000)
    assert app.robot.kind == "simulation" and app.robot.is_connected


def test_recording_an_episode_in_the_simulation(ui, qtbot):
    app, win = ui
    win.select_page("Recordings")
    view = win.recordings_view
    view.task.setText("UI recording test")
    view.toggle_recording()
    qtbot.waitUntil(lambda: app.recorder.is_recording and view.record_button.isEnabled(), timeout=5000)
    app.call_tool("get_image", {"camera": "overhead"}, origin="ui")
    view.toggle_recording()
    qtbot.waitUntil(lambda: not app.recorder.is_recording and view.list.count() == 1, timeout=10000)
    view.list.setCurrentRow(0)
    qtbot.waitUntil(lambda: view.values["State"].text() == "Finished", timeout=5000)
    assert view.title.text() == "UI recording test"
    assert int(view.values["Contents"].text().split()[0]) >= 1  # pictures
    view.export()
    qtbot.waitUntil(lambda: "exported to" in view.note.text(), timeout=15000)
    assert "not tested" in view.note.text()
    export = next((app.data_dir / "exports").glob("export_*"))
    assert (export / "manifest.json").exists() and (export / "lerobot" / "meta" / "info.json").exists()


def test_tool_point_moves_and_the_agent_runs(ui, qtbot):
    from zion_agent.mathutil import approach_angles_from_direction, quat_angle_between, quat_rotate

    app, win = ui
    app.call_tool("move_ready", {})
    win.select_page("Robots")
    control = win.robots_view.control
    qtbot.waitUntil(control.move_tool_button.isEnabled, timeout=5000)

    def finish(button):
        control.result.setText("")
        button.click()
        # Software rendering on a CI runner makes a move take 6 to 12 s; the tool itself allows 20 s.
        qtbot.waitUntil(lambda: control.result.text() != "" and not control._busy, timeout=25000)
        return control.result.text()

    # Tilt: 0 up, 90 horizontal, 135 half way down, 180 down.
    assert control.orientation.currentData() == "angles" and control.tilt.value() == 135.0
    for axis, value in (("x", 0.30), ("y", -0.08), ("z", 0.22)):
        control.position[axis].setValue(value)
    control.tool_time.setValue(0.5)
    before = list(app.robot.get_state().tcp_pose.position)
    assert "can reach this" in finish(control.check_button)
    assert max(abs(a - b) for a, b in zip(before, app.robot.get_state().tcp_pose.position)) < 1e-6
    finish(control.move_tool_button)
    tcp = app.robot.get_state().tcp_pose
    assert max(abs(a - b) for a, b in zip((0.30, -0.08, 0.22), tcp.position)) < 0.012, control.result.text()
    pitch, yaw = approach_angles_from_direction(quat_rotate(tcp.quaternion, [1.0, 0.0, 0.0]))
    assert abs(pitch - 135.0) < 1.5 and abs(yaw) < 1.5
    # A straight line that keeps the direction.
    control.orientation.setCurrentIndex(control.orientation.findData("keep"))
    control.position["z"].setValue(0.19)
    finish(control.line_button)
    lower = app.robot.get_state().tcp_pose
    assert abs(lower.position[2] - 0.19) < 0.012 and quat_angle_between(lower.quaternion, tcp.quaternion) < 0.08
    control.orientation.setCurrentIndex(control.orientation.findData("quaternion"))
    control.numbers.setText("1, 2, 3")
    control.move_tool_button.click()
    assert "Enter 4 numbers" in control.result.text()
    # The agent: off without a language model, on once one is configured.
    win.select_page("Operate")
    panel = win.operate_view.agent
    assert not panel.send_button.isEnabled() and "No language model" in panel.status.text()
    from zion_agent.llm.providers import MockLLMProvider

    app.llm.set_provider(
        MockLLMProvider(
            [
                {
                    "tool_calls": [
                        {
                            "id": "1",
                            "name": "move_to_pose",
                            "arguments": {
                                "x": 0.31,
                                "y": -0.04,
                                "z": 0.26,
                                "approach_pitch_deg": 140,
                                "approach_yaw_deg": 0,
                                "duration_s": 0.5,
                            },
                        }
                    ]
                },
                {"text": "Moved the TCP; please verify."},
            ]
        )
    )
    panel.refresh()
    panel.ask.setPlainText("Move the gripper to a 40-degree tilted pose")
    assert panel.may_move.isChecked() and panel.send_button.isEnabled()
    panel.send_button.click()
    assert panel.running
    qtbot.waitUntil(lambda: not panel.running, timeout=30000)  # one move may take 20 s here
    steps = [panel.steps.item(i).text() for i in range(panel.steps.count())]
    assert "Move the gripper to a 40-degree tilted pose" in steps and "Moved the TCP; please verify." in steps
    assert any(s.startswith("Move to pose: x 0.31") for s in steps)
    tcp3 = app.robot.get_state().tcp_pose
    assert abs(tcp3.position[2] - 0.26) < 0.015 and abs(tcp3.position[0] - 0.31) < 0.015
    pitch3, _ = approach_angles_from_direction(quat_rotate(tcp3.quaternion, [1.0, 0.0, 0.0]))
    assert abs(pitch3 - 140.0) < 1.5


def test_window_close_shuts_down_harness(make_config, qtbot):
    from zion_agent.app import HarnessApp
    from zion_agent.ui.main_window import MainWindow

    cfg = make_config()
    app = HarnessApp(cfg)
    app.start()
    win = MainWindow(app)
    win.show()
    qtbot.wait(150)
    win.close()
    qtbot.waitUntil(lambda: app._shutdown_done, timeout=5000)
    assert app.robot is None and app.engine is None


def test_routine_refresh_does_not_replace_a_result_message(ui, monkeypatch):
    _, win = ui
    monkeypatch.setattr(win.app, "robot_error", "The cable is unplugged.")
    win._show_notice("Setup saved")
    win._periodic_refresh()
    assert win.statusBar().currentMessage() == "Setup saved"
    monkeypatch.setattr(win, "_notice_until", 0.0)
    win._periodic_refresh()
    assert win.statusBar().currentMessage() == "The cable is unplugged."


def test_emergency_stop_is_one_press_on_every_screen_and_release_is_another(ui, qtbot):
    app, win = ui
    for page in ("Operate", "Settings"):
        win.select_page(page)
        assert win.stop_button.isVisible() and win.stop_button.isEnabled()
    win.stop_button.click()
    win.stop_button.click()  # pressing twice in a hurry does not undo it
    qtbot.waitUntil(lambda: app.estop_latched, timeout=5000)
    qtbot.waitUntil(lambda: win.release_button.isVisible(), timeout=5000)
    assert "Emergency stop is on" in win.connection_pill.text()
    win.release_button.click()
    qtbot.waitUntil(lambda: not app.estop_latched and not win.release_button.isVisible(), timeout=5000)
    assert win.connection_pill.text() == "Simulation: Pick & Place"


def test_many_quick_background_tasks_all_report_on_the_ui_thread(qtbot):
    import threading

    from zion_agent.ui.widgets import TaskRunner

    runner, done, failed, threads = TaskRunner(), [], [], set()

    def fail(i):
        raise ValueError(i)

    for i in range(300):
        runner.submit(lambda i=i: i, lambda r: (done.append(r), threads.add(threading.get_ident())))
        runner.submit(lambda i=i: fail(i), None, failed.append)
    qtbot.waitUntil(lambda: len(done) == len(failed) == 300, timeout=20000)
    assert sorted(done) == list(range(300)) and threads == {threading.get_ident()}
