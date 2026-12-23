"""Graphical UI smoke and interaction tests (offscreen Qt platform, real HarnessApp + MuJoCo simulation)."""

from __future__ import annotations

from pathlib import Path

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


def test_window_views_and_unified_robot_selector(ui, qtbot):
    app, win = ui
    assert win.windowTitle() == "Zion Agent"
    assert win.stack.currentWidget() is win.operate_view and not win.setup_panel.isVisible()
    assert win.connection_pill.text() == "Simulation: Pick & Place"
    labels = [win.robot_combo.itemText(i) for i in range(win.robot_combo.count())]
    assert any("Simulation: Pick & Place" in l for l in labels)
    assert any("Simulation: Object Sorting" in l for l in labels)
    assert any("Simulation: Connector Manipulation" in l for l in labels)
    assert any("Physical (CAN)" in l for l in labels)
    # Removed placeholders and the mock are marked unsupported/removed.
    assert any("REMOVED" in l and "Mock" in l for l in labels)
    assert any("so101_approx" in l and "REMOVED" in l for l in labels)
    # Same unified combo lists simulation and hardware entries; tools exist and the same pages switch.
    for page in ("Operate", "Agent", "Environment", "Usage", "Configuration", "Data"):
        win.select_page(page)
        qtbot.wait(60)
        assert win.stack.currentWidget() is win.views[page]
    assert win.robot_combo.currentText().startswith("ReBot Arm B601-RS — Simulation: Pick & Place")
    assert win.mode_combo.currentText() == "lightweight"


def test_tool_runner_and_python_runner_in_ui(ui, qtbot):
    app, win = ui
    win.select_page("Agent")
    av = win.agent_view
    av.select_tool("get_robot_state")
    assert '"robot_id"' not in av.tool_args.toPlainText()
    av.run_tool()
    qtbot.waitUntil(lambda: '"ok": true' in av.tool_result.toPlainText(), timeout=5000)
    assert "get_robot_state" in av.tool_result.toPlainText()
    # Invalid arguments are reported, not executed.
    av.select_tool("move_joint")
    av.tool_args.setPlainText('{"joint": "nope", "position": 5}')
    av.run_tool()
    qtbot.waitUntil(lambda: "invalid_joint" in av.tool_result.toPlainText(), timeout=5000)
    # Python runner
    av.python_edit.setPlainText(
        "s = get_robot_state()\nprint('hello from sandbox')\n{'joints': len(s['joint_positions_deg'])}"
    )
    av.python_run_btn.click()
    qtbot.waitUntil(lambda: "── result ──" in av.python_output.toPlainText(), timeout=8000)
    out = av.python_output.toPlainText()
    assert "hello from sandbox" in out and '"joints": 7' in out
    # Trace view recorded the tool calls
    assert "tool.call" in av.trace_view.toPlainText() and "python.executed" in av.trace_view.toPlainText()


def test_objective_todo_and_context_panel(ui, qtbot):
    app, win = ui
    av = win.agent_view
    av.objective_edit.setText("Put the red cube into the green bin")
    av.objective_btn.click()
    qtbot.waitUntil(lambda: "Put the red cube into the green bin" in av.objective_label.text(), timeout=3000)
    app.todo_manager.add_task("Locate the red cube", verification_required=True)
    app.todo_manager.add_task("Place it in the bin")
    av.refresh_todos()
    assert av.todo_tree.topLevelItemCount() == 2
    assert "2" in av.todo_counts_label.text()
    av.compact_context()
    qtbot.waitUntil(lambda: "Execution History Digest" in av.context_view.toPlainText(), timeout=3000)
    assert "Put the red cube into the green bin" in av.context_view.toPlainText()


def test_environment_camera_segmentation_and_robot_controls(ui, qtbot):
    app, win = ui
    win.select_page("Environment")
    ev = win.environment_view
    qtbot.waitUntil(lambda: ev.camera_combo.count() == 2, timeout=3000)
    assert ev.camera_combo.currentText().startswith("overhead")
    # Live preview renders into the label
    qtbot.waitUntil(
        lambda: ev.preview_label.pixmap() is not None and not ev.preview_label.pixmap().isNull(), timeout=6000
    )
    ev.live_check.setChecked(False)
    # Segmentation via UI (mock provider => deterministic 2 instances)
    assert ev.seg_table.rowCount() == 0
    ev.prompt_edit.setText("red cube, green bin")
    ev.segment_btn.click()
    qtbot.waitUntil(lambda: ev.seg_table.rowCount() == 2, timeout=12000)
    assert "mock-segmenter" in ev.seg_status.text() and "NOT SAM 3.1" in ev.seg_status.text()
    assert ev.seg_table.item(0, 0).text() == "red cube"
    assert ev.seg_table.item(0, 3).text() not in ("-", "")  # depth present from sim camera
    assert "Fallback / non-SAM" in ev.perception_status.text()
    # Robot control: joint sliders + apply
    ev.move_duration.setValue(0.3)
    # 10 degrees keeps the gripper safely above the table (30 deg would collide with it and is refused).
    slider = ev._sliders["shoulder_lift"]
    slider.setValue(100)  # 10.0 degrees
    assert ev._slider_labels["shoulder_lift"].text() == "10.0°"
    ev.apply_joints_btn.click()
    qtbot.waitUntil(lambda: abs(app.robot.get_state().joint_positions_deg["shoulder_lift"] - 10.0) < 2.0, timeout=8000)
    qtbot.waitUntil(lambda: "Joint move" in ev.motion_status.text(), timeout=8000)
    assert "reached" in ev.motion_status.text() or "partial" in ev.motion_status.text()
    # Preset button
    ev._run_control_tool("move_home", {})
    qtbot.waitUntil(lambda: abs(app.robot.get_state().joint_positions_deg["shoulder_lift"]) < 2.0, timeout=8000)
    # The arm is within 2 degrees before the move ends; its late result would replace the next one.
    qtbot.waitUntil(lambda: ev.motion_status.text().startswith("move_home:"), timeout=8000)
    # Cartesian move
    ev.pose_spins["x"].setValue(0.32)
    ev.pose_spins["y"].setValue(0.02)
    ev.pose_spins["z"].setValue(0.30)
    ev.move_duration.setValue(0.5)
    ev.move_tcp()
    # Software rendering on a CI runner makes this take 6 to 12 s; the tool itself allows 20 s.
    qtbot.waitUntil(lambda: "TCP move" in ev.motion_status.text() and "…" not in ev.motion_status.text(), timeout=22000)
    assert "reached" in ev.motion_status.text()
    # Emergency stop latches, release clears
    ev._run_control_tool("emergency_stop", {})
    qtbot.waitUntil(lambda: app.robot.estop_latched, timeout=5000)
    qtbot.waitUntil(lambda: "E-STOP" in ev.robot_status.text(), timeout=4000)
    ev._run_control_tool("release_emergency_stop", {})
    qtbot.waitUntil(lambda: not app.robot.estop_latched, timeout=5000)


def test_vla_delegation_panel_reports_verification_needed(ui, qtbot):
    app, win = ui
    # Use the ideal test double so the demonstration backend localises real objects.
    app.perception._provider = GroundTruthSegmentationProvider(app.engine, "overhead_rgb")
    app.call_tool("move_ready", {})
    win.select_page("Environment")
    ev = win.environment_view
    ev.refresh_wam_status()
    qtbot.waitUntil(lambda: ev.wam_act_btn.isEnabled(), timeout=4000)
    assert "NOT SmolVLA" in ev.wam_status.text()
    ev.vla_task.setText("pick up the red cube and place it in the green bin")
    ev.vla_timeout.setValue(60.0)
    ev.wam_act_btn.click()
    qtbot.waitUntil(lambda: "succeeded" in ev.vla_state_label.text(), timeout=30000)
    assert "NOT VERIFIED YET" in ev.vla_notice.text()
    assert '"needs_verification": true' in ev.vla_output.toPlainText()
    cube = next(o for o in app.engine.ground_truth_objects() if o["name"] == "red_cube")
    x, y, z = cube["position_m"]
    assert 0.405 <= x <= 0.535 and 0.135 <= y <= 0.305  # really moved into the bin by the UI-triggered run


def test_config_save_and_apply_writes_data_dir_config(ui, qtbot):
    app, win = ui
    win.select_page("Configuration")
    cv = win.config_view
    cv._fields["llm.model"][0].setText("local-test-model")
    cv._fields["llm.provider"][0].setCurrentText("openai_compatible")
    cv._fields["perception.remote_url"][0].setText("http://192.0.2.10:8765")
    cv._fields["vla.max_steps"][0].setValue(12)
    cv._fields["voice.wake_aliases"][0].setText("dummy, dum e, dumme")
    cv.b_save.click()
    qtbot.waitUntil(lambda: "saved to" in cv.save_label.text(), timeout=8000)
    cfg_file = Path(app.data_dir) / "config.yaml"
    assert cfg_file.exists()
    assert app.config.llm.model == "local-test-model" and app.config.llm.provider == "openai_compatible"
    assert app.config.perception.remote_url == "http://192.0.2.10:8765" and app.config.vla.max_steps == 12
    assert app.config.voice.wake_aliases == ["dummy", "dum e", "dumme"]
    import yaml

    reloaded = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
    assert (
        reloaded["llm"]["model"] == "local-test-model"
        and reloaded["perception"]["remote_url"] == "http://192.0.2.10:8765"
    )
    # Config file lives in the data dir (not in the working directory).
    assert str(cfg_file).startswith(str(app.data_dir))
    # Camera form lists the simulation cameras and can apply an alias.
    assert cv.camera_list.count() == 2
    cv.cam_alias.setText("top")
    cv.apply_camera()
    qtbot.waitUntil(lambda: "Saved camera" in cv.camera_msg.text(), timeout=4000)
    assert app.cameras.resolve("top").endswith("overhead_rgb")


def test_training_settings_have_one_source_of_truth(ui, qtbot):
    app, win = ui
    cv = win.config_view
    before = app.config.to_dict()
    assert cv.build_config().to_dict() == before  # showing the form changes nothing
    assert "training.sft.learning_rate" in cv._fields and "training.grpo.clip_eps" in cv._fields
    assert "training.sft.resume_from" not in cv._fields  # internal
    assert not cv.developer_box.isChecked()
    cv._fields["training.sft.learning_rate"][0].setText("1e-4")
    cv._fields["training.stages"][0].setText("sft, grpo")
    cv.save_and_apply()
    qtbot.waitUntil(lambda: "saved to" in cv.save_label.text(), timeout=8000)
    assert app.config.training.sft.learning_rate == 1e-4 and app.config.training.stages == ["sft", "grpo"]
    cv._fields["training.stages"][0].setText("grpo, sft")
    cv.save_and_apply()
    assert "Invalid configuration" in cv.save_label.text()


def test_mode_switch_and_robot_switch_from_topbar(ui, qtbot):
    app, win = ui
    # Mode switch through the combo (index 1 = normal)
    win.mode_combo.setCurrentIndex(1)
    win.mode_combo.activated.emit(1)
    qtbot.waitUntil(lambda: app.config.mode == "normal", timeout=5000)
    assert app.cameras.get_meta("overhead")["configured"]["width"] == 640
    # Switch to the sorting scene via the unified top-bar selector
    idx = win.robot_combo.findData("sim://rebot_b601_rs/sorting")
    assert idx >= 0
    win.robot_combo.setCurrentIndex(idx)
    win.robot_combo.activated.emit(idx)
    qtbot.waitUntil(
        lambda: app.engine is not None and app.engine.scene == "sorting" and win.robot_combo.isEnabled(), timeout=12000
    )
    assert sorted(c["camera_id"] for c in app.cameras.list_cameras()) == [
        "sim:sorting:overhead_rgb",
        "sim:sorting:wrist_rgb",
    ]
    qtbot.waitUntil(lambda: win.environment_view.camera_combo.count() == 2, timeout=4000)
    assert win.environment_view.camera_combo.itemData(0) == "sim:sorting:overhead_rgb"
    assert app.robot.kind == "simulation" and app.robot.is_connected


def test_usage_and_data_views(ui, qtbot):
    app, win = ui
    # Usage view: memory reported, LLM tokens unavailable
    win.select_page("Usage")
    uv = win.usage_view
    uv.refresh()
    assert "MiB" in uv.rss_val.text() and "MiB" in uv.peak_val.text()
    assert uv.llm_input_val.text() == "Unavailable" and uv.llm_total_val.text() == "Unavailable"
    assert "Unavailable" in uv.llm_window_val.text() or "tokens" in uv.llm_window_val.text()
    assert "No LLM connected" in uv.llm_pill.text()
    assert "Segmentation" in uv.perception_status.text() and "NOT SAM 3.1" in uv.perception_status.text()
    # Data view: record an episode with an observation, stop, inspect and export
    win.select_page("Data")
    dv = win.data_view
    dv.record_edit.setText("UI recording test")
    dv.start_btn.click()
    qtbot.waitUntil(lambda: app.recorder.is_recording, timeout=4000)
    app.call_tool("get_robot_state", {}, origin="ui")
    dv.refresh_episodes()
    dv.stop_btn.click()
    qtbot.waitUntil(lambda: not app.recorder.is_recording, timeout=5000)
    dv.refresh_episodes()
    assert dv.episodes_table.rowCount() == 1
    assert dv.episodes_table.item(0, 1).text() == "UI recording test"
    assert dv.episodes_table.item(0, 2).text() == "completed"
    assert int(dv.episodes_table.item(0, 6).text()) >= 1  # frames stored
    dv.limit_spin.setValue(50)
    dv.refresh_events()
    assert dv.events_table.rowCount() >= 5
    assert dv.events_table.item(0, 0).text() != ""
    dv.events_table.selectRow(0)
    qtbot.waitUntil(lambda: '"kind"' in dv.event_detail.toPlainText(), timeout=3000)
    dv.export_all()
    qtbot.waitUntil(lambda: "Export complete" in dv.export_label.text(), timeout=15000)
    exports = list((app.data_dir / "exports").glob("export_*"))
    assert (
        exports and (exports[0] / "manifest.json").exists() and (exports[0] / "lerobot" / "meta" / "info.json").exists()
    )
    assert "not been validated" in dv.export_label.text()
    uv.refresh()
    assert "NOT SmolVLA" in uv.wam_status.text() or "SmolVLA" in uv.wam_status.text()


def test_end_effector_panel_grasp_orientation_preview_move_linear_and_agent_run(ui, qtbot):
    app, win = ui
    win.select_page("Environment")
    ev = win.environment_view
    app.call_tool("move_ready", {})
    ev.refresh_all()
    qtbot.waitUntil(lambda: ev.move_tcp_btn.isEnabled(), timeout=4000)
    # Default orientation mode is the grasp-pitch convention: 0=up, 90=horizontal, 135=45 deg below horizontal, 180=down.
    assert ev.ori_combo.currentIndex() == 0 and ev.pitch_spin.value() == 135.0
    assert "135" in ev.ori_hint.text() and "45° below horizontal" in ev.ori_hint.text()
    ev.pose_spins["x"].setValue(0.30)
    ev.pose_spins["y"].setValue(-0.08)
    ev.pose_spins["z"].setValue(0.22)
    ev.yaw_spin.setValue(0.0)
    ev.ee_duration.setValue(0.5)
    # Preview IK must not move the robot.
    pos0 = list(app.robot.get_state().tcp_pose.position)
    ev.ik_preview_btn.click()
    qtbot.waitUntil(lambda: "IK preview (robot NOT moved): CONVERGED" in ev.ik_label.text(), timeout=6000)
    assert "approach dir" in ev.ik_label.text() and "pitch 135.0°" in ev.ik_label.text()
    assert max(abs(a - b) for a, b in zip(pos0, app.robot.get_state().tcp_pose.position)) < 1e-6
    # Move TCP with the tilted grasp orientation (pitch 135, yaw 0).
    ev.move_tcp_btn.click()
    # Software rendering on a CI runner makes a move take 6 to 12 s; the tool itself allows 20 s.
    qtbot.waitUntil(lambda: ev.motion_status.text().startswith("TCP move: reached"), timeout=22000)
    assert "approach" not in ev.motion_status.text() or "grasp pitch 135.0°" in ev.motion_status.text()
    from zion_agent.mathutil import approach_angles_from_direction, quat_rotate

    tcp = app.robot.get_state().tcp_pose
    pitch, yaw = approach_angles_from_direction(quat_rotate(tcp.quaternion, [1.0, 0.0, 0.0]))
    assert abs(pitch - 135.0) < 1.5 and abs(yaw) < 1.5
    # Linear move keeping the current orientation (mode index 1) to a lower pose.
    ev.ori_combo.setCurrentIndex(1)
    ev.pose_spins["z"].setValue(0.19)
    ev.ee_duration.setValue(0.5)
    ev.move_linear_btn.click()
    qtbot.waitUntil(lambda: ev.motion_status.text().startswith("Linear move: reached"), timeout=22000)
    assert "waypoints" in ev.motion_status.text()
    tcp2 = app.robot.get_state().tcp_pose
    assert abs(tcp2.position[2] - 0.19) < 0.012
    from zion_agent.mathutil import quat_angle_between

    assert quat_angle_between(tcp2.quaternion, tcp.quaternion) < 0.08
    # Custom orientation input validation is surfaced in the UI.
    ev.ori_combo.setCurrentIndex(3)
    ev.ori_custom.setText("1, 2, 3")
    ev.move_tcp_btn.click()
    qtbot.waitUntil(lambda: "Invalid orientation input" in ev.motion_status.text(), timeout=3000)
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
    for page in ("Operate", "Configuration"):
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
