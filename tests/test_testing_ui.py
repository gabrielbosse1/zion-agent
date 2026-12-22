"""Offscreen UI tests for the Testing POV / observation / evaluation view."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("PyQt6")
pytest.importorskip("pytestqt")

from zion_agent.perception.base import rle_encode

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


def test_testing_view_manual_pov_tool_call_observation_and_dataset(testing_ui, qtbot, tmp_path):
    app, win = testing_ui
    win.select_page("Testing")
    tv = win.testing_view
    assert win.stack.currentWidget() is tv
    tv.objective_edit.setText("Inspect robot via testing UI")
    tv.start_fresh()
    qtbot.waitUntil(lambda: tv.current_session_id is not None, timeout=5000)
    assert "reasoning agent of a robotics harness" in tv.system_view.toPlainText()
    assert "Inspect robot via testing UI" in tv.messages_view.toPlainText()
    assert "move_to_pose" in tv.tools_view.toPlainText()
    # Manual tool call through production registry.
    tv.tool_combo.setCurrentIndex(tv.tool_combo.findData("get_robot_state"))
    assert "joint_positions_deg" in tv.tool_schema_view.toPlainText() or "robot_id" in tv.tool_schema_view.toPlainText()
    tv.tool_args_edit.setPlainText("{}")
    tv.execute_tool_btn.click()
    qtbot.waitUntil(lambda: "get_robot_state: ok=True" in tv.tool_result_label.text(), timeout=5000)
    assert '"robot_id"' in tv.tool_result_view.toPlainText()
    # Invalid arguments report same validation errors as model calls.
    tv.tool_combo.setCurrentIndex(tv.tool_combo.findData("move_to_joints"))
    tv.tool_args_edit.setPlainText('{"positions": {"shoulder_pan": "fast"}}')
    tv.execute_tool_btn.click()
    qtbot.waitUntil(lambda: "ok=False" in tv.tool_result_label.text(), timeout=5000)
    assert "invalid_arguments" in tv.tool_result_view.toPlainText()

    # Synthetic observation injection: original image + mask, no fabricated depth.
    rgb = np.zeros((40, 60, 3), dtype=np.uint8)
    rgb[:, :, 1] = 220
    img_path = tmp_path / "obs.jpg"
    Image.fromarray(rgb, mode="RGB").save(img_path, format="JPEG")
    mask = np.zeros((40, 60), dtype=bool)
    mask[10:25, 20:45] = True
    app.testing.observations.register(
        tv.current_session_id,
        {
            "observation_id": "obs_ui",
            "tool": "localize_object",
            "kind": "segmentation_overlay",
            "result_data": {
                "camera": "overhead",
                "provider": "test-double",
                "source_image_path": str(img_path),
                "instances": [
                    {
                        "id": 0,
                        "label": "green patch",
                        "score": 0.9,
                        "bbox_xyxy": [20, 10, 45, 25],
                        "mask_rle": rle_encode(mask),
                    }
                ],
            },
        },
    )
    tv.refresh_observations()
    qtbot.waitUntil(lambda: tv.obs_combo.count() >= 1, timeout=3000)
    idx = tv.obs_combo.findData("obs_ui")
    tv.obs_combo.setCurrentIndex(idx)
    qtbot.wait(100)
    assert tv.mask_list.count() == 1
    assert tv.obs_view._scene.items(), "original image should render"
    assert "INSPECTION-ONLY" in tv.obs_meta_view.toPlainText()
    assert "fabricated" in tv.obs_meta_view.toPlainText()  # missing depth reported honestly
    tv.view_mode_combo.setCurrentText("combined")
    qtbot.wait(100)
    assert tv.obs_view._scene.items()
    # Combined/preview failure for missing depth is shown as explicit text, not invented image.
    tv.view_mode_combo.setCurrentText("depth")
    qtbot.wait(100)
    assert "unavailable" in tv.obs_note.text().lower() and "depth" in tv.obs_note.text().lower()

    # Submit normal final text response ends the interaction.
    tv.response_edit.setPlainText("Final inspection answer.")
    tv.send_text_btn.click()
    qtbot.waitUntil(lambda: tv.session_label.text().endswith("ended"), timeout=5000)
    assert "Final inspection answer." in tv.messages_view.toPlainText()

    # Evaluation with no configured LLM -> infrastructure failure recorded and dataset row appears.
    app.llm.set_provider(None)
    sid = tv.scenario_combo.findData("grasp_cube")
    tv.scenario_combo.setCurrentIndex(sid)
    tv.eval_iters.setValue(2)
    tv.eval_run_btn.click()
    qtbot.waitUntil(lambda: "classification=infrastructure_failure" in tv.eval_status.text(), timeout=8000)
    qtbot.waitUntil(lambda: tv.ds_table.rowCount() >= 1, timeout=4000)
    tv.ds_table.selectRow(0)
    tv.reviewer_edit.setText("ui_tester")
    tv.reject_btn.click()
    qtbot.waitUntil(lambda: "rejected" in tv.ds_status.text(), timeout=3000)
    from zion_agent.testing import list_scenarios

    assert any(s["id"] == "fold_cloth" and s["available"] is False for s in list_scenarios())
    assert tv.tabs.count() == 6
