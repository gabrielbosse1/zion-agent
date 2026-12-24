"""The settings screen."""

from __future__ import annotations

import pytest
import yaml

from zion_agent.app import HarnessApp
from zion_agent.config import AppConfig, setting_level
from zion_agent.ui.settings_view import PAGES, SettingsView, get_path
from zion_agent.ui.widgets import TaskRunner


@pytest.fixture
def screen(make_config, qtbot):
    app = HarnessApp(make_config(robot="none"))
    app.start()
    view = SettingsView(app, TaskRunner())
    qtbot.addWidget(view)
    view.show()
    yield app, view
    view.runner.forget()
    app.shutdown()


def shown(view):
    return {path for path, row in view.rows.items() if not row.field.isHidden()}


def test_every_setting_is_on_one_page_and_none_can_be_forgotten(screen):
    _, view = screen
    config, missing = AppConfig(), []

    def look(section, path):
        from dataclasses import fields, is_dataclass

        for f in fields(section):
            value, where = getattr(section, f.name), f"{path}{f.name}"
            if setting_level(section, f.name) == "internal" or isinstance(value, dict):
                continue
            if is_dataclass(value):
                look(value, f"{where}.")
            elif where not in view.rows:
                missing.append(where)

    look(config, "")
    # Only the budgets, which nothing enforces, and the environments of the PPO stage are left to the file.
    assert [m for m in missing if not m.startswith("memory.")] == ["training.rl.train_envs", "training.rl.eval_envs"]
    assert "training.sft.resume_from" not in view.rows and "vla.backend" not in view.rows


def test_changed_settings_are_checked_saved_and_applied(screen, qtbot):
    app, view = screen
    rows = view.rows
    assert view.build_config().to_dict() == app.config.to_dict()  # showing them changes nothing
    assert not view.save_button.isEnabled()
    rows["vla.max_steps"].field.setText("0")
    assert not view.save_button.isEnabled() and "at least 1" in rows["vla.max_steps"].note.text()
    rows["vla.max_steps"].field.setText("12")
    rows["llm.model"].field.setText("local-test-model")
    provider = rows["llm.provider"].field
    provider.setCurrentIndex(provider.findData("openai_compatible"))
    rows["voice.wake_aliases"].field.setText("dummy, dum e")
    rows["training.sft.learning_rate"].field.setText("1e-4")
    rows["perception.track_distance_m"].field.setText("0.05")
    assert "Default: 1000" in rows["vla.max_steps"].note.text()
    app.config.hardware.max_robots = 9  # changed elsewhere while this screen was open
    view.save_button.click()
    qtbot.waitUntil(lambda: view.message.text() == "Saved.", timeout=8000)
    assert app.config.vla.max_steps == 12 and app.config.llm.provider == "openai_compatible"
    assert app.config.voice.wake_aliases == ["dummy", "dum e"] and app.config.hardware.max_robots == 9
    assert app.object_tracker.gate_m == 0.05
    saved = yaml.safe_load((app.data_dir / "config.yaml").read_text(encoding="utf-8"))
    assert saved["llm"]["model"] == "local-test-model" and saved["training"]["sft"]["learning_rate"] == 1e-4


def test_settings_that_do_not_fit_together_are_not_saved(screen):
    app, view = screen
    view.rows["training.stages"].field.setText("grpo, sft")
    view.save_button.click()
    assert view.message.text().startswith("Not saved:") and app.config.training.stages == [
        "sft",
        "grpo",
        "tool_rl",
        "rl",
    ]
    view.undo_button.click()
    assert view.rows["training.stages"].field.text() == "sft, grpo, tool_rl, rl" and not view.save_button.isEnabled()


def test_search_looks_on_every_page_and_developer_settings_are_hidden(screen):
    _, view = screen
    view.open_page("Simulation")
    assert shown(view) == {"sim.render_width", "sim.render_height", "sim.gravity_compensation"}
    view.developer.setChecked(True)
    assert "sim.solver_iterations" in shown(view)
    view.search.setText("fastest joint")
    assert {p.split(".")[0] for p in shown(view)} == {"hardware", "safety"}
    view.search.setText("no such thing")
    assert not shown(view) and not view.nothing.isHidden()
    view.search.clear()
    assert view.pages.currentItem().text() == "Simulation" and "sim.solver_iterations" in shown(view)


def test_every_page_has_a_setting(screen):
    app, view = screen
    for name, groups in PAGES.items():
        view.open_page(name)
        assert shown(view), name
        assert all(get_path(app.config, path) is not None for _, path, _ in groups)


def test_a_language_model_service_is_checked_before_saving(screen, qtbot, monkeypatch):
    from zion_agent.llm import LLMError
    from zion_agent.ui import settings_view

    app, view = screen
    before = app.config.to_dict()
    closed = []

    class Service:
        def __init__(self, config):
            self.config = config

        def models(self):
            if self.config.base_url:
                raise LLMError("unavailable", "No opencode server answers at http://127.0.0.1:9.")
            return ["ollama/a", "ollama/b"]

        def close(self):
            closed.append(self.config.provider)

    monkeypatch.setattr(settings_view, "create_provider", Service)
    view.open_page("Language model")
    provider = view.rows["llm.provider"].field
    provider.setCurrentIndex(provider.findData("opencode"))
    view.llm_button.click()
    qtbot.waitUntil(lambda: "2 models" in view.llm_state.text(), timeout=5000)
    view._use_model(2)
    assert view.rows["llm.model"].field.text() == "ollama/b" and not view.llm_models.isHidden()
    view.rows["llm.base_url"].field.setText("http://127.0.0.1:9")
    view.llm_button.click()
    qtbot.waitUntil(lambda: "No opencode server answers" in view.llm_state.text(), timeout=5000)
    assert view.llm_models.isHidden() and closed == ["opencode", "opencode"]
    assert app.config.to_dict() == before  # nothing was saved
