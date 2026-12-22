"""Shared pytest fixtures (no hardware, no model weights, no network)."""

from __future__ import annotations

import copy
import os
from pathlib import Path

# UI tests run without a display by default; override with QT_QPA_PLATFORM=xcb/wayland if desired.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from zion_agent.config import AppConfig


@pytest.fixture
def tmp_data(tmp_path: Path) -> Path:
    """Isolated data directory for a test."""
    d = tmp_path / "data"
    d.mkdir()
    return d


@pytest.fixture
def make_config(tmp_data: Path):
    """Factory returning an :class:`AppConfig` pointing at a temp data dir."""
    def _make(**overrides) -> AppConfig:
        cfg = AppConfig()
        cfg.storage.data_dir = str(tmp_data)
        cfg.storage.config_file = str(tmp_data / "config.yaml")
        cfg.perception.provider = "fallback"
        cfg.vla.backend = "demonstration"
        cfg.robot = "sim://rebot_b601_rs/pick_place"
        for dotted, value in overrides.items():
            target = cfg
            parts = dotted.split(".")
            for p in parts[:-1]:
                target = getattr(target, p)
            setattr(target, parts[-1], value)
        return cfg
    return _make


@pytest.fixture
def sim_app(make_config):
    """Started HarnessApp with the pick_place MuJoCo simulation and fallback perception."""
    from zion_agent.app import HarnessApp

    cfg = make_config()
    app = HarnessApp(cfg)
    app.start()
    yield app
    app.shutdown()


@pytest.fixture
def mock_app(make_config):
    """Started HarnessApp on the supported real B601 simulation (fast 160x120).

    The former ``mock://rebot_b601_rs`` registry robot was removed under the
    strict real-model/LeRobot-parity rule; tests that specifically need a
    physics-free test double instantiate ``MockReBot`` directly.
    """
    from zion_agent.app import HarnessApp

    cfg = make_config(robot="sim://rebot_b601_rs/pick_place")
    cfg.sim.render_width = 160
    cfg.sim.render_height = 120
    cfg.vla.backend = "none"
    app = HarnessApp(cfg)
    app.start()
    yield app
    app.shutdown()
