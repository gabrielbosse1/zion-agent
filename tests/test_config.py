import pytest

from zion_agent.config import (
    MODE_PRESETS,
    AppConfig,
    ConfigError,
    get_mode_preset,
    load_config,
    save_config,
)


def test_defaults_are_lightweight_and_model_free():
    cfg = AppConfig()
    assert cfg.mode == "lightweight"
    assert cfg.perception.provider == "auto"
    assert cfg.perception.allow_low_memory is False
    assert cfg.llm.provider == "none"
    assert cfg.voice.enabled is False
    assert cfg.vla.backend == "none"
    p = cfg.preset
    assert p.camera_width == 320 and p.camera_height == 240
    assert p.max_frame_queue == 2
    assert p.camera_fps <= 10


def test_mode_presets_increase_resources_monotonically():
    light, normal, remote = MODE_PRESETS["lightweight"], MODE_PRESETS["normal"], MODE_PRESETS["remote"]
    assert light.camera_width < normal.camera_width
    assert light.camera_fps < normal.camera_fps
    assert light.max_frame_queue <= remote.max_frame_queue
    assert get_mode_preset("normal").name == "normal"
    with pytest.raises(ConfigError):
        get_mode_preset("turbo")


def test_save_load_roundtrip(tmp_path):
    cfg = AppConfig()
    cfg.mode = "normal"
    cfg.perception.provider = "remote"
    cfg.perception.remote_url = "http://192.168.0.10:8765"
    cfg.vla.backend = "remote"
    cfg.voice.wake_word = "Dum-E"
    cfg.voice.wake_aliases = ["dummy", "dum e"]
    from zion_agent.config import CameraOverride

    cfg.cameras.overrides["sim:pick_place:overhead_rgb"] = CameraOverride(alias="top", width=640, height=480, fps=10.0)
    cfg.execution.python_timeout_s = 7.5
    path = tmp_path / "cfg.yaml"
    written = save_config(cfg, path)
    assert written == path and path.exists()
    loaded = load_config(path)
    assert loaded.mode == "normal"
    assert loaded.perception.remote_url == "http://192.168.0.10:8765"
    assert loaded.voice.wake_aliases == ["dummy", "dum e"]
    assert loaded.execution.python_timeout_s == 7.5
    ov = loaded.cameras.overrides["sim:pick_place:overhead_rgb"]
    assert ov.alias == "top" and ov.width == 640 and ov.height == 480
    assert loaded.to_dict() == cfg.to_dict()


def test_unknown_keys_ignored_and_bad_types_rejected():
    cfg = AppConfig.from_dict({"mode": "remote", "unknown_section": {"x": 1}, "execution": {"python_timeout_s": 5}})
    assert cfg.mode == "remote"
    assert cfg.execution.python_timeout_s == 5.0
    with pytest.raises(ConfigError):
        AppConfig.from_dict({"execution": {"python_timeout_s": "fast"}})
    with pytest.raises(ConfigError):
        AppConfig.from_dict({"mode": "warp"})
    with pytest.raises(ConfigError):
        AppConfig.from_dict({"recording": {"record_video": "yes"}})
    with pytest.raises(ConfigError):
        AppConfig.from_dict(["not", "a", "mapping"])


def test_training_smoke_config_is_valid():
    from pathlib import Path

    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "training_smoke.yaml")
    assert cfg.training.stages == ["sft", "rtpo", "tool_rl"]
    assert cfg.training.rl_tool.allow_training_rollouts is True
    assert cfg.training.rl_tool.critic_warmup_steps == 0


def test_load_missing_returns_defaults_and_malformed_raises(tmp_path):
    missing = load_config(tmp_path / "nope.yaml")
    assert missing.mode == "lightweight"
    bad = tmp_path / "bad.yaml"
    bad.write_text("mode: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(bad)


def test_camera_settings_merge_override_and_preset():
    cfg = AppConfig()
    cfg.mode = "lightweight"
    s = cfg.camera_settings("cam")
    assert (s["width"], s["height"], s["max_frame_queue"], s["depth"]) == (320, 240, 2, True)
    from zion_agent.config import CameraOverride

    cfg.cameras.overrides["cam"] = CameraOverride(
        alias="front", width=800, height=600, fps=20.0, depth=False, enabled=False
    )
    s2 = cfg.camera_settings("cam")
    assert s2["alias"] == "front" and s2["width"] == 800 and s2["height"] == 600
    assert s2["fps"] == 20.0 and s2["depth"] is False and s2["enabled"] is False


def test_sim_resolution_uses_preset_unless_overridden():
    cfg = AppConfig()
    assert cfg.sim_resolution() == (320, 240)
    cfg.mode = "normal"
    assert cfg.sim_resolution() == (640, 480)
    cfg.sim.render_width = 400
    cfg.sim.render_height = 300
    assert cfg.sim_resolution() == (400, 300)


def test_remote_mode_defaults_keep_vla_disabled_by_default():
    from zion_agent.config import VLAConfig

    # Remote mode only switches the fallback perception provider; it must not
    # auto-enable or rewrite the VLA backend.
    default_remote = AppConfig(mode="remote")
    default_remote.perception.provider = "fallback"
    default_remote.apply_mode_defaults()
    assert default_remote.vla.backend == "none"
    assert default_remote.perception.provider == "remote"
    # An explicit backend choice is also left untouched by mode defaults.
    explicit = AppConfig(mode="remote", vla=VLAConfig(backend="demonstration"))
    explicit.apply_mode_defaults()
    assert explicit.vla.backend == "demonstration"
    light = AppConfig()
    light.apply_mode_defaults()
    assert light.vla.backend == "none"


def test_copy_is_deep():
    cfg = AppConfig()
    other = cfg.copy()
    other.perception.remote_url = "http://changed"
    other.voice.wake_aliases.append("x")
    assert cfg.perception.remote_url != "http://changed"
    assert "x" not in cfg.voice.wake_aliases


def test_verification_force_margin_can_only_be_tightened():
    assert AppConfig.from_dict({"safety": {"verified_force_margin": 1.0}}).safety.verified_force_margin == 1.0
    with pytest.raises(ConfigError):
        AppConfig.from_dict({"safety": {"verified_force_margin": 2.0}})


def test_every_setting_accepts_its_own_default_and_refuses_values_outside_its_limits():
    from pathlib import Path

    import yaml

    defaults = AppConfig().to_dict()
    assert AppConfig.from_dict(defaults).to_dict() == defaults
    for section, name, wrong in (
        ("vla", "max_steps", 0),
        ("perception", "provider", "guess"),
        ("ui", "camera_parallel", 0),
        ("hardware", "rebot_max_velocity_deg_s", 361.0),
    ):
        with pytest.raises(ConfigError, match=f"{section}.{name} must be"):
            AppConfig.from_dict({section: {name: wrong}})
    listed = yaml.safe_load((Path(__file__).parents[1] / "configs" / "default.yaml").read_text(encoding="utf-8"))
    del defaults["training"]
    assert listed == defaults


def test_cameras_without_their_own_size_use_the_common_one():
    cfg = AppConfig.from_dict({"cameras": {"width": 800, "height": 600, "fps": 12}})
    settings = cfg.camera_settings("any")
    assert (settings["width"], settings["height"], settings["fps"]) == (800, 600, 12.0)
