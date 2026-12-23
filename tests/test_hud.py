"""The picture of an attempt video."""

from __future__ import annotations

import shutil
import time

import numpy as np
import pytest
from PIL import Image

from zion_agent.app import HarnessApp
from zion_agent.config import AppConfig, ConfigError
from zion_agent.testing.hud import HudState, HudStep, _font, draw_frame, fit, layout, wrap

GREEN = np.full((480, 640, 3), (0, 255, 0), np.uint8)


def busy() -> HudState:
    words = "I see the red cube left of the bowl, so I move above it and then go down slowly. " * 9
    steps = [HudStep("Move to pose: " + "x 0.31, y -0.04, z 0.26, " * 9, ok, 12.3) for ok in (True, False, None)] * 3
    return HudState("Put the red cube into the bowl " * 9, "Tool Control", 754, steps, words, "", "failure", "")


@pytest.mark.parametrize("width", [960, 1280, 1920])
@pytest.mark.parametrize("cameras", [0, 1, 2, 3])
def test_text_never_covers_a_picture(width, cameras):
    main, tiles = layout(width, cameras)
    views = [("Wrist camera", np.full((h, w, 3), (0, 255, 0), np.uint8)) for w, h in tiles]
    scene = np.full((main[1], main[0], 3), (0, 255, 0), np.uint8)
    frame = draw_frame(busy(), ("The scene", scene), views, width)
    assert frame.shape == (width * 9 // 16, width, 3) and frame.shape[0] % 2 == 0
    drawn = int((frame == (0, 255, 0)).all(axis=2).sum())
    assert drawn == main[0] * main[1] + sum(w * h for w, h in tiles)


def test_a_missing_picture_and_an_unknown_result_do_not_look_like_success():
    frame = draw_frame(HudState("Look", "Something new"), ("No camera", None), [("Wrist camera", None)])
    assert not (frame == (127, 207, 152)).all(axis=2).any()
    done = draw_frame(HudState("Look", outcome="success"), ("The scene", GREEN), [])
    assert (done == (127, 207, 152)).all(axis=2).any()


def test_long_text_is_cut_to_its_room():
    font = _font(17)
    assert font.getlength(fit("a long sentence " * 20, font, 200)) <= 200
    lines = wrap("a long sentence " * 20, font, 200, 3)
    assert len(lines) == 3 and lines[-1].endswith("…") and all(font.getlength(line) <= 200 for line in lines)
    assert wrap("", font, 200, 3) == [] and wrap("two words", font, 200, 3) == ["two words"]


@pytest.mark.parametrize("wrong", [{"video_width": 1000}, {"video_fps": 0}, {"video_cameras": 4}])
def test_video_settings_are_checked(wrong):
    with pytest.raises(ConfigError, match="recording.video"):
        AppConfig.from_dict({"recording": wrong})


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_a_recording_ends_with_the_checked_result(make_config):
    config = make_config(robot="none")
    config.recording.video_width = 960
    app = HarnessApp(config)
    app.start()
    try:
        recorder = app.testing.start_attempt_recording("no_robot", fps=10.0)
        for _ in range(8):
            recorder.record_tool("get_robot_state", {}, ok=True, duration_ms=5)
        time.sleep(0.5)
        app.testing.stop_attempt_recording(recorder, verification={"outcome": "success", "verified": True})
        done = recorder.summary()
    finally:
        app.shutdown()
    assert done["tool_calls"] == 8 and not done["video_error"]
    assert done["encoded_frames"] >= 20  # the ending alone is two seconds
    first, last = (np.asarray(Image.open(done["keyframes"][i])) for i in (0, -1))
    result = (slice(405, 435), slice(600, 940))  # the right end of the band's first line
    green = (127, 207, 152)
    assert last.shape == (540, 960, 3)
    assert (last[result] == green).all(axis=2).any() and not (first[result] == green).all(axis=2).any()
