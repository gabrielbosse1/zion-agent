"""Regression tests for the RL (GRPO) image-render path.

These catch the ``images_by_message`` NameError that broke ``include_images=True``:
``_play`` referenced ``images_by_message`` without defining it, and the render gate
suppressed images when ``images_by_message`` was empty even though images were attached
to the message dicts.
"""

from __future__ import annotations

from PIL import Image

from zion_agent.training.stage_grpo import _render_with_budget


class _FakeTensor:
    """Minimal stand-in for a torch tensor (no torch dependency in these tests)."""

    def __init__(self, data):
        self._data = data

    def tolist(self):
        return self._data

    def to(self, device):
        return self


class _FakeTokenizer:
    """Tokenizer that renders a fixed template and tokenizes to a fixed id list."""

    def apply_chat_template(self, qmsgs, **kwargs):
        return "TEMPLATE"

    def __call__(self, text, add_special_tokens=False, return_tensors=None):
        return {"input_ids": [1, 2, 3]}


class _FakeProcessor:
    """Processor that expands images and returns pixel_values / image_grid_thw."""

    def __call__(self, text, images=None, return_tensors=None, padding=None):
        n = len(images) if images else 0
        return {
            "input_ids": [_FakeTensor([10, 20, 30])],
            "pixel_values": _FakeTensor([0.0] * (n or 1)),
            "image_grid_thw": _FakeTensor([[1, 2, 2]] * (n or 1)),
        }


def _img():
    return Image.new("RGB", (8, 8), color=(120, 130, 140))


def test_render_with_budget_attaches_images_with_images_by_message_none():
    """Images on message dicts flow through even when images_by_message is None.

    This is the exact configuration ``_play`` uses after the fix; before the fix the
    gate ``bool(include_images and images_by_message)`` turned image reading off.
    """
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "Objective: grasp the cube."},
        {
            "role": "tool",
            "tool_call_id": "g0_0",
            "name": "localize_object",
            "content": "{\"ok\": true}",
            "images": [{"image": _img(), "path": "/tmp/cam.jpg"}],
        },
    ]
    prompt_text, ids, out_messages, images, pixels = _render_with_budget(
        messages,
        _FakeTokenizer(),
        tools=[],
        max_prompt_tokens=4096,
        enable_thinking=False,
        include_images=True,
        images_by_message=None,  # the fixed call site
        processor=_FakeProcessor(),
    )
    assert images, "render must return the attached images"
    assert pixels is not None, "processor must expand the images into pixels"
    pixel_values, image_grid_thw = pixels
    assert pixel_values is not None
    assert image_grid_thw is not None
    assert len(ids) == 3  # processor-expanded ids


def test_render_with_budget_text_only_when_no_images():
    """With no images the render falls back to the tokenizer and returns no pixels."""
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "Objective: grasp the cube."},
    ]
    prompt_text, ids, out_messages, images, pixels = _render_with_budget(
        messages,
        _FakeTokenizer(),
        tools=[],
        max_prompt_tokens=4096,
        enable_thinking=False,
        include_images=True,
        images_by_message=None,
        processor=_FakeProcessor(),
    )
    assert images == []
    assert pixels is None
    assert ids == [1, 2, 3]  # tokenizer path


def test_render_with_budget_include_images_false_ignores_message_images():
    """include_images=False must not read message images (text-only policy)."""
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "Objective: grasp the cube."},
        {
            "role": "tool",
            "tool_call_id": "g0_0",
            "name": "localize_object",
            "content": "{\"ok\": true}",
            "images": [{"image": _img(), "path": "/tmp/cam.jpg"}],
        },
    ]
    prompt_text, ids, out_messages, images, pixels = _render_with_budget(
        messages,
        _FakeTokenizer(),
        tools=[],
        max_prompt_tokens=4096,
        enable_thinking=False,
        include_images=False,
        images_by_message=None,
        processor=_FakeProcessor(),
    )
    assert images == []
    assert pixels is None
