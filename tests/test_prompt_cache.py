"""Reading a prompt once and joining the turns of an attempt must not change a single value."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from zion_agent.training import stage_grpo
from zion_agent.training.prompt_cache import PromptCache
from zion_agent.training.qwen35_model import build_tiny_qwen35_model

pytestmark = pytest.mark.ai


class Loaded:
    """A tiny model whose words are numbers."""

    def __init__(self):
        torch.manual_seed(0)
        self.model = build_tiny_qwen35_model(vocab_size=256, include_vision=False).eval()
        self.tokenizer = self
        self.pad_token_id = self.eos_token_id = 5

    def __call__(self, text, **_):
        return {"input_ids": torch.tensor([[int(word) for word in text.split()]])}

    def decode(self, ids, **_):
        return " ".join(map(str, ids))


def turns(loaded, cache):
    """An attempt of three turns, one whose prompt was rewritten, and a second attempt with the same tools."""
    draw = torch.Generator().manual_seed(1)
    words = lambda n: torch.randint(10, 240, (n,), generator=draw).tolist()  # noqa: E731
    tools, segments = [1, *words(90)], []
    prompt = [*tools, 1, *words(20)]
    for turn in range(5):
        read: list[int] = []
        hook = loaded.model.model.register_forward_pre_hook(
            lambda _m, _a, k, read=read: read.append(k["input_ids"].shape[1]), with_kwargs=True
        )
        _, ids, answer = stage_grpo._generate_text(
            loaded,
            " ".join(map(str, prompt)),
            max_new_tokens=8,
            temperature=1.0,
            top_p=1.0,
            seed=turn,
            prompt_cache=cache,
        )
        hook.remove()
        segments.append({"prompt_ids": ids, "completion_ids": answer, "read": sum(read)})
        before = len(prompt)
        prompt = [*prompt, *answer, 1, *words(15)]
        if turn == 2:
            prompt = [*prompt[:before], *words(12)]
        if turn == 3:
            prompt = [*tools, 1, *words(20)]
    return segments


def test_answers_are_the_same_when_every_part_of_a_prompt_is_read_once():
    loaded = Loaded()
    plain, cached = turns(loaded, None), turns(loaded, PromptCache())
    for key in ("prompt_ids", "completion_ids"):
        assert [s[key] for s in plain] == [s[key] for s in cached]
    new = [s["read"] for s in cached]
    assert new[0] > 110 and all(count < 60 for count in new[1:]), new


def test_joined_turns_have_the_values_and_gradients_of_single_ones():
    loaded = Loaded()
    segments = turns(loaded, None)
    joined = stage_grpo._sequences(segments)
    assert [[number for number, _, _ in answers] for _, answers in joined] == [[0, 1, 2], [3], [4]]
    weight = loaded.model.model.language_model.layers[0].mlp.up_proj.weight
    results = []
    for parts in (
        joined,
        [
            (
                [*s["prompt_ids"], *s["completion_ids"]],
                [(i, len(s["prompt_ids"]), len(s["prompt_ids"]) + len(s["completion_ids"]))],
            )
            for i, s in enumerate(segments)
        ],
    ):
        loaded.model.zero_grad()
        values = {}
        for ids, answers in parts:
            found = stage_grpo._forward_logprobs(loaded.model, ids, answers, temperature=0.8)
            sum(v["logp"].mean() + v["entropy"].mean() for v in found.values()).backward()
            values.update(found)
        flat = [torch.cat([values[i][k].detach() for i in range(5)]) for k in ("logp", "entropy", "state")]
        results.append([*flat, weight.grad.clone()])
    for together, alone in zip(*results, strict=True):
        assert torch.allclose(together, alone, atol=1e-5)
