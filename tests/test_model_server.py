"""The server that lets several tests share one Qwen3.5 and one SAM 3.1."""

import importlib.util
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from zion_agent.perception.base import SegmentationInstance, SegmentationResponse
from zion_agent.training.checkpointing import CheckpointStore
from zion_agent.training.served import ModelServerError, ServedSam, ask

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("model_server", ROOT / "scripts/model_server.py")
model_server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(model_server)


class FakeSam:
    def __init__(self):
        self.seen = []

    def segment(self, image, prompts, **options):
        self.seen.append((image, prompts, options))
        mask = {"size": [4, 6], "counts": [3, 2, 19]}
        found = SegmentationInstance(0, prompts[0], 0.87654321, [1.0, 2.0, 3.0, 4.0], 2, [1.25, 2.125], mask)
        return SegmentationResponse("sam31_local_transformers", "sam", "local_cpu", prompts, [found])


@pytest.fixture
def served(tmp_path):
    models = model_server.Models(SimpleNamespace(model_id="m", revision="r"), tmp_path, "bfloat16")
    models.sam = FakeSam()
    server = ThreadingHTTPServer(("127.0.0.1", 0), model_server.handler(models))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield models, f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def test_the_served_sam_answers_like_a_local_one(served):
    models, url = served
    image = np.random.default_rng(0).integers(0, 255, (4, 6, 3), dtype=np.uint8)
    sam = ServedSam(url)
    assert sam.is_sam31 and sam.is_loaded and sam.status().loaded
    found = sam.segment(image, ["red cube"], box_threshold=0.3, timeout_s=5).instances[0]
    (sent, prompts, options) = models.sam.seen[0]
    assert (sent == image).all() and prompts == ["red cube"] and options == {"box_threshold": 0.3}
    assert found.score == 0.87654321 and found.mask_rle["counts"] == [3, 2, 19]
    sam.unload()
    assert ask(url, "/health")["loaded"] == ["sam"]


def test_a_model_that_did_not_learn_tools_is_refused(served, tmp_path):
    pytest.importorskip("torch")
    models, url = served
    models.qwen, models.adapters[""] = object(), {}
    store = CheckpointStore(tmp_path / "run", {})
    saved = store.save("rl", 1, lambda folder: (folder / "adapter_state.pt").write_bytes(b"x"))
    with pytest.raises(ModelServerError, match="did not teach tool use"):
        ask(url, "/generate", {"prompt": "a", "adapter": str(getattr(saved, "path", saved))})


@pytest.mark.parametrize("masked", [False, True])
def test_attention_in_blocks_equals_the_normal_one(monkeypatch, masked):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    from zion_agent.training import chunked_attention

    monkeypatch.setattr(chunked_attention, "SCORES_PER_BLOCK", 1)  # blocks of 64 rows
    module = SimpleNamespace(is_causal=True, num_key_value_groups=2)
    torch.manual_seed(0)
    inputs = [torch.randn(1, heads, 150, 16, dtype=torch.float64, requires_grad=True) for heads in (4, 2, 2)]
    mask = None
    if masked:  # the first ten tokens are padding
        mask = torch.ones(150, 150, dtype=torch.bool).tril()[None, None]
        mask[..., :10] = False
    results = []
    for attend in (sdpa_attention_forward, chunked_attention.attention):
        out = attend(module, *inputs, mask, scaling=0.25)[0]
        results.append([out, *torch.autograd.grad((out[:, 10:] ** 2).sum(), inputs)])
    for expected, got in zip(*results, strict=True):
        assert torch.allclose(expected, got, atol=1e-5, rtol=1e-4)


def test_the_gated_delta_rule_in_segments_equals_the_whole(monkeypatch):
    torch = pytest.importorskip("torch")
    from zion_agent.training import gated_delta

    monkeypatch.setattr(gated_delta, "SEGMENT", 128)
    torch.manual_seed(0)
    query, key, value = (torch.randn(1, 300, 2, 8, requires_grad=True) for _ in range(3))
    g, beta = (-torch.rand(1, 300, 2)).requires_grad_(), torch.rand(1, 300, 2).requires_grad_()
    inputs, results = (query, key, value, g, beta), []
    for rule in (gated_delta.chunk_gated_delta_rule, gated_delta.in_segments):
        out, state = rule(*inputs, use_qk_l2norm_in_kernel=True, output_final_state=True)
        results.append([out, state, *torch.autograd.grad((out**2).sum() + state.sum(), inputs)])
    for expected, got in zip(*results, strict=True):
        assert torch.allclose(expected, got, atol=1e-5, rtol=1e-4)
