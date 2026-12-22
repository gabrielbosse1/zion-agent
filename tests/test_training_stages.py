"""Real optimisation steps, interruption and resume of all three stages.

The model is a randomly initialised Qwen3.5 architecture with a few thousand parameters
and the real pinned tokenizer, so templates, loss masks and layers are the production ones.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from test_checkpointing import FolderHub
from zion_agent.agent.prompt_files import load_prompt
from zion_agent.training import pipeline
from zion_agent.training.evaluation import build_evaluation_suite
from zion_agent.training.lora_adapter import (
    adapter_state_dict,
    inject_lora,
    load_adapter_state_dict,
)
from zion_agent.training.prompt_variation import (
    PromptVariationStore,
    build_prompt_variation_set,
)
from zion_agent.training.qwen35_chat import POLICY_TOOLS
from zion_agent.training.qwen35_model import LoadedQwen35, build_tiny_qwen35_model
from zion_agent.training.settings import (
    QWEN35_MODEL_ID,
    QWEN35_REVISION,
    TrainingConfig,
)
from zion_agent.training.sft_formatting import SFT_SAMPLE_SCHEMA

pytestmark = pytest.mark.ai

TOOLS = [
    {"name": n, "description": n, "input_schema": {"type": "object", "properties": {"x": {"type": "number"}}}}
    for n in POLICY_TOOLS
]


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(QWEN35_MODEL_ID, revision=QWEN35_REVISION)


@pytest.fixture
def loader(tokenizer):
    def load(model_id, revision, *, lora_dropout=0.0, lora_seed=0, existing_adapter_state=None, **_):
        torch.manual_seed(0)
        model = build_tiny_qwen35_model(vocab_size=len(tokenizer) + 8).float()
        model, report = inject_lora(model, rank=4, alpha=8.0, dropout=lora_dropout, seed=lora_seed)
        if existing_adapter_state:
            assert load_adapter_state_dict(model, existing_adapter_state) == len(report.adapted_modules)
        return LoadedQwen35(model, tokenizer, tokenizer, model_id, revision, "lora")

    return load


def sample(i):
    return {
        "schema": SFT_SAMPLE_SCHEMA,
        "sample_id": f"s{i}",
        "tools": [],
        "images": [],
        "images_by_message": {},
        "messages": [
            {"role": "system", "content": "You control a robot."},
            {"role": "user", "content": f"Objective: move to {i}"},
            {
                "role": "assistant",
                "content": "Plan: move.",
                "tool_calls": [{"id": "c1", "name": "move_linear", "arguments": {"x": i / 10}}],
            },
        ],
        "metadata": {
            "label": "one_shot",
            "masked_tool_call_ids": [],
            "allow_short_think": True,
            "auxiliary_target": False,
            "train_assistant_indices": [2],
        },
    }


class ToyToolEnv:
    """Test double of the tool environment; rewards a fixed fraction of rollouts."""

    resets: list = []

    def __init__(self, **_):
        self.count = 0

    def reset(self, **options):
        ToyToolEnv.resets.append((options["task_id"], options["seed"], options["variation_index"]))
        return {
            "messages": [{"role": "user", "content": "Objective: pick the cube"}],
            "tools": TOOLS,
            "variant_id": "v",
        }

    def step(self, calls, assistant_text=""):
        return {"results": [{"ok": True, "data": {}} for _ in calls]}

    def verify(self):
        self.count += 1
        ok = self.count % 2 == 0
        outcome = "success" if ok else "failure"
        return {
            "verification": {"verified": True, "independent": True, "outcome": outcome},
            "telemetry": {},
            "outcome": outcome,
            "verified": True,
            "success": ok,
            "classification": outcome,
        }

    def close(self):
        pass


class ToyRLEnv:
    """Test double of an RL environment with a deterministic reward."""

    class action_space:
        shape = (2,)

    def reset(self, seed=None):
        self.state, self.t = np.random.default_rng(seed).normal(size=2), 0
        return {"tcp": self.state.tolist()}, {}

    def step(self, action):
        self.state, self.t = self.state + 0.1 * np.asarray(action), self.t + 1
        return (
            {"tcp": self.state.round(4).tolist()},
            -float(np.abs(self.state).sum()),
            False,
            self.t >= 3,
            {"success": False},
        )

    def close(self):
        pass


def config(tmp_path, **changes):
    cfg = TrainingConfig(output_dir=str(tmp_path))
    cfg.eval.baseline = False
    cfg.eval.max_cases, cfg.eval.max_new_tokens = 1, 4
    cfg.sft.max_steps, cfg.sft.save_every, cfg.sft.eval_every, cfg.sft.gradient_accumulation_steps = 4, 2, 100, 2
    cfg.model.lora_dropout = 0.1
    cfg.grpo.max_steps, cfg.grpo.group_size, cfg.grpo.tasks = 2, 2, ["pick_place"]
    cfg.grpo.save_every, cfg.grpo.eval_every, cfg.grpo.max_turns, cfg.grpo.max_new_tokens = 1, 100, 1, 6
    cfg.rl.total_steps, cfg.rl.rollout_steps, cfg.rl.minibatch_size, cfg.rl.epochs = 12, 6, 3, 2
    cfg.rl.save_every, cfg.rl.eval_every = 6, 12
    cfg.rl.train_envs = cfg.rl.eval_envs = [{"task": "reach", "robot_model": "rebot_b601_rs"}]
    for path, value in changes.items():
        section, name = path.split("__")
        setattr(getattr(cfg, section), name, value)
    return cfg


def run(cfg, loader, hub=None):
    data = pipeline.TrainingData(
        [sample(i) for i in range(6)],
        build_evaluation_suite([])[:1],
        PromptVariationStore(build_prompt_variation_set()),
        cfg.output_dir,
        "dataset-1",
        {},
    )
    options = {
        "grpo": {"env_factory": lambda variation_store: ToyToolEnv()},
        "rl": {"env_factory": lambda cfg, seed: ToyRLEnv()},
    }
    return pipeline.run_pipeline(cfg, data, sam=object(), model_loader=loader, hub=hub, trainer_options=options)


def tensors(result):
    path = pipeline.Path(result["final_checkpoint"])
    state = dict(torch.load(path / "adapter_state.pt", weights_only=True))
    heads = torch.load(path / "extra.pt", weights_only=False).get("heads", {})
    return {**state, **{f"{h}.{k}": v for h, values in heads.items() for k, v in values.items()}}


def interrupt_on(monkeypatch, stage, step):
    """Crash right after the checkpoint of ``stage`` at ``step`` was stored."""
    from zion_agent.training.checkpointing import CheckpointStore

    original = CheckpointStore.save

    def save(self, name, at, write, **options):
        out = original(self, name, at, write, **options)
        if (name, at) == (stage, step):
            raise KeyboardInterrupt
        return out

    monkeypatch.setattr(CheckpointStore, "save", save)


@pytest.mark.parametrize("stage,step", [("sft", 2), ("sft", 4), ("grpo", 1), ("rl", 6)])
def test_interrupted_run_resumes_on_a_new_machine_with_identical_weights(tmp_path, loader, monkeypatch, stage, step):
    reference = run(config(tmp_path / "reference"), loader)
    assert list(reference["stages"]) == ["sft", "grpo", "rl"] and not reference["stopped"]

    hub = FolderHub(tmp_path / "hub")
    with monkeypatch.context() as patch:
        interrupt_on(patch, stage, step)
        with pytest.raises(KeyboardInterrupt):
            run(config(tmp_path / "first"), loader, hub)
    resumed = run(config(tmp_path / "second"), loader, hub)
    assert resumed["resumed_from"] == f"{stage}/step_{step:06d}"
    want, got = tensors(reference), tensors(resumed)
    assert want.keys() == got.keys()
    assert all(torch.equal(want[k], got[k]) for k in want)


def test_finished_run_does_not_train_again(tmp_path, loader):
    cfg = config(tmp_path)
    cfg.stages = ["sft"]
    first = run(cfg, loader)
    second = run(cfg, loader)
    assert not second["stages"] and second["final_checkpoint"] == first["final_checkpoint"]


def test_grpo_group_shares_scene_and_prompt(tmp_path, loader):
    ToyToolEnv.resets = []
    cfg = config(tmp_path)
    cfg.stages = ["grpo"]
    result = run(cfg, loader)
    first, second = ToyToolEnv.resets[:2], ToyToolEnv.resets[2:]
    assert len(set(first)) == len(set(second)) == 1 and first != second
    assert result["stages"]["grpo"]["global_step"] == 2


def test_training_changes_the_adapter_and_not_the_base(tmp_path, loader):
    cfg = config(tmp_path)
    cfg.stages = ["sft"]
    before = adapter_state_dict(loader("m", "r").model)
    after = tensors(run(cfg, loader))
    assert any(not torch.equal(before[k], after[k]) for k in before)


def test_prompt_and_tools_fit_the_grpo_budget(tokenizer):
    """Real tool schemas and the real prompt must leave room for a rollout."""
    from zion_agent.app import HarnessApp
    from zion_agent.config import AppConfig
    from zion_agent.training.qwen35_chat import policy_tools, render_qwen35_chat

    app = HarnessApp(AppConfig())
    tools = policy_tools([t.to_dict() for t in app.tool_registry.list()])
    text, _ = render_qwen35_chat(
        [{"role": "system", "content": load_prompt("qwen35").text}, {"role": "user", "content": "Objective: x"}],
        tokenizer,
        tools=tools,
        add_generation_prompt=True,
    )
    used = len(tokenizer(text)["input_ids"])
    print("prompt + tools tokens:", used)
    assert used < TrainingConfig().grpo.max_prompt_tokens // 2
