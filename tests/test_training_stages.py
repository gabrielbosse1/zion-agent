"""Real optimisation steps, interruption and resume of all stages.

The model is a randomly initialised Qwen3.5 architecture with a few thousand parameters
and the real pinned tokenizer, so templates, loss masks and layers are the production ones.
"""

import json
import sys

import numpy as np
import pytest

from zion_agent.training.qwen35_chat import default_full_tools

PRODUCTION_TOOL_NAMES = [t["function"]["name"] for t in default_full_tools()]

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
from zion_agent.training.qwen35_chat import default_full_tools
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
    for n in PRODUCTION_TOOL_NAMES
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
    """Test double of the tool environment. Every second attempt of all that share ``count`` succeeds."""

    resets: list = []

    def __init__(self, count=None):
        self.count = [0] if count is None else count

    def reset(self, **options):
        ToyToolEnv.resets.append((options["task_id"], options["seed"], options["variation_index"]))
        return {
            "messages": [{"role": "user", "content": "Objective: pick the cube"}],
            "tools": TOOLS,
            "variant_id": "v",
        }

    def step(self, calls, assistant_text=""):
        return {"results": [{"ok": True, "data": {}} for _ in calls]}

    def progress(self):
        return 0.5

    def verify(self):
        self.count[0] += 1
        ok = self.count[0] % 2 == 0
        outcome = "success" if ok else "failure"
        return {
            "verification": {"verified": True, "independent": True, "outcome": outcome},
            "telemetry": {},
            "robot_time_s": 1.0,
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
    # These tests exercise the legacy online GRPO path; RTPO has its own tests below.
    cfg.stages = ["sft", "grpo", "rl"]
    cfg.eval.baseline = False
    cfg.eval.max_cases, cfg.eval.max_new_tokens = 1, 4
    cfg.sft.max_steps, cfg.sft.save_every, cfg.sft.eval_every, cfg.sft.gradient_accumulation_steps = 4, 2, 100, 2
    cfg.model.lora_dropout = 0.1
    cfg.grpo.max_steps, cfg.grpo.group_size, cfg.grpo.tasks = 2, 2, ["pick_place"]
    cfg.grpo.save_every, cfg.grpo.eval_every, cfg.grpo.max_turns, cfg.grpo.max_new_tokens = 1, 100, 1, 6
    cfg.rl.total_steps, cfg.rl.rollout_steps, cfg.rl.minibatch_size, cfg.rl.epochs = 12, 6, 3, 2
    cfg.rl.save_every, cfg.rl.eval_every = 6, 12
    cfg.rl.num_envs, cfg.rl.eval_episodes = 2, 2
    cfg.rl.train_envs = cfg.rl.eval_envs = [{"task": "reach", "robot_model": "rebot_b601_rs"}]
    for path, value in changes.items():
        section, name = path.split("__")
        setattr(getattr(cfg, section), name, value)
    return cfg


def run(cfg, loader, hub=None, samples=6):
    data = pipeline.TrainingData(
        [sample(i) for i in range(samples)],
        build_evaluation_suite([])[:1],
        PromptVariationStore(build_prompt_variation_set()),
        cfg.output_dir,
        "dataset-1",
        {},
    )

    def envs():
        count = [0]
        return {"env_factory": lambda variation_store: ToyToolEnv(count)}

    options = {
        "grpo": envs(),
        "rl": {"env_factory": lambda cfg, seed: ToyRLEnv()},
    }

    class FakeSam:
        is_sam31 = True

    return pipeline.run_pipeline(cfg, data, sam=FakeSam(), model_loader=loader, hub=hub, trainer_options=options)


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


@pytest.mark.parametrize("stage,step", [("sft", 2), ("sft", 4), ("grpo", 1), ("grpo", 2), ("rl", 6)])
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


def test_tool_rl_stage_trains_and_saves_critic_state(tmp_path, loader):
    cfg = TrainingConfig(output_dir=str(tmp_path))
    cfg.stages = ["tool_rl"]
    cfg.eval.baseline = False
    cfg.eval.max_cases, cfg.eval.max_new_tokens = 1, 4
    cfg.rl_tool.max_steps, cfg.rl_tool.group_size = 3, 2
    cfg.rl_tool.max_turns, cfg.rl_tool.max_new_tokens = 1, 6
    cfg.rl_tool.tasks, cfg.rl_tool.robots = ["pick_place"], ["rebot_b601_rs"]
    cfg.rl_tool.allow_training_rollouts = True
    cfg.rl_tool.critic_warmup_steps, cfg.rl_tool.critic_epochs = 1, 2
    cfg.rl_tool.save_every, cfg.rl_tool.eval_every = 1, 100
    data = pipeline.TrainingData(
        [sample(i) for i in range(2)],
        build_evaluation_suite([])[:1],
        PromptVariationStore(build_prompt_variation_set()),
        cfg.output_dir,
        "dataset-1",
        {},
    )

    class FakeSam:
        is_sam31 = True

    options = {"tool_rl": {"env_factory": lambda variation_store: ToyToolEnv()}}
    result = pipeline.run_pipeline(cfg, data, sam=FakeSam(), model_loader=loader, trainer_options=options)
    assert result["stages"]["tool_rl"]["global_step"] == 3
    final = pipeline.Path(result["final_checkpoint"])
    assert (final / "extra.pt").is_file() and (final / "adapter_state.pt").is_file()
    extra = torch.load(final / "extra.pt", map_location="cpu", weights_only=False)
    assert "critic" in extra and extra["critic"]
    trainer_state = json.loads((final / "trainer_state.json").read_text())
    assert trainer_state["stage"] == "tool_rl" and trainer_state["global_step"] == 3


def test_finished_run_does_not_train_again(tmp_path, loader):
    cfg = config(tmp_path)
    cfg.stages = ["sft"]
    first = run(cfg, loader)
    second = run(cfg, loader)
    assert not second["stages"] and second["final_checkpoint"] == first["final_checkpoint"]


def test_completed_stage_continues_when_its_step_budget_grows(tmp_path, loader):
    cfg = config(tmp_path)
    cfg.stages = ["sft"]
    first = run(cfg, loader)
    assert first["stages"]["sft"]["global_step"] == 4
    longer = config(tmp_path, sft__max_steps=8)
    longer.stages = ["sft"]
    second = run(longer, loader)
    assert second["resumed_from"] == "sft/step_000004"
    assert second["stages"]["sft"]["global_step"] == 8
    assert second["final_checkpoint"].endswith("sft/step_000008")


def test_a_new_run_starts_from_the_weights_of_another_with_other_examples(tmp_path, loader):
    def learned(folder, count, **changes):
        cfg = config(tmp_path / folder, **changes)
        cfg.stages = ["sft"]
        result = run(cfg, loader, samples=count)
        return result, tensors(result)

    first, taught = learned("first", 6)
    options = {"sft__start_weights": first["final_checkpoint"], "sft__weight_decay": 0.0}
    second, same = learned("second", 9, **options, sft__learning_rate=0.0)
    assert second["stages"]["sft"]["global_step"] == 4 and not second["resumed_from"]
    assert all(torch.equal(taught[k], same[k]) for k in taught)
    _, further = learned("third", 9, **options)
    assert any(not torch.equal(taught[k], further[k]) for k in taught)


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
    """Real full-registry tool schemas and the production prompt must leave room for a rollout."""
    from zion_agent.app import HarnessApp
    from zion_agent.config import AppConfig
    from zion_agent.training.qwen35_chat import normalize_tool_list, render_qwen35_chat

    app = HarnessApp(AppConfig())
    tools = normalize_tool_list([t.to_dict() for t in app.tool_registry.list()])
    text, _ = render_qwen35_chat(
        [{"role": "system", "content": load_prompt("agent").text}, {"role": "user", "content": "Objective: x"}],
        tokenizer,
        tools=tools,
        add_generation_prompt=True,
    )
    used = len(tokenizer(text)["input_ids"])
    print("prompt + tools tokens:", used)
    assert used < TrainingConfig().grpo.max_prompt_tokens // 2


# -- when training stops ---------------------------------------------------- #


def scores(accuracy=0.8, cases=20, **extra):
    return {"overall_accuracy": accuracy, "metric_cases": {"overall_accuracy": cases}, **extra}


def gated_trainer(tmp_path, monkeypatch, stage="sft", baseline=None):
    from zion_agent.training.trainer_base import StageTrainer

    trainer = StageTrainer(config(tmp_path).stage(stage), baseline_metrics=baseline or scores())
    trainer.stage = stage
    saved = []

    def save(*, complete=False, best=False):
        saved.append({"complete": complete, "best": best})
        if best:
            trainer.best_checkpoint = "best"
        return tmp_path

    monkeypatch.setattr(trainer, "_save_checkpoint", save)
    return trainer, saved


def test_healthy_sft_with_falling_entropy_runs_to_the_end(tmp_path, loader, monkeypatch):
    from zion_agent.training import stage_sft

    real, entropy = stage_sft._forward_loss, iter([2.0, 1.0, 0.5] + [0.001] * 100)

    def certain(model, batch):
        loss, _, logits = real(model, batch)
        return loss, torch.tensor(next(entropy)), logits

    monkeypatch.setattr(stage_sft, "_forward_loss", certain)
    monkeypatch.setattr(pipeline, "_baseline", lambda *a: scores())
    cfg = config(tmp_path, sft__eval_every=1, eval__baseline=True)
    cfg.stages = ["sft"]
    data = pipeline.TrainingData(
        [sample(i) for i in range(6)], build_evaluation_suite([])[:1], None, cfg.output_dir, "dataset-1", {}
    )
    options = {"sft": {"eval_fn": lambda *a: scores()}}
    result = pipeline.run_pipeline(cfg, data, model_loader=loader, trainer_options=options)
    assert result["stopped"] == "" and result["stages"]["sft"]["global_step"] == 4


@pytest.mark.parametrize("kl", [None, 0.9, float("nan"), float("inf")])
def test_failed_checks_only_warn_until_they_last_too_long(tmp_path, monkeypatch, capsys, kl):
    trainer, _ = gated_trainer(tmp_path, monkeypatch, "grpo")
    limit = trainer.config.stop_after_bad_checks
    accuracy = 0.5 if kl is None else 0.8
    for _ in range(limit - 1):
        trainer._apply_gate({}, scores(accuracy), accuracy, kl=kl)
    assert not trainer.stopped_early and capsys.readouterr().out.count("WARNING") == limit - 1
    trainer._apply_gate({}, scores(), 0.8, kl=0.1)  # one good check starts the count again
    for _ in range(limit - 1):
        trainer._apply_gate({}, scores(accuracy), accuracy, kl=kl)
    assert not trainer.stopped_early
    trainer._apply_gate({}, scores(accuracy), accuracy, kl=kl)
    assert trainer.stopped_early and ("kl" if kl else "overall_accuracy") in trainer.stop_reason


def test_zero_never_stops(tmp_path, monkeypatch):
    trainer, _ = gated_trainer(tmp_path, monkeypatch)
    trainer.config.stop_after_bad_checks = 0
    for _ in range(100):
        trainer._apply_gate({}, scores(0.1), 0.1)
        assert not trainer._usable("loss", float("nan"))
    assert not trainer.stopped_early


def test_failed_last_evaluation_uses_the_best_weights_and_goes_on(tmp_path, monkeypatch):
    from types import SimpleNamespace

    trainer, saved = gated_trainer(tmp_path, monkeypatch)
    trainer._apply_gate({}, scores(0.5), 0.5)
    trainer._finish()
    assert saved[-1]["complete"] is True

    restored = []
    monkeypatch.setattr(trainer.checkpoints, "load", lambda ref: SimpleNamespace(path=ref))
    monkeypatch.setattr(trainer, "_load_weights", restored.append)
    trainer._apply_gate({}, scores(0.8), 0.8)
    trainer._apply_gate({}, scores(0.5), 0.5)
    trainer._finish()
    assert restored == ["best"] and saved[-1]["complete"] is True


def test_entropy_collapse_is_judged_only_when_learning_from_rewards():
    from zion_agent.training.evaluation import training_stability_metrics as stability

    falling = [1.0, 1.0, 1.0, 0.01]
    assert not stability(entropy_values=falling)["entropy_collapsed"]
    assert stability(entropy_values=falling, reward_values=[0.1])["entropy_collapsed"]
    # Low from the start is what a well trained SFT model looks like, not a collapse.
    assert not stability(entropy_values=[0.04, 0.03, 0.04, 0.03], reward_values=[0.1])["entropy_collapsed"]


def test_one_changed_answer_in_a_small_group_is_not_a_regression():
    from zion_agent.training.evaluation import regression_gate

    before = {"portuguese_accuracy": 1.0}
    after = {"metric_cases": {"portuguese_accuracy": 7}}
    assert regression_gate(before, {**after, "portuguese_accuracy": 0.8571})["ok"]
    assert not regression_gate(before, {**after, "portuguese_accuracy": 0.7143})["ok"]


def test_updates_that_are_not_finite_are_skipped_and_training_finishes(tmp_path, loader, monkeypatch, capsys):
    from zion_agent.training.trainer_base import StageTrainer

    real, seen = StageTrainer._usable, set()

    def first_of_each_is_nan(self, name, value):
        new = (self.stage, name) not in seen
        seen.add((self.stage, name))
        return real(self, name, float("nan") if new else value)

    monkeypatch.setattr(StageTrainer, "_usable", first_of_each_is_nan)
    result = run(config(tmp_path), loader)
    assert result["stopped"] == "" and set(result["stages"]) == {"sft", "grpo", "rl"}
    assert {("sft", "loss"), ("sft", "gradient"), ("grpo", "loss"), ("grpo", "gradient")} <= seen
    assert {("rl", "policy output"), ("rl", "loss"), ("rl", "gradient")} <= seen
    assert capsys.readouterr().out.count("update skipped") == len(seen)
    assert all(torch.isfinite(value).all() for value in tensors(result).values())


def test_real_nan_loss_leaves_the_weights_alone_and_stops_only_at_the_limit(tmp_path, loader, monkeypatch):
    from zion_agent.training import stage_sft

    real = stage_sft._forward_loss

    def broken(model, batch):
        loss, entropy, logits = real(model, batch)
        return loss * float("nan"), entropy, logits

    monkeypatch.setattr(stage_sft, "_forward_loss", broken)
    cfg = config(tmp_path, sft__stop_after_bad_checks=3)
    cfg.stages = ["sft"]
    result = run(cfg, loader)
    assert result["stages"]["sft"]["global_step"] == 3 and "loss is not finite" in result["stopped"]
    state = tensors(result)
    assert all(torch.isfinite(value).all() for value in state.values())


def test_full_gpu_memory_costs_updates_and_not_the_run(tmp_path, loader, monkeypatch, capsys):
    from zion_agent.training import stage_grpo, stage_rl, stage_sft

    def full_once(module, name):
        real, calls = getattr(module, name), []

        def call(*args, **options):
            calls.append(1)
            if len(calls) == 2:
                raise torch.OutOfMemoryError("CUDA out of memory")
            return real(*args, **options)

        monkeypatch.setattr(module, name, call)

    full_once(stage_sft, "_forward_loss")
    full_once(stage_grpo, "_forward_logprobs")
    forward, seen = stage_rl.GeneralRLTrainer._forward, []

    def rl_forward(self, prompts):
        if torch.is_grad_enabled() and not seen:
            seen.append(1)
            raise torch.OutOfMemoryError("CUDA out of memory")
        return forward(self, prompts)

    monkeypatch.setattr(stage_rl.GeneralRLTrainer, "_forward", rl_forward)
    result = run(config(tmp_path), loader)
    assert result["stopped"] == "" and set(result["stages"]) == {"sft", "grpo", "rl"}
    assert capsys.readouterr().out.count("out of GPU memory during") == 3
    assert all(torch.isfinite(value).all() for value in tensors(result).values())


def test_a_run_whose_updates_were_all_skipped_ends_with_an_error(tmp_path, loader, monkeypatch):
    from zion_agent.training import stage_sft

    def full(*args, **options):
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(stage_sft, "_forward_loss", full)
    cfg = config(tmp_path)
    cfg.stages = ["sft"]
    with pytest.raises(RuntimeError, match="sft learned nothing: all 4 updates were skipped"):
        run(cfg, loader)


def test_a_sample_that_is_too_long_is_left_out(tmp_path, loader):
    cfg = config(tmp_path, sft__max_length=400)
    cfg.stages = ["sft"]
    long = sample(9)
    long["messages"][1]["content"] = "word " * 2000
    data = pipeline.TrainingData([sample(0), long, sample(1)], [], None, cfg.output_dir, "dataset-1", {})
    result = pipeline.run_pipeline(cfg, data, model_loader=loader)
    assert result["stages"]["sft"]["global_step"] == 4 and list(result["stages"]["sft"]["left_out"]) == ["s9"]
    data.sft_samples[:] = [long]
    cfg.checkpoint.resume = "none"
    with pytest.raises(Exception, match="No sample can be trained on"):
        pipeline.run_pipeline(cfg, data, model_loader=loader)


def test_a_full_disk_does_not_end_the_run(tmp_path, loader, monkeypatch, capsys):
    from zion_agent.training.checkpointing import CheckpointStore

    real = CheckpointStore.save

    def save(self, stage, step, write, *, complete=False, best=""):
        if not complete:
            raise OSError(28, "No space left on device")
        return real(self, stage, step, write, complete=complete, best=best)

    monkeypatch.setattr(CheckpointStore, "save", save)
    result = run(config(tmp_path), loader)
    assert set(result["stages"]) == {"sft", "grpo", "rl"} and "checkpoint not saved" in capsys.readouterr().out


def test_only_offered_tools_are_executed(loader, monkeypatch):
    """The registry also holds the emergency stop, which would block every later episode."""
    from zion_agent.training import stage_grpo

    answers = iter(
        [
            "<tool_call>\n<function=emergency_stop>\n</function>\n</tool_call>\n"
            "<tool_call>\n<function=get_robot_state>\n</function>\n</tool_call>",
            "Done.",
        ]
    )
    monkeypatch.setattr(stage_grpo, "_generate_text", lambda *a, **k: (next(answers), [1], [2]))
    env, executed = ToyToolEnv(), []
    real = env.step
    env.step = lambda calls, assistant_text="": executed.extend(c["name"] for c in calls) or real(calls)
    result = stage_grpo.collect_grpo_rollout(env, loader("m", None), task_id="pick_place", max_prompt_tokens=100000)
    assert executed == ["get_robot_state"]
    assert [(t["name"], t["ok"]) for t in result["tool_trace"]] == [
        ("emergency_stop", False),
        ("get_robot_state", True),
    ]


def test_the_action_heads_train_only_the_chosen_layers(loader):
    import torch

    from zion_agent.training.stage_rl import QwenDiscreteActorCritic

    loaded = loader(
        "m", None, adapter_mode="lora", lora_rank=2, lora_alpha=2.0, lora_dropout=0.0, gradient_checkpointing=False
    )
    policy = QwenDiscreteActorCritic(loaded, 4, state_dim=3, policy_layers=3, train_layers=2)
    ids, states = torch.randint(1, 100, (2, 20)), torch.tensor([[0.1, 0.2, float("nan")], [0.3, 0.1, 0.5]])
    logits, value = policy.forward_heads(policy.encode(ids, torch.ones_like(ids), states))
    (logits.sum() + value.sum()).backward()
    learned = {n.split("layers.")[1][0] for n, p in loaded.model.named_parameters() if p.grad is not None}
    assert learned == {"1", "2"}
    assert all(torch.isfinite(p.grad).all() for p in policy.state_encoder.parameters())
    assert len(loaded.model.model.language_model.layers) == 4, "the model itself stays complete"


def test_the_fast_gated_delta_rule_equals_the_one_in_transformers():
    from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule as reference

    from zion_agent.training.gated_delta import chunk_gated_delta_rule

    torch.manual_seed(0)
    if reference is chunk_gated_delta_rule:
        pytest.skip("an earlier test installed the fast version")
    for length, state in ((1, None), (150, None), (192, torch.randn(2, 4, 16, 16))):
        inputs = [torch.randn(2, length, heads, 16) for heads in (2, 2, 4)]
        inputs += [-torch.rand(2, length, 4), torch.rand(2, length, 4)]
        inputs = [x.requires_grad_() for x in inputs]
        results = []
        for rule in (reference, chunk_gated_delta_rule):
            out, last = rule(*inputs, initial_state=state, output_final_state=True, use_qk_l2norm_in_kernel=True)
            results.append([out, last, *torch.autograd.grad(out.sin().sum() + last.cos().sum(), inputs)])
        for expected, found in zip(*results, strict=True):
            torch.testing.assert_close(found, expected, rtol=1e-3, atol=1e-4)


@pytest.mark.parametrize(
    ("hip", "chip", "wanted"),
    [(None, None, False), ("7.0", "gfx1030", True), ("7.0", "gfx1201", False)],
    ids=["nvidia", "RX 6000", "newer AMD"],
)
def test_only_the_older_amd_cards_leave_pytorchs_fast_attention(monkeypatch, hip, chip, wanted):
    from types import SimpleNamespace

    from zion_agent.training import chunked_attention

    card = SimpleNamespace(gcnArchName=chip) if chip else SimpleNamespace(name="NVIDIA GeForce RTX 5090")
    monkeypatch.setattr(torch.version, "hip", hip, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: card)
    assert chunked_attention.needed() is wanted


def test_a_call_that_was_cut_off_is_answered_and_the_attempt_goes_on(loader, monkeypatch):
    from zion_agent.training import stage_grpo

    call = "<tool_call>\n<function=get_robot_state>\n</function>\n</tool_call>"
    answers = iter(["Plan: look.\n\n<tool_call>\n<function=get_robot_state>\n<parameter=a>\n0.", call, "Done."])
    monkeypatch.setattr(stage_grpo, "_generate_text", lambda *a, **k: (next(answers), [1], [2]))
    result = stage_grpo.collect_grpo_rollout(
        ToyToolEnv(), loader("m", None), task_id="pick_place", max_prompt_tokens=100000
    )
    assert [(t["name"], t["ok"]) for t in result["tool_trace"]] == [
        ("unreadable_call", False),
        ("get_robot_state", True),
    ]
    prompt = result["segments"][1]["prompt_text"]
    assert "unreadable_call" in prompt and "<parameter=a>" not in prompt

    # The same when the limit came before any call began.
    answers = iter([("I first explain at length", [2] * 8), (call, [2]), ("Done.", [2])])
    monkeypatch.setattr(stage_grpo, "_generate_text", lambda *a, **k: (lambda t, ids: (t, [1], ids))(*next(answers)))
    result = stage_grpo.collect_grpo_rollout(
        ToyToolEnv(), loader("m", None), task_id="pick_place", max_prompt_tokens=100000, max_new_tokens=8
    )
    assert [t["name"] for t in result["tool_trace"]] == ["unreadable_call", "get_robot_state"]
    assert "at length" not in result["segments"][1]["prompt_text"]


def test_attempts_played_together_go_as_they_would_alone(loader):
    from zion_agent.training import stage_grpo

    class Broken(ToyToolEnv):
        def step(self, calls, **options):
            raise RuntimeError("the simulation broke")

    loaded = loader("m", None)
    loaded.model.eval()
    plans = [{"task_id": "pick_place", "seed": i, "sampling_seed": i} for i in range(3)]
    options = {"max_turns": 3, "max_new_tokens": 8, "max_prompt_tokens": 100000, "temperature": 0.8, "top_p": 0.95}
    alone = [stage_grpo.collect_grpo_rollout(ToyToolEnv(), loaded, **plan, **options) for plan in plans]
    together = stage_grpo.collect_together([ToyToolEnv() for _ in plans], loaded, plans, **options)
    assert together == alone and len({r["completion"] for r in alone}) == 3
    call = "<tool_call>\n<function=get_robot_state>\n</function>\n</tool_call>"
    loaded.tokenizer = SayAlways(loaded.tokenizer, call)
    envs = [ToyToolEnv(), Broken(), ToyToolEnv()]
    good, broken, last = stage_grpo.collect_together(envs, loaded, plans, **options)
    assert isinstance(broken, RuntimeError) and len(good["segments"]) == len(last["segments"]) == 3


class SayAlways:
    """A tokenizer that reads every answer as the same text."""

    def __init__(self, tokenizer, text):
        self.tokenizer, self.text = tokenizer, text

    def __call__(self, *args, **options):
        return self.tokenizer(*args, **options)

    def __getattr__(self, name):
        return getattr(self.tokenizer, name)

    def decode(self, *_, **__):
        return self.text


def test_a_step_in_which_all_attempts_are_equal_costs_no_learning(tmp_path, loader, monkeypatch):
    class AlwaysFails(ToyToolEnv):
        def verify(self):
            self.count[0] = 0
            return super().verify()

    monkeypatch.setattr(sys.modules[__name__], "ToyToolEnv", AlwaysFails)
    cfg = config(tmp_path)
    cfg.stages = ["grpo"]
    result = run(cfg, loader)
    assert result["stages"]["grpo"]["global_step"] == 2 and result["stopped"] == ""
    history = json.loads((tmp_path / "grpo" / "grpo_metrics.json").read_text())["history"]
    assert [entry["update"]["reason"] for entry in history] == ["no_attempt_was_better"] * 2


def test_rtpo_stage_trains_resumes_and_saves_metadata(tmp_path, loader, capsys):
    """Stage 2 RTPO: offline preference pairs, tiny model, independent checkpoint metadata."""
    from zion_agent.training.rtpo_data import RTPO_SCHEMA

    cfg = config(tmp_path / "rtpo")
    cfg.stages = ["rtpo"]
    cfg.rtpo.max_steps, cfg.rtpo.gradient_accumulation_steps = 2, 1
    cfg.rtpo.save_every, cfg.rtpo.eval_every, cfg.rtpo.regression_gate = 1, 1, False
    cfg.rtpo.max_length = 512
    prefs = []
    for i in range(4):
        prefs.append(
            {
                "schema": RTPO_SCHEMA,
                "pair_id": f"p{i}",
                "task_id": "targeted_one_bin",
                "objective": "put cube in bin",
                "messages": [
                    {"role": "system", "content": "You control a robot."},
                    {"role": "user", "content": "Objective: put the cube in the bin."},
                ],
                "tools": [],
                "chosen": {
                    "role": "assistant",
                    "content": "Plan: look.",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "name": "localize_object",
                            "arguments": {"camera": "overhead", "prompts": ["red cube"]},
                        }
                    ],
                },
                "rejected": {
                    "role": "assistant",
                    "content": "Plan: wrong.",
                    "tool_calls": [{"id": "c1", "name": "move_relative", "arguments": {"dx": 0.1}}],
                },
                "metadata": {
                    "task_family": "bin",
                    "scenario": "one_bin",
                    "seed": i,
                    "failure_category": "wrong_tool_selection",
                    "source": f"s{i}",
                    "split": "train" if i < 3 else "eval_heldout",
                    "weight": 1.0,
                    "difficulty": "short",
                    "failure_modes_addressed": ["wrong_tool_selection"],
                },
            }
        )
    data = pipeline.TrainingData(
        [],
        build_evaluation_suite([])[:1],
        PromptVariationStore(build_prompt_variation_set()),
        cfg.output_dir,
        "dataset-1",
        {},
        rtpo_preferences=[p for p in prefs if p["metadata"]["split"] == "train"],
        rtpo_eval_preferences=[p for p in prefs if p["metadata"]["split"] == "eval_heldout"],
    )
    result = pipeline.run_pipeline(cfg, data, model_loader=loader)
    assert list(result["stages"]) == ["rtpo"] and result["stages"]["rtpo"]["global_step"] == 2
    assert result["stages"]["rtpo"]["started_from_base"] is True
    assert "no SFT/RTPO adapter" in capsys.readouterr().out
    final = pipeline.Path(result["final_checkpoint"])
    metadata = json.loads((final / "stage_metadata.json").read_text(encoding="utf-8"))
    assert metadata["stage"] == "rtpo" and metadata["base_model_id"] == QWEN35_MODEL_ID
    assert json.loads((final / "adapter_config.json").read_text())["mode"] == "lora"
    assert (final / "checkpoint_metadata.json").is_file() and (final / "tokenizer_state.json").is_file()
    again = pipeline.run_pipeline(cfg, data, model_loader=loader)
    assert not again["stages"] and again["final_checkpoint"] == result["final_checkpoint"]
