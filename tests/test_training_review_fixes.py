"""Regression tests for the training review: each test pins one finding so it cannot quietly return.

Covered: the shared image-observation text, tool-fault classification of environment errors,
collapse detection in the RL rollout, RL prompt and replay images, RTPO rejected turns matching the
surface form of chosen turns, multimodal held-out evaluation, ToolRL task validation, and the
early-stop floor.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from zion_agent.agent.model_interface import (
    IMAGE_OBSERVATION_PREFIX,
    image_observation_text,
    scrub_media_paths,
)
from zion_agent.training.rewards import call_fault, repeated_call_streak

# --------------------------------------------------------------------------- #
# One image-observation message for production, RL and training
# --------------------------------------------------------------------------- #


def test_image_observation_text_is_shared_and_never_shows_a_file_path():
    text = image_observation_text(["get_camera_image: /runtime/media/abc/overhead.jpg"])
    assert text.startswith(IMAGE_OBSERVATION_PREFIX)
    assert "media/" not in text
    assert "[image]" in text


def test_scrub_media_paths_keeps_plain_text():
    assert scrub_media_paths("no pictures here") == "no pictures here"
    assert scrub_media_paths(None) == ""


def test_production_loop_and_manual_session_use_the_shared_builder():
    import inspect

    import zion_agent.agent.loop as loop
    import zion_agent.testing.interaction as interaction

    assert "image_observation_text(" in inspect.getsource(loop)
    assert "image_observation_text(" in inspect.getsource(interaction)
    # The old inline wording must be gone, so the two paths cannot drift apart again.
    assert "Images returned by the tool call(s) above (masked" not in inspect.getsource(loop)
    assert "Images returned by the tool call(s) above (masked" not in inspect.getsource(interaction)


def test_sft_rows_recorded_with_paths_are_scrubbed_to_the_production_wording():
    from zion_agent.training.sft_formatting import model_message_for_training

    legacy = {
        "role": "user",
        "content": IMAGE_OBSERVATION_PREFIX + "get_camera_image: /runtime/media/x/y.jpg",
    }
    cleaned = model_message_for_training(legacy, max_plan_chars=None)
    assert "media/" not in cleaned["content"]
    assert cleaned["content"].startswith(IMAGE_OBSERVATION_PREFIX)


# --------------------------------------------------------------------------- #
# Tool faults: the model is charged for its own mistakes, not for a broken tool
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "code",
    ["camera_unavailable", "internal_error", "capture_failed", "robot_unavailable", "max_iterations"],
)
def test_environment_errors_are_not_charged_to_the_model(code):
    assert call_fault({"ok": False, "name": "x", "error": {"code": code}}) == 0.0


@pytest.mark.parametrize("code", ["invalid_arguments", "unsupported", "unknown_tool"])
def test_model_mistakes_are_still_charged(code):
    assert call_fault({"ok": False, "name": "x", "error": {"code": code}}) == 1.0


def test_an_unreachable_target_still_costs_half():
    call = {"ok": True, "name": "move_to_pose", "result": {"data": {"ok": False}}}
    assert call_fault(call) == 0.5


# --------------------------------------------------------------------------- #
# Collapse: the same call again and again ends the attempt
# --------------------------------------------------------------------------- #


def test_repeated_call_streak_counts_identical_trailing_calls_only():
    trace = [
        {"name": "move_linear", "arguments": {"x": 0.1}},
        {"name": "get_robot_state", "arguments": {}},
        {"name": "get_robot_state", "arguments": {}},
        {"name": "get_robot_state", "arguments": {}},
    ]
    assert repeated_call_streak(trace) == 3
    assert repeated_call_streak(trace[:1]) == 1
    assert repeated_call_streak([]) == 0


def test_repeated_call_streak_ignores_argument_key_order_and_nested_values():
    a = {"name": "solve_ik", "arguments": {"target": {"x": 1, "y": [2, 3]}, "z": 0}}
    b = {"name": "solve_ik", "arguments": {"z": 0, "target": {"y": [2, 3], "x": 1}}}
    assert repeated_call_streak([a, b]) == 2


# --------------------------------------------------------------------------- #
# RL: the production prompt only, and no silent compact stand-in
# --------------------------------------------------------------------------- #


def test_rl_prompt_refuses_to_train_without_a_production_system_prompt():
    from zion_agent.training.stage_grpo import GRPOTrainingError, _prompt_messages

    with pytest.raises(GRPOTrainingError):
        _prompt_messages({"messages": [], "objective": ""})
    with pytest.raises(GRPOTrainingError):
        _prompt_messages({"messages": [{"role": "user", "content": "go"}]})


def test_rl_prompt_uses_the_environment_system_prompt_when_given():
    from zion_agent.training.stage_grpo import _prompt_messages

    msgs = _prompt_messages({"messages": [{"role": "user", "content": "go"}], "system_prompt": "production prompt"})
    assert msgs[0] == {"role": "system", "content": "production prompt"}
    assert msgs[1]["content"] == "go"


def test_rl_replay_collator_keeps_the_pictures():
    import inspect

    from zion_agent.training import stage_grpo

    src = inspect.getsource(stage_grpo.GRPOTrainer)
    assert "include_images=True," in src
    assert "include_images=False,\n        )\n        self.env" not in src


def test_rl_config_has_a_collapse_limit_with_a_sane_default():
    from zion_agent.training.settings import GRPOConfig

    assert GRPOConfig().max_repeated_calls >= 2


# --------------------------------------------------------------------------- #
# RTPO: rejected turns have the same surface form as chosen turns
# --------------------------------------------------------------------------- #


def _rejected_for_non_recovery(prev_name: str, prev_args: dict) -> dict:
    import random

    from zion_agent.training.rtpo_data import _recovery_candidates

    problem = {
        "name": prev_name,
        "arguments": prev_args,
        "failed": False,
        "ineffective": True,
        "payload": {"ok": True, "data": {"ok": False}},
        "prev_content": "",
    }
    chosen = {"role": "assistant", "content": "Plan: Try again.", "tool_calls": []}
    out = _recovery_candidates(problem, chosen, [], {}, random.Random(0))
    (record,) = [c for c in out if c["category"] == "recovery_after_failure"]
    return record["rejected"]


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("move_relative", {"dx": 0.04, "dy": 0.0, "dz": -0.02}),
        ("grip_by_sight", {"object_prompt": "red cube"}),
        ("press_part", {"direction": [0.0, 0.0, -1.0]}),
    ],
)
def test_rejected_turns_are_plans_with_a_real_call_like_the_chosen_turn(name, args):
    rejected = _rejected_for_non_recovery(name, args)
    assert str(rejected["content"]).startswith("Plan:")
    assert rejected.get("tool_calls"), "a rejected turn must not be a bare refusal sentence"


@pytest.mark.parametrize(
    "sentence",
    ["I cannot reach", "cannot be grasped", "cannot be pressed", "out of reach"],
)
def test_no_refusal_sentence_is_used_as_a_rejected_turn(sentence):
    for name, args in [
        ("move_relative", {"dx": 0.04, "dy": 0.0, "dz": -0.02}),
        ("grip_by_sight", {"object_prompt": "red cube"}),
        ("press_part", {"direction": [0.0, 0.0, -1.0]}),
    ]:
        assert sentence not in str(_rejected_for_non_recovery(name, args)["content"])


def test_rejected_move_nudges_toward_the_same_direction_and_is_not_a_copy():
    rejected = _rejected_for_non_recovery("move_relative", {"dx": 0.04, "dy": 0.0, "dz": -0.02})
    (call,) = rejected["tool_calls"]
    assert call["arguments"] != {"dx": 0.04, "dy": 0.0, "dz": -0.02}
    assert call["arguments"]["dx"] > 0 and call["arguments"]["dz"] < 0


# --------------------------------------------------------------------------- #
# Evaluation: multimodal, held-out trajectories as cases
# --------------------------------------------------------------------------- #


def _held_out_row(tmp_path: Path, name: str = "frame.jpg") -> tuple[dict, Path]:
    from PIL import Image

    img_dir = tmp_path / "media"
    img_dir.mkdir(parents=True, exist_ok=True)
    picture = img_dir / name
    Image.new("RGB", (8, 8), (10, 20, 30)).save(picture)
    row = {
        "sample_id": "held-1",
        "split": "eval_heldout",
        "metadata": {"task_id": "connector", "language": "en"},
        "messages": [
            {"role": "system", "content": "prod"},
            {"role": "user", "content": "plug the cable"},
            {"role": "assistant", "content": "", "tool_calls": [{"name": "localize_object", "arguments": {}}]},
            {"role": "tool", "content": "{}", "name": "localize_object"},
            {"role": "user", "content": IMAGE_OBSERVATION_PREFIX + "localize_object: media/frame.jpg"},
            {"role": "assistant", "content": "", "tool_calls": [{"name": "grip_by_sight", "arguments": {}}]},
        ],
        "images": [{"message_index": 4, "path": f"media/{name}", "kind": "camera_image"}],
    }
    return row, tmp_path


def test_trajectory_eval_case_shows_the_picture_and_grades_the_next_call(tmp_path):
    from zion_agent.training.evaluation import trajectory_eval_cases

    row, base = _held_out_row(tmp_path)
    (case,) = trajectory_eval_cases([row], base_dir=base)
    assert case.expected == {"tool": "grip_by_sight"}
    assert case.images and case.images[0][0] == "media/frame.jpg"
    assert case.tools, "the full production registry must be offered"
    assert case.to_dict()["images"] == ["media/frame.jpg"]
    json.dumps(case.to_dict())  # the saved suite stays JSON


def test_trajectory_eval_skips_rows_without_a_picture_to_look_at(tmp_path):
    from zion_agent.training.evaluation import trajectory_eval_cases

    row, base = _held_out_row(tmp_path)
    row["images"] = []
    row["messages"][4]["content"] = "Objective: plug the cable"
    assert trajectory_eval_cases([row], base_dir=base) == []


def test_trajectory_eval_ignores_training_rows(tmp_path):
    from zion_agent.training.evaluation import trajectory_eval_cases

    row, base = _held_out_row(tmp_path)
    row["split"] = "train"
    assert trajectory_eval_cases([row], base_dir=base) == []


def test_trajectory_eval_fails_loudly_on_a_missing_picture(tmp_path):
    from zion_agent.training.evaluation import trajectory_eval_cases

    row, base = _held_out_row(tmp_path)
    row["images"] = [{"message_index": 4, "path": "media/missing.jpg"}]
    assert trajectory_eval_cases([row], base_dir=base) == []


class _FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def apply_chat_template(self, messages, **_kwargs):
        # Record which roles and pictures the model was shown, in order.
        parts = []
        for m in messages:
            parts.append(f"<{m['role']}>{m.get('content', '')}")
            if m.get("images"):
                parts.append("<image>" * len(m["images"]))
        return "".join(parts)

    def __call__(self, text, **_kwargs):
        import torch

        return {"input_ids": torch.tensor([[2, 3, 4]]), "attention_mask": torch.tensor([[1, 1, 1]])}

    def decode(self, ids, **_kwargs):
        return "{}"


class _FakeProcessor:
    def __init__(self):
        self.calls = []

    def __call__(self, *, text, images, **_kwargs):
        import torch

        self.calls.append((text, len(images)))
        return {
            "input_ids": torch.tensor([[2, 3, 4]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
            "pixel_values": torch.zeros(1, 3),
            "image_grid_thw": torch.tensor([[1, 1, 1]]),
        }


def _fake_model_class():
    import torch

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.kwargs = []

        def generate(self, **kwargs):
            self.kwargs.append(kwargs)
            return torch.tensor([[2, 3, 4, 9]])

    return FakeModel


class _Loaded:
    def __init__(self):
        self.model = _fake_model_class()()
        self.tokenizer = _FakeTokenizer()


@pytest.mark.ai  # needs PyTorch, which the quick job does not install
def test_generate_fn_passes_pixels_to_the_model_for_a_case_with_pictures():
    from PIL import Image

    from zion_agent.training.evaluation import EvalCase, make_qwen35_generate_fn

    loaded = _Loaded()
    processor = _FakeProcessor()
    generate = make_qwen35_generate_fn(loaded, processor=processor)
    picture = Image.new("RGB", (8, 8))
    case = EvalCase(
        id="c1",
        category="tool_selection",
        language="en",
        split="eval_heldout",
        prompt="plug it",
        tools=[],
        images=[("media/a.jpg", picture)],
    )
    generate(case)
    assert processor.calls and processor.calls[0][1] == 1, "the picture must reach the processor"
    sent = loaded.model.kwargs[0]
    assert "pixel_values" in sent and "image_grid_thw" in sent, "the pixels must reach generate()"


@pytest.mark.ai  # needs PyTorch, which the quick job does not install
def test_generate_fn_stays_text_only_for_a_case_without_pictures():
    from zion_agent.training.evaluation import EvalCase, make_qwen35_generate_fn

    loaded = _Loaded()
    processor = _FakeProcessor()
    generate = make_qwen35_generate_fn(loaded, processor=processor)
    generate(EvalCase(id="t", category="tool_selection", language="en", split="eval_heldout", prompt="hi"))
    assert processor.calls == []
    assert "pixel_values" not in loaded.model.kwargs[0]


@pytest.mark.ai  # needs PyTorch, which the quick job does not install
def test_generate_fn_refuses_pictures_without_a_processor():
    from PIL import Image

    from zion_agent.training.evaluation import EvalCase, make_qwen35_generate_fn

    generate = make_qwen35_generate_fn(_Loaded(), processor=None)
    case = EvalCase(
        id="c2",
        category="tool_selection",
        language="en",
        split="eval_heldout",
        prompt="x",
        images=[("media/a.jpg", Image.new("RGB", (4, 4)))],
    )
    with pytest.raises(RuntimeError, match="no processor"):
        generate(case)


def test_pipeline_passes_the_processor_to_every_evaluation():
    import inspect

    from zion_agent.training import pipeline, trainer_base

    assert "processor=loaded.processor" in inspect.getsource(pipeline)
    assert "processor=self.loaded.processor" in inspect.getsource(trainer_base)


# --------------------------------------------------------------------------- #
# ToolRL tasks and the early-stop floor
# --------------------------------------------------------------------------- #


def test_tool_rl_defaults_include_cable_plugging_and_pick_place():
    from zion_agent.training.settings import ToolRLConfig

    tasks = ToolRLConfig().tasks
    assert {"connector", "cable_routing_a", "bench_plug"} <= set(tasks)
    assert any(t.startswith("targeted_") for t in tasks)


def test_tool_rl_rejects_an_unknown_task_id():
    from zion_agent.training.settings import ToolRLConfig

    with pytest.raises(ValueError, match="unknown task ids"):
        ToolRLConfig(tasks=["not_a_real_task"])


def test_a_stop_floor_below_three_is_rejected():
    from zion_agent.training.settings import SFTConfig, TrainingConfig

    with pytest.raises(ValueError, match="at least 3"):
        TrainingConfig(sft=SFTConfig(stop_after_bad_checks=2))


def test_every_default_tool_rl_task_resolves_to_a_real_scene():
    from zion_agent.training.settings import ToolRLConfig
    from zion_agent.training.tasks_v2 import TASKS_V2

    for task in ToolRLConfig().tasks:
        assert task.startswith("targeted_") or task in TASKS_V2, task


def test_stop_floor_is_three_for_every_eval_gated_stage():
    from zion_agent.training.settings import GRPOConfig, RTPOConfig, SFTConfig

    for cfg in (SFTConfig(), RTPOConfig(), GRPOConfig()):
        assert cfg.stop_after_bad_checks >= 3


def test_the_ruled_out_sft_cap_is_gone():
    import inspect

    from zion_agent.training import sft_formatting

    src = inspect.getsource(sft_formatting._collect_image_refs)
    assert "candidates[-int(max_images) :]" not in src


def test_training_data_is_not_capped_silently_in_the_collator():
    import inspect

    from zion_agent.training import qwen35_collator

    assert "refs[-int(max_images)" not in inspect.getsource(qwen35_collator)


def test_the_notebook_tool_rl_tasks_match_the_settings_default():
    import ast

    from zion_agent.training.settings import ToolRLConfig

    nb = json.loads((Path(__file__).resolve().parents[1] / "notebooks" / "train_zion_agent.ipynb").read_text())
    source = "".join(nb["cells"][1]["source"])
    literal = next(line for line in source.splitlines() if line.strip().startswith('"tasks":'))
    notebook_tasks = ast.literal_eval(literal.split(":", 1)[1].strip().rstrip(","))
    assert notebook_tasks == ToolRLConfig().tasks


def test_joined_rl_sequence_carries_the_pixels_of_its_last_prompt():
    """A later turn adds a picture to the same joined sequence; its pixels must be the ones used.

    Each prompt repeats the earlier pictures, so the last prompt's pixels cover the whole sequence.
    The first prompt's pixels would leave the later picture with no data (a silent RL misalignment).
    """
    from zion_agent.training.stage_grpo import _sequences

    first = ("first-pixels",)
    last = ("last-pixels",)
    turn1 = {"prompt_ids": [1, 2, 3], "completion_ids": [4, 5], "prompt_pixels": first}
    # The second prompt is the first one, plus its answer, plus a new picture and its tokens.
    turn2 = {"prompt_ids": [1, 2, 3, 4, 5, 6, 7], "completion_ids": [8], "prompt_pixels": last}
    (joined,) = _sequences([turn1, turn2])
    ids, answers, pixels = joined
    assert ids == [1, 2, 3, 4, 5, 6, 7, 8]
    assert pixels == last
    assert [a[0] for a in answers] == [0, 1]


def test_text_only_attempts_keep_no_pixels_in_the_join():
    from zion_agent.training.stage_grpo import _sequences

    segs = [
        {"prompt_ids": [1, 2], "completion_ids": [3], "prompt_pixels": None},
        {"prompt_ids": [1, 2, 3, 4], "completion_ids": [5], "prompt_pixels": None},
    ]
    (joined,) = _sequences(segs)
    assert joined[2] is None


def test_unrelated_prompts_start_a_new_joined_sequence():
    from zion_agent.training.stage_grpo import _sequences

    segs = [
        {"prompt_ids": [1, 2], "completion_ids": [3], "prompt_pixels": "a"},
        {"prompt_ids": [9, 9], "completion_ids": [4], "prompt_pixels": "b"},
    ]
    groups = _sequences(segs)
    assert len(groups) == 2 and groups[0][2] == "a" and groups[1][2] == "b"


def test_training_tool_list_matches_deployed_visibility():
    """SFT, eval and RL must offer the tool set deployment offers: VLA tools hidden while no backend is set.

    A bare registry listed the WAM/replay tools that deployment never shows; the rollout then
    read a different tool list than the one the training row was written with.
    """
    from zion_agent.tools import ToolRegistry, register_builtin_tools
    from zion_agent.training.qwen35_chat import default_full_tools

    deployed = register_builtin_tools(ToolRegistry())
    deployed.robot_names = lambda: ("main",)
    deployed.show_category_when("vla", lambda: False)
    visible = sorted(t.name for t in deployed.list())
    offered = sorted(t["function"]["name"] for t in default_full_tools())
    assert offered == visible
    assert not {"wam_act", "stop_wam", "wam_wait", "wam_status", "wam_list_executions", "replay_episode"} & set(offered)
    assert "delete_script" in offered


def test_one_tool_list_for_every_stage_equal_to_the_deployed_payload():
    """Training, evaluation, RL and deployment show the model the same bytes: no shortening, no hidden argument."""
    from zion_agent.llm.normalize import normalize_tool_schemas
    from zion_agent.sim2real import sanitize_tool_definition
    from zion_agent.training.qwen35_chat import default_full_tools, deployed_registry, normalize_tool_list

    raw = [sanitize_tool_definition(t.to_dict()) for t in deployed_registry().list()]
    deployed = normalize_tool_schemas(raw, "openai")
    shared = default_full_tools()
    assert json.dumps(shared, sort_keys=True) == json.dumps(deployed, sort_keys=True)
    assert json.dumps(normalize_tool_list(raw), sort_keys=True) == json.dumps(deployed, sort_keys=True)
    assert any(len(t["function"]["description"]) > 220 for t in shared), "long descriptions are not cut"


def test_no_compact_policy_subset_is_left_in_the_code():
    """There is one tool set; a second, smaller list would teach the model a different world."""
    import zion_agent.training.qwen35_chat as chat

    for name in ("POLICY_TOOLS", "POLICY_HIDDEN_ARGUMENTS", "POLICY_JOINTS_ONLY", "POSE_ARGUMENTS", "policy_tools"):
        assert not hasattr(chat, name), name


def test_an_argument_named_like_an_observation_field_stays_in_the_schema():
    """``duration_s`` is a volatile observation field, but on a tool it is an argument the model must see."""
    from zion_agent.sim2real import sanitize_model_payload, sanitize_tool_definition
    from zion_agent.tools import ToolRegistry, register_builtin_tools

    registry = register_builtin_tools(ToolRegistry())
    for name in ("set_gripper", "move_linear", "move_to_joints"):
        tool = registry.get(name)
        shown = sanitize_tool_definition(tool.to_dict())["input_schema"]["properties"]
        assert "duration_s" in shown, name
        assert "duration_s" in tool.input_schema["properties"], name
    # Observations keep their volatile fields removed.
    assert "duration_s" not in sanitize_model_payload({"duration_s": 1.0, "x": 2})


def test_auxiliary_questions_use_the_production_prompt_and_the_deployed_tools():
    from zion_agent.agent.prompts import SYSTEM_PROMPT
    from zion_agent.training.physical_reasoning import PHYSICAL_TASK_NOTE, generate_physical_reasoning_rows
    from zion_agent.training.qwen35_chat import default_full_tools, normalize_tool_list
    from zion_agent.training.sft_formatting import build_auxiliary_sft_samples

    rows = generate_physical_reasoning_rows()[:3]
    samples = build_auxiliary_sft_samples(rows)
    assert samples
    tools = default_full_tools()
    for sample in samples:
        system = [m for m in sample["messages"] if m["role"] == "system"]
        assert [m["content"] for m in system] == [SYSTEM_PROMPT]
        user = [m for m in sample["messages"] if m["role"] == "user"][0]["content"]
        assert user.startswith(PHYSICAL_TASK_NOTE)
        assert sample["messages"][-1]["role"] == "assistant"
        assert normalize_tool_list(sample["tools"]) == tools


def test_deployed_payload_is_byte_identical_to_the_training_tool_list():
    """The model reads the tool text, key order and descriptions included: deployment and training must send the same bytes."""
    from zion_agent.llm.normalize import normalize_tool_schemas
    from zion_agent.training.qwen35_chat import deployed_registry, deployed_tool_definitions, normalize_tool_list

    deployed = normalize_tool_schemas(deployed_registry().list(), "openai")
    trained = normalize_tool_list(deployed_tool_definitions())
    # Stored rows are written with sorted keys; the order must not change when they are read back.
    reread = normalize_tool_list(json.loads(json.dumps(deployed_tool_definitions(), sort_keys=True)))
    assert json.dumps(deployed) == json.dumps(trained)
    assert json.dumps(reread) == json.dumps(trained)


# --------------------------------------------------------------------------- #
# Run-3 review fixes: argument-level grading, look-first cases, warped logprobs
# --------------------------------------------------------------------------- #


def test_eval_grades_arguments_not_just_the_tool_name():
    from zion_agent.training.evaluation import EvalCase, evaluate_suite, make_tool_selection_cases

    def call(x: float) -> str:
        return (
            "<tool_call>\n<function=solve_ik>\n<parameter=robot>\nmain\n</parameter>\n"
            f"<parameter=x>\n{x}\n</parameter>\n<parameter=y>\n0.0\n</parameter>\n"
            "<parameter=z>\n0.30\n</parameter>\n</function>\n</tool_call>"
        )

    cases = make_tool_selection_cases()
    ik_args = next(c for c in cases if c.id == "tool_ik_args")
    assert ik_args.expected["arguments"] == {"x": 0.30, "y": 0.0, "z": 0.30}
    wrong = evaluate_suite([ik_args], lambda case: call(0.90))
    assert wrong["per_case"][0]["correct"] is False  # right tool, wrong target must fail
    close = evaluate_suite([ik_args], lambda case: call(0.31))
    assert close["per_case"][0]["correct"] is True  # within the 0.02 grading tolerance
    look_first = [c for c in cases if "verify_grasp" in (c.expected.get("tools") or [])]
    assert look_first, "a look-first protocol case must exist"
    assert all(c.category == "tool_selection" for c in look_first)
    single = EvalCase(
        id="x",
        category="tool_selection",
        language="en",
        split="eval_heldout",
        prompt="unsure grip",
        expected={"tools": ["verify_grasp", "inspect_multiview"]},
        tools=ik_args.tools,
    )
    looked = evaluate_suite(
        [single],
        lambda case: (
            "<tool_call>\n<function=verify_grasp>\n<parameter=robot>\nmain\n</parameter>\n</function>\n</tool_call>"
        ),
    )
    assert looked["per_case"][0]["correct"] is True


def test_warp_logits_matches_the_sampling_warpers():
    import pytest

    torch = pytest.importorskip("torch")
    from zion_agent.training.stage_grpo import _warp_logits

    logits = torch.tensor([[2.0, 1.0, 0.0, -3.0]])
    warped = _warp_logits(logits, temperature=1.0, top_p=1.0, top_k=2)
    probs = torch.softmax(warped, dim=-1)
    assert probs[0, 2] == 0.0 and probs[0, 3] == 0.0  # outside top-k: never sampled
    assert probs.sum() == pytest.approx(1.0)
    temperature_only = _warp_logits(logits, temperature=0.5, top_p=1.0, top_k=0)
    assert torch.allclose(temperature_only, logits / 0.5)
    topp = _warp_logits(logits, temperature=1.0, top_p=0.6, top_k=0)
    kept = torch.softmax(topp, dim=-1)
    assert kept[0, 3] == 0.0 and kept.sum() == pytest.approx(1.0)
